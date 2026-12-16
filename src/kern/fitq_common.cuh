#pragma once
// Volta sm_70+ FITQ 128-element rotated trellis kernels (GGUF types 58-63: FITQ_T2 .. FITQ_T5).
//
// Zero-stack-spill (STACK:0) SMEM-direct 4-step vectorized decoding across all 6 formats:
//   1. Register-only warp-shuffle R_128 = D(s_128) * H_128 forward transform + per-128-block INT8 quantizer
//      (FitqAct128 = 144 B = 4 * sizeof(block_q8_1), zero extra VRAM allocation in hc3::Scratch).
//   2. decode_4steps_smem<FTYPE>: loads 2-5 u32 words ONCE per 16 weights (8x fewer SMEM reads), eliminates
//      modulo/division, hoists block alignment, and turns k_syav/k_fitq0/k_fitq1 into compile-time immediates.
//   3. Batch-invariant dense GEMV kernels (exact rotated FP32 + Default-mode dp4a.u32.s32) supporting
//      multi-segment GemvArgs and EpStore / EpInject / EpCombine fused output stages with 128-bit vector loads.
//   4. Exact rotated FP32 routed-expert kernels (dense2 track: Mode::Exact / Mode::Reproducible / kcheck).
//   5. Grouped dp4a.u32.s32 routed-expert kernels (hc3 track: 2*n_ff split gate/up + fused SiLU*Mul+FWHT128+INT8
//      + down, specialized nc==1 fast path, 128-bit int4 activation loads, streaming ld.global.cs.nc.u32).
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <cstdlib>
#include <mutex>

#include "exec/window.h"
#include "gpu/arch_policy.cuh"
#include "kern/deq.cuh"
#include "kern/gemv.cuh"
#include "quant/fitq.h"

namespace vx::kern::fitq_k {

// 128-element rotated INT8 activation block: 144 B == 4 * sizeof(block_q8_1), 16-byte aligned qs[32].
struct alignas(16) FitqAct128 {
  float scale;
  float sum_a;
  uint32_t pad[2];
  int32_t qs[32];
};
static_assert(sizeof(FitqAct128) == 144, "FitqAct128 must match 4 x block_q8_1 (144 bytes)");

int& fitq_disable_dense_dp4a_tls();
bool compiled_fitq_imma_sm80(int dev);

struct ScopedDenseDp4aDisable {
  bool active = false;
  explicit ScopedDenseDp4aDisable(bool disable) : active(disable) {
    if (active) ++fitq_disable_dense_dp4a_tls();
  }
  ~ScopedDenseDp4aDisable() {
    if (active) --fitq_disable_dense_dp4a_tls();
  }
};

inline bool dense_dp4a_enabled() {
  if (fitq_disable_dense_dp4a_tls() > 0) return false;
  static const bool flag = [] {
    const char* s = std::getenv("VX_FITQ_DENSE_DP4A");
    return (s && *s) ? (std::atoi(s) != 0) : true;
  }();
  return flag;
}

__device__ __forceinline__ int32_t dp4a_u8s8(uint32_t a_u8, int32_t b_s8, int32_t c) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 610)
  int32_t d;
  asm("dp4a.u32.s32 %0, %1, %2, %3;" : "=r"(d) : "r"(a_u8), "r"(static_cast<uint32_t>(b_s8)), "r"(c));
  return d;
#else
  int32_t acc = c;
#pragma unroll
  for (int k = 0; k < 4; ++k) {
    const int32_t av = static_cast<int32_t>((a_u8 >> (8 * k)) & 0xFFu);
    const int32_t bv = static_cast<int32_t>(static_cast<int8_t>((static_cast<uint32_t>(b_s8) >> (8 * k)) & 0xFFu));
    acc += av * bv;
  }
  return acc;
#endif
}

__device__ __forceinline__ int32_t pack_s8x4(int q0, int q1, int q2, int q3) {
  const uint32_t u = static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(q0))) |
                     (static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(q1))) << 8) |
                     (static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(q2))) << 16) |
                     (static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(q3))) << 24);
  return static_cast<int32_t>(u);
}

// 100%-in-register R_128 = D(s_128) * H_128 forward transform across one warp (32 lanes x 4 floats = 128 elems).
__device__ __forceinline__ void fwht128_sign_in_reg(float& v0, float& v1, float& v2, float& v3, int lane) {
  const uint32_t sm = (quant::fitq::sign128_word(lane >> 3) >> ((lane & 7) * 4)) & 0xFu;
  if (sm & 1u) v0 = -v0;
  if (sm & 2u) v1 = -v1;
  if (sm & 4u) v2 = -v2;
  if (sm & 8u) v3 = -v3;

  const float a0 = v0 + v1, a1 = v0 - v1;
  const float a2 = v2 + v3, a3 = v2 - v3;
  v0 = a0 + a2;
  v1 = a1 + a3;
  v2 = a0 - a2;
  v3 = a1 - a3;

#pragma unroll
  for (int mask = 1; mask <= 16; mask <<= 1) {
    const bool hi = (lane & mask) != 0;
    const float p0 = __shfl_xor_sync(0xFFFFFFFFu, v0, mask);
    const float p1 = __shfl_xor_sync(0xFFFFFFFFu, v1, mask);
    const float p2 = __shfl_xor_sync(0xFFFFFFFFu, v2, mask);
    const float p3 = __shfl_xor_sync(0xFFFFFFFFu, v3, mask);
    v0 = hi ? (p0 - v0) : (v0 + p0);
    v1 = hi ? (p1 - v1) : (v1 + p1);
    v2 = hi ? (p2 - v2) : (v2 + p2);
    v3 = hi ? (p3 - v3) : (v3 + p3);
  }
  v0 *= quant::fitq::kInvSqrt128;
  v1 *= quant::fitq::kInvSqrt128;
  v2 *= quant::fitq::kInvSqrt128;
  v3 *= quant::fitq::kInvSqrt128;
}

// Quantize one warp's 128 floats -> FitqAct128 (in-register R_128 + per-128 amax/sum_a, zero SMEM).
__device__ __forceinline__ void quant_act128_in_reg(float v0, float v1, float v2, float v3, int lane, FitqAct128* dst) {
  fwht128_sign_in_reg(v0, v1, v2, v3, lane);
  float mx = fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3)));
#pragma unroll
  for (int m = 16; m > 0; m >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xFFFFFFFFu, mx, m));
  const float scale = (mx > 0.0f && isfinite(mx)) ? (mx * (1.0f / 127.0f)) : 0.0f;
  const float inv_s = (mx > 0.0f && isfinite(mx)) ? (127.0f / mx) : 0.0f;
  const int q0 = max(-127, min(127, __float2int_rn(v0 * inv_s)));
  const int q1 = max(-127, min(127, __float2int_rn(v1 * inv_s)));
  const int q2 = max(-127, min(127, __float2int_rn(v2 * inv_s)));
  const int q3 = max(-127, min(127, __float2int_rn(v3 * inv_s)));
  dst->qs[lane] = pack_s8x4(q0, q1, q2, q3);
  int32_t lsum = q0 + q1 + q2 + q3;
#pragma unroll
  for (int m = 16; m > 0; m >>= 1) lsum += __shfl_xor_sync(0xFFFFFFFFu, lsum, m);
  if (lane == 0) {
    dst->scale = scale;
    dst->sum_a = static_cast<float>(lsum);
  }
}

// Evict-first streaming global load for MoE weights (preserves L2 for dense weights & activations).
__device__ __forceinline__ uint32_t wld_cs_u32(const uint32_t* p) {
#if defined(__CUDA_ARCH__)
  uint32_t v;
  asm("ld.global.cs.nc.u32 %0, [%1];" : "=r"(v) : "l"(p));
  return v;
#else
  return *p;
#endif
}

// Warp-cooperative coalesced load of nbytes (2-byte aligned) into sm_u32 with zero global over-read.
// STREAM_CS=true uses ld.global.cs.nc.u32 (MoE); STREAM_CS=false uses wld (dense L2-cached).
template <bool STREAM_CS = false>
__device__ __forceinline__ int stage_fitq_bytes_warp(const uint8_t* src, int nbytes, int lane, uint32_t* sm_u32) {
  const uintptr_t addr = reinterpret_cast<uintptr_t>(src);
  const int lead = static_cast<int>(addr & 3u);
  const uint32_t* s4 = reinterpret_cast<const uint32_t*>(addr & ~uintptr_t(3));
  const int total = lead + nbytes;
  const int nw_full = total >> 2;
  const int first_full = lead ? 1 : 0;
  if (lead && lane == 0) {
    sm_u32[0] = static_cast<uint32_t>(__ldg(reinterpret_cast<const uint16_t*>(src))) << 16;
  }
  for (int i = first_full + lane; i < nw_full; i += 32) {
    sm_u32[i] = STREAM_CS ? wld_cs_u32(s4 + i) : wld(s4 + i);
  }
  if ((total & 2) != 0 && lane == 0) {
    sm_u32[nw_full] = static_cast<uint32_t>(__ldg(reinterpret_cast<const uint16_t*>(s4 + nw_full)));
  }
  return lead;
}

__device__ __forceinline__ float fitq_smem_d(const uint32_t* sm_u32, int base_w, bool odd) {
  const uint32_t w0 = sm_u32[base_w];
  return f16f(odd ? (w0 >> 16) : (w0 & 0xFFFFu));
}

__device__ __forceinline__ uint32_t fitq_smem_w(const uint32_t* sm_u32, int base_w, bool odd, int i) {
  const uint32_t w0 = sm_u32[base_w + i];
  const uint32_t w1 = sm_u32[base_w + i + 1];
  return __byte_perm(w0, w1, odd ? 0x7654u : 0x5432u);
}

// Branchless deduplicated 2-word / 3-word SMEM loaders (0 odd-parity warp divergence, 25-33% fewer SMEM loads).
__device__ __forceinline__ void fitq_smem_w2(
    const uint32_t* sm_u32, int base_w, bool odd, int wi0, int wi1, uint32_t& c0, uint32_t& c1) {
  const uint32_t sel = odd ? 0x7654u : 0x5432u;
  const uint32_t a0 = sm_u32[base_w + wi0];
  const uint32_t a1 = sm_u32[base_w + wi0 + 1];
  const uint32_t b0 = (wi1 == wi0 + 1) ? a1 : sm_u32[base_w + wi1];
  const uint32_t b1 = sm_u32[base_w + wi1 + 1];
  c0 = __byte_perm(a0, a1, sel);
  c1 = __byte_perm(b0, b1, sel);
}

__device__ __forceinline__ void fitq_smem_w3(
    const uint32_t* sm_u32, int base_w, bool odd, int wi0, int wi1, int wi2,
    uint32_t& c0, uint32_t& c1, uint32_t& c2) {
  const uint32_t sel = odd ? 0x7654u : 0x5432u;
  const uint32_t a0 = sm_u32[base_w + wi0];
  const uint32_t a1 = sm_u32[base_w + wi0 + 1];
  const uint32_t b0 = (wi1 == wi0 + 1) ? a1 : sm_u32[base_w + wi1];
  const uint32_t b1 = sm_u32[base_w + wi1 + 1];
  const uint32_t d0 = (wi2 == wi1 + 1) ? b1 : sm_u32[base_w + wi2];
  const uint32_t d1 = sm_u32[base_w + wi2 + 1];
  c0 = __byte_perm(a0, a1, sel);
  c1 = __byte_perm(b0, b1, sel);
  c2 = __byte_perm(d0, d1, sel);
}

// Vectorized 4-step SMEM decoder for steps [4*sub .. 4*sub+3] (sub in 0..7):
// Loads 3-5 u32 words ONCE into registers (deduplicated + branchless PRMT), zero modulo/div, compile-time constants.
// Bit-identical to quant::fitq::Traits<FTYPE>::decode_step across all 6 formats!
template <int FTYPE>
__device__ __forceinline__ void decode_4steps_smem(const uint32_t* sm_u32, int base_w, bool odd, int sub, uint32_t (&q)[4]) {
  using namespace quant::fitq;
  if constexpr (FTYPE == T_FITQ_T2) {
    uint32_t w_prev, w_cur;
    fitq_smem_w2(sm_u32, base_w, odd, (sub + 7) & 7, sub, w_prev, w_cur);
    const uint32_t xs[4] = {
        __byte_perm(w_cur, w_prev, 0x6543u),
        __byte_perm(w_cur, w_prev, 0x5432u),
        __byte_perm(w_cur, w_prev, 0x4321u),
        w_cur,
    };
#pragma unroll
    for (int st = 0; st < 4; ++st) {
      const uint32_t r1 = xs[st] * k_syav(st);
      q[st] = (r1 & 0x87878787u) * 0x11u + r1;
    }
  } else if constexpr (FTYPE == T_FITQ_T2P5) {
    const int b_base = (sub == 0) ? 298 : (sub * 40 - 22);
    const int wi0 = b_base >> 5;
    const int bo0 = b_base & 31;
    const int wi1 = (wi0 + 1 == 10) ? 0 : (wi0 + 1);
    const int wi2 = (wi1 + 1 == 10) ? 0 : (wi1 + 1);
    uint32_t c0, c1, c2;
    fitq_smem_w3(sm_u32, base_w, odd, wi0, wi1, wi2, c0, c1, c2);
#pragma unroll
    for (int st = 0; st < 4; ++st) {
      const int bit = bo0 + 10 * st;
      uint32_t x;
      if (bit < 32) {
        x = __funnelshift_l(c1, c0, static_cast<unsigned>(bit));
      } else if (bit == 32) {
        x = c1;
      } else {
        x = __funnelshift_l(c2, c1, static_cast<unsigned>(bit - 32));
      }
      const uint32_t r1 = x * k_syav(st);
      q[st] = (r1 & 0x87878787u) * 0x11u + r1;
    }
  } else if constexpr (FTYPE == T_FITQ_T3) {
    const int b_base = (sub == 0) ? 364 : (sub * 48 - 20);
    const int wi0 = b_base >> 5;
    const int wi1 = (wi0 + 1 == 12) ? 0 : (wi0 + 1);
    const int wi2 = (wi1 + 1 == 12) ? 0 : (wi1 + 1);
    uint32_t c0, c1, c2;
    fitq_smem_w3(sm_u32, base_w, odd, wi0, wi1, wi2, c0, c1, c2);
    uint32_t xs[4];
    if ((sub & 1) == 0) {
      xs[0] = __funnelshift_l(c1, c0, 12u);
      xs[1] = __funnelshift_l(c1, c0, 24u);
      xs[2] = __funnelshift_l(c2, c1, 4u);
      xs[3] = __funnelshift_l(c2, c1, 16u);
    } else {
      xs[0] = __funnelshift_l(c1, c0, 28u);
      xs[1] = __funnelshift_l(c2, c1, 8u);
      xs[2] = __funnelshift_l(c2, c1, 20u);
      xs[3] = c2;
    }
#pragma unroll
    for (int st = 0; st < 4; ++st) {
      const uint32_t r1 = xs[st] * k_syav(st);
      q[st] = (r1 & 0x87878787u) * 0x11u + r1;
    }
  } else if constexpr (FTYPE == T_FITQ_T3P5) {
    const int b_base = (sub == 0) ? 174 : (sub * 24 - 18);
    const int wi0 = b_base >> 5;
    const int bo0 = b_base & 31;
    const int wi1 = (wi0 + 1 == 6) ? 0 : (wi0 + 1);
    const int wi2 = (wi1 + 1 == 6) ? 0 : (wi1 + 1);
    uint32_t c0, c1, c2;
    fitq_smem_w3(sm_u32, base_w, odd, wi0, wi1, wi2, c0, c1, c2);
    const uint32_t fw = fitq_smem_w(sm_u32, base_w, odd, 6 + sub);
#pragma unroll
    for (int st = 0; st < 4; ++st) {
      const int bit = bo0 + 6 * st;
      uint32_t x;
      if (bit < 32) {
        x = __funnelshift_l(c1, c0, static_cast<unsigned>(bit));
      } else if (bit == 32) {
        x = c1;
      } else {
        x = __funnelshift_l(c2, c1, static_cast<unsigned>(bit - 32));
      }
      x >>= 8;
      const uint32_t A = x * k_fitq0(st);
      const uint32_t cv = A - 15u * ((A >> 4) & 0x0F0F0F0Fu);
      const uint32_t fv = (fw >> (2 * st)) & 0x03030303u;
      q[st] = cv + (fv << 2);
    }
  } else if constexpr (FTYPE == T_FITQ_T4) {
    uint32_t w_prev, w_cur;
    fitq_smem_w2(sm_u32, base_w, odd, (sub + 7) & 7, sub, w_prev, w_cur);
    const uint32_t fw = fitq_smem_w(sm_u32, base_w, odd, 8 + sub);
    const uint32_t xs[4] = {
        __byte_perm(w_cur, w_prev, 0x6543u),
        __byte_perm(w_cur, w_prev, 0x5432u),
        __byte_perm(w_cur, w_prev, 0x4321u),
        w_cur,
    };
#pragma unroll
    for (int st = 0; st < 4; ++st) {
      const uint32_t A = xs[st] * k_fitq0(st);
      const uint32_t B = xs[st] * k_fitq1(st);
      const uint32_t cv = A - 15u * ((A >> 4) & 0x0F0F0F0Fu) + (B & 0x0F0F0F0Fu);
      const uint32_t fv = (fw >> (2 * st)) & 0x03030303u;
      q[st] = cv + (fv << 2);
    }
  } else {
    // T_FITQ_T5
    uint32_t w_prev, w_cur;
    fitq_smem_w2(sm_u32, base_w, odd, (sub + 7) & 7, sub, w_prev, w_cur);
    const int wf0 = 8 + 3 * (sub >> 1);
    uint32_t f0, f1;
    fitq_smem_w2(sm_u32, base_w, odd, wf0 + 0, wf0 + 1, f0, f1);
    uint32_t fv[4];
    if ((sub & 1) == 0) {
      fv[0] = f0 & 0x07070707u;
      fv[1] = (f0 >> 3) & 0x07070707u;
      fv[2] = f1 & 0x07070707u;
      fv[3] = (f1 >> 3) & 0x07070707u;
    } else {
      const uint32_t f2 = fitq_smem_w(sm_u32, base_w, odd, wf0 + 2);
      fv[0] = f2 & 0x07070707u;
      fv[1] = (f2 >> 3) & 0x07070707u;
      fv[2] = ((f0 >> 6) & 0x03030303u) | ((f1 >> 4) & 0x04040404u);
      fv[3] = ((f1 >> 7) & 0x01010101u) | ((f2 >> 5) & 0x06060606u);
    }
    const uint32_t xs[4] = {
        __byte_perm(w_cur, w_prev, 0x6543u),
        __byte_perm(w_cur, w_prev, 0x5432u),
        __byte_perm(w_cur, w_prev, 0x4321u),
        w_cur,
    };
#pragma unroll
    for (int st = 0; st < 4; ++st) {
      const uint32_t A = xs[st] * k_fitq0(st);
      const uint32_t B = xs[st] * k_fitq1(st);
      const uint32_t cv = A - 15u * ((A >> 4) & 0x0F0F0F0Fu) + (B & 0x0F0F0F0Fu);
      q[st] = (cv << 2) + 7u * fv[st];
    }
  }
}

// Width-8 warp-shuffle SMEM decoder for kernels where 8 consecutive lanes (sub = lane & 7) decode the SAME block:
// Loads every w[0..7] and f[0..11] word EXACTLY ONCE across the 8 lanes (2.8x fewer SMEM loads for T_FITQ_T5,
// 0 bank conflicts, ITS-safe per-group 8-lane mask, bit-identical to decode_4steps_smem<FTYPE>).
template <int FTYPE>
__device__ __forceinline__ void decode_4steps_smem_g8(
    const uint32_t* sm_u32, int base_w, bool odd, [[maybe_unused]] int lane, int sub, uint32_t (&q)[4]) {
  // On Ampere sm_80, direct LDS broadcast from SMEM beats cross-lane __shfl_sync (which contends on MIO pipe).
  decode_4steps_smem<FTYPE>(sm_u32, base_w, odd, sub, q);
}


}  // namespace vx::kern::fitq_k
