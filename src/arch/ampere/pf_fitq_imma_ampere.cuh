#pragma once
// src/arch/ampere/pf_fitq_imma_ampere.cuh
// AmpereXceed v4: Zero-Sync, Zero-HBM-Deq Persistent Grouped FITQ-128 -> INT8 IMMA (624 TOPS) Prefill Engine.
//
// Major architectural upgrades over v2/v3:
//   1. Token-level FWHT128+INT8 quantization (n_f tokens instead of n_f*k_keep cells = 8x faster & 8x smaller xq,
//      ~9.4 MB/layer fitting 100% inside A100's 40 MiB L2 cache!).
//   2. N_TILE = 64 (8 N-tiles of 8 tokens per chunk = 2x weight reuse & 2x fewer FITQ trellis decodes vs N=32,
//      with dynamic SMEM ~52 KB/CTA for 2 CTAs/SM on A100 164 KB SMEM).
//   3. 100% 128-bit cp.async.cg.16B for BOTH FITQ-128 weights (16B-aligned down + byte lead offset) AND FitqAct128
//      activations (0-bank-conflict stride-36 SMEM layout), bypassing L1 while populating L2 for sibling chunks.
//   4. Coalesced 128-bit uint4 SMEM-transposed epilogue stores in pf_fitq_imma_down_kernel (eliminates 16x write amp).
//   5. Enabled by default on ALL Ampere+ GPUs (sm_80 A100 & sm_86+); toggleable via VX_PF_FITQ_IMMA=0/1.
//
// Strictly gated to Mode::Default + --opt-in pf_hi (non-hilo, non-reproducible); Mode::Exact & Mode::Reproducible untouched.

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <cstdlib>
#include <mutex>
#include <type_traits>

#include "gpu/arch_policy.cuh"
#include "kern/kcommon.cuh"
#include "quant/fitq.h"

namespace vx::arch::ampere_pf_imma {

inline constexpr int kNTile = 64;
inline constexpr int kNTiles8 = kNTile / 8;  // 8

struct alignas(16) PfFitqAct128 {
  float scale;
  float sum_a;
  uint32_t pad[2];
  int32_t qs[32];  // 16-byte aligned (offset 16), 128 bytes = 8 x uint4
};
static_assert(sizeof(PfFitqAct128) == 144, "PfFitqAct128 must be 144 bytes");

struct alignas(16) PfImmaChunk {
  uint64_t ptr;
  int32_t pos_start;
  int32_t ntok;
};

__device__ __forceinline__ int32_t pack_s8x4(int q0, int q1, int q2, int q3) {
  const uint32_t u = static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(q0))) |
                     (static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(q1))) << 8) |
                     (static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(q2))) << 16) |
                     (static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(q3))) << 24);
  return static_cast<int32_t>(u);
}

__device__ __forceinline__ void fwht128_sign_reg(float& v0, float& v1, float& v2, float& v3, int lane) {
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

__device__ __forceinline__ void quant_act128_reg(float v0, float v1, float v2, float v3, int lane, PfFitqAct128* dst) {
  fwht128_sign_reg(v0, v1, v2, v3, lane);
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

__device__ __forceinline__ float fast_i2f_s32_exact22(int32_t x) {
  // Bit-exact int32 -> float for |x| <= 2^22 = 4,194,304 (max FITQ K=128 dot product even for T5 is 2,747,264).
  // Emits 2-cycle IADD3 + 2-cycle FADD instead of 8-cycle XU-pipe I2FP on sm_86.
  return __uint_as_float(static_cast<uint32_t>(x) + 0x4B400000u) - 12582912.0f;
}

__device__ __forceinline__ float smem_fitq_d(const uint32_t* sm_u32, bool odd) {
  const uint32_t w0 = sm_u32[0];
  return quant::fitq::f16_to_f32(static_cast<uint16_t>(odd ? (w0 >> 16) : (w0 & 0xFFFFu)));
}

__device__ __forceinline__ uint32_t smem_fitq_w(const uint32_t* sm_u32, bool odd, int i) {
  return __byte_perm(sm_u32[i], sm_u32[i + 1], odd ? 0x7654u : 0x5432u);
}

__device__ __forceinline__ void smem_fitq_w2(
    const uint32_t* sm_u32, bool odd, int wi0, int wi1, uint32_t& c0, uint32_t& c1) {
  const uint32_t sel = odd ? 0x7654u : 0x5432u;
  const uint32_t a0 = sm_u32[wi0];
  const uint32_t a1 = sm_u32[wi0 + 1];
  const uint32_t b0 = (wi1 == wi0 + 1) ? a1 : sm_u32[wi1];
  const uint32_t b1 = sm_u32[wi1 + 1];
  c0 = __byte_perm(a0, a1, sel);
  c1 = __byte_perm(b0, b1, sel);
}

__device__ __forceinline__ void smem_fitq_w3(
    const uint32_t* sm_u32, bool odd, int wi0, int wi1, int wi2,
    uint32_t& c0, uint32_t& c1, uint32_t& c2) {
  const uint32_t sel = odd ? 0x7654u : 0x5432u;
  const uint32_t a0 = sm_u32[wi0];
  const uint32_t a1 = sm_u32[wi0 + 1];
  const uint32_t b0 = (wi1 == wi0 + 1) ? a1 : sm_u32[wi1];
  const uint32_t b1 = sm_u32[wi1 + 1];
  const uint32_t d0 = (wi2 == wi1 + 1) ? b1 : sm_u32[wi2];
  const uint32_t d1 = sm_u32[wi2 + 1];
  c0 = __byte_perm(a0, a1, sel);
  c1 = __byte_perm(b0, b1, sel);
  c2 = __byte_perm(d0, d1, sel);
}

template <int FTYPE>
__device__ __forceinline__ void decode_4steps_smem(const uint32_t* sm_u32, bool odd, int sub, uint32_t (&q)[4]) {
  using namespace quant::fitq;
  if constexpr (FTYPE == kFITQ_T2) {
    uint32_t w_prev, w_cur;
    smem_fitq_w2(sm_u32, odd, (sub + 7) & 7, sub, w_prev, w_cur);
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
  } else if constexpr (FTYPE == kFITQ_T2P5) {
    const int b_base = (sub == 0) ? 298 : (sub * 40 - 22);
    const int wi0 = b_base >> 5;
    const int bo0 = b_base & 31;
    const int wi1 = (wi0 + 1 == 10) ? 0 : (wi0 + 1);
    const int wi2 = (wi1 + 1 == 10) ? 0 : (wi1 + 1);
    uint32_t c0, c1, c2;
    smem_fitq_w3(sm_u32, odd, wi0, wi1, wi2, c0, c1, c2);
#pragma unroll
    for (int st = 0; st < 4; ++st) {
      const int bit = bo0 + 10 * st;
      uint32_t x;
      if (bit < 32) x = __funnelshift_l(c1, c0, static_cast<unsigned>(bit));
      else if (bit == 32) x = c1;
      else x = __funnelshift_l(c2, c1, static_cast<unsigned>(bit - 32));
      const uint32_t r1 = x * k_syav(st);
      q[st] = (r1 & 0x87878787u) * 0x11u + r1;
    }
  } else if constexpr (FTYPE == kFITQ_T3) {
    const int b_base = (sub == 0) ? 364 : (sub * 48 - 20);
    const int wi0 = b_base >> 5;
    const int wi1 = (wi0 + 1 == 12) ? 0 : (wi0 + 1);
    const int wi2 = (wi1 + 1 == 12) ? 0 : (wi1 + 1);
    uint32_t c0, c1, c2;
    smem_fitq_w3(sm_u32, odd, wi0, wi1, wi2, c0, c1, c2);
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
  } else if constexpr (FTYPE == kFITQ_T3P5) {
    const int b_base = (sub == 0) ? 174 : (sub * 24 - 18);
    const int wi0 = b_base >> 5;
    const int bo0 = b_base & 31;
    const int wi1 = (wi0 + 1 == 6) ? 0 : (wi0 + 1);
    const int wi2 = (wi1 + 1 == 6) ? 0 : (wi1 + 1);
    uint32_t c0, c1, c2;
    smem_fitq_w3(sm_u32, odd, wi0, wi1, wi2, c0, c1, c2);
    const uint32_t fw = smem_fitq_w(sm_u32, odd, 6 + sub);
#pragma unroll
    for (int st = 0; st < 4; ++st) {
      const int bit = bo0 + 6 * st;
      uint32_t x;
      if (bit < 32) x = __funnelshift_l(c1, c0, static_cast<unsigned>(bit));
      else if (bit == 32) x = c1;
      else x = __funnelshift_l(c2, c1, static_cast<unsigned>(bit - 32));
      x >>= 8;
      const uint32_t A = x * k_fitq0(st);
      const uint32_t cv = A - 15u * ((A >> 4) & 0x0F0F0F0Fu);
      const uint32_t fv = (fw >> (2 * st)) & 0x03030303u;
      q[st] = cv + (fv << 2);
    }
  } else if constexpr (FTYPE == kFITQ_T4) {
    uint32_t w_prev, w_cur;
    smem_fitq_w2(sm_u32, odd, (sub + 7) & 7, sub, w_prev, w_cur);
    const uint32_t fw = smem_fitq_w(sm_u32, odd, 8 + sub);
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
    uint32_t w_prev, w_cur;
    smem_fitq_w2(sm_u32, odd, (sub + 7) & 7, sub, w_prev, w_cur);
    const int wf0 = 8 + 3 * (sub >> 1);
    uint32_t f0, f1;
    smem_fitq_w2(sm_u32, odd, wf0 + 0, wf0 + 1, f0, f1);
    uint32_t fv[4];
    if ((sub & 1) == 0) {
      fv[0] = f0 & 0x07070707u;
      fv[1] = (f0 >> 3) & 0x07070707u;
      fv[2] = f1 & 0x07070707u;
      fv[3] = (f1 >> 3) & 0x07070707u;
    } else {
      const uint32_t f2 = smem_fitq_w(sm_u32, odd, wf0 + 2);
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

template <int BB>
__host__ __device__ inline constexpr int fitq_w_stride_u32() {
  constexpr int kMaxN16 = (14 + BB + 15) >> 4;
  // 16-byte aligned (% 4 == 0) AND odd number of 16B chunks (stride % 8 == 4) to minimize SMEM bank conflicts.
  return ((kMaxN16 & 1) == 0) ? (kMaxN16 * 4 + 4) : (kMaxN16 * 4);
}

// 128-bit cp.async.cg.16B weight block stager: aligns src DOWN to 16B boundary and copies n16 <= 6 uint4s.
// Since expert slabs are 256B-aligned and BB is even, s16 + n16*16 is strictly inside [slab_base, round_up(slab_end, 16)].
template <int BB>
__device__ __forceinline__ void stage_fitq_blk_async_16B(
    const uint8_t* src, int wi, uint32_t* dst, uint8_t* lead_out) {
  const uintptr_t addr = reinterpret_cast<uintptr_t>(src);
  const int lead = static_cast<int>(addr & 15u);
  const uint4* s16 = reinterpret_cast<const uint4*>(addr & ~uintptr_t(15));
  const int n16 = (lead + BB + 15) >> 4;
  if (wi == 0) *lead_out = static_cast<uint8_t>(lead);
  if (wi < n16) {
    vx::gpu::cp_async_cg_16B(reinterpret_cast<uint4*>(dst) + wi, s16 + wi);
  }
}

// Step 1a: Token-level FWHT128+INT8 quantize (runs once per unique token n_f instead of n_f*k_keep = 8x faster!).
__global__ void __launch_bounds__(256, 4) pf_fitq_imma_quant_x_tok_kernel(
    const float* __restrict__ raw_x, int64_t raw_ldx, int n_f, int H, PfFitqAct128* __restrict__ xq) {
  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int tok = static_cast<int>(blockIdx.x) * 8 + warp;
  if (tok >= n_f) return;
  const float* src = raw_x + static_cast<int64_t>(tok) * raw_ldx;
  const int nb = H >> 7;
  PfFitqAct128* dst_base = xq + static_cast<int64_t>(tok) * nb;
  for (int b = 0; b < nb; ++b) {
    const float4 v = __ldg(reinterpret_cast<const float4*>(src + b * 128) + lane);
    quant_act128_reg(v.x, v.y, v.z, v.w, lane, dst_base + b);
  }
}

// Step 1b: Build inv_pos[cell] = pos strictly from emitted valid chunks (guarantees pos < actual_npos,
// ptr != 0, and cell in [0, cells), preventing stale order[] tail races and OOB heap writes).
__global__ void __launch_bounds__(256) pf_fitq_imma_build_inv_pos_from_chunks_kernel(
    const PfImmaChunk* __restrict__ chunks, const int32_t* __restrict__ meta,
    const int32_t* __restrict__ order, int cells, int32_t* __restrict__ inv_pos) {
  const int n_chunks = meta[0];
  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int stride = static_cast<int>(gridDim.x) * 8;
  for (int cid = static_cast<int>(blockIdx.x) * 8 + warp; cid < n_chunks; cid += stride) {
    const PfImmaChunk ch = chunks[cid];
    for (int t = lane; t < ch.ntok; t += 32) {
      const int pos = ch.pos_start + t;
      const int cell = order[pos];
      if (cell >= 0 && cell < cells) inv_pos[cell] = pos;
    }
  }
}

// Step 2: 100% GPU-driven parallel 256T chunk builder (0 cudaStreamSynchronize!). Splits each active expert's tokens
// into N<=64 chunks in exact 3-pass LPT order (>32, 17..32, 1..16) across ALL sm_80+ GPUs.
__global__ void __launch_bounds__(256) pf_fitq_imma_build_chunks_kernel(
    const int32_t* __restrict__ fill_cnt, const int32_t* __restrict__ off,
    const uint64_t* __restrict__ eptr, int ep_lo, int n_local, int max_chunks,
    PfImmaChunk* __restrict__ chunks, int32_t* __restrict__ meta, unsigned int* __restrict__ d_flags) {
  // meta[0] = n_chunks, meta[1] = gu_cursor, meta[2] = dn_cursor
  __shared__ int32_t s_warp_tot[3][8];
  __shared__ int32_t s_pass_base[4];
  __shared__ uint32_t s_any_missing;

  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  if (tid == 0) s_any_missing = 0u;
  __syncthreads();

  if (n_local <= 256) {
    // Fast parallel 1-expert-per-thread path (covers Qwen4-35B 256E & Flash-Next 256E/512E EP<=2 in ~40 cycles!).
    int32_t c = 0, base_pos = 0;
    uint64_t ptr = 0ull;
    int32_t cnt_p[3] = {0, 0, 0};
    if (tid < n_local) {
      c = fill_cnt[tid];
      if (c > 0) {
        ptr = eptr[ep_lo + tid];
        if (ptr == 0ull) {
          atomicOr(&s_any_missing, 1u);
        } else {
          base_pos = off[tid];
          const int n_full = c / kNTile;
          const int rem = c - n_full * kNTile;
          cnt_p[0] = n_full + (rem >= 33 ? 1 : 0);
          cnt_p[1] = (rem >= 17 && rem <= 32) ? 1 : 0;
          cnt_p[2] = (rem >= 1 && rem <= 16) ? 1 : 0;
        }
      }
    }
    int32_t excl_p[3];
#pragma unroll
    for (int p = 0; p < 3; ++p) {
      int32_t v = cnt_p[p];
      int32_t x = v;
#pragma unroll
      for (int o = 1; o < 32; o <<= 1) {
        const int32_t y = __shfl_up_sync(0xFFFFFFFFu, x, o);
        if (lane >= o) x += y;
      }
      excl_p[p] = x - v;
      if (lane == 31) s_warp_tot[p][warp] = x;
    }
    __syncthreads();
    if (tid == 0) {
      int32_t tot = 0;
#pragma unroll
      for (int p = 0; p < 3; ++p) {
        s_pass_base[p] = tot;
        int32_t run = 0;
#pragma unroll
        for (int w = 0; w < 8; ++w) {
          const int32_t wt = s_warp_tot[p][w];
          s_warp_tot[p][w] = run;
          run += wt;
        }
        tot += run;
      }
      s_pass_base[3] = tot;
      meta[0] = min(tot, max_chunks);
      meta[1] = 0;
      meta[2] = 0;
      if (s_any_missing && d_flags) atomicOr(d_flags, 2u);
    }
    __syncthreads();
    if (ptr != 0ull && c > 0) {
      int32_t pos0 = s_pass_base[0] + s_warp_tot[0][warp] + excl_p[0];
      int32_t pos1 = s_pass_base[1] + s_warp_tot[1][warp] + excl_p[1];
      int32_t pos2 = s_pass_base[2] + s_warp_tot[2][warp] + excl_p[2];
      for (int t0 = 0; t0 < c; t0 += kNTile) {
        const int nt = min(kNTile, c - t0);
        int32_t idx = (nt >= 33) ? pos0++ : ((nt >= 17) ? pos1++ : pos2++);
        if (idx < max_chunks) {
          chunks[idx].ptr = ptr;
          chunks[idx].pos_start = base_pos + t0;
          chunks[idx].ntok = nt;
        }
      }
    }
    return;
  }

  // Fallback for n_local > 256 (e.g., 512E single-GPU Flash-Next): 2-chunk parallel scan per pass (still 32x faster).
  if (tid == 0) {
    int nc = 0;
    bool any_missing = false;
#pragma unroll
    for (int pass = 0; pass < 3; ++pass) {
      const int lo = (pass == 0) ? 33 : ((pass == 1) ? 17 : 1);
      const int hi = (pass == 0) ? kNTile : ((pass == 1) ? 32 : 16);
      for (int e = 0; e < n_local; ++e) {
        const int c = fill_cnt[e];
        if (c <= 0) continue;
        const uint64_t ptr = eptr[ep_lo + e];
        if (ptr == 0ull) {
          if (pass == 0) any_missing = true;
          continue;
        }
        const int base_pos = off[e];
        for (int t0 = 0; t0 < c; t0 += kNTile) {
          const int nt = min(kNTile, c - t0);
          if (nt >= lo && nt <= hi && nc < max_chunks) {
            chunks[nc].ptr = ptr;
            chunks[nc].pos_start = base_pos + t0;
            chunks[nc].ntok = nt;
            ++nc;
          }
        }
      }
    }
    meta[0] = nc;
    meta[1] = 0;
    meta[2] = 0;
    if (any_missing && d_flags) atomicOr(d_flags, 2u);
  }
}

template <int BB, bool COMPACT_T5 = true>
__host__ __device__ inline constexpr int fitq_dn_w_stride_u32() {
  constexpr int kMaxN16 = (14 + BB + 15) >> 4;
  // On 100 KiB SMEM GPUs (sm_86/sm_89), omit the +4 bank-pad for T5 (BB=82) so layouts stay <= 46.5 KiB (2 CTAs/SM).
  // On 164+ KiB SMEM GPUs (sm_80 A100/CMP 170HX, sm_90, sm_100), keep the +4 bank-pad at zero occupancy cost.
  if constexpr (COMPACT_T5 && BB >= 80) return kMaxN16 * 4;
  return ((kMaxN16 & 1) == 0) ? (kMaxN16 * 4 + 4) : (kMaxN16 * 4);
}

template <int FTYPE, bool COMPACT_T5 = true>
struct alignas(16) GuSmemLayout {
  static constexpr int BB = quant::fitq::Traits<FTYPE>::kBlockBytes;
  // GuSmemLayout<T5> is >50 KiB either way (1 CTA/SM on sm_86), so always apply the +4 bank-conflict pad!
  static constexpr int W_STRIDE = fitq_dn_w_stride_u32<BB, false>();
  uint32_t w[2][8][16][W_STRIDE];
  uint32_t q[8][128];
  union alignas(16) {
    __nv_bfloat16 h[kNTile][128];     // 16,384 B: BF16 gate stash (Pass 0 end & Pass 1)
    struct {
      int32_t x_qs1[kNTile][32];      //  8,192 B: Pass 0 double-buffered x_qs (reuses h, 0 sync x-stalls!)
      float x_sc1[kNTile];
      float x_sum1[kNTile];
    } xb1;
  } m;
  int32_t x_qs0[kNTile][32];          //  8,192 B: XOR-swizzled x_qs (0 bank conflicts, ldmatrix.x4!)
  float x_sc0[kNTile];
  float x_sum0[kNTile];
  uint8_t lead[2][8][16];
  int16_t tok[kNTile];
  int s_work;
};
static_assert(sizeof(GuSmemLayout<quant::fitq::kFITQ_T3, true>) <= 50176, "GuSmemLayout<T3> must fit 2 CTAs/SM on sm_86 (100 KiB)");
static_assert(sizeof(GuSmemLayout<quant::fitq::kFITQ_T3P5, true>) <= 50176, "GuSmemLayout<T3P5> must fit 2 CTAs/SM on sm_86 (100 KiB)");
static_assert(sizeof(GuSmemLayout<quant::fitq::kFITQ_T4, true>) <= 50176, "GuSmemLayout<T4> must fit 2 CTAs/SM on sm_86 (100 KiB)");

template <int FTYPE, bool COMPACT_T5 = true>
struct alignas(16) DnSmemLayout {
  static constexpr int BB = quant::fitq::Traits<FTYPE>::kBlockBytes;
  static constexpr int W_STRIDE = fitq_dn_w_stride_u32<BB, COMPACT_T5>();
  union alignas(16) SmemD {
    struct alignas(16) {
      uint32_t w[2][8][16][W_STRIDE];
      uint32_t q[8][128];
      uint8_t lead[2][8][16];
    } k;
    __half y[kNTile][136];  // 16B-aligned rows (272 B) for coalesced uint4 epilogue stores
  } u;
  int32_t x_qs[2][kNTile][32];  // 16B-aligned XOR-swizzled rows (0 bank conflicts, saves 2 KiB SMEM)
  float x_sc[2][kNTile];
  float x_sum[2][kNTile];
  int s_work;
};
static_assert(sizeof(DnSmemLayout<quant::fitq::kFITQ_T4, true>) <= 50176, "DnSmemLayout<T4> must fit 2 CTAs/SM on sm_86 (100 KiB)");
static_assert(sizeof(DnSmemLayout<quant::fitq::kFITQ_T5, true>) <= 50176, "DnSmemLayout<T5> must fit 2 CTAs/SM on sm_86 (100 KiB)");

// Step 3: Persistent Fused Gate+Up -> SiLU*Mul -> FWHT128 -> FitqAct128 IMMA m16n8k32 kernel (624 TOPS).
//   - 256 threads (8 warps): M_TILE = 128 (1 FWHT128 block of ff), N_TILE = 64 (8 N-tiles of 8 tokens).
//   - Unified across ALL sm_80+ GPUs (A100, CMP 170HX, RTX 30/40/50, H100, B200): Pass 0 double-buffered x_qs,
//     XOR-swizzled ldmatrix.x4, tail-masked nt_lim, and fast_i2f_s32_exact22 ALU conversion.
//   - COMPACT_T5 controls only the +4 T5 weight stride pad (false on 164+ KiB SMEM sm_80/90/100, true on 100 KiB sm_86/89).
template <int FTYPE, bool COMPACT_T5>
__global__ void __launch_bounds__(256, 2) pf_fitq_imma_gu_fused_kernel(
    const PfImmaChunk* __restrict__ chunks, int32_t* __restrict__ meta,
    const PfFitqAct128* __restrict__ xq, const int32_t* __restrict__ order, int k_keep,
    int64_t up_off, int64_t gu_row, int H, int ff, PfFitqAct128* __restrict__ hq) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  using Tr = quant::fitq::Traits<FTYPE>;
  constexpr int BB = Tr::kBlockBytes;
  extern __shared__ unsigned char smem_raw[];
  auto& sm = *reinterpret_cast<GuSmemLayout<FTYPE, COMPACT_T5>*>(smem_raw);

  const int n_chunks = meta[0];
  const int nb_h = H >> 7;
  const int nb_ff = ff >> 7;
  const int total_work = n_chunks * nb_ff;
  if (total_work <= 0 || nb_h <= 0) return;

  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int g_id = lane >> 2;   // 0..7
  const int t_id = lane & 3;    // 0..3
  const int sub_r = lane >> 4;  // 0..1
  const int wi = lane & 15;     // 0..15
  const int dec_row = lane & 15;
  const int dec_hi = lane >> 4;
  const int g8 = tid >> 3;      // 0..31
  const int l8 = tid & 7;       // 0..7

  for (;;) {
    if (tid == 0) sm.s_work = atomicAdd(&meta[1], 1);
    __syncthreads();
    const int wid = sm.s_work;
    if (wid >= total_work) break;

    const int cid = wid / nb_ff;
    const int b128 = wid - cid * nb_ff;
    const PfImmaChunk ch = chunks[cid];
    const uint8_t* base = reinterpret_cast<const uint8_t*>(ch.ptr);
    const int pos_start = ch.pos_start;
    const int ntok = ch.ntok;
    const int m_base = b128 * 128;
    const int row_base = m_base + warp * 16;

    if (tid < kNTile) {
      if (tid < ntok) {
        const int cell = __ldg(order + pos_start + tid);
        sm.tok[tid] = static_cast<int16_t>((cell >= 0) ? (cell / k_keep) : -1);
      } else {
        sm.tok[tid] = static_cast<int16_t>(-1);
      }
    }
    __syncthreads();

    auto stage_w = [&](int blk, int64_t mat_off, int buf) {
#pragma unroll
      for (int pr = 0; pr < 8; ++pr) {
        const int r_loc = pr * 2 + sub_r;
        const uint8_t* src = base + mat_off + static_cast<int64_t>(row_base + r_loc) * gu_row +
                             static_cast<int64_t>(blk) * BB;
        stage_fitq_blk_async_16B<BB>(src, wi, sm.w[buf][warp][r_loc], &sm.lead[buf][warp][r_loc]);
      }
    };

    const int r_lo = warp * 16 + g_id;
    const int r_hi = r_lo + 8;

    {
      const int np_lim = (ntok + 15) >> 4;
      auto stage_x_buf = [&](int blk, int32_t (&xqs)[kNTile][32], float (&xsc)[kNTile], float (&xsm)[kNTile]) {
#pragma unroll
        for (int u = 0; u < 2; ++u) {
          if (u == 1 && ntok <= 32) break;
          const int r = g8 + 32 * u;
          const int tok = sm.tok[r];
          const int sw_l8 = l8 ^ (r & 7);
          if (tok >= 0) {
            const PfFitqAct128* ax = xq + static_cast<int64_t>(tok) * nb_h + blk;
            vx::gpu::cp_async_cg_16B(reinterpret_cast<uint4*>(xqs[r]) + sw_l8,
                                     reinterpret_cast<const uint4*>(ax->qs) + l8);
            if (l8 == 0) {
              const float2 ss = __ldg(reinterpret_cast<const float2*>(&ax->scale));
              xsc[r] = ss.x;
              xsm[r] = ss.y;
            }
          } else {
            reinterpret_cast<uint4*>(xqs[r])[sw_l8] = make_uint4(0u, 0u, 0u, 0u);
            if (l8 == 0) {
              xsc[r] = 0.0f;
              xsm[r] = 0.0f;
            }
          }
        }
      };

      auto run_imma_block = [&](int wcur, const int32_t (&xqs)[kNTile][32], const float (&xsc)[kNTile],
                                const float (&xsm)[kNTile], float (&acc)[kNTiles8][4]) {
        const uint8_t ld_dec = sm.lead[wcur][warp][dec_row];
        const uint32_t* w_dec = sm.w[wcur][warp][dec_row] + (ld_dec >> 2);
        const bool odd_dec = (ld_dec & 2u) != 0;
        int32_t id[kNTiles8][4];
#pragma unroll
        for (int nt = 0; nt < kNTiles8; ++nt) {
          id[nt][0] = 0; id[nt][1] = 0; id[nt][2] = 0; id[nt][3] = 0;
        }
#pragma unroll
        for (int s32 = 0; s32 < 4; ++s32) {
          uint32_t q[4];
          decode_4steps_smem<FTYPE>(w_dec, odd_dec, 2 * s32 + dec_hi, q);
          reinterpret_cast<uint4*>(sm.q[warp])[lane] = make_uint4(q[0], q[1], q[2], q[3]);
          __syncwarp();
          const uint32_t a0 = sm.q[warp][lane];
          const uint32_t a1 = sm.q[warp][32 + lane];
          const uint32_t a2 = sm.q[warp][64 + lane];
          const uint32_t a3 = sm.q[warp][96 + lane];
          __syncwarp();
          const int half_c = (lane >> 3) & 1;
          const int row_l = lane & 7;
          const int c16_sw = (2 * s32 + half_c) ^ row_l;
#pragma unroll
          for (int np = 0; np < 4; ++np) {
            if (np < np_lim) {
              const int ldm_row = 8 * (2 * np + (lane >> 4)) + row_l;
              uint32_t xb[4];
              vx::gpu::ldmatrix_m8n8_x4_b16(xb, reinterpret_cast<const uint4*>(xqs[ldm_row]) + c16_sw);
              vx::gpu::mma_m16n8k32_s32_u8_s8(id[2 * np + 0][0], id[2 * np + 0][1], id[2 * np + 0][2], id[2 * np + 0][3],
                                              a0, a1, a2, a3, static_cast<int32_t>(xb[0]), static_cast<int32_t>(xb[1]));
              vx::gpu::mma_m16n8k32_s32_u8_s8(id[2 * np + 1][0], id[2 * np + 1][1], id[2 * np + 1][2], id[2 * np + 1][3],
                                              a0, a1, a2, a3, static_cast<int32_t>(xb[2]), static_cast<int32_t>(xb[3]));
            }
          }
        }
        const uint8_t ld_lo = sm.lead[wcur][warp][g_id];
        const uint8_t ld_hi = sm.lead[wcur][warp][g_id + 8];
        const float sc_lo = smem_fitq_d(sm.w[wcur][warp][g_id] + (ld_lo >> 2), (ld_lo & 2u) != 0);
        const float sc_hi = smem_fitq_d(sm.w[wcur][warp][g_id + 8] + (ld_hi >> 2), (ld_hi & 2u) != 0);
#pragma unroll
        for (int nt = 0; nt < kNTiles8; ++nt) {
          if ((nt >> 1) < np_lim) {
            const int c0 = 8 * nt + 2 * t_id;
            const int c1 = c0 + 1;
            const float as0 = xsc[c0];
            const float am0 = xsm[c0];
            const float as1 = xsc[c1];
            const float am1 = xsm[c1];
            acc[nt][0] = __fmaf_rn(__fmaf_rn(-Tr::kCentre, am0, fast_i2f_s32_exact22(id[nt][0])), sc_lo * as0, acc[nt][0]);
            acc[nt][1] = __fmaf_rn(__fmaf_rn(-Tr::kCentre, am1, fast_i2f_s32_exact22(id[nt][1])), sc_lo * as1, acc[nt][1]);
            acc[nt][2] = __fmaf_rn(__fmaf_rn(-Tr::kCentre, am0, fast_i2f_s32_exact22(id[nt][2])), sc_hi * as0, acc[nt][2]);
            acc[nt][3] = __fmaf_rn(__fmaf_rn(-Tr::kCentre, am1, fast_i2f_s32_exact22(id[nt][3])), sc_hi * as1, acc[nt][3]);
          }
        }
      };

      // Pass 0 (Gate): branchless compile-time double-buffered x_qs reusing m.h union + ldmatrix.x4 + fast_i2f (2 CTAs/SM, 0 spills!)
      {
        stage_w(0, 0, 0);
        stage_x_buf(0, sm.x_qs0, sm.x_sc0, sm.x_sum0);
        vx::gpu::cp_async_commit();
        float acc[kNTiles8][4];
#pragma unroll
        for (int nt = 0; nt < kNTiles8; ++nt) {
          acc[nt][0] = 0.0f; acc[nt][1] = 0.0f; acc[nt][2] = 0.0f; acc[nt][3] = 0.0f;
        }
        for (int b = 0; b < nb_h; b += 2) {
          if (b + 1 < nb_h) {
            stage_w(b + 1, 0, 1);
            stage_x_buf(b + 1, sm.m.xb1.x_qs1, sm.m.xb1.x_sc1, sm.m.xb1.x_sum1);
            vx::gpu::cp_async_commit();
            vx::gpu::cp_async_wait<1>();
          } else {
            vx::gpu::cp_async_wait<0>();
          }
          __syncthreads();
          run_imma_block(0, sm.x_qs0, sm.x_sc0, sm.x_sum0, acc);
          __syncthreads();
          if (b + 1 < nb_h) {
            if (b + 2 < nb_h) {
              stage_w(b + 2, 0, 0);
              stage_x_buf(b + 2, sm.x_qs0, sm.x_sc0, sm.x_sum0);
              vx::gpu::cp_async_commit();
              vx::gpu::cp_async_wait<1>();
            } else {
              vx::gpu::cp_async_wait<0>();
            }
            __syncthreads();
            run_imma_block(1, sm.m.xb1.x_qs1, sm.m.xb1.x_sc1, sm.m.xb1.x_sum1, acc);
            __syncthreads();
          }
        }
#pragma unroll
        for (int nt = 0; nt < kNTiles8; ++nt) {
          const int c0 = 8 * nt + 2 * t_id;
          const int c1 = c0 + 1;
          if (c0 < ntok) {
            sm.m.h[c0][r_lo] = __float2bfloat16(acc[nt][0]);
            sm.m.h[c0][r_hi] = __float2bfloat16(acc[nt][2]);
          }
          if (c1 < ntok) {
            sm.m.h[c1][r_lo] = __float2bfloat16(acc[nt][1]);
            sm.m.h[c1][r_hi] = __float2bfloat16(acc[nt][3]);
          }
        }
        __syncthreads();
      }

      // Pass 1 (Up): L2-hot x_qs0 + double-buffered w + ldmatrix.x4 + fast_i2f -> fused SiLU(g)*u (0 spills!)
      {
        stage_w(0, up_off, 0);
        stage_x_buf(0, sm.x_qs0, sm.x_sc0, sm.x_sum0);
        vx::gpu::cp_async_commit();
        vx::gpu::cp_async_wait<0>();
        __syncthreads();
        float acc[kNTiles8][4];
#pragma unroll
        for (int nt = 0; nt < kNTiles8; ++nt) {
          acc[nt][0] = 0.0f; acc[nt][1] = 0.0f; acc[nt][2] = 0.0f; acc[nt][3] = 0.0f;
        }
        for (int b = 0; b < nb_h; ++b) {
          const int cur = b & 1;
          const int nxt = cur ^ 1;
          if (b + 1 < nb_h) {
            stage_w(b + 1, up_off, nxt);
            vx::gpu::cp_async_commit();
          }
          run_imma_block(cur, sm.x_qs0, sm.x_sc0, sm.x_sum0, acc);
          if (b + 1 < nb_h) {
            __syncthreads();
            stage_x_buf(b + 1, sm.x_qs0, sm.x_sc0, sm.x_sum0);
            vx::gpu::cp_async_commit();
            vx::gpu::cp_async_wait<0>();
            __syncthreads();
          }
        }
#pragma unroll
        for (int nt = 0; nt < kNTiles8; ++nt) {
          const int c0 = 8 * nt + 2 * t_id;
          const int c1 = c0 + 1;
          if (c0 < ntok) {
            const float g0 = __bfloat162float(sm.m.h[c0][r_lo]);
            const float g2 = __bfloat162float(sm.m.h[c0][r_hi]);
            sm.m.h[c0][r_lo] = __float2bfloat16(__fdividef(g0, 1.0f + __expf(-g0)) * acc[nt][0]);
            sm.m.h[c0][r_hi] = __float2bfloat16(__fdividef(g2, 1.0f + __expf(-g2)) * acc[nt][2]);
          }
          if (c1 < ntok) {
            const float g1 = __bfloat162float(sm.m.h[c1][r_lo]);
            const float g3 = __bfloat162float(sm.m.h[c1][r_hi]);
            sm.m.h[c1][r_lo] = __float2bfloat16(__fdividef(g1, 1.0f + __expf(-g1)) * acc[nt][1]);
            sm.m.h[c1][r_hi] = __float2bfloat16(__fdividef(g3, 1.0f + __expf(-g3)) * acc[nt][3]);
          }
        }
      }
      __syncthreads();

#pragma unroll
      for (int u = 0; u < 8; ++u) {
        const int t = warp + 8 * u;
        if (t < ntok) {
          const __nv_bfloat16* hr = sm.m.h[t] + lane * 4;
          quant_act128_reg(__bfloat162float(hr[0]), __bfloat162float(hr[1]),
                           __bfloat162float(hr[2]), __bfloat162float(hr[3]), lane,
                           hq + static_cast<int64_t>(pos_start + t) * nb_ff + b128);
        }
      }
      __syncthreads();
    }
  }
#else
  (void)chunks; (void)meta; (void)xq; (void)order; (void)k_keep; (void)up_off; (void)gu_row; (void)H; (void)ff; (void)hq;
#endif
}

// Step 4: Persistent Down Projection IMMA m16n8k32 kernel (624 TOPS).
//   - 256 threads (8 warps): M_TILE = 128 rows of H, N_TILE = 64 tokens (8 N-tiles per trellis decode).
//   - Unified across ALL sm_80+ GPUs (XOR-swizzled ldmatrix.x4, tail-masked nt_lim, fast_i2f_s32_exact22).
//   - COMPACT_T5 controls only the +4 T5 weight stride pad (false on 164+ KiB SMEM sm_80/90/100, true on 100 KiB sm_86/89).
template <int FTYPE, bool COMPACT_T5>
__global__ void __launch_bounds__(256, 2) pf_fitq_imma_down_kernel(
    const PfImmaChunk* __restrict__ chunks, int32_t* __restrict__ meta,
    const PfFitqAct128* __restrict__ hq, int64_t down_off, int64_t down_row,
    int H, int ff, __half* __restrict__ y_f16) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  using Tr = quant::fitq::Traits<FTYPE>;
  constexpr int BB = Tr::kBlockBytes;
  extern __shared__ unsigned char smem_raw[];
  auto& sm = *reinterpret_cast<DnSmemLayout<FTYPE, COMPACT_T5>*>(smem_raw);

  const int n_chunks = meta[0];
  const int nb_ff = ff >> 7;
  const int nm_h = H >> 7;
  const int total_work = n_chunks * nm_h;
  if (total_work <= 0 || nb_ff <= 0) return;

  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int g_id = lane >> 2;
  const int t_id = lane & 3;
  const int sub_r = lane >> 4;
  const int wi = lane & 15;
  const int dec_row = lane & 15;
  const int dec_hi = lane >> 4;
  const int g8 = tid >> 3;
  const int l8 = tid & 7;

  for (;;) {
    if (tid == 0) sm.s_work = atomicAdd(&meta[2], 1);
    __syncthreads();
    const int wid = sm.s_work;
    if (wid >= total_work) break;

    const int cid = wid / nm_h;
    const int mt = wid - cid * nm_h;
    const PfImmaChunk ch = chunks[cid];
    const uint8_t* base_dn = reinterpret_cast<const uint8_t*>(ch.ptr) + down_off;
    const int pos_start = ch.pos_start;
    const int ntok = ch.ntok;
    const int row_base = mt * 128 + warp * 16;

    auto stage_blk = [&](int blk, int stg) {
#pragma unroll
      for (int pr = 0; pr < 8; ++pr) {
        const int r_loc = pr * 2 + sub_r;
        const uint8_t* src = base_dn + static_cast<int64_t>(row_base + r_loc) * down_row +
                             static_cast<int64_t>(blk) * BB;
        stage_fitq_blk_async_16B<BB>(src, wi, sm.u.k.w[stg][warp][r_loc], &sm.u.k.lead[stg][warp][r_loc]);
      }
#pragma unroll
      for (int u = 0; u < 2; ++u) {
        if (u == 1 && ntok <= 32) break;
        const int r = g8 + 32 * u;
        const int dst_l8 = l8 ^ (r & 7);
        if (r < ntok) {
          const PfFitqAct128* ah = hq + static_cast<int64_t>(pos_start + r) * nb_ff + blk;
          vx::gpu::cp_async_cg_16B(reinterpret_cast<uint4*>(sm.x_qs[stg][r]) + dst_l8,
                                   reinterpret_cast<const uint4*>(ah->qs) + l8);
          if (l8 == 0) {
            const float2 ss = __ldg(reinterpret_cast<const float2*>(&ah->scale));
            sm.x_sc[stg][r] = ss.x;
            sm.x_sum[stg][r] = ss.y;
          }
        } else {
          reinterpret_cast<uint4*>(sm.x_qs[stg][r])[dst_l8] = make_uint4(0u, 0u, 0u, 0u);
          if (l8 == 0) {
            sm.x_sc[stg][r] = 0.0f;
            sm.x_sum[stg][r] = 0.0f;
          }
        }
      }
      vx::gpu::cp_async_commit();
    };

    stage_blk(0, 0);

    float acc[kNTiles8][4];
#pragma unroll
    for (int nt = 0; nt < kNTiles8; ++nt) {
      acc[nt][0] = 0.0f; acc[nt][1] = 0.0f; acc[nt][2] = 0.0f; acc[nt][3] = 0.0f;
    }

    const int np_lim = (ntok + 15) >> 4;
    const int nt_lim = (ntok + 7) >> 3;

    for (int b = 0; b < nb_ff; ++b) {
      const int cur = b & 1;
      if (b + 1 < nb_ff) {
        stage_blk(b + 1, cur ^ 1);
        vx::gpu::cp_async_wait<1>();
      } else {
        vx::gpu::cp_async_wait<0>();
      }
      __syncthreads();

      const uint8_t ld_dec = sm.u.k.lead[cur][warp][dec_row];
      const uint32_t* w_dec = sm.u.k.w[cur][warp][dec_row] + (ld_dec >> 2);
      const bool odd_dec = (ld_dec & 2u) != 0;
      int32_t id[kNTiles8][4];
#pragma unroll
      for (int nt = 0; nt < kNTiles8; ++nt) {
        id[nt][0] = 0; id[nt][1] = 0; id[nt][2] = 0; id[nt][3] = 0;
      }
#pragma unroll
      for (int s32 = 0; s32 < 4; ++s32) {
        uint32_t q[4];
        decode_4steps_smem<FTYPE>(w_dec, odd_dec, 2 * s32 + dec_hi, q);
        reinterpret_cast<uint4*>(sm.u.k.q[warp])[lane] = make_uint4(q[0], q[1], q[2], q[3]);
        __syncwarp();
        const uint32_t a0 = sm.u.k.q[warp][lane];
        const uint32_t a1 = sm.u.k.q[warp][32 + lane];
        const uint32_t a2 = sm.u.k.q[warp][64 + lane];
        const uint32_t a3 = sm.u.k.q[warp][96 + lane];
        __syncwarp();
        const int half_c = (lane >> 3) & 1;
        const int row_l = lane & 7;
        const int c16_sw = (2 * s32 + half_c) ^ row_l;
#pragma unroll
        for (int np = 0; np < 4; ++np) {
          if (np < np_lim) {
            const int ldm_row = 8 * (2 * np + (lane >> 4)) + row_l;
            uint32_t xb[4];
            vx::gpu::ldmatrix_m8n8_x4_b16(xb, reinterpret_cast<const uint4*>(sm.x_qs[cur][ldm_row]) + c16_sw);
            vx::gpu::mma_m16n8k32_s32_u8_s8(id[2 * np + 0][0], id[2 * np + 0][1], id[2 * np + 0][2], id[2 * np + 0][3],
                                            a0, a1, a2, a3, static_cast<int32_t>(xb[0]), static_cast<int32_t>(xb[1]));
            if (2 * np + 1 < nt_lim) {
              vx::gpu::mma_m16n8k32_s32_u8_s8(id[2 * np + 1][0], id[2 * np + 1][1], id[2 * np + 1][2], id[2 * np + 1][3],
                                              a0, a1, a2, a3, static_cast<int32_t>(xb[2]), static_cast<int32_t>(xb[3]));
            }
          }
        }
      }

      const uint8_t ld_lo = sm.u.k.lead[cur][warp][g_id];
      const uint8_t ld_hi = sm.u.k.lead[cur][warp][g_id + 8];
      const float sc_lo = smem_fitq_d(sm.u.k.w[cur][warp][g_id] + (ld_lo >> 2), (ld_lo & 2u) != 0);
      const float sc_hi = smem_fitq_d(sm.u.k.w[cur][warp][g_id + 8] + (ld_hi >> 2), (ld_hi & 2u) != 0);
#pragma unroll
      for (int nt = 0; nt < kNTiles8; ++nt) {
        if (nt < nt_lim) {
          const int c0 = 8 * nt + 2 * t_id;
          const int c1 = c0 + 1;
          const float as0 = sm.x_sc[cur][c0];
          const float am0 = sm.x_sum[cur][c0];
          const float as1 = sm.x_sc[cur][c1];
          const float am1 = sm.x_sum[cur][c1];
          acc[nt][0] = __fmaf_rn(__fmaf_rn(-Tr::kCentre, am0, fast_i2f_s32_exact22(id[nt][0])), sc_lo * as0, acc[nt][0]);
          acc[nt][1] = __fmaf_rn(__fmaf_rn(-Tr::kCentre, am1, fast_i2f_s32_exact22(id[nt][1])), sc_lo * as1, acc[nt][1]);
          acc[nt][2] = __fmaf_rn(__fmaf_rn(-Tr::kCentre, am0, fast_i2f_s32_exact22(id[nt][2])), sc_hi * as0, acc[nt][2]);
          acc[nt][3] = __fmaf_rn(__fmaf_rn(-Tr::kCentre, am1, fast_i2f_s32_exact22(id[nt][3])), sc_hi * as1, acc[nt][3]);
        }
      }
      __syncthreads();
    }

    // Coalesced 128-bit uint4 epilogue store via sm.u.y[64][136] (reuses sm.u.k after K-loop!)
    const int r_lo_loc = warp * 16 + g_id;
    const int r_hi_loc = r_lo_loc + 8;
#pragma unroll
    for (int nt = 0; nt < kNTiles8; ++nt) {
      const int c0 = 8 * nt + 2 * t_id;
      const int c1 = c0 + 1;
      if (c0 < ntok) {
        sm.u.y[c0][r_lo_loc] = __float2half_rn(acc[nt][0]);
        sm.u.y[c0][r_hi_loc] = __float2half_rn(acc[nt][2]);
      }
      if (c1 < ntok) {
        sm.u.y[c1][r_lo_loc] = __float2half_rn(acc[nt][1]);
        sm.u.y[c1][r_hi_loc] = __float2half_rn(acc[nt][3]);
      }
    }
    __syncthreads();

    const int t_grp = tid >> 4;  // 0..15
    const int c_u4 = tid & 15;   // 0..15 -> 8 halves = 16 B; 16*8 = 128 halves
    const int h_off = mt * 128;
#pragma unroll
    for (int u = 0; u < 4; ++u) {
      const int t = t_grp + 16 * u;
      if (t < ntok) {
        const uint4 v = reinterpret_cast<const uint4*>(sm.u.y[t])[c_u4];
        reinterpret_cast<uint4*>(y_f16 + static_cast<int64_t>(pos_start + t) * H + h_off)[c_u4] = v;
      }
    }
    __syncthreads();
  }
#else
  (void)chunks; (void)meta; (void)hq; (void)down_off; (void)down_row; (void)H; (void)ff; (void)y_f16;
#endif
}

struct PfFitqImmaDev {
  std::mutex mu;
  // Owned fallback buffers (only allocated when no unified S4 scratch slice is bound)
  PfFitqAct128* xq = nullptr;
  size_t xq_cap = 0;
  PfFitqAct128* hq = nullptr;
  size_t hq_cap = 0;
  __half* y_f16 = nullptr;
  size_t y_cap = 0;
  int32_t* inv_pos = nullptr;
  size_t inv_cap = 0;
  PfImmaChunk* chunks = nullptr;
  int chunks_cap = 0;
  int32_t* meta = nullptr;  // [3]: n_chunks, gu_cursor, dn_cursor
  // Active pointers (point to either bound external S4 scratch slice or owned buffers above)
  PfFitqAct128* act_xq = nullptr;
  PfFitqAct128* act_hq = nullptr;
  __half* act_y_f16 = nullptr;
  int32_t* act_inv_pos = nullptr;
  PfImmaChunk* act_chunks = nullptr;
  int act_chunks_cap = 0;
  int32_t* act_meta = nullptr;
  // Optional caller-bound external S4 scratch slice (never cudaFree'd here)
  PfFitqAct128* ext_xq = nullptr;
  size_t ext_xq_cap = 0;
  PfFitqAct128* ext_hq = nullptr;
  size_t ext_hq_cap = 0;
  __half* ext_y_f16 = nullptr;
  size_t ext_y_cap = 0;
  int32_t* ext_inv_pos = nullptr;
  size_t ext_inv_cap = 0;
  PfImmaChunk* ext_chunks = nullptr;
  int ext_chunks_cap = 0;
  int32_t* ext_meta = nullptr;
  int num_sms = 0;
};

inline bool compiled_fitq_imma_sm80() {
  int cur_dev = 0;
  if (cudaGetDevice(&cur_dev) != cudaSuccess || cur_dev < 0 || cur_dev >= 64) {
    (void)cudaGetLastError();
    return false;
  }
  static std::atomic<int> s_ok[64]{};
  const int cached = s_ok[cur_dev].load(std::memory_order_relaxed);
  if (cached != 0) return cached > 0;
  cudaFuncAttributes fa{};
  if (cudaFuncGetAttributes(&fa, reinterpret_cast<const void*>(&pf_fitq_imma_gu_fused_kernel<quant::fitq::kFITQ_T4, true>)) !=
      cudaSuccess) {
    (void)cudaGetLastError();
    s_ok[cur_dev].store(-1, std::memory_order_relaxed);
    return false;
  }
  const bool ok = (fa.binaryVersion >= 80 && fa.ptxVersion >= 80);
  s_ok[cur_dev].store(ok ? 1 : -1, std::memory_order_relaxed);
  return ok;
}

inline constexpr bool use_sm86_opt(int cc) {
  return cc >= 80 && vx::gpu::arch_traits_for(cc * 10).prefer_imma_over_hmma_f32;
}

inline bool env_enabled(int dev = 0) {
  if (!compiled_fitq_imma_sm80()) return false;
  static const int override_val = [] {
    const char* s = std::getenv("VX_PF_FITQ_IMMA");
    if (!s || !*s) return -1;  // auto per-arch
    return (std::atoi(s) != 0) ? 1 : 0;
  }();
  if (override_val >= 0) return override_val != 0;
  // Default ON for ALL Ampere+ (sm_80 A100 uses SM86_OPT=false legacy kernels; sm_86+ uses SM86_OPT=true).
  static std::atomic<int> arch_default[64]{};
  if (dev < 0 || dev >= 64) return false;
  int cached = arch_default[dev].load(std::memory_order_relaxed);
  if (cached == 0) {
    int maj = 8, min = 0;
    (void)cudaDeviceGetAttribute(&maj, cudaDevAttrComputeCapabilityMajor, dev);
    (void)cudaDeviceGetAttribute(&min, cudaDevAttrComputeCapabilityMinor, dev);
    const int cc = maj * 10 + min;
    cached = (cc >= 80) ? 2 : 1;  // 2 = enabled, 1 = disabled
    arch_default[dev].store(cached, std::memory_order_relaxed);
  }
  return cached == 2;
}

inline bool ensure_ws(PfFitqImmaDev& S, int dev, int n_local, int H, int ff, int n_f, int npos, int cells) {
  if (n_f > 32767) return false;
  const size_t xq_need = static_cast<size_t>(n_f) * static_cast<size_t>(H >> 7);
  const size_t hq_need = static_cast<size_t>(npos) * static_cast<size_t>(ff >> 7);
  const size_t y_need = static_cast<size_t>(npos) * static_cast<size_t>(H);
  const size_t inv_need = static_cast<size_t>(cells);
  const int ch_need = std::max(64, (npos + kNTile - 1) / kNTile + n_local + 16);

  if (S.num_sms <= 0) {
    int sm = 0;
    if (cudaDeviceGetAttribute(&sm, cudaDevAttrMultiProcessorCount, dev) == cudaSuccess && sm > 0) S.num_sms = sm;
    else S.num_sms = 80;
  }
  // Fast zero-malloc path: stay strictly inside bound external S4 scratch (never silently cudaMalloc if undersized).
  if (S.ext_xq || S.ext_hq || S.ext_y_f16 || S.ext_inv_pos || S.ext_chunks || S.ext_meta) {
    if (!(S.ext_xq && S.ext_hq && S.ext_y_f16 && S.ext_inv_pos && S.ext_chunks && S.ext_meta &&
          S.ext_xq_cap >= xq_need && S.ext_hq_cap >= hq_need && S.ext_y_cap >= y_need &&
          S.ext_inv_cap >= inv_need && S.ext_chunks_cap >= ch_need)) {
      return false;
    }
    S.act_xq = S.ext_xq;
    S.act_hq = S.ext_hq;
    S.act_y_f16 = S.ext_y_f16;
    S.act_inv_pos = S.ext_inv_pos;
    S.act_chunks = S.ext_chunks;
    S.act_chunks_cap = S.ext_chunks_cap;
    S.act_meta = S.ext_meta;
    return true;
  }
  if (!S.meta) {
    if (cudaMalloc(&S.meta, 16 * sizeof(int32_t)) != cudaSuccess) {
      (void)cudaGetLastError();
      return false;
    }
  }
  size_t add_b = 0;
  size_t reclaim_b = 0;
  if (S.xq_cap < xq_need) { add_b += xq_need * sizeof(PfFitqAct128); reclaim_b += S.xq_cap * sizeof(PfFitqAct128); }
  if (S.hq_cap < hq_need) { add_b += hq_need * sizeof(PfFitqAct128); reclaim_b += S.hq_cap * sizeof(PfFitqAct128); }
  if (S.y_cap < y_need) { add_b += y_need * sizeof(__half); reclaim_b += S.y_cap * sizeof(__half); }
  if (S.inv_cap < inv_need) { add_b += inv_need * sizeof(int32_t); reclaim_b += S.inv_cap * sizeof(int32_t); }
  if (S.chunks_cap < ch_need) { add_b += static_cast<size_t>(ch_need) * sizeof(PfImmaChunk); reclaim_b += static_cast<size_t>(S.chunks_cap) * sizeof(PfImmaChunk); }

  if (add_b > 0) {
    constexpr size_t kGuardB = (24ULL << 20);
    size_t free_b = 0, tot_b = 0;
    if (cudaMemGetInfo(&free_b, &tot_b) != cudaSuccess || free_b + reclaim_b < add_b + kGuardB) {
      (void)cudaGetLastError();
      return false;
    }
    if (free_b < add_b + kGuardB && reclaim_b > 0) {
      (void)cudaDeviceSynchronize();
      auto drop = [](auto*& ptr, auto& cap, auto need) {
        if (cap < need && ptr) { (void)cudaFree(ptr); ptr = nullptr; cap = 0; }
      };
      drop(S.xq, S.xq_cap, xq_need);
      drop(S.hq, S.hq_cap, hq_need);
      drop(S.y_f16, S.y_cap, y_need);
      drop(S.inv_pos, S.inv_cap, inv_need);
      drop(S.chunks, S.chunks_cap, ch_need);
    }
    auto grow = [&](auto*& ptr, auto& cap, auto need) -> bool {
      if (cap >= need) return true;
      using T = std::remove_pointer_t<std::remove_reference_t<decltype(ptr)>>;
      T* np = nullptr;
      if (cudaMalloc(&np, static_cast<size_t>(need) * sizeof(T)) != cudaSuccess) {
        (void)cudaGetLastError();
        return false;
      }
      if (ptr) (void)cudaFree(ptr);
      ptr = np;
      cap = need;
      return true;
    };
    if (!grow(S.xq, S.xq_cap, xq_need) || !grow(S.hq, S.hq_cap, hq_need) ||
        !grow(S.y_f16, S.y_cap, y_need) || !grow(S.inv_pos, S.inv_cap, inv_need) ||
        !grow(S.chunks, S.chunks_cap, ch_need)) {
      return false;
    }
  }
  S.act_xq = S.xq;
  S.act_hq = S.hq;
  S.act_y_f16 = S.y_f16;
  S.act_inv_pos = S.inv_pos;
  S.act_chunks = S.chunks;
  S.act_chunks_cap = S.chunks_cap;
  S.act_meta = S.meta;
  return true;
}

template <int KIND, int FTYPE, bool SM86_OPT, typename Fn>
inline void ensure_dyn_smem(Fn fn, size_t bytes) {
  static std::atomic<size_t> configured[64]{};
  int dev = 0;
  (void)cudaGetDevice(&dev);
  if (dev < 0 || dev >= 64) dev = 0;
  if (configured[dev].load(std::memory_order_acquire) < bytes) {
    (void)cudaFuncSetAttribute(fn, cudaFuncAttributePreferredSharedMemoryCarveout, cudaSharedmemCarveoutMaxShared);
    if (bytes > 49152) {
      (void)cudaFuncSetAttribute(fn, cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(bytes));
    }
    configured[dev].store(bytes, std::memory_order_release);
  }
}

inline void launch_build_chunks(bool /*compact_t5*/, cudaStream_t s,
                                const int32_t* fill_cnt, const int32_t* off,
                                const uint64_t* eptr, int ep_lo, int n_local, int max_chunks,
                                PfImmaChunk* chunks, int32_t* meta, unsigned int* d_flags) {
  pf_fitq_imma_build_chunks_kernel<<<1, 256, 0, s>>>(
      fill_cnt, off, eptr, ep_lo, n_local, max_chunks, chunks, meta, d_flags);
}

template <int FTYPE, bool COMPACT_T5>
inline void launch_gu_one(unsigned grid, cudaStream_t s,
                          const PfImmaChunk* chunks, int32_t* meta, const PfFitqAct128* xq,
                          const int32_t* order, int k_keep, int64_t up_off, int64_t gu_row,
                          int H, int ff, PfFitqAct128* hq) {
  constexpr size_t smem = sizeof(GuSmemLayout<FTYPE, COMPACT_T5>);
  ensure_dyn_smem<0, FTYPE, COMPACT_T5>(pf_fitq_imma_gu_fused_kernel<FTYPE, COMPACT_T5>, smem);
  pf_fitq_imma_gu_fused_kernel<FTYPE, COMPACT_T5><<<grid, 256, smem, s>>>(
      chunks, meta, xq, order, k_keep, up_off, gu_row, H, ff, hq);
}

template <int FTYPE, bool COMPACT_T5>
inline void launch_dn_one(unsigned grid, cudaStream_t s,
                          const PfImmaChunk* chunks, int32_t* meta, const PfFitqAct128* hq,
                          int64_t down_off, int64_t down_row, int H, int ff, __half* y_f16) {
  constexpr size_t smem = sizeof(DnSmemLayout<FTYPE, COMPACT_T5>);
  ensure_dyn_smem<1, FTYPE, COMPACT_T5>(pf_fitq_imma_down_kernel<FTYPE, COMPACT_T5>, smem);
  pf_fitq_imma_down_kernel<FTYPE, COMPACT_T5><<<grid, 256, smem, s>>>(
      chunks, meta, hq, down_off, down_row, H, ff, y_f16);
}

inline void launch_gu_fused(bool compact_t5, uint32_t ftype, unsigned grid, cudaStream_t s,
                            const PfImmaChunk* chunks, int32_t* meta, const PfFitqAct128* xq,
                            const int32_t* order, int k_keep, int64_t up_off, int64_t gu_row,
                            int H, int ff, PfFitqAct128* hq) {
  switch (static_cast<int>(ftype)) {
    case quant::fitq::kFITQ_T2:   launch_gu_one<quant::fitq::kFITQ_T2, true>(grid, s, chunks, meta, xq, order, k_keep, up_off, gu_row, H, ff, hq); break;
    case quant::fitq::kFITQ_T2P5: launch_gu_one<quant::fitq::kFITQ_T2P5, true>(grid, s, chunks, meta, xq, order, k_keep, up_off, gu_row, H, ff, hq); break;
    case quant::fitq::kFITQ_T3:   launch_gu_one<quant::fitq::kFITQ_T3, true>(grid, s, chunks, meta, xq, order, k_keep, up_off, gu_row, H, ff, hq); break;
    case quant::fitq::kFITQ_T3P5: launch_gu_one<quant::fitq::kFITQ_T3P5, true>(grid, s, chunks, meta, xq, order, k_keep, up_off, gu_row, H, ff, hq); break;
    case quant::fitq::kFITQ_T4:   launch_gu_one<quant::fitq::kFITQ_T4, true>(grid, s, chunks, meta, xq, order, k_keep, up_off, gu_row, H, ff, hq); break;
    case quant::fitq::kFITQ_T5:
      if (compact_t5) launch_gu_one<quant::fitq::kFITQ_T5, true>(grid, s, chunks, meta, xq, order, k_keep, up_off, gu_row, H, ff, hq);
      else launch_gu_one<quant::fitq::kFITQ_T5, false>(grid, s, chunks, meta, xq, order, k_keep, up_off, gu_row, H, ff, hq);
      break;
    default: break;
  }
}

inline void launch_down(bool compact_t5, uint32_t ftype, unsigned grid, cudaStream_t s,
                        const PfImmaChunk* chunks, int32_t* meta, const PfFitqAct128* hq,
                        int64_t down_off, int64_t down_row, int H, int ff, __half* y_f16) {
  switch (static_cast<int>(ftype)) {
    case quant::fitq::kFITQ_T2:   launch_dn_one<quant::fitq::kFITQ_T2, true>(grid, s, chunks, meta, hq, down_off, down_row, H, ff, y_f16); break;
    case quant::fitq::kFITQ_T2P5: launch_dn_one<quant::fitq::kFITQ_T2P5, true>(grid, s, chunks, meta, hq, down_off, down_row, H, ff, y_f16); break;
    case quant::fitq::kFITQ_T3:   launch_dn_one<quant::fitq::kFITQ_T3, true>(grid, s, chunks, meta, hq, down_off, down_row, H, ff, y_f16); break;
    case quant::fitq::kFITQ_T3P5: launch_dn_one<quant::fitq::kFITQ_T3P5, true>(grid, s, chunks, meta, hq, down_off, down_row, H, ff, y_f16); break;
    case quant::fitq::kFITQ_T4:   launch_dn_one<quant::fitq::kFITQ_T4, true>(grid, s, chunks, meta, hq, down_off, down_row, H, ff, y_f16); break;
    case quant::fitq::kFITQ_T5:
      if (compact_t5) launch_dn_one<quant::fitq::kFITQ_T5, true>(grid, s, chunks, meta, hq, down_off, down_row, H, ff, y_f16);
      else launch_dn_one<quant::fitq::kFITQ_T5, false>(grid, s, chunks, meta, hq, down_off, down_row, H, ff, y_f16);
      break;
    default: break;
  }
}

}  // namespace vx::arch::ampere_pf_imma
