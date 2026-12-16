#pragma once
// src/arch/ampere/hc_tc_ampere.cuh
// Native Ampere (sm_80 GA100: A100 40/80GB & CMP 170HX 64/80GB; sm_86 GA10x: RTX 3050..3090 Ti / A6000)
// Tensor Core decode hooks:
//   1. Native BF16 Tensor Core (mma.m16n8k16.row.col.f32.bf16.bf16.f32) 2-limb hi+lo GEMM/router kernel:
//      - Exact ~16-bit mantissa precision across full FP32 exponent range (zero amax/rescaling overhead).
//      - R=2..4: single-pass hi+lo packed into one m16n8k16 tile (cols 0..3 = hi, cols 4..7 = lo, 1 shuffle merge).
//      - R=5..16: 2-limb hi+lo reusing BF16 weight fragments in registers across all 8..16 tokens.
//      - Supports multi-segment GemvArgs (e.g. router [512/256] + shg [1]), dynamic SM-count Split-K (S=1..8)
//        sized to device_sm_count() (28 SMs RTX 3060, 70 SMs CMP 170HX SW, 108 SMs A100, 128 SMs VFI CMP 170HX),
//        and deterministic s-ordered reduction with __ldcg L2-coherent cross-CTA loads.
//      - Controlled by VX_ROUTER_BF16_TC (default 1 on sm_80+, 0 to disable).
//   2. Fused 1-launch EP-4 router top-K + Groups prep + x quantization (hc3::fused_rp_v2_kernel):
//      - Controlled by VX_P15_FUSED_RP (default 1 on sm_80+, 0 to disable; active automatically on EP <= 128 experts).

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <cstdlib>
#include <cstring>

#include "gpu/arch_policy.cuh"
#include "kern/dense_tc2_dispatch.cuh"
#include "kern/dense_ops.cuh"

namespace vx::arch::ampere {

inline int device_cc_code(int dev = -1) {
  if (dev < 0) {
    dev = 0;
    (void)cudaGetDevice(&dev);
  }
  return vx::gpu::device_arch_traits(dev).cc;
}

inline int device_sm_count(int dev = -1) {
  if (dev < 0) {
    dev = 0;
    (void)cudaGetDevice(&dev);
  }
  static std::atomic<int> s_sms[64] = {};
  if (dev >= 0 && dev < 64) {
    const int cached = s_sms[dev].load(std::memory_order_relaxed);
    if (cached > 0) return cached;
  }
  int sms = 108;
  if (cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev) != cudaSuccess || sms <= 0) {
    sms = 108;
  }
  if (dev >= 0 && dev < 64) s_sms[dev].store(sms, std::memory_order_relaxed);
  return sms;
}

// True on GA100 datacenter silicon (A100 40/80GB, CMP 170HX 64/80GB: 164 KB SMEM, full-rate FP16/BF16/INT8 TC).
inline bool is_ga100(int dev = -1) { return device_cc_code(dev) == 80; }

// True on any Ampere GPU (sm_80 GA100 or sm_86/sm_87 GeForce/Workstation targets).
inline bool is_ampere(int dev = -1) {
  const int cc = device_cc_code(dev);
  return cc == 80 || cc == 86 || cc == 87;
}

}  // namespace vx::arch::ampere

namespace vx::kern::dense::p15 {

inline bool hc_q8s_on() {
  static const int env = [] {
    const char* e = std::getenv("VX_P15_HC_Q8S");
    return (e && *e) ? (e[0] != '0' ? 1 : 0) : -1;
  }();
  if (env >= 0) return env != 0 && vx::arch::ampere::device_cc_code() >= 80;
  return vx::arch::ampere::device_cc_code() >= 80;
}

inline bool ss4_on() {
  static const int env = [] {
    const char* e = std::getenv("VX_P15_SS4");
    return (e && *e) ? (e[0] != '0' ? 1 : 0) : -1;
  }();
  if (env >= 0) return env != 0 && hc_q8s_on();
  return hc_q8s_on();
}

inline constexpr bool l1x_on() { return false; }
inline constexpr bool rtf16_on() { return false; }

inline bool fused_rp_on() {
  static const int env = [] {
    const char* e = std::getenv("VX_P15_FUSED_RP");
    return (e && *e) ? (e[0] != '0' ? 1 : 0) : -1;
  }();
  if (env >= 0) return env != 0;
  return vx::arch::ampere::device_cc_code() >= 80;
}

inline constexpr int kQ8sDownRowBytes = 40 * 272;
inline constexpr int kQ8sUpRowBytes = 352;
inline constexpr int q8s_down_row_bytes(int K) { return (K / 256) * 272; }
inline constexpr int q8s_up_row_bytes(int K) {
  return (K == 256) ? 272 : (((K + (K / 32) * 2) + 15) & ~15);
}
inline constexpr int kQ8sSlots = kTc2Slots;  // 6 multi-stream slots

inline void pack_q8_to_q8s_down(const uint8_t* q8, uint8_t* q8s, int M, int K) {
  const int nsb = K / 256;
  const size_t rb = static_cast<size_t>(nsb) * 272;
  for (int r = 0; r < M; ++r) {
    const uint8_t* srow = q8 + static_cast<size_t>(r) * rb;
    uint8_t* drow = q8s + static_cast<size_t>(r) * rb;
    for (int sb = 0; sb < nsb; ++sb) {
      const uint8_t* sp = srow + static_cast<size_t>(sb) * 272;
      uint8_t* dp = drow + static_cast<size_t>(sb) * 272;
      for (int b = 0; b < 8; ++b) {
        const uint8_t* blk = sp + b * 34;
        std::memcpy(dp + 256 + b * 2, blk, 2);
        std::memcpy(dp + b * 32, blk + 2, 32);
      }
    }
  }
}

inline void pack_q8_to_q8s_up(const uint8_t* q8, uint8_t* q8s, int M, int K) {
  const int nb = K / 32;
  const size_t srb = static_cast<size_t>(nb) * 34;
  const size_t drb = static_cast<size_t>(q8s_up_row_bytes(K));
  for (int r = 0; r < M; ++r) {
    const uint8_t* sp = q8 + static_cast<size_t>(r) * srb;
    uint8_t* dp = q8s + static_cast<size_t>(r) * drb;
    for (int b = 0; b < nb; ++b) {
      const uint8_t* blk = sp + b * 34;
      std::memcpy(dp + static_cast<size_t>(K) + b * 2, blk, 2);
      std::memcpy(dp + b * 32, blk + 2, 32);
    }
    if (drb > srb) std::memset(dp + srb, 0, drb - srb);
  }
}

// =================================================================================================
// Native Ampere (sm_80+) 16B-Aligned Split-Q8_0 (Q8S) Fused Hyper-Connections (HC=4, H=2048/2560)
//   - R=1:     Zero-Split-K, zero-atomic full-warp 256B coalesced down + up_mix (rel-L2 ~5e-7, 0 spill).
//   - R=2..16: 1-pass native mma.m16n8k16.f32.f16.f16.f32 2-limb (hi+lo) with SMEM-staged B & coalesced
//              uint2 Q8S weight loads (rel-L2 ~4-9e-7, 0 spill, 6-12x faster than scalar Q8_0!).
//   - Also compatible with multi-GPU fused allreduce_inject_ss4 (pre_ss=true -> skips hc_ss4_hyp4s).
// =================================================================================================
__device__ float g_q8s_ss4[kQ8sSlots][16 * 4 * 10];
static __device__ float g_q8s_ss4_ffn[kQ8sSlots][16 * 4 * 10];
static __device__ float g_q8s_ws[kQ8sSlots][40 * 16 * 320];
static __device__ unsigned g_q8s_cnt[kQ8sSlots][8];
// Parallel 8-way K-split workspace for HC inject rows (eliminates 4-CTA tail straggler across R=2..16).
inline constexpr int kQ8sInjK = 8;
static __device__ float g_q8s_inj_ws[kQ8sSlots][4 * kQ8sInjK][16];
static __device__ unsigned g_q8s_inj_cnt[kQ8sSlots][4];
// L2-resident 2-limb Q8_1 scratch for R=1 Q8S dp4a path (320 blocks x 64B + 320 x 8B = 23 KB/slot)
static __device__ uint4 g_q8s_xq[kQ8sSlots][320 * 4];
// Sense-reversing L2 barrier counters for CUDA-Graph-safe 1-launch fused hc_down + hc_up + mix (R=1)
static __device__ unsigned g_hc_bar_cnt[kQ8sSlots];
static __device__ unsigned g_hc_bar_phase[kQ8sSlots];
static __device__ float2 g_q8s_xd[kQ8sSlots][320];

inline float* hc_q8s_ffn_ss4_ptr(int slot) {
  int dev = 0;
  if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64 || slot < 0 || slot >= kQ8sSlots) return nullptr;
  static std::atomic<uintptr_t> s_base[64] = {};
  uintptr_t base = s_base[dev].load(std::memory_order_relaxed);
  if (!base) {
    void* p = nullptr;
    if (cudaGetSymbolAddress(&p, g_q8s_ss4_ffn) != cudaSuccess || !p) {
      (void)cudaGetLastError();
      return nullptr;
    }
    base = reinterpret_cast<uintptr_t>(p);
    s_base[dev].store(base, std::memory_order_relaxed);
  }
  return reinterpret_cast<float*>(base) + static_cast<size_t>(slot) * (16 * 4 * 10);
}

inline float* hc_q8s_ss4_ptr(int slot) {
  int dev = 0;
  if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64 || slot < 0 || slot >= kQ8sSlots) return nullptr;
  static std::atomic<uintptr_t> s_base[64] = {};
  uintptr_t base = s_base[dev].load(std::memory_order_relaxed);
  if (!base) {
    void* p = nullptr;
    if (cudaGetSymbolAddress(&p, g_q8s_ss4) != cudaSuccess || !p) {
      (void)cudaGetLastError();
      return nullptr;
    }
    base = reinterpret_cast<uintptr_t>(p);
    s_base[dev].store(base, std::memory_order_relaxed);
  }
  return reinterpret_cast<float*>(base) + static_cast<size_t>(slot) * (16 * 4 * 10);
}

inline bool hc_q8s_r1_dp4a_on() {
  static const bool on = [] {
    const char* e = std::getenv("VX_HC_Q8S_R1_DP4A");
    return (e && *e && std::atoi(e) != 0);
  }();
  return on;
}

// VX_HC_Q8S_1LIMB: 1-limb FP16 m16n8k16 for R=8/16 HC down+up (halves sm_b SMEM and cuts MMAs 4 -> 2 per 32-col block;
// R=4 stays 2-limb since 4 hi + 4 lo already pack into 1 m16n8k16 pass at zero extra MMA cost).
// Default ON on Ampere (CX_ARCH_PACK_AMPERE) in Default non-invariant mode (gated by gemv2_sm61_dp4a_flag() != 0).
inline bool hc_q8s_1limb_on() {
  static const bool on = [] {
    const char* e = std::getenv("VX_HC_Q8S_1LIMB");
    if (e && *e) return std::atoi(e) != 0;
    const char* tc = std::getenv("VX_TC2_1LIMB");
    if (tc && *tc) return std::atoi(tc) != 0;
#if defined(CX_ARCH_PACK_AMPERE)
    return true;
#else
    return false;
#endif
  }();
  return on;
}

// VX_HC_Q8S_IMMA: Native Ampere INT8 IMMA m16n8k32 (624 TOPS, 2-limb int8, 0 weight dequant, 0 shuffle)
// for R=2..16 HC down/up when 1-limb fast mode is active (rel-L2 ~2.5e-4 << 4e-3; exact 2-limb FP16 preserved otherwise).
inline bool hc_q8s_imma_on() {
  static const int env = [] {
    const char* e = std::getenv("VX_HC_Q8S_IMMA");
    return (e && *e) ? (std::atoi(e) != 0 ? 1 : 0) : 0;
  }();
  return env != 0 && vx::arch::ampere::device_cc_code() >= 80;
}

__device__ __forceinline__ int32_t q8s_pack_s8x4(int q0, int q1, int q2, int q3) {
  const uint32_t u = (static_cast<uint32_t>(q0) & 0xffu) |
                     ((static_cast<uint32_t>(q1) & 0xffu) << 8) |
                     ((static_cast<uint32_t>(q2) & 0xffu) << 16) |
                     ((static_cast<uint32_t>(q3) & 0xffu) << 24);
  return static_cast<int32_t>(u);
}

// Warp-level 2-limb symmetric INT8 quantizer for 32 floats -> 8 x int32_t (zero SMEM staging, 0 bank conflicts).
__device__ __forceinline__ void q8s_quant32_2limb_warp(
    float y, int lane, int32_t* q1_dst, int32_t* q2_dst, float& d1_out, float& d2_out) {
  float am1 = fabsf(y);
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) am1 = fmaxf(am1, __shfl_xor_sync(0xffffffffu, am1, o));
  const bool ok1 = (am1 > 0.f && isfinite(am1));
  const float d1 = ok1 ? (am1 * (1.f / 127.f)) : 0.f;
  const float id1 = ok1 ? (127.f / am1) : 0.f;
  const int q1 = max(-127, min(127, __float2int_rn(y * id1)));
  const float res = y - static_cast<float>(q1) * d1;
  float am2 = fabsf(res);
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) am2 = fmaxf(am2, __shfl_xor_sync(0xffffffffu, am2, o));
  const bool ok2 = (am2 > 0.f && isfinite(am2));
  const float d2 = ok2 ? (am2 * (1.f / 127.f)) : 0.f;
  const float id2 = ok2 ? (127.f / am2) : 0.f;
  const int q2 = max(-127, min(127, __float2int_rn(res * id2)));
  const int q1_1 = __shfl_down_sync(0xffffffffu, q1, 1);
  const int q1_2 = __shfl_down_sync(0xffffffffu, q1, 2);
  const int q1_3 = __shfl_down_sync(0xffffffffu, q1, 3);
  const int q2_1 = __shfl_down_sync(0xffffffffu, q2, 1);
  const int q2_2 = __shfl_down_sync(0xffffffffu, q2, 2);
  const int q2_3 = __shfl_down_sync(0xffffffffu, q2, 3);
  if ((lane & 3) == 0) {
    q1_dst[lane >> 2] = q8s_pack_s8x4(q1, q1_1, q1_2, q1_3);
    q2_dst[lane >> 2] = q8s_pack_s8x4(q2, q2_1, q2_2, q2_3);
  }
  d1_out = d1;
  d2_out = d2;
}

// Per-lane 16-float in-register 2-limb INT8 quantizer + dp4a dot (zero shuffles, zero SMEM, ~1.5e-5 rel-L2).
__device__ __forceinline__ void q8s_quant16_2limb_reg(
    float4 x0, float4 x1, float4 x2, float4 x3, uint4& q1_out, uint4& q2_out, float& d1_out, float& d2_out) {
  auto amax4 = [](float4 v) -> float {
    return fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w)));
  };
  const float am1 = fmaxf(fmaxf(amax4(x0), amax4(x1)), fmaxf(amax4(x2), amax4(x3)));
  const bool ok1 = (am1 > 0.f && isfinite(am1));
  const float d1 = ok1 ? (am1 * (1.f / 127.f)) : 0.f;
  const float id1 = ok1 ? (127.f / am1) : 0.f;
  auto q4 = [&](float4 v, float id, float d, float4& r) -> uint32_t {
    const int a0 = max(-127, min(127, __float2int_rn(v.x * id)));
    const int a1 = max(-127, min(127, __float2int_rn(v.y * id)));
    const int a2 = max(-127, min(127, __float2int_rn(v.z * id)));
    const int a3 = max(-127, min(127, __float2int_rn(v.w * id)));
    r = make_float4(v.x - static_cast<float>(a0) * d, v.y - static_cast<float>(a1) * d,
                    v.z - static_cast<float>(a2) * d, v.w - static_cast<float>(a3) * d);
    return static_cast<uint32_t>(q8s_pack_s8x4(a0, a1, a2, a3));
  };
  float4 r0, r1, r2, r3;
  q1_out.x = q4(x0, id1, d1, r0);
  q1_out.y = q4(x1, id1, d1, r1);
  q1_out.z = q4(x2, id1, d1, r2);
  q1_out.w = q4(x3, id1, d1, r3);
  const float am2 = fmaxf(fmaxf(amax4(r0), amax4(r1)), fmaxf(amax4(r2), amax4(r3)));
  const bool ok2 = (am2 > 0.f && isfinite(am2));
  const float d2 = ok2 ? (am2 * (1.f / 127.f)) : 0.f;
  const float id2 = ok2 ? (127.f / am2) : 0.f;
  float4 dummy;
  q2_out.x = q4(r0, id2, d2, dummy);
  q2_out.y = q4(r1, id2, d2, dummy);
  q2_out.z = q4(r2, id2, d2, dummy);
  q2_out.w = q4(r3, id2, d2, dummy);
  d1_out = d1;
  d2_out = d2;
}

__device__ __forceinline__ float q8s_dp4a16_2limb(uint4 w, uint4 x1, uint4 x2, float d1, float d2) {
  int s1 = __dp4a(static_cast<int>(w.x), static_cast<int>(x1.x), 0);
  s1 = __dp4a(static_cast<int>(w.y), static_cast<int>(x1.y), s1);
  s1 = __dp4a(static_cast<int>(w.z), static_cast<int>(x1.z), s1);
  s1 = __dp4a(static_cast<int>(w.w), static_cast<int>(x1.w), s1);
  int s2 = __dp4a(static_cast<int>(w.x), static_cast<int>(x2.x), 0);
  s2 = __dp4a(static_cast<int>(w.y), static_cast<int>(x2.y), s2);
  s2 = __dp4a(static_cast<int>(w.z), static_cast<int>(x2.z), s2);
  s2 = __dp4a(static_cast<int>(w.w), static_cast<int>(x2.w), s2);
  return fmaf(static_cast<float>(s1), d1, static_cast<float>(s2) * d2);
}

__device__ __forceinline__ uint32_t q8s_i8x2_to_h2(uint32_t q_biased, uint32_t sel) {
  const uint32_t p = __byte_perm(q_biased, 0x64006400u, sel);
  const uint32_t bias = 0x64806480u;
  const __half2 h = __hsub2(*reinterpret_cast<const __half2*>(&p), *reinterpret_cast<const __half2*>(&bias));
  return *reinterpret_cast<const uint32_t*>(&h);
}

__device__ __forceinline__ float q8s_unpack_dot8_f32(uint2 q, float4 x0, float4 x1) {
  // Exact 2^23 + (b ^ 0x80) PRMT+FADD conversion (zero I2F pipe contention, bit-identical to int8->float).
  const uint32_t v0 = q.x ^ 0x80808080u;
  const uint32_t v1 = q.y ^ 0x80808080u;
  auto b8f = [](uint32_t v, int k) -> float {
    return __int_as_float(__byte_perm(v, 0x4B000000u, 0x7540u | static_cast<uint32_t>(k))) - 8388736.f;
  };
  float s = fmaf(b8f(v0, 0), x0.x, 0.f);
  s = fmaf(b8f(v0, 1), x0.y, s);
  s = fmaf(b8f(v0, 2), x0.z, s);
  s = fmaf(b8f(v0, 3), x0.w, s);
  s = fmaf(b8f(v1, 0), x1.x, s);
  s = fmaf(b8f(v1, 1), x1.y, s);
  s = fmaf(b8f(v1, 2), x1.z, s);
  s = fmaf(b8f(v1, 3), x1.w, s);
  return s;
}

__device__ __forceinline__ float q8s_unpack_dot16_regs(uint4 q, float4 x0, float4 x1, float4 x2, float4 x3) {
  return q8s_unpack_dot8_f32(make_uint2(q.x, q.y), x0, x1) +
         q8s_unpack_dot8_f32(make_uint2(q.z, q.w), x2, x3);
}

__device__ __forceinline__ float q8s_unpack_dot16_f32(uint4 q, const float* __restrict__ xp) {
  const float4 x0 = __ldg(reinterpret_cast<const float4*>(xp));
  const float4 x1 = __ldg(reinterpret_cast<const float4*>(xp + 4));
  const float4 x2 = __ldg(reinterpret_cast<const float4*>(xp + 8));
  const float4 x3 = __ldg(reinterpret_cast<const float4*>(xp + 12));
  return q8s_unpack_dot16_regs(q, x0, x1, x2, x3);
}

__device__ __forceinline__ float4 q8s_load_inj_w4(const uint8_t* wr, int inj_type, int c4) {
  if (inj_type == T_F16) {
    const uint2 wh = wld(reinterpret_cast<const uint2*>(wr) + c4);
    const float2 w01 = __half22float2(*reinterpret_cast<const __half2*>(&wh.x));
    const float2 w23 = __half22float2(*reinterpret_cast<const __half2*>(&wh.y));
    return make_float4(w01.x, w01.y, w23.x, w23.y);
  } else if (inj_type == T_BF16) {
    const uint2 wb = wld(reinterpret_cast<const uint2*>(wr) + c4);
    return make_float4(__uint_as_float(wb.x << 16), __uint_as_float(wb.x & 0xffff0000u),
                       __uint_as_float(wb.y << 16), __uint_as_float(wb.y & 0xffff0000u));
  } else if (inj_type == T_Q8_0) {
    const int blk = c4 >> 3;
    const int sub = (c4 & 7) << 2;
    const uint8_t* p = wr + static_cast<size_t>(blk) * 34;
    const float d = f16f(static_cast<uint16_t>(__ldg(p)) | (static_cast<uint16_t>(__ldg(p + 1)) << 8));
    const uint8_t* q = p + 2 + sub;
    return make_float4(static_cast<float>(static_cast<int8_t>(__ldg(q))) * d,
                       static_cast<float>(static_cast<int8_t>(__ldg(q + 1))) * d,
                       static_cast<float>(static_cast<int8_t>(__ldg(q + 2))) * d,
                       static_cast<float>(static_cast<int8_t>(__ldg(q + 3))) * d);
  } else {
    return wld(reinterpret_cast<const float4*>(wr) + c4);
  }
}

template <int H_DIM = 2560>
__global__ void __launch_bounds__(256, 4) hc_ss4_hyp4s_ampere_kernel(
    const exec::WindowHeader* hdr, int row_off, int rc, int slot,
    const float* __restrict__ hyper_off, const float* __restrict__ nw, float* __restrict__ hyp4s) {
  constexpr int C_BLKS = H_DIM / 256;
  const int n_tot = hdr ? hdr->n_rows : (row_off + rc);
  const int n = max(0, min(rc, n_tot - row_off));
  const int c_blk = static_cast<int>(blockIdx.x), r = static_cast<int>(blockIdx.y);
  if (r >= n) return;
  const int tid = static_cast<int>(threadIdx.x), lane = tid & 31, warp = tid >> 5;
  const int i = c_blk * 256 + tid;
  __shared__ float ws[4][8];
#pragma unroll
  for (int s = 0; s < 4; ++s) {
    const size_t off = (static_cast<size_t>(r) * 4 + s) * H_DIM + i;
    const float h = __ldg(hyper_off + off);
    hyp4s[off] = h * __ldg(nw + static_cast<size_t>(s) * H_DIM + i);
    float ss = h * h;
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, o);
    if (lane == 0) ws[s][warp] = ss;
  }
  __syncthreads();
  if (tid < 32) {
    const int s = tid >> 3, w = tid & 7;
    float tot = ws[s][w];
#pragma unroll
    for (int o = 4; o > 0; o >>= 1) tot += __shfl_xor_sync(0xffffffffu, tot, o);
    if (w == 0) g_q8s_ss4[slot][(r * 4 + s) * C_BLKS + c_blk] = tot;
  }
}

template <int H_DIM = 2560>
__global__ void __launch_bounds__(256, 4) moe_combine_ss4_ampere_kernel(
    const exec::WindowHeader* hdr, int slot,
    const float* __restrict__ dbuf, const float* __restrict__ wts,
    const float* __restrict__ sg, const float* __restrict__ shared,
    const float* __restrict__ inj, int n_used,
    float* __restrict__ hyper, const float* __restrict__ next_nw,
    float* __restrict__ next_hyp4s) {
  constexpr int C_BLKS = H_DIM / 256;
  constexpr int kMaxU = 16;
  const int r = static_cast<int>(blockIdx.y);
  if (hdr && r >= hdr->n_rows) return;
  const int c_blk = static_cast<int>(blockIdx.x);
  const int tid = static_cast<int>(threadIdx.x), lane = tid & 31, warp = tid >> 5;
  const int i = c_blk * 256 + tid;

  float wv[kMaxU], dv[kMaxU];
#pragma unroll
  for (int k = 0; k < kMaxU; ++k) {
    if (k < n_used) {
      wv[k] = __ldg(wts + r * n_used + k);
      dv[k] = __ldg(dbuf + (static_cast<int64_t>(r) * n_used + k) * H_DIM + i);
    }
  }
  const float sgr = __ldg(sg + r);
  const float shv = __ldg(shared + static_cast<int64_t>(r) * H_DIM + i);
  float y = 0.f;
#pragma unroll
  for (int k = 0; k < kMaxU; ++k) {
    if (k < n_used) y += wv[k] * dv[k];
  }
  y += sgr * shv;

  __shared__ float ws[4][8];
#pragma unroll
  for (int s = 0; s < 4; ++s) {
    const size_t off = (static_cast<size_t>(r) * 4 + s) * H_DIM + i;
    const float h = __ldg(hyper + off) + y * __ldg(inj + r * 4 + s);
    hyper[off] = h;
    next_hyp4s[off] = h * __ldg(next_nw + static_cast<size_t>(s) * H_DIM + i);
    float ss = h * h;
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, o);
    if (lane == 0) ws[s][warp] = ss;
  }
  __syncthreads();
  if (tid < 32) {
    const int s = tid >> 3, w = tid & 7;
    float tot = ws[s][w];
#pragma unroll
    for (int o = 4; o > 0; o >>= 1) tot += __shfl_xor_sync(0xffffffffu, tot, o);
    if (w == 0) g_q8s_ss4[slot][(r * 4 + s) * C_BLKS + c_blk] = tot;
  }
}

inline void launch_moe_combine_ss4(
    const exec::WindowHeader* hdr, int R, int H,
    const float* dbuf, const float* wts, const float* sg, const float* shared,
    const float* inj, int n_used, float* hyper, const float* next_nw,
    float* next_hyp4s, cudaStream_t st) {
  const int slot = tc2_slot(st);
  const dim3 grid(static_cast<unsigned>(H / 256), static_cast<unsigned>(R));
  if (H == 2048) {
    moe_combine_ss4_ampere_kernel<2048><<<grid, 256, 0, st>>>(
        hdr, slot, dbuf, wts, sg, shared, inj, n_used, hyper, next_nw, next_hyp4s);
  } else {
    moe_combine_ss4_ampere_kernel<2560><<<grid, 256, 0, st>>>(
        hdr, slot, dbuf, wts, sg, shared, inj, n_used, hyper, next_nw, next_hyp4s);
  }
}

template <int H_DIM = 2560, bool USE_DP4A = false>
__global__ void __launch_bounds__(4 * (H_DIM / 512) * 32, 2) hc_down_q8s_r1_ampere_kernel(
    const exec::WindowHeader* hdr, int row_off, int slot, float eps, int inj_blks,
    const uint8_t* __restrict__ wdn_q8s, const uint8_t* __restrict__ winj, int inj_type, int64_t inj_rb,
    const float* __restrict__ hyp4s, float* __restrict__ t320_off, float* __restrict__ inj_off,
    bool use_ffn_ss4, bool clear_ffn_ss4) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  const int n_tot = hdr ? hdr->n_rows : (row_off + 1);
  if (row_off >= n_tot) return;
  constexpr int M = H_DIM / 8, K = 4 * H_DIM, C_BLKS = H_DIM / 256, W_PER_S = C_BLKS / 2;
  constexpr int DOWN_ROW_B = (K / 256) * 272;
  // Wave-1 fit on 108-SM A100: H=2048 -> 3 rows/CTA (86+4=90 <= 108 CTAs, 0 wave-2!), H=2560 -> 4 rows/CTA (80+4=84 <= 108!)
  constexpr int ROWS_CTA = (H_DIM == 2048) ? 3 : 4;
  const int bid = static_cast<int>(blockIdx.x);
  const bool is_inj = (bid < inj_blks);  // Wave-1 scheduling: never put inject CTAs in tail wave!
  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5, lane = tid & 31;
  const int s = warp / W_PER_S;
  const int w_in_s = warp - s * W_PER_S;

  if (clear_ffn_ss4 && bid == 0 && tid < 4 * C_BLKS) {
    g_q8s_ss4_ffn[slot][tid] = 0.f;
  }

  const float* xs = hyp4s + static_cast<size_t>(s) * H_DIM;
  __shared__ float wred[ROWS_CTA][4][W_PER_S];
  __shared__ float rv_s[4];
  if (w_in_s == 0) {
    const float* ss4 = use_ffn_ss4 ? g_q8s_ss4_ffn[slot] : g_q8s_ss4[slot];
    float sv = (lane < C_BLKS) ? ss4[s * C_BLKS + lane] : 0.f;
#pragma unroll
    for (int o = 8; o > 0; o >>= 1) sv += __shfl_xor_sync(0xffffffffu, sv, o);
    if (lane == 0) rv_s[s] = rsqrtf(sv / static_cast<float>(H_DIM) + eps);
  }

  if (!is_inj) {
    const int row0 = (bid - inj_blks) * ROWS_CTA;
    const int hi = lane >> 4, l16 = lane & 15;
    const int b = l16 >> 1;
    const int sb = 2 * w_in_s + hi;
    const size_t sb_off = static_cast<size_t>(s * C_BLKS + sb) * 272;
    uint4 qr[ROWS_CTA];
    uint16_t dr[ROWS_CTA];
#pragma unroll
    for (int rr = 0; rr < ROWS_CTA; ++rr) {
      const int row_c = min(row0 + rr, M - 1);
      const uint8_t* sp = wdn_q8s + static_cast<size_t>(row_c) * DOWN_ROW_B + sb_off;
      qr[rr] = wld(reinterpret_cast<const uint4*>(sp) + l16);
      dr[rr] = __ldg(reinterpret_cast<const uint16_t*>(sp + 256) + b);
    }
    const float* xp = xs + sb * 256 + l16 * 16;
    const float4 x0 = __ldg(reinterpret_cast<const float4*>(xp));
    const float4 x1 = __ldg(reinterpret_cast<const float4*>(xp + 4));
    const float4 x2 = __ldg(reinterpret_cast<const float4*>(xp + 8));
    const float4 x3 = __ldg(reinterpret_cast<const float4*>(xp + 12));
    float a[ROWS_CTA];
    if constexpr (USE_DP4A) {
      uint4 xq1, xq2;
      float xd1, xd2;
      q8s_quant16_2limb_reg(x0, x1, x2, x3, xq1, xq2, xd1, xd2);
#pragma unroll
      for (int rr = 0; rr < ROWS_CTA; ++rr) {
        a[rr] = q8s_dp4a16_2limb(qr[rr], xq1, xq2, xd1, xd2) * f16f(dr[rr]);
      }
    } else {
#pragma unroll
      for (int rr = 0; rr < ROWS_CTA; ++rr) {
        a[rr] = q8s_unpack_dot16_regs(qr[rr], x0, x1, x2, x3) * f16f(dr[rr]);
      }
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
#pragma unroll
      for (int rr = 0; rr < ROWS_CTA; ++rr) {
        a[rr] += __shfl_xor_sync(0xffffffffu, a[rr], o);
      }
    }
    if (lane == 0) {
#pragma unroll
      for (int rr = 0; rr < ROWS_CTA; ++rr) {
        wred[rr][s][w_in_s] = a[rr];
      }
    }
    __syncthreads();
    if (tid < ROWS_CTA && row0 + tid < M) {
      float z = 0.f;
#pragma unroll
      for (int st = 0; st < 4; ++st) {
        float st_sum = 0.f;
#pragma unroll
        for (int wi = 0; wi < W_PER_S; ++wi) st_sum += wred[tid][st][wi];
        z = fmaf(st_sum, rv_s[st], z);
      }
      z *= 0.25f;
      t320_off[row0 + tid] = __fdividef(z, 1.f + __expf(-z));
    }
  } else {
    const int irow = bid;
    const uint8_t* wr = winj + static_cast<int64_t>(irow) * inj_rb;
    const int c4_base = s * (H_DIM / 4);
    constexpr int STRIDE_4 = W_PER_S * 32;  // (H_DIM / 4) / STRIDE_4 == 4 for both H=2048 and H=2560
    const int lt = w_in_s * 32 + lane;
    float4 wv[4], hv[4];
#pragma unroll
    for (int u = 0; u < 4; ++u) {
      const int off = u * STRIDE_4 + lt;
      wv[u] = q8s_load_inj_w4(wr, inj_type, c4_base + off);
      hv[u] = __ldg(reinterpret_cast<const float4*>(xs) + off);
    }
    float acc = 0.f;
#pragma unroll
    for (int u = 0; u < 4; ++u) {
      acc = fmaf(wv[u].x, hv[u].x, fmaf(wv[u].y, hv[u].y, fmaf(wv[u].z, hv[u].z, fmaf(wv[u].w, hv[u].w, acc))));
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) acc += __shfl_xor_sync(0xffffffffu, acc, o);
    if (lane == 0) wred[0][s][w_in_s] = acc;
    __syncthreads();
    if (tid == 0 && inj_off) {
      float z = 0.f;
#pragma unroll
      for (int st = 0; st < 4; ++st) {
        float st_sum = 0.f;
#pragma unroll
        for (int wi = 0; wi < W_PER_S; ++wi) st_sum += wred[0][st][wi];
        z = fmaf(st_sum, rv_s[st], z);
      }
      z *= 0.25f;
      inj_off[irow] = __fdividef(2.f, 1.f + __expf(-z));
    }
  }
#else
  (void)hdr; (void)row_off; (void)slot; (void)eps; (void)inj_blks; (void)wdn_q8s; (void)winj;
  (void)inj_type; (void)inj_rb; (void)hyp4s; (void)t320_off; (void)inj_off;
  (void)use_ffn_ss4; (void)clear_ffn_ss4;
#endif
}

template <int H_DIM = 2560>
__global__ void __launch_bounds__(256, 4) hc_up_q8s_r1_ampere_kernel(
    const exec::WindowHeader* hdr, int row_off, int slot, float eps,
    const uint8_t* __restrict__ wup_q8s, const float* __restrict__ t320_off,
    const float* __restrict__ hyp4s, float* __restrict__ mixed_off,
    bool use_ffn_ss4) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  const int n_tot = hdr ? hdr->n_rows : (row_off + 1);
  if (row_off >= n_tot) return;
  constexpr int M = H_DIM / 8, C_BLKS = H_DIM / 256;
  constexpr int ROW_B = (M == 256) ? 272 : 352;
  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5, lane = tid & 31;
  const int s = warp >> 1, w2 = warp & 1;
  const int hi = lane >> 4, l16 = lane & 15;
  const int b = l16 >> 1;
  // 8 rows/CTA: 256 CTAs (H=2048) / 320 CTAs (H=2560) <= 432 CTAs/wave on A100 (0 tail wave, 2x t320 reuse!)
  const int i_base = static_cast<int>(blockIdx.x) * 8;
  const int r0 = w2 * 4 + hi;
  const int r1 = r0 + 2;

  const uint8_t* wr0 = wup_q8s + static_cast<size_t>(s * H_DIM + i_base + r0) * ROW_B;
  const uint8_t* wr1 = wup_q8s + static_cast<size_t>(s * H_DIM + i_base + r1) * ROW_B;
  const uint4 q0_0 = wld(reinterpret_cast<const uint4*>(wr0) + l16);
  const uint16_t d0_0 = __ldg(reinterpret_cast<const uint16_t*>(wr0 + M) + b);
  const uint4 q0_1 = wld(reinterpret_cast<const uint4*>(wr1) + l16);
  const uint16_t d0_1 = __ldg(reinterpret_cast<const uint16_t*>(wr1 + M) + b);
  uint4 q1_0{}, q1_1{};
  uint16_t d1_0 = 0, d1_1 = 0;
  if constexpr (M == 320) {
    if (l16 < 4) {
      q1_0 = wld(reinterpret_cast<const uint4*>(wr0 + 256) + l16);
      d1_0 = __ldg(reinterpret_cast<const uint16_t*>(wr0 + M) + 8 + (l16 >> 1));
      q1_1 = wld(reinterpret_cast<const uint4*>(wr1 + 256) + l16);
      d1_1 = __ldg(reinterpret_cast<const uint16_t*>(wr1 + M) + 8 + (l16 >> 1));
    }
  }

  const float* tp0 = t320_off + l16 * 16;
  const float4 x0 = __ldg(reinterpret_cast<const float4*>(tp0));
  const float4 x1 = __ldg(reinterpret_cast<const float4*>(tp0 + 4));
  const float4 x2 = __ldg(reinterpret_cast<const float4*>(tp0 + 8));
  const float4 x3 = __ldg(reinterpret_cast<const float4*>(tp0 + 12));
  float a0 = q8s_unpack_dot16_regs(q0_0, x0, x1, x2, x3) * f16f(d0_0);
  float a1 = q8s_unpack_dot16_regs(q0_1, x0, x1, x2, x3) * f16f(d0_1);
  if constexpr (M == 320) {
    if (l16 < 4) {
      const float* tp1 = t320_off + 256 + l16 * 16;
      const float4 y0 = __ldg(reinterpret_cast<const float4*>(tp1));
      const float4 y1 = __ldg(reinterpret_cast<const float4*>(tp1 + 4));
      const float4 y2 = __ldg(reinterpret_cast<const float4*>(tp1 + 8));
      const float4 y3 = __ldg(reinterpret_cast<const float4*>(tp1 + 12));
      a0 = fmaf(q8s_unpack_dot16_regs(q1_0, y0, y1, y2, y3), f16f(d1_0), a0);
      a1 = fmaf(q8s_unpack_dot16_regs(q1_1, y0, y1, y2, y3), f16f(d1_1), a1);
    }
  }
#pragma unroll
  for (int o = 8; o > 0; o >>= 1) {
    a0 += __shfl_xor_sync(0xffffffffu, a0, o);
    a1 += __shfl_xor_sync(0xffffffffu, a1, o);
  }

  __shared__ float rv_sh[4];
  __shared__ float sm_mw[4][8];
  if (l16 == 0) {
    sm_mw[s][r0] = a0;
    sm_mw[s][r1] = a1;
  }
  if (w2 == 0) {
    const float* ss4 = use_ffn_ss4 ? g_q8s_ss4_ffn[slot] : g_q8s_ss4[slot];
    float sv = (lane < C_BLKS) ? ss4[s * C_BLKS + lane] : 0.f;
#pragma unroll
    for (int o = 8; o > 0; o >>= 1) sv += __shfl_xor_sync(0xffffffffu, sv, o);
    if (lane == 0) rv_sh[s] = rsqrtf(sv / static_cast<float>(H_DIM) + eps) * 0.25f;
  }
  __syncthreads();

  if (tid < 8) {
    const int gi = i_base + tid;
    float m = 0.f;
#pragma unroll
    for (int st = 0; st < 4; ++st) {
      m = fmaf(__fdividef(1.f, 1.f + __expf(-sm_mw[st][tid])) * rv_sh[st],
               __ldg(hyp4s + static_cast<size_t>(st) * H_DIM + gi), m);
    }
    mixed_off[gi] = m;
  }
#else
  (void)hdr; (void)row_off; (void)slot; (void)eps; (void)wup_q8s; (void)t320_off; (void)hyp4s; (void)mixed_off;
  (void)use_ffn_ss4;
#endif
}

// =================================================================================================
// Ampere v4 1-Launch Fused R=1 HC Down + Inject + L2 Barrier + HC Up + Mix (H_DIM = 2048 / 2560):
//   - Replaces hc_down_q8s_r1 (90 CTAs, 18 idle SMs) + full GPU drain + hc_up_q8s_r1 with ONE
//     128-CTA (H=2048) / 160-CTA (H=2560) kernel (256T/CTA, 100% SM saturation, exact 2-tile balance).
//   - CUDA-Graph-safe sense-reversing L2 atomic barrier (~0.3us vs ~2.5us kernel launch+drain).
//   - Computes rv_s[4] ONCE in SMEM, uses exact FP32 Phase 1 + 2-limb Q8_1 dp4a Phase 2 (~2e-6 rel-L2).
// =================================================================================================
template <int H_DIM = 2048>
__global__ void __launch_bounds__(256, 2) hc_down_up_r1_ampere_kernel(
    const exec::WindowHeader* hdr, int row_off, int slot, float eps, bool has_inject,
    const uint8_t* __restrict__ wdn_q8s, const uint8_t* __restrict__ wup_q8s,
    const uint8_t* __restrict__ winj, int inj_type, int64_t inj_rb,
    const float* __restrict__ hyp4s, float* __restrict__ t320_off, float* __restrict__ inj_off,
    float* __restrict__ mixed_off, bool use_ffn_ss4, bool clear_ffn_ss4) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  const int n_tot = hdr ? hdr->n_rows : (row_off + 1);
  if (row_off >= n_tot) return;
  constexpr int M = H_DIM / 8, K = 4 * H_DIM, C_BLKS = H_DIM / 256, NB = M / 32;
  constexpr int DOWN_ROW_B = (K / 256) * 272;
  constexpr int UP_ROW_B = (M == 256) ? 272 : 352;
  const int bid = static_cast<int>(blockIdx.x);
  const int gdim = static_cast<int>(gridDim.x);
  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5, lane = tid & 31;
  const int s = warp >> 1, w2 = warp & 1;
  const int hi = lane >> 4, l16 = lane & 15;
  const int b = l16 >> 1, half = l16 & 1;

  if (clear_ffn_ss4 && bid == 0 && tid < 4 * C_BLKS) {
    g_q8s_ss4_ffn[slot][tid] = 0.f;
  }

  __shared__ float rv_s[4];
  __shared__ float wred[2][4][2];
  __shared__ __align__(16) uint4 sm_xq[NB * 4];
  __shared__ float2 sm_xd[NB];
  __shared__ __align__(16) int8_t sm_q1[8][32];
  __shared__ __align__(16) int8_t sm_q2[8][32];
  __shared__ float sm_mw[4][8];

  if (w2 == 0) {
    const float* ss4 = use_ffn_ss4 ? g_q8s_ss4_ffn[slot] : g_q8s_ss4[slot];
    float sv = (lane < C_BLKS) ? ss4[s * C_BLKS + lane] : 0.f;
#pragma unroll
    for (int o = 8; o > 0; o >>= 1) sv += __shfl_xor_sync(0xffffffffu, sv, o);
    if (lane == 0) rv_s[s] = rsqrtf(sv / static_cast<float>(H_DIM) + eps);
  }
  __syncthreads();

  // ---- Phase 1: hc_down (2 rows/iter per CTA -> 4x MLP, 2x hyp4s reuse) + hc_inject ----
  const float* xs = hyp4s + static_cast<size_t>(s) * H_DIM;
  for (int r0 = bid * 2; r0 < M; r0 += gdim * 2) {
    const int r1 = min(r0 + 1, M - 1);
    const uint8_t* wr0 = wdn_q8s + static_cast<size_t>(r0) * DOWN_ROW_B;
    const uint8_t* wr1 = wdn_q8s + static_cast<size_t>(r1) * DOWN_ROW_B;
    float a0 = 0.f, a1 = 0.f;
    if constexpr (H_DIM == 2048) {
      const int sb0 = w2 * 4 + hi;
      const int sb1 = w2 * 4 + 2 + hi;
      const size_t off0 = static_cast<size_t>(s * C_BLKS + sb0) * 272;
      const size_t off1 = static_cast<size_t>(s * C_BLKS + sb1) * 272;
      const uint4 q00 = wld(reinterpret_cast<const uint4*>(wr0 + off0) + l16);
      const uint16_t d00 = __ldg(reinterpret_cast<const uint16_t*>(wr0 + off0 + 256) + b);
      const uint4 q10 = wld(reinterpret_cast<const uint4*>(wr1 + off0) + l16);
      const uint16_t d10 = __ldg(reinterpret_cast<const uint16_t*>(wr1 + off0 + 256) + b);
      const uint4 q01 = wld(reinterpret_cast<const uint4*>(wr0 + off1) + l16);
      const uint16_t d01 = __ldg(reinterpret_cast<const uint16_t*>(wr0 + off1 + 256) + b);
      const uint4 q11 = wld(reinterpret_cast<const uint4*>(wr1 + off1) + l16);
      const uint16_t d11 = __ldg(reinterpret_cast<const uint16_t*>(wr1 + off1 + 256) + b);
      {
        const float* xp = xs + sb0 * 256 + l16 * 16;
        const float4 x0 = __ldg(reinterpret_cast<const float4*>(xp));
        const float4 x1 = __ldg(reinterpret_cast<const float4*>(xp + 4));
        const float4 x2 = __ldg(reinterpret_cast<const float4*>(xp + 8));
        const float4 x3 = __ldg(reinterpret_cast<const float4*>(xp + 12));
        a0 = q8s_unpack_dot16_regs(q00, x0, x1, x2, x3) * f16f(d00);
        a1 = q8s_unpack_dot16_regs(q10, x0, x1, x2, x3) * f16f(d10);
      }
      {
        const float* xp = xs + sb1 * 256 + l16 * 16;
        const float4 x0 = __ldg(reinterpret_cast<const float4*>(xp));
        const float4 x1 = __ldg(reinterpret_cast<const float4*>(xp + 4));
        const float4 x2 = __ldg(reinterpret_cast<const float4*>(xp + 8));
        const float4 x3 = __ldg(reinterpret_cast<const float4*>(xp + 12));
        a0 = fmaf(q8s_unpack_dot16_regs(q01, x0, x1, x2, x3), f16f(d01), a0);
        a1 = fmaf(q8s_unpack_dot16_regs(q11, x0, x1, x2, x3), f16f(d11), a1);
      }
    } else {
      const int sb_base = w2 * 5;
#pragma unroll
      for (int p = 0; p < 2; ++p) {
        const int sb = sb_base + 2 * p + hi;
        const size_t off = static_cast<size_t>(s * C_BLKS + sb) * 272;
        const uint4 q0 = wld(reinterpret_cast<const uint4*>(wr0 + off) + l16);
        const uint16_t d0 = __ldg(reinterpret_cast<const uint16_t*>(wr0 + off + 256) + b);
        const uint4 q1 = wld(reinterpret_cast<const uint4*>(wr1 + off) + l16);
        const uint16_t d1 = __ldg(reinterpret_cast<const uint16_t*>(wr1 + off + 256) + b);
        const float* xp = xs + sb * 256 + l16 * 16;
        const float4 x0 = __ldg(reinterpret_cast<const float4*>(xp));
        const float4 x1 = __ldg(reinterpret_cast<const float4*>(xp + 4));
        const float4 x2 = __ldg(reinterpret_cast<const float4*>(xp + 8));
        const float4 x3 = __ldg(reinterpret_cast<const float4*>(xp + 12));
        a0 = fmaf(q8s_unpack_dot16_regs(q0, x0, x1, x2, x3), f16f(d0), a0);
        a1 = fmaf(q8s_unpack_dot16_regs(q1, x0, x1, x2, x3), f16f(d1), a1);
      }
      if (hi == 0) {
        const int sb = sb_base + 4;
        const size_t off = static_cast<size_t>(s * C_BLKS + sb) * 272;
        const uint4 q0 = wld(reinterpret_cast<const uint4*>(wr0 + off) + l16);
        const uint16_t d0 = __ldg(reinterpret_cast<const uint16_t*>(wr0 + off + 256) + b);
        const uint4 q1 = wld(reinterpret_cast<const uint4*>(wr1 + off) + l16);
        const uint16_t d1 = __ldg(reinterpret_cast<const uint16_t*>(wr1 + off + 256) + b);
        const float* xp = xs + sb * 256 + l16 * 16;
        const float4 x0 = __ldg(reinterpret_cast<const float4*>(xp));
        const float4 x1 = __ldg(reinterpret_cast<const float4*>(xp + 4));
        const float4 x2 = __ldg(reinterpret_cast<const float4*>(xp + 8));
        const float4 x3 = __ldg(reinterpret_cast<const float4*>(xp + 12));
        a0 = fmaf(q8s_unpack_dot16_regs(q0, x0, x1, x2, x3), f16f(d0), a0);
        a1 = fmaf(q8s_unpack_dot16_regs(q1, x0, x1, x2, x3), f16f(d1), a1);
      }
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
      a0 += __shfl_xor_sync(0xffffffffu, a0, o);
      a1 += __shfl_xor_sync(0xffffffffu, a1, o);
    }
    if (lane == 0) {
      wred[0][s][w2] = a0;
      wred[1][s][w2] = a1;
    }
    __syncthreads();
    if (tid < 2 && r0 + tid < M) {
      float z = 0.f;
#pragma unroll
      for (int st = 0; st < 4; ++st) {
        z = fmaf(wred[tid][st][0] + wred[tid][st][1], rv_s[st], z);
      }
      z *= 0.25f;
      t320_off[r0 + tid] = __fdividef(z, 1.f + __expf(-z));
    }
    if (r0 + gdim * 2 < M) __syncthreads();
  }

  if (has_inject && bid < 4) {
    __syncthreads();
    const uint8_t* wr = winj + static_cast<int64_t>(bid) * inj_rb;
    const int c4_base = s * (H_DIM / 4);
    const int lt = w2 * 32 + lane;
    float acc = 0.f;
    for (int off = lt; off < H_DIM / 4; off += 64) {
      const float4 wv = q8s_load_inj_w4(wr, inj_type, c4_base + off);
      const float4 hv = __ldg(reinterpret_cast<const float4*>(xs) + off);
      acc = fmaf(wv.x, hv.x, fmaf(wv.y, hv.y, fmaf(wv.z, hv.z, fmaf(wv.w, hv.w, acc))));
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) acc += __shfl_xor_sync(0xffffffffu, acc, o);
    if (lane == 0) wred[0][s][w2] = acc;
    __syncthreads();
    if (tid == 0 && inj_off) {
      float z = 0.f;
#pragma unroll
      for (int st = 0; st < 4; ++st) z = fmaf(wred[0][st][0] + wred[0][st][1], rv_s[st], z);
      z *= 0.25f;
      inj_off[bid] = __fdividef(2.f, 1.f + __expf(-z));
    }
  }

  // ---- Sense-Reversing L2 Atomic Barrier (~0.3us, CUDA-Graph safe, 0 host args) ----
  __syncthreads();
  __threadfence();
  if (tid == 0) {
    const unsigned target_phase = __ldcv(&g_hc_bar_phase[slot]) + 1u;
    const unsigned arrived = atomicAdd(&g_hc_bar_cnt[slot], 1u) + 1u;
    if (arrived == static_cast<unsigned>(gdim)) {
      g_hc_bar_cnt[slot] = 0u;
      __threadfence();
      atomicExch(&g_hc_bar_phase[slot], target_phase);
    } else {
      while (__ldcv(&g_hc_bar_phase[slot]) != target_phase) {}
    }
  }
  __syncthreads();

  // ---- Phase 2: Load L2-coherent t320 -> SMEM 2-limb Q8_1 once + hc_up + mix ----
  for (int blk = warp; blk < NB; blk += 8) {
    const float y = __ldcg(t320_off + blk * 32 + lane);
    float am1 = fabsf(y);
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) am1 = fmaxf(am1, __shfl_xor_sync(0xffffffffu, am1, o));
    const float d1 = am1 * (1.f / 127.f);
    const float id1 = (am1 > 0.f) ? (127.f / am1) : 0.f;
    const int q1 = max(-127, min(127, __float2int_rn(y * id1)));
    const float res = y - static_cast<float>(q1) * d1;
    float am2 = fabsf(res);
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) am2 = fmaxf(am2, __shfl_xor_sync(0xffffffffu, am2, o));
    const float d2 = am2 * (1.f / 127.f);
    const float id2 = (am2 > 0.f) ? (127.f / am2) : 0.f;
    const int q2 = max(-127, min(127, __float2int_rn(res * id2)));
    sm_q1[warp][lane] = static_cast<int8_t>(q1);
    sm_q2[warp][lane] = static_cast<int8_t>(q2);
    __syncwarp();
    if (lane < 2) sm_xq[blk * 4 + lane] = reinterpret_cast<const uint4*>(sm_q1[warp])[lane];
    else if (lane < 4) sm_xq[blk * 4 + lane] = reinterpret_cast<const uint4*>(sm_q2[warp])[lane - 2];
    if (lane == 0) sm_xd[blk] = make_float2(d1, d2);
    __syncwarp();
  }
  __syncthreads();

  const uint4 x1 = sm_xq[b * 4 + half];
  const uint4 x2 = sm_xq[b * 4 + 2 + half];
  const float2 xd = sm_xd[b];
  uint4 xt1{}, xt2{};
  float2 xtd{};
  if constexpr (M == 320) {
    if (l16 < 4) {
      const int bt = 8 + (l16 >> 1);
      xt1 = sm_xq[bt * 4 + (l16 & 1)];
      xt2 = sm_xq[bt * 4 + 2 + (l16 & 1)];
      xtd = sm_xd[bt];
    }
  }

  for (int i_base = bid * 8; i_base < H_DIM; i_base += gdim * 8) {
    const int r_off = w2 * 4;
    const uint8_t* wbase = wup_q8s + static_cast<size_t>(s * H_DIM + i_base + r_off) * UP_ROW_B;
    const uint8_t* wr0 = wbase + static_cast<size_t>(hi) * UP_ROW_B;
    const uint8_t* wr1 = wbase + static_cast<size_t>(2 + hi) * UP_ROW_B;
    const uint4 q0_0 = wld(reinterpret_cast<const uint4*>(wr0) + l16);
    const uint16_t d0_0 = __ldg(reinterpret_cast<const uint16_t*>(wr0 + M) + b);
    const uint4 q0_1 = wld(reinterpret_cast<const uint4*>(wr1) + l16);
    const uint16_t d0_1 = __ldg(reinterpret_cast<const uint16_t*>(wr1 + M) + b);
    uint4 q1_0{}, q1_1{};
    uint16_t d1_0 = 0, d1_1 = 0;
    if constexpr (M == 320) {
      if (l16 < 4) {
        q1_0 = wld(reinterpret_cast<const uint4*>(wr0 + 256) + l16);
        d1_0 = __ldg(reinterpret_cast<const uint16_t*>(wr0 + M) + 8 + (l16 >> 1));
        q1_1 = wld(reinterpret_cast<const uint4*>(wr1 + 256) + l16);
        d1_1 = __ldg(reinterpret_cast<const uint16_t*>(wr1 + M) + 8 + (l16 >> 1));
      }
    }
    auto dp4a_row = [&](const uint4& q0, uint16_t d0, const uint4& q1, uint16_t d1) -> float {
      int s1 = __dp4a(static_cast<int>(q0.x), static_cast<int>(x1.x), 0);
      s1 = __dp4a(static_cast<int>(q0.y), static_cast<int>(x1.y), s1);
      s1 = __dp4a(static_cast<int>(q0.z), static_cast<int>(x1.z), s1);
      s1 = __dp4a(static_cast<int>(q0.w), static_cast<int>(x1.w), s1);
      int s2 = __dp4a(static_cast<int>(q0.x), static_cast<int>(x2.x), 0);
      s2 = __dp4a(static_cast<int>(q0.y), static_cast<int>(x2.y), s2);
      s2 = __dp4a(static_cast<int>(q0.z), static_cast<int>(x2.z), s2);
      s2 = __dp4a(static_cast<int>(q0.w), static_cast<int>(x2.w), s2);
      float acc = f16f(d0) * fmaf(static_cast<float>(s1), xd.x, static_cast<float>(s2) * xd.y);
      if constexpr (M == 320) {
        if (l16 < 4) {
          int t1 = __dp4a(static_cast<int>(q1.x), static_cast<int>(xt1.x), 0);
          t1 = __dp4a(static_cast<int>(q1.y), static_cast<int>(xt1.y), t1);
          t1 = __dp4a(static_cast<int>(q1.z), static_cast<int>(xt1.z), t1);
          t1 = __dp4a(static_cast<int>(q1.w), static_cast<int>(xt1.w), t1);
          int t2 = __dp4a(static_cast<int>(q1.x), static_cast<int>(xt2.x), 0);
          t2 = __dp4a(static_cast<int>(q1.y), static_cast<int>(xt2.y), t2);
          t2 = __dp4a(static_cast<int>(q1.z), static_cast<int>(xt2.z), t2);
          t2 = __dp4a(static_cast<int>(q1.w), static_cast<int>(xt2.w), t2);
          acc = fmaf(f16f(d1), fmaf(static_cast<float>(t1), xtd.x, static_cast<float>(t2) * xtd.y), acc);
        }
      }
#pragma unroll
      for (int o = 8; o > 0; o >>= 1) acc += __shfl_xor_sync(0xffffffffu, acc, o);
      return acc;
    };
    const float a0 = dp4a_row(q0_0, d0_0, q1_0, d1_0);
    const float a1 = dp4a_row(q0_1, d0_1, q1_1, d1_1);
    if (l16 == 0) {
      sm_mw[s][r_off + hi] = a0;
      sm_mw[s][r_off + 2 + hi] = a1;
    }
    __syncthreads();
    if (tid < 8) {
      const int gi = i_base + tid;
      float m = 0.f;
#pragma unroll
      for (int st = 0; st < 4; ++st) {
        const float g = __fdividef(1.f, 1.f + __expf(-sm_mw[st][tid])) * (rv_s[st] * 0.25f);
        m = fmaf(g, __ldg(hyp4s + static_cast<size_t>(st) * H_DIM + gi), m);
      }
      mixed_off[gi] = m;
    }
    if (i_base + gdim * 8 < H_DIM) __syncthreads();
  }
#else
  (void)hdr; (void)row_off; (void)slot; (void)eps; (void)has_inject;
  (void)wdn_q8s; (void)wup_q8s; (void)winj; (void)inj_type; (void)inj_rb;
  (void)hyp4s; (void)t320_off; (void)inj_off; (void)mixed_off;
  (void)use_ffn_ss4; (void)clear_ffn_ss4;
#endif
}

template <int H_DIM>
inline int hc_down_up_fuse_grid() {
  static const bool env_on = [] {
    const char* e = std::getenv("VX_HC_DOWN_UP_FUSE");
    // Opt-in only: A100 SXM4 ablation showed global L2 barrier in 1-launch hc_down_up_r1_ampere_kernel
    // (~17.7 us) is slower than separate hc_down + hc_up launches (+12.9 tok/s at R=1 with default OFF).
    return (e && *e && std::atoi(e) != 0);
  }();
  if (!env_on) return 0;
  int dev = 0;
  if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) return 0;
  static std::atomic<int> s_grid[64]{};
  const int cached = s_grid[dev].load(std::memory_order_relaxed);
  if (cached != 0) return cached > 0 ? cached : 0;
  cudaFuncAttributes fa{};
  if (cudaFuncGetAttributes(&fa, hc_down_up_r1_ampere_kernel<H_DIM>) != cudaSuccess ||
      fa.binaryVersion < 80 || fa.ptxVersion < 80) {
    (void)cudaGetLastError();
    s_grid[dev].store(-1, std::memory_order_relaxed);
    return 0;
  }
  int max_b = 0;
  if (cudaOccupancyMaxActiveBlocksPerMultiprocessor(&max_b, hc_down_up_r1_ampere_kernel<H_DIM>, 256, 0) != cudaSuccess ||
      max_b <= 0) {
    (void)cudaGetLastError();
    s_grid[dev].store(-1, std::memory_order_relaxed);
    return 0;
  }
  const int max_co_res = max_b * vx::arch::ampere::device_sm_count(dev);
  const int ideal = (H_DIM == 2048) ? 128 : 160;
  const int g = std::min(ideal, max_co_res / 2);
  const int out = (g >= 16) ? g : -1;
  s_grid[dev].store(out, std::memory_order_relaxed);
  return out > 0 ? out : 0;
}

// =================================================================================================
// Phase 2 R=1 Q8S 2-Limb dp4a + 128-bit uint4 Burst Hyper-Connections (rel-L2 ~2e-6, 0 spill):
//   - hc_ss4_r1_q8_ampere_kernel (4 blocks = 1/stream): computes exact rv, stores pre-normalized
//     hyp4s = hyper * rv * nw, and quantizes hyp4s to L2-hot 2-limb Q8_1 (eliminates 40-load g_q8s_ss4
//     and 4x rsqrtf() stalls in every down/up CTA).
//   - hc_down_q8s_r1_dp4a_ampere_kernel (128T, 4 warps = 1/stream): uint4 16B weight burst + 2-limb dp4a
//     (6x less ALU, half the threads/CTA -> full 8 CTAs/SM occupancy).
//   - hc_up_q8s_r1_dp4a_ampere_kernel (128T, 4 warps, 8 rows/CTA): in-SMEM 2-limb Q8_1(t320) +
//     2 rows/warp parallel uint4 burst + direct pre-normalized hyp4s mix.
// =================================================================================================
template <int H_DIM = 2560>
__global__ void __launch_bounds__(256, 4) hc_ss4_r1_q8_ampere_kernel(
    const exec::WindowHeader* hdr, int row_off, int slot, float eps,
    const float* __restrict__ hyper_off, const float* __restrict__ nw, float* __restrict__ hyp4s) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  const int n_tot = hdr ? hdr->n_rows : (row_off + 1);
  if (row_off >= n_tot) return;
  constexpr int NB_S = H_DIM / 32;
  const int s = static_cast<int>(blockIdx.x);
  const int tid = static_cast<int>(threadIdx.x), warp = tid >> 5, lane = tid & 31;
  const float* hs = hyper_off + static_cast<size_t>(s) * H_DIM;
  const float* nws = nw + static_cast<size_t>(s) * H_DIM;
  float* outs = hyp4s + static_cast<size_t>(s) * H_DIM;

  float ss = 0.f;
  for (int i4 = tid; i4 < H_DIM / 4; i4 += 256) {
    const float4 v = __ldg(reinterpret_cast<const float4*>(hs) + i4);
    ss = fmaf(v.x, v.x, fmaf(v.y, v.y, fmaf(v.z, v.z, fmaf(v.w, v.w, ss))));
  }
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, o);
  __shared__ float ws[8];
  __shared__ float rv_s;
  __shared__ __align__(16) int8_t sm_q1[8][32];
  __shared__ __align__(16) int8_t sm_q2[8][32];
  if (lane == 0) ws[warp] = ss;
  __syncthreads();
  if (tid == 0) {
    float tot = ws[0] + ws[1] + ws[2] + ws[3] + ws[4] + ws[5] + ws[6] + ws[7];
    rv_s = rsqrtf(tot / static_cast<float>(H_DIM) + eps);
  }
  __syncthreads();
  const float rv = rv_s;

  for (int blk = warp; blk < NB_S; blk += 8) {
    const int idx = blk * 32 + lane;
    const float y = __ldg(hs + idx) * rv * __ldg(nws + idx);
    outs[idx] = y;
    float am1 = fabsf(y);
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) am1 = fmaxf(am1, __shfl_xor_sync(0xffffffffu, am1, o));
    const float d1 = am1 * (1.f / 127.f);
    const float id1 = (am1 > 0.f) ? (127.f / am1) : 0.f;
    const int q1 = max(-127, min(127, __float2int_rn(y * id1)));
    const float res = y - static_cast<float>(q1) * d1;
    float am2 = fabsf(res);
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) am2 = fmaxf(am2, __shfl_xor_sync(0xffffffffu, am2, o));
    const float d2 = am2 * (1.f / 127.f);
    const float id2 = (am2 > 0.f) ? (127.f / am2) : 0.f;
    const int q2 = max(-127, min(127, __float2int_rn(res * id2)));
    sm_q1[warp][lane] = static_cast<int8_t>(q1);
    sm_q2[warp][lane] = static_cast<int8_t>(q2);
    __syncwarp();
    const int gblk = s * NB_S + blk;
    if (lane < 2) {
      g_q8s_xq[slot][gblk * 4 + lane] = reinterpret_cast<const uint4*>(sm_q1[warp])[lane];
    } else if (lane < 4) {
      g_q8s_xq[slot][gblk * 4 + lane] = reinterpret_cast<const uint4*>(sm_q2[warp])[lane - 2];
    }
    if (lane == 0) g_q8s_xd[slot][gblk] = make_float2(d1, d2);
    __syncwarp();
  }
#else
  (void)hdr; (void)row_off; (void)slot; (void)eps; (void)hyper_off; (void)nw; (void)hyp4s;
#endif
}

template <int H_DIM = 2560>
__global__ void __launch_bounds__(128, 8) hc_down_q8s_r1_dp4a_ampere_kernel(
    const exec::WindowHeader* hdr, int row_off, int slot,
    const uint8_t* __restrict__ wdn_q8s, const uint8_t* __restrict__ winj, int inj_type, int64_t inj_rb,
    const float* __restrict__ hyp4s, float* __restrict__ t320_off, float* __restrict__ inj_off) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  const int n_tot = hdr ? hdr->n_rows : (row_off + 1);
  if (row_off >= n_tot) return;
  constexpr int M = H_DIM / 8, K = 4 * H_DIM, C_BLKS = H_DIM / 256, PAIRS = C_BLKS / 2;
  constexpr int DOWN_ROW_B = (K / 256) * 272;
  const int row = static_cast<int>(blockIdx.x);
  const int tid = static_cast<int>(threadIdx.x), s = tid >> 5, lane = tid & 31;
  float acc = 0.f;

  if (row < M) {
    const int hi = lane >> 4, l16 = lane & 15;
    const int b = l16 >> 1, half = l16 & 1;
    const uint8_t* wrow = wdn_q8s + static_cast<size_t>(row) * DOWN_ROW_B + static_cast<size_t>(s * C_BLKS) * 272;
    uint4 qw[PAIRS];
    uint16_t dw[PAIRS];
#pragma unroll
    for (int p = 0; p < PAIRS; ++p) {
      const uint8_t* sp = wrow + static_cast<size_t>(2 * p + hi) * 272;
      qw[p] = wld(reinterpret_cast<const uint4*>(sp) + l16);
      dw[p] = __ldg(reinterpret_cast<const uint16_t*>(sp + 256) + b);
    }
#pragma unroll
    for (int p = 0; p < PAIRS; ++p) {
      const int gblk = (s * C_BLKS + 2 * p + hi) * 8 + b;
      const uint4 x1 = __ldg(&g_q8s_xq[slot][gblk * 4 + half]);
      const uint4 x2 = __ldg(&g_q8s_xq[slot][gblk * 4 + 2 + half]);
      const float2 xd = __ldg(&g_q8s_xd[slot][gblk]);
      int s1 = __dp4a(static_cast<int>(qw[p].x), static_cast<int>(x1.x), 0);
      s1 = __dp4a(static_cast<int>(qw[p].y), static_cast<int>(x1.y), s1);
      s1 = __dp4a(static_cast<int>(qw[p].z), static_cast<int>(x1.z), s1);
      s1 = __dp4a(static_cast<int>(qw[p].w), static_cast<int>(x1.w), s1);
      int s2 = __dp4a(static_cast<int>(qw[p].x), static_cast<int>(x2.x), 0);
      s2 = __dp4a(static_cast<int>(qw[p].y), static_cast<int>(x2.y), s2);
      s2 = __dp4a(static_cast<int>(qw[p].z), static_cast<int>(x2.z), s2);
      s2 = __dp4a(static_cast<int>(qw[p].w), static_cast<int>(x2.w), s2);
      acc = fmaf(f16f(dw[p]), fmaf(static_cast<float>(s1), xd.x, static_cast<float>(s2) * xd.y), acc);
    }
  } else {
    const int irow = row - M;
    const uint8_t* wr = winj + static_cast<int64_t>(irow) * inj_rb;
    const float* xs = hyp4s + static_cast<size_t>(s) * H_DIM;
    const int c4_base = s * (H_DIM / 4);
    for (int off = lane; off < H_DIM / 4; off += 32) {
      const float4 wv = q8s_load_inj_w4(wr, inj_type, c4_base + off);
      const float4 hv = __ldg(reinterpret_cast<const float4*>(xs) + off);
      acc = fmaf(wv.x, hv.x, fmaf(wv.y, hv.y, fmaf(wv.z, hv.z, fmaf(wv.w, hv.w, acc))));
    }
  }

#pragma unroll
  for (int o = 16; o > 0; o >>= 1) acc += __shfl_xor_sync(0xffffffffu, acc, o);
  __shared__ float wred[4];
  if (lane == 0) wred[s] = acc;
  __syncthreads();
  if (tid == 0) {
    const float z = (wred[0] + wred[1] + wred[2] + wred[3]) * 0.25f;
    if (row < M) t320_off[row] = __fdividef(z, 1.f + __expf(-z));
    else if (inj_off) inj_off[row - M] = __fdividef(2.f, 1.f + __expf(-z));
  }
#else
  (void)hdr; (void)row_off; (void)slot; (void)wdn_q8s; (void)winj; (void)inj_type;
  (void)inj_rb; (void)hyp4s; (void)t320_off; (void)inj_off;
#endif
}

template <int H_DIM = 2560, bool APPLY_RV = false>
__global__ void __launch_bounds__(128, 8) hc_up_q8s_r1_dp4a_ampere_kernel(
    const exec::WindowHeader* hdr, int row_off,
    const uint8_t* __restrict__ wup_q8s, const float* __restrict__ t320_off,
    const float* __restrict__ hyp4s, float* __restrict__ mixed_off,
    int slot = 0, float eps = 1e-6f, bool use_ffn_ss4 = false) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  const int n_tot = hdr ? hdr->n_rows : (row_off + 1);
  if (row_off >= n_tot) return;
  constexpr int M = H_DIM / 8, C_BLKS = H_DIM / 256, NB = M / 32;
  constexpr int ROW_B = (M == 256) ? 272 : 352;
  const int tid = static_cast<int>(threadIdx.x), s = tid >> 5, lane = tid & 31;
  const int i_base = static_cast<int>(blockIdx.x) * 8;

  __shared__ __align__(16) uint4 sm_xq[NB * 4];
  __shared__ float2 sm_xd[NB];
  __shared__ __align__(16) int8_t sm_q1[4][32];
  __shared__ __align__(16) int8_t sm_q2[4][32];
  __shared__ float sm_mw[4][8];
  __shared__ float rv_sh[4];

  if constexpr (APPLY_RV) {
    const float* ss4 = use_ffn_ss4 ? g_q8s_ss4_ffn[slot] : g_q8s_ss4[slot];
    float sv = (lane < C_BLKS) ? ss4[s * C_BLKS + lane] : 0.f;
#pragma unroll
    for (int o = 8; o > 0; o >>= 1) sv += __shfl_xor_sync(0xffffffffu, sv, o);
    if (lane == 0) rv_sh[s] = rsqrtf(sv / static_cast<float>(H_DIM) + eps) * 0.25f;
  }

  for (int blk = s; blk < NB; blk += 4) {
    const float y = __ldg(t320_off + blk * 32 + lane);
    float am1 = fabsf(y);
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) am1 = fmaxf(am1, __shfl_xor_sync(0xffffffffu, am1, o));
    const float d1 = am1 * (1.f / 127.f);
    const float id1 = (am1 > 0.f) ? (127.f / am1) : 0.f;
    const int q1 = max(-127, min(127, __float2int_rn(y * id1)));
    const float res = y - static_cast<float>(q1) * d1;
    float am2 = fabsf(res);
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) am2 = fmaxf(am2, __shfl_xor_sync(0xffffffffu, am2, o));
    const float d2 = am2 * (1.f / 127.f);
    const float id2 = (am2 > 0.f) ? (127.f / am2) : 0.f;
    const int q2 = max(-127, min(127, __float2int_rn(res * id2)));
    sm_q1[s][lane] = static_cast<int8_t>(q1);
    sm_q2[s][lane] = static_cast<int8_t>(q2);
    __syncwarp();
    if (lane < 2) sm_xq[blk * 4 + lane] = reinterpret_cast<const uint4*>(sm_q1[s])[lane];
    else if (lane < 4) sm_xq[blk * 4 + lane] = reinterpret_cast<const uint4*>(sm_q2[s])[lane - 2];
    if (lane == 0) sm_xd[blk] = make_float2(d1, d2);
    __syncwarp();
  }
  __syncthreads();

  const int hi = lane >> 4, l16 = lane & 15;
  const int b = l16 >> 1, half = l16 & 1;
  const uint4 x1 = sm_xq[b * 4 + half];
  const uint4 x2 = sm_xq[b * 4 + 2 + half];
  const float2 xd = sm_xd[b];
  uint4 xt1{}, xt2{};
  float2 xtd{};
  if constexpr (M == 320) {
    if (l16 < 4) {
      const int bt = 8 + (l16 >> 1);
      xt1 = sm_xq[bt * 4 + (l16 & 1)];
      xt2 = sm_xq[bt * 4 + 2 + (l16 & 1)];
      xtd = sm_xd[bt];
    }
  }

  // 2 rows in parallel per warp (hi=0..1) x 4 iterations = 8 rows per warp, issued in 1 parallel HBM burst.
  const uint8_t* wbase = wup_q8s + static_cast<size_t>(s * H_DIM + i_base) * ROW_B;
  uint4 q0_r[4];
  uint16_t d0_r[4];
  uint4 q1_r[4] = {};
  uint16_t d1_r[4] = {};
#pragma unroll
  for (int rr = 0; rr < 4; ++rr) {
    const uint8_t* wr = wbase + static_cast<size_t>(2 * rr + hi) * ROW_B;
    q0_r[rr] = wld(reinterpret_cast<const uint4*>(wr) + l16);
    d0_r[rr] = __ldg(reinterpret_cast<const uint16_t*>(wr + M) + b);
    if constexpr (M == 320) {
      if (l16 < 4) {
        q1_r[rr] = wld(reinterpret_cast<const uint4*>(wr + 256) + l16);
        d1_r[rr] = __ldg(reinterpret_cast<const uint16_t*>(wr + M) + 8 + (l16 >> 1));
      }
    }
  }

#pragma unroll
  for (int rr = 0; rr < 4; ++rr) {
    int s1 = __dp4a(static_cast<int>(q0_r[rr].x), static_cast<int>(x1.x), 0);
    s1 = __dp4a(static_cast<int>(q0_r[rr].y), static_cast<int>(x1.y), s1);
    s1 = __dp4a(static_cast<int>(q0_r[rr].z), static_cast<int>(x1.z), s1);
    s1 = __dp4a(static_cast<int>(q0_r[rr].w), static_cast<int>(x1.w), s1);
    int s2 = __dp4a(static_cast<int>(q0_r[rr].x), static_cast<int>(x2.x), 0);
    s2 = __dp4a(static_cast<int>(q0_r[rr].y), static_cast<int>(x2.y), s2);
    s2 = __dp4a(static_cast<int>(q0_r[rr].z), static_cast<int>(x2.z), s2);
    s2 = __dp4a(static_cast<int>(q0_r[rr].w), static_cast<int>(x2.w), s2);
    float acc = f16f(d0_r[rr]) * fmaf(static_cast<float>(s1), xd.x, static_cast<float>(s2) * xd.y);
    if constexpr (M == 320) {
      if (l16 < 4) {
        int t1 = __dp4a(static_cast<int>(q1_r[rr].x), static_cast<int>(xt1.x), 0);
        t1 = __dp4a(static_cast<int>(q1_r[rr].y), static_cast<int>(xt1.y), t1);
        t1 = __dp4a(static_cast<int>(q1_r[rr].z), static_cast<int>(xt1.z), t1);
        t1 = __dp4a(static_cast<int>(q1_r[rr].w), static_cast<int>(xt1.w), t1);
        int t2 = __dp4a(static_cast<int>(q1_r[rr].x), static_cast<int>(xt2.x), 0);
        t2 = __dp4a(static_cast<int>(q1_r[rr].y), static_cast<int>(xt2.y), t2);
        t2 = __dp4a(static_cast<int>(q1_r[rr].z), static_cast<int>(xt2.z), t2);
        t2 = __dp4a(static_cast<int>(q1_r[rr].w), static_cast<int>(xt2.w), t2);
        acc = fmaf(f16f(d1_r[rr]), fmaf(static_cast<float>(t1), xtd.x, static_cast<float>(t2) * xtd.y), acc);
      }
    }
#pragma unroll
    for (int o = 8; o > 0; o >>= 1) acc += __shfl_xor_sync(0xffffffffu, acc, o);
    if (l16 == 0) sm_mw[s][2 * rr + hi] = acc;
  }
  __syncthreads();

  if (tid < 8) {
    const int gi = i_base + tid;
    float m = 0.f;
#pragma unroll
    for (int st = 0; st < 4; ++st) {
      const float g = __fdividef(1.f, 1.f + __expf(-sm_mw[st][tid])) * (APPLY_RV ? rv_sh[st] : 0.25f);
      m = fmaf(g, __ldg(hyp4s + static_cast<size_t>(st) * H_DIM + gi), m);
    }
    mixed_off[gi] = m;
  }
#else
  (void)hdr; (void)row_off; (void)wup_q8s; (void)t320_off; (void)hyp4s; (void)mixed_off;
  (void)slot; (void)eps; (void)use_ffn_ss4;
#endif
}

// =================================================================================================
// Native Fused Q4_K Hyper-Connections Up-Mix (K=256 = 1 Q4_K superblock/row, HC=4, exact FP32):
// Replaces both slow narrow deq32<T_Q4_K> hc_up GEMV + hc_mix_kernel + mw global buffer traffic
// on Qwen4-35B Q4_K_S across R=1..16 (bit-exact, batch-invariant, coalesced uint4 loads).
// =================================================================================================
template <int T>
__global__ void __launch_bounds__(256, 3) hc_up_mix_q4k_ampere_kernel(
    const exec::WindowHeader* hdr, int rows_fallback, int row_off,
    const uint8_t* __restrict__ wup, const float* __restrict__ tin, int ldt,
    const float* __restrict__ normed, int H, float* __restrict__ mixed) {
  constexpr int HC = 4, LPR = 8;
  __shared__ __align__(16) float sm_t[T][256];
  const int tid = static_cast<int>(threadIdx.x), warp = tid >> 5, lane = tid & 31;
  const int n_tot = hdr ? hdr->n_rows : (row_off + rows_fallback);
  const int n = max(0, min(T, n_tot - row_off));
  if (n <= 0) return;

  const float* tin_off = tin + static_cast<int64_t>(row_off) * ldt;
  for (int idx = tid; idx < T * 64; idx += 256) {
    const int t = idx >> 6, c4 = idx & 63;
    const float4 v = (t < n) ? __ldg(reinterpret_cast<const float4*>(tin_off + static_cast<int64_t>(t) * ldt) + c4)
                             : make_float4(0.f, 0.f, 0.f, 0.f);
    reinterpret_cast<float4*>(sm_t[t])[c4] = v;
  }
  __syncthreads();

  const int i = static_cast<int>(blockIdx.x) * 8 + warp;
  const bool valid = i < H;
  const int ic = valid ? i : (H - 1);
  const int s = lane >> 3;    // 0..3 stream
  const int sub = lane & 7;   // 0..7 sub-block (32 cols each = 256 cols total)
  const uint8_t* blk = wup + static_cast<int64_t>(s * H + ic) * 144;
  const uint4 h = wld(reinterpret_cast<const uint4*>(blk));
  const float d = f16f(h.x & 0xffffu), dmin = f16f(h.x >> 16);
  uint32_t sc_u = 0, mn_u = 0;
  k4_scale_min(0x4440u | static_cast<uint32_t>(sub & 3), sub >= 4, h.y, h.z, h.w, sc_u, mn_u);
  const float sc = __fmul_rn(d, static_cast<float>(sc_u));
  const float mn = __fmul_rn(dmin, static_cast<float>(mn_u));

  const int chunk64 = sub >> 1, nib_hi = sub & 1;
  const uint4 q0 = wld(reinterpret_cast<const uint4*>(blk + 16 + 32 * chunk64));
  const uint4 q1 = wld(reinterpret_cast<const uint4*>(blk + 16 + 32 * chunk64 + 16));
  const uint32_t qw[8] = {q0.x, q0.y, q0.z, q0.w, q1.x, q1.y, q1.z, q1.w};

  float acc[T];
#pragma unroll
  for (int t = 0; t < T; ++t) acc[t] = 0.f;

#pragma unroll
  for (int c4 = 0; c4 < 8; ++c4) {
    const uint32_t qv = nib_hi ? ((qw[c4] >> 4) & 0x0f0f0f0fu) : (qw[c4] & 0x0f0f0f0fu);
    const float w0 = __fsub_rn(__fmul_rn(sc, u8f(qv, 0)), mn);
    const float w1 = __fsub_rn(__fmul_rn(sc, u8f(qv, 1)), mn);
    const float w2 = __fsub_rn(__fmul_rn(sc, u8f(qv, 2)), mn);
    const float w3 = __fsub_rn(__fmul_rn(sc, u8f(qv, 3)), mn);
    const int xoff = sub * 8 + c4;
#pragma unroll
    for (int t = 0; t < T; ++t) {
      const float4 xv = reinterpret_cast<const float4*>(sm_t[t])[xoff];
      float v = acc[t];
      v = fmaf(w0, xv.x, v);
      v = fmaf(w1, xv.y, v);
      v = fmaf(w2, xv.z, v);
      v = fmaf(w3, xv.w, v);
      acc[t] = v;
    }
  }

  float mw[HC] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
  for (int t = 0; t < T; ++t) {
    const float v = group_sum<LPR>(acc[t]);
#pragma unroll
    for (int st_i = 0; st_i < HC; ++st_i) {
      const float m = __shfl_sync(0xffffffffu, v, st_i * LPR);
      if (lane == t) mw[st_i] = m;
    }
  }
  if (lane < T && valid && lane < n) {
    const int t = lane;
    const float* nr = normed + static_cast<int64_t>(row_off + t) * HC * H;
    float m = 0.f;
#pragma unroll
    for (int st_i = 0; st_i < HC; ++st_i) {
      m = fmaf(sigmoid_f(mw[st_i]), __ldg(nr + st_i * H + i), m);
    }
    mixed[static_cast<int64_t>(row_off + t) * H + i] = m * 0.25f;
  }
}

inline void launch_hc_up_mix_q4k(
    const exec::WindowHeader* hdr, int R, const uint8_t* wup,
    const float* tin, int ldt, const float* normed, int H, float* mixed, cudaStream_t st) {
  const unsigned blocks = static_cast<unsigned>((H + 7) / 8);
  for (int row_off = 0; row_off < R; row_off += 8) {
    const int rc = (R - row_off < 8) ? (R - row_off) : 8;
    if (rc == 1)      hc_up_mix_q4k_ampere_kernel<1><<<blocks, 256, 0, st>>>(hdr, rc, row_off, wup, tin, ldt, normed, H, mixed);
    else if (rc == 2) hc_up_mix_q4k_ampere_kernel<2><<<blocks, 256, 0, st>>>(hdr, rc, row_off, wup, tin, ldt, normed, H, mixed);
    else if (rc <= 4) hc_up_mix_q4k_ampere_kernel<4><<<blocks, 256, 0, st>>>(hdr, rc, row_off, wup, tin, ldt, normed, H, mixed);
    else              hc_up_mix_q4k_ampere_kernel<8><<<blocks, 256, 0, st>>>(hdr, rc, row_off, wup, tin, ldt, normed, H, mixed);
  }
}

// Parallel kQ8sInjK-way K-split inject CTA helper (exact FP32, eliminates 4-CTA tail straggler across R=2..16).
template <int R_CAP, int H_DIM>
__device__ __forceinline__ void q8s_run_inj_split_cta(
    int bid, int n, int slot, float eps,
    const uint8_t* __restrict__ winj, int inj_type, int64_t inj_rb,
    const float* __restrict__ hyp4s, float* __restrict__ inj_off) {
  constexpr int C_BLKS = H_DIM / 256;
  constexpr int CHUNK4 = (H_DIM / 4) / kQ8sInjK;
  const int tid = static_cast<int>(threadIdx.x), warp = tid >> 5, lane = tid & 31;
  const int irow = bid / kQ8sInjK;
  const int kp = bid % kQ8sInjK;
  const int off_beg = kp * CHUNK4;
  const int off_end = off_beg + CHUNK4;
  const int s = warp;

  __shared__ float rv_s[4][R_CAP];
  __shared__ float wred[4][R_CAP];
  __shared__ int is_last_inj;

  if (lane < R_CAP) {
    float tot = 0.f;
    if (lane < n) {
#pragma unroll
      for (int c = 0; c < C_BLKS; ++c) tot += g_q8s_ss4[slot][(lane * 4 + s) * C_BLKS + c];
    }
    rv_s[s][lane] = (lane < n) ? rsqrtf(tot / static_cast<float>(H_DIM) + eps) : 0.f;
  }
  __syncwarp();
  const uint8_t* wr = winj + static_cast<int64_t>(irow) * inj_rb;
  const int c4_base = s * (H_DIM / 4);
  for (int t0 = 0; t0 < n; t0 += 4) {
    float acc0 = 0.f, acc1 = 0.f, acc2 = 0.f, acc3 = 0.f;
    for (int off = off_beg + lane; off < off_end; off += 32) {
      const float4 wv = q8s_load_inj_w4(wr, inj_type, c4_base + off);
      if (t0 + 0 < n) {
        const float4 hv = __ldg(reinterpret_cast<const float4*>(hyp4s + (static_cast<size_t>(t0 + 0) * 4 + s) * H_DIM) + off);
        acc0 = fmaf(wv.x, hv.x, fmaf(wv.y, hv.y, fmaf(wv.z, hv.z, fmaf(wv.w, hv.w, acc0))));
      }
      if (t0 + 1 < n) {
        const float4 hv = __ldg(reinterpret_cast<const float4*>(hyp4s + (static_cast<size_t>(t0 + 1) * 4 + s) * H_DIM) + off);
        acc1 = fmaf(wv.x, hv.x, fmaf(wv.y, hv.y, fmaf(wv.z, hv.z, fmaf(wv.w, hv.w, acc1))));
      }
      if (t0 + 2 < n) {
        const float4 hv = __ldg(reinterpret_cast<const float4*>(hyp4s + (static_cast<size_t>(t0 + 2) * 4 + s) * H_DIM) + off);
        acc2 = fmaf(wv.x, hv.x, fmaf(wv.y, hv.y, fmaf(wv.z, hv.z, fmaf(wv.w, hv.w, acc2))));
      }
      if (t0 + 3 < n) {
        const float4 hv = __ldg(reinterpret_cast<const float4*>(hyp4s + (static_cast<size_t>(t0 + 3) * 4 + s) * H_DIM) + off);
        acc3 = fmaf(wv.x, hv.x, fmaf(wv.y, hv.y, fmaf(wv.z, hv.z, fmaf(wv.w, hv.w, acc3))));
      }
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
      acc0 += __shfl_xor_sync(0xffffffffu, acc0, o);
      acc1 += __shfl_xor_sync(0xffffffffu, acc1, o);
      acc2 += __shfl_xor_sync(0xffffffffu, acc2, o);
      acc3 += __shfl_xor_sync(0xffffffffu, acc3, o);
    }
    if (lane == 0) {
      if (t0 + 0 < n) wred[s][t0 + 0] = acc0 * rv_s[s][t0 + 0];
      if (t0 + 1 < n) wred[s][t0 + 1] = acc1 * rv_s[s][t0 + 1];
      if (t0 + 2 < n) wred[s][t0 + 2] = acc2 * rv_s[s][t0 + 2];
      if (t0 + 3 < n) wred[s][t0 + 3] = acc3 * rv_s[s][t0 + 3];
    }
  }
  __syncthreads();
  if (tid < n) {
    g_q8s_inj_ws[slot][irow * kQ8sInjK + kp][tid] = wred[0][tid] + wred[1][tid] + wred[2][tid] + wred[3][tid];
  }
  __syncthreads();
  if (tid == 0) {
    __threadfence();
    is_last_inj = (atomicAdd(&g_q8s_inj_cnt[slot][irow], 1u) == static_cast<unsigned>(kQ8sInjK - 1)) ? 1 : 0;
  }
  __syncthreads();
  if (!is_last_inj) return;
  __threadfence();
  if (tid == 0) g_q8s_inj_cnt[slot][irow] = 0u;
  if (tid < n && inj_off) {
    float tot = 0.f;
#pragma unroll
    for (int k = 0; k < kQ8sInjK; ++k) tot += __ldcg(&g_q8s_inj_ws[slot][irow * kQ8sInjK + k][tid]);
    const float z = tot * 0.25f;
    inj_off[tid * 4 + irow] = __fdividef(2.f, 1.f + __expf(-z));
  }
}

template <int R_CAP, int H_DIM = 2560, bool HI_ONLY = false>
__global__ void __launch_bounds__(128, (R_CAP <= 8 || HI_ONLY) ? 6 : 4) hc_down_q8s_mma_ampere_kernel(
    const exec::WindowHeader* hdr, int row_off, int rc, int slot, float eps, int inj_blks,
    const uint8_t* __restrict__ wdn_q8s, const uint8_t* __restrict__ winj, int inj_type, int64_t inj_rb,
    const float* __restrict__ hyp4s, float* __restrict__ t320_off, float* __restrict__ inj_off) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  const int n_tot = hdr ? hdr->n_rows : (row_off + rc);
  const int n = max(0, min(rc, n_tot - row_off));
  if (n <= 0) return;

  constexpr int M = H_DIM / 8, K = 4 * H_DIM, C_BLKS = H_DIM / 256, NSB = K / 256;
  constexpr int DOWN_ROW_B = NSB * 272;
  constexpr int M_TILE = 64;
  constexpr int S_TPL = NSB;

  const int bid = static_cast<int>(blockIdx.x);
  const int tid = static_cast<int>(threadIdx.x), warp = tid >> 5, lane = tid & 31;

  if (bid < inj_blks) {
    q8s_run_inj_split_cta<R_CAP, H_DIM>(bid, n, slot, eps, winj, inj_type, inj_rb, hyp4s, inj_off);
    return;
  }

  const int mbid = bid - inj_blks;
  const int tile = mbid / S_TPL;
  const int sp = mbid % S_TPL;
  const int stream = sp / C_BLKS;
  const int sb0 = sp;
  const int k0 = sb0 * 256;
  const int g_id = lane >> 2, t4 = lane & 3;

  constexpr int B_ROWS = (HI_ONLY && R_CAP >= 8) ? R_CAP : (R_CAP * 2);
  constexpr int B_STRIDE = 130;
  __shared__ uint32_t sm_b[B_ROWS][B_STRIDE];
  __shared__ float rv_st[R_CAP];
  __shared__ float scl[R_CAP];
  __shared__ float inv[R_CAP];
  __shared__ float wmax[2][R_CAP];
  __shared__ int is_last;

  if (tid < R_CAP) {
    float tot = 0.f;
    if (tid < n) {
#pragma unroll
      for (int c = 0; c < C_BLKS; ++c) tot += g_q8s_ss4[slot][(tid * 4 + stream) * C_BLKS + c];
    }
    rv_st[tid] = (tid < n) ? rsqrtf(tot / static_cast<float>(H_DIM) + eps) : 0.f;
  }

  if (warp < 2) {
#pragma unroll 1
    for (int t = 0; t < R_CAP; ++t) {
      float am = 0.f;
      if (t < n) {
        const float4 v = __ldg(reinterpret_cast<const float4*>(hyp4s + static_cast<size_t>(t) * K + k0) + tid);
        am = fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w)));
      }
      am = warp_max_pos_f32(am);
      if (lane == 0) wmax[warp][t] = am;
    }
  }
  __syncthreads();
  if (tid < R_CAP) {
    const float m = fmaxf(wmax[0][tid], wmax[1][tid]);
    int e = 0;
    if (m > 0.f && isfinite(m)) frexpf(m, &e);
    e = max(min(e, 120), -110);
    scl[tid] = ldexpf(1.f, e - 14) * rv_st[tid];
    inv[tid] = ldexpf(1.f, 14 - e);
  }
  __syncthreads();

  const int row_lo = tile * M_TILE + warp * 16 + g_id;
  const int row_hi = row_lo + 8;
  const uint8_t* w_lo = wdn_q8s + static_cast<size_t>(row_lo) * DOWN_ROW_B + static_cast<size_t>(sb0) * 272;
  const uint8_t* w_hi = wdn_q8s + static_cast<size_t>(row_hi) * DOWN_ROW_B + static_cast<size_t>(sb0) * 272;

  constexpr int NP = (R_CAP == 4) ? 1 : (R_CAP / 8);
  float acc[NP][4] = {};
  const int base_l = lane & ~3;
  const uint32_t sel_lo = (t4 & 1) ? 0x5352u : 0x5150u;

  const int k2 = tid * 2;
#pragma unroll 1
  for (int t = 0; t < R_CAP; ++t) {
    uint32_t uh = 0u, ul = 0u;
    if (t < n) {
      const float2 f = __ldg(reinterpret_cast<const float2*>(hyp4s + static_cast<size_t>(t) * K + k0 + k2));
      const float iv = inv[t], y0 = f.x * iv, y1 = f.y * iv;
      const __half2 h = __floats2half2_rn(y0, y1);
      uh = *reinterpret_cast<const uint32_t*>(&h);
      if constexpr (!(HI_ONLY && R_CAP >= 8)) {
        const float2 r = __half22float2(h);
        const __half2 l = __floats2half2_rn(y0 - r.x, y1 - r.y);
        ul = *reinterpret_cast<const uint32_t*>(&l);
      }
    }
    if constexpr (R_CAP == 4) {
      sm_b[t][tid] = uh;
      sm_b[4 + t][tid] = ul;
    } else if constexpr (HI_ONLY) {
      sm_b[t][tid] = uh;
    } else {
      const int p = t >> 3, c = t & 7;
      sm_b[p * 16 + c][tid] = uh;
      sm_b[p * 16 + 8 + c][tid] = ul;
    }
  }
  __syncthreads();

  const uint4 dl8 = wld(reinterpret_cast<const uint4*>(w_lo + 256));
  const uint4 dh8 = wld(reinterpret_cast<const uint4*>(w_hi + 256));
  uint2 ql = wld(reinterpret_cast<const uint2*>(w_lo + t4 * 8));
  uint2 qh = wld(reinterpret_cast<const uint2*>(w_hi + t4 * 8));

#pragma unroll 1
  for (int b = 0; b < 8; ++b) {
    uint2 ql_nxt{}, qh_nxt{};
    if (b + 1 < 8) {
      ql_nxt = wld(reinterpret_cast<const uint2*>(w_lo + (b + 1) * 32 + t4 * 8));
      qh_nxt = wld(reinterpret_cast<const uint2*>(w_hi + (b + 1) * 32 + t4 * 8));
    }
    const uint32_t pl = (b < 2) ? dl8.x : (b < 4 ? dl8.y : (b < 6 ? dl8.z : dl8.w));
    const uint32_t ph = (b < 2) ? dh8.x : (b < 4 ? dh8.y : (b < 6 ? dh8.z : dh8.w));
    const float d_lo = f16f((b & 1) ? (pl >> 16) : (pl & 0xffffu));
    const float d_hi = f16f((b & 1) ? (ph >> 16) : (ph & 0xffffu));

    const uint32_t ql_x0 = __shfl_sync(0xffffffffu, ql.x, base_l + 0);
    const uint32_t ql_y0 = __shfl_sync(0xffffffffu, ql.y, base_l + 0);
    const uint32_t ql_x1 = __shfl_sync(0xffffffffu, ql.x, base_l + 1);
    const uint32_t ql_y1 = __shfl_sync(0xffffffffu, ql.y, base_l + 1);
    const uint32_t qh_x0 = __shfl_sync(0xffffffffu, qh.x, base_l + 0);
    const uint32_t qh_y0 = __shfl_sync(0xffffffffu, qh.y, base_l + 0);
    const uint32_t qh_x1 = __shfl_sync(0xffffffffu, qh.x, base_l + 1);
    const uint32_t qh_y1 = __shfl_sync(0xffffffffu, qh.y, base_l + 1);

    const uint32_t a0_0 = q8s_i8x2_to_h2(((t4 & 2) ? ql_y0 : ql_x0) ^ 0x80808080u, sel_lo);
    const uint32_t a1_0 = q8s_i8x2_to_h2(((t4 & 2) ? qh_y0 : qh_x0) ^ 0x80808080u, sel_lo);
    const uint32_t a2_0 = q8s_i8x2_to_h2(((t4 & 2) ? ql_y1 : ql_x1) ^ 0x80808080u, sel_lo);
    const uint32_t a3_0 = q8s_i8x2_to_h2(((t4 & 2) ? qh_y1 : qh_x1) ^ 0x80808080u, sel_lo);

    const uint32_t ql_x2 = __shfl_sync(0xffffffffu, ql.x, base_l + 2);
    const uint32_t ql_y2 = __shfl_sync(0xffffffffu, ql.y, base_l + 2);
    const uint32_t ql_x3 = __shfl_sync(0xffffffffu, ql.x, base_l + 3);
    const uint32_t ql_y3 = __shfl_sync(0xffffffffu, ql.y, base_l + 3);
    const uint32_t qh_x2 = __shfl_sync(0xffffffffu, qh.x, base_l + 2);
    const uint32_t qh_y2 = __shfl_sync(0xffffffffu, qh.y, base_l + 2);
    const uint32_t qh_x3 = __shfl_sync(0xffffffffu, qh.x, base_l + 3);
    const uint32_t qh_y3 = __shfl_sync(0xffffffffu, qh.y, base_l + 3);

    const uint32_t a0_1 = q8s_i8x2_to_h2(((t4 & 2) ? ql_y2 : ql_x2) ^ 0x80808080u, sel_lo);
    const uint32_t a1_1 = q8s_i8x2_to_h2(((t4 & 2) ? qh_y2 : qh_x2) ^ 0x80808080u, sel_lo);
    const uint32_t a2_1 = q8s_i8x2_to_h2(((t4 & 2) ? ql_y3 : ql_x3) ^ 0x80808080u, sel_lo);
    const uint32_t a3_1 = q8s_i8x2_to_h2(((t4 & 2) ? qh_y3 : qh_x3) ^ 0x80808080u, sel_lo);

    const int kb0 = b * 16 + t4;
    if constexpr (R_CAP == 4) {
      float c0 = 0.f, c1 = 0.f, c2 = 0.f, c3 = 0.f;
      vx::gpu::mma_m16n8k16_f32_f16(c0, c1, c2, c3, a0_0, a1_0, a2_0, a3_0, sm_b[g_id][kb0], sm_b[g_id][kb0 + 4]);
      vx::gpu::mma_m16n8k16_f32_f16(c0, c1, c2, c3, a0_1, a1_1, a2_1, a3_1, sm_b[g_id][kb0 + 8], sm_b[g_id][kb0 + 12]);
      acc[0][0] = fmaf(c0, d_lo, acc[0][0]);
      acc[0][1] = fmaf(c1, d_lo, acc[0][1]);
      acc[0][2] = fmaf(c2, d_hi, acc[0][2]);
      acc[0][3] = fmaf(c3, d_hi, acc[0][3]);
    } else {
#pragma unroll
      for (int p = 0; p < NP; ++p) {
        float ch0 = 0.f, ch1 = 0.f, ch2 = 0.f, ch3 = 0.f;
        const int rb = (HI_ONLY ? (p * 8) : (p * 16)) + g_id;
        vx::gpu::mma_m16n8k16_f32_f16(ch0, ch1, ch2, ch3, a0_0, a1_0, a2_0, a3_0, sm_b[rb][kb0], sm_b[rb][kb0 + 4]);
        vx::gpu::mma_m16n8k16_f32_f16(ch0, ch1, ch2, ch3, a0_1, a1_1, a2_1, a3_1, sm_b[rb][kb0 + 8], sm_b[rb][kb0 + 12]);
        if constexpr (!HI_ONLY) {
          float cl0 = 0.f, cl1 = 0.f, cl2 = 0.f, cl3 = 0.f;
          vx::gpu::mma_m16n8k16_f32_f16(cl0, cl1, cl2, cl3, a0_0, a1_0, a2_0, a3_0, sm_b[rb + 8][kb0], sm_b[rb + 8][kb0 + 4]);
          vx::gpu::mma_m16n8k16_f32_f16(cl0, cl1, cl2, cl3, a0_1, a1_1, a2_1, a3_1, sm_b[rb + 8][kb0 + 8], sm_b[rb + 8][kb0 + 12]);
          ch0 += cl0; ch1 += cl1; ch2 += cl2; ch3 += cl3;
        }
        acc[p][0] = fmaf(ch0, d_lo, acc[p][0]);
        acc[p][1] = fmaf(ch1, d_lo, acc[p][1]);
        acc[p][2] = fmaf(ch2, d_hi, acc[p][2]);
        acc[p][3] = fmaf(ch3, d_hi, acc[p][3]);
      }
    }
    ql = ql_nxt;
    qh = qh_nxt;
  }

  float* ws = g_q8s_ws[slot];
  if constexpr (R_CAP == 4) {
#pragma unroll
    for (int i = 0; i < 4; ++i) acc[0][i] += __shfl_xor_sync(0xffffffffu, acc[0][i], 2);
    if (t4 < 2) {
      const int t0 = 2 * t4, t1 = t0 + 1;
      if (t0 < n) {
        ws[(static_cast<size_t>(sp) * R_CAP + t0) * M + row_lo] = acc[0][0] * scl[t0];
        ws[(static_cast<size_t>(sp) * R_CAP + t0) * M + row_hi] = acc[0][2] * scl[t0];
      }
      if (t1 < n) {
        ws[(static_cast<size_t>(sp) * R_CAP + t1) * M + row_lo] = acc[0][1] * scl[t1];
        ws[(static_cast<size_t>(sp) * R_CAP + t1) * M + row_hi] = acc[0][3] * scl[t1];
      }
    }
  } else {
#pragma unroll
    for (int p = 0; p < NP; ++p) {
      const int t0 = p * 8 + 2 * t4, t1 = t0 + 1;
      if (t0 < n) {
        ws[(static_cast<size_t>(sp) * R_CAP + t0) * M + row_lo] = acc[p][0] * scl[t0];
        ws[(static_cast<size_t>(sp) * R_CAP + t0) * M + row_hi] = acc[p][2] * scl[t0];
      }
      if (t1 < n) {
        ws[(static_cast<size_t>(sp) * R_CAP + t1) * M + row_lo] = acc[p][1] * scl[t1];
        ws[(static_cast<size_t>(sp) * R_CAP + t1) * M + row_hi] = acc[p][3] * scl[t1];
      }
    }
  }

  __syncthreads();
  if (tid == 0) {
    __threadfence();
    is_last = (atomicAdd(&g_q8s_cnt[slot][tile], 1u) == static_cast<unsigned>(S_TPL - 1)) ? 1 : 0;
  }
  __syncthreads();
  if (!is_last) return;
  __threadfence();
  for (int idx = tid; idx < M_TILE * n; idx += 128) {
    const int r_loc = idx % M_TILE, tok = idx / M_TILE;
    const int row = tile * M_TILE + r_loc;
    float tot = 0.f;
#pragma unroll
    for (int k = 0; k < S_TPL; ++k) tot += __ldcg(&ws[(static_cast<size_t>(k) * R_CAP + tok) * M + row]);
    const float z = tot * 0.25f;
    t320_off[static_cast<size_t>(tok) * M + row] = __fdividef(z, 1.f + __expf(-z));
  }
  if (tid == 0) g_q8s_cnt[slot][tile] = 0u;
#else
  (void)hdr; (void)row_off; (void)rc; (void)slot; (void)eps; (void)inj_blks; (void)wdn_q8s;
  (void)winj; (void)inj_type; (void)inj_rb; (void)hyp4s; (void)t320_off; (void)inj_off;
#endif
}

template <int R_CAP, int H_DIM = 2560, bool HI_ONLY = false>
__global__ void __launch_bounds__(128, (R_CAP <= 8 || HI_ONLY) ? 6 : 4) hc_up_q8s_mma_ampere_kernel(
    const exec::WindowHeader* hdr, int row_off, int rc, int slot, float eps,
    const uint8_t* __restrict__ wup_q8s, const float* __restrict__ t320_off,
    const float* __restrict__ hyp4s, float* __restrict__ mixed_off) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  const int n_tot = hdr ? hdr->n_rows : (row_off + rc);
  const int n = max(0, min(rc, n_tot - row_off));
  if (n <= 0) return;

  constexpr int M = H_DIM / 8, C_BLKS = H_DIM / 256, NB = M / 32;
  constexpr int ROW_B = (M == 256) ? 272 : 352;
  constexpr int B_ROWS = (HI_ONLY && R_CAP >= 8) ? R_CAP : (R_CAP * 2);
  constexpr int B_STRIDE = (M / 2) + 2;
  const int tid = static_cast<int>(threadIdx.x), warp = tid >> 5, lane = tid & 31;
  const int g_id = lane >> 2, t4 = lane & 3;
  const int i_base = static_cast<int>(blockIdx.x) * 16;

  __shared__ uint32_t sm_b[B_ROWS][B_STRIDE];
  __shared__ float rv_sh[R_CAP][4];
  __shared__ float scl[R_CAP];
  __shared__ float inv[R_CAP];
  __shared__ float wmax[4][R_CAP];
  __shared__ float sm_mw[4][16][R_CAP + 1];

  if (tid < R_CAP * 4) {
    const int t = tid >> 2, s = tid & 3;
    float tot = 0.f;
    if (t < n) {
#pragma unroll
      for (int c = 0; c < C_BLKS; ++c) tot += g_q8s_ss4[slot][(t * 4 + s) * C_BLKS + c];
    }
    rv_sh[t][s] = (t < n) ? (rsqrtf(tot / static_cast<float>(H_DIM) + eps) * 0.25f) : 0.f;
  }

  float am[R_CAP] = {};
  for (int k4 = tid; k4 < M / 4; k4 += 128) {
#pragma unroll
    for (int t = 0; t < R_CAP; ++t) if (t < n) {
      const float4 v = __ldg(reinterpret_cast<const float4*>(t320_off + static_cast<size_t>(t) * M) + k4);
      am[t] = fmaxf(am[t], fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w))));
    }
  }
#pragma unroll
  for (int t = 0; t < R_CAP; ++t) {
    am[t] = warp_max_pos_f32(am[t]);
    if (lane == 0) wmax[warp][t] = am[t];
  }
  __syncthreads();
  if (tid < R_CAP) {
    float m = fmaxf(fmaxf(wmax[0][tid], wmax[1][tid]), fmaxf(wmax[2][tid], wmax[3][tid]));
    int e = 0;
    if (m > 0.f && isfinite(m)) frexpf(m, &e);
    e = max(min(e, 120), -110);
    scl[tid] = ldexpf(1.f, e - 14);
    inv[tid] = ldexpf(1.f, 14 - e);
  }
  __syncthreads();

  for (int k2 = tid; k2 < M / 2; k2 += 128) {
#pragma unroll
    for (int t = 0; t < R_CAP; ++t) {
      uint32_t uh = 0u, ul = 0u;
      if (t < n) {
        const float2 f = __ldg(reinterpret_cast<const float2*>(t320_off + static_cast<size_t>(t) * M + k2 * 2));
        const float iv = inv[t], y0 = f.x * iv, y1 = f.y * iv;
        const __half2 h = __floats2half2_rn(y0, y1);
        uh = *reinterpret_cast<const uint32_t*>(&h);
        if constexpr (!(HI_ONLY && R_CAP >= 8)) {
          const float2 r = __half22float2(h);
          const __half2 l = __floats2half2_rn(y0 - r.x, y1 - r.y);
          ul = *reinterpret_cast<const uint32_t*>(&l);
        }
      }
      if constexpr (R_CAP == 4) {
        sm_b[t][k2] = uh;
        sm_b[4 + t][k2] = ul;
      } else if constexpr (HI_ONLY) {
        sm_b[t][k2] = uh;
      } else {
        const int p = t >> 3, c = t & 7;
        sm_b[p * 16 + c][k2] = uh;
        sm_b[p * 16 + 8 + c][k2] = ul;
      }
    }
  }
  __syncthreads();

  const int row_lo = warp * H_DIM + i_base + g_id;
  const int row_hi = row_lo + 8;
  const uint8_t* w_lo = wup_q8s + static_cast<size_t>(row_lo) * ROW_B;
  const uint8_t* w_hi = wup_q8s + static_cast<size_t>(row_hi) * ROW_B;
  const uint4 dl8 = wld(reinterpret_cast<const uint4*>(w_lo + M));
  const uint4 dh8 = wld(reinterpret_cast<const uint4*>(w_hi + M));
  uint32_t dl9 = 0, dh9 = 0;
  if constexpr (NB > 8) {
    dl9 = wld(reinterpret_cast<const uint32_t*>(w_lo + M + 16));
    dh9 = wld(reinterpret_cast<const uint32_t*>(w_hi + M + 16));
  }

  constexpr int NP = (R_CAP == 4) ? 1 : (R_CAP / 8);
  float acc[NP][4] = {};
  const int base_l = lane & ~3;
  const uint32_t sel_lo = (t4 & 1) ? 0x5352u : 0x5150u;

  uint2 ql = wld(reinterpret_cast<const uint2*>(w_lo + t4 * 8));
  uint2 qh = wld(reinterpret_cast<const uint2*>(w_hi + t4 * 8));

#pragma unroll 1
  for (int b = 0; b < NB; ++b) {
    uint2 ql_nxt{}, qh_nxt{};
    if (b + 1 < NB) {
      ql_nxt = wld(reinterpret_cast<const uint2*>(w_lo + (b + 1) * 32 + t4 * 8));
      qh_nxt = wld(reinterpret_cast<const uint2*>(w_hi + (b + 1) * 32 + t4 * 8));
    }
    const uint32_t pl = (b < 2) ? dl8.x : (b < 4 ? dl8.y : (b < 6 ? dl8.z : (b < 8 ? dl8.w : dl9)));
    const uint32_t ph = (b < 2) ? dh8.x : (b < 4 ? dh8.y : (b < 6 ? dh8.z : (b < 8 ? dh8.w : dh9)));
    const float d_lo = f16f((b & 1) ? (pl >> 16) : (pl & 0xffffu));
    const float d_hi = f16f((b & 1) ? (ph >> 16) : (ph & 0xffffu));

    const uint32_t ql_x0 = __shfl_sync(0xffffffffu, ql.x, base_l + 0);
    const uint32_t ql_y0 = __shfl_sync(0xffffffffu, ql.y, base_l + 0);
    const uint32_t ql_x1 = __shfl_sync(0xffffffffu, ql.x, base_l + 1);
    const uint32_t ql_y1 = __shfl_sync(0xffffffffu, ql.y, base_l + 1);
    const uint32_t qh_x0 = __shfl_sync(0xffffffffu, qh.x, base_l + 0);
    const uint32_t qh_y0 = __shfl_sync(0xffffffffu, qh.y, base_l + 0);
    const uint32_t qh_x1 = __shfl_sync(0xffffffffu, qh.x, base_l + 1);
    const uint32_t qh_y1 = __shfl_sync(0xffffffffu, qh.y, base_l + 1);

    const uint32_t a0_0 = q8s_i8x2_to_h2(((t4 & 2) ? ql_y0 : ql_x0) ^ 0x80808080u, sel_lo);
    const uint32_t a1_0 = q8s_i8x2_to_h2(((t4 & 2) ? qh_y0 : qh_x0) ^ 0x80808080u, sel_lo);
    const uint32_t a2_0 = q8s_i8x2_to_h2(((t4 & 2) ? ql_y1 : ql_x1) ^ 0x80808080u, sel_lo);
    const uint32_t a3_0 = q8s_i8x2_to_h2(((t4 & 2) ? qh_y1 : qh_x1) ^ 0x80808080u, sel_lo);

    const uint32_t ql_x2 = __shfl_sync(0xffffffffu, ql.x, base_l + 2);
    const uint32_t ql_y2 = __shfl_sync(0xffffffffu, ql.y, base_l + 2);
    const uint32_t ql_x3 = __shfl_sync(0xffffffffu, ql.x, base_l + 3);
    const uint32_t ql_y3 = __shfl_sync(0xffffffffu, ql.y, base_l + 3);
    const uint32_t qh_x2 = __shfl_sync(0xffffffffu, qh.x, base_l + 2);
    const uint32_t qh_y2 = __shfl_sync(0xffffffffu, qh.y, base_l + 2);
    const uint32_t qh_x3 = __shfl_sync(0xffffffffu, qh.x, base_l + 3);
    const uint32_t qh_y3 = __shfl_sync(0xffffffffu, qh.y, base_l + 3);

    const uint32_t a0_1 = q8s_i8x2_to_h2(((t4 & 2) ? ql_y2 : ql_x2) ^ 0x80808080u, sel_lo);
    const uint32_t a1_1 = q8s_i8x2_to_h2(((t4 & 2) ? qh_y2 : qh_x2) ^ 0x80808080u, sel_lo);
    const uint32_t a2_1 = q8s_i8x2_to_h2(((t4 & 2) ? ql_y3 : ql_x3) ^ 0x80808080u, sel_lo);
    const uint32_t a3_1 = q8s_i8x2_to_h2(((t4 & 2) ? qh_y3 : qh_x3) ^ 0x80808080u, sel_lo);

    const int kb0 = b * 16 + t4;
    if constexpr (R_CAP == 4) {
      float c0 = 0.f, c1 = 0.f, c2 = 0.f, c3 = 0.f;
      vx::gpu::mma_m16n8k16_f32_f16(c0, c1, c2, c3, a0_0, a1_0, a2_0, a3_0, sm_b[g_id][kb0], sm_b[g_id][kb0 + 4]);
      vx::gpu::mma_m16n8k16_f32_f16(c0, c1, c2, c3, a0_1, a1_1, a2_1, a3_1, sm_b[g_id][kb0 + 8], sm_b[g_id][kb0 + 12]);
      acc[0][0] = fmaf(c0, d_lo, acc[0][0]);
      acc[0][1] = fmaf(c1, d_lo, acc[0][1]);
      acc[0][2] = fmaf(c2, d_hi, acc[0][2]);
      acc[0][3] = fmaf(c3, d_hi, acc[0][3]);
    } else {
#pragma unroll
      for (int p = 0; p < NP; ++p) {
        float ch0 = 0.f, ch1 = 0.f, ch2 = 0.f, ch3 = 0.f;
        const int rb = (HI_ONLY ? (p * 8) : (p * 16)) + g_id;
        vx::gpu::mma_m16n8k16_f32_f16(ch0, ch1, ch2, ch3, a0_0, a1_0, a2_0, a3_0, sm_b[rb][kb0], sm_b[rb][kb0 + 4]);
        vx::gpu::mma_m16n8k16_f32_f16(ch0, ch1, ch2, ch3, a0_1, a1_1, a2_1, a3_1, sm_b[rb][kb0 + 8], sm_b[rb][kb0 + 12]);
        if constexpr (!HI_ONLY) {
          float cl0 = 0.f, cl1 = 0.f, cl2 = 0.f, cl3 = 0.f;
          vx::gpu::mma_m16n8k16_f32_f16(cl0, cl1, cl2, cl3, a0_0, a1_0, a2_0, a3_0, sm_b[rb + 8][kb0], sm_b[rb + 8][kb0 + 4]);
          vx::gpu::mma_m16n8k16_f32_f16(cl0, cl1, cl2, cl3, a0_1, a1_1, a2_1, a3_1, sm_b[rb + 8][kb0 + 8], sm_b[rb + 8][kb0 + 12]);
          ch0 += cl0; ch1 += cl1; ch2 += cl2; ch3 += cl3;
        }
        acc[p][0] = fmaf(ch0, d_lo, acc[p][0]);
        acc[p][1] = fmaf(ch1, d_lo, acc[p][1]);
        acc[p][2] = fmaf(ch2, d_hi, acc[p][2]);
        acc[p][3] = fmaf(ch3, d_hi, acc[p][3]);
      }
    }
    ql = ql_nxt;
    qh = qh_nxt;
  }

  if constexpr (R_CAP == 4) {
#pragma unroll
    for (int i = 0; i < 4; ++i) acc[0][i] += __shfl_xor_sync(0xffffffffu, acc[0][i], 2);
    if (t4 < 2) {
      sm_mw[warp][g_id][2 * t4] = acc[0][0] * scl[2 * t4];
      sm_mw[warp][g_id][2 * t4 + 1] = acc[0][1] * scl[2 * t4 + 1];
      sm_mw[warp][g_id + 8][2 * t4] = acc[0][2] * scl[2 * t4];
      sm_mw[warp][g_id + 8][2 * t4 + 1] = acc[0][3] * scl[2 * t4 + 1];
    }
  } else {
#pragma unroll
    for (int p = 0; p < NP; ++p) {
      const int tc = p * 8 + 2 * t4;
      sm_mw[warp][g_id][tc] = acc[p][0] * scl[tc];
      sm_mw[warp][g_id][tc + 1] = acc[p][1] * scl[tc + 1];
      sm_mw[warp][g_id + 8][tc] = acc[p][2] * scl[tc];
      sm_mw[warp][g_id + 8][tc + 1] = acc[p][3] * scl[tc + 1];
    }
  }
  __syncthreads();

  for (int idx = tid; idx < 16 * n; idx += 128) {
    const int t = idx >> 4, r = idx & 15;
    const int gi = i_base + r;
    float m = 0.f;
#pragma unroll
    for (int s = 0; s < 4; ++s) {
      const float mw = sm_mw[s][r][t];
      m = fmaf(__fdividef(1.f, 1.f + __expf(-mw)) * rv_sh[t][s],
               __ldg(hyp4s + (static_cast<size_t>(t) * 4 + s) * H_DIM + gi), m);
    }
    mixed_off[static_cast<size_t>(t) * H_DIM + gi] = m;
  }
#else
  (void)hdr; (void)row_off; (void)rc; (void)slot; (void)eps; (void)wup_q8s; (void)t320_off; (void)hyp4s; (void)mixed_off;
#endif
}

// =================================================================================================
// Ampere v3 Native INT8 IMMA m16n8k32 (624 TOPS) 2-Limb Hyper-Connections (HC=4, H=2048/2560):
//   - ZERO weight dequantization, ZERO __shfl_sync weight transpose, ZERO q8s_i8x2_to_h2!
//   - Direct 32-bit int8x4 weight loads into mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32.
//   - 2-limb symmetric per-32-col INT8 activation quantization (~16-bit precision, 0 SMEM bank conflicts).
//   - S_TPL = NSB / 2 (16 splits x 4 tiles = 64 MMA CTAs + 32 parallel inj CTAs = 96 CTAs -> 1 wave on A100!).
// =================================================================================================
template <int R_CAP, int H_DIM = 2560>
__global__ void __launch_bounds__(128, (R_CAP <= 8) ? 6 : 4) hc_down_q8s_imma_ampere_kernel(
    const exec::WindowHeader* hdr, int row_off, int rc, int slot, float eps, int inj_blks,
    const uint8_t* __restrict__ wdn_q8s, const uint8_t* __restrict__ winj, int inj_type, int64_t inj_rb,
    const float* __restrict__ hyp4s, float* __restrict__ t320_off, float* __restrict__ inj_off) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  const int n_tot = hdr ? hdr->n_rows : (row_off + rc);
  const int n = max(0, min(rc, n_tot - row_off));
  if (n <= 0) return;

  constexpr int M = H_DIM / 8, K = 4 * H_DIM, C_BLKS = H_DIM / 256, NSB = K / 256;
  constexpr int DOWN_ROW_B = NSB * 272;
  constexpr int M_TILE = 64;
  constexpr int S_TPL = NSB / 2;  // 2 superblocks (512 cols = 16 x 32-col blocks) per CTA, same stream!

  const int bid = static_cast<int>(blockIdx.x);
  if (bid < inj_blks) {
    q8s_run_inj_split_cta<R_CAP, H_DIM>(bid, n, slot, eps, winj, inj_type, inj_rb, hyp4s, inj_off);
    return;
  }

  const int tid = static_cast<int>(threadIdx.x), warp = tid >> 5, lane = tid & 31;
  const int g_id = lane >> 2, t4 = lane & 3;
  const int mbid = bid - inj_blks;
  const int tile = mbid / S_TPL;
  const int sp = mbid % S_TPL;
  const int sb0 = sp * 2;
  const int stream = sb0 / C_BLKS;
  const int k0 = sb0 * 256;

  // Stride 132 = 128 + 4: (g_id * 132 + b*8 + t4) % 32 hits 32 distinct banks -> 0 SMEM bank conflicts!
  __shared__ int32_t sm_q1[R_CAP][132];
  __shared__ int32_t sm_q2[R_CAP][132];
  __shared__ float sm_d1[R_CAP][16];
  __shared__ float sm_d2[R_CAP][16];
  __shared__ float rv_st[R_CAP];
  __shared__ int is_last;

  if (tid < R_CAP) {
    float tot = 0.f;
    if (tid < n) {
#pragma unroll
      for (int c = 0; c < C_BLKS; ++c) tot += g_q8s_ss4[slot][(tid * 4 + stream) * C_BLKS + c];
    }
    rv_st[tid] = (tid < n) ? rsqrtf(tot / static_cast<float>(H_DIM) + eps) : 0.f;
  }
  __syncthreads();

  for (int bt = warp; bt < n * 16; bt += 4) {
    const int t = bt >> 4;
    const int bb = bt & 15;
    const float y = __ldg(hyp4s + static_cast<size_t>(t) * K + k0 + bb * 32 + lane);
    float d1 = 0.f, d2 = 0.f;
    q8s_quant32_2limb_warp(y, lane, &sm_q1[t][bb * 8], &sm_q2[t][bb * 8], d1, d2);
    if (lane == 0) {
      const float rv = rv_st[t];
      sm_d1[t][bb] = d1 * rv;
      sm_d2[t][bb] = d2 * rv;
    }
  }
  if (n < R_CAP) {
    for (int i = tid; i < (R_CAP - n) * 16; i += 128) {
      const int t = n + (i >> 4);
      const int bb = i & 15;
      sm_d1[t][bb] = 0.f;
      sm_d2[t][bb] = 0.f;
    }
  }
  __syncthreads();

  const int row_lo = tile * M_TILE + warp * 16 + g_id;
  const int row_hi = row_lo + 8;
  constexpr int NP = (R_CAP == 4) ? 1 : (R_CAP / 8);
  float acc[NP][4] = {};

#pragma unroll
  for (int isb = 0; isb < 2; ++isb) {
    const uint8_t* w_lo = wdn_q8s + static_cast<size_t>(row_lo) * DOWN_ROW_B + static_cast<size_t>(sb0 + isb) * 272;
    const uint8_t* w_hi = wdn_q8s + static_cast<size_t>(row_hi) * DOWN_ROW_B + static_cast<size_t>(sb0 + isb) * 272;
    const uint4 dl8 = wld(reinterpret_cast<const uint4*>(w_lo + 256));
    const uint4 dh8 = wld(reinterpret_cast<const uint4*>(w_hi + 256));

    int32_t a0 = static_cast<int32_t>(wld(reinterpret_cast<const uint32_t*>(w_lo) + t4));
    int32_t a2 = static_cast<int32_t>(wld(reinterpret_cast<const uint32_t*>(w_lo) + 4 + t4));
    int32_t a1 = static_cast<int32_t>(wld(reinterpret_cast<const uint32_t*>(w_hi) + t4));
    int32_t a3 = static_cast<int32_t>(wld(reinterpret_cast<const uint32_t*>(w_hi) + 4 + t4));

#pragma unroll 1
    for (int b = 0; b < 8; ++b) {
      int32_t a0_n = 0, a2_n = 0, a1_n = 0, a3_n = 0;
      if (b + 1 < 8) {
        const uint32_t* p_lo = reinterpret_cast<const uint32_t*>(w_lo + (b + 1) * 32);
        const uint32_t* p_hi = reinterpret_cast<const uint32_t*>(w_hi + (b + 1) * 32);
        a0_n = static_cast<int32_t>(wld(p_lo + t4));
        a2_n = static_cast<int32_t>(wld(p_lo + 4 + t4));
        a1_n = static_cast<int32_t>(wld(p_hi + t4));
        a3_n = static_cast<int32_t>(wld(p_hi + 4 + t4));
      }
      const uint32_t pl = (b < 2) ? dl8.x : (b < 4 ? dl8.y : (b < 6 ? dl8.z : dl8.w));
      const uint32_t ph = (b < 2) ? dh8.x : (b < 4 ? dh8.y : (b < 6 ? dh8.z : dh8.w));
      const float d_lo = f16f((b & 1) ? (pl >> 16) : (pl & 0xffffu));
      const float d_hi = f16f((b & 1) ? (ph >> 16) : (ph & 0xffffu));
      const int bb = isb * 8 + b;
      const int qoff = bb * 8 + t4;

      if constexpr (R_CAP == 4) {
        const int tok_b = g_id & 3;
        const int32_t b0 = (g_id < 4) ? sm_q1[tok_b][qoff] : sm_q2[tok_b][qoff];
        const int32_t b1 = (g_id < 4) ? sm_q1[tok_b][qoff + 4] : sm_q2[tok_b][qoff + 4];
        int32_t c0 = 0, c1 = 0, c2 = 0, c3 = 0;
        vx::gpu::mma_m16n8k32_s32_s8(c0, c1, c2, c3, a0, a1, a2, a3, b0, b1);
        const int tc0 = 2 * (t4 & 1);
        const float dx0 = (t4 < 2) ? sm_d1[tc0][bb] : sm_d2[tc0][bb];
        const float dx1 = (t4 < 2) ? sm_d1[tc0 + 1][bb] : sm_d2[tc0 + 1][bb];
        acc[0][0] = fmaf(static_cast<float>(c0), d_lo * dx0, acc[0][0]);
        acc[0][1] = fmaf(static_cast<float>(c1), d_lo * dx1, acc[0][1]);
        acc[0][2] = fmaf(static_cast<float>(c2), d_hi * dx0, acc[0][2]);
        acc[0][3] = fmaf(static_cast<float>(c3), d_hi * dx1, acc[0][3]);
      } else {
#pragma unroll
        for (int p = 0; p < NP; ++p) {
          const int tb = p * 8 + g_id;
          int32_t h0 = 0, h1 = 0, h2 = 0, h3 = 0;
          int32_t l0 = 0, l1 = 0, l2 = 0, l3 = 0;
          vx::gpu::mma_m16n8k32_s32_s8(h0, h1, h2, h3, a0, a1, a2, a3, sm_q1[tb][qoff], sm_q1[tb][qoff + 4]);
          vx::gpu::mma_m16n8k32_s32_s8(l0, l1, l2, l3, a0, a1, a2, a3, sm_q2[tb][qoff], sm_q2[tb][qoff + 4]);
          const int tc0 = p * 8 + 2 * t4;
          const float d1_0 = sm_d1[tc0][bb], d2_0 = sm_d2[tc0][bb];
          const float d1_1 = sm_d1[tc0 + 1][bb], d2_1 = sm_d2[tc0 + 1][bb];
          acc[p][0] = fmaf(d_lo, fmaf(static_cast<float>(h0), d1_0, static_cast<float>(l0) * d2_0), acc[p][0]);
          acc[p][1] = fmaf(d_lo, fmaf(static_cast<float>(h1), d1_1, static_cast<float>(l1) * d2_1), acc[p][1]);
          acc[p][2] = fmaf(d_hi, fmaf(static_cast<float>(h2), d1_0, static_cast<float>(l2) * d2_0), acc[p][2]);
          acc[p][3] = fmaf(d_hi, fmaf(static_cast<float>(h3), d1_1, static_cast<float>(l3) * d2_1), acc[p][3]);
        }
      }
      a0 = a0_n; a2 = a2_n; a1 = a1_n; a3 = a3_n;
    }
  }

  float* ws = g_q8s_ws[slot];
  if constexpr (R_CAP == 4) {
#pragma unroll
    for (int i = 0; i < 4; ++i) acc[0][i] += __shfl_xor_sync(0xffffffffu, acc[0][i], 2);
    if (t4 < 2) {
      const int t0 = 2 * t4, t1 = t0 + 1;
      if (t0 < n) {
        ws[(static_cast<size_t>(sp) * R_CAP + t0) * M + row_lo] = acc[0][0];
        ws[(static_cast<size_t>(sp) * R_CAP + t0) * M + row_hi] = acc[0][2];
      }
      if (t1 < n) {
        ws[(static_cast<size_t>(sp) * R_CAP + t1) * M + row_lo] = acc[0][1];
        ws[(static_cast<size_t>(sp) * R_CAP + t1) * M + row_hi] = acc[0][3];
      }
    }
  } else {
#pragma unroll
    for (int p = 0; p < NP; ++p) {
      const int t0 = p * 8 + 2 * t4, t1 = t0 + 1;
      if (t0 < n) {
        ws[(static_cast<size_t>(sp) * R_CAP + t0) * M + row_lo] = acc[p][0];
        ws[(static_cast<size_t>(sp) * R_CAP + t0) * M + row_hi] = acc[p][2];
      }
      if (t1 < n) {
        ws[(static_cast<size_t>(sp) * R_CAP + t1) * M + row_lo] = acc[p][1];
        ws[(static_cast<size_t>(sp) * R_CAP + t1) * M + row_hi] = acc[p][3];
      }
    }
  }

  __syncthreads();
  if (tid == 0) {
    __threadfence();
    is_last = (atomicAdd(&g_q8s_cnt[slot][tile], 1u) == static_cast<unsigned>(S_TPL - 1)) ? 1 : 0;
  }
  __syncthreads();
  if (!is_last) return;
  __threadfence();
  for (int idx = tid; idx < M_TILE * n; idx += 128) {
    const int r_loc = idx % M_TILE, tok = idx / M_TILE;
    const int row = tile * M_TILE + r_loc;
    float tot = 0.f;
#pragma unroll
    for (int k = 0; k < S_TPL; ++k) tot += __ldcg(&ws[(static_cast<size_t>(k) * R_CAP + tok) * M + row]);
    const float z = tot * 0.25f;
    t320_off[static_cast<size_t>(tok) * M + row] = __fdividef(z, 1.f + __expf(-z));
  }
  if (tid == 0) g_q8s_cnt[slot][tile] = 0u;
#else
  (void)hdr; (void)row_off; (void)rc; (void)slot; (void)eps; (void)inj_blks; (void)wdn_q8s;
  (void)winj; (void)inj_type; (void)inj_rb; (void)hyp4s; (void)t320_off; (void)inj_off;
#endif
}

template <int R_CAP, int H_DIM = 2560>
__global__ void __launch_bounds__(128, (R_CAP <= 8) ? 6 : 4) hc_up_q8s_imma_ampere_kernel(
    const exec::WindowHeader* hdr, int row_off, int rc, int slot, float eps,
    const uint8_t* __restrict__ wup_q8s, const float* __restrict__ t320_off,
    const float* __restrict__ hyp4s, float* __restrict__ mixed_off) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  const int n_tot = hdr ? hdr->n_rows : (row_off + rc);
  const int n = max(0, min(rc, n_tot - row_off));
  if (n <= 0) return;

  constexpr int M = H_DIM / 8, C_BLKS = H_DIM / 256, NB = M / 32;
  constexpr int ROW_B = (M == 256) ? 272 : 352;
  constexpr int Q_STRIDE = (NB == 8) ? 68 : 84;  // 68%32=4, 84%32=20 -> 0 SMEM bank conflicts across g_id=0..7!
  const int tid = static_cast<int>(threadIdx.x), warp = tid >> 5, lane = tid & 31;
  const int g_id = lane >> 2, t4 = lane & 3;
  const int i_base = static_cast<int>(blockIdx.x) * 16;

  __shared__ int32_t sm_q1[R_CAP][Q_STRIDE];
  __shared__ int32_t sm_q2[R_CAP][Q_STRIDE];
  __shared__ float sm_d1[R_CAP][NB];
  __shared__ float sm_d2[R_CAP][NB];
  __shared__ float rv_sh[R_CAP][4];
  __shared__ float sm_mw[4][16][R_CAP + 1];

  if (tid < R_CAP * 4) {
    const int t = tid >> 2, s = tid & 3;
    float tot = 0.f;
    if (t < n) {
#pragma unroll
      for (int c = 0; c < C_BLKS; ++c) tot += g_q8s_ss4[slot][(t * 4 + s) * C_BLKS + c];
    }
    rv_sh[t][s] = (t < n) ? (rsqrtf(tot / static_cast<float>(H_DIM) + eps) * 0.25f) : 0.f;
  }

  for (int bt = warp; bt < n * NB; bt += 4) {
    const int t = bt / NB;
    const int b = bt - t * NB;
    const float y = __ldg(t320_off + static_cast<size_t>(t) * M + b * 32 + lane);
    float d1 = 0.f, d2 = 0.f;
    q8s_quant32_2limb_warp(y, lane, &sm_q1[t][b * 8], &sm_q2[t][b * 8], d1, d2);
    if (lane == 0) {
      sm_d1[t][b] = d1;
      sm_d2[t][b] = d2;
    }
  }
  if (n < R_CAP) {
    for (int i = tid; i < (R_CAP - n) * NB; i += 128) {
      const int t = n + i / NB;
      const int b = i % NB;
      sm_d1[t][b] = 0.f;
      sm_d2[t][b] = 0.f;
    }
  }
  __syncthreads();

  const int row_lo = warp * H_DIM + i_base + g_id;
  const int row_hi = row_lo + 8;
  const uint8_t* w_lo = wup_q8s + static_cast<size_t>(row_lo) * ROW_B;
  const uint8_t* w_hi = wup_q8s + static_cast<size_t>(row_hi) * ROW_B;
  const uint4 dl8 = wld(reinterpret_cast<const uint4*>(w_lo + M));
  const uint4 dh8 = wld(reinterpret_cast<const uint4*>(w_hi + M));
  uint32_t dl9 = 0, dh9 = 0;
  if constexpr (NB > 8) {
    dl9 = wld(reinterpret_cast<const uint32_t*>(w_lo + M + 16));
    dh9 = wld(reinterpret_cast<const uint32_t*>(w_hi + M + 16));
  }

  constexpr int NP = (R_CAP == 4) ? 1 : (R_CAP / 8);
  float acc[NP][4] = {};

  int32_t a0 = static_cast<int32_t>(wld(reinterpret_cast<const uint32_t*>(w_lo) + t4));
  int32_t a2 = static_cast<int32_t>(wld(reinterpret_cast<const uint32_t*>(w_lo) + 4 + t4));
  int32_t a1 = static_cast<int32_t>(wld(reinterpret_cast<const uint32_t*>(w_hi) + t4));
  int32_t a3 = static_cast<int32_t>(wld(reinterpret_cast<const uint32_t*>(w_hi) + 4 + t4));

#pragma unroll 1
  for (int b = 0; b < NB; ++b) {
    int32_t a0_n = 0, a2_n = 0, a1_n = 0, a3_n = 0;
    if (b + 1 < NB) {
      const uint32_t* p_lo = reinterpret_cast<const uint32_t*>(w_lo + (b + 1) * 32);
      const uint32_t* p_hi = reinterpret_cast<const uint32_t*>(w_hi + (b + 1) * 32);
      a0_n = static_cast<int32_t>(wld(p_lo + t4));
      a2_n = static_cast<int32_t>(wld(p_lo + 4 + t4));
      a1_n = static_cast<int32_t>(wld(p_hi + t4));
      a3_n = static_cast<int32_t>(wld(p_hi + 4 + t4));
    }
    const uint32_t pl = (b < 2) ? dl8.x : (b < 4 ? dl8.y : (b < 6 ? dl8.z : (b < 8 ? dl8.w : dl9)));
    const uint32_t ph = (b < 2) ? dh8.x : (b < 4 ? dh8.y : (b < 6 ? dh8.z : (b < 8 ? dh8.w : dh9)));
    const float d_lo = f16f((b & 1) ? (pl >> 16) : (pl & 0xffffu));
    const float d_hi = f16f((b & 1) ? (ph >> 16) : (ph & 0xffffu));
    const int qoff = b * 8 + t4;

    if constexpr (R_CAP == 4) {
      const int tok_b = g_id & 3;
      const int32_t b0 = (g_id < 4) ? sm_q1[tok_b][qoff] : sm_q2[tok_b][qoff];
      const int32_t b1 = (g_id < 4) ? sm_q1[tok_b][qoff + 4] : sm_q2[tok_b][qoff + 4];
      int32_t c0 = 0, c1 = 0, c2 = 0, c3 = 0;
      vx::gpu::mma_m16n8k32_s32_s8(c0, c1, c2, c3, a0, a1, a2, a3, b0, b1);
      const int tc0 = 2 * (t4 & 1);
      const float dx0 = (t4 < 2) ? sm_d1[tc0][b] : sm_d2[tc0][b];
      const float dx1 = (t4 < 2) ? sm_d1[tc0 + 1][b] : sm_d2[tc0 + 1][b];
      acc[0][0] = fmaf(static_cast<float>(c0), d_lo * dx0, acc[0][0]);
      acc[0][1] = fmaf(static_cast<float>(c1), d_lo * dx1, acc[0][1]);
      acc[0][2] = fmaf(static_cast<float>(c2), d_hi * dx0, acc[0][2]);
      acc[0][3] = fmaf(static_cast<float>(c3), d_hi * dx1, acc[0][3]);
    } else {
#pragma unroll
      for (int p = 0; p < NP; ++p) {
        const int tb = p * 8 + g_id;
        int32_t h0 = 0, h1 = 0, h2 = 0, h3 = 0;
        int32_t l0 = 0, l1 = 0, l2 = 0, l3 = 0;
        vx::gpu::mma_m16n8k32_s32_s8(h0, h1, h2, h3, a0, a1, a2, a3, sm_q1[tb][qoff], sm_q1[tb][qoff + 4]);
        vx::gpu::mma_m16n8k32_s32_s8(l0, l1, l2, l3, a0, a1, a2, a3, sm_q2[tb][qoff], sm_q2[tb][qoff + 4]);
        const int tc0 = p * 8 + 2 * t4;
        const float d1_0 = sm_d1[tc0][b], d2_0 = sm_d2[tc0][b];
        const float d1_1 = sm_d1[tc0 + 1][b], d2_1 = sm_d2[tc0 + 1][b];
        acc[p][0] = fmaf(d_lo, fmaf(static_cast<float>(h0), d1_0, static_cast<float>(l0) * d2_0), acc[p][0]);
        acc[p][1] = fmaf(d_lo, fmaf(static_cast<float>(h1), d1_1, static_cast<float>(l1) * d2_1), acc[p][1]);
        acc[p][2] = fmaf(d_hi, fmaf(static_cast<float>(h2), d1_0, static_cast<float>(l2) * d2_0), acc[p][2]);
        acc[p][3] = fmaf(d_hi, fmaf(static_cast<float>(h3), d1_1, static_cast<float>(l3) * d2_1), acc[p][3]);
      }
    }
    a0 = a0_n; a2 = a2_n; a1 = a1_n; a3 = a3_n;
  }

  if constexpr (R_CAP == 4) {
#pragma unroll
    for (int i = 0; i < 4; ++i) acc[0][i] += __shfl_xor_sync(0xffffffffu, acc[0][i], 2);
    if (t4 < 2) {
      sm_mw[warp][g_id][2 * t4] = acc[0][0];
      sm_mw[warp][g_id][2 * t4 + 1] = acc[0][1];
      sm_mw[warp][g_id + 8][2 * t4] = acc[0][2];
      sm_mw[warp][g_id + 8][2 * t4 + 1] = acc[0][3];
    }
  } else {
#pragma unroll
    for (int p = 0; p < NP; ++p) {
      const int tc = p * 8 + 2 * t4;
      sm_mw[warp][g_id][tc] = acc[p][0];
      sm_mw[warp][g_id][tc + 1] = acc[p][1];
      sm_mw[warp][g_id + 8][tc] = acc[p][2];
      sm_mw[warp][g_id + 8][tc + 1] = acc[p][3];
    }
  }
  __syncthreads();

  for (int idx = tid; idx < 16 * n; idx += 128) {
    const int t = idx >> 4, r = idx & 15;
    const int gi = i_base + r;
    float m = 0.f;
#pragma unroll
    for (int s = 0; s < 4; ++s) {
      const float mw = sm_mw[s][r][t];
      m = fmaf(__fdividef(1.f, 1.f + __expf(-mw)) * rv_sh[t][s],
               __ldg(hyp4s + (static_cast<size_t>(t) * 4 + s) * H_DIM + gi), m);
    }
    mixed_off[static_cast<size_t>(t) * H_DIM + gi] = m;
  }
#else
  (void)hdr; (void)row_off; (void)rc; (void)slot; (void)eps; (void)wup_q8s; (void)t320_off; (void)hyp4s; (void)mixed_off;
#endif
}

inline bool hc_q8s_supported(int dn_nc, int dn_nr, int up_nc, int up_nr, int H, int HC,
                             bool has_inject = false, int inj_type = T_F16, int inj_nc = 10240, int inj_nr = 4) {
  if (!hc_q8s_on() || HC != 4 || (H != 2560 && H != 2048)) return false;
  const int K = 4 * H, M = H / 8;
  const bool inj_ok = !has_inject ||
                      ((inj_type == T_F16 || inj_type == T_BF16 || inj_type == T_F32 || inj_type == T_Q8_0) &&
                       inj_nc == K && inj_nr == 4);
  return dn_nc == K && dn_nr == M && up_nc == M && up_nr == K && inj_ok;
}

template <int H_DIM>
inline void launch_hc_q8s_impl(
    const exec::WindowHeader* hdr, int R,
    const uint8_t* wdn_q8s, const uint8_t* wup_q8s,
    const uint8_t* winj, int inj_type, int64_t inj_rb, bool has_inject,
    const float* norm, float eps, const float* hyper, int ldx,
    float* hyp4s, float* t320, int ldt, float* inj, float* mixed,
    bool pre_ss, cudaStream_t st, bool use_ffn_ss4 = false, bool clear_ffn_ss4 = false,
    bool allow_r1_fuse = false) {
  constexpr int M = H_DIM / 8, C_BLKS = H_DIM / 256, M_TILES = M / 64;
  constexpr int S_TPL = (H_DIM == 2048) ? 32 : 40;
  constexpr int S_TPL_IMMA = S_TPL / 2;
  constexpr int R1_ROWS_CTA = (H_DIM == 2048) ? 3 : 4;
  constexpr int R1_DOWN_BLKS = (M + R1_ROWS_CTA - 1) / R1_ROWS_CTA;
  const int slot = tc2_slot(st);
  const int inj_blks_r1 = has_inject ? 4 : 0;
  const int inj_blks_rn = has_inject ? (4 * kQ8sInjK) : 0;
  const bool use_imma = hc_q8s_imma_on();
  for (int row_off = 0; row_off < R; row_off += 16) {
    const int rc = (R - row_off < 16) ? (R - row_off) : 16;
    const bool use_pre = pre_ss && row_off == 0 && R <= 16;
    const bool use_ffn = use_pre && use_ffn_ss4 && (rc == 1);
    const bool clr_ffn = (row_off == 0) && clear_ffn_ss4 && (rc == 1);
    const float* hyper_off = hyper + static_cast<size_t>(row_off) * static_cast<size_t>(ldx);
    float* t320_off = t320 + static_cast<size_t>(row_off) * static_cast<size_t>(ldt);
    float* inj_off = inj ? (inj + static_cast<size_t>(row_off) * 4) : nullptr;
    float* mixed_off = mixed + static_cast<size_t>(row_off) * H_DIM;
    if (rc == 1 && !use_pre && hc_q8s_r1_dp4a_on()) {
      hc_ss4_r1_q8_ampere_kernel<H_DIM><<<4u, 256, 0, st>>>(
          hdr, row_off, slot, eps, hyper_off, norm, hyp4s);
      hc_down_q8s_r1_dp4a_ampere_kernel<H_DIM><<<static_cast<unsigned>(M + inj_blks_r1), 128, 0, st>>>(
          hdr, row_off, slot, wdn_q8s, has_inject ? winj : nullptr, inj_type, inj_rb, hyp4s, t320_off, inj_off);
      hc_up_q8s_r1_dp4a_ampere_kernel<H_DIM, false><<<static_cast<unsigned>(H_DIM / 8), 128, 0, st>>>(
          hdr, row_off, wup_q8s, t320_off, hyp4s, mixed_off);
      continue;
    }
    if (!use_pre) {
      hc_ss4_hyp4s_ampere_kernel<H_DIM><<<dim3(C_BLKS, static_cast<unsigned>(rc)), 256, 0, st>>>(
          hdr, row_off, rc, slot, hyper_off, norm, hyp4s);
    }
    if (rc == 1) {
      const int fused_g = allow_r1_fuse ? hc_down_up_fuse_grid<H_DIM>() : 0;
      if (fused_g > 0) {
        hc_down_up_r1_ampere_kernel<H_DIM><<<static_cast<unsigned>(fused_g), 256, 0, st>>>(
            hdr, row_off, slot, eps, has_inject, wdn_q8s, wup_q8s, has_inject ? winj : nullptr,
            inj_type, inj_rb, hyp4s, t320_off, inj_off, mixed_off, use_ffn, clr_ffn);
      } else {
        constexpr unsigned kR1DownNT = static_cast<unsigned>(4 * (H_DIM / 512) * 32);
        hc_down_q8s_r1_ampere_kernel<H_DIM, false><<<static_cast<unsigned>(R1_DOWN_BLKS + inj_blks_r1), kR1DownNT, 0, st>>>(
            hdr, row_off, slot, eps, inj_blks_r1, wdn_q8s, has_inject ? winj : nullptr, inj_type, inj_rb, hyp4s,
            t320_off, inj_off, use_ffn, clr_ffn);
        hc_up_q8s_r1_ampere_kernel<H_DIM><<<static_cast<unsigned>(H_DIM / 8), 256, 0, st>>>(
            hdr, row_off, slot, eps, wup_q8s, t320_off, hyp4s, mixed_off, use_ffn);
      }
    } else if (use_imma) {
      const unsigned dn_grid = static_cast<unsigned>(M_TILES * S_TPL_IMMA + inj_blks_rn);
      if (rc <= 4) {
        hc_down_q8s_imma_ampere_kernel<4, H_DIM><<<dn_grid, 128, 0, st>>>(
            hdr, row_off, rc, slot, eps, inj_blks_rn, wdn_q8s, has_inject ? winj : nullptr, inj_type, inj_rb, hyp4s, t320_off, inj_off);
        hc_up_q8s_imma_ampere_kernel<4, H_DIM><<<static_cast<unsigned>(H_DIM / 16), 128, 0, st>>>(
            hdr, row_off, rc, slot, eps, wup_q8s, t320_off, hyp4s, mixed_off);
      } else if (rc <= 8) {
        hc_down_q8s_imma_ampere_kernel<8, H_DIM><<<dn_grid, 128, 0, st>>>(
            hdr, row_off, rc, slot, eps, inj_blks_rn, wdn_q8s, has_inject ? winj : nullptr, inj_type, inj_rb, hyp4s, t320_off, inj_off);
        hc_up_q8s_imma_ampere_kernel<8, H_DIM><<<static_cast<unsigned>(H_DIM / 16), 128, 0, st>>>(
            hdr, row_off, rc, slot, eps, wup_q8s, t320_off, hyp4s, mixed_off);
      } else {
        hc_down_q8s_imma_ampere_kernel<16, H_DIM><<<dn_grid, 128, 0, st>>>(
            hdr, row_off, rc, slot, eps, inj_blks_rn, wdn_q8s, has_inject ? winj : nullptr, inj_type, inj_rb, hyp4s, t320_off, inj_off);
        hc_up_q8s_imma_ampere_kernel<16, H_DIM><<<static_cast<unsigned>(H_DIM / 16), 128, 0, st>>>(
            hdr, row_off, rc, slot, eps, wup_q8s, t320_off, hyp4s, mixed_off);
      }
    } else if (rc <= 4) {
      hc_down_q8s_mma_ampere_kernel<4, H_DIM><<<static_cast<unsigned>(M_TILES * S_TPL + inj_blks_rn), 128, 0, st>>>(
          hdr, row_off, rc, slot, eps, inj_blks_rn, wdn_q8s, has_inject ? winj : nullptr, inj_type, inj_rb, hyp4s, t320_off, inj_off);
      hc_up_q8s_mma_ampere_kernel<4, H_DIM><<<static_cast<unsigned>(H_DIM / 16), 128, 0, st>>>(
          hdr, row_off, rc, slot, eps, wup_q8s, t320_off, hyp4s, mixed_off);
    } else if (rc <= 8) {
      if (hc_q8s_1limb_on() && gemv2_sm61_dp4a_flag() != 0) {
        hc_down_q8s_mma_ampere_kernel<8, H_DIM, true><<<static_cast<unsigned>(M_TILES * S_TPL + inj_blks_rn), 128, 0, st>>>(
            hdr, row_off, rc, slot, eps, inj_blks_rn, wdn_q8s, has_inject ? winj : nullptr, inj_type, inj_rb, hyp4s, t320_off, inj_off);
        hc_up_q8s_mma_ampere_kernel<8, H_DIM, true><<<static_cast<unsigned>(H_DIM / 16), 128, 0, st>>>(
            hdr, row_off, rc, slot, eps, wup_q8s, t320_off, hyp4s, mixed_off);
      } else {
        hc_down_q8s_mma_ampere_kernel<8, H_DIM, false><<<static_cast<unsigned>(M_TILES * S_TPL + inj_blks_rn), 128, 0, st>>>(
            hdr, row_off, rc, slot, eps, inj_blks_rn, wdn_q8s, has_inject ? winj : nullptr, inj_type, inj_rb, hyp4s, t320_off, inj_off);
        hc_up_q8s_mma_ampere_kernel<8, H_DIM, false><<<static_cast<unsigned>(H_DIM / 16), 128, 0, st>>>(
            hdr, row_off, rc, slot, eps, wup_q8s, t320_off, hyp4s, mixed_off);
      }
    } else {
      if (hc_q8s_1limb_on() && gemv2_sm61_dp4a_flag() != 0) {
        hc_down_q8s_mma_ampere_kernel<16, H_DIM, true><<<static_cast<unsigned>(M_TILES * S_TPL + inj_blks_rn), 128, 0, st>>>(
            hdr, row_off, rc, slot, eps, inj_blks_rn, wdn_q8s, has_inject ? winj : nullptr, inj_type, inj_rb, hyp4s, t320_off, inj_off);
        hc_up_q8s_mma_ampere_kernel<16, H_DIM, true><<<static_cast<unsigned>(H_DIM / 16), 128, 0, st>>>(
            hdr, row_off, rc, slot, eps, wup_q8s, t320_off, hyp4s, mixed_off);
      } else {
        hc_down_q8s_mma_ampere_kernel<16, H_DIM, false><<<static_cast<unsigned>(M_TILES * S_TPL + inj_blks_rn), 128, 0, st>>>(
            hdr, row_off, rc, slot, eps, inj_blks_rn, wdn_q8s, has_inject ? winj : nullptr, inj_type, inj_rb, hyp4s, t320_off, inj_off);
        hc_up_q8s_mma_ampere_kernel<16, H_DIM, false><<<static_cast<unsigned>(H_DIM / 16), 128, 0, st>>>(
            hdr, row_off, rc, slot, eps, wup_q8s, t320_off, hyp4s, mixed_off);
      }
    }
  }
}

inline void launch_hc_q8s(
    const exec::WindowHeader* hdr, int R,
    const uint8_t* wdn_q8s, const uint8_t* wup_q8s,
    const uint8_t* winj, int inj_type, int64_t inj_rb, bool has_inject,
    const float* norm, float eps, const float* hyper, int ldx,
    float* hyp4s, float* t320, int ldt, float* inj, float* mixed,
    bool pre_ss, cudaStream_t st, int H = 2560,
    bool use_ffn_ss4 = false, bool clear_ffn_ss4 = false, bool allow_r1_fuse = false) {
  if (H == 2048) {
    launch_hc_q8s_impl<2048>(hdr, R, wdn_q8s, wup_q8s, winj, inj_type, inj_rb, has_inject,
                             norm, eps, hyper, ldx, hyp4s, t320, ldt, inj, mixed, pre_ss, st,
                             use_ffn_ss4, clear_ffn_ss4, allow_r1_fuse);
  } else {
    launch_hc_q8s_impl<2560>(hdr, R, wdn_q8s, wup_q8s, winj, inj_type, inj_rb, has_inject,
                             norm, eps, hyper, ldx, hyp4s, t320, ldt, inj, mixed, pre_ss, st,
                             use_ffn_ss4, clear_ffn_ss4, allow_r1_fuse);
  }
}

inline constexpr bool l1x_try_launch(int, const GemvArgs&, int, cudaStream_t) { return false; }
inline constexpr bool try_launch_router_f16_hilo(int, const GemvArgs&, int, cudaStream_t) { return false; }
inline void init_device() {}

}  // namespace vx::kern::dense::p15

namespace vx::kern::dense::hc_tc {

inline constexpr int kSlots = kTc2Slots;
inline constexpr int kBf16MaxTiles = 64;   // covers M <= 1024 (router 512+1 / 256+1, shared expert 640 / 512)
inline constexpr int kBf16MaxSplits = 8;
inline constexpr int kBf16MaxR = 16;
inline constexpr int kBf16WsFloats = kBf16MaxTiles * kBf16MaxSplits * 16 * kBf16MaxR;

// Placeholder device symbols so multi-GPU fused kernels compile cleanly; never written when hc_tc_fp16_on() == false.
__device__ __half g_hc_xnh[1][1];
__device__ float g_hc_xnscl[1][1];

// Static Split-K reduction workspace for native Ampere BF16 TC router/GEMM (6 slots x 512 KiB = 3 MiB).
static __device__ float g_bf16_ws[kSlots][kBf16WsFloats];
static __device__ unsigned g_bf16_cnt[kSlots][kBf16MaxTiles];

__device__ __forceinline__ void f32x2_to_bf16x2_hilo(float x0, float x1, uint32_t& hi, uint32_t& lo) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  const __nv_bfloat162_raw h2 = __floats2bfloat162_rn(x0, x1);
  hi = static_cast<uint32_t>(h2.x) | (static_cast<uint32_t>(h2.y) << 16);
  const float r0 = x0 - __uint_as_float(static_cast<uint32_t>(h2.x) << 16);
  const float r1 = x1 - __uint_as_float(static_cast<uint32_t>(h2.y) << 16);
  const __nv_bfloat162_raw l2 = __floats2bfloat162_rn(r0, r1);
  lo = static_cast<uint32_t>(l2.x) | (static_cast<uint32_t>(l2.y) << 16);
#else
  (void)x0;
  (void)x1;
  hi = 0u;
  lo = 0u;
#endif
}

template <int R_CAP>
__global__ void __launch_bounds__(128, 4)
bf16_tc_ampere_kernel(const GemvArgs a, int slot) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  static_assert(R_CAP == 4 || R_CAP == 8 || R_CAP == 16, "bf16_tc_ampere_kernel supports R_CAP in {4, 8, 16}");

  const int n_act = active_rows(a.hdr, a.rows, R_CAP);
  if (n_act <= 0) return;

  __shared__ float sm_red[4][16][R_CAP + 1];  // +1 pad prevents bank conflicts on reduction
  __shared__ int s_last;

  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int g_id = lane >> 2;
  const int t4 = lane & 3;
  const int tile_m = static_cast<int>(blockIdx.x);
  const int split_id = static_cast<int>(blockIdx.y);
  const int S = static_cast<int>(gridDim.y);

  auto row_w_ptr = [&](int row) -> const uint32_t* {
    int r = (row < a.total_rows) ? row : (a.total_rows - 1);
    int s = 0;
    while (s + 1 < a.nseg && r >= a.seg[s].rows) r -= a.seg[s++].rows;
    return reinterpret_cast<const uint32_t*>(a.seg[s].w + static_cast<int64_t>(r) * a.seg[s].row_bytes);
  };
  const uint32_t* w_lo = row_w_ptr(tile_m * 16 + g_id);
  const uint32_t* w_hi = row_w_ptr(tile_m * 16 + g_id + 8);

  const int total_k64 = a.ncols >> 6;
  const int c0 = (total_k64 * split_id) / S;
  const int c1 = (total_k64 * (split_id + 1)) / S;
  const int k_beg = c0 * 64 + warp * 16;
  const int k_end = c1 * 64;

  if constexpr (R_CAP == 4) {
    const int tok_b = ((g_id & 3) < n_act) ? (g_id & 3) : 0;
    const float* xb = a.x + static_cast<int64_t>(tok_b) * a.ldx;
    const bool is_lo = (g_id >= 4);
    float d[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (int k = k_beg; k < k_end; k += 64) {
      const int k_u32 = k >> 1;
      const uint32_t a0 = __ldg(w_lo + k_u32 + t4);
      const uint32_t a2 = __ldg(w_lo + k_u32 + 4 + t4);
      const uint32_t a1 = __ldg(w_hi + k_u32 + t4);
      const uint32_t a3 = __ldg(w_hi + k_u32 + 4 + t4);
      const float2 x0 = __ldg(reinterpret_cast<const float2*>(xb + k + 2 * t4));
      const float2 x1 = __ldg(reinterpret_cast<const float2*>(xb + k + 8 + 2 * t4));
      uint32_t hi0, lo0, hi1, lo1;
      f32x2_to_bf16x2_hilo(x0.x, x0.y, hi0, lo0);
      f32x2_to_bf16x2_hilo(x1.x, x1.y, hi1, lo1);
      vx::gpu::mma_m16n8k16_f32_bf16(d[0], d[1], d[2], d[3], a0, a1, a2, a3,
                                     is_lo ? lo0 : hi0, is_lo ? lo1 : hi1);
    }
#pragma unroll
    for (int i = 0; i < 4; ++i) d[i] += __shfl_xor_sync(0xFFFFFFFFu, d[i], 2);
    if (t4 < 2) {
      sm_red[warp][g_id][2 * t4] = d[0];
      sm_red[warp][g_id][2 * t4 + 1] = d[1];
      sm_red[warp][g_id + 8][2 * t4] = d[2];
      sm_red[warp][g_id + 8][2 * t4 + 1] = d[3];
    }
  } else {
    constexpr int NP = R_CAP / 8;
    const float* xb[NP];
#pragma unroll
    for (int p = 0; p < NP; ++p) {
      const int tok = p * 8 + g_id;
      xb[p] = a.x + static_cast<int64_t>(tok < n_act ? tok : 0) * a.ldx;
    }
    float d_hi[NP][4] = {};
    float d_lo[NP][4] = {};
    for (int k = k_beg; k < k_end; k += 64) {
      const int k_u32 = k >> 1;
      const uint32_t a0 = __ldg(w_lo + k_u32 + t4);
      const uint32_t a2 = __ldg(w_lo + k_u32 + 4 + t4);
      const uint32_t a1 = __ldg(w_hi + k_u32 + t4);
      const uint32_t a3 = __ldg(w_hi + k_u32 + 4 + t4);
#pragma unroll
      for (int p = 0; p < NP; ++p) {
        const float2 x0 = __ldg(reinterpret_cast<const float2*>(xb[p] + k + 2 * t4));
        const float2 x1 = __ldg(reinterpret_cast<const float2*>(xb[p] + k + 8 + 2 * t4));
        uint32_t hi0, lo0, hi1, lo1;
        f32x2_to_bf16x2_hilo(x0.x, x0.y, hi0, lo0);
        f32x2_to_bf16x2_hilo(x1.x, x1.y, hi1, lo1);
        vx::gpu::mma_m16n8k16_f32_bf16(d_hi[p][0], d_hi[p][1], d_hi[p][2], d_hi[p][3], a0, a1, a2, a3, hi0, hi1);
        vx::gpu::mma_m16n8k16_f32_bf16(d_lo[p][0], d_lo[p][1], d_lo[p][2], d_lo[p][3], a0, a1, a2, a3, lo0, lo1);
      }
    }
#pragma unroll
    for (int p = 0; p < NP; ++p) {
      const int c0_tok = p * 8 + 2 * t4;
      sm_red[warp][g_id][c0_tok] = d_hi[p][0] + d_lo[p][0];
      sm_red[warp][g_id][c0_tok + 1] = d_hi[p][1] + d_lo[p][1];
      sm_red[warp][g_id + 8][c0_tok] = d_hi[p][2] + d_lo[p][2];
      sm_red[warp][g_id + 8][c0_tok + 1] = d_hi[p][3] + d_lo[p][3];
    }
  }

  __syncthreads();

  auto store_out = [&](int row, int tok, float val) {
    if (tok >= n_act || row >= a.total_rows) return;
    int r = row;
    int s = 0;
    while (s + 1 < a.nseg && r >= a.seg[s].rows) r -= a.seg[s++].rows;
    a.seg[s].y[static_cast<int64_t>(tok) * a.seg[s].ldy + r] = val;
  };

  if (S == 1) {
    for (int idx = tid; idx < 16 * R_CAP; idx += 128) {
      const int r_loc = idx / R_CAP;
      const int tok = idx - r_loc * R_CAP;
      const float val = (sm_red[0][r_loc][tok] + sm_red[1][r_loc][tok]) +
                        (sm_red[2][r_loc][tok] + sm_red[3][r_loc][tok]);
      store_out(tile_m * 16 + r_loc, tok, val);
    }
    return;
  }

  const int ws_tile_base = (tile_m * S + split_id) * 16 * R_CAP;
  for (int idx = tid; idx < 16 * R_CAP; idx += 128) {
    const int r_loc = idx / R_CAP;
    const int tok = idx - r_loc * R_CAP;
    const float val = (sm_red[0][r_loc][tok] + sm_red[1][r_loc][tok]) +
                      (sm_red[2][r_loc][tok] + sm_red[3][r_loc][tok]);
    g_bf16_ws[slot][ws_tile_base + idx] = val;
  }
  __syncthreads();
  if (tid == 0) {
    __threadfence();
    s_last = (atomicAdd(&g_bf16_cnt[slot][tile_m], 1u) == static_cast<unsigned>(S - 1)) ? 1 : 0;
  }
  __syncthreads();
  if (!s_last) return;
  if (tid == 0) g_bf16_cnt[slot][tile_m] = 0u;
  for (int idx = tid; idx < 16 * R_CAP; idx += 128) {
    const int r_loc = idx / R_CAP;
    const int tok = idx - r_loc * R_CAP;
    if (tok < n_act && tile_m * 16 + r_loc < a.total_rows) {
      float sum = 0.0f;
      for (int sp = 0; sp < S; ++sp) {
        sum += __ldcg(&g_bf16_ws[slot][(tile_m * S + sp) * 16 * R_CAP + idx]);
      }
      store_out(tile_m * 16 + r_loc, tok, sum);
    }
  }
#else
  (void)a;
  (void)slot;
#endif
}

inline bool compiled_bf16_tc_sm80(int dev) {
  if (dev < 0 || dev >= 64) return false;
  static std::atomic<int> s_ok[64] = {};
  const int cached = s_ok[dev].load(std::memory_order_relaxed);
  if (cached != 0) return cached > 0;
  cudaFuncAttributes fa{};
  if (cudaFuncGetAttributes(&fa, bf16_tc_ampere_kernel<4>) != cudaSuccess) {
    (void)cudaGetLastError();
    s_ok[dev].store(-1, std::memory_order_relaxed);
    return false;
  }
  const bool ok = fa.binaryVersion >= 80 && fa.ptxVersion >= 80;
  s_ok[dev].store(ok ? 1 : -1, std::memory_order_relaxed);
  return ok;
}

inline constexpr bool hc_tc_on() { return false; }
inline constexpr bool hc_tc_fp16_on() { return false; }
inline constexpr int hc_tc_min_r() { return 999; }
inline constexpr bool router_f16_tc_on() { return false; }
inline constexpr int router_f16_min_r() { return 999; }
inline constexpr bool q8_tc_on() { return false; }

inline int router_bf16_tc_mode() {
  static const int env = [] {
    const char* e = std::getenv("VX_ROUTER_BF16_TC");
    return (e && *e) ? std::atoi(e) : 1;  // default ON on Ampere sm_80+
  }();
  return env;
}

inline constexpr bool hc_tc_supported(int, int, int, bool, int, int, int, int, int) { return false; }

inline bool try_launch_router_bf16_tc(int type, const GemvArgs& a, int rc, cudaStream_t st) {
  if (router_bf16_tc_mode() <= 0 || type != T_BF16 || rc < 2 || rc > 16) return false;
  if (a.ncols <= 0 || (a.ncols % 64) != 0 || a.total_rows <= 0 || a.nseg <= 0) return false;
  if ((a.ldx & 1) != 0 || (reinterpret_cast<uintptr_t>(a.x) & 7u) != 0) return false;
  for (int s = 0; s < a.nseg; ++s) {
    if (a.seg[s].epi != EPI_NONE) return false;
    if ((reinterpret_cast<uintptr_t>(a.seg[s].w) & 3u) != 0 || (a.seg[s].row_bytes & 3) != 0) return false;
  }
  int dev = 0;
  if (cudaGetDevice(&dev) != cudaSuccess || dev < 0) return false;
  if (vx::arch::ampere::device_cc_code(dev) < 80 || !compiled_bf16_tc_sm80(dev)) return false;

  const int tiles_m = (a.total_rows + 15) >> 4;
  const int total_k64 = a.ncols >> 6;
  int S = 1;
  if (tiles_m <= kBf16MaxTiles && total_k64 >= 2) {
    const int sms = vx::arch::ampere::device_sm_count(dev);
    const int want_s = (sms + tiles_m - 1) / tiles_m;
    S = std::clamp(want_s, 1, std::min(kBf16MaxSplits, total_k64));
  }
  const int slot = (S > 1) ? tc2_slot(st) : 0;
  const dim3 grid(static_cast<unsigned>(tiles_m), static_cast<unsigned>(S));
  if (rc <= 4) {
    bf16_tc_ampere_kernel<4><<<grid, 128, 0, st>>>(a, slot);
  } else if (rc <= 8) {
    bf16_tc_ampere_kernel<8><<<grid, 128, 0, st>>>(a, slot);
  } else {
    bf16_tc_ampere_kernel<16><<<grid, 128, 0, st>>>(a, slot);
  }
  return true;
}

inline bool try_launch_f16_or_q8_tc(int type, const GemvArgs& a, int rc, cudaStream_t st) {
  // Route small/medium T_BF16 projections (MoE router + shg [512+1 / 256+1], shared expert <= 1024 rows)
  // through native Ampere BF16 Tensor Cores at R=2..16; larger T_BF16 shapes are governed by cold-L2 TC2 autotune.
  if (type == T_BF16 && rc >= 2 && rc <= 16 && a.total_rows <= 1024) {
    return try_launch_router_bf16_tc(type, a, rc, st);
  }
  return false;
}

inline void init_device() {}

inline void launch_hc_tc(
    const GemvArgs&, const uint8_t*, int64_t,
    const float*, float, int, float*, float*, int,
    const float*, int, float*, int, cudaStream_t,
    bool = false) {}

}  // namespace vx::kern::dense::hc_tc
