#pragma once
// src/arch/ampere/r5_mega_ampere.cuh
// Round 5 Native Ampere (sm_80 / sm_86) Persistent Cooperative Mega-Kernels for R=1 Decode:
//   Eliminates the ~700-900 sequential CUDA Graph kernel launch-drain wall & 160 cross-stream events
//   by fusing entire decode phases into high-occupancy (6 CTAs/SM, <=80 regs, 0 spills) cooperative
//   kernels using hardware cg::this_grid().sync():
//
//   1. hc_q8s_r1_mega_kernel:
//        Fuses [hc_ss4_hyp4s] -> hc_down_q8s + inject -> hc_up_q8s + mix (2-3 kernels -> 1).
//        Works in All-VRAM, S3 hybrid offload, and S7 multi-GPU.
//
//   2. ampere_r1_gdn_mega_kernel:
//        Fuses gdn_inputs (qkv+z RW=2 + alpha/beta) -> gdn_conv -> gdn_step (0 atomics) ->
//        gdn_out_norm -> w.out (KS=4, RW=2 zero-tail) + inject + optional hc_ffn hyp4s & flat ss4
//        (5-8 kernels -> 1 single cooperative launch!). Works in BOTH All-VRAM and S3 hybrid offload.
//
//   3. ampere_r1_moe_nexthc_mega_kernel (SINGLE __global__ instantiation via __noinline__ phase helpers!):
//        Fuses HcFfn -> [Router BF16 || shg || FitqAct128 quant(mixed) || Shared GU+SiLU Q8_0] ->
//        [Top-K+Groups || Shared Down Q8_0] -> FITQ Routed GU+SwiGLU -> Flat hbuf->FitqAct128 ->
//        FITQ Routed Down -> moe_combine_ss4 -> [Next Layer HcAttn or HcOut]
//        (13 kernels + 4 cross-stream CUDA events -> 1 single cooperative launch!).
//
//   Controlled by VX_R5_MEGA bitmask (default 0xF on sm_80+ when cooperative launch is supported;
//   bit 0 = HC mega, bit 1 = GDN mega, bit 2 = MoE+NextHC mega, bit 3 = QSA mega; 0 = disable all).
//   Strict Default non-invariant mode only; Mode::Reproducible & Mode::Exact remain untouched.

#if defined(_MSC_VER) && !defined(CCCL_IGNORE_MSVC_TRADITIONAL_PREPROCESSOR_WARNING)
#define CCCL_IGNORE_MSVC_TRADITIONAL_PREPROCESSOR_WARNING
#endif
#include <cooperative_groups.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <cstdlib>

#include "gpu/arch_policy.cuh"
#include "kern/ops.cuh"
#include "kern/kv_q8.cuh"
#include "kern/fitq_kernels.cuh"
#include "kern/fitq_cg16.cuh"

namespace vx::arch::ampere::r5 {

namespace cg = cooperative_groups;
using vx::kern::Dims;
using vx::kern::MoeStats;
using vx::kern::T_F16;
using vx::kern::T_F32;
using vx::kern::T_BF16;
using vx::kern::T_Q8_0;
using vx::kern::T_FITQ_T2;
using vx::kern::T_FITQ_T2P5;
using vx::kern::T_FITQ_T3;
using vx::kern::T_FITQ_T3P5;
using vx::kern::T_FITQ_T4;
using vx::kern::T_FITQ_T5;

inline int r5_device_cc(int dev = -1) {
  if (dev < 0) { dev = 0; (void)cudaGetDevice(&dev); }
  return vx::gpu::device_arch_traits(dev).cc;
}

inline int r5_device_sms(int dev = -1) {
  if (dev < 0) { dev = 0; (void)cudaGetDevice(&dev); }
  static std::atomic<int> s_sms[64] = {};
  if (dev >= 0 && dev < 64) {
    const int c = s_sms[dev].load(std::memory_order_relaxed);
    if (c > 0) return c;
  }
  int sms = 0;
  if (dev >= 0 && dev < 64 && cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev) == cudaSuccess && sms > 0) {
    s_sms[dev].store(sms, std::memory_order_relaxed);
    return sms;
  }
  return 80;
}

inline int r5_mega_mask_for(bool all_vram) {
  static const int env_mask = [] {
    const char* e = std::getenv("VX_R5_MEGA");
    if (e && *e) return std::atoi(e);
    return -1;  // auto: All-VRAM (n_ram == 0) -> 15, S3 hybrid offload (n_ram > 0) -> 0
  }();
  if (env_mask >= 0) return env_mask;
  (void)all_vram;
  // On 108-SM A100, cudaLaunchCooperativeKernel inside CUDA Graphs imposes full-GPU drain barriers
  // that outweigh launch savings vs non-cooperative CUDA Graph nodes. Keep opt-in via VX_R5_MEGA=<mask>.
  return 0;
}

inline int r5_mega_mask() { return r5_mega_mask_for(true); }

inline bool r5_hc_mega_on_for(bool all_vram) { return (r5_mega_mask_for(all_vram) & 1) != 0 && r5_device_cc() >= 80; }
inline bool r5_gdn_mega_on_for(bool all_vram) { return (r5_mega_mask_for(all_vram) & 2) != 0 && r5_device_cc() >= 80; }
inline bool r5_moe_mega_on_for(bool all_vram) { return (r5_mega_mask_for(all_vram) & 4) != 0 && r5_device_cc() >= 80; }
inline bool r5_qsa_mega_on_for(bool all_vram) { return (r5_mega_mask_for(all_vram) & 8) != 0 && r5_device_cc() >= 80; }

inline bool r5_hc_mega_on() { return r5_hc_mega_on_for(true); }
inline bool r5_gdn_mega_on() { return r5_gdn_mega_on_for(true); }
inline bool r5_moe_mega_on() { return r5_moe_mega_on_for(true); }
inline bool r5_qsa_mega_on() { return r5_qsa_mega_on_for(true); }

inline bool device_coop_supported(int dev = -1) {
  if (dev < 0) { dev = 0; (void)cudaGetDevice(&dev); }
  if (dev < 0 || dev >= 64) return false;
  static std::atomic<int> s_coop[64] = {};
  const int c = s_coop[dev].load(std::memory_order_relaxed);
  if (c != 0) return c > 0;
  int attr = 0;
  const bool ok = (cudaDeviceGetAttribute(&attr, cudaDevAttrCooperativeLaunch, dev) == cudaSuccess) && (attr != 0);
  if (!ok) (void)cudaGetLastError();
  s_coop[dev].store(ok ? 1 : -1, std::memory_order_relaxed);
  return ok;
}

template <typename KernelFn>
inline void ensure_r5_carveout(KernelFn fn, int pct = 75) {
  if (pct < 0) return;  // -1: preserve default 48 KB carveout (avoids carveout-switch drains in S3 hybrid mode)
  int dev = 0;
  if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) dev = 0;
  static std::atomic<int> s_pct[64] = {};
  if (s_pct[dev].load(std::memory_order_relaxed) == pct + 1) return;
  // Unify L1/SMEM carveout across ALL R5 mega-kernels in All-VRAM mode to avoid Ampere's ~16us hardware
  // carveout-switch SM drain while maintaining full 6 CTAs/SM for all FITQ formats.
  (void)cudaFuncSetAttribute(fn, cudaFuncAttributePreferredSharedMemoryCarveout, pct);
  (void)cudaGetLastError();
  s_pct[dev].store(pct + 1, std::memory_order_relaxed);
}

template <typename KernelFn>
inline int coop_grid_for(KernelFn fn, int block_threads, int max_blocks, size_t dyn_smem = 0, int dev = -1, int carveout_pct = 75) {
  if (dev < 0) { dev = 0; (void)cudaGetDevice(&dev); }
  if (dev < 0 || dev >= 64 || !device_coop_supported(dev)) return 0;
  ensure_r5_carveout(fn, carveout_pct);
  struct GridCache {
    std::atomic<int> cap{0};
    std::atomic<size_t> smem{0};
    std::atomic<int> pct{-999};
  };
  static GridCache s_cache[64]{};
  auto& ce = s_cache[dev];
  int cap = ce.cap.load(std::memory_order_acquire);
  if (cap > 0 && ce.smem.load(std::memory_order_relaxed) == dyn_smem &&
      ce.pct.load(std::memory_order_relaxed) == carveout_pct) {
    return std::max(1, std::min(cap, max_blocks));
  }
  const int sms = r5_device_sms(dev);
  int bps = 0;
  if (cudaOccupancyMaxActiveBlocksPerMultiprocessor(&bps, fn, block_threads, dyn_smem) != cudaSuccess || bps <= 0) {
    (void)cudaGetLastError();
    return 0;
  }
  cap = sms * bps;
  ce.smem.store(dyn_smem, std::memory_order_relaxed);
  ce.pct.store(carveout_pct, std::memory_order_relaxed);
  ce.cap.store(cap, std::memory_order_release);
  return std::max(1, std::min(cap, max_blocks));
}

// Per-slot L2-hot flat reduction & routing state (zero atomics across grid!)
inline constexpr int kR5Slots = 8;
inline constexpr int kR5MaxGrid = 1024;

static __device__ float g_r5_rv[kR5Slots][4];
static __device__ float g_r5_ss4_cta[kR5Slots][4][kR5MaxGrid];
static __device__ float g_r5_gdn_ss[kR5Slots][64 * 4];
static __device__ uint64_t g_r5_grp_ptr[kR5Slots][16];
static __device__ int32_t g_r5_ent_dst[kR5Slots][16];
static __device__ int32_t g_r5_ng[kR5Slots];
// Dynamic warp work-stealing counters (zero static wave tail across 28..108 SMs!)
static __device__ unsigned g_r5_work[kR5Slots][8];
// L2-hot 2-limb Q8_1 quantized hyp4s (16-20 KB/slot -> 2x less L1/L2 traffic & 6x less ALU in hc_down!)
static __device__ __align__(16) uint4 g_r5_hc_xq[kR5Slots][320 * 4];
static __device__ float2 g_r5_hc_xd[kR5Slots][320];

// Exact dynamic SMEM bytes needed by ampere_r1_moe_nexthc_mega_kernel for (gu_type, dn_type).
inline size_t r5_fitq_block_bytes(int ftype) {
  switch (ftype) {
    case T_FITQ_T2:   return vx::quant::fitq::Traits<T_FITQ_T2>::kBlockBytes;
    case T_FITQ_T2P5: return vx::quant::fitq::Traits<T_FITQ_T2P5>::kBlockBytes;
    case T_FITQ_T3:   return vx::quant::fitq::Traits<T_FITQ_T3>::kBlockBytes;
    case T_FITQ_T3P5: return vx::quant::fitq::Traits<T_FITQ_T3P5>::kBlockBytes;
    case T_FITQ_T4:   return vx::quant::fitq::Traits<T_FITQ_T4>::kBlockBytes;
    case T_FITQ_T5:   return vx::quant::fitq::Traits<T_FITQ_T5>::kBlockBytes;
    default:          return 82;
  }
}

inline size_t r5_moe_smem_bytes(int gu_type, int dn_type) {
  const size_t bbg = r5_fitq_block_bytes(gu_type);
  const size_t bbd = r5_fitq_block_bytes(dn_type);
  const size_t sm_wg = (((8 * bbg + 32) >> 4) << 2);
  const size_t sm_wd = (((2 * 5 * bbd + 32) >> 4) << 2);
  const size_t bg = 4ull * 2ull * 2ull * sm_wg * sizeof(uint32_t);
  const size_t bd = 4ull * 2ull * sm_wd * sizeof(uint32_t);
  return std::max(bg, bd);
}

// =================================================================================================
// Shared POD Parameter Structs
// =================================================================================================
struct R5HcDesc {
  const uint8_t* wdn_q8s = nullptr;
  const uint8_t* wup_q8s = nullptr;
  const uint8_t* winj = nullptr;
  const float* norm = nullptr;
  int64_t inj_rb = 0;
  int inj_type = T_F16;
  int has_inject = 0;
};

struct R5GdnParams {
  const exec::WindowHeader* hdr = nullptr;
  const exec::Row* rows = nullptr;
  const exec::RequestSlot* slots = nullptr;
  kern::Pools P{};
  Dims D{};
  int gl = 0;
  int slot = 0;
  int ab_type = T_BF16;
  // Inputs
  const float* mixed = nullptr;
  const uint8_t* w_qkv = nullptr;
  int64_t rb_qkv = 0;
  const uint8_t* w_z = nullptr;
  int64_t rb_z = 0;
  const uint8_t* w_alpha = nullptr;
  int64_t rb_alpha = 0;
  const uint8_t* w_beta = nullptr;
  int64_t rb_beta = 0;
  const float* conv_w = nullptr;
  const float* A = nullptr;
  const float* dt_bias = nullptr;
  const float* ssm_norm = nullptr;
  const uint8_t* w_out = nullptr;
  int64_t rb_out = 0;
  // Scratch & state buffers
  float* qkvb = nullptr;
  float* zb = nullptr;
  float* ab_a = nullptr;
  float* ab_b = nullptr;
  float* conv_out = nullptr;
  float* ob = nullptr;
  float* ob2 = nullptr;
  const float* inj = nullptr;
  float* hyper = nullptr;
  // Optional fused pre-norm for next HcFfn (non-null => writes hyp4s + g_r5_rv[slot]!)
  const float* ffn_nw = nullptr;
  float* hyp4s = nullptr;
};

struct R5MoeMegaParams {
  const exec::WindowHeader* hdr = nullptr;
  Dims D{};
  int layer = 0;
  int slot = 0;
  int gu_type = T_FITQ_T3P5;
  int dn_type = T_FITQ_T4;
  int pre_ss = 0;       // 1 if hyp4s & g_r5_rv[slot] are already ready for HcFfn
  int run_next_hc = 0;  // 1 to also execute next_hc (HcAttn of layer+1 or HcOut)
  int has_next_nw = 0;  // 1 if next_hc.norm is valid for moe_combine_ss4 pre-norm
  int bump_windows = 1;
  // Optional external legacy ss4 pointer (if pre_ss==1 and pre_ss came from legacy moe_combine_ss4)
  const float* legacy_ss4 = nullptr;
  // Current layer HcFfn
  R5HcDesc hc_ffn{};
  // Next layer HcAttn (or HcOut)
  R5HcDesc hc_next{};
  // Router + Shared Expert (Q8_0) + Routed Experts (FITQ All-VRAM)
  const uint8_t* w_router = nullptr;  // BF16 [n_expert, H]
  int64_t rb_router = 0;
  const float* w_shg = nullptr;       // F32 [1, H]
  const uint8_t* w_gate_sh = nullptr; // Q8_0 [fs, H]
  const uint8_t* w_up_sh = nullptr;   // Q8_0 [fs, H]
  int64_t rb_sh_gu = 0;
  const uint8_t* w_down_sh = nullptr; // Q8_0 [H, fs]
  int64_t rb_sh_dn = 0;
  int fs = 0;
  const uint64_t* d_vram_ptr = nullptr;
  int64_t up_off = 0;
  int64_t down_off = 0;
  int64_t gu_row = 0;
  int64_t down_row = 0;
  // Buffers
  float* hyper = nullptr;
  float* hyp4s = nullptr;
  float* t320 = nullptr;
  float* inj = nullptr;
  float* mixed = nullptr;
  float* rlog = nullptr;
  float* shl = nullptr;
  int32_t* chosen = nullptr;
  float* wts = nullptr;
  float* sg = nullptr;
  uint64_t* cell_ptr = nullptr;
  MoeStats* stats = nullptr;
  vx::kern::fitq_k::FitqAct128* xq = nullptr;
  float* hbuf_entries = nullptr;
  vx::kern::fitq_k::FitqAct128* hq = nullptr;
  float* dbuf = nullptr;
  float* hs = nullptr;
  float* ds = nullptr;
};

// =================================================================================================
// Self-Contained Device Micro-Helpers (0 external header bloat!)
// =================================================================================================
__device__ __forceinline__ float r5_u8f_m128(uint32_t w, int k) {
  return __int_as_float(__byte_perm(w, 0x4B000000u, 0x7540u | static_cast<uint32_t>(k))) - (8388608.f + 128.f);
}

__device__ __forceinline__ uint2 r5_ld8_sh(const uint8_t* p, int off_al, uint32_t sh) {
  const uint32_t* q = reinterpret_cast<const uint32_t*>(p + off_al);
  const uint32_t x0 = vx::kern::wld(q), x1 = vx::kern::wld(q + 1), x2 = sh ? vx::kern::wld(q + 2) : 0u;
  return make_uint2(__funnelshift_r(x0, x1, sh), __funnelshift_r(x1, x2, sh));
}

__device__ __forceinline__ float r5_q8s_dot16(uint4 q, float4 x0, float4 x1, float4 x2, float4 x3) {
  const uint32_t v0 = q.x ^ 0x80808080u, v1 = q.y ^ 0x80808080u;
  const uint32_t v2 = q.z ^ 0x80808080u, v3 = q.w ^ 0x80808080u;
  float p = fmaf(r5_u8f_m128(v0, 0), x0.x, 0.f);
  p = fmaf(r5_u8f_m128(v0, 1), x0.y, p); p = fmaf(r5_u8f_m128(v0, 2), x0.z, p); p = fmaf(r5_u8f_m128(v0, 3), x0.w, p);
  p = fmaf(r5_u8f_m128(v1, 0), x1.x, p); p = fmaf(r5_u8f_m128(v1, 1), x1.y, p); p = fmaf(r5_u8f_m128(v1, 2), x1.z, p); p = fmaf(r5_u8f_m128(v1, 3), x1.w, p);
  p = fmaf(r5_u8f_m128(v2, 0), x2.x, p); p = fmaf(r5_u8f_m128(v2, 1), x2.y, p); p = fmaf(r5_u8f_m128(v2, 2), x2.z, p); p = fmaf(r5_u8f_m128(v2, 3), x2.w, p);
  p = fmaf(r5_u8f_m128(v3, 0), x3.x, p); p = fmaf(r5_u8f_m128(v3, 1), x3.y, p); p = fmaf(r5_u8f_m128(v3, 2), x3.z, p); p = fmaf(r5_u8f_m128(v3, 3), x3.w, p);
  return p;
}

__device__ __forceinline__ float4 r5_load_inj_w4(const uint8_t* wr, int inj_type, int c4) {
  if (inj_type == T_F16) {
    const uint2 u = __ldg(reinterpret_cast<const uint2*>(wr) + c4);
    const float2 a = __half22float2(*reinterpret_cast<const __half2*>(&u.x));
    const float2 b = __half22float2(*reinterpret_cast<const __half2*>(&u.y));
    return make_float4(a.x, a.y, b.x, b.y);
  }
  if (inj_type == T_BF16) {
    const uint2 u = __ldg(reinterpret_cast<const uint2*>(wr) + c4);
    return make_float4(__uint_as_float(u.x << 16), __uint_as_float(u.x & 0xffff0000u),
                       __uint_as_float(u.y << 16), __uint_as_float(u.y & 0xffff0000u));
  }
  return __ldg(reinterpret_cast<const float4*>(wr) + c4);
}

// RW=2 Q8_0 dot product of 2 rows with exact FP32 activations; supports ANY ncols % 32 == 0 (incl. 512, 640, 2048, 2560, 4096, 6144).
// Also supports KS-split stepping (ks_id, KS_STRIDE) when multiple warps split K!
template <int KS_STRIDE = 1>
__device__ __forceinline__ void r5_q8_0_row2_fp32_warp(
    const uint8_t* __restrict__ wrow0, const uint8_t* __restrict__ wrow1,
    const float* __restrict__ x, int ncols, int lane, int ks_id, float& out0, float& out1) {
  const int b = lane >> 2, pp = lane & 3;
  const int od = 34 * b, oq = 34 * b + 2 + 8 * pp;
  const int q_al = oq & ~3, d_al = od & ~3;
  const uint32_t q_sh = static_cast<uint32_t>(oq & 3) * 8u;
  const uint32_t d_sh = static_cast<uint32_t>(od & 3) * 8u;
  const int c_off = 32 * b + 8 * pp;
  const int nblk32 = ncols >> 5;
  const int nsteps = nblk32 >> 3;  // full 256-col steps (branchless!)
  const bool has_tail = (nblk32 & 7) != 0;
  float acc0 = 0.f, acc1 = 0.f;

  for (int st = ks_id; st < nsteps; st += KS_STRIDE) {
    const uint8_t* p0 = wrow0 + static_cast<int64_t>(st) * 272;
    const uint8_t* p1 = wrow1 + static_cast<int64_t>(st) * 272;
    const uint2 q0 = r5_ld8_sh(p0, q_al, q_sh);
    const uint2 q1 = r5_ld8_sh(p1, q_al, q_sh);
    const float d0 = vx::kern::f16f((vx::kern::wld(reinterpret_cast<const uint32_t*>(p0 + d_al)) >> d_sh) & 0xffffu);
    const float d1 = vx::kern::f16f((vx::kern::wld(reinterpret_cast<const uint32_t*>(p1 + d_al)) >> d_sh) & 0xffffu);
    const float4 xv0 = *reinterpret_cast<const float4*>(x + st * 256 + c_off);
    const float4 xv1 = *reinterpret_cast<const float4*>(x + st * 256 + c_off + 4);
    {
      const uint32_t v0 = q0.x ^ 0x80808080u, v1 = q0.y ^ 0x80808080u;
      float p = fmaf(r5_u8f_m128(v0, 0), xv0.x, 0.f);
      p = fmaf(r5_u8f_m128(v0, 1), xv0.y, p); p = fmaf(r5_u8f_m128(v0, 2), xv0.z, p); p = fmaf(r5_u8f_m128(v0, 3), xv0.w, p);
      p = fmaf(r5_u8f_m128(v1, 0), xv1.x, p); p = fmaf(r5_u8f_m128(v1, 1), xv1.y, p); p = fmaf(r5_u8f_m128(v1, 2), xv1.z, p); p = fmaf(r5_u8f_m128(v1, 3), xv1.w, p);
      acc0 = fmaf(p, d0, acc0);
    }
    {
      const uint32_t v0 = q1.x ^ 0x80808080u, v1 = q1.y ^ 0x80808080u;
      float p = fmaf(r5_u8f_m128(v0, 0), xv0.x, 0.f);
      p = fmaf(r5_u8f_m128(v0, 1), xv0.y, p); p = fmaf(r5_u8f_m128(v0, 2), xv0.z, p); p = fmaf(r5_u8f_m128(v0, 3), xv0.w, p);
      p = fmaf(r5_u8f_m128(v1, 0), xv1.x, p); p = fmaf(r5_u8f_m128(v1, 1), xv1.y, p); p = fmaf(r5_u8f_m128(v1, 2), xv1.z, p); p = fmaf(r5_u8f_m128(v1, 3), xv1.w, p);
      acc1 = fmaf(p, d1, acc1);
    }
  }
  if (has_tail && (nsteps % KS_STRIDE) == ks_id && (nsteps * 8 + b) < nblk32) {
    const uint8_t* p0 = wrow0 + static_cast<int64_t>(nsteps) * 272;
    const uint8_t* p1 = wrow1 + static_cast<int64_t>(nsteps) * 272;
    const uint2 q0 = r5_ld8_sh(p0, q_al, q_sh);
    const uint2 q1 = r5_ld8_sh(p1, q_al, q_sh);
    const float d0 = vx::kern::f16f((vx::kern::wld(reinterpret_cast<const uint32_t*>(p0 + d_al)) >> d_sh) & 0xffffu);
    const float d1 = vx::kern::f16f((vx::kern::wld(reinterpret_cast<const uint32_t*>(p1 + d_al)) >> d_sh) & 0xffffu);
    const float4 xv0 = *reinterpret_cast<const float4*>(x + nsteps * 256 + c_off);
    const float4 xv1 = *reinterpret_cast<const float4*>(x + nsteps * 256 + c_off + 4);
    const uint32_t v00 = q0.x ^ 0x80808080u, v01 = q0.y ^ 0x80808080u;
    float pr0 = fmaf(r5_u8f_m128(v00, 0), xv0.x, 0.f);
    pr0 = fmaf(r5_u8f_m128(v00, 1), xv0.y, pr0); pr0 = fmaf(r5_u8f_m128(v00, 2), xv0.z, pr0); pr0 = fmaf(r5_u8f_m128(v00, 3), xv0.w, pr0);
    pr0 = fmaf(r5_u8f_m128(v01, 0), xv1.x, pr0); pr0 = fmaf(r5_u8f_m128(v01, 1), xv1.y, pr0); pr0 = fmaf(r5_u8f_m128(v01, 2), xv1.z, pr0); pr0 = fmaf(r5_u8f_m128(v01, 3), xv1.w, pr0);
    acc0 = fmaf(pr0, d0, acc0);
    const uint32_t v10 = q1.x ^ 0x80808080u, v11 = q1.y ^ 0x80808080u;
    float pr1 = fmaf(r5_u8f_m128(v10, 0), xv0.x, 0.f);
    pr1 = fmaf(r5_u8f_m128(v10, 1), xv0.y, pr1); pr1 = fmaf(r5_u8f_m128(v10, 2), xv0.z, pr1); pr1 = fmaf(r5_u8f_m128(v10, 3), xv0.w, pr1);
    pr1 = fmaf(r5_u8f_m128(v11, 0), xv1.x, pr1); pr1 = fmaf(r5_u8f_m128(v11, 1), xv1.y, pr1); pr1 = fmaf(r5_u8f_m128(v11, 2), xv1.z, pr1); pr1 = fmaf(r5_u8f_m128(v11, 3), xv1.w, pr1);
    acc1 = fmaf(pr1, d1, acc1);
  }
  out0 = vx::kern::group_sum<32>(acc0);
  out1 = vx::kern::group_sum<32>(acc1);
}

__device__ __forceinline__ float r5_q8_0_row1_fp32_warp(
    const uint8_t* __restrict__ wrow, const float* __restrict__ x, int ncols, int lane) {
  const int b = lane >> 2, pp = lane & 3;
  const int od = 34 * b, oq = 34 * b + 2 + 8 * pp;
  const int q_al = oq & ~3, d_al = od & ~3;
  const uint32_t q_sh = static_cast<uint32_t>(oq & 3) * 8u;
  const uint32_t d_sh = static_cast<uint32_t>(od & 3) * 8u;
  const int c_off = 32 * b + 8 * pp;
  const int nblk32 = ncols >> 5;
  const int nsteps = (nblk32 + 7) >> 3;
  float acc = 0.f;
  for (int st = 0; st < nsteps; ++st) {
    if (st * 8 + b < nblk32) {
      const uint8_t* p = wrow + static_cast<int64_t>(st) * 272;
      const uint2 q = r5_ld8_sh(p, q_al, q_sh);
      const float d = vx::kern::f16f((vx::kern::wld(reinterpret_cast<const uint32_t*>(p + d_al)) >> d_sh) & 0xffffu);
      const float4 xv0 = *reinterpret_cast<const float4*>(x + st * 256 + c_off);
      const float4 xv1 = *reinterpret_cast<const float4*>(x + st * 256 + c_off + 4);
      const uint32_t v0 = q.x ^ 0x80808080u, v1 = q.y ^ 0x80808080u;
      float pr = fmaf(r5_u8f_m128(v0, 0), xv0.x, 0.f);
      pr = fmaf(r5_u8f_m128(v0, 1), xv0.y, pr); pr = fmaf(r5_u8f_m128(v0, 2), xv0.z, pr); pr = fmaf(r5_u8f_m128(v0, 3), xv0.w, pr);
      pr = fmaf(r5_u8f_m128(v1, 0), xv1.x, pr); pr = fmaf(r5_u8f_m128(v1, 1), xv1.y, pr); pr = fmaf(r5_u8f_m128(v1, 2), xv1.z, pr); pr = fmaf(r5_u8f_m128(v1, 3), xv1.w, pr);
      acc = fmaf(pr, d, acc);
    }
  }
  return vx::kern::group_sum<32>(acc);
}

__device__ __forceinline__ float r5_bf16_row_warp(
    const uint8_t* __restrict__ wrow, const float* __restrict__ x, int ncols, int lane) {
  const uint2* wp = reinterpret_cast<const uint2*>(wrow);
  const float4* xp = reinterpret_cast<const float4*>(x);
  const int n4 = ncols >> 2;
  float acc = 0.f;
  for (int i4 = lane; i4 < n4; i4 += 32) {
    const uint2 wb = vx::kern::wld(wp + i4);
    const float4 xv = xp[i4];
    acc = fmaf(__uint_as_float(wb.x << 16), xv.x, acc);
    acc = fmaf(__uint_as_float(wb.x & 0xffff0000u), xv.y, acc);
    acc = fmaf(__uint_as_float(wb.y << 16), xv.z, acc);
    acc = fmaf(__uint_as_float(wb.y & 0xffff0000u), xv.w, acc);
  }
  return vx::kern::group_sum<32>(acc);
}

__device__ __forceinline__ void r5_bf16_row2_warp(
    const uint8_t* __restrict__ w0, const uint8_t* __restrict__ w1,
    const float* __restrict__ x, int ncols, int lane, float& out0, float& out1) {
  const uint2* wp0 = reinterpret_cast<const uint2*>(w0);
  const uint2* wp1 = reinterpret_cast<const uint2*>(w1);
  const float4* xp = reinterpret_cast<const float4*>(x);
  const int n4 = ncols >> 2;
  float a0 = 0.f, a1 = 0.f;
  for (int i4 = lane; i4 < n4; i4 += 32) {
    const uint2 b0 = vx::kern::wld(wp0 + i4);
    const uint2 b1 = vx::kern::wld(wp1 + i4);
    const float4 xv = xp[i4];
    a0 = fmaf(__uint_as_float(b0.x << 16), xv.x, a0);
    a0 = fmaf(__uint_as_float(b0.x & 0xffff0000u), xv.y, a0);
    a0 = fmaf(__uint_as_float(b0.y << 16), xv.z, a0);
    a0 = fmaf(__uint_as_float(b0.y & 0xffff0000u), xv.w, a0);
    a1 = fmaf(__uint_as_float(b1.x << 16), xv.x, a1);
    a1 = fmaf(__uint_as_float(b1.x & 0xffff0000u), xv.y, a1);
    a1 = fmaf(__uint_as_float(b1.y << 16), xv.z, a1);
    a1 = fmaf(__uint_as_float(b1.y & 0xffff0000u), xv.w, a1);
  }
  out0 = vx::kern::group_sum<32>(a0);
  out1 = vx::kern::group_sum<32>(a1);
}

__device__ __forceinline__ float r5_f32_row_warp(
    const uint8_t* __restrict__ wrow, const float* __restrict__ x, int ncols, int lane) {
  const float4* wp = reinterpret_cast<const float4*>(wrow);
  const float4* xp = reinterpret_cast<const float4*>(x);
  const int n4 = ncols >> 2;
  float acc = 0.f;
  for (int i4 = lane; i4 < n4; i4 += 32) {
    const float4 wv = vx::kern::wld(wp + i4);
    const float4 xv = xp[i4];
    acc = fmaf(wv.x, xv.x, fmaf(wv.y, xv.y, fmaf(wv.z, xv.z, fmaf(wv.w, xv.w, acc))));
  }
  return vx::kern::group_sum<32>(acc);
}

// =================================================================================================
// Clean __noinline__ Phase Helpers (<= 80 regs, 0 spills, 6 CTAs/SM occupancy!)
// =================================================================================================

// 1-warp 32-element 2-limb Q8_1 quantizer into L2-hot g_r5_hc_xq/xd (scale-invariant -> works before rv is known!).
__device__ __forceinline__ void r5_quant_hyp4s_warp(
    float y, int lane, int slot, int gblk, int8_t* sm_q1_w, int8_t* sm_q2_w) {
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
  sm_q1_w[lane] = static_cast<int8_t>(q1);
  sm_q2_w[lane] = static_cast<int8_t>(q2);
  __syncwarp();
  if (lane < 2) {
    g_r5_hc_xq[slot][gblk * 4 + lane] = reinterpret_cast<const uint4*>(sm_q1_w)[lane];
  } else if (lane < 4) {
    g_r5_hc_xq[slot][gblk * 4 + lane] = reinterpret_cast<const uint4*>(sm_q2_w)[lane - 2];
  }
  if (lane == 0) g_r5_hc_xd[slot][gblk] = make_float2(d1, d2);
  __syncwarp();
}

// Quantize full hyp4s [4, H] -> g_r5_hc_xq/xd across the grid (256..320 warps = 1 wave, ~0.4 us!).
__device__ __forceinline__ void r5_quant_hyp4s_grid(int H, int slot, const float* __restrict__ hyp4s) {
  __shared__ __align__(16) int8_t sm_q1[4][32];
  __shared__ __align__(16) int8_t sm_q2[4][32];
  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5, lane = tid & 31;
  const int g_wid = static_cast<int>(blockIdx.x) * 4 + warp;
  const int nwarps = static_cast<int>(gridDim.x) * 4;
  const int nb_s = H >> 5;
  const int tot_blk = 4 * nb_s;
  for (int gblk = g_wid; gblk < tot_blk; gblk += nwarps) {
    const float y = hyp4s[static_cast<size_t>(gblk) * 32 + lane];
    r5_quant_hyp4s_warp(y, lane, slot, gblk, sm_q1[warp], sm_q2[warp]);
  }
}

__device__ __forceinline__ void r5_phase_hc_norm(
    const cg::grid_group& g, int H, int slot,
    const float* __restrict__ hyper, const float* __restrict__ nw, float* __restrict__ hyp4s) {
  const int n_blks = H >> 7;
  const int nb_s = H >> 5;
  const int bid = static_cast<int>(blockIdx.x);
  const int nblk = static_cast<int>(gridDim.x);
  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5, lane = tid & 31;
  __shared__ float ws[4][4];
  __shared__ __align__(16) int8_t sm_q1[4][32];
  __shared__ __align__(16) int8_t sm_q2[4][32];

  for (int b = bid; b < n_blks; b += nblk) {
    const int i = b * 128 + tid;
#pragma unroll
    for (int s = 0; s < 4; ++s) {
      const size_t off = static_cast<size_t>(s) * H + i;
      const float h = hyper[off];
      const float y = h * __ldg(nw + off);
      hyp4s[off] = y;
      r5_quant_hyp4s_warp(y, lane, slot, s * nb_s + b * 4 + warp, sm_q1[warp], sm_q2[warp]);
      float ss = h * h;
#pragma unroll
      for (int o = 16; o > 0; o >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, o);
      if (lane == 0) ws[s][warp] = ss;
    }
    __syncthreads();
    if (tid < 4) {
      const int s = tid;
      g_r5_ss4_cta[slot][s][b] = (ws[s][0] + ws[s][1]) + (ws[s][2] + ws[s][3]);
    }
    __syncthreads();
  }
  g.sync();  // Only 1 grid sync! rv is computed in 5 cycles inside r5_phase_hc_down!
}

__device__ __forceinline__ void r5_phase_import_legacy_ss4(
    const cg::grid_group& g, int H, int slot, float eps,
    const float* __restrict__ legacy_ss4, const float* __restrict__ hyp4s) {
  const int c_blks = H >> 8;
  if (blockIdx.x == 0) {
    const int warp = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    float sv = (lane < c_blks) ? legacy_ss4[warp * c_blks + lane] : 0.f;
#pragma unroll
    for (int o = 8; o > 0; o >>= 1) sv += __shfl_xor_sync(0xffffffffu, sv, o);
    if (lane == 0) g_r5_rv[slot][warp] = rsqrtf(sv / static_cast<float>(H) + eps);
  }
  r5_quant_hyp4s_grid(H, slot, hyp4s);
  g.sync();
}

struct R5HcCallArgs {
  const R5HcDesc* hc;
  const float* hyp4s;
  float* t320;
  float* inj;
  float* mixed;
  int H;
  int slot;
  float eps;
  int compute_rv;  // 1 if g_r5_ss4_cta[slot][s][0..H/128-1] should be reduced into rv (saves a g.sync!)
};

// Zero-spill 2-limb dp4a + 2x-uint4 parallel burst hc_down (128T = 4 warps = 1/stream, 0 spills, 0 stack!).
__device__ __noinline__ void r5_phase_hc_down(const R5HcCallArgs* __restrict__ a) {
  const int H = a->H;
  const int slot = a->slot;
  const R5HcDesc* hc = a->hc;
  const int M = H >> 3;
  const int c_blks = H >> 8;  // 8 (H=2048) or 10 (H=2560)
  const int down_row_b = (4 * c_blks) * 272;
  const int inj_blks = hc->has_inject ? 4 : 0;
  const int total_items = M + inj_blks;
  const int bid = static_cast<int>(blockIdx.x);
  const int nblk = static_cast<int>(gridDim.x);
  const int tid = static_cast<int>(threadIdx.x);
  const int s = tid >> 5;
  const int lane = tid & 31;
  const int hi = lane >> 4;
  const int l16 = lane & 15;
  const int b = l16 >> 1;
  const int half = l16 & 1;

  float rv;
  if (a->compute_rv) {
    const int n_blks = H >> 7;
    float sv = (lane < n_blks) ? g_r5_ss4_cta[slot][s][lane] : 0.f;
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) sv += __shfl_xor_sync(0xffffffffu, sv, o);
    rv = rsqrtf(sv / static_cast<float>(H) + a->eps);
    if (bid == 0 && lane == 0) g_r5_rv[slot][s] = rv;
  } else {
    rv = g_r5_rv[slot][s];
  }

  const uint8_t* wdn = hc->wdn_q8s;
  const float* xs = a->hyp4s + static_cast<size_t>(s) * H;
  __shared__ float wred[4];

  auto dp4a_blk = [&](uint4 q, uint16_t d, int gblk, float acc) -> float {
    const uint4 x1 = g_r5_hc_xq[slot][gblk * 4 + half];
    const uint4 x2 = g_r5_hc_xq[slot][gblk * 4 + 2 + half];
    const float2 xd = g_r5_hc_xd[slot][gblk];
    int s1 = __dp4a(static_cast<int>(q.x), static_cast<int>(x1.x), 0);
    s1 = __dp4a(static_cast<int>(q.y), static_cast<int>(x1.y), s1);
    s1 = __dp4a(static_cast<int>(q.z), static_cast<int>(x1.z), s1);
    s1 = __dp4a(static_cast<int>(q.w), static_cast<int>(x1.w), s1);
    int s2 = __dp4a(static_cast<int>(q.x), static_cast<int>(x2.x), 0);
    s2 = __dp4a(static_cast<int>(q.y), static_cast<int>(x2.y), s2);
    s2 = __dp4a(static_cast<int>(q.z), static_cast<int>(x2.z), s2);
    s2 = __dp4a(static_cast<int>(q.w), static_cast<int>(x2.w), s2);
    return fmaf(vx::kern::f16f(d), fmaf(static_cast<float>(s1), xd.x, static_cast<float>(s2) * xd.y), acc);
  };

  for (int item = bid; item < total_items; item += nblk) {
    float acc = 0.f;
    if (item >= inj_blks) {
      const int row = item - inj_blks;
      const uint8_t* wrow = wdn + static_cast<size_t>(row) * down_row_b + static_cast<size_t>(s * c_blks) * 272;
      // 2 parallel uint4 loads per iteration (keeps <= 48 regs, 0 spills, full HBM latency hiding!).
#pragma unroll 1
      for (int p = 0; p < 4; p += 2) {
        const uint8_t* sp0 = wrow + static_cast<size_t>(2 * p + hi) * 272;
        const uint8_t* sp1 = wrow + static_cast<size_t>(2 * p + 2 + hi) * 272;
        const uint4 q0 = vx::kern::wld(reinterpret_cast<const uint4*>(sp0) + l16);
        const uint16_t d0 = __ldg(reinterpret_cast<const uint16_t*>(sp0 + 256) + b);
        const uint4 q1 = vx::kern::wld(reinterpret_cast<const uint4*>(sp1) + l16);
        const uint16_t d1 = __ldg(reinterpret_cast<const uint16_t*>(sp1 + 256) + b);
        acc = dp4a_blk(q0, d0, (s * c_blks + 2 * p + hi) * 8 + b, acc);
        acc = dp4a_blk(q1, d1, (s * c_blks + 2 * p + 2 + hi) * 8 + b, acc);
      }
      if (c_blks == 10) {
        const uint8_t* sp = wrow + static_cast<size_t>(8 + hi) * 272;
        const uint4 q4 = vx::kern::wld(reinterpret_cast<const uint4*>(sp) + l16);
        const uint16_t d4 = __ldg(reinterpret_cast<const uint16_t*>(sp + 256) + b);
        acc = dp4a_blk(q4, d4, (s * c_blks + 8 + hi) * 8 + b, acc);
      }
    } else {
      const uint8_t* wr = hc->winj + static_cast<int64_t>(item) * hc->inj_rb;
      const int h4 = H >> 2;
      const int c4_base = s * h4;
      for (int off = lane; off < h4; off += 32) {
        const float4 wv = r5_load_inj_w4(wr, hc->inj_type, c4_base + off);
        const float4 hv = reinterpret_cast<const float4*>(xs)[off];
        acc = fmaf(wv.x, hv.x, fmaf(wv.y, hv.y, fmaf(wv.z, hv.z, fmaf(wv.w, hv.w, acc))));
      }
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) acc += __shfl_xor_sync(0xffffffffu, acc, o);
    if (lane == 0) wred[s] = acc * rv;
    __syncthreads();
    if (tid == 0) {
      const float z = ((wred[0] + wred[1]) + (wred[2] + wred[3])) * 0.25f;
      if (item >= inj_blks) a->t320[item - inj_blks] = __fdividef(z, 1.f + __expf(-z));
      else if (a->inj) a->inj[item] = __fdividef(2.f, 1.f + __expf(-z));
    }
    __syncthreads();
  }
}

// Zero-spill 2-limb dp4a + 4 rows/CTA (2 parallel uint4 bursts/warp) hc_up (1 warp/stream, 0 spills, 0 static SMEM!).
// Uses extern __shared__ sm_dyn (>= 1280 B) so total SMEM fits 6 CTAs/SM inside Ampere's 50% carveout!
struct alignas(16) R5HcUpSmem {
  uint4 xq[40];        // 640 B
  float2 xd[10];       // 80 B
  int8_t q1[4][32];    // 128 B
  int8_t q2[4][32];    // 128 B
  float mw[4][4];      // 64 B
};  // Total = 1040 B (<= 1280 B)

__device__ __noinline__ void r5_phase_hc_up(const R5HcCallArgs* __restrict__ a) {
  extern __shared__ uint32_t sm_dyn[];
  auto* sm = reinterpret_cast<R5HcUpSmem*>(sm_dyn);
  const int H = a->H;
  const int slot = a->slot;
  const int M = H >> 3;
  const int NB = M >> 5;
  const int row_b = (M == 256) ? 272 : 352;
  const int n_blks = H >> 2;  // 4 rows/CTA -> 512 (H=2048) or 640 (H=2560) CTAs!
  const int bid = static_cast<int>(blockIdx.x);
  const int nblk = static_cast<int>(gridDim.x);
  const int tid = static_cast<int>(threadIdx.x);
  const int s = tid >> 5;
  const int lane = tid & 31;

  for (int blk = s; blk < NB; blk += 4) {
    const float y = a->t320[blk * 32 + lane];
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
    sm->q1[s][lane] = static_cast<int8_t>(q1);
    sm->q2[s][lane] = static_cast<int8_t>(q2);
    __syncwarp();
    if (lane < 2) sm->xq[blk * 4 + lane] = reinterpret_cast<const uint4*>(sm->q1[s])[lane];
    else if (lane < 4) sm->xq[blk * 4 + lane] = reinterpret_cast<const uint4*>(sm->q2[s])[lane - 2];
    if (lane == 0) sm->xd[blk] = make_float2(d1, d2);
    __syncwarp();
  }
  __syncthreads();

  const int hi = lane >> 4;
  const int l16 = lane & 15;
  const int b = l16 >> 1;
  const int half = l16 & 1;
  const uint4 x1 = sm->xq[b * 4 + half];
  const uint4 x2 = sm->xq[b * 4 + 2 + half];
  const float2 xd = sm->xd[b];
  const float rv0 = g_r5_rv[slot][0] * 0.25f;
  const float rv1 = g_r5_rv[slot][1] * 0.25f;
  const float rv2 = g_r5_rv[slot][2] * 0.25f;
  const float rv3 = g_r5_rv[slot][3] * 0.25f;
  const uint8_t* wup = a->hc->wup_q8s;
  const float* hyp4s = a->hyp4s;
  float* mixed = a->mixed;

  for (int blk = bid; blk < n_blks; blk += nblk) {
    const int i_base = blk * 4;
    const uint8_t* wbase = wup + static_cast<size_t>(s * H + i_base) * row_b;
    const uint8_t* wr0 = wbase + static_cast<size_t>(hi) * row_b;
    const uint8_t* wr1 = wbase + static_cast<size_t>(2 + hi) * row_b;
    const uint4 q0_0 = vx::kern::wld(reinterpret_cast<const uint4*>(wr0) + l16);
    const uint16_t d0_0 = __ldg(reinterpret_cast<const uint16_t*>(wr0 + M) + b);
    const uint4 q0_1 = vx::kern::wld(reinterpret_cast<const uint4*>(wr1) + l16);
    const uint16_t d0_1 = __ldg(reinterpret_cast<const uint16_t*>(wr1 + M) + b);

    auto finish_row = [&](const uint8_t* wr, uint4 q0, uint16_t d0, int out_idx) {
      int s1 = __dp4a(static_cast<int>(q0.x), static_cast<int>(x1.x), 0);
      s1 = __dp4a(static_cast<int>(q0.y), static_cast<int>(x1.y), s1);
      s1 = __dp4a(static_cast<int>(q0.z), static_cast<int>(x1.z), s1);
      s1 = __dp4a(static_cast<int>(q0.w), static_cast<int>(x1.w), s1);
      int s2 = __dp4a(static_cast<int>(q0.x), static_cast<int>(x2.x), 0);
      s2 = __dp4a(static_cast<int>(q0.y), static_cast<int>(x2.y), s2);
      s2 = __dp4a(static_cast<int>(q0.z), static_cast<int>(x2.z), s2);
      s2 = __dp4a(static_cast<int>(q0.w), static_cast<int>(x2.w), s2);
      float acc = vx::kern::f16f(d0) * fmaf(static_cast<float>(s1), xd.x, static_cast<float>(s2) * xd.y);
      if (M == 320 && l16 < 4) {
        const uint4 qt = vx::kern::wld(reinterpret_cast<const uint4*>(wr + 256) + l16);
        const uint16_t dt = __ldg(reinterpret_cast<const uint16_t*>(wr + M) + 8 + (l16 >> 1));
        const int bt = 8 + (l16 >> 1);
        const uint4 xt1 = sm->xq[bt * 4 + (l16 & 1)];
        const uint4 xt2 = sm->xq[bt * 4 + 2 + (l16 & 1)];
        const float2 xtd = sm->xd[bt];
        int t1 = __dp4a(static_cast<int>(qt.x), static_cast<int>(xt1.x), 0);
        t1 = __dp4a(static_cast<int>(qt.y), static_cast<int>(xt1.y), t1);
        t1 = __dp4a(static_cast<int>(qt.z), static_cast<int>(xt1.z), t1);
        t1 = __dp4a(static_cast<int>(qt.w), static_cast<int>(xt1.w), t1);
        int t2 = __dp4a(static_cast<int>(qt.x), static_cast<int>(xt2.x), 0);
        t2 = __dp4a(static_cast<int>(qt.y), static_cast<int>(xt2.y), t2);
        t2 = __dp4a(static_cast<int>(qt.z), static_cast<int>(xt2.z), t2);
        t2 = __dp4a(static_cast<int>(qt.w), static_cast<int>(xt2.w), t2);
        acc = fmaf(vx::kern::f16f(dt), fmaf(static_cast<float>(t1), xtd.x, static_cast<float>(t2) * xtd.y), acc);
      }
#pragma unroll
      for (int o = 8; o > 0; o >>= 1) acc += __shfl_xor_sync(0xffffffffu, acc, o);
      if (l16 == 0) sm->mw[s][out_idx] = acc;
    };
    finish_row(wr0, q0_0, d0_0, hi);
    finish_row(wr1, q0_1, d0_1, 2 + hi);
    __syncthreads();
    if (tid < 4) {
      const int gi = i_base + tid;
      float m = fmaf(__fdividef(1.f, 1.f + __expf(-sm->mw[0][tid])) * rv0, hyp4s[gi], 0.f);
      m = fmaf(__fdividef(1.f, 1.f + __expf(-sm->mw[1][tid])) * rv1, hyp4s[H + gi], m);
      m = fmaf(__fdividef(1.f, 1.f + __expf(-sm->mw[2][tid])) * rv2, hyp4s[2 * H + gi], m);
      m = fmaf(__fdividef(1.f, 1.f + __expf(-sm->mw[3][tid])) * rv3, hyp4s[3 * H + gi], m);
      mixed[gi] = m;
    }
    __syncthreads();
  }
}

// =================================================================================================
// MEGA-KERNEL #1: Standalone Cooperative HC Q8S R=1 (2-3 kernels -> 1, 6 CTAs/SM, 0 spills!)
// =================================================================================================
[[maybe_unused]] static __global__ void __launch_bounds__(128, 6) hc_q8s_r1_mega_kernel(
    const exec::WindowHeader* hdr, int H, int slot, float eps, int pre_ss, const float* __restrict__ legacy_ss4,
    R5HcDesc hc, const float* __restrict__ hyper, float* __restrict__ hyp4s,
    float* __restrict__ t320, float* __restrict__ inj, float* __restrict__ mixed) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  if (hdr && hdr->n_rows <= 0) return;
  __shared__ R5HcDesc sm_hc;
  __shared__ R5HcCallArgs sm_a;
  if (threadIdx.x == 0) {
    sm_hc = hc;
    sm_a = {&sm_hc, hyp4s, t320, inj, mixed, H, slot, eps, (!pre_ss) ? 1 : 0};
  }
  __syncthreads();
  auto g = cg::this_grid();
  if (!pre_ss) {
    r5_phase_hc_norm(g, H, slot, hyper, sm_hc.norm, hyp4s);
  } else if (legacy_ss4) {
    r5_phase_import_legacy_ss4(g, H, slot, eps, legacy_ss4, hyp4s);
  }
  r5_phase_hc_down(&sm_a);
  g.sync();
  r5_phase_hc_up(&sm_a);
#else
  (void)hdr; (void)H; (void)slot; (void)eps; (void)pre_ss; (void)legacy_ss4;
  (void)hc; (void)hyper; (void)hyp4s; (void)t320; (void)inj; (void)mixed;
#endif
}

inline bool try_launch_hc_q8s_r1_mega(
    const exec::WindowHeader* hdr, int H, int slot, float eps, bool pre_ss, const float* legacy_ss4,
    const R5HcDesc& hc, const float* hyper, float* hyp4s, float* t320, float* inj, float* mixed,
    cudaStream_t st, bool all_vram = true, int carveout_pct = 75) {
  if (!r5_hc_mega_on_for(all_vram) || (H != 2048 && H != 2560)) return false;
  constexpr size_t kHcSmem = sizeof(R5HcUpSmem);
  const int grid = coop_grid_for(hc_q8s_r1_mega_kernel, 128, H / 2, kHcSmem, -1, carveout_pct);
  if (grid <= 0) return false;
  int p_ss = pre_ss ? 1 : 0;
  R5HcDesc hc_arg = hc;
  void* args[] = {&hdr, &H, &slot, &eps, &p_ss, &legacy_ss4, &hc_arg, &hyper, &hyp4s, &t320, &inj, &mixed};
  const cudaError_t err = cudaLaunchCooperativeKernel(
      reinterpret_cast<const void*>(hc_q8s_r1_mega_kernel), dim3(static_cast<unsigned>(grid)), dim3(128), args, kHcSmem, st);
  return err == cudaSuccess;
}

// =================================================================================================
// MEGA-KERNEL #2: Cooperative GDN Block R=1 (6 CTAs/SM, <=80 regs, 0 spills, 0 wave-tail!)
// =================================================================================================
__device__ __noinline__ void r5_gdn_phase0_inputs(
    int H, int conv_dim, int v_heads, int vd, int ab_type,
    const float* __restrict__ mixed,
    const uint8_t* __restrict__ w_qkv, int64_t rb_qkv,
    const uint8_t* __restrict__ w_z, int64_t rb_z,
    const uint8_t* __restrict__ w_alpha, int64_t rb_alpha,
    const uint8_t* __restrict__ w_beta, int64_t rb_beta,
    float* __restrict__ qkvb, float* __restrict__ zb, float* __restrict__ ab_a, float* __restrict__ ab_b) {
  const int bid = static_cast<int>(blockIdx.x);
  const int nblk = static_cast<int>(gridDim.x);
  const int warp = static_cast<int>(threadIdx.x) >> 5;
  const int lane = static_cast<int>(threadIdx.x) & 31;
  // RW=2: 8 rows/CTA -> 1024 + 512 + 16 = 1552 blocks (perfect load balance on 168-648 CTAs!)
  const int b_qkv = conv_dim >> 3;
  const int b_z = (v_heads * vd) >> 3;
  const int b_ab = (2 * v_heads + 3) >> 2;
  const int total_b = b_qkv + b_z + b_ab;

  for (int blk = bid; blk < total_b; blk += nblk) {
    if (blk < b_qkv) {
      const int row0 = (blk * 4 + warp) * 2;
      const uint8_t* r0 = w_qkv + static_cast<int64_t>(row0) * rb_qkv;
      float v0, v1;
      r5_q8_0_row2_fp32_warp<1>(r0, r0 + rb_qkv, mixed, H, lane, 0, v0, v1);
      if (lane == 0) { qkvb[row0] = v0; qkvb[row0 + 1] = v1; }
    } else if (blk < b_qkv + b_z) {
      const int row0 = ((blk - b_qkv) * 4 + warp) * 2;
      const uint8_t* r0 = w_z + static_cast<int64_t>(row0) * rb_z;
      float v0, v1;
      r5_q8_0_row2_fp32_warp<1>(r0, r0 + rb_z, mixed, H, lane, 0, v0, v1);
      if (lane == 0) { zb[row0] = v0; zb[row0 + 1] = v1; }
    } else {
      const int row = (blk - b_qkv - b_z) * 4 + warp;
      if (row < 2 * v_heads) {
        const bool is_b = row >= v_heads;
        const int lr = is_b ? (row - v_heads) : row;
        const uint8_t* wr = is_b ? (w_beta + static_cast<int64_t>(lr) * rb_beta)
                                 : (w_alpha + static_cast<int64_t>(lr) * rb_alpha);
        float v = 0.f;
        if (ab_type == T_BF16) v = r5_bf16_row_warp(wr, mixed, H, lane);
        else if (ab_type == T_Q8_0) v = r5_q8_0_row1_fp32_warp(wr, mixed, H, lane);
        else v = r5_f32_row_warp(wr, mixed, H, lane);
        if (lane == 0) {
          if (is_b) ab_b[lr] = v;
          else ab_a[lr] = v;
        }
      }
    }
  }
}

__device__ __noinline__ void r5_gdn_phase2_step(
    int k_heads, int v_heads, int slot,
    float* __restrict__ state_base, const float* __restrict__ conv_out,
    const float* __restrict__ ab_a, const float* __restrict__ ab_b,
    const float* __restrict__ A, const float* __restrict__ dt_bias, float* __restrict__ ob) {
  __shared__ float sk[128], sq[128];
  __shared__ float red[4][32];
  const int bid = static_cast<int>(blockIdx.x);
  const int nblk = static_cast<int>(gridDim.x);
  const int tid = static_cast<int>(threadIdx.x);
  const int rg = tid >> 5;
  const int lc = tid & 31;
  const int n_step_blks = v_heads * 4;

  for (int sb = bid; sb < n_step_blks; sb += nblk) {
    const int head = sb >> 2;
    const int tile = sb & 3;
    const int col = tile * 32 + lc;
    const int kh = head % k_heads;
    sq[tid] = conv_out[kh * 128 + tid];
    sk[tid] = conv_out[k_heads * 128 + kh * 128 + tid];
    __syncthreads();
    const float v = conv_out[2 * k_heads * 128 + head * 128 + col];
    const float beta = vx::kern::sigmoid_f(ab_b[head]);
    const float av = ab_a[head] + __ldg(dt_bias + head);
    const float sp = av > 20.f ? av : log1pf(expf(av));
    const float decay = expf(__ldg(A + head) * sp);
    float* S = state_base + static_cast<int64_t>(head) * 128 * 128;
    float s[32];
#pragma unroll
    for (int k = 0; k < 32; ++k) s[k] = vx::kern::sld(&S[(rg * 32 + k) * 128 + col]) * decay;
    float kv = 0.f;
#pragma unroll
    for (int k = 0; k < 32; ++k) kv = fmaf(s[k], sk[rg * 32 + k], kv);
    red[rg][lc] = kv;
    __syncthreads();
    const float kvc = red[0][lc] + red[1][lc] + red[2][lc] + red[3][lc];
    const float delta = (v - kvc) * beta;
    float o = 0.f;
#pragma unroll
    for (int k = 0; k < 32; ++k) {
      s[k] = fmaf(sk[rg * 32 + k], delta, s[k]);
      o = fmaf(s[k], sq[rg * 32 + k], o);
    }
#pragma unroll
    for (int k = 0; k < 32; ++k) vx::kern::sst(&S[(rg * 32 + k) * 128 + col], s[k]);
    __syncthreads();
    red[rg][lc] = o;
    __syncthreads();
    if (rg == 0) {
      const float ov = red[0][lc] + red[1][lc] + red[2][lc] + red[3][lc];
      ob[head * 128 + col] = ov;
      float ss = ov * ov;
#pragma unroll
      for (int off = 16; off > 0; off >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, off);
      if (lc == 0) g_r5_gdn_ss[slot][head * 4 + tile] = ss;
    }
    __syncthreads();
  }
}

// Phase 3: w_out (KS=4, RW=2 -> 1024 blocks for H=2048, 1280 for H=2560 -> ZERO wave tail on 108 SMs!)
__device__ __noinline__ void r5_gdn_phase3_out_inject(
    int H, int ncols_out, int slot,
    const uint8_t* __restrict__ w_out, int64_t rb_out,
    const float* __restrict__ ob2, const float* __restrict__ inj,
    float* __restrict__ hyper, const float* __restrict__ ffn_nw, float* __restrict__ hyp4s) {
  const int bid = static_cast<int>(blockIdx.x);
  const int nblk = static_cast<int>(gridDim.x);
  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int n_out_blks = H >> 1;  // 2 rows per CTA, all 4 warps cooperate (KS=4, RW=2)!
  const float inj0 = inj[0];
  const float inj1 = inj[1];
  const float inj2 = inj[2];
  const float inj3 = inj[3];
  float ss_loc[4] = {0.f, 0.f, 0.f, 0.f};
  __shared__ float sm_k[4][2];

  for (int blk = bid; blk < n_out_blks; blk += nblk) {
    const int row0 = blk * 2;
    const uint8_t* r0 = w_out + static_cast<int64_t>(row0) * rb_out;
    float p0, p1;
    r5_q8_0_row2_fp32_warp<4>(r0, r0 + rb_out, ob2, ncols_out, lane, warp, p0, p1);
    if (lane == 0) { sm_k[warp][0] = p0; sm_k[warp][1] = p1; }
    __syncthreads();
    if (tid < 2) {
      const int row = row0 + tid;
      const float y = (sm_k[0][tid] + sm_k[1][tid]) + (sm_k[2][tid] + sm_k[3][tid]);
      const float h0 = hyper[0 * H + row] + y * inj0;
      const float h1 = hyper[1 * H + row] + y * inj1;
      const float h2 = hyper[2 * H + row] + y * inj2;
      const float h3 = hyper[3 * H + row] + y * inj3;
      hyper[0 * H + row] = h0;
      hyper[1 * H + row] = h1;
      hyper[2 * H + row] = h2;
      hyper[3 * H + row] = h3;
      if (ffn_nw) {
        hyp4s[0 * H + row] = h0 * __ldg(ffn_nw + 0 * H + row);
        hyp4s[1 * H + row] = h1 * __ldg(ffn_nw + 1 * H + row);
        hyp4s[2 * H + row] = h2 * __ldg(ffn_nw + 2 * H + row);
        hyp4s[3 * H + row] = h3 * __ldg(ffn_nw + 3 * H + row);
        ss_loc[0] = fmaf(h0, h0, ss_loc[0]);
        ss_loc[1] = fmaf(h1, h1, ss_loc[1]);
        ss_loc[2] = fmaf(h2, h2, ss_loc[2]);
        ss_loc[3] = fmaf(h3, h3, ss_loc[3]);
      }
    }
    __syncthreads();
  }
  if (ffn_nw) {
    __shared__ float ws[4][2];
    if (tid < 2) {
#pragma unroll
      for (int s = 0; s < 4; ++s) ws[s][tid] = ss_loc[s];
    }
    __syncthreads();
    if (tid < 4 && bid < kR5MaxGrid) {
      g_r5_ss4_cta[slot][tid][bid] = ws[tid][0] + ws[tid][1];
    }
  }
}

[[maybe_unused]] static __global__ void __launch_bounds__(128, 6) ampere_r1_gdn_mega_kernel(R5GdnParams p) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  if (p.hdr && p.hdr->n_rows <= 0) return;
  auto g = cg::this_grid();
  const int bid = static_cast<int>(blockIdx.x);
  const int nblk = static_cast<int>(gridDim.x);
  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;

  // Phase 0: gdn_inputs (qkv + z RW=2 + alpha/beta)
  r5_gdn_phase0_inputs(
      p.D.H, p.D.conv_dim, p.D.v_heads, p.D.vd, p.ab_type,
      p.mixed, p.w_qkv, p.rb_qkv, p.w_z, p.rb_z, p.w_alpha, p.rb_alpha, p.w_beta, p.rb_beta,
      p.qkvb, p.zb, p.ab_a, p.ab_b);
  g.sync();

  const exec::RequestSlot rs = p.slots[p.rows[0].req];

  // Phase 1: gdn_conv
  {
    __shared__ float sh[32];
    const int n_conv_blks = p.D.conv_dim >> 7;
    const int nqk = 2 * p.D.k_heads;
    float* hist = p.P.gdn_conv + (static_cast<int64_t>(rs.state) * p.P.n_gdn + p.gl) * 3 * p.D.conv_dim;
    for (int cb = bid; cb < n_conv_blks; cb += nblk) {
      const int c = cb * 128 + tid;
      const float x = p.qkvb[c];
      const float h0 = hist[c], h1 = hist[p.D.conv_dim + c], h2 = hist[2 * p.D.conv_dim + c];
      float s = p.conv_w[c * 4 + 0] * h0;
      s += p.conv_w[c * 4 + 1] * h1;
      s += p.conv_w[c * 4 + 2] * h2;
      s += p.conv_w[c * 4 + 3] * x;
      float y = vx::kern::silu_f(s);
      hist[c] = h1;
      hist[p.D.conv_dim + c] = h2;
      hist[2 * p.D.conv_dim + c] = x;
      if (cb < nqk) {
        const float ss = vx::kern::block_sum(y * y, sh);
        y *= 1.f / sqrtf(ss + 1e-6f);
        if (cb < p.D.k_heads) y /= sqrtf(static_cast<float>(p.D.kd));
      }
      p.conv_out[c] = y;
    }
  }
  g.sync();

  // Phase 2A: gdn_step (4 tiles/head, 0 atomics)
  float* state_base = p.P.gdn_state + (static_cast<int64_t>(rs.state) * p.P.n_gdn + p.gl) * p.D.v_heads * 128 * 128;
  r5_gdn_phase2_step(p.D.k_heads, p.D.v_heads, p.slot, state_base, p.conv_out, p.ab_a, p.ab_b, p.A, p.dt_bias, p.ob);
  g.sync();

  // Phase 2B: gdn_out_norm
  for (int head = bid; head < p.D.v_heads; head += nblk) {
    const float tot = (g_r5_gdn_ss[p.slot][head * 4 + 0] + g_r5_gdn_ss[p.slot][head * 4 + 2]) +
                      (g_r5_gdn_ss[p.slot][head * 4 + 1] + g_r5_gdn_ss[p.slot][head * 4 + 3]);
    const float rr = 1.f / sqrtf(tot / 128.f + p.D.eps);
    const int idx = head * 128 + tid;
    p.ob2[idx] = p.ob[idx] * rr * __ldg(p.ssm_norm + tid) * vx::kern::sigmoid_f(p.zb[idx]);
  }
  g.sync();

  // Phase 3: w.out GEMV (KS=4, RW=2) + inject into hyper + optional hc_ffn hyp4s & flat ss4
  r5_gdn_phase3_out_inject(
      p.D.H, p.D.v_heads * p.D.vd, p.slot,
      p.w_out, p.rb_out, p.ob2, p.inj, p.hyper, p.ffn_nw, p.hyp4s);

  if (p.ffn_nw) {
    g.sync();
    if (bid == 0) {
      const int s = warp;
      const int nb_use = min(nblk, kR5MaxGrid);
      float sv = 0.f;
      for (int i = lane; i < nb_use; i += 32) sv += g_r5_ss4_cta[p.slot][s][i];
#pragma unroll
      for (int o = 16; o > 0; o >>= 1) sv += __shfl_xor_sync(0xffffffffu, sv, o);
      if (lane == 0) g_r5_rv[p.slot][s] = rsqrtf(sv / static_cast<float>(p.D.H) + p.D.eps);
    }
    // Quantize hyp4s -> L2-hot 2-limb Q8_1 across all CTAs while CTA 0 finishes rv (0 extra g.sync!).
    r5_quant_hyp4s_grid(p.D.H, p.slot, p.hyp4s);
  }
#else
  (void)p;
#endif
}

inline bool try_launch_gdn_r1_mega(int ab_type, const R5GdnParams& p, cudaStream_t st,
                                   bool all_vram = true, int carveout_pct = 75) {
  if (!r5_gdn_mega_on_for(all_vram) || (p.D.H != 2048 && p.D.H != 2560) || p.D.kd != 128 || p.D.vd != 128 || p.D.HC != 4 ||
      p.D.v_heads <= 0 || p.D.v_heads > 64 || (p.D.conv_dim % 128) != 0 ||
      (ab_type != T_BF16 && ab_type != T_Q8_0 && ab_type != T_F32))
    return false;
  const int grid = coop_grid_for(ampere_r1_gdn_mega_kernel, 128, kR5MaxGrid, 0, -1, carveout_pct);
  if (grid <= 0) return false;
  R5GdnParams arg = p;
  arg.ab_type = ab_type;
  void* args[] = {&arg};
  const cudaError_t err = cudaLaunchCooperativeKernel(
      reinterpret_cast<const void*>(ampere_r1_gdn_mega_kernel),
      dim3(static_cast<unsigned>(grid)), dim3(128), args, 0, st);
  return err == cudaSuccess;
}

// =================================================================================================
// MEGA-KERNEL #3: Cooperative HcFfn + Router + Shared + FITQ Experts + Combine + NextHc
//   6 CTAs/SM (max shared carveout + exact per-format dyn SMEM), <=80 regs, 0 spills, supports fs=512 & 640!
// =================================================================================================

// Phase 1: Single-wave warp-parallel [Router 2-row/warp || shg || FitqAct128(mixed) || Shared GU+SiLU]
//   Qwen4 (E=256, fs=512, H=2048): 128 + 1 + 16 + 512 = 657 warps <= 672 warps (1 SINGLE WAVE on 3060 & A100, 0 __syncthreads!)
__device__ __noinline__ void r5_moe_phase1_rtr_shgu(const R5MoeMegaParams* __restrict__ p) {
  const int H = p->D.H;
  const int n_expert = p->D.n_expert;
  const int fs = p->fs;
  const int tid = static_cast<int>(threadIdx.x);
  const int g_wid = static_cast<int>(blockIdx.x) * 4 + (tid >> 5);
  const int nwarps = static_cast<int>(gridDim.x) * 4;
  const int lane = tid & 31;

  const int w_rtr = n_expert >> 1;  // 2 BF16 rows/warp (2x mixed reuse!)
  const int w_shg = w_rtr;          // 1 warp
  const int w_qx0 = w_rtr + 1;
  const int n_qx = H >> 7;
  const int w_sh0 = w_qx0 + n_qx;
  const int total_w = w_sh0 + fs;

  const float* mixed = p->mixed;
  for (int wi = g_wid; wi < total_w; wi += nwarps) {
    if (wi < w_rtr) {
      const int e0 = wi * 2;
      const uint8_t* r0 = p->w_router + static_cast<int64_t>(e0) * p->rb_router;
      float v0, v1;
      r5_bf16_row2_warp(r0, r0 + p->rb_router, mixed, H, lane, v0, v1);
      if (lane == 0) { p->rlog[e0] = v0; p->rlog[e0 + 1] = v1; }
    } else if (wi == w_shg) {
      float acc = 0.f;
      const int n4 = H >> 2;
      const float4* xp = reinterpret_cast<const float4*>(mixed);
      const float4* wp = reinterpret_cast<const float4*>(p->w_shg);
      for (int i4 = lane; i4 < n4; i4 += 32) {
        const float4 xv = xp[i4];
        const float4 wv = __ldg(wp + i4);
        acc = fmaf(wv.x, xv.x, fmaf(wv.y, xv.y, fmaf(wv.z, xv.z, fmaf(wv.w, xv.w, acc))));
      }
      acc = vx::kern::group_sum<32>(acc);
      if (lane == 0) p->shl[0] = acc;
    } else if (wi < w_sh0) {
      const int bi = wi - w_qx0;
      const float4 xv = *reinterpret_cast<const float4*>(mixed + bi * 128 + lane * 4);
      vx::kern::fitq_k::quant_act128_in_reg(xv.x, xv.y, xv.z, xv.w, lane, p->xq + bi);
    } else {
      const int j = wi - w_sh0;
      const uint8_t* rg = p->w_gate_sh + static_cast<int64_t>(j) * p->rb_sh_gu;
      const uint8_t* ru = p->w_up_sh + static_cast<int64_t>(j) * p->rb_sh_gu;
      float ag, au;
      r5_q8_0_row2_fp32_warp<1>(rg, ru, mixed, H, lane, 0, ag, au);
      if (lane == 0) p->hs[j] = __fdividef(ag, 1.f + __expf(-ag)) * au;
    }
  }
}

// Phase 2: Parallel [CTA 0: Fast Top-K+Groups (FP32 expf on sm_86, FP64 on sm_80) || CTAs 1..N-1: Shared Down RW=2]
__device__ __noinline__ void r5_moe_phase2_topk_shdn(const R5MoeMegaParams* __restrict__ p) {
  const int H = p->D.H;
  const int n_expert = p->D.n_expert;
  const int K = p->D.n_used;
  const int fs = p->fs;
  const int layer = p->layer;
  const int slot = p->slot;
  const int bid = static_cast<int>(blockIdx.x);
  const int nblk = static_cast<int>(gridDim.x);
  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int n_shdn_pairs = H >> 1;  // RW=2: 2 rows per warp -> 1024..1280 warp-tasks!

  if (bid == 0) {
    extern __shared__ uint32_t sm_dyn[];
    float* cand_v = reinterpret_cast<float*>(sm_dyn);
    int* cand_e = reinterpret_cast<int*>(sm_dyn + 64);
    const int e_per_t = (n_expert <= 256) ? 2 : 4;
    const int base_e = tid * e_per_t;
    float v[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const float lx = (j < e_per_t && (base_e + j) < n_expert) ? p->rlog[base_e + j] : -INFINITY;
      v[j] = isnan(lx) ? -INFINITY : lx;
    }
    unsigned taken = 0u;
    for (int k = 0; k < K; ++k) {
      float lv = -INFINITY;
      int le = 0x7fffffff, lj = -1;
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        if (j < e_per_t && !(taken & (1u << j))) {
          if (lj < 0 || v[j] > lv) { lv = v[j]; le = base_e + j; lj = j; }
        }
      }
      float bv = lv;
      int be = le;
#pragma unroll
      for (int o = 16; o > 0; o >>= 1) {
        const float ov = __shfl_xor_sync(0xffffffffu, bv, o);
        const int oe = __shfl_xor_sync(0xffffffffu, be, o);
        if (ov > bv || (ov == bv && oe < be)) { bv = ov; be = oe; }
      }
      if (lane == 0) { cand_v[warp * K + k] = bv; cand_e[warp * K + k] = be; }
      if (be == le && lj >= 0) taken |= (1u << lj);
    }
    __syncthreads();
    if (warp == 0) {
      const int ncand = 4 * K;
      float c0 = (lane < ncand) ? cand_v[lane] : -INFINITY;
      int e0c = (lane < ncand) ? cand_e[lane] : 0x7fffffff;
      float c1 = (lane + 32 < ncand) ? cand_v[lane + 32] : -INFINITY;
      int e1c = (lane + 32 < ncand) ? cand_e[lane + 32] : 0x7fffffff;
      float my_tv = -INFINITY;
      int my_te = lane;
      for (int k = 0; k < K; ++k) {
        const bool pick1 = (c1 > c0) || (c1 == c0 && e1c < e0c);
        float bv = pick1 ? c1 : c0;
        int be = pick1 ? e1c : e0c;
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
          const float ov = __shfl_xor_sync(0xffffffffu, bv, o);
          const int oe = __shfl_xor_sync(0xffffffffu, be, o);
          if (ov > bv || (ov == bv && oe < be)) { bv = ov; be = oe; }
        }
        if (lane == k) { my_tv = bv; my_te = be; }
        if (e0c == be) { c0 = -INFINITY; e0c = 0x7fffffff; }
        if (e1c == be) { c1 = -INFINITY; e1c = 0x7fffffff; }
      }
      const float m = __shfl_sync(0xffffffffu, my_tv, 0);
      const bool m_fin = isfinite(m);
      float w_out = 1.f / static_cast<float>(K);
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ == 800)
      const double pe = (lane < K && m_fin && isfinite(my_tv)) ? exp(static_cast<double>(my_tv - m)) : 0.0;
      double sum = pe;
#pragma unroll
      for (int o = 8; o > 0; o >>= 1) sum += __shfl_xor_sync(0xffffffffu, sum, o);
      if (sum > 0.0 && isfinite(sum)) w_out = static_cast<float>(pe / sum);
#else
      const float pe = (lane < K && m_fin && isfinite(my_tv)) ? expf(my_tv - m) : 0.f;
      float sum = pe;
#pragma unroll
      for (int o = 8; o > 0; o >>= 1) sum += __shfl_xor_sync(0xffffffffu, sum, o);
      if (sum > 0.f && isfinite(sum)) w_out = pe / sum;
#endif
      uint64_t vp = 0ull;
      if (lane < K) {
        const int e = (my_te >= 0 && my_te < n_expert) ? my_te : lane;
        p->chosen[lane] = e;
        p->wts[lane] = w_out;
        vp = p->d_vram_ptr[static_cast<int64_t>(layer) * n_expert + e];
        p->cell_ptr[lane] = vp;
      }
      const bool own = (lane < K) && (vp != 0ull);
      const unsigned own_m = __ballot_sync(0xffffffffu, own);
      if (lane < K && own) {
        const int gi = __popc(own_m & ((1u << lane) - 1u));
        g_r5_grp_ptr[slot][gi] = vp;
        g_r5_ent_dst[slot][gi] = lane;
      }
      if (lane == 0) {
        const int ng = __popc(own_m);
        g_r5_ng[slot] = ng;
        p->sg[0] = 1.f / (1.f + expf(-p->shl[0]));
        if (p->stats) {
          if (ng) atomicAdd(&p->stats[layer].cells, static_cast<unsigned long long>(ng));
          if (p->bump_windows) atomicAdd(&p->stats[layer].windows, 1ull);
        }
      }
    }
    if (nblk == 1) {
      __syncthreads();
      for (int wp = warp; wp < n_shdn_pairs; wp += 4) {
        const int row0 = wp * 2;
        const uint8_t* r0 = p->w_down_sh + static_cast<int64_t>(row0) * p->rb_sh_dn;
        float v0, v1;
        r5_q8_0_row2_fp32_warp<1>(r0, r0 + p->rb_sh_dn, p->hs, fs, lane, 0, v0, v1);
        if (lane == 0) { p->ds[row0] = v0; p->ds[row0 + 1] = v1; }
      }
    }
  } else {
    const int n_sh_warps = (nblk - 1) * 4;
    const int my_w = (bid - 1) * 4 + warp;
    for (int wp = my_w; wp < n_shdn_pairs; wp += n_sh_warps) {
      const int row0 = wp * 2;
      const uint8_t* r0 = p->w_down_sh + static_cast<int64_t>(row0) * p->rb_sh_dn;
      float v0, v1;
      r5_q8_0_row2_fp32_warp<1>(r0, r0 + p->rb_sh_dn, p->hs, fs, lane, 0, v0, v1);
      if (lane == 0) { p->ds[row0] = v0; p->ds[row0 + 1] = v1; }
    }
  }
}

// Phase 3: Continuous zero-drain cp.async + dynamic warp work-stealing FITQ GU+SwiGLU!
//   Eliminates 100% of inter-row cp.async pipeline drains AND 100% of static wave quantization!
template <int FTYPE_GU>
__device__ __noinline__ void r5_moe_phase3_fitq_gu(const R5MoeMegaParams* __restrict__ p) {
  extern __shared__ uint32_t sm_dyn[];
  using TrG = vx::quant::fitq::Traits<FTYPE_GU>;
  constexpr int BB_G = TrG::kBlockBytes;
  constexpr int kSmWG = (((8 * BB_G + 32) >> 4) << 2);

  const int slot = p->slot;
  const int ng = g_r5_ng[slot];
  if (ng <= 0) return;
  const int H = p->D.H;
  const int ff = p->D.ff;
  const int64_t up_off = p->up_off;
  const int64_t gu_row = p->gu_row;
  const vx::kern::fitq_k::FitqAct128* xq = p->xq;
  float* hbuf_entries = p->hbuf_entries;

  const int warp = static_cast<int>(threadIdx.x) >> 5;
  const int lane = static_cast<int>(threadIdx.x) & 31;
  const int bi = lane >> 3;
  const int sub = lane & 7;
  const int nb = H >> 7;
  const int nchunks = (nb + 7) >> 3;
  const int total_tasks = ng * ff;
  auto sm_w = [&](int w, int stg, int side) -> uint32_t* {
    return sm_dyn + ((w * 4 + stg * 2 + side) * kSmWG);
  };
  auto grab_task = [&]() -> int {
    int t = 0;
    if (lane == 0) t = static_cast<int>(atomicAdd(&g_r5_work[slot][0], 1u));
    return __shfl_sync(0xffffffffu, t, 0);
  };
  auto decode_w = [&](int w, int& eg, int& j) {
    if (ff == 512) { eg = w >> 9; j = w & 511; }
    else { eg = w / ff; j = w - eg * ff; }
  };

  int cur_w = grab_task();
  if (cur_w >= total_tasks) return;
  int cur_eg, cur_j;
  decode_w(cur_w, cur_eg, cur_j);
  const uint8_t* cur_base = reinterpret_cast<const uint8_t*>(g_r5_grp_ptr[slot][cur_eg]);
  int lg_cur = vx::kern::fitq_k::stage_fitq_cg16_fast(
      cur_base + static_cast<int64_t>(cur_j) * gu_row, min(8, nb) * BB_G, lane, sm_w(warp, 0, 0));
  int lu_cur = vx::kern::fitq_k::stage_fitq_cg16_fast(
      cur_base + up_off + static_cast<int64_t>(cur_j) * gu_row, min(8, nb) * BB_G, lane, sm_w(warp, 0, 1));
  vx::gpu::cp_async_commit();

  int stg = 0, ch = 0;
  float acc_g = 0.0f, acc_u = 0.0f;

#pragma unroll 1
  for (;;) {
    const int nxt_ch = (ch + 1 < nchunks) ? (ch + 1) : 0;
    const int nxt_w = (nxt_ch != 0) ? cur_w : grab_task();
    int lg_nxt = 0, lu_nxt = 0;
    int nxt_eg = cur_eg, nxt_j = cur_j;
    const uint8_t* nxt_base = cur_base;
    if (nxt_w < total_tasks) {
      if (nxt_ch == 0) {
        decode_w(nxt_w, nxt_eg, nxt_j);
        nxt_base = reinterpret_cast<const uint8_t*>(g_r5_grp_ptr[slot][nxt_eg]);
      }
      const int bn = nxt_ch * 8;
      const int rem_n = min(8, nb - bn);
      lg_nxt = vx::kern::fitq_k::stage_fitq_cg16_fast(
          nxt_base + static_cast<int64_t>(nxt_j) * gu_row + static_cast<int64_t>(bn) * BB_G,
          rem_n * BB_G, lane, sm_w(warp, stg ^ 1, 0));
      lu_nxt = vx::kern::fitq_k::stage_fitq_cg16_fast(
          nxt_base + up_off + static_cast<int64_t>(nxt_j) * gu_row + static_cast<int64_t>(bn) * BB_G,
          rem_n * BB_G, lane, sm_w(warp, stg ^ 1, 1));
      vx::gpu::cp_async_commit();
      vx::gpu::cp_async_wait<1>();
    } else {
      vx::gpu::cp_async_wait<0>();
    }
    __syncwarp();

    const int b0 = ch * 8;
    const int rem = min(8, nb - b0);
    const uint32_t* sw_g = sm_w(warp, stg, 0);
    const uint32_t* sw_u = sm_w(warp, stg, 1);

#pragma unroll
    for (int bs = 0; bs < 8; bs += 4) {
      const int b_idx = bs + bi;
      float sc_g = 0.0f, sc_u = 0.0f;
      int32_t ig = 0, iu = 0;
      const vx::kern::fitq_k::FitqAct128* ax = nullptr;
      if (b_idx < rem) {
        ax = xq + (b0 + b_idx);
        const int4 xq4 = reinterpret_cast<const int4*>(ax->qs)[sub];
        {
          const int boff = lg_cur + b_idx * BB_G;
          const int bw = boff >> 2;
          const bool odd = (boff & 2) != 0;
          sc_g = vx::kern::fitq_k::fitq_smem_d(sw_g, bw, odd);
          uint32_t q[4];
          vx::kern::fitq_k::decode_4steps_smem<FTYPE_GU>(sw_g, bw, odd, sub, q);
          ig = vx::kern::fitq_k::dp4a_u8s8(q[0], xq4.x, 0);
          ig = vx::kern::fitq_k::dp4a_u8s8(q[1], xq4.y, ig);
          ig = vx::kern::fitq_k::dp4a_u8s8(q[2], xq4.z, ig);
          ig = vx::kern::fitq_k::dp4a_u8s8(q[3], xq4.w, ig);
        }
        {
          const int boff = lu_cur + b_idx * BB_G;
          const int bw = boff >> 2;
          const bool odd = (boff & 2) != 0;
          sc_u = vx::kern::fitq_k::fitq_smem_d(sw_u, bw, odd);
          uint32_t q[4];
          vx::kern::fitq_k::decode_4steps_smem<FTYPE_GU>(sw_u, bw, odd, sub, q);
          iu = vx::kern::fitq_k::dp4a_u8s8(q[0], xq4.x, 0);
          iu = vx::kern::fitq_k::dp4a_u8s8(q[1], xq4.y, iu);
          iu = vx::kern::fitq_k::dp4a_u8s8(q[2], xq4.z, iu);
          iu = vx::kern::fitq_k::dp4a_u8s8(q[3], xq4.w, iu);
        }
      }
      ig += __shfl_xor_sync(0xFFFFFFFFu, ig, 1);
      ig += __shfl_xor_sync(0xFFFFFFFFu, ig, 2);
      ig += __shfl_xor_sync(0xFFFFFFFFu, ig, 4);
      iu += __shfl_xor_sync(0xFFFFFFFFu, iu, 1);
      iu += __shfl_xor_sync(0xFFFFFFFFu, iu, 2);
      iu += __shfl_xor_sync(0xFFFFFFFFu, iu, 4);
      float vg = 0.0f, vu = 0.0f;
      if (b_idx < rem && sub == 0) {
        const float sa = ax->sum_a;
        const float sx = ax->scale;
        vg = __fmaf_rn(-TrG::kCentre, sa, static_cast<float>(ig)) * (sc_g * sx);
        vu = __fmaf_rn(-TrG::kCentre, sa, static_cast<float>(iu)) * (sc_u * sx);
      }
      vg += __shfl_xor_sync(0xFFFFFFFFu, vg, 8);
      vg += __shfl_xor_sync(0xFFFFFFFFu, vg, 16);
      vu += __shfl_xor_sync(0xFFFFFFFFu, vu, 8);
      vu += __shfl_xor_sync(0xFFFFFFFFu, vu, 16);
      acc_g += vg;
      acc_u += vu;
    }

    if (ch + 1 == nchunks) {
      if (lane == 0) {
        hbuf_entries[static_cast<int64_t>(cur_eg) * ff + cur_j] = vx::kern::silu_f(acc_g) * acc_u;
      }
      acc_g = 0.0f;
      acc_u = 0.0f;
    }
    __syncwarp();
    if (nxt_w >= total_tasks) break;
    cur_w = nxt_w;
    cur_eg = nxt_eg;
    cur_j = nxt_j;
    cur_base = nxt_base;
    ch = nxt_ch;
    stg ^= 1;
    lg_cur = lg_nxt;
    lu_cur = lu_nxt;
  }
}

// Phase 5: Continuous zero-drain cp.async + dynamic 2-slab warp work-stealing FITQ Down!
//   Eliminates 100% of inter-slab cp.async drains, caches hq per expert, 0 static wave tail!
template <int FTYPE_DN>
__device__ __noinline__ void r5_moe_phase5_fitq_dn(const R5MoeMegaParams* __restrict__ p) {
  extern __shared__ uint32_t sm_dyn[];
  using TrD = vx::quant::fitq::Traits<FTYPE_DN>;
  constexpr int BB_D = TrD::kBlockBytes;
  constexpr int kSmWD = (((2 * 5 * BB_D + 32) >> 4) << 2);

  const int slot = p->slot;
  const int ng = g_r5_ng[slot];
  if (ng <= 0) return;
  const int H = p->D.H;
  const int ff = p->D.ff;
  const int64_t down_off = p->down_off;
  const int64_t down_row = p->down_row;
  const vx::kern::fitq_k::FitqAct128* hq = p->hq;
  float* dbuf = p->dbuf;

  const int warp = static_cast<int>(threadIdx.x) >> 5;
  const int lane = static_cast<int>(threadIdx.x) & 31;
  const int n_slabs_e = H >> 1;  // 1024 (H=2048) or 1280 (H=2560), always even!
  const int total_slabs = ng * n_slabs_e;
  const int nb = ff >> 7;
  const int bi = lane >> 3;
  const int sub = lane & 7;
  const int row_bytes = static_cast<int>(down_row);
  auto sm_w = [&](int w, int stg) -> uint32_t* {
    return sm_dyn + ((w * 2 + stg) * kSmWD);
  };
  auto grab_pair = [&]() -> int {
    int s = 0;
    if (lane == 0) s = static_cast<int>(atomicAdd(&g_r5_work[slot][1], 2u));
    return __shfl_sync(0xffffffffu, s, 0);
  };
  auto decode_slab = [&](int s, int& eg, int& og) {
    if (H == 2048) { eg = s >> 10; og = (s & 1023) << 1; }
    else { eg = s / n_slabs_e; og = (s - eg * n_slabs_e) << 1; }
  };
  auto stage_slab = [&](const uint8_t* wbase, int og, int stg) -> int {
    const uint8_t* src = wbase + static_cast<int64_t>(og) * down_row;
    const int nb_bytes = 2 * row_bytes;
    if ((og + 2) < H) {
      return vx::kern::fitq_k::stage_fitq_cg16_fast(src, nb_bytes, lane, sm_w(warp, stg));
    }
    return vx::kern::fitq_k::stage_fitq_bytes_cg16(src, nb_bytes, lane, sm_w(warp, stg), true, false);
  };

  int cur_s = grab_pair();
  if (cur_s >= total_slabs) return;
  int burst_rem = 1;  // 1 more slab left in this 2-slab burst (cur_s + 1)
  int cur_eg, cur_og;
  decode_slab(cur_s, cur_eg, cur_og);
  const uint8_t* cur_wbase = reinterpret_cast<const uint8_t*>(g_r5_grp_ptr[slot][cur_eg]) + down_off;
  int lead_cur = stage_slab(cur_wbase, cur_og, 0);
  vx::gpu::cp_async_commit();

  int cached_eg = -1;
  int cached_ent = 0;
  int4 hq4_0 = make_int4(0, 0, 0, 0), hq4_4 = make_int4(0, 0, 0, 0);
  float h_sum0 = 0.0f, h_sc0 = 0.0f, h_sum4 = 0.0f, h_sc4 = 0.0f;
  int stg = 0;

#pragma unroll 1
  for (;;) {
    int nxt_s;
    if (burst_rem > 0) {
      nxt_s = cur_s + 1;
      burst_rem = 0;
    } else {
      nxt_s = grab_pair();
      burst_rem = 1;
    }
    int nxt_eg = cur_eg, nxt_og = cur_og + 2;
    const uint8_t* nxt_wbase = cur_wbase;
    int lead_nxt = 0;
    if (nxt_s < total_slabs) {
      if (burst_rem == 1) {
        decode_slab(nxt_s, nxt_eg, nxt_og);
        nxt_wbase = reinterpret_cast<const uint8_t*>(g_r5_grp_ptr[slot][nxt_eg]) + down_off;
      }
      lead_nxt = stage_slab(nxt_wbase, nxt_og, stg ^ 1);
      vx::gpu::cp_async_commit();
      vx::gpu::cp_async_wait<1>();
    } else {
      vx::gpu::cp_async_wait<0>();
    }
    __syncwarp();

    if (cur_eg != cached_eg) {
      cached_eg = cur_eg;
      cached_ent = g_r5_ent_dst[slot][cur_eg];
      const vx::kern::fitq_k::FitqAct128* hq0 = hq + static_cast<int64_t>(cur_eg) * nb;
      if (bi < nb) {
        hq4_0 = reinterpret_cast<const int4*>(hq0[bi].qs)[sub];
        h_sum0 = hq0[bi].sum_a;
        h_sc0 = hq0[bi].scale;
      }
      if (nb == 5) {
        hq4_4 = reinterpret_cast<const int4*>(hq0[4].qs)[sub];
        h_sum4 = hq0[4].sum_a;
        h_sc4 = hq0[4].scale;
      }
    }

    const uint32_t* sw = sm_w(warp, stg);
    float acc_mine = 0.0f;
#pragma unroll 1
    for (int r = 0; r < 2; ++r) {
      float sc = 0.0f;
      int32_t isum = 0;
      if (bi < nb) {
        const int boff = lead_cur + r * row_bytes + bi * BB_D;
        const int bw = boff >> 2;
        const bool odd = (boff & 2) != 0;
        sc = vx::kern::fitq_k::fitq_smem_d(sw, bw, odd);
        uint32_t q[4];
        vx::kern::fitq_k::decode_4steps_smem<FTYPE_DN>(sw, bw, odd, sub, q);
        isum = vx::kern::fitq_k::dp4a_u8s8(q[0], hq4_0.x, 0);
        isum = vx::kern::fitq_k::dp4a_u8s8(q[1], hq4_0.y, isum);
        isum = vx::kern::fitq_k::dp4a_u8s8(q[2], hq4_0.z, isum);
        isum = vx::kern::fitq_k::dp4a_u8s8(q[3], hq4_0.w, isum);
      }
      isum += __shfl_xor_sync(0xFFFFFFFFu, isum, 1);
      isum += __shfl_xor_sync(0xFFFFFFFFu, isum, 2);
      isum += __shfl_xor_sync(0xFFFFFFFFu, isum, 4);
      float v = 0.0f;
      if (bi < nb && sub == 0) {
        v = __fmaf_rn(-TrD::kCentre, h_sum0, static_cast<float>(isum)) * (sc * h_sc0);
      }
      v += __shfl_xor_sync(0xFFFFFFFFu, v, 8);
      v += __shfl_xor_sync(0xFFFFFFFFu, v, 16);
      if (bi == r && sub == 0) acc_mine = v;
    }
    if (nb == 5) {
      float sc = 0.0f;
      int32_t isum = 0;
      if (bi < 2) {
        const int boff = lead_cur + bi * row_bytes + 4 * BB_D;
        const int bw = boff >> 2;
        const bool odd = (boff & 2) != 0;
        sc = vx::kern::fitq_k::fitq_smem_d(sw, bw, odd);
        uint32_t q[4];
        vx::kern::fitq_k::decode_4steps_smem<FTYPE_DN>(sw, bw, odd, sub, q);
        isum = vx::kern::fitq_k::dp4a_u8s8(q[0], hq4_4.x, 0);
        isum = vx::kern::fitq_k::dp4a_u8s8(q[1], hq4_4.y, isum);
        isum = vx::kern::fitq_k::dp4a_u8s8(q[2], hq4_4.z, isum);
        isum = vx::kern::fitq_k::dp4a_u8s8(q[3], hq4_4.w, isum);
      }
      isum += __shfl_xor_sync(0xFFFFFFFFu, isum, 1);
      isum += __shfl_xor_sync(0xFFFFFFFFu, isum, 2);
      isum += __shfl_xor_sync(0xFFFFFFFFu, isum, 4);
      if (bi < 2 && sub == 0) {
        acc_mine += __fmaf_rn(-TrD::kCentre, h_sum4, static_cast<float>(isum)) * (sc * h_sc4);
      }
    }
    if (bi < 2 && sub == 0) {
      dbuf[static_cast<int64_t>(cached_ent) * H + (cur_og + bi)] = acc_mine;
    }
    __syncwarp();
    if (nxt_s >= total_slabs) break;
    cur_s = nxt_s;
    cur_eg = nxt_eg;
    cur_og = nxt_og;
    cur_wbase = nxt_wbase;
    stg ^= 1;
    lead_cur = lead_nxt;
  }
}

__device__ __noinline__ void r5_moe_phase6_combine(const R5MoeMegaParams* __restrict__ p) {
  const int H = p->D.H;
  const int K = p->D.n_used;
  const int slot = p->slot;
  const int has_next_nw = p->has_next_nw;
  const int n_blks = H >> 7;
  const int nb_s = H >> 5;
  const int bid = static_cast<int>(blockIdx.x);
  const int nblk = static_cast<int>(gridDim.x);
  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const float sgr = p->sg[0];
  const float inj0 = p->inj[0];
  const float inj1 = p->inj[1];
  const float inj2 = p->inj[2];
  const float inj3 = p->inj[3];
  float wv[10];
#pragma unroll
  for (int k = 0; k < 10; ++k) wv[k] = (k < K) ? p->wts[k] : 0.f;
  __shared__ float ws[4][4];
  __shared__ __align__(16) int8_t sm_q1[4][32];
  __shared__ __align__(16) int8_t sm_q2[4][32];

  for (int b = bid; b < n_blks; b += nblk) {
    const int i = b * 128 + tid;
    float y = 0.f;
#pragma unroll
    for (int k = 0; k < 10; ++k) {
      if (k < K) y = fmaf(wv[k], p->dbuf[static_cast<int64_t>(k) * H + i], y);
    }
    y += sgr * p->ds[i];

    const float inj_v[4] = {inj0, inj1, inj2, inj3};
#pragma unroll
    for (int s = 0; s < 4; ++s) {
      const size_t off = static_cast<size_t>(s) * H + i;
      const float h = p->hyper[off] + y * inj_v[s];
      p->hyper[off] = h;
      if (has_next_nw) {
        const float yn = h * __ldg(p->hc_next.norm + off);
        p->hyp4s[off] = yn;
        r5_quant_hyp4s_warp(yn, lane, slot, s * nb_s + b * 4 + warp, sm_q1[warp], sm_q2[warp]);
        float ss = h * h;
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, o);
        if (lane == 0) ws[s][warp] = ss;
      }
    }
    if (has_next_nw) {
      __syncthreads();
      if (tid < 4) {
        const int s = tid;
        g_r5_ss4_cta[slot][s][b] = (ws[s][0] + ws[s][1]) + (ws[s][2] + ws[s][3]);
      }
      __syncthreads();
    }
  }
}

[[maybe_unused]] static __global__ void __launch_bounds__(128, 6) ampere_r1_moe_nexthc_mega_kernel(R5MoeMegaParams p) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  if (p.hdr && p.hdr->n_rows <= 0) return;
  __shared__ R5MoeMegaParams sm_p;
  __shared__ R5HcCallArgs sm_hc_a;
  if (threadIdx.x == 0) {
    sm_p = p;
    sm_hc_a = {&sm_p.hc_ffn, sm_p.hyp4s, sm_p.t320, sm_p.inj, sm_p.mixed,
               sm_p.D.H, sm_p.slot, sm_p.D.eps, (!sm_p.pre_ss) ? 1 : 0};
  }
  if (blockIdx.x == 0 && threadIdx.x < 4) g_r5_work[p.slot][threadIdx.x] = 0u;
  __syncthreads();

  // Phase 0: HcFfn (2-limb dp4a + 2x-uint4 burst, 0 spills!)
  if (!sm_p.pre_ss) {
    r5_phase_hc_norm(cg::this_grid(), sm_p.D.H, sm_p.slot, sm_p.hyper, sm_p.hc_ffn.norm, sm_p.hyp4s);
  } else if (sm_p.legacy_ss4) {
    r5_phase_import_legacy_ss4(cg::this_grid(), sm_p.D.H, sm_p.slot, sm_p.D.eps, sm_p.legacy_ss4, sm_p.hyp4s);
  }
  r5_phase_hc_down(&sm_hc_a);
  cg::this_grid().sync();
  r5_phase_hc_up(&sm_hc_a);
  cg::this_grid().sync();

  // Phase 1: Single-wave parallel [Router || shg || FitqAct128(mixed) || Shared GU+SiLU]
  r5_moe_phase1_rtr_shgu(&sm_p);
  cg::this_grid().sync();

  // Phase 2: Parallel [CTA 0: Top-K + Groups || CTAs 1..N-1: Shared Down RW=2]
  r5_moe_phase2_topk_shdn(&sm_p);
  cg::this_grid().sync();

  // Phase 3: Routed Experts FITQ GU+SwiGLU (continuous cp.async + dynamic warp stealing)
  switch (sm_p.gu_type) {
    case T_FITQ_T2:   r5_moe_phase3_fitq_gu<T_FITQ_T2>(&sm_p); break;
    case T_FITQ_T2P5: r5_moe_phase3_fitq_gu<T_FITQ_T2P5>(&sm_p); break;
    case T_FITQ_T3:   r5_moe_phase3_fitq_gu<T_FITQ_T3>(&sm_p); break;
    case T_FITQ_T3P5: r5_moe_phase3_fitq_gu<T_FITQ_T3P5>(&sm_p); break;
    case T_FITQ_T4:   r5_moe_phase3_fitq_gu<T_FITQ_T4>(&sm_p); break;
    case T_FITQ_T5:   r5_moe_phase3_fitq_gu<T_FITQ_T5>(&sm_p); break;
    default: break;
  }
  cg::this_grid().sync();

  // Phase 4: Flat hbuf -> FitqAct128 hq
  {
    const int ng = g_r5_ng[sm_p.slot];
    if (ng > 0) {
      const int bid = static_cast<int>(blockIdx.x);
      const int nblk = static_cast<int>(gridDim.x);
      const int warp = static_cast<int>(threadIdx.x) >> 5;
      const int lane = static_cast<int>(threadIdx.x) & 31;
      const int nb_ff = sm_p.D.ff >> 7;
      const int total_q = ng * nb_ff;
      const int total_qblks = (total_q + 3) >> 2;
      for (int qb = bid; qb < total_qblks; qb += nblk) {
        const int idx = qb * 4 + warp;
        if (idx < total_q) {
          const int eg = idx / nb_ff;
          const int b = idx - eg * nb_ff;
          const float* hr = sm_p.hbuf_entries + static_cast<int64_t>(eg) * sm_p.D.ff + b * 128 + lane * 4;
          const float4 hv = *reinterpret_cast<const float4*>(hr);
          vx::kern::fitq_k::quant_act128_in_reg(hv.x, hv.y, hv.z, hv.w, lane, sm_p.hq + idx);
        }
      }
    }
  }
  cg::this_grid().sync();

  // Phase 5: Routed Experts FITQ Down (continuous cp.async + dynamic 2-slab warp stealing)
  switch (sm_p.dn_type) {
    case T_FITQ_T2:   r5_moe_phase5_fitq_dn<T_FITQ_T2>(&sm_p); break;
    case T_FITQ_T2P5: r5_moe_phase5_fitq_dn<T_FITQ_T2P5>(&sm_p); break;
    case T_FITQ_T3:   r5_moe_phase5_fitq_dn<T_FITQ_T3>(&sm_p); break;
    case T_FITQ_T3P5: r5_moe_phase5_fitq_dn<T_FITQ_T3P5>(&sm_p); break;
    case T_FITQ_T4:   r5_moe_phase5_fitq_dn<T_FITQ_T4>(&sm_p); break;
    case T_FITQ_T5:   r5_moe_phase5_fitq_dn<T_FITQ_T5>(&sm_p); break;
    default: break;
  }
  cg::this_grid().sync();

  // Phase 6: moe_combine_ss4 + fused 2-limb hyp4s quant (0 extra g.sync!)
  r5_moe_phase6_combine(&sm_p);

  if (sm_p.run_next_hc) {
    if (threadIdx.x == 0) {
      sm_hc_a.hc = &sm_p.hc_next;
      sm_hc_a.compute_rv = 1;
    }
    __syncthreads();
    cg::this_grid().sync();
    // Phase 7: Optional Next Layer HcAttn (or HcOut)
    r5_phase_hc_down(&sm_hc_a);
    cg::this_grid().sync();
    r5_phase_hc_up(&sm_hc_a);
  } else if (sm_p.has_next_nw) {
    // Only need g_r5_rv populated for a subsequent standalone hc_q8s_r1_mega_kernel when run_next_hc == 0.
    cg::this_grid().sync();
    if (blockIdx.x == 0) {
      const int n_blks = sm_p.D.H >> 7;
      const int s = static_cast<int>(threadIdx.x) >> 5;
      const int lane = static_cast<int>(threadIdx.x) & 31;
      float sv = (lane < n_blks) ? g_r5_ss4_cta[sm_p.slot][s][lane] : 0.f;
#pragma unroll
      for (int o = 16; o > 0; o >>= 1) sv += __shfl_xor_sync(0xffffffffu, sv, o);
      if (lane == 0) g_r5_rv[sm_p.slot][s] = rsqrtf(sv / static_cast<float>(sm_p.D.H) + sm_p.D.eps);
    }
  }
#else
  (void)p;
#endif
}

inline bool is_fitq_type_r5(int t) {
  return t == T_FITQ_T2 || t == T_FITQ_T2P5 || t == T_FITQ_T3 ||
         t == T_FITQ_T3P5 || t == T_FITQ_T4 || t == T_FITQ_T5;
}

inline void ensure_moe_mega_smem_carveout(int dev = -1) {
  (void)dev;
  // Carveout is configured dynamically per-format in coop_grid_for() (50% for T2..T4, MaxShared for T5).
}

inline bool try_launch_moe_nexthc_r1_mega(int gu_type, int dn_type, const R5MoeMegaParams& p, cudaStream_t st,
                                          bool all_vram = true, int carveout_pct = 75) {
  if (!r5_moe_mega_on_for(all_vram) || (p.D.H != 2048 && p.D.H != 2560) || p.D.HC != 4 ||
      (p.D.n_used != 8 && p.D.n_used != 10) || p.D.n_expert <= 0 || p.D.n_expert > 512 || (p.D.n_expert % 4) != 0 ||
      p.D.ff <= 0 || (p.D.ff % 128) != 0 || p.D.ff > 640 || p.fs <= 0 || (p.fs % 32) != 0 ||
      !is_fitq_type_r5(gu_type) || !is_fitq_type_r5(dn_type))
    return false;
  const size_t smem_b = std::max(r5_moe_smem_bytes(gu_type, dn_type), sizeof(R5HcUpSmem));
  const int grid = coop_grid_for(ampere_r1_moe_nexthc_mega_kernel, 128, kR5MaxGrid, smem_b, -1, carveout_pct);
  if (grid <= 0) return false;
  R5MoeMegaParams arg = p;
  arg.gu_type = gu_type;
  arg.dn_type = dn_type;
  void* args[] = {&arg};
  const cudaError_t err = cudaLaunchCooperativeKernel(
      reinterpret_cast<const void*>(ampere_r1_moe_nexthc_mega_kernel),
      dim3(static_cast<unsigned>(grid)), dim3(128), args, smem_b, st);
  return err == cudaSuccess;
}

// =================================================================================================
// MEGA-KERNEL #4: Cooperative QSA Block R=1 (8-10 kernels -> 1 single launch, 6 CTAs/SM, 0 spills!)
//   Fuses: q+k+v+iq+ik (Q8_0 RW=2) -> qsa_prep -> [fast-skip ctx<2048 OR scores + 16-part select] ->
//          Flash-Decoding qsa_attn2_part (4-tok coalesced SMEM K/V) -> qsa_attn2_combine ->
//          w.o (KS=4, RW=2) + inject + optional hc_ffn hyp4s/rv/Q8_1!
//   Works in BOTH All-VRAM and S3 hybrid offload.
// =================================================================================================
static __device__ uint32_t g_r5_qsa_ck[kR5Slots][16 * 512];
static __device__ int32_t g_r5_qsa_cb[kR5Slots][16 * 512];

struct R5QsaParams {
  const exec::WindowHeader* hdr = nullptr;
  const exec::Row* rows = nullptr;
  const exec::RequestSlot* slots = nullptr;
  kern::Pools P{};
  Dims D{};
  int ql = 0;
  int slot = 0;
  int fast_fp32 = -1;
  int sel_stride = 0;
  int max_chunks = 0;
  int iq_type = T_Q8_0;
  int ik_type = T_Q8_0;
  // Inputs
  const float* mixed = nullptr;
  const uint8_t* w_q = nullptr;  int64_t rb_q = 0;
  const uint8_t* w_k = nullptr;  int64_t rb_k = 0;
  const uint8_t* w_v = nullptr;  int64_t rb_v = 0;
  const uint8_t* w_iq = nullptr; int64_t rb_iq = 0;
  const uint8_t* w_ik = nullptr; int64_t rb_ik = 0;
  const float* q_norm = nullptr;
  const float* k_norm = nullptr;
  const float* iq_norm = nullptr;
  const float* ik_norm = nullptr;
  const float* inv_freq = nullptr;
  const uint8_t* w_o = nullptr;  int64_t rb_o = 0;
  // Scratch & output buffers
  float* qg = nullptr;
  float* kb = nullptr;
  float* vb = nullptr;
  float* iqb = nullptr;
  float* rkb = nullptr;
  float* q_out = nullptr;
  float* iq_out = nullptr;
  float* scores = nullptr;
  int32_t* sel = nullptr;
  int32_t* n_sel = nullptr;
  float* part_o = nullptr;
  float* part_ml = nullptr;
  float* att = nullptr;
  const float* inj = nullptr;
  float* hyper = nullptr;
  // Optional fused pre-norm for next HcFfn
  const float* ffn_nw = nullptr;
  float* hyp4s = nullptr;
};

union alignas(16) R5QsaDynSmem {
  struct {
    float x[256];
    float sh[32];
  } prep;
  struct {
    uint32_t hist[4][256];
    uint32_t prefix;
    uint32_t need;
    uint32_t scan[4];
    uint32_t scan_eq[4];
    int32_t base_out;
    int32_t base_eq;
  } sel;
  struct {
    float kv[4][256];
    float sc[12][64];
    int64_t koff[64];
    float mx[12];
    float sm[12];
  } attn;
};
static_assert(sizeof(R5QsaDynSmem) <= 8192, "R5QsaDynSmem must stay <= 8192 B for 6 CTAs/SM @ 50% carveout");

__device__ __forceinline__ void r5_qsa_kv_load8_h(const __half* p, float (&f)[8]) {
  const uint4 v = *reinterpret_cast<const uint4*>(p);
  const __half2* h = reinterpret_cast<const __half2*>(&v);
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const float2 x = __half22float2(h[i]);
    f[2 * i] = x.x;
    f[2 * i + 1] = x.y;
  }
}

__device__ __forceinline__ void r5_qsa_kv_load8_f(const float* p, float (&f)[8]) {
  const float4 a = *reinterpret_cast<const float4*>(p);
  const float4 b = reinterpret_cast<const float4*>(p)[1];
  f[0] = a.x; f[1] = a.y; f[2] = a.z; f[3] = a.w;
  f[4] = b.x; f[5] = b.y; f[6] = b.z; f[7] = b.w;
}

__device__ __forceinline__ void r5_qsa_kvq8_load8(const int8_t* codes, const __half* scales, int64_t e, float (&f)[8]) {
  const uint2 c = *reinterpret_cast<const uint2*>(codes + e);
  const float s = __half2float(scales[e >> 6]);
#pragma unroll
  for (int k = 0; k < 4; ++k) {
    f[k] = static_cast<float>(static_cast<int8_t>(c.x >> (8 * k))) * s;
    f[4 + k] = static_cast<float>(static_cast<int8_t>(c.y >> (8 * k))) * s;
  }
}

__device__ __forceinline__ void r5_qsa_kvq8_store_row128(
    int8_t* codes, __half* scales, int64_t e0, float x0, float x1, int warp, int lane) {
  float a = fmaxf(fabsf(x0), fabsf(x1));
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) a = fmaxf(a, __shfl_xor_sync(0xffffffffu, a, o));
  const uint16_t sb = vx::kern::kvq8_scale_bits(a);
  const float s = __half2float(__ushort_as_half(sb));
  const int base = warp * 64 + lane;
  codes[e0 + base] = vx::kern::kvq8_code(x0, s);
  codes[e0 + base + 32] = vx::kern::kvq8_code(x1, s);
  if (lane == 0) scales[(e0 >> 6) + warp] = __ushort_as_half(sb);
}

__device__ __forceinline__ void r5_qsa_rmsnorm256(float* x, const float* w, float eps, float* sh, int tid) {
  const int warp = tid >> 5, lane = tid & 31;
  const float v0 = x[tid], v1 = x[tid + 128];
  float ss = v0 * v0 + v1 * v1;
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, o);
  if (lane == 0) sh[warp] = ss;
  __syncthreads();
  const float tot = (sh[0] + sh[1]) + (sh[2] + sh[3]);
  const float rr = 1.f / sqrtf(tot / 256.f + eps);
  x[tid] = v0 * rr * __ldg(w + tid);
  x[tid + 128] = v1 * rr * __ldg(w + tid + 128);
  __syncthreads();
}

__device__ __forceinline__ void r5_qsa_rmsnorm128(float* x, const float* w, float eps, float* sh, int tid) {
  const int warp = tid >> 5, lane = tid & 31;
  const float v0 = x[tid];
  float ss = v0 * v0;
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, o);
  if (lane == 0) sh[warp] = ss;
  __syncthreads();
  const float tot = (sh[0] + sh[1]) + (sh[2] + sh[3]);
  const float rr = 1.f / sqrtf(tot / 128.f + eps);
  x[tid] = v0 * rr * __ldg(w + tid);
  __syncthreads();
}

__device__ __forceinline__ void r5_qsa_rope128(float* x, int rot, int pos, const float* inv_freq, int fast_fp32, int tid) {
  const int half = rot >> 1;
  float x1 = 0.f, x2 = 0.f, c = 0.f, s = 0.f;
  if (tid < half) {
#if VX_ARCH_SLOW_FP64
    if (vx::kern::use_fast_fp32_math(fast_fp32)) {
      const float af = __fmul_rn(static_cast<float>(pos), __ldg(inv_freq + tid));
      sincosf(af, &s, &c);
    } else
#endif
    {
      (void)fast_fp32;
      const double a = static_cast<double>(pos) * static_cast<double>(__ldg(inv_freq + tid));
      double sd, cd;
      sincos(a, &sd, &cd);
      c = static_cast<float>(cd);
      s = static_cast<float>(sd);
    }
    x1 = x[tid];
    x2 = x[tid + half];
  }
  __syncthreads();
  if (tid < half) {
    x[tid] = __fsub_rn(__fmul_rn(x1, c), __fmul_rn(x2, s));
    x[tid + half] = __fadd_rn(__fmul_rn(x2, c), __fmul_rn(x1, s));
  }
  __syncthreads();
}

__device__ __noinline__ void r5_qsa_phase0_proj(const R5QsaParams* __restrict__ p) {
  const int H = p->D.H;
  const int n_q = 2 * p->D.q_heads * p->D.hd;
  const int n_kv = p->D.kv_heads * p->D.hd;
  const int n_iq = p->D.ix_heads * p->D.ix_dim;
  const int n_ik = p->D.ix_dim;
  const int w_q = n_q >> 1;
  const int w_k = n_kv >> 1;
  const int w_v = n_kv >> 1;
  const int w_iq = n_iq >> 1;
  const int w_ik = n_ik >> 1;
  const int total_w = w_q + w_k + w_v + w_iq + w_ik;

  const int tid = static_cast<int>(threadIdx.x);
  const int g_wid = static_cast<int>(blockIdx.x) * 4 + (tid >> 5);
  const int nwarps = static_cast<int>(gridDim.x) * 4;
  const int lane = tid & 31;
  const float* mixed = p->mixed;

  for (int wi = g_wid; wi < total_w; wi += nwarps) {
    const uint8_t* w = nullptr;
    int64_t rb = 0;
    int dtype = T_Q8_0;
    int row0 = 0;
    float* dst = nullptr;
    if (wi < w_q) {
      w = p->w_q; rb = p->rb_q; row0 = wi * 2; dst = p->qg;
    } else if (wi < w_q + w_k) {
      w = p->w_k; rb = p->rb_k; row0 = (wi - w_q) * 2; dst = p->kb;
    } else if (wi < w_q + w_k + w_v) {
      w = p->w_v; rb = p->rb_v; row0 = (wi - w_q - w_k) * 2; dst = p->vb;
    } else if (wi < w_q + w_k + w_v + w_iq) {
      w = p->w_iq; rb = p->rb_iq; dtype = p->iq_type; row0 = (wi - w_q - w_k - w_v) * 2; dst = p->iqb;
    } else {
      w = p->w_ik; rb = p->rb_ik; dtype = p->ik_type; row0 = (wi - w_q - w_k - w_v - w_iq) * 2; dst = p->rkb;
    }
    const uint8_t* r0 = w + static_cast<int64_t>(row0) * rb;
    float v0 = 0.f, v1 = 0.f;
    if (dtype == T_Q8_0) {
      r5_q8_0_row2_fp32_warp<1>(r0, r0 + rb, mixed, H, lane, 0, v0, v1);
    } else if (dtype == T_BF16) {
      r5_bf16_row2_warp(r0, r0 + rb, mixed, H, lane, v0, v1);
    } else {
      v0 = r5_f32_row_warp(r0, mixed, H, lane);
      v1 = r5_f32_row_warp(r0 + rb, mixed, H, lane);
    }
    if (lane == 0) { dst[row0] = v0; dst[row0 + 1] = v1; }
  }
}

template <vx::KvMode KM>
__device__ __noinline__ void r5_qsa_phase1_prep(const R5QsaParams* __restrict__ p) {
  extern __shared__ uint32_t sm_dyn[];
  auto* sm = reinterpret_cast<R5QsaDynSmem*>(sm_dyn);
  const int bid = static_cast<int>(blockIdx.x);
  const int nblk = static_cast<int>(gridDim.x);
  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const Dims d = p->D;
  const int total_b = d.q_heads + d.kv_heads + d.ix_heads + 1;
  const exec::Row row = p->rows[0];
  const exec::RequestSlot rs = p->slots[row.req];
  const int pos = row.pos;
  const int rdelta = (p->P.slot_rope_delta != nullptr) ? p->P.slot_rope_delta[row.req] : 0;

  for (int b = bid; b < total_b; b += nblk) {
    if (b < d.q_heads) {
      sm->prep.x[tid] = p->qg[b * 512 + tid];
      sm->prep.x[tid + 128] = p->qg[b * 512 + tid + 128];
      __syncthreads();
      r5_qsa_rmsnorm256(sm->prep.x, p->q_norm, d.eps, sm->prep.sh, tid);
      r5_qsa_rope128(sm->prep.x, d.rot, pos + rdelta, p->inv_freq, p->fast_fp32, tid);
      if constexpr (vx::kern::KvTypes<KM>::k_is_q4) {
        vx::kern::kvq4_hadamard256_inplace128(sm->prep.x, tid);
      }
      p->q_out[b * 256 + tid] = sm->prep.x[tid];
      p->q_out[b * 256 + tid + 128] = sm->prep.x[tid + 128];
    } else if (b < d.q_heads + d.kv_heads) {
      const int j = b - d.q_heads;
      sm->prep.x[tid] = p->kb[j * 256 + tid];
      sm->prep.x[tid + 128] = p->kb[j * 256 + tid + 128];
      __syncthreads();
      r5_qsa_rmsnorm256(sm->prep.x, p->k_norm, d.eps, sm->prep.sh, tid);
      r5_qsa_rope128(sm->prep.x, d.rot, pos + rdelta, p->inv_freq, p->fast_fp32, tid);
      const int page_id = vx::kern::page_of(p->P.block_table[rs.kv_table + p->ql * d.max_pages + pos / d.page]);
      bool is_ram = false;
      const int64_t k = vx::kern::kv_index_tier(d, p->P, p->ql, page_id, pos % d.page, j, is_ram);
      const int g64 = warp * 64 + lane;
      if constexpr (vx::kern::KvTypes<KM>::k_is_int8) {
        r5_qsa_kvq8_store_row128(p->P.k_tier_as<int8_t>(is_ram), p->P.k_scale_tier(is_ram), k, sm->prep.x[g64], sm->prep.x[g64 + 32], warp, lane);
      } else if constexpr (vx::kern::KvTypes<KM>::k_is_q4) {
        vx::kern::kvq4_hadamard256_inplace128(sm->prep.x, tid);
        const float kr0 = sm->prep.x[g64];
        const float kr1 = sm->prep.x[g64 + 32];
        float kh0 = 0.0f, kh1 = 0.0f;
        vx::kern::kvq4_store_row_nohad128(p->P.k_tier_as<uint8_t>(is_ram), p->P.k_scale_u8_tier(is_ram), k, kr0, kr1, warp, lane, &kh0, &kh1);
        if (uint32_t* qjl_p = p->P.k_qjl_tier(is_ram)) vx::kern::kvq4_store_qjl_128(qjl_p, k >> 8, kr0, kh0, kr1, kh1, sm->prep.x, tid);
      } else {
        using KT = typename vx::kern::KvTypes<KM>::k_t;
        vx::kern::kv_put(p->P.k_tier_as<KT>(is_ram)[k + tid], sm->prep.x[tid]);
        vx::kern::kv_put(p->P.k_tier_as<KT>(is_ram)[k + tid + 128], sm->prep.x[tid + 128]);
      }
      if constexpr (vx::kern::KvTypes<KM>::v_is_int8) {
        const float v0 = p->vb[j * 256 + g64];
        const float v1 = p->vb[j * 256 + g64 + 32];
        r5_qsa_kvq8_store_row128(p->P.v_tier_as<int8_t>(is_ram), p->P.v_scale_tier(is_ram), k, v0, v1, warp, lane);
      } else if constexpr (vx::kern::KvTypes<KM>::v_is_q4) {
        const float v0 = p->vb[j * 256 + g64];
        const float v1 = p->vb[j * 256 + g64 + 32];
        vx::kern::kvq4_store_row_nohad128(p->P.v_tier_as<uint8_t>(is_ram), p->P.v_scale_u8_tier(is_ram), k, v0, v1, warp, lane);
      } else {
        using VT = typename vx::kern::KvTypes<KM>::v_t;
        vx::kern::kv_put(p->P.v_tier_as<VT>(is_ram)[k + tid], p->vb[j * 256 + tid]);
        vx::kern::kv_put(p->P.v_tier_as<VT>(is_ram)[k + tid + 128], p->vb[j * 256 + tid + 128]);
      }
    } else if (b < d.q_heads + d.kv_heads + d.ix_heads) {
      const int h = b - d.q_heads - d.kv_heads;
      sm->prep.x[tid] = p->iqb[h * 128 + tid];
      __syncthreads();
      r5_qsa_rmsnorm128(sm->prep.x, p->iq_norm, d.eps, sm->prep.sh, tid);
      r5_qsa_rope128(sm->prep.x, d.rot, pos + rdelta, p->inv_freq, p->fast_fp32, tid);
      p->iq_out[h * 128 + tid] = sm->prep.x[tid];
    } else {
      float* ring = p->P.raw_keys + (static_cast<int64_t>(rs.state) * p->P.n_qsa + p->ql) * 4 * 128;
      ring[(pos & 3) * 128 + tid] = p->rkb[tid];
      if ((pos & 3) == 3) {
        __threadfence_block();
        __syncthreads();
        const float s = (ring[0 * 128 + tid] + ring[1 * 128 + tid]) + (ring[2 * 128 + tid] + ring[3 * 128 + tid]);
        sm->prep.x[tid] = s * 0.25f;
        __syncthreads();
        r5_qsa_rmsnorm128(sm->prep.x, p->ik_norm, d.eps, sm->prep.sh, tid);
        const int start = pos - 3;
        r5_qsa_rope128(sm->prep.x, d.rot, start + rdelta, p->inv_freq, p->fast_fp32, tid);
        const int blk = pos >> 2;
        const int page_id = vx::kern::page_of(p->P.block_table[rs.kv_table + p->ql * d.max_pages + start / d.page]);
        const int per_page = d.page >> 2;
        p->P.pooled[((static_cast<int64_t>(p->ql) * p->P.n_pages_total + page_id) * per_page + (blk % per_page)) * 128 + tid] =
            sm->prep.x[tid];
      }
    }
    __syncthreads();
  }
}

__device__ __noinline__ void r5_qsa_phase2a_scores(const R5QsaParams* __restrict__ p) {
  const exec::Row row = p->rows[0];
  const int n_blocks = (row.pos + 1) >> 2;
  const exec::RequestSlot rs = p->slots[row.req];
  const Dims d = p->D;
  const int per_page = d.page >> 2;
  const int tid = static_cast<int>(threadIdx.x);
  const int g_wid = static_cast<int>(blockIdx.x) * 4 + (tid >> 5);
  const int nwarps = static_cast<int>(gridDim.x) * 4;
  const int lane = tid & 31;
  const float inv_sq = 1.f / sqrtf(static_cast<float>(d.ix_dim));

  for (int b = g_wid; b < n_blocks; b += nwarps) {
    const int page_id = vx::kern::page_of(p->P.block_table[rs.kv_table + p->ql * d.max_pages + (b << 2) / d.page]);
    const float4 k4 = *reinterpret_cast<const float4*>(
        p->P.pooled + ((static_cast<int64_t>(p->ql) * p->P.n_pages_total + page_id) * per_page + (b % per_page)) * 128 + 4 * lane);
    float s = 0.f;
    for (int h = 0; h < d.ix_heads; ++h) {
      const float4 q4 = *reinterpret_cast<const float4*>(p->iq_out + h * 128 + 4 * lane);
      float t = fmaf(q4.w, k4.w, fmaf(q4.z, k4.z, fmaf(q4.y, k4.y, q4.x * k4.x)));
      t = vx::kern::group_sum<32>(t);
      s += fmaxf(0.f, t);
    }
    if (lane == 0) p->scores[b] = s * inv_sq;
  }
}

// 128-thread exact radix select over keys[0..len-1] returning exact top-K in ascending original index order.
__device__ __forceinline__ void r5_radix_topk_128(
    const uint32_t* key_in, const int32_t* blk_in, int b_start, int len, int K,
    uint32_t* out_key, int32_t* out_blk, int32_t* out_tok_sel) {
  extern __shared__ uint32_t sm_dyn[];
  auto* sm = reinterpret_cast<R5QsaDynSmem*>(sm_dyn);
  const int tid = static_cast<int>(threadIdx.x);
  const int lane = tid & 31;
  const int w = tid >> 5;
  if (tid == 0) { sm->sel.prefix = 0u; sm->sel.need = static_cast<uint32_t>(K); }
  __syncthreads();

  for (int pass = 0; pass < 4; ++pass) {
    const int shift = 24 - 8 * pass;
    const uint32_t mask_hi = pass == 0 ? 0u : (0xffffffffu << (shift + 8));
    for (int i = lane; i < 256; i += 32) sm->sel.hist[w][i] = 0u;
    __syncthreads();
    const uint32_t pf = sm->sel.prefix;
    for (int i = tid; i < len; i += 128) {
      if (blk_in && blk_in[i] < 0) continue;
      const uint32_t k = key_in[i];
      if ((k & mask_hi) == pf) atomicAdd(&sm->sel.hist[w][(k >> shift) & 0xffu], 1u);
    }
    __syncthreads();
    for (int bin = tid; bin < 256; bin += 128) {
      sm->sel.hist[0][bin] = (sm->sel.hist[0][bin] + sm->sel.hist[1][bin]) +
                             (sm->sel.hist[2][bin] + sm->sel.hist[3][bin]);
    }
    __syncthreads();
    if (w == 0) {
      const uint32_t nd = sm->sel.need;
      uint32_t v[8], tot = 0u;
#pragma unroll
      for (int i = 0; i < 8; ++i) { v[i] = sm->sel.hist[0][8 * lane + i]; tot += v[i]; }
      uint32_t suf = tot;
#pragma unroll
      for (int o = 1; o < 32; o <<= 1) {
        const uint32_t y = __shfl_down_sync(0xffffffffu, suf, o);
        if (lane + o < 32) suf += y;
      }
      uint32_t run = suf - tot;
      int hit = -1;
      uint32_t hit_acc = 0u;
#pragma unroll
      for (int i = 7; i >= 0; --i) {
        if (hit < 0) {
          if (run + v[i] >= nd) { hit = 8 * lane + i; hit_acc = run; }
          else run += v[i];
        }
      }
      const unsigned m = __ballot_sync(0xffffffffu, hit >= 0);
      if (m != 0u) {
        const int src = 31 - __clz(static_cast<int>(m));
        const int dg = __shfl_sync(0xffffffffu, hit, src);
        const uint32_t a = __shfl_sync(0xffffffffu, hit_acc, src);
        if (lane == 0) { sm->sel.prefix |= static_cast<uint32_t>(dg) << shift; sm->sel.need = nd - a; }
      }
    }
    __syncthreads();
  }

  const uint32_t thr = sm->sel.prefix;
  const uint32_t take_eq = sm->sel.need;
  if (tid == 0) { sm->sel.base_out = 0; sm->sel.base_eq = 0; }
  __syncthreads();

  for (int c0 = 0; c0 < len; c0 += 128) {
    const int i = c0 + tid;
    const bool valid = (i < len) && (!blk_in || blk_in[i] >= 0);
    const uint32_t k = valid ? key_in[i] : 0u;
    const bool gt = valid && (k > thr);
    const bool eq = valid && (k == thr);
    const uint32_t eq_ball = __ballot_sync(0xffffffffu, eq);
    if (lane == 0) sm->sel.scan_eq[w] = __popc(eq_ball);
    __syncthreads();
    int eq_before = sm->sel.base_eq;
    for (int k2 = 0; k2 < w; ++k2) eq_before += static_cast<int>(sm->sel.scan_eq[k2]);
    eq_before += __popc(eq_ball & ((1u << lane) - 1u));
    const bool take = gt || (eq && static_cast<uint32_t>(eq_before) < take_eq);
    const uint32_t ball = __ballot_sync(0xffffffffu, take);
    if (lane == 0) sm->sel.scan[w] = __popc(ball);
    __syncthreads();
    int before = sm->sel.base_out;
    for (int k2 = 0; k2 < w; ++k2) before += static_cast<int>(sm->sel.scan[k2]);
    before += __popc(ball & ((1u << lane) - 1u));
    if (take) {
      const int blk_id = blk_in ? blk_in[i] : (b_start + i);
      if (out_tok_sel) {
#pragma unroll
        for (int t = 0; t < 4; ++t) out_tok_sel[before * 4 + t] = blk_id * 4 + t;
      } else {
        out_key[before] = k;
        out_blk[before] = blk_id;
      }
    }
    __syncthreads();
    if (tid == 0) {
      sm->sel.base_out += static_cast<int>((sm->sel.scan[0] + sm->sel.scan[1]) + (sm->sel.scan[2] + sm->sel.scan[3]));
      sm->sel.base_eq += static_cast<int>((sm->sel.scan_eq[0] + sm->sel.scan_eq[1]) + (sm->sel.scan_eq[2] + sm->sel.scan_eq[3]));
    }
    __syncthreads();
  }
}

__device__ __noinline__ void r5_qsa_phase2b_select_part(const R5QsaParams* __restrict__ p) {
  const int bid = static_cast<int>(blockIdx.x);
  if (bid >= 16) return;
  const int pos = p->rows[0].pos;
  const int n_blocks = (pos + 1) >> 2;
  const int K = p->D.ix_top_blocks;
  const int chunk = (n_blocks + 15) >> 4;
  const int b_start = bid * chunk;
  const int b_end = min(n_blocks, b_start + chunk);
  const int len = max(0, b_end - b_start);
  const uint32_t* key = reinterpret_cast<const uint32_t*>(p->scores);
  uint32_t* o_key = g_r5_qsa_ck[p->slot] + bid * K;
  int32_t* o_blk = g_r5_qsa_cb[p->slot] + bid * K;
  if (len <= K) {
    for (int i = static_cast<int>(threadIdx.x); i < K; i += 128) {
      if (i < len) { o_key[i] = key[b_start + i]; o_blk[i] = b_start + i; }
      else { o_key[i] = 0u; o_blk[i] = -1; }
    }
    return;
  }
  r5_radix_topk_128(key + b_start, nullptr, b_start, len, K, o_key, o_blk, nullptr);
}

__device__ __noinline__ void r5_qsa_phase2c_select_final(const R5QsaParams* __restrict__ p, int use_parts) {
  if (blockIdx.x != 0) return;
  const int pos = p->rows[0].pos;
  const int n_vis = pos + 1;
  const int n_blocks = n_vis >> 2;
  const int K = p->D.ix_top_blocks;
  if (use_parts) {
    r5_radix_topk_128(g_r5_qsa_ck[p->slot], g_r5_qsa_cb[p->slot], 0, 16 * K, K, nullptr, nullptr, p->sel);
  } else {
    const uint32_t* key = reinterpret_cast<const uint32_t*>(p->scores);
    r5_radix_topk_128(key, nullptr, 0, n_blocks, K, nullptr, nullptr, p->sel);
  }
  const int tid = static_cast<int>(threadIdx.x);
  for (int t = n_blocks * 4 + tid; t < n_vis; t += 128) {
    p->sel[K * 4 + (t - n_blocks * 4)] = t;
  }
  if (tid == 0) p->n_sel[0] = K * 4 + (n_vis - n_blocks * 4);
}

// Phase 3: Flash-Decoding QSA Attn Part (128T, 4-token coalesced SMEM K/V staging, <= 48 regs, 0 spills, works for ALL QG<=12!).
template <vx::KvMode KM>
__device__ __noinline__ void r5_qsa_phase3_attn_part(const R5QsaParams* __restrict__ p, int direct_mode) {
  extern __shared__ uint32_t sm_dyn[];
  auto* sm = reinterpret_cast<R5QsaDynSmem*>(sm_dyn);
  const Dims d = p->D;
  const exec::Row row = p->rows[0];
  const exec::RequestSlot rs = p->slots[row.req];
  const int n = direct_mode ? (row.pos + 1) : p->n_sel[0];
  const int nc = (n + 63) >> 6;
  const int total_work = nc * d.kv_heads;
  const int qg_n = d.q_heads / d.kv_heads;
  const int bid = static_cast<int>(blockIdx.x);
  const int nblk = static_cast<int>(gridDim.x);
  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const float scale = 1.f / sqrtf(256.f);

  for (int work = bid; work < total_work; work += nblk) {
    const int j = work / nc;
    const int chunk = work - j * nc;
    const int t0 = chunk * 64;
    const int nt = min(64, n - t0);
    if (tid < nt) {
      const int ti = direct_mode ? (t0 + tid) : p->sel[t0 + tid];
      const int page_id = vx::kern::page_of(p->P.block_table[rs.kv_table + p->ql * d.max_pages + ti / d.page]);
      bool is_ram = false;
      const int64_t off = vx::kern::kv_index_tier(d, p->P, p->ql, page_id, ti % d.page, j, is_ram);
      sm->attn.koff[tid] = vx::kern::kv_encode_off(off, is_ram);
    }

    // Each warp owns heads {warp, warp+4, warp+8} (< qg_n): scoped Q*K block frees qv regs before P*V -> 0 spills!
    {
      float qv[3][8];
      float qjl[vx::kern::KvTypes<KM>::k_is_q4 ? 3 : 1][vx::kern::KvTypes<KM>::k_is_q4 ? 8 : 1];
      (void)qjl;
#pragma unroll
      for (int hi = 0; hi < 3; ++hi) {
        const int h = warp + 4 * hi;
        if (h < qg_n) {
          const float4* qp = reinterpret_cast<const float4*>(p->q_out + (j * qg_n + h) * 256 + 8 * lane);
          const float4 a = qp[0], b = qp[1];
          qv[hi][0] = a.x; qv[hi][1] = a.y; qv[hi][2] = a.z; qv[hi][3] = a.w;
          qv[hi][4] = b.x; qv[hi][5] = b.y; qv[hi][6] = b.z; qv[hi][7] = b.w;
          if constexpr (vx::kern::KvTypes<KM>::k_is_q4) {
            if (p->P.k_qjl) vx::kern::kvq4_prep_q_qjl_warp8(qv[hi], qjl[hi], lane);
          }
        }
      }
      __syncthreads();

      const bool has_ram = (p->P.n_ram_pages > 0);
      // Q*K: 4 warps cooperatively stage 4 K tokens (100% coalesced uint4 loads, 1 single HBM read for all QG heads!)
      for (int tb = 0; tb < nt; tb += 4) {
        if (tb + warp < nt) {
          bool is_ram = false;
          const int64_t raw_ko = sm->attn.koff[tb + warp];
          const int64_t ko = has_ram ? vx::kern::kv_decode_off(p->P, raw_ko, is_ram) : raw_ko;
          float kf[8];
          if constexpr (vx::kern::KvTypes<KM>::k_is_int8) {
            const int8_t* kp = has_ram ? p->P.k_tier_as<const int8_t>(is_ram) : p->P.k_as<const int8_t>();
            const __half* ks = has_ram ? p->P.k_scale_tier(is_ram) : p->P.k_scale;
            r5_qsa_kvq8_load8(kp, ks, ko + 8 * lane, kf);
          } else if constexpr (vx::kern::KvTypes<KM>::k_is_q4) {
            const uint8_t* kp = has_ram ? p->P.k_tier_as<const uint8_t>(is_ram) : p->P.k_as<const uint8_t>();
            const uint8_t* ks = has_ram ? p->P.k_scale_u8_tier(is_ram) : p->P.k_scale_u8();
            vx::kern::kvq4_load8(kp, ks, ko + 8 * lane, kf);
          } else {
            using KT = typename vx::kern::KvTypes<KM>::k_t;
            if constexpr (sizeof(KT) == 2) {
              const __half* kp = has_ram ? p->P.k_tier_as<const __half>(is_ram) : p->P.k_as<const __half>();
              r5_qsa_kv_load8_h(kp + ko + 8 * lane, kf);
            } else {
              const float* kp = has_ram ? p->P.k_tier_as<const float>(is_ram) : p->P.k_as<const float>();
              r5_qsa_kv_load8_f(kp + ko + 8 * lane, kf);
            }
          }
#pragma unroll
          for (int k = 0; k < 8; ++k) sm->attn.kv[warp][8 * lane + k] = kf[k];
        }
        __syncthreads();
        const int lim = min(4, nt - tb);
        for (int u = 0; u < lim; ++u) {
          float kf[8];
#pragma unroll
          for (int k = 0; k < 8; ++k) kf[k] = sm->attn.kv[u][8 * lane + k];
          bool u_ram = false;
          const int64_t raw_uo = sm->attn.koff[tb + u];
          const int64_t u_off = has_ram ? vx::kern::kv_decode_off(p->P, raw_uo, u_ram) : raw_uo;
#pragma unroll
          for (int hi = 0; hi < 3; ++hi) {
            const int h = warp + 4 * hi;
            if (h < qg_n) {
              float s = qv[hi][0] * kf[0];
#pragma unroll
              for (int k = 1; k < 8; ++k) s = fmaf(qv[hi][k], kf[k], s);
              if constexpr (vx::kern::KvTypes<KM>::k_is_q4) {
                if (const uint32_t* qjl_p = (has_ram ? p->P.k_qjl_tier(u_ram) : p->P.k_qjl))
                  s += vx::kern::kvq4_dot_qjl_warp8(qjl_p, u_off >> 8, qjl[hi], lane);
              }
              s = vx::kern::group_sum<32>(s);
              if (lane == 0) sm->attn.sc[h][tb + u] = s * scale;
            }
          }
        }
        __syncthreads();
      }
    }

    // Per-head softmax over nt <= 64 tokens
    for (int h = warp; h < qg_n; h += 4) {
      float m = -INFINITY;
      for (int t = lane; t < nt; t += 32) m = fmaxf(m, sm->attn.sc[h][t]);
#pragma unroll
      for (int o = 16; o > 0; o >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, o));
      float s = 0.f;
      for (int t = lane; t < nt; t += 32) {
        const float e = expf(sm->attn.sc[h][t] - m);
        sm->attn.sc[h][t] = e;
        s += e;
      }
      s = vx::kern::group_sum<32>(s);
      if (lane == 0) { sm->attn.mx[h] = m; sm->attn.sm[h] = s; }
    }
    __syncthreads();

    // P*V: 4 warps cooperatively stage 4 V tokens (coalesced uint4 loads!), 2 passes of 6 heads (12 regs -> 0 spills!)
    const int64_t pb = static_cast<int64_t>(j) * p->max_chunks + chunk;
    if (tid < qg_n) {
      p->part_ml[(pb * qg_n + tid) * 2] = sm->attn.mx[tid];
      p->part_ml[(pb * qg_n + tid) * 2 + 1] = sm->attn.sm[tid];
    }
    const bool has_ram_v = (p->P.n_ram_pages > 0);
    for (int h_off = 0; h_off < qg_n; h_off += 4) {
      float o0[4] = {0.f, 0.f, 0.f, 0.f};
      float o1[4] = {0.f, 0.f, 0.f, 0.f};
      for (int tb = 0; tb < nt; tb += 4) {
        if (tb + warp < nt) {
          bool is_ram = false;
          const int64_t raw_vo = sm->attn.koff[tb + warp];
          const int64_t vo = has_ram_v ? vx::kern::kv_decode_off(p->P, raw_vo, is_ram) : raw_vo;
          float vf[8];
          if constexpr (vx::kern::KvTypes<KM>::v_is_int8) {
            const int8_t* vp = has_ram_v ? p->P.v_tier_as<const int8_t>(is_ram) : p->P.v_as<const int8_t>();
            const __half* vs = has_ram_v ? p->P.v_scale_tier(is_ram) : p->P.v_scale;
            r5_qsa_kvq8_load8(vp, vs, vo + 8 * lane, vf);
          } else if constexpr (vx::kern::KvTypes<KM>::v_is_q4) {
            const uint8_t* vp = has_ram_v ? p->P.v_tier_as<const uint8_t>(is_ram) : p->P.v_as<const uint8_t>();
            const uint8_t* vs = has_ram_v ? p->P.v_scale_u8_tier(is_ram) : p->P.v_scale_u8();
            vx::kern::kvq4_load8(vp, vs, vo + 8 * lane, vf);
          } else {
            using VT = typename vx::kern::KvTypes<KM>::v_t;
            if constexpr (sizeof(VT) == 2) {
              const __half* vp = has_ram_v ? p->P.v_tier_as<const __half>(is_ram) : p->P.v_as<const __half>();
              r5_qsa_kv_load8_h(vp + vo + 8 * lane, vf);
            } else {
              const float* vp = has_ram_v ? p->P.v_tier_as<const float>(is_ram) : p->P.v_as<const float>();
              r5_qsa_kv_load8_f(vp + vo + 8 * lane, vf);
            }
          }
#pragma unroll
          for (int k = 0; k < 8; ++k) sm->attn.kv[warp][8 * lane + k] = vf[k];
        }
        __syncthreads();
        const int lim = min(4, nt - tb);
        for (int u = 0; u < lim; ++u) {
          const float v0 = sm->attn.kv[u][tid];
          const float v1 = sm->attn.kv[u][tid + 128];
#pragma unroll
          for (int dh = 0; dh < 4; ++dh) {
            const int h = h_off + dh;
            if (h < qg_n) {
              const float pv = sm->attn.sc[h][tb + u];
              o0[dh] = fmaf(pv, v0, o0[dh]);
              o1[dh] = fmaf(pv, v1, o1[dh]);
            }
          }
        }
        __syncthreads();
      }
#pragma unroll
      for (int dh = 0; dh < 4; ++dh) {
        const int h = h_off + dh;
        if (h < qg_n) {
          p->part_o[(pb * qg_n + h) * 256 + tid] = o0[dh];
          p->part_o[(pb * qg_n + h) * 256 + tid + 128] = o1[dh];
        }
      }
    }
    __syncthreads();
  }
}

__device__ __noinline__ void r5_qsa_phase4_combine(const R5QsaParams* __restrict__ p, int direct_mode) {
  const Dims d = p->D;
  const int n = direct_mode ? (p->rows[0].pos + 1) : p->n_sel[0];
  const int nc = (n + 63) >> 6;
  const int qg_n = d.q_heads / d.kv_heads;
  const int bid = static_cast<int>(blockIdx.x);
  const int nblk = static_cast<int>(gridDim.x);
  const int tid = static_cast<int>(threadIdx.x);

  for (int h = bid; h < d.q_heads; h += nblk) {
    const int j = h / qg_n;
    const int hh = h - j * qg_n;
    const int64_t pb = static_cast<int64_t>(j) * p->max_chunks;
    float M = -INFINITY;
    for (int c = 0; c < nc; ++c) M = fmaxf(M, p->part_ml[((pb + c) * qg_n + hh) * 2]);
    float L = 0.f, O0 = 0.f, O1 = 0.f;
    for (int c = 0; c < nc; ++c) {
      const float f = expf(p->part_ml[((pb + c) * qg_n + hh) * 2] - M);
      L = fmaf(f, p->part_ml[((pb + c) * qg_n + hh) * 2 + 1], L);
      O0 = fmaf(f, p->part_o[((pb + c) * qg_n + hh) * 256 + tid], O0);
      O1 = fmaf(f, p->part_o[((pb + c) * qg_n + hh) * 256 + tid + 128], O1);
    }
    const float inv_l = 1.f / L;
    const float g0 = p->qg[h * 512 + 256 + tid];
    const float g1 = p->qg[h * 512 + 256 + tid + 128];
    p->att[h * 256 + tid] = (O0 * inv_l) * vx::kern::sigmoid_f(g0);
    p->att[h * 256 + tid + 128] = (O1 * inv_l) * vx::kern::sigmoid_f(g1);
  }
}

[[maybe_unused]] static __global__ void __launch_bounds__(128, 6) ampere_r1_qsa_mega_kernel(R5QsaParams p) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  if (p.hdr && p.hdr->n_rows <= 0) return;
  __shared__ R5QsaParams sm_p;
  if (threadIdx.x == 0) sm_p = p;
  __syncthreads();

  // Phase 0: q + k + v + iq + ik
  r5_qsa_phase0_proj(&sm_p);
  cg::this_grid().sync();

  // Phase 1: qsa_prep (norm + rope + KV store + indexer pooled key)
  switch (sm_p.P.kv_mode) {
    case vx::KvMode::F16:    r5_qsa_phase1_prep<vx::KvMode::F16>(&sm_p); break;
    case vx::KvMode::K32V16: r5_qsa_phase1_prep<vx::KvMode::K32V16>(&sm_p); break;
    case vx::KvMode::F32:    r5_qsa_phase1_prep<vx::KvMode::F32>(&sm_p); break;
    case vx::KvMode::Int8:   r5_qsa_phase1_prep<vx::KvMode::Int8>(&sm_p); break;
    case vx::KvMode::Q4:     r5_qsa_phase1_prep<vx::KvMode::Q4>(&sm_p); break;
    case vx::KvMode::K16V8:  r5_qsa_phase1_prep<vx::KvMode::K16V8>(&sm_p); break;
    case vx::KvMode::K8V4:   r5_qsa_phase1_prep<vx::KvMode::K8V4>(&sm_p); break;
  }
  cg::this_grid().sync();

  // Phase 2: Fast-skip scores & sel[] when n_blocks <= ix_top_blocks (ctx < 2048); else scores + radix select!
  const int n_vis = sm_p.rows[0].pos + 1;
  const int n_blocks = n_vis >> 2;
  const int direct_mode = (n_blocks <= sm_p.D.ix_top_blocks) ? 1 : 0;
  if (direct_mode) {
    if (blockIdx.x == 0 && threadIdx.x == 0) sm_p.n_sel[0] = n_vis;
  } else {
    r5_qsa_phase2a_scores(&sm_p);
    cg::this_grid().sync();
    const int use_parts = (n_blocks >= 4096 && gridDim.x >= 16) ? 1 : 0;
    if (use_parts) {
      r5_qsa_phase2b_select_part(&sm_p);
      cg::this_grid().sync();
    }
    r5_qsa_phase2c_select_final(&sm_p, use_parts);
    cg::this_grid().sync();
  }

  // Phase 3: Flash-Decoding attention part
  switch (sm_p.P.kv_mode) {
    case vx::KvMode::F16:    r5_qsa_phase3_attn_part<vx::KvMode::F16>(&sm_p, direct_mode); break;
    case vx::KvMode::K32V16: r5_qsa_phase3_attn_part<vx::KvMode::K32V16>(&sm_p, direct_mode); break;
    case vx::KvMode::F32:    r5_qsa_phase3_attn_part<vx::KvMode::F32>(&sm_p, direct_mode); break;
    case vx::KvMode::Int8:   r5_qsa_phase3_attn_part<vx::KvMode::Int8>(&sm_p, direct_mode); break;
    case vx::KvMode::Q4:     r5_qsa_phase3_attn_part<vx::KvMode::Q4>(&sm_p, direct_mode); break;
    case vx::KvMode::K16V8:  r5_qsa_phase3_attn_part<vx::KvMode::K16V8>(&sm_p, direct_mode); break;
    case vx::KvMode::K8V4:   r5_qsa_phase3_attn_part<vx::KvMode::K8V4>(&sm_p, direct_mode); break;
  }
  cg::this_grid().sync();

  // Phase 4: Flash-Decoding attention combine + output gate
  r5_qsa_phase4_combine(&sm_p, direct_mode);
  cg::this_grid().sync();

  // Phase 5: w.o (KS=4, RW=2) + inject + optional hc_ffn hyp4s/rv/Q8_1
  r5_gdn_phase3_out_inject(
      sm_p.D.H, sm_p.D.q_heads * 256, sm_p.slot,
      sm_p.w_o, sm_p.rb_o, sm_p.att, sm_p.inj, sm_p.hyper, sm_p.ffn_nw, sm_p.hyp4s);

  if (sm_p.ffn_nw) {
    cg::this_grid().sync();
    if (blockIdx.x == 0) {
      const int s = static_cast<int>(threadIdx.x) >> 5;
      const int lane = static_cast<int>(threadIdx.x) & 31;
      const int nb_use = min(static_cast<int>(gridDim.x), kR5MaxGrid);
      float sv = 0.f;
      for (int i = lane; i < nb_use; i += 32) sv += g_r5_ss4_cta[sm_p.slot][s][i];
#pragma unroll
      for (int o = 16; o > 0; o >>= 1) sv += __shfl_xor_sync(0xffffffffu, sv, o);
      if (lane == 0) g_r5_rv[sm_p.slot][s] = rsqrtf(sv / static_cast<float>(sm_p.D.H) + sm_p.D.eps);
    }
    r5_quant_hyp4s_grid(sm_p.D.H, sm_p.slot, sm_p.hyp4s);
  }
#else
  (void)p;
#endif
}

inline bool r5_qsa_proj_type_ok(int t) {
  return t == T_Q8_0 || t == T_BF16 || t == T_F32;
}

inline bool try_launch_qsa_r1_mega(const R5QsaParams& p, cudaStream_t st,
                                   bool all_vram = true, int carveout_pct = 75) {
  if (!r5_qsa_mega_on_for(all_vram) || (p.D.H != 2048 && p.D.H != 2560) || p.D.HC != 4 ||
      p.D.hd != 256 || p.D.ix_dim != 128 || p.D.ix_ratio != 4 ||
      p.D.q_heads <= 0 || p.D.kv_heads <= 0 || (p.D.q_heads % p.D.kv_heads) != 0 ||
      (p.D.q_heads / p.D.kv_heads) > 12 || p.D.ix_top_blocks <= 0 || p.D.ix_top_blocks > 512 ||
      p.D.rot <= 0 || p.D.rot > 128 || (p.D.rot % 2) != 0 ||
      !r5_qsa_proj_type_ok(p.iq_type) || !r5_qsa_proj_type_ok(p.ik_type))
    return false;
  constexpr size_t kQsaSmem = sizeof(R5QsaDynSmem);
  const int grid = coop_grid_for(ampere_r1_qsa_mega_kernel, 128, kR5MaxGrid, kQsaSmem, -1, carveout_pct);
  if (grid <= 0) return false;
  R5QsaParams arg = p;
  void* args[] = {&arg};
  const cudaError_t err = cudaLaunchCooperativeKernel(
      reinterpret_cast<const void*>(ampere_r1_qsa_mega_kernel),
      dim3(static_cast<unsigned>(grid)), dim3(128), args, kQsaSmem, st);
  return err == cudaSuccess;
}

}  // namespace vx::arch::ampere::r5
