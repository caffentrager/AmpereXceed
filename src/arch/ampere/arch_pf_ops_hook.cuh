#pragma once
// src/arch/ampere/arch_pf_ops_hook.cuh
// AmpereXceed (sm_80 GA100: A100 40/80GB & CMP 170HX; sm_86 GA10x: RTX 30xx / A6000)
// Native Ampere S4 Prefill kernels (compiled inside fast-recompiling tpep_pf_ops.cu):
//
//   1. 2-Stage Column-Decoupled Native m16n8k16 GDN Chunked Recurrence (VX_PF_AMPERE_GDN, default 1):
//      - Stage 1 (grid: v_heads x nch x ng, 128T): computes K*K^T, Q*K^T -> Pm, T=(I+A)^-1, W=Tp*K, U0=Tpp*V
//        ONCE across all chunks in parallel with native m16n8k16 + ldmatrix (eliminates 4x redundant V-slice
//        recomputation, serial warp-7 T^-1 stalls on the recurrence critical path, and Volta 4x4 transposes).
//      - Stage 2 (grid: v_heads x ng x 4, 256T, 40.3 KB SMEM): streams precomputed W, U0, Pm, Kh, Qh via
//        cp.async.cg.16B into XOR-swizzled SMEM; executes Q*S0 || W*S0 across 8 warps in parallel, then
//        P*U and K^T*Ud via hardware ldmatrix.x4.trans (0 software transposes, exact overflow fallback flag).
//
//   2. Native Ampere QSA Prefill Attention (VX_PF_AMPERE_QSA, default 1):
//      - Dense Causal Path (bk.nb <= ix_top_blocks, pos < 2048): FlashAttention-2 Br=64, Bc=32, HD=256
//        (grid: ceil(n/64) x q_heads, 128T, 48 KB SMEM in 1-limb pf_hi -> 2 CTAs/SM sm_86, 3 CTAs/SM sm_80).
//        100% coalesced cp.async.cg.16B KV loads, per-token FP16 Q scaling, 100% in-register online softmax
//        and P-packing (0 SMEM softmax), hardware ldmatrix.x4.trans on row-major V, causal early-exit.
//      - Sparse Path (bk.nb > ix_top_blocks, pos >= 2048): Native m16n8k16 for all G in {2, 4, 6, 8, 12}
//        with 100% coalesced double-buffered K/V cp.async.cg.16B (fixes 32-way scattered loads),
//        ldmatrix.x4.trans on row-major V (0 scalar transpose), and proper 1-limb pf_hi / 2-limb HILO dispatch.

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <mutex>

#include "core/kv_mode.h"
#include "exec/window.h"
#include "gpu/arch_policy.cuh"
#include "kern/kcommon.cuh"
#include "kern/pf_gemm.cuh"
#include "kern/pf_ops.cuh"

namespace vx::arch {
using namespace vx::kern;

namespace ampere_pf_ops {

inline int env_int(const char* name, int def_val) {
  const char* s = std::getenv(name);
  return (s && *s) ? std::atoi(s) : def_val;
}

inline bool pf_ampere_gdn_enabled() {
  static const bool on = (env_int("VX_PF_AMPERE_GDN", 1) != 0);
  return on;
}

inline bool pf_ampere_qsa_enabled() {
  static const bool on = (env_int("VX_PF_AMPERE_QSA", 1) != 0);
  return on;
}

inline bool pf_ampere_hc_q8s_enabled() {
  static const bool on = (env_int("VX_PF_AMPERE_HC_Q8S", 1) != 0);
  return on;
}

// =================================================================================================
// Common Ampere PTX Primitives & Bank-Conflict-Free 16B XOR Swizzles
// =================================================================================================
__device__ __forceinline__ int sw32_e(int row, int col) {
  return ((row << 2) + (((col >> 3) ^ ((row >> 1) & 3)))) * 8 + (col & 7);
}
__device__ __forceinline__ int sw64_e(int row, int col) {
  return ((row << 3) + (((col >> 3) ^ (row & 7)))) * 8 + (col & 7);
}
__device__ __forceinline__ int sw128_e(int row, int col) {
  return ((row << 4) + (((col >> 3) ^ (row & 7)))) * 8 + (col & 7);
}
__device__ __forceinline__ int sw256_e(int row, int col) {
  return ((row << 5) + (((col >> 3) ^ (row & 7)))) * 8 + (col & 7);
}

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800

__device__ __forceinline__ void cp_async_cg_16(void* smem_ptr, const void* gmem_ptr, bool pred) {
  const uint32_t saddr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
  const int src_bytes = pred ? 16 : 0;
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" :: "r"(saddr), "l"(gmem_ptr), "r"(src_bytes));
}

__device__ __forceinline__ void cp_async_ca_8(void* smem_ptr, const void* gmem_ptr, bool pred) {
  const uint32_t saddr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
  const int src_bytes = pred ? 8 : 0;
  asm volatile("cp.async.ca.shared.global [%0], [%1], 8, %2;\n" :: "r"(saddr), "l"(gmem_ptr), "r"(src_bytes));
}

__device__ __forceinline__ void cp_async_commit() {
  asm volatile("cp.async.commit_group;\n");
}

template <int N>
__device__ __forceinline__ void cp_async_wait() {
  asm volatile("cp.async.wait_group %0;\n" :: "n"(N));
}

// In-place zero-extra-SMEM unpack of staged [32][256] int8 codes (0..8191 B) + [32][4] fp16 scales (8192..8447 B)
// into XOR-swizzled [32][256] __half dst (16,384 B) for 128-thread CTAs.
__device__ __forceinline__ void unpack_i8_32_128t(__half* dst, int w, int sg, int sl) {
  const int8_t* raw_c = reinterpret_cast<const int8_t*>(dst);
  const __half* raw_s = reinterpret_cast<const __half*>(reinterpret_cast<const uint8_t*>(dst) + 8192);
  uint4 c0[2], c1[2];
  __half s0[2], s1[2];
  const int g_lo = sl >> 2;
#pragma unroll
  for (int pass = 0; pass < 2; ++pass) {
    const int tok_local = pass * 16 + w * 4 + sg;
    c0[pass] = *reinterpret_cast<const uint4*>(raw_c + tok_local * 256 + sl * 16);
    c1[pass] = *reinterpret_cast<const uint4*>(raw_c + tok_local * 256 + 128 + sl * 16);
    s0[pass] = raw_s[tok_local * 4 + g_lo];
    s1[pass] = raw_s[tok_local * 4 + 2 + g_lo];
  }
  __syncthreads();
#pragma unroll
  for (int pass = 0; pass < 2; ++pass) {
    const int tok_local = pass * 16 + w * 4 + sg;
    *reinterpret_cast<uint4*>(dst + sw256_e(tok_local, sl * 16)) =
        kvq8_u2_to_half8(c0[pass].x, c0[pass].y, s0[pass]);
    *reinterpret_cast<uint4*>(dst + sw256_e(tok_local, sl * 16 + 8)) =
        kvq8_u2_to_half8(c0[pass].z, c0[pass].w, s0[pass]);
    *reinterpret_cast<uint4*>(dst + sw256_e(tok_local, 128 + sl * 16)) =
        kvq8_u2_to_half8(c1[pass].x, c1[pass].y, s1[pass]);
    *reinterpret_cast<uint4*>(dst + sw256_e(tok_local, 128 + sl * 16 + 8)) =
        kvq8_u2_to_half8(c1[pass].z, c1[pass].w, s1[pass]);
  }
  __syncthreads();
}

// Same in-place unpack for 256-thread CTAs handling BC=64 tokens (raw_c: 0..16383 B, raw_s: 16384..16895 B).
__device__ __forceinline__ void unpack_i8_64_256t(__half* dst, int w, int sg, int sl) {
  const int8_t* raw_c = reinterpret_cast<const int8_t*>(dst);
  const __half* raw_s = reinterpret_cast<const __half*>(reinterpret_cast<const uint8_t*>(dst) + 16384);
  uint4 c0[2], c1[2];
  __half s0[2], s1[2];
  const int g_lo = sl >> 2;
#pragma unroll
  for (int pass = 0; pass < 2; ++pass) {
    const int tok_local = pass * 32 + w * 4 + sg;
    c0[pass] = *reinterpret_cast<const uint4*>(raw_c + tok_local * 256 + sl * 16);
    c1[pass] = *reinterpret_cast<const uint4*>(raw_c + tok_local * 256 + 128 + sl * 16);
    s0[pass] = raw_s[tok_local * 4 + g_lo];
    s1[pass] = raw_s[tok_local * 4 + 2 + g_lo];
  }
  __syncthreads();
#pragma unroll
  for (int pass = 0; pass < 2; ++pass) {
    const int tok_local = pass * 32 + w * 4 + sg;
    *reinterpret_cast<uint4*>(dst + sw256_e(tok_local, sl * 16)) =
        kvq8_u2_to_half8(c0[pass].x, c0[pass].y, s0[pass]);
    *reinterpret_cast<uint4*>(dst + sw256_e(tok_local, sl * 16 + 8)) =
        kvq8_u2_to_half8(c0[pass].z, c0[pass].w, s0[pass]);
    *reinterpret_cast<uint4*>(dst + sw256_e(tok_local, 128 + sl * 16)) =
        kvq8_u2_to_half8(c1[pass].x, c1[pass].y, s1[pass]);
    *reinterpret_cast<uint4*>(dst + sw256_e(tok_local, 128 + sl * 16 + 8)) =
        kvq8_u2_to_half8(c1[pass].z, c1[pass].w, s1[pass]);
  }
  __syncthreads();
}

__device__ __forceinline__ void ldmatrix_x4(uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3,
                                            const void* smem_ptr) {
  const uint32_t saddr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
               : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
               : "r"(saddr));
}

__device__ __forceinline__ void ldmatrix_x4_trans(uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3,
                                                  const void* smem_ptr) {
  const uint32_t saddr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0, %1, %2, %3}, [%4];\n"
               : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
               : "r"(saddr));
}

__device__ __forceinline__ void ldmatrix_x2(uint32_t& r0, uint32_t& r1, const void* smem_ptr) {
  const uint32_t saddr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
  asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0, %1}, [%2];\n"
               : "=r"(r0), "=r"(r1)
               : "r"(saddr));
}

__device__ __forceinline__ void mma_m16n8k16_acc(float (&d)[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
                                                 uint32_t b0, uint32_t b1) {
  vx::gpu::mma_m16n8k16_f32_f16(d[0], d[1], d[2], d[3], a0, a1, a2, a3, b0, b1);
}

#endif  // __CUDA_ARCH__ >= 800

// =================================================================================================
// 1. 2-Stage Column-Decoupled Native Ampere m16n8k16 GDN Prefill
// =================================================================================================
struct PfGdnAmpereBufs {
  __half* W = nullptr;     // [HV][total_slots][32][128]
  __half* U0 = nullptr;    // [HV][total_slots][4][32][32]  (slice-blocked for 16B coalesced Stage 2 reads)
  __half* Pm = nullptr;    // [HV][total_slots][32][32]
  __half* Kh = nullptr;    // [HK][total_slots][32][128]
  __half* Qh = nullptr;    // [HK][total_slots][32][128]
  float* scal = nullptr;   // [HV][total_slots][68]  ([0..31]=gam, [32..63]=dcv, [64]=gcv)
  int total_slots = 0;
  int nch_max = 0;
};

struct PfGdnAmpereDevWs {
  std::mutex mu;
  void* base = nullptr;
  size_t bytes = 0;
  void* ext_base = nullptr;
  size_t ext_bytes = 0;
};

inline PfGdnAmpereDevWs& gdn_ws_dev(int dev) {
  static PfGdnAmpereDevWs ws[64]{};
  return ws[dev];
}

inline void bind_ext_gdn_ws(int dev, void* base, size_t bytes) {
  if (dev < 0 || dev >= 64) return;
  auto& W = gdn_ws_dev(dev);
  std::lock_guard<std::mutex> lk(W.mu);
  W.ext_base = base;
  W.ext_bytes = base ? bytes : 0;
}

inline bool ensure_gdn_ws(int dev, int HK, int HV, int total_slots, int nch_max, PfGdnAmpereBufs& out,
                          cudaStream_t s) {
  if (dev < 0 || dev >= 64 || HK <= 0 || HV <= 0 || total_slots <= 0) return false;
  cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
  if (cudaStreamIsCapturing(s, &cap) == cudaSuccess && cap != cudaStreamCaptureStatusNone) return false;

  auto align256 = [](size_t x) -> size_t { return (x + 255ull) & ~255ull; };
  const size_t sz_W = align256(static_cast<size_t>(HV) * total_slots * 4096ull * sizeof(__half));
  const size_t sz_U0 = align256(static_cast<size_t>(HV) * total_slots * 4096ull * sizeof(__half));
  const size_t sz_Pm = align256(static_cast<size_t>(HV) * total_slots * 1024ull * sizeof(__half));
  const size_t sz_Kh = align256(static_cast<size_t>(HK) * total_slots * 4096ull * sizeof(__half));
  const size_t sz_Qh = align256(static_cast<size_t>(HK) * total_slots * 4096ull * sizeof(__half));
  const size_t sz_sc = align256(static_cast<size_t>(HV) * total_slots * 68ull * sizeof(float));
  const size_t need = sz_W + sz_U0 + sz_Pm + sz_Kh + sz_Qh + sz_sc;
  if (need > (256ull << 20)) return false;

  auto& W = gdn_ws_dev(dev);
  std::lock_guard<std::mutex> lk(W.mu);
  uint8_t* p = nullptr;
  if (W.ext_base) {
    // Stay strictly inside the budgeted external S4 scratch slice; fall back cleanly to GCH6
    // when multi-request slots exceed the reserved slice (zero unbudgeted cudaMalloc).
    if (need > W.ext_bytes) return false;
    p = reinterpret_cast<uint8_t*>(W.ext_base);
  } else {
    if (need > W.bytes) {
      size_t free_b = 0, tot_b = 0;
      if (cudaMemGetInfo(&free_b, &tot_b) != cudaSuccess) {
        (void)cudaGetLastError();
        return false;
      }
      constexpr size_t kGuardB = (64ull << 20);
      if (free_b + W.bytes < need + kGuardB) return false;
      if (W.base) {
        (void)cudaStreamSynchronize(s);
        (void)cudaFree(W.base);
        W.base = nullptr;
        W.bytes = 0;
      }
      if (cudaMalloc(&W.base, need) != cudaSuccess) {
        (void)cudaGetLastError();
        return false;
      }
      W.bytes = need;
    }
    p = reinterpret_cast<uint8_t*>(W.base);
  }
  out.W = reinterpret_cast<__half*>(p); p += sz_W;
  out.U0 = reinterpret_cast<__half*>(p); p += sz_U0;
  out.Pm = reinterpret_cast<__half*>(p); p += sz_Pm;
  out.Kh = reinterpret_cast<__half*>(p); p += sz_Kh;
  out.Qh = reinterpret_cast<__half*>(p); p += sz_Qh;
  out.scal = reinterpret_cast<float*>(p);
  out.total_slots = total_slots;
  out.nch_max = nch_max;
  return true;
}

// Stage 1: Parallel WY prep over (head, chunk, group) -> W, U0, Pm, Kh, Qh, scal.
// 128 threads (4 warps), 33,920 B SMEM -> 3 CTAs/SM on sm_86, 4 CTAs/SM on sm_80.
struct PfGdnStage1Smem {
  __half Kh[32 * 128];     // 8,192 B (sw128)
  __half Qh[32 * 128];     // 8,192 B (sw128)
  __half Vh[32 * 128];     // 8,192 B (sw128)
  float Af[32 * 36];       // 4,608 B
  __half Tp[32 * 32];      // 2,048 B (sw32)
  __half Tpp[32 * 32];     // 2,048 B (sw32)
  float lg[32], gam[32], dcv[32], bet[32], bg[32];  // 640 B
};
static_assert(sizeof(PfGdnStage1Smem) <= 36864, "PfGdnStage1Smem fits comfortably <= 36 KB");

__global__ void __launch_bounds__(128, 3) pf_gdn_ampere_wy_prep_kernel(
    const PfGroup* __restrict__ groups,
    const float* __restrict__ conv_out, const float* __restrict__ a_in, const float* __restrict__ b_in,
    const float* __restrict__ A, const float* __restrict__ dt_bias,
    Dims d, int gch_min, PfGdnAmpereBufs buf, unsigned* __restrict__ flag) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  constexpr int S_ = 128, CH = 32;
  const PfGroup g = groups[blockIdx.z];
  if (g.n < gch_min || g.n <= 0) return;
  const int64_t t0 = static_cast<int64_t>(blockIdx.y) * CH;
  if (t0 >= g.n) return;
  const int nt = static_cast<int>(g.n - t0 < CH ? g.n - t0 : CH);

  const int head = static_cast<int>(blockIdx.x);
  const int HK = d.k_heads, HV = d.v_heads, CC = d.conv_dim;
  const int qh = head % HK;
  const int slot = static_cast<int>(blockIdx.z) * buf.nch_max + static_cast<int>(blockIdx.y);
  const int tid = threadIdx.x, lane = tid & 31, w = tid >> 5;
  const int g_m = lane >> 2, t_m = lane & 3;
  unsigned fl = 0u;

  extern __shared__ __align__(16) unsigned char sm_raw[];
  PfGdnStage1Smem& sm = *reinterpret_cast<PfGdnStage1Smem*>(sm_raw);

  const float* h_base = conv_out + static_cast<int64_t>(g.first) * CC;
  const bool write_qk = (head < HK);
  __half* Kh_out = buf.Kh + (static_cast<int64_t>(qh) * buf.total_slots + slot) * 4096;
  __half* Qh_out = buf.Qh + (static_cast<int64_t>(qh) * buf.total_slots + slot) * 4096;

  // Load Q, K, V [32][128] into XOR-swizzled SMEM (4 elements/iter x 8 iters = 32 elems/thread)
#pragma unroll
  for (int u = 0; u < 8; ++u) {
    const int idx = tid + 128 * u;
    const int t = idx >> 5;         // 0..31
    const int d4 = idx & 31;        // 0..31 (4 floats)
    const int col = d4 << 2;
    const int sw_idx = sw128_e(t, col);
    float4 fq = make_float4(0.f, 0.f, 0.f, 0.f);
    float4 fk = make_float4(0.f, 0.f, 0.f, 0.f);
    float4 fv = make_float4(0.f, 0.f, 0.f, 0.f);
    if (t < nt) {
      const float* row = h_base + (t0 + t) * CC;
      fq = *reinterpret_cast<const float4*>(row + qh * S_ + col);
      fk = *reinterpret_cast<const float4*>(row + HK * S_ + qh * S_ + col);
      fv = *reinterpret_cast<const float4*>(row + 2 * HK * S_ + head * S_ + col);
    }
    const uint2 uq = make_uint2(pf_gch6_h2u(__floats2half2_rn(fq.x, fq.y)),
                                pf_gch6_h2u(__floats2half2_rn(fq.z, fq.w)));
    const uint2 uk = make_uint2(pf_gch6_h2u(__floats2half2_rn(fk.x, fk.y)),
                                pf_gch6_h2u(__floats2half2_rn(fk.z, fk.w)));
    const uint2 uv = make_uint2(pf_gch6_h2u(pf_gch6_cvt2(fv.x, fv.y, fl, 1u)),
                                pf_gch6_h2u(pf_gch6_cvt2(fv.z, fv.w, fl, 1u)));
    *reinterpret_cast<uint2*>(sm.Qh + sw_idx) = uq;
    *reinterpret_cast<uint2*>(sm.Kh + sw_idx) = uk;
    *reinterpret_cast<uint2*>(sm.Vh + sw_idx) = uv;
    if (write_qk) {
      *reinterpret_cast<uint2*>(Qh_out + t * 128 + col) = uq;
      *reinterpret_cast<uint2*>(Kh_out + t * 128 + col) = uk;
    }
  }

  // Prefix-sum decay & beta on warp 0
  if (w == 0) {
    const float* a_grp = a_in + static_cast<int64_t>(g.first) * HV;
    const float* b_grp = b_in + static_cast<int64_t>(g.first) * HV;
    float pg = 0.f, pb = 0.f;
    if (lane < nt) {
      const float av = a_grp[(t0 + lane) * HV + head] + dt_bias[head];
      const float sp = av > 20.f ? av : log1pf(expf(av));
      pg = A[head] * sp;
      pb = sigmoid_f(b_grp[(t0 + lane) * HV + head]);
    }
    float x = pg;
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
      const float y = __shfl_up_sync(0xffffffffu, x, o);
      if (lane >= o) x += y;
    }
    const float lgc = __shfl_sync(0xffffffffu, x, 31);
    const float gm = __expf(x);
    const float dc = __expf(lgc - x);
    sm.lg[lane] = x;
    sm.gam[lane] = gm;
    sm.dcv[lane] = dc;
    sm.bet[lane] = pb;
    sm.bg[lane] = pb * gm;
    float* sc_out = buf.scal + (static_cast<int64_t>(head) * buf.total_slots + slot) * 68;
    sc_out[lane] = gm;
    sc_out[32 + lane] = dc;
    if (lane == 0) sc_out[64] = __expf(lgc);
  }
  __syncthreads();

  // Phase A: K*K^T -> Af (warps 0,1) and Q*K^T -> Pm_buf (warps 2,3) via native m16n8k16 + ldmatrix
  {
    const int mw = w & 1;
    const __half* Ab = (w < 2) ? sm.Kh : sm.Qh;
    float acc[4][4] = {{0.f, 0.f, 0.f, 0.f}, {0.f, 0.f, 0.f, 0.f}, {0.f, 0.f, 0.f, 0.f}, {0.f, 0.f, 0.f, 0.f}};
    const int a_row = mw * 16 + (lane & 15);
    const int a_c8_off = (lane >> 4) * 8;
    const int b_row_lo = ((lane >> 4) * 8) + (lane & 7);
    const int b_c8_off = ((lane >> 3) & 1) * 8;
#pragma unroll
    for (int ks = 0; ks < S_ / 16; ++ks) {
      const int k0 = ks * 16;
      uint32_t a0, a1, a2, a3;
      ldmatrix_x4(a0, a1, a2, a3, Ab + sw128_e(a_row, k0 + a_c8_off));
#pragma unroll
      for (int np = 0; np < 2; ++np) {
        uint32_t b0, b1, b2, b3;
        ldmatrix_x4(b0, b1, b2, b3, sm.Kh + sw128_e(np * 16 + b_row_lo, k0 + b_c8_off));
        mma_m16n8k16_acc(acc[2 * np + 0], a0, a1, a2, a3, b0, b1);
        mma_m16n8k16_acc(acc[2 * np + 1], a0, a1, a2, a3, b2, b3);
      }
    }
    if (w < 2) {
#pragma unroll
      for (int rh = 0; rh < 2; ++rh) {
        const int i = mw * 16 + rh * 8 + g_m;
        const float li = sm.lg[i], bi = sm.bet[i];
#pragma unroll
        for (int n8 = 0; n8 < 4; ++n8) {
          const int j = n8 * 8 + 2 * t_m;
          sm.Af[i * 36 + j] = (j < i) ? bi * __expf(li - sm.lg[j]) * acc[n8][2 * rh + 0] : 0.f;
          sm.Af[i * 36 + j + 1] = (j + 1 < i) ? bi * __expf(li - sm.lg[j + 1]) * acc[n8][2 * rh + 1] : 0.f;
        }
      }
    } else {
      __half* Pm_out = buf.Pm + (static_cast<int64_t>(head) * buf.total_slots + slot) * 1024;
#pragma unroll
      for (int rh = 0; rh < 2; ++rh) {
        const int i = mw * 16 + rh * 8 + g_m;
        const float li = sm.lg[i];
#pragma unroll
        for (int n8 = 0; n8 < 4; ++n8) {
          const int j = n8 * 8 + 2 * t_m;
          const float p0 = (j <= i) ? __expf(li - sm.lg[j]) * acc[n8][2 * rh + 0] : 0.f;
          const float p1 = (j + 1 <= i) ? __expf(li - sm.lg[j + 1]) * acc[n8][2 * rh + 1] : 0.f;
          *reinterpret_cast<__half2*>(Pm_out + i * 32 + j) = __floats2half2_rn(p0, p1);
        }
      }
    }
  }
  __syncthreads();

  // Phase B: T = (I + A)^-1 on warp 0 -> Tp, Tpp (sw32)
  if (w == 0) {
    float tc[CH];
#pragma unroll
    for (int i = 0; i < CH; ++i) {
      float s0 = (i == lane) ? 1.f : 0.f, s1 = 0.f, s2 = 0.f, s3 = 0.f;
#pragma unroll
      for (int j = 0; j < i; ++j) {
        const float a = sm.Af[i * 36 + j];
        if ((j & 3) == 0) s0 = fmaf(-a, tc[j], s0);
        else if ((j & 3) == 1) s1 = fmaf(-a, tc[j], s1);
        else if ((j & 3) == 2) s2 = fmaf(-a, tc[j], s2);
        else s3 = fmaf(-a, tc[j], s3);
      }
      tc[i] = (s0 + s1) + (s2 + s3);
    }
    const float sbg = sm.bg[lane], sb = sm.bet[lane];
#pragma unroll
    for (int i = 0; i < CH; ++i) {
      const int idx = sw32_e(i, lane);
      sm.Tp[idx] = __float2half_rn(tc[i] * sbg);
      sm.Tpp[idx] = __float2half_rn(tc[i] * sb);
    }
  }
  __syncthreads();

  // Phase C: W = Tp * K -> W_buf [32][128] AND U0 = Tpp * V -> U0_buf [4][32][32]
  {
    const int mw = w & 1;        // rows 0..15 or 16..31
    const int nh = w >> 1;       // cols 0..63 or 64..127
    const int a_row = mw * 16 + (lane & 15);
    const int a_c8 = (lane >> 4) * 8;
    const int b_r_in = lane & 15;
    const int b_c8 = (lane >> 4) * 8;

    // C1: W = Tp * K
    {
      float acc[8][4];
#pragma unroll
      for (int n8 = 0; n8 < 8; ++n8)
#pragma unroll
        for (int e = 0; e < 4; ++e) acc[n8][e] = 0.f;
#pragma unroll
      for (int ks = 0; ks < 2; ++ks) {
        const int k0 = ks * 16;
        uint32_t a0, a1, a2, a3;
        ldmatrix_x4(a0, a1, a2, a3, sm.Tp + sw32_e(a_row, k0 + a_c8));
#pragma unroll
        for (int np = 0; np < 4; ++np) {
          uint32_t b0, b1, b2, b3;
          ldmatrix_x4_trans(b0, b1, b2, b3, sm.Kh + sw128_e(k0 + b_r_in, nh * 64 + np * 16 + b_c8));
          mma_m16n8k16_acc(acc[2 * np + 0], a0, a1, a2, a3, b0, b1);
          mma_m16n8k16_acc(acc[2 * np + 1], a0, a1, a2, a3, b2, b3);
        }
      }
      __half* W_out = buf.W + (static_cast<int64_t>(head) * buf.total_slots + slot) * 4096;
#pragma unroll
      for (int rh = 0; rh < 2; ++rh) {
        const int i = mw * 16 + rh * 8 + g_m;
#pragma unroll
        for (int n8 = 0; n8 < 8; ++n8) {
          const int d_i = nh * 64 + n8 * 8 + 2 * t_m;
          *reinterpret_cast<__half2*>(W_out + i * 128 + d_i) =
              pf_gch6_cvt2(acc[n8][2 * rh + 0], acc[n8][2 * rh + 1], fl, 8u);
        }
      }
    }

    // C2: U0 = Tpp * V -> slice-blocked [z=0..3][i=0..31][vl=0..31]
    {
      float acc[8][4];
#pragma unroll
      for (int n8 = 0; n8 < 8; ++n8)
#pragma unroll
        for (int e = 0; e < 4; ++e) acc[n8][e] = 0.f;
#pragma unroll
      for (int ks = 0; ks < 2; ++ks) {
        const int k0 = ks * 16;
        uint32_t a0, a1, a2, a3;
        ldmatrix_x4(a0, a1, a2, a3, sm.Tpp + sw32_e(a_row, k0 + a_c8));
#pragma unroll
        for (int np = 0; np < 4; ++np) {
          uint32_t b0, b1, b2, b3;
          ldmatrix_x4_trans(b0, b1, b2, b3, sm.Vh + sw128_e(k0 + b_r_in, nh * 64 + np * 16 + b_c8));
          mma_m16n8k16_acc(acc[2 * np + 0], a0, a1, a2, a3, b0, b1);
          mma_m16n8k16_acc(acc[2 * np + 1], a0, a1, a2, a3, b2, b3);
        }
      }
      __half* U0_out = buf.U0 + (static_cast<int64_t>(head) * buf.total_slots + slot) * 4096;
#pragma unroll
      for (int rh = 0; rh < 2; ++rh) {
        const int i = mw * 16 + rh * 8 + g_m;
#pragma unroll
        for (int n8 = 0; n8 < 8; ++n8) {
          const int d_i = nh * 64 + n8 * 8 + 2 * t_m;
          const int z = d_i >> 5;
          const int vl = d_i & 31;
          *reinterpret_cast<__half2*>(U0_out + z * 1024 + i * 32 + vl) =
              pf_gch6_cvt2(acc[n8][2 * rh + 0], acc[n8][2 * rh + 1], fl, 4u);
        }
      }
    }
  }

  if (fl && flag != nullptr) atomicOr(flag, kPfFlagGdnOverflow);
#else
  (void)groups; (void)conv_out; (void)a_in; (void)b_in; (void)A; (void)dt_bias;
  (void)d; (void)gch_min; (void)buf; (void)flag;
#endif
}

// Stage 2: Minimal sequential chunk recurrence per (head, group, v_slice=0..3).
// 256 threads (8 warps), 39,200 B SMEM (<= 44 KB) -> 2 CTAs/SM sm_86, 4 CTAs/SM sm_80.
// Pipelines 85% of per-chunk HBM traffic (Kh overlaps Phase A; next-chunk Qh+Wh overlap Phase B1+B2).
struct PfGdnStage2Smem {
  __half Kh[32 * 128];     // 8,192 B (sw128)
  __half Qh[32 * 128];     // 8,192 B (sw128)
  __half Wh[32 * 128];     // 8,192 B (sw128)
  __half S0h[128 * 32];    // 8,192 B (sw32)
  __half U0h[32 * 32];     // 2,048 B (sw32; overwritten in-place with Uh during Phase A)
  __half Pmh[32 * 32];     // 2,048 B (sw32)
  __half Udh[32 * 32];     // 2,048 B (sw32)
  float scal[68];          //   272 B ([0..31]=gam, [32..63]=dcv, [64]=gcv)
};
static_assert(sizeof(PfGdnStage2Smem) <= 45056, "PfGdnStage2Smem must fit <= 44 KB");

__global__ void __launch_bounds__(256, 2) pf_gdn_ampere_recurrence_kernel(
    const PfGroup* __restrict__ groups, const RequestSlot* __restrict__ slots, Pools p, int gl,
    Dims d, float* __restrict__ o_out, int gch_min, PfGdnAmpereBufs buf, unsigned* __restrict__ flag) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  constexpr int S_ = 128, CH = 32;
  const PfGroup g = groups[blockIdx.y];
  if (g.n < gch_min || g.n <= 0) return;
  const int64_t T = g.n;
  const int head = static_cast<int>(blockIdx.x);
  const int z = static_cast<int>(blockIdx.z);
  const int v_off = z * 32;
  const int HK = d.k_heads, HV = d.v_heads;
  const int qh = head % HK;
  const int tid = threadIdx.x, lane = tid & 31, w = tid >> 5;
  const int g_m = lane >> 2, t_m = lane & 3;
  unsigned fl = 0u;

  extern __shared__ __align__(16) unsigned char sm_raw[];
  PfGdnStage2Smem& sm = *reinterpret_cast<PfGdnStage2Smem*>(sm_raw);

  const RequestSlot rs = slots[g.req];
  float* S = p.gdn_state + ((static_cast<int64_t>(rs.state) * p.n_gdn + gl) * HV + head) * d.kd * d.vd;
  float* oc = o_out + static_cast<int64_t>(g.first) * HV * S_;

  // Each warp owns 16 rows x 32 cols of state S (4 n8 tiles = 16 FP32 regs/thread)
  float Sa[4][4];
#pragma unroll
  for (int n8 = 0; n8 < 4; ++n8) {
    const int vl = n8 * 8 + 2 * t_m;
    const int r0 = 16 * w + g_m;
    const int r1 = r0 + 8;
    const float2 x0 = *reinterpret_cast<const float2*>(S + r0 * S_ + v_off + vl);
    const float2 x1 = *reinterpret_cast<const float2*>(S + r1 * S_ + v_off + vl);
    Sa[n8][0] = x0.x; Sa[n8][1] = x0.y;
    Sa[n8][2] = x1.x; Sa[n8][3] = x1.y;
    *reinterpret_cast<__half2*>(sm.S0h + sw32_e(r0, vl)) = pf_gch6_cvt2(x0.x, x0.y, fl, 2u);
    *reinterpret_cast<__half2*>(sm.S0h + sw32_e(r1, vl)) = pf_gch6_cvt2(x1.x, x1.y, fl, 2u);
  }

  const int64_t nch = (T + CH - 1) / CH;
  const int slot_base = static_cast<int>(blockIdx.y) * buf.nch_max;
  const int mw = w & 1;         // 0..1 (16 rows)
  const int nh = (w >> 1) & 1;  // 0..1 (16 cols of the 32-col slice)
  const int a_row = mw * 16 + (lane & 15);
  const int a_c8 = (lane >> 4) * 8;
  const int b_r_in = lane & 15;
  const int b_c8 = (lane >> 4) * 8;

  auto issue_qw = [&](int slot) {
    const __half* gQh = buf.Qh + (static_cast<int64_t>(qh) * buf.total_slots + slot) * 4096;
    const __half* gWh = buf.W + (static_cast<int64_t>(head) * buf.total_slots + slot) * 4096;
#pragma unroll
    for (int u = 0; u < 2; ++u) {
      const int idx = tid + 256 * u;  // 0..511 (16B chunks = 8 halves)
      const int row = idx >> 4;       // 0..31
      const int col = (idx & 15) << 3;
      const int sw = sw128_e(row, col);
      const int lin = row * 128 + col;
      cp_async_cg_16(sm.Qh + sw, gQh + lin, true);
      cp_async_cg_16(sm.Wh + sw, gWh + lin, true);
    }
  };
  auto issue_u0pmsc = [&](int slot) {
    const __half* gU0 = buf.U0 + (static_cast<int64_t>(head) * buf.total_slots + slot) * 4096 + z * 1024;
    const __half* gPm = buf.Pm + (static_cast<int64_t>(head) * buf.total_slots + slot) * 1024;
    const float* gSc = buf.scal + (static_cast<int64_t>(head) * buf.total_slots + slot) * 68;
    if (tid < 128) {
      const int row = tid >> 2;       // 0..31
      const int col = (tid & 3) << 3;
      const int sw = sw32_e(row, col);
      const int lin = row * 32 + col;
      cp_async_cg_16(sm.U0h + sw, gU0 + lin, true);
      cp_async_cg_16(sm.Pmh + sw, gPm + lin, true);
    } else if (tid < 128 + 17) {
      const int f4 = tid - 128;
      cp_async_cg_16(sm.scal + f4 * 4, gSc + f4 * 4, true);
    }
  };
  auto issue_k = [&](int slot) {
    const __half* gKh = buf.Kh + (static_cast<int64_t>(qh) * buf.total_slots + slot) * 4096;
#pragma unroll
    for (int u = 0; u < 2; ++u) {
      const int idx = tid + 256 * u;
      const int row = idx >> 4;
      const int col = (idx & 15) << 3;
      cp_async_cg_16(sm.Kh + sw128_e(row, col), gKh + row * 128 + col, true);
    }
  };

  // Prologue: load chunk 0 (Group A: Qh+Wh+U0h+Pmh+scal; Group B: Kh overlapped with Phase A)
  issue_qw(slot_base);
  issue_u0pmsc(slot_base);
  cp_async_commit();
  issue_k(slot_base);
  cp_async_commit();
  cp_async_wait<1>();
  __syncthreads();

  for (int64_t c = 0; c < nch; ++c) {
    const int64_t t0 = c * CH;
    const int nt = static_cast<int>(T - t0 < CH ? T - t0 : CH);

    // Phase A: warps 0..3 compute Oa = gam * (Q * S0); warps 4..7 compute U = U0 - W * S0 -> U0h(in-place), Udh
    // Runs concurrently with Kh[c] streaming from HBM.
    float Oa[2][4] = {{0.f, 0.f, 0.f, 0.f}, {0.f, 0.f, 0.f, 0.f}};
    {
      const __half* Ab = (w < 4) ? sm.Qh : sm.Wh;
#pragma unroll
      for (int ks = 0; ks < S_ / 16; ++ks) {
        const int k0 = ks * 16;
        uint32_t a0, a1, a2, a3, b0, b1, b2, b3;
        ldmatrix_x4(a0, a1, a2, a3, Ab + sw128_e(a_row, k0 + a_c8));
        ldmatrix_x4_trans(b0, b1, b2, b3, sm.S0h + sw32_e(k0 + b_r_in, nh * 16 + b_c8));
        mma_m16n8k16_acc(Oa[0], a0, a1, a2, a3, b0, b1);
        mma_m16n8k16_acc(Oa[1], a0, a1, a2, a3, b2, b3);
      }
      if (w < 4) {
        const float g0 = sm.scal[mw * 16 + g_m];
        const float g1 = sm.scal[mw * 16 + 8 + g_m];
#pragma unroll
        for (int n8 = 0; n8 < 2; ++n8) {
          Oa[n8][0] *= g0; Oa[n8][1] *= g0;
          Oa[n8][2] *= g1; Oa[n8][3] *= g1;
        }
      } else {
        const int r0 = mw * 16 + g_m;
        const int r1 = r0 + 8;
        const float dc0 = sm.scal[32 + r0];
        const float dc1 = sm.scal[32 + r1];
#pragma unroll
        for (int n8 = 0; n8 < 2; ++n8) {
          const int vl = nh * 16 + n8 * 8 + 2 * t_m;
          const int sw0 = sw32_e(r0, vl);
          const int sw1 = sw32_e(r1, vl);
          const float2 u0_r0 = __half22float2(*reinterpret_cast<const __half2*>(sm.U0h + sw0));
          const float2 u0_r1 = __half22float2(*reinterpret_cast<const __half2*>(sm.U0h + sw1));
          const float v00 = u0_r0.x - Oa[n8][0], v01 = u0_r0.y - Oa[n8][1];
          const float v10 = u0_r1.x - Oa[n8][2], v11 = u0_r1.y - Oa[n8][3];
          *reinterpret_cast<__half2*>(sm.U0h + sw0) = pf_gch6_cvt2(v00, v01, fl, 4u);
          *reinterpret_cast<__half2*>(sm.U0h + sw1) = pf_gch6_cvt2(v10, v11, fl, 4u);
          *reinterpret_cast<__half2*>(sm.Udh + sw0) = pf_gch6_cvt2(v00 * dc0, v01 * dc0, fl, 4u);
          *reinterpret_cast<__half2*>(sm.Udh + sw1) = pf_gch6_cvt2(v10 * dc1, v11 * dc1, fl, 4u);
        }
      }
    }
    cp_async_wait<0>();  // ensure Kh[c] has landed before Phase B2
    __syncthreads();

    // Qh, Wh, and S0h are dead after Phase A: overlap next chunk's Qh+Wh (16 KB) with Phase B1+B2.
    if (c + 1 < nch) {
      issue_qw(slot_base + static_cast<int>(c + 1));
      cp_async_commit();
    }

    // Phase B1: warps 0..3 finish O = Oa + Pm * Uh (in U0h) and store to o_out
    if (w < 4) {
#pragma unroll
      for (int ks = 0; ks < 2; ++ks) {
        const int k0 = ks * 16;
        uint32_t a0, a1, a2, a3, b0, b1, b2, b3;
        ldmatrix_x4(a0, a1, a2, a3, sm.Pmh + sw32_e(a_row, k0 + a_c8));
        ldmatrix_x4_trans(b0, b1, b2, b3, sm.U0h + sw32_e(k0 + b_r_in, nh * 16 + b_c8));
        mma_m16n8k16_acc(Oa[0], a0, a1, a2, a3, b0, b1);
        mma_m16n8k16_acc(Oa[1], a0, a1, a2, a3, b2, b3);
      }
      const int r0 = mw * 16 + g_m;
      const int r1 = r0 + 8;
      if (r0 < nt) {
#pragma unroll
        for (int n8 = 0; n8 < 2; ++n8) {
          const int vl = nh * 16 + n8 * 8 + 2 * t_m;
          const float o0 = Oa[n8][0], o1 = Oa[n8][1];
          if (!isfinite(o0) || !isfinite(o1)) fl |= 8u;
          *reinterpret_cast<float2*>(oc + ((t0 + r0) * HV + head) * S_ + v_off + vl) = make_float2(o0, o1);
        }
      }
      if (r1 < nt) {
#pragma unroll
        for (int n8 = 0; n8 < 2; ++n8) {
          const int vl = nh * 16 + n8 * 8 + 2 * t_m;
          const float o0 = Oa[n8][2], o1 = Oa[n8][3];
          if (!isfinite(o0) || !isfinite(o1)) fl |= 8u;
          *reinterpret_cast<float2*>(oc + ((t0 + r1) * HV + head) * S_ + v_off + vl) = make_float2(o0, o1);
        }
      }
    }

    // Phase B2: all 8 warps update S = gcv * S + Kh^T * Udh via ldmatrix.x4.trans (0 software transposes)
    {
      const float gcv = sm.scal[64];
#pragma unroll
      for (int n8 = 0; n8 < 4; ++n8)
#pragma unroll
        for (int e = 0; e < 4; ++e) Sa[n8][e] *= gcv;
      const int kt_r_lo = ((lane >> 4) * 8) + (lane & 7);
      const int kt_c8 = (((lane >> 3) & 1) * 8);
#pragma unroll
      for (int ks = 0; ks < 2; ++ks) {
        const int k0 = ks * 16;
        uint32_t a0, a1, a2, a3;
        ldmatrix_x4_trans(a0, a1, a2, a3, sm.Kh + sw128_e(k0 + kt_r_lo, w * 16 + kt_c8));
#pragma unroll
        for (int np = 0; np < 2; ++np) {
          uint32_t b0, b1, b2, b3;
          ldmatrix_x4_trans(b0, b1, b2, b3, sm.Udh + sw32_e(k0 + b_r_in, np * 16 + b_c8));
          mma_m16n8k16_acc(Sa[2 * np + 0], a0, a1, a2, a3, b0, b1);
          mma_m16n8k16_acc(Sa[2 * np + 1], a0, a1, a2, a3, b2, b3);
        }
      }
      if (c + 1 < nch) {
        // S0h has not been read since Phase A's barrier; each warp writes disjoint rows 16*w..16*w+15.
#pragma unroll
        for (int n8 = 0; n8 < 4; ++n8) {
          const int vl = n8 * 8 + 2 * t_m;
          const int r0 = 16 * w + g_m;
          const int r1 = r0 + 8;
          *reinterpret_cast<__half2*>(sm.S0h + sw32_e(r0, vl)) = pf_gch6_cvt2(Sa[n8][0], Sa[n8][1], fl, 2u);
          *reinterpret_cast<__half2*>(sm.S0h + sw32_e(r1, vl)) = pf_gch6_cvt2(Sa[n8][2], Sa[n8][3], fl, 2u);
        }
        __syncthreads();  // ensure Phase B1/B2 done reading Kh/Pmh/U0h/scal and S0h writes complete
        const int next_slot = slot_base + static_cast<int>(c + 1);
        issue_u0pmsc(next_slot);
        cp_async_commit();
        issue_k(next_slot);
        cp_async_commit();
        cp_async_wait<1>();  // wait for Qh+Wh[c+1] and U0h+Pmh+scal[c+1]; Kh[c+1] stays in flight
        __syncthreads();
      }
    }
  }

  // Write final S slice to p.gdn_state
#pragma unroll
  for (int n8 = 0; n8 < 4; ++n8) {
    const int vl = n8 * 8 + 2 * t_m;
    const int r0 = 16 * w + g_m;
    const int r1 = r0 + 8;
    const float s00 = Sa[n8][0], s01 = Sa[n8][1], s10 = Sa[n8][2], s11 = Sa[n8][3];
    if (!(fabsf(s00) <= 65504.f) || !(fabsf(s01) <= 65504.f) ||
        !(fabsf(s10) <= 65504.f) || !(fabsf(s11) <= 65504.f)) {
      fl |= kPfFlagGdnOverflow;
    }
    *reinterpret_cast<float2*>(S + r0 * S_ + v_off + vl) = make_float2(s00, s01);
    *reinterpret_cast<float2*>(S + r1 * S_ + v_off + vl) = make_float2(s10, s11);
  }
  if (fl && flag != nullptr) atomicOr(flag, kPfFlagGdnOverflow);
#else
  (void)groups; (void)slots; (void)p; (void)gl; (void)d; (void)o_out; (void)gch_min; (void)buf; (void)flag;
#endif
}

inline bool compiled_ampere_pf_ops_sm80() {
  int dev = 0;
  if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) return false;
  static std::atomic<int> s_ok[64] = {};
  const int cached = s_ok[dev].load(std::memory_order_relaxed);
  if (cached != 0) return cached > 0;
  cudaFuncAttributes fa{};
  if (cudaFuncGetAttributes(&fa, reinterpret_cast<const void*>(&pf_gdn_ampere_wy_prep_kernel)) != cudaSuccess) {
    (void)cudaGetLastError();
    s_ok[dev].store(-1, std::memory_order_relaxed);
    return false;
  }
  const bool ok = fa.binaryVersion >= 80 && fa.ptxVersion >= 80;
  s_ok[dev].store(ok ? 1 : -1, std::memory_order_relaxed);
  return ok;
}

inline bool try_launch_gdn_ampere(int dev, int cc_major, dim3 grid, cudaStream_t s,
                                  const PfGroup* groups, const exec::RequestSlot* slots, Pools p, int gl,
                                  const float* conv_out, const float* a_in, const float* b_in,
                                  const float* A, const float* dt_bias, Dims d, float* o_out,
                                  int gch_min, unsigned* flag, int max_group_rows) {
  if (!pf_ampere_gdn_enabled() || cc_major < 8 || max_group_rows < gch_min || max_group_rows <= 0) return false;
  if (d.kd != 128 || d.vd != 128 || d.k_heads <= 0 || d.v_heads <= 0 || (d.v_heads % d.k_heads) != 0) return false;
  if (!compiled_ampere_pf_ops_sm80()) return false;
  const int ng = static_cast<int>(grid.y);
  if (ng <= 0) return false;
  const int nch_max = (max_group_rows + 31) / 32;
  const int total_slots = ng * nch_max;
  PfGdnAmpereBufs bufs{};
  if (!ensure_gdn_ws(dev, d.k_heads, d.v_heads, total_slots, nch_max, bufs, s)) return false;

  const dim3 g1(static_cast<unsigned>(d.v_heads), static_cast<unsigned>(nch_max), static_cast<unsigned>(ng));
  pf_gdn_ampere_wy_prep_kernel<<<g1, 128, sizeof(PfGdnStage1Smem), s>>>(
      groups, conv_out, a_in, b_in, A, dt_bias, d, gch_min, bufs, flag);
  const dim3 g2(static_cast<unsigned>(d.v_heads), static_cast<unsigned>(ng), 4u);
  pf_gdn_ampere_recurrence_kernel<<<g2, 256, sizeof(PfGdnStage2Smem), s>>>(
      groups, slots, p, gl, d, o_out, gch_min, bufs, flag);
  return true;
}

// =================================================================================================
// 2A. Dense Causal FlashAttention-2 (Br=64, Bc=32, HD=256) for bk.nb <= ix_top_blocks (pos < 2048)
//     Grid: dim3(ceil(n_rows / 64), q_heads), 128 threads (4 warps x 16 rows).
//     SMEM: 49,408 B (!HILO, 1-limb pf_hi -> 2 CTAs/SM sm_86, 3 CTAs/SM sm_80),
//           82,176 B (HILO, 2-limb -> 1 CTA/SM sm_86, 2 CTAs/SM sm_80).
// =================================================================================================
template <bool HILO>
struct PfFa2DenseSmem {
  __half qh[64 * 256];      // 32,768 B (sw256)
  __half kv[32 * 256];      // 16,384 B (sw256; holds K during Q*K^T, then V during P*V)
  float qdown[64];          //    256 B
  int32_t pos[64];          //    256 B
};
template <>
struct PfFa2DenseSmem<true> {
  __half qh[64 * 256];      // 32,768 B (sw256)
  __half ql[64 * 256];      // 32,768 B (sw256)
  __half kv[32 * 256];      // 16,384 B (sw256)
  float qdown[64];          //    256 B
  int32_t pos[64];          //    256 B
};

template <vx::KvMode KM, bool HILO>
__global__ void __launch_bounds__(128, HILO ? 1 : 2) pf_qsa_attn_fa2_dense_ampere_kernel(
    const WindowHeader* __restrict__ hdr, const Row* __restrict__ rows, const RequestSlot* __restrict__ slots,
    Pools p, int ql, const float* __restrict__ q, const float* __restrict__ qg,
    Dims d, float* __restrict__ att, int n_rows_arg = 0) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  constexpr int HD = 256, BR = 64, BC = 32;
  const int r0 = static_cast<int>(blockIdx.x) * BR;
  const int n_rows = (n_rows_arg > 0) ? n_rows_arg : hdr->n_rows;
  if (r0 >= n_rows) return;

  const int h = static_cast<int>(blockIdx.y);
  const int G = d.q_heads / d.kv_heads;
  const int j = h / G;  // kv head
  const int tid = threadIdx.x, lane = tid & 31, w = tid >> 5;
  const int g_m = lane >> 2, t_m = lane & 3;

  extern __shared__ __align__(16) unsigned char sm_raw[];
  PfFa2DenseSmem<HILO>& sm = *reinterpret_cast<PfFa2DenseSmem<HILO>*>(sm_raw);

  // Load positions for this 64-row block & compute max_pos for causal early-exit
  const RequestSlot rs = slots[rows[r0].req];
  if (tid < BR) {
    const int rr = r0 + tid;
    sm.pos[tid] = (rr < n_rows) ? rows[rr].pos : -1;
  }
  __syncthreads();

  int max_pos = -1;
  for (int i = 0; i < BR; ++i) max_pos = max(max_pos, sm.pos[i]);
  if (max_pos < 0) return;

  // Stage Q[64][256] with exact per-row power-of-2 dynamic scaling into sw256 SMEM (0 extra syncs for qmax!)
  const float scale_log2 = 1.4426950408889634f / sqrtf(static_cast<float>(HD));
  for (int lr = 0; lr < 16; ++lr) {
    const int row_in_blk = w * 16 + lr;
    const int r = r0 + row_in_blk;
    float qv[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    float qm = 0.f;
    if (r < n_rows) {
      const float* qr = q + (static_cast<int64_t>(r) * d.q_heads + h) * HD + lane * 8;
      const float4 v0 = *reinterpret_cast<const float4*>(qr);
      const float4 v1 = *reinterpret_cast<const float4*>(qr + 4);
      qv[0] = v0.x; qv[1] = v0.y; qv[2] = v0.z; qv[3] = v0.w;
      qv[4] = v1.x; qv[5] = v1.y; qv[6] = v1.z; qv[7] = v1.w;
#pragma unroll
      for (int e = 0; e < 8; ++e) qm = fmaxf(qm, fabsf(qv[e]));
    }
    qm = warp_max_pos_f32(qm);
    int qe = 0, shift = 0;
    if (qm > 0.f && isfinite(qm)) {
      frexpf(qm, &qe);
      shift = min(100, max(-114, 14 - qe));
    }
    const float qup = ldexpf(1.f, shift);
    if (lane == 0) sm.qdown[row_in_blk] = ldexpf(scale_log2, -shift);
    const int sw = sw256_e(row_in_blk, lane * 8);
    __half2 h2[4];
#pragma unroll
    for (int e = 0; e < 4; ++e) {
      h2[e] = __floats2half2_rn(qv[2 * e] * qup, qv[2 * e + 1] * qup);
    }
    *reinterpret_cast<uint4*>(sm.qh + sw) = make_uint4(
        pf_gch6_h2u(h2[0]), pf_gch6_h2u(h2[1]), pf_gch6_h2u(h2[2]), pf_gch6_h2u(h2[3]));
    if constexpr (HILO) {
      __half2 l2[4];
#pragma unroll
      for (int e = 0; e < 4; ++e) {
        const float2 hf = __half22float2(h2[e]);
        l2[e] = __floats2half2_rn(qv[2 * e] * qup - hf.x, qv[2 * e + 1] * qup - hf.y);
      }
      *reinterpret_cast<uint4*>(sm.ql + sw) = make_uint4(
          pf_gch6_h2u(l2[0]), pf_gch6_h2u(l2[1]), pf_gch6_h2u(l2[2]), pf_gch6_h2u(l2[3]));
    }
  }
  __syncthreads();

  const int32_t* bt = p.block_table + rs.kv_table + ql * d.max_pages;
  const int64_t base_off = kv_index(d, p, ql, 0, 0, j);
  const int64_t base_off_ram = kv_base_ram(d, p, ql, j);
  const int64_t sstep = static_cast<int64_t>(d.kv_heads) * HD;
  const int pmask = d.page - 1;
  const bool p2 = (d.page > 0) && ((d.page & pmask) == 0);
  const int pshift = p2 ? (__ffs(d.page) - 1) : 0;

  const bool has_ram = (p.k_ram != nullptr);
  const int sg = lane >> 3, sl = lane & 7;  // 4 subgroups of 8 lanes per warp -> 16 tokens/pass x 2 passes = 32 tokens
  auto stage_kv = [&](int c0, bool is_v) {
    const bool cur_i8 = is_v ? KvTypes<KM>::v_is_int8 : KvTypes<KM>::k_is_int8;
    const bool cur_q4 = is_v ? KvTypes<KM>::v_is_q4 : KvTypes<KM>::k_is_q4;
    if (cur_i8 && !has_ram) {
      int8_t* raw_c = reinterpret_cast<int8_t*>(sm.kv);
      __half* raw_s = reinterpret_cast<__half*>(reinterpret_cast<uint8_t*>(sm.kv) + 8192);
      const int8_t* base_c = is_v ? p.v_as<const int8_t>() : p.k_as<const int8_t>();
      const __half* base_s = is_v ? p.v_scale : p.k_scale;
#pragma unroll
      for (int pass = 0; pass < 2; ++pass) {
        const int tok_local = pass * 16 + w * 4 + sg;
        const int ti = c0 + tok_local;
        const bool valid = (ti <= max_pos);
        long long row_base = 0;
        if (sl == 0 && valid) {
          const int pg = p2 ? (ti >> pshift) : (ti / d.page);
          const int rem = p2 ? (ti & pmask) : (ti % d.page);
          const int page_id = page_of(bt[pg]);
          row_base = static_cast<long long>(page_id * d.page + rem) * static_cast<long long>(sstep);
        }
        row_base = __shfl_sync(0xffffffffu, row_base, sg * 8);
        const int64_t e_row = base_off + (valid ? static_cast<int64_t>(row_base) : 0);
        cp_async_cg_16(raw_c + tok_local * 256 + sl * 16, base_c + e_row + sl * 16, valid);
        cp_async_cg_16(raw_c + tok_local * 256 + 128 + sl * 16, base_c + e_row + 128 + sl * 16, valid);
        if (sl == 0) cp_async_ca_8(raw_s + tok_local * 4, base_s + (e_row >> 6), valid);
      }
      cp_async_commit();
      cp_async_wait<0>();
      __syncthreads();
      unpack_i8_32_128t(sm.kv, w, sg, sl);
      return;
    }
#pragma unroll
    for (int pass = 0; pass < 2; ++pass) {
      const int tok_local = pass * 16 + w * 4 + sg;
      const int ti = c0 + tok_local;
      const bool valid = (ti <= max_pos);
      long long row_base = 0;
      if (sl == 0 && valid) {
        const int pg = p2 ? (ti >> pshift) : (ti / d.page);
        const int rem = p2 ? (ti & pmask) : (ti % d.page);
        const int page_id = page_of(bt[pg]);
        const bool rm = has_ram && p.is_ram_page(page_id);
        const int tier_pid = rm ? (page_id - static_cast<int>(p.vram_pages_stride())) : page_id;
        const long long rb = static_cast<long long>(tier_pid * d.page + rem) * static_cast<long long>(sstep);
        row_base = rm ? ~rb : rb;
      }
      row_base = __shfl_sync(0xffffffffu, row_base, sg * 8);
      const bool is_ram = has_ram && (row_base < 0);
      const int64_t rb_dec = is_ram ? static_cast<int64_t>(~row_base) : static_cast<int64_t>(row_base);
      const int64_t bo = is_ram ? base_off_ram : base_off;
      if (cur_i8) {
        const int64_t e0 = bo + rb_dec + sl * 8;
        const int8_t* src = is_v ? p.v_tier_as<const int8_t>(is_ram) : p.k_tier_as<const int8_t>(is_ram);
        const __half* sc = is_v ? p.v_scale_tier(is_ram) : p.k_scale_tier(is_ram);
#pragma unroll
        for (int u = 0; u < 4; ++u) {
          const int col = u * 64 + sl * 8;
          const uint4 val = valid ? kvq8_half8(src, sc, e0 + 64 * u) : make_uint4(0u, 0u, 0u, 0u);
          *reinterpret_cast<uint4*>(sm.kv + sw256_e(tok_local, col)) = val;
        }
      } else if (cur_q4) {
        const int64_t e0 = bo + rb_dec + sl * 8;
        const uint8_t* src = is_v ? p.v_tier_as<const uint8_t>(is_ram) : p.k_tier_as<const uint8_t>(is_ram);
        const uint8_t* sc = is_v ? p.v_scale_u8_tier(is_ram) : p.k_scale_u8_tier(is_ram);
#pragma unroll
        for (int u = 0; u < 4; ++u) {
          const int col = u * 64 + sl * 8;
          const uint4 val = valid ? kvq4_half8(src, sc, e0 + 64 * u) : make_uint4(0u, 0u, 0u, 0u);
          *reinterpret_cast<uint4*>(sm.kv + sw256_e(tok_local, col)) = val;
        }
      } else {
        const __half* base_h = is_v ? p.v_tier_as<const __half>(is_ram) : p.k_tier_as<const __half>(is_ram);
        const __half* src = base_h + bo + (valid ? (rb_dec + sl * 8) : 0);
        if (has_ram) {
#pragma unroll
          for (int u = 0; u < 4; ++u) {
            const int col = u * 64 + sl * 8;
            const uint4 val = valid ? *reinterpret_cast<const uint4*>(src + 64 * u) : make_uint4(0u, 0u, 0u, 0u);
            *reinterpret_cast<uint4*>(sm.kv + sw256_e(tok_local, col)) = val;
          }
        } else {
#pragma unroll
          for (int u = 0; u < 4; ++u) {
            const int col = u * 64 + sl * 8;
            cp_async_cg_16(sm.kv + sw256_e(tok_local, col), src + 64 * u, valid);
          }
        }
      }
    }
    if (((!is_v && !KvTypes<KM>::k_is_quantized) || (is_v && !KvTypes<KM>::v_is_quantized)) && !has_ram) {
      cp_async_commit();
      cp_async_wait<0>();
    }
  };

  // Per-warp accumulators for 16 rows x 256 dims (32 n8 tiles = 128 FP32 regs)
  float O[32][4];
#pragma unroll
  for (int nt = 0; nt < 32; ++nt)
#pragma unroll
    for (int e = 0; e < 4; ++e) O[nt][e] = 0.f;

  const int row0_blk = w * 16 + g_m;
  const int row1_blk = row0_blk + 8;
  const int pos0 = sm.pos[row0_blk];
  const int pos1 = sm.pos[row1_blk];
  const float qd0 = sm.qdown[row0_blk];
  const float qd1 = sm.qdown[row1_blk];
  float m0 = -INFINITY, m1 = -INFINITY;
  float l0 = 0.f, l1 = 0.f;

  const int a_row = w * 16 + (lane & 15);
  const int a_c8 = (lane >> 4) * 8;
  const int b_row_lo = ((lane >> 4) * 8) + (lane & 7);
  const int b_c8_off = ((lane >> 3) & 1) * 8;
  const int v_r_in = lane & 15;
  const int v_c8 = (lane >> 4) * 8;

  for (int c0 = 0; c0 <= max_pos; c0 += BC) {
    // 1. Stage K[32][256]
    stage_kv(c0, false);
    __syncthreads();

    // 2. Q * K^T -> S[4][4] in registers (16 rows x 32 KV cols)
    float Sh[4][4] = {{0.f, 0.f, 0.f, 0.f}, {0.f, 0.f, 0.f, 0.f}, {0.f, 0.f, 0.f, 0.f}, {0.f, 0.f, 0.f, 0.f}};
    float Sl[4][4];
    if constexpr (HILO) {
#pragma unroll
      for (int n8 = 0; n8 < 4; ++n8)
#pragma unroll
        for (int e = 0; e < 4; ++e) Sl[n8][e] = 0.f;
    }
#pragma unroll
    for (int ks = 0; ks < HD / 16; ++ks) {
      const int k0 = ks * 16;
      uint32_t ah0, ah1, ah2, ah3;
      ldmatrix_x4(ah0, ah1, ah2, ah3, sm.qh + sw256_e(a_row, k0 + a_c8));
      uint32_t al0 = 0u, al1 = 0u, al2 = 0u, al3 = 0u;
      if constexpr (HILO) ldmatrix_x4(al0, al1, al2, al3, sm.ql + sw256_e(a_row, k0 + a_c8));
#pragma unroll
      for (int np = 0; np < 2; ++np) {
        uint32_t b0, b1, b2, b3;
        ldmatrix_x4(b0, b1, b2, b3, sm.kv + sw256_e(np * 16 + b_row_lo, k0 + b_c8_off));
        mma_m16n8k16_acc(Sh[2 * np + 0], ah0, ah1, ah2, ah3, b0, b1);
        mma_m16n8k16_acc(Sh[2 * np + 1], ah0, ah1, ah2, ah3, b2, b3);
        if constexpr (HILO) {
          mma_m16n8k16_acc(Sl[2 * np + 0], al0, al1, al2, al3, b0, b1);
          mma_m16n8k16_acc(Sl[2 * np + 1], al0, al1, al2, al3, b2, b3);
        }
      }
    }
    __syncthreads();  // all warps finished reading K; safe to overwrite sm.kv with V

    // 3. Stage V[32][256]: for F16 or Int8 (VRAM-only) issue cp.async BEFORE softmax so V overlaps 100% with exp2f + O-rescale!
    if constexpr (!KvTypes<KM>::v_is_quantized) {
      if (!has_ram) {
#pragma unroll
        for (int pass = 0; pass < 2; ++pass) {
          const int tok_local = pass * 16 + w * 4 + sg;
          const int ti = c0 + tok_local;
          const bool valid = (ti <= max_pos);
          long long row_base = 0;
          if (sl == 0 && valid) {
            const int pg = p2 ? (ti >> pshift) : (ti / d.page);
            const int rem = p2 ? (ti & pmask) : (ti % d.page);
            const int page_id = page_of(bt[pg]);
            row_base = static_cast<long long>(page_id * d.page + rem) * static_cast<long long>(sstep);
          }
          row_base = __shfl_sync(0xffffffffu, row_base, sg * 8);
          const __half* src = p.v_as<const __half>() + base_off + (valid ? (static_cast<int64_t>(row_base) + sl * 8) : 0);
#pragma unroll
          for (int u = 0; u < 4; ++u) {
            const int col = u * 64 + sl * 8;
            cp_async_cg_16(sm.kv + sw256_e(tok_local, col), src + 64 * u, valid);
          }
        }
        cp_async_commit();
      } else {
        stage_kv(c0, true);
      }
    } else if constexpr (KvTypes<KM>::v_is_int8) {
      if (!has_ram) {
        int8_t* raw_c = reinterpret_cast<int8_t*>(sm.kv);
        __half* raw_s = reinterpret_cast<__half*>(reinterpret_cast<uint8_t*>(sm.kv) + 8192);
        const int8_t* base_c = p.v_as<const int8_t>();
        const __half* base_s = p.v_scale;
#pragma unroll
        for (int pass = 0; pass < 2; ++pass) {
          const int tok_local = pass * 16 + w * 4 + sg;
          const int ti = c0 + tok_local;
          const bool valid = (ti <= max_pos);
          long long row_base = 0;
          if (sl == 0 && valid) {
            const int pg = p2 ? (ti >> pshift) : (ti / d.page);
            const int rem = p2 ? (ti & pmask) : (ti % d.page);
            const int page_id = page_of(bt[pg]);
            row_base = static_cast<long long>(page_id * d.page + rem) * static_cast<long long>(sstep);
          }
          row_base = __shfl_sync(0xffffffffu, row_base, sg * 8);
          const int64_t e_row = base_off + (valid ? static_cast<int64_t>(row_base) : 0);
          cp_async_cg_16(raw_c + tok_local * 256 + sl * 16, base_c + e_row + sl * 16, valid);
          cp_async_cg_16(raw_c + tok_local * 256 + 128 + sl * 16, base_c + e_row + 128 + sl * 16, valid);
          if (sl == 0) cp_async_ca_8(raw_s + tok_local * 4, base_s + (e_row >> 6), valid);
        }
        cp_async_commit();
      } else {
        stage_kv(c0, true);
      }
    } else {
      stage_kv(c0, true);
    }

    // 4. 100% In-Register Causal Online Softmax + Direct Register P-Packing (0 SMEM roundtrip!)
    float mx0 = -INFINITY, mx1 = -INFINITY;
#pragma unroll
    for (int n8 = 0; n8 < 4; ++n8) {
      const int k_pos = c0 + n8 * 8 + 2 * t_m;
      if constexpr (HILO) {
        Sh[n8][0] += Sl[n8][0]; Sh[n8][1] += Sl[n8][1];
        Sh[n8][2] += Sl[n8][2]; Sh[n8][3] += Sl[n8][3];
      }
      Sh[n8][0] = (k_pos <= pos0) ? (Sh[n8][0] * qd0) : -INFINITY;
      Sh[n8][1] = (k_pos + 1 <= pos0) ? (Sh[n8][1] * qd0) : -INFINITY;
      Sh[n8][2] = (k_pos <= pos1) ? (Sh[n8][2] * qd1) : -INFINITY;
      Sh[n8][3] = (k_pos + 1 <= pos1) ? (Sh[n8][3] * qd1) : -INFINITY;
      mx0 = fmaxf(mx0, fmaxf(Sh[n8][0], Sh[n8][1]));
      mx1 = fmaxf(mx1, fmaxf(Sh[n8][2], Sh[n8][3]));
    }
    mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffffu, mx0, 1));
    mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffffu, mx0, 2));
    mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffffu, mx1, 1));
    mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffffu, mx1, 2));

    const float m_new0 = fmaxf(m0, mx0);
    const float m_new1 = fmaxf(m1, mx1);
    const float alpha0 = (m0 == -INFINITY) ? 0.f : exp2f(m0 - m_new0);
    const float alpha1 = (m1 == -INFINITY) ? 0.f : exp2f(m1 - m_new1);
    m0 = m_new0;
    m1 = m_new1;

#pragma unroll
    for (int nt = 0; nt < 32; ++nt) {
      O[nt][0] *= alpha0; O[nt][1] *= alpha0;
      O[nt][2] *= alpha1; O[nt][3] *= alpha1;
    }

    float sum0 = 0.f, sum1 = 0.f;
    uint32_t ph[2][4];  // [ks=0..1][a0..a3]
    uint32_t pl[2][4];
#pragma unroll
    for (int ks = 0; ks < 2; ++ks) {
      const int n0 = 2 * ks;
      const int n1 = n0 + 1;
      const float p00 = (Sh[n0][0] == -INFINITY) ? 0.f : exp2f(Sh[n0][0] - m0);
      const float p01 = (Sh[n0][1] == -INFINITY) ? 0.f : exp2f(Sh[n0][1] - m0);
      const float p02 = (Sh[n0][2] == -INFINITY) ? 0.f : exp2f(Sh[n0][2] - m1);
      const float p03 = (Sh[n0][3] == -INFINITY) ? 0.f : exp2f(Sh[n0][3] - m1);
      const float p10 = (Sh[n1][0] == -INFINITY) ? 0.f : exp2f(Sh[n1][0] - m0);
      const float p11 = (Sh[n1][1] == -INFINITY) ? 0.f : exp2f(Sh[n1][1] - m0);
      const float p12 = (Sh[n1][2] == -INFINITY) ? 0.f : exp2f(Sh[n1][2] - m1);
      const float p13 = (Sh[n1][3] == -INFINITY) ? 0.f : exp2f(Sh[n1][3] - m1);
      sum0 += (p00 + p01) + (p10 + p11);
      sum1 += (p02 + p03) + (p12 + p13);
      const __half2 h0 = __floats2half2_rn(p00 * 16384.f, p01 * 16384.f);
      const __half2 h1 = __floats2half2_rn(p02 * 16384.f, p03 * 16384.f);
      const __half2 h2 = __floats2half2_rn(p10 * 16384.f, p11 * 16384.f);
      const __half2 h3 = __floats2half2_rn(p12 * 16384.f, p13 * 16384.f);
      ph[ks][0] = pf_gch6_h2u(h0);
      ph[ks][1] = pf_gch6_h2u(h1);
      ph[ks][2] = pf_gch6_h2u(h2);
      ph[ks][3] = pf_gch6_h2u(h3);
      if constexpr (HILO) {
        const float2 f0 = __half22float2(h0), f1 = __half22float2(h1);
        const float2 f2 = __half22float2(h2), f3 = __half22float2(h3);
        pl[ks][0] = pf_gch6_h2u(__floats2half2_rn(p00 * 16384.f - f0.x, p01 * 16384.f - f0.y));
        pl[ks][1] = pf_gch6_h2u(__floats2half2_rn(p02 * 16384.f - f1.x, p03 * 16384.f - f1.y));
        pl[ks][2] = pf_gch6_h2u(__floats2half2_rn(p10 * 16384.f - f2.x, p11 * 16384.f - f2.y));
        pl[ks][3] = pf_gch6_h2u(__floats2half2_rn(p12 * 16384.f - f3.x, p13 * 16384.f - f3.y));
      }
    }
    sum0 += __shfl_xor_sync(0xffffffffu, sum0, 1);
    sum0 += __shfl_xor_sync(0xffffffffu, sum0, 2);
    sum1 += __shfl_xor_sync(0xffffffffu, sum1, 1);
    sum1 += __shfl_xor_sync(0xffffffffu, sum1, 2);
    l0 = fmaf(l0, alpha0, sum0);
    l1 = fmaf(l1, alpha1, sum1);

    if constexpr (!KvTypes<KM>::v_is_quantized) {
      if (!has_ram) cp_async_wait<0>();
      __syncthreads();
    } else if constexpr (KvTypes<KM>::v_is_int8) {
      if (!has_ram) {
        cp_async_wait<0>();
        __syncthreads();
        unpack_i8_32_128t(sm.kv, w, sg, sl);
      } else {
        __syncthreads();
      }
    } else {
      __syncthreads();
    }  // V[32][256] ready in sm.kv

    // 5. O += P * V via hardware ldmatrix.x4.trans directly on row-major V
#pragma unroll
    for (int ks = 0; ks < 2; ++ks) {
      const int k0 = ks * 16;
#pragma unroll
      for (int np = 0; np < 16; ++np) {
        uint32_t b0, b1, b2, b3;
        ldmatrix_x4_trans(b0, b1, b2, b3, sm.kv + sw256_e(k0 + v_r_in, np * 16 + v_c8));
        mma_m16n8k16_acc(O[2 * np + 0], ph[ks][0], ph[ks][1], ph[ks][2], ph[ks][3], b0, b1);
        mma_m16n8k16_acc(O[2 * np + 1], ph[ks][0], ph[ks][1], ph[ks][2], ph[ks][3], b2, b3);
        if constexpr (HILO) {
          mma_m16n8k16_acc(O[2 * np + 0], pl[ks][0], pl[ks][1], pl[ks][2], pl[ks][3], b0, b1);
          mma_m16n8k16_acc(O[2 * np + 1], pl[ks][0], pl[ks][1], pl[ks][2], pl[ks][3], b2, b3);
        }
      }
    }
    __syncthreads();  // done reading V before next chunk writes K
  }

  // Epilogue: normalize (including 1/16384 P-scale) and apply sigmoid output gate
  const int r_out0 = r0 + row0_blk;
  const int r_out1 = r0 + row1_blk;
  if (r_out0 < n_rows) {
    const float inv0 = (l0 > 0.f) ? (1.f / (l0 * 16384.f)) : 0.f;
    const float* gate = qg + static_cast<int64_t>(r_out0) * d.q_heads * HD * 2 + static_cast<int64_t>(h) * 2 * HD + HD;
    float* out = att + static_cast<int64_t>(r_out0) * d.q_heads * HD + static_cast<int64_t>(h) * HD;
#pragma unroll
    for (int nt = 0; nt < 32; ++nt) {
      const int dd = nt * 8 + 2 * t_m;
      out[dd] = O[nt][0] * inv0 * sigmoid_f(gate[dd]);
      out[dd + 1] = O[nt][1] * inv0 * sigmoid_f(gate[dd + 1]);
    }
  }
  if (r_out1 < n_rows) {
    const float inv1 = (l1 > 0.f) ? (1.f / (l1 * 16384.f)) : 0.f;
    const float* gate = qg + static_cast<int64_t>(r_out1) * d.q_heads * HD * 2 + static_cast<int64_t>(h) * 2 * HD + HD;
    float* out = att + static_cast<int64_t>(r_out1) * d.q_heads * HD + static_cast<int64_t>(h) * HD;
#pragma unroll
    for (int nt = 0; nt < 32; ++nt) {
      const int dd = nt * 8 + 2 * t_m;
      out[dd] = O[nt][2] * inv1 * sigmoid_f(gate[dd]);
      out[dd + 1] = O[nt][3] * inv1 * sigmoid_f(gate[dd + 1]);
    }
  }
#else
  (void)hdr; (void)rows; (void)slots; (void)p; (void)ql; (void)q; (void)qg; (void)d; (void)att;
#endif
}

// =================================================================================================
// 2B. Sparse QSA Prefill Attention (all G in {2, 4, 6, 8, 12}, HD=256, F16 & Int8 KV)
//     Grid: dim3(n_rows, kv_heads), 128 threads (4 warps).
//     Full double-buffered K/V cp.async.cg.16B (100% coalesced 128B loads, 0 scattered loads,
//     0 scalar V transpose via ldmatrix.x4.trans), 1-limb pf_hi (43 KB SMEM -> 2 CTAs/SM sm_86,
//     3 CTAs/SM sm_80) and 2-limb HILO (52 KB SMEM).
// =================================================================================================
template <bool HILO>
struct PfQsaSparseSmem {
  __half qh[16 * 256];      //  8,192 B (sw256)
  __half k[32 * 256];       // 16,384 B (sw256)
  __half v[32 * 256];       // 16,384 B (sw256)
  __half ph[16 * 32];       //  1,024 B (sw32)
  float m_w[4][16];         //    256 B
  float l_w[4][16];         //    256 B
  float mrow[16], lsum[16], alpha[16], qmax[4];  // 208 B
};
template <>
struct PfQsaSparseSmem<true> {
  __half qh[16 * 256];      //  8,192 B (sw256)
  __half ql[16 * 256];      //  8,192 B (sw256)
  __half k[32 * 256];       // 16,384 B (sw256)
  __half v[32 * 256];       // 16,384 B (sw256)
  __half ph[16 * 32];       //  1,024 B (sw32)
  __half pl[16 * 32];       //  1,024 B (sw32)
  float m_w[4][16];         //    256 B
  float l_w[4][16];         //    256 B
  float mrow[16], lsum[16], alpha[16], qmax[4];  // 208 B
};

template <int G, vx::KvMode KM, bool HILO>
__global__ void __launch_bounds__(128, HILO ? 2 : 3) pf_qsa_attn_sparse_ampere_kernel(
    const WindowHeader* __restrict__ hdr, const Row* __restrict__ rows, const RequestSlot* __restrict__ slots,
    Pools p, int ql, const float* __restrict__ q, const float* __restrict__ qg,
    const int32_t* __restrict__ sel, const int32_t* __restrict__ n_sel, int sel_stride,
    Dims d, float* __restrict__ att) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  constexpr int HD = 256, BC = 32;
  const int r = static_cast<int>(blockIdx.x);
  if (r >= hdr->n_rows) return;
  const int j = static_cast<int>(blockIdx.y);
  const int h0 = j * G;
  const int tid = threadIdx.x, lane = tid & 31, w = tid >> 5;
  const int g_m = lane >> 2, t_m = lane & 3;
  const int sg = lane >> 3, sl = lane & 7;

  extern __shared__ __align__(16) unsigned char sm_raw[];
  PfQsaSparseSmem<HILO>& sm = *reinterpret_cast<PfQsaSparseSmem<HILO>*>(sm_raw);

  const RequestSlot rs = slots[rows[r].req];
  const int n = n_sel[r];
  const int32_t* tok = sel + static_cast<int64_t>(r) * sel_stride;
  const int32_t* bt = p.block_table + rs.kv_table + ql * d.max_pages;
  const int64_t base_off = kv_index(d, p, ql, 0, 0, j);
  const int64_t base_off_ram = kv_base_ram(d, p, ql, j);
  const int64_t sstep = static_cast<int64_t>(d.kv_heads) * HD;
  const int pmask = d.page - 1;
  const bool p2 = (d.page > 0) && ((d.page & pmask) == 0);
  const int pshift = p2 ? (__ffs(d.page) - 1) : 0;

  const bool has_ram = (p.k_ram != nullptr);
  auto issue_load_kv = [&](int c0, __half* dst, bool is_v) {
    const bool cur_i8 = is_v ? KvTypes<KM>::v_is_int8 : KvTypes<KM>::k_is_int8;
    const bool cur_q4 = is_v ? KvTypes<KM>::v_is_q4 : KvTypes<KM>::k_is_q4;
    if (cur_i8 && !has_ram) {
      int8_t* raw_c = reinterpret_cast<int8_t*>(dst);
      __half* raw_s = reinterpret_cast<__half*>(reinterpret_cast<uint8_t*>(dst) + 8192);
      const int8_t* base_c = is_v ? p.v_as<const int8_t>() : p.k_as<const int8_t>();
      const __half* base_s = is_v ? p.v_scale : p.k_scale;
#pragma unroll
      for (int pass = 0; pass < 2; ++pass) {
        const int tok_local = pass * 16 + w * 4 + sg;
        const int ci = c0 + tok_local;
        const bool valid = (ci < n);
        long long row_base = 0;
        if (sl == 0 && valid) {
          const int ti = tok[ci];
          const int pg = p2 ? (ti >> pshift) : (ti / d.page);
          const int rem = p2 ? (ti & pmask) : (ti % d.page);
          const int page_id = page_of(bt[pg]);
          row_base = static_cast<long long>(page_id * d.page + rem) * static_cast<long long>(sstep);
        }
        row_base = __shfl_sync(0xffffffffu, row_base, sg * 8);
        const int64_t e_row = base_off + (valid ? static_cast<int64_t>(row_base) : 0);
        cp_async_cg_16(raw_c + tok_local * 256 + sl * 16, base_c + e_row + sl * 16, valid);
        cp_async_cg_16(raw_c + tok_local * 256 + 128 + sl * 16, base_c + e_row + 128 + sl * 16, valid);
        if (sl == 0) cp_async_ca_8(raw_s + tok_local * 4, base_s + (e_row >> 6), valid);
      }
      cp_async_commit();
      return;
    }
#pragma unroll
    for (int pass = 0; pass < 2; ++pass) {
      const int tok_local = pass * 16 + w * 4 + sg;
      const int ci = c0 + tok_local;
      const bool valid = (ci < n);
      long long row_base = 0;
      if (sl == 0 && valid) {
        const int ti = tok[ci];
        const int pg = p2 ? (ti >> pshift) : (ti / d.page);
        const int rem = p2 ? (ti & pmask) : (ti % d.page);
        const int page_id = page_of(bt[pg]);
        const bool rm = has_ram && p.is_ram_page(page_id);
        const int tier_pid = rm ? (page_id - static_cast<int>(p.vram_pages_stride())) : page_id;
        const long long rb = static_cast<long long>(tier_pid * d.page + rem) * static_cast<long long>(sstep);
        row_base = rm ? ~rb : rb;
      }
      row_base = __shfl_sync(0xffffffffu, row_base, sg * 8);
      const bool is_ram = has_ram && (row_base < 0);
      const int64_t rb_dec = is_ram ? static_cast<int64_t>(~row_base) : static_cast<int64_t>(row_base);
      const int64_t bo = is_ram ? base_off_ram : base_off;
      if (cur_i8) {
        const int64_t e0 = bo + rb_dec + sl * 8;
        const int8_t* src = is_v ? p.v_tier_as<const int8_t>(is_ram) : p.k_tier_as<const int8_t>(is_ram);
        const __half* sc = is_v ? p.v_scale_tier(is_ram) : p.k_scale_tier(is_ram);
#pragma unroll
        for (int u = 0; u < 4; ++u) {
          const int col = u * 64 + sl * 8;
          const uint4 val = valid ? kvq8_half8(src, sc, e0 + 64 * u) : make_uint4(0u, 0u, 0u, 0u);
          *reinterpret_cast<uint4*>(dst + sw256_e(tok_local, col)) = val;
        }
      } else if (cur_q4) {
        const int64_t e0 = bo + rb_dec + sl * 8;
        const uint8_t* src = is_v ? p.v_tier_as<const uint8_t>(is_ram) : p.k_tier_as<const uint8_t>(is_ram);
        const uint8_t* sc = is_v ? p.v_scale_u8_tier(is_ram) : p.k_scale_u8_tier(is_ram);
#pragma unroll
        for (int u = 0; u < 4; ++u) {
          const int col = u * 64 + sl * 8;
          const uint4 val = valid ? kvq4_half8(src, sc, e0 + 64 * u) : make_uint4(0u, 0u, 0u, 0u);
          *reinterpret_cast<uint4*>(dst + sw256_e(tok_local, col)) = val;
        }
      } else {
        const __half* base_h = is_v ? p.v_tier_as<const __half>(is_ram) : p.k_tier_as<const __half>(is_ram);
        const __half* src = base_h + bo + (valid ? (rb_dec + sl * 8) : 0);
        if (has_ram) {
#pragma unroll
          for (int u = 0; u < 4; ++u) {
            const int col = u * 64 + sl * 8;
            const uint4 val = valid ? *reinterpret_cast<const uint4*>(src + 64 * u) : make_uint4(0u, 0u, 0u, 0u);
            *reinterpret_cast<uint4*>(dst + sw256_e(tok_local, col)) = val;
          }
        } else {
#pragma unroll
          for (int u = 0; u < 4; ++u) {
            const int col = u * 64 + sl * 8;
            cp_async_cg_16(dst + sw256_e(tok_local, col), src + 64 * u, valid);
          }
        }
      }
    }
    if (((!is_v && !KvTypes<KM>::k_is_quantized) || (is_v && !KvTypes<KM>::v_is_quantized)) && !has_ram) cp_async_commit();
  };

  // Prefetch chunk 0 K while staging Q
  if (n > 0) issue_load_kv(0, sm.k, false);

  const float* qr = q + static_cast<int64_t>(r) * d.q_heads * HD + static_cast<int64_t>(h0) * HD;
  float qm = 0.f;
  for (int i = tid; i < G * HD; i += 128) qm = fmaxf(qm, fabsf(qr[i]));
  qm = warp_max_pos_f32(qm);
  if (lane == 0) sm.qmax[w] = qm;
  if (tid < 16) sm.mrow[tid] = -INFINITY, sm.lsum[tid] = 0.f;
  __syncthreads();
  qm = fmaxf(fmaxf(sm.qmax[0], sm.qmax[1]), fmaxf(sm.qmax[2], sm.qmax[3]));
  const float scale_log2 = 1.4426950408889634f / sqrtf(static_cast<float>(HD));
  int qe = 0, shift = 0;
  if (qm > 0.f && isfinite(qm)) {
    frexpf(qm, &qe);
    shift = min(100, max(-114, 14 - qe));
  }
  const float qup = ldexpf(1.f, shift), qdown = ldexpf(scale_log2, -shift);

  // Stage Q[16][256] (rows >= G padded with 0) into sw256 SMEM (128 threads x 4 rows/iter = 512 x 8 halves)
  for (int idx = tid; idx < 16 * 32; idx += 128) {
    const int hh = idx >> 5;
    const int col = (idx & 31) << 3;
    const int sw = sw256_e(hh, col);
    if (hh < G) {
      const float* rp = qr + static_cast<int64_t>(hh) * HD + col;
      const float4 v0 = *reinterpret_cast<const float4*>(rp);
      const float4 v1 = *reinterpret_cast<const float4*>(rp + 4);
      const __half2 h0_ = __floats2half2_rn(v0.x * qup, v0.y * qup);
      const __half2 h1_ = __floats2half2_rn(v0.z * qup, v0.w * qup);
      const __half2 h2_ = __floats2half2_rn(v1.x * qup, v1.y * qup);
      const __half2 h3_ = __floats2half2_rn(v1.z * qup, v1.w * qup);
      *reinterpret_cast<uint4*>(sm.qh + sw) = make_uint4(
          pf_gch6_h2u(h0_), pf_gch6_h2u(h1_), pf_gch6_h2u(h2_), pf_gch6_h2u(h3_));
      if constexpr (HILO) {
        const float2 f0 = __half22float2(h0_), f1 = __half22float2(h1_);
        const float2 f2 = __half22float2(h2_), f3 = __half22float2(h3_);
        *reinterpret_cast<uint4*>(sm.ql + sw) = make_uint4(
            pf_gch6_h2u(__floats2half2_rn(v0.x * qup - f0.x, v0.y * qup - f0.y)),
            pf_gch6_h2u(__floats2half2_rn(v0.z * qup - f1.x, v0.w * qup - f1.y)),
            pf_gch6_h2u(__floats2half2_rn(v1.x * qup - f2.x, v1.y * qup - f2.y)),
            pf_gch6_h2u(__floats2half2_rn(v1.z * qup - f3.x, v1.w * qup - f3.y)));
      }
    } else {
      *reinterpret_cast<uint4*>(sm.qh + sw) = make_uint4(0u, 0u, 0u, 0u);
      if constexpr (HILO) *reinterpret_cast<uint4*>(sm.ql + sw) = make_uint4(0u, 0u, 0u, 0u);
    }
  }

  // Each warp owns 64 output dims (8 n8 tiles = 32 FP32 acc regs/thread)
  float O[8][4];
#pragma unroll
  for (int nt = 0; nt < 8; ++nt)
#pragma unroll
    for (int e = 0; e < 4; ++e) O[nt][e] = 0.f;

  const int a_row = lane & 15;
  const int a_c8 = (lane >> 4) * 8;
  const int v_r_in = lane & 15;
  const int v_c8 = (lane >> 4) * 8;

  for (int c0 = 0; c0 < n; c0 += BC) {
    const int nh = min(BC, n - c0);
    if constexpr (!KvTypes<KM>::k_is_quantized) {
      if (!has_ram) cp_async_wait<0>();
      __syncthreads();
    } else if constexpr (KvTypes<KM>::k_is_int8) {
      if (!has_ram) {
        cp_async_wait<0>();
        __syncthreads();
        unpack_i8_32_128t(sm.k, w, sg, sl);
      } else {
        __syncthreads();
      }
    } else {
      __syncthreads();
    }  // K[c0] ready & previous P*V done with V

    // Prefetch V[c0] in background while computing Q*K^T + softmax
    issue_load_kv(c0, sm.v, true);

    // 1. Q * K^T: warp w owns 8 KV cols [w*8 .. w*8+7] across all 16 heads (0 cross-warp K-reduction!)
    float sh[4] = {0.f, 0.f, 0.f, 0.f};
    float sl_acc[4] = {0.f, 0.f, 0.f, 0.f};
    const int k_row = w * 8 + g_m;
#pragma unroll
    for (int ks = 0; ks < HD / 16; ++ks) {
      const int k0 = ks * 16;
      uint32_t ah0, ah1, ah2, ah3;
      ldmatrix_x4(ah0, ah1, ah2, ah3, sm.qh + sw256_e(a_row, k0 + a_c8));
      const uint32_t b0 = *reinterpret_cast<const uint32_t*>(sm.k + sw256_e(k_row, k0 + 2 * t_m));
      const uint32_t b1 = *reinterpret_cast<const uint32_t*>(sm.k + sw256_e(k_row, k0 + 8 + 2 * t_m));
      mma_m16n8k16_acc(sh, ah0, ah1, ah2, ah3, b0, b1);
      if constexpr (HILO) {
        uint32_t al0, al1, al2, al3;
        ldmatrix_x4(al0, al1, al2, al3, sm.ql + sw256_e(a_row, k0 + a_c8));
        mma_m16n8k16_acc(sl_acc, al0, al1, al2, al3, b0, b1);
      }
    }
    if constexpr (HILO) {
      sh[0] += sl_acc[0]; sh[1] += sl_acc[1]; sh[2] += sl_acc[2]; sh[3] += sl_acc[3];
    }
    const int col_w = w * 8 + 2 * t_m;
    const float s00 = (g_m < G && col_w < nh) ? sh[0] * qdown : -INFINITY;
    const float s01 = (g_m < G && col_w + 1 < nh) ? sh[1] * qdown : -INFINITY;
    const float s10 = (g_m + 8 < G && col_w < nh) ? sh[2] * qdown : -INFINITY;
    const float s11 = (g_m + 8 < G && col_w + 1 < nh) ? sh[3] * qdown : -INFINITY;
    float mx0 = fmaxf(s00, s01), mx1 = fmaxf(s10, s11);
    mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffffu, mx0, 1));
    mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffffu, mx0, 2));
    mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffffu, mx1, 1));
    mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffffu, mx1, 2));
    if (t_m == 0) {
      sm.m_w[w][g_m] = mx0;
      sm.m_w[w][g_m + 8] = mx1;
    }
    __syncthreads();

    // Global chunk max + exp2 + P_h (and P_l) write to sw32 SMEM
    const float m_old0 = sm.mrow[g_m];
    const float m_old1 = sm.mrow[g_m + 8];
    const float m_c0 = fmaxf(fmaxf(sm.m_w[0][g_m], sm.m_w[1][g_m]), fmaxf(sm.m_w[2][g_m], sm.m_w[3][g_m]));
    const float m_c1 = fmaxf(fmaxf(sm.m_w[0][g_m + 8], sm.m_w[1][g_m + 8]), fmaxf(sm.m_w[2][g_m + 8], sm.m_w[3][g_m + 8]));
    const float m_new0 = fmaxf(m_old0, m_c0);
    const float m_new1 = fmaxf(m_old1, m_c1);

    const float p00 = (s00 == -INFINITY) ? 0.f : exp2f(s00 - m_new0);
    const float p01 = (s01 == -INFINITY) ? 0.f : exp2f(s01 - m_new0);
    const float p10 = (s10 == -INFINITY) ? 0.f : exp2f(s10 - m_new1);
    const float p11 = (s11 == -INFINITY) ? 0.f : exp2f(s11 - m_new1);

    const __half2 h0_ = __floats2half2_rn(p00 * 16384.f, p01 * 16384.f);
    const __half2 h1_ = __floats2half2_rn(p10 * 16384.f, p11 * 16384.f);
    *reinterpret_cast<__half2*>(sm.ph + sw32_e(g_m, col_w)) = h0_;
    *reinterpret_cast<__half2*>(sm.ph + sw32_e(g_m + 8, col_w)) = h1_;
    if constexpr (HILO) {
      const float2 f0 = __half22float2(h0_), f1 = __half22float2(h1_);
      *reinterpret_cast<__half2*>(sm.pl + sw32_e(g_m, col_w)) =
          __floats2half2_rn(p00 * 16384.f - f0.x, p01 * 16384.f - f0.y);
      *reinterpret_cast<__half2*>(sm.pl + sw32_e(g_m + 8, col_w)) =
          __floats2half2_rn(p10 * 16384.f - f1.x, p11 * 16384.f - f1.y);
    }

    float sum0 = p00 + p01, sum1 = p10 + p11;
    sum0 += __shfl_xor_sync(0xffffffffu, sum0, 1);
    sum0 += __shfl_xor_sync(0xffffffffu, sum0, 2);
    sum1 += __shfl_xor_sync(0xffffffffu, sum1, 1);
    sum1 += __shfl_xor_sync(0xffffffffu, sum1, 2);
    if (t_m == 0) {
      sm.l_w[w][g_m] = sum0;
      sm.l_w[w][g_m + 8] = sum1;
    }

    const float a0 = (m_old0 == -INFINITY) ? 0.f : exp2f(m_old0 - m_new0);
    const float a1 = (m_old1 == -INFINITY) ? 0.f : exp2f(m_old1 - m_new1);

    if constexpr (!KvTypes<KM>::v_is_quantized) {
      if (!has_ram) cp_async_wait<0>();
      __syncthreads();
    } else if constexpr (KvTypes<KM>::v_is_int8) {
      if (!has_ram) {
        cp_async_wait<0>();
        __syncthreads();
        unpack_i8_32_128t(sm.v, w, sg, sl);
      } else {
        __syncthreads();
      }
    } else {
      __syncthreads();
    }  // V[c0], sm.ph, sm.l_w all ready; all warps done reading K[c0]

    // Update running mrow, lsum (warp 0 lanes 0..15; consumed next chunk after top __syncthreads())
    if (tid < 16) {
      const float mo = sm.mrow[tid];
      const float mc = fmaxf(fmaxf(sm.m_w[0][tid], sm.m_w[1][tid]), fmaxf(sm.m_w[2][tid], sm.m_w[3][tid]));
      const float mn = fmaxf(mo, mc);
      const float a = (mo == -INFINITY) ? 0.f : exp2f(mo - mn);
      const float stot = (sm.l_w[0][tid] + sm.l_w[1][tid]) + (sm.l_w[2][tid] + sm.l_w[3][tid]);
      sm.lsum[tid] = fmaf(sm.lsum[tid], a, stot);
      sm.mrow[tid] = mn;
    }

    // Prefetch NEXT chunk K[c0+BC] into sm.k in background while computing P*V (no extra sync needed!)
    if (c0 + BC < n) issue_load_kv(c0 + BC, sm.k, false);

#pragma unroll
    for (int nt = 0; nt < 8; ++nt) {
      O[nt][0] *= a0; O[nt][1] *= a0;
      O[nt][2] *= a1; O[nt][3] *= a1;
    }

    // 2. O += P * V: warp w owns 64 output dims [w*64 .. w*64+63] (4 x ldmatrix.x4.trans)
#pragma unroll
    for (int ks = 0; ks < 2; ++ks) {
      const int k0 = ks * 16;
      uint32_t ph0, ph1, ph2, ph3;
      ldmatrix_x4(ph0, ph1, ph2, ph3, sm.ph + sw32_e(a_row, k0 + a_c8));
      uint32_t pl0 = 0u, pl1 = 0u, pl2 = 0u, pl3 = 0u;
      if constexpr (HILO) ldmatrix_x4(pl0, pl1, pl2, pl3, sm.pl + sw32_e(a_row, k0 + a_c8));
#pragma unroll
      for (int np = 0; np < 4; ++np) {
        uint32_t b0, b1, b2, b3;
        ldmatrix_x4_trans(b0, b1, b2, b3, sm.v + sw256_e(k0 + v_r_in, w * 64 + np * 16 + v_c8));
        mma_m16n8k16_acc(O[2 * np + 0], ph0, ph1, ph2, ph3, b0, b1);
        mma_m16n8k16_acc(O[2 * np + 1], ph0, ph1, ph2, ph3, b2, b3);
        if constexpr (HILO) {
          mma_m16n8k16_acc(O[2 * np + 0], pl0, pl1, pl2, pl3, b0, b1);
          mma_m16n8k16_acc(O[2 * np + 1], pl0, pl1, pl2, pl3, b2, b3);
        }
      }
    }
  }

  __syncthreads();
#pragma unroll
  for (int hrow = 0; hrow < 2; ++hrow) {
    const int row = g_m + 8 * hrow;
    if (row >= G) continue;
    const float l = sm.lsum[row];
    const float inv = (l > 0.f) ? (1.f / (l * 16384.f)) : 0.f;
    const int h = h0 + row;
    const float* gate = qg + static_cast<int64_t>(r) * d.q_heads * HD * 2 + static_cast<int64_t>(h) * 2 * HD + HD;
    float* out = att + static_cast<int64_t>(r) * d.q_heads * HD + static_cast<int64_t>(h) * HD;
#pragma unroll
    for (int nt = 0; nt < 8; ++nt) {
      const int dd = w * 64 + nt * 8 + 2 * t_m;
      out[dd] = O[nt][2 * hrow + 0] * inv * sigmoid_f(gate[dd]);
      out[dd + 1] = O[nt][2 * hrow + 1] * inv * sigmoid_f(gate[dd + 1]);
    }
  }
#else
  (void)hdr; (void)rows; (void)slots; (void)p; (void)ql; (void)q; (void)qg;
  (void)sel; (void)n_sel; (void)sel_stride; (void)d; (void)att;
#endif
}

// Track B3: 256-thread (8-warp) BC=64 Sparse QSA Prefill Kernel (!HILO / pf_hi)
// SMEM = 76,960 B (~75.2 KiB -> 2 CTAs/SM = 512 threads/SM on A100 = 2x MLP, half chunks, half O regs, 2 syncs/64 KV)
struct PfQsaSparse64Smem {
  __half qh[16 * 256];      //  8,192 B (sw256)
  __half k[64 * 256];       // 32,768 B (sw256)
  __half v[64 * 256];       // 32,768 B (sw256)
  __half ph[16 * 64];       //  2,048 B (sw64)
  float m_w[8][16];         //    512 B
  float l_w[8][16];         //    512 B
  float mrow[16], lsum[16], qmax[8];  // 160 B
};

template <int G, vx::KvMode KM>
__global__ void __launch_bounds__(256, 2) pf_qsa_attn_sparse_bc64_ampere_kernel(
    const WindowHeader* __restrict__ hdr, const Row* __restrict__ rows, const RequestSlot* __restrict__ slots,
    Pools p, int ql, const float* __restrict__ q, const float* __restrict__ qg,
    const int32_t* __restrict__ sel, const int32_t* __restrict__ n_sel, int sel_stride,
    Dims d, float* __restrict__ att) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  constexpr int HD = 256, BC = 64;
  const int r = static_cast<int>(blockIdx.x);
  if (r >= hdr->n_rows) return;
  const int j = static_cast<int>(blockIdx.y);
  const int h0 = j * G;
  const int tid = threadIdx.x, lane = tid & 31, w = tid >> 5;
  const int g_m = lane >> 2, t_m = lane & 3;
  const int sg = lane >> 3, sl = lane & 7;

  extern __shared__ __align__(16) unsigned char sm_raw[];
  PfQsaSparse64Smem& sm = *reinterpret_cast<PfQsaSparse64Smem*>(sm_raw);

  const RequestSlot rs = slots[rows[r].req];
  const int n = n_sel[r];
  const int32_t* tok = sel + static_cast<int64_t>(r) * sel_stride;
  const int32_t* bt = p.block_table + rs.kv_table + ql * d.max_pages;
  const int64_t base_off = kv_index(d, p, ql, 0, 0, j);
  const int64_t base_off_ram = kv_base_ram(d, p, ql, j);
  const int64_t sstep = static_cast<int64_t>(d.kv_heads) * HD;
  const int pmask = d.page - 1;
  const bool p2 = (d.page > 0) && ((d.page & pmask) == 0);
  const int pshift = p2 ? (__ffs(d.page) - 1) : 0;

  const bool has_ram = (p.k_ram != nullptr);
  auto issue_load_kv = [&](int c0, __half* dst, bool is_v) {
    const bool cur_i8 = is_v ? KvTypes<KM>::v_is_int8 : KvTypes<KM>::k_is_int8;
    const bool cur_q4 = is_v ? KvTypes<KM>::v_is_q4 : KvTypes<KM>::k_is_q4;
    if (cur_i8 && !has_ram) {
      int8_t* raw_c = reinterpret_cast<int8_t*>(dst);
      __half* raw_s = reinterpret_cast<__half*>(reinterpret_cast<uint8_t*>(dst) + 16384);
      const int8_t* base_c = is_v ? p.v_as<const int8_t>() : p.k_as<const int8_t>();
      const __half* base_s = is_v ? p.v_scale : p.k_scale;
#pragma unroll
      for (int pass = 0; pass < 2; ++pass) {
        const int tok_local = pass * 32 + w * 4 + sg;
        const int ci = c0 + tok_local;
        const bool valid = (ci < n);
        long long row_base = 0;
        if (sl == 0 && valid) {
          const int ti = tok[ci];
          const int pg = p2 ? (ti >> pshift) : (ti / d.page);
          const int rem = p2 ? (ti & pmask) : (ti % d.page);
          const int page_id = page_of(bt[pg]);
          row_base = static_cast<long long>(page_id * d.page + rem) * static_cast<long long>(sstep);
        }
        row_base = __shfl_sync(0xffffffffu, row_base, sg * 8);
        const int64_t e_row = base_off + (valid ? static_cast<int64_t>(row_base) : 0);
        cp_async_cg_16(raw_c + tok_local * 256 + sl * 16, base_c + e_row + sl * 16, valid);
        cp_async_cg_16(raw_c + tok_local * 256 + 128 + sl * 16, base_c + e_row + 128 + sl * 16, valid);
        if (sl == 0) cp_async_ca_8(raw_s + tok_local * 4, base_s + (e_row >> 6), valid);
      }
      cp_async_commit();
      return;
    }
#pragma unroll
    for (int pass = 0; pass < 2; ++pass) {
      const int tok_local = pass * 32 + w * 4 + sg;
      const int ci = c0 + tok_local;
      const bool valid = (ci < n);
      long long row_base = 0;
      if (sl == 0 && valid) {
        const int ti = tok[ci];
        const int pg = p2 ? (ti >> pshift) : (ti / d.page);
        const int rem = p2 ? (ti & pmask) : (ti % d.page);
        const int page_id = page_of(bt[pg]);
        const bool rm = has_ram && p.is_ram_page(page_id);
        const int tier_pid = rm ? (page_id - static_cast<int>(p.vram_pages_stride())) : page_id;
        const long long rb = static_cast<long long>(tier_pid * d.page + rem) * static_cast<long long>(sstep);
        row_base = rm ? ~rb : rb;
      }
      row_base = __shfl_sync(0xffffffffu, row_base, sg * 8);
      const bool is_ram = has_ram && (row_base < 0);
      const int64_t rb_dec = is_ram ? static_cast<int64_t>(~row_base) : static_cast<int64_t>(row_base);
      const int64_t bo = is_ram ? base_off_ram : base_off;
      if (cur_i8) {
        const int64_t e0 = bo + rb_dec + sl * 8;
        const int8_t* src = is_v ? p.v_tier_as<const int8_t>(is_ram) : p.k_tier_as<const int8_t>(is_ram);
        const __half* sc = is_v ? p.v_scale_tier(is_ram) : p.k_scale_tier(is_ram);
#pragma unroll
        for (int u = 0; u < 4; ++u) {
          const int col = u * 64 + sl * 8;
          const uint4 val = valid ? kvq8_half8(src, sc, e0 + 64 * u) : make_uint4(0u, 0u, 0u, 0u);
          *reinterpret_cast<uint4*>(dst + sw256_e(tok_local, col)) = val;
        }
      } else if (cur_q4) {
        const int64_t e0 = bo + rb_dec + sl * 8;
        const uint8_t* src = is_v ? p.v_tier_as<const uint8_t>(is_ram) : p.k_tier_as<const uint8_t>(is_ram);
        const uint8_t* sc = is_v ? p.v_scale_u8_tier(is_ram) : p.k_scale_u8_tier(is_ram);
#pragma unroll
        for (int u = 0; u < 4; ++u) {
          const int col = u * 64 + sl * 8;
          const uint4 val = valid ? kvq4_half8(src, sc, e0 + 64 * u) : make_uint4(0u, 0u, 0u, 0u);
          *reinterpret_cast<uint4*>(dst + sw256_e(tok_local, col)) = val;
        }
      } else {
        const __half* base_h = is_v ? p.v_tier_as<const __half>(is_ram) : p.k_tier_as<const __half>(is_ram);
        const __half* src = base_h + bo + (valid ? (rb_dec + sl * 8) : 0);
        if (has_ram) {
#pragma unroll
          for (int u = 0; u < 4; ++u) {
            const int col = u * 64 + sl * 8;
            const uint4 val = valid ? *reinterpret_cast<const uint4*>(src + 64 * u) : make_uint4(0u, 0u, 0u, 0u);
            *reinterpret_cast<uint4*>(dst + sw256_e(tok_local, col)) = val;
          }
        } else {
#pragma unroll
          for (int u = 0; u < 4; ++u) {
            const int col = u * 64 + sl * 8;
            cp_async_cg_16(dst + sw256_e(tok_local, col), src + 64 * u, valid);
          }
        }
      }
    }
    if (((!is_v && !KvTypes<KM>::k_is_quantized) || (is_v && !KvTypes<KM>::v_is_quantized)) && !has_ram) cp_async_commit();
  };

  if (n > 0) issue_load_kv(0, sm.k, false);

  const float* qr = q + static_cast<int64_t>(r) * d.q_heads * HD + static_cast<int64_t>(h0) * HD;
  float qm = 0.f;
  for (int i = tid; i < G * HD; i += 256) qm = fmaxf(qm, fabsf(qr[i]));
  qm = warp_max_pos_f32(qm);
  if (lane == 0) sm.qmax[w] = qm;
  if (tid < 16) sm.mrow[tid] = -INFINITY, sm.lsum[tid] = 0.f;
  __syncthreads();
  qm = fmaxf(fmaxf(fmaxf(sm.qmax[0], sm.qmax[1]), fmaxf(sm.qmax[2], sm.qmax[3])),
             fmaxf(fmaxf(sm.qmax[4], sm.qmax[5]), fmaxf(sm.qmax[6], sm.qmax[7])));
  const float scale_log2 = 1.4426950408889634f / sqrtf(static_cast<float>(HD));
  int qe = 0, shift = 0;
  if (qm > 0.f && isfinite(qm)) {
    frexpf(qm, &qe);
    shift = min(100, max(-114, 14 - qe));
  }
  const float qup = ldexpf(1.f, shift), qdown = ldexpf(scale_log2, -shift);

  for (int idx = tid; idx < 16 * 32; idx += 256) {
    const int hh = idx >> 5;
    const int col = (idx & 31) << 3;
    const int sw = sw256_e(hh, col);
    if (hh < G) {
      const float* rp = qr + static_cast<int64_t>(hh) * HD + col;
      const float4 v0 = *reinterpret_cast<const float4*>(rp);
      const float4 v1 = *reinterpret_cast<const float4*>(rp + 4);
      const __half2 h0_ = __floats2half2_rn(v0.x * qup, v0.y * qup);
      const __half2 h1_ = __floats2half2_rn(v0.z * qup, v0.w * qup);
      const __half2 h2_ = __floats2half2_rn(v1.x * qup, v1.y * qup);
      const __half2 h3_ = __floats2half2_rn(v1.z * qup, v1.w * qup);
      *reinterpret_cast<uint4*>(sm.qh + sw) = make_uint4(
          pf_gch6_h2u(h0_), pf_gch6_h2u(h1_), pf_gch6_h2u(h2_), pf_gch6_h2u(h3_));
    } else {
      *reinterpret_cast<uint4*>(sm.qh + sw) = make_uint4(0u, 0u, 0u, 0u);
    }
  }

  // Each of 8 warps owns 32 output dims (4 n8 tiles = 16 FP32 acc regs/thread)
  float O[4][4];
#pragma unroll
  for (int nt = 0; nt < 4; ++nt)
#pragma unroll
    for (int e = 0; e < 4; ++e) O[nt][e] = 0.f;

  const int a_row = lane & 15;
  const int a_c8 = (lane >> 4) * 8;
  const int v_r_in = lane & 15;
  const int v_c8 = (lane >> 4) * 8;

  for (int c0 = 0; c0 < n; c0 += BC) {
    const int nh = min(BC, n - c0);
    if constexpr (!KvTypes<KM>::k_is_quantized) {
      if (!has_ram) cp_async_wait<0>();
      __syncthreads();
    } else if constexpr (KvTypes<KM>::k_is_int8) {
      if (!has_ram) {
        cp_async_wait<0>();
        __syncthreads();
        unpack_i8_64_256t(sm.k, w, sg, sl);
      } else {
        __syncthreads();
      }
    } else {
      __syncthreads();
    }

    issue_load_kv(c0, sm.v, true);

    float sh[4] = {0.f, 0.f, 0.f, 0.f};
    const int k_row = w * 8 + g_m;
#pragma unroll
    for (int ks = 0; ks < HD / 16; ++ks) {
      const int k0 = ks * 16;
      uint32_t ah0, ah1, ah2, ah3;
      ldmatrix_x4(ah0, ah1, ah2, ah3, sm.qh + sw256_e(a_row, k0 + a_c8));
      const uint32_t b0 = *reinterpret_cast<const uint32_t*>(sm.k + sw256_e(k_row, k0 + 2 * t_m));
      const uint32_t b1 = *reinterpret_cast<const uint32_t*>(sm.k + sw256_e(k_row, k0 + 8 + 2 * t_m));
      mma_m16n8k16_acc(sh, ah0, ah1, ah2, ah3, b0, b1);
    }
    const int col_w = w * 8 + 2 * t_m;
    const float s00 = (g_m < G && col_w < nh) ? sh[0] * qdown : -INFINITY;
    const float s01 = (g_m < G && col_w + 1 < nh) ? sh[1] * qdown : -INFINITY;
    const float s10 = (g_m + 8 < G && col_w < nh) ? sh[2] * qdown : -INFINITY;
    const float s11 = (g_m + 8 < G && col_w + 1 < nh) ? sh[3] * qdown : -INFINITY;
    float mx0 = fmaxf(s00, s01), mx1 = fmaxf(s10, s11);
    mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffffu, mx0, 1));
    mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffffu, mx0, 2));
    mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffffu, mx1, 1));
    mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffffu, mx1, 2));
    if (t_m == 0) {
      sm.m_w[w][g_m] = mx0;
      sm.m_w[w][g_m + 8] = mx1;
    }
    __syncthreads();

    const float m_old0 = sm.mrow[g_m];
    const float m_old1 = sm.mrow[g_m + 8];
    const float m_c0 = fmaxf(fmaxf(fmaxf(sm.m_w[0][g_m], sm.m_w[1][g_m]), fmaxf(sm.m_w[2][g_m], sm.m_w[3][g_m])),
                             fmaxf(fmaxf(sm.m_w[4][g_m], sm.m_w[5][g_m]), fmaxf(sm.m_w[6][g_m], sm.m_w[7][g_m])));
    const float m_c1 = fmaxf(fmaxf(fmaxf(sm.m_w[0][g_m + 8], sm.m_w[1][g_m + 8]), fmaxf(sm.m_w[2][g_m + 8], sm.m_w[3][g_m + 8])),
                             fmaxf(fmaxf(sm.m_w[4][g_m + 8], sm.m_w[5][g_m + 8]), fmaxf(sm.m_w[6][g_m + 8], sm.m_w[7][g_m + 8])));
    const float m_new0 = fmaxf(m_old0, m_c0);
    const float m_new1 = fmaxf(m_old1, m_c1);

    const float p00 = (s00 == -INFINITY) ? 0.f : exp2f(s00 - m_new0);
    const float p01 = (s01 == -INFINITY) ? 0.f : exp2f(s01 - m_new0);
    const float p10 = (s10 == -INFINITY) ? 0.f : exp2f(s10 - m_new1);
    const float p11 = (s11 == -INFINITY) ? 0.f : exp2f(s11 - m_new1);

    *reinterpret_cast<__half2*>(sm.ph + sw64_e(g_m, col_w)) = __floats2half2_rn(p00 * 16384.f, p01 * 16384.f);
    *reinterpret_cast<__half2*>(sm.ph + sw64_e(g_m + 8, col_w)) = __floats2half2_rn(p10 * 16384.f, p11 * 16384.f);

    float sum0 = p00 + p01, sum1 = p10 + p11;
    sum0 += __shfl_xor_sync(0xffffffffu, sum0, 1);
    sum0 += __shfl_xor_sync(0xffffffffu, sum0, 2);
    sum1 += __shfl_xor_sync(0xffffffffu, sum1, 1);
    sum1 += __shfl_xor_sync(0xffffffffu, sum1, 2);
    if (t_m == 0) {
      sm.l_w[w][g_m] = sum0;
      sm.l_w[w][g_m + 8] = sum1;
    }

    const float a0 = (m_old0 == -INFINITY) ? 0.f : exp2f(m_old0 - m_new0);
    const float a1 = (m_old1 == -INFINITY) ? 0.f : exp2f(m_old1 - m_new1);

    if constexpr (!KvTypes<KM>::v_is_quantized) {
      if (!has_ram) cp_async_wait<0>();
      __syncthreads();
    } else if constexpr (KvTypes<KM>::v_is_int8) {
      if (!has_ram) {
        cp_async_wait<0>();
        __syncthreads();
        unpack_i8_64_256t(sm.v, w, sg, sl);
      } else {
        __syncthreads();
      }
    } else {
      __syncthreads();
    }

    if (tid < 16) {
      const float mo = sm.mrow[tid];
      const float mc = fmaxf(fmaxf(fmaxf(sm.m_w[0][tid], sm.m_w[1][tid]), fmaxf(sm.m_w[2][tid], sm.m_w[3][tid])),
                             fmaxf(fmaxf(sm.m_w[4][tid], sm.m_w[5][tid]), fmaxf(sm.m_w[6][tid], sm.m_w[7][tid])));
      const float mn = fmaxf(mo, mc);
      const float a = (mo == -INFINITY) ? 0.f : exp2f(mo - mn);
      const float stot = ((sm.l_w[0][tid] + sm.l_w[1][tid]) + (sm.l_w[2][tid] + sm.l_w[3][tid])) +
                         ((sm.l_w[4][tid] + sm.l_w[5][tid]) + (sm.l_w[6][tid] + sm.l_w[7][tid]));
      sm.lsum[tid] = fmaf(sm.lsum[tid], a, stot);
      sm.mrow[tid] = mn;
    }

    if (c0 + BC < n) issue_load_kv(c0 + BC, sm.k, false);

#pragma unroll
    for (int nt = 0; nt < 4; ++nt) {
      O[nt][0] *= a0; O[nt][1] *= a0;
      O[nt][2] *= a1; O[nt][3] *= a1;
    }

#pragma unroll
    for (int ks = 0; ks < 4; ++ks) {
      const int k0 = ks * 16;
      uint32_t ph0, ph1, ph2, ph3;
      ldmatrix_x4(ph0, ph1, ph2, ph3, sm.ph + sw64_e(a_row, k0 + a_c8));
#pragma unroll
      for (int np = 0; np < 2; ++np) {
        uint32_t b0, b1, b2, b3;
        ldmatrix_x4_trans(b0, b1, b2, b3, sm.v + sw256_e(k0 + v_r_in, w * 32 + np * 16 + v_c8));
        mma_m16n8k16_acc(O[2 * np + 0], ph0, ph1, ph2, ph3, b0, b1);
        mma_m16n8k16_acc(O[2 * np + 1], ph0, ph1, ph2, ph3, b2, b3);
      }
    }
  }

  __syncthreads();
#pragma unroll
  for (int hrow = 0; hrow < 2; ++hrow) {
    const int row = g_m + 8 * hrow;
    if (row >= G) continue;
    const float l = sm.lsum[row];
    const float inv = (l > 0.f) ? (1.f / (l * 16384.f)) : 0.f;
    const int h = h0 + row;
    const float* gate = qg + static_cast<int64_t>(r) * d.q_heads * HD * 2 + static_cast<int64_t>(h) * 2 * HD + HD;
    float* out = att + static_cast<int64_t>(r) * d.q_heads * HD + static_cast<int64_t>(h) * HD;
#pragma unroll
    for (int nt = 0; nt < 4; ++nt) {
      const int dd = w * 32 + nt * 8 + 2 * t_m;
      out[dd] = O[nt][2 * hrow + 0] * inv * sigmoid_f(gate[dd]);
      out[dd + 1] = O[nt][2 * hrow + 1] * inv * sigmoid_f(gate[dd + 1]);
    }
  }
#else
  (void)hdr; (void)rows; (void)slots; (void)p; (void)ql; (void)q; (void)qg;
  (void)sel; (void)n_sel; (void)sel_stride; (void)d; (void)att;
#endif
}

inline void ensure_qsa_ampere_smem_attrs(int optin_smem) {
  auto set_smem = [&](const void* fn, size_t bytes) {
    (void)cudaFuncSetAttribute(fn, cudaFuncAttributePreferredSharedMemoryCarveout, cudaSharedmemCarveoutMaxShared);
    if (bytes > 48ull * 1024ull && optin_smem >= static_cast<int>(bytes)) {
      (void)cudaFuncSetAttribute(fn, cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(bytes));
    }
    (void)cudaGetLastError();
  };
  set_smem(reinterpret_cast<const void*>(&pf_qsa_attn_fa2_dense_ampere_kernel<vx::KvMode::F16, false>), sizeof(PfFa2DenseSmem<false>));
  set_smem(reinterpret_cast<const void*>(&pf_qsa_attn_fa2_dense_ampere_kernel<vx::KvMode::F16, true>), sizeof(PfFa2DenseSmem<true>));
  set_smem(reinterpret_cast<const void*>(&pf_qsa_attn_fa2_dense_ampere_kernel<vx::KvMode::Int8, false>), sizeof(PfFa2DenseSmem<false>));
  set_smem(reinterpret_cast<const void*>(&pf_qsa_attn_fa2_dense_ampere_kernel<vx::KvMode::Int8, true>), sizeof(PfFa2DenseSmem<true>));
  set_smem(reinterpret_cast<const void*>(&pf_qsa_attn_fa2_dense_ampere_kernel<vx::KvMode::Q4, false>), sizeof(PfFa2DenseSmem<false>));
  set_smem(reinterpret_cast<const void*>(&pf_qsa_attn_fa2_dense_ampere_kernel<vx::KvMode::Q4, true>), sizeof(PfFa2DenseSmem<true>));
  set_smem(reinterpret_cast<const void*>(&pf_qsa_attn_fa2_dense_ampere_kernel<vx::KvMode::K16V8, false>), sizeof(PfFa2DenseSmem<false>));
  set_smem(reinterpret_cast<const void*>(&pf_qsa_attn_fa2_dense_ampere_kernel<vx::KvMode::K16V8, true>), sizeof(PfFa2DenseSmem<true>));
  set_smem(reinterpret_cast<const void*>(&pf_qsa_attn_fa2_dense_ampere_kernel<vx::KvMode::K8V4, false>), sizeof(PfFa2DenseSmem<false>));
  set_smem(reinterpret_cast<const void*>(&pf_qsa_attn_fa2_dense_ampere_kernel<vx::KvMode::K8V4, true>), sizeof(PfFa2DenseSmem<true>));
#define X_QSA_SP(G_)                                                                                                 \
  set_smem(reinterpret_cast<const void*>(&pf_qsa_attn_sparse_ampere_kernel<G_, vx::KvMode::F16, false>),             \
           sizeof(PfQsaSparseSmem<false>));                                                                          \
  set_smem(reinterpret_cast<const void*>(&pf_qsa_attn_sparse_ampere_kernel<G_, vx::KvMode::Int8, false>),            \
           sizeof(PfQsaSparseSmem<false>));                                                                          \
  set_smem(reinterpret_cast<const void*>(&pf_qsa_attn_sparse_ampere_kernel<G_, vx::KvMode::Q4, false>),              \
           sizeof(PfQsaSparseSmem<false>));                                                                          \
  set_smem(reinterpret_cast<const void*>(&pf_qsa_attn_sparse_ampere_kernel<G_, vx::KvMode::K16V8, false>),           \
           sizeof(PfQsaSparseSmem<false>));                                                                          \
  set_smem(reinterpret_cast<const void*>(&pf_qsa_attn_sparse_ampere_kernel<G_, vx::KvMode::K8V4, false>),            \
           sizeof(PfQsaSparseSmem<false>));                                                                          \
  set_smem(reinterpret_cast<const void*>(&pf_qsa_attn_sparse_ampere_kernel<G_, vx::KvMode::F16, true>),              \
           sizeof(PfQsaSparseSmem<true>));                                                                           \
  set_smem(reinterpret_cast<const void*>(&pf_qsa_attn_sparse_ampere_kernel<G_, vx::KvMode::Int8, true>),             \
           sizeof(PfQsaSparseSmem<true>));                                                                           \
  set_smem(reinterpret_cast<const void*>(&pf_qsa_attn_sparse_ampere_kernel<G_, vx::KvMode::Q4, true>),               \
           sizeof(PfQsaSparseSmem<true>));                                                                           \
  set_smem(reinterpret_cast<const void*>(&pf_qsa_attn_sparse_ampere_kernel<G_, vx::KvMode::K16V8, true>),            \
           sizeof(PfQsaSparseSmem<true>));                                                                           \
  set_smem(reinterpret_cast<const void*>(&pf_qsa_attn_sparse_ampere_kernel<G_, vx::KvMode::K8V4, true>),             \
           sizeof(PfQsaSparseSmem<true>));                                                                           \
  set_smem(reinterpret_cast<const void*>(&pf_qsa_attn_sparse_bc64_ampere_kernel<G_, vx::KvMode::F16>),               \
           sizeof(PfQsaSparse64Smem));                                                                               \
  set_smem(reinterpret_cast<const void*>(&pf_qsa_attn_sparse_bc64_ampere_kernel<G_, vx::KvMode::Int8>),              \
           sizeof(PfQsaSparse64Smem));                                                                               \
  set_smem(reinterpret_cast<const void*>(&pf_qsa_attn_sparse_bc64_ampere_kernel<G_, vx::KvMode::Q4>),                \
           sizeof(PfQsaSparse64Smem));                                                                               \
  set_smem(reinterpret_cast<const void*>(&pf_qsa_attn_sparse_bc64_ampere_kernel<G_, vx::KvMode::K16V8>),             \
           sizeof(PfQsaSparse64Smem));                                                                               \
  set_smem(reinterpret_cast<const void*>(&pf_qsa_attn_sparse_bc64_ampere_kernel<G_, vx::KvMode::K8V4>),              \
           sizeof(PfQsaSparse64Smem));
  X_QSA_SP(2) X_QSA_SP(4) X_QSA_SP(6) X_QSA_SP(8) X_QSA_SP(12)
#undef X_QSA_SP
}

inline bool try_launch_qsa_ampere(int cc_major, int optin_smem, bool is_dense_causal, int n_rows, cudaStream_t s,
                                  const exec::WindowHeader* hdr, const exec::Row* rows,
                                  const exec::RequestSlot* slots, Pools p, int ql, const float* q, const float* qg,
                                  const int32_t* sel, const int32_t* n_sel, int sel_stride, Dims d, float* att,
                                  bool hilo) {
  if (!pf_ampere_qsa_enabled() || cc_major < 8 || d.hd != 256 || n_rows <= 0) return false;
  if (p.kv_mode != vx::KvMode::F16 && p.kv_mode != vx::KvMode::Int8 && p.kv_mode != vx::KvMode::Q4 &&
      p.kv_mode != vx::KvMode::K16V8 && p.kv_mode != vx::KvMode::K8V4) return false;
  if (d.kv_heads <= 0 || (d.q_heads % d.kv_heads) != 0) return false;
  const int G = d.q_heads / d.kv_heads;
  if (G != 2 && G != 4 && G != 6 && G != 8 && G != 12) return false;
  if (!compiled_ampere_pf_ops_sm80()) return false;

  int dev = 0;
  if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) dev = 0;
  static std::atomic<int> s_attr_init[64] = {};
  if (s_attr_init[dev].exchange(1, std::memory_order_relaxed) == 0) {
    ensure_qsa_ampere_smem_attrs(optin_smem);
  }

  // Dense causal FlashAttention-2 (Br=64, Bc=32) when all rows attend to 0..pos (bk.nb <= ix_top_blocks).
  // NEVER fall through to the sparse kernel when is_dense_causal is true (sel/n_sel may not be populated yet).
  const size_t fa2_smem = hilo ? sizeof(PfFa2DenseSmem<true>) : sizeof(PfFa2DenseSmem<false>);
  if (is_dense_causal) {
    if (n_rows < 16 || optin_smem < static_cast<int>(fa2_smem)) return false;
    const dim3 g_fa2(static_cast<unsigned>((n_rows + 63) / 64), static_cast<unsigned>(d.q_heads));
    if (p.kv_mode == vx::KvMode::F16) {
      if (hilo)
        pf_qsa_attn_fa2_dense_ampere_kernel<vx::KvMode::F16, true><<<g_fa2, 128, fa2_smem, s>>>(
            hdr, rows, slots, p, ql, q, qg, d, att, n_rows);
      else
        pf_qsa_attn_fa2_dense_ampere_kernel<vx::KvMode::F16, false><<<g_fa2, 128, fa2_smem, s>>>(
            hdr, rows, slots, p, ql, q, qg, d, att, n_rows);
    } else if (p.kv_mode == vx::KvMode::Int8) {
      if (hilo)
        pf_qsa_attn_fa2_dense_ampere_kernel<vx::KvMode::Int8, true><<<g_fa2, 128, fa2_smem, s>>>(
            hdr, rows, slots, p, ql, q, qg, d, att, n_rows);
      else
        pf_qsa_attn_fa2_dense_ampere_kernel<vx::KvMode::Int8, false><<<g_fa2, 128, fa2_smem, s>>>(
            hdr, rows, slots, p, ql, q, qg, d, att, n_rows);
    } else if (p.kv_mode == vx::KvMode::K16V8) {
      if (hilo)
        pf_qsa_attn_fa2_dense_ampere_kernel<vx::KvMode::K16V8, true><<<g_fa2, 128, fa2_smem, s>>>(
            hdr, rows, slots, p, ql, q, qg, d, att, n_rows);
      else
        pf_qsa_attn_fa2_dense_ampere_kernel<vx::KvMode::K16V8, false><<<g_fa2, 128, fa2_smem, s>>>(
            hdr, rows, slots, p, ql, q, qg, d, att, n_rows);
    } else if (p.kv_mode == vx::KvMode::K8V4) {
      if (hilo)
        pf_qsa_attn_fa2_dense_ampere_kernel<vx::KvMode::K8V4, true><<<g_fa2, 128, fa2_smem, s>>>(
            hdr, rows, slots, p, ql, q, qg, d, att, n_rows);
      else
        pf_qsa_attn_fa2_dense_ampere_kernel<vx::KvMode::K8V4, false><<<g_fa2, 128, fa2_smem, s>>>(
            hdr, rows, slots, p, ql, q, qg, d, att, n_rows);
    } else {
      if (hilo)
        pf_qsa_attn_fa2_dense_ampere_kernel<vx::KvMode::Q4, true><<<g_fa2, 128, fa2_smem, s>>>(
            hdr, rows, slots, p, ql, q, qg, d, att, n_rows);
      else
        pf_qsa_attn_fa2_dense_ampere_kernel<vx::KvMode::Q4, false><<<g_fa2, 128, fa2_smem, s>>>(
            hdr, rows, slots, p, ql, q, qg, d, att, n_rows);
    }
    return true;
  }

  if (!sel || !n_sel) return false;

  // Sparse (or tiny-n) coalesced cp.async + ldmatrix.trans path (BC=64 256T for !hilo).
  // Auto: only pick 75 KiB BC=64 when >= 2 CTAs/SM fit (e.g. A100 164 KiB); on sm_86 (100 KiB SMEM), BC=32 gets 2 CTAs/SM.
  static const int sp_bc64_env = [] {
    const char* s = std::getenv("VX_PF_QSA_SP64");
    return (s && *s) ? std::atoi(s) : -1;
  }();
  const bool sp_bc64_ok = (sp_bc64_env > 0)
                              ? (optin_smem >= static_cast<int>(sizeof(PfQsaSparse64Smem)))
                              : (sp_bc64_env < 0 && optin_smem >= 2 * static_cast<int>(sizeof(PfQsaSparse64Smem)));
  const bool use_bc64 = (!hilo && sp_bc64_ok);
  const size_t sp_smem = use_bc64 ? sizeof(PfQsaSparse64Smem)
                                  : (hilo ? sizeof(PfQsaSparseSmem<true>) : sizeof(PfQsaSparseSmem<false>));
  if (optin_smem < static_cast<int>(sp_smem)) return false;
  const dim3 g_sp(static_cast<unsigned>(n_rows), static_cast<unsigned>(d.kv_heads));
#define X_LAUNCH_SP(G_)                                                                                              \
  case G_:                                                                                                           \
    if (p.kv_mode == vx::KvMode::F16) {                                                                              \
      if (use_bc64)                                                                                                  \
        pf_qsa_attn_sparse_bc64_ampere_kernel<G_, vx::KvMode::F16><<<g_sp, 256, sp_smem, s>>>(                       \
            hdr, rows, slots, p, ql, q, qg, sel, n_sel, sel_stride, d, att);                                         \
      else if (hilo)                                                                                                 \
        pf_qsa_attn_sparse_ampere_kernel<G_, vx::KvMode::F16, true><<<g_sp, 128, sp_smem, s>>>(                      \
            hdr, rows, slots, p, ql, q, qg, sel, n_sel, sel_stride, d, att);                                         \
      else                                                                                                           \
        pf_qsa_attn_sparse_ampere_kernel<G_, vx::KvMode::F16, false><<<g_sp, 128, sp_smem, s>>>(                     \
            hdr, rows, slots, p, ql, q, qg, sel, n_sel, sel_stride, d, att);                                         \
    } else if (p.kv_mode == vx::KvMode::Int8) {                                                                      \
      if (use_bc64)                                                                                                  \
        pf_qsa_attn_sparse_bc64_ampere_kernel<G_, vx::KvMode::Int8><<<g_sp, 256, sp_smem, s>>>(                      \
            hdr, rows, slots, p, ql, q, qg, sel, n_sel, sel_stride, d, att);                                         \
      else if (hilo)                                                                                                 \
        pf_qsa_attn_sparse_ampere_kernel<G_, vx::KvMode::Int8, true><<<g_sp, 128, sp_smem, s>>>(                     \
            hdr, rows, slots, p, ql, q, qg, sel, n_sel, sel_stride, d, att);                                         \
      else                                                                                                           \
        pf_qsa_attn_sparse_ampere_kernel<G_, vx::KvMode::Int8, false><<<g_sp, 128, sp_smem, s>>>(                    \
            hdr, rows, slots, p, ql, q, qg, sel, n_sel, sel_stride, d, att);                                         \
    } else if (p.kv_mode == vx::KvMode::K16V8) {                                                                     \
      if (use_bc64)                                                                                                  \
        pf_qsa_attn_sparse_bc64_ampere_kernel<G_, vx::KvMode::K16V8><<<g_sp, 256, sp_smem, s>>>(                     \
            hdr, rows, slots, p, ql, q, qg, sel, n_sel, sel_stride, d, att);                                         \
      else if (hilo)                                                                                                 \
        pf_qsa_attn_sparse_ampere_kernel<G_, vx::KvMode::K16V8, true><<<g_sp, 128, sp_smem, s>>>(                    \
            hdr, rows, slots, p, ql, q, qg, sel, n_sel, sel_stride, d, att);                                         \
      else                                                                                                           \
        pf_qsa_attn_sparse_ampere_kernel<G_, vx::KvMode::K16V8, false><<<g_sp, 128, sp_smem, s>>>(                   \
            hdr, rows, slots, p, ql, q, qg, sel, n_sel, sel_stride, d, att);                                         \
    } else if (p.kv_mode == vx::KvMode::K8V4) {                                                                      \
      if (use_bc64)                                                                                                  \
        pf_qsa_attn_sparse_bc64_ampere_kernel<G_, vx::KvMode::K8V4><<<g_sp, 256, sp_smem, s>>>(                      \
            hdr, rows, slots, p, ql, q, qg, sel, n_sel, sel_stride, d, att);                                         \
      else if (hilo)                                                                                                 \
        pf_qsa_attn_sparse_ampere_kernel<G_, vx::KvMode::K8V4, true><<<g_sp, 128, sp_smem, s>>>(                     \
            hdr, rows, slots, p, ql, q, qg, sel, n_sel, sel_stride, d, att);                                         \
      else                                                                                                           \
        pf_qsa_attn_sparse_ampere_kernel<G_, vx::KvMode::K8V4, false><<<g_sp, 128, sp_smem, s>>>(                    \
            hdr, rows, slots, p, ql, q, qg, sel, n_sel, sel_stride, d, att);                                         \
    } else {                                                                                                         \
      if (use_bc64)                                                                                                  \
        pf_qsa_attn_sparse_bc64_ampere_kernel<G_, vx::KvMode::Q4><<<g_sp, 256, sp_smem, s>>>(                        \
            hdr, rows, slots, p, ql, q, qg, sel, n_sel, sel_stride, d, att);                                         \
      else if (hilo)                                                                                                 \
        pf_qsa_attn_sparse_ampere_kernel<G_, vx::KvMode::Q4, true><<<g_sp, 128, sp_smem, s>>>(                       \
            hdr, rows, slots, p, ql, q, qg, sel, n_sel, sel_stride, d, att);                                         \
      else                                                                                                           \
        pf_qsa_attn_sparse_ampere_kernel<G_, vx::KvMode::Q4, false><<<g_sp, 128, sp_smem, s>>>(                      \
            hdr, rows, slots, p, ql, q, qg, sel, n_sel, sel_stride, d, att);                                         \
    }                                                                                                                \
    return true;
  switch (G) {
    X_LAUNCH_SP(2)
    X_LAUNCH_SP(4)
    X_LAUNCH_SP(6)
    X_LAUNCH_SP(8)
    X_LAUNCH_SP(12)
    default: return false;
  }
#undef X_LAUNCH_SP
}

// =================================================================================================
// 3. Native Zero-Shuffle Ampere m16n8k16 HC Q8S (Split-Q8_0) Down / Up Kernels (VX_PF_AMPERE_HC_Q8S)
//    Replaces Volta m8n8k4 (~150 shuffles/group) on non-cuBLAS / Reproducible / tight-VRAM paths.
//    Preserves exact 4-warp split-K (down) and per-warp sequential-K (up) order -> 0-bit invariance.
// =================================================================================================
static constexpr size_t kQ8sDownAmpereSmem = 4ull * 32ull * 17ull * 16ull;  // 34,816 B dynamic
static constexpr size_t kQ8sUpAmpereSmem   = 4ull * 32ull * 13ull * 16ull;  // 26,624 B dynamic

__device__ __forceinline__ void pf_q8s_ampere_store_one(
    const PfGemmArgs& a, int r, int c, int ntok, float v, const int (&s_o)[kPfTok], const float (&s_s)[kPfTok]) {
  if (c >= ntok || r >= a.M) return;
  const int orow = s_o[c];
  a.y[static_cast<int64_t>(orow) * a.ldy + r] = epilogue(a.epi, v * s_s[c]);
}

template <bool HILO>
__global__ void __launch_bounds__(kPfThreads, HILO ? 2 : 3) pf_gemm_q8s_down_ampere_kernel(const PfGemmArgs a) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  extern __shared__ __align__(16) uint4 pf_q8s_sm[];
  __shared__ __align__(16) uint32_t sm_a_lo[kPfWarps][128];
  __shared__ __align__(16) uint32_t sm_a_hi[kPfWarps][128];
  __shared__ float sm_s[kPfWarps][32];
  __shared__ int s_x[kPfTok], s_o[kPfTok];
  __shared__ float s_s[kPfTok];

  const int tid = static_cast<int>(threadIdx.x);
  const int lane = tid & 31, warp = tid >> 5;
  const int g_id = lane >> 2, t4 = lane & 3;
  const int t0 = static_cast<int>(blockIdx.y) * kPfTok;
  const int ntok = min(kPfTok, a.n_tok - t0);
  if (ntok <= 0) return;
  const int wr0 = static_cast<int>(blockIdx.x) * 32;
  if (wr0 >= a.M) return;

  if (tid < kPfTok) {
    const int xr = (tid < ntok) ? (t0 + tid) : -1;
    s_x[tid] = xr;
    s_o[tid] = xr;
    s_s[tid] = (xr >= 0) ? a.xs[xr] : 0.f;
  }
  __syncthreads();

  const bool rv = (wr0 + lane) < a.M;
  const uint32_t* xh_col[4];
  const uint32_t* xl_col[4];
#pragma unroll
  for (int nb = 0; nb < 4; ++nb) {
    const int xr = s_x[8 * nb + g_id];
    const int64_t off4 = 4 * pf_x4(xr >= 0 ? xr : s_x[0], a.K) + t4;
    xh_col[nb] = reinterpret_cast<const uint32_t*>(a.xh) + off4;
    xl_col[nb] = HILO ? (reinterpret_cast<const uint32_t*>(a.xl) + off4) : nullptr;
  }

  float acc[4][2][4];
#pragma unroll
  for (int nb = 0; nb < 4; ++nb)
#pragma unroll
    for (int p = 0; p < 2; ++p)
#pragma unroll
      for (int i = 0; i < 4; ++i) acc[nb][p][i] = 0.f;

  const int n_sb = a.K / 256;
  const int per = (n_sb + kPfWarps - 1) / kPfWarps;
  const int sb_lo = min(n_sb, warp * per);
  const int sb_hi = min(n_sb, sb_lo + per);

  uint4* sm_w = pf_q8s_sm + warp * (32 * 17);
  uint32_t* sm_alo = sm_a_lo[warp];
  uint32_t* sm_ahi = sm_a_hi[warp];
  float* sm_sw = sm_s[warp];
  const int sub_r = lane >> 4;
  const int col16 = lane & 15;
  const uint8_t* wbase_d = rv ? (a.w + static_cast<int64_t>(wr0 + lane) * a.row_bytes + 256) : nullptr;

#pragma unroll 1
  for (int sb = sb_lo; sb < sb_hi; ++sb) {
    const int64_t sb_off = static_cast<int64_t>(sb) * 272;
#pragma unroll 2
    for (int rr = 0; rr < 32; rr += 2) {
      const int r = rr + sub_r;
      const int gr = wr0 + r;
      sm_w[r * 17 + col16] =
          (gr < a.M) ? __ldg(reinterpret_cast<const uint4*>(a.w + static_cast<int64_t>(gr) * a.row_bytes + sb_off) + col16)
                     : make_uint4(0u, 0u, 0u, 0u);
    }
    sm_w[lane * 17 + 16] = wbase_d ? __ldg(reinterpret_cast<const uint4*>(wbase_d + sb_off)) : make_uint4(0u, 0u, 0u, 0u);
    __syncwarp();

    const uint4 d_vec = sm_w[lane * 17 + 16];
    const uint32_t d_u32[4] = {d_vec.x, d_vec.y, d_vec.z, d_vec.w};

#pragma unroll 1
    for (int b = 0; b < 8; ++b) {
      const int g = sb * 8 + b;
      const uint4 v0 = sm_w[lane * 17 + 2 * b];
      const uint4 v1 = sm_w[lane * 17 + 2 * b + 1];
      const uint32_t qw[8] = {v0.x, v0.y, v0.z, v0.w, v1.x, v1.y, v1.z, v1.w};
      const uint16_t dh = static_cast<uint16_t>((d_u32[b >> 1] >> (16 * (b & 1))) & 0xffffu);
      sm_sw[lane] = rv ? f16f(dh) : 0.f;

      uint32_t c[16];
#pragma unroll
      for (int k = 0; k < 8; ++k) pf_bytes_h2(qw[k] ^ 0x80808080u, kPfH1152, c[2 * k], c[2 * k + 1]);

      float sub[4][2][4];
#pragma unroll
      for (int nb = 0; nb < 4; ++nb)
#pragma unroll
        for (int p = 0; p < 2; ++p)
#pragma unroll
          for (int i = 0; i < 4; ++i) sub[nb][p][i] = 0.f;

#pragma unroll
      for (int hh = 0; hh < 2; ++hh) {
        reinterpret_cast<uint4*>(sm_alo)[lane] = make_uint4(c[8 * hh + 0], c[8 * hh + 1], c[8 * hh + 2], c[8 * hh + 3]);
        reinterpret_cast<uint4*>(sm_ahi)[lane] = make_uint4(c[8 * hh + 4], c[8 * hh + 5], c[8 * hh + 6], c[8 * hh + 7]);
        __syncwarp();

        const uint32_t a0_0 = sm_alo[lane];
        const uint32_t a1_0 = sm_alo[32 + lane];
        const uint32_t a2_0 = sm_ahi[lane];
        const uint32_t a3_0 = sm_ahi[32 + lane];
        const uint32_t a0_1 = sm_alo[64 + lane];
        const uint32_t a1_1 = sm_alo[96 + lane];
        const uint32_t a2_1 = sm_ahi[64 + lane];
        const uint32_t a3_1 = sm_ahi[96 + lane];

        const int64_t xoff = static_cast<int64_t>(128) * g + static_cast<int64_t>(64) * hh;
#pragma unroll
        for (int nb = 0; nb < 4; ++nb) {
          const uint32_t bh0 = __ldg(xh_col[nb] + xoff);
          const uint32_t bh1 = __ldg(xh_col[nb] + xoff + 32);
          mma_m16n8k16_acc(sub[nb][0], a0_0, a1_0, a2_0, a3_0, bh0, bh1);
          mma_m16n8k16_acc(sub[nb][1], a0_1, a1_1, a2_1, a3_1, bh0, bh1);
          if constexpr (HILO) {
            const uint32_t bl0 = __ldg(xl_col[nb] + xoff);
            const uint32_t bl1 = __ldg(xl_col[nb] + xoff + 32);
            mma_m16n8k16_acc(sub[nb][0], a0_0, a1_0, a2_0, a3_0, bl0, bl1);
            mma_m16n8k16_acc(sub[nb][1], a0_1, a1_1, a2_1, a3_1, bl0, bl1);
          }
        }
        __syncwarp();
      }

      const float sc0_lo = sm_sw[g_id];
      const float sc0_hi = sm_sw[g_id + 8];
      const float sc1_lo = sm_sw[16 + g_id];
      const float sc1_hi = sm_sw[24 + g_id];
#pragma unroll
      for (int nb = 0; nb < 4; ++nb) {
        acc[nb][0][0] = fmaf(sc0_lo, sub[nb][0][0], acc[nb][0][0]);
        acc[nb][0][1] = fmaf(sc0_lo, sub[nb][0][1], acc[nb][0][1]);
        acc[nb][0][2] = fmaf(sc0_hi, sub[nb][0][2], acc[nb][0][2]);
        acc[nb][0][3] = fmaf(sc0_hi, sub[nb][0][3], acc[nb][0][3]);
        acc[nb][1][0] = fmaf(sc1_lo, sub[nb][1][0], acc[nb][1][0]);
        acc[nb][1][1] = fmaf(sc1_lo, sub[nb][1][1], acc[nb][1][1]);
        acc[nb][1][2] = fmaf(sc1_hi, sub[nb][1][2], acc[nb][1][2]);
        acc[nb][1][3] = fmaf(sc1_hi, sub[nb][1][3], acc[nb][1][3]);
      }
    }
    __syncwarp();
  }

  __syncthreads();
  float* red = reinterpret_cast<float*>(pf_q8s_sm);
#pragma unroll
  for (int nb = 0; nb < 4; ++nb)
#pragma unroll
    for (int p = 0; p < 2; ++p)
#pragma unroll
      for (int i = 0; i < 4; ++i)
        red[(warp * 32 + nb * 8 + p * 4 + i) * 32 + lane] = acc[nb][p][i];
  __syncthreads();
  if (warp != 0) return;

#pragma unroll
  for (int nb = 0; nb < 4; ++nb) {
    const int c0 = 8 * nb + 2 * t4;
    const int c1 = c0 + 1;
#pragma unroll
    for (int p = 0; p < 2; ++p) {
      const int r_lo = wr0 + 16 * p + g_id;
      const int r_hi = r_lo + 8;
      float v[4];
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        float t = red[(nb * 8 + p * 4 + i) * 32 + lane];
#pragma unroll
        for (int w = 1; w < kPfWarps; ++w) t += red[(w * 32 + nb * 8 + p * 4 + i) * 32 + lane];
        v[i] = t;
      }
      pf_q8s_ampere_store_one(a, r_lo, c0, ntok, v[0], s_o, s_s);
      pf_q8s_ampere_store_one(a, r_lo, c1, ntok, v[1], s_o, s_s);
      pf_q8s_ampere_store_one(a, r_hi, c0, ntok, v[2], s_o, s_s);
      pf_q8s_ampere_store_one(a, r_hi, c1, ntok, v[3], s_o, s_s);
    }
  }
#else
  (void)a;
#endif
}

template <bool HILO, int K_UP = 320>
__global__ void __launch_bounds__(kPfThreads, HILO ? 2 : 3) pf_gemm_q8s_up_ampere_kernel(const PfGemmArgs a) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  extern __shared__ __align__(16) uint4 pf_q8s_sm[];
  __shared__ __align__(16) uint32_t sm_a_lo[kPfWarps][128];
  __shared__ __align__(16) uint32_t sm_a_hi[kPfWarps][128];
  __shared__ float sm_s[kPfWarps][32];
  __shared__ int s_x[kPfTok], s_o[kPfTok];
  __shared__ float s_s[kPfTok];

  const int tid = static_cast<int>(threadIdx.x);
  const int lane = tid & 31, warp = tid >> 5;
  const int g_id = lane >> 2, t4 = lane & 3;
  const int t0 = static_cast<int>(blockIdx.y) * kPfTok;
  const int ntok = min(kPfTok, a.n_tok - t0);
  if (ntok <= 0) return;
  if (tid < kPfTok) {
    const int xr = (tid < ntok) ? (t0 + tid) : -1;
    s_x[tid] = xr;
    s_o[tid] = xr;
    s_s[tid] = (xr >= 0) ? a.xs[xr] : 0.f;
  }
  __syncthreads();

  const int wr0 = static_cast<int>(blockIdx.x) * kPfRows + warp * 32;
  if (wr0 >= a.M) return;

  const bool rv = (wr0 + lane) < a.M;
  const uint32_t* xh_col[4];
  const uint32_t* xl_col[4];
#pragma unroll
  for (int nb = 0; nb < 4; ++nb) {
    const int xr = s_x[8 * nb + g_id];
    const int64_t off4 = 4 * pf_x4(xr >= 0 ? xr : s_x[0], a.K) + t4;
    xh_col[nb] = reinterpret_cast<const uint32_t*>(a.xh) + off4;
    xl_col[nb] = HILO ? (reinterpret_cast<const uint32_t*>(a.xl) + off4) : nullptr;
  }

  float acc[4][2][4];
#pragma unroll
  for (int nb = 0; nb < 4; ++nb)
#pragma unroll
    for (int p = 0; p < 2; ++p)
#pragma unroll
      for (int i = 0; i < 4; ++i) acc[nb][p][i] = 0.f;

  constexpr int kGPerCh = (K_UP == 256) ? 4 : 5;
  constexpr int kQsStride = (K_UP == 256) ? 9 : 11;
  uint4* sm_qs = pf_q8s_sm + warp * (32 * 13);
  uint4* sm_d = sm_qs + 32 * kQsStride;
  uint32_t* sm_alo = sm_a_lo[warp];
  uint32_t* sm_ahi = sm_a_hi[warp];
  float* sm_sw = sm_s[warp];

  uint32_t d_u32[5] = {};
  if constexpr (K_UP == 256) {
    const int gr = wr0 + lane;
    sm_d[lane] = (gr < a.M) ? __ldg(reinterpret_cast<const uint4*>(a.w + static_cast<int64_t>(gr) * a.row_bytes + 256))
                            : make_uint4(0u, 0u, 0u, 0u);
    __syncwarp();
    const uint4 d0 = sm_d[lane];
    d_u32[0] = d0.x; d_u32[1] = d0.y; d_u32[2] = d0.z; d_u32[3] = d0.w;
  } else {
    const int dr_sub = lane >> 1;
    const int dc = lane & 1;
#pragma unroll
    for (int rr = 0; rr < 32; rr += 16) {
      const int r = rr + dr_sub;
      const int gr = wr0 + r;
      sm_d[r * 2 + dc] =
          (gr < a.M) ? __ldg(reinterpret_cast<const uint4*>(a.w + static_cast<int64_t>(gr) * a.row_bytes + 320) + dc)
                     : make_uint4(0u, 0u, 0u, 0u);
    }
    __syncwarp();
    const uint4 d0 = sm_d[lane * 2];
    const uint4 d1 = sm_d[lane * 2 + 1];
    d_u32[0] = d0.x; d_u32[1] = d0.y; d_u32[2] = d0.z; d_u32[3] = d0.w; d_u32[4] = d1.x;
  }

#pragma unroll
  for (int ch = 0; ch < 2; ++ch) {
    if constexpr (K_UP == 256) {
      const int64_t ch_off = static_cast<int64_t>(ch) * 128;
      const int r_grp = lane >> 3;
      const int c8 = lane & 7;
#pragma unroll
      for (int rr = 0; rr < 32; rr += 4) {
        const int r = rr + r_grp;
        const int gr = wr0 + r;
        sm_qs[r * kQsStride + c8] =
            (gr < a.M) ? __ldg(reinterpret_cast<const uint4*>(a.w + static_cast<int64_t>(gr) * a.row_bytes + ch_off) + c8)
                       : make_uint4(0u, 0u, 0u, 0u);
      }
    } else {
      const int64_t ch_off = static_cast<int64_t>(ch) * 160;
      const int r_grp = (lane < 10) ? 0 : ((lane < 20) ? 1 : ((lane < 30) ? 2 : 3));
      const int c10 = lane - r_grp * 10;
      if (r_grp < 3) {
#pragma unroll
        for (int rr = 0; rr < 32; rr += 3) {
          const int r = rr + r_grp;
          if (r < 32) {
            const int gr = wr0 + r;
            sm_qs[r * kQsStride + c10] =
                (gr < a.M) ? __ldg(reinterpret_cast<const uint4*>(a.w + static_cast<int64_t>(gr) * a.row_bytes + ch_off) + c10)
                           : make_uint4(0u, 0u, 0u, 0u);
          }
        }
      }
    }
    __syncwarp();

#pragma unroll 1
    for (int b = 0; b < kGPerCh; ++b) {
      const int g = ch * kGPerCh + b;
      const uint4 v0 = sm_qs[lane * kQsStride + 2 * b];
      const uint4 v1 = sm_qs[lane * kQsStride + 2 * b + 1];
      const uint32_t qw[8] = {v0.x, v0.y, v0.z, v0.w, v1.x, v1.y, v1.z, v1.w};
      const uint16_t dh = static_cast<uint16_t>((d_u32[g >> 1] >> (16 * (g & 1))) & 0xffffu);
      sm_sw[lane] = rv ? f16f(dh) : 0.f;

      uint32_t c[16];
#pragma unroll
      for (int k = 0; k < 8; ++k) pf_bytes_h2(qw[k] ^ 0x80808080u, kPfH1152, c[2 * k], c[2 * k + 1]);

      float sub[4][2][4];
#pragma unroll
      for (int nb = 0; nb < 4; ++nb)
#pragma unroll
        for (int p = 0; p < 2; ++p)
#pragma unroll
          for (int i = 0; i < 4; ++i) sub[nb][p][i] = 0.f;

#pragma unroll
      for (int hh = 0; hh < 2; ++hh) {
        reinterpret_cast<uint4*>(sm_alo)[lane] = make_uint4(c[8 * hh + 0], c[8 * hh + 1], c[8 * hh + 2], c[8 * hh + 3]);
        reinterpret_cast<uint4*>(sm_ahi)[lane] = make_uint4(c[8 * hh + 4], c[8 * hh + 5], c[8 * hh + 6], c[8 * hh + 7]);
        __syncwarp();

        const uint32_t a0_0 = sm_alo[lane];
        const uint32_t a1_0 = sm_alo[32 + lane];
        const uint32_t a2_0 = sm_ahi[lane];
        const uint32_t a3_0 = sm_ahi[32 + lane];
        const uint32_t a0_1 = sm_alo[64 + lane];
        const uint32_t a1_1 = sm_alo[96 + lane];
        const uint32_t a2_1 = sm_ahi[64 + lane];
        const uint32_t a3_1 = sm_ahi[96 + lane];

        const int64_t xoff = static_cast<int64_t>(128) * g + static_cast<int64_t>(64) * hh;
#pragma unroll
        for (int nb = 0; nb < 4; ++nb) {
          const uint32_t bh0 = __ldg(xh_col[nb] + xoff);
          const uint32_t bh1 = __ldg(xh_col[nb] + xoff + 32);
          mma_m16n8k16_acc(sub[nb][0], a0_0, a1_0, a2_0, a3_0, bh0, bh1);
          mma_m16n8k16_acc(sub[nb][1], a0_1, a1_1, a2_1, a3_1, bh0, bh1);
          if constexpr (HILO) {
            const uint32_t bl0 = __ldg(xl_col[nb] + xoff);
            const uint32_t bl1 = __ldg(xl_col[nb] + xoff + 32);
            mma_m16n8k16_acc(sub[nb][0], a0_0, a1_0, a2_0, a3_0, bl0, bl1);
            mma_m16n8k16_acc(sub[nb][1], a0_1, a1_1, a2_1, a3_1, bl0, bl1);
          }
        }
        __syncwarp();
      }

      const float sc0_lo = sm_sw[g_id];
      const float sc0_hi = sm_sw[g_id + 8];
      const float sc1_lo = sm_sw[16 + g_id];
      const float sc1_hi = sm_sw[24 + g_id];
#pragma unroll
      for (int nb = 0; nb < 4; ++nb) {
        acc[nb][0][0] = fmaf(sc0_lo, sub[nb][0][0], acc[nb][0][0]);
        acc[nb][0][1] = fmaf(sc0_lo, sub[nb][0][1], acc[nb][0][1]);
        acc[nb][0][2] = fmaf(sc0_hi, sub[nb][0][2], acc[nb][0][2]);
        acc[nb][0][3] = fmaf(sc0_hi, sub[nb][0][3], acc[nb][0][3]);
        acc[nb][1][0] = fmaf(sc1_lo, sub[nb][1][0], acc[nb][1][0]);
        acc[nb][1][1] = fmaf(sc1_lo, sub[nb][1][1], acc[nb][1][1]);
        acc[nb][1][2] = fmaf(sc1_hi, sub[nb][1][2], acc[nb][1][2]);
        acc[nb][1][3] = fmaf(sc1_hi, sub[nb][1][3], acc[nb][1][3]);
      }
    }
    __syncwarp();
  }

#pragma unroll
  for (int nb = 0; nb < 4; ++nb) {
    const int c0 = 8 * nb + 2 * t4;
    const int c1 = c0 + 1;
#pragma unroll
    for (int p = 0; p < 2; ++p) {
      const int r_lo = wr0 + 16 * p + g_id;
      const int r_hi = r_lo + 8;
      pf_q8s_ampere_store_one(a, r_lo, c0, ntok, acc[nb][p][0], s_o, s_s);
      pf_q8s_ampere_store_one(a, r_lo, c1, ntok, acc[nb][p][1], s_o, s_s);
      pf_q8s_ampere_store_one(a, r_hi, c0, ntok, acc[nb][p][2], s_o, s_s);
      pf_q8s_ampere_store_one(a, r_hi, c1, ntok, acc[nb][p][3], s_o, s_s);
    }
  }
#else
  (void)a;
#endif
}

inline bool try_launch_hc_q8s_ampere(int cc_major, const PfGemmArgs& a, bool is_up, bool hilo, dim3 grid, cudaStream_t s) {
  if (cc_major < 8 || !pf_ampere_hc_q8s_enabled() || !compiled_ampere_pf_ops_sm80()) return false;
  if (a.n_tok <= 0 || a.M <= 0) return false;
  int dev = 0;
  if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) dev = 0;
  static std::atomic<bool> s_q8s_carved[64]{};
  if (!s_q8s_carved[dev].exchange(true, std::memory_order_relaxed)) {
    const void* fns[] = {
        reinterpret_cast<const void*>(pf_gemm_q8s_down_ampere_kernel<false>),
        reinterpret_cast<const void*>(pf_gemm_q8s_down_ampere_kernel<true>),
        reinterpret_cast<const void*>(pf_gemm_q8s_up_ampere_kernel<false, 256>),
        reinterpret_cast<const void*>(pf_gemm_q8s_up_ampere_kernel<true, 256>),
        reinterpret_cast<const void*>(pf_gemm_q8s_up_ampere_kernel<false, 320>),
        reinterpret_cast<const void*>(pf_gemm_q8s_up_ampere_kernel<true, 320>),
    };
    for (const void* fn : fns) {
      (void)cudaFuncSetAttribute(fn, cudaFuncAttributePreferredSharedMemoryCarveout, cudaSharedmemCarveoutMaxShared);
      (void)cudaGetLastError();
    }
  }
  if (!is_up) {
    if ((a.K % 256) != 0) return false;
    const dim3 sk_grid(static_cast<unsigned>((a.M + 31) / 32), grid.y);
    if (hilo) pf_gemm_q8s_down_ampere_kernel<true><<<sk_grid, kPfThreads, kQ8sDownAmpereSmem, s>>>(a);
    else pf_gemm_q8s_down_ampere_kernel<false><<<sk_grid, kPfThreads, kQ8sDownAmpereSmem, s>>>(a);
    return true;
  }
  if (a.K == 256) {
    if (hilo) pf_gemm_q8s_up_ampere_kernel<true, 256><<<grid, kPfThreads, kQ8sUpAmpereSmem, s>>>(a);
    else pf_gemm_q8s_up_ampere_kernel<false, 256><<<grid, kPfThreads, kQ8sUpAmpereSmem, s>>>(a);
    return true;
  }
  if (a.K == 320) {
    if (hilo) pf_gemm_q8s_up_ampere_kernel<true, 320><<<grid, kPfThreads, kQ8sUpAmpereSmem, s>>>(a);
    else pf_gemm_q8s_up_ampere_kernel<false, 320><<<grid, kPfThreads, kQ8sUpAmpereSmem, s>>>(a);
    return true;
  }
  return false;
}

}  // namespace ampere_pf_ops
}  // namespace vx::arch
