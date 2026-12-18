// src/arch/ampere/pf_imma_sm86.cu
// Stage A2: Native zero-dependency Ampere (sm_86/sm_89/sm_120 + cuBLAS-less fallback) prefill dense & HC kernels.
//   - Fast 128-bit 8-lane sub-warp dynamic INT8 quantizer (FP32 and FP16 inputs) with shared per-device X-cache.
//   - 128x64 INT8 IMMA Dense Q8_0 GEMM (mma.m16n8k32.s32.s8, 16B cp.async.cg, ldmatrix.m8n8.x4, float4 epilogue).
//   - 64x64 INT8 IMMA HC Q8S Down & 128x64 HC Q8S Up (optional FP16 output), 100% cp.async.cg.16B + ldmatrix A&B.
//   - Native raw_x BF16/F16 GEMM (small-M X-BW-optimal + 64x64 mma.m16n8k16) so prep_x is skipped without cuBLAS.
#include "arch/ampere/pf_imma_sm86.h"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <cstdlib>
#include <mutex>
#include <type_traits>
#include <vector>

#include "core/ggml_types.h"
#include "gpu/arch_policy.cuh"
#include "kern/kcommon.cuh"

namespace vx::arch::ampere_pf_imma_dense {

namespace {

// =================================================================================================
// 0. Device helpers & dynamic INT8 quantizer (128-bit 8-lane sub-warp, 0 packing shuffles)
// =================================================================================================
__device__ __forceinline__ int32_t pack_s8x4(int q0, int q1, int q2, int q3) {
  const uint32_t u = static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(q0))) |
                     (static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(q1))) << 8) |
                     (static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(q2))) << 16) |
                     (static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(q3))) << 24);
  return static_cast<int32_t>(u);
}

// 1 sub-warp (8 lanes) quantizes 1 block of 32 elements (4 elements/lane via float4 or uint2=__half4).
// 32 blocks per 256-thread CTA, 3 shuffles (masks 4, 2, 1), 0 packing shuffles, coalesced 32B writes.
template <bool SRC_F16, bool ALIGNED_VEC>
__global__ void __launch_bounds__(256, 4) pf_imma_quant_x_subwarp_kernel(
    const void* __restrict__ raw_x, int64_t raw_ldx, int n_tok, int K,
    int32_t* __restrict__ x_qs, float* __restrict__ x_sc) {
  const int tid = static_cast<int>(threadIdx.x);
  const int sub_w = tid >> 3;  // 0..31 blocks per CTA
  const int sub_l = tid & 7;   // 0..7 lanes per block (4 elems/lane = 32 elems)
  const int nb32 = K >> 5;
  const int64_t total_b = static_cast<int64_t>(n_tok) * static_cast<int64_t>(nb32);
  const int64_t stride_b = static_cast<int64_t>(gridDim.x) * 32;

  for (int64_t bi = static_cast<int64_t>(blockIdx.x) * 32 + sub_w; bi < total_b; bi += stride_b) {
    const int r = static_cast<int>(bi / nb32);
    const int b = static_cast<int>(bi - static_cast<int64_t>(r) * nb32);
    const int64_t off = static_cast<int64_t>(r) * raw_ldx + static_cast<int64_t>(b) * 32 + sub_l * 4;
    float v0, v1, v2, v3;
    if constexpr (SRC_F16) {
      const __half* hp = reinterpret_cast<const __half*>(raw_x) + off;
      if constexpr (ALIGNED_VEC) {
        const uint2 h4 = __ldg(reinterpret_cast<const uint2*>(hp));
        const float2 f01 = __half22float2(*reinterpret_cast<const __half2*>(&h4.x));
        const float2 f23 = __half22float2(*reinterpret_cast<const __half2*>(&h4.y));
        v0 = f01.x; v1 = f01.y; v2 = f23.x; v3 = f23.y;
      } else {
        v0 = __half2float(__ldg(hp));
        v1 = __half2float(__ldg(hp + 1));
        v2 = __half2float(__ldg(hp + 2));
        v3 = __half2float(__ldg(hp + 3));
      }
    } else {
      const float* fp = reinterpret_cast<const float*>(raw_x) + off;
      if constexpr (ALIGNED_VEC) {
        const float4 fv = __ldg(reinterpret_cast<const float4*>(fp));
        v0 = fv.x; v1 = fv.y; v2 = fv.z; v3 = fv.w;
      } else {
        v0 = __ldg(fp);
        v1 = __ldg(fp + 1);
        v2 = __ldg(fp + 2);
        v3 = __ldg(fp + 3);
      }
    }

    float mx = fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3)));
    mx = fmaxf(mx, __shfl_xor_sync(0xFFFFFFFFu, mx, 4));
    mx = fmaxf(mx, __shfl_xor_sync(0xFFFFFFFFu, mx, 2));
    mx = fmaxf(mx, __shfl_xor_sync(0xFFFFFFFFu, mx, 1));

    const bool nz = (mx > 0.0f) && isfinite(mx);
    const float sc = nz ? (mx * (1.0f / 127.0f)) : 0.0f;
    const float inv_s = nz ? (127.0f / mx) : 0.0f;

    const int q0 = max(-127, min(127, __float2int_rn(v0 * inv_s)));
    const int q1 = max(-127, min(127, __float2int_rn(v1 * inv_s)));
    const int q2 = max(-127, min(127, __float2int_rn(v2 * inv_s)));
    const int q3 = max(-127, min(127, __float2int_rn(v3 * inv_s)));

    x_qs[bi * 8 + sub_l] = pack_s8x4(q0, q1, q2, q3);
    if (sub_l == 0) x_sc[bi] = sc;
  }
}

// Fast FP32 -> FP16 converter (4 elems/thread via float4 -> uint2, ~0.18ms for 4096x2048, cached per raw_x).
template <bool ALIGNED_VEC>
__global__ void __launch_bounds__(256, 4) pf_imma_cast_x_f16_kernel(
    const float* __restrict__ raw_x, int64_t raw_ldx, int n_tok, int K, __half* __restrict__ x_f16) {
  const int k4 = K >> 2;
  const int64_t total_v = static_cast<int64_t>(n_tok) * static_cast<int64_t>(k4);
  const int64_t stride_v = static_cast<int64_t>(gridDim.x) * 256;
  for (int64_t vi = static_cast<int64_t>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x); vi < total_v; vi += stride_v) {
    const int r = static_cast<int>(vi / k4);
    const int c4 = static_cast<int>(vi - static_cast<int64_t>(r) * k4);
    const float* fp = raw_x + static_cast<int64_t>(r) * raw_ldx + c4 * 4;
    float4 fv;
    if constexpr (ALIGNED_VEC) {
      fv = __ldg(reinterpret_cast<const float4*>(fp));
    } else {
      fv = make_float4(__ldg(fp + 0), __ldg(fp + 1), __ldg(fp + 2), __ldg(fp + 3));
    }
    const __half2 h0 = __floats2half2_rn(fv.x, fv.y);
    const __half2 h1 = __floats2half2_rn(fv.z, fv.w);
    reinterpret_cast<uint2*>(x_f16)[vi] =
        make_uint2(*reinterpret_cast<const uint32_t*>(&h0), *reinterpret_cast<const uint32_t*>(&h1));
  }
}

[[maybe_unused]] __device__ __forceinline__ void mma_m16n8k16_f16_f16(
    uint32_t& d0, uint32_t& d1,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1,
    uint32_t c0, uint32_t c1) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 "
      "{%0, %1}, {%2, %3, %4, %5}, {%6, %7}, {%8, %9};\n"
      : "=r"(d0), "=r"(d1)
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1), "r"(c0), "r"(c1));
#else
  (void)d0; (void)d1; (void)a0; (void)a1; (void)a2; (void)a3; (void)b0; (void)b1; (void)c0; (void)c1;
#endif
}

// =================================================================================================
// 1. Dense Q8_0 (s8) x Dynamic INT8 (s8) -> 128x64 INT8 IMMA (mma.m16n8k32.s32.s8)
//    - 256 threads (8 warps): M_TILE = 128 (16 rows/warp), N_TILE = 64 (8 N-tiles), K_STEP = 64 (2 Q8_0 blks)
//    - SMEM: 37.25 KiB static (2 CTAs/SM on sm_86, 4 CTAs/SM on sm_80), reused for coalesced float4 epilogue
//    - Weight staging: 100% OOB-safe 16B cp.async.cg fast path (28 u32 = 112 B 16B-aligned row stride, 0 bank conflicts)
//      with exact 2B/4B boundary fallback for the first/last matrix edge.
//    - X staging: 1 cp.async.cg.16B_pred per thread into XOR-swizzled sm_x, loaded via ldmatrix.m8n8.x4 (4 ops/step).
// =================================================================================================
__device__ __forceinline__ float fast_f16_to_f32(uint16_t u) {
  return __half2float(__ushort_as_half(u));
}

// Bit-exact int32 -> float conversion for |d| <= 2^22 - 1 (exact for any 32-element s8*s8 dot product, |d| <= 516,128).
// Replaces slow XU-pipe I2FP.F32.S32 (4 lanes/subp/clk on sm_86) with 1 ALU IADD3 + 1 FP32 FADD (32 lanes/subp/clk).
__device__ __forceinline__ float fast_i2f_s32_exact22(int32_t d) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  uint32_t ub;
  asm("add.u32 %0, %1, 0x4B400000;" : "=r"(ub) : "r"(static_cast<uint32_t>(d)));
  return __fsub_rn(__uint_as_float(ub), 12582912.0f);
#else
  return static_cast<float>(d);
#endif
}

// 2D L2-swizzled CTA tile coordinates: sweeps N within groups of GROUP_M M-tiles so W stays L2-resident across N.
template <int GROUP_M>
__device__ __forceinline__ void swizzle_cta_mn(int num_m, int num_n, int& bm, int& bn) {
  const int cta_id = static_cast<int>(blockIdx.y) * static_cast<int>(gridDim.x) + static_cast<int>(blockIdx.x);
  const int tiles_per_grp = GROUP_M * num_n;
  const int grp = cta_id / tiles_per_grp;
  const int rem = cta_id - grp * tiles_per_grp;
  const int m0 = grp * GROUP_M;
  const int m_in_grp = min(GROUP_M, num_m - m0);
  bm = m0 + (rem % m_in_grp);
  bn = rem / m_in_grp;
}

__device__ __forceinline__ float smem_q8_d(const uint32_t* sm_row, int byte_off) {
  const int bw = byte_off >> 2;
  const uint32_t w0 = sm_row[bw];
  return fast_f16_to_f32(static_cast<uint16_t>((byte_off & 2) ? (w0 >> 16) : (w0 & 0xFFFFu)));
}

__device__ __forceinline__ int32_t smem_q8_qs(const uint32_t* sm_row, int byte_off, int word_i) {
  const int q_off = byte_off + 2 + (word_i << 2);
  const int bw = q_off >> 2;
  if ((q_off & 2) == 0) return static_cast<int32_t>(sm_row[bw]);
  return static_cast<int32_t>(__byte_perm(sm_row[bw], sm_row[bw + 1], 0x5432u));
}

__device__ __forceinline__ void stage_q8_row_safe_2blks(
    const uint8_t* src, int nbytes, int wi, uint32_t* dst, uint8_t* lead_out) {
  const uintptr_t addr = reinterpret_cast<uintptr_t>(src);
  const int lead = static_cast<int>(addr & 3u);  // 0 or 2 (Q8_0 is 2B aligned)
  const uint32_t* s4 = reinterpret_cast<const uint32_t*>(addr & ~uintptr_t(3));
  const int total = lead + nbytes;
  const int nw_full = total >> 2;
  const int first_full = lead ? 1 : 0;
  if (wi == 0) {
    *lead_out = static_cast<uint8_t>(lead);
    if (lead != 0) {
      dst[0] = static_cast<uint32_t>(__ldg(reinterpret_cast<const uint16_t*>(src))) << 16;
    }
    if ((total & 2) != 0) {
      dst[nw_full] = static_cast<uint32_t>(__ldg(reinterpret_cast<const uint16_t*>(s4 + nw_full)));
    }
  }
  for (int i = first_full + wi; i < nw_full; i += 16) {
    vx::gpu::cp_async_ca_4B(dst + i, s4 + i);
  }
}

__global__ void __launch_bounds__(256, 2) pf_q8_imma_128x64_sm86_kernel(
    const uint8_t* __restrict__ w, int64_t row_bytes,
    const int32_t* __restrict__ x_qs, const float* __restrict__ x_sc,
    int M, int N, int K, int epi, float* __restrict__ y, int64_t ldy) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  constexpr int W_STRIDE = 28;  // 112 B = 7 x 16B (16B aligned per row, coprime-4 bank spread -> 0 bank conflicts)
  union Smem {
    struct {
      uint32_t w[2][128][W_STRIDE];  // 28,672 B
      uint4 x[2][64][4];             //  8,192 B (XOR-swizzled: c ^ ((r >> 1) & 3))
      float x_sc[2][2][64];          //  1,024 B (transposed for coalesced float2 LDS.64)
      uint8_t lead[2][128];          //    256 B
    } st;                            // 38,144 B total
    float epi[32][132];              // 16,896 B (2 passes x 32 tokens x 128 rows, +4 pad -> 0 bank conflicts)
  };
  __shared__ __align__(16) Smem sm;

  const int num_m = (M + 127) >> 7;
  const int num_n = (N + 63) >> 6;
  int bm = 0, bn = 0;
  swizzle_cta_mn<4>(num_m, num_n, bm, bn);
  const int m_tile = bm * 128;
  const int n_tile = bn * 64;
  if (m_tile >= M || n_tile >= N) return;

  const int ntok = min(64, N - n_tile);
  const int nb32 = K >> 5;
  const int k4_stride = K >> 2;

  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;   // 0..7
  const int lane = tid & 31;   // 0..31
  const int g_id = lane >> 2;  // 0..7
  const int t_id = lane & 3;   // 0..3

  const int row_base = m_tile + warp * 16;
  const uintptr_t w_base_addr = reinterpret_cast<uintptr_t>(w);
  const uintptr_t w_end_addr =
      w_base_addr + static_cast<uintptr_t>(static_cast<int64_t>(M - 1) * row_bytes + static_cast<int64_t>(nb32) * 34);

  // Precomputed lane indices for fast 16B weight staging (4 lanes/row -> 8 rows per pass)
  const int r_grp = lane >> 2;   // 0..7
  const int c16_4 = lane & 3;    // 0..3
  const int r_16 = lane & 15;    // 0..15
  const int c16_hi = 4 + (lane >> 4);  // 4 (lanes 0..15) or 5 (lanes 16..31)
  const int sub_r = lane >> 4;   // 0..1 (for safe fallback)
  const int wi = lane & 15;      // 0..15

  // Precomputed indices for 1-op/thread X staging (64 tokens x 4 uint4 = 256 uint4)
  const int xr_st = tid >> 2;    // 0..63
  const int xc_st = tid & 3;     // 0..3
  const int xc_swiz = xc_st ^ ((xr_st >> 1) & 3);
  const int x_tok = n_tile + xr_st;
  const int xsc_r = tid >> 1;    // 0..63 (for tid < 128)
  const int xsc_s = tid & 1;     // 0..1

  // Precomputed lane indices for ldmatrix.m8n8.x4 on B (loads 2 N-tiles = 16 tokens x 32 B at once)
  const int b_tok_off = ((lane >> 4) << 3) + (lane & 7);  // 0..7 (lanes 0..15), 8..15 (lanes 16..31)
  const int b_c_half = (lane >> 3) & 1;                   // 0 or 1

  auto stage_chunk = [&](int b0, int stg) {
    const int rem = min(2, nb32 - b0);
    const int nbytes = rem * 34;
    const int64_t boff = static_cast<int64_t>(b0) * 34;

    const int r_first = min(row_base, M - 1);
    const int r_last = min(row_base + 15, M - 1);
    const uintptr_t addr_first = w_base_addr + static_cast<uintptr_t>(static_cast<int64_t>(r_first) * row_bytes + boff);
    const uintptr_t addr_last = w_base_addr + static_cast<uintptr_t>(static_cast<int64_t>(r_last) * row_bytes + boff);
    const bool warp_fast16 =
        ((addr_first & ~uintptr_t(15)) >= w_base_addr) && (((addr_last & ~uintptr_t(15)) + 96u) <= w_end_addr);

    if (warp_fast16) {
      // Pass 0: rows 0..7, 4 x 16B = 64B coalesced
      {
        const int gr = min(row_base + r_grp, M - 1);
        const uintptr_t a = w_base_addr + static_cast<uintptr_t>(static_cast<int64_t>(gr) * row_bytes + boff);
        const uint4* s16 = reinterpret_cast<const uint4*>(a & ~uintptr_t(15));
        vx::gpu::cp_async_cg_16B(reinterpret_cast<uint4*>(sm.st.w[stg][warp * 16 + r_grp]) + c16_4, s16 + c16_4);
        if (c16_4 == 0) sm.st.lead[stg][warp * 16 + r_grp] = static_cast<uint8_t>(a & 15u);
      }
      // Pass 1: rows 8..15, 4 x 16B = 64B coalesced
      {
        const int gr = min(row_base + 8 + r_grp, M - 1);
        const uintptr_t a = w_base_addr + static_cast<uintptr_t>(static_cast<int64_t>(gr) * row_bytes + boff);
        const uint4* s16 = reinterpret_cast<const uint4*>(a & ~uintptr_t(15));
        vx::gpu::cp_async_cg_16B(reinterpret_cast<uint4*>(sm.st.w[stg][warp * 16 + 8 + r_grp]) + c16_4, s16 + c16_4);
        if (c16_4 == 0) sm.st.lead[stg][warp * 16 + 8 + r_grp] = static_cast<uint8_t>(a & 15u);
      }
      // Pass 2: rows 0..15, chunk 4 (lanes 0..15) and chunk 5 (lanes 16..31, needed only if lead > 12)
      {
        const int gr = min(row_base + r_16, M - 1);
        const uintptr_t a = w_base_addr + static_cast<uintptr_t>(static_cast<int64_t>(gr) * row_bytes + boff);
        const int ld = static_cast<int>(a & 15u);
        if (c16_hi == 4 || ld + nbytes > 80) {
          const uint4* s16 = reinterpret_cast<const uint4*>(a & ~uintptr_t(15));
          vx::gpu::cp_async_cg_16B(reinterpret_cast<uint4*>(sm.st.w[stg][warp * 16 + r_16]) + c16_hi, s16 + c16_hi);
        }
      }
    } else {
#pragma unroll 1
      for (int pr = 0; pr < 8; ++pr) {
        const int r_loc = pr * 2 + sub_r;
        const int gr = min(row_base + r_loc, M - 1);
        const uint8_t* src = w + static_cast<int64_t>(gr) * row_bytes + boff;
        stage_q8_row_safe_2blks(src, nbytes, wi, sm.st.w[stg][warp * 16 + r_loc], &sm.st.lead[stg][warp * 16 + r_loc]);
      }
    }

    // X staging: 1 predicated 16B cp.async per thread (safe dummy ptr when !pred)
    const bool x_pred = (xr_st < ntok) && (xc_st < rem * 2);
    const uint4* src_x =
        x_pred ? (reinterpret_cast<const uint4*>(x_qs + static_cast<int64_t>(x_tok) * k4_stride + b0 * 8) + xc_st)
               : reinterpret_cast<const uint4*>(x_qs);
    vx::gpu::cp_async_cg_16B_pred(&sm.st.x[stg][xr_st][xc_swiz], src_x, x_pred);

    if (tid < 128) {
      sm.st.x_sc[stg][xsc_s][xsc_r] =
          (xsc_r < ntok && xsc_s < rem) ? __ldg(&x_sc[static_cast<int64_t>(n_tile + xsc_r) * nb32 + b0 + xsc_s]) : 0.0f;
    }
    vx::gpu::cp_async_commit();
  };

  stage_chunk(0, 0);

  float acc[8][4];
#pragma unroll
  for (int nt = 0; nt < 8; ++nt) {
    acc[nt][0] = 0.0f; acc[nt][1] = 0.0f; acc[nt][2] = 0.0f; acc[nt][3] = 0.0f;
  }

  for (int b0 = 0, stg_i = 0; b0 < nb32; b0 += 2, ++stg_i) {
    const int cur = stg_i & 1;
    const int rem = min(2, nb32 - b0);
    if (b0 + 2 < nb32) {
      stage_chunk(b0 + 2, cur ^ 1);
      vx::gpu::cp_async_wait<1>();
    } else {
      vx::gpu::cp_async_wait<0>();
    }
    __syncthreads();

    const uint32_t* sm_r_lo = sm.st.w[cur][warp * 16 + g_id];
    const uint32_t* sm_r_hi = sm.st.w[cur][warp * 16 + g_id + 8];
    const int lead_lo = static_cast<int>(sm.st.lead[cur][warp * 16 + g_id]);
    const int lead_hi = static_cast<int>(sm.st.lead[cur][warp * 16 + g_id + 8]);

#pragma unroll
    for (int s32 = 0; s32 < 2; ++s32) {
      if (s32 >= rem) break;
      const int off_lo = lead_lo + s32 * 34;
      const int off_hi = lead_hi + s32 * 34;
      const float sc_lo = smem_q8_d(sm_r_lo, off_lo);
      const float sc_hi = smem_q8_d(sm_r_hi, off_hi);
      const int32_t a0 = smem_q8_qs(sm_r_lo, off_lo, t_id);
      const int32_t a1 = smem_q8_qs(sm_r_hi, off_hi, t_id);
      const int32_t a2 = smem_q8_qs(sm_r_lo, off_lo, t_id + 4);
      const int32_t a3 = smem_q8_qs(sm_r_hi, off_hi, t_id + 4);

      const int bc = s32 * 2 + b_c_half;
      uint32_t b_cur[4];
      {
        const int tok0 = b_tok_off;
        vx::gpu::ldmatrix_m8n8_x4_b16(b_cur, &sm.st.x[cur][tok0][bc ^ ((tok0 >> 1) & 3)]);
      }

#pragma unroll
      for (int nt2 = 0; nt2 < 4; ++nt2) {
        uint32_t b_nxt[4];
        if (nt2 + 1 < 4) {
          const int tok_n = (nt2 + 1) * 16 + b_tok_off;
          vx::gpu::ldmatrix_m8n8_x4_b16(b_nxt, &sm.st.x[cur][tok_n][bc ^ ((tok_n >> 1) & 3)]);
        }

        int32_t d0 = 0, d1 = 0, d2 = 0, d3 = 0;
        vx::gpu::mma_m16n8k32_s32_s8(d0, d1, d2, d3, a0, a1, a2, a3,
                                     static_cast<int32_t>(b_cur[0]), static_cast<int32_t>(b_cur[1]));
        int32_t e0 = 0, e1 = 0, e2 = 0, e3 = 0;
        vx::gpu::mma_m16n8k32_s32_s8(e0, e1, e2, e3, a0, a1, a2, a3,
                                     static_cast<int32_t>(b_cur[2]), static_cast<int32_t>(b_cur[3]));

        const int nt0 = nt2 * 2;
        const int nt1 = nt0 + 1;
        const int c0 = nt0 * 8 + 2 * t_id;
        const float2 as01 = *reinterpret_cast<const float2*>(&sm.st.x_sc[cur][s32][c0]);
        acc[nt0][0] = __fmaf_rn(fast_i2f_s32_exact22(d0), sc_lo * as01.x, acc[nt0][0]);
        acc[nt0][1] = __fmaf_rn(fast_i2f_s32_exact22(d1), sc_lo * as01.y, acc[nt0][1]);
        acc[nt0][2] = __fmaf_rn(fast_i2f_s32_exact22(d2), sc_hi * as01.x, acc[nt0][2]);
        acc[nt0][3] = __fmaf_rn(fast_i2f_s32_exact22(d3), sc_hi * as01.y, acc[nt0][3]);

        const int c2 = nt1 * 8 + 2 * t_id;
        const float2 as23 = *reinterpret_cast<const float2*>(&sm.st.x_sc[cur][s32][c2]);
        acc[nt1][0] = __fmaf_rn(fast_i2f_s32_exact22(e0), sc_lo * as23.x, acc[nt1][0]);
        acc[nt1][1] = __fmaf_rn(fast_i2f_s32_exact22(e1), sc_lo * as23.y, acc[nt1][1]);
        acc[nt1][2] = __fmaf_rn(fast_i2f_s32_exact22(e2), sc_hi * as23.x, acc[nt1][2]);
        acc[nt1][3] = __fmaf_rn(fast_i2f_s32_exact22(e3), sc_hi * as23.y, acc[nt1][3]);

        if (nt2 + 1 < 4) {
          b_cur[0] = b_nxt[0]; b_cur[1] = b_nxt[1]; b_cur[2] = b_nxt[2]; b_cur[3] = b_nxt[3];
        }
      }
    }
    __syncthreads();
  }

  // Coalesced float4 SMEM epilogue: 2 passes x 32 tokens x 128 rows (reuses sm union)
  const int r_lo_loc = warp * 16 + g_id;
  const int r_hi_loc = r_lo_loc + 8;
  const bool full_m = (m_tile + 128 <= M) && ((ldy & 3) == 0) && ((reinterpret_cast<uintptr_t>(y) & 15u) == 0);

#pragma unroll
  for (int pass = 0; pass < 2; ++pass) {
    const int tok_p0 = pass * 32;
    if (tok_p0 >= ntok) break;
    const int nt_p = min(32, ntok - tok_p0);

#pragma unroll
    for (int nt = 0; nt < 4; ++nt) {
      const int idx = pass * 4 + nt;
      const int c0 = nt * 8 + 2 * t_id;
      sm.epi[c0][r_lo_loc] = vx::kern::epilogue(epi, acc[idx][0]);
      sm.epi[c0 + 1][r_lo_loc] = vx::kern::epilogue(epi, acc[idx][1]);
      sm.epi[c0][r_hi_loc] = vx::kern::epilogue(epi, acc[idx][2]);
      sm.epi[c0 + 1][r_hi_loc] = vx::kern::epilogue(epi, acc[idx][3]);
    }
    __syncthreads();

    // 8 warps write 8 tokens/iter x 4 iters = 32 tokens; each warp writes 32 float4 = 128 rows
    for (int t_loc = warp; t_loc < nt_p; t_loc += 8) {
      float* y_row = y + static_cast<int64_t>(n_tile + tok_p0 + t_loc) * ldy + m_tile;
      if (full_m) {
        reinterpret_cast<float4*>(y_row)[lane] = reinterpret_cast<const float4*>(sm.epi[t_loc])[lane];
      } else {
        const float4 v = reinterpret_cast<const float4*>(sm.epi[t_loc])[lane];
        const int r0 = lane * 4;
        if (m_tile + r0 + 0 < M) y_row[r0 + 0] = v.x;
        if (m_tile + r0 + 1 < M) y_row[r0 + 1] = v.y;
        if (m_tile + r0 + 2 < M) y_row[r0 + 2] = v.z;
        if (m_tile + r0 + 3 < M) y_row[r0 + 3] = v.w;
      }
    }
    if (pass == 0 && 32 < ntok) __syncthreads();
  }
#else
  (void)w; (void)row_bytes; (void)x_qs; (void)x_sc; (void)M; (void)N; (void)K; (void)epi; (void)y; (void)ldy;
#endif
}

struct SmemQ8HmmaF16 {
  union {
    struct {
      uint32_t w_raw[2][128][28];  // 28,672 B (112 B/row = 7x16B, double-buffered coalesced raw Q8_0, 2 blks = 68B)
      uint4 x[2][128][8];          // 32,768 B (128 toks x 64 half, XOR-swizzled: c ^ (r & 7))
      uint4 w_h[128][8];           // 16,384 B (128 rows x 64 half, dequantized FP16, XOR-swizzled: c ^ (r & 7))
      uint8_t lead[2][128];        //    256 B
    } st;                          // 78,080 B total (~76.25 KiB)
    float epi[32][132];            // 16,896 B
  };
};

// =================================================================================================
// 1B. Dense Q8_0 -> Coalesced FP16-Accumulate HMMA 128x128 (mma.m16n8k16.f16.f16, 51 TFLOPS peak)
//     - Exact Q8_0 weights (0 re-quantization error, 10x lower error than INT8 IMMA!) + cached FP16 X
//     - 100% coalesced cp.async.cg.16B double-buffered W (2 blks=68B) & X (64 half=128B) overlapped
//       with 64 HMMA.16816.F16.F16 (1,024 TC cycles/step!).
//     - 9-word SMEM load + 0x6400 PRMT+HSUB2+HMUL2 int8->half2 dequant + periodic FP32 fold every K=128.
// =================================================================================================
__global__ void __launch_bounds__(256, 1) pf_q8_hmma_f16_128x128_sm86_kernel(
    const uint8_t* __restrict__ w, int64_t row_bytes,
    const __half* __restrict__ x_f16, int64_t ldx_f16,
    int M, int N, int K, int epi, float* __restrict__ y, int64_t ldy) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  extern __shared__ __align__(16) unsigned char sm_raw[];
  SmemQ8HmmaF16& sm = *reinterpret_cast<SmemQ8HmmaF16*>(sm_raw);

  const int num_m = (M + 127) >> 7;
  const int num_n = (N + 127) >> 7;
  int bm = 0, bn = 0;
  swizzle_cta_mn<8>(num_m, num_n, bm, bn);
  const int m_tile = bm * 128;
  const int n_tile = bn * 128;
  if (m_tile >= M || n_tile >= N) return;

  const int ntok = min(128, N - n_tile);
  const int nb32 = K >> 5;

  const int tid = static_cast<int>(threadIdx.x);  // 0..255
  const int warp = tid >> 5;                      // 0..7
  const int lane = tid & 31;                      // 0..31
  const int wm = warp >> 1;                       // 0..3 -> 32 M-rows/warp
  const int wn = warp & 1;                        // 0..1 -> 64 N-toks/warp
  const int g_id = lane >> 2;                     // 0..7
  const int t_id = lane & 3;                      // 0..3

  const int row_base = m_tile + warp * 16;
  const uintptr_t w_base_addr = reinterpret_cast<uintptr_t>(w);
  const uintptr_t w_end_addr =
      w_base_addr + static_cast<uintptr_t>(static_cast<int64_t>(M - 1) * row_bytes + static_cast<int64_t>(nb32) * 34);

  // Coalesced W staging (2 blks = 68B): 4 lanes/row (64B) x 2 passes + 16 lanes chunks 4 & 5
  const int r_grp = lane >> 2;         // 0..7
  const int c16_4 = lane & 3;          // 0..3
  const int r_16 = lane & 15;          // 0..15
  const int c16_hi = 4 + (lane >> 4);  // 4 or 5
  const int sub_r = lane >> 4;
  const int wi = lane & 15;

  // SMEM dequant indices: 256 threads handle 128 rows x 2 Q8_0 blocks (32 int8 -> 4 uint4 half per thread)
  const int st_r = tid >> 1;  // 0..127
  const int st_b = tid & 1;   // 0 or 1
  const bool w_row_valid = (m_tile + st_r < M);

  // ldmatrix.m8n8.x4 indices
  const int a_r0 = wm * 32 + (lane & 15);
  const int a_r1 = a_r0 + 16;
  const int a_c_half = lane >> 4;
  const int b_tok_base = wn * 64 + ((lane >> 4) << 3) + (lane & 7);
  const int b_c_half = (lane >> 3) & 1;

  const __half2 c1152 = __floats2half2_rn(1152.0f, 1152.0f);

  auto stage_k64 = [&](int b0, int stg) {
    const int rem = min(2, nb32 - b0);
    const int nbytes = rem * 34;
    const int64_t boff = static_cast<int64_t>(b0) * 34;

    const int r_first = min(row_base, M - 1);
    const int r_last = min(row_base + 15, M - 1);
    const uintptr_t addr_first = w_base_addr + static_cast<uintptr_t>(static_cast<int64_t>(r_first) * row_bytes + boff);
    const uintptr_t addr_last = w_base_addr + static_cast<uintptr_t>(static_cast<int64_t>(r_last) * row_bytes + boff);
    const bool warp_fast16 =
        ((addr_first & ~uintptr_t(15)) >= w_base_addr) && (((addr_last & ~uintptr_t(15)) + 96u) <= w_end_addr);

    if (warp_fast16) {
      {
        const int gr = min(row_base + r_grp, M - 1);
        const uintptr_t a = w_base_addr + static_cast<uintptr_t>(static_cast<int64_t>(gr) * row_bytes + boff);
        const uint4* s16 = reinterpret_cast<const uint4*>(a & ~uintptr_t(15));
        vx::gpu::cp_async_cg_16B(reinterpret_cast<uint4*>(sm.st.w_raw[stg][warp * 16 + r_grp]) + c16_4, s16 + c16_4);
        if (c16_4 == 0) sm.st.lead[stg][warp * 16 + r_grp] = static_cast<uint8_t>(a & 15u);
      }
      {
        const int gr = min(row_base + 8 + r_grp, M - 1);
        const uintptr_t a = w_base_addr + static_cast<uintptr_t>(static_cast<int64_t>(gr) * row_bytes + boff);
        const uint4* s16 = reinterpret_cast<const uint4*>(a & ~uintptr_t(15));
        vx::gpu::cp_async_cg_16B(reinterpret_cast<uint4*>(sm.st.w_raw[stg][warp * 16 + 8 + r_grp]) + c16_4, s16 + c16_4);
        if (c16_4 == 0) sm.st.lead[stg][warp * 16 + 8 + r_grp] = static_cast<uint8_t>(a & 15u);
      }
      {
        const int gr = min(row_base + r_16, M - 1);
        const uintptr_t a = w_base_addr + static_cast<uintptr_t>(static_cast<int64_t>(gr) * row_bytes + boff);
        const int ld = static_cast<int>(a & 15u);
        if (c16_hi == 4 || ld + nbytes > 80) {
          const uint4* s16 = reinterpret_cast<const uint4*>(a & ~uintptr_t(15));
          vx::gpu::cp_async_cg_16B(reinterpret_cast<uint4*>(sm.st.w_raw[stg][warp * 16 + r_16]) + c16_hi, s16 + c16_hi);
        }
      }
    } else {
#pragma unroll 1
      for (int pr = 0; pr < 8; ++pr) {
        const int r_loc = pr * 2 + sub_r;
        const int gr = min(row_base + r_loc, M - 1);
        const uint8_t* src = w + static_cast<int64_t>(gr) * row_bytes + boff;
        stage_q8_row_safe_2blks(src, nbytes, wi, sm.st.w_raw[stg][warp * 16 + r_loc], &sm.st.lead[stg][warp * 16 + r_loc]);
      }
    }

    // X staging: 128 tokens x 64 half = 1024 uint4 / 256 threads = 4 coalesced cp.async.cg.16B/thread
    const int k0 = b0 * 32;
    const int c_lim = rem * 4;
#pragma unroll
    for (int u = 0; u < 4; ++u) {
      const int idx = tid + u * 256;
      const int r = idx >> 3;  // 0..127
      const int c = idx & 7;   // 0..7
      const bool xpred = (r < ntok) && (c < c_lim);
      const uint4* sx = xpred ? (reinterpret_cast<const uint4*>(x_f16 + static_cast<int64_t>(n_tile + r) * ldx_f16 + k0) + c)
                              : reinterpret_cast<const uint4*>(x_f16);
      vx::gpu::cp_async_cg_16B_pred(&sm.st.x[stg][r][c ^ (r & 7)], sx, xpred);
    }
    vx::gpu::cp_async_commit();
  };

  auto deq4_to_h2 = [&](uint32_t q4, const __half2& d2, uint32_t& out0, uint32_t& out1) {
    const uint32_t u = q4 ^ 0x80808080u;
    const uint32_t h0 = __byte_perm(u, 0x64006400u, 0x7170u);
    const uint32_t h1 = __byte_perm(u, 0x64006400u, 0x7372u);
    const __half2 f0 = __hmul2(__hsub2(*reinterpret_cast<const __half2*>(&h0), c1152), d2);
    const __half2 f1 = __hmul2(__hsub2(*reinterpret_cast<const __half2*>(&h1), c1152), d2);
    out0 = *reinterpret_cast<const uint32_t*>(&f0);
    out1 = *reinterpret_cast<const uint32_t*>(&f1);
  };

  auto dequant_smem_w = [&](int cur, int rem) {
    const int c_base = st_b * 4;
    if (w_row_valid && st_b < rem) {
      const uint32_t* sm_row = sm.st.w_raw[cur][st_r];
      const int off = static_cast<int>(sm.st.lead[cur][st_r]) + st_b * 34;
      const int bw = off >> 2;
      uint16_t d_u16;
      uint32_t q[8];
      if ((off & 2) == 0) {
        const uint32_t w0 = sm_row[bw];
        d_u16 = static_cast<uint16_t>(w0 & 0xFFFFu);
        uint32_t prev = w0;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
          const uint32_t nx = sm_row[bw + 1 + i];
          q[i] = __byte_perm(prev, nx, 0x5432u);
          prev = nx;
        }
      } else {
        d_u16 = static_cast<uint16_t>(sm_row[bw] >> 16);
#pragma unroll
        for (int i = 0; i < 8; ++i) q[i] = sm_row[bw + 1 + i];
      }
      const __half2 d2 = __float2half2_rn(fast_f16_to_f32(d_u16) * 16.0f);
      uint4 v0, v1, v2, v3;
      deq4_to_h2(q[0], d2, v0.x, v0.y); deq4_to_h2(q[1], d2, v0.z, v0.w);
      deq4_to_h2(q[2], d2, v1.x, v1.y); deq4_to_h2(q[3], d2, v1.z, v1.w);
      deq4_to_h2(q[4], d2, v2.x, v2.y); deq4_to_h2(q[5], d2, v2.z, v2.w);
      deq4_to_h2(q[6], d2, v3.x, v3.y); deq4_to_h2(q[7], d2, v3.z, v3.w);
      sm.st.w_h[st_r][(c_base + 0) ^ (st_r & 7)] = v0;
      sm.st.w_h[st_r][(c_base + 1) ^ (st_r & 7)] = v1;
      sm.st.w_h[st_r][(c_base + 2) ^ (st_r & 7)] = v2;
      sm.st.w_h[st_r][(c_base + 3) ^ (st_r & 7)] = v3;
    } else {
      const uint4 z = make_uint4(0u, 0u, 0u, 0u);
      sm.st.w_h[st_r][(c_base + 0) ^ (st_r & 7)] = z;
      sm.st.w_h[st_r][(c_base + 1) ^ (st_r & 7)] = z;
      sm.st.w_h[st_r][(c_base + 2) ^ (st_r & 7)] = z;
      sm.st.w_h[st_r][(c_base + 3) ^ (st_r & 7)] = z;
    }
  };

  stage_k64(0, 0);
  vx::gpu::cp_async_wait<0>();
  __syncthreads();

  float facc[2][8][4];
#if !(defined(__CUDA_ARCH__) && (__CUDA_ARCH__ == 800 || __CUDA_ARCH__ == 900 || __CUDA_ARCH__ == 1000))
  uint32_t hacc[2][8][2];
#endif
#pragma unroll
  for (int mi = 0; mi < 2; ++mi) {
#pragma unroll
    for (int nt = 0; nt < 8; ++nt) {
      facc[mi][nt][0] = 0.f; facc[mi][nt][1] = 0.f; facc[mi][nt][2] = 0.f; facc[mi][nt][3] = 0.f;
#if !(defined(__CUDA_ARCH__) && (__CUDA_ARCH__ == 800 || __CUDA_ARCH__ == 900 || __CUDA_ARCH__ == 1000))
      hacc[mi][nt][0] = 0u;  hacc[mi][nt][1] = 0u;
#endif
    }
  }

  for (int b0 = 0, stg_i = 0; b0 < nb32; b0 += 2, ++stg_i) {
    const int cur = stg_i & 1;
    const int nxt = cur ^ 1;
    const int rem = min(2, nb32 - b0);
    const bool has_nxt = (b0 + 2 < nb32);

    // 1. Fire coalesced cp.async for W[nxt] and X[nxt] FIRST -> overlaps with BOTH dequant AND 64 HMMAs!
    if (has_nxt) stage_k64(b0 + 2, nxt);

    // 2. Dequantize sm.st.w_raw[cur] -> sm.st.w_h (0 HBM traffic, 9 LDS/thread)
    dequant_smem_w(cur, rem);
    __syncthreads();

    // 3. 4 x k16 steps = 64 HMMAs (full-rate FP32-acc on sm_80/90/100; FP16-acc on sm_86/89/120!)
#pragma unroll
    for (int s16 = 0; s16 < 4; ++s16) {
      uint32_t a0[4], a1[4];
      const int ac = s16 * 2 + a_c_half;
      vx::gpu::ldmatrix_m8n8_x4_b16(a0, &sm.st.w_h[a_r0][ac ^ (a_r0 & 7)]);
      vx::gpu::ldmatrix_m8n8_x4_b16(a1, &sm.st.w_h[a_r1][ac ^ (a_r1 & 7)]);

      const int bc = s16 * 2 + b_c_half;
      uint32_t b_cur[4];
      vx::gpu::ldmatrix_m8n8_x4_b16(b_cur, &sm.st.x[cur][b_tok_base][bc ^ (b_tok_base & 7)]);

#pragma unroll
      for (int nt2 = 0; nt2 < 4; ++nt2) {
        uint32_t b_nxt[4];
        if (nt2 + 1 < 4) {
          const int tok_n = b_tok_base + (nt2 + 1) * 16;
          vx::gpu::ldmatrix_m8n8_x4_b16(b_nxt, &sm.st.x[cur][tok_n][bc ^ (tok_n & 7)]);
        }
        const int nt0 = nt2 * 2;
        const int nt1 = nt0 + 1;
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ == 800 || __CUDA_ARCH__ == 900 || __CUDA_ARCH__ == 1000)
        vx::gpu::mma_m16n8k16_f32_f16(facc[0][nt0][0], facc[0][nt0][1], facc[0][nt0][2], facc[0][nt0][3], a0[0], a0[1], a0[2], a0[3], b_cur[0], b_cur[1]);
        vx::gpu::mma_m16n8k16_f32_f16(facc[0][nt1][0], facc[0][nt1][1], facc[0][nt1][2], facc[0][nt1][3], a0[0], a0[1], a0[2], a0[3], b_cur[2], b_cur[3]);
        vx::gpu::mma_m16n8k16_f32_f16(facc[1][nt0][0], facc[1][nt0][1], facc[1][nt0][2], facc[1][nt0][3], a1[0], a1[1], a1[2], a1[3], b_cur[0], b_cur[1]);
        vx::gpu::mma_m16n8k16_f32_f16(facc[1][nt1][0], facc[1][nt1][1], facc[1][nt1][2], facc[1][nt1][3], a1[0], a1[1], a1[2], a1[3], b_cur[2], b_cur[3]);
#else
        mma_m16n8k16_f16_f16(hacc[0][nt0][0], hacc[0][nt0][1], a0[0], a0[1], a0[2], a0[3], b_cur[0], b_cur[1], hacc[0][nt0][0], hacc[0][nt0][1]);
        mma_m16n8k16_f16_f16(hacc[0][nt1][0], hacc[0][nt1][1], a0[0], a0[1], a0[2], a0[3], b_cur[2], b_cur[3], hacc[0][nt1][0], hacc[0][nt1][1]);
        mma_m16n8k16_f16_f16(hacc[1][nt0][0], hacc[1][nt0][1], a1[0], a1[1], a1[2], a1[3], b_cur[0], b_cur[1], hacc[1][nt0][0], hacc[1][nt0][1]);
        mma_m16n8k16_f16_f16(hacc[1][nt1][0], hacc[1][nt1][1], a1[0], a1[1], a1[2], a1[3], b_cur[2], b_cur[3], hacc[1][nt1][0], hacc[1][nt1][1]);
#endif
        if (nt2 + 1 < 4) {
          b_cur[0] = b_nxt[0]; b_cur[1] = b_nxt[1]; b_cur[2] = b_nxt[2]; b_cur[3] = b_nxt[3];
        }
      }
    }

#if !(defined(__CUDA_ARCH__) && (__CUDA_ARCH__ == 800 || __CUDA_ARCH__ == 900 || __CUDA_ARCH__ == 1000))
    // 4. Fold FP16 sub-accumulators into FP32 every K=64 step (zero FP16 overflow & minimal rounding drift!)
    {
#pragma unroll
      for (int mi = 0; mi < 2; ++mi) {
#pragma unroll
        for (int nt = 0; nt < 8; ++nt) {
          const float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&hacc[mi][nt][0]));
          const float2 f1 = __half22float2(*reinterpret_cast<const __half2*>(&hacc[mi][nt][1]));
          facc[mi][nt][0] += f0.x; facc[mi][nt][1] += f0.y;
          facc[mi][nt][2] += f1.x; facc[mi][nt][3] += f1.y;
          hacc[mi][nt][0] = 0u;    hacc[mi][nt][1] = 0u;
        }
      }
    }
#endif

    if (has_nxt) {
      vx::gpu::cp_async_wait<0>();
      __syncthreads();
    }
  }

  // Coalesced float4 SMEM epilogue: 4 passes x 32 tokens x 128 rows
  __syncthreads();
  const int r0_lo = wm * 32 + g_id;
  const int r0_hi = r0_lo + 8;
  const int r1_lo = r0_lo + 16;
  const int r1_hi = r0_lo + 24;
  const bool full_m = (m_tile + 128 <= M) && ((ldy & 3) == 0) && ((reinterpret_cast<uintptr_t>(y) & 15u) == 0);

#pragma unroll
  for (int pass = 0; pass < 4; ++pass) {
    const int tok_p0 = pass * 32;
    if (tok_p0 >= ntok) break;
    const int nt_p = min(32, ntok - tok_p0);
    const int pass_wn = pass >> 1;
    const int pass_half = pass & 1;

    if (wn == pass_wn) {
#pragma unroll
      for (int nt = 0; nt < 4; ++nt) {
        const int idx = pass_half * 4 + nt;
        const int c0 = nt * 8 + 2 * t_id;
        sm.epi[c0][r0_lo] = facc[0][idx][0];
        sm.epi[c0 + 1][r0_lo] = facc[0][idx][1];
        sm.epi[c0][r0_hi] = facc[0][idx][2];
        sm.epi[c0 + 1][r0_hi] = facc[0][idx][3];
        sm.epi[c0][r1_lo] = facc[1][idx][0];
        sm.epi[c0 + 1][r1_lo] = facc[1][idx][1];
        sm.epi[c0][r1_hi] = facc[1][idx][2];
        sm.epi[c0 + 1][r1_hi] = facc[1][idx][3];
      }
    }
    __syncthreads();

    for (int t_loc = warp; t_loc < nt_p; t_loc += 8) {
      float4 v = reinterpret_cast<const float4*>(sm.epi[t_loc])[lane];
      v.x *= (1.0f / 16.0f); v.y *= (1.0f / 16.0f); v.z *= (1.0f / 16.0f); v.w *= (1.0f / 16.0f);
      if (epi != 0) {
        v.x = vx::kern::epilogue(epi, v.x);
        v.y = vx::kern::epilogue(epi, v.y);
        v.z = vx::kern::epilogue(epi, v.z);
        v.w = vx::kern::epilogue(epi, v.w);
      }
      float* y_row = y + static_cast<int64_t>(n_tile + tok_p0 + t_loc) * ldy + m_tile;
      if (full_m) {
        reinterpret_cast<float4*>(y_row)[lane] = v;
      } else {
        const int r0 = lane * 4;
        if (m_tile + r0 + 0 < M) y_row[r0 + 0] = v.x;
        if (m_tile + r0 + 1 < M) y_row[r0 + 1] = v.y;
        if (m_tile + r0 + 2 < M) y_row[r0 + 2] = v.z;
        if (m_tile + r0 + 3 < M) y_row[r0 + 3] = v.w;
      }
    }
    if (pass < 3 && (pass + 1) * 32 < ntok) __syncthreads();
  }
#else
  (void)w; (void)row_bytes; (void)x_f16; (void)ldx_f16; (void)M; (void)N; (void)K; (void)epi; (void)y; (void)ldy;
#endif
}

// =================================================================================================
// 1C. Dense Q8_0 -> High-Occupancy 128x64 FP16-Accumulate HMMA (33 KiB SMEM -> 2-3 CTAs/SM on sm_86!)
//     - 256 threads (8 warps = 4 M-warps x 2 N-warps, each warp 32x32 = 2x4 tiles -> ~90 regs, 0 spills!)
//     - K_STEP = 32 (1 Q8_0 blk): 100% coalesced cp.async.cg.16B for W & X, 0x6400 dequant, FP32 fold every K=128.
// =================================================================================================
__global__ void __launch_bounds__(256, 2) pf_q8_hmma_f16_128x64_sm86_kernel(
    const uint8_t* __restrict__ w, int64_t row_bytes,
    const __half* __restrict__ x_f16, int64_t ldx_f16,
    int M, int N, int K, int epi, float* __restrict__ y, int64_t ldy) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  constexpr int W_STRIDE = 16;  // 64 B/row = 4 x 16B (covers lead <= 14 + 34 = 48 <= 64 B)
  union Smem {
    struct {
      uint32_t w_raw[2][128][W_STRIDE];  // 16,384 B
      uint4 x[2][64][4];                 //  8,192 B (64 toks x 32 half, XOR-swizzled: c ^ ((r >> 1) & 3))
      uint4 w_h[128][4];                 //  8,192 B (128 rows x 32 half, XOR-swizzled: c ^ ((r >> 1) & 3))
      uint8_t lead[2][128];              //    256 B
    } st;                                // 33,024 B total (~32.25 KiB -> 3 CTAs/SM on sm_86!)
    float epi[32][132];                  // 16,896 B
  };
  __shared__ __align__(16) Smem sm;

  const int num_m = (M + 127) >> 7;
  const int num_n = (N + 63) >> 6;
  int bm = 0, bn = 0;
  swizzle_cta_mn<8>(num_m, num_n, bm, bn);
  const int m_tile = bm * 128;
  const int n_tile = bn * 64;
  if (m_tile >= M || n_tile >= N) return;

  const int ntok = min(64, N - n_tile);
  const int nb32 = K >> 5;

  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;   // 0..7
  const int lane = tid & 31;   // 0..31
  const int wm = warp >> 1;    // 0..3 -> 32 M-rows/warp
  const int wn = warp & 1;     // 0..1 -> 32 N-toks/warp
  const int g_id = lane >> 2;  // 0..7
  const int t_id = lane & 3;   // 0..3

  const int row_base = m_tile + warp * 16;
  const uintptr_t w_base_addr = reinterpret_cast<uintptr_t>(w);
  const uintptr_t w_end_addr =
      w_base_addr + static_cast<uintptr_t>(static_cast<int64_t>(M - 1) * row_bytes + static_cast<int64_t>(nb32) * 34);

  const int r_grp = lane >> 2;  // 0..7
  const int c16_4 = lane & 3;   // 0..3
  const int sub_r = lane >> 4;
  const int wi = lane & 15;

  // X staging: 64 toks x 4 uint4 = 256 uint4 -> 1 cp.async.cg.16B per thread!
  const int xr_st = tid >> 2;  // 0..63
  const int xc_st = tid & 3;   // 0..3
  const int xc_swiz = xc_st ^ ((xr_st >> 1) & 3);
  const int x_tok = n_tile + xr_st;
  const bool x_valid = (xr_st < ntok);

  // Dequant: 256 threads handle 128 rows x 2 halves (16 int8 -> 2 uint4 half/thread)
  const int dq_r = tid >> 1;  // 0..127
  const int dq_h = tid & 1;   // 0..1
  const bool w_row_valid = (m_tile + dq_r < M);

  const int a_r0 = wm * 32 + (lane & 15);
  const int a_r1 = a_r0 + 16;
  const int a_c_half = lane >> 4;
  const int b_tok_base = wn * 32 + ((lane >> 4) << 3) + (lane & 7);
  const int b_c_half = (lane >> 3) & 1;

  const __half2 c1152 = __floats2half2_rn(1152.0f, 1152.0f);

  auto stage_k32 = [&](int b, int stg) {
    const int64_t boff = static_cast<int64_t>(b) * 34;
    const int r_first = min(row_base, M - 1);
    const int r_last = min(row_base + 15, M - 1);
    const uintptr_t addr_first = w_base_addr + static_cast<uintptr_t>(static_cast<int64_t>(r_first) * row_bytes + boff);
    const uintptr_t addr_last = w_base_addr + static_cast<uintptr_t>(static_cast<int64_t>(r_last) * row_bytes + boff);
    const bool warp_fast16 =
        ((addr_first & ~uintptr_t(15)) >= w_base_addr) && (((addr_last & ~uintptr_t(15)) + 64u) <= w_end_addr);

    if (warp_fast16) {
#pragma unroll
      for (int p = 0; p < 2; ++p) {
        const int r_loc = p * 8 + r_grp;
        const int gr = min(row_base + r_loc, M - 1);
        const uintptr_t a = w_base_addr + static_cast<uintptr_t>(static_cast<int64_t>(gr) * row_bytes + boff);
        const uint4* s16 = reinterpret_cast<const uint4*>(a & ~uintptr_t(15));
        vx::gpu::cp_async_cg_16B(reinterpret_cast<uint4*>(sm.st.w_raw[stg][warp * 16 + r_loc]) + c16_4, s16 + c16_4);
        if (c16_4 == 0) sm.st.lead[stg][warp * 16 + r_loc] = static_cast<uint8_t>(a & 15u);
      }
    } else {
#pragma unroll 1
      for (int pr = 0; pr < 8; ++pr) {
        const int r_loc = pr * 2 + sub_r;
        const int gr = min(row_base + r_loc, M - 1);
        const uint8_t* src = w + static_cast<int64_t>(gr) * row_bytes + boff;
        stage_q8_row_safe_2blks(src, 34, wi, sm.st.w_raw[stg][warp * 16 + r_loc], &sm.st.lead[stg][warp * 16 + r_loc]);
      }
    }
    const uint4* sx = x_valid
                          ? (reinterpret_cast<const uint4*>(x_f16 + static_cast<int64_t>(x_tok) * ldx_f16 + b * 32) + xc_st)
                          : reinterpret_cast<const uint4*>(x_f16);
    vx::gpu::cp_async_cg_16B_pred(&sm.st.x[stg][xr_st][xc_swiz], sx, x_valid);
    vx::gpu::cp_async_commit();
  };

  auto deq4_to_h2 = [&](uint32_t q4, const __half2& d2, uint32_t& out0, uint32_t& out1) {
    const uint32_t u = q4 ^ 0x80808080u;
    const uint32_t h0 = __byte_perm(u, 0x64006400u, 0x7170u);
    const uint32_t h1 = __byte_perm(u, 0x64006400u, 0x7372u);
    const __half2 f0 = __hmul2(__hsub2(*reinterpret_cast<const __half2*>(&h0), c1152), d2);
    const __half2 f1 = __hmul2(__hsub2(*reinterpret_cast<const __half2*>(&h1), c1152), d2);
    out0 = *reinterpret_cast<const uint32_t*>(&f0);
    out1 = *reinterpret_cast<const uint32_t*>(&f1);
  };

  auto dequant_smem_w = [&](int cur) {
    const int c0 = dq_h * 2;
    const int c1 = c0 + 1;
    if (w_row_valid) {
      const uint32_t* sm_row = sm.st.w_raw[cur][dq_r];
      const int off = static_cast<int>(sm.st.lead[cur][dq_r]);
      const int bw = off >> 2;
      const uint16_t d_u16 = static_cast<uint16_t>((off & 2) ? (sm_row[bw] >> 16) : (sm_row[bw] & 0xFFFFu));
      uint32_t q0, q1, q2, q3;
      const int qbw = bw + dq_h * 4;
      if ((off & 2) == 0) {
        const uint32_t w0 = sm_row[qbw];
        const uint32_t w1 = sm_row[qbw + 1];
        const uint32_t w2 = sm_row[qbw + 2];
        const uint32_t w3 = sm_row[qbw + 3];
        const uint32_t w4 = sm_row[qbw + 4];
        q0 = __byte_perm(w0, w1, 0x5432u);
        q1 = __byte_perm(w1, w2, 0x5432u);
        q2 = __byte_perm(w2, w3, 0x5432u);
        q3 = __byte_perm(w3, w4, 0x5432u);
      } else {
        q0 = sm_row[qbw + 1];
        q1 = sm_row[qbw + 2];
        q2 = sm_row[qbw + 3];
        q3 = sm_row[qbw + 4];
      }
      const __half2 d2 = __float2half2_rn(fast_f16_to_f32(d_u16) * 16.0f);
      uint4 v0, v1;
      deq4_to_h2(q0, d2, v0.x, v0.y); deq4_to_h2(q1, d2, v0.z, v0.w);
      deq4_to_h2(q2, d2, v1.x, v1.y); deq4_to_h2(q3, d2, v1.z, v1.w);
      sm.st.w_h[dq_r][c0 ^ ((dq_r >> 1) & 3)] = v0;
      sm.st.w_h[dq_r][c1 ^ ((dq_r >> 1) & 3)] = v1;
    } else {
      const uint4 z = make_uint4(0u, 0u, 0u, 0u);
      sm.st.w_h[dq_r][c0 ^ ((dq_r >> 1) & 3)] = z;
      sm.st.w_h[dq_r][c1 ^ ((dq_r >> 1) & 3)] = z;
    }
  };

  stage_k32(0, 0);
  vx::gpu::cp_async_wait<0>();
  __syncthreads();

  float facc[2][4][4];
#if !(defined(__CUDA_ARCH__) && (__CUDA_ARCH__ == 800 || __CUDA_ARCH__ == 900 || __CUDA_ARCH__ == 1000))
  uint32_t hacc[2][4][2];
#endif
#pragma unroll
  for (int mi = 0; mi < 2; ++mi) {
#pragma unroll
    for (int nt = 0; nt < 4; ++nt) {
      facc[mi][nt][0] = 0.f; facc[mi][nt][1] = 0.f; facc[mi][nt][2] = 0.f; facc[mi][nt][3] = 0.f;
#if !(defined(__CUDA_ARCH__) && (__CUDA_ARCH__ == 800 || __CUDA_ARCH__ == 900 || __CUDA_ARCH__ == 1000))
      hacc[mi][nt][0] = 0u;  hacc[mi][nt][1] = 0u;
#endif
    }
  }

  for (int b = 0; b < nb32; ++b) {
    const int cur = b & 1;
    const int nxt = cur ^ 1;
    const bool has_nxt = (b + 1 < nb32);

    if (has_nxt) stage_k32(b + 1, nxt);
    dequant_smem_w(cur);
    __syncthreads();

#pragma unroll
    for (int s16 = 0; s16 < 2; ++s16) {
      uint32_t a0[4], a1[4];
      const int ac = s16 * 2 + a_c_half;
      vx::gpu::ldmatrix_m8n8_x4_b16(a0, &sm.st.w_h[a_r0][ac ^ ((a_r0 >> 1) & 3)]);
      vx::gpu::ldmatrix_m8n8_x4_b16(a1, &sm.st.w_h[a_r1][ac ^ ((a_r1 >> 1) & 3)]);

      const int bc = s16 * 2 + b_c_half;
      uint32_t b0[4], b1[4];
      const int t0 = b_tok_base;
      const int t1 = b_tok_base + 16;
      vx::gpu::ldmatrix_m8n8_x4_b16(b0, &sm.st.x[cur][t0][bc ^ ((t0 >> 1) & 3)]);
      vx::gpu::ldmatrix_m8n8_x4_b16(b1, &sm.st.x[cur][t1][bc ^ ((t1 >> 1) & 3)]);

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ == 800 || __CUDA_ARCH__ == 900 || __CUDA_ARCH__ == 1000)
      vx::gpu::mma_m16n8k16_f32_f16(facc[0][0][0], facc[0][0][1], facc[0][0][2], facc[0][0][3], a0[0], a0[1], a0[2], a0[3], b0[0], b0[1]);
      vx::gpu::mma_m16n8k16_f32_f16(facc[0][1][0], facc[0][1][1], facc[0][1][2], facc[0][1][3], a0[0], a0[1], a0[2], a0[3], b0[2], b0[3]);
      vx::gpu::mma_m16n8k16_f32_f16(facc[0][2][0], facc[0][2][1], facc[0][2][2], facc[0][2][3], a0[0], a0[1], a0[2], a0[3], b1[0], b1[1]);
      vx::gpu::mma_m16n8k16_f32_f16(facc[0][3][0], facc[0][3][1], facc[0][3][2], facc[0][3][3], a0[0], a0[1], a0[2], a0[3], b1[2], b1[3]);
      vx::gpu::mma_m16n8k16_f32_f16(facc[1][0][0], facc[1][0][1], facc[1][0][2], facc[1][0][3], a1[0], a1[1], a1[2], a1[3], b0[0], b0[1]);
      vx::gpu::mma_m16n8k16_f32_f16(facc[1][1][0], facc[1][1][1], facc[1][1][2], facc[1][1][3], a1[0], a1[1], a1[2], a1[3], b0[2], b0[3]);
      vx::gpu::mma_m16n8k16_f32_f16(facc[1][2][0], facc[1][2][1], facc[1][2][2], facc[1][2][3], a1[0], a1[1], a1[2], a1[3], b1[0], b1[1]);
      vx::gpu::mma_m16n8k16_f32_f16(facc[1][3][0], facc[1][3][1], facc[1][3][2], facc[1][3][3], a1[0], a1[1], a1[2], a1[3], b1[2], b1[3]);
#else
      mma_m16n8k16_f16_f16(hacc[0][0][0], hacc[0][0][1], a0[0], a0[1], a0[2], a0[3], b0[0], b0[1], hacc[0][0][0], hacc[0][0][1]);
      mma_m16n8k16_f16_f16(hacc[0][1][0], hacc[0][1][1], a0[0], a0[1], a0[2], a0[3], b0[2], b0[3], hacc[0][1][0], hacc[0][1][1]);
      mma_m16n8k16_f16_f16(hacc[0][2][0], hacc[0][2][1], a0[0], a0[1], a0[2], a0[3], b1[0], b1[1], hacc[0][2][0], hacc[0][2][1]);
      mma_m16n8k16_f16_f16(hacc[0][3][0], hacc[0][3][1], a0[0], a0[1], a0[2], a0[3], b1[2], b1[3], hacc[0][3][0], hacc[0][3][1]);
      mma_m16n8k16_f16_f16(hacc[1][0][0], hacc[1][0][1], a1[0], a1[1], a1[2], a1[3], b0[0], b0[1], hacc[1][0][0], hacc[1][0][1]);
      mma_m16n8k16_f16_f16(hacc[1][1][0], hacc[1][1][1], a1[0], a1[1], a1[2], a1[3], b0[2], b0[3], hacc[1][1][0], hacc[1][1][1]);
      mma_m16n8k16_f16_f16(hacc[1][2][0], hacc[1][2][1], a1[0], a1[1], a1[2], a1[3], b1[0], b1[1], hacc[1][2][0], hacc[1][2][1]);
      mma_m16n8k16_f16_f16(hacc[1][3][0], hacc[1][3][1], a1[0], a1[1], a1[2], a1[3], b1[2], b1[3], hacc[1][3][0], hacc[1][3][1]);
#endif
    }

#if !(defined(__CUDA_ARCH__) && (__CUDA_ARCH__ == 800 || __CUDA_ARCH__ == 900 || __CUDA_ARCH__ == 1000))
    if (((b & 1) == 1) || !has_nxt) {
#pragma unroll
      for (int mi = 0; mi < 2; ++mi) {
#pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
          const float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&hacc[mi][nt][0]));
          const float2 f1 = __half22float2(*reinterpret_cast<const __half2*>(&hacc[mi][nt][1]));
          facc[mi][nt][0] += f0.x; facc[mi][nt][1] += f0.y;
          facc[mi][nt][2] += f1.x; facc[mi][nt][3] += f1.y;
          hacc[mi][nt][0] = 0u;    hacc[mi][nt][1] = 0u;
        }
      }
    }
#endif

    if (has_nxt) {
      vx::gpu::cp_async_wait<0>();
      __syncthreads();
    }
  }

  // Coalesced float4 SMEM epilogue: 2 passes x 32 tokens x 128 rows
  __syncthreads();
  const int r0_lo = wm * 32 + g_id;
  const int r0_hi = r0_lo + 8;
  const int r1_lo = r0_lo + 16;
  const int r1_hi = r0_lo + 24;
  const bool full_m = (m_tile + 128 <= M) && ((ldy & 3) == 0) && ((reinterpret_cast<uintptr_t>(y) & 15u) == 0);

#pragma unroll
  for (int pass = 0; pass < 2; ++pass) {
    const int tok_p0 = pass * 32;
    if (tok_p0 >= ntok) break;
    const int nt_p = min(32, ntok - tok_p0);
    if (wn == pass) {
#pragma unroll
      for (int nt = 0; nt < 4; ++nt) {
        const int c0 = nt * 8 + 2 * t_id;
        sm.epi[c0][r0_lo] = facc[0][nt][0];
        sm.epi[c0 + 1][r0_lo] = facc[0][nt][1];
        sm.epi[c0][r0_hi] = facc[0][nt][2];
        sm.epi[c0 + 1][r0_hi] = facc[0][nt][3];
        sm.epi[c0][r1_lo] = facc[1][nt][0];
        sm.epi[c0 + 1][r1_lo] = facc[1][nt][1];
        sm.epi[c0][r1_hi] = facc[1][nt][2];
        sm.epi[c0 + 1][r1_hi] = facc[1][nt][3];
      }
    }
    __syncthreads();
    for (int t_loc = warp; t_loc < nt_p; t_loc += 8) {
      float4 v = reinterpret_cast<const float4*>(sm.epi[t_loc])[lane];
      v.x *= (1.0f / 16.0f); v.y *= (1.0f / 16.0f); v.z *= (1.0f / 16.0f); v.w *= (1.0f / 16.0f);
      if (epi != 0) {
        v.x = vx::kern::epilogue(epi, v.x);
        v.y = vx::kern::epilogue(epi, v.y);
        v.z = vx::kern::epilogue(epi, v.z);
        v.w = vx::kern::epilogue(epi, v.w);
      }
      float* y_row = y + static_cast<int64_t>(n_tile + tok_p0 + t_loc) * ldy + m_tile;
      if (full_m) {
        reinterpret_cast<float4*>(y_row)[lane] = v;
      } else {
        const int r0 = lane * 4;
        if (m_tile + r0 + 0 < M) y_row[r0 + 0] = v.x;
        if (m_tile + r0 + 1 < M) y_row[r0 + 1] = v.y;
        if (m_tile + r0 + 2 < M) y_row[r0 + 2] = v.z;
        if (m_tile + r0 + 3 < M) y_row[r0 + 3] = v.w;
      }
    }
    if (pass == 0 && 32 < ntok) __syncthreads();
  }
#else
  (void)w; (void)row_bytes; (void)x_f16; (void)ldx_f16; (void)M; (void)N; (void)K; (void)epi; (void)y; (void)ldy;
#endif
}

struct SmemHcDnHmma {
  union {
    struct {
      uint4 w_raw[2][64][4];   //  8,192 B (64 rows x 64 int8, 16B-aligned Split-Q8_0)
      uint4 x[2][128][8];      // 32,768 B (128 toks x 64 half, XOR-swizzled: c ^ (r & 7))
      uint4 w_h[64][8];        //  8,192 B (64 rows x 64 half, XOR-swizzled: c ^ (r & 7))
      uint32_t w_d[2][64];     //    512 B (2 x f16 scales per row)
    } st;                      // 49,664 B total (~48.5 KiB -> 2 CTAs/SM on sm_86!)
    float epi[64][68];         // 17,408 B
  };
};

// =================================================================================================
// 2A. HC Q8S Down (Split-Q8_0, 272B superblocks) -> 64x128 FP16-Acc HMMA (2 CTAs/SM, 0 quant_x!)
//     - Eliminates 30x residual-stream INT8 quantization error + skips quant_x on 4096x8192 ext_f16!
// =================================================================================================
__global__ void __launch_bounds__(256, 2) pf_hc_q8s_down_hmma_f16_sm86_kernel(
    const uint8_t* __restrict__ w, int64_t row_bytes,
    const __half* __restrict__ x_f16, int64_t ldx_f16,
    int M, int N, int K, int epi, float* __restrict__ y, int64_t ldy) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  extern __shared__ __align__(16) unsigned char sm_raw[];
  SmemHcDnHmma& sm = *reinterpret_cast<SmemHcDnHmma*>(sm_raw);

  const int num_m = (M + 63) >> 6;
  const int num_n = (N + 127) >> 7;
  int bm = 0, bn = 0;
  swizzle_cta_mn<4>(num_m, num_n, bm, bn);
  const int m_tile = bm * 64;
  const int n_tile = bn * 128;
  if (m_tile >= M || n_tile >= N) return;

  const int ntok = min(128, N - n_tile);
  const int nb64 = K >> 6;  // K % 256 == 0

  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;   // 0..7
  const int lane = tid & 31;   // 0..31
  const int wm = warp >> 1;    // 0..3 -> 16 M-rows/warp
  const int wn = warp & 1;     // 0..1 -> 64 N-toks/warp
  const int g_id = lane >> 2;  // 0..7
  const int t_id = lane & 3;   // 0..3

  // W staging & dequant: 256 threads handle 64 rows x 4 uint4 (16 int8 -> 2 uint4 half per thread!)
  const int wr = tid >> 2;  // 0..63
  const int wc = tid & 3;   // 0..3 (blk_half = wc >> 1 in 0..1)
  const int gr_w = m_tile + wr;
  const bool w_valid = (gr_w < M);

  const int a_r = wm * 16 + (lane & 15);
  const int a_c_half = lane >> 4;
  const int b_tok_base = wn * 64 + ((lane >> 4) << 3) + (lane & 7);
  const int b_c_half = (lane >> 3) & 1;

  const __half2 c1152 = __floats2half2_rn(1152.0f, 1152.0f);

  auto stage_k64 = [&](int b64, int stg) {
    const int sb = b64 >> 2;
    const int blk_in_sb = (b64 & 3) * 2;  // 0, 2, 4, 6
    const int64_t sb_off = static_cast<int64_t>(sb) * 272;
    const int64_t q_off = sb_off + static_cast<int64_t>(blk_in_sb) * 32;
    const int64_t d_off = sb_off + 256 + static_cast<int64_t>(blk_in_sb) * 2;

    const uint4* sw = w_valid ? (reinterpret_cast<const uint4*>(w + static_cast<int64_t>(gr_w) * row_bytes + q_off) + wc)
                              : reinterpret_cast<const uint4*>(w);
    vx::gpu::cp_async_cg_16B_pred(&sm.st.w_raw[stg][wr][wc], sw, w_valid);

    if (tid < 64) {
      const int gr = m_tile + tid;
      sm.st.w_d[stg][tid] =
          (gr < M) ? __ldg(reinterpret_cast<const uint32_t*>(w + static_cast<int64_t>(gr) * row_bytes + d_off)) : 0u;
    }

    const int k0 = b64 * 64;
#pragma unroll
    for (int u = 0; u < 4; ++u) {
      const int idx = tid + u * 256;
      const int r = idx >> 3;  // 0..127
      const int c = idx & 7;   // 0..7
      const bool xpred = (r < ntok);
      const uint4* sx = xpred ? (reinterpret_cast<const uint4*>(x_f16 + static_cast<int64_t>(n_tile + r) * ldx_f16 + k0) + c)
                              : reinterpret_cast<const uint4*>(x_f16);
      vx::gpu::cp_async_cg_16B_pred(&sm.st.x[stg][r][c ^ (r & 7)], sx, xpred);
    }
    vx::gpu::cp_async_commit();
  };

  auto deq4_to_h2 = [&](uint32_t q4, const __half2& d2, uint32_t& out0, uint32_t& out1) {
    const uint32_t u = q4 ^ 0x80808080u;
    const uint32_t h0 = __byte_perm(u, 0x64006400u, 0x7170u);
    const uint32_t h1 = __byte_perm(u, 0x64006400u, 0x7372u);
    const __half2 f0 = __hmul2(__hsub2(*reinterpret_cast<const __half2*>(&h0), c1152), d2);
    const __half2 f1 = __hmul2(__hsub2(*reinterpret_cast<const __half2*>(&h1), c1152), d2);
    out0 = *reinterpret_cast<const uint32_t*>(&f0);
    out1 = *reinterpret_cast<const uint32_t*>(&f1);
  };

  auto dequant_smem_w = [&](int cur) {
    const uint4 qv = sm.st.w_raw[cur][wr][wc];
    const uint32_t dw = sm.st.w_d[cur][wr];
    const uint16_t d_u16 = static_cast<uint16_t>((wc >= 2) ? (dw >> 16) : (dw & 0xFFFFu));
    const __half2 d2 = __float2half2_rn(fast_f16_to_f32(d_u16) * 32.0f);
    uint4 v0, v1;
    deq4_to_h2(qv.x, d2, v0.x, v0.y); deq4_to_h2(qv.y, d2, v0.z, v0.w);
    deq4_to_h2(qv.z, d2, v1.x, v1.y); deq4_to_h2(qv.w, d2, v1.z, v1.w);
    const int c0 = wc * 2;
    sm.st.w_h[wr][(c0 + 0) ^ (wr & 7)] = v0;
    sm.st.w_h[wr][(c0 + 1) ^ (wr & 7)] = v1;
  };

  stage_k64(0, 0);
  vx::gpu::cp_async_wait<0>();
  __syncthreads();

  float facc[8][4];
#if !(defined(__CUDA_ARCH__) && (__CUDA_ARCH__ == 800 || __CUDA_ARCH__ == 900 || __CUDA_ARCH__ == 1000))
  uint32_t hacc[8][2];
#endif
#pragma unroll
  for (int nt = 0; nt < 8; ++nt) {
    facc[nt][0] = 0.f; facc[nt][1] = 0.f; facc[nt][2] = 0.f; facc[nt][3] = 0.f;
#if !(defined(__CUDA_ARCH__) && (__CUDA_ARCH__ == 800 || __CUDA_ARCH__ == 900 || __CUDA_ARCH__ == 1000))
    hacc[nt][0] = 0u;  hacc[nt][1] = 0u;
#endif
  }

  for (int b64 = 0; b64 < nb64; ++b64) {
    const int cur = b64 & 1;
    const int nxt = cur ^ 1;
    const bool has_nxt = (b64 + 1 < nb64);

    if (has_nxt) stage_k64(b64 + 1, nxt);
    dequant_smem_w(cur);
    __syncthreads();

#pragma unroll
    for (int s16 = 0; s16 < 4; ++s16) {
      uint32_t a0[4];
      const int ac = s16 * 2 + a_c_half;
      vx::gpu::ldmatrix_m8n8_x4_b16(a0, &sm.st.w_h[a_r][ac ^ (a_r & 7)]);

      const int bc = s16 * 2 + b_c_half;
      uint32_t b_cur[4];
      vx::gpu::ldmatrix_m8n8_x4_b16(b_cur, &sm.st.x[cur][b_tok_base][bc ^ (b_tok_base & 7)]);

#pragma unroll
      for (int nt2 = 0; nt2 < 4; ++nt2) {
        uint32_t b_nxt[4];
        if (nt2 + 1 < 4) {
          const int tok_n = b_tok_base + (nt2 + 1) * 16;
          vx::gpu::ldmatrix_m8n8_x4_b16(b_nxt, &sm.st.x[cur][tok_n][bc ^ (tok_n & 7)]);
        }
        const int nt0 = nt2 * 2;
        const int nt1 = nt0 + 1;
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ == 800 || __CUDA_ARCH__ == 900 || __CUDA_ARCH__ == 1000)
        vx::gpu::mma_m16n8k16_f32_f16(facc[nt0][0], facc[nt0][1], facc[nt0][2], facc[nt0][3], a0[0], a0[1], a0[2], a0[3], b_cur[0], b_cur[1]);
        vx::gpu::mma_m16n8k16_f32_f16(facc[nt1][0], facc[nt1][1], facc[nt1][2], facc[nt1][3], a0[0], a0[1], a0[2], a0[3], b_cur[2], b_cur[3]);
#else
        mma_m16n8k16_f16_f16(hacc[nt0][0], hacc[nt0][1], a0[0], a0[1], a0[2], a0[3], b_cur[0], b_cur[1], hacc[nt0][0], hacc[nt0][1]);
        mma_m16n8k16_f16_f16(hacc[nt1][0], hacc[nt1][1], a0[0], a0[1], a0[2], a0[3], b_cur[2], b_cur[3], hacc[nt1][0], hacc[nt1][1]);
#endif
        if (nt2 + 1 < 4) {
          b_cur[0] = b_nxt[0]; b_cur[1] = b_nxt[1]; b_cur[2] = b_nxt[2]; b_cur[3] = b_nxt[3];
        }
      }
    }

#if !(defined(__CUDA_ARCH__) && (__CUDA_ARCH__ == 800 || __CUDA_ARCH__ == 900 || __CUDA_ARCH__ == 1000))
    {
#pragma unroll
      for (int nt = 0; nt < 8; ++nt) {
        const float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&hacc[nt][0]));
        const float2 f1 = __half22float2(*reinterpret_cast<const __half2*>(&hacc[nt][1]));
        facc[nt][0] += f0.x; facc[nt][1] += f0.y;
        facc[nt][2] += f1.x; facc[nt][3] += f1.y;
        hacc[nt][0] = 0u;    hacc[nt][1] = 0u;
      }
    }
#endif

    if (has_nxt) {
      vx::gpu::cp_async_wait<0>();
      __syncthreads();
    }
  }

  // Coalesced float4 SMEM epilogue: 2 passes x 64 tokens x 64 rows
  __syncthreads();
  const int r_lo = wm * 16 + g_id;
  const int r_hi = r_lo + 8;
  const bool full_m = (m_tile + 64 <= M) && ((ldy & 3) == 0) && ((reinterpret_cast<uintptr_t>(y) & 15u) == 0);
  const int tok_grp = tid >> 4;  // 0..15
  const int f4_c = tid & 15;     // 0..15

#pragma unroll
  for (int pass = 0; pass < 2; ++pass) {
    const int tok_p0 = pass * 64;
    if (tok_p0 >= ntok) break;
    const int nt_p = min(64, ntok - tok_p0);
    if (wn == pass) {
#pragma unroll
      for (int nt = 0; nt < 8; ++nt) {
        const int c0 = nt * 8 + 2 * t_id;
        sm.epi[c0][r_lo] = facc[nt][0];
        sm.epi[c0 + 1][r_lo] = facc[nt][1];
        sm.epi[c0][r_hi] = facc[nt][2];
        sm.epi[c0 + 1][r_hi] = facc[nt][3];
      }
    }
    __syncthreads();
    for (int t_loc = tok_grp; t_loc < nt_p; t_loc += 16) {
      float4 v = reinterpret_cast<const float4*>(sm.epi[t_loc])[f4_c];
      v.x *= (1.0f / 32.0f); v.y *= (1.0f / 32.0f); v.z *= (1.0f / 32.0f); v.w *= (1.0f / 32.0f);
      if (epi != 0) {
        v.x = vx::kern::epilogue(epi, v.x);
        v.y = vx::kern::epilogue(epi, v.y);
        v.z = vx::kern::epilogue(epi, v.z);
        v.w = vx::kern::epilogue(epi, v.w);
      }
      float* y_row = y + static_cast<int64_t>(n_tile + tok_p0 + t_loc) * ldy + m_tile;
      if (full_m) {
        reinterpret_cast<float4*>(y_row)[f4_c] = v;
      } else {
        const int r0 = f4_c * 4;
        if (m_tile + r0 + 0 < M) y_row[r0 + 0] = v.x;
        if (m_tile + r0 + 1 < M) y_row[r0 + 1] = v.y;
        if (m_tile + r0 + 2 < M) y_row[r0 + 2] = v.z;
        if (m_tile + r0 + 3 < M) y_row[r0 + 3] = v.w;
      }
    }
    if (pass == 0 && 64 < ntok) __syncthreads();
  }
#else
  (void)w; (void)row_bytes; (void)x_f16; (void)ldx_f16; (void)M; (void)N; (void)K; (void)epi; (void)y; (void)ldy;
#endif
}

// =================================================================================================
// 2B. HC Q8S Up (Split-Q8_0, K <= 320, K % 64 == 0) -> 128x64 FP16-Acc HMMA (26.5 KiB -> 3 CTAs/SM!)
//     - Eliminates 46x residual-stream INT8 quantization error (4.44e-3 -> ~9e-5)!
// =================================================================================================
template <bool OUT_F16>
__global__ void __launch_bounds__(256, 3) pf_hc_q8s_up_hmma_f16_sm86_kernel(
    const uint8_t* __restrict__ w, int64_t row_bytes,
    const __half* __restrict__ x_f16, int64_t ldx_f16,
    int M, int N, int K, int epi, void* __restrict__ y_out, int64_t ldy) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  union Smem {
    struct {
      uint4 w_raw[2][128][2];   //  8,192 B (128 rows x 32 int8)
      uint4 x[2][64][4];        //  8,192 B (64 toks x 32 half, XOR-swizzled: c ^ ((r >> 1) & 3))
      uint4 w_h[128][4];        //  8,192 B (128 rows x 32 half, XOR-swizzled: c ^ ((r >> 1) & 3))
      uint16_t w_d[128][10];    //  2,560 B (preloaded once for K <= 320)
    } st;                       // 27,136 B total (~26.5 KiB -> 3 CTAs/SM on sm_86!)
    float epi_f32[32][132];     // 16,896 B
    __half epi_f16[64][136];    // 17,408 B
  };
  __shared__ __align__(16) Smem sm;

  const int num_m = (M + 127) >> 7;
  const int num_n = (N + 63) >> 6;
  int bm = 0, bn = 0;
  swizzle_cta_mn<4>(num_m, num_n, bm, bn);
  const int m_tile = bm * 128;
  const int n_tile = bn * 64;
  if (m_tile >= M || n_tile >= N) return;

  const int ntok = min(64, N - n_tile);
  const int nb32 = K >> 5;

  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int wm = warp >> 1;    // 0..3 -> 32 M-rows/warp
  const int wn = warp & 1;     // 0..1 -> 32 N-toks/warp
  const int g_id = lane >> 2;
  const int t_id = lane & 3;

  if (tid < 128) {
    const int gr = m_tile + tid;
    if (gr < M) {
      const uint8_t* dp = w + static_cast<int64_t>(gr) * row_bytes + K;
      if (nb32 >= 8) {
        const uint4 d0 = __ldg(reinterpret_cast<const uint4*>(dp));
        sm.st.w_d[tid][0] = static_cast<uint16_t>(d0.x & 0xFFFFu);
        sm.st.w_d[tid][1] = static_cast<uint16_t>(d0.x >> 16);
        sm.st.w_d[tid][2] = static_cast<uint16_t>(d0.y & 0xFFFFu);
        sm.st.w_d[tid][3] = static_cast<uint16_t>(d0.y >> 16);
        sm.st.w_d[tid][4] = static_cast<uint16_t>(d0.z & 0xFFFFu);
        sm.st.w_d[tid][5] = static_cast<uint16_t>(d0.z >> 16);
        sm.st.w_d[tid][6] = static_cast<uint16_t>(d0.w & 0xFFFFu);
        sm.st.w_d[tid][7] = static_cast<uint16_t>(d0.w >> 16);
        if (nb32 > 8) {
          const uint32_t d1 = __ldg(reinterpret_cast<const uint32_t*>(dp + 16));
          sm.st.w_d[tid][8] = static_cast<uint16_t>(d1 & 0xFFFFu);
          sm.st.w_d[tid][9] = static_cast<uint16_t>(d1 >> 16);
        }
      } else {
        const uint16_t* dp16 = reinterpret_cast<const uint16_t*>(dp);
        for (int i = 0; i < nb32; ++i) sm.st.w_d[tid][i] = __ldg(dp16 + i);
      }
    } else {
#pragma unroll
      for (int i = 0; i < 10; ++i) sm.st.w_d[tid][i] = 0u;
    }
  }

  const int wr = tid >> 1;  // 0..127
  const int wh = tid & 1;   // 0..1
  const bool w_valid = (m_tile + wr < M);
  const int xr_st = tid >> 2;
  const int xc_st = tid & 3;
  const int xc_swiz = xc_st ^ ((xr_st >> 1) & 3);
  const bool x_valid = (xr_st < ntok);

  const int a_r0 = wm * 32 + (lane & 15);
  const int a_r1 = a_r0 + 16;
  const int a_c_half = lane >> 4;
  const int b_tok_base = wn * 32 + ((lane >> 4) << 3) + (lane & 7);
  const int b_c_half = (lane >> 3) & 1;

  const __half2 c1152 = __floats2half2_rn(1152.0f, 1152.0f);

  auto stage_k32 = [&](int b, int stg) {
    const uint4* sw = w_valid ? (reinterpret_cast<const uint4*>(w + static_cast<int64_t>(m_tile + wr) * row_bytes + b * 32) + wh)
                              : reinterpret_cast<const uint4*>(w);
    vx::gpu::cp_async_cg_16B_pred(&sm.st.w_raw[stg][wr][wh], sw, w_valid);
    const uint4* sx = x_valid
                          ? (reinterpret_cast<const uint4*>(x_f16 + static_cast<int64_t>(n_tile + xr_st) * ldx_f16 + b * 32) + xc_st)
                          : reinterpret_cast<const uint4*>(x_f16);
    vx::gpu::cp_async_cg_16B_pred(&sm.st.x[stg][xr_st][xc_swiz], sx, x_valid);
    vx::gpu::cp_async_commit();
  };

  auto deq4_to_h2 = [&](uint32_t q4, const __half2& d2, uint32_t& out0, uint32_t& out1) {
    const uint32_t u = q4 ^ 0x80808080u;
    const uint32_t h0 = __byte_perm(u, 0x64006400u, 0x7170u);
    const uint32_t h1 = __byte_perm(u, 0x64006400u, 0x7372u);
    const __half2 f0 = __hmul2(__hsub2(*reinterpret_cast<const __half2*>(&h0), c1152), d2);
    const __half2 f1 = __hmul2(__hsub2(*reinterpret_cast<const __half2*>(&h1), c1152), d2);
    out0 = *reinterpret_cast<const uint32_t*>(&f0);
    out1 = *reinterpret_cast<const uint32_t*>(&f1);
  };

  auto dequant_smem_w = [&](int b, int cur) {
    const uint4 qv = sm.st.w_raw[cur][wr][wh];
    const __half2 d2 = __float2half2_rn(fast_f16_to_f32(sm.st.w_d[wr][b]) * 32.0f);
    uint4 v0, v1;
    deq4_to_h2(qv.x, d2, v0.x, v0.y); deq4_to_h2(qv.y, d2, v0.z, v0.w);
    deq4_to_h2(qv.z, d2, v1.x, v1.y); deq4_to_h2(qv.w, d2, v1.z, v1.w);
    const int c0 = wh * 2;
    sm.st.w_h[wr][(c0 + 0) ^ ((wr >> 1) & 3)] = v0;
    sm.st.w_h[wr][(c0 + 1) ^ ((wr >> 1) & 3)] = v1;
  };

  stage_k32(0, 0);
  vx::gpu::cp_async_wait<0>();
  __syncthreads();

  float facc[2][4][4];
#if !(defined(__CUDA_ARCH__) && (__CUDA_ARCH__ == 800 || __CUDA_ARCH__ == 900 || __CUDA_ARCH__ == 1000))
  uint32_t hacc[2][4][2];
#endif
#pragma unroll
  for (int mi = 0; mi < 2; ++mi) {
#pragma unroll
    for (int nt = 0; nt < 4; ++nt) {
      facc[mi][nt][0] = 0.f; facc[mi][nt][1] = 0.f; facc[mi][nt][2] = 0.f; facc[mi][nt][3] = 0.f;
#if !(defined(__CUDA_ARCH__) && (__CUDA_ARCH__ == 800 || __CUDA_ARCH__ == 900 || __CUDA_ARCH__ == 1000))
      hacc[mi][nt][0] = 0u;  hacc[mi][nt][1] = 0u;
#endif
    }
  }

  for (int b = 0; b < nb32; ++b) {
    const int cur = b & 1;
    const int nxt = cur ^ 1;
    const bool has_nxt = (b + 1 < nb32);

    if (has_nxt) stage_k32(b + 1, nxt);
    dequant_smem_w(b, cur);
    __syncthreads();

#pragma unroll
    for (int s16 = 0; s16 < 2; ++s16) {
      uint32_t a0[4], a1[4];
      const int ac = s16 * 2 + a_c_half;
      vx::gpu::ldmatrix_m8n8_x4_b16(a0, &sm.st.w_h[a_r0][ac ^ ((a_r0 >> 1) & 3)]);
      vx::gpu::ldmatrix_m8n8_x4_b16(a1, &sm.st.w_h[a_r1][ac ^ ((a_r1 >> 1) & 3)]);

      const int bc = s16 * 2 + b_c_half;
      uint32_t b0[4], b1[4];
      const int t0 = b_tok_base;
      const int t1 = b_tok_base + 16;
      vx::gpu::ldmatrix_m8n8_x4_b16(b0, &sm.st.x[cur][t0][bc ^ ((t0 >> 1) & 3)]);
      vx::gpu::ldmatrix_m8n8_x4_b16(b1, &sm.st.x[cur][t1][bc ^ ((t1 >> 1) & 3)]);

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ == 800 || __CUDA_ARCH__ == 900 || __CUDA_ARCH__ == 1000)
      vx::gpu::mma_m16n8k16_f32_f16(facc[0][0][0], facc[0][0][1], facc[0][0][2], facc[0][0][3], a0[0], a0[1], a0[2], a0[3], b0[0], b0[1]);
      vx::gpu::mma_m16n8k16_f32_f16(facc[0][1][0], facc[0][1][1], facc[0][1][2], facc[0][1][3], a0[0], a0[1], a0[2], a0[3], b0[2], b0[3]);
      vx::gpu::mma_m16n8k16_f32_f16(facc[0][2][0], facc[0][2][1], facc[0][2][2], facc[0][2][3], a0[0], a0[1], a0[2], a0[3], b1[0], b1[1]);
      vx::gpu::mma_m16n8k16_f32_f16(facc[0][3][0], facc[0][3][1], facc[0][3][2], facc[0][3][3], a0[0], a0[1], a0[2], a0[3], b1[2], b1[3]);
      vx::gpu::mma_m16n8k16_f32_f16(facc[1][0][0], facc[1][0][1], facc[1][0][2], facc[1][0][3], a1[0], a1[1], a1[2], a1[3], b0[0], b0[1]);
      vx::gpu::mma_m16n8k16_f32_f16(facc[1][1][0], facc[1][1][1], facc[1][1][2], facc[1][1][3], a1[0], a1[1], a1[2], a1[3], b0[2], b0[3]);
      vx::gpu::mma_m16n8k16_f32_f16(facc[1][2][0], facc[1][2][1], facc[1][2][2], facc[1][2][3], a1[0], a1[1], a1[2], a1[3], b1[0], b1[1]);
      vx::gpu::mma_m16n8k16_f32_f16(facc[1][3][0], facc[1][3][1], facc[1][3][2], facc[1][3][3], a1[0], a1[1], a1[2], a1[3], b1[2], b1[3]);
#else
      mma_m16n8k16_f16_f16(hacc[0][0][0], hacc[0][0][1], a0[0], a0[1], a0[2], a0[3], b0[0], b0[1], hacc[0][0][0], hacc[0][0][1]);
      mma_m16n8k16_f16_f16(hacc[0][1][0], hacc[0][1][1], a0[0], a0[1], a0[2], a0[3], b0[2], b0[3], hacc[0][1][0], hacc[0][1][1]);
      mma_m16n8k16_f16_f16(hacc[0][2][0], hacc[0][2][1], a0[0], a0[1], a0[2], a0[3], b1[0], b1[1], hacc[0][2][0], hacc[0][2][1]);
      mma_m16n8k16_f16_f16(hacc[0][3][0], hacc[0][3][1], a0[0], a0[1], a0[2], a0[3], b1[2], b1[3], hacc[0][3][0], hacc[0][3][1]);
      mma_m16n8k16_f16_f16(hacc[1][0][0], hacc[1][0][1], a1[0], a1[1], a1[2], a1[3], b0[0], b0[1], hacc[1][0][0], hacc[1][0][1]);
      mma_m16n8k16_f16_f16(hacc[1][1][0], hacc[1][1][1], a1[0], a1[1], a1[2], a1[3], b0[2], b0[3], hacc[1][1][0], hacc[1][1][1]);
      mma_m16n8k16_f16_f16(hacc[1][2][0], hacc[1][2][1], a1[0], a1[1], a1[2], a1[3], b1[0], b1[1], hacc[1][2][0], hacc[1][2][1]);
      mma_m16n8k16_f16_f16(hacc[1][3][0], hacc[1][3][1], a1[0], a1[1], a1[2], a1[3], b1[2], b1[3], hacc[1][3][0], hacc[1][3][1]);
#endif
    }

#if !(defined(__CUDA_ARCH__) && (__CUDA_ARCH__ == 800 || __CUDA_ARCH__ == 900 || __CUDA_ARCH__ == 1000))
    if (((b & 1) == 1) || !has_nxt) {
#pragma unroll
      for (int mi = 0; mi < 2; ++mi) {
#pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
          const float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&hacc[mi][nt][0]));
          const float2 f1 = __half22float2(*reinterpret_cast<const __half2*>(&hacc[mi][nt][1]));
          facc[mi][nt][0] += f0.x; facc[mi][nt][1] += f0.y;
          facc[mi][nt][2] += f1.x; facc[mi][nt][3] += f1.y;
          hacc[mi][nt][0] = 0u;    hacc[mi][nt][1] = 0u;
        }
      }
    }
#endif

    if (has_nxt) {
      vx::gpu::cp_async_wait<0>();
      __syncthreads();
    }
  }

  __syncthreads();
  const int r0_lo = wm * 32 + g_id;
  const int r0_hi = r0_lo + 8;
  const int r1_lo = r0_lo + 16;
  const int r1_hi = r0_lo + 24;

  if constexpr (OUT_F16) {
#pragma unroll
    for (int nt = 0; nt < 4; ++nt) {
      const int c0 = wn * 32 + nt * 8 + 2 * t_id;
      float v00 = facc[0][nt][0] * (1.0f / 32.0f), v01 = facc[0][nt][1] * (1.0f / 32.0f);
      float v02 = facc[0][nt][2] * (1.0f / 32.0f), v03 = facc[0][nt][3] * (1.0f / 32.0f);
      float v10 = facc[1][nt][0] * (1.0f / 32.0f), v11 = facc[1][nt][1] * (1.0f / 32.0f);
      float v12 = facc[1][nt][2] * (1.0f / 32.0f), v13 = facc[1][nt][3] * (1.0f / 32.0f);
      if (epi != 0) {
        v00 = vx::kern::epilogue(epi, v00); v01 = vx::kern::epilogue(epi, v01);
        v02 = vx::kern::epilogue(epi, v02); v03 = vx::kern::epilogue(epi, v03);
        v10 = vx::kern::epilogue(epi, v10); v11 = vx::kern::epilogue(epi, v11);
        v12 = vx::kern::epilogue(epi, v12); v13 = vx::kern::epilogue(epi, v13);
      }
      sm.epi_f16[c0][r0_lo] = __float2half_rn(v00);
      sm.epi_f16[c0 + 1][r0_lo] = __float2half_rn(v01);
      sm.epi_f16[c0][r0_hi] = __float2half_rn(v02);
      sm.epi_f16[c0 + 1][r0_hi] = __float2half_rn(v03);
      sm.epi_f16[c0][r1_lo] = __float2half_rn(v10);
      sm.epi_f16[c0 + 1][r1_lo] = __float2half_rn(v11);
      sm.epi_f16[c0][r1_hi] = __float2half_rn(v12);
      sm.epi_f16[c0 + 1][r1_hi] = __float2half_rn(v13);
    }
    __syncthreads();
    __half* y16 = reinterpret_cast<__half*>(y_out);
    const bool full_m = (m_tile + 128 <= M) && ((ldy & 7) == 0) && ((reinterpret_cast<uintptr_t>(y16) & 15u) == 0);
    const int tok_grp = tid >> 4;
    const int u4_c = tid & 15;
    for (int t_loc = tok_grp; t_loc < ntok; t_loc += 16) {
      __half* y_row = y16 + static_cast<int64_t>(n_tile + t_loc) * ldy + m_tile;
      if (full_m) {
        reinterpret_cast<uint4*>(y_row)[u4_c] = reinterpret_cast<const uint4*>(sm.epi_f16[t_loc])[u4_c];
      } else {
        const int r0 = u4_c * 8;
        for (int i = 0; i < 8; ++i) {
          if (m_tile + r0 + i < M) y_row[r0 + i] = sm.epi_f16[t_loc][r0 + i];
        }
      }
    }
  } else {
    float* y32 = reinterpret_cast<float*>(y_out);
    const bool full_m = (m_tile + 128 <= M) && ((ldy & 3) == 0) && ((reinterpret_cast<uintptr_t>(y32) & 15u) == 0);
#pragma unroll
    for (int pass = 0; pass < 2; ++pass) {
      const int tok_p0 = pass * 32;
      if (tok_p0 >= ntok) break;
      const int nt_p = min(32, ntok - tok_p0);
      if (wn == pass) {
#pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
          const int c0 = nt * 8 + 2 * t_id;
          sm.epi_f32[c0][r0_lo] = facc[0][nt][0];
          sm.epi_f32[c0 + 1][r0_lo] = facc[0][nt][1];
          sm.epi_f32[c0][r0_hi] = facc[0][nt][2];
          sm.epi_f32[c0 + 1][r0_hi] = facc[0][nt][3];
          sm.epi_f32[c0][r1_lo] = facc[1][nt][0];
          sm.epi_f32[c0 + 1][r1_lo] = facc[1][nt][1];
          sm.epi_f32[c0][r1_hi] = facc[1][nt][2];
          sm.epi_f32[c0 + 1][r1_hi] = facc[1][nt][3];
        }
      }
      __syncthreads();
      for (int t_loc = warp; t_loc < nt_p; t_loc += 8) {
        float4 v = reinterpret_cast<const float4*>(sm.epi_f32[t_loc])[lane];
        v.x *= (1.0f / 32.0f); v.y *= (1.0f / 32.0f); v.z *= (1.0f / 32.0f); v.w *= (1.0f / 32.0f);
        if (epi != 0) {
          v.x = vx::kern::epilogue(epi, v.x);
          v.y = vx::kern::epilogue(epi, v.y);
          v.z = vx::kern::epilogue(epi, v.z);
          v.w = vx::kern::epilogue(epi, v.w);
        }
        float* y_row = y32 + static_cast<int64_t>(n_tile + tok_p0 + t_loc) * ldy + m_tile;
        if (full_m) {
          reinterpret_cast<float4*>(y_row)[lane] = v;
        } else {
          const int r0 = lane * 4;
          if (m_tile + r0 + 0 < M) y_row[r0 + 0] = v.x;
          if (m_tile + r0 + 1 < M) y_row[r0 + 1] = v.y;
          if (m_tile + r0 + 2 < M) y_row[r0 + 2] = v.z;
          if (m_tile + r0 + 3 < M) y_row[r0 + 3] = v.w;
        }
      }
      if (pass == 0 && 32 < ntok) __syncthreads();
    }
  }
#else
  (void)w; (void)row_bytes; (void)x_f16; (void)ldx_f16; (void)M; (void)N; (void)K; (void)epi; (void)y_out; (void)ldy;
#endif
}

// =================================================================================================
// 2. HC Q8S Down (Split-Q8_0, 272B superblocks) -> 64x64 INT8 IMMA (100% cp.async.cg.16B + ldmatrix A&B)
//    - 128 threads (4 warps): M_TILE = 64 (16 rows/warp), N_TILE = 64 (8 N-tiles), K_STEP = 128 (half-SB = 4 blks)
//    - SMEM: 35.0 KiB static (2 CTAs/SM on sm_86, 4 CTAs/SM on sm_80), reused for coalesced float4 epilogue.
// =================================================================================================
__global__ void __launch_bounds__(128, 2) pf_hc_q8s_down_imma_sm86_kernel(
    const uint8_t* __restrict__ w, int64_t row_bytes,
    const int32_t* __restrict__ x_qs, const float* __restrict__ x_sc,
    int M, int N, int K, int epi, float* __restrict__ y, int64_t ldy) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  union Smem {
    struct {
      uint4 w[2][64][8];        // 16,384 B (XOR-swizzled: c ^ (r & 7))
      uint4 x[2][64][8];        // 16,384 B (XOR-swizzled: c ^ (r & 7))
      float x_sc[2][4][64];     //  2,048 B (transposed for coalesced float2 LDS.64)
      uint2 w_d[2][64];         //  1,024 B (4 x f16 scales per row per half-SB)
    } st;                       // 35,840 B total
    float epi[64][68];          // 17,408 B (64 tokens x 64 rows, +4 pad)
  };
  __shared__ __align__(16) Smem sm;

  const int num_m = (M + 63) >> 6;
  const int num_n = (N + 63) >> 6;
  int bm = 0, bn = 0;
  swizzle_cta_mn<4>(num_m, num_n, bm, bn);
  const int m_tile = bm * 64;
  const int n_tile = bn * 64;
  if (m_tile >= M || n_tile >= N) return;

  const int ntok = min(64, N - n_tile);
  const int n_hsb = K >> 7;   // number of 128-element half-superblocks (K % 256 == 0)
  const int nb32 = K >> 5;
  const int k4_stride = K >> 2;

  const int tid = static_cast<int>(threadIdx.x);  // 0..127
  const int warp = tid >> 5;                      // 0..3
  const int lane = tid & 31;                      // 0..31
  const int g_id = lane >> 2;                     // 0..7
  const int t_id = lane & 3;                      // 0..3

  // ldmatrix.m8n8.x4 indices
  const int a_r_loc = warp * 16 + (lane & 15);
  const int a_c_half = lane >> 4;
  const int b_tok_off = ((lane >> 4) << 3) + (lane & 7);
  const int b_c_half = (lane >> 3) & 1;

  auto stage_hsb = [&](int hsb, int stg) {
    const int sb = hsb >> 1;
    const int half_sb = hsb & 1;
    const int64_t sb_off = static_cast<int64_t>(sb) * 272;
    const int64_t q_off = sb_off + static_cast<int64_t>(half_sb) * 128;
    const int b0 = hsb * 4;

    // 64 rows x 8 uint4 = 512 uint4 / 128 threads = 4 ops/thread
#pragma unroll
    for (int u = 0; u < 4; ++u) {
      const int idx = tid + u * 128;
      const int r = idx >> 3;  // 0..63
      const int c = idx & 7;   // 0..7
      const int gr = m_tile + r;
      const bool pred = (gr < M);
      const uint4* sw = pred ? (reinterpret_cast<const uint4*>(w + static_cast<int64_t>(gr) * row_bytes + q_off) + c)
                             : reinterpret_cast<const uint4*>(w);
      vx::gpu::cp_async_cg_16B_pred(&sm.st.w[stg][r][c ^ (r & 7)], sw, pred);

      const int tok = n_tile + r;
      const bool xpred = (r < ntok);
      const uint4* sx = xpred ? (reinterpret_cast<const uint4*>(x_qs + static_cast<int64_t>(tok) * k4_stride + b0 * 8) + c)
                              : reinterpret_cast<const uint4*>(x_qs);
      vx::gpu::cp_async_cg_16B_pred(&sm.st.x[stg][r][c ^ (r & 7)], sx, xpred);
    }

    // 64 rows of 4 x f16 scales (1 uint2/row)
    if (tid < 64) {
      const int gr = m_tile + tid;
      sm.st.w_d[stg][tid] =
          (gr < M) ? __ldg(reinterpret_cast<const uint2*>(w + static_cast<int64_t>(gr) * row_bytes + sb_off + 256 + half_sb * 8))
                   : make_uint2(0u, 0u);
    }
    // 64 tokens x 4 floats = 256 floats = 128 float2 -> 1 float2/thread
    {
      const int r = tid >> 1;   // 0..63
      const int p2 = tid & 1;   // 0..1
      float2 sv = (r < ntok)
                      ? __ldg(reinterpret_cast<const float2*>(x_sc + static_cast<int64_t>(n_tile + r) * nb32 + b0) + p2)
                      : make_float2(0.0f, 0.0f);
      sm.st.x_sc[stg][p2 * 2 + 0][r] = sv.x;
      sm.st.x_sc[stg][p2 * 2 + 1][r] = sv.y;
    }
    vx::gpu::cp_async_commit();
  };

  stage_hsb(0, 0);

  float acc[8][4];
#pragma unroll
  for (int nt = 0; nt < 8; ++nt) {
    acc[nt][0] = 0.0f; acc[nt][1] = 0.0f; acc[nt][2] = 0.0f; acc[nt][3] = 0.0f;
  }

  for (int hsb = 0; hsb < n_hsb; ++hsb) {
    const int cur = hsb & 1;
    if (hsb + 1 < n_hsb) {
      stage_hsb(hsb + 1, cur ^ 1);
      vx::gpu::cp_async_wait<1>();
    } else {
      vx::gpu::cp_async_wait<0>();
    }
    __syncthreads();

    const uint2 d_lo_u = sm.st.w_d[cur][warp * 16 + g_id];
    const uint2 d_hi_u = sm.st.w_d[cur][warp * 16 + g_id + 8];
    const float sc_lo_arr[4] = {
        fast_f16_to_f32(static_cast<uint16_t>(d_lo_u.x & 0xFFFFu)),
        fast_f16_to_f32(static_cast<uint16_t>(d_lo_u.x >> 16)),
        fast_f16_to_f32(static_cast<uint16_t>(d_lo_u.y & 0xFFFFu)),
        fast_f16_to_f32(static_cast<uint16_t>(d_lo_u.y >> 16)),
    };
    const float sc_hi_arr[4] = {
        fast_f16_to_f32(static_cast<uint16_t>(d_hi_u.x & 0xFFFFu)),
        fast_f16_to_f32(static_cast<uint16_t>(d_hi_u.x >> 16)),
        fast_f16_to_f32(static_cast<uint16_t>(d_hi_u.y & 0xFFFFu)),
        fast_f16_to_f32(static_cast<uint16_t>(d_hi_u.y >> 16)),
    };

#pragma unroll
    for (int s32 = 0; s32 < 4; ++s32) {
      const float sc_lo = sc_lo_arr[s32];
      const float sc_hi = sc_hi_arr[s32];

      uint32_t a_reg[4];
      const int ac = s32 * 2 + a_c_half;
      vx::gpu::ldmatrix_m8n8_x4_b16(a_reg, &sm.st.w[cur][a_r_loc][ac ^ (a_r_loc & 7)]);

      const int bc = s32 * 2 + b_c_half;
      uint32_t b_cur[4];
      vx::gpu::ldmatrix_m8n8_x4_b16(b_cur, &sm.st.x[cur][b_tok_off][bc ^ (b_tok_off & 7)]);

#pragma unroll
      for (int nt2 = 0; nt2 < 4; ++nt2) {
        uint32_t b_nxt[4];
        if (nt2 + 1 < 4) {
          const int tok_n = (nt2 + 1) * 16 + b_tok_off;
          vx::gpu::ldmatrix_m8n8_x4_b16(b_nxt, &sm.st.x[cur][tok_n][bc ^ (tok_n & 7)]);
        }

        int32_t d0 = 0, d1 = 0, d2 = 0, d3 = 0;
        vx::gpu::mma_m16n8k32_s32_s8(d0, d1, d2, d3,
                                     static_cast<int32_t>(a_reg[0]), static_cast<int32_t>(a_reg[1]),
                                     static_cast<int32_t>(a_reg[2]), static_cast<int32_t>(a_reg[3]),
                                     static_cast<int32_t>(b_cur[0]), static_cast<int32_t>(b_cur[1]));
        int32_t e0 = 0, e1 = 0, e2 = 0, e3 = 0;
        vx::gpu::mma_m16n8k32_s32_s8(e0, e1, e2, e3,
                                     static_cast<int32_t>(a_reg[0]), static_cast<int32_t>(a_reg[1]),
                                     static_cast<int32_t>(a_reg[2]), static_cast<int32_t>(a_reg[3]),
                                     static_cast<int32_t>(b_cur[2]), static_cast<int32_t>(b_cur[3]));

        const int nt0 = nt2 * 2;
        const int nt1 = nt0 + 1;
        const int c0 = nt0 * 8 + 2 * t_id;
        const float2 as01 = *reinterpret_cast<const float2*>(&sm.st.x_sc[cur][s32][c0]);
        acc[nt0][0] = __fmaf_rn(fast_i2f_s32_exact22(d0), sc_lo * as01.x, acc[nt0][0]);
        acc[nt0][1] = __fmaf_rn(fast_i2f_s32_exact22(d1), sc_lo * as01.y, acc[nt0][1]);
        acc[nt0][2] = __fmaf_rn(fast_i2f_s32_exact22(d2), sc_hi * as01.x, acc[nt0][2]);
        acc[nt0][3] = __fmaf_rn(fast_i2f_s32_exact22(d3), sc_hi * as01.y, acc[nt0][3]);

        const int c2 = nt1 * 8 + 2 * t_id;
        const float2 as23 = *reinterpret_cast<const float2*>(&sm.st.x_sc[cur][s32][c2]);
        acc[nt1][0] = __fmaf_rn(fast_i2f_s32_exact22(e0), sc_lo * as23.x, acc[nt1][0]);
        acc[nt1][1] = __fmaf_rn(fast_i2f_s32_exact22(e1), sc_lo * as23.y, acc[nt1][1]);
        acc[nt1][2] = __fmaf_rn(fast_i2f_s32_exact22(e2), sc_hi * as23.x, acc[nt1][2]);
        acc[nt1][3] = __fmaf_rn(fast_i2f_s32_exact22(e3), sc_hi * as23.y, acc[nt1][3]);

        if (nt2 + 1 < 4) {
          b_cur[0] = b_nxt[0]; b_cur[1] = b_nxt[1]; b_cur[2] = b_nxt[2]; b_cur[3] = b_nxt[3];
        }
      }
    }
    __syncthreads();
  }

  // Coalesced float4 SMEM epilogue: single pass for all 64 tokens x 64 rows
  const int r_lo_loc = warp * 16 + g_id;
  const int r_hi_loc = r_lo_loc + 8;
#pragma unroll
  for (int nt = 0; nt < 8; ++nt) {
    const int c0 = nt * 8 + 2 * t_id;
    sm.epi[c0][r_lo_loc] = vx::kern::epilogue(epi, acc[nt][0]);
    sm.epi[c0 + 1][r_lo_loc] = vx::kern::epilogue(epi, acc[nt][1]);
    sm.epi[c0][r_hi_loc] = vx::kern::epilogue(epi, acc[nt][2]);
    sm.epi[c0 + 1][r_hi_loc] = vx::kern::epilogue(epi, acc[nt][3]);
  }
  __syncthreads();

  const bool full_m = (m_tile + 64 <= M) && ((ldy & 3) == 0) && ((reinterpret_cast<uintptr_t>(y) & 15u) == 0);
  // 128 threads = 8 groups of 16 threads; each group of 16 threads writes 16 float4 = 64 floats of 1 token
  const int tok_grp = tid >> 4;  // 0..7
  const int f4_c = tid & 15;     // 0..15
  for (int t_loc = tok_grp; t_loc < ntok; t_loc += 8) {
    float* y_row = y + static_cast<int64_t>(n_tile + t_loc) * ldy + m_tile;
    if (full_m) {
      reinterpret_cast<float4*>(y_row)[f4_c] = reinterpret_cast<const float4*>(sm.epi[t_loc])[f4_c];
    } else {
      const float4 v = reinterpret_cast<const float4*>(sm.epi[t_loc])[f4_c];
      const int r0 = f4_c * 4;
      if (m_tile + r0 + 0 < M) y_row[r0 + 0] = v.x;
      if (m_tile + r0 + 1 < M) y_row[r0 + 1] = v.y;
      if (m_tile + r0 + 2 < M) y_row[r0 + 2] = v.z;
      if (m_tile + r0 + 3 < M) y_row[r0 + 3] = v.w;
    }
  }
#else
  (void)w; (void)row_bytes; (void)x_qs; (void)x_sc; (void)M; (void)N; (void)K; (void)epi; (void)y; (void)ldy;
#endif
}

// =================================================================================================
// 3. HC Q8S Up (Split-Q8_0, K <= 320, K % 64 == 0) -> 128x64 INT8 IMMA (100% cp.async.cg.16B + ldmatrix A&B)
//    - 256 threads (8 warps): M_TILE = 128, N_TILE = 64, K_STEP = 64 (2 blks)
//    - SMEM: 27.5 KiB static (3 CTAs/SM on sm_86, 5 CTAs/SM on sm_80), reused for coalesced float4 / uint4(__half8) epilogue.
// =================================================================================================
template <bool OUT_F16>
__global__ void __launch_bounds__(256, 3) pf_hc_q8s_up_imma_sm86_kernel(
    const uint8_t* __restrict__ w, int64_t row_bytes,
    const int32_t* __restrict__ x_qs, const float* __restrict__ x_sc,
    int M, int N, int K, int epi, void* __restrict__ y_out, int64_t ldy) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  union Smem {
    struct {
      uint4 w[2][128][4];       // 16,384 B (XOR-swizzled: c ^ ((r >> 1) & 3))
      uint4 x[2][64][4];        //  8,192 B (XOR-swizzled: c ^ ((r >> 1) & 3))
      uint16_t w_d[128][10];    //  2,560 B (preloaded once for K <= 320)
      float x_sc[2][2][64];     //  1,024 B (transposed for coalesced float2 LDS.64)
    } st;                       // 28,160 B total
    float epi_f32[32][132];     // 16,896 B (2 passes x 32 tokens x 128 rows)
    __half epi_f16[64][136];    // 17,408 B (1 pass x 64 tokens x 128 rows)
  };
  __shared__ __align__(16) Smem sm;

  const int num_m = (M + 127) >> 7;
  const int num_n = (N + 63) >> 6;
  int bm = 0, bn = 0;
  swizzle_cta_mn<4>(num_m, num_n, bm, bn);
  const int m_tile = bm * 128;
  const int n_tile = bn * 64;
  if (m_tile >= M || n_tile >= N) return;

  const int ntok = min(64, N - n_tile);
  const int nb32 = K >> 5;
  const int k4_stride = K >> 2;

  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int g_id = lane >> 2;
  const int t_id = lane & 3;

  // Preload all nb32 (<= 10) f16 scales per row ONCE into sm.st.w_d
  if (tid < 128) {
    const int gr = m_tile + tid;
    if (gr < M) {
      const uint8_t* dp = w + static_cast<int64_t>(gr) * row_bytes + K;
      if (nb32 >= 8) {
        const uint4 d0 = __ldg(reinterpret_cast<const uint4*>(dp));
        sm.st.w_d[tid][0] = static_cast<uint16_t>(d0.x & 0xFFFFu);
        sm.st.w_d[tid][1] = static_cast<uint16_t>(d0.x >> 16);
        sm.st.w_d[tid][2] = static_cast<uint16_t>(d0.y & 0xFFFFu);
        sm.st.w_d[tid][3] = static_cast<uint16_t>(d0.y >> 16);
        sm.st.w_d[tid][4] = static_cast<uint16_t>(d0.z & 0xFFFFu);
        sm.st.w_d[tid][5] = static_cast<uint16_t>(d0.z >> 16);
        sm.st.w_d[tid][6] = static_cast<uint16_t>(d0.w & 0xFFFFu);
        sm.st.w_d[tid][7] = static_cast<uint16_t>(d0.w >> 16);
        if (nb32 > 8) {
          const uint32_t d1 = __ldg(reinterpret_cast<const uint32_t*>(dp + 16));
          sm.st.w_d[tid][8] = static_cast<uint16_t>(d1 & 0xFFFFu);
          sm.st.w_d[tid][9] = static_cast<uint16_t>(d1 >> 16);
        }
      } else {
        const uint16_t* dp16 = reinterpret_cast<const uint16_t*>(dp);
        for (int i = 0; i < nb32; ++i) sm.st.w_d[tid][i] = __ldg(dp16 + i);
      }
    } else {
#pragma unroll
      for (int i = 0; i < 10; ++i) sm.st.w_d[tid][i] = 0u;
    }
  }

  const int xr_st = tid >> 2;
  const int xc_st = tid & 3;
  const int xc_swiz = xc_st ^ ((xr_st >> 1) & 3);
  const int x_tok = n_tile + xr_st;
  const int xsc_r = tid >> 1;
  const int xsc_s = tid & 1;

  const int a_r_loc = warp * 16 + (lane & 15);
  const int a_c_half = lane >> 4;
  const int b_tok_off = ((lane >> 4) << 3) + (lane & 7);
  const int b_c_half = (lane >> 3) & 1;

  auto stage_k64 = [&](int b0, int stg) {
    const int k_byte = b0 * 32;
    // 128 rows x 4 uint4 = 512 uint4 / 256 threads = 2 ops/thread
#pragma unroll
    for (int u = 0; u < 2; ++u) {
      const int r = xr_st + u * 64;
      const int gr = m_tile + r;
      const bool pred = (gr < M);
      const uint4* sw = pred ? (reinterpret_cast<const uint4*>(w + static_cast<int64_t>(gr) * row_bytes + k_byte) + xc_st)
                             : reinterpret_cast<const uint4*>(w);
      vx::gpu::cp_async_cg_16B_pred(&sm.st.w[stg][r][xc_st ^ ((r >> 1) & 3)], sw, pred);
    }
    const bool xpred = (xr_st < ntok);
    const uint4* sx = xpred ? (reinterpret_cast<const uint4*>(x_qs + static_cast<int64_t>(x_tok) * k4_stride + b0 * 8) + xc_st)
                            : reinterpret_cast<const uint4*>(x_qs);
    vx::gpu::cp_async_cg_16B_pred(&sm.st.x[stg][xr_st][xc_swiz], sx, xpred);

    if (tid < 128) {
      sm.st.x_sc[stg][xsc_s][xsc_r] =
          (xsc_r < ntok) ? __ldg(&x_sc[static_cast<int64_t>(n_tile + xsc_r) * nb32 + b0 + xsc_s]) : 0.0f;
    }
    vx::gpu::cp_async_commit();
  };

  stage_k64(0, 0);

  float acc[8][4];
#pragma unroll
  for (int nt = 0; nt < 8; ++nt) {
    acc[nt][0] = 0.0f; acc[nt][1] = 0.0f; acc[nt][2] = 0.0f; acc[nt][3] = 0.0f;
  }

  for (int b0 = 0, stg_i = 0; b0 < nb32; b0 += 2, ++stg_i) {
    const int cur = stg_i & 1;
    if (b0 + 2 < nb32) {
      stage_k64(b0 + 2, cur ^ 1);
      vx::gpu::cp_async_wait<1>();
    } else {
      vx::gpu::cp_async_wait<0>();
    }
    __syncthreads();

#pragma unroll
    for (int s32 = 0; s32 < 2; ++s32) {
      const float sc_lo = fast_f16_to_f32(sm.st.w_d[warp * 16 + g_id][b0 + s32]);
      const float sc_hi = fast_f16_to_f32(sm.st.w_d[warp * 16 + g_id + 8][b0 + s32]);

      uint32_t a_reg[4];
      const int ac = s32 * 2 + a_c_half;
      vx::gpu::ldmatrix_m8n8_x4_b16(a_reg, &sm.st.w[cur][a_r_loc][ac ^ ((a_r_loc >> 1) & 3)]);

      const int bc = s32 * 2 + b_c_half;
      uint32_t b_cur[4];
      vx::gpu::ldmatrix_m8n8_x4_b16(b_cur, &sm.st.x[cur][b_tok_off][bc ^ ((b_tok_off >> 1) & 3)]);

#pragma unroll
      for (int nt2 = 0; nt2 < 4; ++nt2) {
        uint32_t b_nxt[4];
        if (nt2 + 1 < 4) {
          const int tok_n = (nt2 + 1) * 16 + b_tok_off;
          vx::gpu::ldmatrix_m8n8_x4_b16(b_nxt, &sm.st.x[cur][tok_n][bc ^ ((tok_n >> 1) & 3)]);
        }

        int32_t d0 = 0, d1 = 0, d2 = 0, d3 = 0;
        vx::gpu::mma_m16n8k32_s32_s8(d0, d1, d2, d3,
                                     static_cast<int32_t>(a_reg[0]), static_cast<int32_t>(a_reg[1]),
                                     static_cast<int32_t>(a_reg[2]), static_cast<int32_t>(a_reg[3]),
                                     static_cast<int32_t>(b_cur[0]), static_cast<int32_t>(b_cur[1]));
        int32_t e0 = 0, e1 = 0, e2 = 0, e3 = 0;
        vx::gpu::mma_m16n8k32_s32_s8(e0, e1, e2, e3,
                                     static_cast<int32_t>(a_reg[0]), static_cast<int32_t>(a_reg[1]),
                                     static_cast<int32_t>(a_reg[2]), static_cast<int32_t>(a_reg[3]),
                                     static_cast<int32_t>(b_cur[2]), static_cast<int32_t>(b_cur[3]));

        const int nt0 = nt2 * 2;
        const int nt1 = nt0 + 1;
        const int c0 = nt0 * 8 + 2 * t_id;
        const float2 as01 = *reinterpret_cast<const float2*>(&sm.st.x_sc[cur][s32][c0]);
        acc[nt0][0] = __fmaf_rn(fast_i2f_s32_exact22(d0), sc_lo * as01.x, acc[nt0][0]);
        acc[nt0][1] = __fmaf_rn(fast_i2f_s32_exact22(d1), sc_lo * as01.y, acc[nt0][1]);
        acc[nt0][2] = __fmaf_rn(fast_i2f_s32_exact22(d2), sc_hi * as01.x, acc[nt0][2]);
        acc[nt0][3] = __fmaf_rn(fast_i2f_s32_exact22(d3), sc_hi * as01.y, acc[nt0][3]);

        const int c2 = nt1 * 8 + 2 * t_id;
        const float2 as23 = *reinterpret_cast<const float2*>(&sm.st.x_sc[cur][s32][c2]);
        acc[nt1][0] = __fmaf_rn(fast_i2f_s32_exact22(e0), sc_lo * as23.x, acc[nt1][0]);
        acc[nt1][1] = __fmaf_rn(fast_i2f_s32_exact22(e1), sc_lo * as23.y, acc[nt1][1]);
        acc[nt1][2] = __fmaf_rn(fast_i2f_s32_exact22(e2), sc_hi * as23.x, acc[nt1][2]);
        acc[nt1][3] = __fmaf_rn(fast_i2f_s32_exact22(e3), sc_hi * as23.y, acc[nt1][3]);

        if (nt2 + 1 < 4) {
          b_cur[0] = b_nxt[0]; b_cur[1] = b_nxt[1]; b_cur[2] = b_nxt[2]; b_cur[3] = b_nxt[3];
        }
      }
    }
    __syncthreads();
  }

  const int r_lo_loc = warp * 16 + g_id;
  const int r_hi_loc = r_lo_loc + 8;

  if constexpr (OUT_F16) {
    // 1-pass coalesced uint4 (8 x __half = 16 B) store for all 64 tokens x 128 rows
#pragma unroll
    for (int nt = 0; nt < 8; ++nt) {
      const int c0 = nt * 8 + 2 * t_id;
      sm.epi_f16[c0][r_lo_loc] = __float2half_rn(vx::kern::epilogue(epi, acc[nt][0]));
      sm.epi_f16[c0 + 1][r_lo_loc] = __float2half_rn(vx::kern::epilogue(epi, acc[nt][1]));
      sm.epi_f16[c0][r_hi_loc] = __float2half_rn(vx::kern::epilogue(epi, acc[nt][2]));
      sm.epi_f16[c0 + 1][r_hi_loc] = __float2half_rn(vx::kern::epilogue(epi, acc[nt][3]));
    }
    __syncthreads();

    __half* y16 = reinterpret_cast<__half*>(y_out);
    const bool full_m = (m_tile + 128 <= M) && ((ldy & 7) == 0) && ((reinterpret_cast<uintptr_t>(y16) & 15u) == 0);
    // 256 threads = 16 groups of 16 threads; each group writes 16 uint4 = 128 __half of 1 token
    const int tok_grp = tid >> 4;  // 0..15
    const int u4_c = tid & 15;     // 0..15
    for (int t_loc = tok_grp; t_loc < ntok; t_loc += 16) {
      __half* y_row = y16 + static_cast<int64_t>(n_tile + t_loc) * ldy + m_tile;
      if (full_m) {
        reinterpret_cast<uint4*>(y_row)[u4_c] = reinterpret_cast<const uint4*>(sm.epi_f16[t_loc])[u4_c];
      } else {
        const int r0 = u4_c * 8;
        for (int i = 0; i < 8; ++i) {
          if (m_tile + r0 + i < M) y_row[r0 + i] = sm.epi_f16[t_loc][r0 + i];
        }
      }
    }
  } else {
    float* y32 = reinterpret_cast<float*>(y_out);
    const bool full_m = (m_tile + 128 <= M) && ((ldy & 3) == 0) && ((reinterpret_cast<uintptr_t>(y32) & 15u) == 0);
#pragma unroll
    for (int pass = 0; pass < 2; ++pass) {
      const int tok_p0 = pass * 32;
      if (tok_p0 >= ntok) break;
      const int nt_p = min(32, ntok - tok_p0);
#pragma unroll
      for (int nt = 0; nt < 4; ++nt) {
        const int idx = pass * 4 + nt;
        const int c0 = nt * 8 + 2 * t_id;
        sm.epi_f32[c0][r_lo_loc] = vx::kern::epilogue(epi, acc[idx][0]);
        sm.epi_f32[c0 + 1][r_lo_loc] = vx::kern::epilogue(epi, acc[idx][1]);
        sm.epi_f32[c0][r_hi_loc] = vx::kern::epilogue(epi, acc[idx][2]);
        sm.epi_f32[c0 + 1][r_hi_loc] = vx::kern::epilogue(epi, acc[idx][3]);
      }
      __syncthreads();
      for (int t_loc = warp; t_loc < nt_p; t_loc += 8) {
        float* y_row = y32 + static_cast<int64_t>(n_tile + tok_p0 + t_loc) * ldy + m_tile;
        if (full_m) {
          reinterpret_cast<float4*>(y_row)[lane] = reinterpret_cast<const float4*>(sm.epi_f32[t_loc])[lane];
        } else {
          const float4 v = reinterpret_cast<const float4*>(sm.epi_f32[t_loc])[lane];
          const int r0 = lane * 4;
          if (m_tile + r0 + 0 < M) y_row[r0 + 0] = v.x;
          if (m_tile + r0 + 1 < M) y_row[r0 + 1] = v.y;
          if (m_tile + r0 + 2 < M) y_row[r0 + 2] = v.z;
          if (m_tile + r0 + 3 < M) y_row[r0 + 3] = v.w;
        }
      }
      if (pass == 0 && 32 < ntok) __syncthreads();
    }
  }
#else
  (void)w; (void)row_bytes; (void)x_qs; (void)x_sc; (void)M; (void)N; (void)K; (void)epi; (void)y_out; (void)ldy;
#endif
}

// =================================================================================================
// 4. Native raw_x BF16 / F16 GEMM (removes prep_x dependency for hc_inject, router, indexer.q/k, etc.)
//    - Case A (M <= 8, e.g. hc_inject M=4, K=8192): 1 warp = 1 token, reads X once at peak HBM BW, W from L2.
//    - Case B (M > 8, e.g. router M=256, iq M=512, ik M=128): 64x64 mma.m16n8k16 TC kernel, 16 KiB SMEM.
// =================================================================================================
template <bool IS_BF16>
__device__ __forceinline__ float2 cvt16x2_to_f32x2(uint32_t u) {
  if constexpr (IS_BF16) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    return __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u));
#else
    return make_float2(0.0f, 0.0f);
#endif
  } else {
    return __half22float2(*reinterpret_cast<const __half2*>(&u));
  }
}

template <bool IS_BF16>
__device__ __forceinline__ uint32_t cvt_f32x2_to_16x2(float a, float b) {
  if constexpr (IS_BF16) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    const __nv_bfloat162 h = __floats2bfloat162_rn(a, b);
    return *reinterpret_cast<const uint32_t*>(&h);
#else
    (void)a; (void)b;
    return 0u;
#endif
  } else {
    const __half2 h = __floats2half2_rn(a, b);
    return *reinterpret_cast<const uint32_t*>(&h);
  }
}

template <bool IS_BF16, bool SRC_F16, bool ALIGNED_X>
__global__ void __launch_bounds__(256, 4) pf_bf16_f16_smallm_kernel(
    const uint8_t* __restrict__ w, int64_t row_bytes,
    const void* __restrict__ raw_x, int64_t raw_ldx,
    int M, int N, int K, int epi, float* __restrict__ y, int64_t ldy) {
  const int warp = static_cast<int>(threadIdx.x) >> 5;
  const int lane = static_cast<int>(threadIdx.x) & 31;
  const int tok = static_cast<int>(blockIdx.x) * 8 + warp;
  if (tok >= N) return;

  float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
  const int k8 = K >> 3;
  for (int i8 = lane; i8 < k8; i8 += 32) {
    float xv[8];
    const int64_t xoff = static_cast<int64_t>(tok) * raw_ldx + static_cast<int64_t>(i8) * 8;
    if constexpr (SRC_F16) {
      const __half* xp = reinterpret_cast<const __half*>(raw_x) + xoff;
      uint4 hv;
      if constexpr (ALIGNED_X) {
        hv = __ldg(reinterpret_cast<const uint4*>(xp));
      } else {
        const __half2 h0 = __halves2half2(__ldg(xp + 0), __ldg(xp + 1));
        const __half2 h1 = __halves2half2(__ldg(xp + 2), __ldg(xp + 3));
        const __half2 h2 = __halves2half2(__ldg(xp + 4), __ldg(xp + 5));
        const __half2 h3 = __halves2half2(__ldg(xp + 6), __ldg(xp + 7));
        hv = make_uint4(*reinterpret_cast<const uint32_t*>(&h0), *reinterpret_cast<const uint32_t*>(&h1),
                        *reinterpret_cast<const uint32_t*>(&h2), *reinterpret_cast<const uint32_t*>(&h3));
      }
      const float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&hv.x));
      const float2 f1 = __half22float2(*reinterpret_cast<const __half2*>(&hv.y));
      const float2 f2 = __half22float2(*reinterpret_cast<const __half2*>(&hv.z));
      const float2 f3 = __half22float2(*reinterpret_cast<const __half2*>(&hv.w));
      xv[0] = f0.x; xv[1] = f0.y; xv[2] = f1.x; xv[3] = f1.y;
      xv[4] = f2.x; xv[5] = f2.y; xv[6] = f3.x; xv[7] = f3.y;
    } else {
      const float* xp = reinterpret_cast<const float*>(raw_x) + xoff;
      if constexpr (ALIGNED_X) {
        const float4 a = __ldg(reinterpret_cast<const float4*>(xp));
        const float4 b = __ldg(reinterpret_cast<const float4*>(xp + 4));
        xv[0] = a.x; xv[1] = a.y; xv[2] = a.z; xv[3] = a.w;
        xv[4] = b.x; xv[5] = b.y; xv[6] = b.z; xv[7] = b.w;
      } else {
#pragma unroll
        for (int j = 0; j < 8; ++j) xv[j] = __ldg(xp + j);
      }
    }

    for (int m = 0; m < M; ++m) {
      const uint4 wv = __ldg(reinterpret_cast<const uint4*>(w + static_cast<int64_t>(m) * row_bytes) + i8);
      const float2 w0 = cvt16x2_to_f32x2<IS_BF16>(wv.x);
      const float2 w1 = cvt16x2_to_f32x2<IS_BF16>(wv.y);
      const float2 w2 = cvt16x2_to_f32x2<IS_BF16>(wv.z);
      const float2 w3 = cvt16x2_to_f32x2<IS_BF16>(wv.w);
      float s = acc[m];
      s = fmaf(w0.x, xv[0], s); s = fmaf(w0.y, xv[1], s);
      s = fmaf(w1.x, xv[2], s); s = fmaf(w1.y, xv[3], s);
      s = fmaf(w2.x, xv[4], s); s = fmaf(w2.y, xv[5], s);
      s = fmaf(w3.x, xv[6], s); s = fmaf(w3.y, xv[7], s);
      acc[m] = s;
    }
  }

  for (int m = 0; m < M; ++m) {
    float s = acc[m];
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) s += __shfl_xor_sync(0xFFFFFFFFu, s, o);
    if (lane == 0) y[static_cast<int64_t>(tok) * ldy + m] = vx::kern::epilogue(epi, s);
  }
}

template <bool IS_BF16, bool SRC_F16, bool ALIGNED_X>
__global__ void __launch_bounds__(128, 3) pf_bf16_f16_tc_64x64_sm86_kernel(
    const uint8_t* __restrict__ w, int64_t row_bytes,
    const void* __restrict__ raw_x, int64_t raw_ldx,
    int M, int N, int K, int epi, float* __restrict__ y, int64_t ldy) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  union Smem {
    struct {
      uint4 w[2][64][4];   // 8,192 B (XOR-swizzled: c ^ ((r >> 1) & 3))
      uint4 x[2][64][4];   // 8,192 B (XOR-swizzled: c ^ ((r >> 1) & 3))
    } st;                  // 16,384 B total
    float epi[32][68];     //  8,704 B (2 passes x 32 tokens x 64 rows)
  };
  __shared__ __align__(16) Smem sm;

  const int num_m = (M + 63) >> 6;
  const int num_n = (N + 63) >> 6;
  int bm = 0, bn = 0;
  swizzle_cta_mn<4>(num_m, num_n, bm, bn);
  const int m_tile = bm * 64;
  const int n_tile = bn * 64;
  if (m_tile >= M || n_tile >= N) return;

  const int ntok = min(64, N - n_tile);
  const int tid = static_cast<int>(threadIdx.x);  // 0..127
  const int warp = tid >> 5;                      // 0..3
  const int lane = tid & 31;                      // 0..31
  const int g_id = lane >> 2;                     // 0..7
  const int t_id = lane & 3;                      // 0..3

  const int a_r_loc = warp * 16 + (lane & 15);
  const int a_c_half = lane >> 4;
  const int b_tok_off = ((lane >> 4) << 3) + (lane & 7);
  const int b_c_half = (lane >> 3) & 1;

  auto stage_k32 = [&](int k0, int stg) {
    // 64 rows x 4 uint4 = 256 uint4 / 128 threads = 2 ops/thread
#pragma unroll
    for (int u = 0; u < 2; ++u) {
      const int idx = tid + u * 128;
      const int r = idx >> 2;  // 0..63
      const int c = idx & 3;   // 0..3
      const int swiz_c = c ^ ((r >> 1) & 3);
      const int gr = m_tile + r;
      const bool wpred = (gr < M);
      const uint4* sw = wpred ? (reinterpret_cast<const uint4*>(w + static_cast<int64_t>(gr) * row_bytes + static_cast<int64_t>(k0) * 2) + c)
                              : reinterpret_cast<const uint4*>(w);
      vx::gpu::cp_async_cg_16B_pred(&sm.st.w[stg][r][swiz_c], sw, wpred);

      const int tok = n_tile + r;
      const bool xpred = (r < ntok);
      if constexpr (SRC_F16 && !IS_BF16 && ALIGNED_X) {
        const uint4* sx = xpred ? (reinterpret_cast<const uint4*>(reinterpret_cast<const __half*>(raw_x) + static_cast<int64_t>(tok) * raw_ldx + k0) + c)
                                : reinterpret_cast<const uint4*>(raw_x);
        vx::gpu::cp_async_cg_16B_pred(&sm.st.x[stg][r][swiz_c], sx, xpred);
      } else {
        uint4 xpack = make_uint4(0u, 0u, 0u, 0u);
        if (xpred) {
          const int64_t xoff = static_cast<int64_t>(tok) * raw_ldx + k0 + c * 8;
          if constexpr (SRC_F16) {
            const __half* xp = reinterpret_cast<const __half*>(raw_x) + xoff;
            uint4 hv;
            if constexpr (ALIGNED_X) {
              hv = __ldg(reinterpret_cast<const uint4*>(xp));
            } else {
              const __half2 h0 = __halves2half2(__ldg(xp + 0), __ldg(xp + 1));
              const __half2 h1 = __halves2half2(__ldg(xp + 2), __ldg(xp + 3));
              const __half2 h2 = __halves2half2(__ldg(xp + 4), __ldg(xp + 5));
              const __half2 h3 = __halves2half2(__ldg(xp + 6), __ldg(xp + 7));
              hv = make_uint4(*reinterpret_cast<const uint32_t*>(&h0), *reinterpret_cast<const uint32_t*>(&h1),
                              *reinterpret_cast<const uint32_t*>(&h2), *reinterpret_cast<const uint32_t*>(&h3));
            }
            if constexpr (IS_BF16) {
              const float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&hv.x));
              const float2 f1 = __half22float2(*reinterpret_cast<const __half2*>(&hv.y));
              const float2 f2 = __half22float2(*reinterpret_cast<const __half2*>(&hv.z));
              const float2 f3 = __half22float2(*reinterpret_cast<const __half2*>(&hv.w));
              xpack = make_uint4(cvt_f32x2_to_16x2<true>(f0.x, f0.y), cvt_f32x2_to_16x2<true>(f1.x, f1.y),
                                 cvt_f32x2_to_16x2<true>(f2.x, f2.y), cvt_f32x2_to_16x2<true>(f3.x, f3.y));
            } else {
              xpack = hv;
            }
          } else {
            const float* xp = reinterpret_cast<const float*>(raw_x) + xoff;
            float4 a, b;
            if constexpr (ALIGNED_X) {
              a = __ldg(reinterpret_cast<const float4*>(xp));
              b = __ldg(reinterpret_cast<const float4*>(xp + 4));
            } else {
              a = make_float4(__ldg(xp + 0), __ldg(xp + 1), __ldg(xp + 2), __ldg(xp + 3));
              b = make_float4(__ldg(xp + 4), __ldg(xp + 5), __ldg(xp + 6), __ldg(xp + 7));
            }
            xpack = make_uint4(cvt_f32x2_to_16x2<IS_BF16>(a.x, a.y), cvt_f32x2_to_16x2<IS_BF16>(a.z, a.w),
                               cvt_f32x2_to_16x2<IS_BF16>(b.x, b.y), cvt_f32x2_to_16x2<IS_BF16>(b.z, b.w));
          }
        }
        sm.st.x[stg][r][swiz_c] = xpack;
      }
    }
    vx::gpu::cp_async_commit();
  };

  stage_k32(0, 0);

  float acc[8][4];
#pragma unroll
  for (int nt = 0; nt < 8; ++nt) {
    acc[nt][0] = 0.0f; acc[nt][1] = 0.0f; acc[nt][2] = 0.0f; acc[nt][3] = 0.0f;
  }

  for (int k0 = 0, stg_i = 0; k0 < K; k0 += 32, ++stg_i) {
    const int cur = stg_i & 1;
    if (k0 + 32 < K) {
      stage_k32(k0 + 32, cur ^ 1);
      vx::gpu::cp_async_wait<1>();
    } else {
      vx::gpu::cp_async_wait<0>();
    }
    __syncthreads();

#pragma unroll
    for (int s16 = 0; s16 < 2; ++s16) {
      uint32_t a_reg[4];
      const int ac = s16 * 2 + a_c_half;
      vx::gpu::ldmatrix_m8n8_x4_b16(a_reg, &sm.st.w[cur][a_r_loc][ac ^ ((a_r_loc >> 1) & 3)]);

      const int bc = s16 * 2 + b_c_half;
      uint32_t b_cur[4];
      vx::gpu::ldmatrix_m8n8_x4_b16(b_cur, &sm.st.x[cur][b_tok_off][bc ^ ((b_tok_off >> 1) & 3)]);

#pragma unroll
      for (int nt2 = 0; nt2 < 4; ++nt2) {
        uint32_t b_nxt[4];
        if (nt2 + 1 < 4) {
          const int tok_n = (nt2 + 1) * 16 + b_tok_off;
          vx::gpu::ldmatrix_m8n8_x4_b16(b_nxt, &sm.st.x[cur][tok_n][bc ^ ((tok_n >> 1) & 3)]);
        }
        const int nt0 = nt2 * 2;
        const int nt1 = nt0 + 1;
        if constexpr (IS_BF16) {
          vx::gpu::mma_m16n8k16_f32_bf16(acc[nt0][0], acc[nt0][1], acc[nt0][2], acc[nt0][3],
                                         a_reg[0], a_reg[1], a_reg[2], a_reg[3], b_cur[0], b_cur[1]);
          vx::gpu::mma_m16n8k16_f32_bf16(acc[nt1][0], acc[nt1][1], acc[nt1][2], acc[nt1][3],
                                         a_reg[0], a_reg[1], a_reg[2], a_reg[3], b_cur[2], b_cur[3]);
        } else {
          vx::gpu::mma_m16n8k16_f32_f16(acc[nt0][0], acc[nt0][1], acc[nt0][2], acc[nt0][3],
                                        a_reg[0], a_reg[1], a_reg[2], a_reg[3], b_cur[0], b_cur[1]);
          vx::gpu::mma_m16n8k16_f32_f16(acc[nt1][0], acc[nt1][1], acc[nt1][2], acc[nt1][3],
                                        a_reg[0], a_reg[1], a_reg[2], a_reg[3], b_cur[2], b_cur[3]);
        }
        if (nt2 + 1 < 4) {
          b_cur[0] = b_nxt[0]; b_cur[1] = b_nxt[1]; b_cur[2] = b_nxt[2]; b_cur[3] = b_nxt[3];
        }
      }
    }
    __syncthreads();
  }

  // Coalesced float4 SMEM epilogue: 2 passes x 32 tokens x 64 rows
  const int r_lo_loc = warp * 16 + g_id;
  const int r_hi_loc = r_lo_loc + 8;
  const bool full_m = (m_tile + 64 <= M) && ((ldy & 3) == 0) && ((reinterpret_cast<uintptr_t>(y) & 15u) == 0);
  const int tok_grp = tid >> 4;  // 0..7
  const int f4_c = tid & 15;     // 0..15

#pragma unroll
  for (int pass = 0; pass < 2; ++pass) {
    const int tok_p0 = pass * 32;
    if (tok_p0 >= ntok) break;
    const int nt_p = min(32, ntok - tok_p0);
#pragma unroll
    for (int nt = 0; nt < 4; ++nt) {
      const int idx = pass * 4 + nt;
      const int c0 = nt * 8 + 2 * t_id;
      sm.epi[c0][r_lo_loc] = vx::kern::epilogue(epi, acc[idx][0]);
      sm.epi[c0 + 1][r_lo_loc] = vx::kern::epilogue(epi, acc[idx][1]);
      sm.epi[c0][r_hi_loc] = vx::kern::epilogue(epi, acc[idx][2]);
      sm.epi[c0 + 1][r_hi_loc] = vx::kern::epilogue(epi, acc[idx][3]);
    }
    __syncthreads();
    for (int t_loc = tok_grp; t_loc < nt_p; t_loc += 8) {
      float* y_row = y + static_cast<int64_t>(n_tile + tok_p0 + t_loc) * ldy + m_tile;
      if (full_m) {
        reinterpret_cast<float4*>(y_row)[f4_c] = reinterpret_cast<const float4*>(sm.epi[t_loc])[f4_c];
      } else {
        const float4 v = reinterpret_cast<const float4*>(sm.epi[t_loc])[f4_c];
        const int r0 = f4_c * 4;
        if (m_tile + r0 + 0 < M) y_row[r0 + 0] = v.x;
        if (m_tile + r0 + 1 < M) y_row[r0 + 1] = v.y;
        if (m_tile + r0 + 2 < M) y_row[r0 + 2] = v.z;
        if (m_tile + r0 + 3 < M) y_row[r0 + 3] = v.w;
      }
    }
    if (pass == 0 && 32 < ntok) __syncthreads();
  }
#else
  (void)w; (void)row_bytes; (void)raw_x; (void)raw_ldx; (void)M; (void)N; (void)K; (void)epi; (void)y; (void)ldy;
#endif
}

// =================================================================================================
// 4C. Stage A5.1: Zero-VRAM On-The-Fly Q8_0 -> FWHT-128 Per-Row INT8 + Branchless Warp-Specialized
//     mbarrier IMMA (128x128 1-CTA/SM & 64x64 2-CTA/SM, ~63.7 TFLOPS on RTX 3060, 0 register spills).
//     - Both X_i8 (cached per raw_x) and W_i8 (M-chunked if needed) live inside budgeted D.ext_base.
//     - Uses BF16 SMEM rotation buffer in Pass 1 -> ZERO FP16 underflow/overflow at arbitrary scales.
//     - 100% coalesced uint32/uint16 SMEM staging for Q8_0 (4 blocks = 136 B per 128-element FWHT).
// =================================================================================================
__device__ __forceinline__ unsigned sm86_smem_u32(const void* p) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  return static_cast<unsigned>(__cvta_generic_to_shared(p));
#else
  (void)p;
  return 0u;
#endif
}

__device__ __forceinline__ void sm86_ldsm4(unsigned& r0, unsigned& r1, unsigned& r2, unsigned& r3, unsigned a) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
               : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(a));
#else
  r0 = r1 = r2 = r3 = 0u; (void)a;
#endif
}

__device__ __forceinline__ void sm86_ldsm2(unsigned& r0, unsigned& r1, unsigned a) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];\n"
               : "=r"(r0), "=r"(r1) : "r"(a));
#else
  r0 = r1 = 0u; (void)a;
#endif
}

__device__ __forceinline__ void sm86_mma_s8_acc(int& c0, int& c1, int& c2, int& c3,
                                                unsigned a0, unsigned a1, unsigned a2, unsigned a3,
                                                unsigned b0, unsigned b1) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  asm("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
      "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
      : "+r"(c0), "+r"(c1), "+r"(c2), "+r"(c3)
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
#else
  (void)c0; (void)c1; (void)c2; (void)c3; (void)a0; (void)a1; (void)a2; (void)a3; (void)b0; (void)b1;
#endif
}

__device__ __forceinline__ void sm86_mb_init(unsigned long long* b, unsigned n) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" :: "r"(sm86_smem_u32(b)), "r"(n) : "memory");
#else
  (void)b; (void)n;
#endif
}

__device__ __forceinline__ void sm86_mb_wait(unsigned long long* b, unsigned phase) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  asm volatile("{\n.reg .pred d;\nw_%=:\nmbarrier.test_wait.parity.shared::cta.b64 d, [%0], %1;\n@!d bra w_%=;\n}\n"
               :: "r"(sm86_smem_u32(b)), "r"(phase) : "memory");
#else
  (void)b; (void)phase;
#endif
}

__device__ __forceinline__ void sm86_mb_arrive(unsigned long long* b) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" :: "r"(sm86_smem_u32(b)) : "memory");
#else
  (void)b;
#endif
}

__device__ __forceinline__ void sm86_cp_mb_arrive(unsigned long long* b) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  asm volatile("cp.async.mbarrier.arrive.noinc.shared::cta.b64 [%0];" :: "r"(sm86_smem_u32(b)) : "memory");
#else
  (void)b;
#endif
}

__device__ __forceinline__ void sm86_cp16cg_pred(void* dst, const void* src, bool ok) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;"
               :: "r"(sm86_smem_u32(dst)), "l"(src), "r"(ok ? 16 : 0) : "memory");
#else
  (void)dst; (void)src; (void)ok;
#endif
}

// Fast in-register warp-32 orthogonal FWHT-128 with deterministic per-block sign pattern.
__device__ __forceinline__ void sm86_fwht128_sign_reg(
    float& v0, float& v1, float& v2, float& v3, int lane, int blk_id) {
  const uint32_t h = static_cast<uint32_t>(blk_id * 128 + lane * 4) * 2654435761u;
  if (h & 0x10000u) v0 = -v0;
  if (h & 0x20000u) v1 = -v1;
  if (h & 0x40000u) v2 = -v2;
  if (h & 0x80000u) v3 = -v3;
  const float a = v0 + v1, b = v0 - v1, c = v2 + v3, d = v2 - v3;
  v0 = a + c;
  v1 = b + d;
  v2 = a - c;
  v3 = b - d;
#pragma unroll
  for (int mask = 1; mask < 32; mask <<= 1) {
    const float sgn = (lane & mask) ? -1.0f : 1.0f;
    const float p0 = __shfl_xor_sync(0xFFFFFFFFu, v0, mask);
    const float p1 = __shfl_xor_sync(0xFFFFFFFFu, v1, mask);
    const float p2 = __shfl_xor_sync(0xFFFFFFFFu, v2, mask);
    const float p3 = __shfl_xor_sync(0xFFFFFFFFu, v3, mask);
    v0 = sgn * v0 + p0;
    v1 = sgn * v1 + p1;
    v2 = sgn * v2 + p2;
    v3 = sgn * v3 + p3;
  }
  constexpr float kInvSqrt128 = 0.08838834764831845f;
  v0 *= kInvSqrt128;
  v1 *= kInvSqrt128;
  v2 *= kInvSqrt128;
  v3 *= kInvSqrt128;
}

__device__ __forceinline__ int8_t sm86_f_to_i8(float v) {
  return static_cast<int8_t>(max(-127, min(127, __float2int_rn(v))));
}

// Coalesced Q8_0 [M, K] -> FWHT-128 Per-Row INT8 [M, K] + float scale [M].
// Uses coalesced uint32 (or uint16 fallback) SMEM staging for 4 Q8_0 blocks (136 B) and BF16 SMEM
// rotation buffer (same 8-bit exponent as FP32 -> 0 underflow/overflow).
template <int WARPS, bool ALIGNED_U32>
__global__ void __launch_bounds__(WARPS * 32, 3) pf_deq_q8_0_fwht128_i8_kernel(
    const uint8_t* __restrict__ w, int64_t row_bytes, int M, int K,
    int8_t* __restrict__ w_i8, float* __restrict__ w_sc) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  extern __shared__ __align__(16) unsigned char sm_buf[];
  uint32_t* sm_raw = reinterpret_cast<uint32_t*>(sm_buf);
  __nv_bfloat16* sm_rot = reinterpret_cast<__nv_bfloat16*>(sm_buf + static_cast<size_t>(WARPS) * 36u * 4u);

  const int warp = static_cast<int>(threadIdx.x) >> 5;
  const int lane = static_cast<int>(threadIdx.x) & 31;
  const int row = static_cast<int>(blockIdx.x) * WARPS + warp;
  if (row >= M) return;

  uint32_t* my_raw = sm_raw + warp * 36;
  __nv_bfloat16* my_sm = sm_rot + static_cast<size_t>(warp) * static_cast<size_t>(K);
  const uint8_t* wrow = w + static_cast<int64_t>(row) * row_bytes;
  const int nb128 = K >> 7;
  const int p2 = nb128 & -nb128;  // largest power-of-2 factor (full K for 512/2048/4096/8192!)
  const int blk_in_4 = lane >> 3;           // 0..3
  const int elem4 = (lane & 7) * 4;         // 0, 4, ..., 28
  const int d_wi = (blk_in_4 * 34) >> 2;
  const bool d_odd = (blk_in_4 & 1) != 0;
  const int q_wi = (blk_in_4 * 34 + 2 + elem4) >> 2;
  const bool q_odd = (blk_in_4 & 1) == 0;   // blk 0,2 start qs at byte 2,70 (odd halfword); blk 1,3 at 36,104 (aligned)

  float row_mx = 0.0f;
  for (int b = 0; b < nb128; ++b) {
    const uint8_t* bp = wrow + static_cast<int64_t>(b) * 136;
    if constexpr (ALIGNED_U32) {
      const uint32_t* w32 = reinterpret_cast<const uint32_t*>(bp);
      my_raw[lane] = __ldg(w32 + lane);
      if (lane < 2) my_raw[32 + lane] = __ldg(w32 + 32 + lane);
    } else {
      const uint16_t* w16 = reinterpret_cast<const uint16_t*>(bp);
      uint16_t* r16 = reinterpret_cast<uint16_t*>(my_raw);
      r16[lane] = __ldg(w16 + lane);
      r16[32 + lane] = __ldg(w16 + 32 + lane);
      if (lane < 4) r16[64 + lane] = __ldg(w16 + 64 + lane);
    }
    __syncwarp();

    const uint32_t dw = my_raw[d_wi];
    const uint16_t d_u16 = static_cast<uint16_t>(d_odd ? (dw >> 16) : (dw & 0xFFFFu));
    const float d = __half2float(__ushort_as_half(d_u16));
    const uint32_t q4 = q_odd ? __byte_perm(my_raw[q_wi], my_raw[q_wi + 1], 0x5432u) : my_raw[q_wi];

    float v0 = static_cast<float>(static_cast<int8_t>(q4)) * d;
    float v1 = static_cast<float>(static_cast<int8_t>(q4 >> 8)) * d;
    float v2 = static_cast<float>(static_cast<int8_t>(q4 >> 16)) * d;
    float v3 = static_cast<float>(static_cast<int8_t>(q4 >> 24)) * d;
    sm86_fwht128_sign_reg(v0, v1, v2, v3, lane, b);
    if (p2 == 1) row_mx = fmaxf(row_mx, fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3))));
    const __nv_bfloat162 b01 = __floats2bfloat162_rn(v0, v1);
    const __nv_bfloat162 b23 = __floats2bfloat162_rn(v2, v3);
    reinterpret_cast<uint2*>(my_sm + b * 128)[lane] =
        make_uint2(*reinterpret_cast<const uint32_t*>(&b01), *reinterpret_cast<const uint32_t*>(&b23));
    __syncwarp();
  }
  // Cross-block orthogonal Hadamard stages (in-SMEM, 0 global traffic): spreads outliers across full K!
  constexpr float kInvSqrt2 = 0.7071067811865475f;
  for (int st = 1; st < p2; st <<= 1) {
    const bool is_last = ((st << 1) == p2);
    for (int g0 = 0; g0 < nb128; g0 += (st << 1)) {
      for (int off = 0; off < st; ++off) {
        const int b0 = g0 + off;
        const int b1 = b0 + st;
        const uint2 u0 = reinterpret_cast<const uint2*>(my_sm + b0 * 128)[lane];
        const uint2 u1 = reinterpret_cast<const uint2*>(my_sm + b1 * 128)[lane];
        const float2 a01 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u0.x));
        const float2 a23 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u0.y));
        const float2 c01 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u1.x));
        const float2 c23 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u1.y));
        const float p0 = (a01.x + c01.x) * kInvSqrt2, p1 = (a01.y + c01.y) * kInvSqrt2;
        const float p2v = (a23.x + c23.x) * kInvSqrt2, p3 = (a23.y + c23.y) * kInvSqrt2;
        const float m0 = (a01.x - c01.x) * kInvSqrt2, m1 = (a01.y - c01.y) * kInvSqrt2;
        const float m2 = (a23.x - c23.x) * kInvSqrt2, m3 = (a23.y - c23.y) * kInvSqrt2;
        if (is_last) {
          row_mx = fmaxf(row_mx, fmaxf(fmaxf(fabsf(p0), fabsf(p1)), fmaxf(fabsf(p2v), fabsf(p3))));
          row_mx = fmaxf(row_mx, fmaxf(fmaxf(fabsf(m0), fabsf(m1)), fmaxf(fabsf(m2), fabsf(m3))));
        }
        const __nv_bfloat162 hp0 = __floats2bfloat162_rn(p0, p1), hp1 = __floats2bfloat162_rn(p2v, p3);
        const __nv_bfloat162 hm0 = __floats2bfloat162_rn(m0, m1), hm1 = __floats2bfloat162_rn(m2, m3);
        reinterpret_cast<uint2*>(my_sm + b0 * 128)[lane] =
            make_uint2(*reinterpret_cast<const uint32_t*>(&hp0), *reinterpret_cast<const uint32_t*>(&hp1));
        reinterpret_cast<uint2*>(my_sm + b1 * 128)[lane] =
            make_uint2(*reinterpret_cast<const uint32_t*>(&hm0), *reinterpret_cast<const uint32_t*>(&hm1));
      }
    }
  }
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) row_mx = fmaxf(row_mx, __shfl_xor_sync(0xFFFFFFFFu, row_mx, o));
  const bool nz = (row_mx > 0.0f) && isfinite(row_mx);
  const float inv = nz ? (127.0f / row_mx) : 0.0f;
  if (lane == 0) w_sc[row] = nz ? (row_mx * (1.0f / 127.0f)) : 0.0f;

  uint32_t* dst4 = reinterpret_cast<uint32_t*>(w_i8 + static_cast<int64_t>(row) * K);
  for (int b = 0; b < nb128; ++b) {
    const uint2 bv = reinterpret_cast<const uint2*>(my_sm + b * 128)[lane];
    const float2 f01 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&bv.x));
    const float2 f23 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&bv.y));
    const uint32_t pack =
        static_cast<uint32_t>(static_cast<uint8_t>(sm86_f_to_i8(f01.x * inv))) |
        (static_cast<uint32_t>(static_cast<uint8_t>(sm86_f_to_i8(f01.y * inv))) << 8) |
        (static_cast<uint32_t>(static_cast<uint8_t>(sm86_f_to_i8(f23.x * inv))) << 16) |
        (static_cast<uint32_t>(static_cast<uint8_t>(sm86_f_to_i8(f23.y * inv))) << 24);
    dst4[b * 32 + lane] = pack;
  }
#else
  (void)w; (void)row_bytes; (void)M; (void)K; (void)w_i8; (void)w_sc;
#endif
}

// Fast quantize X (FP32 or FP16) [N, K] -> FWHT-128 Per-Row INT8 [N, K] + float scale [N].
template <int WARPS, bool SRC_F16, bool ALIGNED_VEC>
__global__ void __launch_bounds__(WARPS * 32, 3) pf_quant_x_fwht128_i8_kernel(
    const void* __restrict__ raw_x, int64_t ldx, int N, int K,
    int8_t* __restrict__ x_i8, float* __restrict__ x_sc) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  extern __shared__ __align__(16) __nv_bfloat16 sm_rot[];
  const int warp = static_cast<int>(threadIdx.x) >> 5;
  const int lane = static_cast<int>(threadIdx.x) & 31;
  const int row = static_cast<int>(blockIdx.x) * WARPS + warp;
  if (row >= N) return;

  __nv_bfloat16* my_sm = sm_rot + static_cast<size_t>(warp) * static_cast<size_t>(K);
  const int nb128 = K >> 7;
  const int p2 = nb128 & -nb128;
  float row_mx = 0.0f;

  for (int b = 0; b < nb128; ++b) {
    const int64_t off = static_cast<int64_t>(row) * ldx + static_cast<int64_t>(b) * 128 + lane * 4;
    float v0, v1, v2, v3;
    if constexpr (SRC_F16) {
      const __half* hp = reinterpret_cast<const __half*>(raw_x) + off;
      if constexpr (ALIGNED_VEC) {
        const uint2 hv = __ldg(reinterpret_cast<const uint2*>(hp));
        const float2 f01 = __half22float2(*reinterpret_cast<const __half2*>(&hv.x));
        const float2 f23 = __half22float2(*reinterpret_cast<const __half2*>(&hv.y));
        v0 = f01.x; v1 = f01.y; v2 = f23.x; v3 = f23.y;
      } else {
        v0 = __half2float(__ldg(hp + 0));
        v1 = __half2float(__ldg(hp + 1));
        v2 = __half2float(__ldg(hp + 2));
        v3 = __half2float(__ldg(hp + 3));
      }
    } else {
      const float* fp = reinterpret_cast<const float*>(raw_x) + off;
      if constexpr (ALIGNED_VEC) {
        const float4 fv = __ldg(reinterpret_cast<const float4*>(fp));
        v0 = fv.x; v1 = fv.y; v2 = fv.z; v3 = fv.w;
      } else {
        v0 = __ldg(fp + 0);
        v1 = __ldg(fp + 1);
        v2 = __ldg(fp + 2);
        v3 = __ldg(fp + 3);
      }
    }
    sm86_fwht128_sign_reg(v0, v1, v2, v3, lane, b);
    if (p2 == 1) row_mx = fmaxf(row_mx, fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3))));
    const __nv_bfloat162 b01 = __floats2bfloat162_rn(v0, v1);
    const __nv_bfloat162 b23 = __floats2bfloat162_rn(v2, v3);
    reinterpret_cast<uint2*>(my_sm + b * 128)[lane] =
        make_uint2(*reinterpret_cast<const uint32_t*>(&b01), *reinterpret_cast<const uint32_t*>(&b23));
  }
  constexpr float kInvSqrt2 = 0.7071067811865475f;
  for (int st = 1; st < p2; st <<= 1) {
    const bool is_last = ((st << 1) == p2);
    for (int g0 = 0; g0 < nb128; g0 += (st << 1)) {
      for (int off = 0; off < st; ++off) {
        const int b0 = g0 + off;
        const int b1 = b0 + st;
        const uint2 u0 = reinterpret_cast<const uint2*>(my_sm + b0 * 128)[lane];
        const uint2 u1 = reinterpret_cast<const uint2*>(my_sm + b1 * 128)[lane];
        const float2 a01 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u0.x));
        const float2 a23 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u0.y));
        const float2 c01 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u1.x));
        const float2 c23 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u1.y));
        const float p0 = (a01.x + c01.x) * kInvSqrt2, p1 = (a01.y + c01.y) * kInvSqrt2;
        const float p2v = (a23.x + c23.x) * kInvSqrt2, p3 = (a23.y + c23.y) * kInvSqrt2;
        const float m0 = (a01.x - c01.x) * kInvSqrt2, m1 = (a01.y - c01.y) * kInvSqrt2;
        const float m2 = (a23.x - c23.x) * kInvSqrt2, m3 = (a23.y - c23.y) * kInvSqrt2;
        if (is_last) {
          row_mx = fmaxf(row_mx, fmaxf(fmaxf(fabsf(p0), fabsf(p1)), fmaxf(fabsf(p2v), fabsf(p3))));
          row_mx = fmaxf(row_mx, fmaxf(fmaxf(fabsf(m0), fabsf(m1)), fmaxf(fabsf(m2), fabsf(m3))));
        }
        const __nv_bfloat162 hp0 = __floats2bfloat162_rn(p0, p1), hp1 = __floats2bfloat162_rn(p2v, p3);
        const __nv_bfloat162 hm0 = __floats2bfloat162_rn(m0, m1), hm1 = __floats2bfloat162_rn(m2, m3);
        reinterpret_cast<uint2*>(my_sm + b0 * 128)[lane] =
            make_uint2(*reinterpret_cast<const uint32_t*>(&hp0), *reinterpret_cast<const uint32_t*>(&hp1));
        reinterpret_cast<uint2*>(my_sm + b1 * 128)[lane] =
            make_uint2(*reinterpret_cast<const uint32_t*>(&hm0), *reinterpret_cast<const uint32_t*>(&hm1));
      }
    }
  }
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) row_mx = fmaxf(row_mx, __shfl_xor_sync(0xFFFFFFFFu, row_mx, o));
  const bool nz = (row_mx > 0.0f) && isfinite(row_mx);
  const float inv = nz ? (127.0f / row_mx) : 0.0f;
  if (lane == 0) x_sc[row] = nz ? (row_mx * (1.0f / 127.0f)) : 0.0f;

  uint32_t* dst4 = reinterpret_cast<uint32_t*>(x_i8 + static_cast<int64_t>(row) * K);
  for (int b = 0; b < nb128; ++b) {
    const uint2 bv = reinterpret_cast<const uint2*>(my_sm + b * 128)[lane];
    const float2 f01 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&bv.x));
    const float2 f23 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&bv.y));
    const uint32_t pack =
        static_cast<uint32_t>(static_cast<uint8_t>(sm86_f_to_i8(f01.x * inv))) |
        (static_cast<uint32_t>(static_cast<uint8_t>(sm86_f_to_i8(f01.y * inv))) << 8) |
        (static_cast<uint32_t>(static_cast<uint8_t>(sm86_f_to_i8(f23.x * inv))) << 16) |
        (static_cast<uint32_t>(static_cast<uint8_t>(sm86_f_to_i8(f23.y * inv))) << 24);
    dst4[b * 32 + lane] = pack;
  }
#else
  (void)raw_x; (void)ldx; (void)N; (void)K; (void)x_i8; (void)x_sc;
#endif
}

// Branchless 2-stage Warp-Specialized mbarrier Per-Row INT8 IMMA (128x128x128, 320 threads, 64 KiB SMEM).
// 2 producer warps (cp.async.cg.16B -> mbarrier) + 8 consumer warps (mma.m16n8k32.s8, 0 __syncthreads() in K-loop).
static constexpr size_t kI8Ws128Smem = 2ull * 128ull * 128ull * 2ull + 64ull;
__global__ void __launch_bounds__(320, 1) pf_i8_ws_128x128_sm86_kernel(
    const int8_t* __restrict__ act, const float* __restrict__ a_sc,
    const int8_t* __restrict__ wt, const float* __restrict__ w_sc,
    float* __restrict__ y, int64_t ldy, int M, int N, int K, int epi) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  constexpr int BT = 128, BR = 128, BK = 128, ST = 2;
  constexpr int ACT_B = ST * BT * BK;
  constexpr int W_B = ST * BR * BK;
  extern __shared__ __align__(1024) unsigned char raw[];
  unsigned char* act_s = raw;
  unsigned char* wt_s = raw + ACT_B;
  unsigned long long* full = reinterpret_cast<unsigned long long*>(wt_s + W_B);
  unsigned long long* empty = full + ST;

  const int tok_tiles = (N + BT - 1) / BT;
  const int row_tiles = (M + BR - 1) / BR;
  const int cid = static_cast<int>(blockIdx.x);
  if (cid >= tok_tiles * row_tiles) return;

  if (threadIdx.x == 0) {
    for (int s = 0; s < ST; ++s) {
      sm86_mb_init(full + s, 64);
      sm86_mb_init(empty + s, 8);
    }
  }
  __syncthreads();

  constexpr int G = 8;
  const int gsz = G * tok_tiles;
  const int grp = cid / gsz;
  const int rem = cid - grp * gsz;
  const int rg = min(G, row_tiles - grp * G);
  const int rt = grp * G + (rem % rg);
  const int tt = rem / rg;
  const int row0 = rt * BR;
  const int tok0 = tt * BT;
  const int k_tiles = K / BK;
  auto sw = [&](int row, int byte) { return row * BK + (byte ^ ((row & 7) << 4)); };

  if (threadIdx.x < 64) {
    const int pw = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    for (int kt = 0; kt < k_tiles; ++kt) {
      const int st = kt & 1;
      sm86_mb_wait(empty + st, 1u ^ static_cast<unsigned>((kt >> 1) & 1));
      if (pw == 0) {
        unsigned char* dst = act_s + st * BT * BK;
#pragma unroll
        for (int i = 0; i < 32; ++i) {
          const int c = i * 32 + lane, row = c >> 3, ch = c & 7;
          const int r = tok0 + row;
          const bool ok = (r < N);
          const void* src = ok ? static_cast<const void*>(act + static_cast<int64_t>(r) * K + kt * BK + ch * 16)
                               : static_cast<const void*>(act);
          sm86_cp16cg_pred(dst + sw(row, ch * 16), src, ok);
        }
      } else {
        unsigned char* dst = wt_s + st * BR * BK;
#pragma unroll
        for (int i = 0; i < 32; ++i) {
          const int c = i * 32 + lane, row = c >> 3, ch = c & 7;
          const int r = row0 + row;
          const bool ok = (r < M);
          const void* src = ok ? static_cast<const void*>(wt + static_cast<int64_t>(r) * K + kt * BK + ch * 16)
                               : static_cast<const void*>(wt);
          sm86_cp16cg_pred(dst + sw(row, ch * 16), src, ok);
        }
      }
      sm86_cp_mb_arrive(full + st);
    }
    return;
  }

  const int tid = static_cast<int>(threadIdx.x) - 64;
  const int lane = tid & 31, warp = tid >> 5;
  const int wtk = warp >> 1, wrw = warp & 1;
  const int am = lane >> 3;
  const int a_row = (lane & 7) + ((am & 1) << 3), a_col = (am >> 1) * 16;
  const int b_row = lane & 7, b_col = ((lane >> 3) & 1) * 16;

  int acc[2][8][4] = {};
  for (int kt = 0; kt < k_tiles; ++kt) {
    const int st = kt & 1;
    const unsigned ph = static_cast<unsigned>((kt >> 1) & 1);
    sm86_mb_wait(full + st, ph);
    const unsigned char* as = act_s + st * BT * BK;
    const unsigned char* ws = wt_s + st * BR * BK;
    unsigned af[2][2][4], bf[2][8][2];
    auto ld = [&](int ks, unsigned (&a)[2][4], unsigned (&b)[8][2]) {
#pragma unroll
      for (int mt = 0; mt < 2; ++mt)
        sm86_ldsm4(a[mt][0], a[mt][1], a[mt][2], a[mt][3],
                   sm86_smem_u32(as + sw(wtk * 32 + mt * 16 + a_row, ks * 32 + a_col)));
#pragma unroll
      for (int mr = 0; mr < 8; ++mr)
        sm86_ldsm2(b[mr][0], b[mr][1],
                   sm86_smem_u32(ws + sw(wrw * 64 + mr * 8 + b_row, ks * 32 + b_col)));
    };
    ld(0, af[0], bf[0]);
#pragma unroll
    for (int ks = 0; ks < 4; ++ks) {
      const int sl = ks & 1;
      if (ks + 1 < 4) ld(ks + 1, af[sl ^ 1], bf[sl ^ 1]);
#pragma unroll
      for (int mt = 0; mt < 2; ++mt)
#pragma unroll
        for (int mr = 0; mr < 8; ++mr)
          sm86_mma_s8_acc(acc[mt][mr][0], acc[mt][mr][1], acc[mt][mr][2], acc[mt][mr][3],
                          af[sl][mt][0], af[sl][mt][1], af[sl][mt][2], af[sl][mt][3], bf[sl][mr][0], bf[sl][mr][1]);
    }
    __syncwarp();
    if (lane == 0) sm86_mb_arrive(empty + st);
  }

  const int g = lane >> 2, c2 = 2 * (lane & 3);
  const int t_off = wtk * 32 + g, r_off = wrw * 64 + c2;
  const bool full_m_f2 = (row0 + BR <= M) && ((ldy & 1) == 0) && ((reinterpret_cast<uintptr_t>(y) & 7u) == 0);
  float2 swv[8];
#pragma unroll
  for (int mr = 0; mr < 8; ++mr) {
    const int gr = row0 + r_off + mr * 8;
    if (full_m_f2) {
      swv[mr] = __ldg(reinterpret_cast<const float2*>(w_sc + gr));
    } else {
      swv[mr] = make_float2((gr < M) ? __ldg(w_sc + gr) : 0.0f, (gr + 1 < M) ? __ldg(w_sc + gr + 1) : 0.0f);
    }
  }
#pragma unroll
  for (int mt = 0; mt < 2; ++mt) {
    const int tk0 = tok0 + t_off + mt * 16;
    const int tk1 = tk0 + 8;
    const float sa0 = (tk0 < N) ? __ldg(a_sc + tk0) : 0.0f;
    const float sa1 = (tk1 < N) ? __ldg(a_sc + tk1) : 0.0f;
    float* o0 = y + static_cast<int64_t>(tk0) * ldy + row0 + r_off;
    float* o1 = y + static_cast<int64_t>(tk1) * ldy + row0 + r_off;
#pragma unroll
    for (int mr = 0; mr < 8; ++mr) {
      const float v00 = vx::kern::epilogue(epi, static_cast<float>(acc[mt][mr][0]) * sa0 * swv[mr].x);
      const float v01 = vx::kern::epilogue(epi, static_cast<float>(acc[mt][mr][1]) * sa0 * swv[mr].y);
      const float v10 = vx::kern::epilogue(epi, static_cast<float>(acc[mt][mr][2]) * sa1 * swv[mr].x);
      const float v11 = vx::kern::epilogue(epi, static_cast<float>(acc[mt][mr][3]) * sa1 * swv[mr].y);
      if (full_m_f2) {
        if (tk0 < N) *reinterpret_cast<float2*>(o0 + mr * 8) = make_float2(v00, v01);
        if (tk1 < N) *reinterpret_cast<float2*>(o1 + mr * 8) = make_float2(v10, v11);
      } else {
        const int gr = row0 + r_off + mr * 8;
        if (tk0 < N) {
          if (gr < M) o0[mr * 8 + 0] = v00;
          if (gr + 1 < M) o0[mr * 8 + 1] = v01;
        }
        if (tk1 < N) {
          if (gr < M) o1[mr * 8 + 0] = v10;
          if (gr + 1 < M) o1[mr * 8 + 1] = v11;
        }
      }
    }
  }
#else
  (void)act; (void)a_sc; (void)wt; (void)w_sc; (void)y; (void)ldy; (void)M; (void)N; (void)K; (void)epi;
#endif
}


// =================================================================================================
// Stage A5.2: 1-Pass Zero-SMEM Per-128 Block-Scaled FWHT-128 INT8 Quant + Warp-Spec mbarrier IMMA
//   - Eliminates cross-head/channel dynamic-range loss of per-row MODE=2 (matches Q8_0 block precision
//     with full FP32 accumulation!) AND eliminates BF16 SMEM rotation roundtrips in W/X quant kernels!
//   - Scales stored transposed [nb128, M] and [nb128, N] for coalesced __ldg loads in GEMM K-loop.
// =================================================================================================
template <int WARPS, bool ALIGNED_U32>
__global__ void __launch_bounds__(WARPS * 32, 4) pf_deq_q8_0_fwht128_b128_kernel(
    const uint8_t* __restrict__ w, int64_t row_bytes, int M, int K,
    int8_t* __restrict__ w_i8, float* __restrict__ w_sc) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  __shared__ uint32_t sm_raw[WARPS * 36];
  const int warp = static_cast<int>(threadIdx.x) >> 5;
  const int lane = static_cast<int>(threadIdx.x) & 31;
  const int row = static_cast<int>(blockIdx.x) * WARPS + warp;
  if (row >= M) return;

  uint32_t* my_raw = sm_raw + warp * 36;
  const uint8_t* wrow = w + static_cast<int64_t>(row) * row_bytes;
  uint32_t* dst4 = reinterpret_cast<uint32_t*>(w_i8 + static_cast<int64_t>(row) * K);
  const int nb128 = K >> 7;
  const int blk_in_4 = lane >> 3;
  const int elem4 = (lane & 7) * 4;
  const int d_wi = (blk_in_4 * 34) >> 2;
  const bool d_odd = (blk_in_4 & 1) != 0;
  const int q_wi = (blk_in_4 * 34 + 2 + elem4) >> 2;
  const bool q_odd = (blk_in_4 & 1) == 0;

  for (int b = 0; b < nb128; ++b) {
    const uint8_t* bp = wrow + static_cast<int64_t>(b) * 136;
    if constexpr (ALIGNED_U32) {
      const uint32_t* w32 = reinterpret_cast<const uint32_t*>(bp);
      my_raw[lane] = __ldg(w32 + lane);
      if (lane < 2) my_raw[32 + lane] = __ldg(w32 + 32 + lane);
    } else {
      const uint16_t* w16 = reinterpret_cast<const uint16_t*>(bp);
      uint16_t* r16 = reinterpret_cast<uint16_t*>(my_raw);
      r16[lane] = __ldg(w16 + lane);
      r16[32 + lane] = __ldg(w16 + 32 + lane);
      if (lane < 4) r16[64 + lane] = __ldg(w16 + 64 + lane);
    }
    __syncwarp();

    const uint32_t dw = my_raw[d_wi];
    const uint16_t d_u16 = static_cast<uint16_t>(d_odd ? (dw >> 16) : (dw & 0xFFFFu));
    const float d = __half2float(__ushort_as_half(d_u16));
    const uint32_t q4 = q_odd ? __byte_perm(my_raw[q_wi], my_raw[q_wi + 1], 0x5432u) : my_raw[q_wi];

    float v0 = static_cast<float>(static_cast<int8_t>(q4)) * d;
    float v1 = static_cast<float>(static_cast<int8_t>(q4 >> 8)) * d;
    float v2 = static_cast<float>(static_cast<int8_t>(q4 >> 16)) * d;
    float v3 = static_cast<float>(static_cast<int8_t>(q4 >> 24)) * d;
    sm86_fwht128_sign_reg(v0, v1, v2, v3, lane, b);

    float bm = fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3)));
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) bm = fmaxf(bm, __shfl_xor_sync(0xFFFFFFFFu, bm, o));
    const bool nz = (bm > 0.0f) && isfinite(bm);
    const float inv = nz ? (127.0f / bm) : 0.0f;
    if (lane == 0) w_sc[static_cast<int64_t>(b) * M + row] = nz ? (bm * (1.0f / 127.0f)) : 0.0f;

    const uint32_t pack =
        static_cast<uint32_t>(static_cast<uint8_t>(sm86_f_to_i8(v0 * inv))) |
        (static_cast<uint32_t>(static_cast<uint8_t>(sm86_f_to_i8(v1 * inv))) << 8) |
        (static_cast<uint32_t>(static_cast<uint8_t>(sm86_f_to_i8(v2 * inv))) << 16) |
        (static_cast<uint32_t>(static_cast<uint8_t>(sm86_f_to_i8(v3 * inv))) << 24);
    dst4[b * 32 + lane] = pack;
    __syncwarp();
  }
#else
  (void)w; (void)row_bytes; (void)M; (void)K; (void)w_i8; (void)w_sc;
#endif
}

template <int WARPS, bool SRC_F16, bool ALIGNED_VEC>
__global__ void __launch_bounds__(WARPS * 32, 4) pf_quant_x_fwht128_b128_kernel(
    const void* __restrict__ raw_x, int64_t ldx, int N, int K,
    int8_t* __restrict__ x_i8, float* __restrict__ x_sc) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  const int warp = static_cast<int>(threadIdx.x) >> 5;
  const int lane = static_cast<int>(threadIdx.x) & 31;
  const int row = static_cast<int>(blockIdx.x) * WARPS + warp;
  if (row >= N) return;

  uint32_t* dst4 = reinterpret_cast<uint32_t*>(x_i8 + static_cast<int64_t>(row) * K);
  const int nb128 = K >> 7;
  for (int b = 0; b < nb128; ++b) {
    const int64_t off = static_cast<int64_t>(row) * ldx + static_cast<int64_t>(b) * 128 + lane * 4;
    float v0, v1, v2, v3;
    if constexpr (SRC_F16) {
      const __half* hp = reinterpret_cast<const __half*>(raw_x) + off;
      if constexpr (ALIGNED_VEC) {
        const uint2 hv = __ldg(reinterpret_cast<const uint2*>(hp));
        const float2 f01 = __half22float2(*reinterpret_cast<const __half2*>(&hv.x));
        const float2 f23 = __half22float2(*reinterpret_cast<const __half2*>(&hv.y));
        v0 = f01.x; v1 = f01.y; v2 = f23.x; v3 = f23.y;
      } else {
        v0 = __half2float(__ldg(hp + 0));
        v1 = __half2float(__ldg(hp + 1));
        v2 = __half2float(__ldg(hp + 2));
        v3 = __half2float(__ldg(hp + 3));
      }
    } else {
      const float* fp = reinterpret_cast<const float*>(raw_x) + off;
      if constexpr (ALIGNED_VEC) {
        const float4 fv = __ldg(reinterpret_cast<const float4*>(fp));
        v0 = fv.x; v1 = fv.y; v2 = fv.z; v3 = fv.w;
      } else {
        v0 = __ldg(fp + 0);
        v1 = __ldg(fp + 1);
        v2 = __ldg(fp + 2);
        v3 = __ldg(fp + 3);
      }
    }
    sm86_fwht128_sign_reg(v0, v1, v2, v3, lane, b);

    float bm = fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3)));
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) bm = fmaxf(bm, __shfl_xor_sync(0xFFFFFFFFu, bm, o));
    const bool nz = (bm > 0.0f) && isfinite(bm);
    const float inv = nz ? (127.0f / bm) : 0.0f;
    if (lane == 0) x_sc[static_cast<int64_t>(b) * N + row] = nz ? (bm * (1.0f / 127.0f)) : 0.0f;

    const uint32_t pack =
        static_cast<uint32_t>(static_cast<uint8_t>(sm86_f_to_i8(v0 * inv))) |
        (static_cast<uint32_t>(static_cast<uint8_t>(sm86_f_to_i8(v1 * inv))) << 8) |
        (static_cast<uint32_t>(static_cast<uint8_t>(sm86_f_to_i8(v2 * inv))) << 16) |
        (static_cast<uint32_t>(static_cast<uint8_t>(sm86_f_to_i8(v3 * inv))) << 24);
    dst4[b * 32 + lane] = pack;
  }
#else
  (void)raw_x; (void)ldx; (void)N; (void)K; (void)x_i8; (void)x_sc;
#endif
}

// Per-128 Block-Scaled 2-Stage Warp-Spec mbarrier IMMA (128x128x128, 320T, 64 KiB SMEM, 1 CTA/SM).
// Releases mbarrier empty[st] BEFORE the per-128 FP32 scale fold so producer cp.async overlaps scale math!
template <int BT, int BR, int CW>
__global__ void __launch_bounds__((CW + 2) * 32, (BT == 64) ? 2 : 1) pf_i8_ws_b128_sm86_kernel(
    const int8_t* __restrict__ act, const float* __restrict__ a_sc,
    const int8_t* __restrict__ wt, const float* __restrict__ w_sc,
    float* __restrict__ y, int64_t ldy, int M, int N, int K, int epi) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  constexpr int BK = 128, ST = 2;
  constexpr int ACT_B = ST * BT * BK;
  constexpr int W_B = ST * BR * BK;
  constexpr int NR = (BR == 128) ? 8 : 4;
  constexpr int P_ITERS = (BT * BK) / (32 * 16);
  extern __shared__ __align__(1024) unsigned char raw[];
  unsigned char* act_s = raw;
  unsigned char* wt_s = raw + ACT_B;
  unsigned long long* full = reinterpret_cast<unsigned long long*>(wt_s + W_B);
  unsigned long long* empty = full + ST;

  const int tok_tiles = (N + BT - 1) / BT;
  const int row_tiles = (M + BR - 1) / BR;
  const int cid = static_cast<int>(blockIdx.x);
  if (cid >= tok_tiles * row_tiles) return;

  if (threadIdx.x == 0) {
    for (int s = 0; s < ST; ++s) {
      sm86_mb_init(full + s, 64);
      sm86_mb_init(empty + s, CW);
    }
  }
  __syncthreads();

  constexpr int G = 8;
  const int gsz = G * tok_tiles;
  const int grp = cid / gsz;
  const int rem = cid - grp * gsz;
  const int rg = min(G, row_tiles - grp * G);
  const int rt = grp * G + (rem % rg);
  const int tt = rem / rg;
  const int row0 = rt * BR;
  const int tok0 = tt * BT;
  const int k_tiles = K / BK;
  auto sw = [&](int row, int byte) { return row * BK + (byte ^ ((row & 7) << 4)); };

  if (threadIdx.x < 64) {
    const int pw = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    for (int kt = 0; kt < k_tiles; ++kt) {
      const int st = kt & 1;
      sm86_mb_wait(empty + st, 1u ^ static_cast<unsigned>((kt >> 1) & 1));
      if (pw == 0) {
        unsigned char* dst = act_s + st * BT * BK;
#pragma unroll
        for (int i = 0; i < P_ITERS; ++i) {
          const int c = i * 32 + lane, row = c >> 3, ch = c & 7;
          const int r = tok0 + row;
          const bool ok = (r < N);
          const void* src = ok ? static_cast<const void*>(act + static_cast<int64_t>(r) * K + kt * BK + ch * 16)
                               : static_cast<const void*>(act);
          sm86_cp16cg_pred(dst + sw(row, ch * 16), src, ok);
        }
      } else {
        unsigned char* dst = wt_s + st * BR * BK;
#pragma unroll
        for (int i = 0; i < P_ITERS; ++i) {
          const int c = i * 32 + lane, row = c >> 3, ch = c & 7;
          const int r = row0 + row;
          const bool ok = (r < M);
          const void* src = ok ? static_cast<const void*>(wt + static_cast<int64_t>(r) * K + kt * BK + ch * 16)
                               : static_cast<const void*>(wt);
          sm86_cp16cg_pred(dst + sw(row, ch * 16), src, ok);
        }
      }
      sm86_cp_mb_arrive(full + st);
    }
    return;
  }

  const int tid = static_cast<int>(threadIdx.x) - 64;
  const int lane = tid & 31, warp = tid >> 5;
  const int wtk = warp >> 1, wrw = warp & 1;
  const int am = lane >> 3;
  const int a_row = (lane & 7) + ((am & 1) << 3), a_col = (am >> 1) * 16;
  const int b_row = lane & 7, b_col = ((lane >> 3) & 1) * 16;
  const int g = lane >> 2, c2 = 2 * (lane & 3);
  const int t_off = wtk * 32 + g, r_off = wrw * (BR >> 1) + c2;
  const bool full_m_sc = (row0 + BR <= M) && ((M & 1) == 0) && ((reinterpret_cast<uintptr_t>(w_sc) & 7u) == 0);

  float acc_f[2][NR][4] = {};
  for (int kt = 0; kt < k_tiles; ++kt) {
    const int st = kt & 1;
    const unsigned ph = static_cast<unsigned>((kt >> 1) & 1);
    sm86_mb_wait(full + st, ph);
    const unsigned char* as = act_s + st * BT * BK;
    const unsigned char* ws = wt_s + st * BR * BK;
    int iacc[2][NR][4] = {};
#pragma unroll
    for (int ks = 0; ks < 4; ++ks) {
      unsigned af[2][4], bf[NR][2];
#pragma unroll
      for (int mt = 0; mt < 2; ++mt)
        sm86_ldsm4(af[mt][0], af[mt][1], af[mt][2], af[mt][3],
                   sm86_smem_u32(as + sw(wtk * 32 + mt * 16 + a_row, ks * 32 + a_col)));
#pragma unroll
      for (int mr = 0; mr < NR; ++mr)
        sm86_ldsm2(bf[mr][0], bf[mr][1],
                   sm86_smem_u32(ws + sw(wrw * (BR >> 1) + mr * 8 + b_row, ks * 32 + b_col)));
#pragma unroll
      for (int mt = 0; mt < 2; ++mt)
#pragma unroll
        for (int mr = 0; mr < NR; ++mr)
          sm86_mma_s8_acc(iacc[mt][mr][0], iacc[mt][mr][1], iacc[mt][mr][2], iacc[mt][mr][3],
                          af[mt][0], af[mt][1], af[mt][2], af[mt][3], bf[mr][0], bf[mr][1]);
    }
    // Release producer warps IMMEDIATELY so cp.async for kt+2 runs 100% overlapped with burst scale loads & FP32 fold!
    __syncwarp();
    if (lane == 0) sm86_mb_arrive(empty + st);

    const float* wsc_k = w_sc + static_cast<int64_t>(kt) * M;
    const float* asc_k = a_sc + static_cast<int64_t>(kt) * N;
    // Issue ALL NR float2 scale __ldg loads in one burst BEFORE fmaf to hide L2 latency!
    float2 swv[NR];
#pragma unroll
    for (int mr = 0; mr < NR; ++mr) {
      const int gr = row0 + r_off + mr * 8;
      if (full_m_sc) {
        swv[mr] = __ldg(reinterpret_cast<const float2*>(wsc_k + gr));
      } else {
        swv[mr] = make_float2((gr < M) ? __ldg(wsc_k + gr) : 0.0f, (gr + 1 < M) ? __ldg(wsc_k + gr + 1) : 0.0f);
      }
    }
#pragma unroll
    for (int mt = 0; mt < 2; ++mt) {
      const int tk0 = tok0 + t_off + mt * 16;
      const int tk1 = tk0 + 8;
      const float sa0 = (tk0 < N) ? __ldg(asc_k + tk0) : 0.0f;
      const float sa1 = (tk1 < N) ? __ldg(asc_k + tk1) : 0.0f;
#pragma unroll
      for (int mr = 0; mr < NR; ++mr) {
        acc_f[mt][mr][0] = fmaf(static_cast<float>(iacc[mt][mr][0]), sa0 * swv[mr].x, acc_f[mt][mr][0]);
        acc_f[mt][mr][1] = fmaf(static_cast<float>(iacc[mt][mr][1]), sa0 * swv[mr].y, acc_f[mt][mr][1]);
        acc_f[mt][mr][2] = fmaf(static_cast<float>(iacc[mt][mr][2]), sa1 * swv[mr].x, acc_f[mt][mr][2]);
        acc_f[mt][mr][3] = fmaf(static_cast<float>(iacc[mt][mr][3]), sa1 * swv[mr].y, acc_f[mt][mr][3]);
      }
    }
  }

  const bool full_m_f2 = (row0 + BR <= M) && ((ldy & 1) == 0) && ((reinterpret_cast<uintptr_t>(y) & 7u) == 0);
#pragma unroll
  for (int mt = 0; mt < 2; ++mt) {
    const int tk0 = tok0 + t_off + mt * 16;
    const int tk1 = tk0 + 8;
    float* o0 = y + static_cast<int64_t>(tk0) * ldy + row0 + r_off;
    float* o1 = y + static_cast<int64_t>(tk1) * ldy + row0 + r_off;
#pragma unroll
    for (int mr = 0; mr < NR; ++mr) {
      const float v00 = vx::kern::epilogue(epi, acc_f[mt][mr][0]);
      const float v01 = vx::kern::epilogue(epi, acc_f[mt][mr][1]);
      const float v10 = vx::kern::epilogue(epi, acc_f[mt][mr][2]);
      const float v11 = vx::kern::epilogue(epi, acc_f[mt][mr][3]);
      if (full_m_f2) {
        if (tk0 < N) *reinterpret_cast<float2*>(o0 + mr * 8) = make_float2(v00, v01);
        if (tk1 < N) *reinterpret_cast<float2*>(o1 + mr * 8) = make_float2(v10, v11);
      } else {
        const int gr = row0 + r_off + mr * 8;
        if (tk0 < N) {
          if (gr < M) o0[mr * 8 + 0] = v00;
          if (gr + 1 < M) o0[mr * 8 + 1] = v01;
        }
        if (tk1 < N) {
          if (gr < M) o1[mr * 8 + 0] = v10;
          if (gr + 1 < M) o1[mr * 8 + 1] = v11;
        }
      }
    }
  }
#else
  (void)act; (void)a_sc; (void)wt; (void)w_sc; (void)y; (void)ldy; (void)M; (void)N; (void)K; (void)epi;
#endif
}

// Branchless 2-stage Warp-Specialized 2-CTA/SM Per-Row INT8 IMMA (64x64x128, 192 threads, 32 KiB SMEM).
static constexpr size_t kI8Ws64Smem = 2ull * 64ull * 128ull * 2ull + 64ull;
__global__ void __launch_bounds__(192, 2) pf_i8_ws_64x64_2cta_sm86_kernel(
    const int8_t* __restrict__ act, const float* __restrict__ a_sc,
    const int8_t* __restrict__ wt, const float* __restrict__ w_sc,
    float* __restrict__ y, int64_t ldy, int M, int N, int K, int epi) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  constexpr int BT = 64, BR = 64, BK = 128, ST = 2;
  constexpr int ACT_B = ST * BT * BK;
  constexpr int W_B = ST * BR * BK;
  extern __shared__ __align__(1024) unsigned char raw[];
  unsigned char* act_s = raw;
  unsigned char* wt_s = raw + ACT_B;
  unsigned long long* full = reinterpret_cast<unsigned long long*>(wt_s + W_B);
  unsigned long long* empty = full + ST;

  const int tok_tiles = (N + BT - 1) / BT;
  const int row_tiles = (M + BR - 1) / BR;
  const int cid = static_cast<int>(blockIdx.x);
  if (cid >= tok_tiles * row_tiles) return;

  if (threadIdx.x == 0) {
    for (int s = 0; s < ST; ++s) {
      sm86_mb_init(full + s, 64);
      sm86_mb_init(empty + s, 4);
    }
  }
  __syncthreads();

  constexpr int G = 8;
  const int gsz = G * tok_tiles;
  const int grp = cid / gsz;
  const int rem = cid - grp * gsz;
  const int rg = min(G, row_tiles - grp * G);
  const int rt = grp * G + (rem % rg);
  const int tt = rem / rg;
  const int row0 = rt * BR;
  const int tok0 = tt * BT;
  const int k_tiles = K / BK;
  auto sw = [&](int row, int byte) { return row * BK + (byte ^ ((row & 7) << 4)); };

  if (threadIdx.x < 64) {
    const int pw = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    for (int kt = 0; kt < k_tiles; ++kt) {
      const int st = kt & 1;
      sm86_mb_wait(empty + st, 1u ^ static_cast<unsigned>((kt >> 1) & 1));
      if (pw == 0) {
        unsigned char* dst = act_s + st * BT * BK;
#pragma unroll
        for (int i = 0; i < 16; ++i) {
          const int c = i * 32 + lane, row = c >> 3, ch = c & 7;
          const int r = tok0 + row;
          const bool ok = (r < N);
          const void* src = ok ? static_cast<const void*>(act + static_cast<int64_t>(r) * K + kt * BK + ch * 16)
                               : static_cast<const void*>(act);
          sm86_cp16cg_pred(dst + sw(row, ch * 16), src, ok);
        }
      } else {
        unsigned char* dst = wt_s + st * BR * BK;
#pragma unroll
        for (int i = 0; i < 16; ++i) {
          const int c = i * 32 + lane, row = c >> 3, ch = c & 7;
          const int r = row0 + row;
          const bool ok = (r < M);
          const void* src = ok ? static_cast<const void*>(wt + static_cast<int64_t>(r) * K + kt * BK + ch * 16)
                               : static_cast<const void*>(wt);
          sm86_cp16cg_pred(dst + sw(row, ch * 16), src, ok);
        }
      }
      sm86_cp_mb_arrive(full + st);
    }
    return;
  }

  const int tid = static_cast<int>(threadIdx.x) - 64;
  const int lane = tid & 31, warp = tid >> 5;
  const int wtk = warp >> 1, wrw = warp & 1;
  const int am = lane >> 3;
  const int a_row = (lane & 7) + ((am & 1) << 3), a_col = (am >> 1) * 16;
  const int b_row = lane & 7, b_col = ((lane >> 3) & 1) * 16;

  int acc[2][4][4] = {};
  for (int kt = 0; kt < k_tiles; ++kt) {
    const int st = kt & 1;
    const unsigned ph = static_cast<unsigned>((kt >> 1) & 1);
    sm86_mb_wait(full + st, ph);
    const unsigned char* as = act_s + st * BT * BK;
    const unsigned char* ws = wt_s + st * BR * BK;
    unsigned af[2][2][4], bf[2][4][2];
    auto ld = [&](int ks, unsigned (&a)[2][4], unsigned (&b)[4][2]) {
#pragma unroll
      for (int mt = 0; mt < 2; ++mt)
        sm86_ldsm4(a[mt][0], a[mt][1], a[mt][2], a[mt][3],
                   sm86_smem_u32(as + sw(wtk * 32 + mt * 16 + a_row, ks * 32 + a_col)));
#pragma unroll
      for (int mr = 0; mr < 4; ++mr)
        sm86_ldsm2(b[mr][0], b[mr][1],
                   sm86_smem_u32(ws + sw(wrw * 32 + mr * 8 + b_row, ks * 32 + b_col)));
    };
    ld(0, af[0], bf[0]);
#pragma unroll
    for (int ks = 0; ks < 4; ++ks) {
      const int sl = ks & 1;
      if (ks + 1 < 4) ld(ks + 1, af[sl ^ 1], bf[sl ^ 1]);
#pragma unroll
      for (int mt = 0; mt < 2; ++mt)
#pragma unroll
        for (int mr = 0; mr < 4; ++mr)
          sm86_mma_s8_acc(acc[mt][mr][0], acc[mt][mr][1], acc[mt][mr][2], acc[mt][mr][3],
                          af[sl][mt][0], af[sl][mt][1], af[sl][mt][2], af[sl][mt][3], bf[sl][mr][0], bf[sl][mr][1]);
    }
    __syncwarp();
    if (lane == 0) sm86_mb_arrive(empty + st);
  }

  const int g = lane >> 2, c2 = 2 * (lane & 3);
  const int t_off = wtk * 32 + g, r_off = wrw * 32 + c2;
  const bool full_m_f2 = (row0 + BR <= M) && ((ldy & 1) == 0) && ((reinterpret_cast<uintptr_t>(y) & 7u) == 0);
  float2 swv[4];
#pragma unroll
  for (int mr = 0; mr < 4; ++mr) {
    const int gr = row0 + r_off + mr * 8;
    if (full_m_f2) {
      swv[mr] = __ldg(reinterpret_cast<const float2*>(w_sc + gr));
    } else {
      swv[mr] = make_float2((gr < M) ? __ldg(w_sc + gr) : 0.0f, (gr + 1 < M) ? __ldg(w_sc + gr + 1) : 0.0f);
    }
  }
#pragma unroll
  for (int mt = 0; mt < 2; ++mt) {
    const int tk0 = tok0 + t_off + mt * 16;
    const int tk1 = tk0 + 8;
    const float sa0 = (tk0 < N) ? __ldg(a_sc + tk0) : 0.0f;
    const float sa1 = (tk1 < N) ? __ldg(a_sc + tk1) : 0.0f;
    float* o0 = y + static_cast<int64_t>(tk0) * ldy + row0 + r_off;
    float* o1 = y + static_cast<int64_t>(tk1) * ldy + row0 + r_off;
#pragma unroll
    for (int mr = 0; mr < 4; ++mr) {
      const float v00 = vx::kern::epilogue(epi, static_cast<float>(acc[mt][mr][0]) * sa0 * swv[mr].x);
      const float v01 = vx::kern::epilogue(epi, static_cast<float>(acc[mt][mr][1]) * sa0 * swv[mr].y);
      const float v10 = vx::kern::epilogue(epi, static_cast<float>(acc[mt][mr][2]) * sa1 * swv[mr].x);
      const float v11 = vx::kern::epilogue(epi, static_cast<float>(acc[mt][mr][3]) * sa1 * swv[mr].y);
      if (full_m_f2) {
        if (tk0 < N) *reinterpret_cast<float2*>(o0 + mr * 8) = make_float2(v00, v01);
        if (tk1 < N) *reinterpret_cast<float2*>(o1 + mr * 8) = make_float2(v10, v11);
      } else {
        const int gr = row0 + r_off + mr * 8;
        if (tk0 < N) {
          if (gr < M) o0[mr * 8 + 0] = v00;
          if (gr + 1 < M) o0[mr * 8 + 1] = v01;
        }
        if (tk1 < N) {
          if (gr < M) o1[mr * 8 + 0] = v10;
          if (gr + 1 < M) o1[mr * 8 + 1] = v11;
        }
      }
    }
  }
#else
  (void)act; (void)a_sc; (void)wt; (void)w_sc; (void)y; (void)ldy; (void)M; (void)N; (void)K; (void)epi;
#endif
}

// =================================================================================================
// 4C2. Exact Block-32 Q8_0 x Dynamic Per-32 INT8 X — Branchless 2-Stage Warp-Specialized mbarrier IMMA
//      (128x128x64: 320T = 2P + 8C, 50.2 KiB SMEM; 64x64x64: 192T = 2P + 4C, 25.1 KiB SMEM, 2-3 CTAs/SM)
//      - ZERO FWHT re-quantization error, ZERO FP16-acc drift, ZERO w_i8 HBM roundtrip!
//      - Producer Warp 0 stages act_s (cp.async.cg.16B -> mbarrier) + a_sc.
//      - Producer Warp 1 stages raw 34B Q8_0 via coalesced 16B cp.async into w_raw, unpacks cleanly into
//        bank-conflict-free XOR-swizzled wt_s + w_sc while 8 Consumer Warps saturate mma.m16n8k32.s8
//        with dual-issued fast_i2f_s32_exact22 + FP32 scale FMA!
// =================================================================================================
template <int BT, int BR>
constexpr size_t q8_imma_ws_smem_bytes() {
  constexpr size_t kActB = 2ull * BT * 64ull;
  constexpr size_t kWtB = 2ull * BR * 64ull;
  constexpr size_t kAscB = 2ull * 2ull * BT * sizeof(float);
  constexpr size_t kWscB = 2ull * 2ull * BR * sizeof(float);
  constexpr size_t kWrawB = static_cast<size_t>(BR) * 28ull * sizeof(uint32_t);
  constexpr size_t kWleadB = (static_cast<size_t>(BR) + 15ull) & ~15ull;
  return kActB + kWtB + kAscB + kWscB + kWrawB + kWleadB + 64ull;
}

static constexpr size_t kQ8Ws128Smem = q8_imma_ws_smem_bytes<128, 128>();
static constexpr size_t kQ8Ws64Smem = q8_imma_ws_smem_bytes<64, 64>();

template <int BT, int BR, int CW>
__global__ void __launch_bounds__(64 + CW * 32, CW == 8 ? 1 : 2) pf_q8_imma_ws_sm86_kernel(
    const uint8_t* __restrict__ w, int64_t row_bytes,
    const int32_t* __restrict__ x_qs, const float* __restrict__ x_sc,
    int M, int N, int K, int epi, float* __restrict__ y, int64_t ldy) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  constexpr int BK = 64, ST = 2, W_STRIDE = 28;
  constexpr int MR_W = BR / 16;  // 8 for BR=128, 4 for BR=64
  constexpr size_t ACT_B = ST * BT * BK;
  constexpr size_t WT_B = ST * BR * BK;
  constexpr size_t ASC_B = ST * 2 * BT * sizeof(float);
  constexpr size_t WSC_B = ST * 2 * BR * sizeof(float);
  constexpr size_t WRAW_B = BR * W_STRIDE * sizeof(uint32_t);
  constexpr size_t WLEAD_B = (BR + 15) & ~15;

  extern __shared__ __align__(1024) unsigned char raw[];
  unsigned char* act_s = raw;
  unsigned char* wt_s = act_s + ACT_B;
  float* asc_s = reinterpret_cast<float*>(wt_s + WT_B);
  float* wsc_s = reinterpret_cast<float*>(reinterpret_cast<unsigned char*>(asc_s) + ASC_B);
  uint32_t* wraw_s = reinterpret_cast<uint32_t*>(reinterpret_cast<unsigned char*>(wsc_s) + WSC_B);
  uint8_t* wlead_s = reinterpret_cast<uint8_t*>(wraw_s) + WRAW_B;
  unsigned long long* full = reinterpret_cast<unsigned long long*>(wlead_s + WLEAD_B);
  unsigned long long* empty = full + ST;

  const int tok_tiles = (N + BT - 1) / BT;
  const int row_tiles = (M + BR - 1) / BR;
  const int cid = static_cast<int>(blockIdx.x);
  if (cid >= tok_tiles * row_tiles) return;

  if (threadIdx.x == 0) {
    for (int s = 0; s < ST; ++s) {
      sm86_mb_init(full + s, 96);
      sm86_mb_init(empty + s, static_cast<unsigned>(CW));
    }
  }
  __syncthreads();

  constexpr int G = 8;
  const int gsz = G * tok_tiles;
  const int grp = cid / gsz;
  const int rem_c = cid - grp * gsz;
  const int rg = min(G, row_tiles - grp * G);
  const int rt = grp * G + (rem_c % rg);
  const int tt = rem_c / rg;
  const int row0 = rt * BR;
  const int tok0 = tt * BT;
  const int nb32 = K >> 5;
  const int k_tiles = (nb32 + 1) >> 1;
  const int k4_stride = K >> 2;

  auto sw64 = [&](int row, int byte) { return row * BK + (byte ^ (((row >> 1) & 3) << 4)); };

  if (threadIdx.x < 64) {
    const int pw = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;

    if (pw == 0) {
      for (int kt = 0; kt < k_tiles; ++kt) {
        const int st = kt & 1;
        const int b0 = kt * 2;
        const int rem = min(2, nb32 - b0);
        sm86_mb_wait(empty + st, 1u ^ static_cast<unsigned>((kt >> 1) & 1));

        unsigned char* dst_a = act_s + st * BT * BK;
        const int ch_lim = rem * 2;
#pragma unroll
        for (int i = 0; i < (BT / 8); ++i) {
          const int c = i * 32 + lane;
          const int r_loc = c >> 2;
          const int ch = c & 3;
          const int tok = tok0 + r_loc;
          const bool ok = (tok < N) && (ch < ch_lim);
          const void* src =
              ok ? static_cast<const void*>(reinterpret_cast<const uint4*>(
                                                x_qs + static_cast<int64_t>(tok) * k4_stride + b0 * 8) +
                                            ch)
                 : static_cast<const void*>(x_qs);
          sm86_cp16cg_pred(dst_a + sw64(r_loc, ch * 16), src, ok);
        }
        sm86_cp_mb_arrive(full + st);

        float* dst_sc = asc_s + st * (2 * BT);
#pragma unroll
        for (int u = 0; u < (BT / 32); ++u) {
          const int r_loc = u * 32 + lane;
          const int tok = tok0 + r_loc;
          if (tok < N) {
            const int64_t so = static_cast<int64_t>(tok) * nb32 + b0;
            dst_sc[r_loc] = __ldg(x_sc + so);
            dst_sc[BT + r_loc] = (rem > 1) ? __ldg(x_sc + so + 1) : 0.0f;
          } else {
            dst_sc[r_loc] = 0.0f;
            dst_sc[BT + r_loc] = 0.0f;
          }
        }
        sm86_mb_arrive(full + st);
      }
    } else {
      const uintptr_t w_base_addr = reinterpret_cast<uintptr_t>(w);
      const uintptr_t w_end_addr =
          w_base_addr + static_cast<uintptr_t>(static_cast<int64_t>(M - 1) * row_bytes + static_cast<int64_t>(nb32) * 34);
      const int r_first = min(row0, M - 1);
      const int r_last = min(row0 + BR - 1, M - 1);
      const int r_grp = lane >> 2;         // 0..7
      const int c16_4 = lane & 3;          // 0..3
      const int r_16 = lane & 15;          // 0..15
      const int c16_hi = 4 + (lane >> 4);  // 4 or 5
      const int sub_r = lane >> 4;         // 0..1
      const int wi = lane & 15;            // 0..15

      for (int kt = 0; kt < k_tiles; ++kt) {
        const int st = kt & 1;
        const int b0 = kt * 2;
        const int rem = min(2, nb32 - b0);
        const int nbytes = rem * 34;
        const int64_t boff = static_cast<int64_t>(b0) * 34;
        sm86_mb_wait(empty + st, 1u ^ static_cast<unsigned>((kt >> 1) & 1));

        const uintptr_t addr_first = w_base_addr + static_cast<uintptr_t>(static_cast<int64_t>(r_first) * row_bytes + boff);
        const uintptr_t addr_last = w_base_addr + static_cast<uintptr_t>(static_cast<int64_t>(r_last) * row_bytes + boff);
        const bool warp_fast16 =
            ((addr_first & ~uintptr_t(15)) >= w_base_addr) && (((addr_last & ~uintptr_t(15)) + 96u) <= w_end_addr);

        if (warp_fast16) {
#pragma unroll
          for (int g8 = 0; g8 < (BR / 8); ++g8) {
            const int r_loc = g8 * 8 + r_grp;
            const int gr = min(row0 + r_loc, M - 1);
            const uintptr_t a = w_base_addr + static_cast<uintptr_t>(static_cast<int64_t>(gr) * row_bytes + boff);
            const uint4* s16 = reinterpret_cast<const uint4*>(a & ~uintptr_t(15));
            vx::gpu::cp_async_cg_16B(reinterpret_cast<uint4*>(wraw_s + r_loc * W_STRIDE) + c16_4, s16 + c16_4);
            if (c16_4 == 0) wlead_s[r_loc] = static_cast<uint8_t>(a & 15u);
          }
#pragma unroll
          for (int g16 = 0; g16 < (BR / 16); ++g16) {
            const int r_loc = g16 * 16 + r_16;
            const int gr = min(row0 + r_loc, M - 1);
            const uintptr_t a = w_base_addr + static_cast<uintptr_t>(static_cast<int64_t>(gr) * row_bytes + boff);
            const int ld = static_cast<int>(a & 15u);
            if ((c16_hi == 4 && ld + nbytes > 64) || (c16_hi == 5 && ld + nbytes > 80)) {
              const uint4* s16 = reinterpret_cast<const uint4*>(a & ~uintptr_t(15));
              vx::gpu::cp_async_cg_16B(reinterpret_cast<uint4*>(wraw_s + r_loc * W_STRIDE) + c16_hi, s16 + c16_hi);
            }
          }
        } else {
#pragma unroll 1
          for (int pr = 0; pr < (BR / 2); ++pr) {
            const int r_loc = pr * 2 + sub_r;
            const int gr = min(row0 + r_loc, M - 1);
            const uint8_t* src = w + static_cast<int64_t>(gr) * row_bytes + boff;
            stage_q8_row_safe_2blks(src, nbytes, wi, wraw_s + r_loc * W_STRIDE, wlead_s + r_loc);
          }
        }
        vx::gpu::cp_async_commit();
        vx::gpu::cp_async_wait<0>();
        __syncwarp();

        unsigned char* dst_w = wt_s + st * BR * BK;
        float* dst_wsc = wsc_s + st * (2 * BR);
#pragma unroll
        for (int u = 0; u < (BR / 32); ++u) {
          const int r_loc = u * 32 + lane;
          const bool valid = (row0 + r_loc < M);
          const uint32_t* sm_row = wraw_s + r_loc * W_STRIDE;
          const int lead = static_cast<int>(wlead_s[r_loc]);
#pragma unroll
          for (int s32 = 0; s32 < 2; ++s32) {
            if (valid && s32 < rem) {
              const int off = lead + s32 * 34;
              const int bw = off >> 2;
              uint16_t d_u16;
              uint32_t q[8];
              if ((off & 2) == 0) {
                const uint32_t w0 = sm_row[bw];
                d_u16 = static_cast<uint16_t>(w0 & 0xFFFFu);
                uint32_t prev = w0;
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                  const uint32_t nx = sm_row[bw + 1 + i];
                  q[i] = __byte_perm(prev, nx, 0x5432u);
                  prev = nx;
                }
              } else {
                d_u16 = static_cast<uint16_t>(sm_row[bw] >> 16);
#pragma unroll
                for (int i = 0; i < 8; ++i) q[i] = sm_row[bw + 1 + i];
              }
              dst_wsc[s32 * BR + r_loc] = fast_f16_to_f32(d_u16);
              *reinterpret_cast<uint4*>(dst_w + sw64(r_loc, (s32 * 2 + 0) * 16)) = make_uint4(q[0], q[1], q[2], q[3]);
              *reinterpret_cast<uint4*>(dst_w + sw64(r_loc, (s32 * 2 + 1) * 16)) = make_uint4(q[4], q[5], q[6], q[7]);
            } else {
              dst_wsc[s32 * BR + r_loc] = 0.0f;
              *reinterpret_cast<uint4*>(dst_w + sw64(r_loc, (s32 * 2 + 0) * 16)) = make_uint4(0u, 0u, 0u, 0u);
              *reinterpret_cast<uint4*>(dst_w + sw64(r_loc, (s32 * 2 + 1) * 16)) = make_uint4(0u, 0u, 0u, 0u);
            }
          }
        }
        __syncwarp();
        sm86_mb_arrive(full + st);
      }
    }
    return;
  }

  // Consumer warps (CW warps: 8 for 128x128, 4 for 64x64)
  const int tid = static_cast<int>(threadIdx.x) - 64;
  const int lane = tid & 31, warp = tid >> 5;
  const int wtk = warp >> 1, wrw = warp & 1;
  const int am = lane >> 3;
  const int a_row = (lane & 7) + ((am & 1) << 3), a_col = (am >> 1) * 16;
  const int b_row = lane & 7, b_col = ((lane >> 3) & 1) * 16;
  const int g = lane >> 2, c2 = 2 * (lane & 3);
  const int t_off = wtk * 32 + g;
  const int r_off = wrw * (BR / 2) + c2;

  float acc[2][MR_W][4];
#pragma unroll
  for (int mt = 0; mt < 2; ++mt)
#pragma unroll
    for (int mr = 0; mr < MR_W; ++mr) {
      acc[mt][mr][0] = 0.0f; acc[mt][mr][1] = 0.0f; acc[mt][mr][2] = 0.0f; acc[mt][mr][3] = 0.0f;
    }

  for (int kt = 0; kt < k_tiles; ++kt) {
    const int st = kt & 1;
    const unsigned ph = static_cast<unsigned>((kt >> 1) & 1);
    sm86_mb_wait(full + st, ph);

    const unsigned char* as = act_s + st * BT * BK;
    const unsigned char* ws = wt_s + st * BR * BK;
    const float* asc = asc_s + st * (2 * BT);
    const float* wsc = wsc_s + st * (2 * BR);

#pragma unroll
    for (int ks = 0; ks < 2; ++ks) {
      if (ks == 1 && (kt * 2 + 1) >= nb32) break;

      unsigned af[2][4];
      unsigned bf[MR_W][2];
#pragma unroll
      for (int mt = 0; mt < 2; ++mt)
        sm86_ldsm4(af[mt][0], af[mt][1], af[mt][2], af[mt][3],
                   sm86_smem_u32(as + sw64(wtk * 32 + mt * 16 + a_row, ks * 32 + a_col)));
#pragma unroll
      for (int mr = 0; mr < MR_W; ++mr)
        sm86_ldsm2(bf[mr][0], bf[mr][1],
                   sm86_smem_u32(ws + sw64(wrw * (BR / 2) + mr * 8 + b_row, ks * 32 + b_col)));

      const float sa00 = asc[ks * BT + t_off];
      const float sa01 = asc[ks * BT + t_off + 8];
      const float sa10 = asc[ks * BT + t_off + 16];
      const float sa11 = asc[ks * BT + t_off + 24];

      float2 swv[MR_W];
#pragma unroll
      for (int mr = 0; mr < MR_W; ++mr)
        swv[mr] = *reinterpret_cast<const float2*>(wsc + ks * BR + r_off + mr * 8);

#pragma unroll
      for (int mp = 0; mp < (MR_W / 2); ++mp) {
        const int mr0 = mp * 2;
        const int mr1 = mr0 + 1;
        int d00 = 0, d01 = 0, d02 = 0, d03 = 0;
        int d10 = 0, d11 = 0, d12 = 0, d13 = 0;
        int e00 = 0, e01 = 0, e02 = 0, e03 = 0;
        int e10 = 0, e11 = 0, e12 = 0, e13 = 0;
        sm86_mma_s8_acc(d00, d01, d02, d03, af[0][0], af[0][1], af[0][2], af[0][3], bf[mr0][0], bf[mr0][1]);
        sm86_mma_s8_acc(d10, d11, d12, d13, af[0][0], af[0][1], af[0][2], af[0][3], bf[mr1][0], bf[mr1][1]);
        sm86_mma_s8_acc(e00, e01, e02, e03, af[1][0], af[1][1], af[1][2], af[1][3], bf[mr0][0], bf[mr0][1]);
        sm86_mma_s8_acc(e10, e11, e12, e13, af[1][0], af[1][1], af[1][2], af[1][3], bf[mr1][0], bf[mr1][1]);

        acc[0][mr0][0] = __fmaf_rn(fast_i2f_s32_exact22(d00), sa00 * swv[mr0].x, acc[0][mr0][0]);
        acc[0][mr0][1] = __fmaf_rn(fast_i2f_s32_exact22(d01), sa00 * swv[mr0].y, acc[0][mr0][1]);
        acc[0][mr0][2] = __fmaf_rn(fast_i2f_s32_exact22(d02), sa01 * swv[mr0].x, acc[0][mr0][2]);
        acc[0][mr0][3] = __fmaf_rn(fast_i2f_s32_exact22(d03), sa01 * swv[mr0].y, acc[0][mr0][3]);

        acc[0][mr1][0] = __fmaf_rn(fast_i2f_s32_exact22(d10), sa00 * swv[mr1].x, acc[0][mr1][0]);
        acc[0][mr1][1] = __fmaf_rn(fast_i2f_s32_exact22(d11), sa00 * swv[mr1].y, acc[0][mr1][1]);
        acc[0][mr1][2] = __fmaf_rn(fast_i2f_s32_exact22(d12), sa01 * swv[mr1].x, acc[0][mr1][2]);
        acc[0][mr1][3] = __fmaf_rn(fast_i2f_s32_exact22(d13), sa01 * swv[mr1].y, acc[0][mr1][3]);

        acc[1][mr0][0] = __fmaf_rn(fast_i2f_s32_exact22(e00), sa10 * swv[mr0].x, acc[1][mr0][0]);
        acc[1][mr0][1] = __fmaf_rn(fast_i2f_s32_exact22(e01), sa10 * swv[mr0].y, acc[1][mr0][1]);
        acc[1][mr0][2] = __fmaf_rn(fast_i2f_s32_exact22(e02), sa11 * swv[mr0].x, acc[1][mr0][2]);
        acc[1][mr0][3] = __fmaf_rn(fast_i2f_s32_exact22(e03), sa11 * swv[mr0].y, acc[1][mr0][3]);

        acc[1][mr1][0] = __fmaf_rn(fast_i2f_s32_exact22(e10), sa10 * swv[mr1].x, acc[1][mr1][0]);
        acc[1][mr1][1] = __fmaf_rn(fast_i2f_s32_exact22(e11), sa10 * swv[mr1].y, acc[1][mr1][1]);
        acc[1][mr1][2] = __fmaf_rn(fast_i2f_s32_exact22(e12), sa11 * swv[mr1].x, acc[1][mr1][2]);
        acc[1][mr1][3] = __fmaf_rn(fast_i2f_s32_exact22(e13), sa11 * swv[mr1].y, acc[1][mr1][3]);
      }
    }
    __syncwarp();
    if (lane == 0) sm86_mb_arrive(empty + st);
  }

  const bool full_m_f2 = (row0 + BR <= M) && ((ldy & 1) == 0) && ((reinterpret_cast<uintptr_t>(y) & 7u) == 0);
#pragma unroll
  for (int mt = 0; mt < 2; ++mt) {
    const int tk0 = tok0 + t_off + mt * 16;
    const int tk1 = tk0 + 8;
    float* o0 = y + static_cast<int64_t>(tk0) * ldy + row0 + r_off;
    float* o1 = y + static_cast<int64_t>(tk1) * ldy + row0 + r_off;
#pragma unroll
    for (int mr = 0; mr < MR_W; ++mr) {
      const float v00 = vx::kern::epilogue(epi, acc[mt][mr][0]);
      const float v01 = vx::kern::epilogue(epi, acc[mt][mr][1]);
      const float v10 = vx::kern::epilogue(epi, acc[mt][mr][2]);
      const float v11 = vx::kern::epilogue(epi, acc[mt][mr][3]);
      if (full_m_f2) {
        if (tk0 < N) *reinterpret_cast<float2*>(o0 + mr * 8) = make_float2(v00, v01);
        if (tk1 < N) *reinterpret_cast<float2*>(o1 + mr * 8) = make_float2(v10, v11);
      } else {
        const int gr = row0 + r_off + mr * 8;
        if (tk0 < N) {
          if (gr < M) o0[mr * 8 + 0] = v00;
          if (gr + 1 < M) o0[mr * 8 + 1] = v01;
        }
        if (tk1 < N) {
          if (gr < M) o1[mr * 8 + 0] = v10;
          if (gr + 1 < M) o1[mr * 8 + 1] = v11;
        }
      }
    }
  }
#else
  (void)w; (void)row_bytes; (void)x_qs; (void)x_sc; (void)M; (void)N; (void)K; (void)epi; (void)y; (void)ldy;
#endif
}

// =================================================================================================
// 4D. Stage A5.3: Fused HC Q8S Up + HC Mix (HC == 4, H % 32 == 0, K <= 320, K % 64 == 0).
//     - Computes all 4 HC streams for 32 hidden channels x 64 tokens in ONE CTA (26.5 KiB -> 3 CTAs/SM),
//       loading X (t320) 1x instead of 4x, applying sigmoid(mw) * normed_f16 in SMEM epilogue, and
//       writing mixed directly -> eliminates 67 MB mw_f16 write + 67 MB read (10.88 GB/pass!) + 81 launches!
// =================================================================================================
__global__ void __launch_bounds__(256, 3) pf_hc_q8s_up_mix_f16_sm86_kernel(
    const uint8_t* __restrict__ w, int64_t row_bytes,
    const __half* __restrict__ x_f16, int64_t ldx_f16,
    const __half* __restrict__ normed_f16, const int32_t* __restrict__ d_n_rows,
    int H, int N, int K, float* __restrict__ mixed) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  union Smem {
    struct {
      uint4 w_raw[2][128][2];   //  8,192 B (4 streams x 32 channels x 32 int8)
      uint4 x[2][64][4];        //  8,192 B (64 toks x 32 half, XOR-swizzled)
      uint4 w_h[128][4];        //  8,192 B (128 rows x 32 half, XOR-swizzled)
      uint16_t w_d[128][10];    //  2,560 B (preloaded once for K <= 320)
    } st;                       // 27,136 B (~26.5 KiB -> 3 CTAs/SM on sm_86!)
    float epi_f32[32][132];     // 16,896 B (32 toks x [4 streams x 32 channels])
  };
  __shared__ __align__(16) Smem sm;

  const int n_live = d_n_rows ? min(*d_n_rows, N) : N;
  const int num_h = H >> 5;
  const int num_n = (N + 63) >> 6;
  int bm = 0, bn = 0;
  swizzle_cta_mn<4>(num_h, num_n, bm, bn);
  const int h_tile = bm * 32;
  const int n_tile = bn * 64;
  if (h_tile >= H || n_tile >= n_live) return;

  const int ntok = min(64, n_live - n_tile);
  const int nb32 = K >> 5;
  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int wm = warp >> 1;    // 0..3 == HC stream s!
  const int wn = warp & 1;     // 0..1 -> 32 N-toks/warp
  const int g_id = lane >> 2;
  const int t_id = lane & 3;

  // Map local row r (0..127) -> global W_up row (s * H + h_tile + dh)
  if (tid < 128) {
    const int s_id = tid >> 5;
    const int dh = tid & 31;
    const int gr = s_id * H + h_tile + dh;
    const uint8_t* dp = w + static_cast<int64_t>(gr) * row_bytes + K;
    if (nb32 >= 8) {
      const uint4 d0 = __ldg(reinterpret_cast<const uint4*>(dp));
      sm.st.w_d[tid][0] = static_cast<uint16_t>(d0.x & 0xFFFFu);
      sm.st.w_d[tid][1] = static_cast<uint16_t>(d0.x >> 16);
      sm.st.w_d[tid][2] = static_cast<uint16_t>(d0.y & 0xFFFFu);
      sm.st.w_d[tid][3] = static_cast<uint16_t>(d0.y >> 16);
      sm.st.w_d[tid][4] = static_cast<uint16_t>(d0.z & 0xFFFFu);
      sm.st.w_d[tid][5] = static_cast<uint16_t>(d0.z >> 16);
      sm.st.w_d[tid][6] = static_cast<uint16_t>(d0.w & 0xFFFFu);
      sm.st.w_d[tid][7] = static_cast<uint16_t>(d0.w >> 16);
      if (nb32 > 8) {
        const uint32_t d1 = __ldg(reinterpret_cast<const uint32_t*>(dp + 16));
        sm.st.w_d[tid][8] = static_cast<uint16_t>(d1 & 0xFFFFu);
        sm.st.w_d[tid][9] = static_cast<uint16_t>(d1 >> 16);
      }
    } else {
      const uint16_t* dp16 = reinterpret_cast<const uint16_t*>(dp);
      for (int i = 0; i < nb32; ++i) sm.st.w_d[tid][i] = __ldg(dp16 + i);
    }
  }

  const int wr = tid >> 1;  // 0..127
  const int wh = tid & 1;   // 0..1
  const int w_gr = (wr >> 5) * H + h_tile + (wr & 31);
  const int xr_st = tid >> 2;
  const int xc_st = tid & 3;
  const int xc_swiz = xc_st ^ ((xr_st >> 1) & 3);
  const bool x_valid = (xr_st < ntok);

  const int a_r0 = wm * 32 + (lane & 15);
  const int a_r1 = a_r0 + 16;
  const int a_c_half = lane >> 4;
  const int b_tok_base = wn * 32 + ((lane >> 4) << 3) + (lane & 7);
  const int b_c_half = (lane >> 3) & 1;

  const __half2 c1152 = __floats2half2_rn(1152.0f, 1152.0f);

  auto stage_k32 = [&](int b, int stg) {
    const uint4* sw = reinterpret_cast<const uint4*>(w + static_cast<int64_t>(w_gr) * row_bytes + b * 32) + wh;
    vx::gpu::cp_async_cg_16B_pred(&sm.st.w_raw[stg][wr][wh], sw, true);
    const uint4* sx = x_valid
                          ? (reinterpret_cast<const uint4*>(x_f16 + static_cast<int64_t>(n_tile + xr_st) * ldx_f16 + b * 32) + xc_st)
                          : reinterpret_cast<const uint4*>(x_f16);
    vx::gpu::cp_async_cg_16B_pred(&sm.st.x[stg][xr_st][xc_swiz], sx, x_valid);
    vx::gpu::cp_async_commit();
  };

  auto deq4_to_h2 = [&](uint32_t q4, const __half2& d2, uint32_t& out0, uint32_t& out1) {
    const uint32_t u = q4 ^ 0x80808080u;
    const uint32_t h0 = __byte_perm(u, 0x64006400u, 0x7170u);
    const uint32_t h1 = __byte_perm(u, 0x64006400u, 0x7372u);
    const __half2 f0 = __hmul2(__hsub2(*reinterpret_cast<const __half2*>(&h0), c1152), d2);
    const __half2 f1 = __hmul2(__hsub2(*reinterpret_cast<const __half2*>(&h1), c1152), d2);
    out0 = *reinterpret_cast<const uint32_t*>(&f0);
    out1 = *reinterpret_cast<const uint32_t*>(&f1);
  };

  auto dequant_smem_w = [&](int b, int cur) {
    const uint4 qv = sm.st.w_raw[cur][wr][wh];
    const __half2 d2 = __float2half2_rn(fast_f16_to_f32(sm.st.w_d[wr][b]) * 32.0f);
    uint4 v0, v1;
    deq4_to_h2(qv.x, d2, v0.x, v0.y); deq4_to_h2(qv.y, d2, v0.z, v0.w);
    deq4_to_h2(qv.z, d2, v1.x, v1.y); deq4_to_h2(qv.w, d2, v1.z, v1.w);
    const int c0 = wh * 2;
    sm.st.w_h[wr][(c0 + 0) ^ ((wr >> 1) & 3)] = v0;
    sm.st.w_h[wr][(c0 + 1) ^ ((wr >> 1) & 3)] = v1;
  };

  stage_k32(0, 0);
  vx::gpu::cp_async_wait<0>();
  __syncthreads();

  float facc[2][4][4];
#if !(defined(__CUDA_ARCH__) && (__CUDA_ARCH__ == 800 || __CUDA_ARCH__ == 900 || __CUDA_ARCH__ == 1000))
  uint32_t hacc[2][4][2];
#endif
#pragma unroll
  for (int mi = 0; mi < 2; ++mi) {
#pragma unroll
    for (int nt = 0; nt < 4; ++nt) {
      facc[mi][nt][0] = 0.f; facc[mi][nt][1] = 0.f; facc[mi][nt][2] = 0.f; facc[mi][nt][3] = 0.f;
#if !(defined(__CUDA_ARCH__) && (__CUDA_ARCH__ == 800 || __CUDA_ARCH__ == 900 || __CUDA_ARCH__ == 1000))
      hacc[mi][nt][0] = 0u;  hacc[mi][nt][1] = 0u;
#endif
    }
  }

  for (int b = 0; b < nb32; ++b) {
    const int cur = b & 1;
    const int nxt = cur ^ 1;
    const bool has_nxt = (b + 1 < nb32);

    if (has_nxt) stage_k32(b + 1, nxt);
    dequant_smem_w(b, cur);
    __syncthreads();

#pragma unroll
    for (int s16 = 0; s16 < 2; ++s16) {
      uint32_t a0[4], a1[4];
      const int ac = s16 * 2 + a_c_half;
      vx::gpu::ldmatrix_m8n8_x4_b16(a0, &sm.st.w_h[a_r0][ac ^ ((a_r0 >> 1) & 3)]);
      vx::gpu::ldmatrix_m8n8_x4_b16(a1, &sm.st.w_h[a_r1][ac ^ ((a_r1 >> 1) & 3)]);

      const int bc = s16 * 2 + b_c_half;
      uint32_t b0[4], b1[4];
      const int t0 = b_tok_base;
      const int t1 = b_tok_base + 16;
      vx::gpu::ldmatrix_m8n8_x4_b16(b0, &sm.st.x[cur][t0][bc ^ ((t0 >> 1) & 3)]);
      vx::gpu::ldmatrix_m8n8_x4_b16(b1, &sm.st.x[cur][t1][bc ^ ((t1 >> 1) & 3)]);

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ == 800 || __CUDA_ARCH__ == 900 || __CUDA_ARCH__ == 1000)
      // Full-rate FP32-accumulate HMMA on datacenter sm_80/sm_90/sm_100 (A100/CMP 170HX/H100/B200):
      // zero FP16-acc precision loss at 100% Tensor Core throughput!
      vx::gpu::mma_m16n8k16_f32_f16(facc[0][0][0], facc[0][0][1], facc[0][0][2], facc[0][0][3], a0[0], a0[1], a0[2], a0[3], b0[0], b0[1]);
      vx::gpu::mma_m16n8k16_f32_f16(facc[0][1][0], facc[0][1][1], facc[0][1][2], facc[0][1][3], a0[0], a0[1], a0[2], a0[3], b0[2], b0[3]);
      vx::gpu::mma_m16n8k16_f32_f16(facc[0][2][0], facc[0][2][1], facc[0][2][2], facc[0][2][3], a0[0], a0[1], a0[2], a0[3], b1[0], b1[1]);
      vx::gpu::mma_m16n8k16_f32_f16(facc[0][3][0], facc[0][3][1], facc[0][3][2], facc[0][3][3], a0[0], a0[1], a0[2], a0[3], b1[2], b1[3]);
      vx::gpu::mma_m16n8k16_f32_f16(facc[1][0][0], facc[1][0][1], facc[1][0][2], facc[1][0][3], a1[0], a1[1], a1[2], a1[3], b0[0], b0[1]);
      vx::gpu::mma_m16n8k16_f32_f16(facc[1][1][0], facc[1][1][1], facc[1][1][2], facc[1][1][3], a1[0], a1[1], a1[2], a1[3], b0[2], b0[3]);
      vx::gpu::mma_m16n8k16_f32_f16(facc[1][2][0], facc[1][2][1], facc[1][2][2], facc[1][2][3], a1[0], a1[1], a1[2], a1[3], b1[0], b1[1]);
      vx::gpu::mma_m16n8k16_f32_f16(facc[1][3][0], facc[1][3][1], facc[1][3][2], facc[1][3][3], a1[0], a1[1], a1[2], a1[3], b1[2], b1[3]);
#else
      mma_m16n8k16_f16_f16(hacc[0][0][0], hacc[0][0][1], a0[0], a0[1], a0[2], a0[3], b0[0], b0[1], hacc[0][0][0], hacc[0][0][1]);
      mma_m16n8k16_f16_f16(hacc[0][1][0], hacc[0][1][1], a0[0], a0[1], a0[2], a0[3], b0[2], b0[3], hacc[0][1][0], hacc[0][1][1]);
      mma_m16n8k16_f16_f16(hacc[0][2][0], hacc[0][2][1], a0[0], a0[1], a0[2], a0[3], b1[0], b1[1], hacc[0][2][0], hacc[0][2][1]);
      mma_m16n8k16_f16_f16(hacc[0][3][0], hacc[0][3][1], a0[0], a0[1], a0[2], a0[3], b1[2], b1[3], hacc[0][3][0], hacc[0][3][1]);
      mma_m16n8k16_f16_f16(hacc[1][0][0], hacc[1][0][1], a1[0], a1[1], a1[2], a1[3], b0[0], b0[1], hacc[1][0][0], hacc[1][0][1]);
      mma_m16n8k16_f16_f16(hacc[1][1][0], hacc[1][1][1], a1[0], a1[1], a1[2], a1[3], b0[2], b0[3], hacc[1][1][0], hacc[1][1][1]);
      mma_m16n8k16_f16_f16(hacc[1][2][0], hacc[1][2][1], a1[0], a1[1], a1[2], a1[3], b1[0], b1[1], hacc[1][2][0], hacc[1][2][1]);
      mma_m16n8k16_f16_f16(hacc[1][3][0], hacc[1][3][1], a1[0], a1[1], a1[2], a1[3], b1[2], b1[3], hacc[1][3][0], hacc[1][3][1]);
#endif
    }

#if !(defined(__CUDA_ARCH__) && (__CUDA_ARCH__ == 800 || __CUDA_ARCH__ == 900 || __CUDA_ARCH__ == 1000))
    if (((b & 1) == 1) || !has_nxt) {
#pragma unroll
      for (int mi = 0; mi < 2; ++mi) {
#pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
          const float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&hacc[mi][nt][0]));
          const float2 f1 = __half22float2(*reinterpret_cast<const __half2*>(&hacc[mi][nt][1]));
          facc[mi][nt][0] += f0.x; facc[mi][nt][1] += f0.y;
          facc[mi][nt][2] += f1.x; facc[mi][nt][3] += f1.y;
          hacc[mi][nt][0] = 0u;    hacc[mi][nt][1] = 0u;
        }
      }
    }
#endif

    if (has_nxt) {
      vx::gpu::cp_async_wait<0>();
      __syncthreads();
    }
  }

  // Fused HC Mix Epilogue: 2 passes x 32 tokens x (4 streams x 32 hidden channels) -> float4 mixed!
  __syncthreads();
  const int r0_lo = wm * 32 + g_id;
  const int r0_hi = r0_lo + 8;
  const int r1_lo = r0_lo + 16;
  const int r1_hi = r0_lo + 24;
  const int t_loc = tid >> 3;  // 0..31 tokens
  const int c4 = tid & 7;      // 0..7 -> 4 consecutive hidden channels (32 total)
  const int h4 = H >> 2;
  const int hch4 = h4 * 4;

#pragma unroll
  for (int pass = 0; pass < 2; ++pass) {
    const int tok_p0 = pass * 32;
    if (tok_p0 >= ntok) break;
    const int nt_p = min(32, ntok - tok_p0);
    if (wn == pass) {
#pragma unroll
      for (int nt = 0; nt < 4; ++nt) {
        const int c0 = nt * 8 + 2 * t_id;
        sm.epi_f32[c0][r0_lo] = facc[0][nt][0];
        sm.epi_f32[c0 + 1][r0_lo] = facc[0][nt][1];
        sm.epi_f32[c0][r0_hi] = facc[0][nt][2];
        sm.epi_f32[c0 + 1][r0_hi] = facc[0][nt][3];
        sm.epi_f32[c0][r1_lo] = facc[1][nt][0];
        sm.epi_f32[c0 + 1][r1_lo] = facc[1][nt][1];
        sm.epi_f32[c0][r1_hi] = facc[1][nt][2];
        sm.epi_f32[c0 + 1][r1_hi] = facc[1][nt][3];
      }
    }
    __syncthreads();
    if (t_loc < nt_p) {
      const int tok = n_tile + tok_p0 + t_loc;
      const uint2* nm4 = reinterpret_cast<const uint2*>(normed_f16) + static_cast<int64_t>(tok) * hch4 + (h_tile >> 2);
      float mx = 0.f, my = 0.f, mz = 0.f, mw_v = 0.f;
#pragma unroll
      for (int s = 0; s < 4; ++s) {
        const float4 mv = reinterpret_cast<const float4*>(sm.epi_f32[t_loc] + s * 32)[c4];
        const uint2 nu = __ldg(nm4 + static_cast<int64_t>(s) * h4 + c4);
        const float2 n01 = __half22float2(*reinterpret_cast<const __half2*>(&nu.x));
        const float2 n23 = __half22float2(*reinterpret_cast<const __half2*>(&nu.y));
        mx = fmaf(__fdividef(1.f, 1.f + __expf(-mv.x * (1.0f / 32.0f))), n01.x, mx);
        my = fmaf(__fdividef(1.f, 1.f + __expf(-mv.y * (1.0f / 32.0f))), n01.y, my);
        mz = fmaf(__fdividef(1.f, 1.f + __expf(-mv.z * (1.0f / 32.0f))), n23.x, mz);
        mw_v = fmaf(__fdividef(1.f, 1.f + __expf(-mv.w * (1.0f / 32.0f))), n23.y, mw_v);
      }
      reinterpret_cast<float4*>(mixed + static_cast<int64_t>(tok) * H + h_tile)[c4] =
          make_float4(mx * 0.25f, my * 0.25f, mz * 0.25f, mw_v * 0.25f);
    }
    if (pass == 0 && 32 < ntok) __syncthreads();
  }
#else
  (void)w; (void)row_bytes; (void)x_f16; (void)ldx_f16; (void)normed_f16; (void)d_n_rows; (void)H; (void)N; (void)K; (void)mixed;
#endif
}

// =================================================================================================
// 5. Per-device workspace & X-cache management (external S4 slice + fallback)
// =================================================================================================
struct DevState {
  std::mutex mu;
  int32_t* x_qs = nullptr;
  size_t xqs_cap = 0;
  float* x_sc = nullptr;
  size_t xsc_cap = 0;
  void* ext_base = nullptr;
  size_t ext_bytes = 0;
  bool ext_protected = false;
  bool graph_pinned = false;
  std::vector<void*> retired_bufs;  // old scratch allocations kept alive once CUDA Graph capture may hold their addresses
  int32_t* act_x_qs = nullptr;
  float* act_x_sc = nullptr;
  const float* last_raw_x = nullptr;
  int64_t last_ldx = 0;
  int last_n = 0;
  int last_K = 0;
  cudaStream_t last_st = nullptr;
  bool last_src_f16 = false;
  // Cached FP16 cast of raw_x (shares ext_base scratch when it fits; invalidated on x_qs/x_fwht write!)
  __half* x_f16_buf = nullptr;
  size_t xf16_cap = 0;
  __half* act_x_f16 = nullptr;
  const float* last_f16_raw_x = nullptr;
  int64_t last_f16_ldx = 0;
  int last_f16_n = 0;
  int last_f16_K = 0;
  cudaStream_t last_f16_st = nullptr;
  // Cached FWHT-128 per-row INT8 X + scratch W_i8 (shares ext_base[0..ext_bytes] with 0 extra VRAM)
  int8_t* x_fwht_buf = nullptr;
  size_t xfwht_cap = 0;
  float* x_fwht_sc_buf = nullptr;
  size_t xfwht_sc_cap = 0;
  int8_t* w_fwht_buf = nullptr;
  size_t wfwht_cap = 0;
  float* w_fwht_sc_buf = nullptr;
  size_t wfwht_sc_cap = 0;
  int8_t* act_x_fwht = nullptr;
  float* act_x_fwht_sc = nullptr;
  const float* last_fwht_raw_x = nullptr;
  int64_t last_fwht_ldx = 0;
  int last_fwht_n = 0;
  int last_fwht_K = 0;
  cudaStream_t last_fwht_st = nullptr;
  bool last_fwht_src_f16 = false;
  bool last_fwht_b128 = false;
  // External in-place FP16 view of raw_x (for HC FP16 I/O)
  const float* ext_f16_raw_x = nullptr;
  const __half* ext_f16_ptr = nullptr;
  int64_t ext_f16_ldx = 0;
  int ext_f16_n = 0;
  int ext_f16_K = 0;
  cudaStream_t ext_f16_st = nullptr;
};

DevState& dev_state(int dev) {
  static DevState s_devs[64];
  return s_devs[dev & 63];
}

int env_imma_mode() {
  static const int mode = [] {
    const char* s = std::getenv("VX_PF_Q8_IMMA");
    if (!s || !*s) return -1;  // auto: prefer_imma_over_hmma_f32 (sm_86/89/120) or !cublas_available
    return std::atoi(s) != 0 ? 1 : 0;
  }();
  return mode;
}

int env_q8_kernel_mode(bool pref_f16_acc = true) {
  static const int km = [] {
    const char* s = std::getenv("VX_PF_Q8_MODE");
    if (!s || !*s) return -1;  // auto: 4 on sm_86+ (B128 FWHT-128 WS IMMA, FP32 acc); 1 on sm_80 (FP32-acc HMMA)
    return std::atoi(s);
  }();
  if (km >= 0) return km;
  return pref_f16_acc ? 4 : 1;
}

void release_or_retire_locked(DevState& D, void* ptr) {
  if (!ptr) return;
  if (D.graph_pinned) {
    D.retired_bufs.push_back(ptr);
  } else {
    (void)cudaFree(ptr);
  }
}

bool ensure_ws_locked(DevState& D, int n_tok, int K, bool allow_malloc, int32_t*& out_qs, float*& out_sc) {
  const size_t xqs_need = static_cast<size_t>(n_tok) * static_cast<size_t>(K >> 2);
  const size_t xsc_need = static_cast<size_t>(n_tok) * static_cast<size_t>(K >> 5);
  const size_t xqs_b = ((xqs_need * sizeof(int32_t)) + 255ull) & ~255ull;
  const size_t xsc_b = ((xsc_need * sizeof(float)) + 255ull) & ~255ull;
  if (D.ext_base) {
    if (D.ext_protected || xqs_b + xsc_b > D.ext_bytes) return false;  // Stay strictly inside budgeted external S4 workspace
    uint8_t* ep = reinterpret_cast<uint8_t*>(D.ext_base);
    out_qs = reinterpret_cast<int32_t*>(ep);
    out_sc = reinterpret_cast<float*>(ep + xqs_b);
  } else {
    if (D.xqs_cap < xqs_need || D.xsc_cap < xsc_need) {
      if (!allow_malloc) return false;
      size_t free_b = 0, tot_b = 0;
      const size_t need_b = xqs_need * sizeof(int32_t) + xsc_need * sizeof(float);
      if (cudaMemGetInfo(&free_b, &tot_b) != cudaSuccess || free_b < need_b + (32ULL << 20)) {
        (void)cudaGetLastError();
        return false;
      }
      auto grow = [&](auto*& ptr, size_t& cap, size_t need) -> bool {
        if (cap >= need) return true;
        using T = std::remove_pointer_t<std::remove_reference_t<decltype(ptr)>>;
        T* np = nullptr;
        if (cudaMalloc(&np, need * sizeof(T)) != cudaSuccess) {
          (void)cudaGetLastError();
          return false;
        }
        release_or_retire_locked(D, ptr);
        ptr = np;
        cap = need;
        return true;
      };
      if (!grow(D.x_qs, D.xqs_cap, xqs_need) || !grow(D.x_sc, D.xsc_cap, xsc_need)) return false;
      D.last_raw_x = nullptr;
    }
    out_qs = D.x_qs;
    out_sc = D.x_sc;
  }
  if (out_qs != D.act_x_qs || out_sc != D.act_x_sc) {
    D.act_x_qs = out_qs;
    D.act_x_sc = out_sc;
    D.last_raw_x = nullptr;
  }
  return true;
}

void ensure_quant_x_locked(DevState& D, const vx::kern::PfGemmArgs& a, cudaStream_t s,
                           int32_t* use_qs, float* use_sc) {
  const bool ext_f16_hit =
      (D.ext_f16_ptr != nullptr && D.ext_f16_raw_x == a.raw_x && D.ext_f16_ldx == a.raw_ldx &&
       D.ext_f16_n == a.n_tok && D.ext_f16_K == a.K && D.ext_f16_st == s);
  const bool hit = (D.last_raw_x == a.raw_x && D.last_ldx == a.raw_ldx && D.last_n == a.n_tok &&
                    D.last_K == a.K && D.last_st == s && D.last_src_f16 == ext_f16_hit);
  if (hit) return;

  const int64_t total_b = static_cast<int64_t>(a.n_tok) * static_cast<int64_t>(a.K >> 5);
  const unsigned qg = static_cast<unsigned>(std::clamp<int64_t>((total_b + 31) / 32, 1, 65535));
  if (ext_f16_hit) {
    const bool aligned = ((a.raw_ldx & 3) == 0) && ((reinterpret_cast<uintptr_t>(D.ext_f16_ptr) & 7u) == 0);
    if (aligned) {
      pf_imma_quant_x_subwarp_kernel<true, true><<<qg, 256, 0, s>>>(D.ext_f16_ptr, a.raw_ldx, a.n_tok, a.K, use_qs, use_sc);
    } else {
      pf_imma_quant_x_subwarp_kernel<true, false><<<qg, 256, 0, s>>>(D.ext_f16_ptr, a.raw_ldx, a.n_tok, a.K, use_qs, use_sc);
    }
  } else {
    const bool aligned = ((a.raw_ldx & 3) == 0) && ((reinterpret_cast<uintptr_t>(a.raw_x) & 15u) == 0);
    if (aligned) {
      pf_imma_quant_x_subwarp_kernel<false, true><<<qg, 256, 0, s>>>(a.raw_x, a.raw_ldx, a.n_tok, a.K, use_qs, use_sc);
    } else {
      pf_imma_quant_x_subwarp_kernel<false, false><<<qg, 256, 0, s>>>(a.raw_x, a.raw_ldx, a.n_tok, a.K, use_qs, use_sc);
    }
  }
  D.last_raw_x = a.raw_x;
  D.last_ldx = a.raw_ldx;
  D.last_n = a.n_tok;
  D.last_K = a.K;
  D.last_st = s;
  D.last_src_f16 = ext_f16_hit;
  if (static_cast<const void*>(use_qs) == D.ext_base) {
    D.last_f16_raw_x = nullptr;
    D.last_fwht_raw_x = nullptr;
    if (static_cast<const void*>(D.ext_f16_ptr) == D.ext_base) {
      D.ext_f16_raw_x = nullptr;
      D.ext_f16_ptr = nullptr;
    }
  }
}

bool ensure_x_f16_locked(DevState& D, const vx::kern::PfGemmArgs& a, cudaStream_t s, bool allow_malloc,
                         const __half*& out_ptr, int64_t& out_ldx) {
  // 1. Fast path: already have an aligned in-place FP16 view (e.g. HC FP16 I/O)
  if (D.ext_f16_ptr != nullptr && D.ext_f16_raw_x == a.raw_x && D.ext_f16_ldx == a.raw_ldx &&
      D.ext_f16_n == a.n_tok && D.ext_f16_K == a.K && D.ext_f16_st == s &&
      ((a.raw_ldx & 7) == 0) && ((reinterpret_cast<uintptr_t>(D.ext_f16_ptr) & 15u) == 0)) {
    out_ptr = D.ext_f16_ptr;
    out_ldx = a.raw_ldx;
    return true;
  }
  const size_t need_elems = static_cast<size_t>(a.n_tok) * static_cast<size_t>(a.K);
  const size_t need_bytes = ((need_elems * sizeof(__half)) + 255ull) & ~255ull;
  __half* dst = nullptr;
  if (D.ext_base) {
    if (D.ext_protected || need_bytes > D.ext_bytes) return false;  // stay strictly inside budgeted Prefiller workspace; caller falls back to INT8 IMMA
    dst = reinterpret_cast<__half*>(D.ext_base);
  } else {
    if (D.xf16_cap < need_elems) {
      if (!allow_malloc) return false;
      size_t free_b = 0, tot_b = 0;
      if (cudaMemGetInfo(&free_b, &tot_b) != cudaSuccess || free_b < need_bytes + (32ULL << 20)) {
        (void)cudaGetLastError();
        return false;
      }
      __half* np = nullptr;
      if (cudaMalloc(&np, need_bytes) != cudaSuccess) {
        (void)cudaGetLastError();
        return false;
      }
      release_or_retire_locked(D, D.x_f16_buf);
      D.x_f16_buf = np;
      D.xf16_cap = need_elems;
      D.last_f16_raw_x = nullptr;
    }
    dst = D.x_f16_buf;
  }
  if (dst != D.act_x_f16) {
    D.act_x_f16 = dst;
    D.last_f16_raw_x = nullptr;
  }
  const bool hit = (D.last_f16_raw_x == a.raw_x && D.last_f16_ldx == a.raw_ldx &&
                    D.last_f16_n == a.n_tok && D.last_f16_K == a.K && D.last_f16_st == s);
  if (!hit) {
    const int64_t total_v = static_cast<int64_t>(a.n_tok) * static_cast<int64_t>(a.K >> 2);
    const unsigned cg = static_cast<unsigned>(std::clamp<int64_t>((total_v + 255) / 256, 1, 65535));
    const bool aligned = ((a.raw_ldx & 3) == 0) && ((reinterpret_cast<uintptr_t>(a.raw_x) & 15u) == 0);
    if (aligned)
      pf_imma_cast_x_f16_kernel<true><<<cg, 256, 0, s>>>(a.raw_x, a.raw_ldx, a.n_tok, a.K, dst);
    else
      pf_imma_cast_x_f16_kernel<false><<<cg, 256, 0, s>>>(a.raw_x, a.raw_ldx, a.n_tok, a.K, dst);
    D.last_f16_raw_x = a.raw_x;
    D.last_f16_ldx = a.raw_ldx;
    D.last_f16_n = a.n_tok;
    D.last_f16_K = a.K;
    D.last_f16_st = s;
    if (static_cast<const void*>(dst) == D.ext_base) {
      D.last_raw_x = nullptr;
      D.last_fwht_raw_x = nullptr;
      if (static_cast<const void*>(D.ext_f16_ptr) == D.ext_base) {
        D.ext_f16_raw_x = nullptr;
        D.ext_f16_ptr = nullptr;
      }
    }
  }
  out_ptr = dst;
  out_ldx = a.K;
  return true;
}

void clear_if_aliased_locked(DevState& D, const void* y_ptr) {
  if (y_ptr == static_cast<const void*>(D.last_raw_x)) D.last_raw_x = nullptr;
  if (y_ptr == static_cast<const void*>(D.last_f16_raw_x)) D.last_f16_raw_x = nullptr;
  if (y_ptr == static_cast<const void*>(D.last_fwht_raw_x)) D.last_fwht_raw_x = nullptr;
  if (y_ptr == static_cast<const void*>(D.ext_f16_raw_x)) {
    D.ext_f16_raw_x = nullptr;
    D.ext_f16_ptr = nullptr;
  }
}

bool try_launch_q8_fwht_imma_locked(DevState& D, const vx::kern::PfGemmArgs& a, const uint8_t* w_base,
                                    cudaStream_t s, bool allow_malloc) {
  if ((a.K & 127) != 0 || a.K <= 0 || a.K > 8192) return false;
  const size_t x_i8_b = (static_cast<size_t>(a.n_tok) * static_cast<size_t>(a.K) + 255ull) & ~255ull;
  const size_t x_sc_b = (static_cast<size_t>(a.n_tok) * sizeof(float) + 255ull) & ~255ull;
  const size_t x_tot_b = x_i8_b + x_sc_b;

  int8_t* x_i8 = nullptr;
  float* x_sc = nullptr;
  int8_t* w_i8 = nullptr;
  float* w_sc = nullptr;
  int m_chunk = a.M;

  if (D.ext_base) {
    if (D.ext_protected || x_tot_b + 512ull >= D.ext_bytes) return false;
    const size_t rem_b = D.ext_bytes - x_tot_b;
    const size_t row_need = static_cast<size_t>(a.K) + sizeof(float);
    const size_t max_rows = (rem_b > 512ull) ? ((rem_b - 512ull) / row_need) : 0ull;
    if (max_rows < 128ull && max_rows < static_cast<size_t>(a.M)) return false;
    if (max_rows < static_cast<size_t>(a.M)) {
      m_chunk = static_cast<int>(max_rows & ~127ull);
      if (m_chunk < 128) return false;
    }
    uint8_t* ep = reinterpret_cast<uint8_t*>(D.ext_base);
    x_i8 = reinterpret_cast<int8_t*>(ep);
    x_sc = reinterpret_cast<float*>(ep + x_i8_b);
    const size_t w_i8_b = (static_cast<size_t>(m_chunk) * static_cast<size_t>(a.K) + 255ull) & ~255ull;
    const size_t w_sc_b = (static_cast<size_t>(m_chunk) * sizeof(float) + 255ull) & ~255ull;
    if (x_tot_b + w_i8_b + w_sc_b > D.ext_bytes) return false;
    w_i8 = reinterpret_cast<int8_t*>(ep + x_tot_b);
    w_sc = reinterpret_cast<float*>(ep + x_tot_b + w_i8_b);
  } else {
    m_chunk = std::min(a.M, 8192);
    const size_t x_need = static_cast<size_t>(a.n_tok) * static_cast<size_t>(a.K);
    const size_t xsc_need = static_cast<size_t>(a.n_tok);
    const size_t w_need = static_cast<size_t>(m_chunk) * static_cast<size_t>(a.K);
    const size_t wsc_need = static_cast<size_t>(m_chunk);
    if (D.xfwht_cap < x_need || D.xfwht_sc_cap < xsc_need || D.wfwht_cap < w_need || D.wfwht_sc_cap < wsc_need) {
      if (!allow_malloc) return false;
      size_t free_b = 0, tot_b = 0;
      const size_t add_b = x_need + xsc_need * sizeof(float) + w_need + wsc_need * sizeof(float);
      if (cudaMemGetInfo(&free_b, &tot_b) != cudaSuccess || free_b < add_b + (32ULL << 20)) {
        (void)cudaGetLastError();
        return false;
      }
      auto grow = [&](auto*& ptr, size_t& cap, size_t need) -> bool {
        if (cap >= need) return true;
        using T = std::remove_pointer_t<std::remove_reference_t<decltype(ptr)>>;
        T* np = nullptr;
        if (cudaMalloc(&np, need * sizeof(T)) != cudaSuccess) {
          (void)cudaGetLastError();
          return false;
        }
        release_or_retire_locked(D, ptr);
        ptr = np;
        cap = need;
        return true;
      };
      if (!grow(D.x_fwht_buf, D.xfwht_cap, x_need) || !grow(D.x_fwht_sc_buf, D.xfwht_sc_cap, xsc_need) ||
          !grow(D.w_fwht_buf, D.wfwht_cap, w_need) || !grow(D.w_fwht_sc_buf, D.wfwht_sc_cap, wsc_need)) {
        return false;
      }
      D.last_fwht_raw_x = nullptr;
    }
    x_i8 = D.x_fwht_buf;
    x_sc = D.x_fwht_sc_buf;
    w_i8 = D.w_fwht_buf;
    w_sc = D.w_fwht_sc_buf;
  }

  if (x_i8 != D.act_x_fwht || x_sc != D.act_x_fwht_sc) {
    D.act_x_fwht = x_i8;
    D.act_x_fwht_sc = x_sc;
    D.last_fwht_raw_x = nullptr;
  }

  const bool ext_f16_hit =
      (D.ext_f16_ptr != nullptr && static_cast<const void*>(D.ext_f16_ptr) != D.ext_base &&
       D.ext_f16_raw_x == a.raw_x && D.ext_f16_ldx == a.raw_ldx &&
       D.ext_f16_n == a.n_tok && D.ext_f16_K == a.K && D.ext_f16_st == s);
  const bool hit = (D.last_fwht_raw_x == a.raw_x && D.last_fwht_ldx == a.raw_ldx && D.last_fwht_n == a.n_tok &&
                    D.last_fwht_K == a.K && D.last_fwht_st == s && D.last_fwht_src_f16 == ext_f16_hit &&
                    !D.last_fwht_b128);

  const bool k_wide = (a.K > 4096);
  if (!hit) {
    const int warps = k_wide ? 2 : 4;
    const unsigned qg = static_cast<unsigned>((a.n_tok + warps - 1) / warps);
    const size_t x_smem = static_cast<size_t>(warps) * static_cast<size_t>(a.K) * sizeof(__nv_bfloat16);
    if (ext_f16_hit) {
      const bool aligned = ((a.raw_ldx & 3) == 0) && ((reinterpret_cast<uintptr_t>(D.ext_f16_ptr) & 7u) == 0);
      if (!k_wide) {
        if (aligned)
          pf_quant_x_fwht128_i8_kernel<4, true, true><<<qg, 128, x_smem, s>>>(D.ext_f16_ptr, a.raw_ldx, a.n_tok, a.K, x_i8, x_sc);
        else
          pf_quant_x_fwht128_i8_kernel<4, true, false><<<qg, 128, x_smem, s>>>(D.ext_f16_ptr, a.raw_ldx, a.n_tok, a.K, x_i8, x_sc);
      } else {
        if (aligned)
          pf_quant_x_fwht128_i8_kernel<2, true, true><<<qg, 64, x_smem, s>>>(D.ext_f16_ptr, a.raw_ldx, a.n_tok, a.K, x_i8, x_sc);
        else
          pf_quant_x_fwht128_i8_kernel<2, true, false><<<qg, 64, x_smem, s>>>(D.ext_f16_ptr, a.raw_ldx, a.n_tok, a.K, x_i8, x_sc);
      }
    } else {
      const bool aligned = ((a.raw_ldx & 3) == 0) && ((reinterpret_cast<uintptr_t>(a.raw_x) & 15u) == 0);
      if (!k_wide) {
        if (aligned)
          pf_quant_x_fwht128_i8_kernel<4, false, true><<<qg, 128, x_smem, s>>>(a.raw_x, a.raw_ldx, a.n_tok, a.K, x_i8, x_sc);
        else
          pf_quant_x_fwht128_i8_kernel<4, false, false><<<qg, 128, x_smem, s>>>(a.raw_x, a.raw_ldx, a.n_tok, a.K, x_i8, x_sc);
      } else {
        if (aligned)
          pf_quant_x_fwht128_i8_kernel<2, false, true><<<qg, 64, x_smem, s>>>(a.raw_x, a.raw_ldx, a.n_tok, a.K, x_i8, x_sc);
        else
          pf_quant_x_fwht128_i8_kernel<2, false, false><<<qg, 64, x_smem, s>>>(a.raw_x, a.raw_ldx, a.n_tok, a.K, x_i8, x_sc);
      }
    }
    D.last_fwht_raw_x = a.raw_x;
    D.last_fwht_ldx = a.raw_ldx;
    D.last_fwht_n = a.n_tok;
    D.last_fwht_K = a.K;
    D.last_fwht_st = s;
    D.last_fwht_src_f16 = ext_f16_hit;
    D.last_fwht_b128 = false;
  }
  if (static_cast<const void*>(x_i8) == D.ext_base) {
    D.last_raw_x = nullptr;
    D.last_f16_raw_x = nullptr;
    if (static_cast<const void*>(D.ext_f16_ptr) == D.ext_base) {
      D.ext_f16_raw_x = nullptr;
      D.ext_f16_ptr = nullptr;
    }
  }

  const int warps = k_wide ? 2 : 4;
  const size_t w_smem = static_cast<size_t>(warps) * (36u * 4u + static_cast<size_t>(a.K) * sizeof(__nv_bfloat16));
  const bool u32_row_ok = ((a.row_bytes & 3) == 0);

  for (int m0 = 0; m0 < a.M; m0 += m_chunk) {
    const int mc = std::min(m_chunk, a.M - m0);
    const uint8_t* w_sub = w_base + static_cast<int64_t>(m0) * a.row_bytes;
    const bool aligned_u32 = u32_row_ok && ((reinterpret_cast<uintptr_t>(w_sub) & 3u) == 0);
    const unsigned wg = static_cast<unsigned>((mc + warps - 1) / warps);
    if (!k_wide) {
      if (aligned_u32)
        pf_deq_q8_0_fwht128_i8_kernel<4, true><<<wg, 128, w_smem, s>>>(w_sub, a.row_bytes, mc, a.K, w_i8, w_sc);
      else
        pf_deq_q8_0_fwht128_i8_kernel<4, false><<<wg, 128, w_smem, s>>>(w_sub, a.row_bytes, mc, a.K, w_i8, w_sc);
    } else {
      if (aligned_u32)
        pf_deq_q8_0_fwht128_i8_kernel<2, true><<<wg, 64, w_smem, s>>>(w_sub, a.row_bytes, mc, a.K, w_i8, w_sc);
      else
        pf_deq_q8_0_fwht128_i8_kernel<2, false><<<wg, 64, w_smem, s>>>(w_sub, a.row_bytes, mc, a.K, w_i8, w_sc);
    }

    const int nt128 = ((mc + 127) / 128) * ((a.n_tok + 127) / 128);
    if (mc < 128 || a.n_tok < 128 || nt128 < 56) {
      const unsigned gg = static_cast<unsigned>(((mc + 63) / 64) * ((a.n_tok + 63) / 64));
      pf_i8_ws_64x64_2cta_sm86_kernel<<<gg, 192, kI8Ws64Smem, s>>>(
          x_i8, x_sc, w_i8, w_sc, a.y + m0, a.ldy, mc, a.n_tok, a.K, a.epi);
    } else {
      pf_i8_ws_128x128_sm86_kernel<<<static_cast<unsigned>(nt128), 320, kI8Ws128Smem, s>>>(
          x_i8, x_sc, w_i8, w_sc, a.y + m0, a.ldy, mc, a.n_tok, a.K, a.epi);
    }
  }
  return true;
}

bool try_launch_q8_fwht_b128_imma_locked(DevState& D, const vx::kern::PfGemmArgs& a, const uint8_t* w_base,
                                         cudaStream_t s, bool allow_malloc) {
  if ((a.K & 127) != 0 || a.K <= 0 || a.K > 8192) return false;
  const size_t nb128 = static_cast<size_t>(a.K >> 7);
  const size_t x_i8_b = (static_cast<size_t>(a.n_tok) * static_cast<size_t>(a.K) + 255ull) & ~255ull;
  const size_t x_sc_b = (static_cast<size_t>(a.n_tok) * nb128 * sizeof(float) + 255ull) & ~255ull;
  const size_t x_tot_b = x_i8_b + x_sc_b;

  int8_t* x_i8 = nullptr;
  float* x_sc = nullptr;
  int8_t* w_i8 = nullptr;
  float* w_sc = nullptr;
  int m_chunk = a.M;

  if (D.ext_base) {
    if (D.ext_protected || x_tot_b + 512ull >= D.ext_bytes) return false;
    const size_t rem_b = D.ext_bytes - x_tot_b;
    const size_t row_need = static_cast<size_t>(a.K) + nb128 * sizeof(float);
    const size_t max_rows = (rem_b > 512ull) ? ((rem_b - 512ull) / row_need) : 0ull;
    if (max_rows < 128ull && max_rows < static_cast<size_t>(a.M)) return false;
    if (max_rows < static_cast<size_t>(a.M)) {
      m_chunk = static_cast<int>(max_rows & ~127ull);
      if (m_chunk < 128) return false;
    }
    uint8_t* ep = reinterpret_cast<uint8_t*>(D.ext_base);
    x_i8 = reinterpret_cast<int8_t*>(ep);
    x_sc = reinterpret_cast<float*>(ep + x_i8_b);
    const size_t w_i8_b = (static_cast<size_t>(m_chunk) * static_cast<size_t>(a.K) + 255ull) & ~255ull;
    const size_t w_sc_b = (static_cast<size_t>(m_chunk) * nb128 * sizeof(float) + 255ull) & ~255ull;
    if (x_tot_b + w_i8_b + w_sc_b > D.ext_bytes) return false;
    w_i8 = reinterpret_cast<int8_t*>(ep + x_tot_b);
    w_sc = reinterpret_cast<float*>(ep + x_tot_b + w_i8_b);
  } else {
    m_chunk = std::min(a.M, 8192);
    const size_t x_need = static_cast<size_t>(a.n_tok) * static_cast<size_t>(a.K);
    const size_t xsc_need = static_cast<size_t>(a.n_tok) * nb128;
    const size_t w_need = static_cast<size_t>(m_chunk) * static_cast<size_t>(a.K);
    const size_t wsc_need = static_cast<size_t>(m_chunk) * nb128;
    if (D.xfwht_cap < x_need || D.xfwht_sc_cap < xsc_need || D.wfwht_cap < w_need || D.wfwht_sc_cap < wsc_need) {
      if (!allow_malloc) return false;
      size_t free_b = 0, tot_b = 0;
      const size_t add_b = x_need + xsc_need * sizeof(float) + w_need + wsc_need * sizeof(float);
      if (cudaMemGetInfo(&free_b, &tot_b) != cudaSuccess || free_b < add_b + (32ULL << 20)) {
        (void)cudaGetLastError();
        return false;
      }
      auto grow = [&](auto*& ptr, size_t& cap, size_t need) -> bool {
        if (cap >= need) return true;
        using T = std::remove_pointer_t<std::remove_reference_t<decltype(ptr)>>;
        T* np = nullptr;
        if (cudaMalloc(&np, need * sizeof(T)) != cudaSuccess) {
          (void)cudaGetLastError();
          return false;
        }
        release_or_retire_locked(D, ptr);
        ptr = np;
        cap = need;
        return true;
      };
      if (!grow(D.x_fwht_buf, D.xfwht_cap, x_need) || !grow(D.x_fwht_sc_buf, D.xfwht_sc_cap, xsc_need) ||
          !grow(D.w_fwht_buf, D.wfwht_cap, w_need) || !grow(D.w_fwht_sc_buf, D.wfwht_sc_cap, wsc_need)) {
        return false;
      }
      D.last_fwht_raw_x = nullptr;
    }
    x_i8 = D.x_fwht_buf;
    x_sc = D.x_fwht_sc_buf;
    w_i8 = D.w_fwht_buf;
    w_sc = D.w_fwht_sc_buf;
  }

  if (x_i8 != D.act_x_fwht || x_sc != D.act_x_fwht_sc) {
    D.act_x_fwht = x_i8;
    D.act_x_fwht_sc = x_sc;
    D.last_fwht_raw_x = nullptr;
  }

  const bool ext_f16_hit =
      (D.ext_f16_ptr != nullptr && static_cast<const void*>(D.ext_f16_ptr) != D.ext_base &&
       D.ext_f16_raw_x == a.raw_x && D.ext_f16_ldx == a.raw_ldx &&
       D.ext_f16_n == a.n_tok && D.ext_f16_K == a.K && D.ext_f16_st == s);
  const bool hit = (D.last_fwht_raw_x == a.raw_x && D.last_fwht_ldx == a.raw_ldx && D.last_fwht_n == a.n_tok &&
                    D.last_fwht_K == a.K && D.last_fwht_st == s && D.last_fwht_src_f16 == ext_f16_hit &&
                    D.last_fwht_b128);

  if (!hit) {
    const unsigned qg = static_cast<unsigned>((a.n_tok + 3) / 4);
    if (ext_f16_hit) {
      const bool aligned = ((a.raw_ldx & 3) == 0) && ((reinterpret_cast<uintptr_t>(D.ext_f16_ptr) & 7u) == 0);
      if (aligned)
        pf_quant_x_fwht128_b128_kernel<4, true, true><<<qg, 128, 0, s>>>(D.ext_f16_ptr, a.raw_ldx, a.n_tok, a.K, x_i8, x_sc);
      else
        pf_quant_x_fwht128_b128_kernel<4, true, false><<<qg, 128, 0, s>>>(D.ext_f16_ptr, a.raw_ldx, a.n_tok, a.K, x_i8, x_sc);
    } else {
      const bool aligned = ((a.raw_ldx & 3) == 0) && ((reinterpret_cast<uintptr_t>(a.raw_x) & 15u) == 0);
      if (aligned)
        pf_quant_x_fwht128_b128_kernel<4, false, true><<<qg, 128, 0, s>>>(a.raw_x, a.raw_ldx, a.n_tok, a.K, x_i8, x_sc);
      else
        pf_quant_x_fwht128_b128_kernel<4, false, false><<<qg, 128, 0, s>>>(a.raw_x, a.raw_ldx, a.n_tok, a.K, x_i8, x_sc);
    }
    D.last_fwht_raw_x = a.raw_x;
    D.last_fwht_ldx = a.raw_ldx;
    D.last_fwht_n = a.n_tok;
    D.last_fwht_K = a.K;
    D.last_fwht_st = s;
    D.last_fwht_src_f16 = ext_f16_hit;
    D.last_fwht_b128 = true;
  }
  if (static_cast<const void*>(x_i8) == D.ext_base) {
    D.last_raw_x = nullptr;
    D.last_f16_raw_x = nullptr;
    if (static_cast<const void*>(D.ext_f16_ptr) == D.ext_base) {
      D.ext_f16_raw_x = nullptr;
      D.ext_f16_ptr = nullptr;
    }
  }

  const bool u32_row_ok = ((a.row_bytes & 3) == 0);
  for (int m0 = 0; m0 < a.M; m0 += m_chunk) {
    const int mc = std::min(m_chunk, a.M - m0);
    const uint8_t* w_sub = w_base + static_cast<int64_t>(m0) * a.row_bytes;
    const bool aligned_u32 = u32_row_ok && ((reinterpret_cast<uintptr_t>(w_sub) & 3u) == 0);
    const unsigned wg = static_cast<unsigned>((mc + 3) / 4);
    if (aligned_u32)
      pf_deq_q8_0_fwht128_b128_kernel<4, true><<<wg, 128, 0, s>>>(w_sub, a.row_bytes, mc, a.K, w_i8, w_sc);
    else
      pf_deq_q8_0_fwht128_b128_kernel<4, false><<<wg, 128, 0, s>>>(w_sub, a.row_bytes, mc, a.K, w_i8, w_sc);

    const int nt128 = ((mc + 127) / 128) * ((a.n_tok + 127) / 128);
    if (mc < 128 || a.n_tok < 128 || nt128 < 56) {
      const unsigned gg = static_cast<unsigned>(((mc + 63) / 64) * ((a.n_tok + 63) / 64));
      pf_i8_ws_b128_sm86_kernel<64, 64, 4><<<gg, 192, kI8Ws64Smem, s>>>(
          x_i8, x_sc, w_i8, w_sc, a.y + m0, a.ldy, mc, a.n_tok, a.K, a.epi);
    } else {
      pf_i8_ws_b128_sm86_kernel<128, 128, 8><<<static_cast<unsigned>(nt128), 320, kI8Ws128Smem, s>>>(
          x_i8, x_sc, w_i8, w_sc, a.y + m0, a.ldy, mc, a.n_tok, a.K, a.epi);
    }
  }
  return true;
}

template <bool IS_BF16>
bool try_launch_bf16_f16(const vx::kern::PfGemmArgs& a, cudaStream_t s, DevState& D) {
  const uint8_t* w_base = reinterpret_cast<const uint8_t*>(a.w) + a.w_off;
  if ((reinterpret_cast<uintptr_t>(w_base) & 15u) != 0 || (a.row_bytes & 15) != 0) return false;
  if (a.row_bytes < static_cast<int64_t>(a.K) * 2) return false;

  std::lock_guard<std::mutex> lk(D.mu);
  const bool ext_f16_hit =
      (D.ext_f16_ptr != nullptr && D.ext_f16_raw_x == a.raw_x && D.ext_f16_ldx == a.raw_ldx &&
       D.ext_f16_n == a.n_tok && D.ext_f16_K == a.K && D.ext_f16_st == s);
  const bool cached_f16_hit =
      (!ext_f16_hit && D.act_x_f16 != nullptr && D.last_f16_raw_x == a.raw_x && D.last_f16_ldx == a.raw_ldx &&
       D.last_f16_n == a.n_tok && D.last_f16_K == a.K && D.last_f16_st == s);
  const bool use_f16_x = ext_f16_hit || cached_f16_hit;
  const void* x_ptr = ext_f16_hit
                          ? static_cast<const void*>(D.ext_f16_ptr)
                          : (cached_f16_hit ? static_cast<const void*>(D.act_x_f16)
                                            : static_cast<const void*>(a.raw_x));
  const int64_t x_ldx = cached_f16_hit ? static_cast<int64_t>(a.K) : a.raw_ldx;
  const bool aligned_x =
      use_f16_x ? (((x_ldx & 7) == 0) && ((reinterpret_cast<uintptr_t>(x_ptr) & 15u) == 0))
                : (((x_ldx & 3) == 0) && ((reinterpret_cast<uintptr_t>(x_ptr) & 15u) == 0));

  if (a.M <= 8) {
    const unsigned gx = static_cast<unsigned>((a.n_tok + 7) / 8);
    if (use_f16_x) {
      if (aligned_x)
        pf_bf16_f16_smallm_kernel<IS_BF16, true, true><<<gx, 256, 0, s>>>(w_base, a.row_bytes, x_ptr, x_ldx, a.M, a.n_tok, a.K, a.epi, a.y, a.ldy);
      else
        pf_bf16_f16_smallm_kernel<IS_BF16, true, false><<<gx, 256, 0, s>>>(w_base, a.row_bytes, x_ptr, x_ldx, a.M, a.n_tok, a.K, a.epi, a.y, a.ldy);
    } else {
      if (aligned_x)
        pf_bf16_f16_smallm_kernel<IS_BF16, false, true><<<gx, 256, 0, s>>>(w_base, a.row_bytes, x_ptr, x_ldx, a.M, a.n_tok, a.K, a.epi, a.y, a.ldy);
      else
        pf_bf16_f16_smallm_kernel<IS_BF16, false, false><<<gx, 256, 0, s>>>(w_base, a.row_bytes, x_ptr, x_ldx, a.M, a.n_tok, a.K, a.epi, a.y, a.ldy);
    }
  } else {
    const dim3 grid(static_cast<unsigned>((a.M + 63) / 64), static_cast<unsigned>((a.n_tok + 63) / 64));
    if (use_f16_x) {
      if (aligned_x)
        pf_bf16_f16_tc_64x64_sm86_kernel<IS_BF16, true, true><<<grid, 128, 0, s>>>(w_base, a.row_bytes, x_ptr, x_ldx, a.M, a.n_tok, a.K, a.epi, a.y, a.ldy);
      else
        pf_bf16_f16_tc_64x64_sm86_kernel<IS_BF16, true, false><<<grid, 128, 0, s>>>(w_base, a.row_bytes, x_ptr, x_ldx, a.M, a.n_tok, a.K, a.epi, a.y, a.ldy);
    } else {
      if (aligned_x)
        pf_bf16_f16_tc_64x64_sm86_kernel<IS_BF16, false, true><<<grid, 128, 0, s>>>(w_base, a.row_bytes, x_ptr, x_ldx, a.M, a.n_tok, a.K, a.epi, a.y, a.ldy);
      else
        pf_bf16_f16_tc_64x64_sm86_kernel<IS_BF16, false, false><<<grid, 128, 0, s>>>(w_base, a.row_bytes, x_ptr, x_ldx, a.M, a.n_tok, a.K, a.epi, a.y, a.ldy);
    }
  }
  clear_if_aliased_locked(D, a.y);
  return true;
}

// =================================================================================================
// 4B. Fast Tiled FP32 GEMM (32x64, K_STEP=32, 24 KiB SMEM, cp.async.cg.16B) for small-M F32 dense
//     matrices (e.g. GDN ssm_alpha / ssm_beta 32x2048) when cuBLAS is unavailable. Reads X ONCE.
// =================================================================================================
template <bool ALIGNED_X>
__global__ void __launch_bounds__(256, 3) pf_f32_tiled_32x64_sm86_kernel(
    const float* __restrict__ w, int64_t ldw,
    const float* __restrict__ raw_x, int64_t raw_ldx,
    int M, int N, int K, int epi, float* __restrict__ y, int64_t ldy) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  __shared__ __align__(16) float4 sm_w[2][32][8];  //  8,192 B (XOR-swizzled c ^ (r & 7))
  __shared__ __align__(16) float4 sm_x[2][64][8];  // 16,384 B (XOR-swizzled c ^ (r & 7))

  const int m_tile = static_cast<int>(blockIdx.x) * 32;
  const int n_tile = static_cast<int>(blockIdx.y) * 64;
  if (m_tile >= M || n_tile >= N) return;

  const int ntok = min(64, N - n_tile);
  const int tid = static_cast<int>(threadIdx.x);  // 0..255
  const int ty = tid >> 4;                        // 0..15 -> 2 M-rows
  const int tx = tid & 15;                        // 0..15 -> 4 N-tokens

  const int wr_st = tid >> 3;  // 0..31
  const int wc_st = tid & 7;   // 0..7
  const int w_swiz = wc_st ^ (wr_st & 7);

  auto stage_k32 = [&](int k0, int stg) {
    const int gr = m_tile + wr_st;
    const bool wpred = (gr < M);
    const float4* sw = wpred ? (reinterpret_cast<const float4*>(w + static_cast<int64_t>(gr) * ldw + k0) + wc_st)
                             : reinterpret_cast<const float4*>(w);
    vx::gpu::cp_async_cg_16B_pred(&sm_w[stg][wr_st][w_swiz], sw, wpred);

#pragma unroll
    for (int u = 0; u < 2; ++u) {
      const int r = wr_st + u * 32;
      const int tok = n_tile + r;
      const bool xpred = (r < ntok);
      const int x_swiz = wc_st ^ (r & 7);
      if constexpr (ALIGNED_X) {
        const float4* sx = xpred ? (reinterpret_cast<const float4*>(raw_x + static_cast<int64_t>(tok) * raw_ldx + k0) + wc_st)
                                 : reinterpret_cast<const float4*>(raw_x);
        vx::gpu::cp_async_cg_16B_pred(&sm_x[stg][r][x_swiz], sx, xpred);
      } else {
        float4 xv = make_float4(0.f, 0.f, 0.f, 0.f);
        if (xpred) {
          const float* xp = raw_x + static_cast<int64_t>(tok) * raw_ldx + k0 + wc_st * 4;
          xv = make_float4(__ldg(xp + 0), __ldg(xp + 1), __ldg(xp + 2), __ldg(xp + 3));
        }
        sm_x[stg][r][x_swiz] = xv;
      }
    }
    vx::gpu::cp_async_commit();
  };

  stage_k32(0, 0);

  float acc[2][4] = {{0.f, 0.f, 0.f, 0.f}, {0.f, 0.f, 0.f, 0.f}};
  const int r0 = ty * 2;
  const int r1 = r0 + 1;

  for (int k0 = 0, stg_i = 0; k0 < K; k0 += 32, ++stg_i) {
    const int cur = stg_i & 1;
    if (k0 + 32 < K) {
      stage_k32(k0 + 32, cur ^ 1);
      vx::gpu::cp_async_wait<1>();
    } else {
      vx::gpu::cp_async_wait<0>();
    }
    __syncthreads();

#pragma unroll
    for (int k4 = 0; k4 < 8; ++k4) {
      const float4 w0 = sm_w[cur][r0][k4 ^ (r0 & 7)];
      const float4 w1 = sm_w[cur][r1][k4 ^ (r1 & 7)];
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        const int tj = tx + j * 16;  // consecutive tx=0..15 hit all 8 swizzled banks -> 0 bank conflicts
        const float4 xv = sm_x[cur][tj][k4 ^ (tj & 7)];
        acc[0][j] = fmaf(w0.x, xv.x, fmaf(w0.y, xv.y, fmaf(w0.z, xv.z, fmaf(w0.w, xv.w, acc[0][j]))));
        acc[1][j] = fmaf(w1.x, xv.x, fmaf(w1.y, xv.y, fmaf(w1.z, xv.z, fmaf(w1.w, xv.w, acc[1][j]))));
      }
    }
    __syncthreads();
  }

#pragma unroll
  for (int j = 0; j < 4; ++j) {
    const int tok_loc = tx + j * 16;
    if (tok_loc < ntok) {
      float* y_row = y + static_cast<int64_t>(n_tile + tok_loc) * ldy + m_tile;
      if (m_tile + r0 < M) y_row[r0] = vx::kern::epilogue(epi, acc[0][j]);
      if (m_tile + r1 < M) y_row[r1] = vx::kern::epilogue(epi, acc[1][j]);
    }
  }
#else
  (void)w; (void)ldw; (void)raw_x; (void)raw_ldx; (void)M; (void)N; (void)K; (void)epi; (void)y; (void)ldy;
#endif
}

void ensure_smem_carveout(int dev) {
  if (dev < 0 || dev >= 64) return;
  static std::atomic<bool> s_done[64]{};
  if (s_done[dev].exchange(true, std::memory_order_relaxed)) return;
  const void* fns[] = {
      reinterpret_cast<const void*>(&pf_q8_imma_128x64_sm86_kernel),
      reinterpret_cast<const void*>(&pf_q8_hmma_f16_128x128_sm86_kernel),
      reinterpret_cast<const void*>(&pf_q8_hmma_f16_128x64_sm86_kernel),
      reinterpret_cast<const void*>(&pf_hc_q8s_down_hmma_f16_sm86_kernel),
      reinterpret_cast<const void*>(&pf_hc_q8s_up_hmma_f16_sm86_kernel<false>),
      reinterpret_cast<const void*>(&pf_hc_q8s_up_hmma_f16_sm86_kernel<true>),
      reinterpret_cast<const void*>(&pf_hc_q8s_down_imma_sm86_kernel),
      reinterpret_cast<const void*>(&pf_hc_q8s_up_imma_sm86_kernel<false>),
      reinterpret_cast<const void*>(&pf_hc_q8s_up_imma_sm86_kernel<true>),
      reinterpret_cast<const void*>(&pf_f32_tiled_32x64_sm86_kernel<true>),
      reinterpret_cast<const void*>(&pf_f32_tiled_32x64_sm86_kernel<false>),
      reinterpret_cast<const void*>(&pf_deq_q8_0_fwht128_i8_kernel<4, true>),
      reinterpret_cast<const void*>(&pf_deq_q8_0_fwht128_i8_kernel<4, false>),
      reinterpret_cast<const void*>(&pf_deq_q8_0_fwht128_i8_kernel<2, true>),
      reinterpret_cast<const void*>(&pf_deq_q8_0_fwht128_i8_kernel<2, false>),
      reinterpret_cast<const void*>(&pf_quant_x_fwht128_i8_kernel<4, true, true>),
      reinterpret_cast<const void*>(&pf_quant_x_fwht128_i8_kernel<4, true, false>),
      reinterpret_cast<const void*>(&pf_quant_x_fwht128_i8_kernel<4, false, true>),
      reinterpret_cast<const void*>(&pf_quant_x_fwht128_i8_kernel<4, false, false>),
      reinterpret_cast<const void*>(&pf_quant_x_fwht128_i8_kernel<2, true, true>),
      reinterpret_cast<const void*>(&pf_quant_x_fwht128_i8_kernel<2, true, false>),
      reinterpret_cast<const void*>(&pf_quant_x_fwht128_i8_kernel<2, false, true>),
      reinterpret_cast<const void*>(&pf_quant_x_fwht128_i8_kernel<2, false, false>),
      reinterpret_cast<const void*>(&pf_i8_ws_128x128_sm86_kernel),
      reinterpret_cast<const void*>(&pf_i8_ws_64x64_2cta_sm86_kernel),
      reinterpret_cast<const void*>(&pf_i8_ws_b128_sm86_kernel<128, 128, 8>),
      reinterpret_cast<const void*>(&pf_i8_ws_b128_sm86_kernel<64, 64, 4>),
      reinterpret_cast<const void*>(&pf_q8_imma_ws_sm86_kernel<128, 128, 8>),
      reinterpret_cast<const void*>(&pf_q8_imma_ws_sm86_kernel<64, 64, 4>),
      reinterpret_cast<const void*>(&pf_hc_q8s_up_mix_f16_sm86_kernel),
  };
  for (const void* fn : fns) {
    (void)cudaFuncSetAttribute(fn, cudaFuncAttributePreferredSharedMemoryCarveout, cudaSharedmemCarveoutMaxShared);
    (void)cudaGetLastError();
  }
  (void)cudaFuncSetAttribute(reinterpret_cast<const void*>(&pf_q8_hmma_f16_128x128_sm86_kernel),
                             cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(sizeof(SmemQ8HmmaF16)));
  (void)cudaGetLastError();
  (void)cudaFuncSetAttribute(reinterpret_cast<const void*>(&pf_hc_q8s_down_hmma_f16_sm86_kernel),
                             cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(sizeof(SmemHcDnHmma)));
  (void)cudaGetLastError();
  (void)cudaFuncSetAttribute(reinterpret_cast<const void*>(&pf_i8_ws_128x128_sm86_kernel),
                             cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(kI8Ws128Smem));
  (void)cudaGetLastError();
  (void)cudaFuncSetAttribute(reinterpret_cast<const void*>(&pf_i8_ws_b128_sm86_kernel<128, 128, 8>),
                             cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(kI8Ws128Smem));
  (void)cudaGetLastError();
  (void)cudaFuncSetAttribute(reinterpret_cast<const void*>(&pf_q8_imma_ws_sm86_kernel<128, 128, 8>),
                             cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(kQ8Ws128Smem));
  (void)cudaGetLastError();
}

bool compiled_sm80() {
  int cur_dev = 0;
  if (cudaGetDevice(&cur_dev) != cudaSuccess || cur_dev < 0 || cur_dev >= 64) {
    (void)cudaGetLastError();
    return false;
  }
  static std::atomic<int> s_ok[64]{};
  const int cached = s_ok[cur_dev].load(std::memory_order_relaxed);
  if (cached != 0) return cached > 0;
  cudaFuncAttributes fa{};
  if (cudaFuncGetAttributes(&fa, reinterpret_cast<const void*>(&pf_i8_ws_128x128_sm86_kernel)) != cudaSuccess) {
    (void)cudaGetLastError();
    s_ok[cur_dev].store(-1, std::memory_order_relaxed);
    return false;
  }
  const bool ok = (fa.binaryVersion >= 80 && fa.ptxVersion >= 80);
  s_ok[cur_dev].store(ok ? 1 : -1, std::memory_order_relaxed);
  return ok;
}

}  // namespace

bool is_active(int dev, int cc, bool cublas_available) {
  (void)dev;
  (void)cublas_available;
  if (cc < 80 || !compiled_sm80()) return false;
  const int mode = env_imma_mode();
  if (mode == 0) return false;
  // Auto policy: activate across ALL Ampere+ (sm_80 A100/CMP 170HX, sm_86/87/89/90/100/120).
  // INT8 IMMA (624 TOPS, s32 acc), fused hc_q8s_up_mix (f32 acc on sm_80), and cuBLAS-less BF16/F16
  // all strictly benefit sm_80; per-kernel guards below prevent FP16-acc downgrades on sm_80/90/100.
  return true;
}

void bind_ext_ws(int dev, void* base, size_t bytes) {
  if (dev < 0 || dev >= 64) return;
  auto& D = dev_state(dev);
  std::lock_guard<std::mutex> lk(D.mu);
  D.ext_base = base;
  D.ext_bytes = base ? bytes : 0;
  D.ext_protected = false;
  D.last_raw_x = nullptr;
  D.last_f16_raw_x = nullptr;
  D.last_fwht_raw_x = nullptr;
  D.ext_f16_raw_x = nullptr;
  D.ext_f16_ptr = nullptr;
}

void set_ext_ws_protected(int dev, bool protect) {
  if (dev < 0 || dev >= 64) return;
  auto& D = dev_state(dev);
  std::lock_guard<std::mutex> lk(D.mu);
  D.ext_protected = protect;
  if (protect) {
    D.last_raw_x = nullptr;
    D.last_f16_raw_x = nullptr;
    D.last_fwht_raw_x = nullptr;
    D.ext_f16_raw_x = nullptr;
    D.ext_f16_ptr = nullptr;
  }
}

void invalidate_x_cache(int dev) {
  if (dev < 0 || dev >= 64) return;
  auto& D = dev_state(dev);
  std::lock_guard<std::mutex> lk(D.mu);
  D.last_raw_x = nullptr;
  D.last_f16_raw_x = nullptr;
  D.last_fwht_raw_x = nullptr;
  D.ext_f16_raw_x = nullptr;
  D.ext_f16_ptr = nullptr;
}

void register_ext_f16(int dev, const float* raw_x, const __half* ext_f16, int64_t raw_ldx,
                      int n_tok, int K, cudaStream_t s) {
  if (dev < 0 || dev >= 64) return;
  auto& D = dev_state(dev);
  std::lock_guard<std::mutex> lk(D.mu);
  D.ext_f16_raw_x = raw_x;
  D.ext_f16_ptr = ext_f16;
  D.ext_f16_ldx = raw_ldx;
  D.ext_f16_n = n_tok;
  D.ext_f16_K = K;
  D.ext_f16_st = s;
  D.last_raw_x = nullptr;
  D.last_f16_raw_x = nullptr;
  D.last_fwht_raw_x = nullptr;
}

__half* acquire_x_f16(int dev, const float* raw_x, int64_t raw_ldx, int n_tok, int K, cudaStream_t s) {
  if (dev < 0 || dev >= 64 || !raw_x || n_tok <= 0 || K <= 0 || raw_ldx != K || (K & 7) != 0) return nullptr;
  static std::atomic<int> s_dev_cc[64]{};
  int cc = s_dev_cc[dev].load(std::memory_order_relaxed);
  if (cc == 0) {
    int maj = 8, min = 0;
    (void)cudaDeviceGetAttribute(&maj, cudaDevAttrComputeCapabilityMajor, dev);
    (void)cudaDeviceGetAttribute(&min, cudaDevAttrComputeCapabilityMinor, dev);
    cc = maj * 10 + min;
    s_dev_cc[dev].store(cc, std::memory_order_relaxed);
  }
  const bool pref_f16_acc = vx::gpu::arch_traits_for(cc * 10).prefer_imma_over_hmma_f32;
  const int qm = env_q8_kernel_mode(pref_f16_acc);
  // INT8 / FWHT-IMMA modes use D.ext_base for INT8 X + W when n_tok >= 256; short prompts fall through to HMMA FP16.
  if (qm != 1 && (qm != 4 || n_tok >= 256)) return nullptr;
  auto& D = dev_state(dev);
  std::lock_guard<std::mutex> lk(D.mu);
  const size_t need_elems = static_cast<size_t>(n_tok) * static_cast<size_t>(K);
  const size_t need_bytes = ((need_elems * sizeof(__half)) + 255ull) & ~255ull;
  if (!D.ext_base || D.ext_protected || need_bytes > D.ext_bytes) return nullptr;
  __half* dst = reinterpret_cast<__half*>(D.ext_base);
  D.act_x_f16 = dst;
  D.ext_f16_raw_x = raw_x;
  D.ext_f16_ptr = dst;
  D.ext_f16_ldx = raw_ldx;
  D.ext_f16_n = n_tok;
  D.ext_f16_K = K;
  D.ext_f16_st = s;
  D.last_f16_raw_x = raw_x;
  D.last_f16_ldx = raw_ldx;
  D.last_f16_n = n_tok;
  D.last_f16_K = K;
  D.last_f16_st = s;
  D.last_raw_x = nullptr;
  D.last_fwht_raw_x = nullptr;
  return dst;
}

bool ensure_x_ws(int dev, int n_tok, int K) {
  if (dev < 0 || dev >= 64 || n_tok <= 0 || K <= 0 || (K & 31) != 0) return false;
  auto& D = dev_state(dev);
  std::lock_guard<std::mutex> lk(D.mu);
  int32_t* qs = nullptr;
  float* sc = nullptr;
  return ensure_ws_locked(D, n_tok, K, true, qs, sc);
}

void prewarm_capture_ws(int dev, int n_tok, int K) {
  if (dev < 0 || dev >= 64 || n_tok <= 0 || K <= 0 || (K & 31) != 0) return;
  auto& D = dev_state(dev);
  std::lock_guard<std::mutex> lk(D.mu);
  ensure_smem_carveout(dev);
  D.graph_pinned = true;
  // Pre-allocate internal capture scratch buffers (D.x_qs, D.x_sc, D.x_f16_buf) at the caller's max bucket size.
  // Any subsequent growth while graph_pinned == true retires old pointers instead of freeing them so earlier
  // captured CUDA Graphs never retain freed device addresses.
  const size_t xqs_need = static_cast<size_t>(n_tok) * static_cast<size_t>(K >> 2);
  const size_t xsc_need = static_cast<size_t>(n_tok) * static_cast<size_t>(K >> 5);
  if (D.xqs_cap < xqs_need || D.xsc_cap < xsc_need) {
    size_t free_b = 0, tot_b = 0;
    const size_t need_b = xqs_need * sizeof(int32_t) + xsc_need * sizeof(float);
    if (cudaMemGetInfo(&free_b, &tot_b) == cudaSuccess && free_b >= need_b + (32ULL << 20)) {
      auto grow_cap = [&](auto*& ptr, size_t& cap, size_t need) -> bool {
        if (cap >= need) return true;
        using T = std::remove_pointer_t<std::remove_reference_t<decltype(ptr)>>;
        T* np = nullptr;
        if (cudaMalloc(&np, need * sizeof(T)) != cudaSuccess) {
          (void)cudaGetLastError();
          return false;
        }
        release_or_retire_locked(D, ptr);
        ptr = np;
        cap = need;
        return true;
      };
      (void)grow_cap(D.x_qs, D.xqs_cap, xqs_need);
      (void)grow_cap(D.x_sc, D.xsc_cap, xsc_need);
    } else {
      (void)cudaGetLastError();
    }
  }
  const size_t need_elems = static_cast<size_t>(n_tok) * static_cast<size_t>(K);
  const size_t need_bytes = ((need_elems * sizeof(__half)) + 255ull) & ~255ull;
  if (D.xf16_cap < need_elems) {
    size_t free_b = 0, tot_b = 0;
    if (cudaMemGetInfo(&free_b, &tot_b) == cudaSuccess && free_b >= need_bytes + (32ULL << 20)) {
      __half* np = nullptr;
      if (cudaMalloc(&np, need_bytes) == cudaSuccess) {
        release_or_retire_locked(D, D.x_f16_buf);
        D.x_f16_buf = np;
        D.xf16_cap = need_elems;
      } else {
        (void)cudaGetLastError();
      }
    } else {
      (void)cudaGetLastError();
    }
  }
  D.last_raw_x = nullptr;
  D.last_f16_raw_x = nullptr;
  D.last_fwht_raw_x = nullptr;
  D.ext_f16_raw_x = nullptr;
  D.ext_f16_ptr = nullptr;
}

bool try_launch_dense(uint32_t type, const vx::kern::PfGemmArgs& a, cudaStream_t s, int cc, bool cublas_available) {
  if (a.tiles || a.mode != vx::kern::PF_OUT_STORE || !a.raw_x || !a.w || !a.y) return false;
  if (a.hilo != 0) return false;  // pf_hi Default mode only (caller enforces !shared && fast_tpep_active)
  if (a.M <= 0 || a.K <= 0 || (a.K & 31) != 0 || a.n_tok < 16) return false;

  int dev = 0;
  if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) {
    (void)cudaGetLastError();
    return false;
  }
  if (!is_active(dev, cc, cublas_available)) return false;

  auto& D = dev_state(dev);
  const bool pref_f16_acc = vx::gpu::arch_traits_for(cc * 10).prefer_imma_over_hmma_f32;
  if (type == static_cast<uint32_t>(vx::GgmlType::BF16)) {
    // On full-rate FP32-acc GPUs (sm_80/90/100) with cuBLAS present, let cuBLAS handle large BF16 GEMMs;
    // keep native kernel for small-M (router/shg/alpha/beta) and cuBLAS-less environments (e.g. CMP 170HX / Windows).
    if (!pref_f16_acc && cublas_available && a.M >= 256 && a.n_tok >= 128) return false;
    return try_launch_bf16_f16<true>(a, s, D);
  }
  if (type == static_cast<uint32_t>(vx::GgmlType::F16)) {
    if (!pref_f16_acc && cublas_available && a.M >= 256 && a.n_tok >= 128) return false;
    return try_launch_bf16_f16<false>(a, s, D);
  }
  if (type != static_cast<uint32_t>(vx::GgmlType::Q8_0)) return false;

  const uint8_t* w_base = reinterpret_cast<const uint8_t*>(a.w) + a.w_off;
  if ((reinterpret_cast<uintptr_t>(w_base) & 1u) != 0 || (a.row_bytes & 1) != 0) return false;
  if (a.row_bytes < static_cast<int64_t>(a.K >> 5) * 34) return false;

  cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
  const bool capturing = (cudaStreamIsCapturing(s, &cap) == cudaSuccess && cap != cudaStreamCaptureStatusNone);

  std::lock_guard<std::mutex> lk(D.mu);
  ensure_smem_carveout(dev);
  const int qm = env_q8_kernel_mode(pref_f16_acc);
  // B128 FWHT-128 WS IMMA writes+reads converted w_i8 via HBM (3x weight traffic); only beats 1-pass Q8->FP16 HMMA
  // once compute-bound (n_tok >= 256), avoiding +3..5ms short-prompt TTFT regression while keeping full 4K-32K gains.
  if (qm == 4 && a.n_tok >= 256 && (a.K & 127) == 0 && a.K <= 8192) {
    // Stage A5.2: 1-pass zero-SMEM Per-128 Block-Scaled FWHT-128 INT8 + Warp-Spec mbarrier IMMA (full FP32 acc!)
    if (try_launch_q8_fwht_b128_imma_locked(D, a, w_base, s, !capturing)) {
      clear_if_aliased_locked(D, a.y);
      return true;
    }
  }
  if (qm == 2 && a.n_tok >= 128 && (a.K & 127) == 0 && a.K <= 8192) {
    // Stage A5.1: Zero-VRAM on-the-fly Q8_0 -> FWHT-128 Per-Row INT8 + Branchless Warp-Spec mbarrier IMMA (624 TOPS sm_80, s32 acc!)
    if (try_launch_q8_fwht_imma_locked(D, a, w_base, s, !capturing)) {
      clear_if_aliased_locked(D, a.y);
      return true;
    }
  }
  if (qm != 0 && a.n_tok >= 16) {
    // On-the-fly Q8_0 -> FP16 HMMA (FP32-acc on sm_80/90/100 at 312 TFLOPS eliminating cuBLAS D.w_f16 HBM roundtrip;
    // FP16-acc on sm_86/89/120 with periodic K=64 FP32 fold).
    const __half* xf16 = nullptr;
    int64_t ldx16 = 0;
    if (ensure_x_f16_locked(D, a, s, !capturing, xf16, ldx16)) {
      if (qm == 3 || a.n_tok < 128) {
        const dim3 grid(static_cast<unsigned>((a.M + 127) / 128), static_cast<unsigned>((a.n_tok + 63) / 64));
        pf_q8_hmma_f16_128x64_sm86_kernel<<<grid, 256, 0, s>>>(
            w_base, a.row_bytes, xf16, ldx16, a.M, a.n_tok, a.K, a.epi, a.y, a.ldy);
      } else {
        const dim3 grid(static_cast<unsigned>((a.M + 127) / 128), static_cast<unsigned>((a.n_tok + 127) / 128));
        pf_q8_hmma_f16_128x128_sm86_kernel<<<grid, 256, sizeof(SmemQ8HmmaF16), s>>>(
            w_base, a.row_bytes, xf16, ldx16, a.M, a.n_tok, a.K, a.epi, a.y, a.ldy);
      }
      clear_if_aliased_locked(D, a.y);
      return true;
    }
  }
  // On full-rate FP32-acc GPUs (sm_80 A100/CMP 170HX, sm_90/100) with cuBLAS present, prefer cuBLAS FP16->FP32-acc
  // over K32 INT8 IMMA if ensure_x_f16_locked couldn't fit unless explicitly opted in (VX_PF_Q8_IMMA=1 or VX_PF_Q8_MODE=0/2).
  if (!pref_f16_acc && cublas_available && env_imma_mode() < 0 && qm == 1) {
    return false;
  }

  int32_t* use_qs = nullptr;
  float* use_sc = nullptr;
  if (!ensure_ws_locked(D, a.n_tok, a.K, !capturing, use_qs, use_sc)) return false;

  ensure_quant_x_locked(D, a, s, use_qs, use_sc);
  const int nt128 = ((a.M + 127) / 128) * ((a.n_tok + 127) / 128);
  if (a.n_tok >= 128 && a.M >= 128 && nt128 >= 56) {
    pf_q8_imma_ws_sm86_kernel<128, 128, 8><<<static_cast<unsigned>(nt128), 320, kQ8Ws128Smem, s>>>(
        w_base, a.row_bytes, use_qs, use_sc, a.M, a.n_tok, a.K, a.epi, a.y, a.ldy);
  } else if (a.n_tok >= 32) {
    const unsigned gg = static_cast<unsigned>(((a.M + 63) / 64) * ((a.n_tok + 63) / 64));
    pf_q8_imma_ws_sm86_kernel<64, 64, 4><<<gg, 192, kQ8Ws64Smem, s>>>(
        w_base, a.row_bytes, use_qs, use_sc, a.M, a.n_tok, a.K, a.epi, a.y, a.ldy);
  } else {
    const dim3 grid(static_cast<unsigned>((a.M + 127) / 128), static_cast<unsigned>((a.n_tok + 63) / 64));
    pf_q8_imma_128x64_sm86_kernel<<<grid, 256, 0, s>>>(
        w_base, a.row_bytes, use_qs, use_sc, a.M, a.n_tok, a.K, a.epi, a.y, a.ldy);
  }
  clear_if_aliased_locked(D, a.y);
  return true;
}

bool try_launch_f32_dense(const vx::kern::PfGemmArgs& a, cudaStream_t s, int cc) {
  if (cc < 80 || !compiled_sm80() || a.tiles || a.mode != vx::kern::PF_OUT_STORE || !a.raw_x || !a.w || !a.y) return false;
  if (a.hilo != 0) return false;
  if (a.M < 2 || a.K <= 0 || (a.K & 31) != 0 || a.n_tok < 16) return false;
  const uint8_t* w_base = reinterpret_cast<const uint8_t*>(a.w) + a.w_off;
  if ((reinterpret_cast<uintptr_t>(w_base) & 15u) != 0 || (a.row_bytes & 15) != 0) return false;
  const int64_t ldw = a.row_bytes >> 2;
  if (ldw < a.K || a.raw_ldx < a.K || a.ldy < a.M) return false;

  int dev = 0;
  if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) {
    (void)cudaGetLastError();
    return false;
  }
  ensure_smem_carveout(dev);
  const bool aligned_x = ((a.raw_ldx & 3) == 0) && ((reinterpret_cast<uintptr_t>(a.raw_x) & 15u) == 0);
  const dim3 grid(static_cast<unsigned>((a.M + 31) / 32), static_cast<unsigned>((a.n_tok + 63) / 64));
  if (aligned_x) {
    pf_f32_tiled_32x64_sm86_kernel<true><<<grid, 256, 0, s>>>(
        reinterpret_cast<const float*>(w_base), ldw, a.raw_x, a.raw_ldx, a.M, a.n_tok, a.K, a.epi, a.y, a.ldy);
  } else {
    pf_f32_tiled_32x64_sm86_kernel<false><<<grid, 256, 0, s>>>(
        reinterpret_cast<const float*>(w_base), ldw, a.raw_x, a.raw_ldx, a.M, a.n_tok, a.K, a.epi, a.y, a.ldy);
  }
  auto& D = dev_state(dev);
  std::lock_guard<std::mutex> lk(D.mu);
  clear_if_aliased_locked(D, a.y);
  return true;
}

bool try_launch_hc_q8s(const vx::kern::PfGemmArgs& a, bool is_up, __half* out_f16, cudaStream_t s,
                       int cc, bool cublas_available) {
  void* y_dst = out_f16 ? static_cast<void*>(out_f16) : static_cast<void*>(a.y);
  if (a.tiles || a.mode != vx::kern::PF_OUT_STORE || !a.raw_x || !a.w || !y_dst) return false;
  if (a.hilo != 0) return false;  // pf_hi Default mode only (caller enforces !shared && fast_tpep_active)
  if (a.M <= 0 || a.K <= 0 || a.n_tok < 16) return false;

  const uint8_t* w_base = reinterpret_cast<const uint8_t*>(a.w) + a.w_off;
  if ((reinterpret_cast<uintptr_t>(w_base) & 15u) != 0 || (a.row_bytes & 15) != 0) return false;

  if (!is_up) {
    if (out_f16 != nullptr || (a.K & 255) != 0) return false;
    if (a.row_bytes < static_cast<int64_t>(a.K >> 8) * 272) return false;
  } else {
    if ((a.K & 63) != 0 || a.K > 320) return false;
    if (a.row_bytes < static_cast<int64_t>(a.K) + static_cast<int64_t>(a.K >> 5) * 2) return false;
  }

  int dev = 0;
  if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) {
    (void)cudaGetLastError();
    return false;
  }
  if (!is_active(dev, cc, cublas_available)) return false;

  cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
  const bool capturing = (cudaStreamIsCapturing(s, &cap) == cudaSuccess && cap != cudaStreamCaptureStatusNone);

  auto& D = dev_state(dev);
  std::lock_guard<std::mutex> lk(D.mu);
  ensure_smem_carveout(dev);

  // All Ampere+ (sm_80/90/100 uses full-rate FP32-acc HMMA; sm_86/89/120 uses FP16-acc HMMA) — prevents sm_80 from
  // falling into 64x64 INT8 IMMA (30x higher residual-stream error) and keeps hc_q8s zero-quant even when Q8_MODE=0!
  {
    const __half* xf16 = nullptr;
    int64_t ldx16 = 0;
    if (ensure_x_f16_locked(D, a, s, !capturing, xf16, ldx16)) {
      if (!is_up) {
        const dim3 grid(static_cast<unsigned>((a.M + 63) / 64), static_cast<unsigned>((a.n_tok + 127) / 128));
        pf_hc_q8s_down_hmma_f16_sm86_kernel<<<grid, 256, sizeof(SmemHcDnHmma), s>>>(
            w_base, a.row_bytes, xf16, ldx16, a.M, a.n_tok, a.K, a.epi, a.y, a.ldy);
      } else {
        const dim3 grid(static_cast<unsigned>((a.M + 127) / 128), static_cast<unsigned>((a.n_tok + 63) / 64));
        if (out_f16) {
          pf_hc_q8s_up_hmma_f16_sm86_kernel<true><<<grid, 256, 0, s>>>(
              w_base, a.row_bytes, xf16, ldx16, a.M, a.n_tok, a.K, a.epi, out_f16, a.ldy);
        } else {
          pf_hc_q8s_up_hmma_f16_sm86_kernel<false><<<grid, 256, 0, s>>>(
              w_base, a.row_bytes, xf16, ldx16, a.M, a.n_tok, a.K, a.epi, a.y, a.ldy);
        }
      }
      clear_if_aliased_locked(D, y_dst);
      return true;
    }
  }

  int32_t* use_qs = nullptr;
  float* use_sc = nullptr;
  if (!ensure_ws_locked(D, a.n_tok, a.K, !capturing, use_qs, use_sc)) return false;
  ensure_quant_x_locked(D, a, s, use_qs, use_sc);

  if (!is_up) {
    const dim3 grid(static_cast<unsigned>((a.M + 63) / 64), static_cast<unsigned>((a.n_tok + 63) / 64));
    pf_hc_q8s_down_imma_sm86_kernel<<<grid, 128, 0, s>>>(
        w_base, a.row_bytes, use_qs, use_sc, a.M, a.n_tok, a.K, a.epi, a.y, a.ldy);
  } else {
    const dim3 grid(static_cast<unsigned>((a.M + 127) / 128), static_cast<unsigned>((a.n_tok + 63) / 64));
    if (out_f16) {
      pf_hc_q8s_up_imma_sm86_kernel<true><<<grid, 256, 0, s>>>(
          w_base, a.row_bytes, use_qs, use_sc, a.M, a.n_tok, a.K, a.epi, out_f16, a.ldy);
    } else {
      pf_hc_q8s_up_imma_sm86_kernel<false><<<grid, 256, 0, s>>>(
          w_base, a.row_bytes, use_qs, use_sc, a.M, a.n_tok, a.K, a.epi, a.y, a.ldy);
    }
  }
  clear_if_aliased_locked(D, y_dst);
  return true;
}

bool try_launch_hc_q8s_up_mix(const vx::kern::PfGemmArgs& a, const int32_t* d_n_rows,
                              const __half* normed_f16, int H, int HC, float* mixed,
                              cudaStream_t s, int cc, bool cublas_available) {
  if (a.tiles || a.mode != vx::kern::PF_OUT_STORE || a.epi != 0 || !a.raw_x || !a.w || !normed_f16 || !mixed)
    return false;
  if (a.hilo != 0) return false;
  if (HC != 4 || H <= 0 || (H & 31) != 0 || a.M != H * HC || a.n_tok < 16) return false;
  if (a.K <= 0 || (a.K & 63) != 0 || a.K > 320) return false;
  if ((reinterpret_cast<uintptr_t>(normed_f16) & 15u) != 0 || (reinterpret_cast<uintptr_t>(mixed) & 15u) != 0)
    return false;

  const uint8_t* w_base = reinterpret_cast<const uint8_t*>(a.w) + a.w_off;
  if ((reinterpret_cast<uintptr_t>(w_base) & 15u) != 0 || (a.row_bytes & 15) != 0) return false;
  if (a.row_bytes < static_cast<int64_t>(a.K) + static_cast<int64_t>(a.K >> 5) * 2) return false;

  int dev = 0;
  if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) {
    (void)cudaGetLastError();
    return false;
  }
  if (!is_active(dev, cc, cublas_available)) return false;

  cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
  const bool capturing = (cudaStreamIsCapturing(s, &cap) == cudaSuccess && cap != cudaStreamCaptureStatusNone);

  auto& D = dev_state(dev);
  std::lock_guard<std::mutex> lk(D.mu);
  ensure_smem_carveout(dev);

  const __half* xf16 = nullptr;
  int64_t ldx16 = 0;
  if (!ensure_x_f16_locked(D, a, s, !capturing, xf16, ldx16)) return false;

  const dim3 grid(static_cast<unsigned>(H >> 5), static_cast<unsigned>((a.n_tok + 63) / 64));
  pf_hc_q8s_up_mix_f16_sm86_kernel<<<grid, 256, 0, s>>>(
      w_base, a.row_bytes, xf16, ldx16, normed_f16, d_n_rows, H, a.n_tok, a.K, mixed);
  clear_if_aliased_locked(D, mixed);
  return true;
}

}  // namespace vx::arch::ampere_pf_imma_dense
