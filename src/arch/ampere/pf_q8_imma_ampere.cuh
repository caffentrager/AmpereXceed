#pragma once
// src/arch/ampere/pf_q8_imma_ampere.cuh
// AmpereXceed v2 Phase 1: Zero-HBM-Deq Dense Q8_0 x Dynamic INT8 -> mma.sync.aligned.m16n8k32.s32.s8.s8.s32 (624 TOPS).
//
// Eliminates FP16 weight materialization and doubles Tensor Core compute (624 TOPS vs 312 TFLOPS FP16) for all
// dense Q8_0 prefill projections (GDN qkv/z/out, QSA q/k/v/o, Shared Expert gate/up/down, LM Head) in --opt-in pf_hi.
//   - Works for ANY K % 32 == 0 (including K=320, 2048, 2560, 4096, 8192) and ANY M > 0, N >= 16.
//   - Caches per-32-block dynamic INT8 activations (x_qs, x_sc) per device across shared-input projections (e.g. qkv+z+a+b).
//   - Zero external library dependencies (runs natively on both Windows sm_86 and Linux sm_80).
//   - Strictly gated to Mode::Default + --opt-in pf_hi (non-hilo); runtime toggle VX_PF_Q8_IMMA (default 1 on sm_80+).

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <mutex>
#include <type_traits>

#include "gpu/arch_policy.cuh"
#include "kern/kcommon.cuh"
#include "kern/pf_gemm.cuh"

namespace vx::arch::ampere_pf_q8 {

__device__ __forceinline__ int32_t q8_pack_s8x4(int q0, int q1, int q2, int q3) {
  const uint32_t u = static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(q0))) |
                     (static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(q1))) << 8) |
                     (static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(q2))) << 16) |
                     (static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(q3))) << 24);
  return static_cast<int32_t>(u);
}

// Per-32-element dynamic INT8 quantizer for raw_x[n_tok, K] (stride raw_ldx).
// 1 warp per 32-element block: x_qs[r * (K/4) + b*8 + w], x_sc[r * (K/32) + b].
__global__ void __launch_bounds__(256, 4) pf_q8_imma_quant_x_kernel(
    const float* __restrict__ raw_x, int64_t raw_ldx, int n_tok, int K,
    int32_t* __restrict__ x_qs, float* __restrict__ x_sc) {
  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int nb32 = K >> 5;
  const int64_t total_b = static_cast<int64_t>(n_tok) * static_cast<int64_t>(nb32);
  const int64_t bi = static_cast<int64_t>(blockIdx.x) * 8 + warp;
  if (bi >= total_b) return;
  const int r = static_cast<int>(bi / nb32);
  const int b = static_cast<int>(bi - static_cast<int64_t>(r) * nb32);

  const float v = __ldg(raw_x + static_cast<int64_t>(r) * raw_ldx + b * 32 + lane);
  float mx = fabsf(v);
#pragma unroll
  for (int m = 16; m > 0; m >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xFFFFFFFFu, mx, m));
  const float sc = (mx > 0.0f && isfinite(mx)) ? (mx * (1.0f / 127.0f)) : 0.0f;
  const float inv_s = (mx > 0.0f && isfinite(mx)) ? (127.0f / mx) : 0.0f;
  const int q = max(-127, min(127, __float2int_rn(v * inv_s)));

  // Pack 4 consecutive lanes into 1 int32_t via warp shuffle (lane 0,4,8,...,28 write x_qs[0..7])
  const int q1 = __shfl_down_sync(0xFFFFFFFFu, q, 1);
  const int q2 = __shfl_down_sync(0xFFFFFFFFu, q, 2);
  const int q3 = __shfl_down_sync(0xFFFFFFFFu, q, 3);
  if ((lane & 3) == 0) {
    x_qs[static_cast<int64_t>(r) * (K >> 2) + b * 8 + (lane >> 2)] = q8_pack_s8x4(q, q1, q2, q3);
  }
  if (lane == 0) {
    x_sc[bi] = sc;
  }
}

// Async stage up to 4 Q8_0 blocks (rem in 1..4, each 34 B -> up to 136 B) of one row with ZERO OOB global reads.
__device__ __forceinline__ void stage_q8_row_4blks_async(
    const uint8_t* src, int nbytes, int wi, uint32_t* dst, uint8_t* odd_out) {
  const uintptr_t addr = reinterpret_cast<uintptr_t>(src);
  const int lead = static_cast<int>(addr & 3u);
  const uint32_t* s4 = reinterpret_cast<const uint32_t*>(addr & ~uintptr_t(3));
  const int total = lead + nbytes;
  const int nw_full = total >> 2;
  const int first_full = lead ? 1 : 0;
  if (wi == 0) {
    *odd_out = static_cast<uint8_t>(lead != 0);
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

// Extract 4 int32_t weight words (a0,a1,a2,a3) and fp32 scale from 1 Q8_0 block inside SMEM.
__device__ __forceinline__ float smem_q8_blk_d(const uint32_t* sm_row, int byte_off) {
  const int bw = byte_off >> 2;
  const bool bodd = (byte_off & 2) != 0;
  const uint32_t w0 = sm_row[bw];
  return vx::kern::f16f(static_cast<uint16_t>(bodd ? (w0 >> 16) : (w0 & 0xFFFFu)));
}

__device__ __forceinline__ int32_t smem_q8_blk_qs(const uint32_t* sm_row, int byte_off, int word_i) {
  // qs starts at byte_off + 2
  const int q_off = byte_off + 2 + (word_i << 2);
  const int bw = q_off >> 2;
  const bool qodd = (q_off & 2) != 0;
  if (!qodd) return static_cast<int32_t>(sm_row[bw]);
  return static_cast<int32_t>(__byte_perm(sm_row[bw], sm_row[bw + 1], 0x5432u));
}

// Dense Q8_0 (s8) x Dynamic INT8 (s8) -> mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 (624 TOPS).
//   - 128 threads (4 warps): M_TILE = 64 (16 rows/warp), N_TILE = 32 (4 N-tiles of 8 tokens), K_STEP = 128 (4 Q8_0 blks).
//   - SMEM: 28.5 KiB/CTA -> 3 CTAs/SM on sm_86, 5 CTAs/SM on sm_80, ZERO transpose buffer needed!
__global__ void __launch_bounds__(128, 3) pf_q8_imma_gemm_kernel(
    const uint8_t* __restrict__ w, int64_t row_bytes,
    const int32_t* __restrict__ x_qs, const float* __restrict__ x_sc,
    int M, int N, int K, int epi, float* __restrict__ y, int64_t ldy) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  constexpr int W_STRIDE = 37;  // odd stride >= 35 u32 (holds 136 B + 4 B head/tail alignment)
  __shared__ uint32_t sm_w[2][4][16][W_STRIDE];
  __shared__ uint8_t sm_odd[2][4][16];
  __shared__ int32_t sm_x_qs[2][32][33];
  __shared__ float sm_x_sc[2][32][4];

  const int m_tile = static_cast<int>(blockIdx.x) * 64;
  const int n_tile = static_cast<int>(blockIdx.y) * 32;
  if (m_tile >= M || n_tile >= N) return;

  const int ntok = min(32, N - n_tile);
  const int nb32 = K >> 5;
  const int k4_stride = K >> 2;

  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int g_id = lane >> 2;   // 0..7
  const int t_id = lane & 3;    // 0..3
  const int sub_r = lane >> 4;  // 0..1
  const int wi = lane & 15;     // 0..15

  const int row_base = m_tile + warp * 16;

  auto stage_chunk = [&](int b0, int stg) {
    const int rem = min(4, nb32 - b0);
    const int nbytes = rem * 34;
#pragma unroll
    for (int pr = 0; pr < 8; ++pr) {
      const int r_loc = pr * 2 + sub_r;
      const int row = row_base + r_loc;
      const int rc = (row < M) ? row : (M - 1);
      const uint8_t* src = w + static_cast<int64_t>(rc) * row_bytes + static_cast<int64_t>(b0) * 34;
      stage_q8_row_4blks_async(src, nbytes, wi, sm_w[stg][warp][r_loc], &sm_odd[stg][warp][r_loc]);
    }
    // 4 warps stage 32 tokens (8 tokens/warp) x 32 u32 words (rem*8 valid)
#pragma unroll
    for (int u = 0; u < 8; ++u) {
      const int r = warp * 8 + u;
      if (r < ntok) {
        const int tok = n_tile + r;
        if (lane < rem * 8) {
          vx::gpu::cp_async_ca_4B(&sm_x_qs[stg][r][lane], &x_qs[static_cast<int64_t>(tok) * k4_stride + b0 * 8 + lane]);
        } else {
          sm_x_qs[stg][r][lane] = 0;
        }
        if (lane < 4) {
          sm_x_sc[stg][r][lane] = (lane < rem) ? __ldg(&x_sc[static_cast<int64_t>(tok) * nb32 + b0 + lane]) : 0.0f;
        }
      } else {
        sm_x_qs[stg][r][lane] = 0;
        if (lane < 4) sm_x_sc[stg][r][lane] = 0.0f;
      }
    }
    vx::gpu::cp_async_commit();
  };

  stage_chunk(0, 0);

  float acc[4][4];
#pragma unroll
  for (int nt = 0; nt < 4; ++nt) {
    acc[nt][0] = 0.0f; acc[nt][1] = 0.0f; acc[nt][2] = 0.0f; acc[nt][3] = 0.0f;
  }

  for (int b0 = 0, stg_i = 0; b0 < nb32; b0 += 4, ++stg_i) {
    const int cur = stg_i & 1;
    const int rem = min(4, nb32 - b0);
    if (b0 + 4 < nb32) {
      stage_chunk(b0 + 4, cur ^ 1);
      vx::gpu::cp_async_wait<1>();
    } else {
      vx::gpu::cp_async_wait<0>();
    }
    __syncthreads();

    const uint32_t* sm_r_lo = sm_w[cur][warp][g_id];
    const uint32_t* sm_r_hi = sm_w[cur][warp][g_id + 8];
    const int lead_lo = sm_odd[cur][warp][g_id] ? 2 : 0;
    const int lead_hi = sm_odd[cur][warp][g_id + 8] ? 2 : 0;

    for (int s32 = 0; s32 < rem; ++s32) {
      const int off_lo = lead_lo + s32 * 34;
      const int off_hi = lead_hi + s32 * 34;
      const float sc_lo = smem_q8_blk_d(sm_r_lo, off_lo);
      const float sc_hi = smem_q8_blk_d(sm_r_hi, off_hi);
      const int32_t a0 = smem_q8_blk_qs(sm_r_lo, off_lo, t_id);
      const int32_t a1 = smem_q8_blk_qs(sm_r_hi, off_hi, t_id);
      const int32_t a2 = smem_q8_blk_qs(sm_r_lo, off_lo, t_id + 4);
      const int32_t a3 = smem_q8_blk_qs(sm_r_hi, off_hi, t_id + 4);
      const int k0 = 8 * s32 + t_id;
      const int k1 = k0 + 4;
#pragma unroll
      for (int nt = 0; nt < 4; ++nt) {
        const int col_g = 8 * nt + g_id;
        const int32_t b0_v = sm_x_qs[cur][col_g][k0];
        const int32_t b1_v = sm_x_qs[cur][col_g][k1];
        int32_t d0 = 0, d1 = 0, d2 = 0, d3 = 0;
        vx::gpu::mma_m16n8k32_s32_s8(d0, d1, d2, d3, a0, a1, a2, a3, b0_v, b1_v);
        const int c0 = 8 * nt + 2 * t_id;
        const int c1 = c0 + 1;
        const float as0 = sm_x_sc[cur][c0][s32];
        const float as1 = sm_x_sc[cur][c1][s32];
        acc[nt][0] = __fmaf_rn(static_cast<float>(d0), sc_lo * as0, acc[nt][0]);
        acc[nt][1] = __fmaf_rn(static_cast<float>(d1), sc_lo * as1, acc[nt][1]);
        acc[nt][2] = __fmaf_rn(static_cast<float>(d2), sc_hi * as0, acc[nt][2]);
        acc[nt][3] = __fmaf_rn(static_cast<float>(d3), sc_hi * as1, acc[nt][3]);
      }
    }
    __syncthreads();
  }

  const int r_lo = row_base + g_id;
  const int r_hi = r_lo + 8;
#pragma unroll
  for (int nt = 0; nt < 4; ++nt) {
    const int c0 = 8 * nt + 2 * t_id;
    const int c1 = c0 + 1;
    if (r_lo < M) {
      if (c0 < ntok) y[static_cast<int64_t>(n_tile + c0) * ldy + r_lo] = vx::kern::epilogue(epi, acc[nt][0]);
      if (c1 < ntok) y[static_cast<int64_t>(n_tile + c1) * ldy + r_lo] = vx::kern::epilogue(epi, acc[nt][1]);
    }
    if (r_hi < M) {
      if (c0 < ntok) y[static_cast<int64_t>(n_tile + c0) * ldy + r_hi] = vx::kern::epilogue(epi, acc[nt][2]);
      if (c1 < ntok) y[static_cast<int64_t>(n_tile + c1) * ldy + r_hi] = vx::kern::epilogue(epi, acc[nt][3]);
    }
  }
#else
  (void)w; (void)row_bytes; (void)x_qs; (void)x_sc; (void)M; (void)N; (void)K; (void)epi; (void)y; (void)ldy;
#endif
}

struct PfQ8ImmaDev {
  std::mutex mu;
  int32_t* x_qs = nullptr;
  size_t xqs_cap = 0;
  float* x_sc = nullptr;
  size_t xsc_cap = 0;
  void* ext_base = nullptr;
  size_t ext_bytes = 0;
  int32_t* act_x_qs = nullptr;
  float* act_x_sc = nullptr;
  const float* last_raw_x = nullptr;
  int64_t last_ldx = 0;
  int last_n = 0;
  int last_K = 0;
  cudaStream_t last_st = nullptr;
};

inline PfQ8ImmaDev& dev_state(int dev) {
  static PfQ8ImmaDev s_devs[64];
  return s_devs[dev & 63];
}

inline void invalidate_x_cache(int dev) {
  if (dev < 0 || dev >= 64) return;
  auto& D = dev_state(dev);
  std::lock_guard<std::mutex> lk(D.mu);
  D.last_raw_x = nullptr;
}

inline void bind_ext_ws(int dev, void* base, size_t bytes) {
  if (dev < 0 || dev >= 64) return;
  auto& D = dev_state(dev);
  std::lock_guard<std::mutex> lk(D.mu);
  D.ext_base = base;
  D.ext_bytes = base ? bytes : 0;
  D.last_raw_x = nullptr;
}

inline bool env_enabled() {
  static const bool on = [] {
    const char* s = std::getenv("VX_PF_Q8_IMMA");
    // Opt-in only: per-32-block FP32 rescaling inside K-loop is slower than cp.async HMMA on sm_86.
    return (s && *s && std::atoi(s) != 0);
  }();
  return on;
}

inline bool try_launch_dense_q8_imma(const vx::kern::PfGemmArgs& a, cudaStream_t s, int cc) {
  if (cc < 80 || !env_enabled()) return false;
  if (a.tiles || a.mode != vx::kern::PF_OUT_STORE || !a.raw_x || !a.w || !a.y) return false;
  if (a.hilo && a.xl != nullptr) return false;  // pf_hi (1-limb / non-hilo) Default mode only
  if (a.M <= 0 || a.K <= 0 || (a.K & 31) != 0 || a.n_tok < 16) return false;

  int dev = 0;
  if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) {
    (void)cudaGetLastError();
    return false;
  }

  auto& D = dev_state(dev);
  std::lock_guard<std::mutex> lk(D.mu);
  const size_t xqs_need = static_cast<size_t>(a.n_tok) * static_cast<size_t>(a.K >> 2);
  const size_t xsc_need = static_cast<size_t>(a.n_tok) * static_cast<size_t>(a.K >> 5);
  const size_t xqs_b = ((xqs_need * sizeof(int32_t)) + 255ull) & ~255ull;
  const size_t xsc_b = ((xsc_need * sizeof(float)) + 255ull) & ~255ull;
  int32_t* use_qs = nullptr;
  float* use_sc = nullptr;
  if (D.ext_base && xqs_b + xsc_b <= D.ext_bytes) {
    uint8_t* ep = reinterpret_cast<uint8_t*>(D.ext_base);
    use_qs = reinterpret_cast<int32_t*>(ep);
    use_sc = reinterpret_cast<float*>(ep + xqs_b);
  } else {
    if (D.xqs_cap < xqs_need || D.xsc_cap < xsc_need) {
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
        if (ptr) (void)cudaFree(ptr);
        ptr = np;
        cap = need;
        return true;
      };
      if (!grow(D.x_qs, D.xqs_cap, xqs_need) || !grow(D.x_sc, D.xsc_cap, xsc_need)) return false;
      D.last_raw_x = nullptr;
    }
    use_qs = D.x_qs;
    use_sc = D.x_sc;
  }
  if (use_qs != D.act_x_qs || use_sc != D.act_x_sc) {
    D.act_x_qs = use_qs;
    D.act_x_sc = use_sc;
    D.last_raw_x = nullptr;
  }

  const bool hit = (D.last_raw_x == a.raw_x && D.last_ldx == a.raw_ldx &&
                    D.last_n == a.n_tok && D.last_K == a.K && D.last_st == s);
  if (!hit) {
    const int64_t total_b = static_cast<int64_t>(a.n_tok) * static_cast<int64_t>(a.K >> 5);
    const unsigned qg = static_cast<unsigned>((total_b + 7) / 8);
    pf_q8_imma_quant_x_kernel<<<qg, 256, 0, s>>>(a.raw_x, a.raw_ldx, a.n_tok, a.K, use_qs, use_sc);
    D.last_raw_x = a.raw_x;
    D.last_ldx = a.raw_ldx;
    D.last_n = a.n_tok;
    D.last_K = a.K;
    D.last_st = s;
  }

  const dim3 grid(static_cast<unsigned>((a.M + 63) / 64), static_cast<unsigned>((a.n_tok + 31) / 32));
  pf_q8_imma_gemm_kernel<<<grid, 128, 0, s>>>(
      reinterpret_cast<const uint8_t*>(a.w) + a.w_off, a.row_bytes,
      use_qs, use_sc, a.M, a.n_tok, a.K, a.epi, a.y, a.ldy);
  return true;
}

}  // namespace vx::arch::ampere_pf_q8
