#pragma once
// S4 tensor-core indexer for prefill rows: reproduces the QSA top-block
// selection of S1 (qsa_scores_kernel + qsa_select_kernel) without the N^2 score matrix and with the same ids.
//   1. q16 / p16: the indexer queries and pooled block keys as fp16, with their norms rounded up.
//   2. SAMPLE: tensor-core scores of every 16th block -> per row T_lo = the 56th largest lower bound.
//   3. MAIN: tensor-core scores of every block; a block whose upper bound reaches T_lo is a candidate (block, lo, hi),
//      appended to the row's list (the score matrix never reaches memory).
//   4. SELECT: tau_lo / tau_hi = the 512th largest lo / hi among the candidates; lo > tau_hi is surely in, the
//      ambiguous rest (hi >= tau_lo) is rescored with S1's exact fp32 arithmetic and the S1 rule (score descending,
//      block ascending) fills the remaining places; tokens in ascending order as S1 writes them.
//   5. A row the certificate cannot cover (fewer than 512 candidates with lo >= T_lo, list or ambiguity over capacity,
//      fp16 range) takes S1's exact way: full exact scores (pf_qsa_scores_kernel) and S1's radix select.
// Certified error bound (VoltaXceed, MIT, and Strata lineage, commit 8183c6b6, MIT (c) 2026 Niko1221
// and the Strata contributors): |A_tc - A| <= eps = C ||p|| qn + ABS (qn + 4 ||p||) with
// A = sum_h relu(q_h . p), qn = sum_h ||q_h||, C = 1.125 x 2^-10, ABS = 2^-21 - fp16 rounding of q and p and any fp32
// summation order inside it; the margin (>= 2^-10 relative) is far above the rounding of S1's final division.
#include "kern/pf_ops.cuh"

namespace vx::kern {

inline constexpr int kIdxCap = 2048;     // candidates per row (fits <= 44 KB static SMEM -> 2 CTAs/SM)
inline constexpr int kIdxAmb = 1024;     // ambiguous blocks per row
inline constexpr int kIdxStride = 16;    // sample stride
inline constexpr int kIdxRank = 56;      // T_lo = the 56th largest sampled lo (expected rank 512 / 16 = 32 + 4 sigma)
inline constexpr float kIdxC = 0x1.2p-10f, kIdxAbs = 0x1p-21f;

__host__ __device__ __forceinline__ int idx_eff_rank(int top_k) {
  if (top_k < 512) {
    const int exp_s = (top_k + kIdxStride - 1) / kIdxStride;
    return exp_s + 18 > 16 ? exp_s + 18 : 16;
  }
  return kIdxRank;
}

// fp16 pooled keys per (request state slot, QSA layer): [max_blocks][128] + norms
struct IdxStore {
  __half* p16 = nullptr;
  float* pn = nullptr;
  int64_t max_blocks = 0;
  int n_qsa = 12;
};
__device__ __forceinline__ int64_t idx_base(const IdxStore& s, int state, int ql) {
  return (static_cast<int64_t>(state) * s.n_qsa + ql) * s.max_blocks;
}
__device__ __forceinline__ uint32_t idx_key(float f) {  // larger float -> larger key
  const uint32_t b = __float_as_uint(f);
  return (b & 0x80000000u) ? ~b : (b | 0x80000000u);
}
__device__ __forceinline__ float idx_unkey(uint32_t k) { return __uint_as_float((k & 0x80000000u) ? (k & 0x7fffffffu) : ~k); }
__device__ __forceinline__ unsigned idx_range(float x) { return fabsf(x) <= 65504.0f ? 0u : 1u; }

// Exclusive scan over a CTA of NT threads; total out (2 syncs)
template <int NT>
__device__ __forceinline__ int idx_cta_scan(int v, int* s_warp, int& total) {
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
  int x = v;
#pragma unroll
  for (int o = 1; o < 32; o <<= 1) {
    const int y = __shfl_up_sync(0xffffffffu, x, o);
    if (lane >= o) x += y;
  }
  if (lane == 31) s_warp[warp] = x;
  __syncthreads();
  if (warp == 0) {
    const int w = lane < NT / 32 ? s_warp[lane] : 0;
    int z = w;
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
      const int y = __shfl_up_sync(0xffffffffu, z, o);
      if (lane >= o) z += y;
    }
    if (lane < NT / 32) s_warp[lane] = z - w;
    if (lane == 31) s_warp[32] = z;
  }
  __syncthreads();
  const int r = s_warp[warp] + x - v;
  total = s_warp[32];
  __syncthreads();
  return r;
}

// Warp-aggregated shared histogram increment: 1 atomic per distinct bin in the active warp (guarded for sm_61)
__device__ __forceinline__ void idx_hadd(int* hist, int bin) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
  const unsigned act = __activemask();
  const unsigned grp = __match_any_sync(act, bin);
  if (static_cast<int>(threadIdx.x & 31) == __ffs(grp) - 1) atomicAdd(hist + bin, __popc(grp));
#else
  atomicAdd(hist + bin, 1);
#endif
}

// Warp-parallel radix digit finder (8 bins/lane, descending 255 -> 0): writes {digit, new_above} to out[0..1]
__device__ __forceinline__ void idx_radix_digit(const int* hist, int k, int above, int* out) {
  const int lane = threadIdx.x & 31;
  int v[8], sum = 0;
#pragma unroll
  for (int j = 0; j < 8; ++j) {
    v[j] = hist[255 - (lane * 8 + j)];
    sum += v[j];
  }
  int incl = sum;
#pragma unroll
  for (int o = 1; o < 32; o <<= 1) {
    const int y = __shfl_up_sync(0xffffffffu, incl, o);
    if (lane >= o) incl += y;
  }
  int cum = above + incl - sum, digit = -1, cabove = 0;
#pragma unroll
  for (int j = 0; j < 8; ++j) {
    if (digit < 0 && cum + v[j] >= k) {
      digit = 255 - (lane * 8 + j);
      cabove = cum;
    }
    cum += v[j];
  }
  const unsigned hit = __ballot_sync(0xffffffffu, digit >= 0);
  const int total = __shfl_sync(0xffffffffu, incl, 31);
  const int src = hit ? __ffs(hit) - 1 : 0;
  const int d = __shfl_sync(0xffffffffu, digit, src);
  const int ca = __shfl_sync(0xffffffffu, cabove, src);
  if (lane == 0) {
    const bool bottom = !hit || d == 0;
    out[0] = bottom ? 0 : d;
    out[1] = bottom ? (above + total - hist[0]) : ca;
  }
}

__device__ __forceinline__ void idx_prefetch_row(const float* p) {
  const char* c = reinterpret_cast<const char*>(p);
#pragma unroll
  for (int o = 0; o < 512; o += 32) asm volatile("prefetch.global.L2 [%0];" :: "l"(c + o));
}

// blocks [b0, b1) of request `req` -> p16 / pn; one warp per block. flag |= 1 when a value leaves the fp16 range.
__global__ void __launch_bounds__(256) pf_idx_p16_kernel(const RequestSlot* slots, int req, Pools p, int ql, int b0, int b1, Dims d,
                                                         IdxStore st, unsigned* flag) {
  const int lane = threadIdx.x & 31;
  const int b = b0 + (blockIdx.x * blockDim.x + threadIdx.x) / 32;
  if (b >= b1) return;
  const RequestSlot rs = slots[req];
  const int per_page = d.page / d.ix_ratio;
  const int page_id = page_of(p.block_table[rs.kv_table + ql * d.max_pages + (b * d.ix_ratio) / d.page]);
  const float4 v = *reinterpret_cast<const float4*>(p.pooled + ((static_cast<int64_t>(ql) * p.n_pages_total + page_id) * per_page + b % per_page) * d.ix_dim + 4 * lane);
  const unsigned fl = idx_range(v.x) | idx_range(v.y) | idx_range(v.z) | idx_range(v.w);
  const __half2 h0 = __floats2half2_rn(v.x, v.y), h1 = __floats2half2_rn(v.z, v.w);
  const int64_t o = idx_base(st, rs.state, ql) + b;
  reinterpret_cast<uint2*>(st.p16 + o * 128)[lane] = make_uint2(*reinterpret_cast<const uint32_t*>(&h0), *reinterpret_cast<const uint32_t*>(&h1));
  float ss = v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w;
  ss = group_sum<32>(ss);
  if (lane == 0) st.pn[o] = sqrtf(ss) * (1.0f + 0x1p-15f);
  if (__any_sync(0xffffffffu, fl != 0u) && lane == 0) atomicOr(flag, 1u);
}
// the rows' indexer queries -> q16 [r][4][128] + qn[r] = sum of the head norms (rounded up); one block of 128 per row
__global__ void __launch_bounds__(128) pf_idx_q16_kernel(const float* iq, int n, Dims d, __half* q16, float* qn, unsigned* flag) {
  __shared__ float s_n[4];
  const int r = blockIdx.x, t = threadIdx.x, lane = t & 31;
  if (r >= n) return;
  const float4 v = reinterpret_cast<const float4*>(iq + static_cast<int64_t>(r) * d.ix_heads * d.ix_dim)[t];
  const unsigned fl = idx_range(v.x) | idx_range(v.y) | idx_range(v.z) | idx_range(v.w);
  if (fl) atomicOr(flag, fl);
  __half2* o = reinterpret_cast<__half2*>(q16 + static_cast<int64_t>(r) * 512 + t * 4);
  o[0] = __floats2half2_rn(v.x, v.y);
  o[1] = __floats2half2_rn(v.z, v.w);
  float ss = v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w;
  ss = group_sum<32>(ss);
  if (lane == 0) s_n[t >> 5] = sqrtf(ss);
  __syncthreads();
  if (t == 0) qn[r] = (((s_n[0] + s_n[1]) + s_n[2]) + s_n[3]) * (1.0f + 0x1p-14f);
}

// Tensor-core block scores of a row block. CTA = 8 warps x 8 query rows = 64 rows; a warp's A operand (8 rows x 4 heads
// = 32 A rows, quad pair q = rows 2q, 2q + 1) stays in registers; the CTA strides block tiles of 32 (4 n-blocks of 8).
// SAMPLE: tile column c is block 16 (32 t + c) -> samp[r][32 t + c] = lo.  MAIN: block 32 t + c; hi >= tlo[r] -> candidate.
template <bool SAMPLE>
__global__ void __launch_bounds__(256) pf_idx_gemm_kernel(const Row* rows, int R, const RequestSlot* slots, int ql, IdxStore st,
                                                          const __half* q16, const float* qn, const float* tlo, float* samp,
                                                          int samp_stride, int32_t* cnt, int2* cand, int nb_tiles) {
  const int tid = static_cast<int>(threadIdx.x);
  const int lane = tid & 31, warp = tid >> 5;
  const int cta_r0 = static_cast<int>(blockIdx.x) * 64;
  if (cta_r0 >= R) return;
  const int r0 = cta_r0 + warp * 8;
  const bool warp_active = (r0 < R);
  const int req = rows[min(r0, R - 1)].req;
  const RequestSlot rs = slots[req];
  const int64_t base = idx_base(st, rs.state, ql);
  int nb_max = 0;  // largest block count of the warp's rows
  if (warp_active) {
    for (int k = 0; k < 8; ++k)
      if (r0 + k < R) nb_max = max(nb_max, (rows[r0 + k].pos + 1) / 4);
  }
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  // Native Ampere m16n8k16 path with cooperative SMEM p16[32][136] staging (8x fewer global p16 loads across 8 warps,
  // stride 136 halves = 17x16B -> 16B cp.async aligned & 0-bank-conflict LDS for (gid 0..7, tid4 0..3)!).
  __shared__ __align__(16) __half s_p16[32][136];
  __shared__ float s_pn[32];
  __shared__ int s_cta_nb_max;
  __shared__ int s_same_req;
  if (tid == 0) {
    const int r_end = min(cta_r0 + 64, R);
    const int req0 = rows[cta_r0].req;
    int mx = 0;
    int same = 1;
    for (int rr = cta_r0; rr < r_end; ++rr) {
      if (rows[rr].req != req0) same = 0;
      mx = max(mx, (rows[rr].pos + 1) / 4);
    }
    s_cta_nb_max = mx;
    s_same_req = same;
  }
  __syncthreads();
  const int cta_nb_max = s_cta_nb_max;
  const bool use_smem_b = (s_same_req != 0);
  const int64_t cta_base = idx_base(st, slots[rows[cta_r0].req].state, ql);

  const int gid = lane >> 2, tid4 = lane & 3;
  const int h_lo = gid >> 2, h_hi = h_lo + 2;
  uint32_t A[2][8][4];
#pragma unroll
  for (int mg = 0; mg < 2; ++mg) {
    const int rq_a = r0 + 4 * mg + (gid & 3);
    const bool ok = warp_active && (rq_a < R);
    const __half* p_lo = q16 + (static_cast<int64_t>(ok ? rq_a : 0) * 4 + h_lo) * 128;
    const __half* p_hi = q16 + (static_cast<int64_t>(ok ? rq_a : 0) * 4 + h_hi) * 128;
#pragma unroll
    for (int k16 = 0; k16 < 8; ++k16) {
      const int c0_k = 16 * k16 + 2 * tid4;
      A[mg][k16][0] = ok ? __ldg(reinterpret_cast<const uint32_t*>(p_lo + c0_k)) : 0u;
      A[mg][k16][1] = ok ? __ldg(reinterpret_cast<const uint32_t*>(p_hi + c0_k)) : 0u;
      A[mg][k16][2] = ok ? __ldg(reinterpret_cast<const uint32_t*>(p_lo + c0_k + 8)) : 0u;
      A[mg][k16][3] = ok ? __ldg(reinterpret_cast<const uint32_t*>(p_hi + c0_k + 8)) : 0u;
    }
  }
  int rq_m[2], nb_rq[2];
  bool rq_ok[2];
  float alpha[2], beta[2], t_r[2];
#pragma unroll
  for (int mg = 0; mg < 2; ++mg) {
    rq_m[mg] = r0 + 4 * mg + (gid & 3);
    rq_ok[mg] = warp_active && (gid < 4) && (rq_m[mg] < R);
    nb_rq[mg] = rq_ok[mg] ? (rows[rq_m[mg]].pos + 1) / 4 : 0;
    const float qn_r = rq_ok[mg] ? qn[rq_m[mg]] : 0.f;
    t_r[mg] = (!SAMPLE && rq_ok[mg]) ? tlo[rq_m[mg]] : 0.f;
    alpha[mg] = __fmaf_ru(kIdxC, qn_r, 4.0f * kIdxAbs);
    beta[mg] = __fmul_ru(kIdxAbs, qn_r);
  }
  for (int t = blockIdx.y; t < nb_tiles; t += gridDim.y) {
    const int c0 = t * 32;
    if ((SAMPLE ? c0 * kIdxStride : c0) >= cta_nb_max) break;
    if (use_smem_b) {
      // Cooperatively stage 32 blocks x 128 halves = 512 uint4 via 2 cp.async.cg.16B / thread (all 8 warps share!)
#pragma unroll
      for (int u = 0; u < 2; ++u) {
        const int idx = tid + u * 256;  // 0..511
        const int br = idx >> 4;        // 0..31
        const int bc = idx & 15;        // 0..15 (16 x 8 halves = 128 halves)
        const int blk = SAMPLE ? (c0 + br) * kIdxStride : (c0 + br);
        const bool ok = (blk < cta_nb_max);
        const uint4* src = ok ? (reinterpret_cast<const uint4*>(st.p16 + (cta_base + blk) * 128) + bc)
                              : reinterpret_cast<const uint4*>(st.p16);
        vx::gpu::cp_async_cg_16B_pred(reinterpret_cast<uint4*>(s_p16[br]) + bc, src, ok);
      }
      if (tid < 32) {
        const int blk = SAMPLE ? (c0 + tid) * kIdxStride : (c0 + tid);
        s_pn[tid] = (blk < cta_nb_max) ? __ldg(st.pn + cta_base + blk) : 0.f;
      }
      vx::gpu::cp_async_commit();
      vx::gpu::cp_async_wait<0>();
      __syncthreads();
    }
    if (warp_active && (SAMPLE ? c0 * kIdxStride : c0) < nb_max) {
      float acc[2][4][4];
#pragma unroll
      for (int mg = 0; mg < 2; ++mg)
#pragma unroll
        for (int nb = 0; nb < 4; ++nb)
#pragma unroll
          for (int e = 0; e < 4; ++e) acc[mg][nb][e] = 0.f;
      if (use_smem_b) {
#pragma unroll
        for (int k16 = 0; k16 < 8; ++k16) {
          const int c0_k = 16 * k16 + 2 * tid4;
#pragma unroll
          for (int nb = 0; nb < 4; ++nb) {
            const __half* sr = s_p16[8 * nb + gid];
            const uint32_t b0 = *reinterpret_cast<const uint32_t*>(sr + c0_k);
            const uint32_t b1 = *reinterpret_cast<const uint32_t*>(sr + c0_k + 8);
#pragma unroll
            for (int mg = 0; mg < 2; ++mg) {
              asm volatile(
                  "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                  "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                  : "+f"(acc[mg][nb][0]), "+f"(acc[mg][nb][1]), "+f"(acc[mg][nb][2]), "+f"(acc[mg][nb][3])
                  : "r"(A[mg][k16][0]), "r"(A[mg][k16][1]), "r"(A[mg][k16][2]), "r"(A[mg][k16][3]),
                    "r"(b0), "r"(b1));
            }
          }
        }
      } else {
        const __half* bp[4];
        bool bv[4];
#pragma unroll
        for (int nb = 0; nb < 4; ++nb) {
          const int c = c0 + 8 * nb + gid;
          const int blk = SAMPLE ? c * kIdxStride : c;
          bv[nb] = blk < nb_max;
          bp[nb] = st.p16 + (base + (bv[nb] ? blk : 0)) * 128;
        }
#pragma unroll
        for (int k16 = 0; k16 < 8; ++k16) {
          const int c0_k = 16 * k16 + 2 * tid4;
#pragma unroll
          for (int nb = 0; nb < 4; ++nb) {
            const uint32_t b0 = bv[nb] ? __ldg(reinterpret_cast<const uint32_t*>(bp[nb] + c0_k)) : 0u;
            const uint32_t b1 = bv[nb] ? __ldg(reinterpret_cast<const uint32_t*>(bp[nb] + c0_k + 8)) : 0u;
#pragma unroll
            for (int mg = 0; mg < 2; ++mg) {
              asm volatile(
                  "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                  "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                  : "+f"(acc[mg][nb][0]), "+f"(acc[mg][nb][1]), "+f"(acc[mg][nb][2]), "+f"(acc[mg][nb][3])
                  : "r"(A[mg][k16][0]), "r"(A[mg][k16][1]), "r"(A[mg][k16][2]), "r"(A[mg][k16][3]),
                    "r"(b0), "r"(b1));
            }
          }
        }
      }
      auto emit_col = [&](int mg, int c, int c_loc, float part) {
        const int blk = SAMPLE ? c * kIdxStride : c;
        if (!rq_ok[mg] || blk >= nb_rq[mg]) return;
        const float pn = use_smem_b ? s_pn[c_loc] : st.pn[base + blk];
        const float eps = __fmaf_ru(pn, alpha[mg], beta[mg]);
        if (SAMPLE) {
          if (c < samp_stride) samp[static_cast<int64_t>(rq_m[mg]) * samp_stride + c] = __fsub_rn(part, eps);
        } else if (__fadd_rn(part, eps) >= t_r[mg]) {
          const int s = atomicAdd(cnt + rq_m[mg], 1);
          if (s < kIdxCap)
            cand[static_cast<int64_t>(rq_m[mg]) * kIdxCap + s] = make_int2(blk, __float_as_int(part));
        }
      };
#pragma unroll
      for (int mg = 0; mg < 2; ++mg) {
#pragma unroll
        for (int nb = 0; nb < 4; ++nb) {
          float p0 = fmaxf(0.f, acc[mg][nb][0]) + fmaxf(0.f, acc[mg][nb][2]);
          float p1 = fmaxf(0.f, acc[mg][nb][1]) + fmaxf(0.f, acc[mg][nb][3]);
          p0 += __shfl_xor_sync(0xffffffffu, p0, 16);
          p1 += __shfl_xor_sync(0xffffffffu, p1, 16);
          if (gid < 4) {
            const int c_loc = 8 * nb + 2 * tid4;
            const int c_col = c0 + c_loc;
            emit_col(mg, c_col, c_loc, p0);
            emit_col(mg, c_col + 1, c_loc + 1, p1);
          }
        }
      }
    }
    if (use_smem_b) __syncthreads();
  }
#else
  if (!warp_active) return;
  const int q = (lane >> 2) & 3, j = (lane & 3) + 4 * (lane >> 4);
  // A: this lane's row = query r0 + 2q + (j >> 2), head j & 3; 128 halves = 64 registers
  const int ra = r0 + 2 * q + (j >> 2);
  uint32_t A[64];
  {
    const uint4* src = reinterpret_cast<const uint4*>(q16 + (static_cast<int64_t>(min(ra, R - 1)) * 4 + (j & 3)) * 128);
#pragma unroll
    for (int u = 0; u < 16; ++u) {
      const uint4 v = ra < R ? __ldg(src + u) : make_uint4(0u, 0u, 0u, 0u);
      A[4 * u] = v.x, A[4 * u + 1] = v.y, A[4 * u + 2] = v.z, A[4 * u + 3] = v.w;
    }
  }
  // the D rows of this lane: query r0 + 2q + (lane >> 4), heads (lane & 1) and (lane & 1) + 2
  const int rq = r0 + 2 * q + (lane >> 4);
  const bool rq_ok = rq < R;
  const int nb_rq = rq_ok ? (rows[rq].pos + 1) / 4 : 0;
  const float qn_r = rq_ok ? qn[rq] : 0.f;
  const float t_r = (!SAMPLE && rq_ok) ? tlo[rq] : 0.f;
  const float alpha = __fmaf_ru(kIdxC, qn_r, 4.0f * kIdxAbs), beta = __fmul_ru(kIdxAbs, qn_r);
  for (int t = blockIdx.y; t < nb_tiles; t += gridDim.y) {
    const int c0 = t * 32;
    if ((SAMPLE ? c0 * kIdxStride : c0) >= nb_max) break;  // tiles ascend: nothing further for this warp
    PfAcc pacc[4];
#pragma unroll
    for (int nb = 0; nb < 4; ++nb) pf_acc_zero(pacc[nb]);
    const __half* bp[4];
    bool bv[4];
#pragma unroll
    for (int nb = 0; nb < 4; ++nb) {
      const int c = c0 + 8 * nb + j;
      const int blk = SAMPLE ? c * kIdxStride : c;
      bv[nb] = blk < nb_max;
      bp[nb] = st.p16 + (base + (bv[nb] ? blk : 0)) * 128;
    }
#pragma unroll
    for (int k8 = 0; k8 < 16; ++k8) {  // 8 halves = 2 k4 steps per load
      PfA8 a8;
      pf_prep_a8(a8, A[4 * k8], A[4 * k8 + 1], A[4 * k8 + 2], A[4 * k8 + 3]);
#pragma unroll
      for (int nb = 0; nb < 4; ++nb) {
        const uint4 bvv = bv[nb] ? __ldg(reinterpret_cast<const uint4*>(bp[nb] + 8 * k8)) : make_uint4(0u, 0u, 0u, 0u);
        pf_mma2_acc(pacc[nb], a8, bvv);
      }
    }
    float acc[4][8];
#pragma unroll
    for (int nb = 0; nb < 4; ++nb) pf_mma_unpack(acc[nb], pacc[nb]);
    // epilogue: elements i and i | 2 are heads h and h + 2 of one (query, block); lanes L and L ^ 1 hold the other two
#pragma unroll
    for (int nb = 0; nb < 4; ++nb)
#pragma unroll
      for (int ii = 0; ii < 4; ++ii) {
        const int i = (ii & 1) | ((ii >> 1) << 2);  // 0, 1, 4, 5
        float part = fmaxf(0.f, acc[nb][i]) + fmaxf(0.f, acc[nb][i | 2]);
        part += __shfl_xor_sync(0xffffffffu, part, 1);
        if (lane & 1) continue;
        const int c = c0 + 8 * nb + (lane & 2) + (i & 1) + 4 * (i >> 2);
        const int blk = SAMPLE ? c * kIdxStride : c;
        if (!rq_ok || blk >= nb_rq) continue;
        const float pn = st.pn[base + blk];
        const float eps = __fmaf_ru(pn, alpha, beta);
        if (SAMPLE) {
          if (c < samp_stride) samp[static_cast<int64_t>(rq) * samp_stride + c] = __fsub_rn(part, eps);
        } else if (__fadd_rn(part, eps) >= t_r) {
          const int s = atomicAdd(cnt + rq, 1);
          if (s < kIdxCap) cand[static_cast<int64_t>(rq) * kIdxCap + s] = make_int2(blk, __float_as_int(part));
        }
      }
  }
#endif
}

// T_lo per row: the eff_rank-th largest sampled lo via warp-aggregated radix histograms + warp-parallel digit scan
__global__ void __launch_bounds__(256) pf_idx_thresh_kernel(const Row* rows, int R, const float* samp, int samp_stride, float* tlo,
                                                            int top_k = 512, unsigned* any_need = nullptr) {
  __shared__ int hist[256];
  __shared__ int s_out[2];
  if (any_need && blockIdx.x == 0 && threadIdx.x == 0) *any_need = 0u;
  const int r = static_cast<int>(blockIdx.x), t = static_cast<int>(threadIdx.x), warp = t >> 5;
  if (r >= R) return;
  const int rank = idx_eff_rank(top_k);
  const int nb = (rows[r].pos + 1) / 4, ns = (nb + kIdxStride - 1) / kIdxStride;
  if (nb <= top_k || ns < rank || ns > samp_stride) {
    if (t == 0) tlo[r] = -INFINITY;
    return;
  }
  const float* sr = samp + static_cast<int64_t>(r) * samp_stride;
  uint32_t prefix = 0;
  int above = 0;
  for (int shift = 24; shift >= 0; shift -= 8) {
    hist[t] = 0;
    __syncthreads();
    const uint32_t hm = shift == 24 ? 0u : (0xffffffffu << (shift + 8));
    for (int i = t; i < ns; i += 256) {
      const uint32_t k = idx_key(sr[i]);
      if ((k & hm) == (prefix & hm)) idx_hadd(hist, static_cast<int>((k >> shift) & 255));
    }
    __syncthreads();
    if (warp == 0) idx_radix_digit(hist, rank, above, s_out);
    __syncthreads();
    prefix |= static_cast<uint32_t>(s_out[0]) << shift;
    above = s_out[1];
    __syncthreads();
  }
  if (t == 0) tlo[r] = idx_unkey(prefix);
}

// S1's exact score of block b for row (lane-wise dims 4l .. 4l + 3, group_sum, heads in order, / sqrt(ix_dim)); one warp
__device__ __forceinline__ float idx_exact(const float* iqr, const float* key, Dims d) {
  const int lane = threadIdx.x & 31;
  const float4 k4 = *reinterpret_cast<const float4*>(key + 4 * lane);
  float s = 0.f;
  for (int h = 0; h < d.ix_heads; ++h) {
    const float4 q4 = *reinterpret_cast<const float4*>(iqr + h * d.ix_dim + 4 * lane);
    float t = q4.x * k4.x;
    t = fmaf(q4.y, k4.y, t);
    t = fmaf(q4.z, k4.z, t);
    t = fmaf(q4.w, k4.w, t);
    t = group_sum<32>(t);
    s += fmaxf(0.f, t);
  }
  return s / sqrtf(static_cast<float>(d.ix_dim));
}

// Certified selection (256 threads/CTA, <= 44 KB static SMEM -> 2 CTAs/SM):
// Leading shared-byte skip + double-buffered joint lo/hi radix histograms with warp-aggregated atomics +
// L2 prefetch of ambiguous blocks + SMEM-staged coalesced token output, preserving S1 bit-exact arithmetic.
__global__ void __launch_bounds__(256, 2) pf_idx_select_kernel(
    const Row* __restrict__ rows, int R, const RequestSlot* __restrict__ slots, Pools p, int ql,
    IdxStore st, const float* __restrict__ qn_arr, const float* __restrict__ iq, const float* __restrict__ tlo,
    const int32_t* __restrict__ cnt, const int2* __restrict__ cand, const unsigned* __restrict__ flag, Dims d,
    int32_t* __restrict__ sel, int32_t* __restrict__ n_sel, int sel_stride, int32_t* __restrict__ need,
    unsigned* __restrict__ any_need = nullptr) {
  __shared__ int32_t s_bh[2 * kIdxCap];        // [0..kIdxCap): blocks; [kIdxCap..2*kIdxCap): hi keys; reused for staged ids
  __shared__ uint32_t s_lo[kIdxCap];           // lo keys -> reused for ambiguous exact score keys [0..kIdxAmb)
  __shared__ uint32_t s_bm[2048];              // 65,536-block bitmap
  __shared__ uint32_t s_amb[kIdxAmb];          // ambiguous block indices
  __shared__ __align__(16) float s_q[512];
  __shared__ int hist[2][2][256];              // [buf][lo/hi][bin]
  __shared__ int s_dig[2][4];
  __shared__ uint32_t s_red[8][4];
  __shared__ int s_warp[33];
  __shared__ int s_misc[4];
  int32_t* s_b = s_bh;
  uint32_t* s_hi = reinterpret_cast<uint32_t*>(s_bh + kIdxCap);
  const int r = static_cast<int>(blockIdx.x), tid = static_cast<int>(threadIdx.x), lane = tid & 31, warp = tid >> 5;
  if (r >= R) return;
  const int pos = rows[r].pos, n_vis = pos + 1, nb = n_vis / d.ix_ratio;
  int32_t* out = sel + static_cast<int64_t>(r) * sel_stride;
  const int K = d.ix_top_blocks;
  if (nb <= K) {
    for (int t = tid; t < n_vis; t += 256) out[t] = t;
    if (tid == 0) n_sel[r] = n_vis, need[r] = 0;
    return;
  }
  const int m = cnt[r];
  if (m > kIdxCap || *flag != 0u || nb > 65536) {
    if (tid == 0) {
      need[r] = 1;
      if (any_need) *any_need = 1u;
    }
    return;
  }
  const RequestSlot rs = slots[rows[r].req];
  const float* pn_req = st.pn + idx_base(st, rs.state, ql);
  const float qn_r = qn_arr[r];
  const float al = __fmaf_ru(kIdxC, qn_r, 4.0f * kIdxAbs);
  const float be = __fmul_ru(kIdxAbs, qn_r);
  const uint32_t ktlo = idx_key(tlo[r]);
  const int nw = (nb + 31) / 32;
  for (int i = tid; i < nw; i += 256) s_bm[i] = 0u;
  for (int i = tid; i < d.ix_heads * d.ix_dim; i += 256) s_q[i] = iq[static_cast<int64_t>(r) * d.ix_heads * d.ix_dim + i];
  for (int i = tid; i < 512; i += 256) (&hist[0][0][0])[i] = 0;
  int vlo = 0;
  uint32_t raL = 0xffffffffu, roL = 0u, raH = 0xffffffffu, roH = 0u;
  const int2* cr = cand + static_cast<int64_t>(r) * kIdxCap;
  for (int i = tid; i < m; i += 256) {
    const int2 e = cr[i];
    const float sc = __int_as_float(e.y);
    const float eps = __fmaf_ru(__ldg(pn_req + e.x), al, be);
    const uint32_t kl = idx_key(__fsub_rn(sc, eps));
    const uint32_t kh = idx_key(__fadd_rn(sc, eps));
    s_b[i] = e.x;
    s_lo[i] = kl;
    s_hi[i] = kh;
    raL &= kl; roL |= kl;
    raH &= kh; roH |= kh;
    if (kl >= ktlo) ++vlo;
  }
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) {
    raL &= __shfl_xor_sync(0xffffffffu, raL, o);
    roL |= __shfl_xor_sync(0xffffffffu, roL, o);
    raH &= __shfl_xor_sync(0xffffffffu, raH, o);
    roH |= __shfl_xor_sync(0xffffffffu, roH, o);
  }
  if (lane == 0) {
    s_red[warp][0] = raL;
    s_red[warp][1] = roL;
    s_red[warp][2] = raH;
    s_red[warp][3] = roH;
  }
  int tot_lo = 0;
  idx_cta_scan<256>(vlo, s_warp, tot_lo);  // syncs: s_b, s_lo, s_hi, s_bm, s_q, hist[0], s_red are all visible
  if (tot_lo < K) {
    if (tid == 0) {
      need[r] = 1;
      if (any_need) *any_need = 1u;
    }
    return;
  }
  // Joint double-buffered lo & hi radix passes, skipping leading bytes shared by all m candidates
  uint32_t aLc = 0xffffffffu, oLc = 0u, aHc = 0xffffffffu, oHc = 0u;
#pragma unroll
  for (int w = 0; w < 8; ++w) {
    aLc &= s_red[w][0];
    oLc |= s_red[w][1];
    aHc &= s_red[w][2];
    oHc |= s_red[w][3];
  }
  const int mc = min(__clz(aLc ^ oLc), __clz(aHc ^ oHc)) >> 3;
  uint32_t pL = 0, pU = 0;
  int aL = 0, aU = 0;
  int buf = 0;
  for (int pass = 0; pass < 4; ++pass) {
    const int shift = 24 - 8 * pass;
    if (pass < mc) {
      pL |= (aLc & (0xffu << shift));
      pU |= (aHc & (0xffu << shift));
      continue;
    }
    const uint32_t hm = shift == 24 ? 0u : (0xffffffffu << (shift + 8));
    for (int i = tid; i < m; i += 256) {
      const uint32_t kl = s_lo[i], kh = s_hi[i];
      if ((kl & hm) == (pL & hm)) idx_hadd(hist[buf][0], static_cast<int>((kl >> shift) & 255));
      if ((kh & hm) == (pU & hm)) idx_hadd(hist[buf][1], static_cast<int>((kh >> shift) & 255));
    }
    __syncthreads();
    if (warp == 0) idx_radix_digit(hist[buf][0], K, aL, s_dig[buf]);
    else if (warp == 1) idx_radix_digit(hist[buf][1], K, aU, s_dig[buf] + 2);
    else {
      for (int i = tid - 64; i < 512; i += 192) (&hist[buf ^ 1][0][0])[i] = 0;
    }
    __syncthreads();
    pL |= static_cast<uint32_t>(s_dig[buf][0]) << shift;
    aL = s_dig[buf][1];
    pU |= static_cast<uint32_t>(s_dig[buf][2]) << shift;
    aU = s_dig[buf][3];
    buf ^= 1;
  }
  const uint32_t kL = pL, kU = pU;
  if (tid == 0) s_misc[0] = 0;
  __syncthreads();
  const int per_page = d.page / d.ix_ratio;
  const int64_t ql_pages = static_cast<int64_t>(ql) * p.n_pages_total;
  const int kv_base = rs.kv_table + ql * d.max_pages;
  int n_sure_loc = 0;
  for (int i = tid; i < m; i += 256) {
    const int b = s_b[i];
    if (s_lo[i] > kU) {
      atomicOr(&s_bm[b >> 5], 1u << (b & 31));
      ++n_sure_loc;
    } else if (s_hi[i] >= kL) {
      const int a = atomicAdd(&s_misc[0], 1);
      if (a < kIdxAmb) {
        s_amb[a] = static_cast<uint32_t>(b);
        const int page_id = page_of(p.block_table[kv_base + (b * d.ix_ratio) / d.page]);
        idx_prefetch_row(p.pooled + ((ql_pages + page_id) * per_page + b % per_page) * d.ix_dim);
      }
    }
  }
  int n_sure = 0;
  idx_cta_scan<256>(n_sure_loc, s_warp, n_sure);  // syncs
  const int n_amb = s_misc[0], take = K - n_sure;
  if (n_amb > kIdxAmb || take < 0 || take > n_amb) {
    if (tid == 0) {
      need[r] = 1;
      if (any_need) *any_need = 1u;
    }
    return;
  }
  if (take > 0) {
    if (take == n_amb) {
      for (int a = tid; a < n_amb; a += 256) {
        const uint32_t b = s_amb[a];
        atomicOr(&s_bm[b >> 5], 1u << (b & 31));
      }
      __syncthreads();
    } else {
      // Exact S1 scores of ambiguous blocks into s_lo[0..n_amb) (lo keys are dead), 1 warp per block (8 warps/CTA)
      uint32_t raE = 0xffffffffu, roE = 0u;
      for (int a = warp; a < n_amb; a += 8) {
        const int b = static_cast<int>(s_amb[a]);
        const int page_id = page_of(p.block_table[kv_base + (b * d.ix_ratio) / d.page]);
        const float sc = idx_exact(s_q, p.pooled + ((ql_pages + page_id) * per_page + b % per_page) * d.ix_dim, d);
        if (lane == 0) {
          const uint32_t kk = __float_as_uint(sc);  // scores >= 0: unsigned order == float order
          s_lo[a] = kk;
          raE &= kk;
          roE |= kk;
        }
      }
      if (lane == 0) {
        s_red[warp][0] = raE;
        s_red[warp][1] = roE;
      }
      for (int i = tid; i < 256; i += 256) hist[0][0][i] = 0;
      __syncthreads();
      uint32_t aEc = 0xffffffffu, oEc = 0u;
#pragma unroll
      for (int w = 0; w < 8; ++w) {
        aEc &= s_red[w][0];
        oEc |= s_red[w][1];
      }
      const int mcE = __clz(aEc ^ oEc) >> 3;
      uint32_t pE = 0;
      int aE = 0, ebuf = 0;
      for (int pass = 0; pass < 4; ++pass) {
        const int shift = 24 - 8 * pass;
        if (pass < mcE) {
          pE |= (aEc & (0xffu << shift));
          continue;
        }
        const uint32_t hm = shift == 24 ? 0u : (0xffffffffu << (shift + 8));
        for (int a = tid; a < n_amb; a += 256) {
          const uint32_t kk = s_lo[a];
          if ((kk & hm) == (pE & hm)) idx_hadd(hist[ebuf][0], static_cast<int>((kk >> shift) & 255));
        }
        __syncthreads();
        if (warp == 0) idx_radix_digit(hist[ebuf][0], take, aE, s_dig[ebuf]);
        else {
          for (int i = tid - 32; i < 256; i += 224) hist[ebuf ^ 1][0][i] = 0;
        }
        __syncthreads();
        pE |= static_cast<uint32_t>(s_dig[ebuf][0]) << shift;
        aE = s_dig[ebuf][1];
        ebuf ^= 1;
      }
      const uint32_t thr = pE;
      const int take_eq = take - aE;
      // S1's rule: keys above thr all; of the keys equal to thr, the lowest block indices
      for (int a = tid; a < n_amb; a += 256) {
        const uint32_t kk = s_lo[a];
        bool in = kk > thr;
        if (kk == thr) {
          int lower = 0;
          const uint32_t ba = s_amb[a];
          for (int a2 = 0; a2 < n_amb; ++a2) lower += (s_lo[a2] == thr && s_amb[a2] < ba);
          in = lower < take_eq;
        }
        if (in) atomicOr(&s_bm[s_amb[a] >> 5], 1u << (s_amb[a] & 31));
      }
      __syncthreads();
    }
  }
  // Ascending token ids: prefix over bitmap words, staged in s_bh for coalesced write
  const int per = (nw + 255) / 256;
  const int w0 = min(nw, tid * per), w1 = min(nw, w0 + per);
  const uint32_t last_mask = (nb & 31) ? ((1u << (nb & 31)) - 1u) : 0xffffffffu;
  int cntw = 0;
  for (int wi = w0; wi < w1; ++wi) {
    cntw += __popc(s_bm[wi] & (wi == nw - 1 ? last_mask : 0xffffffffu));
  }
  int tot_sel = 0;
  int before = idx_cta_scan<256>(cntw, s_warp, tot_sel);
  if (tot_sel != K) {
    if (tid == 0) {
      need[r] = 1;
      if (any_need) *any_need = 1u;
    }
    return;
  }
  const int tail_n = n_vis - nb * d.ix_ratio;
  const int out_n = K * d.ix_ratio + tail_n;
  const bool stage = out_n <= 2 * kIdxCap;
  int32_t* dst = stage ? s_bh : out;
  for (int wi = w0; wi < w1; ++wi) {
    uint32_t bits = s_bm[wi] & (wi == nw - 1 ? last_mask : 0xffffffffu);
    while (bits) {
      const int bpos = __ffs(bits) - 1;
      bits &= bits - 1;
      const int b = wi * 32 + bpos;
      const int base_o = before * d.ix_ratio;
      const int base_t = b * d.ix_ratio;
#pragma unroll
      for (int t = 0; t < d.ix_ratio; ++t) dst[base_o + t] = base_t + t;
      ++before;
    }
  }
  for (int t = tid; t < tail_n; t += 256) dst[K * d.ix_ratio + t] = nb * d.ix_ratio + t;
  if (stage) {
    __syncthreads();
    for (int j = tid; j < out_n; j += 256) out[j] = s_bh[j];
  }
  if (tid == 0) n_sel[r] = out_n, need[r] = 0;
}

// Compact per-row exact score fallback (2 KB SMEM -> 6 CTAs/SM, 1536 threads/SM fits sm_86 & sm_80, bit-identical to pf_qsa_scores_kernel).
// Short-circuits immediately when *any_need == 0u so 0-fallback SelBlocks at 32K avoid heavy 64 KB-SMEM CTAs.
__global__ void __launch_bounds__(256, 6) pf_idx_scores_fb_kernel(
    const Row* rows, int R, const RequestSlot* slots, Pools p, int ql,
    const float* iq, Dims d, float* scores, int64_t stride,
    const int32_t* need, const unsigned* any_need = nullptr) {
  if (any_need && *any_need == 0u) return;
  const int r = static_cast<int>(blockIdx.x);
  if (r >= R || !need[r]) return;
  __shared__ __align__(16) float s_iq[512];
  const int tid = static_cast<int>(threadIdx.x), lane = tid & 31, w = tid >> 5;
  const int n_iq = d.ix_heads * d.ix_dim;
  for (int i = tid; i < n_iq; i += static_cast<int>(blockDim.x)) {
    s_iq[i] = iq[static_cast<int64_t>(r) * n_iq + i];
  }
  __syncthreads();
  const int nb = (rows[r].pos + 1) / d.ix_ratio;
  const RequestSlot rs = slots[rows[r].req];
  const int per_page = d.page / d.ix_ratio;
  const int nw = static_cast<int>(blockDim.x) >> 5;
  const int step = static_cast<int>(gridDim.y) * nw;
  for (int b = static_cast<int>(blockIdx.y) * nw + w; b < nb; b += step) {
    const int page_id = page_of(p.block_table[rs.kv_table + ql * d.max_pages + (b * d.ix_ratio) / d.page]);
    const float sc = idx_exact(
        s_iq, p.pooled + ((static_cast<int64_t>(ql) * p.n_pages_total + page_id) * per_page + b % per_page) * d.ix_dim, d);
    if (lane == 0) scores[static_cast<int64_t>(r) * stride + b] = sc;
  }
}

// The exact way for the rows the certificate left: S1 qsa_select_kernel's selection on full exact scores (rows without
// need[r] return at once). Same body as S1 (src/kern/ops.cuh), with the row filter.
__global__ void __launch_bounds__(1024) pf_idx_select_fb_kernel(const Row* rows, int R, const float* scores, const int32_t* need, Dims d,
                                                                int32_t* sel, int32_t* n_sel, int sel_stride,
                                                                const unsigned* any_need = nullptr) {
  if (any_need && *any_need == 0u) return;
  __shared__ uint32_t hist[256];
  __shared__ uint32_t prefix, needk, scan[1024 / 32], scan_eq[1024 / 32];
  __shared__ int32_t base_out, base_eq;
  const int r = blockIdx.x;
  if (r >= R || !need[r]) return;
  const int pos = rows[r].pos, n_vis = pos + 1;
  const int n_blocks = n_vis / d.ix_ratio;
  int32_t* out = sel + static_cast<int64_t>(r) * sel_stride;
  const uint32_t* key = reinterpret_cast<const uint32_t*>(scores + static_cast<int64_t>(r) * d.max_blocks);
  const int tid = threadIdx.x;
  if (tid == 0) prefix = 0, needk = d.ix_top_blocks;
  for (int pass = 0; pass < 4; ++pass) {
    const int shift = 24 - 8 * pass;
    const uint32_t mask_hi = pass == 0 ? 0u : (0xffffffffu << (shift + 8));
    for (int i = tid; i < 256; i += blockDim.x) hist[i] = 0;
    __syncthreads();
    for (int b = tid; b < n_blocks; b += blockDim.x) {
      const uint32_t k = key[b];
      if ((k & mask_hi) == prefix) atomicAdd(&hist[(k >> shift) & 0xffu], 1u);
    }
    __syncthreads();
    if (tid == 0) {
      uint32_t acc = 0;
      for (int v = 255; v >= 0; --v) {
        if (acc + hist[v] >= needk) {
          prefix |= static_cast<uint32_t>(v) << shift;
          needk -= acc;
          break;
        }
        acc += hist[v];
      }
    }
    __syncthreads();
  }
  const uint32_t thr = prefix;
  const uint32_t take_eq = needk;
  if (tid == 0) base_out = 0, base_eq = 0;
  __syncthreads();
  const int lane = tid & 31, w = tid >> 5;
  for (int c0 = 0; c0 < n_blocks; c0 += blockDim.x) {
    const int b = c0 + tid;
    const uint32_t k = b < n_blocks ? key[b] : 0u;
    const bool gt = b < n_blocks && k > thr, eq = b < n_blocks && k == thr;
    const uint32_t eq_ball = __ballot_sync(0xffffffffu, eq);
    if (lane == 0) scan_eq[w] = __popc(eq_ball);
    __syncthreads();
    int eq_before = base_eq;
    for (int k2 = 0; k2 < w; ++k2) eq_before += scan_eq[k2];
    eq_before += __popc(eq_ball & ((1u << lane) - 1u));
    const bool take = gt || (eq && static_cast<uint32_t>(eq_before) < take_eq);
    const uint32_t ball = __ballot_sync(0xffffffffu, take);
    if (lane == 0) scan[w] = __popc(ball);
    __syncthreads();
    int before = base_out;
    for (int k2 = 0; k2 < w; ++k2) before += scan[k2];
    before += __popc(ball & ((1u << lane) - 1u));
    if (take)
      for (int t = 0; t < d.ix_ratio; ++t) out[(before) * d.ix_ratio + t] = b * d.ix_ratio + t;
    __syncthreads();
    if (tid == 0) {
      int tot = 0, tot_eq = 0;
      for (int k2 = 0; k2 < static_cast<int>(blockDim.x / 32); ++k2) tot += scan[k2], tot_eq += scan_eq[k2];
      base_out += tot;
      base_eq += tot_eq;
    }
    __syncthreads();
  }
  const int nb_sel = d.ix_top_blocks;
  for (int t = n_blocks * d.ix_ratio + tid; t < n_vis; t += blockDim.x) out[nb_sel * d.ix_ratio + (t - n_blocks * d.ix_ratio)] = t;
  if (tid == 0) n_sel[r] = nb_sel * d.ix_ratio + (n_vis - n_blocks * d.ix_ratio);
}

}  // namespace vx::kern
