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

inline constexpr int kIdxCap = 2048;     // candidates per row
inline constexpr int kIdxAmb = 1024;     // ambiguous blocks per row
inline constexpr int kIdxStride = 16;    // sample stride
inline constexpr int kIdxRank = 56;      // T_lo = the 56th largest sampled lo (expected rank 512 / 16 = 32 + 4 sigma)
inline constexpr float kIdxC = 0x1.2p-10f, kIdxAbs = 0x1p-21f;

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
                                                          int samp_stride, int32_t* cnt, uint4* cand, int nb_tiles) {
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
        const float lo = part - eps, hi = part + eps;
        if (SAMPLE) {
          samp[static_cast<int64_t>(rq_m[mg]) * samp_stride + c] = lo;
        } else if (hi >= t_r[mg]) {
          const int s = atomicAdd(cnt + rq_m[mg], 1);
          if (s < kIdxCap)
            cand[static_cast<int64_t>(rq_m[mg]) * kIdxCap + s] =
                make_uint4(static_cast<uint32_t>(blk), __float_as_uint(lo), __float_as_uint(hi), 0u);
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
        const float lo = part - eps, hi = part + eps;
        if (SAMPLE) {
          samp[static_cast<int64_t>(rq) * samp_stride + c] = lo;
        } else if (hi >= t_r) {
          const int s = atomicAdd(cnt + rq, 1);
          if (s < kIdxCap) cand[static_cast<int64_t>(rq) * kIdxCap + s] = make_uint4(static_cast<uint32_t>(blk), __float_as_uint(lo), __float_as_uint(hi), 0u);
        }
      }
  }
#endif
}

// k-th largest key among n keys in shared memory (radix, 8 bits a pass; S1 qsa_select_kernel's scheme). Returns the
// key; *need_eq = how many of the keys equal to it belong to the k largest. All threads of the block call it.
__device__ uint32_t idx_kth(const uint32_t* keys, int n, int k, uint32_t* hist, uint32_t* sh2, int* need_eq) {
  const int tid = threadIdx.x;
  if (tid == 0) sh2[0] = 0, sh2[1] = static_cast<uint32_t>(k);
  for (int pass = 0; pass < 4; ++pass) {
    const int shift = 24 - 8 * pass;
    const uint32_t mask_hi = pass == 0 ? 0u : (0xffffffffu << (shift + 8));
    for (int i = tid; i < 256; i += blockDim.x) hist[i] = 0;
    __syncthreads();
    const uint32_t prefix = sh2[0];
    for (int b = tid; b < n; b += blockDim.x) {
      const uint32_t kk = keys[b];
      if ((kk & mask_hi) == prefix) atomicAdd(&hist[(kk >> shift) & 0xffu], 1u);
    }
    __syncthreads();
    if (tid == 0) {
      uint32_t acc = 0, need = sh2[1];
      for (int v = 255; v >= 0; --v) {
        if (acc + hist[v] >= need) {
          sh2[0] = prefix | (static_cast<uint32_t>(v) << shift);
          sh2[1] = need - acc;
          break;
        }
        acc += hist[v];
      }
    }
    __syncthreads();
  }
  *need_eq = static_cast<int>(sh2[1]);
  const uint32_t r = sh2[0];
  __syncthreads();
  return r;
}

// T_lo per row: the kIdxRank-th largest sampled lo; -inf when every block will be a candidate (few blocks)
__global__ void __launch_bounds__(256) pf_idx_thresh_kernel(const Row* rows, int R, const float* samp, int samp_stride, float* tlo) {
  __shared__ uint32_t keys[4096];
  __shared__ uint32_t hist[256], sh2[2];
  const int r = blockIdx.x;
  if (r >= R) return;
  const int nb = (rows[r].pos + 1) / 4, ns = (nb + kIdxStride - 1) / kIdxStride;
  if (nb <= 512 || ns < kIdxRank || ns > 4096) {
    if (threadIdx.x == 0) tlo[r] = -INFINITY;  // ns > 4096 cannot happen below 65,536 blocks
    return;
  }
  for (int i = threadIdx.x; i < ns; i += blockDim.x) keys[i] = idx_key(samp[static_cast<int64_t>(r) * samp_stride + i]);
  __syncthreads();
  int ne;
  const uint32_t k = idx_kth(keys, ns, kIdxRank, hist, sh2, &ne);
  if (threadIdx.x == 0) tlo[r] = idx_unkey(k);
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

// Certified selection, one CTA (512 threads) per row: writes the row's token list as S1 qsa_select_kernel would, or
// need[r] = 1 for the exact fallback.
__global__ void __launch_bounds__(512) pf_idx_select_kernel(const Row* rows, int R, const RequestSlot* slots, Pools p, int ql,
                                                            const float* iq, const float* tlo, const int32_t* cnt, const uint4* cand,
                                                            const unsigned* flag, Dims d, int32_t* sel, int32_t* n_sel, int sel_stride,
                                                            int32_t* need) {
  __shared__ uint32_t s_blk[kIdxCap];
  __shared__ uint32_t s_k[kIdxCap];   // keys (lo, then hi, then the ambiguous blocks' exact scores)
  __shared__ float s_lo[kIdxCap];
  __shared__ uint32_t s_amb[kIdxAmb];
  __shared__ uint32_t bitmap[2048];   // 65,536 blocks
  __shared__ uint32_t hist[256], sh2[2];
  __shared__ int s_n[4];
  __shared__ __align__(16) float s_iq[512];
  __shared__ uint32_t scan[16];
  const int r = blockIdx.x, tid = threadIdx.x, lane = tid & 31, w = tid >> 5;
  if (r >= R) return;
  const int pos = rows[r].pos, n_vis = pos + 1, nb = n_vis / d.ix_ratio;
  int32_t* out = sel + static_cast<int64_t>(r) * sel_stride;
  const int K = d.ix_top_blocks;
  if (nb <= K) {  // S1: every token
    for (int t = tid; t < n_vis; t += blockDim.x) out[t] = t;
    if (tid == 0) n_sel[r] = n_vis, need[r] = 0;
    return;
  }
  const int m = cnt[r];
  if (m > kIdxCap || *flag != 0u || nb > 65536) {
    if (tid == 0) need[r] = 1;
    return;
  }
  const float T = tlo[r];
  for (int i = tid; i < m; i += blockDim.x) {
    const uint4 c = cand[static_cast<int64_t>(r) * kIdxCap + i];
    s_blk[i] = c.x;
    s_lo[i] = __uint_as_float(c.y);
    s_k[i] = idx_key(__uint_as_float(c.y));
  }
  if (tid < 4) s_n[tid] = 0;
  __syncthreads();
  // certificate: >= K candidates whose lower bound reaches T_lo, so the exact K-th score >= T_lo and every block of the
  // exact top K is a candidate (its upper bound reaches its score)
  {
    int c = 0;
    for (int i = tid; i < m; i += blockDim.x) c += s_lo[i] >= T;
    c = warp_sum_s32(c);
    if (lane == 0) atomicAdd(&s_n[0], c);
  }
  __syncthreads();
  if (s_n[0] < K) {
    if (tid == 0) need[r] = 1;
    return;
  }
  int ne;
  const float tau_lo = idx_unkey(idx_kth(s_k, m, K, hist, sh2, &ne));
  for (int i = tid; i < m; i += blockDim.x) s_k[i] = idx_key(__uint_as_float(cand[static_cast<int64_t>(r) * kIdxCap + i].z));
  __syncthreads();
  const float tau_hi = idx_unkey(idx_kth(s_k, m, K, hist, sh2, &ne));
  for (int i = tid; i < 2048; i += blockDim.x) bitmap[i] = 0;
  for (int i = tid; i < d.ix_heads * d.ix_dim; i += blockDim.x) s_iq[i] = iq[static_cast<int64_t>(r) * d.ix_heads * d.ix_dim + i];
  __syncthreads();
  // classify: sure (lo > tau_hi) into the bitmap, ambiguous (hi >= tau_lo) into s_amb
  for (int i = tid; i < m; i += blockDim.x) {
    const float lo = s_lo[i], hi = __uint_as_float(cand[static_cast<int64_t>(r) * kIdxCap + i].z);
    if (lo > tau_hi) {
      atomicOr(&bitmap[s_blk[i] >> 5], 1u << (s_blk[i] & 31));
      atomicAdd(&s_n[1], 1);
    } else if (hi >= tau_lo) {
      const int a = atomicAdd(&s_n[2], 1);
      if (a < kIdxAmb) s_amb[a] = s_blk[i];
    }
  }
  __syncthreads();
  const int n_sure = s_n[1], n_amb = s_n[2], take = K - n_sure;
  if (n_amb > kIdxAmb || take < 0 || take > n_amb) {
    if (tid == 0) need[r] = 1;
    return;
  }
  // exact scores of the ambiguous blocks (S1 arithmetic), one warp per block
  const RequestSlot rs = slots[rows[r].req];
  const int per_page = d.page / d.ix_ratio;
  for (int a = w; a < n_amb; a += blockDim.x / 32) {
    const int b = static_cast<int>(s_amb[a]);
    const int page_id = page_of(p.block_table[rs.kv_table + ql * d.max_pages + (b * d.ix_ratio) / d.page]);
    const float sc = idx_exact(s_iq, p.pooled + ((static_cast<int64_t>(ql) * p.n_pages_total + page_id) * per_page + b % per_page) * d.ix_dim, d);
    if (lane == 0) s_k[a] = __float_as_uint(sc);  // scores >= 0: float order = unsigned order (S1's keys)
  }
  __syncthreads();
  if (take > 0) {
    int take_eq;
    const uint32_t thr = idx_kth(s_k, n_amb, take, hist, sh2, &take_eq);
    // S1's rule: keys above thr all; of the keys equal to thr the lowest blocks
    for (int a = tid; a < n_amb; a += blockDim.x) {
      const uint32_t kk = s_k[a];
      bool in = kk > thr;
      if (kk == thr) {
        int lower = 0;
        for (int a2 = 0; a2 < n_amb; ++a2) lower += s_k[a2] == thr && s_amb[a2] < s_amb[a];
        in = lower < take_eq;
      }
      if (in) atomicOr(&bitmap[s_amb[a] >> 5], 1u << (s_amb[a] & 31));
    }
  }
  __syncthreads();
  // tokens of the selected blocks in ascending order, then the tail (as S1)
  const int nw = (nb + 31) / 32;
  const int per = (nw + blockDim.x - 1) / blockDim.x;  // words per thread, contiguous
  int cntw = 0;
  for (int k = 0; k < per; ++k) {
    const int wi = tid * per + k;
    if (wi < nw) cntw += __popc(bitmap[wi] & (wi == nw - 1 && (nb & 31) ? ((1u << (nb & 31)) - 1u) : 0xffffffffu));
  }
  // exclusive scan of cntw over the block
  int x = cntw;
  for (int o = 1; o < 32; o <<= 1) {
    const int y = __shfl_up_sync(0xffffffffu, x, o);
    if (lane >= o) x += y;
  }
  if (lane == 31) scan[w] = static_cast<uint32_t>(x);
  __syncthreads();
  int before = x - cntw;
  for (int k = 0; k < w; ++k) before += static_cast<int>(scan[k]);
  for (int k = 0; k < per; ++k) {
    const int wi = tid * per + k;
    if (wi >= nw) break;
    uint32_t bits = bitmap[wi] & (wi == nw - 1 && (nb & 31) ? ((1u << (nb & 31)) - 1u) : 0xffffffffu);
    while (bits) {
      const int bpos = __ffs(bits) - 1;
      bits &= bits - 1;
      const int b = wi * 32 + bpos;
      for (int t = 0; t < d.ix_ratio; ++t) out[before * d.ix_ratio + t] = b * d.ix_ratio + t;
      ++before;
    }
  }
  for (int t = nb * d.ix_ratio + tid; t < n_vis; t += blockDim.x) out[K * d.ix_ratio + (t - nb * d.ix_ratio)] = t;
  if (tid == 0) n_sel[r] = K * d.ix_ratio + (n_vis - nb * d.ix_ratio), need[r] = 0;
}

// The exact way for the rows the certificate left: S1 qsa_select_kernel's selection on full exact scores (rows without
// need[r] return at once). Same body as S1 (src/kern/ops.cuh), with the row filter.
__global__ void __launch_bounds__(1024) pf_idx_select_fb_kernel(const Row* rows, int R, const float* scores, const int32_t* need, Dims d,
                                                                int32_t* sel, int32_t* n_sel, int sel_stride) {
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
