#pragma once
// Dense-track layer kernels v2: replacements for baseline kernels of kern/ops.cuh that
// were far from their bandwidth floor. Same inputs / outputs as kern/ops.cuh unless noted; batch invariant: each
// row's result depends only on that row's data, with fixed reduction orders.
#include <cstdlib>

#include "kern/ops.cuh"
#include "kern/dense_gemv.cuh"
#include "kern/kv_q8.cuh"

namespace vx::kern::dense {

// ---- QSA attention, split over the selected tokens (flash-decoding style) -------------------------------------
// S1's qsa_attn_kernel gives one block per (query head, row) and walks the ~2,052 selected tokens one after another
// (787 us per layer at ctx 4K, 0.6 % of its byte floor). v2: a block owns one KV head j, the 12 query heads that share
// it (GQA) and a fixed chunk of kQsaChunk selected tokens; K / V of the chunk are read once for the 12 heads. It writes
// a partial (max, sum, unnormalised output) per head; qsa_attn2_combine merges the chunks in ascending order and
// applies the output gate. The chunking depends only on the row's own token count -> batch invariant.
// Numerics: fp32 scores (q . k with fp16 K converted exactly), exp relative to the chunk max, fp32 sums; the merge
// rescales by exp(m_chunk - m_row). Different summation order than S1 (one global max, token order) - fp32 level.
inline constexpr int kQsaChunk = 64;
// 8 consecutive K / V elements as floats (fp16 pages by default, fp32 in the S1 diagnosis builds; VX_KV_INT8: kv_q8.cuh)
__device__ __forceinline__ void kv_load8(const __half* p, float (&f)[8]) {
  const uint4 v = __ldg(reinterpret_cast<const uint4*>(p));
  const __half2* h = reinterpret_cast<const __half2*>(&v);
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const float2 x = __half22float2(h[i]);
    f[2 * i] = x.x, f[2 * i + 1] = x.y;
  }
}
__device__ __forceinline__ void kv_load8(const float* p, float (&f)[8]) {
  const float4 a = __ldg(reinterpret_cast<const float4*>(p)), b = __ldg(reinterpret_cast<const float4*>(p) + 1);
  f[0] = a.x, f[1] = a.y, f[2] = a.z, f[3] = a.w, f[4] = b.x, f[5] = b.y, f[6] = b.z, f[7] = b.w;
}
inline constexpr int kQsaGroup = 12;  // query heads per KV head (q_heads 24 / kv_heads 2); checked by the caller

template <KvMode KM = kDefaultKvMode, int QG = kQsaGroup>
__global__ void __launch_bounds__(256) qsa_attn2_part_kernel(const WindowHeader* hdr, const Row* rows, const RequestSlot* slots,
                                                             Pools p, int ql, const float* q, const int32_t* sel,
                                                             const int32_t* n_sel, int sel_stride, Dims d, int max_chunks,
                                                             float* part_o, float* part_ml) {
  __shared__ float sc[QG][kQsaChunk];  // scores, then exp(score - max)
  __shared__ int64_t koff[kQsaChunk];  // element offset of token t's K / V row
  __shared__ float mx[QG], sm[QG];
  const int chunk = blockIdx.x, j = blockIdx.y, r = blockIdx.z;
  if (r >= hdr->n_rows) return;
  const int n = n_sel[r];
  const int t0 = chunk * kQsaChunk;
  if (t0 >= n) return;
  const int nt = min(kQsaChunk, n - t0);
  const int tid = threadIdx.x, lane = tid & 31, w = tid >> 5;
  const RequestSlot rs = slots[rows[r].req];
  const int32_t* tok = sel + static_cast<int64_t>(r) * sel_stride + t0;
  const bool has_ram = (p.n_ram_pages > 0);
  if (tid < nt) {
    const int ti = tok[tid];
    const int page_id = page_of(p.block_table[rs.kv_table + ql * d.max_pages + ti / d.page]);
    if (has_ram) {
      bool is_ram = false;
      const int64_t off = kv_index_tier(d, p, ql, page_id, ti % d.page, j, is_ram);
      koff[tid] = kv_encode_off(off, is_ram);
    } else {
      koff[tid] = kv_index(d, p, ql, page_id, ti % d.page, j);
    }
  }
  // this lane's 8 dims of the QG query heads (always exact FP32 Q even for Int8/Q4 KV, avoiding Q-INT8 double-quant drift)
  const float scale = 1.f / sqrtf(static_cast<float>(d.hd));
  float qv[QG][8];
  float qjl[KvTypes<KM>::k_is_q4 ? QG : 1][KvTypes<KM>::k_is_q4 ? 8 : 1];
  (void)qjl;
#pragma unroll
  for (int h = 0; h < QG; ++h) {
    const float4* qp = reinterpret_cast<const float4*>(q + (static_cast<int64_t>(r) * d.q_heads + j * QG + h) * d.hd + 8 * lane);
    const float4 a = __ldg(qp), b = __ldg(qp + 1);
    qv[h][0] = a.x, qv[h][1] = a.y, qv[h][2] = a.z, qv[h][3] = a.w, qv[h][4] = b.x, qv[h][5] = b.y, qv[h][6] = b.z, qv[h][7] = b.w;
    if constexpr (KvTypes<KM>::k_is_q4) {
      if (p.k_qjl) kvq4_prep_q_qjl_warp8(qv[h], qjl[h], lane);
    }
  }
  __syncthreads();
  for (int t = w; t < nt; t += 16) {  // warp per token (two in flight), lane = 8 dims
    const int t2 = t + 8 < nt ? t + 8 : t;
    bool r1 = false, r2 = false;
    const int64_t o1 = has_ram ? kv_decode_off(p, koff[t], r1) : koff[t];
    const int64_t o2 = has_ram ? kv_decode_off(p, koff[t2], r2) : koff[t2];
    float kf[8], kg[8];
    if constexpr (KvTypes<KM>::k_is_int8) {
      kvq8_load8(p.k_tier_as<const int8_t>(r1), p.k_scale_tier(r1), o1 + 8 * lane, kf);
      kvq8_load8(p.k_tier_as<const int8_t>(r2), p.k_scale_tier(r2), o2 + 8 * lane, kg);
    } else if constexpr (KvTypes<KM>::k_is_q4) {
      kvq4_load8(p.k_tier_as<const uint8_t>(r1), p.k_scale_u8_tier(r1), o1 + 8 * lane, kf);
      kvq4_load8(p.k_tier_as<const uint8_t>(r2), p.k_scale_u8_tier(r2), o2 + 8 * lane, kg);
    } else {
      using KT = typename KvTypes<KM>::k_t;
      if (!has_ram) {
        kv_load8(p.k_as<const KT>() + o1 + 8 * lane, kf);
        kv_load8(p.k_as<const KT>() + o2 + 8 * lane, kg);
      } else {
        kv_load8(p.k_tier_as<const KT>(r1) + o1 + 8 * lane, kf);
        kv_load8(p.k_tier_as<const KT>(r2) + o2 + 8 * lane, kg);
      }
    }
#pragma unroll
    for (int h = 0; h < QG; ++h) {
      float s = qv[h][0] * kf[0], u = qv[h][0] * kg[0];
#pragma unroll
      for (int i = 1; i < 8; ++i) s = fmaf(qv[h][i], kf[i], s), u = fmaf(qv[h][i], kg[i], u);
      if constexpr (KvTypes<KM>::k_is_q4) {
        if (p.k_qjl) {
          s += kvq4_dot_qjl_warp8(p.k_qjl_tier(r1), o1 >> 8, qjl[h], lane);
          u += kvq4_dot_qjl_warp8(p.k_qjl_tier(r2), o2 >> 8, qjl[h], lane);
        }
      }
      s = group_sum<32>(s);
      u = group_sum<32>(u);
      if (lane == h) {
        sc[h][t] = s * scale;
        if (t2 != t) sc[h][t2] = u * scale;
      }
    }
  }
  __syncthreads();
  // per head: chunk max, exp, sum (warp w handles heads w and w + 8; lanes over tokens in fixed order)
  for (int h = w; h < QG; h += 8) {
    float m = -INFINITY;
    for (int t = lane; t < nt; t += 32) m = fmaxf(m, sc[h][t]);
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, o));
    float s = 0.f;
    for (int t = lane; t < nt; t += 32) {
      const float e = expf(sc[h][t] - m);
      sc[h][t] = e;
      s += e;
    }
    s = group_sum<32>(s);
    if (lane == 0) mx[h] = m, sm[h] = s;
  }
  __syncthreads();
  // V: thread = one of the 256 dims, tokens in order, QG heads
  float o[QG];
#pragma unroll
  for (int h = 0; h < QG; ++h) o[h] = 0.f;
  for (int t0 = 0; t0 < nt; t0 += 8) {  // tokens in order; their 8 loads are issued before the FMAs
    float v[8];
    if constexpr (KvTypes<KM>::v_is_int8) {
#pragma unroll
      for (int u = 0; u < 8; ++u) {
        if (t0 + u < nt) {
          bool rm = false;
          const int64_t vo = (has_ram ? kv_decode_off(p, koff[t0 + u], rm) : koff[t0 + u]) + tid;
          v[u] = kvq8_get(p.v_tier_as<const int8_t>(rm), p.v_scale_tier(rm), vo);
        } else {
          v[u] = 0.f;
        }
      }
    } else if constexpr (KvTypes<KM>::v_is_q4) {
#pragma unroll
      for (int u = 0; u < 8; ++u) {
        if (t0 + u < nt) {
          bool rm = false;
          const int64_t vo = (has_ram ? kv_decode_off(p, koff[t0 + u], rm) : koff[t0 + u]) + tid;
          v[u] = kvq4_get(p.v_tier_as<const uint8_t>(rm), p.v_scale_u8_tier(rm), vo);
        } else {
          v[u] = 0.f;
        }
      }
    } else {
      using VT = typename KvTypes<KM>::v_t;
      if (!has_ram) {
        const VT* vp = p.v_as<const VT>();
#pragma unroll
        for (int u = 0; u < 8; ++u) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ != 700)
          v[u] = t0 + u < nt ? kv_get(__ldg(vp + koff[t0 + u] + tid)) : 0.f;
#else
          v[u] = t0 + u < nt ? kv_get(vp[koff[t0 + u] + tid]) : 0.f;
#endif
        }
      } else {
#pragma unroll
        for (int u = 0; u < 8; ++u) {
          if (t0 + u < nt) {
            bool rm = false;
            const int64_t vo = kv_decode_off(p, koff[t0 + u], rm) + tid;
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ != 700)
            v[u] = kv_get(__ldg(p.v_tier_as<const VT>(rm) + vo));
#else
            v[u] = kv_get(p.v_tier_as<const VT>(rm)[vo]);
#endif
          } else {
            v[u] = 0.f;
          }
        }
      }
    }
#pragma unroll
    for (int u = 0; u < 8; ++u) {
      if (t0 + u >= nt) break;
#pragma unroll
      for (int h = 0; h < QG; ++h) o[h] = fmaf(sc[h][t0 + u], v[u], o[h]);
    }
  }
  const int64_t pb = (static_cast<int64_t>(r) * d.kv_heads + j) * max_chunks + chunk;
#pragma unroll
  for (int h = 0; h < QG; ++h) part_o[(pb * QG + h) * d.hd + tid] = o[h];
  if (tid < QG) part_ml[(pb * QG + tid) * 2] = mx[tid], part_ml[(pb * QG + tid) * 2 + 1] = sm[tid];
}

template <int QG>
inline void launch_qsa_attn2_part_qg(dim3 grid, cudaStream_t st, const WindowHeader* hdr, const Row* rows,
                                     const RequestSlot* slots, Pools p, int ql, const float* q, const int32_t* sel,
                                     const int32_t* n_sel, int sel_stride, Dims d, int max_chunks, float* part_o,
                                     float* part_ml) {
  switch (p.kv_mode) {
    case KvMode::F16:
      qsa_attn2_part_kernel<KvMode::F16, QG><<<grid, 256, 0, st>>>(hdr, rows, slots, p, ql, q, sel, n_sel, sel_stride, d, max_chunks, part_o, part_ml);
      return;
    case KvMode::K32V16:
      qsa_attn2_part_kernel<KvMode::K32V16, QG><<<grid, 256, 0, st>>>(hdr, rows, slots, p, ql, q, sel, n_sel, sel_stride, d, max_chunks, part_o, part_ml);
      return;
    case KvMode::F32:
      qsa_attn2_part_kernel<KvMode::F32, QG><<<grid, 256, 0, st>>>(hdr, rows, slots, p, ql, q, sel, n_sel, sel_stride, d, max_chunks, part_o, part_ml);
      return;
    case KvMode::Int8:
      qsa_attn2_part_kernel<KvMode::Int8, QG><<<grid, 256, 0, st>>>(hdr, rows, slots, p, ql, q, sel, n_sel, sel_stride, d, max_chunks, part_o, part_ml);
      return;
    case KvMode::Q4:
      qsa_attn2_part_kernel<KvMode::Q4, QG><<<grid, 256, 0, st>>>(hdr, rows, slots, p, ql, q, sel, n_sel, sel_stride, d, max_chunks, part_o, part_ml);
      return;
    case KvMode::K16V8:
      qsa_attn2_part_kernel<KvMode::K16V8, QG><<<grid, 256, 0, st>>>(hdr, rows, slots, p, ql, q, sel, n_sel, sel_stride, d, max_chunks, part_o, part_ml);
      return;
    case KvMode::K8V4:
      qsa_attn2_part_kernel<KvMode::K8V4, QG><<<grid, 256, 0, st>>>(hdr, rows, slots, p, ql, q, sel, n_sel, sel_stride, d, max_chunks, part_o, part_ml);
      return;
  }
}

inline void launch_qsa_attn2_part(dim3 grid, cudaStream_t st, const WindowHeader* hdr, const Row* rows,
                                  const RequestSlot* slots, Pools p, int ql, const float* q, const int32_t* sel,
                                  const int32_t* n_sel, int sel_stride, Dims d, int max_chunks, float* part_o,
                                  float* part_ml) {
  const int qg = d.q_heads / d.kv_heads;
  if (qg == 12) {
    launch_qsa_attn2_part_qg<12>(grid, st, hdr, rows, slots, p, ql, q, sel, n_sel, sel_stride, d, max_chunks, part_o, part_ml);
  } else if (qg == 8) {
    launch_qsa_attn2_part_qg<8>(grid, st, hdr, rows, slots, p, ql, q, sel, n_sel, sel_stride, d, max_chunks, part_o, part_ml);
  } else if (qg == 6) {
    launch_qsa_attn2_part_qg<6>(grid, st, hdr, rows, slots, p, ql, q, sel, n_sel, sel_stride, d, max_chunks, part_o, part_ml);
  } else if (qg == 4) {
    launch_qsa_attn2_part_qg<4>(grid, st, hdr, rows, slots, p, ql, q, sel, n_sel, sel_stride, d, max_chunks, part_o, part_ml);
  } else if (qg == 3) {
    launch_qsa_attn2_part_qg<3>(grid, st, hdr, rows, slots, p, ql, q, sel, n_sel, sel_stride, d, max_chunks, part_o, part_ml);
  } else if (qg == 2) {
    launch_qsa_attn2_part_qg<2>(grid, st, hdr, rows, slots, p, ql, q, sel, n_sel, sel_stride, d, max_chunks, part_o, part_ml);
  } else {
    fail("dense2: qsa_attn2_part unsupported q_heads/kv_heads group {}", qg);
  }
}

// att[r][h] = (sum_c e^(m_c - M) o_c) / (sum_c e^(m_c - M) l_c) * sigmoid(gate), chunks c ascending
[[maybe_unused]] static __global__ void __launch_bounds__(256) qsa_attn2_combine_kernel(
    const WindowHeader* hdr, const float* qg, const int32_t* n_sel, Dims d, int max_chunks, const float* part_o,
    const float* part_ml, float* att) {
  const int h = blockIdx.x, r = blockIdx.y, tid = threadIdx.x;
  if (r >= hdr->n_rows) return;
  const int qg_n = d.q_heads / d.kv_heads;
  const int j = h / qg_n, hh = h % qg_n;
  const int nc = (n_sel[r] + kQsaChunk - 1) / kQsaChunk;
  const int64_t pb = (static_cast<int64_t>(r) * d.kv_heads + j) * max_chunks;
  float M = -INFINITY;
  for (int c = 0; c < nc; ++c) M = fmaxf(M, part_ml[((pb + c) * qg_n + hh) * 2]);
  float L = 0.f, O = 0.f;
  for (int c = 0; c < nc; ++c) {
    const float f = expf(part_ml[((pb + c) * qg_n + hh) * 2] - M);
    L = fmaf(f, part_ml[((pb + c) * qg_n + hh) * 2 + 1], L);
    O = fmaf(f, part_o[((pb + c) * qg_n + hh) * d.hd + tid], O);
  }
  const float gate = qg[static_cast<int64_t>(r) * d.q_heads * d.hd * 2 + h * 2 * d.hd + d.hd + tid];
  att[static_cast<int64_t>(r) * d.q_heads * d.hd + h * d.hd + tid] = (O / L) * sigmoid_f(gate);
}

// ---- router top-n_used v2 ----------------------------------------------------------------------------------------
// S1 moe_route_kernel picks the top 10 by ten rounds of block arg-max (2 barriers each, 12.7 us per layer). v2 ranks:
// every expert's rank inside its warp (32 shuffles), the warps' best n_used go to shared memory, then each candidate's
// rank among the 16 x n_used candidates. Ties go to the lower expert id, as S1. The softmax (double, the same reduction
// tree as S1) and the renormalisation are S1's, so ids and weights are bit-identical to S1 for the same logits.
[[maybe_unused]] static __global__ void __launch_bounds__(512) moe_route2_kernel(
    const WindowHeader* hdr, const float* logits, const float* sh_logit, Dims d, int32_t* chosen, float* wts, float* sg,
    int fast_fp32 = -1, int tp_layer = -1, const uint64_t* tp_vram_ptr = nullptr,
    const uint64_t* tp_host_ptr = nullptr, uint32_t tp_expert_bytes = 0,
    uint64_t* tp_cell_ptr = nullptr, MoeStats* tp_stats = nullptr) {
  __shared__ double dsh[32];
  __shared__ float fsh[32];
  __shared__ float cand_v[16 * 16];
  __shared__ int cand_e[16 * 16];
  __shared__ double top_p[16];
  __shared__ int top_e[16];
  const int r = blockIdx.x, e = threadIdx.x, lane = e & 31, w = e >> 5, nw = blockDim.x >> 5;
  if (r >= hdr->n_rows) return;
  const int K = d.n_used;  // <= 16
  const float raw_lg = e < d.n_expert ? logits[static_cast<int64_t>(r) * d.n_expert + e] : -INFINITY;
  const float lg = isnan(raw_lg) ? -INFINITY : raw_lg;
  // max (as S1)
  float m = lg;
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, o));
  if (lane == 0) fsh[w] = m;
  __syncthreads();
  m = lane < nw ? fsh[lane] : -INFINITY;
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, o));
  const bool m_fin = isfinite(m);
#if VX_ARCH_SLOW_FP64
  if (use_fast_fp32_math(fast_fp32)) {
    const float pef = (e < d.n_expert && m_fin && isfinite(lg)) ? expf(lg - m) : 0.f;
    float sf = pef;
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) sf += __shfl_xor_sync(0xffffffffu, sf, o);
    __syncthreads();
    if (lane == 0) fsh[w] = sf;
    __syncthreads();
    sf = lane < nw ? fsh[lane] : 0.f;
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) sf += __shfl_xor_sync(0xffffffffu, sf, o);
    const float pf = (sf > 0.f && isfinite(sf)) ? (pef / sf) : 0.f;
    float* top_pf = reinterpret_cast<float*>(top_p);
    if (e < K) { top_e[e] = e; top_pf[e] = 0.f; }
    int wr = 0;
    for (int j = 0; j < 32; ++j) {
      const float v = __shfl_sync(0xffffffffu, lg, j);
      const int ej = (e & ~31) + j;
      wr += (v > lg || (v == lg && ej < e)) ? 1 : 0;
    }
    if (wr < K) cand_v[w * K + wr] = lg, cand_e[w * K + wr] = e;
    __syncthreads();
    if (e < nw * K) {
      const float v0 = cand_v[e];
      const int e0 = cand_e[e];
      int gr = 0;
      for (int j = 0; j < nw * K; ++j) {
        const float v = cand_v[j];
        const int ej = cand_e[j];
        gr += (v > v0 || (v == v0 && ej < e0)) ? 1 : 0;
      }
      if (gr < K && e0 >= 0 && e0 < d.n_expert) top_e[gr] = e0;
    }
    __syncthreads();
    for (int k = 0; k < K; ++k)
      if (e == top_e[k]) top_pf[k] = pf;
    __syncthreads();
    if (e == 0) {
      float top = 0.f;
      for (int k = 0; k < K; ++k) top += top_pf[k];
      unsigned long long own = 0, miss = 0;
      for (int k = 0; k < K; ++k) {
        const int ex = (top_e[k] >= 0 && top_e[k] < d.n_expert) ? top_e[k] : k;
        chosen[r * K + k] = ex;
        wts[r * K + k] = (top > 0.f && isfinite(top)) ? (top_pf[k] / top) : (1.f / static_cast<float>(K));
        if (tp_cell_ptr) {
          const int64_t idx = static_cast<int64_t>(tp_layer) * d.n_expert + ex;
          const uint64_t vp = tp_vram_ptr ? tp_vram_ptr[idx] : 0ull;
          const uint64_t hp = (!vp && tp_host_ptr) ? tp_host_ptr[idx] : 0ull;
          const uint64_t p = vp ? vp : hp;
          tp_cell_ptr[r * K + k] = p;
          if (p) { ++own; if (!vp) ++miss; }
        }
      }
      if (tp_cell_ptr && tp_stats) {
        if (own) atomicAdd(&tp_stats[tp_layer].cells, own);
        if (miss) {
          atomicAdd(&tp_stats[tp_layer].misses, miss);
          atomicAdd(&tp_stats[tp_layer].miss_bytes, miss * static_cast<unsigned long long>(tp_expert_bytes));
        }
      }
      sg[r] = sigmoid_f(sh_logit[r]);
    }
    return;
  }
#endif
  (void)fast_fp32;
  const double pe = (e < d.n_expert && m_fin && isfinite(lg)) ? exp(static_cast<double>(lg - m)) : 0.0;
  double s = pe;
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) s += __shfl_xor_sync(0xffffffffu, s, o);
  __syncthreads();
  if (lane == 0) dsh[w] = s;
  __syncthreads();
  s = lane < nw ? dsh[lane] : 0.0;
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) s += __shfl_xor_sync(0xffffffffu, s, o);
  const double p = (s > 0.0 && isfinite(s)) ? (pe / s) : 0.0;
  // Fast K-pass warp+block argmax peeling (bitwise identical tie-breaking, avoids O(32)+O(128) SMEM loops)
  if (e < K) { top_e[e] = e; top_p[e] = 0.0; }
  bool used = (e >= d.n_expert);
  for (int k = 0; k < K; ++k) {
    float bv = used ? -INFINITY : lg;
    int be = used ? 0x7fffffff : e;
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
      const float ov = __shfl_xor_sync(0xffffffffu, bv, o);
      const int oe = __shfl_xor_sync(0xffffffffu, be, o);
      if (ov > bv || (ov == bv && oe < be)) { bv = ov; be = oe; }
    }
    if (lane == 0) { cand_v[w] = bv; cand_e[w] = be; }
    __syncthreads();
    if (w == 0) {
      float wv = lane < nw ? cand_v[lane] : -INFINITY;
      int we = lane < nw ? cand_e[lane] : 0x7fffffff;
#pragma unroll
      for (int o = 8; o > 0; o >>= 1) {
        const float ov = __shfl_xor_sync(0xffffffffu, wv, o);
        const int oe = __shfl_xor_sync(0xffffffffu, we, o);
        if (ov > wv || (ov == wv && oe < we)) { wv = ov; we = oe; }
      }
      if (lane == 0) top_e[k] = (we >= 0 && we < d.n_expert) ? we : k;
    }
    __syncthreads();
    if (e == top_e[k]) {
      top_p[k] = p;
      used = true;
    }
  }
  __syncthreads();
  if (e == 0) {
    double top = 0;
    for (int k = 0; k < K; ++k) top += top_p[k];
    unsigned long long own = 0, miss = 0;
    for (int k = 0; k < K; ++k) {
      const int ex = top_e[k];
      chosen[r * K + k] = ex;
      wts[r * K + k] = (top > 0.0 && isfinite(top)) ? static_cast<float>(top_p[k] / top) : (1.f / static_cast<float>(K));
      if (tp_cell_ptr) {
        const int64_t idx = static_cast<int64_t>(tp_layer) * d.n_expert + ex;
        const uint64_t vp = tp_vram_ptr ? tp_vram_ptr[idx] : 0ull;
        const uint64_t hp = (!vp && tp_host_ptr) ? tp_host_ptr[idx] : 0ull;
        const uint64_t ptr = vp ? vp : hp;
        tp_cell_ptr[r * K + k] = ptr;
        if (ptr) { ++own; if (!vp) ++miss; }
      }
    }
    if (tp_cell_ptr && tp_stats) {
      if (own) atomicAdd(&tp_stats[tp_layer].cells, own);
      if (miss) {
        atomicAdd(&tp_stats[tp_layer].misses, miss);
        atomicAdd(&tp_stats[tp_layer].miss_bytes, miss * static_cast<unsigned long long>(tp_expert_bytes));
      }
    }
    sg[r] = sigmoid_f(sh_logit[r]);
  }
}

// Patch 8: 1-barrier 128-thread float4 MoE top-8 router (n_expert == 512, n_used == 8).
// Global softmax denominator cancels in top_p / sum(top_p), so only 8 exp(double) calls are needed (diff_c=0, max_dw=0).
// Optional fused tp_ep cell_ptr lookup runs 8 lanes in parallel with __ballot_sync stats.
inline bool moe_route_1bar_on() {
  static const bool on = [] {
    const char* e = std::getenv("VX_ROUTE_1BAR");
    return !(e && *e && e[0] == '0');
  }();
  return on;
}

template <int K>
[[maybe_unused]] static __global__ void __launch_bounds__(128, 8) moe_route_1bar_kernel(
    const WindowHeader* hdr, const float* __restrict__ logits, const float* __restrict__ sh_logit,
    Dims d, int32_t* __restrict__ chosen, float* __restrict__ wts, float* __restrict__ sg,
    int tp_layer = -1, const uint64_t* __restrict__ tp_vram_ptr = nullptr,
    const uint64_t* __restrict__ tp_host_ptr = nullptr, uint32_t tp_expert_bytes = 0,
    uint64_t* __restrict__ tp_cell_ptr = nullptr, MoeStats* __restrict__ tp_stats = nullptr,
    uint64_t mtp_exp_base = 0ull, uint64_t mtp_exp_blob = 0ull, int mtp_ep_lo = 0, int mtp_ep_hi = 0) {
  static_assert(K <= 16, "moe_route_1bar_kernel supports K <= 16");
  __shared__ float cand_v[4 * K];
  __shared__ int cand_e[4 * K];
  const int r = blockIdx.x;
  if (r >= hdr->n_rows) return;
  const int tid = threadIdx.x, lane = tid & 31, w = tid >> 5;
  const int e0 = tid * 4;
  const float* lrow = logits + static_cast<int64_t>(r) * d.n_expert;
  float v[4] = {-INFINITY, -INFINITY, -INFINITY, -INFINITY};
  if (e0 + 3 < d.n_expert) {
    const float4 v4 = __ldg(reinterpret_cast<const float4*>(lrow + e0));
    v[0] = isnan(v4.x) ? -INFINITY : v4.x;
    v[1] = isnan(v4.y) ? -INFINITY : v4.y;
    v[2] = isnan(v4.z) ? -INFINITY : v4.z;
    v[3] = isnan(v4.w) ? -INFINITY : v4.w;
  } else if (e0 < d.n_expert) {
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      if (e0 + j < d.n_expert) {
        const float lx = __ldg(lrow + e0 + j);
        v[j] = isnan(lx) ? -INFINITY : lx;
      }
    }
  }
  unsigned taken = 0u;

#pragma unroll
  for (int k = 0; k < K; ++k) {
    float lv = -INFINITY;
    int le = 0x7fffffff, lj = -1;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      if (!(taken & (1u << j))) {
        if (lj < 0 || v[j] > lv) { lv = v[j]; le = e0 + j; lj = j; }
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
    if (lane == 0) { cand_v[w * K + k] = bv; cand_e[w * K + k] = be; }
    if (be == le && lj >= 0) taken |= (1u << lj);
  }
  __syncthreads();
  if (w != 0) return;

  float c0 = cand_v[lane];
  int e0c = cand_e[lane];
  float c1 = (lane + 32 < 4 * K) ? cand_v[lane + 32] : -INFINITY;
  int e1c = (lane + 32 < 4 * K) ? cand_e[lane + 32] : 0x7fffffff;
  float my_tv = -INFINITY;
  int my_te = lane;
#pragma unroll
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
  const double p = (lane < K && m_fin && isfinite(my_tv)) ? exp(static_cast<double>(my_tv - m)) : 0.0;
  double top = p;
#pragma unroll
  for (int o = 8; o > 0; o >>= 1) top += __shfl_xor_sync(0xffffffffu, top, o);

  uint64_t ptr = 0ull, vp = 0ull;
  if (lane < K) {
    const int safe_e = (my_te >= 0 && my_te < d.n_expert) ? my_te : lane;
    chosen[r * K + lane] = safe_e;
    wts[r * K + lane] = (top > 0.0 && isfinite(top)) ? static_cast<float>(p / top) : (1.f / static_cast<float>(K));
    if (tp_cell_ptr) {
      if (mtp_exp_base != 0ull) {
        ptr = (safe_e >= mtp_ep_lo && safe_e < mtp_ep_hi)
            ? (mtp_exp_base + static_cast<uint64_t>(safe_e - mtp_ep_lo) * mtp_exp_blob) : 0ull;
      } else {
        const int64_t idx = static_cast<int64_t>(tp_layer) * d.n_expert + safe_e;
        vp = tp_vram_ptr ? tp_vram_ptr[idx] : 0ull;
        const uint64_t hp = (!vp && tp_host_ptr) ? tp_host_ptr[idx] : 0ull;
        ptr = vp ? vp : hp;
      }
      tp_cell_ptr[r * K + lane] = ptr;
    }
  }
  if (tp_cell_ptr && mtp_exp_base == 0ull && tp_stats) {
    const unsigned own_m = __ballot_sync(0xffffffffu, lane < K && ptr != 0ull);
    const unsigned miss_m = __ballot_sync(0xffffffffu, lane < K && ptr != 0ull && vp == 0ull);
    if (lane == 0) {
      const unsigned long long own = static_cast<unsigned long long>(__popc(own_m));
      const unsigned long long miss = static_cast<unsigned long long>(__popc(miss_m));
      if (own) atomicAdd(&tp_stats[tp_layer].cells, own);
      if (miss) {
        atomicAdd(&tp_stats[tp_layer].misses, miss);
        atomicAdd(&tp_stats[tp_layer].miss_bytes, miss * static_cast<unsigned long long>(tp_expert_bytes));
      }
    }
  }
  if (lane == 0) sg[r] = sigmoid_f(sh_logit[r]);
}

inline void launch_moe_route2(int R, const WindowHeader* hdr, const float* logits, const float* sh_logit,
                              Dims d, int32_t* chosen, float* wts, float* sg, int fast_fp32, cudaStream_t st,
                              int tp_layer = -1, const uint64_t* tp_vram_ptr = nullptr,
                              const uint64_t* tp_host_ptr = nullptr, uint32_t tp_expert_bytes = 0,
                              uint64_t* tp_cell_ptr = nullptr, MoeStats* tp_stats = nullptr,
                              uint64_t mtp_exp_base = 0ull, uint64_t mtp_exp_blob = 0ull,
                              int mtp_ep_lo = 0, int mtp_ep_hi = 0) {
  const bool ok_1bar_e = (d.n_expert > 0 && d.n_expert <= 512 && (d.n_expert % 4) == 0);
  if (moe_route_1bar_on() && ok_1bar_e && d.n_used == 8) {
    moe_route_1bar_kernel<8><<<R, 128, 0, st>>>(
        hdr, logits, sh_logit, d, chosen, wts, sg,
        tp_layer, tp_vram_ptr, tp_host_ptr, tp_expert_bytes, tp_cell_ptr, tp_stats,
        mtp_exp_base, mtp_exp_blob, mtp_ep_lo, mtp_ep_hi);
  } else if (moe_route_1bar_on() && ok_1bar_e && d.n_used == 10) {
    moe_route_1bar_kernel<10><<<R, 128, 0, st>>>(
        hdr, logits, sh_logit, d, chosen, wts, sg,
        tp_layer, tp_vram_ptr, tp_host_ptr, tp_expert_bytes, tp_cell_ptr, tp_stats,
        mtp_exp_base, mtp_exp_blob, mtp_ep_lo, mtp_ep_hi);
  } else {
    if (mtp_exp_base != 0ull || (tp_cell_ptr != nullptr && (tp_layer < 0 || !tp_vram_ptr)))
      vx::fail("dense_ops: launch_moe_route2 fallback cannot serve MTP/null-vram routing (n_expert={}, n_used={})",
               d.n_expert, d.n_used);
    moe_route2_kernel<<<R, 512, 0, st>>>(
        hdr, logits, sh_logit, d, chosen, wts, sg, fast_fp32,
        tp_layer, tp_vram_ptr, tp_host_ptr, tp_expert_bytes, tp_cell_ptr, tp_stats);
  }
}

// ---- HC mixing v2: two launches (S1: norm, down + inject GEMV, up GEMV, mix) --------------------------------------
// hc_down2: the stream RMSNorm folded into the down (+ inject) GEMV. Every block first sums x^2 of each stream for its
// window rows (warp ks takes steps ks, ks + 8, ...; lanes, then warps in a fixed order), so every block holds the same
// rr = 1 / sqrt(ss / H + eps) bits; then the GEMV reads x' = (x rr) w on the fly (the reference's normed[i], rounded the
// same way). Block 0 also stores rr for hc_up_mix2. BF16 weights, K = HC x H with H a multiple of 256; 8 step splits.
// The rr block (one 256-thread block, warp = ks): shared by hc_down2 and hc_norm2 so both hold the same rr bits.
template <int T>
__device__ __forceinline__ void hc_rr_block(const float* const (&xr)[T], const Dec<T_BF16>::Lane& L, int nsteps, int sps, int H, float eps,
                                            int n, float* rr_out, float (&red)[8][T][4], float (&rrs)[T][4]) {
  using D = Dec<T_BF16>;
  constexpr int KS = 8, HC = 4;
  const int lane = threadIdx.x & 31, ks = threadIdx.x >> 5;
  {
    float ss[T][HC];
#pragma unroll
    for (int t = 0; t < T; ++t)
#pragma unroll
      for (int k = 0; k < HC; ++k) ss[t][k] = 0.f;
    for (int st = ks; st < nsteps; st += KS) {
      const int k = st / sps;
#pragma unroll
      for (int t = 0; t < T; ++t) {
        const float4 x0 = __ldg(reinterpret_cast<const float4*>(xr[t] + st * D::SC + L.col[0]));
        const float4 x1 = __ldg(reinterpret_cast<const float4*>(xr[t] + st * D::SC + L.col[1]));
        float v = 0.f;
        v = fmaf(x0.x, x0.x, v), v = fmaf(x0.y, x0.y, v), v = fmaf(x0.z, x0.z, v), v = fmaf(x0.w, x0.w, v);
        v = fmaf(x1.x, x1.x, v), v = fmaf(x1.y, x1.y, v), v = fmaf(x1.z, x1.z, v), v = fmaf(x1.w, x1.w, v);
#pragma unroll
        for (int kk = 0; kk < HC; ++kk)
          if (kk == k) ss[t][kk] += v;
      }
    }
#pragma unroll
    for (int t = 0; t < T; ++t)
#pragma unroll
      for (int k = 0; k < HC; ++k) {
        const float v = group_sum<32>(ss[t][k]);
        if (lane == 0) red[ks][t][k] = v;
      }
    __syncthreads();
    if (threadIdx.x < T * HC) {
      const int t = threadIdx.x / HC, k = threadIdx.x % HC;
      float v = red[0][t][k];
      for (int q = 1; q < KS; ++q) v += red[q][t][k];
      const float r = 1.f / sqrtf(v / static_cast<float>(H) + eps);
      rrs[t][k] = r;
      if (blockIdx.x == 0 && t < n) rr_out[t * HC + k] = r;
    }
    __syncthreads();
  }
}

// One row group (rows o0 .. o0 + RW - 1) of hc_down2, decoded with DD (the down or the inject segment's format).
template <class DD, int T, int RW, bool PRE>
__device__ __forceinline__ void hc_down2_group(const GemvArgs& a, int o0, const float* const (&xr)[T], const float* nw,
                                               const float (&rrs)[T][4], int nsteps, int sps, int n, float* part) {
  constexpr int KS = 8;
  const int lane = threadIdx.x & 31, ks = threadIdx.x >> 5;
  const typename DD::Lane L = DD::lane_init(lane);
  const uint8_t* wrow[RW];
#pragma unroll
  for (int i = 0; i < RW; ++i) {
    int s, lo;
    seg_of(a, min(o0 + i, a.total_rows - 1), s, lo);
    wrow[i] = a.seg[s].w + static_cast<int64_t>(lo) * a.seg[s].row_bytes;
  }
  float acc[RW][T];
#pragma unroll
  for (int i = 0; i < RW; ++i)
#pragma unroll
    for (int t = 0; t < T; ++t) acc[i][t] = 0.f;
  for (int st = ks; st < nsteps; st += KS) {
    typename DD::Raw raw[RW];
#pragma unroll
    for (int i = 0; i < RW; ++i) DD::load(wrow[i] + st * DD::STEP_BYTES, L, raw[i]);
    typename DD::Sc sc[RW];
#pragma unroll
    for (int i = 0; i < RW; ++i) DD::scales(raw[i], L, sc[i]);
    const int k = st / sps;
#pragma unroll
    for (int g = 0; g < DD::G; ++g) {
      const int c = st * DD::SC + L.col[g];
      float4 xv[T];
      if constexpr (PRE) {
#pragma unroll
        for (int t = 0; t < T; ++t) xv[t] = __ldg(reinterpret_cast<const float4*>(xr[t] + c));
      } else {
        const float4 wv = __ldg(reinterpret_cast<const float4*>(nw + c));
#pragma unroll
        for (int t = 0; t < T; ++t) {
          const float4 x = __ldg(reinterpret_cast<const float4*>(xr[t] + c));
          const float r = rrs[t][k];
          xv[t] = make_float4(__fmul_rn(__fmul_rn(x.x, r), wv.x), __fmul_rn(__fmul_rn(x.y, r), wv.y),
                              __fmul_rn(__fmul_rn(x.z, r), wv.z), __fmul_rn(__fmul_rn(x.w, r), wv.w));
        }
      }
#pragma unroll
      for (int i = 0; i < RW; ++i) {
        float w[4];
        DD::dec4(raw[i], sc[i], L, g, w);
#pragma unroll
        for (int t = 0; t < T; ++t) {
          float v = acc[i][t];
          v = fmaf(w[0], xv[t].x, v);
          v = fmaf(w[1], xv[t].y, v);
          v = fmaf(w[2], xv[t].z, v);
          v = fmaf(w[3], xv[t].w, v);
          acc[i][t] = v;
        }
      }
    }
  }
#pragma unroll
  for (int i = 0; i < RW; ++i)
#pragma unroll
    for (int t = 0; t < T; ++t) {
      const float v = group_sum<32>(acc[i][t]);
      if (lane == 0) part[(ks * RW + i) * T + t] = v;
    }
  __syncthreads();
  if (ks == 0 && lane < RW * T) {
    const int i = lane / T, t = lane % T, o = o0 + i;
    if (o < a.total_rows && t < n) {
      float v = part[(0 * RW + i) * T + t];
      for (int q = 1; q < KS; ++q) v += part[(q * RW + i) * T + t];
      int s, lo;
      seg_of(a, o, s, lo);
      a.seg[s].y[static_cast<int64_t>(t) * a.seg[s].ldy + lo] = epilogue(a.seg[s].epi, v);
    }
  }
  __syncthreads();
}

// PRE = false: the fused form above. PRE = true (bucket 8 by default, after hc_norm2): x' is read from xn (row t at xn + t
// ldn, written by hc_norm2 with the same rr and the same two roundings), so every output has the fused form's bits; the
// per-block x' conversion (2 FMUL per element and window row, which doubled the FP32 work of the BF16 GEMV at T >= 4)
// is done once.
// F = BF16 or Q8_0 (the two HC weight formats: IQ3_S files BF16, UD files Q8_0). Their wide decoders map lane l to
// columns 8 l .. 8 l + 7 of a 256-column step alike, so the rr block is the same code (and bits) for both. F2 = the
// inject segment's format (UD files: F32; hc_q8 load conversion: BF16 inject next to Q8_0 down): row groups at or past the
// down segment's rows (block-uniform; the launcher requires seg[0].rows % RW == 0) decode with Dec<F2>.
template <int F, int T, int RW, bool PRE = false, int F2 = F>
__global__ void __launch_bounds__(256, T == 8 ? 1 : 2) hc_down2_kernel(const GemvArgs a, const float* nw, float eps, int H, float* rr_out,
                                                       const float* xn = nullptr, int ldn = 0) {
  using D = Dec<F>;
  static_assert(D::SC == Dec<T_BF16>::SC && D::G == 2, "hc_down2: the rr block assumes the BF16 lane / step map");
  static_assert(Dec<F2>::SC == D::SC && Dec<F2>::G == 2, "hc_down2: inject format with another step map");
  constexpr int KS = 8, HC = 4;
  __shared__ float red[KS][T][HC];
  __shared__ float rrs[T][HC];
  __shared__ float part[KS * RW * T];
  const int lane = threadIdx.x & 31;
  const int n = active_rows(a.hdr, a.rows, T);
  const float* xr[T];
#pragma unroll
  for (int t = 0; t < T; ++t) xr[t] = PRE ? xn + static_cast<int64_t>(t) * ldn : a.x + static_cast<int64_t>(t < n ? t : 0) * a.ldx;
  const int nsteps = a.ncols / D::SC, sps = H / D::SC;  // steps per stream
  if constexpr (!PRE) hc_rr_block<T>(xr, Dec<T_BF16>::lane_init(lane), nsteps, sps, H, eps, n, rr_out, red, rrs);
  const int nblk = (a.total_rows + RW - 1) / RW;
  for (int bg = blockIdx.x; bg < nblk; bg += gridDim.x) {
    const int o0 = bg * RW;
    if constexpr (F2 != F) {
      if (o0 >= a.seg[0].rows) {
        hc_down2_group<Dec<F2>, T, RW, PRE>(a, o0, xr, nw, rrs, nsteps, sps, n, part);
        continue;
      }
    }
    hc_down2_group<D, T, RW, PRE>(a, o0, xr, nw, rrs, nsteps, sps, n, part);
  }
}

// hc_up_mix2: the up GEMV (K = down rows, BF16) with the mix as its output stage. A warp owns one element i of the
// block input; its 4 lane groups of 8 compute up rows i, H + i, 2H + i, 3H + i (the 4 streams' mixing logits) and lane
// 0 forms mixed[i] = sum_s sigmoid(mw_s) normed_s[i] / 4 with normed = (hyper rr) w as hc_down2 / the reference.
template <int F, int T>
__global__ void __launch_bounds__(256) hc_up_mix2_kernel(const WindowHeader* hdr, int rows_fallback, const uint8_t* wup, int64_t row_bytes,
                                                         int K, const float* tin, int ldt, const float* hyper, const float* rr,
                                                         const float* nw, int H, float* mixed) {
  using U = Unit<F>;
  constexpr int LPR = 8, HC = 4;
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, li = lane % LPR, sidx = lane / LPR;
  const int i = blockIdx.x * 8 + warp;
  const bool valid = i < H;
  const int ic = valid ? i : H - 1;
  const int n = active_rows(hdr, rows_fallback, T);
  const float* xr[T];
#pragma unroll
  for (int t = 0; t < T; ++t) xr[t] = tin + static_cast<int64_t>(t < n ? t : 0) * ldt;
  float acc[T];
#pragma unroll
  for (int t = 0; t < T; ++t) acc[t] = 0.f;
  const uint8_t* row = wup + static_cast<int64_t>(sidx * H + ic) * row_bytes;
  const int nu = K / U::UC;
  for (int u = li; u < nu; u += LPR) {
    float w[U::UC];
    U::dec(row, u, w);
#pragma unroll
    for (int c4 = 0; c4 < U::UC / 4; ++c4) {
#pragma unroll
      for (int t = 0; t < T; ++t) {
        const float4 xv = __ldg(reinterpret_cast<const float4*>(xr[t] + U::UC * u) + c4);
        float v = acc[t];
        v = fmaf(w[4 * c4], xv.x, v);
        v = fmaf(w[4 * c4 + 1], xv.y, v);
        v = fmaf(w[4 * c4 + 2], xv.z, v);
        v = fmaf(w[4 * c4 + 3], xv.w, v);
        acc[t] = v;
      }
    }
  }
  // lane t (< T) forms window row t: it gathers the 4 streams' logits of its row from the groups' lanes 0, 8, 16, 24
  float mw[HC] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
  for (int t = 0; t < T; ++t) {
    const float v = group_sum<LPR>(acc[t]);
#pragma unroll
    for (int s = 0; s < HC; ++s) {
      const float m = __shfl_sync(0xffffffffu, v, s * LPR);
      if (lane == t) mw[s] = m;
    }
  }
  if (lane < T && valid && lane < n) {
    const int t = lane;
    float m = 0.f;
#pragma unroll
    for (int s = 0; s < HC; ++s) {
      const float nrm = __fmul_rn(__fmul_rn(hyper[static_cast<int64_t>(t) * HC * H + s * H + i], rr[t * HC + s]), nw[s * H + i]);
      m += sigmoid_f(mw[s]) * nrm;
    }
    mixed[static_cast<int64_t>(t) * H + i] = m / static_cast<float>(HC);
  }
}

// hc_up_mix2 for Q8_0 weights with shared-memory staging: hc_up_mix2_kernel<Q8_0, T>'s lane partition (units
// li, li + 8), decode values, FMA order and butterfly - so its bits - with the block's 8 x 4 weight rows (stream s: rows
// s H + i0 .. + 7, contiguous) and the T x K input staged once per block. The input rows are padded to 36 floats per
// 32-value unit, so the 8 lanes of a row group read their units 4 banks apart (one wavefront per float4 load; the
// engine kernel's __ldg of units 128 B apart touched 8 lines per load, a cost proportional to T). A unit's 34 bytes are
// read as aligned 32-bit shared words + funnel shifts (V100 1530 MHz:
// T 1 / 2 / 4 / 8 = 16.5 / 23.6 / 39.6 / 69.8 us -> 13.3 / 14.9 / 18.5 / 30.5 us, every output bit-identical).
// Needs K / 32 even (4-byte aligned 34-byte-block rows); other shapes keep hc_up_mix2_kernel.
inline constexpr int kHcUpPad = 36;
inline size_t hc_up_q8s_smem(int T, int K, int64_t row_bytes) {
  return 4 * static_cast<size_t>(8 * row_bytes + 16) + sizeof(float) * static_cast<size_t>(T) * (K / 32) * kHcUpPad;
}
inline bool hc_up_q8s_supported(int K, int64_t row_bytes, int T = 8) {
  return K > 0 && K % 64 == 0 && row_bytes == static_cast<int64_t>(K / 32) * 34 &&
         hc_up_q8s_smem(T, K, row_bytes) <= 48ull * 1024ull;
}
inline bool hc_q8_prmt_on() {
  static const bool on = [] {
    if (const char* e = std::getenv("VX_HC_Q8_PRMT")) return e[0] != '0';
    if (const char* e = std::getenv("VX_H8_ALL_T")) return e[0] != '0';
    if (const char* e = std::getenv("VX_H8_UPM6")) return e[0] == '1' || e[0] == '2';
    return true;
  }();
  return on;
}
template <int T, bool FastUnpack = false>
__global__ void __launch_bounds__(256) hc_up_mix2_q8s_kernel(const WindowHeader* hdr, int rows_fallback, const uint8_t* wup, int64_t row_bytes,
                                                             int K, const float* tin, int ldt, const float* hyper, const float* rr,
                                                             const float* nw, int H, float* mixed, int row_off = 0) {
  constexpr int LPR = 8, HC = 4;
  extern __shared__ __align__(16) uint8_t hcu_smem[];
  const int rb = static_cast<int>(row_bytes), nu = K / 32, sws = (8 * rb + 16) / 4;
  uint32_t* sw = reinterpret_cast<uint32_t*>(hcu_smem);                                 // [HC][sws]
  float* sx = reinterpret_cast<float*>(hcu_smem + static_cast<size_t>(HC) * sws * 4);  // [T][nu * kHcUpPad]
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, li = lane % LPR, sidx = lane / LPR;
  const int i0 = blockIdx.x * 8, i = i0 + warp;
  const bool valid = i < H;
  const int n_total = active_rows(hdr, rows_fallback, row_off + T);
  const int n = n_total > row_off ? min(T, n_total - row_off) : 0;
  if (row_off > 0 && n == 0) return;
  tin += static_cast<int64_t>(row_off) * ldt;
  hyper += static_cast<int64_t>(row_off) * HC * H;
  rr += row_off * HC;
  mixed += static_cast<int64_t>(row_off) * H;
  const int nrow = min(8, H - i0);
  for (int s = 0; s < HC; ++s) {
    const uint32_t* src = reinterpret_cast<const uint32_t*>(wup + (static_cast<int64_t>(s) * H + i0) * row_bytes);
    const int nw4 = nrow * rb / 4;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    for (int k = threadIdx.x; k < nw4; k += blockDim.x) {
      const uint32_t sp = static_cast<uint32_t>(__cvta_generic_to_shared(&sw[s * sws + k]));
      asm volatile("cp.async.ca.shared.global [%0], [%1], 4;\n" :: "r"(sp), "l"(src + k));
    }
#else
    for (int k = threadIdx.x; k < nw4; k += blockDim.x) sw[s * sws + k] = wld(src + k);
#endif
  }
#pragma unroll
  for (int t = 0; t < T; ++t) {
    const float* src = tin + static_cast<int64_t>(t < n ? t : 0) * ldt;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    for (int k = threadIdx.x; k < K; k += blockDim.x) {
      const uint32_t sp = static_cast<uint32_t>(__cvta_generic_to_shared(&sx[t * nu * kHcUpPad + (k >> 5) * kHcUpPad + (k & 31)]));
      asm volatile("cp.async.ca.shared.global [%0], [%1], 4;\n" :: "r"(sp), "l"(src + k));
    }
#else
    for (int k = threadIdx.x; k < K; k += blockDim.x) sx[t * nu * kHcUpPad + (k >> 5) * kHcUpPad + (k & 31)] = __ldg(src + k);
#endif
  }
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  asm volatile("cp.async.commit_group;\ncp.async.wait_group 0;\n" ::: "memory");
#endif
  __syncthreads();
  float acc[T];
#pragma unroll
  for (int t = 0; t < T; ++t) acc[t] = 0.f;
  const int rowb = (valid ? warp : nrow - 1) * rb;  // byte offset of this lane's row in its stream's words
  for (int u = li; u < nu; u += LPR) {
    const int o = rowb + 34 * u, w0 = sidx * sws + (o >> 2);
    const uint32_t sh = static_cast<uint32_t>(o & 3) * 8;
    uint32_t W[10];
#pragma unroll
    for (int k = 0; k < 10; ++k) W[k] = sw[w0 + k];
    uint32_t B[9];  // the unit's bytes 4k .. 4k + 3
#pragma unroll
    for (int k = 0; k < 9; ++k) B[k] = __funnelshift_r(W[k], W[k + 1], sh);
    const float d = f16f(B[0] & 0xffffu);
    float w[32];
    if constexpr (FastUnpack) {
#pragma unroll
      for (int k = 0; k < 9; ++k) B[k] ^= 0x80808080u;
#pragma unroll
      for (int m = 0; m < 32; ++m) {  // V100 LOP3 + PRMT + FADD (0x4B000000 magic, 0-ULP bit-identical)
        const int bb = 2 + m;
        w[m] = __fmul_rn(u8f_minus<128>(B[bb >> 2], bb & 3), d);
      }
    } else {
#pragma unroll
      for (int m = 0; m < 32; ++m) {  // Unit<Q8_0>::dec: signed byte 2 + m times d
        const int bb = 2 + m;
        w[m] = __fmul_rn(static_cast<float>(static_cast<int8_t>((B[bb >> 2] >> (8 * (bb & 3))) & 0xffu)), d);
      }
    }
#pragma unroll
    for (int c4 = 0; c4 < 8; ++c4) {
#pragma unroll
      for (int t = 0; t < T; ++t) {
        const float4 xv = *reinterpret_cast<const float4*>(&sx[t * nu * kHcUpPad + kHcUpPad * u + 4 * c4]);
        float v = acc[t];
        v = fmaf(w[4 * c4], xv.x, v);
        v = fmaf(w[4 * c4 + 1], xv.y, v);
        v = fmaf(w[4 * c4 + 2], xv.z, v);
        v = fmaf(w[4 * c4 + 3], xv.w, v);
        acc[t] = v;
      }
    }
  }
  float mw[HC] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
  for (int t = 0; t < T; ++t) {
    const float v = group_sum<LPR>(acc[t]);
#pragma unroll
    for (int s = 0; s < HC; ++s) {
      const float m = __shfl_sync(0xffffffffu, v, s * LPR);
      if (lane == t) mw[s] = m;
    }
  }
  if (lane < T && valid && lane < n) {
    const int t = lane;
    float m = 0.f;
#pragma unroll
    for (int s = 0; s < HC; ++s) {
      const float nrm = __fmul_rn(__fmul_rn(hyper[static_cast<int64_t>(t) * HC * H + s * H + i], rr[t * HC + s]), nw[s * H + i]);
      m += sigmoid_f(mw[s]) * nrm;
    }
    mixed[static_cast<int64_t>(t) * H + i] = m / static_cast<float>(HC);
  }
}

// hc_up_mix2 for Q8_0, direct global-to-register weight loads: hc_up_mix2_q8s_kernel's lane partition (units li, li + 8),
// decode, FMA order and butterfly - so its bits - but each lane loads its own units' words from global memory first
// (10 aligned words per unit, funnel-shifted at use) instead of the block staging all 8 x 4 weight rows in shared memory
// behind a barrier; only the T x K input is staged. The weight loads are in flight while the input is staged.
// On V100 (1530 MHz): T 1 / 2 / 4 / 8 =
// 13.59 / 13.72 / 18.14 / 28.75 us (q8s) -> 10.69 / 12.08 / 15.19 / 21.49 us, every output word equal.
// Needs hc_up_q8s_supported and K <= 512 (at most 2 units per lane); other shapes keep hc_up_mix2_q8s_kernel.
inline int g_hc_up_direct = 1;  // 1 = hc_up_mix2_q8d_kernel where it serves and VX_HC_UP_DIRECT=1; else q8s
inline bool hc_up_direct_on() {
  static const bool on = [] { const char* v = std::getenv("VX_HC_UP_DIRECT"); return !(v && v[0] == '0'); }();
  return g_hc_up_direct && on;
}
inline bool hc_up_q8d_supported(int K, int64_t row_bytes) { return hc_up_q8s_supported(K, row_bytes) && K <= 512; }
inline size_t hc_up_q8d_smem(int T, int K) { return sizeof(float) * static_cast<size_t>(T) * (K / 32) * kHcUpPad; }
template <int T, bool FastUnpack = false>
__global__ void __launch_bounds__(256) hc_up_mix2_q8d_kernel(const WindowHeader* hdr, int rows_fallback, const uint8_t* wup, int64_t row_bytes,
                                                             int K, const float* tin, int ldt, const float* hyper, const float* rr,
                                                             const float* nw, int H, float* mixed, int row_off = 0) {
  constexpr int LPR = 8, HC = 4, MU = 2;
  extern __shared__ __align__(16) float hcd_sx[];  // [T][nu * kHcUpPad]
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, li = lane % LPR, sidx = lane / LPR;
  const int i = blockIdx.x * 8 + warp;
  const bool valid = i < H;
  const int n_total = active_rows(hdr, rows_fallback, row_off + T);
  const int n = n_total > row_off ? min(T, n_total - row_off) : 0;
  if (row_off > 0 && n == 0) return;
  tin += static_cast<int64_t>(row_off) * ldt;
  hyper += static_cast<int64_t>(row_off) * HC * H;
  rr += row_off * HC;
  mixed += static_cast<int64_t>(row_off) * H;
  const int nu = K / 32;
  const uint8_t* row = wup + (static_cast<int64_t>(sidx) * H + (valid ? i : H - 1)) * row_bytes;  // 4-aligned (supported)
  // 9 words cover the unit (its bytes 0..33 sit at aligned bytes 0..33 or 2..35): word 9 would only feed bytes 34..35 of
  // B[8], which the decode never reads - and for the matrix's last unit it would lie past the weights' end
  uint32_t W[MU][10];
#pragma unroll
  for (int m = 0; m < MU; ++m) {
    const int u = li + LPR * m;
    W[m][9] = 0u;
    if (u < nu) {
      const uint32_t* q = reinterpret_cast<const uint32_t*>(row + ((34 * u) & ~3));
#pragma unroll
      for (int k = 0; k < 9; ++k) W[m][k] = wld(q + k);
    }
  }
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
#pragma unroll
  for (int t = 0; t < T; ++t) {
    const float* src = tin + static_cast<int64_t>(t < n ? t : 0) * ldt;
    for (int k = threadIdx.x; k < K; k += blockDim.x) {
      const uint32_t sm_addr = static_cast<uint32_t>(__cvta_generic_to_shared(hcd_sx + t * nu * kHcUpPad + (k >> 5) * kHcUpPad + (k & 31)));
      asm volatile("cp.async.ca.shared.global [%0], [%1], 4;\n" :: "r"(sm_addr), "l"(src + k));
    }
  }
  asm volatile("cp.async.commit_group;\ncp.async.wait_group 0;\n");
#else
#pragma unroll
  for (int t = 0; t < T; ++t) {
    const float* src = tin + static_cast<int64_t>(t < n ? t : 0) * ldt;
    for (int k = threadIdx.x; k < K; k += blockDim.x) hcd_sx[t * nu * kHcUpPad + (k >> 5) * kHcUpPad + (k & 31)] = __ldg(src + k);
  }
#endif
  __syncthreads();
  float acc[T];
#pragma unroll
  for (int t = 0; t < T; ++t) acc[t] = 0.f;
#pragma unroll
  for (int m = 0; m < MU; ++m) {
    const int u = li + LPR * m;
    if (u >= nu) break;
    const uint32_t sh = static_cast<uint32_t>((34 * u) & 3) * 8;
    uint32_t B[9];  // the unit's bytes 4k .. 4k + 3
#pragma unroll
    for (int k = 0; k < 9; ++k) B[k] = __funnelshift_r(W[m][k], W[m][k + 1], sh);
    const float d = f16f(B[0] & 0xffffu);
    float w[32];
    if constexpr (FastUnpack) {
#pragma unroll
      for (int k = 0; k < 9; ++k) B[k] ^= 0x80808080u;
#pragma unroll
      for (int q = 0; q < 32; ++q) {  // V100 LOP3 + PRMT + FADD (0x4B000000 magic, 0-ULP bit-identical)
        const int bb = 2 + q;
        w[q] = __fmul_rn(u8f_minus<128>(B[bb >> 2], bb & 3), d);
      }
    } else {
#pragma unroll
      for (int q = 0; q < 32; ++q) {  // Unit<Q8_0>::dec: signed byte 2 + q times d
        const int bb = 2 + q;
        w[q] = __fmul_rn(static_cast<float>(static_cast<int8_t>((B[bb >> 2] >> (8 * (bb & 3))) & 0xffu)), d);
      }
    }
#pragma unroll
    for (int c4 = 0; c4 < 8; ++c4) {
#pragma unroll
      for (int t = 0; t < T; ++t) {
        const float4 xv = *reinterpret_cast<const float4*>(&hcd_sx[t * nu * kHcUpPad + kHcUpPad * u + 4 * c4]);
        float v = acc[t];
        v = fmaf(w[4 * c4], xv.x, v);
        v = fmaf(w[4 * c4 + 1], xv.y, v);
        v = fmaf(w[4 * c4 + 2], xv.z, v);
        v = fmaf(w[4 * c4 + 3], xv.w, v);
        acc[t] = v;
      }
    }
  }
  float mw[HC] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
  for (int t = 0; t < T; ++t) {
    const float v = group_sum<LPR>(acc[t]);
#pragma unroll
    for (int s = 0; s < HC; ++s) {
      const float m = __shfl_sync(0xffffffffu, v, s * LPR);
      if (lane == t) mw[s] = m;
    }
  }
  if (lane < T && valid && lane < n) {
    const int t = lane;
    float m = 0.f;
#pragma unroll
    for (int s = 0; s < HC; ++s) {
      const float nrm = __fmul_rn(__fmul_rn(hyper[static_cast<int64_t>(t) * HC * H + s * H + i], rr[t * HC + s]), nw[s * H + i]);
      m += sigmoid_f(mw[s]) * nrm;
    }
    mixed[static_cast<int64_t>(t) * H + i] = m / static_cast<float>(HC);
  }
}

// hc_norm2 (before hc_down2<PRE>): block (s, t) forms window row t's rr with hc_rr_block on that row alone - each row's
// sum is independent of the other rows', so these are hc_down2's bits - block (0, t) stores it, then the block writes
// slice s of row t's x' = (x rr) w (rows past n from row 0, like hc_down2). Grid (kNorm2Slices, T): one row per block
// instead of all T rows per block.
inline constexpr int kNorm2Slices = 4;
template <int T>
__global__ void __launch_bounds__(256) hc_norm2_kernel(const GemvArgs a, const float* nw, float eps, int H, float* rr_out, float* xn, int ldn) {
  using D = Dec<T_BF16>;
  constexpr int HC = 4;
  __shared__ float red[8][1][HC];
  __shared__ float rrs[1][HC];
  const int lane = threadIdx.x & 31, t = blockIdx.y;
  const int n = active_rows(a.hdr, a.rows, T);
  const typename D::Lane L = D::lane_init(lane);
  const float* xr[1] = {a.x + static_cast<int64_t>(t < n ? t : 0) * a.ldx};
  hc_rr_block<1>(xr, L, a.ncols / D::SC, H / D::SC, H, eps, n - t, rr_out + t * HC, red, rrs);  // stores rr of row t (< n)
  const int n4 = a.ncols / 4, per = (n4 + gridDim.x - 1) / gridDim.x, e1 = min(n4, (blockIdx.x + 1) * per);
  for (int e = blockIdx.x * per + threadIdx.x; e < e1; e += blockDim.x) {
    const int c = 4 * e, k = c / H;
    const float4 x = __ldg(reinterpret_cast<const float4*>(xr[0] + c)), wv = __ldg(reinterpret_cast<const float4*>(nw + c));
    const float r = rrs[0][k];
    *reinterpret_cast<float4*>(xn + static_cast<int64_t>(t) * ldn + c) =
        make_float4(__fmul_rn(__fmul_rn(x.x, r), wv.x), __fmul_rn(__fmul_rn(x.y, r), wv.y), __fmul_rn(__fmul_rn(x.z, r), wv.z),
                    __fmul_rn(__fmul_rn(x.w, r), wv.w));
  }
}

// hc_norm2s (VX_HC_NORM2_SLICE=1): hc_norm2 variant whose block (s, t) reads stream s of row t only.
// With kNorm2Slices == HC and ncols == HC H (the launcher checks), slice s of row t's x' is stream s, so the block needs that
// stream's rr alone; hc_norm2's hc_rr_block reads the whole row (40 KB at H 2560) for all four streams. The sum keeps
// hc_rr_block's order for stream s: warp ks walks the steps ks, ks + 8, ... of the whole row and adds those of stream s
// (st / sps == s) in ascending order (v = fmaf chain over the lane's 8 values, then ss += v), lanes by group_sum<32>,
// warps 0..7 in order, r = 1 / sqrtf(sum / H + eps) -> the same rr bits, the same x' bits. Block (s, t) stores rr[t][s]
// (hc_norm2: block (0, t) stores all four, the same values).
template <int T>
__global__ void __launch_bounds__(256) hc_norm2s_kernel(const GemvArgs a, const float* nw, float eps, int H, float* rr_out, float* xn, int ldn) {
  using D = Dec<T_BF16>;
  constexpr int HC = 4, KS = 8;
  __shared__ float red[KS];
  __shared__ float rrs;
  const int lane = threadIdx.x & 31, ks = threadIdx.x >> 5, t = blockIdx.y, s = blockIdx.x;
  const int n = active_rows(a.hdr, a.rows, T);
  const typename D::Lane L = D::lane_init(lane);
  const float* xr = a.x + static_cast<int64_t>(t < n ? t : 0) * a.ldx;
  const int sps = H / D::SC, st0 = s * sps, st1 = st0 + sps;
  float ss = 0.f;
  for (int st = st0 + ((ks - st0) % KS + KS) % KS; st < st1; st += KS) {  // hc_rr_block's steps of stream s, same order
    const float4 x0 = __ldg(reinterpret_cast<const float4*>(xr + st * D::SC + L.col[0]));
    const float4 x1 = __ldg(reinterpret_cast<const float4*>(xr + st * D::SC + L.col[1]));
    float v = 0.f;
    v = fmaf(x0.x, x0.x, v), v = fmaf(x0.y, x0.y, v), v = fmaf(x0.z, x0.z, v), v = fmaf(x0.w, x0.w, v);
    v = fmaf(x1.x, x1.x, v), v = fmaf(x1.y, x1.y, v), v = fmaf(x1.z, x1.z, v), v = fmaf(x1.w, x1.w, v);
    ss += v;
  }
  {
    const float v = group_sum<32>(ss);
    if (lane == 0) red[ks] = v;
  }
  __syncthreads();
  if (threadIdx.x == 0) {
    float v = red[0];
    for (int q = 1; q < KS; ++q) v += red[q];
    const float r = 1.f / sqrtf(v / static_cast<float>(H) + eps);
    rrs = r;
    if (t < n) rr_out[t * HC + s] = r;
  }
  __syncthreads();
  const int n4 = a.ncols / 4, per = (n4 + gridDim.x - 1) / gridDim.x, e1 = min(n4, (blockIdx.x + 1) * per);
  const float r = rrs;
  for (int e = blockIdx.x * per + threadIdx.x; e < e1; e += blockDim.x) {
    const int c = 4 * e;
    const float4 x = __ldg(reinterpret_cast<const float4*>(xr + c)), wv = __ldg(reinterpret_cast<const float4*>(nw + c));
    *reinterpret_cast<float4*>(xn + static_cast<int64_t>(t) * ldn + c) =
        make_float4(__fmul_rn(__fmul_rn(x.x, r), wv.x), __fmul_rn(__fmul_rn(x.y, r), wv.y), __fmul_rn(__fmul_rn(x.z, r), wv.z),
                    __fmul_rn(__fmul_rn(x.w, r), wv.w));
  }
}
inline bool hc_norm2_slice_on() {
  static const bool on = [] { const char* e = std::getenv("VX_HC_NORM2_SLICE"); return !(e && e[0] == '0'); }();
  return on;
}

// xn (optional, T x ldn floats, ldn >= ncols, 16-byte aligned rows): with it, buckets T >= g_hc_pre_min_t run hc_norm2 +
// hc_down2<PRE> (same bits as the fused form, which every bucket can run: one batch-invariant bit class for all R). Bucket 8 only:
// per 96 HC mixes, PRE at T 4 adds launch overhead whereas at T 8 the fused form
// costs +2.5 ms (the x' conversion); research switch for the bit test of T 4.
inline int g_hc_pre_min_t = 8;
// Q8_0 HC weights (hc_q8 / UD files): PRE from bucket 4 (V100: T 4 fused 29.3 us ->
// norm2 + down2<PRE> 20.5 us, T 2 17.5 -> 16.8, T 1 13.4 -> 15.1; bits identical in every case)
inline int g_hc_pre_min_t_q8 = 4;
template <int F, int F2 = F>
inline int launch_hc_down2_f(const GemvArgs& a, const float* nw, float eps, int H, float* rr_out, int T, cudaStream_t st, float* xn,
                              int ldn) {
  const int RW = 2;
  const int blocks = (a.total_rows + RW - 1) / RW;
  const int pre_t = F == T_Q8_0 ? g_hc_pre_min_t_q8 : g_hc_pre_min_t;
  // bucket 3: Q8_0 takes PRE there too (norm2 + PRE + up is faster than fused)
  const bool pre3 = F == T_Q8_0 && T == 3;
  // With VX_HC_NORM2_SLICE=1 (hc_norm2s), Q8_0 buckets 1 and 2 take PRE as well (faster and smaller instruction footprint,
  // bit-identical output)
  const bool pre12 = F == T_Q8_0 && (T == 1 || T == 2) && hc_norm2_slice_on() && kNorm2Slices == 4 && a.ncols == 4 * H;
  if ((pre3 || pre12 || (T >= pre_t && (T == 4 || T == 8))) && xn) {  // PRE forms exist for buckets 3, 4 and 8 (+ 1, 2)
    const bool n2s = hc_norm2_slice_on() && kNorm2Slices == 4 && a.ncols == 4 * H;  // per-stream slice norm (same bits)
    int norm2s_t = 0;  // host launch metadata only; the device kernels and arguments are unchanged
    if (T == 1) {
      hc_norm2s_kernel<1><<<dim3(kNorm2Slices, 1), 256, 0, st>>>(a, nw, eps, H, rr_out, xn, ldn);
      norm2s_t = 1;
      hc_down2_kernel<F, 1, 2, true, F2><<<blocks, 256, 0, st>>>(a, nw, eps, H, rr_out, xn, ldn);
    } else if (T == 2) {
      hc_norm2s_kernel<2><<<dim3(kNorm2Slices, 2), 256, 0, st>>>(a, nw, eps, H, rr_out, xn, ldn);
      norm2s_t = 2;
      hc_down2_kernel<F, 2, 2, true, F2><<<blocks, 256, 0, st>>>(a, nw, eps, H, rr_out, xn, ldn);
    } else if (T == 3) {
      if (n2s) {
        hc_norm2s_kernel<3><<<dim3(kNorm2Slices, 3), 256, 0, st>>>(a, nw, eps, H, rr_out, xn, ldn);
        norm2s_t = 3;
      }
      else hc_norm2_kernel<3><<<dim3(kNorm2Slices, 3), 256, 0, st>>>(a, nw, eps, H, rr_out, xn, ldn);
      hc_down2_kernel<F, 3, 2, true, F2><<<blocks, 256, 0, st>>>(a, nw, eps, H, rr_out, xn, ldn);
    } else if (T == 4) {
      if (n2s) {
        hc_norm2s_kernel<4><<<dim3(kNorm2Slices, 4), 256, 0, st>>>(a, nw, eps, H, rr_out, xn, ldn);
        norm2s_t = 4;
      }
      else hc_norm2_kernel<4><<<dim3(kNorm2Slices, 4), 256, 0, st>>>(a, nw, eps, H, rr_out, xn, ldn);
      hc_down2_kernel<F, 4, 2, true, F2><<<blocks, 256, 0, st>>>(a, nw, eps, H, rr_out, xn, ldn);
    } else {
      if (n2s) {
        hc_norm2s_kernel<8><<<dim3(kNorm2Slices, 8), 256, 0, st>>>(a, nw, eps, H, rr_out, xn, ldn);
        norm2s_t = 8;
      }
      else hc_norm2_kernel<8><<<dim3(kNorm2Slices, 8), 256, 0, st>>>(a, nw, eps, H, rr_out, xn, ldn);
      hc_down2_kernel<F, 8, 2, true, F2><<<blocks, 256, 0, st>>>(a, nw, eps, H, rr_out, xn, ldn);
    }
    return norm2s_t;
  }
  switch (T) {
    case 1: hc_down2_kernel<F, 1, 2, false, F2><<<blocks, 256, 0, st>>>(a, nw, eps, H, rr_out); break;
    case 2: hc_down2_kernel<F, 2, 2, false, F2><<<blocks, 256, 0, st>>>(a, nw, eps, H, rr_out); break;
    case 3: hc_down2_kernel<F, 3, 2, false, F2><<<blocks, 256, 0, st>>>(a, nw, eps, H, rr_out); break;
    case 4: hc_down2_kernel<F, 4, 2, false, F2><<<blocks, 256, 0, st>>>(a, nw, eps, H, rr_out); break;
    default: hc_down2_kernel<F, 8, 2, false, F2><<<blocks, 256, 0, st>>>(a, nw, eps, H, rr_out); break;
  }
  return 0;
}
template <int F>
inline void launch_hc_up_mix2_f(const WindowHeader* hdr, int rows, const uint8_t* wup, int64_t row_bytes, int K, const float* tin, int ldt,
                                const float* hyper, const float* rr, const float* nw, int H, float* mixed, int T, cudaStream_t st) {
  const int blocks = (H + 7) / 8;
  if (F == T_Q8_0 && hc_up_direct_on() && hc_up_q8d_supported(K, row_bytes)) {  // same bits, direct (hc_up_mix2_q8d_kernel)
    const int tb = T <= 1 ? 1 : T <= 2 ? 2 : T == 3 ? 3 : T <= 4 ? 4 : 8;
    const size_t smem = hc_up_q8d_smem(tb, K);
    if (hc_q8_prmt_on()) {
      switch (tb) {
        case 1: hc_up_mix2_q8d_kernel<1, true><<<blocks, 256, smem, st>>>(hdr, rows, wup, row_bytes, K, tin, ldt, hyper, rr, nw, H, mixed); break;
        case 2: hc_up_mix2_q8d_kernel<2, true><<<blocks, 256, smem, st>>>(hdr, rows, wup, row_bytes, K, tin, ldt, hyper, rr, nw, H, mixed); break;
        case 3: hc_up_mix2_q8d_kernel<3, true><<<blocks, 256, smem, st>>>(hdr, rows, wup, row_bytes, K, tin, ldt, hyper, rr, nw, H, mixed); break;
        case 4: hc_up_mix2_q8d_kernel<4, true><<<blocks, 256, smem, st>>>(hdr, rows, wup, row_bytes, K, tin, ldt, hyper, rr, nw, H, mixed); break;
        default:
          hc_up_mix2_q8d_kernel<8, true><<<blocks, 256, smem, st>>>(hdr, rows, wup, row_bytes, K, tin, ldt, hyper, rr, nw, H, mixed);
          break;
      }
    } else {
      switch (tb) {
        case 1: hc_up_mix2_q8d_kernel<1, false><<<blocks, 256, smem, st>>>(hdr, rows, wup, row_bytes, K, tin, ldt, hyper, rr, nw, H, mixed); break;
        case 2: hc_up_mix2_q8d_kernel<2, false><<<blocks, 256, smem, st>>>(hdr, rows, wup, row_bytes, K, tin, ldt, hyper, rr, nw, H, mixed); break;
        case 3: hc_up_mix2_q8d_kernel<3, false><<<blocks, 256, smem, st>>>(hdr, rows, wup, row_bytes, K, tin, ldt, hyper, rr, nw, H, mixed); break;
        case 4: hc_up_mix2_q8d_kernel<4, false><<<blocks, 256, smem, st>>>(hdr, rows, wup, row_bytes, K, tin, ldt, hyper, rr, nw, H, mixed); break;
        default:
          hc_up_mix2_q8d_kernel<8, false><<<blocks, 256, smem, st>>>(hdr, rows, wup, row_bytes, K, tin, ldt, hyper, rr, nw, H, mixed);
          break;
      }
    }
    return;
  }
  const int tb_q8s = T <= 1 ? 1 : T <= 2 ? 2 : T == 3 ? 3 : T <= 4 ? 4 : 8;
  if (F == T_Q8_0 && hc_up_q8s_supported(K, row_bytes, tb_q8s)) {  // same bits, staged (hc_up_mix2_q8s_kernel)
    const int tb = tb_q8s;
    const size_t smem = hc_up_q8s_smem(tb, K, row_bytes);
    if (hc_q8_prmt_on()) {
      switch (tb) {
        case 1: hc_up_mix2_q8s_kernel<1, true><<<blocks, 256, smem, st>>>(hdr, rows, wup, row_bytes, K, tin, ldt, hyper, rr, nw, H, mixed); break;
        case 2: hc_up_mix2_q8s_kernel<2, true><<<blocks, 256, smem, st>>>(hdr, rows, wup, row_bytes, K, tin, ldt, hyper, rr, nw, H, mixed); break;
        case 3: hc_up_mix2_q8s_kernel<3, true><<<blocks, 256, smem, st>>>(hdr, rows, wup, row_bytes, K, tin, ldt, hyper, rr, nw, H, mixed); break;
        case 4: hc_up_mix2_q8s_kernel<4, true><<<blocks, 256, smem, st>>>(hdr, rows, wup, row_bytes, K, tin, ldt, hyper, rr, nw, H, mixed); break;
        default: hc_up_mix2_q8s_kernel<8, true><<<blocks, 256, smem, st>>>(hdr, rows, wup, row_bytes, K, tin, ldt, hyper, rr, nw, H, mixed); break;
      }
    } else {
      switch (tb) {
        case 1: hc_up_mix2_q8s_kernel<1, false><<<blocks, 256, smem, st>>>(hdr, rows, wup, row_bytes, K, tin, ldt, hyper, rr, nw, H, mixed); break;
        case 2: hc_up_mix2_q8s_kernel<2, false><<<blocks, 256, smem, st>>>(hdr, rows, wup, row_bytes, K, tin, ldt, hyper, rr, nw, H, mixed); break;
        case 3: hc_up_mix2_q8s_kernel<3, false><<<blocks, 256, smem, st>>>(hdr, rows, wup, row_bytes, K, tin, ldt, hyper, rr, nw, H, mixed); break;
        case 4: hc_up_mix2_q8s_kernel<4, false><<<blocks, 256, smem, st>>>(hdr, rows, wup, row_bytes, K, tin, ldt, hyper, rr, nw, H, mixed); break;
        default: hc_up_mix2_q8s_kernel<8, false><<<blocks, 256, smem, st>>>(hdr, rows, wup, row_bytes, K, tin, ldt, hyper, rr, nw, H, mixed); break;
      }
    }
    return;
  }
  switch (T) {
    case 1: hc_up_mix2_kernel<F, 1><<<blocks, 256, 0, st>>>(hdr, rows, wup, row_bytes, K, tin, ldt, hyper, rr, nw, H, mixed); break;
    case 2: hc_up_mix2_kernel<F, 2><<<blocks, 256, 0, st>>>(hdr, rows, wup, row_bytes, K, tin, ldt, hyper, rr, nw, H, mixed); break;
    case 3: hc_up_mix2_kernel<F, 3><<<blocks, 256, 0, st>>>(hdr, rows, wup, row_bytes, K, tin, ldt, hyper, rr, nw, H, mixed); break;
    case 4: hc_up_mix2_kernel<F, 4><<<blocks, 256, 0, st>>>(hdr, rows, wup, row_bytes, K, tin, ldt, hyper, rr, nw, H, mixed); break;
    default: hc_up_mix2_kernel<F, 8><<<blocks, 256, 0, st>>>(hdr, rows, wup, row_bytes, K, tin, ldt, hyper, rr, nw, H, mixed); break;
  }
}
// BF16 entry points (the engine's current calls)
inline void launch_hc_down2(const GemvArgs& a, const float* nw, float eps, int H, float* rr_out, int T, cudaStream_t st,
                            float* xn = nullptr, int ldn = 0) {
  launch_hc_down2_f<T_BF16>(a, nw, eps, H, rr_out, T, st, xn, ldn);
}
inline void launch_hc_up_mix2(const WindowHeader* hdr, int rows, const uint8_t* wup, int64_t row_bytes, int K, const float* tin, int ldt,
                              const float* hyper, const float* rr, const float* nw, int H, float* mixed, int T, cudaStream_t st) {
  launch_hc_up_mix2_f<T_BF16>(hdr, rows, wup, row_bytes, K, tin, ldt, hyper, rr, nw, H, mixed, T, st);
}
// format-dispatched forms: type = the down / up weights' ggml type, inj_type = the inject segment's (a.seg[1], if any).
// Pairs with a kernel: BF16 + BF16 (IQ3_S files), Q8_0 + Q8_0, Q8_0 + F32 (UD files), Q8_0 + BF16 (hc_q8 on BF16 files).
inline bool hc2_supported(int type) { return type == T_BF16 || type == T_Q8_0; }
inline bool hc2_supported(int type, int inj_type, int down_rows) {
  if (inj_type == type) return hc2_supported(type);
  return type == T_Q8_0 && (inj_type == T_F32 || inj_type == T_BF16) && down_rows % 2 == 0;  // RW = 2 row groups
}
inline int launch_hc_down2_t(int type, int inj_type, const GemvArgs& a, const float* nw, float eps, int H, float* rr_out, int T,
                              cudaStream_t st, float* xn = nullptr, int ldn = 0) {
  if (type == T_Q8_0 && inj_type == T_F32) return launch_hc_down2_f<T_Q8_0, T_F32>(a, nw, eps, H, rr_out, T, st, xn, ldn);
  else if (type == T_Q8_0 && inj_type == T_BF16) return launch_hc_down2_f<T_Q8_0, T_BF16>(a, nw, eps, H, rr_out, T, st, xn, ldn);
  else if (type == T_Q8_0) return launch_hc_down2_f<T_Q8_0>(a, nw, eps, H, rr_out, T, st, xn, ldn);
  else return launch_hc_down2_f<T_BF16>(a, nw, eps, H, rr_out, T, st, xn, ldn);
}
// single-format overload when down and inject share the same ggml type
inline int launch_hc_down2_t(int type, const GemvArgs& a, const float* nw, float eps, int H, float* rr_out, int T, cudaStream_t st,
                              float* xn = nullptr, int ldn = 0) {
  return launch_hc_down2_t(type, type, a, nw, eps, H, rr_out, T, st, xn, ldn);
}
inline void launch_hc_up_mix2_t(int type, const WindowHeader* hdr, int rows, const uint8_t* wup, int64_t row_bytes, int K, const float* tin,
                                int ldt, const float* hyper, const float* rr, const float* nw, int H, float* mixed, int T, cudaStream_t st) {
  if (type == T_Q8_0) launch_hc_up_mix2_f<T_Q8_0>(hdr, rows, wup, row_bytes, K, tin, ldt, hyper, rr, nw, H, mixed, T, st);
  else launch_hc_up_mix2_f<T_BF16>(hdr, rows, wup, row_bytes, K, tin, ldt, hyper, rr, nw, H, mixed, T, st);
}

}  // namespace vx::kern::dense
