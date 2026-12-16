#pragma once
#include "kern/fitq_common.cuh"

namespace vx::kern::fitq_k {

// ============================================================================================================
// 1. Dense GEMV v2 Kernels (Exact rotated FP32 & Default-mode dp4a.u32.s32, STACK:0, 128-bit vector loads)
// ============================================================================================================

template <int FTYPE, int T, class EP>
__global__ void __launch_bounds__(256, 2)
fitq_gemv2_f32_kernel(const GemvArgs a, const EP ep) {
  using Tr = quant::fitq::Traits<FTYPE>;
  constexpr int BB = Tr::kBlockBytes;
  constexpr int kSmWordsPerWarp = (4 * BB + 7) / 4;

  __shared__ float sm_x[T][4][128];
  __shared__ uint32_t sm_w[8][kSmWordsPerWarp];

  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int bi = lane >> 3;
  const int sub = lane & 7;

  const int o = static_cast<int>(blockIdx.x) * 8 + warp;
  const bool valid = o < a.total_rows;
  int s = 0, lo = 0;
  if (valid) {
    int rem_o = o;
    while (s + 1 < a.nseg && rem_o >= a.seg[s].rows) rem_o -= a.seg[s++].rows;
    lo = rem_o;
  }
  const int n_act = active_rows(a.hdr, a.rows, T);
  const int nb = a.ncols >> 7;
  const uint8_t* wrow = valid ? (a.seg[s].w + static_cast<int64_t>(lo) * a.seg[s].row_bytes) : a.seg[0].w;

  float acc[T];
#pragma unroll
  for (int t = 0; t < T; ++t) acc[t] = 0.0f;

  for (int b0 = 0; b0 < nb; b0 += 4) {
    const int rem = min(4, nb - b0);
    const int n_jobs = T * rem;
    for (int job = warp; job < n_jobs; job += 8) {
      const int tok = job / rem;
      const int bj = job - tok * rem;
      const int gtok = tok < n_act ? tok : 0;
      const float4 xv = __ldg(reinterpret_cast<const float4*>(
          a.x + static_cast<int64_t>(gtok) * a.ldx + static_cast<int64_t>(b0 + bj) * 128 + lane * 4));
      float v0 = xv.x, v1 = xv.y, v2 = xv.z, v3 = xv.w;
      fwht128_sign_in_reg(v0, v1, v2, v3, lane);
      reinterpret_cast<float4*>(sm_x[tok][bj])[lane] = make_float4(v0, v1, v2, v3);
    }
    __syncthreads();

    const int lead = stage_fitq_bytes_warp<false>(wrow + static_cast<int64_t>(b0) * BB, rem * BB, lane, sm_w[warp]);
    __syncwarp();

    float bsum[T];
#pragma unroll
    for (int t = 0; t < T; ++t) bsum[t] = 0.0f;

    if (bi < rem) {
      const int boff = lead + bi * BB;
      const int base_w = boff >> 2;
      const bool odd = (boff & 2) != 0;
      const float d = fitq_smem_d(sm_w[warp], base_w, odd);
      uint32_t q[4];
      decode_4steps_smem<FTYPE>(sm_w[warp], base_w, odd, sub, q);
      const int t_beg = sub * 4;
#pragma unroll
      for (int st = 0; st < 4; ++st) {
        const float w0 = static_cast<float>(q[st] & 0xFFu) - Tr::kCentre;
        const float w1 = static_cast<float>((q[st] >> 8) & 0xFFu) - Tr::kCentre;
        const float w2 = static_cast<float>((q[st] >> 16) & 0xFFu) - Tr::kCentre;
        const float w3 = static_cast<float>((q[st] >> 24) & 0xFFu) - Tr::kCentre;
#pragma unroll
        for (int t = 0; t < T; ++t) {
          const float4 xf = reinterpret_cast<const float4*>(sm_x[t][bi])[t_beg + st];
          float p = bsum[t];
          p = fmaf(w0, xf.x, p);
          p = fmaf(w1, xf.y, p);
          p = fmaf(w2, xf.z, p);
          p = fmaf(w3, xf.w, p);
          bsum[t] = p;
        }
      }
#pragma unroll
      for (int t = 0; t < T; ++t) bsum[t] *= d;
    }

#pragma unroll
    for (int t = 0; t < T; ++t) {
      float v = bsum[t];
      v += __shfl_xor_sync(0xFFFFFFFFu, v, 1);
      v += __shfl_xor_sync(0xFFFFFFFFu, v, 2);
      v += __shfl_xor_sync(0xFFFFFFFFu, v, 4);
      v += __shfl_xor_sync(0xFFFFFFFFu, v, 8);
      v += __shfl_xor_sync(0xFFFFFFFFu, v, 16);
      acc[t] += v;
    }
    __syncthreads();
  }

  if (valid && lane == 0) {
#pragma unroll
    for (int t = 0; t < T; ++t) {
      if (t < n_act) ep.store(a, s, lo, t, acc[t]);
    }
  }
}

template <int FTYPE, int T, class EP>
__global__ void __launch_bounds__(256, 3)
fitq_gemv2_dp4a_kernel(const GemvArgs a, const EP ep) {
  using Tr = quant::fitq::Traits<FTYPE>;
  constexpr int BB = Tr::kBlockBytes;
  constexpr int kSmWordsPerWarp = (4 * BB + 7) / 4;

  __shared__ FitqAct128 sm_x[T][4];
  __shared__ uint32_t sm_w[8][kSmWordsPerWarp];

  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int bi = lane >> 3;
  const int sub = lane & 7;

  const int o = static_cast<int>(blockIdx.x) * 8 + warp;
  const bool valid = o < a.total_rows;
  int s = 0, lo = 0;
  if (valid) {
    int rem_o = o;
    while (s + 1 < a.nseg && rem_o >= a.seg[s].rows) rem_o -= a.seg[s++].rows;
    lo = rem_o;
  }
  const int n_act = active_rows(a.hdr, a.rows, T);
  const int nb = a.ncols >> 7;
  const uint8_t* wrow = valid ? (a.seg[s].w + static_cast<int64_t>(lo) * a.seg[s].row_bytes) : a.seg[0].w;

  float acc[T];
#pragma unroll
  for (int t = 0; t < T; ++t) acc[t] = 0.0f;

  for (int b0 = 0; b0 < nb; b0 += 4) {
    const int rem = min(4, nb - b0);
    const int n_jobs = T * rem;
    for (int job = warp; job < n_jobs; job += 8) {
      const int tok = job / rem;
      const int bj = job - tok * rem;
      const int gtok = tok < n_act ? tok : 0;
      const float4 xv = __ldg(reinterpret_cast<const float4*>(
          a.x + static_cast<int64_t>(gtok) * a.ldx + static_cast<int64_t>(b0 + bj) * 128 + lane * 4));
      quant_act128_in_reg(xv.x, xv.y, xv.z, xv.w, lane, &sm_x[tok][bj]);
    }
    __syncthreads();

    const int lead = stage_fitq_bytes_warp<false>(wrow + static_cast<int64_t>(b0) * BB, rem * BB, lane, sm_w[warp]);
    __syncwarp();

    float d_val = 0.0f;
    int32_t idot[T];
#pragma unroll
    for (int t = 0; t < T; ++t) idot[t] = 0;

    if (bi < rem) {
      const int boff = lead + bi * BB;
      const int base_w = boff >> 2;
      const bool odd = (boff & 2) != 0;
      d_val = fitq_smem_d(sm_w[warp], base_w, odd);
      uint32_t q[4];
      decode_4steps_smem<FTYPE>(sm_w[warp], base_w, odd, sub, q);
#pragma unroll
      for (int t = 0; t < T; ++t) {
        const int4 xq4 = reinterpret_cast<const int4*>(sm_x[t][bi].qs)[sub];
        int32_t isum = 0;
        isum = dp4a_u8s8(q[0], xq4.x, isum);
        isum = dp4a_u8s8(q[1], xq4.y, isum);
        isum = dp4a_u8s8(q[2], xq4.z, isum);
        isum = dp4a_u8s8(q[3], xq4.w, isum);
        idot[t] = isum;
      }
    }

#pragma unroll
    for (int t = 0; t < T; ++t) {
      int32_t isum = idot[t];
      isum += __shfl_xor_sync(0xFFFFFFFFu, isum, 1);
      isum += __shfl_xor_sync(0xFFFFFFFFu, isum, 2);
      isum += __shfl_xor_sync(0xFFFFFFFFu, isum, 4);
      float v = 0.0f;
      if (bi < rem && sub == 0) {
        v = __fmaf_rn(-Tr::kCentre, sm_x[t][bi].sum_a, static_cast<float>(isum)) * (d_val * sm_x[t][bi].scale);
      }
      v += __shfl_xor_sync(0xFFFFFFFFu, v, 8);
      v += __shfl_xor_sync(0xFFFFFFFFu, v, 16);
      acc[t] += v;
    }
    __syncthreads();
  }

  if (valid && lane == 0) {
#pragma unroll
    for (int t = 0; t < T; ++t) {
      if (t < n_act) ep.store(a, s, lo, t, acc[t]);
    }
  }
}

template <int FTYPE, int T, class EP>
inline void launch_fitq_gemv2_t(const GemvArgs& a, cudaStream_t st, const EP& ep) {
  if (a.total_rows <= 0) return;
  const unsigned blocks = static_cast<unsigned>((a.total_rows + 7) / 8);
  if (dense_dp4a_enabled()) {
    fitq_gemv2_dp4a_kernel<FTYPE, T, EP><<<blocks, 256, 0, st>>>(a, ep);
  } else {
    fitq_gemv2_f32_kernel<FTYPE, T, EP><<<blocks, 256, 0, st>>>(a, ep);
  }
}

template <int FTYPE, class EP>
inline void launch_fitq_gemv2(const GemvArgs& a, int T, cudaStream_t st, const EP& ep) {
  switch (T) {
    case 1: launch_fitq_gemv2_t<FTYPE, 1, EP>(a, st, ep); break;
    case 2: launch_fitq_gemv2_t<FTYPE, 2, EP>(a, st, ep); break;
    case 3: launch_fitq_gemv2_t<FTYPE, 3, EP>(a, st, ep); break;
    case 4: launch_fitq_gemv2_t<FTYPE, 4, EP>(a, st, ep); break;
    default: launch_fitq_gemv2_t<FTYPE, 8, EP>(a, st, ep); break;
  }
}


}  // namespace vx::kern::fitq_k
