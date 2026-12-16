#pragma once
#include "kern/fitq_common.cuh"
#include "kern/ops.cuh"

namespace vx::kern::fitq_k {

// ============================================================================================================
// 2. Dense2 Exact Rotated FP32 Routed-Expert Kernels (Mode::Exact / Mode::Reproducible / kcheck, STACK:0)
// ============================================================================================================

template <int FTYPE>
__global__ void __launch_bounds__(256, 3)
fitq_expert_gate_up2_kernel(const exec::WindowHeader* hdr, const uint64_t* cell_ptr, int64_t slab_bytes,
                            const float* x, Dims d, float* hbuf) {
  using Tr = quant::fitq::Traits<FTYPE>;
  constexpr int BB = Tr::kBlockBytes;
  constexpr int kSmWordsPerWarp = (4 * BB + 7) / 4;

  __shared__ float sm_x[4][128];
  __shared__ uint32_t sm_w[8][kSmWordsPerWarp];

  const int cell = static_cast<int>(blockIdx.y);
  const int r = cell / d.n_used;
  if (r >= hdr->n_rows || cell_ptr[cell] == 0) return;

  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int bi = lane >> 3;
  const int sub = lane & 7;
  const int j = static_cast<int>(blockIdx.x) * 8 + warp;
  const bool valid = j < d.ff;
  const int jc = valid ? j : (d.ff - 1);

  const int64_t row_bytes = slab_bytes / d.ff;
  const uint8_t* base = reinterpret_cast<const uint8_t*>(cell_ptr[cell]);
  const uint8_t* wr[2] = {base + static_cast<int64_t>(jc) * row_bytes,
                          base + slab_bytes + static_cast<int64_t>(jc) * row_bytes};
  const float* xr = x + static_cast<int64_t>(r) * d.H;
  const int nb = d.H >> 7;

  float acc[2] = {0.0f, 0.0f};
  for (int b0 = 0; b0 < nb; b0 += 4) {
    const int rem = min(4, nb - b0);
    if (warp < rem) {
      const float4 xv = __ldg(reinterpret_cast<const float4*>(xr + static_cast<int64_t>(b0 + warp) * 128 + lane * 4));
      float v0 = xv.x, v1 = xv.y, v2 = xv.z, v3 = xv.w;
      fwht128_sign_in_reg(v0, v1, v2, v3, lane);
      reinterpret_cast<float4*>(sm_x[warp])[lane] = make_float4(v0, v1, v2, v3);
    }
    __syncthreads();

#pragma unroll
    for (int m = 0; m < 2; ++m) {
      const int lead = stage_fitq_bytes_warp<true>(wr[m] + static_cast<int64_t>(b0) * BB, rem * BB, lane, sm_w[warp]);
      __syncwarp();
      float p = 0.0f;
      if (bi < rem) {
        const int boff = lead + bi * BB;
        const int base_w = boff >> 2;
        const bool odd = (boff & 2) != 0;
        const float sc = fitq_smem_d(sm_w[warp], base_w, odd);
        uint32_t q[4];
        decode_4steps_smem<FTYPE>(sm_w[warp], base_w, odd, sub, q);
        const int t_beg = sub * 4;
#pragma unroll
        for (int st = 0; st < 4; ++st) {
          const float4 xf = reinterpret_cast<const float4*>(sm_x[bi])[t_beg + st];
          p = fmaf(static_cast<float>(q[st] & 0xFFu) - Tr::kCentre, xf.x, p);
          p = fmaf(static_cast<float>((q[st] >> 8) & 0xFFu) - Tr::kCentre, xf.y, p);
          p = fmaf(static_cast<float>((q[st] >> 16) & 0xFFu) - Tr::kCentre, xf.z, p);
          p = fmaf(static_cast<float>((q[st] >> 24) & 0xFFu) - Tr::kCentre, xf.w, p);
        }
        p *= sc;
      }
      __syncwarp();
      p += __shfl_xor_sync(0xFFFFFFFFu, p, 1);
      p += __shfl_xor_sync(0xFFFFFFFFu, p, 2);
      p += __shfl_xor_sync(0xFFFFFFFFu, p, 4);
      p += __shfl_xor_sync(0xFFFFFFFFu, p, 8);
      p += __shfl_xor_sync(0xFFFFFFFFu, p, 16);
      acc[m] += p;
    }
    __syncthreads();
  }

  if (valid && lane == 0) {
    hbuf[static_cast<int64_t>(cell) * d.ff + j] = silu_f(acc[0]) * acc[1];
  }
}

template <int FTYPE>
__global__ void __launch_bounds__(256, 3)
fitq_expert_down2_kernel(const exec::WindowHeader* hdr, const uint64_t* cell_ptr, int64_t gu_slab,
                         int64_t down_row, const float* h, Dims d, float* out) {
  using Tr = quant::fitq::Traits<FTYPE>;
  constexpr int BB = Tr::kBlockBytes;
  constexpr int kSmWordsPerWarp = (4 * BB + 7) / 4;

  __shared__ float sm_h[4][128];
  __shared__ uint32_t sm_w[8][kSmWordsPerWarp];

  const int cell = static_cast<int>(blockIdx.y);
  const int r = cell / d.n_used;
  if (r >= hdr->n_rows || cell_ptr[cell] == 0) return;

  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int bi = lane >> 3;
  const int sub = lane & 7;
  const int o = static_cast<int>(blockIdx.x) * 8 + warp;
  const bool valid = o < d.H;
  const int oc = valid ? o : (d.H - 1);

  const uint8_t* wrow = reinterpret_cast<const uint8_t*>(cell_ptr[cell]) + 2 * gu_slab + static_cast<int64_t>(oc) * down_row;
  const float* hr = h + static_cast<int64_t>(cell) * d.ff;
  const int nb = d.ff >> 7;

  float acc = 0.0f;
  for (int b0 = 0; b0 < nb; b0 += 4) {
    const int rem = min(4, nb - b0);
    if (warp < rem) {
      const float4 hv = __ldg(reinterpret_cast<const float4*>(hr + static_cast<int64_t>(b0 + warp) * 128 + lane * 4));
      float v0 = hv.x, v1 = hv.y, v2 = hv.z, v3 = hv.w;
      fwht128_sign_in_reg(v0, v1, v2, v3, lane);
      reinterpret_cast<float4*>(sm_h[warp])[lane] = make_float4(v0, v1, v2, v3);
    }
    __syncthreads();

    const int lead = stage_fitq_bytes_warp<true>(wrow + static_cast<int64_t>(b0) * BB, rem * BB, lane, sm_w[warp]);
    __syncwarp();

    float p = 0.0f;
    if (bi < rem) {
      const int boff = lead + bi * BB;
      const int base_w = boff >> 2;
      const bool odd = (boff & 2) != 0;
      const float sc = fitq_smem_d(sm_w[warp], base_w, odd);
      uint32_t q[4];
      decode_4steps_smem<FTYPE>(sm_w[warp], base_w, odd, sub, q);
      const int t_beg = sub * 4;
#pragma unroll
      for (int st = 0; st < 4; ++st) {
        const float4 hf = reinterpret_cast<const float4*>(sm_h[bi])[t_beg + st];
        p = fmaf(static_cast<float>(q[st] & 0xFFu) - Tr::kCentre, hf.x, p);
        p = fmaf(static_cast<float>((q[st] >> 8) & 0xFFu) - Tr::kCentre, hf.y, p);
        p = fmaf(static_cast<float>((q[st] >> 16) & 0xFFu) - Tr::kCentre, hf.z, p);
        p = fmaf(static_cast<float>((q[st] >> 24) & 0xFFu) - Tr::kCentre, hf.w, p);
      }
      p *= sc;
    }
    p += __shfl_xor_sync(0xFFFFFFFFu, p, 1);
    p += __shfl_xor_sync(0xFFFFFFFFu, p, 2);
    p += __shfl_xor_sync(0xFFFFFFFFu, p, 4);
    p += __shfl_xor_sync(0xFFFFFFFFu, p, 8);
    p += __shfl_xor_sync(0xFFFFFFFFu, p, 16);
    acc += p;
    __syncthreads();
  }

  if (valid && lane == 0) {
    out[static_cast<int64_t>(cell) * d.H + o] = acc;
  }
}


}  // namespace vx::kern::fitq_k
