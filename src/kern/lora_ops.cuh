#pragma once
// v0.5.0 M6-B: Runtime LoRA GPU delta kernels (`y += (scale * alpha/r) * B @ (A @ x)`).
// Reads `d_adapter_scales[adapter_idx]` from device memory so `POST /v1/lora` hot-scales
// adapters instantaneously even across captured CUDA Graphs.
#include <cuda_runtime.h>
#include <cstdint>

namespace vx::kern {

struct DeviceLoraBinding {
  const float* a = nullptr;       // [rank, in_dim] row-major on GPU
  const float* b = nullptr;       // [out_dim, rank] row-major on GPU
  int rank = 0;
  int in_dim = 0;
  int out_dim = 0;
  int adapter_idx = 0;
  float alpha_scale = 1.0f;
};

// Stage 1: tmp[r, k] = sum_{i=0..in_dim-1} A[k, i] * x[r, i]
// Grid: (rank, R), Block: 256 threads (8 warps)
static __global__ void lora_proj_a_kernel(const float* __restrict__ x, int ldx,
                                          const float* __restrict__ a, int in_dim, int rank,
                                          float* __restrict__ tmp,
                                          const float* __restrict__ d_scales, int adapter_idx) {
  const int k = static_cast<int>(blockIdx.x);
  const int r = static_cast<int>(blockIdx.y);
  if (k >= rank) return;
  if (d_scales[adapter_idx] == 0.0f) {
    if (threadIdx.x == 0) tmp[static_cast<size_t>(r) * static_cast<size_t>(rank) + k] = 0.0f;
    return;
  }
  const float* xr = x + static_cast<size_t>(r) * static_cast<size_t>(ldx);
  const float* ak = a + static_cast<size_t>(k) * static_cast<size_t>(in_dim);
  float s = 0.0f;
  for (int i = static_cast<int>(threadIdx.x); i < in_dim; i += static_cast<int>(blockDim.x)) {
    s = fmaf(ak[i], xr[i], s);
  }
  // Warp + block reduction
  for (int off = 16; off > 0; off >>= 1) s += __shfl_down_sync(0xffffffffu, s, off);
  __shared__ float sm[8];
  const int lane = static_cast<int>(threadIdx.x & 31);
  const int warp = static_cast<int>(threadIdx.x >> 5);
  if (lane == 0) sm[warp] = s;
  __syncthreads();
  if (warp == 0) {
    float tot = (lane < 8) ? sm[lane] : 0.0f;
    for (int off = 4; off > 0; off >>= 1) tot += __shfl_down_sync(0xffffffffu, tot, off);
    if (lane == 0) tmp[static_cast<size_t>(r) * static_cast<size_t>(rank) + k] = tot;
  }
}

// Stage 2: y[r, o] += (alpha_scale * d_scales[adapter_idx]) * sum_{k=0..rank-1} B[o, k] * tmp[r, k]
// Grid: ((out_dim + 255) / 256, R), Block: 256 threads
static __global__ void lora_proj_b_add_kernel(const float* __restrict__ tmp, int rank,
                                              const float* __restrict__ b, int out_dim,
                                              float* __restrict__ y, int ldy,
                                              float alpha_scale, const float* __restrict__ d_scales, int adapter_idx) {
  const int o = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
  const int r = static_cast<int>(blockIdx.y);
  if (o >= out_dim) return;
  const float sc = alpha_scale * d_scales[adapter_idx];
  if (sc == 0.0f) return;
  const float* tr = tmp + static_cast<size_t>(r) * static_cast<size_t>(rank);
  const float* bo = b + static_cast<size_t>(o) * static_cast<size_t>(rank);
  float s = 0.0f;
  for (int k = 0; k < rank; ++k) s = fmaf(bo[k], tr[k], s);
  y[static_cast<size_t>(r) * static_cast<size_t>(ldy) + o] += sc * s;
}

inline void launch_lora_add(const DeviceLoraBinding& bind, const float* x, int ldx,
                            float* y, int ldy, int R, float* tmp_buf,
                            const float* d_scales, cudaStream_t st) {
  if (R <= 0 || bind.rank <= 0 || !bind.a || !bind.b || !tmp_buf || !d_scales) return;
  lora_proj_a_kernel<<<dim3(static_cast<unsigned>(bind.rank), static_cast<unsigned>(R)), 256, 0, st>>>(
      x, ldx, bind.a, bind.in_dim, bind.rank, tmp_buf, d_scales, bind.adapter_idx);
  lora_proj_b_add_kernel<<<dim3(static_cast<unsigned>((bind.out_dim + 255) / 256), static_cast<unsigned>(R)), 256, 0, st>>>(
      tmp_buf, bind.rank, bind.b, bind.out_dim, y, ldy, bind.alpha_scale, d_scales, bind.adapter_idx);
}

}  // namespace vx::kern
