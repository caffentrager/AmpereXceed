// Ampere sm_80/sm_86 native CUDA kernel implementations for Mistral 5 / NemoChonk.
#include "mistral5/mistral5_kernels.cuh"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cfloat>
#include <climits>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <mutex>
#include <numeric>
#include <vector>

#include "core/error.h"
#include "core/ggml_types.h"
#include "gpu/arch_policy.cuh"
#include "gpu/cublas_loader.h"
#include "kern/kcommon.cuh"
#include "kern/kv_q4.cuh"
#include "kern/kv_q8.cuh"
#include "mistral5/mistral5_fitq.cuh"
#include "quant/fitq.h"
#include "quant/nvfp4.h"

namespace vx::mistral5::kern {

namespace {

// ---- Dynamic cuBLAS API (loaded once via dlopen_cublas, zero link-time libcublas dependency) ----
struct M5CublasApi {
  using Handle = void*;
  using Status = int;
  static constexpr int OP_N = 0;
  static constexpr int OP_T = 1;
  static constexpr int R_16F = 2;
  static constexpr int R_16BF = 14;
  static constexpr int R_32F = 0;
  static constexpr int COMPUTE_32F = 68;
  static constexpr int GEMM_DEFAULT_TC = 99;
  static constexpr int MATH_TC = 1;

  void* lib = nullptr;
  Status (*create_fn)(Handle*) = nullptr;
  Status (*destroy_fn)(Handle) = nullptr;
  Status (*set_stream_fn)(Handle, cudaStream_t) = nullptr;
  Status (*set_math_fn)(Handle, int) = nullptr;
  Status (*set_ws_fn)(Handle, void*, size_t) = nullptr;
  Status (*gemm_ex_fn)(Handle, int, int, int, int, int, const void*,
                       const void*, int, int, const void*, int, int,
                       const void*, void*, int, int, int, int) = nullptr;
  bool tried = false;
  bool ok = false;

  bool load() {
    if (tried) return ok;
    tried = true;
    lib = vx::gpu::dlopen_cublas(reinterpret_cast<const void*>(&cudaGetDevice));
    if (!lib) return false;
    auto sym = [&](const char* name) -> void* { return vx::gpu::dlsym_cublas(lib, name); };
    create_fn = reinterpret_cast<decltype(create_fn)>(sym("cublasCreate_v2"));
    destroy_fn = reinterpret_cast<decltype(destroy_fn)>(sym("cublasDestroy_v2"));
    set_stream_fn = reinterpret_cast<decltype(set_stream_fn)>(sym("cublasSetStream_v2"));
    set_math_fn = reinterpret_cast<decltype(set_math_fn)>(sym("cublasSetMathMode"));
    set_ws_fn = reinterpret_cast<decltype(set_ws_fn)>(sym("cublasSetWorkspace_v2"));
    gemm_ex_fn = reinterpret_cast<decltype(gemm_ex_fn)>(sym("cublasGemmEx"));
    ok = (create_fn && destroy_fn && set_stream_fn && gemm_ex_fn);
    if (!ok && lib) {
      vx::gpu::dlclose_cublas(lib);
      lib = nullptr;
    }
    return ok;
  }
};

std::mutex g_cb_mu;
M5CublasApi g_cb_api;

// ---- Common device math helpers ----
__device__ __forceinline__ float m5_f16f(uint16_t bits) {
  return __half2float(__ushort_as_half(static_cast<unsigned short>(bits)));
}
__device__ __forceinline__ float m5_bf16f(uint16_t bits) {
  return __uint_as_float(static_cast<uint32_t>(bits) << 16);
}
__device__ __forceinline__ float m5_silu(float x) {
  return x / (1.0f + expf(-x));
}
__device__ __forceinline__ float m5_sigmoid(float x) {
  return 1.0f / (1.0f + expf(-x));
}
__device__ __forceinline__ float m5_softplus(float x) {
  return (x > 20.0f) ? x : log1pf(expf(x));
}
__device__ __forceinline__ float m5_warp_sum(float v) {
#pragma unroll
  for (int m = 16; m > 0; m >>= 1) v += __shfl_xor_sync(0xffffffffu, v, m);
  return v;
}
__device__ __forceinline__ float m5_block_sum(float v, float* sm) {
  const int lane = static_cast<int>(threadIdx.x) & 31;
  const int warp = static_cast<int>(threadIdx.x) >> 5;
  const int nwarps = static_cast<int>(blockDim.x) >> 5;
  v = m5_warp_sum(v);
  if (lane == 0) sm[warp] = v;
  __syncthreads();
  float s = 0.0f;
  if (warp == 0) {
    s = (lane < nwarps) ? sm[lane] : 0.0f;
    s = m5_warp_sum(s);
    if (lane == 0) sm[0] = s;
  }
  __syncthreads();
  const float res = sm[0];
  __syncthreads();
  return res;
}
__device__ __forceinline__ int32_t m5_dp4a_s8s8(int32_t a, int32_t b, int32_t c) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 610)
  int32_t d;
  asm("dp4a.s32.s32 %0, %1, %2, %3;" : "=r"(d) : "r"(a), "r"(b), "r"(c));
  return d;
#else
  int32_t acc = c;
#pragma unroll
  for (int k = 0; k < 4; ++k) {
    const int32_t av = static_cast<int32_t>(static_cast<int8_t>((static_cast<uint32_t>(a) >> (8 * k)) & 0xFFu));
    const int32_t bv = static_cast<int32_t>(static_cast<int8_t>((static_cast<uint32_t>(b) >> (8 * k)) & 0xFFu));
    acc += av * bv;
  }
  return acc;
#endif
}

// Alignment-safe, bounds-safe Q8_0 34-byte block loader (guarantees zero misaligned loads and zero OOB reads).
__device__ __forceinline__ void load_q8_0_block(const uint8_t* blk, float& d, int32_t (&q)[8]) {
  d = m5_f16f(__ldg(reinterpret_cast<const uint16_t*>(blk)));
  const uint8_t* qs = blk + 2;
  if ((reinterpret_cast<uintptr_t>(qs) & 3u) == 0u) {
    const uint32_t* p = reinterpret_cast<const uint32_t*>(qs);
#pragma unroll
    for (int i = 0; i < 8; ++i) q[i] = static_cast<int32_t>(__ldg(p + i));
  } else {
    // blk is 4-byte aligned, so qs = blk + 2 is 2 mod 4.
    const uint32_t* p = reinterpret_cast<const uint32_t*>(blk);
    uint32_t prev = __ldg(p);
#pragma unroll
    for (int i = 0; i < 7; ++i) {
      const uint32_t cur = __ldg(p + i + 1);
      q[i] = static_cast<int32_t>((prev >> 16) | (cur << 16));
      prev = cur;
    }
    const uint32_t tail16 = static_cast<uint32_t>(__ldg(reinterpret_cast<const uint16_t*>(blk + 32)));
    q[7] = static_cast<int32_t>((prev >> 16) | (tail16 << 16));
  }
}

struct M5Q8Act32 {
  float d;
  int32_t q[8];
};
static_assert(sizeof(M5Q8Act32) == 36, "M5Q8Act32 must be 36 bytes");

// Quantize X [R, K] -> Q8_1 blocks M5Q8Act32 [R, K/32] (1 warp per 32-elem block).
__global__ void __launch_bounds__(128) m5_quant_x_q8_kernel(
    const float* __restrict__ X, int R, int K, int ld_x, M5Q8Act32* __restrict__ dst) {
  const int nb = K >> 5;
  const int total = R * nb;
  const int wid = static_cast<int>(blockIdx.x) * 4 + (static_cast<int>(threadIdx.x) >> 5);
  if (wid >= total) return;
  const int lane = static_cast<int>(threadIdx.x) & 31;
  const int r = wid / nb;
  const int b = wid - r * nb;
  const float v = __ldg(X + static_cast<int64_t>(r) * ld_x + b * 32 + lane);
  float mx = fabsf(v);
#pragma unroll
  for (int m = 16; m > 0; m >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, m));
  const float d = (mx > 0.0f && isfinite(mx)) ? (mx * (1.0f / 127.0f)) : 0.0f;
  const float inv = (mx > 0.0f && isfinite(mx)) ? (127.0f / mx) : 0.0f;
  const int qi = max(-127, min(127, __float2int_rn(v * inv)));
  const uint32_t b0 = static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(qi)));
  const uint32_t b1 = __shfl_down_sync(0xffffffffu, b0, 1);
  const uint32_t b2 = __shfl_down_sync(0xffffffffu, b0, 2);
  const uint32_t b3 = __shfl_down_sync(0xffffffffu, b0, 3);
  M5Q8Act32* out = dst + wid;
  if ((lane & 3) == 0) {
    out->q[lane >> 2] = static_cast<int32_t>(b0 | (b1 << 8) | (b2 << 16) | (b3 << 24));
  }
  if (lane == 0) out->d = d;
}

// Quantize X [n_rows, K] -> Q8_1 blocks M5Q8Act32 [n_rows, K/32] with optional clamped_relu2 & d_counts.
__global__ void __launch_bounds__(128) m5_quant_x_q8_counted_kernel(
    const float* __restrict__ X, int n_rows_max, int K, bool apply_relu2, float clamp_c,
    const int* __restrict__ d_counts, M5Q8Act32* __restrict__ dst) {
  const int n_rows = d_counts ? d_counts[1] : n_rows_max;
  const int nb = K >> 5;
  const int total = n_rows * nb;
  const int wid = static_cast<int>(blockIdx.x) * 4 + (static_cast<int>(threadIdx.x) >> 5);
  if (wid >= total) return;
  const int lane = static_cast<int>(threadIdx.x) & 31;
  const int r = wid / nb;
  const int b = wid - r * nb;
  float v = __ldg(X + static_cast<int64_t>(r) * K + b * 32 + lane);
  if (apply_relu2) v = vx::mistral5::fitq::clamped_relu2(v, clamp_c);
  float mx = fabsf(v);
#pragma unroll
  for (int m = 16; m > 0; m >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, m));
  const float d = (mx > 0.0f && isfinite(mx)) ? (mx * (1.0f / 127.0f)) : 0.0f;
  const float inv = (mx > 0.0f && isfinite(mx)) ? (127.0f / mx) : 0.0f;
  const int qi = max(-127, min(127, __float2int_rn(v * inv)));
  const uint32_t b0 = static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(qi)));
  const uint32_t b1 = __shfl_down_sync(0xffffffffu, b0, 1);
  const uint32_t b2 = __shfl_down_sync(0xffffffffu, b0, 2);
  const uint32_t b3 = __shfl_down_sync(0xffffffffu, b0, 3);
  M5Q8Act32* out = dst + wid;
  if ((lane & 3) == 0) {
    out->q[lane >> 2] = static_cast<int32_t>(b0 | (b1 << 8) | (b2 << 16) | (b3 << 24));
  }
  if (lane == 0) out->d = d;
}

// Fast Ampere dp4a Q8_0 GEMV for 1..4 rows in a single weight pass with optional Split-K and dual-output split2!
template <int R_BLK, int KS>
__global__ void __launch_bounds__(256) m5_gemv_q8_0_dp4a_kernel(
    const uint8_t* __restrict__ W, const M5Q8Act32* __restrict__ Xq,
    float* __restrict__ Y1, int ld_y1, float* __restrict__ Y2, int ld_y2, int split_m,
    int R, int M, int K, bool add_to_y) {
  constexpr int RG = 8 / KS;
  __shared__ float sm_part[KS > 1 ? RG * KS * R_BLK : 1];

  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int ks = warp & (KS - 1);
  const int rg = warp / KS;

  const int row_m = static_cast<int>(blockIdx.x) * RG + rg;
  const int r0 = static_cast<int>(blockIdx.y) * R_BLK;
  if (row_m >= M || r0 >= R) return;

  const int nb = K >> 5;
  const int64_t row_bytes = static_cast<int64_t>(nb) * 34;
  const uint8_t* w_row = W + static_cast<int64_t>(row_m) * row_bytes;
  const int nr = min(R_BLK, R - r0);

  float acc[R_BLK];
#pragma unroll
  for (int j = 0; j < R_BLK; ++j) acc[j] = 0.0f;

  const int stride = 32 * KS;
  const int start = ks * 32 + lane;
  for (int b = start; b < nb; b += stride) {
    float dw;
    int32_t qw[8];
    load_q8_0_block(w_row + static_cast<int64_t>(b) * 34, dw, qw);
#pragma unroll
    for (int j = 0; j < R_BLK; ++j) {
      if (j < nr) {
        const M5Q8Act32* ax = Xq + static_cast<int64_t>(r0 + j) * nb + b;
        const float dx = __ldg(&ax->d);
        int32_t isum = 0;
#pragma unroll
        for (int k = 0; k < 8; ++k) isum = m5_dp4a_s8s8(qw[k], __ldg(&ax->q[k]), isum);
        acc[j] = fmaf(dw * dx, static_cast<float>(isum), acc[j]);
      }
    }
  }
#pragma unroll
  for (int j = 0; j < R_BLK; ++j) {
    if (j < nr) acc[j] = m5_warp_sum(acc[j]);
  }

  const bool to_y2 = (Y2 != nullptr && row_m >= split_m);
  float* out_base = to_y2 ? Y2 : Y1;
  const int out_ld = to_y2 ? ld_y2 : ld_y1;
  const int out_col = to_y2 ? (row_m - split_m) : row_m;

  if constexpr (KS == 1) {
    if (lane == 0) {
#pragma unroll
      for (int j = 0; j < R_BLK; ++j) {
        if (j < nr) {
          float* dst = out_base + static_cast<int64_t>(r0 + j) * out_ld + out_col;
          *dst = add_to_y ? (*dst + acc[j]) : acc[j];
        }
      }
    }
  } else {
    if (lane == 0) {
#pragma unroll
      for (int j = 0; j < R_BLK; ++j) sm_part[(rg * KS + ks) * R_BLK + j] = acc[j];
    }
    __syncthreads();
    if (ks == 0 && lane == 0) {
#pragma unroll
      for (int j = 0; j < R_BLK; ++j) {
        if (j < nr) {
          float s = 0.0f;
#pragma unroll
          for (int k = 0; k < KS; ++k) s += sm_part[(rg * KS + k) * R_BLK + j];
          float* dst = out_base + static_cast<int64_t>(r0 + j) * out_ld + out_col;
          *dst = add_to_y ? (*dst + s) : s;
        }
      }
    }
  }
}

// Exact FP32 Q8_0 GEMV (no activation quantization, supports optional dual-output split2).
__global__ void __launch_bounds__(128) m5_gemv_q8_0_f32_kernel(
    const uint8_t* __restrict__ W, const float* __restrict__ X,
    float* __restrict__ Y1, int ld_y1, float* __restrict__ Y2, int ld_y2, int split_m,
    int R, int M, int K, int ld_x, bool add_to_y) {
  const int row_m = static_cast<int>(blockIdx.x) * 4 + (static_cast<int>(threadIdx.x) >> 5);
  const int r = static_cast<int>(blockIdx.y);
  if (row_m >= M || r >= R) return;
  const int lane = static_cast<int>(threadIdx.x) & 31;
  const int nb = K >> 5;
  const uint8_t* w_row = W + static_cast<int64_t>(row_m) * static_cast<int64_t>(nb) * 34;
  const float* x_row = X + static_cast<int64_t>(r) * ld_x;
  float acc = 0.0f;
  for (int b = lane; b < nb; b += 32) {
    float dw;
    int32_t qw[8];
    load_q8_0_block(w_row + static_cast<int64_t>(b) * 34, dw, qw);
    const float* bx = x_row + b * 32;
    float sub = 0.0f;
#pragma unroll
    for (int k = 0; k < 8; ++k) {
      const uint32_t w = static_cast<uint32_t>(qw[k]);
      const float4 xv = *reinterpret_cast<const float4*>(bx + k * 4);
      sub = fmaf(static_cast<float>(static_cast<int8_t>(w & 0xFFu)), xv.x, sub);
      sub = fmaf(static_cast<float>(static_cast<int8_t>((w >> 8) & 0xFFu)), xv.y, sub);
      sub = fmaf(static_cast<float>(static_cast<int8_t>((w >> 16) & 0xFFu)), xv.z, sub);
      sub = fmaf(static_cast<float>(static_cast<int8_t>((w >> 24) & 0xFFu)), xv.w, sub);
    }
    acc = fmaf(dw, sub, acc);
  }
  const float sum = m5_warp_sum(acc);
  if (lane == 0) {
    const bool to_y2 = (Y2 != nullptr && row_m >= split_m);
    float* out_base = to_y2 ? Y2 : Y1;
    const int out_ld = to_y2 ? ld_y2 : ld_y1;
    const int out_col = to_y2 ? (row_m - split_m) : row_m;
    float* dst = out_base + static_cast<int64_t>(r) * out_ld + out_col;
    *dst = add_to_y ? (*dst + sum) : sum;
  }
}

__device__ __forceinline__ bool m5_tok_allowed(const uint32_t* mrow, int g_tok) {
  if (!mrow) return true;
  return ((__ldg(mrow + (g_tok >> 5)) >> (g_tok & 31)) & 1u) != 0u;
}

// Fused vocab-sharded Q8_0 dp4a LM head + Stage-1 CTA argmax (ZERO global d_logits write/read!).
// Optional bitmask `mask_words` ([R, mask_stride_words]) skips masked vocab rows completely with zero HBM weight reads.
template <int R_BLK, bool HAS_MASK>
__global__ void __launch_bounds__(256) m5_lm_head_q8_0_dp4a_argmax_stage1_kernel(
    const uint8_t* __restrict__ W, const M5Q8Act32* __restrict__ Xq,
    int R, int V_local, int v0, int K,
    const uint32_t* __restrict__ mask_words, int mask_stride_words,
    float* __restrict__ blk_val, int32_t* __restrict__ blk_idx) {
  __shared__ float sm_v[8][R_BLK];
  __shared__ int32_t sm_i[8][R_BLK];

  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int r0 = static_cast<int>(blockIdx.y) * R_BLK;
  if (r0 >= R) return;
  const int nr = min(R_BLK, R - r0);
  const int nb = K >> 5;
  const int64_t row_bytes = static_cast<int64_t>(nb) * 34;

  float best_v[R_BLK];
  int32_t best_i[R_BLK];
#pragma unroll
  for (int j = 0; j < R_BLK; ++j) {
    best_v[j] = -FLT_MAX;
    best_i[j] = V_local;
  }

  const int stride_rows = static_cast<int>(gridDim.x) * 8;
  for (int row_m = static_cast<int>(blockIdx.x) * 8 + warp; row_m < V_local; row_m += stride_rows) {
    uint32_t row_mask = 0u;
    if constexpr (HAS_MASK) {
      const int g_tok = v0 + row_m;
      const int w_idx = g_tok >> 5;
      const uint32_t bit = 1u << (g_tok & 31);
#pragma unroll
      for (int j = 0; j < R_BLK; ++j) {
        if (j < nr && (__ldg(mask_words + static_cast<int64_t>(r0 + j) * mask_stride_words + w_idx) & bit)) {
          row_mask |= (1u << j);
        }
      }
      if (row_mask == 0u) continue;
    }

    const uint8_t* w_row = W + static_cast<int64_t>(row_m) * row_bytes;
    float acc[R_BLK];
#pragma unroll
    for (int j = 0; j < R_BLK; ++j) acc[j] = 0.0f;

    for (int b = lane; b < nb; b += 32) {
      float dw;
      int32_t qw[8];
      load_q8_0_block(w_row + static_cast<int64_t>(b) * 34, dw, qw);
#pragma unroll
      for (int j = 0; j < R_BLK; ++j) {
        if (j < nr && (!HAS_MASK || ((row_mask >> j) & 1u))) {
          const M5Q8Act32* ax = Xq + static_cast<int64_t>(r0 + j) * nb + b;
          const float dx = __ldg(&ax->d);
          int32_t isum = 0;
#pragma unroll
          for (int k = 0; k < 8; ++k) isum = m5_dp4a_s8s8(qw[k], __ldg(&ax->q[k]), isum);
          acc[j] = fmaf(dw * dx, static_cast<float>(isum), acc[j]);
        }
      }
    }
#pragma unroll
    for (int j = 0; j < R_BLK; ++j) {
      if (j < nr && (!HAS_MASK || ((row_mask >> j) & 1u))) {
        const float sum = m5_warp_sum(acc[j]);
        if (lane == 0 && isfinite(sum) && (best_i[j] >= V_local || sum > best_v[j] || (sum == best_v[j] && row_m < best_i[j]))) {
          best_v[j] = sum;
          best_i[j] = row_m;
        }
      }
    }
  }

  if (lane == 0) {
#pragma unroll
    for (int j = 0; j < R_BLK; ++j) {
      sm_v[warp][j] = best_v[j];
      sm_i[warp][j] = best_i[j];
    }
  }
  __syncthreads();

  if (tid < nr) {
    const int j = tid;
    float fv = -FLT_MAX;
    int32_t fi = V_local;
#pragma unroll
    for (int w = 0; w < 8; ++w) {
      if (sm_i[w][j] < V_local && (fi >= V_local || sm_v[w][j] > fv || (sm_v[w][j] == fv && sm_i[w][j] < fi))) {
        fv = sm_v[w][j];
        fi = sm_i[w][j];
      }
    }
    const int n_ctas = static_cast<int>(gridDim.x);
    blk_val[static_cast<int64_t>(r0 + j) * n_ctas + static_cast<int>(blockIdx.x)] = fv;
    blk_idx[static_cast<int64_t>(r0 + j) * n_ctas + static_cast<int>(blockIdx.x)] = (fi < V_local) ? (v0 + fi) : -1;
  }
}

// Fused vocab-sharded Q8_0 exact FP32 LM head + Stage-1 CTA argmax (exact_mode, ZERO d_logits traffic).
template <int R_BLK, bool HAS_MASK>
__global__ void __launch_bounds__(256) m5_lm_head_q8_0_f32_argmax_stage1_kernel(
    const uint8_t* __restrict__ W, const float* __restrict__ X,
    int R, int V_local, int v0, int K,
    const uint32_t* __restrict__ mask_words, int mask_stride_words,
    float* __restrict__ blk_val, int32_t* __restrict__ blk_idx) {
  __shared__ float sm_v[8][R_BLK];
  __shared__ int32_t sm_i[8][R_BLK];

  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int r0 = static_cast<int>(blockIdx.y) * R_BLK;
  if (r0 >= R) return;
  const int nr = min(R_BLK, R - r0);
  const int nb = K >> 5;
  const int64_t row_bytes = static_cast<int64_t>(nb) * 34;

  float best_v[R_BLK];
  int32_t best_i[R_BLK];
#pragma unroll
  for (int j = 0; j < R_BLK; ++j) {
    best_v[j] = -FLT_MAX;
    best_i[j] = V_local;
  }

  const int stride_rows = static_cast<int>(gridDim.x) * 8;
  for (int row_m = static_cast<int>(blockIdx.x) * 8 + warp; row_m < V_local; row_m += stride_rows) {
    uint32_t row_mask = 0u;
    if constexpr (HAS_MASK) {
      const int g_tok = v0 + row_m;
      const int w_idx = g_tok >> 5;
      const uint32_t bit = 1u << (g_tok & 31);
#pragma unroll
      for (int j = 0; j < R_BLK; ++j) {
        if (j < nr && (__ldg(mask_words + static_cast<int64_t>(r0 + j) * mask_stride_words + w_idx) & bit)) {
          row_mask |= (1u << j);
        }
      }
      if (row_mask == 0u) continue;
    }

    const uint8_t* w_row = W + static_cast<int64_t>(row_m) * row_bytes;
    float acc[R_BLK];
#pragma unroll
    for (int j = 0; j < R_BLK; ++j) acc[j] = 0.0f;

    for (int b = lane; b < nb; b += 32) {
      float dw;
      int32_t qw[8];
      load_q8_0_block(w_row + static_cast<int64_t>(b) * 34, dw, qw);
#pragma unroll
      for (int j = 0; j < R_BLK; ++j) {
        if (j < nr && (!HAS_MASK || ((row_mask >> j) & 1u))) {
          const float* bx = X + static_cast<int64_t>(r0 + j) * K + b * 32;
          float sub = 0.0f;
#pragma unroll
          for (int k = 0; k < 8; ++k) {
            const uint32_t w = static_cast<uint32_t>(qw[k]);
            const float4 xv = __ldg(reinterpret_cast<const float4*>(bx + k * 4));
            sub = fmaf(static_cast<float>(static_cast<int8_t>(w & 0xFFu)), xv.x, sub);
            sub = fmaf(static_cast<float>(static_cast<int8_t>((w >> 8) & 0xFFu)), xv.y, sub);
            sub = fmaf(static_cast<float>(static_cast<int8_t>((w >> 16) & 0xFFu)), xv.z, sub);
            sub = fmaf(static_cast<float>(static_cast<int8_t>((w >> 24) & 0xFFu)), xv.w, sub);
          }
          acc[j] = fmaf(dw, sub, acc[j]);
        }
      }
    }
#pragma unroll
    for (int j = 0; j < R_BLK; ++j) {
      if (j < nr && (!HAS_MASK || ((row_mask >> j) & 1u))) {
        const float sum = m5_warp_sum(acc[j]);
        if (lane == 0 && isfinite(sum) && (best_i[j] >= V_local || sum > best_v[j] || (sum == best_v[j] && row_m < best_i[j]))) {
          best_v[j] = sum;
          best_i[j] = row_m;
        }
      }
    }
  }

  if (lane == 0) {
#pragma unroll
    for (int j = 0; j < R_BLK; ++j) {
      sm_v[warp][j] = best_v[j];
      sm_i[warp][j] = best_i[j];
    }
  }
  __syncthreads();

  if (tid < nr) {
    const int j = tid;
    float fv = -FLT_MAX;
    int32_t fi = V_local;
#pragma unroll
    for (int w = 0; w < 8; ++w) {
      if (sm_i[w][j] < V_local && (fi >= V_local || sm_v[w][j] > fv || (sm_v[w][j] == fv && sm_i[w][j] < fi))) {
        fv = sm_v[w][j];
        fi = sm_i[w][j];
      }
    }
    const int n_ctas = static_cast<int>(gridDim.x);
    blk_val[static_cast<int64_t>(r0 + j) * n_ctas + static_cast<int>(blockIdx.x)] = fv;
    blk_idx[static_cast<int64_t>(r0 + j) * n_ctas + static_cast<int>(blockIdx.x)] = (fi < V_local) ? (v0 + fi) : -1;
  }
}

__global__ void __launch_bounds__(256) m5_argmax_pairs_stage2_kernel(
    const float* __restrict__ blk_val, const int32_t* __restrict__ blk_idx,
    int R, int n_ctas, float* __restrict__ max_val_out, int32_t* __restrict__ argmax_out) {
  __shared__ float sv[8];
  __shared__ int32_t si[8];
  const int r = static_cast<int>(blockIdx.x);
  if (r >= R) return;
  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const float* vr = blk_val + static_cast<int64_t>(r) * n_ctas;
  const int32_t* ir = blk_idx + static_cast<int64_t>(r) * n_ctas;

  float bv = -FLT_MAX;
  int32_t bi = INT_MAX;
  for (int i = tid; i < n_ctas; i += 256) {
    const float v = vr[i];
    const int32_t id = ir[i];
    if (id >= 0 && isfinite(v) && (bi == INT_MAX || v > bv || (v == bv && id < bi))) {
      bv = v;
      bi = id;
    }
  }
#pragma unroll
  for (int m = 16; m > 0; m >>= 1) {
    const float ov = __shfl_xor_sync(0xffffffffu, bv, m);
    const int32_t oi = __shfl_xor_sync(0xffffffffu, bi, m);
    if (oi < INT_MAX && (bi == INT_MAX || ov > bv || (ov == bv && oi < bi))) {
      bv = ov;
      bi = oi;
    }
  }
  if (lane == 0) {
    sv[warp] = bv;
    si[warp] = bi;
  }
  __syncthreads();
  if (tid == 0) {
    float fv = -FLT_MAX;
    int32_t fi = INT_MAX;
    for (int w = 0; w < 8; ++w) {
      if (si[w] < INT_MAX && (fi == INT_MAX || sv[w] > fv || (sv[w] == fv && si[w] < fi))) {
        fv = sv[w];
        fi = si[w];
      }
    }
    max_val_out[r] = fv;
    argmax_out[r] = (fi == INT_MAX) ? -1 : fi;
  }
}

// Grouped standard GGUF (Q8_0, MXFP4, BF16, F16, F32) routed-expert Up / Down kernel (8 warps/CTA, 4 cells/pass).
template <int WTYPE, bool IsDown, bool AtomicOut, bool UseQ8Dp4a>
__global__ void __launch_bounds__(256) m5_std_moe_kernel(
    const uint64_t* __restrict__ ptrs, const int* __restrict__ starts,
    const int* __restrict__ cell_row, const float* __restrict__ cell_w,
    const float* __restrict__ x_f32, const M5Q8Act32* __restrict__ x_q8,
    float* __restrict__ out, int ng_max, int K, int M, const int* __restrict__ d_counts) {
  static_assert(WTYPE == 0 || WTYPE == 1 || WTYPE == 8 || WTYPE == 30 || WTYPE == 39,
                "m5_std_moe_kernel supports F32(0), F16(1), Q8_0(8), BF16(30), MXFP4(39)");
  constexpr int kGrpNc = 4;

  const int ng = d_counts ? d_counts[0] : ng_max;
  const int g = static_cast<int>(blockIdx.y);
  if (g >= ng) return;

  const int warp = static_cast<int>(threadIdx.x) >> 5;
  const int lane = static_cast<int>(threadIdx.x) & 31;
  const int o = static_cast<int>(blockIdx.x) * 8 + warp;
  if (o >= M) return;

  const int c0 = starts[g];
  const int c1 = starts[g + 1];
  const uint8_t* base = reinterpret_cast<const uint8_t*>(ptrs[g]);

  for (int ec = c0; ec < c1; ec += kGrpNc) {
    const int nc = min(kGrpNc, c1 - ec);
    float acc[kGrpNc];
#pragma unroll
    for (int c = 0; c < kGrpNc; ++c) acc[c] = 0.0f;

    if constexpr (WTYPE == 8 || WTYPE == 39) {
      const int nb = K >> 5;
      constexpr int64_t kBlkB = (WTYPE == 8) ? 34 : 17;
      const uint8_t* wrow = base + static_cast<int64_t>(o) * static_cast<int64_t>(nb) * kBlkB;
      for (int b = lane; b < nb; b += 32) {
        float dw;
        int32_t qw[8];
        if constexpr (WTYPE == 8) {
          load_q8_0_block(wrow + static_cast<int64_t>(b) * 34, dw, qw);
        } else {
          const uint8_t* bp = wrow + static_cast<int64_t>(b) * 17;
          dw = vx::quant::nvfp::ue8m0_to_f32_half(__ldg(bp));
          const uint8_t* qs = bp + 1;
#pragma unroll
          for (int k = 0; k < 4; ++k) {
            const uint32_t raw =
                static_cast<uint32_t>(__ldg(qs + 4 * k + 0)) |
                (static_cast<uint32_t>(__ldg(qs + 4 * k + 1)) << 8) |
                (static_cast<uint32_t>(__ldg(qs + 4 * k + 2)) << 16) |
                (static_cast<uint32_t>(__ldg(qs + 4 * k + 3)) << 24);
            qw[k] = static_cast<int32_t>(vx::quant::nvfp::e2m1_nibbles4_to_i8x4(raw & 0x0F0F0F0Fu));
            qw[k + 4] = static_cast<int32_t>(vx::quant::nvfp::e2m1_nibbles4_to_i8x4((raw >> 4) & 0x0F0F0F0Fu));
          }
        }
#pragma unroll
        for (int c = 0; c < kGrpNc; ++c) {
          if (c < nc) {
            const int ar = IsDown ? (ec + c) : cell_row[ec + c];
            if constexpr (UseQ8Dp4a) {
              const M5Q8Act32* ax = x_q8 + static_cast<int64_t>(ar) * nb + b;
              const float dx = __ldg(&ax->d);
              int32_t isum = 0;
#pragma unroll
              for (int k = 0; k < 8; ++k) isum = m5_dp4a_s8s8(qw[k], __ldg(&ax->q[k]), isum);
              acc[c] = fmaf(dw * dx, static_cast<float>(isum), acc[c]);
            } else {
              const float* bx = x_f32 + static_cast<int64_t>(ar) * K + b * 32;
              float sub = 0.0f;
#pragma unroll
              for (int k = 0; k < 8; ++k) {
                const uint32_t w = static_cast<uint32_t>(qw[k]);
                const float4 xv = __ldg(reinterpret_cast<const float4*>(bx + k * 4));
                sub = fmaf(static_cast<float>(static_cast<int8_t>(w & 0xFFu)), xv.x, sub);
                sub = fmaf(static_cast<float>(static_cast<int8_t>((w >> 8) & 0xFFu)), xv.y, sub);
                sub = fmaf(static_cast<float>(static_cast<int8_t>((w >> 16) & 0xFFu)), xv.z, sub);
                sub = fmaf(static_cast<float>(static_cast<int8_t>((w >> 24) & 0xFFu)), xv.w, sub);
              }
              acc[c] = fmaf(dw, sub, acc[c]);
            }
          }
        }
      }
    } else if constexpr (WTYPE == 0) {
      const int k4 = K >> 2;
      const float4* w4 = reinterpret_cast<const float4*>(reinterpret_cast<const float*>(base) + static_cast<int64_t>(o) * K);
      for (int i = lane; i < k4; i += 32) {
        const float4 wv = __ldg(w4 + i);
#pragma unroll
        for (int c = 0; c < kGrpNc; ++c) {
          if (c < nc) {
            const int ar = IsDown ? (ec + c) : cell_row[ec + c];
            const float4 xv = __ldg(reinterpret_cast<const float4*>(x_f32 + static_cast<int64_t>(ar) * K) + i);
            acc[c] = fmaf(wv.x, xv.x, fmaf(wv.y, xv.y, fmaf(wv.z, xv.z, fmaf(wv.w, xv.w, acc[c]))));
          }
        }
      }
    } else {
      const int k4 = K >> 2;
      const uint2* w2 = reinterpret_cast<const uint2*>(reinterpret_cast<const uint16_t*>(base) + static_cast<int64_t>(o) * K);
      for (int i = lane; i < k4; i += 32) {
        const uint2 raw = __ldg(w2 + i);
        float w0, w1, w2v, w3;
        if constexpr (WTYPE == 1) {
          w0 = m5_f16f(static_cast<uint16_t>(raw.x & 0xFFFFu));
          w1 = m5_f16f(static_cast<uint16_t>(raw.x >> 16));
          w2v = m5_f16f(static_cast<uint16_t>(raw.y & 0xFFFFu));
          w3 = m5_f16f(static_cast<uint16_t>(raw.y >> 16));
        } else {
          w0 = m5_bf16f(static_cast<uint16_t>(raw.x & 0xFFFFu));
          w1 = m5_bf16f(static_cast<uint16_t>(raw.x >> 16));
          w2v = m5_bf16f(static_cast<uint16_t>(raw.y & 0xFFFFu));
          w3 = m5_bf16f(static_cast<uint16_t>(raw.y >> 16));
        }
#pragma unroll
        for (int c = 0; c < kGrpNc; ++c) {
          if (c < nc) {
            const int ar = IsDown ? (ec + c) : cell_row[ec + c];
            const float4 xv = __ldg(reinterpret_cast<const float4*>(x_f32 + static_cast<int64_t>(ar) * K) + i);
            acc[c] = fmaf(w0, xv.x, fmaf(w1, xv.y, fmaf(w2v, xv.z, fmaf(w3, xv.w, acc[c]))));
          }
        }
      }
    }

#pragma unroll
    for (int c = 0; c < kGrpNc; ++c) {
      if (c < nc) acc[c] = m5_warp_sum(acc[c]);
    }

    if (lane == 0) {
#pragma unroll
      for (int c = 0; c < kGrpNc; ++c) {
        if (c < nc) {
          if constexpr (IsDown) {
            const float val = acc[c] * cell_w[ec + c];
            if constexpr (AtomicOut) {
              atomicAdd(out + static_cast<int64_t>(cell_row[ec + c]) * M + o, val);
            } else {
              out[static_cast<int64_t>(ec + c) * M + o] = val;
            }
          } else {
            out[static_cast<int64_t>(ec + c) * M + o] = acc[c];
          }
        }
      }
    }
  }
}

// Generic warp-vectorized Split-K GEMV for BF16, F16, and F32 (handles 1..4 rows + optional dual output!).
template <int TYPE, int R_BLK, int KS>
__global__ void __launch_bounds__(256) m5_gemv_float_kernel(
    const void* __restrict__ W, const float* __restrict__ X,
    float* __restrict__ Y1, int ld_y1, float* __restrict__ Y2, int ld_y2, int split_m,
    int R, int M, int K, int ld_x, bool add_to_y) {
  static_assert(TYPE == 0 || TYPE == 1 || TYPE == 30,
                "m5_gemv_float_kernel supports only F32(0), F16(1), BF16(30)");
  constexpr int RG = 8 / KS;
  __shared__ float sm_part[KS > 1 ? RG * KS * R_BLK : 1];

  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int ks = warp & (KS - 1);
  const int rg = warp / KS;

  const int row_m = static_cast<int>(blockIdx.x) * RG + rg;
  const int r0 = static_cast<int>(blockIdx.y) * R_BLK;
  if (row_m >= M || r0 >= R) return;
  const int nr = min(R_BLK, R - r0);
  float acc[R_BLK];
#pragma unroll
  for (int j = 0; j < R_BLK; ++j) acc[j] = 0.0f;

  const int k4 = K >> 2;
  const int stride = 32 * KS;
  const int start = ks * 32 + lane;

  if constexpr (TYPE == 0) {  // F32
    const float4* w4 = reinterpret_cast<const float4*>(static_cast<const float*>(W) + static_cast<int64_t>(row_m) * K);
    for (int i = start; i < k4; i += stride) {
      const float4 wv = __ldg(w4 + i);
#pragma unroll
      for (int j = 0; j < R_BLK; ++j) {
        if (j < nr) {
          const float4 xv = __ldg(reinterpret_cast<const float4*>(X + static_cast<int64_t>(r0 + j) * ld_x) + i);
          acc[j] = fmaf(wv.x, xv.x, fmaf(wv.y, xv.y, fmaf(wv.z, xv.z, fmaf(wv.w, xv.w, acc[j]))));
        }
      }
    }
  } else if ((K & 7) == 0 && (reinterpret_cast<uintptr_t>(W) & 15u) == 0) {  // F16 (1) or BF16 (30) — 128-bit uint4 (8 elems/load)
    const int k8 = K >> 3;
    const uint4* w8 = reinterpret_cast<const uint4*>(static_cast<const uint16_t*>(W) + static_cast<int64_t>(row_m) * K);
    for (int i = start; i < k8; i += stride) {
      const uint4 raw = __ldg(w8 + i);
      float2 p0, p1, p2, p3;
      if constexpr (TYPE == 1) {
        p0 = __half22float2(*reinterpret_cast<const __half2*>(&raw.x));
        p1 = __half22float2(*reinterpret_cast<const __half2*>(&raw.y));
        p2 = __half22float2(*reinterpret_cast<const __half2*>(&raw.z));
        p3 = __half22float2(*reinterpret_cast<const __half2*>(&raw.w));
      } else {
        p0 = make_float2(m5_bf16f(static_cast<uint16_t>(raw.x & 0xFFFFu)), m5_bf16f(static_cast<uint16_t>(raw.x >> 16)));
        p1 = make_float2(m5_bf16f(static_cast<uint16_t>(raw.y & 0xFFFFu)), m5_bf16f(static_cast<uint16_t>(raw.y >> 16)));
        p2 = make_float2(m5_bf16f(static_cast<uint16_t>(raw.z & 0xFFFFu)), m5_bf16f(static_cast<uint16_t>(raw.z >> 16)));
        p3 = make_float2(m5_bf16f(static_cast<uint16_t>(raw.w & 0xFFFFu)), m5_bf16f(static_cast<uint16_t>(raw.w >> 16)));
      }
      const int c4 = i << 1;
#pragma unroll
      for (int j = 0; j < R_BLK; ++j) {
        if (j < nr) {
          const float4* xr4 = reinterpret_cast<const float4*>(X + static_cast<int64_t>(r0 + j) * ld_x);
          const float4 xa = __ldg(xr4 + c4);
          const float4 xb = __ldg(xr4 + c4 + 1);
          float dot = fmaf(p0.x, xa.x, fmaf(p0.y, xa.y, fmaf(p1.x, xa.z, p1.y * xa.w)));
          dot = fmaf(p2.x, xb.x, fmaf(p2.y, xb.y, fmaf(p3.x, xb.z, fmaf(p3.y, xb.w, dot))));
          acc[j] += dot;
        }
      }
    }
  } else {  // F16 (1) or BF16 (30) fallback when K % 8 != 0 or W not 16B aligned
    const uint2* w2 = reinterpret_cast<const uint2*>(static_cast<const uint16_t*>(W) + static_cast<int64_t>(row_m) * K);
    for (int i = start; i < k4; i += stride) {
      const uint2 raw = __ldg(w2 + i);
      float w0, w1, w2v, w3;
      if constexpr (TYPE == 1) {
        const float2 p0 = __half22float2(*reinterpret_cast<const __half2*>(&raw.x));
        const float2 p1 = __half22float2(*reinterpret_cast<const __half2*>(&raw.y));
        w0 = p0.x; w1 = p0.y; w2v = p1.x; w3 = p1.y;
      } else {
        w0 = m5_bf16f(static_cast<uint16_t>(raw.x & 0xFFFFu));
        w1 = m5_bf16f(static_cast<uint16_t>(raw.x >> 16));
        w2v = m5_bf16f(static_cast<uint16_t>(raw.y & 0xFFFFu));
        w3 = m5_bf16f(static_cast<uint16_t>(raw.y >> 16));
      }
#pragma unroll
      for (int j = 0; j < R_BLK; ++j) {
        if (j < nr) {
          const float4 xv = __ldg(reinterpret_cast<const float4*>(X + static_cast<int64_t>(r0 + j) * ld_x) + i);
          acc[j] = fmaf(w0, xv.x, fmaf(w1, xv.y, fmaf(w2v, xv.z, fmaf(w3, xv.w, acc[j]))));
        }
      }
    }
  }
#pragma unroll
  for (int j = 0; j < R_BLK; ++j) {
    if (j < nr) acc[j] = m5_warp_sum(acc[j]);
  }
  const bool to_y2 = (Y2 != nullptr && row_m >= split_m);
  float* out_base = to_y2 ? Y2 : Y1;
  const int out_ld = to_y2 ? ld_y2 : ld_y1;
  const int out_col = to_y2 ? (row_m - split_m) : row_m;
  if constexpr (KS == 1) {
    if (lane == 0) {
#pragma unroll
      for (int j = 0; j < R_BLK; ++j) {
        if (j < nr) {
          float* dst = out_base + static_cast<int64_t>(r0 + j) * out_ld + out_col;
          *dst = add_to_y ? (*dst + acc[j]) : acc[j];
        }
      }
    }
  } else {
    if (lane == 0) {
#pragma unroll
      for (int j = 0; j < R_BLK; ++j) sm_part[(rg * KS + ks) * R_BLK + j] = acc[j];
    }
    __syncthreads();
    if (ks == 0 && lane == 0) {
#pragma unroll
      for (int j = 0; j < R_BLK; ++j) {
        if (j < nr) {
          float s = 0.0f;
#pragma unroll
          for (int k = 0; k < KS; ++k) s += sm_part[(rg * KS + k) * R_BLK + j];
          float* dst = out_base + static_cast<int64_t>(r0 + j) * out_ld + out_col;
          *dst = add_to_y ? (*dst + s) : s;
        }
      }
    }
  }
}

// ---- Native Ampere sm_80+ Direct Q8_0 x Dynamic INT8 Tensor Core GEMM (mma.m16n8k32.s32.s8.s8.s32) ----
// Eliminates Q8_0->FP16 weight materialization & HBM temp traffic and doubles TC throughput for dense prefill (R >= 16)!
__device__ __forceinline__ int32_t m5_q8_pack_s8x4(int q0, int q1, int q2, int q3) {
  const uint32_t u = static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(q0))) |
                     (static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(q1))) << 8) |
                     (static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(q2))) << 16) |
                     (static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(q3))) << 24);
  return static_cast<int32_t>(u);
}

__global__ void __launch_bounds__(256, 4) m5_q8_imma_quant_x_kernel(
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

  const int q1 = __shfl_down_sync(0xFFFFFFFFu, q, 1);
  const int q2 = __shfl_down_sync(0xFFFFFFFFu, q, 2);
  const int q3 = __shfl_down_sync(0xFFFFFFFFu, q, 3);
  if ((lane & 3) == 0) {
    x_qs[static_cast<int64_t>(r) * (K >> 2) + b * 8 + (lane >> 2)] = m5_q8_pack_s8x4(q, q1, q2, q3);
  }
  if (lane == 0) {
    x_sc[bi] = sc;
  }
}

__device__ __forceinline__ void stage_m5_q8_row_4blks_async(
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

__device__ __forceinline__ float m5_smem_q8_blk_d(const uint32_t* sm_row, int byte_off) {
  const int bw = byte_off >> 2;
  const bool bodd = (byte_off & 2) != 0;
  const uint32_t w0 = sm_row[bw];
  return vx::kern::f16f(static_cast<uint16_t>(bodd ? (w0 >> 16) : (w0 & 0xFFFFu)));
}

__device__ __forceinline__ int32_t m5_smem_q8_blk_qs(const uint32_t* sm_row, int byte_off, int word_i) {
  const int q_off = byte_off + 2 + (word_i << 2);
  const int bw = q_off >> 2;
  const bool qodd = (q_off & 2) != 0;
  if (!qodd) return static_cast<int32_t>(sm_row[bw]);
  return static_cast<int32_t>(__byte_perm(sm_row[bw], sm_row[bw + 1], 0x5432u));
}

template <bool AddToY>
__global__ void __launch_bounds__(128, 3) m5_gemm_q8_0_imma_kernel(
    const uint8_t* __restrict__ w, int64_t row_bytes,
    const int32_t* __restrict__ x_qs, const float* __restrict__ x_sc,
    int M, int N, int K, float* __restrict__ y, int64_t ldy) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  constexpr int W_STRIDE = 37;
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
  const int g_id = lane >> 2;
  const int t_id = lane & 3;
  const int sub_r = lane >> 4;
  const int wi = lane & 15;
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
      stage_m5_q8_row_4blks_async(src, nbytes, wi, sm_w[stg][warp][r_loc], &sm_odd[stg][warp][r_loc]);
    }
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
      const float sc_lo = m5_smem_q8_blk_d(sm_r_lo, off_lo);
      const float sc_hi = m5_smem_q8_blk_d(sm_r_hi, off_hi);
      const int32_t a0 = m5_smem_q8_blk_qs(sm_r_lo, off_lo, t_id);
      const int32_t a1 = m5_smem_q8_blk_qs(sm_r_hi, off_hi, t_id);
      const int32_t a2 = m5_smem_q8_blk_qs(sm_r_lo, off_lo, t_id + 4);
      const int32_t a3 = m5_smem_q8_blk_qs(sm_r_hi, off_hi, t_id + 4);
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
  auto store_out = [&](int r_out, int c_loc, float v) {
    float* dst = y + static_cast<int64_t>(n_tile + c_loc) * ldy + r_out;
    if constexpr (AddToY) *dst += v;
    else *dst = v;
  };
#pragma unroll
  for (int nt = 0; nt < 4; ++nt) {
    const int c0 = 8 * nt + 2 * t_id;
    const int c1 = c0 + 1;
    if (r_lo < M) {
      if (c0 < ntok) store_out(r_lo, c0, acc[nt][0]);
      if (c1 < ntok) store_out(r_lo, c1, acc[nt][1]);
    }
    if (r_hi < M) {
      if (c0 < ntok) store_out(r_hi, c0, acc[nt][2]);
      if (c1 < ntok) store_out(r_hi, c1, acc[nt][3]);
    }
  }
#else
  (void)w; (void)row_bytes; (void)x_qs; (void)x_sc; (void)M; (void)N; (void)K; (void)y; (void)ldy;
#endif
}

// Convert X [R, K] (stride ld_x) -> contiguous __half [R, K] for cuBLAS Tensor Core prefill.
__global__ void __launch_bounds__(256) m5_x_f32_to_f16_kernel(
    const float* __restrict__ X, int R, int K, int ld_x, __half* __restrict__ dst) {
  const int k4 = K >> 2;
  const size_t total = static_cast<size_t>(R) * k4;
  for (size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x; idx < total;
       idx += static_cast<size_t>(gridDim.x) * blockDim.x) {
    const int r = static_cast<int>(idx / k4);
    const int c4 = static_cast<int>(idx - static_cast<size_t>(r) * k4);
    const float4 v = __ldg(reinterpret_cast<const float4*>(X + static_cast<int64_t>(r) * ld_x) + c4);
    const __half2 h0 = __floats2half2_rn(v.x, v.y);
    const __half2 h1 = __floats2half2_rn(v.z, v.w);
    reinterpret_cast<uint2*>(dst)[idx] = make_uint2(*reinterpret_cast<const uint32_t*>(&h0),
                                                    *reinterpret_cast<const uint32_t*>(&h1));
  }
}

// Convert X [R, K] (stride ld_x) -> contiguous __nv_bfloat16 [R, K] for native Ampere BF16 cuBLAS prefill.
__global__ void __launch_bounds__(256) m5_x_f32_to_bf16_kernel(
    const float* __restrict__ X, int R, int K, int ld_x, __nv_bfloat16* __restrict__ dst) {
  const int k4 = K >> 2;
  const size_t total = static_cast<size_t>(R) * k4;
  for (size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x; idx < total;
       idx += static_cast<size_t>(gridDim.x) * blockDim.x) {
    const int r = static_cast<int>(idx / k4);
    const int c4 = static_cast<int>(idx - static_cast<size_t>(r) * k4);
    const float4 v = __ldg(reinterpret_cast<const float4*>(X + static_cast<int64_t>(r) * ld_x) + c4);
    const __nv_bfloat162 b0 = __floats2bfloat162_rn(v.x, v.y);
    const __nv_bfloat162 b1 = __floats2bfloat162_rn(v.z, v.w);
    reinterpret_cast<uint2*>(dst)[idx] = make_uint2(*reinterpret_cast<const uint32_t*>(&b0),
                                                    *reinterpret_cast<const uint32_t*>(&b1));
  }
}

// Dequantize a tile of M_tile rows of Q8_0 / BF16 / F16 / F32 weights into contiguous FP16 [M_tile, K].
__global__ void __launch_bounds__(256) m5_deq_q8_0_to_f16_kernel(
    const uint8_t* __restrict__ W, int m0, int mb, int K, __half* __restrict__ dst) {
  const int nb = K >> 5;
  const int64_t total_blks = static_cast<int64_t>(mb) * nb;
  for (int64_t bid = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x; bid < total_blks;
       bid += static_cast<int64_t>(gridDim.x) * blockDim.x) {
    const int rm = static_cast<int>(bid / nb);
    const int b = static_cast<int>(bid - static_cast<int64_t>(rm) * nb);
    const uint8_t* blk = W + (static_cast<int64_t>(m0 + rm) * nb + b) * 34;
    float dw;
    int32_t qw[8];
    load_q8_0_block(blk, dw, qw);
    uint2* out = reinterpret_cast<uint2*>(dst + bid * 32);
#pragma unroll
    for (int k = 0; k < 8; ++k) {
      const uint32_t w = static_cast<uint32_t>(qw[k]);
      const __half2 h0 = __floats2half2_rn(
          dw * static_cast<float>(static_cast<int8_t>(w & 0xFFu)),
          dw * static_cast<float>(static_cast<int8_t>((w >> 8) & 0xFFu)));
      const __half2 h1 = __floats2half2_rn(
          dw * static_cast<float>(static_cast<int8_t>((w >> 16) & 0xFFu)),
          dw * static_cast<float>(static_cast<int8_t>((w >> 24) & 0xFFu)));
      out[k] = make_uint2(*reinterpret_cast<const uint32_t*>(&h0),
                          *reinterpret_cast<const uint32_t*>(&h1));
    }
  }
}

template <int TYPE>
__global__ void __launch_bounds__(256) m5_deq_float_to_f16_kernel(
    const void* __restrict__ W, int m0, int mb, int K, __half* __restrict__ dst) {
  static_assert(TYPE == 0 || TYPE == 1 || TYPE == 30,
                "m5_deq_float_to_f16_kernel supports only F32(0), F16(1), BF16(30)");
  const int64_t n4 = (static_cast<int64_t>(mb) * K) >> 2;
  const int64_t off_elems = static_cast<int64_t>(m0) * K;
  for (int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x; idx < n4;
       idx += static_cast<int64_t>(gridDim.x) * blockDim.x) {
    if constexpr (TYPE == 1) {  // F16 copy
      reinterpret_cast<uint2*>(dst)[idx] =
          __ldg(reinterpret_cast<const uint2*>(static_cast<const __half*>(W) + off_elems) + idx);
    } else if constexpr (TYPE == 30) {  // BF16 -> F16
      const uint2 raw = __ldg(reinterpret_cast<const uint2*>(static_cast<const uint16_t*>(W) + off_elems) + idx);
      const __half2 h0 = __floats2half2_rn(m5_bf16f(static_cast<uint16_t>(raw.x & 0xFFFFu)),
                                           m5_bf16f(static_cast<uint16_t>(raw.x >> 16)));
      const __half2 h1 = __floats2half2_rn(m5_bf16f(static_cast<uint16_t>(raw.y & 0xFFFFu)),
                                           m5_bf16f(static_cast<uint16_t>(raw.y >> 16)));
      reinterpret_cast<uint2*>(dst)[idx] = make_uint2(*reinterpret_cast<const uint32_t*>(&h0),
                                                      *reinterpret_cast<const uint32_t*>(&h1));
    } else {  // F32 -> F16
      const float4 v = __ldg(reinterpret_cast<const float4*>(static_cast<const float*>(W) + off_elems) + idx);
      const __half2 h0 = __floats2half2_rn(v.x, v.y);
      const __half2 h1 = __floats2half2_rn(v.z, v.w);
      reinterpret_cast<uint2*>(dst)[idx] = make_uint2(*reinterpret_cast<const uint32_t*>(&h0),
                                                      *reinterpret_cast<const uint32_t*>(&h1));
    }
  }
}

// ---- Wide Residual & Norm kernels ----
__global__ void __launch_bounds__(256) m5_init_streams_kernel(
    const float* __restrict__ emb, float* __restrict__ streams, int R, int D) {
  const int r = static_cast<int>(blockIdx.y);
  const int d4 = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
  const int D4 = D >> 2;
  if (r >= R || d4 >= D4) return;
  const float4 v = __ldg(reinterpret_cast<const float4*>(emb + static_cast<int64_t>(r) * D) + d4);
  float4* st4 = reinterpret_cast<float4*>(streams + static_cast<int64_t>(r) * 3 * D);
  st4[d4] = v;
  st4[D4 + d4] = v;
  st4[2 * D4 + d4] = v;
}

__global__ void __launch_bounds__(256) m5_wide_res_read_rmsnorm_kernel(
    const float* __restrict__ streams, float r0, float r1, float r2,
    const float* __restrict__ nw, float eps, float* __restrict__ out, int R, int D) {
  __shared__ float sm[32];
  const int r = static_cast<int>(blockIdx.x);
  if (r >= R) return;
  const int tid = static_cast<int>(threadIdx.x);
  const float* s0 = streams + static_cast<int64_t>(r) * 3 * D;
  const float* s1 = s0 + D;
  const float* s2 = s1 + D;
  float* y = out + static_cast<int64_t>(r) * D;

  if (D == 3072) {
    // Single-pass 128-bit float4 vectorized read (3072 / 4 = 768 = 3 x 256 -> ZERO 2nd pass over streams!)
    const float4* s04 = reinterpret_cast<const float4*>(s0);
    const float4* s14 = reinterpret_cast<const float4*>(s1);
    const float4* s24 = reinterpret_cast<const float4*>(s2);
    const float4* nw4 = reinterpret_cast<const float4*>(nw);
    float4* y4 = reinterpret_cast<float4*>(y);
    float4 vc[3];
    float ss = 0.0f;
#pragma unroll
    for (int k = 0; k < 3; ++k) {
      const int idx = tid + k * 256;
      const float4 a = __ldg(s04 + idx), b = __ldg(s14 + idx), c = __ldg(s24 + idx);
      vc[k].x = r0 * a.x + r1 * b.x + r2 * c.x;
      vc[k].y = r0 * a.y + r1 * b.y + r2 * c.y;
      vc[k].z = r0 * a.z + r1 * b.z + r2 * c.z;
      vc[k].w = r0 * a.w + r1 * b.w + r2 * c.w;
      ss = fmaf(vc[k].x, vc[k].x, fmaf(vc[k].y, vc[k].y, fmaf(vc[k].z, vc[k].z, fmaf(vc[k].w, vc[k].w, ss))));
    }
    ss = m5_block_sum(ss, sm);
    const float inv = rsqrtf(ss * (1.0f / 3072.0f) + eps);
#pragma unroll
    for (int k = 0; k < 3; ++k) {
      const int idx = tid + k * 256;
      const float4 w = __ldg(nw4 + idx);
      y4[idx] = make_float4(vc[k].x * inv * w.x, vc[k].y * inv * w.y, vc[k].z * inv * w.z, vc[k].w * inv * w.w);
    }
    return;
  }

  float ss = 0.0f;
  for (int i = tid; i < D; i += 256) {
    const float v = r0 * s0[i] + r1 * s1[i] + r2 * s2[i];
    ss = fmaf(v, v, ss);
  }
  ss = m5_block_sum(ss, sm);
  const float inv = rsqrtf(ss / static_cast<float>(D) + eps);
  for (int i = tid; i < D; i += 256) {
    const float v = r0 * s0[i] + r1 * s1[i] + r2 * s2[i];
    y[i] = v * inv * nw[i];
  }
}

__global__ void __launch_bounds__(256) m5_wide_res_dual_read_rmsnorm_kernel(
    const float* __restrict__ streams,
    float r0a, float r1a, float r2a, const float* __restrict__ nwa,
    float r0b, float r1b, float r2b, const float* __restrict__ nwb,
    float eps, float* __restrict__ out_a, float* __restrict__ out_b, int R, int D) {
  __shared__ float sma[32], smb[32];
  const int r = static_cast<int>(blockIdx.x);
  if (r >= R) return;
  const int tid = static_cast<int>(threadIdx.x);
  const float* s0 = streams + static_cast<int64_t>(r) * 3 * D;
  const float* s1 = s0 + D;
  const float* s2 = s1 + D;
  float* ya = out_a + static_cast<int64_t>(r) * D;
  float* yb = out_b + static_cast<int64_t>(r) * D;

  if (D == 3072) {
    const float4* s04 = reinterpret_cast<const float4*>(s0);
    const float4* s14 = reinterpret_cast<const float4*>(s1);
    const float4* s24 = reinterpret_cast<const float4*>(s2);
    const float4* wa4 = reinterpret_cast<const float4*>(nwa);
    const float4* wb4 = reinterpret_cast<const float4*>(nwb);
    float4* ya4 = reinterpret_cast<float4*>(ya);
    float4* yb4 = reinterpret_cast<float4*>(yb);
    float4 va[3], vb[3];
    float ssa = 0.0f, ssb = 0.0f;
#pragma unroll
    for (int k = 0; k < 3; ++k) {
      const int idx = tid + k * 256;
      const float4 a = __ldg(s04 + idx), b = __ldg(s14 + idx), c = __ldg(s24 + idx);
      va[k].x = r0a * a.x + r1a * b.x + r2a * c.x;
      va[k].y = r0a * a.y + r1a * b.y + r2a * c.y;
      va[k].z = r0a * a.z + r1a * b.z + r2a * c.z;
      va[k].w = r0a * a.w + r1a * b.w + r2a * c.w;
      vb[k].x = r0b * a.x + r1b * b.x + r2b * c.x;
      vb[k].y = r0b * a.y + r1b * b.y + r2b * c.y;
      vb[k].z = r0b * a.z + r1b * b.z + r2b * c.z;
      vb[k].w = r0b * a.w + r1b * b.w + r2b * c.w;
      ssa = fmaf(va[k].x, va[k].x, fmaf(va[k].y, va[k].y, fmaf(va[k].z, va[k].z, fmaf(va[k].w, va[k].w, ssa))));
      ssb = fmaf(vb[k].x, vb[k].x, fmaf(vb[k].y, vb[k].y, fmaf(vb[k].z, vb[k].z, fmaf(vb[k].w, vb[k].w, ssb))));
    }
    ssa = m5_block_sum(ssa, sma);
    ssb = m5_block_sum(ssb, smb);
    const float inva = rsqrtf(ssa * (1.0f / 3072.0f) + eps);
    const float invb = rsqrtf(ssb * (1.0f / 3072.0f) + eps);
#pragma unroll
    for (int k = 0; k < 3; ++k) {
      const int idx = tid + k * 256;
      const float4 wa = __ldg(wa4 + idx), wb = __ldg(wb4 + idx);
      ya4[idx] = make_float4(va[k].x * inva * wa.x, va[k].y * inva * wa.y, va[k].z * inva * wa.z, va[k].w * inva * wa.w);
      yb4[idx] = make_float4(vb[k].x * invb * wb.x, vb[k].y * invb * wb.y, vb[k].z * invb * wb.z, vb[k].w * invb * wb.w);
    }
    return;
  }

  float ssa = 0.0f, ssb = 0.0f;
  for (int i = tid; i < D; i += 256) {
    const float v0 = s0[i], v1 = s1[i], v2 = s2[i];
    const float va = r0a * v0 + r1a * v1 + r2a * v2;
    const float vb = r0b * v0 + r1b * v1 + r2b * v2;
    ssa = fmaf(va, va, ssa);
    ssb = fmaf(vb, vb, ssb);
  }
  ssa = m5_block_sum(ssa, sma);
  ssb = m5_block_sum(ssb, smb);
  const float inva = rsqrtf(ssa / static_cast<float>(D) + eps);
  const float invb = rsqrtf(ssb / static_cast<float>(D) + eps);
  for (int i = tid; i < D; i += 256) {
    const float v0 = s0[i], v1 = s1[i], v2 = s2[i];
    ya[i] = (r0a * v0 + r1a * v1 + r2a * v2) * inva * nwa[i];
    yb[i] = (r0b * v0 + r1b * v1 + r2b * v2) * invb * nwb[i];
  }
}

__global__ void __launch_bounds__(256) m5_wide_res_write_kernel(
    float* __restrict__ streams, float ret0, float ret1, float ret2,
    float wr0, float wr1, float wr2,
    const float* __restrict__ u1, const float* __restrict__ u2, int R, int D) {
  const int r = static_cast<int>(blockIdx.y);
  const int d4 = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
  const int D4 = D >> 2;
  if (r >= R || d4 >= D4) return;
  const int64_t off4 = static_cast<int64_t>(r) * D4 + d4;
  float4 u = __ldg(reinterpret_cast<const float4*>(u1) + off4);
  if (u2) {
    const float4 v2 = __ldg(reinterpret_cast<const float4*>(u2) + off4);
    u.x += v2.x; u.y += v2.y; u.z += v2.z; u.w += v2.w;
  }
  float4* st4 = reinterpret_cast<float4*>(streams + static_cast<int64_t>(r) * 3 * D);
  float4 s0 = st4[d4], s1 = st4[D4 + d4], s2 = st4[2 * D4 + d4];
  st4[d4]          = make_float4(fmaf(ret0, s0.x, wr0 * u.x), fmaf(ret0, s0.y, wr0 * u.y),
                                 fmaf(ret0, s0.z, wr0 * u.z), fmaf(ret0, s0.w, wr0 * u.w));
  st4[D4 + d4]     = make_float4(fmaf(ret1, s1.x, wr1 * u.x), fmaf(ret1, s1.y, wr1 * u.y),
                                 fmaf(ret1, s1.z, wr1 * u.z), fmaf(ret1, s1.w, wr1 * u.w));
  st4[2 * D4 + d4] = make_float4(fmaf(ret2, s2.x, wr2 * u.x), fmaf(ret2, s2.y, wr2 * u.y),
                                 fmaf(ret2, s2.z, wr2 * u.z), fmaf(ret2, s2.w, wr2 * u.w));
}

// Bit-exact fused WideResWrite(u1 [+ u2]) + next WideResRead_RMSNorm (eliminates 1 launch + 3*R*D streams read!).
__global__ void __launch_bounds__(256) m5_wide_res_write_read_rmsnorm_kernel(
    float* __restrict__ streams, float ret0, float ret1, float ret2,
    float wr0, float wr1, float wr2,
    const float* __restrict__ u1, const float* __restrict__ u2,
    float r0, float r1, float r2, const float* __restrict__ nw,
    float eps, float* __restrict__ out, int R, int D) {
  __shared__ float sm[32];
  const int r = static_cast<int>(blockIdx.x);
  if (r >= R) return;
  const int tid = static_cast<int>(threadIdx.x);
  float* s0 = streams + static_cast<int64_t>(r) * 3 * D;
  float* s1 = s0 + D;
  float* s2 = s1 + D;
  const float* u1r = u1 + static_cast<int64_t>(r) * D;
  const float* u2r = u2 ? (u2 + static_cast<int64_t>(r) * D) : nullptr;
  float* y = out + static_cast<int64_t>(r) * D;

  if (D == 3072) {
    float4* s04 = reinterpret_cast<float4*>(s0);
    float4* s14 = reinterpret_cast<float4*>(s1);
    float4* s24 = reinterpret_cast<float4*>(s2);
    const float4* u14 = reinterpret_cast<const float4*>(u1r);
    const float4* u24 = reinterpret_cast<const float4*>(u2r);
    const float4* nw4 = reinterpret_cast<const float4*>(nw);
    float4* y4 = reinterpret_cast<float4*>(y);
    float4 vc[3];
    float ss = 0.0f;
#pragma unroll
    for (int k = 0; k < 3; ++k) {
      const int idx = tid + k * 256;
      float4 u = __ldg(u14 + idx);
      if (u24) {
        const float4 v2 = __ldg(u24 + idx);
        u.x += v2.x; u.y += v2.y; u.z += v2.z; u.w += v2.w;
      }
      const float4 oa = s04[idx], ob = s14[idx], oc = s24[idx];
      const float4 a = make_float4(fmaf(ret0, oa.x, wr0 * u.x), fmaf(ret0, oa.y, wr0 * u.y),
                                   fmaf(ret0, oa.z, wr0 * u.z), fmaf(ret0, oa.w, wr0 * u.w));
      const float4 b = make_float4(fmaf(ret1, ob.x, wr1 * u.x), fmaf(ret1, ob.y, wr1 * u.y),
                                   fmaf(ret1, ob.z, wr1 * u.z), fmaf(ret1, ob.w, wr1 * u.w));
      const float4 c = make_float4(fmaf(ret2, oc.x, wr2 * u.x), fmaf(ret2, oc.y, wr2 * u.y),
                                   fmaf(ret2, oc.z, wr2 * u.z), fmaf(ret2, oc.w, wr2 * u.w));
      s04[idx] = a;
      s14[idx] = b;
      s24[idx] = c;
      vc[k].x = r0 * a.x + r1 * b.x + r2 * c.x;
      vc[k].y = r0 * a.y + r1 * b.y + r2 * c.y;
      vc[k].z = r0 * a.z + r1 * b.z + r2 * c.z;
      vc[k].w = r0 * a.w + r1 * b.w + r2 * c.w;
      ss = fmaf(vc[k].x, vc[k].x, fmaf(vc[k].y, vc[k].y, fmaf(vc[k].z, vc[k].z, fmaf(vc[k].w, vc[k].w, ss))));
    }
    ss = m5_block_sum(ss, sm);
    const float inv = rsqrtf(ss * (1.0f / 3072.0f) + eps);
#pragma unroll
    for (int k = 0; k < 3; ++k) {
      const int idx = tid + k * 256;
      const float4 w = __ldg(nw4 + idx);
      y4[idx] = make_float4(vc[k].x * inv * w.x, vc[k].y * inv * w.y, vc[k].z * inv * w.z, vc[k].w * inv * w.w);
    }
    return;
  }

  float ss = 0.0f;
  for (int i = tid; i < D; i += 256) {
    const float u = u1r[i] + (u2r ? u2r[i] : 0.0f);
    const float a = fmaf(ret0, s0[i], wr0 * u);
    const float b = fmaf(ret1, s1[i], wr1 * u);
    const float c = fmaf(ret2, s2[i], wr2 * u);
    s0[i] = a; s1[i] = b; s2[i] = c;
    const float v = r0 * a + r1 * b + r2 * c;
    ss = fmaf(v, v, ss);
  }
  ss = m5_block_sum(ss, sm);
  const float inv = rsqrtf(ss / static_cast<float>(D) + eps);
  for (int i = tid; i < D; i += 256) {
    const float v = r0 * s0[i] + r1 * s1[i] + r2 * s2[i];
    y[i] = v * inv * nw[i];
  }
}

// Bit-exact fused WideResWrite(u1 [+ u2]) + next WideResDualRead_RMSNorm (MoE layer -> next MoE layer!).
__global__ void __launch_bounds__(256) m5_wide_res_write_dual_read_rmsnorm_kernel(
    float* __restrict__ streams, float ret0, float ret1, float ret2,
    float wr0, float wr1, float wr2,
    const float* __restrict__ u1, const float* __restrict__ u2,
    float r0a, float r1a, float r2a, const float* __restrict__ nwa,
    float r0b, float r1b, float r2b, const float* __restrict__ nwb,
    float eps, float* __restrict__ out_a, float* __restrict__ out_b, int R, int D) {
  __shared__ float sma[32], smb[32];
  const int r = static_cast<int>(blockIdx.x);
  if (r >= R) return;
  const int tid = static_cast<int>(threadIdx.x);
  float* s0 = streams + static_cast<int64_t>(r) * 3 * D;
  float* s1 = s0 + D;
  float* s2 = s1 + D;
  const float* u1r = u1 + static_cast<int64_t>(r) * D;
  const float* u2r = u2 ? (u2 + static_cast<int64_t>(r) * D) : nullptr;
  float* ya = out_a + static_cast<int64_t>(r) * D;
  float* yb = out_b + static_cast<int64_t>(r) * D;

  if (D == 3072) {
    float4* s04 = reinterpret_cast<float4*>(s0);
    float4* s14 = reinterpret_cast<float4*>(s1);
    float4* s24 = reinterpret_cast<float4*>(s2);
    const float4* u14 = reinterpret_cast<const float4*>(u1r);
    const float4* u24 = reinterpret_cast<const float4*>(u2r);
    const float4* wa4 = reinterpret_cast<const float4*>(nwa);
    const float4* wb4 = reinterpret_cast<const float4*>(nwb);
    float4* ya4 = reinterpret_cast<float4*>(ya);
    float4* yb4 = reinterpret_cast<float4*>(yb);
    float4 va[3], vb[3];
    float ssa = 0.0f, ssb = 0.0f;
#pragma unroll
    for (int k = 0; k < 3; ++k) {
      const int idx = tid + k * 256;
      float4 u = __ldg(u14 + idx);
      if (u24) {
        const float4 v2 = __ldg(u24 + idx);
        u.x += v2.x; u.y += v2.y; u.z += v2.z; u.w += v2.w;
      }
      const float4 oa = s04[idx], ob = s14[idx], oc = s24[idx];
      const float4 a = make_float4(fmaf(ret0, oa.x, wr0 * u.x), fmaf(ret0, oa.y, wr0 * u.y),
                                   fmaf(ret0, oa.z, wr0 * u.z), fmaf(ret0, oa.w, wr0 * u.w));
      const float4 b = make_float4(fmaf(ret1, ob.x, wr1 * u.x), fmaf(ret1, ob.y, wr1 * u.y),
                                   fmaf(ret1, ob.z, wr1 * u.z), fmaf(ret1, ob.w, wr1 * u.w));
      const float4 c = make_float4(fmaf(ret2, oc.x, wr2 * u.x), fmaf(ret2, oc.y, wr2 * u.y),
                                   fmaf(ret2, oc.z, wr2 * u.z), fmaf(ret2, oc.w, wr2 * u.w));
      s04[idx] = a;
      s14[idx] = b;
      s24[idx] = c;
      va[k].x = r0a * a.x + r1a * b.x + r2a * c.x;
      va[k].y = r0a * a.y + r1a * b.y + r2a * c.y;
      va[k].z = r0a * a.z + r1a * b.z + r2a * c.z;
      va[k].w = r0a * a.w + r1a * b.w + r2a * c.w;
      vb[k].x = r0b * a.x + r1b * b.x + r2b * c.x;
      vb[k].y = r0b * a.y + r1b * b.y + r2b * c.y;
      vb[k].z = r0b * a.z + r1b * b.z + r2b * c.z;
      vb[k].w = r0b * a.w + r1b * b.w + r2b * c.w;
      ssa = fmaf(va[k].x, va[k].x, fmaf(va[k].y, va[k].y, fmaf(va[k].z, va[k].z, fmaf(va[k].w, va[k].w, ssa))));
      ssb = fmaf(vb[k].x, vb[k].x, fmaf(vb[k].y, vb[k].y, fmaf(vb[k].z, vb[k].z, fmaf(vb[k].w, vb[k].w, ssb))));
    }
    ssa = m5_block_sum(ssa, sma);
    ssb = m5_block_sum(ssb, smb);
    const float inva = rsqrtf(ssa * (1.0f / 3072.0f) + eps);
    const float invb = rsqrtf(ssb * (1.0f / 3072.0f) + eps);
#pragma unroll
    for (int k = 0; k < 3; ++k) {
      const int idx = tid + k * 256;
      const float4 wa = __ldg(wa4 + idx), wb = __ldg(wb4 + idx);
      ya4[idx] = make_float4(va[k].x * inva * wa.x, va[k].y * inva * wa.y, va[k].z * inva * wa.z, va[k].w * inva * wa.w);
      yb4[idx] = make_float4(vb[k].x * invb * wb.x, vb[k].y * invb * wb.y, vb[k].z * invb * wb.z, vb[k].w * invb * wb.w);
    }
    return;
  }

  float ssa = 0.0f, ssb = 0.0f;
  for (int i = tid; i < D; i += 256) {
    const float u = u1r[i] + (u2r ? u2r[i] : 0.0f);
    const float a = fmaf(ret0, s0[i], wr0 * u);
    const float b = fmaf(ret1, s1[i], wr1 * u);
    const float c = fmaf(ret2, s2[i], wr2 * u);
    s0[i] = a; s1[i] = b; s2[i] = c;
    const float va = r0a * a + r1a * b + r2a * c;
    const float vb = r0b * a + r1b * b + r2b * c;
    ssa = fmaf(va, va, ssa);
    ssb = fmaf(vb, vb, ssb);
  }
  ssa = m5_block_sum(ssa, sma);
  ssb = m5_block_sum(ssb, smb);
  const float inva = rsqrtf(ssa / static_cast<float>(D) + eps);
  const float invb = rsqrtf(ssb / static_cast<float>(D) + eps);
  for (int i = tid; i < D; i += 256) {
    const float a = s0[i], b = s1[i], c = s2[i];
    ya[i] = (r0a * a + r1a * b + r2a * c) * inva * nwa[i];
    yb[i] = (r0b * a + r1b * b + r2b * c) * invb * nwb[i];
  }
}

__global__ void __launch_bounds__(256) m5_rmsnorm_kernel(
    const float* __restrict__ x, const float* __restrict__ nw, float eps,
    float* __restrict__ out, int R, int D) {
  __shared__ float sm[32];
  const int r = static_cast<int>(blockIdx.x);
  if (r >= R) return;
  const int tid = static_cast<int>(threadIdx.x);
  const float* xr = x + static_cast<int64_t>(r) * D;
  float* yr = out + static_cast<int64_t>(r) * D;
  if (D == 768 || D == 3072) {
    const int D4 = D >> 2;
    const float4* x4 = reinterpret_cast<const float4*>(xr);
    const float4* w4 = reinterpret_cast<const float4*>(nw);
    float4* y4 = reinterpret_cast<float4*>(yr);
    if (D == 768) {
      float4 v = (tid < 192) ? __ldg(x4 + tid) : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
      float ss = fmaf(v.x, v.x, fmaf(v.y, v.y, fmaf(v.z, v.z, v.w * v.w)));
      ss = m5_block_sum(ss, sm);
      if (tid < 192) {
        const float inv = rsqrtf(ss * (1.0f / 768.0f) + eps);
        const float4 w = __ldg(w4 + tid);
        y4[tid] = make_float4(v.x * inv * w.x, v.y * inv * w.y, v.z * inv * w.z, v.w * inv * w.w);
      }
      return;
    }
    float4 vc[3];
    float ss = 0.0f;
#pragma unroll
    for (int k = 0; k < 3; ++k) {
      vc[k] = __ldg(x4 + tid + k * 256);
      ss = fmaf(vc[k].x, vc[k].x, fmaf(vc[k].y, vc[k].y, fmaf(vc[k].z, vc[k].z, fmaf(vc[k].w, vc[k].w, ss))));
    }
    ss = m5_block_sum(ss, sm);
    const float inv = rsqrtf(ss * (1.0f / 3072.0f) + eps);
#pragma unroll
    for (int k = 0; k < 3; ++k) {
      const int idx = tid + k * 256;
      const float4 w = __ldg(w4 + idx);
      y4[idx] = make_float4(vc[k].x * inv * w.x, vc[k].y * inv * w.y, vc[k].z * inv * w.z, vc[k].w * inv * w.w);
    }
    (void)D4;
    return;
  }
  float ss = 0.0f;
  for (int i = tid; i < D; i += 256) {
    const float v = xr[i];
    ss = fmaf(v, v, ss);
  }
  ss = m5_block_sum(ss, sm);
  const float inv = rsqrtf(ss / static_cast<float>(D) + eps);
  for (int i = tid; i < D; i += 256) {
    yr[i] = xr[i] * inv * nw[i];
  }
}

__global__ void __launch_bounds__(256) m5_rmsnorm_concat2_kernel(
    const float* __restrict__ a, const float* __restrict__ nwa,
    const float* __restrict__ b, const float* __restrict__ nwb,
    float eps, float* __restrict__ out_2d, int R, int D) {
  __shared__ float sma[32], smb[32];
  const int r = static_cast<int>(blockIdx.x);
  if (r >= R) return;
  const float* ar = a + static_cast<int64_t>(r) * D;
  const float* br = b + static_cast<int64_t>(r) * D;
  float ssa = 0.0f, ssb = 0.0f;
  for (int i = static_cast<int>(threadIdx.x); i < D; i += static_cast<int>(blockDim.x)) {
    ssa = fmaf(ar[i], ar[i], ssa);
    ssb = fmaf(br[i], br[i], ssb);
  }
  ssa = m5_block_sum(ssa, sma);
  ssb = m5_block_sum(ssb, smb);
  const float inva = rsqrtf(ssa / static_cast<float>(D) + eps);
  const float invb = rsqrtf(ssb / static_cast<float>(D) + eps);
  float* yr = out_2d + static_cast<int64_t>(r) * (2 * D);
  for (int i = static_cast<int>(threadIdx.x); i < D; i += static_cast<int>(blockDim.x)) {
    yr[i]     = ar[i] * inva * nwa[i];
    yr[D + i] = br[i] * invb * nwb[i];
  }
}

__global__ void __launch_bounds__(256) m5_layernorm_kernel(
    const float* __restrict__ x, const float* __restrict__ w, const float* __restrict__ b,
    float eps, float* __restrict__ out, int R, int D) {
  __shared__ float sm[32];
  const int r = static_cast<int>(blockIdx.x);
  if (r >= R) return;
  const float* xr = x + static_cast<int64_t>(r) * D;
  float sum = 0.0f;
  for (int i = static_cast<int>(threadIdx.x); i < D; i += static_cast<int>(blockDim.x)) sum += xr[i];
  const float mean = m5_block_sum(sum, sm) / static_cast<float>(D);
  float var = 0.0f;
  for (int i = static_cast<int>(threadIdx.x); i < D; i += static_cast<int>(blockDim.x)) {
    const float d = xr[i] - mean;
    var = fmaf(d, d, var);
  }
  const float inv = rsqrtf(m5_block_sum(var, sm) / static_cast<float>(D) + eps);
  float* yr = out + static_cast<int64_t>(r) * D;
  for (int i = static_cast<int>(threadIdx.x); i < D; i += static_cast<int>(blockDim.x)) {
    const float wi = w ? w[i] : 1.0f;
    const float bi = b ? b[i] : 0.0f;
    yr[i] = (xr[i] - mean) * inv * wi + bi;
  }
}

__global__ void __launch_bounds__(256) m5_clamped_relu2_kernel(float* __restrict__ x, int64_t n, float c) {
  const int64_t n4 = n >> 2;
  float4* x4 = reinterpret_cast<float4*>(x);
  for (int64_t i = static_cast<int64_t>(blockIdx.x) * 256 + threadIdx.x; i < n4;
       i += static_cast<int64_t>(gridDim.x) * 256) {
    const float4 v = x4[i];
    x4[i] = make_float4(vx::mistral5::fitq::clamped_relu2(v.x, c),
                        vx::mistral5::fitq::clamped_relu2(v.y, c),
                        vx::mistral5::fitq::clamped_relu2(v.z, c),
                        vx::mistral5::fitq::clamped_relu2(v.w, c));
  }
  for (int64_t i = (n4 << 2) + static_cast<int64_t>(blockIdx.x) * 256 + threadIdx.x; i < n;
       i += static_cast<int64_t>(gridDim.x) * 256) {
    x[i] = vx::mistral5::fitq::clamped_relu2(x[i], c);
  }
}

__global__ void __launch_bounds__(256) m5_clamped_relu2_counted_kernel(
    float* __restrict__ h, int n_cells_max, int K, float c, const int* __restrict__ d_counts) {
  const int n_cells = d_counts ? d_counts[1] : n_cells_max;
  const int64_t n = static_cast<int64_t>(n_cells) * static_cast<int64_t>(K);
  const int64_t n4 = n >> 2;
  float4* x4 = reinterpret_cast<float4*>(h);
  const int64_t tid = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
  for (int64_t i = tid; i < n4; i += stride) {
    const float4 v = x4[i];
    x4[i] = make_float4(vx::mistral5::fitq::clamped_relu2(v.x, c),
                        vx::mistral5::fitq::clamped_relu2(v.y, c),
                        vx::mistral5::fitq::clamped_relu2(v.z, c),
                        vx::mistral5::fitq::clamped_relu2(v.w, c));
  }
}

__global__ void __launch_bounds__(256) m5_add2_kernel(
    float* __restrict__ dst, const float* __restrict__ a, const float* __restrict__ b,
    const float* __restrict__ c_opt, int64_t n) {
  const int64_t n4 = n >> 2;
  float4* d4 = reinterpret_cast<float4*>(dst);
  const float4* a4 = reinterpret_cast<const float4*>(a);
  const float4* b4 = reinterpret_cast<const float4*>(b);
  const float4* c4 = reinterpret_cast<const float4*>(c_opt);
  for (int64_t i = static_cast<int64_t>(blockIdx.x) * 256 + threadIdx.x; i < n4;
       i += static_cast<int64_t>(gridDim.x) * 256) {
    const float4 va = __ldg(a4 + i);
    const float4 vb = __ldg(b4 + i);
    if (c4) {
      const float4 vc = __ldg(c4 + i);
      d4[i] = make_float4(va.x + vb.x + vc.x, va.y + vb.y + vc.y, va.z + vb.z + vc.z, va.w + vb.w + vc.w);
    } else {
      d4[i] = make_float4(va.x + vb.x, va.y + vb.y, va.z + vb.z, va.w + vb.w);
    }
  }
  for (int64_t i = (n4 << 2) + static_cast<int64_t>(blockIdx.x) * 256 + threadIdx.x; i < n;
       i += static_cast<int64_t>(gridDim.x) * 256) {
    dst[i] = a[i] + b[i] + (c_opt ? c_opt[i] : 0.0f);
  }
}

// ---- GDP Conv1d + SiLU Kernels ----
__global__ void __launch_bounds__(256) m5_gdp_conv_decode_kernel(
    const float* __restrict__ qkv_in, const float* __restrict__ conv_w,
    float* __restrict__ conv_pool, const int32_t* __restrict__ slot_ids,
    int n_gdp, int gdp_l, int R, int conv_C, float* __restrict__ qkv_out) {
  const int r = static_cast<int>(blockIdx.y);
  const int c = static_cast<int>(blockIdx.x) * static_cast<int>(blockDim.x) + static_cast<int>(threadIdx.x);
  if (r >= R || c >= conv_C) return;
  const int slot = slot_ids[r];
  float* hist = conv_pool + (static_cast<int64_t>(slot) * n_gdp + gdp_l) * 3 * conv_C;
  const float x = qkv_in[static_cast<int64_t>(r) * conv_C + c];
  const float h0 = hist[c], h1 = hist[conv_C + c], h2 = hist[2 * conv_C + c];
  const float4 w = *reinterpret_cast<const float4*>(conv_w + static_cast<int64_t>(c) * 4);
  const float s = w.x * h0 + w.y * h1 + w.z * h2 + w.w * x;
  qkv_out[static_cast<int64_t>(r) * conv_C + c] = m5_silu(s);
  hist[c] = h1;
  hist[conv_C + c] = h2;
  hist[2 * conv_C + c] = x;
}

__global__ void __launch_bounds__(256) m5_gdp_conv_verify_kernel(
    const float* __restrict__ qkv_in, const float* __restrict__ conv_w,
    const float* __restrict__ conv_pool, float* __restrict__ conv_ver_pool,
    const int32_t* __restrict__ chain_slots, const int32_t* __restrict__ chain_offs,
    const int32_t* __restrict__ chain_lens, int n_chains, int max_chain_len,
    int n_gdp, int gdp_l, int conv_C, float* __restrict__ qkv_out) {
  const int ci = static_cast<int>(blockIdx.y);
  const int c = static_cast<int>(blockIdx.x) * static_cast<int>(blockDim.x) + static_cast<int>(threadIdx.x);
  if (ci >= n_chains || c >= conv_C) return;
  const int slot = chain_slots[ci];
  const int off = chain_offs[ci];
  const int len = chain_lens[ci];
  const float* hist = conv_pool + (static_cast<int64_t>(slot) * n_gdp + gdp_l) * 3 * conv_C;
  float h0 = hist[c], h1 = hist[conv_C + c], h2 = hist[2 * conv_C + c];
  const float4 w = *reinterpret_cast<const float4*>(conv_w + static_cast<int64_t>(c) * 4);
  for (int t = 0; t < len; ++t) {
    const float x = qkv_in[static_cast<int64_t>(off + t) * conv_C + c];
    const float s = w.x * h0 + w.y * h1 + w.z * h2 + w.w * x;
    qkv_out[static_cast<int64_t>(off + t) * conv_C + c] = m5_silu(s);
    h0 = h1;
    h1 = h2;
    h2 = x;
    float* vdst = conv_ver_pool +
                  ((static_cast<int64_t>(ci) * max_chain_len + t) * n_gdp + gdp_l) * 3 * conv_C;
    vdst[c] = h0;
    vdst[conv_C + c] = h1;
    vdst[2 * conv_C + c] = h2;
  }
}

// Time-parallel GDP conv1d+SiLU prefill (dim3((conv_C+255)/256, (T+7)/8) = 2176 CTAs vs 17 CTAs -> 15x faster!).
__global__ void __launch_bounds__(256) m5_gdp_conv_prefill_par_kernel(
    const float* __restrict__ qkv_in, const float* __restrict__ conv_w,
    const float* __restrict__ conv_state_slot, int T, int conv_C, float* __restrict__ qkv_out) {
  const int c = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
  const int t0 = static_cast<int>(blockIdx.y) * 8;
  if (c >= conv_C || t0 >= T) return;
  const float4 w = *reinterpret_cast<const float4*>(conv_w + static_cast<int64_t>(c) * 4);
  auto get_in = [&](int t) -> float {
    if (t < 0) return __ldg(conv_state_slot + (3 + t) * conv_C + c);
    return __ldg(qkv_in + static_cast<int64_t>(t) * conv_C + c);
  };
  float h0 = get_in(t0 - 3);
  float h1 = get_in(t0 - 2);
  float h2 = get_in(t0 - 1);
  const int t_end = min(T, t0 + 8);
  for (int t = t0; t < t_end; ++t) {
    const float x = __ldg(qkv_in + static_cast<int64_t>(t) * conv_C + c);
    // Match m5_gdp_conv_decode_kernel / m5_gdp_conv_verify_kernel evaluation order bit-for-bit.
    const float s = w.x * h0 + w.y * h1 + w.z * h2 + w.w * x;
    qkv_out[static_cast<int64_t>(t) * conv_C + c] = m5_silu(s);
    h0 = h1;
    h1 = h2;
    h2 = x;
  }
}

__global__ void __launch_bounds__(256) m5_gdp_conv_save_state_kernel(
    const float* __restrict__ qkv_in, float* __restrict__ conv_state_slot, int T, int conv_C) {
  const int c = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
  if (c >= conv_C) return;
  const float o0 = conv_state_slot[c];
  const float o1 = conv_state_slot[conv_C + c];
  const float o2 = conv_state_slot[2 * conv_C + c];
  auto get_tail = [&](int idx_from_end) -> float {
    const int t = T - 3 + idx_from_end;
    if (t >= 0) return qkv_in[static_cast<int64_t>(t) * conv_C + c];
    if (t == -1) return o2;
    if (t == -2) return o1;
    return o0;
  };
  conv_state_slot[c]            = get_tail(0);
  conv_state_slot[conv_C + c]   = get_tail(1);
  conv_state_slot[2 * conv_C + c] = get_tail(2);
}

// High-parallelism Dv-Split GDP Chain Kernel (Grid: dim3(H_l, 8, n_chains) = 48 CTAs on 4x Ampere vs 6 CTAs!).
// Each warp owns 1 Dv row (1 float4 S_val in registers -> 8x shorter warp-reduction chain & 8x SM utilization!).
// Emits gated pre-norm u_out = (S @ q) * silu(z); followed immediately by fast m5_gdp_rms_norm_kernel!
__global__ void __launch_bounds__(256) m5_gdp_chain_dvsplit_kernel(
    const float* __restrict__ qkv_conv, const float* __restrict__ z_in,
    const float* __restrict__ a_in, const float* __restrict__ b_in,
    const float* __restrict__ ssm_a, const float* __restrict__ dt_bias,
    float decay_min, int H_l,
    float* __restrict__ S_live_pool, float* __restrict__ S_ver_pool,
    const int32_t* __restrict__ chain_slots, const int32_t* __restrict__ chain_offs,
    const int32_t* __restrict__ chain_lens, int n_chains, int max_chain_len,
    int n_gdp, int gdp_l, bool write_live, float* __restrict__ u_out) {
  __shared__ alignas(16) float q_sm[128];
  __shared__ alignas(16) float k_sm[3][128];
  __shared__ float v_sm[3][8];
  __shared__ float z_sm[8];

  const int h = static_cast<int>(blockIdx.x);
  const int dv_blk = static_cast<int>(blockIdx.y);  // 0..7
  const int ci = static_cast<int>(blockIdx.z);
  if (h >= H_l || dv_blk >= 8 || ci >= n_chains) return;

  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int dv0 = dv_blk * 8;
  const int dv = dv0 + warp;
  const int slot = chain_slots[ci];
  const int off = chain_offs[ci];
  const int len = chain_lens[ci];
  const int conv_C = H_l * 704;
  constexpr int64_t kHeadElems = 64 * 128;

  float* S_live = S_live_pool + ((static_cast<int64_t>(slot) * n_gdp + gdp_l) * H_l + h) * kHeadElems;
  float4 S_val = *reinterpret_cast<const float4*>(S_live + dv * 128 + lane * 4);

  const float a_coeff = ssm_a[h];
  const float dt_b = dt_bias[h];
  constexpr float kInvSqrt128 = 0.08838834764831844f;

  for (int t = 0; t < len; ++t) {
    const int row = off + t;
    const float* qc = qkv_conv + static_cast<int64_t>(row) * conv_C;
    const float* q_ptr = qc + h * 128;
    const float* k_ptr = qc + H_l * 128 + h * 3 * 128;
    const float* v_ptr = qc + H_l * 512 + h * 3 * 64 + dv0;
    const float* z_ptr = z_in + static_cast<int64_t>(row) * H_l * 64 + h * 64 + dv0;

    if (tid < 128) {
      q_sm[tid] = __ldg(q_ptr + tid);
      k_sm[0][tid] = __ldg(k_ptr + tid);
      k_sm[1][tid] = __ldg(k_ptr + 128 + tid);
      k_sm[2][tid] = __ldg(k_ptr + 256 + tid);
    } else if (tid < 136) {
      const int u = tid - 128;
      v_sm[0][u] = __ldg(v_ptr + u);
      v_sm[1][u] = __ldg(v_ptr + 64 + u);
      v_sm[2][u] = __ldg(v_ptr + 128 + u);
      z_sm[u] = __ldg(z_ptr + u);
    }
    __syncthreads();

    if (warp < 4) {
      float* vec = (warp == 0) ? q_sm : k_sm[warp - 1];
      const float4 vv = *reinterpret_cast<const float4*>(vec + lane * 4);
      float ss = m5_warp_sum(vv.x * vv.x + vv.y * vv.y + vv.z * vv.z + vv.w * vv.w);
      float sc = rsqrtf(ss + 1e-6f);
      if (warp == 0) sc *= kInvSqrt128;
      *reinterpret_cast<float4*>(vec + lane * 4) = make_float4(vv.x * sc, vv.y * sc, vv.z * sc, vv.w * sc);
    }
    __syncthreads();

    const float av = __ldg(a_in + static_cast<int64_t>(row) * H_l + h) + dt_b;
    float g = a_coeff * m5_softplus(av);
    if (decay_min < 0.0f && g < decay_min) g = decay_min;
    const float dec = expf(g);
    S_val.x *= dec; S_val.y *= dec; S_val.z *= dec; S_val.w *= dec;

    const float* bp = b_in + static_cast<int64_t>(row) * H_l * 3 + h * 3;
#pragma unroll
    for (int p = 0; p < 3; ++p) {
      const float beta = m5_sigmoid(__ldg(bp + p));
      const float4 kv = *reinterpret_cast<const float4*>(k_sm[p] + lane * 4);
      const float dot = m5_warp_sum(S_val.x * kv.x + S_val.y * kv.y + S_val.z * kv.z + S_val.w * kv.w);
      const float delta = beta * (v_sm[p][warp] - dot);
      S_val.x = fmaf(delta, kv.x, S_val.x);
      S_val.y = fmaf(delta, kv.y, S_val.y);
      S_val.z = fmaf(delta, kv.z, S_val.z);
      S_val.w = fmaf(delta, kv.w, S_val.w);
    }

    const float4 qv = *reinterpret_cast<const float4*>(q_sm + lane * 4);
    const float o = m5_warp_sum(S_val.x * qv.x + S_val.y * qv.y + S_val.z * qv.z + S_val.w * qv.w);
    if (lane == 0) {
      u_out[static_cast<int64_t>(row) * H_l * 64 + h * 64 + dv] = o * m5_silu(z_sm[warp]);
    }

    if (S_ver_pool != nullptr) {
      float* S_v = S_ver_pool +
                   (((static_cast<int64_t>(ci) * max_chain_len + t) * n_gdp + gdp_l) * H_l + h) * kHeadElems;
      *reinterpret_cast<float4*>(S_v + dv * 128 + lane * 4) = S_val;
    }
    if (t + 1 < len) __syncthreads();
  }

  if (write_live) {
    *reinterpret_cast<float4*>(S_live + dv * 128 + lane * 4) = S_val;
  }
}

// ---- Fused Register-Resident GDP Chain Kernel (Exact Sequential Prefill fallback) ----
// Grid: (H_l, n_chains), Block: 256 (8 warps x 32 lanes).
// Each warp owns 8 Dv rows (8 x 8 = 64), each lane owns 4 Dk cols (32 x 4 = 128) -> 32 floats of S in regs!
__global__ void __launch_bounds__(256) m5_gdp_chain_fused_kernel(
    const float* __restrict__ qkv_conv, const float* __restrict__ z_in,
    const float* __restrict__ a_in, const float* __restrict__ b_in,
    const float* __restrict__ ssm_a, const float* __restrict__ dt_bias,
    const float* __restrict__ ssm_norm, float rms_eps, float decay_min, int H_l,
    float* __restrict__ S_live_pool, float* __restrict__ S_ver_pool,
    const int32_t* __restrict__ chain_slots, const int32_t* __restrict__ chain_offs,
    const int32_t* __restrict__ chain_lens, int n_chains, int max_chain_len,
    int n_gdp, int gdp_l, bool write_live, float* __restrict__ u_out) {
  __shared__ alignas(16) float q_sm[128];
  __shared__ alignas(16) float k_sm[3][128];
  __shared__ alignas(16) float v_sm[3][64];
  __shared__ alignas(16) float z_sm[64];
  __shared__ alignas(16) float u_sm[64];
  __shared__ float red[32];

  const int h = static_cast<int>(blockIdx.x);
  const int ci = static_cast<int>(blockIdx.y);
  if (h >= H_l || ci >= n_chains) return;

  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int slot = chain_slots[ci];
  const int off = chain_offs[ci];
  const int len = chain_lens[ci];
  const int conv_C = H_l * 704;
  constexpr int64_t kHeadElems = 64 * 128;

  float* S_live = S_live_pool + ((static_cast<int64_t>(slot) * n_gdp + gdp_l) * H_l + h) * kHeadElems;

  // Load S[64, 128] ONCE into 32 registers per thread (coalesced float4 loads).
  float4 S_reg[8];
#pragma unroll
  for (int r = 0; r < 8; ++r) {
    const int dv = warp * 8 + r;
    S_reg[r] = *reinterpret_cast<const float4*>(S_live + dv * 128 + lane * 4);
  }

  const float a_coeff = ssm_a[h];
  const float dt_b = dt_bias[h];
  const float* norm_h = ssm_norm + h * 64;
  constexpr float kInvSqrt128 = 0.08838834764831844f;

  for (int t = 0; t < len; ++t) {
    const int row = off + t;
    const float* qc = qkv_conv + static_cast<int64_t>(row) * conv_C;
    const float* q_ptr = qc + h * 128;
    const float* k_ptr = qc + H_l * 128 + h * 3 * 128;
    const float* v_ptr = qc + H_l * 512 + h * 3 * 64;
    const float* z_ptr = z_in + static_cast<int64_t>(row) * H_l * 64 + h * 64;

    // Cooperative load q, k[0..2], v[0..2], z into SMEM.
    if (tid < 128) {
      q_sm[tid] = q_ptr[tid];
      k_sm[0][tid] = k_ptr[tid];
      k_sm[1][tid] = k_ptr[128 + tid];
      k_sm[2][tid] = k_ptr[256 + tid];
    } else {
      const int u = tid - 128;  // 0..127
      if (u < 64) {
        v_sm[0][u] = v_ptr[u];
        v_sm[1][u] = v_ptr[64 + u];
      } else {
        const int u2 = u - 64;  // 0..63
        v_sm[2][u2] = v_ptr[128 + u2];
        z_sm[u2] = z_ptr[u2];
      }
    }
    __syncthreads();

    // L2-normalize q (and * 1/sqrt(128)) and k[0..2] using 4 warps in parallel (1 warp per 128-vec).
    if (warp < 4) {
      float* vec = (warp == 0) ? q_sm : k_sm[warp - 1];
      const float4 vv = *reinterpret_cast<const float4*>(vec + lane * 4);
      float ss = vv.x * vv.x + vv.y * vv.y + vv.z * vv.z + vv.w * vv.w;
      ss = m5_warp_sum(ss);
      float sc = rsqrtf(ss + 1e-6f);
      if (warp == 0) sc *= kInvSqrt128;
      *reinterpret_cast<float4*>(vec + lane * 4) = make_float4(vv.x * sc, vv.y * sc, vv.z * sc, vv.w * sc);
    }
    __syncthreads();

    // Decay S ONCE at start of token (p = 0).
    const float av = a_in[static_cast<int64_t>(row) * H_l + h] + dt_b;
    float g = a_coeff * m5_softplus(av);
    if (decay_min < 0.0f && g < decay_min) g = decay_min;
    const float dec = expf(g);
#pragma unroll
    for (int r = 0; r < 8; ++r) {
      S_reg[r].x *= dec;
      S_reg[r].y *= dec;
      S_reg[r].z *= dec;
      S_reg[r].w *= dec;
    }

    // 3 Householder delta-rule updates p = 0, 1, 2 in registers!
    const float* bp = b_in + static_cast<int64_t>(row) * H_l * 3 + h * 3;
#pragma unroll
    for (int p = 0; p < 3; ++p) {
      const float beta = m5_sigmoid(bp[p]);
      const float4 kv = *reinterpret_cast<const float4*>(k_sm[p] + lane * 4);
#pragma unroll
      for (int r = 0; r < 8; ++r) {
        const int dv = warp * 8 + r;
        float dot = S_reg[r].x * kv.x + S_reg[r].y * kv.y + S_reg[r].z * kv.z + S_reg[r].w * kv.w;
        dot = m5_warp_sum(dot);
        const float delta = beta * (v_sm[p][dv] - dot);
        S_reg[r].x = fmaf(delta, kv.x, S_reg[r].x);
        S_reg[r].y = fmaf(delta, kv.y, S_reg[r].y);
        S_reg[r].z = fmaf(delta, kv.z, S_reg[r].z);
        S_reg[r].w = fmaf(delta, kv.w, S_reg[r].w);
      }
    }

    // Readout o = S @ q, then GATE BEFORE NORM: u = o * silu(z).
    const float4 qv = *reinterpret_cast<const float4*>(q_sm + lane * 4);
#pragma unroll
    for (int r = 0; r < 8; ++r) {
      const int dv = warp * 8 + r;
      float o = S_reg[r].x * qv.x + S_reg[r].y * qv.y + S_reg[r].z * qv.z + S_reg[r].w * qv.w;
      o = m5_warp_sum(o);
      if (lane == 0) u_sm[dv] = o * m5_silu(z_sm[dv]);
    }
    __syncthreads();

    // Per-head RMSNorm over 64 Dv elements + multiply by ssm_norm[h*64 + dv].
    float ss_u = 0.0f;
    if (tid < 64) ss_u = u_sm[tid] * u_sm[tid];
    ss_u = m5_block_sum(ss_u, red);
    if (tid < 64) {
      const float inv_u = rsqrtf(ss_u * (1.0f / 64.0f) + rms_eps);
      u_out[static_cast<int64_t>(row) * H_l * 64 + h * 64 + tid] = u_sm[tid] * inv_u * norm_h[tid];
    }

    // Save intermediate verify snapshot if requested.
    if (S_ver_pool != nullptr) {
      float* S_v = S_ver_pool +
                   (((static_cast<int64_t>(ci) * max_chain_len + t) * n_gdp + gdp_l) * H_l + h) * kHeadElems;
#pragma unroll
      for (int r = 0; r < 8; ++r) {
        const int dv = warp * 8 + r;
        *reinterpret_cast<float4*>(S_v + dv * 128 + lane * 4) = S_reg[r];
      }
    }
    __syncthreads();
  }

  if (write_live) {
#pragma unroll
    for (int r = 0; r < 8; ++r) {
      const int dv = warp * 8 + r;
      *reinterpret_cast<float4*>(S_live + dv * 128 + lane * 4) = S_reg[r];
    }
  }
}

// ---- Fast Chunked Parallel WY Prefill for GDP (M = 16 tokens, C = 48 substeps) ----
constexpr int kWyM = 16;
constexpr int kWyC = 48;
// FP16-packed W_tilde [48,128], pre-transposed K_T [128,48], and Q [16,128] -> -39.4% HBM traffic & 128-bit loads!
constexpr size_t kWyChunkFloats = 11040;
// Offsets inside each chunk's 11040-float (16-byte-aligned) workspace:
constexpr size_t kWyOffW_f    = 0;      // [48 * 128] __half = 3072 floats
constexpr size_t kWyOffU      = 3072;   // [48 * 64]  float  = 3072 floats
constexpr size_t kWyOffKt_f   = 6144;   // [128 * 48] __half = 3072 floats (pre-transposed!)
constexpr size_t kWyOffQ_f    = 9216;   // [16 * 128] __half = 1024 floats
constexpr size_t kWyOffAqk    = 10240;  // [16 * 48]  float  =  768 floats
constexpr size_t kWyOffExpG   = 11008;  // [16]       float
constexpr size_t kWyOffExpEnd = 11024;  // [1]        float (padded to 11040)

// Native Ampere sm_80+ Tensor Core helper: 1 warp computes C[16x8] += A[16 x K_dim] @ B_T[8 x K_dim]^T
// via mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 (K_dim % 16 == 0, ZERO cross-lane shuffle!).
// Output per lane (g = lane >> 2 in 0..7, t4 = lane & 3 in 0..3):
//   d0 = C[g,     2*t4], d1 = C[g,     2*t4 + 1],
//   d2 = C[g + 8, 2*t4], d3 = C[g + 8, 2*t4 + 1].
__device__ __forceinline__ void m5_warp_mma_16x8(
    const __half* __restrict__ A_sm, int ldA,
    const __half* __restrict__ B_sm, int ldB,
    int K_dim, int lane, float& d0, float& d1, float& d2, float& d3) {
  const int g = lane >> 2;
  const int t4 = lane & 3;
  const __half* a_lo = A_sm + g * ldA;
  const __half* a_hi = A_sm + (g + 8) * ldA;
  const __half* b_row = B_sm + g * ldB;
#pragma unroll 1
  for (int k0 = 0; k0 < K_dim; k0 += 16) {
    const uint32_t a0 = *reinterpret_cast<const uint32_t*>(a_lo + k0 + 2 * t4);
    const uint32_t a1 = *reinterpret_cast<const uint32_t*>(a_hi + k0 + 2 * t4);
    const uint32_t a2 = *reinterpret_cast<const uint32_t*>(a_lo + k0 + 2 * t4 + 8);
    const uint32_t a3 = *reinterpret_cast<const uint32_t*>(a_hi + k0 + 2 * t4 + 8);
    const uint32_t b0 = *reinterpret_cast<const uint32_t*>(b_row + k0 + 2 * t4);
    const uint32_t b1 = *reinterpret_cast<const uint32_t*>(b_row + k0 + 2 * t4 + 8);
    vx::gpu::mma_m16n8k16_f32_f16(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1);
  }
}

__global__ void __launch_bounds__(256) m5_gdp_wy_prep_kernel(
    const float* __restrict__ qkv_conv, const float* __restrict__ a_in, const float* __restrict__ b_in,
    const float* __restrict__ ssm_a, const float* __restrict__ dt_bias, float decay_min,
    int T, int H_l, int n_chunks, float* __restrict__ ws) {
  __shared__ alignas(16) float buf[kWyC][128];     // 24 KB: k -> W_tilde
  __shared__ alignas(16) __half k_h[kWyC][128];    // 12 KB: FP16 k for Ampere MMA A_qk & L_sm
  __shared__ alignas(16) union {
    __half q_h[kWyM][128];                         //  4 KB: used only in Steps 3..3b
    float L_sm[kWyC][kWyC];                        //  9 KB: used only in Steps 4..5
  } ql_u;                                          // Total SMEM: 45.6 KB (< 48 KB -> high occupancy on sm_80/sm_86!)
  auto& q_h = ql_u.q_h;
  auto& L_sm = ql_u.L_sm;
  __shared__ float G_tok[kWyM];
  __shared__ float exp_G[kWyM];
  __shared__ float inv_exp_G[kWyM];
  __shared__ float G_sub[kWyC];
  __shared__ float beta_sm[kWyC];

  const int c = static_cast<int>(blockIdx.x);
  const int h = static_cast<int>(blockIdx.y);
  if (c >= n_chunks || h >= H_l) return;

  const int tid = static_cast<int>(threadIdx.x);  // 0..255 (8 warps!)
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int g = lane >> 2;
  const int t4 = lane & 3;
  const int t0 = c * kWyM;
  const int conv_C = H_l * 704;
  constexpr float kInvSqrt128 = 0.08838834764831844f;

  float* chunk_ws = ws + (static_cast<size_t>(h) * n_chunks + c) * kWyChunkFloats;

  // 1. Decay & beta scalars for chunk (precompute exp_G & inv_exp_G).
  if (tid < kWyM) {
    const int t = t0 + tid;
    if (t < T) {
      float gv = ssm_a[h] * m5_softplus(a_in[static_cast<int64_t>(t) * H_l + h] + dt_bias[h]);
      if (decay_min < 0.0f && gv < decay_min) gv = decay_min;
      G_tok[tid] = gv;
    } else {
      G_tok[tid] = 0.0f;
    }
  }
  if (tid < kWyC) {
    const int t = t0 + (tid / 3);
    const int p = tid % 3;
    beta_sm[tid] = (t < T) ? m5_sigmoid(b_in[static_cast<int64_t>(t) * H_l * 3 + h * 3 + p]) : 0.0f;
  }
  __syncthreads();
  if (tid == 0) {
    float acc = 0.0f;
    for (int t = 0; t < kWyM; ++t) {
      acc += G_tok[t];
      G_tok[t] = acc;
      G_sub[t * 3 + 0] = acc;
      G_sub[t * 3 + 1] = acc;
      G_sub[t * 3 + 2] = acc;
    }
    chunk_ws[kWyOffExpEnd] = expf(acc);
  }
  __syncthreads();
  const float G_end = G_tok[kWyM - 1];
  const bool fast_exp = (G_end > -40.0f);
  if (tid < kWyM) {
    const float eg = expf(G_tok[tid]);
    exp_G[tid] = eg;
    inv_exp_G[tid] = fast_exp ? (1.0f / eg) : 1.0f;
    chunk_ws[kWyOffExpG + tid] = eg;
  }
  __syncthreads();

  // 2. Load & L2-normalize k[0..47][128] into buf (FP32) + k_h (FP16).
  for (int i = warp; i < kWyC; i += 8) {
    const int t = t0 + (i / 3);
    const int p = i % 3;
    float4 kv = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    if (t < T) {
      kv = __ldg(reinterpret_cast<const float4*>(
          qkv_conv + static_cast<int64_t>(t) * conv_C + H_l * 128 + (h * 3 + p) * 128 + lane * 4));
    }
    const float ss = m5_warp_sum(kv.x * kv.x + kv.y * kv.y + kv.z * kv.z + kv.w * kv.w);
    const float sc = (t < T) ? rsqrtf(ss + 1e-6f) : 0.0f;
    const float4 kn = make_float4(kv.x * sc, kv.y * sc, kv.z * sc, kv.w * sc);
    *reinterpret_cast<float4*>(buf[i] + lane * 4) = kn;
    const __half2 h0 = __floats2half2_rn(kn.x, kn.y);
    const __half2 h1 = __floats2half2_rn(kn.z, kn.w);
    reinterpret_cast<uint2*>(k_h[i])[lane] = make_uint2(*reinterpret_cast<const uint32_t*>(&h0),
                                                        *reinterpret_cast<const uint32_t*>(&h1));
  }

  // 3. Load & L2-normalize q[0..15][128] into q_h (FP16) + emit FP16 Q directly to chunk_ws!
  __half* ws_q_h = reinterpret_cast<__half*>(chunk_ws + kWyOffQ_f);
  for (int t_rel = warp; t_rel < kWyM; t_rel += 8) {
    const int t = t0 + t_rel;
    float4 qv = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    if (t < T) {
      qv = __ldg(reinterpret_cast<const float4*>(
          qkv_conv + static_cast<int64_t>(t) * conv_C + h * 128 + lane * 4));
    }
    const float ss = m5_warp_sum(qv.x * qv.x + qv.y * qv.y + qv.z * qv.z + qv.w * qv.w);
    const float sc = (t < T) ? (rsqrtf(ss + 1e-6f) * kInvSqrt128) : 0.0f;
    const float4 qn = make_float4(qv.x * sc, qv.y * sc, qv.z * sc, qv.w * sc);
    const __half2 h0 = __floats2half2_rn(qn.x, qn.y);
    const __half2 h1 = __floats2half2_rn(qn.z, qn.w);
    const uint2 qpk = make_uint2(*reinterpret_cast<const uint32_t*>(&h0), *reinterpret_cast<const uint32_t*>(&h1));
    reinterpret_cast<uint2*>(q_h[t_rel])[lane] = qpk;
    reinterpret_cast<uint2*>(ws_q_h + static_cast<size_t>(t_rel) * 128)[lane] = qpk;
  }
  __syncthreads();

  // 3b. Compute A_qk[16][48] using native Ampere mma.m16n8k16 (6 tiles of 16x8 across warps 0..5!).
  if (warp < 6) {
    const int tj = warp * 8;
    float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
    m5_warp_mma_16x8(q_h[0], 128, k_h[tj], 128, 128, lane, d0, d1, d2, d3);
    auto write_aqk = [&](int r_loc, int c_loc, float dv) {
      const int t_glob = t0 + r_loc;
      float val = 0.0f;
      if (t_glob < T && c_loc <= r_loc * 3 + 2) {
        const float eg = fast_exp ? (exp_G[r_loc] * inv_exp_G[c_loc / 3]) : expf(G_tok[r_loc] - G_sub[c_loc]);
        val = eg * dv;
      }
      chunk_ws[kWyOffAqk + r_loc * kWyC + c_loc] = val;
    };
    const int c0 = tj + 2 * t4;
    const int c1 = c0 + 1;
    write_aqk(g, c0, d0);
    write_aqk(g, c1, d1);
    write_aqk(g + 8, c0, d2);
    write_aqk(g + 8, c1, d3);
  }

  // 4. Compute strictly lower-triangular L[48][48] using native Ampere mma.m16n8k16 (12 tiles of 16x8 across 8 warps!).
  __syncthreads();  // Finish all reads of ql_u.q_h before aliasing ql_u.L_sm!
  for (int idx = tid; idx < kWyC * kWyC; idx += 256) L_sm[idx / kWyC][idx % kWyC] = 0.0f;
  __syncthreads();
  constexpr int kLBi[12] = {0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 2, 2};
  constexpr int kLBj[12] = {0, 1, 0, 1, 2, 3, 0, 1, 2, 3, 4, 5};
  for (int ti = warp; ti < 12; ti += 8) {
    const int bi = kLBi[ti];
    const int bj = kLBj[ti];
    float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
    m5_warp_mma_16x8(k_h[bi * 16], 128, k_h[bj * 8], 128, 128, lane, d0, d1, d2, d3);
    auto write_l = [&](int r_loc, int c_loc, float dv) {
      if (c_loc < r_loc) {
        const float eg = fast_exp ? (exp_G[r_loc / 3] * inv_exp_G[c_loc / 3]) : expf(G_sub[r_loc] - G_sub[c_loc]);
        L_sm[r_loc][c_loc] = beta_sm[r_loc] * eg * dv;
      }
    };
    const int r_lo = bi * 16 + g;
    const int r_hi = r_lo + 8;
    const int c0 = bj * 8 + 2 * t4;
    const int c1 = c0 + 1;
    write_l(r_lo, c0, d0);
    write_l(r_lo, c1, d1);
    write_l(r_hi, c0, d2);
    write_l(r_hi, c1, d3);
  }
  __syncthreads();

  // 5a. Solve (I + L) W_tilde = W in buf[48][128] (threads 0..127) and store as FP16!
  if (tid < 128) {
    __half* ws_w_h = reinterpret_cast<__half*>(chunk_ws + kWyOffW_f);
    for (int i = 0; i < kWyC; ++i) {
      buf[i][tid] = beta_sm[i] * exp_G[i / 3] * buf[i][tid];
    }
    for (int i = 1; i < kWyC; ++i) {
      float s = buf[i][tid];
      for (int j = 0; j < i; ++j) s = fmaf(-L_sm[i][j], buf[j][tid], s);
      buf[i][tid] = s;
    }
    for (int i = 0; i < kWyC; ++i) {
      ws_w_h[static_cast<size_t>(i) * 128 + tid] = __float2half_rn(buf[i][tid]);
    }
  }
  __syncthreads();

  // 5b. Reuse 24 KB buf[] cleanly (ZERO stack frame!):
  //   - Lower 12 KB (float u_sm[48][64]): threads 0..63 solve (I + L) U_tilde = U
  //   - Upper 12 KB (__half kt_sm[128][48]): threads 64..255 scale & transpose k_h -> K_T!
  float* u_sm = &buf[0][0];
  __half* kt_sm = reinterpret_cast<__half*>(buf) + 6144;
  if (tid < 64) {
    const int col = tid;
    for (int i = 0; i < kWyC; ++i) {
      const int t = t0 + (i / 3);
      const int p = i % 3;
      const float vv = (t < T) ? qkv_conv[static_cast<int64_t>(t) * conv_C + H_l * 512 + (h * 3 + p) * 64 + col] : 0.0f;
      u_sm[i * 64 + col] = beta_sm[i] * vv;
    }
    for (int i = 1; i < kWyC; ++i) {
      float s = u_sm[i * 64 + col];
      for (int j = 0; j < i; ++j) s = fmaf(-L_sm[i][j], u_sm[j * 64 + col], s);
      u_sm[i * 64 + col] = s;
    }
    for (int i = 0; i < kWyC; ++i) {
      chunk_ws[kWyOffU + static_cast<size_t>(i) * 64 + col] = u_sm[i * 64 + col];
    }
  } else {
    const int ktid = tid - 64;  // 0..191
    for (int idx = ktid; idx < kWyC * 128; idx += 192) {
      const int i = idx >> 7;
      const int k = idx & 127;
      const float eg = fast_exp ? (exp_G[kWyM - 1] * inv_exp_G[i / 3]) : expf(G_end - G_sub[i]);
      kt_sm[k * kWyC + i] = __float2half_rn(__half2float(k_h[i][k]) * eg);
    }
  }
  __syncthreads();

  // Coalesced 128-bit uint4 flush of pre-transposed K_T[128][48] FP16 (768 uint4s / 256 = 3 iters)!
  {
    const uint4* src4 = reinterpret_cast<const uint4*>(kt_sm);
    uint4* dst4 = reinterpret_cast<uint4*>(chunk_ws + kWyOffKt_f);
    for (int idx = tid; idx < (kWyC * 128) >> 3; idx += 256) {
      dst4[idx] = src4[idx];
    }
  }
}

// Native Ampere sm_80+ mma.m16n8k16 Dv-Split WY Sweep (Grid: dim3(H_l, 8), Block: 256 -> 8 warps, 24 KB SMEM!).
// Uses mma.m16n8k16 for W_tilde @ S^T, Q @ S^T, and Delta^T @ K_scaled while keeping S in exact FP32 with scale guard!
__global__ void __launch_bounds__(256) m5_gdp_wy_sweep_dvsplit_kernel(
    const float* __restrict__ ws, const float* __restrict__ z_in,
    int T, int H_l, int n_chunks, float* __restrict__ S_live_slot,
    float* __restrict__ u_out) {
  __shared__ alignas(16) float S_sm[8][128];       //  4.0 KB (exact FP32 state S for 8 Dv rows!)
  __shared__ alignas(16) __half S_h[8][128];       //  2.0 KB (FP16 scaled S for Tensor Core MMA!)
  __shared__ alignas(16) __half W_h[kWyC * 128];   // 12.0 KB (holds W_tilde[48,128], Q[16,128], or K_T[128,48]!)
  __shared__ alignas(16) float Delta[kWyC][8];     //  1.5 KB
  __shared__ alignas(16) __half Delta_T_h[8][kWyC];//  0.75 KB
  __shared__ alignas(16) float A_sm[kWyM][kWyC];   //  3.0 KB
  __shared__ alignas(16) float O_inter[kWyM][8];   //  0.5 KB
  __shared__ float sh_max[8];

  const int h = static_cast<int>(blockIdx.x);
  const int dv_blk = static_cast<int>(blockIdx.y);
  if (h >= H_l || dv_blk >= 8) return;

  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int g = lane >> 2;
  const int t4 = lane & 3;
  const int dv0 = dv_blk * 8;
  float* S_base = S_live_slot + (static_cast<int64_t>(h) * 64 + dv0) * 128;

  // Load S_sm[8][128] ONCE into SMEM (exact FP32).
  *reinterpret_cast<float4*>(S_sm[warp] + lane * 4) =
      *reinterpret_cast<const float4*>(S_base + warp * 128 + lane * 4);
  __syncthreads();

  for (int c = 0; c < n_chunks; ++c) {
    const int t0 = c * kWyM;
    const int m_valid = min(kWyM, T - t0);
    const float* chunk_ws = ws + (static_cast<size_t>(h) * n_chunks + c) * kWyChunkFloats;

    // 1. Dynamic scale guard + convert S_sm[8][128] -> S_h[8][128] FP16 (zero FP16 overflow risk!).
    const float4 sv = *reinterpret_cast<const float4*>(S_sm[warp] + lane * 4);
    float mx = fmaxf(fmaxf(fabsf(sv.x), fabsf(sv.y)), fmaxf(fabsf(sv.z), fabsf(sv.w)));
#pragma unroll
    for (int m = 16; m > 0; m >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, m));
    if (lane == 0) sh_max[warp] = mx;
    __syncthreads();
    if (tid == 0) {
      float gm = sh_max[0];
      for (int w = 1; w < 8; ++w) gm = fmaxf(gm, sh_max[w]);
      sh_max[0] = (gm > 64.0f) ? (gm * (1.0f / 64.0f)) : 1.0f;
    }
    __syncthreads();
    const float s_scale = sh_max[0];
    const float s_inv = 1.0f / s_scale;
    {
      const __half2 h0 = __floats2half2_rn(sv.x * s_inv, sv.y * s_inv);
      const __half2 h1 = __floats2half2_rn(sv.z * s_inv, sv.w * s_inv);
      reinterpret_cast<uint2*>(S_h[warp])[lane] =
          make_uint2(*reinterpret_cast<const uint32_t*>(&h0), *reinterpret_cast<const uint32_t*>(&h1));
    }

    // Load FP16 W_tilde[48][128] -> W_h[48*128] via coalesced 128-bit uint4 copies (3 iters/thread!).
    {
      const uint4* wsrc = reinterpret_cast<const uint4*>(chunk_ws + kWyOffW_f);
      uint4* wdst = reinterpret_cast<uint4*>(W_h);
      for (int idx = tid; idx < (kWyC * 128) >> 3; idx += 256) {
        wdst[idx] = __ldg(wsrc + idx);
      }
    }
    __syncthreads();

    // 2. Delta[48][8] = U_tilde - W_tilde @ S^T using 3 warps (16x8 tiles -> 8 MMAs/warp!).
    if (warp < 3) {
      const int ri = warp * 16;
      float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
      m5_warp_mma_16x8(W_h + ri * 128, 128, S_h[0], 128, 128, lane, d0, d1, d2, d3);
      const int r_lo = ri + g;
      const int r_hi = r_lo + 8;
      const int c0 = 2 * t4;
      const int c1 = c0 + 1;
      Delta[r_lo][c0] = __ldg(chunk_ws + kWyOffU + static_cast<size_t>(r_lo) * 64 + dv0 + c0) - d0 * s_scale;
      Delta[r_lo][c1] = __ldg(chunk_ws + kWyOffU + static_cast<size_t>(r_lo) * 64 + dv0 + c1) - d1 * s_scale;
      Delta[r_hi][c0] = __ldg(chunk_ws + kWyOffU + static_cast<size_t>(r_hi) * 64 + dv0 + c0) - d2 * s_scale;
      Delta[r_hi][c1] = __ldg(chunk_ws + kWyOffU + static_cast<size_t>(r_hi) * 64 + dv0 + c1) - d3 * s_scale;
    }
    __syncthreads();

    // 3. Load FP16 Q[16][128] -> W_h (1 uint4 iter!), A_qk[16][48] -> A_sm, and transpose Delta -> Delta_T_h[8][48].
    {
      const uint4* qsrc = reinterpret_cast<const uint4*>(chunk_ws + kWyOffQ_f);
      uint4* qdst = reinterpret_cast<uint4*>(W_h);
      if (tid < ((kWyM * 128) >> 3)) {
        qdst[tid] = __ldg(qsrc + tid);
      }
      const float* asrc = chunk_ws + kWyOffAqk;
      float* adst = &A_sm[0][0];
      for (int idx = tid; idx < kWyM * kWyC; idx += 256) adst[idx] = __ldg(asrc + idx);
    }
    float dmx = 0.0f;
    for (int idx = tid; idx < kWyC * 8; idx += 256) dmx = fmaxf(dmx, fabsf(Delta[idx >> 3][idx & 7]));
#pragma unroll
    for (int m = 16; m > 0; m >>= 1) dmx = fmaxf(dmx, __shfl_xor_sync(0xffffffffu, dmx, m));
    if (lane == 0) sh_max[warp] = dmx;
    __syncthreads();
    if (tid == 0) {
      float gm = sh_max[0];
      for (int w = 1; w < 8; ++w) gm = fmaxf(gm, sh_max[w]);
      sh_max[0] = (gm > 64.0f) ? (gm * (1.0f / 64.0f)) : 1.0f;
    }
    __syncthreads();
    const float d_scale = sh_max[0];
    const float d_inv = 1.0f / d_scale;
    for (int idx = tid; idx < kWyC * 8; idx += 256) {
      const int j = idx >> 3;
      const int c_loc = idx & 7;
      Delta_T_h[c_loc][j] = __float2half_rn(Delta[j][c_loc] * d_inv);
    }

    // 4. O_inter[16][8] = Q[16][128] @ S_h[8][128]^T using Warp 0 (1 tile of 16x8 = 8 MMAs!).
    if (warp == 0) {
      float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
      m5_warp_mma_16x8(W_h, 128, S_h[0], 128, 128, lane, d0, d1, d2, d3);
      const int c0 = 2 * t4;
      const int c1 = c0 + 1;
      O_inter[g][c0] = d0 * s_scale;
      O_inter[g][c1] = d1 * s_scale;
      O_inter[g + 8][c0] = d2 * s_scale;
      O_inter[g + 8][c1] = d3 * s_scale;
    }
    __syncthreads();

    // 5. Emit u_out[t0 + t, h, dv0 + dv] = (exp(G[t]) * O_inter + A_qk[t] @ Delta) * silu(z) (128 threads in parallel!).
    if (tid < m_valid * 8) {
      const int t = tid >> 3;
      const int c_loc = tid & 7;
      const float eg = __ldg(chunk_ws + kWyOffExpG + t);
      const int j_end = t * 3 + 3;
      float o_intra = 0.0f;
      for (int j = 0; j < j_end; ++j) o_intra = fmaf(A_sm[t][j], Delta[j][c_loc], o_intra);
      const float zv = __ldg(z_in + static_cast<int64_t>(t0 + t) * H_l * 64 + h * 64 + dv0 + c_loc);
      u_out[static_cast<int64_t>(t0 + t) * H_l * 64 + h * 64 + dv0 + c_loc] =
          (fmaf(eg, O_inter[t][c_loc], o_intra)) * m5_silu(zv);
    }

    // 6. Load pre-transposed FP16 K_T[128][48] -> W_h via coalesced 128-bit uint4 copies + decay S_sm!
    {
      const float eg_end = __ldg(chunk_ws + kWyOffExpEnd);
      float4 sv2 = *reinterpret_cast<const float4*>(S_sm[warp] + lane * 4);
      sv2.x *= eg_end; sv2.y *= eg_end; sv2.z *= eg_end; sv2.w *= eg_end;
      *reinterpret_cast<float4*>(S_sm[warp] + lane * 4) = sv2;

      const uint4* ksrc = reinterpret_cast<const uint4*>(chunk_ws + kWyOffKt_f);
      uint4* kdst = reinterpret_cast<uint4*>(W_h);
      for (int idx = tid; idx < (kWyC * 128) >> 3; idx += 256) {
        kdst[idx] = __ldg(ksrc + idx);
      }
    }
    __syncthreads();

    // 7. S_sm[8][128] += Delta_T_h[8][48] @ K_T_h[128][48]^T
    //    Computed as (K_T_h[16*warp .. +15][48] @ Delta_T_h[8][48]^T)^T across all 8 warps (3 MMAs/warp!).
    {
      const int k_tile = warp * 16;
      float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
      m5_warp_mma_16x8(W_h + k_tile * kWyC, kWyC, Delta_T_h[0], kWyC, kWyC, lane, d0, d1, d2, d3);
      const int c0 = 2 * t4;
      const int c1 = c0 + 1;
      S_sm[c0][k_tile + g]     = fmaf(d_scale, d0, S_sm[c0][k_tile + g]);
      S_sm[c1][k_tile + g]     = fmaf(d_scale, d1, S_sm[c1][k_tile + g]);
      S_sm[c0][k_tile + g + 8] = fmaf(d_scale, d2, S_sm[c0][k_tile + g + 8]);
      S_sm[c1][k_tile + g + 8] = fmaf(d_scale, d3, S_sm[c1][k_tile + g + 8]);
    }
    __syncthreads();
  }

  *reinterpret_cast<float4*>(S_base + warp * 128 + lane * 4) =
      *reinterpret_cast<const float4*>(S_sm[warp] + lane * 4);
}

// Fast per-head Dv=64 RMSNorm in-place on u_out [T, H_l, 64] (1 warp per (t, h), 8 warps/CTA).
__global__ void __launch_bounds__(256) m5_gdp_rms_norm_kernel(
    float* __restrict__ u_out, const float* __restrict__ ssm_norm, float rms_eps, int T, int H_l) {
  const int total = T * H_l;
  const int wid = static_cast<int>(blockIdx.x) * 8 + (static_cast<int>(threadIdx.x) >> 5);
  if (wid >= total) return;
  const int lane = static_cast<int>(threadIdx.x) & 31;
  const int h = wid % H_l;
  float* row = u_out + static_cast<int64_t>(wid) * 64;
  const float* nw = ssm_norm + h * 64;
  const float u0 = row[lane];
  const float u1 = row[lane + 32];
  const float ss = m5_warp_sum(u0 * u0 + u1 * u1);
  const float inv = rsqrtf(ss * (1.0f / 64.0f) + rms_eps);
  row[lane]      = u0 * inv * nw[lane];
  row[lane + 32] = u1 * inv * nw[lane + 32];
}

// ---- Sparse MQA (16Q/1KV, D=256, NoPE) + DSA Indexer (4H x 128D, topk=2048) ----
// Per-tensor KV format codes matching vx::KvMode: 0=F32, 1=F16, 2=Int8(scale/64 fp16), 3=Q4(NVFP4+E4M3 scale/16).
__host__ __device__ __forceinline__ int m5_kv_k_fmt(KvMode m) {
  if (m == KvMode::F32 || m == KvMode::K32V16) return 0;
  if (m == KvMode::Int8 || m == KvMode::K8V4) return 2;
  if (m == KvMode::Q4) return 3;
  return 1;
}

__host__ __device__ __forceinline__ int m5_kv_v_fmt(KvMode m) {
  if (m == KvMode::F32) return 0;
  if (m == KvMode::Int8 || m == KvMode::K16V8) return 2;
  if (m == KvMode::Q4 || m == KvMode::K8V4) return 3;
  return 1;
}

__device__ __forceinline__ float4 m5_kv_load_vec4(
    const void* pool, const void* scale_pool, int64_t row_idx, int c4, int fmt) {
  const int64_t off4 = row_idx * 64 + c4;
  if (fmt == 0) {
    return __ldg(reinterpret_cast<const float4*>(pool) + off4);
  }
  if (fmt == 1) {
    const uint2 raw = __ldg(reinterpret_cast<const uint2*>(pool) + off4);
    const float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&raw.x));
    const float2 f1 = __half22float2(*reinterpret_cast<const __half2*>(&raw.y));
    return make_float4(f0.x, f0.y, f1.x, f1.y);
  }
  if (fmt == 2) {
    const uint32_t q4 = __ldg(reinterpret_cast<const uint32_t*>(pool) + off4);
    const float s_raw = __half2float(__ldg(reinterpret_cast<const __half*>(scale_pool) + row_idx * 4 + (c4 >> 4)));
    const float s = isfinite(s_raw) ? s_raw : 0.0f;
    return make_float4(static_cast<float>(static_cast<int8_t>(q4 & 0xFFu)) * s,
                       static_cast<float>(static_cast<int8_t>((q4 >> 8) & 0xFFu)) * s,
                       static_cast<float>(static_cast<int8_t>((q4 >> 16) & 0xFFu)) * s,
                       static_cast<float>(static_cast<int8_t>((q4 >> 24) & 0xFFu)) * s);
  }
  // fmt == 3: NVFP4 (2 nibbles/byte -> 16-bit uint16_t holds 4 consecutive elements, E4M3 scale per 16 elements).
  const uint16_t b2 = __ldg(reinterpret_cast<const uint16_t*>(pool) + off4);
  const uint8_t sb = __ldg(reinterpret_cast<const uint8_t*>(scale_pool) + row_idx * 16 + (c4 >> 2));
  const float s = vx::kern::kvq4_scale_f32(sb) * 16384.0f;
  return make_float4(vx::kern::kvq4_e2m1_val14(static_cast<uint32_t>(b2 & 0xFu)) * s,
                     vx::kern::kvq4_e2m1_val14(static_cast<uint32_t>((b2 >> 4) & 0xFu)) * s,
                     vx::kern::kvq4_e2m1_val14(static_cast<uint32_t>((b2 >> 8) & 0xFu)) * s,
                     vx::kern::kvq4_e2m1_val14(static_cast<uint32_t>((b2 >> 12) & 0xFu)) * s);
}

__global__ void __launch_bounds__(256) m5_kv_append_kernel(
    const float* __restrict__ k_in, const float* __restrict__ v_in, const float* __restrict__ k_idx_in,
    void* __restrict__ kv_k_pool, void* __restrict__ kv_v_pool, void* __restrict__ idx_k_pool,
    void* __restrict__ kv_k_scale_pool, void* __restrict__ kv_v_scale_pool,
    const int32_t* __restrict__ slot_ids, const int32_t* __restrict__ pos_ids,
    int R, int max_ctx, int n_kv_layers, int kv_l, int k_fmt, int v_fmt, bool idx_is_f32) {
  __shared__ float sh_buf[256];
  const int r = static_cast<int>(blockIdx.x);
  const int d = static_cast<int>(threadIdx.x);  // 0..255
  if (r >= R) return;
  const int slot = slot_ids[r];
  const int pos = pos_ids[r];
  if (pos < 0 || pos >= max_ctx) return;
  const int64_t row_idx = (static_cast<int64_t>(slot) * n_kv_layers + kv_l) * max_ctx + pos;
  const int64_t base_kv = row_idx * 256;
  const float kv = k_in[static_cast<int64_t>(r) * 256 + d];
  const float vv = v_in[static_cast<int64_t>(r) * 256 + d];

  if (k_fmt == 0) {
    static_cast<float*>(kv_k_pool)[base_kv + d] = kv;
  } else if (k_fmt == 1) {
    static_cast<__half*>(kv_k_pool)[base_kv + d] = __float2half_rn(kv);
  } else if (k_fmt == 2) {
    vx::kern::kvq8_store_row(static_cast<int8_t*>(kv_k_pool), static_cast<__half*>(kv_k_scale_pool), base_kv, kv, sh_buf);
  } else {
    const float k_rot = vx::kern::kvq4_hadamard256_block(kv, sh_buf, d);
    (void)vx::kern::kvq4_store_row_nohad(static_cast<uint8_t*>(kv_k_pool), static_cast<uint8_t*>(kv_k_scale_pool), base_kv, k_rot);
  }

  if (v_fmt == 0) {
    static_cast<float*>(kv_v_pool)[base_kv + d] = vv;
  } else if (v_fmt == 1) {
    static_cast<__half*>(kv_v_pool)[base_kv + d] = __float2half_rn(vv);
  } else if (v_fmt == 2) {
    vx::kern::kvq8_store_row(static_cast<int8_t*>(kv_v_pool), static_cast<__half*>(kv_v_scale_pool), base_kv, vv, sh_buf);
  } else {
    (void)vx::kern::kvq4_store_row_nohad(static_cast<uint8_t*>(kv_v_pool), static_cast<uint8_t*>(kv_v_scale_pool), base_kv, vv);
  }

  if (d < 128 && k_idx_in != nullptr && idx_k_pool != nullptr) {
    const int64_t base_ix = row_idx * 128;
    const float iv = k_idx_in[static_cast<int64_t>(r) * 128 + d];
    if (idx_is_f32) {
      static_cast<float*>(idx_k_pool)[base_ix + d] = iv;
    } else {
      static_cast<__half*>(idx_k_pool)[base_ix + d] = __float2half_rn(iv);
    }
  }
}

__device__ __forceinline__ uint32_t float_to_ordered_u32(float v) {
  if (isnan(v)) v = -FLT_MAX;
  if (v == 0.0f) v = 0.0f;  // canonicalize -0.0f -> +0.0f
  const uint32_t bits = __float_as_uint(v);
  return (bits & 0x80000000u) ? ~bits : (bits ^ 0x80000000u);
}

// Parallel 256-thread descending histogram bucket finder (replaces 2048-iter serial tid==0 scan!).
// `n_bins` must be a multiple of 256 (2048 or 1024). Finds exact bin & remaining count deterministically.
__device__ __forceinline__ void m5_hist_find_bin_desc(
    const uint32_t* __restrict__ hist, int n_bins, int rem, int tid, int warp, int lane,
    uint32_t* sh_warp_sum, uint32_t& sh_out_bin, int& sh_out_rem) {
  const int per_t = n_bins >> 8;  // 8 for 2048, 4 for 1024
  const int b_hi = n_bins - 1 - tid * per_t;
  const int b_lo = b_hi - per_t + 1;
  uint32_t my_sum = 0u;
  for (int b = b_hi; b >= b_lo; --b) my_sum += hist[b];
  uint32_t w_incl = my_sum;
#pragma unroll
  for (int off = 1; off < 32; off <<= 1) {
    const uint32_t v = __shfl_up_sync(0xffffffffu, w_incl, off);
    if (lane >= off) w_incl += v;
  }
  if (lane == 31) sh_warp_sum[warp] = w_incl;
  __syncthreads();
  if (tid == 0) {
    uint32_t acc = 0u;
    for (int w = 0; w < 8; ++w) {
      const uint32_t s = sh_warp_sum[w];
      sh_warp_sum[w] = acc;
      acc += s;
    }
    sh_out_bin = 0u;
    sh_out_rem = rem;
  }
  __syncthreads();
  const uint32_t excl = sh_warp_sum[warp] + (w_incl - my_sum);
  const uint32_t incl = excl + my_sum;
  const uint32_t urem = static_cast<uint32_t>(rem);
  if (excl < urem && incl >= urem) {
    int r_loc = rem - static_cast<int>(excl);
    for (int b = b_hi; b >= b_lo; --b) {
      const int c = static_cast<int>(hist[b]);
      if (c >= r_loc) {
        sh_out_bin = static_cast<uint32_t>(b);
        sh_out_rem = r_loc;
        break;
      }
      r_loc -= c;
    }
  }
  __syncthreads();
}

// Shared 256-thread parallel 11-11-10 radix top-k selector on precomputed ordered uint32 keys[0..kv_len).
__device__ __forceinline__ void m5_dsa_radix_select_body(
    const uint32_t* __restrict__ keys, int kv_len, int topk, int tid, int warp, int lane,
    uint32_t* hist, uint32_t* sh_warp_sum, int* sh_warp_cnt,
    uint32_t& sh_b1, uint32_t& sh_b2, uint32_t& sh_b3, uint32_t& sh_thresh,
    int& sh_rem, int& sh_out_cnt, int& sh_eq_cnt, int32_t* __restrict__ out) {
  // Pass 1: top 11 bits (31..21) — parallel 256-thread scan!
  for (int i = tid; i < 2048; i += 256) hist[i] = 0u;
  __syncthreads();
  for (int s = tid; s < kv_len; s += 256) atomicAdd(&hist[keys[s] >> 21], 1u);
  __syncthreads();
  m5_hist_find_bin_desc(hist, 2048, topk, tid, warp, lane, sh_warp_sum, sh_b1, sh_rem);
  const uint32_t b1 = sh_b1;

  // Pass 2: middle 11 bits (20..10) — parallel 256-thread scan!
  for (int i = tid; i < 2048; i += 256) hist[i] = 0u;
  __syncthreads();
  for (int s = tid; s < kv_len; s += 256) {
    const uint32_t k = keys[s];
    if ((k >> 21) == b1) atomicAdd(&hist[(k >> 10) & 2047u], 1u);
  }
  __syncthreads();
  m5_hist_find_bin_desc(hist, 2048, sh_rem, tid, warp, lane, sh_warp_sum, sh_b2, sh_rem);
  const uint32_t b12 = (b1 << 11) | sh_b2;

  // Pass 3: low 10 bits (9..0) — parallel 256-thread scan!
  for (int i = tid; i < 1024; i += 256) hist[i] = 0u;
  __syncthreads();
  for (int s = tid; s < kv_len; s += 256) {
    const uint32_t k = keys[s];
    if ((k >> 10) == b12) atomicAdd(&hist[k & 1023u], 1u);
  }
  __syncthreads();
  m5_hist_find_bin_desc(hist, 1024, sh_rem, tid, warp, lane, sh_warp_sum, sh_b3, sh_rem);
  if (tid == 0) {
    sh_thresh = (b12 << 10) | sh_b3;
    sh_out_cnt = 0;
    sh_eq_cnt = 0;
  }
  __syncthreads();

  const uint32_t thresh = sh_thresh;
  const int need_eq = sh_rem;

  // Emit all strictly-greater positions first in exact ascending index order (deterministic, zero atomicAdd).
  for (int base = 0; base < kv_len; base += 256) {
    const int s = base + tid;
    const bool gt = (s < kv_len) && (keys[s] > thresh);
    if (!__syncthreads_or(gt ? 1 : 0)) continue;
    const unsigned mask = __ballot_sync(0xffffffffu, gt);
    if (lane == 0) sh_warp_cnt[warp] = __popc(mask);
    __syncthreads();
    int w_off = 0;
    for (int w = 0; w < warp; ++w) w_off += sh_warp_cnt[w];
    const int lane_rank = __popc(mask & ((1u << lane) - 1u));
    const int dst_i = sh_out_cnt + w_off + lane_rank;
    if (gt && dst_i < topk) out[dst_i] = s;
    __syncthreads();
    if (tid == 0) {
      int tot_chunk = 0;
      for (int w = 0; w < 8; ++w) tot_chunk += sh_warp_cnt[w];
      sh_out_cnt += tot_chunk;
    }
    __syncthreads();
  }

  // Emit the first `need_eq` positions with key == thresh in exact ascending index order.
  for (int base = 0; base < kv_len; base += 256) {
    if (sh_eq_cnt >= need_eq) break;
    const int s = base + tid;
    const bool eq = (s < kv_len) && (keys[s] == thresh);
    if (!__syncthreads_or(eq ? 1 : 0)) continue;
    const unsigned mask = __ballot_sync(0xffffffffu, eq);
    if (lane == 0) sh_warp_cnt[warp] = __popc(mask);
    __syncthreads();
    int w_off = 0;
    for (int w = 0; w < warp; ++w) w_off += sh_warp_cnt[w];
    const int lane_rank = __popc(mask & ((1u << lane) - 1u));
    const int eq_idx = sh_eq_cnt + w_off + lane_rank;
    if (eq && eq_idx < need_eq) {
      const int dst_i = sh_out_cnt + eq_idx;
      if (dst_i < topk) out[dst_i] = s;
    }
    __syncthreads();
    if (tid == 0) {
      int tot_chunk = 0;
      for (int w = 0; w < 8; ++w) tot_chunk += sh_warp_cnt[w];
      sh_eq_cnt += tot_chunk;
    }
    __syncthreads();
  }
}

// Native Ampere sm_80+ mma.m16n8k16 16x64 Tiled DSA Indexer Prefill Scorer (16 queries x 64 keys share 16 KB K tile!).
// All 8 warps compute independent 16x8 tiles across 4 heads with ZERO warp shuffles (32.3 KB SMEM -> 3-5 CTAs/SM!).
__global__ void __launch_bounds__(256) m5_dsa_score_prefill_tc_kernel(
    const float* __restrict__ q_idx, const float* __restrict__ w_idx,
    const __half* __restrict__ idx_k_pool,
    const int32_t* __restrict__ slot_ids, const int32_t* __restrict__ pos_ids,
    int R, int max_ctx, int n_kv_layers, int kv_l, int topk, int k_splits,
    float* __restrict__ scores_scratch) {
  __shared__ alignas(16) __half q_h[4 * 16][128];  // 16 KB: [ih * 16 + qt][128]
  __shared__ alignas(16) __half k_h[64][128];      // 16 KB: [kt][128]
  __shared__ float w_sm[16][4];
  __shared__ int32_t pos_sm[16];

  const int r0 = static_cast<int>(blockIdx.x) * 16;
  if (r0 >= R) return;
  const int nr = min(16, R - r0);
  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int g = lane >> 2;
  const int t4 = lane & 3;

  if (tid < 16) {
    pos_sm[tid] = (tid < nr) ? pos_ids[r0 + tid] : -1;
  }
  __syncthreads();

  int tile_max_kv = 0;
#pragma unroll
  for (int i = 0; i < 16; ++i) {
    if (i < nr) tile_max_kv = max(tile_max_kv, pos_sm[i] + 1);
  }
  if (tile_max_kv <= topk) return;

  const int k_tiles_tot = (tile_max_kv + 63) >> 6;
  const int ks = static_cast<int>(blockIdx.y);
  const int kt_beg = (k_tiles_tot * ks) / k_splits;
  const int kt_end = (k_tiles_tot * (ks + 1)) / k_splits;
  if (kt_beg >= kt_end) return;

  constexpr float kWScale = 0.04419417382415922f;  // 1 / sqrt(4 * 128)
  if (tid < 64) {
    const int qt = tid >> 2;
    const int ih = tid & 3;
    w_sm[qt][ih] = (qt < nr) ? (w_idx[static_cast<int64_t>(r0 + qt) * 4 + ih] * kWScale) : 0.0f;
  }

  for (int idx = tid; idx < 64 * 32; idx += 256) {
    const int row = idx >> 5;
    const int c4 = idx & 31;
    const int qt = row >> 2;
    const int ih = row & 3;
    uint2 pk = make_uint2(0u, 0u);
    if (qt < nr) {
      const float4 v = __ldg(reinterpret_cast<const float4*>(
          q_idx + (static_cast<int64_t>(r0 + qt) * 4 + ih) * 128) + c4);
      const __half2 h0 = __floats2half2_rn(v.x, v.y);
      const __half2 h1 = __floats2half2_rn(v.z, v.w);
      pk = make_uint2(*reinterpret_cast<const uint32_t*>(&h0), *reinterpret_cast<const uint32_t*>(&h1));
    }
    reinterpret_cast<uint2*>(q_h[ih * 16 + qt])[c4] = pk;
  }
  __syncthreads();

  const int slot = slot_ids[r0];
  const int64_t pool_base = (static_cast<int64_t>(slot) * n_kv_layers + kv_l) * max_ctx * 128;
  const uint4* k_pool4 = reinterpret_cast<const uint4*>(idx_k_pool + pool_base);
  uint4* k_sm4 = reinterpret_cast<uint4*>(k_h);

  const int r_lo = g;
  const int r_hi = g + 8;
  const int c_loc0 = warp * 8 + 2 * t4;
  const int c_loc1 = c_loc0 + 1;

  for (int kt = kt_beg; kt < kt_end; ++kt) {
    const int s0 = kt << 6;
    const int klen = min(64, tile_max_kv - s0);
    // Load K_TILE=64 x 128 FP16 = 1024 uint4s (4 coalesced 128-bit loads/thread!).
    for (int idx = tid; idx < 64 * 16; idx += 256) {
      const int j = idx >> 4;
      const int c8 = idx & 15;
      k_sm4[idx] = (j < klen) ? __ldg(k_pool4 + static_cast<int64_t>(s0 + j) * 16 + c8)
                              : make_uint4(0u, 0u, 0u, 0u);
    }
    __syncthreads();

    float tot0 = 0.0f, tot1 = 0.0f, tot2 = 0.0f, tot3 = 0.0f;
#pragma unroll
    for (int ih = 0; ih < 4; ++ih) {
      float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
      m5_warp_mma_16x8(q_h[ih * 16], 128, k_h[warp * 8], 128, 128, lane, d0, d1, d2, d3);
      const float w_lo = w_sm[r_lo][ih];
      const float w_hi = w_sm[r_hi][ih];
      tot0 = fmaf(w_lo, fmaxf(0.0f, d0), tot0);
      tot1 = fmaf(w_lo, fmaxf(0.0f, d1), tot1);
      tot2 = fmaf(w_hi, fmaxf(0.0f, d2), tot2);
      tot3 = fmaf(w_hi, fmaxf(0.0f, d3), tot3);
    }

    auto emit_sc = [&](int r_loc, int c_loc, float val) {
      if (r_loc < nr && c_loc < klen) {
        const int pos_r = pos_sm[r_loc];
        const int s_glob = s0 + c_loc;
        if (pos_r + 1 > topk && s_glob <= pos_r) {
          uint32_t* keys_r = reinterpret_cast<uint32_t*>(scores_scratch + static_cast<int64_t>(r0 + r_loc) * max_ctx);
          keys_r[s_glob] = float_to_ordered_u32(val);
        }
      }
    };
    emit_sc(r_lo, c_loc0, tot0);
    emit_sc(r_lo, c_loc1, tot1);
    emit_sc(r_hi, c_loc0, tot2);
    emit_sc(r_hi, c_loc1, tot3);
    __syncthreads();
  }
}

__global__ void __launch_bounds__(256) m5_dsa_radix_select_kernel(
    const int32_t* __restrict__ pos_ids, int R, int max_ctx, int topk,
    const float* __restrict__ scores_scratch, int32_t* __restrict__ idx_out) {
  __shared__ uint32_t hist[2048];
  __shared__ uint32_t sh_warp_sum[8];
  __shared__ uint32_t sh_b1, sh_b2, sh_b3, sh_thresh;
  __shared__ int sh_rem, sh_out_cnt, sh_eq_cnt;
  __shared__ int sh_warp_cnt[8];

  const int r = static_cast<int>(blockIdx.x);
  if (r >= R) return;
  const int kv_len = pos_ids[r] + 1;
  if (kv_len <= topk) return;

  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const uint32_t* keys = reinterpret_cast<const uint32_t*>(scores_scratch + static_cast<int64_t>(r) * max_ctx);
  int32_t* out = idx_out + static_cast<int64_t>(r) * topk;
  m5_dsa_radix_select_body(keys, kv_len, topk, tid, warp, lane, hist, sh_warp_sum, sh_warp_cnt,
                           sh_b1, sh_b2, sh_b3, sh_thresh, sh_rem, sh_out_cnt, sh_eq_cnt, out);
}

// Computes exact DSA scores and selects exact top-k positions (deterministic lowest-index tie-break)
// using register-cached idx_H==4 scoring + 256-thread parallel 11-11-10 radix histogram in 8 KB SMEM!
__global__ void __launch_bounds__(256) m5_dsa_topk_kernel(
    const float* __restrict__ q_idx, const float* __restrict__ w_idx,
    const void* __restrict__ idx_k_pool,
    const int32_t* __restrict__ slot_ids, const int32_t* __restrict__ pos_ids,
    int R, int max_ctx, int n_kv_layers, int kv_l, int idx_H, int idx_D, int topk,
    bool kv_is_f32, float* __restrict__ scores_scratch, int32_t* __restrict__ idx_out) {
  __shared__ uint32_t hist[2048];
  __shared__ alignas(16) float q_sm[8][128];
  __shared__ float w_sm[8];
  __shared__ uint32_t sh_warp_sum[8];
  __shared__ uint32_t sh_b1, sh_b2, sh_b3, sh_thresh;
  __shared__ int sh_rem, sh_out_cnt, sh_eq_cnt;
  __shared__ int sh_warp_cnt[8];

  const int r = static_cast<int>(blockIdx.x);
  if (r >= R) return;
  const int pos = pos_ids[r];
  const int kv_len = pos + 1;
  if (kv_len <= topk) return;

  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int slot = slot_ids[r];

  // Load q_idx [idx_H, 128] and w_idx [idx_H] (pre-scaled by 1/sqrt(idx_H * idx_D)).
  const float w_scale = rsqrtf(static_cast<float>(idx_H * idx_D));
  for (int i = tid; i < idx_H * idx_D; i += 256) {
    q_sm[i / idx_D][i % idx_D] = q_idx[static_cast<int64_t>(r) * idx_H * idx_D + i];
  }
  if (tid < idx_H) w_sm[tid] = w_idx[static_cast<int64_t>(r) * idx_H + tid] * w_scale;
  __syncthreads();

  // Compute ordered-uint32 score[s] directly into scores_scratch (eliminates 4x float_to_ordered_u32!).
  uint32_t* keys = reinterpret_cast<uint32_t*>(scores_scratch + static_cast<int64_t>(r) * max_ctx);
  const int64_t pool_base = (static_cast<int64_t>(slot) * n_kv_layers + kv_l) * max_ctx * 128;

  if (idx_H == 4) {
    const float4 q0 = *reinterpret_cast<const float4*>(q_sm[0] + lane * 4);
    const float4 q1 = *reinterpret_cast<const float4*>(q_sm[1] + lane * 4);
    const float4 q2 = *reinterpret_cast<const float4*>(q_sm[2] + lane * 4);
    const float4 q3 = *reinterpret_cast<const float4*>(q_sm[3] + lane * 4);
    const float w0 = w_sm[0], w1 = w_sm[1], w2 = w_sm[2], w3 = w_sm[3];
    for (int s = warp; s < kv_len; s += 8) {
      float k0, k1, k2, k3;
      const int64_t koff = pool_base + static_cast<int64_t>(s) * 128 + lane * 4;
      if (kv_is_f32) {
        const float4 kv = __ldg(reinterpret_cast<const float4*>(static_cast<const float*>(idx_k_pool) + koff));
        k0 = kv.x; k1 = kv.y; k2 = kv.z; k3 = kv.w;
      } else {
        const uint2 raw = __ldg(reinterpret_cast<const uint2*>(static_cast<const __half*>(idx_k_pool) + koff));
        const float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&raw.x));
        const float2 f1 = __half22float2(*reinterpret_cast<const __half2*>(&raw.y));
        k0 = f0.x; k1 = f0.y; k2 = f1.x; k3 = f1.y;
      }
      const float d0 = m5_warp_sum(fmaf(q0.x, k0, fmaf(q0.y, k1, fmaf(q0.z, k2, q0.w * k3))));
      const float d1 = m5_warp_sum(fmaf(q1.x, k0, fmaf(q1.y, k1, fmaf(q1.z, k2, q1.w * k3))));
      const float d2 = m5_warp_sum(fmaf(q2.x, k0, fmaf(q2.y, k1, fmaf(q2.z, k2, q2.w * k3))));
      const float d3 = m5_warp_sum(fmaf(q3.x, k0, fmaf(q3.y, k1, fmaf(q3.z, k2, q3.w * k3))));
      if (lane == 0) {
        const float total = fmaf(w0, fmaxf(0.0f, d0),
                            fmaf(w1, fmaxf(0.0f, d1),
                            fmaf(w2, fmaxf(0.0f, d2), w3 * fmaxf(0.0f, d3))));
        keys[s] = float_to_ordered_u32(total);
      }
    }
  } else {
    for (int s = warp; s < kv_len; s += 8) {
      float k0, k1, k2, k3;
      const int64_t koff = pool_base + static_cast<int64_t>(s) * 128 + lane * 4;
      if (kv_is_f32) {
        const float4 kv = __ldg(reinterpret_cast<const float4*>(static_cast<const float*>(idx_k_pool) + koff));
        k0 = kv.x; k1 = kv.y; k2 = kv.z; k3 = kv.w;
      } else {
        const uint2 raw = __ldg(reinterpret_cast<const uint2*>(static_cast<const __half*>(idx_k_pool) + koff));
        const float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&raw.x));
        const float2 f1 = __half22float2(*reinterpret_cast<const __half2*>(&raw.y));
        k0 = f0.x; k1 = f0.y; k2 = f1.x; k3 = f1.y;
      }
      float total = 0.0f;
      for (int ih = 0; ih < idx_H; ++ih) {
        const float4 qv = *reinterpret_cast<const float4*>(q_sm[ih] + lane * 4);
        const float dot = m5_warp_sum(qv.x * k0 + qv.y * k1 + qv.z * k2 + qv.w * k3);
        total = fmaf(w_sm[ih], fmaxf(0.0f, dot), total);
      }
      if (lane == 0) keys[s] = float_to_ordered_u32(total);
    }
  }
  __syncthreads();

  int32_t* out = idx_out + static_cast<int64_t>(r) * topk;
  m5_dsa_radix_select_body(keys, kv_len, topk, tid, warp, lane, hist, sh_warp_sum, sh_warp_cnt,
                           sh_b1, sh_b2, sh_b3, sh_thresh, sh_rem, sh_out_cnt, sh_eq_cnt, out);
}

// Split-KV MQA FlashDecoding kernel (all Q_l warps share cooperative K/V tile loads in SMEM across all 7 KvModes!).
// Grid: (n_splits, R), Block: Q_l * 32.
__global__ void m5_mqa_decode_split_kernel(
    const float* __restrict__ q_in, const void* __restrict__ kv_k_pool, const void* __restrict__ kv_v_pool,
    const void* __restrict__ kv_k_scale_pool, const void* __restrict__ kv_v_scale_pool,
    const int32_t* __restrict__ slot_ids, const int32_t* __restrict__ pos_ids,
    const int32_t* __restrict__ sparse_idx, int topk,
    int R, int Q_l, int max_ctx, int n_kv_layers, int kv_l, int n_splits,
    int k_fmt, int v_fmt, float* __restrict__ split_out) {
  constexpr int kTile = 16;
  __shared__ alignas(16) float k_sm[kTile * 256];  // 16 KB
  __shared__ alignas(16) float v_sm[kTile * 256];  // 16 KB

  const int sp = static_cast<int>(blockIdx.x);
  const int r = static_cast<int>(blockIdx.y);
  if (r >= R || sp >= n_splits) return;

  const int tid = static_cast<int>(threadIdx.x);
  const int nthreads = static_cast<int>(blockDim.x);
  const int qh = tid >> 5;
  const int lane = tid & 31;
  if (qh >= Q_l) return;

  const int slot = slot_ids[r];
  const int kv_len = pos_ids[r] + 1;
  const bool use_sparse = (sparse_idx != nullptr) && (kv_len > topk);
  const int eff_len = use_sparse ? topk : kv_len;

  const int per_sp = (eff_len + n_splits - 1) / n_splits;
  const int s_beg = sp * per_sp;
  const int s_end = min(eff_len, s_beg + per_sp);

  float* sp_dst = split_out + (static_cast<int64_t>(r) * n_splits * Q_l + static_cast<int64_t>(sp) * Q_l + qh) * 258;
  if (s_beg >= s_end) {
    if (lane == 0) {
      sp_dst[256] = -FLT_MAX;
      sp_dst[257] = 0.0f;
    }
    return;
  }

  // Load Q[qh][0..255] into 8 registers per lane (rotate with orthonormal H_256 when K is NVFP4 Q4!).
  const float* qr = q_in + (static_cast<int64_t>(r) * Q_l + qh) * 256 + lane * 8;
  float q_reg[8];
#pragma unroll
  for (int k = 0; k < 8; ++k) q_reg[k] = __ldg(qr + k);
  if (k_fmt == 3) {
    vx::kern::kvq4_hadamard256_warp8(q_reg, lane);
  }

  float o_acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};
  float m_val = -FLT_MAX;
  float l_val = 0.0f;
  constexpr float kScale = 0.0625f;  // 1 / sqrt(256)

  const int64_t layer_row_base = (static_cast<int64_t>(slot) * n_kv_layers + kv_l) * max_ctx;
  const int32_t* row_idx = use_sparse ? (sparse_idx + static_cast<int64_t>(r) * topk) : nullptr;

  for (int s0 = s_beg; s0 < s_end; s0 += kTile) {
    const int tlen = min(kTile, s_end - s0);
    float4* k_sm4 = reinterpret_cast<float4*>(k_sm);
    float4* v_sm4 = reinterpret_cast<float4*>(v_sm);
    for (int idx = tid; idx < tlen * 64; idx += nthreads) {
      const int j = idx >> 6;
      const int c4 = idx & 63;
      const int pos = use_sparse ? row_idx[s0 + j] : (s0 + j);
      const int64_t r_idx = layer_row_base + pos;
      k_sm4[idx] = m5_kv_load_vec4(kv_k_pool, kv_k_scale_pool, r_idx, c4, k_fmt);
      v_sm4[idx] = m5_kv_load_vec4(kv_v_pool, kv_v_scale_pool, r_idx, c4, v_fmt);
    }
    __syncthreads();

    for (int j = 0; j < tlen; ++j) {
      const float* kj = k_sm + j * 256 + lane * 8;
      float dot = 0.0f;
#pragma unroll
      for (int k = 0; k < 8; ++k) dot = fmaf(q_reg[k], kj[k], dot);
      const float sc = m5_warp_sum(dot) * kScale;
      const float m_new = fmaxf(m_val, sc);
      const float alpha = (m_val == -FLT_MAX) ? 0.0f : expf(m_val - m_new);
      const float pv = expf(sc - m_new);
      l_val = l_val * alpha + pv;
      const float* vj = v_sm + j * 256 + lane * 8;
#pragma unroll
      for (int k = 0; k < 8; ++k) o_acc[k] = fmaf(pv, vj[k], o_acc[k] * alpha);
      m_val = m_new;
    }
    __syncthreads();
  }

#pragma unroll
  for (int k = 0; k < 8; ++k) sp_dst[lane * 8 + k] = o_acc[k];
  if (lane == 0) {
    sp_dst[256] = m_val;
    sp_dst[257] = l_val;
  }
}

__global__ void __launch_bounds__(256) m5_mqa_decode_reduce_kernel(
    const float* __restrict__ split_out, int R, int Q_l, int n_splits, float* __restrict__ attn_out) {
  const int qh = static_cast<int>(blockIdx.x);
  const int r = static_cast<int>(blockIdx.y);
  const int d = static_cast<int>(threadIdx.x);  // 0..255
  if (r >= R || qh >= Q_l) return;

  float m_all = -FLT_MAX;
  for (int sp = 0; sp < n_splits; ++sp) {
    const float ms = split_out[(static_cast<int64_t>(r) * n_splits * Q_l + static_cast<int64_t>(sp) * Q_l + qh) * 258 + 256];
    m_all = fmaxf(m_all, ms);
  }
  float num = 0.0f, den = 0.0f;
  for (int sp = 0; sp < n_splits; ++sp) {
    const float* sp_ptr = split_out + (static_cast<int64_t>(r) * n_splits * Q_l + static_cast<int64_t>(sp) * Q_l + qh) * 258;
    const float ls = sp_ptr[257];
    if (ls > 0.0f) {
      const float w = expf(sp_ptr[256] - m_all);
      num = fmaf(w, sp_ptr[d], num);
      den = fmaf(w, ls, den);
    }
  }
  attn_out[(static_cast<int64_t>(r) * Q_l + qh) * 256 + d] = (den > 0.0f) ? (num / den) : 0.0f;
}

// High-occupancy FP16-SMEM 2-way split-J Sparse MQA Prefill kernel (Q_l <= 4, KvMode::F16, 0B stack!).
// Uses SMEM-cached sparse positions, 128-bit uint4 coalesced KV bursts, and zero-spill block-tile softmax!
__global__ void __launch_bounds__(256) m5_mqa_prefill_sparse_f16_kernel(
    const float* __restrict__ q_in, const __half* __restrict__ kv_k_slot, const __half* __restrict__ kv_v_slot,
    const int32_t* __restrict__ sparse_idx, int topk,
    int T, int pos0, int Q_l, float* __restrict__ attn_out) {
  constexpr int kTile = 16;
  __shared__ alignas(16) __half k_sm[kTile * 256];   // 8 KB
  __shared__ alignas(16) __half v_sm[kTile * 256];   // 8 KB
  __shared__ alignas(16) float merge_o[4][256];      // 4 KB
  __shared__ float merge_m[4], merge_l[4];
  __shared__ int32_t pos_sm[kTile];                  // 64 B (32x fewer global row_idx loads!)
  __shared__ float sc_sm[8][8];                      // 256 B (eliminates 32B local stack frame!)

  const int t = static_cast<int>(blockIdx.x);
  if (t >= T) return;
  const int tid = static_cast<int>(threadIdx.x);
  const int nthreads = static_cast<int>(blockDim.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int half_id = warp / Q_l;  // 0 or 1
  const int qh = warp - half_id * Q_l;
  if (half_id >= 2 || qh >= Q_l) return;

  const int kv_len = pos0 + t + 1;
  const bool use_sparse = (sparse_idx != nullptr) && (kv_len > topk);
  const int eff_len = use_sparse ? topk : kv_len;
  const int32_t* row_idx = use_sparse ? (sparse_idx + static_cast<int64_t>(t) * topk) : nullptr;

  const float* qr = q_in + (static_cast<int64_t>(t) * Q_l + qh) * 256 + lane * 8;
  float q_reg[8];
#pragma unroll
  for (int k = 0; k < 8; ++k) q_reg[k] = __ldg(qr + k);

  float o_acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};
  float m_val = -FLT_MAX;
  float l_val = 0.0f;
  constexpr float kScale = 0.0625f;

  uint4* k_sm4 = reinterpret_cast<uint4*>(k_sm);
  uint4* v_sm4 = reinterpret_cast<uint4*>(v_sm);
  const uint4* k_src4 = reinterpret_cast<const uint4*>(kv_k_slot);
  const uint4* v_src4 = reinterpret_cast<const uint4*>(kv_v_slot);

  for (int s0 = 0; s0 < eff_len; s0 += kTile) {
    const int tlen = min(kTile, eff_len - s0);
    if (tid < tlen) {
      pos_sm[tid] = use_sparse ? __ldg(row_idx + s0 + tid) : (s0 + tid);
    }
    __syncthreads();
    for (int idx = tid; idx < tlen * 32; idx += nthreads) {
      const int j = idx >> 5;
      const int c8 = idx & 31;
      const int64_t off4 = static_cast<int64_t>(pos_sm[j]) * 32 + c8;
      k_sm4[idx] = __ldg(k_src4 + off4);
      v_sm4[idx] = __ldg(v_src4 + off4);
    }
    __syncthreads();

    float m_tile = -FLT_MAX;
    int n_keys = 0;
    for (int j = half_id; j < tlen; j += 2) {
      const uint4 kr = reinterpret_cast<const uint4*>(k_sm + j * 256)[lane];
      const float2 kf0 = __half22float2(*reinterpret_cast<const __half2*>(&kr.x));
      const float2 kf1 = __half22float2(*reinterpret_cast<const __half2*>(&kr.y));
      const float2 kf2 = __half22float2(*reinterpret_cast<const __half2*>(&kr.z));
      const float2 kf3 = __half22float2(*reinterpret_cast<const __half2*>(&kr.w));
      const float dot = fmaf(q_reg[0], kf0.x, fmaf(q_reg[1], kf0.y, fmaf(q_reg[2], kf1.x, fmaf(q_reg[3], kf1.y,
                        fmaf(q_reg[4], kf2.x, fmaf(q_reg[5], kf2.y, fmaf(q_reg[6], kf3.x, q_reg[7] * kf3.y)))))));
      const float sc = m5_warp_sum(dot) * kScale;
      if (lane == 0) sc_sm[warp][n_keys] = sc;
      ++n_keys;
      m_tile = fmaxf(m_tile, sc);
    }
    if (n_keys > 0) {
      __syncwarp();
      const float m_new = fmaxf(m_val, m_tile);
      const float alpha = (m_val == -FLT_MAX) ? 0.0f : expf(m_val - m_new);
      l_val *= alpha;
#pragma unroll
      for (int k = 0; k < 8; ++k) o_acc[k] *= alpha;
      m_val = m_new;
      for (int u = 0; u < n_keys; ++u) {
        const int j = half_id + u * 2;
        const float pv = expf(sc_sm[warp][u] - m_new);
        l_val += pv;
        const uint4 vr = reinterpret_cast<const uint4*>(v_sm + j * 256)[lane];
        const float2 vf0 = __half22float2(*reinterpret_cast<const __half2*>(&vr.x));
        const float2 vf1 = __half22float2(*reinterpret_cast<const __half2*>(&vr.y));
        const float2 vf2 = __half22float2(*reinterpret_cast<const __half2*>(&vr.z));
        const float2 vf3 = __half22float2(*reinterpret_cast<const __half2*>(&vr.w));
        o_acc[0] = fmaf(pv, vf0.x, o_acc[0]);
        o_acc[1] = fmaf(pv, vf0.y, o_acc[1]);
        o_acc[2] = fmaf(pv, vf1.x, o_acc[2]);
        o_acc[3] = fmaf(pv, vf1.y, o_acc[3]);
        o_acc[4] = fmaf(pv, vf2.x, o_acc[4]);
        o_acc[5] = fmaf(pv, vf2.y, o_acc[5]);
        o_acc[6] = fmaf(pv, vf3.x, o_acc[6]);
        o_acc[7] = fmaf(pv, vf3.y, o_acc[7]);
      }
    }
    __syncthreads();
  }

  if (half_id == 1) {
    float4* mo4 = reinterpret_cast<float4*>(merge_o[qh] + lane * 8);
    mo4[0] = make_float4(o_acc[0], o_acc[1], o_acc[2], o_acc[3]);
    mo4[1] = make_float4(o_acc[4], o_acc[5], o_acc[6], o_acc[7]);
    if (lane == 0) {
      merge_m[qh] = m_val;
      merge_l[qh] = l_val;
    }
  }
  __syncthreads();

  if (half_id == 0) {
    const float m1 = merge_m[qh];
    const float l1 = merge_l[qh];
    const float m_all = fmaxf(m_val, m1);
    const float w0 = (l_val > 0.0f) ? expf(m_val - m_all) : 0.0f;
    const float w1 = (l1 > 0.0f) ? expf(m1 - m_all) : 0.0f;
    const float l_all = w0 * l_val + w1 * l1;
    const float inv_l = (l_all > 0.0f) ? (1.0f / l_all) : 0.0f;
    const float4* mo4 = reinterpret_cast<const float4*>(merge_o[qh] + lane * 8);
    const float4 r0 = mo4[0], r1 = mo4[1];
    float4* dst4 = reinterpret_cast<float4*>(attn_out + (static_cast<int64_t>(t) * Q_l + qh) * 256 + lane * 8);
    dst4[0] = make_float4((w0 * o_acc[0] + w1 * r0.x) * inv_l, (w0 * o_acc[1] + w1 * r0.y) * inv_l,
                          (w0 * o_acc[2] + w1 * r0.z) * inv_l, (w0 * o_acc[3] + w1 * r0.w) * inv_l);
    dst4[1] = make_float4((w0 * o_acc[4] + w1 * r1.x) * inv_l, (w0 * o_acc[5] + w1 * r1.y) * inv_l,
                          (w0 * o_acc[6] + w1 * r1.z) * inv_l, (w0 * o_acc[7] + w1 * r1.w) * inv_l);
  }
}

// High-occupancy FP16-SMEM + Zero-Spill Block-Tile Softmax Dense Causal MQA Prefill (KvMode::F16, Q_l <= 8).
__global__ void m5_mqa_prefill_dense_f16_kernel(
    const float* __restrict__ q_in, const __half* __restrict__ kv_k_slot, const __half* __restrict__ kv_v_slot,
    int T, int pos0, int Q_l, int q_tile, float* __restrict__ attn_out) {
  constexpr int kTile = 16;
  __shared__ alignas(16) __half k_sm[kTile * 256];  // 8 KB
  __shared__ alignas(16) __half v_sm[kTile * 256];  // 8 KB
  __shared__ float sc_sm[16][kTile];                // 1 KB (up to 16 warps, 0B local stack!)

  const int t_base = static_cast<int>(blockIdx.x) * q_tile;
  const int tid = static_cast<int>(threadIdx.x);
  const int nthreads = static_cast<int>(blockDim.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int qt = warp / Q_l;
  const int qh = warp - qt * Q_l;
  const int t = t_base + qt;
  const bool active = (qt < q_tile) && (t < T);

  const int t_last = min(T - 1, t_base + q_tile - 1);
  const int max_kv_len = pos0 + t_last + 1;
  const int my_kv_len = active ? (pos0 + t + 1) : 0;

  float q_reg[8];
  if (active) {
    const float* qr = q_in + (static_cast<int64_t>(t) * Q_l + qh) * 256 + lane * 8;
#pragma unroll
    for (int k = 0; k < 8; ++k) q_reg[k] = __ldg(qr + k);
  }

  float o_acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};
  float m_val = -FLT_MAX;
  float l_val = 0.0f;
  constexpr float kScale = 0.0625f;

  uint4* k_sm4 = reinterpret_cast<uint4*>(k_sm);
  uint4* v_sm4 = reinterpret_cast<uint4*>(v_sm);
  const uint4* k_src4 = reinterpret_cast<const uint4*>(kv_k_slot);
  const uint4* v_src4 = reinterpret_cast<const uint4*>(kv_v_slot);

  for (int s0 = 0; s0 < max_kv_len; s0 += kTile) {
    const int tlen = min(kTile, max_kv_len - s0);
    for (int idx = tid; idx < tlen * 32; idx += nthreads) {
      const int j = idx >> 5;
      const int c8 = idx & 31;
      const int64_t off4 = static_cast<int64_t>(s0 + j) * 32 + c8;
      k_sm4[idx] = __ldg(k_src4 + off4);
      v_sm4[idx] = __ldg(v_src4 + off4);
    }
    __syncthreads();

    if (active) {
      const int j_lim = min(tlen, max(0, my_kv_len - s0));
      if (j_lim > 0) {
        float m_tile = -FLT_MAX;
        for (int j = 0; j < j_lim; ++j) {
          const uint4 kr = reinterpret_cast<const uint4*>(k_sm + j * 256)[lane];
          const float2 kf0 = __half22float2(*reinterpret_cast<const __half2*>(&kr.x));
          const float2 kf1 = __half22float2(*reinterpret_cast<const __half2*>(&kr.y));
          const float2 kf2 = __half22float2(*reinterpret_cast<const __half2*>(&kr.z));
          const float2 kf3 = __half22float2(*reinterpret_cast<const __half2*>(&kr.w));
          const float dot = fmaf(q_reg[0], kf0.x, fmaf(q_reg[1], kf0.y, fmaf(q_reg[2], kf1.x, fmaf(q_reg[3], kf1.y,
                            fmaf(q_reg[4], kf2.x, fmaf(q_reg[5], kf2.y, fmaf(q_reg[6], kf3.x, q_reg[7] * kf3.y)))))));
          const float sc = m5_warp_sum(dot) * kScale;
          if (lane == 0) sc_sm[warp][j] = sc;
          m_tile = fmaxf(m_tile, sc);
        }
        __syncwarp();
        const float m_new = fmaxf(m_val, m_tile);
        const float alpha = (m_val == -FLT_MAX) ? 0.0f : expf(m_val - m_new);
        l_val *= alpha;
#pragma unroll
        for (int k = 0; k < 8; ++k) o_acc[k] *= alpha;
        m_val = m_new;
        for (int j = 0; j < j_lim; ++j) {
          const float pv = expf(sc_sm[warp][j] - m_new);
          l_val += pv;
          const uint4 vr = reinterpret_cast<const uint4*>(v_sm + j * 256)[lane];
          const float2 vf0 = __half22float2(*reinterpret_cast<const __half2*>(&vr.x));
          const float2 vf1 = __half22float2(*reinterpret_cast<const __half2*>(&vr.y));
          const float2 vf2 = __half22float2(*reinterpret_cast<const __half2*>(&vr.z));
          const float2 vf3 = __half22float2(*reinterpret_cast<const __half2*>(&vr.w));
          o_acc[0] = fmaf(pv, vf0.x, o_acc[0]);
          o_acc[1] = fmaf(pv, vf0.y, o_acc[1]);
          o_acc[2] = fmaf(pv, vf1.x, o_acc[2]);
          o_acc[3] = fmaf(pv, vf1.y, o_acc[3]);
          o_acc[4] = fmaf(pv, vf2.x, o_acc[4]);
          o_acc[5] = fmaf(pv, vf2.y, o_acc[5]);
          o_acc[6] = fmaf(pv, vf3.x, o_acc[6]);
          o_acc[7] = fmaf(pv, vf3.y, o_acc[7]);
        }
      }
    }
    __syncthreads();
  }

  if (active) {
    const float inv_l = (l_val > 0.0f) ? (1.0f / l_val) : 0.0f;
    float4* dst4 = reinterpret_cast<float4*>(attn_out + (static_cast<int64_t>(t) * Q_l + qh) * 256 + lane * 8);
    dst4[0] = make_float4(o_acc[0] * inv_l, o_acc[1] * inv_l, o_acc[2] * inv_l, o_acc[3] * inv_l);
    dst4[1] = make_float4(o_acc[4] * inv_l, o_acc[5] * inv_l, o_acc[6] * inv_l, o_acc[7] * inv_l);
  }
}

// Prefill MQA FlashAttention kernel (supports all 7 KvModes, sparse & dense).
__global__ void m5_mqa_prefill_kernel(
    const float* __restrict__ q_in, const void* __restrict__ kv_k_slot, const void* __restrict__ kv_v_slot,
    const void* __restrict__ kv_k_scale_slot, const void* __restrict__ kv_v_scale_slot,
    const int32_t* __restrict__ sparse_idx, int topk,
    int T, int pos0, int Q_l, int k_fmt, int v_fmt, float* __restrict__ attn_out) {
  constexpr int kTile = 16;
  __shared__ alignas(16) float k_sm[kTile * 256];
  __shared__ alignas(16) float v_sm[kTile * 256];

  const int t = static_cast<int>(blockIdx.x);
  if (t >= T) return;
  const int tid = static_cast<int>(threadIdx.x);
  const int nthreads = static_cast<int>(blockDim.x);
  const int qh = tid >> 5;
  const int lane = tid & 31;
  if (qh >= Q_l) return;

  const int kv_len = pos0 + t + 1;
  const bool use_sparse = (sparse_idx != nullptr) && (kv_len > topk);
  const int eff_len = use_sparse ? topk : kv_len;
  const int32_t* row_idx = use_sparse ? (sparse_idx + static_cast<int64_t>(t) * topk) : nullptr;

  const float* qr = q_in + (static_cast<int64_t>(t) * Q_l + qh) * 256 + lane * 8;
  float q_reg[8];
#pragma unroll
  for (int k = 0; k < 8; ++k) q_reg[k] = __ldg(qr + k);
  if (k_fmt == 3) {
    vx::kern::kvq4_hadamard256_warp8(q_reg, lane);
  }

  float o_acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};
  float m_val = -FLT_MAX;
  float l_val = 0.0f;
  constexpr float kScale = 0.0625f;

  float4* k_sm4 = reinterpret_cast<float4*>(k_sm);
  float4* v_sm4 = reinterpret_cast<float4*>(v_sm);
  for (int s0 = 0; s0 < eff_len; s0 += kTile) {
    const int tlen = min(kTile, eff_len - s0);
    for (int idx = tid; idx < tlen * 64; idx += nthreads) {
      const int j = idx >> 6;
      const int c4 = idx & 63;
      const int pos = use_sparse ? row_idx[s0 + j] : (s0 + j);
      k_sm4[idx] = m5_kv_load_vec4(kv_k_slot, kv_k_scale_slot, pos, c4, k_fmt);
      v_sm4[idx] = m5_kv_load_vec4(kv_v_slot, kv_v_scale_slot, pos, c4, v_fmt);
    }
    __syncthreads();

    for (int j = 0; j < tlen; ++j) {
      const float* kj = k_sm + j * 256 + lane * 8;
      float dot = 0.0f;
#pragma unroll
      for (int k = 0; k < 8; ++k) dot = fmaf(q_reg[k], kj[k], dot);
      const float sc = m5_warp_sum(dot) * kScale;
      const float m_new = fmaxf(m_val, sc);
      const float alpha = (m_val == -FLT_MAX) ? 0.0f : expf(m_val - m_new);
      const float pv = expf(sc - m_new);
      l_val = l_val * alpha + pv;
      const float* vj = v_sm + j * 256 + lane * 8;
#pragma unroll
      for (int k = 0; k < 8; ++k) o_acc[k] = fmaf(pv, vj[k], o_acc[k] * alpha);
      m_val = m_new;
    }
    __syncthreads();
  }

  const float inv_l = (l_val > 0.0f) ? (1.0f / l_val) : 0.0f;
  float* dst = attn_out + (static_cast<int64_t>(t) * Q_l + qh) * 256 + lane * 8;
#pragma unroll
  for (int k = 0; k < 8; ++k) dst[k] = o_acc[k] * inv_l;
}

// Multi-query-token dense causal MQA Prefill (supports all 7 KvModes!).
__global__ void m5_mqa_prefill_dense_multi_kernel(
    const float* __restrict__ q_in, const void* __restrict__ kv_k_slot, const void* __restrict__ kv_v_slot,
    const void* __restrict__ kv_k_scale_slot, const void* __restrict__ kv_v_scale_slot,
    int T, int pos0, int Q_l, int q_tile, int k_fmt, int v_fmt, float* __restrict__ attn_out) {
  constexpr int kTile = 16;
  __shared__ alignas(16) float k_sm[kTile * 256];
  __shared__ alignas(16) float v_sm[kTile * 256];

  const int t_base = static_cast<int>(blockIdx.x) * q_tile;
  const int tid = static_cast<int>(threadIdx.x);
  const int nthreads = static_cast<int>(blockDim.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int qt = warp / Q_l;
  const int qh = warp - qt * Q_l;
  const int t = t_base + qt;
  const bool active = (qt < q_tile) && (t < T);

  const int t_last = min(T - 1, t_base + q_tile - 1);
  const int max_kv_len = pos0 + t_last + 1;
  const int my_kv_len = active ? (pos0 + t + 1) : 0;

  float q_reg[8];
  if (active) {
    const float* qr = q_in + (static_cast<int64_t>(t) * Q_l + qh) * 256 + lane * 8;
#pragma unroll
    for (int k = 0; k < 8; ++k) q_reg[k] = __ldg(qr + k);
    if (k_fmt == 3) {
      vx::kern::kvq4_hadamard256_warp8(q_reg, lane);
    }
  }

  float o_acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};
  float m_val = -FLT_MAX;
  float l_val = 0.0f;
  constexpr float kScale = 0.0625f;

  float4* k_sm4 = reinterpret_cast<float4*>(k_sm);
  float4* v_sm4 = reinterpret_cast<float4*>(v_sm);
  for (int s0 = 0; s0 < max_kv_len; s0 += kTile) {
    const int tlen = min(kTile, max_kv_len - s0);
    for (int idx = tid; idx < tlen * 64; idx += nthreads) {
      const int j = idx >> 6;
      const int c4 = idx & 63;
      const int pos = s0 + j;
      k_sm4[idx] = m5_kv_load_vec4(kv_k_slot, kv_k_scale_slot, pos, c4, k_fmt);
      v_sm4[idx] = m5_kv_load_vec4(kv_v_slot, kv_v_scale_slot, pos, c4, v_fmt);
    }
    __syncthreads();

    if (active) {
      const int j_lim = min(tlen, max(0, my_kv_len - s0));
      for (int j = 0; j < j_lim; ++j) {
        const float* kj = k_sm + j * 256 + lane * 8;
        float dot = 0.0f;
#pragma unroll
        for (int k = 0; k < 8; ++k) dot = fmaf(q_reg[k], kj[k], dot);
        const float sc = m5_warp_sum(dot) * kScale;
        const float m_new = fmaxf(m_val, sc);
        const float alpha = (m_val == -FLT_MAX) ? 0.0f : expf(m_val - m_new);
        const float pv = expf(sc - m_new);
        l_val = l_val * alpha + pv;
        const float* vj = v_sm + j * 256 + lane * 8;
#pragma unroll
        for (int k = 0; k < 8; ++k) o_acc[k] = fmaf(pv, vj[k], o_acc[k] * alpha);
        m_val = m_new;
      }
    }
    __syncthreads();
  }

  if (active) {
    const float inv_l = (l_val > 0.0f) ? (1.0f / l_val) : 0.0f;
    float* dst = attn_out + (static_cast<int64_t>(t) * Q_l + qh) * 256 + lane * 8;
#pragma unroll
    for (int k = 0; k < 8; ++k) dst[k] = o_acc[k] * inv_l;
  }
}

// ---- Router Top-K Kernel (Exact Lowest-Index Tie-Break) ----
__global__ void __launch_bounds__(256) m5_router_topk_kernel(
    const float* __restrict__ logits, const float* __restrict__ bias,
    int R, int n_exp, int K_top, bool bias_in_logits, bool weights_norm, float routed_scale,
    int32_t* __restrict__ top_ids, float* __restrict__ top_w) {
  __shared__ float scores_sm[1024];
  __shared__ float sel_sm[1024];
  __shared__ float red_v[8];
  __shared__ int red_i[8];

  const int r = static_cast<int>(blockIdx.x);
  if (r >= R) return;
  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;

  const float* lr = logits + static_cast<int64_t>(r) * n_exp;
  for (int e = tid; e < n_exp; e += 256) {
    const float lv = lr[e];
    const float sc = m5_sigmoid(lv);
    const float bv = bias ? bias[e] : 0.0f;
    scores_sm[e] = sc;
    sel_sm[e] = (bias_in_logits ? lv : sc) + bv;
  }
  __syncthreads();

  int32_t* dst_ids = top_ids + static_cast<int64_t>(r) * K_top;
  float* dst_w = top_w + static_cast<int64_t>(r) * K_top;

  for (int k = 0; k < K_top; ++k) {
    float bv = -FLT_MAX;
    int bi = n_exp;
    for (int e = tid; e < n_exp; e += 256) {
      const float sv = sel_sm[e];
      if (sv > bv || (sv == bv && e < bi)) {
        bv = sv;
        bi = e;
      }
    }
#pragma unroll
    for (int m = 16; m > 0; m >>= 1) {
      const float ov = __shfl_xor_sync(0xffffffffu, bv, m);
      const int oi = __shfl_xor_sync(0xffffffffu, bi, m);
      if (ov > bv || (ov == bv && oi < bi)) {
        bv = ov;
        bi = oi;
      }
    }
    if (lane == 0) {
      red_v[warp] = bv;
      red_i[warp] = bi;
    }
    __syncthreads();
    if (tid == 0) {
      float fv = -FLT_MAX;
      int fi = n_exp;
      for (int w = 0; w < 8; ++w) {
        if (red_v[w] > fv || (red_v[w] == fv && red_i[w] < fi)) {
          fv = red_v[w];
          fi = red_i[w];
        }
      }
      dst_ids[k] = fi;
      dst_w[k] = (fi < n_exp) ? scores_sm[fi] : 0.0f;
      if (fi < n_exp) sel_sm[fi] = -FLT_MAX;
    }
    __syncthreads();
  }

  if (tid == 0) {
    float sum_w = 0.0f;
    for (int k = 0; k < K_top; ++k) sum_w += dst_w[k];
    const float scale = weights_norm ? (routed_scale / fmaxf(sum_w, 1e-20f)) : routed_scale;
    for (int k = 0; k < K_top; ++k) dst_w[k] *= scale;
  }
}

// Ultra-fast 1-Warp-Per-Row Zero-Barrier Top-K (R <= 8, n_exp <= 512) + Resident Bucketing + d_ar_buf Zero!
// Warps 0..R-1 run ALL R rows' Top-K IN PARALLEL in registers (16 experts/lane, ZERO __syncthreads() in Top-K!).
__global__ void __launch_bounds__(256) m5_router_topk_bucket_resident_small_kernel(
    const float* __restrict__ logits, const float* __restrict__ bias,
    int R, int n_exp, int K_top, bool bias_in_logits, bool weights_norm, float routed_scale,
    int e0, int E_l, int D_lat,
    uint64_t up_slab_addr, size_t up_exp_bytes,
    uint64_t down_slab_addr, size_t down_exp_bytes,
    int32_t* __restrict__ top_ids, float* __restrict__ top_w,
    uint64_t* __restrict__ ptrs_up, uint64_t* __restrict__ ptrs_down,
    int32_t* __restrict__ starts, int32_t* __restrict__ cell_row, float* __restrict__ cell_w,
    int32_t* __restrict__ d_counts, float* __restrict__ d_ar_buf_zero) {
  __shared__ int32_t sh_ids[8 * 32];
  __shared__ float sh_w[8 * 32];
  __shared__ int32_t cnt[512];
  __shared__ int32_t cur[512];

  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;

  // 1. Parallel float4 zeroing of d_ar_buf[0 .. R * D_lat).
  if (d_ar_buf_zero != nullptr) {
    const int n4 = (R * D_lat) >> 2;
    float4* dst4 = reinterpret_cast<float4*>(d_ar_buf_zero);
    const float4 z4 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    for (int i = tid; i < n4; i += 256) dst4[i] = z4;
  }

  // 2. Top-K:
  //   - R == 1: all 8 warps (256 threads, 2 experts/thread) cooperate on the single row (~0.3 ms faster than 1 warp!).
  //   - R in [2..8]: 1-warp-per-row parallel Top-K (all R rows in parallel, 0 __syncthreads() in Top-K!).
  if (R == 1) {
    __shared__ float red_v[8];
    __shared__ int red_i[8];
    __shared__ float red_sc[8];
    __shared__ int sh_win;
    const float* lr = logits;
    const int ea = tid;
    const int eb = tid + 256;
    float sc0 = 0.0f, sel0 = -FLT_MAX;
    float sc1 = 0.0f, sel1 = -FLT_MAX;
    if (ea < n_exp) {
      const float lv = __ldg(lr + ea);
      sc0 = m5_sigmoid(lv);
      sel0 = (bias_in_logits ? lv : sc0) + (bias ? __ldg(bias + ea) : 0.0f);
    }
    if (eb < n_exp) {
      const float lv = __ldg(lr + eb);
      sc1 = m5_sigmoid(lv);
      sel1 = (bias_in_logits ? lv : sc1) + (bias ? __ldg(bias + eb) : 0.0f);
    }
    for (int k = 0; k < K_top; ++k) {
      float bv = sel0;
      int bi = ea;
      float bs = sc0;
      if (sel1 > bv || (sel1 == bv && eb < bi)) { bv = sel1; bi = eb; bs = sc1; }
#pragma unroll
      for (int m = 16; m > 0; m >>= 1) {
        const float ov = __shfl_xor_sync(0xffffffffu, bv, m);
        const int oi = __shfl_xor_sync(0xffffffffu, bi, m);
        const float os = __shfl_xor_sync(0xffffffffu, bs, m);
        if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; bs = os; }
      }
      if (lane == 0) { red_v[warp] = bv; red_i[warp] = bi; red_sc[warp] = bs; }
      __syncthreads();
      if (tid == 0) {
        float fv = -FLT_MAX;
        int fi = n_exp;
        float fs = 0.0f;
        for (int w = 0; w < 8; ++w) {
          if (red_v[w] > fv || (red_v[w] == fv && red_i[w] < fi)) { fv = red_v[w]; fi = red_i[w]; fs = red_sc[w]; }
        }
        sh_win = fi;
        sh_ids[k] = fi;
        sh_w[k] = (fi < n_exp) ? fs : 0.0f;
      }
      __syncthreads();
      const int win = sh_win;
      if (ea == win) sel0 = -FLT_MAX;
      if (eb == win) sel1 = -FLT_MAX;
    }
    if (tid == 0) {
      float sum_w = 0.0f;
      for (int k = 0; k < K_top; ++k) sum_w += sh_w[k];
      const float scale = weights_norm ? (routed_scale / fmaxf(sum_w, 1e-20f)) : routed_scale;
      for (int k = 0; k < K_top; ++k) {
        const float wv = sh_w[k] * scale;
        sh_w[k] = wv;
        top_ids[k] = sh_ids[k];
        top_w[k] = wv;
      }
    }
    __syncthreads();
  } else if (warp < R) {
    const float* lr = logits + static_cast<int64_t>(warp) * n_exp;
    float sel[16];
#pragma unroll
    for (int i = 0; i < 16; ++i) {
      const int e = lane + i * 32;
      if (e < n_exp) {
        const float lv = __ldg(lr + e);
        const float bv = bias ? __ldg(bias + e) : 0.0f;
        sel[i] = (bias_in_logits ? lv : m5_sigmoid(lv)) + bv;
      } else {
        sel[i] = -FLT_MAX;
      }
    }

    int32_t* row_ids = sh_ids + warp * K_top;
    float* row_w = sh_w + warp * K_top;
    float sum_w = 0.0f;

    for (int k = 0; k < K_top; ++k) {
      float bv = sel[0];
      int bi = lane;
#pragma unroll
      for (int i = 1; i < 16; ++i) {
        if (sel[i] > bv) {
          bv = sel[i];
          bi = lane + i * 32;
        }
      }
#pragma unroll
      for (int m = 16; m > 0; m >>= 1) {
        const float ov = __shfl_xor_sync(0xffffffffu, bv, m);
        const int oi = __shfl_xor_sync(0xffffffffu, bi, m);
        if (ov > bv || (ov == bv && oi < bi)) {
          bv = ov;
          bi = oi;
        }
      }
      // Every lane now holds exact global winner `bi` — mask it in registers!
#pragma unroll
      for (int i = 0; i < 16; ++i) {
        if (lane + i * 32 == bi) sel[i] = -FLT_MAX;
      }
      if (lane == 0) {
        const float sw = (bi < n_exp) ? m5_sigmoid(__ldg(lr + bi)) : 0.0f;
        row_ids[k] = bi;
        row_w[k] = sw;
        sum_w += sw;
      }
    }

    if (lane == 0) {
      const float scale = weights_norm ? (routed_scale / fmaxf(sum_w, 1e-20f)) : routed_scale;
      int32_t* g_ids = top_ids + static_cast<int64_t>(warp) * K_top;
      float* g_w = top_w + static_cast<int64_t>(warp) * K_top;
      for (int k = 0; k < K_top; ++k) {
        const float wv = row_w[k] * scale;
        row_w[k] = wv;
        g_ids[k] = row_ids[k];
        g_w[k] = wv;
      }
    }
  }
  __syncthreads();

  // 3. Emit exact deterministic local resident buckets (10-elem SMEM sort for R == 1 -> ZERO stack frame!).
  if (R == 1) {
    if (tid == 0) {
      int32_t* loc_le = cnt;
      float* loc_w = reinterpret_cast<float*>(cur);
      int ng = 0;
      for (int k = 0; k < K_top; ++k) {
        const int le = sh_ids[k] - e0;
        if (le >= 0 && le < E_l) {
          int pos = ng++;
          const float wv = sh_w[k];
          while (pos > 0 && loc_le[pos - 1] > le) {
            loc_le[pos] = loc_le[pos - 1];
            loc_w[pos] = loc_w[pos - 1];
            --pos;
          }
          loc_le[pos] = le;
          loc_w[pos] = wv;
        }
      }
      for (int i = 0; i < ng; ++i) {
        const int le = loc_le[i];
        ptrs_up[i] = up_slab_addr + static_cast<uint64_t>(le) * static_cast<uint64_t>(up_exp_bytes);
        ptrs_down[i] = down_slab_addr + static_cast<uint64_t>(le) * static_cast<uint64_t>(down_exp_bytes);
        starts[i] = i;
        cell_row[i] = 0;
        cell_w[i] = loc_w[i];
      }
      starts[ng] = ng;
      d_counts[0] = ng;
      d_counts[1] = ng;
    }
    return;
  }

  for (int e = tid; e < E_l; e += 256) cnt[e] = 0;
  __syncthreads();
  const int n_tot = R * K_top;
  if (tid < n_tot) {
    const int le = sh_ids[tid] - e0;
    if (le >= 0 && le < E_l) atomicAdd(&cnt[le], 1);
  }
  __syncthreads();
  if (tid == 0) {
    int ng = 0;
    int tot = 0;
    for (int le = 0; le < E_l; ++le) {
      const int c = cnt[le];
      if (c > 0) {
        ptrs_up[ng] = up_slab_addr + static_cast<uint64_t>(le) * static_cast<uint64_t>(up_exp_bytes);
        ptrs_down[ng] = down_slab_addr + static_cast<uint64_t>(le) * static_cast<uint64_t>(down_exp_bytes);
        starts[ng] = tot;
        cur[le] = tot;
        tot += c;
        ++ng;
      }
    }
    starts[ng] = tot;
    d_counts[0] = ng;
    d_counts[1] = tot;
    for (int i = 0; i < n_tot; ++i) {
      const int le = sh_ids[i] - e0;
      if (le >= 0 && le < E_l) {
        const int pos = cur[le]++;
        cell_row[pos] = i / K_top;
        cell_w[pos] = sh_w[i];
      }
    }
  }
}

// 100% GPU-side resident expert bucketing (ZERO host sync, ZERO H2D copies, CUDA-Graph safe!).
__global__ void __launch_bounds__(256) m5_moe_bucket_resident_kernel(
    const int32_t* __restrict__ top_ids, const float* __restrict__ top_w,
    int R, int K_top, int e0, int E_l,
    uint64_t up_slab_addr, size_t up_exp_bytes,
    uint64_t down_slab_addr, size_t down_exp_bytes,
    uint64_t* __restrict__ ptrs_up, uint64_t* __restrict__ ptrs_down,
    int32_t* __restrict__ starts, int32_t* __restrict__ cell_row, float* __restrict__ cell_w,
    int32_t* __restrict__ d_counts) {
  __shared__ int32_t cnt[512];
  __shared__ int32_t cur[512];

  const int tid = static_cast<int>(threadIdx.x);
  for (int e = tid; e < E_l; e += 256) cnt[e] = 0;
  __syncthreads();

  const int n_tot = R * K_top;
  for (int i = tid; i < n_tot; i += 256) {
    const int le = top_ids[i] - e0;
    if (le >= 0 && le < E_l) atomicAdd(&cnt[le], 1);
  }
  __syncthreads();

  if (tid == 0) {
    int ng = 0;
    int tot = 0;
    for (int le = 0; le < E_l; ++le) {
      const int c = cnt[le];
      if (c > 0) {
        ptrs_up[ng] = up_slab_addr + static_cast<uint64_t>(le) * static_cast<uint64_t>(up_exp_bytes);
        ptrs_down[ng] = down_slab_addr + static_cast<uint64_t>(le) * static_cast<uint64_t>(down_exp_bytes);
        starts[ng] = tot;
        cur[le] = tot;
        tot += c;
        ++ng;
      }
    }
    starts[ng] = tot;
    d_counts[0] = ng;
    d_counts[1] = tot;
  }
  __syncthreads();

  if (R <= 64) {
    // Exact deterministic row-major cell order (<= 640 iters ~0.5 us).
    if (tid == 0) {
      for (int i = 0; i < n_tot; ++i) {
        const int le = top_ids[i] - e0;
        if (le >= 0 && le < E_l) {
          const int pos = cur[le]++;
          cell_row[pos] = i / K_top;
          cell_w[pos] = top_w[i];
        }
      }
    }
  } else {
    for (int i = tid; i < n_tot; i += 256) {
      const int le = top_ids[i] - e0;
      if (le >= 0 && le < E_l) {
        const int pos = atomicAdd(&cur[le], 1);
        cell_row[pos] = i / K_top;
        cell_w[pos] = top_w[i];
      }
    }
  }
}

// Deterministic cell reducer into z_out [R, D_lat] (CUDA-Graph safe via optional d_counts[1]).
__global__ void __launch_bounds__(256) m5_moe_reduce_cells_kernel(
    const float* __restrict__ cell_out, const int* __restrict__ cell_row, int n_cells,
    const int* __restrict__ d_counts, int R, int D_lat, float* __restrict__ z_out) {
  const int r = static_cast<int>(blockIdx.y);
  const int d = static_cast<int>(blockIdx.x) * static_cast<int>(blockDim.x) + static_cast<int>(threadIdx.x);
  if (r >= R || d >= D_lat) return;
  const int eff_cells = d_counts ? d_counts[1] : n_cells;
  // Accumulate directly onto z_out so multi-chunk deterministic offload matches single-chunk order bit-for-bit.
  float sum = z_out[static_cast<int64_t>(r) * D_lat + d];
  for (int c = 0; c < eff_cells; ++c) {
    if (cell_row[c] == r) sum += cell_out[static_cast<int64_t>(c) * D_lat + d];
  }
  z_out[static_cast<int64_t>(r) * D_lat + d] = sum;
}

// ---- Zero-Fence LL8 Direct-PUSH AllReduce (Bit-Exact FP32, 4.06 us NVLink, CUDA-Graph Safe!) ----
__device__ __forceinline__ unsigned long long m5_gtime() {
  unsigned long long t;
  asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
  return t;
}
__device__ __forceinline__ void m5_st_u2_vol(uint2* p, uint2 v) {
  asm volatile("st.volatile.global.v2.u32 [%0], {%1, %2};" ::"l"(p), "r"(v.x), "r"(v.y) : "memory");
}
__device__ __forceinline__ uint2 m5_ld_u2_vol(const uint2* p) {
  uint2 v;
  asm volatile("ld.volatile.global.v2.u32 {%0, %1}, [%2];" : "=r"(v.x), "=r"(v.y) : "l"(p) : "memory");
  return v;
}

__global__ void __launch_bounds__(32) m5_bump_epoch_kernel(uint32_t* d_epoch) {
  if (threadIdx.x == 0 && blockIdx.x == 0) {
    uint32_t e = (*d_epoch + 1u) & 0x00FFFFFFu;
    if (e == 0u) e = 1u;
    *d_epoch = e;
  }
}

__device__ __forceinline__ uint2* m5_sel4_u2(int idx, uint2* p0, uint2* p1, uint2* p2, uint2* p3) {
  return (idx == 0) ? p0 : (idx == 1) ? p1 : (idx == 2) ? p2 : p3;
}

__device__ __forceinline__ uint2* m5_sel8_u2(const Ll8Peers8& peers, int idx) {
  switch (idx) {
    case 0: return peers.ptr[0];
    case 1: return peers.ptr[1];
    case 2: return peers.ptr[2];
    case 3: return peers.ptr[3];
    case 4: return peers.ptr[4];
    case 5: return peers.ptr[5];
    case 6: return peers.ptr[6];
    default: return peers.ptr[7];
  }
}

__device__ __forceinline__ uint2 m5_ll8_spin_wait(const uint2* mp, uint32_t seq, bool is_host_ring,
                                                  unsigned long long& t_end, bool& timed_out) {
  constexpr unsigned long long kTimeoutNs = 15ULL * 1000ULL * 1000ULL * 1000ULL;
  uint2 rv;
  uint32_t spins = 0u;
  while ((rv = m5_ld_u2_vol(mp)).y != seq) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 700)
    if (is_host_ring) __nanosleep(32);
#endif
    if ((++spins & 16383u) == 0u) {
      if (!t_end) t_end = m5_gtime() + kTimeoutNs;
      else if (m5_gtime() > t_end) {
        timed_out = true;
        return rv;
      }
    }
  }
  return rv;
}

// Zero-stack-frame specialized LL8 Direct-PUSH AllReduce (WORLD = 2 or 4, optional HALF2 FP16-pair packing,
// optional fused WideResWrite). Uses explicit register peer pointers + cyclic push + fixed rank-ordered FP32 sum!
template <int WORLD, bool IS_HOST, bool HALF2, bool FUSED_WR>
__global__ void __launch_bounds__(256) m5_ll8_ar_fixed_kernel(
    uint2* p0, uint2* p1, uint2* p2, uint2* p3, int rank,
    const uint32_t* __restrict__ d_epoch, int sync_id, size_t ll8_stride,
    const float* __restrict__ src_buf, float* __restrict__ dst_buf, float* __restrict__ streams,
    float ret0, float ret1, float ret2, float wr0, float wr1, float wr2,
    int R, int D, int64_t n) {
  const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const int64_t n_pkts = HALF2 ? (n >> 1) : n;
  if (idx >= n_pkts) return;

  const uint32_t ep = *d_epoch;
  const uint32_t seq = (ep << 8) | static_cast<uint32_t>(sync_id & 0xFF);
  const int slot = sync_id & 3;

  float self_f0 = 0.0f, self_f1 = 0.0f;
  uint2 pkt;
  if constexpr (HALF2) {
    const float2 v2 = __ldg(reinterpret_cast<const float2*>(src_buf) + idx);
    const __half2 h2 = __floats2half2_rn(v2.x, v2.y);
    const float2 q2 = __half22float2(h2);
    self_f0 = q2.x;
    self_f1 = q2.y;
    pkt = make_uint2(*reinterpret_cast<const uint32_t*>(&h2), seq);
  } else {
    self_f0 = src_buf[idx];
    pkt = make_uint2(__float_as_uint(self_f0), seq);
  }

  const size_t wr_off = (static_cast<size_t>(slot) * WORLD + rank) * ll8_stride + idx;
  if constexpr (IS_HOST) {
    m5_st_u2_vol(p0 + wr_off, pkt);
  } else if constexpr (WORLD == 2) {
    m5_st_u2_vol(((rank == 0) ? p1 : p0) + wr_off, pkt);
  } else {
    if (rank == 0)      { m5_st_u2_vol(p1 + wr_off, pkt); m5_st_u2_vol(p2 + wr_off, pkt); m5_st_u2_vol(p3 + wr_off, pkt); }
    else if (rank == 1) { m5_st_u2_vol(p2 + wr_off, pkt); m5_st_u2_vol(p3 + wr_off, pkt); m5_st_u2_vol(p0 + wr_off, pkt); }
    else if (rank == 2) { m5_st_u2_vol(p3 + wr_off, pkt); m5_st_u2_vol(p0 + wr_off, pkt); m5_st_u2_vol(p1 + wr_off, pkt); }
    else                { m5_st_u2_vol(p0 + wr_off, pkt); m5_st_u2_vol(p1 + wr_off, pkt); m5_st_u2_vol(p2 + wr_off, pkt); }
  }

  uint2* my_base = (IS_HOST ? p0 : m5_sel4_u2(rank, p0, p1, p2, p3)) + static_cast<size_t>(slot) * WORLD * ll8_stride;
  float acc0 = 0.0f, acc1 = 0.0f;
  unsigned long long t_end = 0ULL;
  bool timed_out = false;
#pragma unroll
  for (int p = 0; p < WORLD; ++p) {
    if (p == rank) {
      acc0 += self_f0;
      if constexpr (HALF2) acc1 += self_f1;
    } else {
      const uint2 rv = m5_ll8_spin_wait(my_base + static_cast<size_t>(p) * ll8_stride + idx,
                                        seq, IS_HOST, t_end, timed_out);
      if (timed_out) return;
      if constexpr (HALF2) {
        const float2 pf = __half22float2(*reinterpret_cast<const __half2*>(&rv.x));
        acc0 += pf.x;
        acc1 += pf.y;
      } else {
        acc0 += __uint_as_float(rv.x);
      }
    }
  }

  if constexpr (!FUSED_WR) {
    if constexpr (HALF2) {
      reinterpret_cast<float2*>(dst_buf)[idx] = make_float2(acc0, acc1);
    } else {
      dst_buf[idx] = acc0;
    }
  } else {
    (void)R;
    if constexpr (HALF2) {
      const int64_t elem0 = idx << 1;
      const int r = static_cast<int>(elem0 / D);
      const int d = static_cast<int>(elem0 - static_cast<int64_t>(r) * D);
      const int D2 = D >> 1;
      const int d2 = d >> 1;
      float2* st2 = reinterpret_cast<float2*>(streams + static_cast<int64_t>(r) * 3 * D);
      const float2 s0 = st2[d2];
      const float2 s1 = st2[D2 + d2];
      const float2 s2 = st2[2 * D2 + d2];
      st2[d2]          = make_float2(fmaf(ret0, s0.x, wr0 * acc0), fmaf(ret0, s0.y, wr0 * acc1));
      st2[D2 + d2]     = make_float2(fmaf(ret1, s1.x, wr1 * acc0), fmaf(ret1, s1.y, wr1 * acc1));
      st2[2 * D2 + d2] = make_float2(fmaf(ret2, s2.x, wr2 * acc0), fmaf(ret2, s2.y, wr2 * acc1));
    } else {
      const int r = static_cast<int>(idx / D);
      const int d = static_cast<int>(idx - static_cast<int64_t>(r) * D);
      float* st = streams + static_cast<int64_t>(r) * 3 * D;
      st[d]         = fmaf(ret0, st[d],         wr0 * acc0);
      st[D + d]     = fmaf(ret1, st[D + d],     wr1 * acc0);
      st[2 * D + d] = fmaf(ret2, st[2 * D + d], wr2 * acc0);
    }
  }
}

// Zero-stack-frame generic LL8 Direct-PUSH AllReduce for any world in [2..8].
template <bool HALF2, bool FUSED_WR>
__global__ void __launch_bounds__(256) m5_ll8_ar_generic_kernel(
    Ll8Peers8 peers, int rank, int world, bool is_host_ring,
    const uint32_t* __restrict__ d_epoch, int sync_id, size_t ll8_stride,
    const float* __restrict__ src_buf, float* __restrict__ dst_buf, float* __restrict__ streams,
    float ret0, float ret1, float ret2, float wr0, float wr1, float wr2,
    int R, int D, int64_t n) {
  const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const int64_t n_pkts = HALF2 ? (n >> 1) : n;
  if (idx >= n_pkts) return;

  const uint32_t ep = *d_epoch;
  const uint32_t seq = (ep << 8) | static_cast<uint32_t>(sync_id & 0xFF);
  const int slot = sync_id & 3;

  float self_f0 = 0.0f, self_f1 = 0.0f;
  uint2 pkt;
  if constexpr (HALF2) {
    const float2 v2 = __ldg(reinterpret_cast<const float2*>(src_buf) + idx);
    const __half2 h2 = __floats2half2_rn(v2.x, v2.y);
    const float2 q2 = __half22float2(h2);
    self_f0 = q2.x;
    self_f1 = q2.y;
    pkt = make_uint2(*reinterpret_cast<const uint32_t*>(&h2), seq);
  } else {
    self_f0 = src_buf[idx];
    pkt = make_uint2(__float_as_uint(self_f0), seq);
  }

  uint2* my_ring = m5_sel8_u2(peers, rank);
  const size_t wr_off = (static_cast<size_t>(slot) * world + rank) * ll8_stride + idx;
  if (is_host_ring) {
    m5_st_u2_vol(my_ring + wr_off, pkt);
  } else {
#pragma unroll
    for (int p = 0; p < 8; ++p) {
      if (p < world && p != rank) {
        m5_st_u2_vol(peers.ptr[p] + wr_off, pkt);
      }
    }
  }

  uint2* my_base = my_ring + static_cast<size_t>(slot) * world * ll8_stride;
  float acc0 = 0.0f, acc1 = 0.0f;
  unsigned long long t_end = 0ULL;
  bool timed_out = false;
  for (int p = 0; p < world; ++p) {
    if (p == rank) {
      acc0 += self_f0;
      if constexpr (HALF2) acc1 += self_f1;
    } else {
      const uint2 rv = m5_ll8_spin_wait(my_base + static_cast<size_t>(p) * ll8_stride + idx,
                                        seq, is_host_ring, t_end, timed_out);
      if (timed_out) return;
      if constexpr (HALF2) {
        const float2 pf = __half22float2(*reinterpret_cast<const __half2*>(&rv.x));
        acc0 += pf.x;
        acc1 += pf.y;
      } else {
        acc0 += __uint_as_float(rv.x);
      }
    }
  }

  if constexpr (!FUSED_WR) {
    if constexpr (HALF2) {
      reinterpret_cast<float2*>(dst_buf)[idx] = make_float2(acc0, acc1);
    } else {
      dst_buf[idx] = acc0;
    }
  } else {
    (void)R;
    if constexpr (HALF2) {
      const int64_t elem0 = idx << 1;
      const int r = static_cast<int>(elem0 / D);
      const int d = static_cast<int>(elem0 - static_cast<int64_t>(r) * D);
      const int D2 = D >> 1;
      const int d2 = d >> 1;
      float2* st2 = reinterpret_cast<float2*>(streams + static_cast<int64_t>(r) * 3 * D);
      const float2 s0 = st2[d2];
      const float2 s1 = st2[D2 + d2];
      const float2 s2 = st2[2 * D2 + d2];
      st2[d2]          = make_float2(fmaf(ret0, s0.x, wr0 * acc0), fmaf(ret0, s0.y, wr0 * acc1));
      st2[D2 + d2]     = make_float2(fmaf(ret1, s1.x, wr1 * acc0), fmaf(ret1, s1.y, wr1 * acc1));
      st2[2 * D2 + d2] = make_float2(fmaf(ret2, s2.x, wr2 * acc0), fmaf(ret2, s2.y, wr2 * acc1));
    } else {
      const int r = static_cast<int>(idx / D);
      const int d = static_cast<int>(idx - static_cast<int64_t>(r) * D);
      float* st = streams + static_cast<int64_t>(r) * 3 * D;
      st[d]         = fmaf(ret0, st[d],         wr0 * acc0);
      st[D + d]     = fmaf(ret1, st[D + d],     wr1 * acc0);
      st[2 * D + d] = fmaf(ret2, st[2 * D + d], wr2 * acc0);
    }
  }
}

__global__ void __launch_bounds__(256) m5_gather_rows_kernel(
    const float* __restrict__ pool, const int32_t* __restrict__ slot_ids,
    float* __restrict__ dst, int R, int D) {
  const int r = static_cast<int>(blockIdx.y);
  const int d = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
  if (r >= R || d >= D) return;
  const int sl = slot_ids[r];
  dst[static_cast<int64_t>(r) * D + d] = pool[static_cast<int64_t>(sl) * D + d];
}

__global__ void __launch_bounds__(256) m5_scatter_rows_kernel(
    const float* __restrict__ src, const int32_t* __restrict__ slot_ids,
    float* __restrict__ pool, int R, int D) {
  const int r = static_cast<int>(blockIdx.y);
  const int d = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
  if (r >= R || d >= D) return;
  const int sl = slot_ids[r];
  pool[static_cast<int64_t>(sl) * D + d] = src[static_cast<int64_t>(r) * D + d];
}

// ---- Multi-GPU NVLink P2P AllReduce & Vocab Argmax ----
__global__ void __launch_bounds__(256) m5_f32_to_f16_kernel(
    const float* __restrict__ src, __half* __restrict__ dst, int64_t n) {
  const int64_t n4 = n >> 2;
  for (int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x; idx < n4;
       idx += static_cast<int64_t>(gridDim.x) * blockDim.x) {
    const float4 v = __ldg(reinterpret_cast<const float4*>(src) + idx);
    const __half2 h0 = __floats2half2_rn(v.x, v.y);
    const __half2 h1 = __floats2half2_rn(v.z, v.w);
    reinterpret_cast<uint2*>(dst)[idx] = make_uint2(*reinterpret_cast<const uint32_t*>(&h0),
                                                    *reinterpret_cast<const uint32_t*>(&h1));
  }
  const int64_t tail = n4 << 2;
  for (int64_t i = tail + static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < n;
       i += static_cast<int64_t>(gridDim.x) * blockDim.x) {
    dst[i] = __float2half_rn(src[i]);
  }
}

__global__ void __launch_bounds__(256) m5_p2p_allreduce_f16_kernel(
    PeerPtrs8 peers, int rank, int world, float* __restrict__ dst, int64_t n) {
  if (world == 4 && (n & 7) == 0) {
    // Specialized 4-GPU NVLink 128-bit uint4 (8x FP16) conflict-free cyclic load + fixed 0..3 sum (0 stack frame!).
    const int64_t n8 = n >> 3;
    const uint4* p0 = reinterpret_cast<const uint4*>(peers.ptr[0]);
    const uint4* p1 = reinterpret_cast<const uint4*>(peers.ptr[1]);
    const uint4* p2 = reinterpret_cast<const uint4*>(peers.ptr[2]);
    const uint4* p3 = reinterpret_cast<const uint4*>(peers.ptr[3]);
    float4* d4 = reinterpret_cast<float4*>(dst);
    for (int64_t idx = static_cast<int64_t>(blockIdx.x) * 256 + threadIdx.x; idx < n8;
         idx += static_cast<int64_t>(gridDim.x) * 256) {
      uint4 v0, v1, v2, v3;
      if (rank == 0)      { v0 = p0[idx]; v1 = p1[idx]; v2 = p2[idx]; v3 = p3[idx]; }
      else if (rank == 1) { v1 = p1[idx]; v2 = p2[idx]; v3 = p3[idx]; v0 = p0[idx]; }
      else if (rank == 2) { v2 = p2[idx]; v3 = p3[idx]; v0 = p0[idx]; v1 = p1[idx]; }
      else                { v3 = p3[idx]; v0 = p0[idx]; v1 = p1[idx]; v2 = p2[idx]; }
      auto add4 = [](uint32_t a, uint32_t b, uint32_t c, uint32_t d) -> float2 {
        const float2 fa = __half22float2(*reinterpret_cast<const __half2*>(&a));
        const float2 fb = __half22float2(*reinterpret_cast<const __half2*>(&b));
        const float2 fc = __half22float2(*reinterpret_cast<const __half2*>(&c));
        const float2 fd = __half22float2(*reinterpret_cast<const __half2*>(&d));
        return make_float2(((fa.x + fb.x) + fc.x) + fd.x, ((fa.y + fb.y) + fc.y) + fd.y);
      };
      const float2 r0 = add4(v0.x, v1.x, v2.x, v3.x);
      const float2 r1 = add4(v0.y, v1.y, v2.y, v3.y);
      const float2 r2 = add4(v0.z, v1.z, v2.z, v3.z);
      const float2 r3 = add4(v0.w, v1.w, v2.w, v3.w);
      d4[idx * 2 + 0] = make_float4(r0.x, r0.y, r1.x, r1.y);
      d4[idx * 2 + 1] = make_float4(r2.x, r2.y, r3.x, r3.y);
    }
    return;
  }
  const int64_t n4 = n >> 2;
  for (int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x; idx < n4;
       idx += static_cast<int64_t>(gridDim.x) * blockDim.x) {
    float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
#pragma unroll
    for (int p = 0; p < 8; ++p) {
      if (p < world) {
        const uint2 raw = reinterpret_cast<const uint2*>(peers.ptr[p])[idx];
        const float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&raw.x));
        const float2 f1 = __half22float2(*reinterpret_cast<const __half2*>(&raw.y));
        s0 += f0.x; s1 += f0.y; s2 += f1.x; s3 += f1.y;
      }
    }
    reinterpret_cast<float4*>(dst)[idx] = make_float4(s0, s1, s2, s3);
  }
  const int64_t tail = n4 << 2;
  for (int64_t i = tail + static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < n;
       i += static_cast<int64_t>(gridDim.x) * blockDim.x) {
    float s = 0.0f;
#pragma unroll
    for (int p = 0; p < 8; ++p) {
      if (p < world) s += __half2float(static_cast<const __half*>(peers.ptr[p])[i]);
    }
    dst[i] = s;
  }
}

// 1-Root FP16 P2P reduce + round-back: bcast_f16 may alias peers.ptr[p2p_root], so do NOT mark __restrict__.
// Each thread reads all peers at its own index `idx` before writing `bcast_f16[idx]` and `dst_f32[idx]`.
__global__ void __launch_bounds__(256) m5_p2p_allreduce_f16_root_kernel(
    PeerPtrs8 peers, int world, float* __restrict__ dst_f32, __half* bcast_f16, int64_t n) {
  const int64_t n4 = n >> 2;
  for (int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x; idx < n4;
       idx += static_cast<int64_t>(gridDim.x) * blockDim.x) {
    float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
#pragma unroll
    for (int p = 0; p < 8; ++p) {
      if (p < world) {
        const uint2 raw = reinterpret_cast<const uint2*>(peers.ptr[p])[idx];
        const float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&raw.x));
        const float2 f1 = __half22float2(*reinterpret_cast<const __half2*>(&raw.y));
        s0 += f0.x; s1 += f0.y; s2 += f1.x; s3 += f1.y;
      }
    }
    const __half2 h0 = __floats2half2_rn(s0, s1);
    const __half2 h1 = __floats2half2_rn(s2, s3);
    reinterpret_cast<uint2*>(bcast_f16)[idx] = make_uint2(
        *reinterpret_cast<const uint32_t*>(&h0), *reinterpret_cast<const uint32_t*>(&h1));
    const float2 q0 = __half22float2(h0);
    const float2 q1 = __half22float2(h1);
    reinterpret_cast<float4*>(dst_f32)[idx] = make_float4(0.0f + q0.x, 0.0f + q0.y, 0.0f + q1.x, 0.0f + q1.y);
  }
  const int64_t tail = n4 << 2;
  for (int64_t i = tail + static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < n;
       i += static_cast<int64_t>(gridDim.x) * blockDim.x) {
    float s = 0.0f;
#pragma unroll
    for (int p = 0; p < 8; ++p) {
      if (p < world) s += __half2float(static_cast<const __half*>(peers.ptr[p])[i]);
    }
    const __half h = __float2half_rn(s);
    bcast_f16[i] = h;
    dst_f32[i] = 0.0f + __half2float(h);
  }
}

__global__ void __launch_bounds__(256) m5_p2p_allreduce_f32_kernel(
    PeerPtrs8 peers, int rank, int world, float* __restrict__ dst, int64_t n) {
  if (world == 4 && (n & 3) == 0) {
    const int64_t n4 = n >> 2;
    const float4* p0 = reinterpret_cast<const float4*>(peers.ptr[0]);
    const float4* p1 = reinterpret_cast<const float4*>(peers.ptr[1]);
    const float4* p2 = reinterpret_cast<const float4*>(peers.ptr[2]);
    const float4* p3 = reinterpret_cast<const float4*>(peers.ptr[3]);
    float4* d4 = reinterpret_cast<float4*>(dst);
    for (int64_t idx = static_cast<int64_t>(blockIdx.x) * 256 + threadIdx.x; idx < n4;
         idx += static_cast<int64_t>(gridDim.x) * 256) {
      float4 v0, v1, v2, v3;
      if (rank == 0)      { v0 = p0[idx]; v1 = p1[idx]; v2 = p2[idx]; v3 = p3[idx]; }
      else if (rank == 1) { v1 = p1[idx]; v2 = p2[idx]; v3 = p3[idx]; v0 = p0[idx]; }
      else if (rank == 2) { v2 = p2[idx]; v3 = p3[idx]; v0 = p0[idx]; v1 = p1[idx]; }
      else                { v3 = p3[idx]; v0 = p0[idx]; v1 = p1[idx]; v2 = p2[idx]; }
      d4[idx] = make_float4(((v0.x + v1.x) + v2.x) + v3.x,
                            ((v0.y + v1.y) + v2.y) + v3.y,
                            ((v0.z + v1.z) + v2.z) + v3.z,
                            ((v0.w + v1.w) + v2.w) + v3.w);
    }
    return;
  }
  const int64_t n4 = n >> 2;
  for (int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x; idx < n4;
       idx += static_cast<int64_t>(gridDim.x) * blockDim.x) {
    float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
#pragma unroll
    for (int p = 0; p < 8; ++p) {
      if (p < world) {
        const float4 v = reinterpret_cast<const float4*>(peers.ptr[p])[idx];
        s0 += v.x; s1 += v.y; s2 += v.z; s3 += v.w;
      }
    }
    reinterpret_cast<float4*>(dst)[idx] = make_float4(s0, s1, s2, s3);
  }
  const int64_t tail = n4 << 2;
  for (int64_t i = tail + static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < n;
       i += static_cast<int64_t>(gridDim.x) * blockDim.x) {
    float s = 0.0f;
#pragma unroll
    for (int p = 0; p < 8; ++p) {
      if (p < world) s += static_cast<const float*>(peers.ptr[p])[i];
    }
    dst[i] = s;
  }
}

__global__ void __launch_bounds__(64) m5_apply_logit_penalties_kernel(
    float* __restrict__ logits, int R, int V_local, int v0,
    const M5PenaltyDesc* __restrict__ descs) {
  const int r = static_cast<int>(blockIdx.x);
  const int t = static_cast<int>(threadIdx.x);
  if (r >= R) return;
  const M5PenaltyDesc& d = descs[r];
  if (t >= d.n) return;
  const int32_t gid = d.ids[t];
  const int32_t loc = gid - v0;
  if (loc < 0 || loc >= V_local) return;
  float* p = logits + static_cast<int64_t>(r) * V_local + loc;
  float v = *p;
  if (!isfinite(v)) return;
  const float rep_p = (isfinite(d.repeat_penalty) && d.repeat_penalty > 0.0f) ? d.repeat_penalty : 1.0f;
  v = (v > 0.0f) ? (v / rep_p) : (v * rep_p);
  v -= static_cast<float>(d.cnts[t]) * d.frequency_penalty + d.presence_penalty;
  *p = v;
}

__global__ void __launch_bounds__(256) m5_argmax_kernel(
    const float* __restrict__ logits, int R, int V_local, int v0,
    const uint32_t* __restrict__ mask_words, int mask_stride_words,
    float* __restrict__ max_val_out, int32_t* __restrict__ argmax_out) {
  __shared__ float sv[8];
  __shared__ int32_t si[8];
  const int r = static_cast<int>(blockIdx.x);
  if (r >= R) return;
  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const float* row = logits + static_cast<int64_t>(r) * V_local;
  const uint32_t* mrow = mask_words ? (mask_words + static_cast<int64_t>(r) * mask_stride_words) : nullptr;

  float bv = -FLT_MAX;
  int32_t bi = V_local;
  for (int i = tid; i < V_local; i += 256) {
    if (!m5_tok_allowed(mrow, v0 + i)) continue;
    const float v = __ldg(row + i);
    if (isfinite(v) && (bi >= V_local || v > bv || (v == bv && i < bi))) {
      bv = v;
      bi = i;
    }
  }
#pragma unroll
  for (int m = 16; m > 0; m >>= 1) {
    const float ov = __shfl_xor_sync(0xffffffffu, bv, m);
    const int32_t oi = __shfl_xor_sync(0xffffffffu, bi, m);
    if (oi < V_local && (bi >= V_local || ov > bv || (ov == bv && oi < bi))) {
      bv = ov;
      bi = oi;
    }
  }
  if (lane == 0) {
    sv[warp] = bv;
    si[warp] = bi;
  }
  __syncthreads();
  if (tid == 0) {
    float fv = -FLT_MAX;
    int32_t fi = V_local;
    for (int w = 0; w < 8; ++w) {
      if (si[w] < V_local && (fi >= V_local || sv[w] > fv || (sv[w] == fv && si[w] < fi))) {
        fv = sv[w];
        fi = si[w];
      }
    }
    max_val_out[r] = fv;
    argmax_out[r] = (fi < V_local) ? (v0 + fi) : -1;
  }
}

// Exact deterministic local Top-K (1 <= K_req <= 128) over local vocab shard [v0, v0 + V_local).
// Uses 3-pass 11-11-10 radix histogram in 8 KB SMEM (matches spec::truncate_softmax tie-break & finiteness).
__global__ void __launch_bounds__(256) m5_logits_topk_kernel(
    const float* __restrict__ logits, int R, int V_local, int v0, int K_req,
    const uint32_t* __restrict__ mask_words, int mask_stride_words,
    float* __restrict__ topk_vals_out, int32_t* __restrict__ topk_ids_out,
    int32_t* __restrict__ topk_cnt_out) {
  __shared__ uint32_t hist[2048];
  __shared__ uint32_t sh_warp_sum[8];
  __shared__ uint32_t sh_b1, sh_b2, sh_b3, sh_thresh;
  __shared__ int sh_rem, sh_total_valid, sh_out_cnt, sh_eq_cnt;
  __shared__ int sh_warp_cnt[8];

  const int r = static_cast<int>(blockIdx.x);
  if (r >= R) return;
  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;

  const float* row = logits + static_cast<int64_t>(r) * V_local;
  const uint32_t* mrow = mask_words ? (mask_words + static_cast<int64_t>(r) * mask_stride_words) : nullptr;
  float* out_v = topk_vals_out + static_cast<int64_t>(r) * K_req;
  int32_t* out_i = topk_ids_out + static_cast<int64_t>(r) * K_req;

  for (int i = tid; i < 2048; i += 256) hist[i] = 0u;
  __syncthreads();
  uint32_t my_valid = 0u;
  for (int i = tid; i < V_local; i += 256) {
    if (!m5_tok_allowed(mrow, v0 + i)) continue;
    const float v = __ldg(row + i);
    if (isfinite(v)) {
      ++my_valid;
      atomicAdd(&hist[float_to_ordered_u32(v) >> 21], 1u);
    }
  }
  uint32_t wv = my_valid;
#pragma unroll
  for (int m = 16; m > 0; m >>= 1) wv += __shfl_xor_sync(0xffffffffu, wv, m);
  if (lane == 0) sh_warp_sum[warp] = wv;
  __syncthreads();
  if (tid == 0) {
    uint32_t tot = 0u;
    for (int w = 0; w < 8; ++w) tot += sh_warp_sum[w];
    sh_total_valid = static_cast<int>(tot);
    sh_out_cnt = 0;
    sh_eq_cnt = 0;
  }
  __syncthreads();

  const int total_valid = sh_total_valid;
  if (total_valid <= 0) {
    if (tid == 0) topk_cnt_out[r] = 0;
    return;
  }
  if (total_valid <= K_req) {
    for (int base = 0; base < V_local; base += 256) {
      const int i = base + tid;
      float v = 0.0f;
      bool ok = false;
      if (i < V_local && m5_tok_allowed(mrow, v0 + i)) {
        v = __ldg(row + i);
        ok = isfinite(v);
      }
      if (!__syncthreads_or(ok ? 1 : 0)) continue;
      const unsigned mask = __ballot_sync(0xffffffffu, ok);
      if (lane == 0) sh_warp_cnt[warp] = __popc(mask);
      __syncthreads();
      int w_off = 0;
      for (int w = 0; w < warp; ++w) w_off += sh_warp_cnt[w];
      const int dst = sh_out_cnt + w_off + __popc(mask & ((1u << lane) - 1u));
      if (ok && dst < K_req) {
        out_v[dst] = v;
        out_i[dst] = v0 + i;
      }
      __syncthreads();
      if (tid == 0) {
        int chunk_c = 0;
        for (int w = 0; w < 8; ++w) chunk_c += sh_warp_cnt[w];
        sh_out_cnt += chunk_c;
      }
      __syncthreads();
    }
    if (tid == 0) topk_cnt_out[r] = sh_out_cnt;
    return;
  }

  m5_hist_find_bin_desc(hist, 2048, K_req, tid, warp, lane, sh_warp_sum, sh_b1, sh_rem);
  const uint32_t b1 = sh_b1;

  for (int i = tid; i < 2048; i += 256) hist[i] = 0u;
  __syncthreads();
  for (int i = tid; i < V_local; i += 256) {
    if (!m5_tok_allowed(mrow, v0 + i)) continue;
    const float v = __ldg(row + i);
    if (isfinite(v)) {
      const uint32_t k = float_to_ordered_u32(v);
      if ((k >> 21) == b1) atomicAdd(&hist[(k >> 10) & 2047u], 1u);
    }
  }
  __syncthreads();
  m5_hist_find_bin_desc(hist, 2048, sh_rem, tid, warp, lane, sh_warp_sum, sh_b2, sh_rem);
  const uint32_t b12 = (b1 << 11) | sh_b2;

  for (int i = tid; i < 1024; i += 256) hist[i] = 0u;
  __syncthreads();
  for (int i = tid; i < V_local; i += 256) {
    if (!m5_tok_allowed(mrow, v0 + i)) continue;
    const float v = __ldg(row + i);
    if (isfinite(v)) {
      const uint32_t k = float_to_ordered_u32(v);
      if ((k >> 10) == b12) atomicAdd(&hist[k & 1023u], 1u);
    }
  }
  __syncthreads();
  m5_hist_find_bin_desc(hist, 1024, sh_rem, tid, warp, lane, sh_warp_sum, sh_b3, sh_rem);
  if (tid == 0) {
    sh_thresh = (b12 << 10) | sh_b3;
    sh_out_cnt = 0;
    sh_eq_cnt = 0;
  }
  __syncthreads();

  const uint32_t thresh = sh_thresh;
  const int need_eq = sh_rem;

  for (int base = 0; base < V_local; base += 256) {
    const int i = base + tid;
    float v = 0.0f;
    bool gt = false;
    if (i < V_local && m5_tok_allowed(mrow, v0 + i)) {
      v = __ldg(row + i);
      gt = isfinite(v) && (float_to_ordered_u32(v) > thresh);
    }
    if (!__syncthreads_or(gt ? 1 : 0)) continue;
    const unsigned mask = __ballot_sync(0xffffffffu, gt);
    if (lane == 0) sh_warp_cnt[warp] = __popc(mask);
    __syncthreads();
    int w_off = 0;
    for (int w = 0; w < warp; ++w) w_off += sh_warp_cnt[w];
    const int dst = sh_out_cnt + w_off + __popc(mask & ((1u << lane) - 1u));
    if (gt && dst < K_req) {
      out_v[dst] = v;
      out_i[dst] = v0 + i;
    }
    __syncthreads();
    if (tid == 0) {
      int chunk_c = 0;
      for (int w = 0; w < 8; ++w) chunk_c += sh_warp_cnt[w];
      sh_out_cnt += chunk_c;
    }
    __syncthreads();
  }

  for (int base = 0; base < V_local; base += 256) {
    if (sh_eq_cnt >= need_eq) break;
    const int i = base + tid;
    float v = 0.0f;
    bool eq = false;
    if (i < V_local && m5_tok_allowed(mrow, v0 + i)) {
      v = __ldg(row + i);
      eq = isfinite(v) && (float_to_ordered_u32(v) == thresh);
    }
    if (!__syncthreads_or(eq ? 1 : 0)) continue;
    const unsigned mask = __ballot_sync(0xffffffffu, eq);
    if (lane == 0) sh_warp_cnt[warp] = __popc(mask);
    __syncthreads();
    int w_off = 0;
    for (int w = 0; w < warp; ++w) w_off += sh_warp_cnt[w];
    const int eq_idx = sh_eq_cnt + w_off + __popc(mask & ((1u << lane) - 1u));
    if (eq && eq_idx < need_eq) {
      const int dst = sh_out_cnt + eq_idx;
      if (dst < K_req) {
        out_v[dst] = v;
        out_i[dst] = v0 + i;
      }
    }
    __syncthreads();
    if (tid == 0) {
      int chunk_c = 0;
      for (int w = 0; w < 8; ++w) chunk_c += sh_warp_cnt[w];
      sh_eq_cnt += chunk_c;
    }
    __syncthreads();
  }
  if (tid == 0) topk_cnt_out[r] = min(K_req, sh_out_cnt + min(need_eq, sh_eq_cnt));
}

__global__ void __launch_bounds__(256) m5_stream_trace_kernel(
    const float* __restrict__ streams, int D, float* __restrict__ out7) {
  __shared__ float sm[32];
  const int tid = static_cast<int>(threadIdx.x);
  for (int s = 0; s < 3; ++s) {
    const float* p = streams + static_cast<int64_t>(s) * D;
    float ss = 0.0f;
    for (int i = tid; i < D; i += 256) ss = fmaf(p[i], p[i], ss);
    const float tot = m5_block_sum(ss, sm);
    if (tid == 0) out7[s] = sqrtf(tot);
  }
  if (tid < 4) out7[3 + tid] = streams[tid];
}

}  // namespace

// ---- Public Host Launchers ----

void cublas_init(CublasCtx& ctx, int dev, cudaStream_t s) {
  if (ctx.tried) return;
  ctx.tried = true;
  ctx.dev = dev;
  bool api_ok = false;
  {
    std::lock_guard<std::mutex> lk(g_cb_mu);
    api_ok = g_cb_api.load();
  }
  if (!api_ok) return;
  if (cudaSetDevice(dev) != cudaSuccess) return;
  if (g_cb_api.create_fn(&ctx.handle) != 0 || !ctx.handle) return;
  g_cb_api.set_stream_fn(ctx.handle, s);
  if (g_cb_api.set_math_fn) g_cb_api.set_math_fn(ctx.handle, M5CublasApi::MATH_TC);
  if (g_cb_api.set_ws_fn) {
    constexpr size_t kWsBytes = 16ULL << 20;
    if (cudaMalloc(&ctx.ws, kWsBytes) == cudaSuccess) {
      g_cb_api.set_ws_fn(ctx.handle, ctx.ws, kWsBytes);
    } else {
      (void)cudaGetLastError();
      ctx.ws = nullptr;
    }
  }
  ctx.usable = true;
}

void cublas_destroy(CublasCtx& ctx) {
  if (!ctx.tried) return;
  (void)cudaSetDevice(ctx.dev);
  if (ctx.handle && g_cb_api.destroy_fn) g_cb_api.destroy_fn(ctx.handle);
  if (ctx.ws) cudaFree(ctx.ws);
  if (ctx.w_f16) cudaFree(ctx.w_f16);
  if (ctx.x_f16) cudaFree(ctx.x_f16);
  ctx = {};
}

static bool is_supported_m5_linear_type(uint32_t w_type) {
  return w_type == static_cast<uint32_t>(GgmlType::Q8_0) ||
         w_type == static_cast<uint32_t>(GgmlType::F16) ||
         w_type == static_cast<uint32_t>(GgmlType::BF16) ||
         w_type == static_cast<uint32_t>(GgmlType::F32);
}

static void require_m5_linear_type(uint32_t w_type) {
  if (!is_supported_m5_linear_type(w_type)) {
    fail("mistral5: unsupported linear weight type {} ({})", ggml_type_name(w_type), w_type);
  }
}

static bool try_cublas_linear(CublasCtx* cb, uint32_t w_type, const void* W, const float* X, float* Y,
                              int R, int M, int K, int ld_x, int ld_y, bool add_to_y, cudaStream_t s) {
  if (!cb || !cb->usable || R < 16 || (K & 31) != 0) return false;
  cudaStreamCaptureStatus cap_st = cudaStreamCaptureStatusNone;
  const bool is_capturing = (cudaStreamIsCapturing(s, &cap_st) == cudaSuccess &&
                             cap_st != cudaStreamCaptureStatusNone);
  // Exact native FP32 cuBLAS SGEMM for F32 weights (e.g. MoE gate_inp router [512, 3072]).
  if (w_type == static_cast<uint32_t>(GgmlType::F32)) {
    if (is_capturing && cb->ws == nullptr) return false;
    g_cb_api.set_stream_fn(cb->handle, s);
    const float alpha = 1.0f;
    const float beta = add_to_y ? 1.0f : 0.0f;
    const int st = g_cb_api.gemm_ex_fn(
        cb->handle, M5CublasApi::OP_T, M5CublasApi::OP_N,
        M, R, K, &alpha,
        W, M5CublasApi::R_32F, K,
        X, M5CublasApi::R_32F, ld_x,
        &beta,
        Y, M5CublasApi::R_32F, ld_y,
        M5CublasApi::COMPUTE_32F, -1 /* CUBLAS_GEMM_DEFAULT */);
    return st == 0;
  }
  // Never capture resizable 16-bit dequant scratch (w_f16/x_f16) into a CUDA graph (prevents UAF on prefill resize).
  if (is_capturing) return false;
  if (w_type != static_cast<uint32_t>(GgmlType::Q8_0) &&
      w_type != static_cast<uint32_t>(GgmlType::BF16) &&
      w_type != static_cast<uint32_t>(GgmlType::F16)) {
    return false;
  }

  const size_t need_x = static_cast<size_t>(R) * static_cast<size_t>(K);
  if (!cb->x_f16 || cb->x_cap < need_x) {
    if (cb->x_f16) cudaFree(cb->x_f16);
    cb->x_f16 = nullptr;
    cb->x_cap = 0;
    if (cudaMalloc(&cb->x_f16, need_x * sizeof(__half)) != cudaSuccess) {
      (void)cudaGetLastError();
      return false;
    }
    cb->x_cap = need_x;
  }

  g_cb_api.set_stream_fn(cb->handle, s);
  const float alpha = 1.0f;
  const float beta = add_to_y ? 1.0f : 0.0f;
  const size_t total_x4 = static_cast<size_t>(R) * (K >> 2);
  const int gx = static_cast<int>(std::min<size_t>((total_x4 + 255) >> 8, 65535));

  // Native Ampere BF16 Tensor Core GEMM (ZERO weight dequantization, ZERO FP16 range overflow!).
  if (w_type == static_cast<uint32_t>(GgmlType::BF16)) {
    __nv_bfloat16* x_bf16 = reinterpret_cast<__nv_bfloat16*>(cb->x_f16);
    m5_x_f32_to_bf16_kernel<<<gx, 256, 0, s>>>(X, R, K, ld_x, x_bf16);
    const int st = g_cb_api.gemm_ex_fn(
        cb->handle, M5CublasApi::OP_T, M5CublasApi::OP_N,
        M, R, K, &alpha,
        W, M5CublasApi::R_16BF, K,
        x_bf16, M5CublasApi::R_16BF, K,
        &beta,
        Y, M5CublasApi::R_32F, ld_y,
        M5CublasApi::COMPUTE_32F, M5CublasApi::GEMM_DEFAULT_TC);
    return st == 0;
  }

  // Native FP16 direct GEMM (no weight staging needed!).
  if (w_type == static_cast<uint32_t>(GgmlType::F16)) {
    m5_x_f32_to_f16_kernel<<<gx, 256, 0, s>>>(X, R, K, ld_x, cb->x_f16);
    const int st = g_cb_api.gemm_ex_fn(
        cb->handle, M5CublasApi::OP_T, M5CublasApi::OP_N,
        M, R, K, &alpha,
        W, M5CublasApi::R_16F, K,
        cb->x_f16, M5CublasApi::R_16F, K,
        &beta,
        Y, M5CublasApi::R_32F, ld_y,
        M5CublasApi::COMPUTE_32F, M5CublasApi::GEMM_DEFAULT_TC);
    return st == 0;
  }

  // Q8_0: M-tiled FP16 dequant + cuBLAS Tensor Core GEMM.
  constexpr int kMTile = 4608;
  const int tile_m = std::min(M, kMTile);
  const size_t need_w = static_cast<size_t>(tile_m) * static_cast<size_t>(K);
  if (!cb->w_f16 || cb->w_cap < need_w) {
    if (cb->w_f16) cudaFree(cb->w_f16);
    cb->w_f16 = nullptr;
    cb->w_cap = 0;
    if (cudaMalloc(&cb->w_f16, need_w * sizeof(__half)) != cudaSuccess) {
      (void)cudaGetLastError();
      return false;
    }
    cb->w_cap = need_w;
  }

  m5_x_f32_to_f16_kernel<<<gx, 256, 0, s>>>(X, R, K, ld_x, cb->x_f16);
  for (int m0 = 0; m0 < M; m0 += kMTile) {
    const int mb = std::min(kMTile, M - m0);
    const int64_t blks = static_cast<int64_t>(mb) * (K >> 5);
    const int gw = static_cast<int>(std::min<int64_t>((blks + 255) >> 8, 65535));
    m5_deq_q8_0_to_f16_kernel<<<gw, 256, 0, s>>>(static_cast<const uint8_t*>(W), m0, mb, K, cb->w_f16);
    const int st = g_cb_api.gemm_ex_fn(
        cb->handle, M5CublasApi::OP_T, M5CublasApi::OP_N,
        mb, R, K, &alpha,
        cb->w_f16, M5CublasApi::R_16F, K,
        cb->x_f16, M5CublasApi::R_16F, K,
        &beta,
        Y + m0, M5CublasApi::R_32F, ld_y,
        M5CublasApi::COMPUTE_32F, M5CublasApi::GEMM_DEFAULT_TC);
    if (st != 0) return false;
  }
  return true;
}

template <int R_BLK>
static void launch_gemv_q8_0_dp4a_r(const uint8_t* W, const M5Q8Act32* Xq,
                                    float* Y1, int ld_y1, float* Y2, int ld_y2, int split_m,
                                    int R, int M, int K, bool add_to_y, bool fixed_ks, cudaStream_t s) {
  const int gy = (R + R_BLK - 1) / R_BLK;
  const int nblk1 = (M + 7) >> 3;
  const int nb = K >> 5;
  if (fixed_ks) {
    m5_gemv_q8_0_dp4a_kernel<R_BLK, 1><<<dim3(static_cast<unsigned>(nblk1), static_cast<unsigned>(gy)), 256, 0, s>>>(
        W, Xq, Y1, ld_y1, Y2, ld_y2, split_m, R, M, K, add_to_y);
    return;
  }
  if (nblk1 * gy < 32 && nb >= 64) {
    const int gx = M;  // KS=8 -> RG=1
    m5_gemv_q8_0_dp4a_kernel<R_BLK, 8><<<dim3(static_cast<unsigned>(gx), static_cast<unsigned>(gy)), 256, 0, s>>>(
        W, Xq, Y1, ld_y1, Y2, ld_y2, split_m, R, M, K, add_to_y);
  } else if (nblk1 * gy < 96 && nb >= 32) {
    const int gx = (M + 1) >> 1;  // KS=4 -> RG=2
    m5_gemv_q8_0_dp4a_kernel<R_BLK, 4><<<dim3(static_cast<unsigned>(gx), static_cast<unsigned>(gy)), 256, 0, s>>>(
        W, Xq, Y1, ld_y1, Y2, ld_y2, split_m, R, M, K, add_to_y);
  } else {
    m5_gemv_q8_0_dp4a_kernel<R_BLK, 1><<<dim3(static_cast<unsigned>(nblk1), static_cast<unsigned>(gy)), 256, 0, s>>>(
        W, Xq, Y1, ld_y1, Y2, ld_y2, split_m, R, M, K, add_to_y);
  }
}

template <int T, int R_BLK>
static void launch_gemv_float_r(const void* W, const float* X,
                                float* Y1, int ld_y1, float* Y2, int ld_y2, int split_m,
                                int R, int M, int K, int ld_x, bool add_to_y, bool fixed_ks, cudaStream_t s) {
  const int gy = (R + R_BLK - 1) / R_BLK;
  const int nblk1 = (M + 7) >> 3;
  const int k_vec = (T == 0) ? (K >> 2)
                             : (((K & 7) == 0 && (reinterpret_cast<uintptr_t>(W) & 15u) == 0) ? (K >> 3) : (K >> 2));
  if (fixed_ks) {
    m5_gemv_float_kernel<T, R_BLK, 1><<<dim3(static_cast<unsigned>(nblk1), static_cast<unsigned>(gy)), 256, 0, s>>>(
        W, X, Y1, ld_y1, Y2, ld_y2, split_m, R, M, K, ld_x, add_to_y);
    return;
  }
  if (nblk1 * gy < 20 && k_vec >= 256) {
    const int gx = M;  // KS=8 -> RG=1 (saturates SMs on tiny M: fused alpha+beta, idx_proj)
    m5_gemv_float_kernel<T, R_BLK, 8><<<dim3(static_cast<unsigned>(gx), static_cast<unsigned>(gy)), 256, 0, s>>>(
        W, X, Y1, ld_y1, Y2, ld_y2, split_m, R, M, K, ld_x, add_to_y);
  } else if (nblk1 * gy < 96 && k_vec >= 128) {
    const int gx = (M + 1) >> 1;  // KS=4 -> RG=2 (saturates SMs on gate_inp [512, 3072])
    m5_gemv_float_kernel<T, R_BLK, 4><<<dim3(static_cast<unsigned>(gx), static_cast<unsigned>(gy)), 256, 0, s>>>(
        W, X, Y1, ld_y1, Y2, ld_y2, split_m, R, M, K, ld_x, add_to_y);
  } else {
    m5_gemv_float_kernel<T, R_BLK, 1><<<dim3(static_cast<unsigned>(nblk1), static_cast<unsigned>(gy)), 256, 0, s>>>(
        W, X, Y1, ld_y1, Y2, ld_y2, split_m, R, M, K, ld_x, add_to_y);
  }
}

template <int T>
static void launch_gemv_float_t(const void* W, const float* X,
                                float* Y1, int ld_y1, float* Y2, int ld_y2, int split_m,
                                int R, int M, int K, int ld_x, bool add_to_y, bool fixed_ks, cudaStream_t s) {
  if (R == 1) {
    launch_gemv_float_r<T, 1>(W, X, Y1, ld_y1, Y2, ld_y2, split_m, R, M, K, ld_x, add_to_y, fixed_ks, s);
  } else if (R == 2) {
    launch_gemv_float_r<T, 2>(W, X, Y1, ld_y1, Y2, ld_y2, split_m, R, M, K, ld_x, add_to_y, fixed_ks, s);
  } else {
    launch_gemv_float_r<T, 4>(W, X, Y1, ld_y1, Y2, ld_y2, split_m, R, M, K, ld_x, add_to_y, fixed_ks, s);
  }
}

static size_t m5_row_bytes_for_type(uint32_t w_type, int K) {
  if (w_type == static_cast<uint32_t>(GgmlType::Q8_0)) {
    return static_cast<size_t>(K >> 5) * 34ULL;
  }
  if (w_type == static_cast<uint32_t>(GgmlType::F32)) {
    return static_cast<size_t>(K) * 4ULL;
  }
  if (w_type == static_cast<uint32_t>(GgmlType::F16) ||
      w_type == static_cast<uint32_t>(GgmlType::BF16)) {
    return static_cast<size_t>(K) * 2ULL;
  }
  fail("mistral5: unsupported linear weight type {} ({})", ggml_type_name(w_type), w_type);
}

static bool m5_use_q8_imma() {
  static const bool enabled = []() {
    const char* env = std::getenv("VX_M5_Q8_IMMA");
    if (!env || !*env) return true;
    return std::atoi(env) != 0;
  }();
  return enabled;
}

static void m5_q8_imma_quant_x(const float* X, int R, int K, int ld_x, void* q8_x_scratch,
                               int32_t*& out_x_qs, float*& out_x_sc, cudaStream_t s) {
  out_x_qs = static_cast<int32_t*>(q8_x_scratch);
  out_x_sc = reinterpret_cast<float*>(out_x_qs + static_cast<size_t>(R) * static_cast<size_t>(K >> 2));
  const int64_t total_b = static_cast<int64_t>(R) * static_cast<int64_t>(K >> 5);
  const int g = static_cast<int>((total_b + 7) >> 3);
  m5_q8_imma_quant_x_kernel<<<g, 256, 0, s>>>(X, ld_x, R, K, out_x_qs, out_x_sc);
}

static void m5_q8_imma_gemm(const void* W, const int32_t* x_qs, const float* x_sc,
                            float* Y, int R, int M, int K, int ld_y, bool add_to_y, cudaStream_t s) {
  const int64_t row_bytes = static_cast<int64_t>(K >> 5) * 34LL;
  const dim3 grid(static_cast<unsigned>((M + 63) >> 6), static_cast<unsigned>((R + 31) >> 5));
  if (add_to_y) {
    m5_gemm_q8_0_imma_kernel<true><<<grid, 128, 0, s>>>(
        static_cast<const uint8_t*>(W), row_bytes, x_qs, x_sc, M, R, K, Y, ld_y);
  } else {
    m5_gemm_q8_0_imma_kernel<false><<<grid, 128, 0, s>>>(
        static_cast<const uint8_t*>(W), row_bytes, x_qs, x_sc, M, R, K, Y, ld_y);
  }
}

void launch_m5_linear(CublasCtx* cb, uint32_t w_type, const void* W, const float* X, float* Y,
                      int R, int M, int K, int ld_x, int ld_y, bool add_to_y, bool exact_mode,
                      bool det_mode, void* q8_x_scratch, cudaStream_t s) {
  require_m5_linear_type(w_type);
  if (R <= 0 || M <= 0 || K <= 0) return;
  const bool det = exact_mode || det_mode;
  // Ampere native direct Q8_0 x INT8 Tensor Core GEMM (zero FP16 weight dequant, 2x peak TOPS, CUDA-Graph safe!).
  if (!det && R >= 16 && w_type == static_cast<uint32_t>(GgmlType::Q8_0) && (K & 31) == 0 &&
      q8_x_scratch != nullptr && (reinterpret_cast<uintptr_t>(W) & 1u) == 0 && m5_use_q8_imma()) {
    int32_t* x_qs = nullptr;
    float* x_sc = nullptr;
    m5_q8_imma_quant_x(X, R, K, ld_x, q8_x_scratch, x_qs, x_sc, s);
    m5_q8_imma_gemm(W, x_qs, x_sc, Y, R, M, K, ld_y, add_to_y, s);
    return;
  }
  if (!det && R >= 16 && try_cublas_linear(cb, w_type, W, X, Y, R, M, K, ld_x, ld_y, add_to_y, s)) {
    return;
  }
  if (w_type == static_cast<uint32_t>(GgmlType::Q8_0)) {
    if (exact_mode || q8_x_scratch == nullptr) {
      const int gx = (M + 3) >> 2;
      const dim3 grid(static_cast<unsigned>(gx), static_cast<unsigned>(R));
      m5_gemv_q8_0_f32_kernel<<<grid, 128, 0, s>>>(
          static_cast<const uint8_t*>(W), X, Y, ld_y, nullptr, 0, M, R, M, K, ld_x, add_to_y);
    } else {
      M5Q8Act32* xq = static_cast<M5Q8Act32*>(q8_x_scratch);
      const int total_blks = R * (K >> 5);
      m5_quant_x_q8_kernel<<<(total_blks + 3) >> 2, 128, 0, s>>>(X, R, K, ld_x, xq);
      const uint8_t* W8 = static_cast<const uint8_t*>(W);
      if (R == 1) {
        launch_gemv_q8_0_dp4a_r<1>(W8, xq, Y, ld_y, nullptr, 0, M, R, M, K, add_to_y, det, s);
      } else if (R == 2) {
        launch_gemv_q8_0_dp4a_r<2>(W8, xq, Y, ld_y, nullptr, 0, M, R, M, K, add_to_y, det, s);
      } else {
        launch_gemv_q8_0_dp4a_r<4>(W8, xq, Y, ld_y, nullptr, 0, M, R, M, K, add_to_y, det, s);
      }
    }
    return;
  }
  if (w_type == static_cast<uint32_t>(GgmlType::F32)) {
    launch_gemv_float_t<0>(W, X, Y, ld_y, nullptr, 0, M, R, M, K, ld_x, add_to_y, det, s);
  } else if (w_type == static_cast<uint32_t>(GgmlType::F16)) {
    launch_gemv_float_t<1>(W, X, Y, ld_y, nullptr, 0, M, R, M, K, ld_x, add_to_y, det, s);
  } else if (w_type == static_cast<uint32_t>(GgmlType::BF16)) {
    launch_gemv_float_t<30>(W, X, Y, ld_y, nullptr, 0, M, R, M, K, ld_x, add_to_y, det, s);
  } else {
    fail("mistral5: unsupported linear weight type {} ({})", ggml_type_name(w_type), w_type);
  }
}

void launch_m5_linear_split2(CublasCtx* cb, uint32_t w_type, const void* W, const float* X,
                             float* Y1, int ld_y1, float* Y2, int ld_y2,
                             int R, int split_m, int M, int K, int ld_x,
                             bool exact_mode, bool det_mode, void* q8_x_scratch, cudaStream_t s) {
  require_m5_linear_type(w_type);
  if (R <= 0 || M <= 0 || K <= 0) return;
  const bool det = exact_mode || det_mode;
  const int m2 = M - split_m;
  if (!det && R >= 16) {
    const uint8_t* W2 = static_cast<const uint8_t*>(W) + static_cast<size_t>(split_m) * m5_row_bytes_for_type(w_type, K);
    if (w_type == static_cast<uint32_t>(GgmlType::Q8_0) && (K & 31) == 0 &&
        q8_x_scratch != nullptr && (reinterpret_cast<uintptr_t>(W) & 1u) == 0 && m5_use_q8_imma()) {
      int32_t* x_qs = nullptr;
      float* x_sc = nullptr;
      m5_q8_imma_quant_x(X, R, K, ld_x, q8_x_scratch, x_qs, x_sc, s);
      if (split_m > 0) m5_q8_imma_gemm(W, x_qs, x_sc, Y1, R, split_m, K, ld_y1, false, s);
      if (m2 > 0) m5_q8_imma_gemm(W2, x_qs, x_sc, Y2, R, m2, K, ld_y2, false, s);
      return;
    }
    launch_m5_linear(cb, w_type, W, X, Y1, R, split_m, K, ld_x, ld_y1, false, exact_mode, det, q8_x_scratch, s);
    launch_m5_linear(cb, w_type, W2, X, Y2, R, m2, K, ld_x, ld_y2, false, exact_mode, det, q8_x_scratch, s);
    return;
  }
  if (w_type == static_cast<uint32_t>(GgmlType::Q8_0)) {
    if (exact_mode || q8_x_scratch == nullptr) {
      const int gx = (M + 3) >> 2;
      const dim3 grid(static_cast<unsigned>(gx), static_cast<unsigned>(R));
      m5_gemv_q8_0_f32_kernel<<<grid, 128, 0, s>>>(
          static_cast<const uint8_t*>(W), X, Y1, ld_y1, Y2, ld_y2, split_m, R, M, K, ld_x, false);
    } else {
      M5Q8Act32* xq = static_cast<M5Q8Act32*>(q8_x_scratch);
      const int total_blks = R * (K >> 5);
      m5_quant_x_q8_kernel<<<(total_blks + 3) >> 2, 128, 0, s>>>(X, R, K, ld_x, xq);
      const uint8_t* W8 = static_cast<const uint8_t*>(W);
      if (R == 1) {
        launch_gemv_q8_0_dp4a_r<1>(W8, xq, Y1, ld_y1, Y2, ld_y2, split_m, R, M, K, false, det, s);
      } else if (R == 2) {
        launch_gemv_q8_0_dp4a_r<2>(W8, xq, Y1, ld_y1, Y2, ld_y2, split_m, R, M, K, false, det, s);
      } else {
        launch_gemv_q8_0_dp4a_r<4>(W8, xq, Y1, ld_y1, Y2, ld_y2, split_m, R, M, K, false, det, s);
      }
    }
    return;
  }
  if (w_type == static_cast<uint32_t>(GgmlType::F32)) {
    launch_gemv_float_t<0>(W, X, Y1, ld_y1, Y2, ld_y2, split_m, R, M, K, ld_x, false, det, s);
    return;
  }
  if (w_type == static_cast<uint32_t>(GgmlType::F16)) {
    launch_gemv_float_t<1>(W, X, Y1, ld_y1, Y2, ld_y2, split_m, R, M, K, ld_x, false, det, s);
    return;
  }
  if (w_type == static_cast<uint32_t>(GgmlType::BF16)) {
    launch_gemv_float_t<30>(W, X, Y1, ld_y1, Y2, ld_y2, split_m, R, M, K, ld_x, false, det, s);
    return;
  }
  fail("mistral5: unsupported linear weight type {} ({})", ggml_type_name(w_type), w_type);
}

bool launch_m5_lm_head_q8_0_argmax(const void* W, const float* X, int R, int V_local, int v0, int K,
                                   bool exact_mode, void* q8_x_scratch,
                                   float* blk_val_scratch, int32_t* blk_idx_scratch,
                                   float* max_val_out, int32_t* argmax_out, cudaStream_t s,
                                   const uint32_t* mask_words, int mask_stride_words) {
  if (R <= 0 || R > 16 || V_local <= 0 || (K & 31) != 0) return false;
  const int n_ctas = std::min((V_local + 7) >> 3, 1024);
  const uint8_t* W8 = static_cast<const uint8_t*>(W);
  const bool has_mask = (mask_words != nullptr && mask_stride_words > 0);
  if (!exact_mode && q8_x_scratch != nullptr) {
    M5Q8Act32* xq = static_cast<M5Q8Act32*>(q8_x_scratch);
    const int total_blks = R * (K >> 5);
    m5_quant_x_q8_kernel<<<(total_blks + 3) >> 2, 128, 0, s>>>(X, R, K, K, xq);
    if (R == 1) {
      if (has_mask) {
        m5_lm_head_q8_0_dp4a_argmax_stage1_kernel<1, true><<<dim3(static_cast<unsigned>(n_ctas), 1), 256, 0, s>>>(
            W8, xq, R, V_local, v0, K, mask_words, mask_stride_words, blk_val_scratch, blk_idx_scratch);
      } else {
        m5_lm_head_q8_0_dp4a_argmax_stage1_kernel<1, false><<<dim3(static_cast<unsigned>(n_ctas), 1), 256, 0, s>>>(
            W8, xq, R, V_local, v0, K, nullptr, 0, blk_val_scratch, blk_idx_scratch);
      }
    } else if (R == 2) {
      if (has_mask) {
        m5_lm_head_q8_0_dp4a_argmax_stage1_kernel<2, true><<<dim3(static_cast<unsigned>(n_ctas), 1), 256, 0, s>>>(
            W8, xq, R, V_local, v0, K, mask_words, mask_stride_words, blk_val_scratch, blk_idx_scratch);
      } else {
        m5_lm_head_q8_0_dp4a_argmax_stage1_kernel<2, false><<<dim3(static_cast<unsigned>(n_ctas), 1), 256, 0, s>>>(
            W8, xq, R, V_local, v0, K, nullptr, 0, blk_val_scratch, blk_idx_scratch);
      }
    } else {
      const int gy = (R + 3) >> 2;
      if (has_mask) {
        m5_lm_head_q8_0_dp4a_argmax_stage1_kernel<4, true><<<dim3(static_cast<unsigned>(n_ctas), static_cast<unsigned>(gy)), 256, 0, s>>>(
            W8, xq, R, V_local, v0, K, mask_words, mask_stride_words, blk_val_scratch, blk_idx_scratch);
      } else {
        m5_lm_head_q8_0_dp4a_argmax_stage1_kernel<4, false><<<dim3(static_cast<unsigned>(n_ctas), static_cast<unsigned>(gy)), 256, 0, s>>>(
            W8, xq, R, V_local, v0, K, nullptr, 0, blk_val_scratch, blk_idx_scratch);
      }
    }
  } else {
    if (R == 1) {
      if (has_mask) {
        m5_lm_head_q8_0_f32_argmax_stage1_kernel<1, true><<<dim3(static_cast<unsigned>(n_ctas), 1), 256, 0, s>>>(
            W8, X, R, V_local, v0, K, mask_words, mask_stride_words, blk_val_scratch, blk_idx_scratch);
      } else {
        m5_lm_head_q8_0_f32_argmax_stage1_kernel<1, false><<<dim3(static_cast<unsigned>(n_ctas), 1), 256, 0, s>>>(
            W8, X, R, V_local, v0, K, nullptr, 0, blk_val_scratch, blk_idx_scratch);
      }
    } else if (R == 2) {
      if (has_mask) {
        m5_lm_head_q8_0_f32_argmax_stage1_kernel<2, true><<<dim3(static_cast<unsigned>(n_ctas), 1), 256, 0, s>>>(
            W8, X, R, V_local, v0, K, mask_words, mask_stride_words, blk_val_scratch, blk_idx_scratch);
      } else {
        m5_lm_head_q8_0_f32_argmax_stage1_kernel<2, false><<<dim3(static_cast<unsigned>(n_ctas), 1), 256, 0, s>>>(
            W8, X, R, V_local, v0, K, nullptr, 0, blk_val_scratch, blk_idx_scratch);
      }
    } else {
      const int gy = (R + 3) >> 2;
      if (has_mask) {
        m5_lm_head_q8_0_f32_argmax_stage1_kernel<4, true><<<dim3(static_cast<unsigned>(n_ctas), static_cast<unsigned>(gy)), 256, 0, s>>>(
            W8, X, R, V_local, v0, K, mask_words, mask_stride_words, blk_val_scratch, blk_idx_scratch);
      } else {
        m5_lm_head_q8_0_f32_argmax_stage1_kernel<4, false><<<dim3(static_cast<unsigned>(n_ctas), static_cast<unsigned>(gy)), 256, 0, s>>>(
            W8, X, R, V_local, v0, K, nullptr, 0, blk_val_scratch, blk_idx_scratch);
      }
    }
  }
  m5_argmax_pairs_stage2_kernel<<<R, 256, 0, s>>>(blk_val_scratch, blk_idx_scratch, R, n_ctas, max_val_out, argmax_out);
  return true;
}

void launch_m5_init_streams(const float* emb, float* streams, int R, int D, cudaStream_t s) {
  const int D4 = D >> 2;
  const dim3 grid(static_cast<unsigned>((D4 + 255) >> 8), static_cast<unsigned>(R));
  m5_init_streams_kernel<<<grid, 256, 0, s>>>(emb, streams, R, D);
}

void launch_m5_wide_res_read_rmsnorm(const float* streams, float r0, float r1, float r2,
                                     const float* norm_w, float eps, float* out, int R, int D,
                                     cudaStream_t s) {
  m5_wide_res_read_rmsnorm_kernel<<<R, 256, 0, s>>>(streams, r0, r1, r2, norm_w, eps, out, R, D);
}

void launch_m5_wide_res_dual_read_rmsnorm(const float* streams,
                                          float r0_a, float r1_a, float r2_a, const float* nw_a,
                                          float r0_b, float r1_b, float r2_b, const float* nw_b,
                                          float eps, float* out_a, float* out_b, int R, int D,
                                          cudaStream_t s) {
  m5_wide_res_dual_read_rmsnorm_kernel<<<R, 256, 0, s>>>(
      streams, r0_a, r1_a, r2_a, nw_a, r0_b, r1_b, r2_b, nw_b, eps, out_a, out_b, R, D);
}

void launch_m5_wide_res_write(float* streams, float ret0, float ret1, float ret2,
                              float wr0, float wr1, float wr2,
                              const float* u1, const float* u2, int R, int D, cudaStream_t s) {
  const int D4 = D >> 2;
  const dim3 grid(static_cast<unsigned>((D4 + 255) >> 8), static_cast<unsigned>(R));
  m5_wide_res_write_kernel<<<grid, 256, 0, s>>>(streams, ret0, ret1, ret2, wr0, wr1, wr2, u1, u2, R, D);
}

void launch_m5_wide_res_write_read_rmsnorm(float* streams,
                                           float ret0, float ret1, float ret2,
                                           float wr0, float wr1, float wr2,
                                           const float* u1, const float* u2,
                                           float r0, float r1, float r2, const float* norm_w,
                                           float eps, float* out, int R, int D, cudaStream_t s) {
  m5_wide_res_write_read_rmsnorm_kernel<<<R, 256, 0, s>>>(
      streams, ret0, ret1, ret2, wr0, wr1, wr2, u1, u2, r0, r1, r2, norm_w, eps, out, R, D);
}

void launch_m5_wide_res_write_dual_read_rmsnorm(float* streams,
                                                float ret0, float ret1, float ret2,
                                                float wr0, float wr1, float wr2,
                                                const float* u1, const float* u2,
                                                float r0_a, float r1_a, float r2_a, const float* nw_a,
                                                float r0_b, float r1_b, float r2_b, const float* nw_b,
                                                float eps, float* out_a, float* out_b, int R, int D,
                                                cudaStream_t s) {
  m5_wide_res_write_dual_read_rmsnorm_kernel<<<R, 256, 0, s>>>(
      streams, ret0, ret1, ret2, wr0, wr1, wr2, u1, u2,
      r0_a, r1_a, r2_a, nw_a, r0_b, r1_b, r2_b, nw_b, eps, out_a, out_b, R, D);
}

void launch_m5_rmsnorm(const float* x, const float* norm_w, float eps, float* out, int R, int D,
                       cudaStream_t s) {
  m5_rmsnorm_kernel<<<R, 256, 0, s>>>(x, norm_w, eps, out, R, D);
}

void launch_m5_rmsnorm_concat2(const float* a, const float* nw_a, const float* b, const float* nw_b,
                               float eps, float* out_2d, int R, int D, cudaStream_t s) {
  m5_rmsnorm_concat2_kernel<<<R, 256, 0, s>>>(a, nw_a, b, nw_b, eps, out_2d, R, D);
}

void launch_m5_layernorm(const float* x, const float* w, const float* b, float eps, float* out,
                         int R, int D, cudaStream_t s) {
  m5_layernorm_kernel<<<R, 256, 0, s>>>(x, w, b, eps, out, R, D);
}

void launch_m5_clamped_relu2_inplace(float* x, int64_t n, float clamp_c, cudaStream_t s) {
  if (n <= 0) return;
  const int64_t n4 = (n + 3) >> 2;
  const int g = static_cast<int>(std::min<int64_t>((n4 + 255) >> 8, 65535));
  m5_clamped_relu2_kernel<<<g, 256, 0, s>>>(x, n, clamp_c);
}

void launch_m5_clamped_relu2_counted(float* h, int n_cells_max, int K, float clamp_c, cudaStream_t s,
                                     const int* d_counts) {
  if (n_cells_max <= 0 || K <= 0) return;
  const int64_t n4 = (static_cast<int64_t>(n_cells_max) * static_cast<int64_t>(K)) >> 2;
  const int g = static_cast<int>(std::min<int64_t>((n4 + 255) >> 8, 65535));
  m5_clamped_relu2_counted_kernel<<<g, 256, 0, s>>>(h, n_cells_max, K, clamp_c, d_counts);
}

void launch_m5_add2(float* dst, const float* a, const float* b, const float* c_opt, int64_t n,
                    cudaStream_t s) {
  if (n <= 0) return;
  const int64_t n4 = (n + 3) >> 2;
  const int g = static_cast<int>(std::min<int64_t>((n4 + 255) >> 8, 65535));
  m5_add2_kernel<<<g, 256, 0, s>>>(dst, a, b, c_opt, n);
}

void launch_m5_gdp_conv_decode(const float* qkv_in, const float* conv_w, float* conv_state_pool,
                               const int32_t* slot_ids, int n_gdp_layers, int gdp_l,
                               int R, int conv_C, float* qkv_out, cudaStream_t s) {
  const dim3 grid(static_cast<unsigned>((conv_C + 255) >> 8), static_cast<unsigned>(R));
  m5_gdp_conv_decode_kernel<<<grid, 256, 0, s>>>(
      qkv_in, conv_w, conv_state_pool, slot_ids, n_gdp_layers, gdp_l, R, conv_C, qkv_out);
}

void launch_m5_gdp_conv_verify(const float* qkv_in, const float* conv_w,
                               const float* conv_state_pool, float* conv_ver_pool,
                               const int32_t* chain_slots, const int32_t* chain_offs,
                               const int32_t* chain_lens, int n_chains, int max_chain_len,
                               int n_gdp_layers, int gdp_l, int conv_C, float* qkv_out,
                               cudaStream_t s) {
  const dim3 grid(static_cast<unsigned>((conv_C + 255) >> 8), static_cast<unsigned>(n_chains));
  m5_gdp_conv_verify_kernel<<<grid, 256, 0, s>>>(
      qkv_in, conv_w, conv_state_pool, conv_ver_pool, chain_slots, chain_offs, chain_lens,
      n_chains, max_chain_len, n_gdp_layers, gdp_l, conv_C, qkv_out);
}

void launch_m5_gdp_conv_prefill(const float* qkv_in, const float* conv_w, float* conv_state_slot,
                                int T, int conv_C, float* qkv_out, cudaStream_t s) {
  if (T <= 0 || conv_C <= 0) return;
  const int gx = (conv_C + 255) >> 8;
  const int gy = (T + 7) >> 3;
  m5_gdp_conv_prefill_par_kernel<<<dim3(static_cast<unsigned>(gx), static_cast<unsigned>(gy)), 256, 0, s>>>(
      qkv_in, conv_w, conv_state_slot, T, conv_C, qkv_out);
  m5_gdp_conv_save_state_kernel<<<gx, 256, 0, s>>>(qkv_in, conv_state_slot, T, conv_C);
}

void launch_m5_gdp_chain_fused(const float* qkv_conv, const float* z_in,
                               const float* a_in, const float* b_in,
                               const float* ssm_a, const float* dt_bias, const float* ssm_norm,
                               float rms_eps, float decay_min, int H_l,
                               float* S_live_pool, float* S_ver_pool,
                               const int32_t* chain_slots, const int32_t* chain_offs,
                               const int32_t* chain_lens, int n_chains, int max_chain_len,
                               int n_gdp_layers, int gdp_l, bool write_live,
                               float* u_out, cudaStream_t s, int R_total) {
  if (R_total > 0) {
    // 48-CTA Dv-split kernel wins on BOTH R=1 Decode (+0.14 ms) and R=4 Verify (+0.60 ms) across Ampere SMs!
    const dim3 grid(static_cast<unsigned>(H_l), 8u, static_cast<unsigned>(n_chains));
    m5_gdp_chain_dvsplit_kernel<<<grid, 256, 0, s>>>(
        qkv_conv, z_in, a_in, b_in, ssm_a, dt_bias, decay_min, H_l,
        S_live_pool, S_ver_pool, chain_slots, chain_offs, chain_lens, n_chains, max_chain_len,
        n_gdp_layers, gdp_l, write_live, u_out);
    const int norm_blocks = (R_total * H_l + 7) >> 3;
    m5_gdp_rms_norm_kernel<<<norm_blocks, 256, 0, s>>>(u_out, ssm_norm, rms_eps, R_total, H_l);
    return;
  }
  // Single-launch fused kernel avoids 32 extra rms_norm launches on R=1 Decode!
  const dim3 grid(static_cast<unsigned>(H_l), static_cast<unsigned>(n_chains));
  m5_gdp_chain_fused_kernel<<<grid, 256, 0, s>>>(
      qkv_conv, z_in, a_in, b_in, ssm_a, dt_bias, ssm_norm, rms_eps, decay_min, H_l,
      S_live_pool, S_ver_pool, chain_slots, chain_offs, chain_lens, n_chains, max_chain_len,
      n_gdp_layers, gdp_l, write_live, u_out);
}

size_t m5_gdp_wy_workspace_floats(int T, int H_l) {
  const int n_chunks = (T + kWyM - 1) / kWyM;
  return static_cast<size_t>(std::max(1, n_chunks)) * static_cast<size_t>(std::max(1, H_l)) * kWyChunkFloats;
}

void launch_m5_gdp_prefill_wy(const float* qkv_conv, const float* z_in,
                              const float* a_in, const float* b_in,
                              const float* ssm_a, const float* dt_bias, const float* ssm_norm,
                              float rms_eps, float decay_min, int T, int H_l,
                              float* S_live_slot, float* workspace, float* u_out, cudaStream_t s) {
  if (T <= 0 || H_l <= 0) return;
  const int n_chunks = (T + kWyM - 1) / kWyM;
  const dim3 prep_grid(static_cast<unsigned>(n_chunks), static_cast<unsigned>(H_l));
  m5_gdp_wy_prep_kernel<<<prep_grid, 256, 0, s>>>(
      qkv_conv, a_in, b_in, ssm_a, dt_bias, decay_min, T, H_l, n_chunks, workspace);
  const dim3 sweep_grid(static_cast<unsigned>(H_l), 8u);
  m5_gdp_wy_sweep_dvsplit_kernel<<<sweep_grid, 256, 0, s>>>(
      workspace, z_in, T, H_l, n_chunks, S_live_slot, u_out);
  const int norm_blocks = (T * H_l + 7) >> 3;
  m5_gdp_rms_norm_kernel<<<norm_blocks, 256, 0, s>>>(u_out, ssm_norm, rms_eps, T, H_l);
}

void launch_m5_kv_append(const float* k_in, const float* v_in, const float* k_idx_in,
                         void* kv_k_pool, void* kv_v_pool, void* idx_k_pool,
                         const int32_t* slot_ids, const int32_t* pos_ids,
                         int R, int max_ctx, int n_kv_layers, int kv_l,
                         KvMode kv_mode, cudaStream_t s,
                         void* kv_k_scale_pool, void* kv_v_scale_pool) {
  if (R <= 0) return;
  const int k_fmt = m5_kv_k_fmt(kv_mode);
  const int v_fmt = m5_kv_v_fmt(kv_mode);
  const bool idx_is_f32 = (kv_mode == KvMode::F32);
  if ((k_fmt >= 2 && kv_k_scale_pool == nullptr) || (v_fmt >= 2 && kv_v_scale_pool == nullptr)) {
    fail("mistral5: launch_m5_kv_append missing scale pool for kv_mode={}", kv_mode_name(kv_mode));
  }
  m5_kv_append_kernel<<<R, 256, 0, s>>>(
      k_in, v_in, k_idx_in, kv_k_pool, kv_v_pool, idx_k_pool, kv_k_scale_pool, kv_v_scale_pool,
      slot_ids, pos_ids, R, max_ctx, n_kv_layers, kv_l, k_fmt, v_fmt, idx_is_f32);
}

void launch_m5_dsa_topk(const float* q_idx, const float* w_idx, const void* idx_k_pool,
                        const int32_t* slot_ids, const int32_t* pos_ids,
                        int R, int max_ctx, int n_kv_layers, int kv_l,
                        int idx_H, int idx_D, int topk, bool idx_is_f32,
                        float* scores_scratch, int32_t* idx_out, cudaStream_t s,
                        bool det_mode, bool single_slot_prefill, int max_kv_len) {
  if (idx_H < 1 || idx_H > 8 || idx_D != 128) {
    fail("mistral5: unsupported DSA indexer shape idx_H={} idx_D={} (supported: idx_H in [1..8], idx_D == 128)",
         idx_H, idx_D);
  }
  if (R <= 0) return;
  if (!det_mode && single_slot_prefill && !idx_is_f32 && idx_H == 4 && idx_D == 128 && R >= 32) {
    const int q_blks = (R + 15) >> 4;
    const int k_splits = (max_kv_len >= 12288) ? 4 : ((max_kv_len >= 4096) ? 2 : 1);
    const dim3 sgrid(static_cast<unsigned>(q_blks), static_cast<unsigned>(k_splits));
    m5_dsa_score_prefill_tc_kernel<<<sgrid, 256, 0, s>>>(
        q_idx, w_idx, static_cast<const __half*>(idx_k_pool), slot_ids, pos_ids,
        R, max_ctx, n_kv_layers, kv_l, topk, k_splits, scores_scratch);
    m5_dsa_radix_select_kernel<<<R, 256, 0, s>>>(pos_ids, R, max_ctx, topk, scores_scratch, idx_out);
    return;
  }
  m5_dsa_topk_kernel<<<R, 256, 0, s>>>(
      q_idx, w_idx, idx_k_pool, slot_ids, pos_ids, R, max_ctx, n_kv_layers, kv_l,
      idx_H, idx_D, topk, idx_is_f32, scores_scratch, idx_out);
}

void launch_m5_mqa_decode(const float* q_in, const void* kv_k_pool, const void* kv_v_pool,
                          const int32_t* slot_ids, const int32_t* pos_ids,
                          const int32_t* sparse_idx, int topk,
                          int R, int Q_l, int max_ctx, int n_kv_layers, int kv_l,
                          int max_kv_len, KvMode kv_mode,
                          float* split_scratch, float* attn_out, cudaStream_t s,
                          int fixed_splits,
                          const void* kv_k_scale_pool, const void* kv_v_scale_pool) {
  if (Q_l > 32) {
    fail("mistral5: unsupported local MQA head count Q_l={} (max 32)", Q_l);
  }
  if (R <= 0 || Q_l <= 0) return;
  const int k_fmt = m5_kv_k_fmt(kv_mode);
  const int v_fmt = m5_kv_v_fmt(kv_mode);
  if ((k_fmt >= 2 && kv_k_scale_pool == nullptr) || (v_fmt >= 2 && kv_v_scale_pool == nullptr)) {
    fail("mistral5: launch_m5_mqa_decode missing scale pool for kv_mode={}", kv_mode_name(kv_mode));
  }
  const int eff_max = (sparse_idx && max_kv_len > topk) ? topk : max_kv_len;
  const int n_splits = (fixed_splits > 0) ? std::clamp(fixed_splits, 1, 16)
                                          : std::clamp((eff_max + 255) / 256, 1, 16);
  const dim3 sp_grid(static_cast<unsigned>(n_splits), static_cast<unsigned>(R));
  m5_mqa_decode_split_kernel<<<sp_grid, Q_l * 32, 0, s>>>(
      q_in, kv_k_pool, kv_v_pool, kv_k_scale_pool, kv_v_scale_pool, slot_ids, pos_ids, sparse_idx, topk,
      R, Q_l, max_ctx, n_kv_layers, kv_l, n_splits, k_fmt, v_fmt, split_scratch);
  const dim3 rd_grid(static_cast<unsigned>(Q_l), static_cast<unsigned>(R));
  m5_mqa_decode_reduce_kernel<<<rd_grid, 256, 0, s>>>(split_scratch, R, Q_l, n_splits, attn_out);
}

void launch_m5_mqa_prefill(const float* q_in, const void* kv_k_slot, const void* kv_v_slot,
                           const int32_t* sparse_idx, int topk,
                           int T, int pos0, int Q_l, KvMode kv_mode,
                           float* attn_out, cudaStream_t s,
                           const void* kv_k_scale_slot, const void* kv_v_scale_slot) {
  if (Q_l > 32) {
    fail("mistral5: unsupported local MQA head count Q_l={} (max 32)", Q_l);
  }
  if (T <= 0 || Q_l <= 0) return;
  const int k_fmt = m5_kv_k_fmt(kv_mode);
  const int v_fmt = m5_kv_v_fmt(kv_mode);
  if ((k_fmt >= 2 && kv_k_scale_slot == nullptr) || (v_fmt >= 2 && kv_v_scale_slot == nullptr)) {
    fail("mistral5: launch_m5_mqa_prefill missing scale slot for kv_mode={}", kv_mode_name(kv_mode));
  }
  if (sparse_idx == nullptr && Q_l <= 8) {
    const int q_tile = (Q_l <= 4) ? 4 : 2;
    const int n_blk = (T + q_tile - 1) / q_tile;
    if (kv_mode == KvMode::F16) {
      m5_mqa_prefill_dense_f16_kernel<<<n_blk, q_tile * Q_l * 32, 0, s>>>(
          q_in, static_cast<const __half*>(kv_k_slot), static_cast<const __half*>(kv_v_slot),
          T, pos0, Q_l, q_tile, attn_out);
      return;
    }
    m5_mqa_prefill_dense_multi_kernel<<<n_blk, q_tile * Q_l * 32, 0, s>>>(
        q_in, kv_k_slot, kv_v_slot, kv_k_scale_slot, kv_v_scale_slot, T, pos0, Q_l, q_tile, k_fmt, v_fmt, attn_out);
    return;
  }
  if (kv_mode == KvMode::F16 && Q_l <= 4) {
    m5_mqa_prefill_sparse_f16_kernel<<<T, 2 * Q_l * 32, 0, s>>>(
        q_in, static_cast<const __half*>(kv_k_slot), static_cast<const __half*>(kv_v_slot),
        sparse_idx, topk, T, pos0, Q_l, attn_out);
    return;
  }
  m5_mqa_prefill_kernel<<<T, Q_l * 32, 0, s>>>(
      q_in, kv_k_slot, kv_v_slot, kv_k_scale_slot, kv_v_scale_slot, sparse_idx, topk, T, pos0, Q_l, k_fmt, v_fmt,
      attn_out);
}

void launch_m5_router_topk(const float* router_logits, const float* exp_bias,
                           int R, int n_exp, int K_top, bool bias_in_logits,
                           bool weights_norm, float routed_scale,
                           int32_t* top_ids, float* top_w, cudaStream_t s) {
  if (n_exp < 1 || n_exp > 1024 || K_top < 1 || K_top > n_exp) {
    fail("mistral5: unsupported MoE router shape n_exp={} K_top={} (supported: n_exp in [1..1024], 1 <= K_top <= n_exp)",
         n_exp, K_top);
  }
  if (R <= 0) return;
  m5_router_topk_kernel<<<R, 256, 0, s>>>(
      router_logits, exp_bias, R, n_exp, K_top, bias_in_logits, weights_norm, routed_scale, top_ids, top_w);
}

void launch_m5_moe_bucket_resident(const int32_t* top_ids, const float* top_w,
                                   int R, int K_top, int e0, int E_l,
                                   const uint8_t* d_up_slab, size_t up_exp_bytes,
                                   const uint8_t* d_down_slab, size_t down_exp_bytes,
                                   uint64_t* d_ptrs_up, uint64_t* d_ptrs_down,
                                   int32_t* d_starts, int32_t* d_cell_row, float* d_cell_w,
                                   int32_t* d_counts, cudaStream_t s) {
  if (E_l > 512) {
    fail("mistral5: unsupported local expert count E_l={} (max 512)", E_l);
  }
  if (R <= 0 || E_l <= 0) return;
  m5_moe_bucket_resident_kernel<<<1, 256, 0, s>>>(
      top_ids, top_w, R, K_top, e0, E_l,
      static_cast<uint64_t>(reinterpret_cast<uintptr_t>(d_up_slab)), up_exp_bytes,
      static_cast<uint64_t>(reinterpret_cast<uintptr_t>(d_down_slab)), down_exp_bytes,
      d_ptrs_up, d_ptrs_down, d_starts, d_cell_row, d_cell_w, d_counts);
}

void launch_m5_router_topk_bucket_resident(const float* router_logits, const float* exp_bias,
                                           int R, int n_exp, int K_top, bool bias_in_logits,
                                           bool weights_norm, float routed_scale,
                                           int e0, int E_l, int D_lat,
                                           const uint8_t* d_up_slab, size_t up_exp_bytes,
                                           const uint8_t* d_down_slab, size_t down_exp_bytes,
                                           int32_t* top_ids, float* top_w,
                                           uint64_t* d_ptrs_up, uint64_t* d_ptrs_down,
                                           int32_t* d_starts, int32_t* d_cell_row, float* d_cell_w,
                                           int32_t* d_counts, float* d_ar_buf_zero, cudaStream_t s) {
  if (n_exp < 1 || n_exp > 1024 || K_top < 1 || K_top > n_exp || E_l > 512) {
    fail("mistral5: unsupported MoE resident bucket shape n_exp={} K_top={} E_l={}", n_exp, K_top, E_l);
  }
  if (R <= 0 || E_l <= 0) return;
  if (R <= 8 && n_exp <= 512 && K_top <= 32 && (D_lat & 3) == 0) {
    m5_router_topk_bucket_resident_small_kernel<<<1, 256, 0, s>>>(
        router_logits, exp_bias, R, n_exp, K_top, bias_in_logits, weights_norm, routed_scale,
        e0, E_l, D_lat,
        static_cast<uint64_t>(reinterpret_cast<uintptr_t>(d_up_slab)), up_exp_bytes,
        static_cast<uint64_t>(reinterpret_cast<uintptr_t>(d_down_slab)), down_exp_bytes,
        top_ids, top_w, d_ptrs_up, d_ptrs_down, d_starts, d_cell_row, d_cell_w, d_counts, d_ar_buf_zero);
    return;
  }
  launch_m5_router_topk(router_logits, exp_bias, R, n_exp, K_top, bias_in_logits, weights_norm, routed_scale,
                        top_ids, top_w, s);
  launch_m5_moe_bucket_resident(top_ids, top_w, R, K_top, e0, E_l, d_up_slab, up_exp_bytes, d_down_slab,
                                down_exp_bytes, d_ptrs_up, d_ptrs_down, d_starts, d_cell_row, d_cell_w, d_counts, s);
  if (d_ar_buf_zero != nullptr) {
    (void)cudaMemsetAsync(d_ar_buf_zero, 0, static_cast<size_t>(R) * static_cast<size_t>(D_lat) * sizeof(float), s);
  }
}

void launch_m5_moe_fitq_quant_act(const float* x, FitqAct128* dst, int n_rows, int K, cudaStream_t s) {
  vx::mistral5::fitq::launch_m5_fitq_quant_act128(x, dst, n_rows, K, s);
}

void launch_m5_moe_fitq_relu2_quant_act(const float* h, FitqAct128* dst, int n_cells, int K,
                                        float clamp_c, cudaStream_t s, const int* d_counts) {
  vx::mistral5::fitq::launch_m5_fitq_relu2_quant_act128(h, dst, n_cells, K, clamp_c, s, d_counts);
}

void launch_m5_moe_fitq_rot_f32(const float* x, float* dst_rot, int n_rows, int K,
                                bool apply_relu2, float clamp_c, cudaStream_t s,
                                const int* d_counts) {
  vx::mistral5::fitq::launch_m5_fitq_rot_f32(x, dst_rot, n_rows, K, apply_relu2, clamp_c, s, d_counts);
}

void launch_m5_moe_fitq_up(int ftype, int ng_max, int K, int M, bool exact_mode,
                           const uint64_t* ptr_up, const int* starts, const int* cell_row,
                           const void* act_in, float* h_out, cudaStream_t s,
                           const int* d_counts, bool decode_fast) {
  if (exact_mode) {
    vx::mistral5::fitq::launch_m5_fitq_exact<false, false>(
        ftype, ng_max, K, M, s, ptr_up, starts, cell_row, nullptr,
        static_cast<const float*>(act_in), h_out, d_counts);
  } else {
    vx::mistral5::fitq::launch_m5_fitq_fast<false, false>(
        ftype, ng_max, K, M, s, ptr_up, starts, cell_row, nullptr,
        static_cast<const FitqAct128*>(act_in), h_out, d_counts, decode_fast);
  }
}

void launch_m5_moe_fitq_down(int ftype, int ng_max, int K, int M, bool exact_mode, bool atomic_out,
                             const uint64_t* ptr_down, const int* starts,
                             const int* cell_row, const float* cell_w,
                             const void* act_in, float* z_out, cudaStream_t s,
                             const int* d_counts, bool decode_fast) {
  if (exact_mode) {
    if (atomic_out) {
      vx::mistral5::fitq::launch_m5_fitq_exact<true, true>(
          ftype, ng_max, K, M, s, ptr_down, starts, cell_row, cell_w,
          static_cast<const float*>(act_in), z_out, d_counts);
    } else {
      vx::mistral5::fitq::launch_m5_fitq_exact<true, false>(
          ftype, ng_max, K, M, s, ptr_down, starts, cell_row, cell_w,
          static_cast<const float*>(act_in), z_out, d_counts);
    }
  } else {
    if (atomic_out) {
      vx::mistral5::fitq::launch_m5_fitq_fast<true, true>(
          ftype, ng_max, K, M, s, ptr_down, starts, cell_row, cell_w,
          static_cast<const FitqAct128*>(act_in), z_out, d_counts, decode_fast);
    } else {
      vx::mistral5::fitq::launch_m5_fitq_fast<true, false>(
          ftype, ng_max, K, M, s, ptr_down, starts, cell_row, cell_w,
          static_cast<const FitqAct128*>(act_in), z_out, d_counts, decode_fast);
    }
  }
}

void launch_m5_moe_q8_quant_act(const float* x, void* dst_q8, int n_rows_max, int K,
                                bool apply_relu2, float clamp_c, cudaStream_t s,
                                const int* d_counts) {
  if (n_rows_max <= 0 || K <= 0 || !dst_q8) return;
  const int total_blks = n_rows_max * (K >> 5);
  m5_quant_x_q8_counted_kernel<<<(total_blks + 3) >> 2, 128, 0, s>>>(
      x, n_rows_max, K, apply_relu2, clamp_c, d_counts, static_cast<M5Q8Act32*>(dst_q8));
}

template <bool IsDown, bool AtomicOut>
static void dispatch_m5_std_moe(uint32_t w_type, int ng_max, int K, int M, bool exact_mode,
                                const uint64_t* ptrs, const int* starts,
                                const int* cell_row, const float* cell_w,
                                const float* x_f32, const void* x_q8, float* out, cudaStream_t s,
                                const int* d_counts) {
  if (ng_max <= 0 || K <= 0 || M <= 0) return;
  const dim3 grid(static_cast<unsigned>((M + 7) >> 3), static_cast<unsigned>(ng_max));
  const M5Q8Act32* q8p = static_cast<const M5Q8Act32*>(x_q8);
  if (w_type == static_cast<uint32_t>(GgmlType::Q8_0)) {
    if (!exact_mode && q8p != nullptr) {
      m5_std_moe_kernel<8, IsDown, AtomicOut, true><<<grid, 256, 0, s>>>(
          ptrs, starts, cell_row, cell_w, x_f32, q8p, out, ng_max, K, M, d_counts);
    } else {
      m5_std_moe_kernel<8, IsDown, AtomicOut, false><<<grid, 256, 0, s>>>(
          ptrs, starts, cell_row, cell_w, x_f32, nullptr, out, ng_max, K, M, d_counts);
    }
    return;
  }
  if (w_type == static_cast<uint32_t>(GgmlType::MXFP4)) {
    if (!exact_mode && q8p != nullptr) {
      m5_std_moe_kernel<39, IsDown, AtomicOut, true><<<grid, 256, 0, s>>>(
          ptrs, starts, cell_row, cell_w, x_f32, q8p, out, ng_max, K, M, d_counts);
    } else {
      m5_std_moe_kernel<39, IsDown, AtomicOut, false><<<grid, 256, 0, s>>>(
          ptrs, starts, cell_row, cell_w, x_f32, nullptr, out, ng_max, K, M, d_counts);
    }
    return;
  }
  if (w_type == static_cast<uint32_t>(GgmlType::BF16)) {
    m5_std_moe_kernel<30, IsDown, AtomicOut, false><<<grid, 256, 0, s>>>(
        ptrs, starts, cell_row, cell_w, x_f32, nullptr, out, ng_max, K, M, d_counts);
    return;
  }
  if (w_type == static_cast<uint32_t>(GgmlType::F16)) {
    m5_std_moe_kernel<1, IsDown, AtomicOut, false><<<grid, 256, 0, s>>>(
        ptrs, starts, cell_row, cell_w, x_f32, nullptr, out, ng_max, K, M, d_counts);
    return;
  }
  if (w_type == static_cast<uint32_t>(GgmlType::F32)) {
    m5_std_moe_kernel<0, IsDown, AtomicOut, false><<<grid, 256, 0, s>>>(
        ptrs, starts, cell_row, cell_w, x_f32, nullptr, out, ng_max, K, M, d_counts);
    return;
  }
  fail("mistral5: unsupported standard routed expert weight type {} ({})", ggml_type_name(w_type), w_type);
}

void launch_m5_moe_std_up(uint32_t w_type, int ng_max, int K, int M, bool exact_mode,
                          const uint64_t* ptr_up, const int* starts, const int* cell_row,
                          const float* x_f32, const void* x_q8, float* h_out, cudaStream_t s,
                          const int* d_counts) {
  dispatch_m5_std_moe<false, false>(w_type, ng_max, K, M, exact_mode, ptr_up, starts, cell_row, nullptr,
                                    x_f32, x_q8, h_out, s, d_counts);
}

void launch_m5_moe_std_down(uint32_t w_type, int ng_max, int K, int M, bool exact_mode, bool atomic_out,
                            const uint64_t* ptr_down, const int* starts,
                            const int* cell_row, const float* cell_w,
                            const float* h_f32, const void* h_q8, float* z_out, cudaStream_t s,
                            const int* d_counts) {
  if (atomic_out) {
    dispatch_m5_std_moe<true, true>(w_type, ng_max, K, M, exact_mode, ptr_down, starts, cell_row, cell_w,
                                    h_f32, h_q8, z_out, s, d_counts);
  } else {
    dispatch_m5_std_moe<true, false>(w_type, ng_max, K, M, exact_mode, ptr_down, starts, cell_row, cell_w,
                                     h_f32, h_q8, z_out, s, d_counts);
  }
}

void launch_m5_moe_reduce_cells(const float* cell_out, const int* cell_row, int n_cells,
                                int R, int D_lat, float* z_out, cudaStream_t s,
                                const int* d_counts) {
  if ((d_counts == nullptr && n_cells <= 0) || R <= 0) return;
  const dim3 grid(static_cast<unsigned>((D_lat + 255) >> 8), static_cast<unsigned>(R));
  m5_moe_reduce_cells_kernel<<<grid, 256, 0, s>>>(cell_out, cell_row, n_cells, d_counts, R, D_lat, z_out);
}

void launch_m5_bump_epoch(uint32_t* d_epoch, cudaStream_t s) {
  m5_bump_epoch_kernel<<<1, 32, 0, s>>>(d_epoch);
}

template <bool HALF2, bool FUSED_WR>
static void dispatch_m5_ll8(Ll8Peers8 peers, int rank, int world, bool is_host_ring,
                            const uint32_t* d_epoch, int sync_id, size_t ll8_stride,
                            const float* src_buf, float* dst_buf, float* streams,
                            float ret0, float ret1, float ret2, float wr0, float wr1, float wr2,
                            int R, int D, int64_t n, cudaStream_t s) {
  const int64_t n_pkts = HALF2 ? (n >> 1) : n;
  const int g = static_cast<int>((n_pkts + 255) >> 8);
  if (world == 4) {
    if (is_host_ring) {
      m5_ll8_ar_fixed_kernel<4, true, HALF2, FUSED_WR><<<g, 256, 0, s>>>(
          peers.ptr[0], peers.ptr[1], peers.ptr[2], peers.ptr[3], rank, d_epoch, sync_id, ll8_stride,
          src_buf, dst_buf, streams, ret0, ret1, ret2, wr0, wr1, wr2, R, D, n);
    } else {
      m5_ll8_ar_fixed_kernel<4, false, HALF2, FUSED_WR><<<g, 256, 0, s>>>(
          peers.ptr[0], peers.ptr[1], peers.ptr[2], peers.ptr[3], rank, d_epoch, sync_id, ll8_stride,
          src_buf, dst_buf, streams, ret0, ret1, ret2, wr0, wr1, wr2, R, D, n);
    }
    return;
  }
  if (world == 2) {
    if (is_host_ring) {
      m5_ll8_ar_fixed_kernel<2, true, HALF2, FUSED_WR><<<g, 256, 0, s>>>(
          peers.ptr[0], peers.ptr[1], nullptr, nullptr, rank, d_epoch, sync_id, ll8_stride,
          src_buf, dst_buf, streams, ret0, ret1, ret2, wr0, wr1, wr2, R, D, n);
    } else {
      m5_ll8_ar_fixed_kernel<2, false, HALF2, FUSED_WR><<<g, 256, 0, s>>>(
          peers.ptr[0], peers.ptr[1], nullptr, nullptr, rank, d_epoch, sync_id, ll8_stride,
          src_buf, dst_buf, streams, ret0, ret1, ret2, wr0, wr1, wr2, R, D, n);
    }
    return;
  }
  m5_ll8_ar_generic_kernel<HALF2, FUSED_WR><<<g, 256, 0, s>>>(
      peers, rank, world, is_host_ring, d_epoch, sync_id, ll8_stride,
      src_buf, dst_buf, streams, ret0, ret1, ret2, wr0, wr1, wr2, R, D, n);
}

void launch_m5_ll8_allreduce(Ll8Peers8 peers, int rank, int world, bool is_host_ring,
                             const uint32_t* d_epoch, int sync_id, size_t ll8_stride,
                             float* ar_buf, int64_t n, cudaStream_t s, bool use_f16) {
  if (n <= 0 || world <= 1) return;
  if (use_f16 && ((n & 1) == 0)) {
    dispatch_m5_ll8<true, false>(peers, rank, world, is_host_ring, d_epoch, sync_id, ll8_stride,
                                 ar_buf, ar_buf, nullptr, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0, 0, n, s);
  } else {
    dispatch_m5_ll8<false, false>(peers, rank, world, is_host_ring, d_epoch, sync_id, ll8_stride,
                                  ar_buf, ar_buf, nullptr, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0, 0, n, s);
  }
}

void launch_m5_ll8_allreduce_wide_res_write(Ll8Peers8 peers, int rank, int world, bool is_host_ring,
                                            const uint32_t* d_epoch, int sync_id, size_t ll8_stride,
                                            const float* ar_buf, float* streams,
                                            float ret0, float ret1, float ret2,
                                            float wr0, float wr1, float wr2,
                                            int R, int D, cudaStream_t s, bool use_f16) {
  const int64_t total = static_cast<int64_t>(R) * D;
  if (total <= 0) return;
  if (use_f16 && ((D & 1) == 0)) {
    dispatch_m5_ll8<true, true>(peers, rank, world, is_host_ring, d_epoch, sync_id, ll8_stride,
                                ar_buf, nullptr, streams, ret0, ret1, ret2, wr0, wr1, wr2, R, D, total, s);
  } else {
    dispatch_m5_ll8<false, true>(peers, rank, world, is_host_ring, d_epoch, sync_id, ll8_stride,
                                 ar_buf, nullptr, streams, ret0, ret1, ret2, wr0, wr1, wr2, R, D, total, s);
  }
}

void launch_m5_gather_rows(const float* pool, const int32_t* slot_ids, float* dst, int R, int D, cudaStream_t s) {
  if (R <= 0 || D <= 0) return;
  const dim3 grid(static_cast<unsigned>((D + 255) >> 8), static_cast<unsigned>(R));
  m5_gather_rows_kernel<<<grid, 256, 0, s>>>(pool, slot_ids, dst, R, D);
}

void launch_m5_scatter_rows(const float* src, const int32_t* slot_ids, float* pool, int R, int D, cudaStream_t s) {
  if (R <= 0 || D <= 0) return;
  const dim3 grid(static_cast<unsigned>((D + 255) >> 8), static_cast<unsigned>(R));
  m5_scatter_rows_kernel<<<grid, 256, 0, s>>>(src, slot_ids, pool, R, D);
}

void launch_m5_f32_to_f16(const float* src, __half* dst, int64_t n, cudaStream_t s) {
  if (n <= 0) return;
  const int64_t n4 = (n + 3) >> 2;
  const int g = static_cast<int>(std::min<int64_t>((n4 + 255) >> 8, 65535));
  m5_f32_to_f16_kernel<<<g, 256, 0, s>>>(src, dst, n);
}

void launch_m5_p2p_allreduce_f16(PeerPtrs8 peers, int rank, int world, float* dst, int64_t n, cudaStream_t s) {
  if (n <= 0) return;
  const int64_t nv = (world == 4 && (n & 7) == 0) ? (n >> 3) : ((n + 3) >> 2);
  const int g = static_cast<int>(std::min<int64_t>((nv + 255) >> 8, 65535));
  m5_p2p_allreduce_f16_kernel<<<g, 256, 0, s>>>(peers, rank, world, dst, n);
}

void launch_m5_p2p_allreduce_f16_root(PeerPtrs8 peers, int world, float* dst_f32, __half* bcast_f16,
                                      int64_t n, cudaStream_t s) {
  if (n <= 0) return;
  const int64_t n4 = (n + 3) >> 2;
  const int g = static_cast<int>(std::min<int64_t>((n4 + 255) >> 8, 65535));
  m5_p2p_allreduce_f16_root_kernel<<<g, 256, 0, s>>>(peers, world, dst_f32, bcast_f16, n);
}

void launch_m5_p2p_allreduce_f32(PeerPtrs8 peers, int rank, int world, float* dst, int64_t n, cudaStream_t s) {
  if (n <= 0) return;
  const int64_t n4 = (n + 3) >> 2;
  const int g = static_cast<int>(std::min<int64_t>((n4 + 255) >> 8, 65535));
  m5_p2p_allreduce_f32_kernel<<<g, 256, 0, s>>>(peers, rank, world, dst, n);
}

void launch_m5_apply_logit_penalties(float* logits, int R, int V_local, int v0,
                                     const M5PenaltyDesc* pen_descs, cudaStream_t s) {
  if (R <= 0 || V_local <= 0 || !pen_descs) return;
  m5_apply_logit_penalties_kernel<<<R, 64, 0, s>>>(logits, R, V_local, v0, pen_descs);
}

void launch_m5_argmax(const float* logits, int R, int V_local, int v0,
                      float* max_val_out, int32_t* argmax_out, cudaStream_t s,
                      const uint32_t* mask_words, int mask_stride_words) {
  if (R <= 0 || V_local <= 0) return;
  const uint32_t* mw = (mask_words != nullptr && mask_stride_words > 0) ? mask_words : nullptr;
  m5_argmax_kernel<<<R, 256, 0, s>>>(logits, R, V_local, v0, mw, mask_stride_words, max_val_out, argmax_out);
}

void launch_m5_logits_topk(const float* logits, int R, int V_local, int v0, int K_req,
                           const uint32_t* mask_words, int mask_stride_words,
                           float* topk_vals_out, int32_t* topk_ids_out, int32_t* topk_cnt_out,
                           cudaStream_t s) {
  if (R <= 0 || V_local <= 0 || K_req <= 0) return;
  if (K_req > 128) fail("mistral5: launch_m5_logits_topk K_req={} exceeds max 128", K_req);
  const uint32_t* mw = (mask_words != nullptr && mask_stride_words > 0) ? mask_words : nullptr;
  m5_logits_topk_kernel<<<R, 256, 0, s>>>(
      logits, R, V_local, v0, K_req, mw, mask_stride_words, topk_vals_out, topk_ids_out, topk_cnt_out);
}

void launch_m5_stream_trace(const float* streams, int D, float* out7, cudaStream_t s) {
  m5_stream_trace_kernel<<<1, 256, 0, s>>>(streams, D, out7);
}

// ---- Synthetic Ampere Mistral 5 Kernel Self-Check ----
int run_synthetic_kcheck(int dev) {
  int fails = 0;
  VX_CK(cudaSetDevice(dev));
  cudaStream_t s = nullptr;
  VX_CK(cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking));

  auto lcg = [](uint32_t& st) -> float {
    st = st * 1664525u + 1013904223u;
    return static_cast<float>(static_cast<int32_t>(st >> 8)) * (1.0f / 8388608.0f) - 1.0f;
  };
  auto check_report = [&](const char* name, bool ok, double max_abs, double rel_l2) {
    std::printf("%s  mistral5-ampere %-38s max_abs=%.3e rel_l2=%.3e\n",
                ok ? "ok  " : "FAIL", name, max_abs, rel_l2);
    if (!ok) ++fails;
  };

  // 1. FITQ-128 (T2..T5) Grouped Up (K=768, M=256) & Down (K=2048, M=128, KS=4 Split-K + IMMA m16n8k32)
  {
    const int ftypes[6] = {
        vx::quant::fitq::kFITQ_T2,   vx::quant::fitq::kFITQ_T2P5, vx::quant::fitq::kFITQ_T3,
        vx::quant::fitq::kFITQ_T3P5, vx::quant::fitq::kFITQ_T4,   vx::quant::fitq::kFITQ_T5};
    const char* fnames[6] = {"FITQ_T2", "FITQ_T2P5", "FITQ_T3", "FITQ_T3P5", "FITQ_T4", "FITQ_T5"};

    constexpr int R = 37;  // Exercises full 32-cell IMMA tile (4 N-tiles) + 5-cell remainder!
    constexpr int K_up = 768;
    constexpr int M_up = 128;
    constexpr int K_dn = 2048;
    constexpr int M_dn = 128;
    constexpr int n_cells = R;

    uint32_t rng = 0x13579BDFu;
    std::vector<float> h_x(R * K_up), h_h(n_cells * K_dn), h_cw(n_cells);
    std::vector<int32_t> h_crow(n_cells);
    for (auto& v : h_x) v = lcg(rng) * 0.5f;
    for (auto& v : h_h) v = lcg(rng) * 0.5f;
    for (int i = 0; i < n_cells; ++i) {
      h_crow[i] = i;
      h_cw[i] = 0.25f + 0.05f * static_cast<float>(i);
    }
    const int32_t h_starts[2] = {0, n_cells};

    float *d_x = nullptr, *d_h = nullptr, *d_x_rot = nullptr, *d_h_rot = nullptr;
    float *d_out_exact = nullptr, *d_out_dp4a = nullptr, *d_out_imma = nullptr;
    float *d_dn_exact = nullptr, *d_dn_dp4a = nullptr, *d_dn_imma = nullptr, *d_cw = nullptr;
    int32_t *d_starts = nullptr, *d_crow = nullptr;
    uint64_t* d_ptr = nullptr;
    FitqAct128 *d_xq = nullptr, *d_hq = nullptr;
    VX_CK(cudaMalloc(&d_x, h_x.size() * sizeof(float)));
    VX_CK(cudaMalloc(&d_h, h_h.size() * sizeof(float)));
    VX_CK(cudaMalloc(&d_x_rot, h_x.size() * sizeof(float)));
    VX_CK(cudaMalloc(&d_h_rot, h_h.size() * sizeof(float)));
    VX_CK(cudaMalloc(&d_xq, static_cast<size_t>(R) * (K_up >> 7) * sizeof(FitqAct128)));
    VX_CK(cudaMalloc(&d_hq, static_cast<size_t>(n_cells) * (K_dn >> 7) * sizeof(FitqAct128)));
    VX_CK(cudaMalloc(&d_out_exact, static_cast<size_t>(n_cells) * M_up * sizeof(float)));
    VX_CK(cudaMalloc(&d_out_dp4a, static_cast<size_t>(n_cells) * M_up * sizeof(float)));
    VX_CK(cudaMalloc(&d_out_imma, static_cast<size_t>(n_cells) * M_up * sizeof(float)));
    VX_CK(cudaMalloc(&d_dn_exact, static_cast<size_t>(R) * M_dn * sizeof(float)));
    VX_CK(cudaMalloc(&d_dn_dp4a, static_cast<size_t>(R) * M_dn * sizeof(float)));
    VX_CK(cudaMalloc(&d_dn_imma, static_cast<size_t>(R) * M_dn * sizeof(float)));
    VX_CK(cudaMalloc(&d_starts, 2 * sizeof(int32_t)));
    VX_CK(cudaMalloc(&d_crow, n_cells * sizeof(int32_t)));
    VX_CK(cudaMalloc(&d_cw, n_cells * sizeof(float)));
    VX_CK(cudaMalloc(&d_ptr, sizeof(uint64_t)));
    VX_CK(cudaMemcpyAsync(d_x, h_x.data(), h_x.size() * sizeof(float), cudaMemcpyHostToDevice, s));
    VX_CK(cudaMemcpyAsync(d_h, h_h.data(), h_h.size() * sizeof(float), cudaMemcpyHostToDevice, s));
    VX_CK(cudaMemcpyAsync(d_starts, h_starts, 2 * sizeof(int32_t), cudaMemcpyHostToDevice, s));
    VX_CK(cudaMemcpyAsync(d_crow, h_crow.data(), n_cells * sizeof(int32_t), cudaMemcpyHostToDevice, s));
    VX_CK(cudaMemcpyAsync(d_cw, h_cw.data(), n_cells * sizeof(float), cudaMemcpyHostToDevice, s));

    launch_m5_moe_fitq_rot_f32(d_x, d_x_rot, R, K_up, false, 0.0f, s);
    launch_m5_moe_fitq_quant_act(d_x, d_xq, R, K_up, s);
    launch_m5_moe_fitq_rot_f32(d_h, d_h_rot, n_cells, K_dn, true, 16.0f, s);
    launch_m5_moe_fitq_relu2_quant_act(d_h, d_hq, n_cells, K_dn, 16.0f, s);

    // Precompute CPU clamped_relu2(h) for Down reference
    std::vector<float> h_h_act(h_h.size());
    for (size_t i = 0; i < h_h.size(); ++i) {
      const float x = h_h[i];
      if (x <= 0.0f) h_h_act[i] = 0.0f;
      else {
        const float y = 16.0f * std::tanh(x / 16.0f);
        h_h_act[i] = y * y;
      }
    }

    auto fitq_bb = [](int ft) -> int {
      switch (ft) {
        case vx::quant::fitq::kFITQ_T2: return 34;
        case vx::quant::fitq::kFITQ_T2P5: return 42;
        case vx::quant::fitq::kFITQ_T3: return 50;
        case vx::quant::fitq::kFITQ_T3P5: return 58;
        case vx::quant::fitq::kFITQ_T4: return 66;
        case vx::quant::fitq::kFITQ_T5: return 82;
        default: return 0;
      }
    };
    auto fitq_dequant = [](int ft, const uint8_t* blk, float* y) {
      switch (ft) {
        case vx::quant::fitq::kFITQ_T2: vx::quant::fitq::dequant_block_fitq_t2(blk, y); break;
        case vx::quant::fitq::kFITQ_T2P5: vx::quant::fitq::dequant_block_fitq_t2p5(blk, y); break;
        case vx::quant::fitq::kFITQ_T3: vx::quant::fitq::dequant_block_fitq_t3(blk, y); break;
        case vx::quant::fitq::kFITQ_T3P5: vx::quant::fitq::dequant_block_fitq_t3p5(blk, y); break;
        case vx::quant::fitq::kFITQ_T4: vx::quant::fitq::dequant_block_fitq_t4(blk, y); break;
        case vx::quant::fitq::kFITQ_T5: vx::quant::fitq::dequant_block_fitq_t5(blk, y); break;
        default: break;
      }
    };

    for (int fi = 0; fi < 6; ++fi) {
      const int ft = ftypes[fi];
      const int bb = fitq_bb(ft);
      const size_t up_bytes = static_cast<size_t>(M_up) * (K_up >> 7) * static_cast<size_t>(bb);
      const size_t dn_bytes = static_cast<size_t>(M_dn) * (K_dn >> 7) * static_cast<size_t>(bb);
      std::vector<uint8_t> w_up(up_bytes), w_dn(dn_bytes);
      const uint16_t d_f16 = __half_as_ushort(__float2half(0.02f));
      auto fill_fitq = [&](std::vector<uint8_t>& buf, int M, int K) {
        const int nb = K >> 7;
        for (int r = 0; r < M; ++r) {
          for (int b = 0; b < nb; ++b) {
            uint8_t* blk = buf.data() + (static_cast<size_t>(r) * nb + b) * static_cast<size_t>(bb);
            std::memcpy(blk, &d_f16, 2);
            for (int k = 2; k < bb; ++k) {
              rng = rng * 1664525u + 1013904223u;
              blk[k] = static_cast<uint8_t>(rng >> 24);
            }
          }
        }
      };
      fill_fitq(w_up, M_up, K_up);
      fill_fitq(w_dn, M_dn, K_dn);

      // CPU exact reference via quant::fitq::dequant_block
      std::vector<float> ref_up(n_cells * M_up, 0.0f), wrow(K_up);
      for (int m = 0; m < M_up; ++m) {
        const uint8_t* rowp = w_up.data() + static_cast<size_t>(m) * (K_up >> 7) * static_cast<size_t>(bb);
        for (int b = 0; b < (K_up >> 7); ++b) {
          fitq_dequant(ft, rowp + static_cast<size_t>(b) * bb, wrow.data() + b * 128);
        }
        for (int c = 0; c < n_cells; ++c) {
          double acc = 0.0;
          for (int k = 0; k < K_up; ++k) acc += static_cast<double>(wrow[k]) * static_cast<double>(h_x[c * K_up + k]);
          ref_up[c * M_up + m] = static_cast<float>(acc);
        }
      }
      std::vector<float> ref_dn(R * M_dn, 0.0f), wrow_dn(K_dn);
      for (int m = 0; m < M_dn; ++m) {
        const uint8_t* rowp = w_dn.data() + static_cast<size_t>(m) * (K_dn >> 7) * static_cast<size_t>(bb);
        for (int b = 0; b < (K_dn >> 7); ++b) {
          fitq_dequant(ft, rowp + static_cast<size_t>(b) * bb, wrow_dn.data() + b * 128);
        }
        for (int c = 0; c < n_cells; ++c) {
          double acc = 0.0;
          for (int k = 0; k < K_dn; ++k) acc += static_cast<double>(wrow_dn[k]) * static_cast<double>(h_h_act[c * K_dn + k]);
          ref_dn[c * M_dn + m] = static_cast<float>(acc * h_cw[c]);
        }
      }

      uint8_t *d_wup = nullptr, *d_wdn = nullptr;
      VX_CK(cudaMalloc(&d_wup, up_bytes));
      VX_CK(cudaMalloc(&d_wdn, dn_bytes));
      VX_CK(cudaMemcpyAsync(d_wup, w_up.data(), up_bytes, cudaMemcpyHostToDevice, s));
      VX_CK(cudaMemcpyAsync(d_wdn, w_dn.data(), dn_bytes, cudaMemcpyHostToDevice, s));

      const uint64_t pup = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(d_wup));
      VX_CK(cudaMemcpyAsync(d_ptr, &pup, sizeof(uint64_t), cudaMemcpyHostToDevice, s));
      launch_m5_moe_fitq_up(ft, 1, K_up, M_up, true, d_ptr, d_starts, d_crow, d_x_rot, d_out_exact, s, nullptr, false);
      launch_m5_moe_fitq_up(ft, 1, K_up, M_up, false, d_ptr, d_starts, d_crow, d_xq, d_out_dp4a, s, nullptr, true);
      launch_m5_moe_fitq_up(ft, 1, K_up, M_up, false, d_ptr, d_starts, d_crow, d_xq, d_out_imma, s, nullptr, false);

      const uint64_t pdn = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(d_wdn));
      VX_CK(cudaMemcpyAsync(d_ptr, &pdn, sizeof(uint64_t), cudaMemcpyHostToDevice, s));
      VX_CK(cudaMemsetAsync(d_dn_exact, 0, ref_dn.size() * sizeof(float), s));
      VX_CK(cudaMemsetAsync(d_dn_dp4a, 0, ref_dn.size() * sizeof(float), s));
      VX_CK(cudaMemsetAsync(d_dn_imma, 0, ref_dn.size() * sizeof(float), s));
      launch_m5_moe_fitq_down(ft, 1, K_dn, M_dn, true, false, d_ptr, d_starts, d_crow, d_cw, d_h_rot, d_dn_exact, s, nullptr, false);
      launch_m5_moe_fitq_down(ft, 1, K_dn, M_dn, false, true, d_ptr, d_starts, d_crow, d_cw, d_hq, d_dn_dp4a, s, nullptr, true);
      launch_m5_moe_fitq_down(ft, 1, K_dn, M_dn, false, true, d_ptr, d_starts, d_crow, d_cw, d_hq, d_dn_imma, s, nullptr, false);

      std::vector<float> o_ex(ref_up.size()), o_dp(ref_up.size()), o_im(ref_up.size());
      std::vector<float> d_ex(ref_dn.size()), d_dp(ref_dn.size()), d_im(ref_dn.size());
      VX_CK(cudaMemcpyAsync(o_ex.data(), d_out_exact, o_ex.size() * sizeof(float), cudaMemcpyDeviceToHost, s));
      VX_CK(cudaMemcpyAsync(o_dp.data(), d_out_dp4a, o_dp.size() * sizeof(float), cudaMemcpyDeviceToHost, s));
      VX_CK(cudaMemcpyAsync(o_im.data(), d_out_imma, o_im.size() * sizeof(float), cudaMemcpyDeviceToHost, s));
      VX_CK(cudaMemcpyAsync(d_ex.data(), d_dn_exact, d_ex.size() * sizeof(float), cudaMemcpyDeviceToHost, s));
      VX_CK(cudaMemcpyAsync(d_dp.data(), d_dn_dp4a, d_dp.size() * sizeof(float), cudaMemcpyDeviceToHost, s));
      VX_CK(cudaMemcpyAsync(d_im.data(), d_dn_imma, d_im.size() * sizeof(float), cudaMemcpyDeviceToHost, s));
      VX_CK(cudaStreamSynchronize(s));

      auto cmp = [](const std::vector<float>& a, const std::vector<float>& b, double& ma, double& rl2) {
        ma = 0.0;
        double e2 = 0.0, r2 = 0.0;
        for (size_t i = 0; i < a.size(); ++i) {
          const double d = static_cast<double>(a[i]) - static_cast<double>(b[i]);
          ma = std::max(ma, std::fabs(d));
          e2 += d * d;
          r2 += static_cast<double>(b[i]) * static_cast<double>(b[i]);
        }
        rl2 = (r2 > 0.0) ? std::sqrt(e2 / r2) : std::sqrt(e2);
      };

      double ma = 0.0, rl2 = 0.0;
      cmp(o_ex, ref_up, ma, rl2);
      check_report((std::string(fnames[fi]) + " Up exact vs CPU").c_str(), ma < 1e-3 && rl2 < 1e-4, ma, rl2);
      cmp(o_dp, o_im, ma, rl2);
      check_report((std::string(fnames[fi]) + " Up IMMA vs dp4a").c_str(), ma < 1e-3 && rl2 < 1e-4, ma, rl2);
      cmp(o_im, ref_up, ma, rl2);
      check_report((std::string(fnames[fi]) + " Up IMMA vs CPU").c_str(), rl2 < 2e-2, ma, rl2);
      cmp(d_ex, ref_dn, ma, rl2);
      check_report((std::string(fnames[fi]) + " Down exact vs CPU").c_str(), ma < 1e-3 && rl2 < 1e-4, ma, rl2);
      cmp(d_dp, d_im, ma, rl2);
      check_report((std::string(fnames[fi]) + " Down IMMA vs KS4-dp4a").c_str(), ma < 1e-3 && rl2 < 1e-4, ma, rl2);
      cmp(d_im, ref_dn, ma, rl2);
      check_report((std::string(fnames[fi]) + " Down IMMA vs CPU").c_str(), rl2 < 2e-2, ma, rl2);

      cudaFree(d_wup);
      cudaFree(d_wdn);
    }

    cudaFree(d_x); cudaFree(d_h); cudaFree(d_x_rot); cudaFree(d_h_rot);
    cudaFree(d_xq); cudaFree(d_hq);
    cudaFree(d_out_exact); cudaFree(d_out_dp4a); cudaFree(d_out_imma);
    cudaFree(d_dn_exact); cudaFree(d_dn_dp4a); cudaFree(d_dn_imma);
    cudaFree(d_starts); cudaFree(d_crow); cudaFree(d_cw); cudaFree(d_ptr);
  }

  // 2. Native Ampere mma.m16n8k16 Chunked WY GDP Prefill vs Exact Sequential FP32 Chain (T=37, H_l=4)
  {
    constexpr int T = 37;
    constexpr int H_l = 4;
    constexpr int conv_C = H_l * 704;
    uint32_t rng = 0x2468ACE1u;
    std::vector<float> h_qkv(T * conv_C), h_z(T * H_l * 64), h_a(T * H_l), h_b(T * H_l * 3);
    std::vector<float> h_sa(H_l), h_dt(H_l), h_sn(H_l * 64), h_S0(H_l * 64 * 128);
    for (auto& v : h_qkv) v = lcg(rng) * 0.4f;
    for (auto& v : h_z) v = lcg(rng) * 0.5f;
    for (auto& v : h_a) v = lcg(rng) * 0.5f;
    for (auto& v : h_b) v = lcg(rng) * 0.5f;
    for (int h = 0; h < H_l; ++h) { h_sa[h] = -0.15f - 0.05f * h; h_dt[h] = -0.5f; }
    for (auto& v : h_sn) v = 0.8f + 0.2f * lcg(rng);
    for (auto& v : h_S0) v = lcg(rng) * 0.1f;

    float *d_qkv = nullptr, *d_z = nullptr, *d_a = nullptr, *d_b = nullptr;
    float *d_sa = nullptr, *d_dt = nullptr, *d_sn = nullptr;
    float *d_S_ref = nullptr, *d_S_wy = nullptr, *d_u_ref = nullptr, *d_u_wy = nullptr, *d_ws = nullptr;
    int32_t *d_cs = nullptr, *d_co = nullptr, *d_cl = nullptr;
    const size_t ws_n = m5_gdp_wy_workspace_floats(T, H_l);
    VX_CK(cudaMalloc(&d_qkv, h_qkv.size() * sizeof(float)));
    VX_CK(cudaMalloc(&d_z, h_z.size() * sizeof(float)));
    VX_CK(cudaMalloc(&d_a, h_a.size() * sizeof(float)));
    VX_CK(cudaMalloc(&d_b, h_b.size() * sizeof(float)));
    VX_CK(cudaMalloc(&d_sa, h_sa.size() * sizeof(float)));
    VX_CK(cudaMalloc(&d_dt, h_dt.size() * sizeof(float)));
    VX_CK(cudaMalloc(&d_sn, h_sn.size() * sizeof(float)));
    VX_CK(cudaMalloc(&d_S_ref, h_S0.size() * sizeof(float)));
    VX_CK(cudaMalloc(&d_S_wy, h_S0.size() * sizeof(float)));
    VX_CK(cudaMalloc(&d_u_ref, h_z.size() * sizeof(float)));
    VX_CK(cudaMalloc(&d_u_wy, h_z.size() * sizeof(float)));
    VX_CK(cudaMalloc(&d_ws, ws_n * sizeof(float)));
    VX_CK(cudaMalloc(&d_cs, sizeof(int32_t)));
    VX_CK(cudaMalloc(&d_co, sizeof(int32_t)));
    VX_CK(cudaMalloc(&d_cl, sizeof(int32_t)));
    const int32_t c0 = 0, cl = T;
    VX_CK(cudaMemcpyAsync(d_qkv, h_qkv.data(), h_qkv.size() * sizeof(float), cudaMemcpyHostToDevice, s));
    VX_CK(cudaMemcpyAsync(d_z, h_z.data(), h_z.size() * sizeof(float), cudaMemcpyHostToDevice, s));
    VX_CK(cudaMemcpyAsync(d_a, h_a.data(), h_a.size() * sizeof(float), cudaMemcpyHostToDevice, s));
    VX_CK(cudaMemcpyAsync(d_b, h_b.data(), h_b.size() * sizeof(float), cudaMemcpyHostToDevice, s));
    VX_CK(cudaMemcpyAsync(d_sa, h_sa.data(), h_sa.size() * sizeof(float), cudaMemcpyHostToDevice, s));
    VX_CK(cudaMemcpyAsync(d_dt, h_dt.data(), h_dt.size() * sizeof(float), cudaMemcpyHostToDevice, s));
    VX_CK(cudaMemcpyAsync(d_sn, h_sn.data(), h_sn.size() * sizeof(float), cudaMemcpyHostToDevice, s));
    VX_CK(cudaMemcpyAsync(d_S_ref, h_S0.data(), h_S0.size() * sizeof(float), cudaMemcpyHostToDevice, s));
    VX_CK(cudaMemcpyAsync(d_S_wy, h_S0.data(), h_S0.size() * sizeof(float), cudaMemcpyHostToDevice, s));
    VX_CK(cudaMemcpyAsync(d_cs, &c0, sizeof(int32_t), cudaMemcpyHostToDevice, s));
    VX_CK(cudaMemcpyAsync(d_co, &c0, sizeof(int32_t), cudaMemcpyHostToDevice, s));
    VX_CK(cudaMemcpyAsync(d_cl, &cl, sizeof(int32_t), cudaMemcpyHostToDevice, s));

    launch_m5_gdp_chain_fused(d_qkv, d_z, d_a, d_b, d_sa, d_dt, d_sn, 1e-5f, -5.0f, H_l,
                              d_S_ref, nullptr, d_cs, d_co, d_cl, 1, T, 1, 0, true, d_u_ref, s, T);
    launch_m5_gdp_prefill_wy(d_qkv, d_z, d_a, d_b, d_sa, d_dt, d_sn, 1e-5f, -5.0f, T, H_l,
                             d_S_wy, d_ws, d_u_wy, s);

    std::vector<float> u_ref(h_z.size()), u_wy(h_z.size()), S_ref(h_S0.size()), S_wy(h_S0.size());
    VX_CK(cudaMemcpyAsync(u_ref.data(), d_u_ref, u_ref.size() * sizeof(float), cudaMemcpyDeviceToHost, s));
    VX_CK(cudaMemcpyAsync(u_wy.data(), d_u_wy, u_wy.size() * sizeof(float), cudaMemcpyDeviceToHost, s));
    VX_CK(cudaMemcpyAsync(S_ref.data(), d_S_ref, S_ref.size() * sizeof(float), cudaMemcpyDeviceToHost, s));
    VX_CK(cudaMemcpyAsync(S_wy.data(), d_S_wy, S_wy.size() * sizeof(float), cudaMemcpyDeviceToHost, s));
    VX_CK(cudaStreamSynchronize(s));

    double ma_u = 0.0, e2_u = 0.0, r2_u = 0.0;
    for (size_t i = 0; i < u_ref.size(); ++i) {
      const double d = static_cast<double>(u_wy[i]) - static_cast<double>(u_ref[i]);
      ma_u = std::max(ma_u, std::fabs(d));
      e2_u += d * d;
      r2_u += static_cast<double>(u_ref[i]) * static_cast<double>(u_ref[i]);
    }
    const double rl2_u = std::sqrt(e2_u / std::max(r2_u, 1e-12));
    check_report("GDP WY m16n8k16 u_out vs FP32 chain", ma_u < 2e-2 && rl2_u < 2e-3, ma_u, rl2_u);

    double ma_s = 0.0, e2_s = 0.0, r2_s = 0.0;
    for (size_t i = 0; i < S_ref.size(); ++i) {
      const double d = static_cast<double>(S_wy[i]) - static_cast<double>(S_ref[i]);
      ma_s = std::max(ma_s, std::fabs(d));
      e2_s += d * d;
      r2_s += static_cast<double>(S_ref[i]) * static_cast<double>(S_ref[i]);
    }
    const double rl2_s = std::sqrt(e2_s / std::max(r2_s, 1e-12));
    check_report("GDP WY m16n8k16 state S vs FP32 chain", ma_s < 2e-2 && rl2_s < 2e-3, ma_s, rl2_s);

    cudaFree(d_qkv); cudaFree(d_z); cudaFree(d_a); cudaFree(d_b);
    cudaFree(d_sa); cudaFree(d_dt); cudaFree(d_sn);
    cudaFree(d_S_ref); cudaFree(d_S_wy); cudaFree(d_u_ref); cudaFree(d_u_wy); cudaFree(d_ws);
    cudaFree(d_cs); cudaFree(d_co); cudaFree(d_cl);
  }

  // 3. Fused Q8_0 LM head argmax + Q8_0 split2 + Native Ampere BF16 cuBLAS (R=32) + DSA top-k determinism
  {
    constexpr int R_lm = 4;
    constexpr int V_l = 4096;
    constexpr int K = 512;
    constexpr int v0 = 100;
    uint32_t rng = 0xCAFEBABEu;
    const int nb = K >> 5;
    std::vector<uint8_t> h_wq8(static_cast<size_t>(V_l) * nb * 34);
    const uint16_t d_f16 = __half_as_ushort(__float2half(0.01f));
    for (int r = 0; r < V_l; ++r) {
      for (int b = 0; b < nb; ++b) {
        uint8_t* blk = h_wq8.data() + (static_cast<size_t>(r) * nb + b) * 34;
        std::memcpy(blk, &d_f16, 2);
        for (int k = 2; k < 34; ++k) {
          rng = rng * 1664525u + 1013904223u;
          blk[k] = static_cast<uint8_t>(static_cast<int8_t>((rng >> 24) & 0x7Fu) - 64);
        }
      }
    }
    std::vector<float> h_x(R_lm * K);
    for (auto& v : h_x) v = lcg(rng);

    uint8_t* d_w = nullptr;
    float *d_x = nullptr, *d_lg = nullptr, *d_bv = nullptr, *d_mv_ref = nullptr, *d_mv_f = nullptr;
    int32_t *d_bi = nullptr, *d_am_ref = nullptr, *d_am_f = nullptr;
    void* d_q8x = nullptr;
    VX_CK(cudaMalloc(&d_w, h_wq8.size()));
    VX_CK(cudaMalloc(&d_x, h_x.size() * sizeof(float)));
    VX_CK(cudaMalloc(&d_lg, static_cast<size_t>(R_lm) * V_l * sizeof(float)));
    VX_CK(cudaMalloc(&d_bv, static_cast<size_t>(R_lm) * 1024 * sizeof(float)));
    VX_CK(cudaMalloc(&d_bi, static_cast<size_t>(R_lm) * 1024 * sizeof(int32_t)));
    VX_CK(cudaMalloc(&d_mv_ref, R_lm * sizeof(float)));
    VX_CK(cudaMalloc(&d_mv_f, R_lm * sizeof(float)));
    VX_CK(cudaMalloc(&d_am_ref, R_lm * sizeof(int32_t)));
    VX_CK(cudaMalloc(&d_am_f, R_lm * sizeof(int32_t)));
    VX_CK(cudaMalloc(&d_q8x, static_cast<size_t>(R_lm) * nb * 36));
    VX_CK(cudaMemcpyAsync(d_w, h_wq8.data(), h_wq8.size(), cudaMemcpyHostToDevice, s));
    VX_CK(cudaMemcpyAsync(d_x, h_x.data(), h_x.size() * sizeof(float), cudaMemcpyHostToDevice, s));

    launch_m5_linear(nullptr, static_cast<uint32_t>(GgmlType::Q8_0), d_w, d_x, d_lg, R_lm, V_l, K, K, V_l, false, true, true, nullptr, s);
    launch_m5_argmax(d_lg, R_lm, V_l, v0, d_mv_ref, d_am_ref, s);
    const bool ran = launch_m5_lm_head_q8_0_argmax(d_w, d_x, R_lm, V_l, v0, K, true, nullptr, d_bv, d_bi, d_mv_f, d_am_f, s);

    std::vector<float> mv_ref(R_lm), mv_f(R_lm);
    std::vector<int32_t> am_ref(R_lm), am_f(R_lm);
    VX_CK(cudaMemcpyAsync(mv_ref.data(), d_mv_ref, R_lm * sizeof(float), cudaMemcpyDeviceToHost, s));
    VX_CK(cudaMemcpyAsync(mv_f.data(), d_mv_f, R_lm * sizeof(float), cudaMemcpyDeviceToHost, s));
    VX_CK(cudaMemcpyAsync(am_ref.data(), d_am_ref, R_lm * sizeof(int32_t), cudaMemcpyDeviceToHost, s));
    VX_CK(cudaMemcpyAsync(am_f.data(), d_am_f, R_lm * sizeof(int32_t), cudaMemcpyDeviceToHost, s));
    VX_CK(cudaStreamSynchronize(s));
    double max_vd = 0.0;
    bool am_ok = ran;
    for (int i = 0; i < R_lm; ++i) {
      if (am_ref[i] != am_f[i]) am_ok = false;
      max_vd = std::max(max_vd, std::fabs(static_cast<double>(mv_ref[i]) - static_cast<double>(mv_f[i])));
    }
    check_report("Q8_0 fused LM head argmax exact", am_ok && max_vd < 1e-5, max_vd, 0.0);

    // Native BF16 cuBLAS check (R=32, M=256, K=512)
    CublasCtx cb{};
    cublas_init(cb, dev, s);
    if (cb.usable) {
      constexpr int R_bf = 32, M_bf = 256;
      std::vector<uint16_t> h_wbf(M_bf * K);
      std::vector<float> h_xbf(R_bf * K);
      for (auto& v : h_wbf) {
        const __nv_bfloat16 b = __float2bfloat16(lcg(rng) * 0.25f);
        std::memcpy(&v, &b, 2);
      }
      for (auto& v : h_xbf) v = lcg(rng) * 0.5f;
      uint16_t* d_wbf = nullptr;
      float *d_xbf = nullptr, *d_y_cb = nullptr, *d_y_ex = nullptr;
      VX_CK(cudaMalloc(&d_wbf, h_wbf.size() * sizeof(uint16_t)));
      VX_CK(cudaMalloc(&d_xbf, h_xbf.size() * sizeof(float)));
      VX_CK(cudaMalloc(&d_y_cb, static_cast<size_t>(R_bf) * M_bf * sizeof(float)));
      VX_CK(cudaMalloc(&d_y_ex, static_cast<size_t>(R_bf) * M_bf * sizeof(float)));
      VX_CK(cudaMemcpyAsync(d_wbf, h_wbf.data(), h_wbf.size() * sizeof(uint16_t), cudaMemcpyHostToDevice, s));
      VX_CK(cudaMemcpyAsync(d_xbf, h_xbf.data(), h_xbf.size() * sizeof(float), cudaMemcpyHostToDevice, s));
      launch_m5_linear(&cb, static_cast<uint32_t>(GgmlType::BF16), d_wbf, d_xbf, d_y_cb, R_bf, M_bf, K, K, M_bf, false, false, false, nullptr, s);
      launch_m5_linear(&cb, static_cast<uint32_t>(GgmlType::BF16), d_wbf, d_xbf, d_y_ex, R_bf, M_bf, K, K, M_bf, false, true, true, nullptr, s);
      std::vector<float> y_cb(R_bf * M_bf), y_ex(R_bf * M_bf);
      VX_CK(cudaMemcpyAsync(y_cb.data(), d_y_cb, y_cb.size() * sizeof(float), cudaMemcpyDeviceToHost, s));
      VX_CK(cudaMemcpyAsync(y_ex.data(), d_y_ex, y_ex.size() * sizeof(float), cudaMemcpyDeviceToHost, s));
      VX_CK(cudaStreamSynchronize(s));
      double ma = 0.0, e2 = 0.0, r2 = 0.0;
      for (size_t i = 0; i < y_cb.size(); ++i) {
        const double d = static_cast<double>(y_cb[i]) - static_cast<double>(y_ex[i]);
        ma = std::max(ma, std::fabs(d));
        e2 += d * d;
        r2 += static_cast<double>(y_ex[i]) * static_cast<double>(y_ex[i]);
      }
      const double rl2 = std::sqrt(e2 / std::max(r2, 1e-12));
      check_report("BF16 native cuBLAS R_16BF vs exact", ma < 5e-2 && rl2 < 5e-3, ma, rl2);
      cudaFree(d_wbf); cudaFree(d_xbf); cudaFree(d_y_cb); cudaFree(d_y_ex);
    }
    cublas_destroy(cb);

    cudaFree(d_w); cudaFree(d_x); cudaFree(d_lg); cudaFree(d_bv); cudaFree(d_bi);
    cudaFree(d_mv_ref); cudaFree(d_mv_f); cudaFree(d_am_ref); cudaFree(d_am_f); cudaFree(d_q8x);
  }

  // 3b. Standard GGUF Routed Expert (Q8_0 exact + dp4a & BF16) Up + clamped_relu2_counted + Down
  {
    constexpr int R_m = 4, K_m = 256, M_m = 128;
    uint32_t rng = 0x9E3779B9u;
    std::vector<float> h_x(R_m * K_m), h_cw(R_m);
    std::vector<int32_t> h_crow(R_m);
    for (auto& v : h_x) v = lcg(rng) * 0.5f;
    for (int i = 0; i < R_m; ++i) { h_crow[i] = i; h_cw[i] = 0.5f + 0.1f * i; }
    const int32_t h_starts[2] = {0, R_m};
    const int nb = K_m >> 5;
    std::vector<uint8_t> h_wq8(static_cast<size_t>(M_m) * nb * 34);
    const uint16_t d_f16 = __half_as_ushort(__float2half(0.02f));
    for (int r = 0; r < M_m; ++r) {
      for (int b = 0; b < nb; ++b) {
        uint8_t* blk = h_wq8.data() + (static_cast<size_t>(r) * nb + b) * 34;
        std::memcpy(blk, &d_f16, 2);
        for (int k = 2; k < 34; ++k) {
          rng = rng * 1664525u + 1013904223u;
          blk[k] = static_cast<uint8_t>(static_cast<int8_t>((rng >> 24) & 0x7Fu) - 64);
        }
      }
    }
    std::vector<float> ref(R_m * M_m, 0.0f);
    const float df = __half2float(__ushort_as_half(d_f16));
    for (int r = 0; r < R_m; ++r) {
      for (int m = 0; m < M_m; ++m) {
        double acc = 0.0;
        const uint8_t* wrow = h_wq8.data() + static_cast<size_t>(m) * nb * 34;
        for (int b = 0; b < nb; ++b) {
          for (int k = 0; k < 32; ++k) {
            const int8_t q = static_cast<int8_t>(wrow[b * 34 + 2 + k]);
            acc += static_cast<double>(df * q) * static_cast<double>(h_x[r * K_m + b * 32 + k]);
          }
        }
        ref[r * M_m + m] = static_cast<float>(acc);
      }
    }
    uint8_t* d_wq8 = nullptr;
    float *d_x = nullptr, *d_ex = nullptr, *d_dp = nullptr, *d_cw = nullptr;
    int32_t *d_st = nullptr, *d_cr = nullptr;
    uint64_t* d_ptr = nullptr;
    void* d_xq = nullptr;
    VX_CK(cudaMalloc(&d_wq8, h_wq8.size()));
    VX_CK(cudaMalloc(&d_x, h_x.size() * sizeof(float)));
    VX_CK(cudaMalloc(&d_ex, ref.size() * sizeof(float)));
    VX_CK(cudaMalloc(&d_dp, ref.size() * sizeof(float)));
    VX_CK(cudaMalloc(&d_cw, R_m * sizeof(float)));
    VX_CK(cudaMalloc(&d_st, 2 * sizeof(int32_t)));
    VX_CK(cudaMalloc(&d_cr, R_m * sizeof(int32_t)));
    VX_CK(cudaMalloc(&d_ptr, sizeof(uint64_t)));
    VX_CK(cudaMalloc(&d_xq, static_cast<size_t>(R_m) * nb * 36));
    const uint64_t pw = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(d_wq8));
    VX_CK(cudaMemcpyAsync(d_wq8, h_wq8.data(), h_wq8.size(), cudaMemcpyHostToDevice, s));
    VX_CK(cudaMemcpyAsync(d_x, h_x.data(), h_x.size() * sizeof(float), cudaMemcpyHostToDevice, s));
    VX_CK(cudaMemcpyAsync(d_cw, h_cw.data(), R_m * sizeof(float), cudaMemcpyHostToDevice, s));
    VX_CK(cudaMemcpyAsync(d_st, h_starts, 2 * sizeof(int32_t), cudaMemcpyHostToDevice, s));
    VX_CK(cudaMemcpyAsync(d_cr, h_crow.data(), R_m * sizeof(int32_t), cudaMemcpyHostToDevice, s));
    VX_CK(cudaMemcpyAsync(d_ptr, &pw, sizeof(uint64_t), cudaMemcpyHostToDevice, s));

    launch_m5_moe_q8_quant_act(d_x, d_xq, R_m, K_m, false, 0.0f, s);
    launch_m5_moe_std_up(static_cast<uint32_t>(GgmlType::Q8_0), 1, K_m, M_m, true, d_ptr, d_st, d_cr, d_x, nullptr, d_ex, s);
    launch_m5_moe_std_up(static_cast<uint32_t>(GgmlType::Q8_0), 1, K_m, M_m, false, d_ptr, d_st, d_cr, d_x, d_xq, d_dp, s);

    std::vector<float> o_ex(ref.size()), o_dp(ref.size());
    VX_CK(cudaMemcpyAsync(o_ex.data(), d_ex, o_ex.size() * sizeof(float), cudaMemcpyDeviceToHost, s));
    VX_CK(cudaMemcpyAsync(o_dp.data(), d_dp, o_dp.size() * sizeof(float), cudaMemcpyDeviceToHost, s));
    VX_CK(cudaStreamSynchronize(s));
    double ma_e = 0.0, ma_d = 0.0, e2_d = 0.0, r2 = 0.0;
    for (size_t i = 0; i < ref.size(); ++i) {
      ma_e = std::max(ma_e, std::fabs(static_cast<double>(o_ex[i]) - static_cast<double>(ref[i])));
      const double dd = static_cast<double>(o_dp[i]) - static_cast<double>(ref[i]);
      ma_d = std::max(ma_d, std::fabs(dd));
      e2_d += dd * dd;
      r2 += static_cast<double>(ref[i]) * static_cast<double>(ref[i]);
    }
    const double rl2_d = std::sqrt(e2_d / std::max(r2, 1e-12));
    check_report("Std MoE Q8_0 Up exact vs CPU", ma_e < 1e-4, ma_e, 0.0);
    check_report("Std MoE Q8_0 Up dp4a vs CPU", rl2_d < 2e-2, ma_d, rl2_d);
    cudaFree(d_wq8); cudaFree(d_x); cudaFree(d_ex); cudaFree(d_dp);
    cudaFree(d_cw); cudaFree(d_st); cudaFree(d_cr); cudaFree(d_ptr); cudaFree(d_xq);
  }

  // 3b. Native MXFP4 Grouped MoE Up (exact FP32 + dp4a INT8) vs CPU reference
  {
    constexpr int K_m = 256, M_m = 64, R_m = 2;
    const int nb = K_m >> 5;
    uint32_t rng = 0x39BEEF11u;
    std::vector<uint8_t> h_wmx(static_cast<size_t>(M_m) * nb * 17);
    std::vector<float> h_wf(static_cast<size_t>(M_m) * K_m);
    for (int m = 0; m < M_m; ++m) {
      for (int b = 0; b < nb; ++b) {
        uint8_t* bp = h_wmx.data() + (static_cast<size_t>(m) * nb + b) * 17;
        bp[0] = static_cast<uint8_t>(124 + ((m + b) & 5));
        for (int j = 0; j < 16; ++j) {
          rng = rng * 1664525u + 1013904223u;
          bp[1 + j] = static_cast<uint8_t>(rng >> 24);
        }
        vx::quant::nvfp::dequant_block_mxfp4(bp, h_wf.data() + static_cast<size_t>(m) * K_m + b * 32);
      }
    }
    std::vector<float> h_x(static_cast<size_t>(R_m) * K_m);
    for (auto& v : h_x) v = lcg(rng);
    std::vector<float> ref(static_cast<size_t>(R_m) * M_m, 0.0f);
    for (int r = 0; r < R_m; ++r) {
      for (int m = 0; m < M_m; ++m) {
        double acc = 0.0;
        for (int k = 0; k < K_m; ++k) acc += static_cast<double>(h_wf[m * K_m + k]) * h_x[r * K_m + k];
        ref[r * M_m + m] = static_cast<float>(acc);
      }
    }
    uint8_t* d_w = nullptr;
    float *d_x = nullptr, *d_ex = nullptr, *d_dp = nullptr;
    int32_t *d_st = nullptr, *d_cr = nullptr;
    uint64_t* d_ptr = nullptr;
    void* d_xq = nullptr;
    const int32_t h_st[2] = {0, R_m};
    const int32_t h_cr[R_m] = {0, 1};
    VX_CK(cudaMalloc(&d_w, h_wmx.size()));
    VX_CK(cudaMalloc(&d_x, h_x.size() * sizeof(float)));
    VX_CK(cudaMalloc(&d_ex, ref.size() * sizeof(float)));
    VX_CK(cudaMalloc(&d_dp, ref.size() * sizeof(float)));
    VX_CK(cudaMalloc(&d_st, 2 * sizeof(int32_t)));
    VX_CK(cudaMalloc(&d_cr, R_m * sizeof(int32_t)));
    VX_CK(cudaMalloc(&d_ptr, sizeof(uint64_t)));
    VX_CK(cudaMalloc(&d_xq, static_cast<size_t>(R_m) * nb * 36));
    const uint64_t pw = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(d_w));
    VX_CK(cudaMemcpyAsync(d_w, h_wmx.data(), h_wmx.size(), cudaMemcpyHostToDevice, s));
    VX_CK(cudaMemcpyAsync(d_x, h_x.data(), h_x.size() * sizeof(float), cudaMemcpyHostToDevice, s));
    VX_CK(cudaMemcpyAsync(d_st, h_st, 2 * sizeof(int32_t), cudaMemcpyHostToDevice, s));
    VX_CK(cudaMemcpyAsync(d_cr, h_cr, R_m * sizeof(int32_t), cudaMemcpyHostToDevice, s));
    VX_CK(cudaMemcpyAsync(d_ptr, &pw, sizeof(uint64_t), cudaMemcpyHostToDevice, s));
    launch_m5_moe_q8_quant_act(d_x, d_xq, R_m, K_m, false, 0.0f, s);
    launch_m5_moe_std_up(static_cast<uint32_t>(GgmlType::MXFP4), 1, K_m, M_m, true, d_ptr, d_st, d_cr, d_x, nullptr, d_ex, s);
    launch_m5_moe_std_up(static_cast<uint32_t>(GgmlType::MXFP4), 1, K_m, M_m, false, d_ptr, d_st, d_cr, d_x, d_xq, d_dp, s);
    std::vector<float> o_ex(ref.size()), o_dp(ref.size());
    VX_CK(cudaMemcpyAsync(o_ex.data(), d_ex, o_ex.size() * sizeof(float), cudaMemcpyDeviceToHost, s));
    VX_CK(cudaMemcpyAsync(o_dp.data(), d_dp, o_dp.size() * sizeof(float), cudaMemcpyDeviceToHost, s));
    VX_CK(cudaStreamSynchronize(s));
    double ma_e = 0.0, ma_d = 0.0, e2_d = 0.0, r2 = 0.0;
    for (size_t i = 0; i < ref.size(); ++i) {
      ma_e = std::max(ma_e, std::fabs(static_cast<double>(o_ex[i]) - static_cast<double>(ref[i])));
      const double dd = static_cast<double>(o_dp[i]) - static_cast<double>(ref[i]);
      ma_d = std::max(ma_d, std::fabs(dd));
      e2_d += dd * dd;
      r2 += static_cast<double>(ref[i]) * static_cast<double>(ref[i]);
    }
    const double rl2_d = std::sqrt(e2_d / std::max(r2, 1e-12));
    check_report("Std MoE MXFP4 Up exact vs CPU", ma_e < 1e-4, ma_e, 0.0);
    check_report("Std MoE MXFP4 Up dp4a vs CPU", rl2_d < 2e-2, ma_d, rl2_d);
    cudaFree(d_w); cudaFree(d_x); cudaFree(d_ex); cudaFree(d_dp);
    cudaFree(d_st); cudaFree(d_cr); cudaFree(d_ptr); cudaFree(d_xq);
  }

  // 4. Deterministic DSA Top-K (kv_len=3000, topk=2048, idx_H=4, idx_D=128)
  {
    constexpr int kv_len = 3000;
    constexpr int topk = 2048;
    constexpr int idx_H = 4;
    constexpr int idx_D = 128;
    uint32_t rng = 0x55AA33CCu;
    std::vector<float> h_q(idx_H * idx_D), h_w(idx_H), h_k(kv_len * idx_D);
    for (auto& v : h_q) v = lcg(rng);
    for (auto& v : h_w) v = 0.5f + 0.5f * lcg(rng);
    for (auto& v : h_k) v = lcg(rng);
    // Inject deliberate ties to test lowest-index tie-breaking
    for (int i = 0; i < 16; ++i) {
      std::memcpy(h_k.data() + static_cast<size_t>(100 + i) * idx_D, h_k.data() + 100 * idx_D, idx_D * sizeof(float));
    }

    std::vector<std::pair<float, int32_t>> cpu_sc(kv_len);
    const float w_scale = 1.0f / std::sqrt(static_cast<float>(idx_H * idx_D));
    for (int s_idx = 0; s_idx < kv_len; ++s_idx) {
      float tot = 0.0f;
      for (int ih = 0; ih < idx_H; ++ih) {
        float dot = 0.0f;
        for (int d = 0; d < idx_D; ++d) dot += h_q[ih * idx_D + d] * h_k[s_idx * idx_D + d];
        tot += (h_w[ih] * w_scale) * std::max(0.0f, dot);
      }
      cpu_sc[s_idx] = {tot, s_idx};
    }
    std::sort(cpu_sc.begin(), cpu_sc.end(), [](const auto& a, const auto& b) {
      if (a.first != b.first) return a.first > b.first;
      return a.second < b.second;
    });
    std::vector<int32_t> cpu_top(topk);
    for (int i = 0; i < topk; ++i) cpu_top[i] = cpu_sc[i].second;
    std::sort(cpu_top.begin(), cpu_top.end());

    float *d_q = nullptr, *d_w = nullptr, *d_k = nullptr, *d_sc = nullptr;
    int32_t *d_sid = nullptr, *d_pid = nullptr, *d_out = nullptr;
    const int32_t sid0 = 0, pid0 = kv_len - 1;
    VX_CK(cudaMalloc(&d_q, h_q.size() * sizeof(float)));
    VX_CK(cudaMalloc(&d_w, h_w.size() * sizeof(float)));
    VX_CK(cudaMalloc(&d_k, h_k.size() * sizeof(float)));
    VX_CK(cudaMalloc(&d_sc, kv_len * sizeof(float)));
    VX_CK(cudaMalloc(&d_sid, sizeof(int32_t)));
    VX_CK(cudaMalloc(&d_pid, sizeof(int32_t)));
    VX_CK(cudaMalloc(&d_out, topk * sizeof(int32_t)));
    VX_CK(cudaMemcpyAsync(d_q, h_q.data(), h_q.size() * sizeof(float), cudaMemcpyHostToDevice, s));
    VX_CK(cudaMemcpyAsync(d_w, h_w.data(), h_w.size() * sizeof(float), cudaMemcpyHostToDevice, s));
    VX_CK(cudaMemcpyAsync(d_k, h_k.data(), h_k.size() * sizeof(float), cudaMemcpyHostToDevice, s));
    VX_CK(cudaMemcpyAsync(d_sid, &sid0, sizeof(int32_t), cudaMemcpyHostToDevice, s));
    VX_CK(cudaMemcpyAsync(d_pid, &pid0, sizeof(int32_t), cudaMemcpyHostToDevice, s));

    launch_m5_dsa_topk(d_q, d_w, d_k, d_sid, d_pid, 1, kv_len, 1, 0, idx_H, idx_D, topk, true, d_sc, d_out, s);
    std::vector<int32_t> gpu_top(topk);
    VX_CK(cudaMemcpyAsync(gpu_top.data(), d_out, topk * sizeof(int32_t), cudaMemcpyDeviceToHost, s));
    VX_CK(cudaStreamSynchronize(s));

    std::vector<int32_t> gpu_sorted = gpu_top;
    std::sort(gpu_sorted.begin(), gpu_sorted.end());
    int mismatches = 0;
    for (int i = 0; i < topk; ++i) {
      if (gpu_sorted[i] != cpu_top[i]) ++mismatches;
    }
    check_report("DSA top-k 3000->2048 deterministic", mismatches == 0, static_cast<double>(mismatches), 0.0);

    cudaFree(d_q); cudaFree(d_w); cudaFree(d_k); cudaFree(d_sc);
    cudaFree(d_sid); cudaFree(d_pid); cudaFree(d_out);
  }

  // 5. Native Ampere Q8_0 Direct INT8 IMMA GEMM (R=37, M=131, K=544 -> odd nb32=17, exercises lead==2 & rem<4!)
  {
    constexpr int R_q = 37, M_q = 131, K_q = 544, split_m = 67;
    constexpr int nb = K_q >> 5;  // 17
    uint32_t rng = 0x11223344u;
    std::vector<uint8_t> h_wq8(static_cast<size_t>(M_q) * nb * 34);
    const uint16_t d_f16 = __half_as_ushort(__float2half(0.015f));
    const float df = __half2float(__ushort_as_half(d_f16));
    for (int m = 0; m < M_q; ++m) {
      for (int b = 0; b < nb; ++b) {
        uint8_t* blk = h_wq8.data() + (static_cast<size_t>(m) * nb + b) * 34;
        std::memcpy(blk, &d_f16, 2);
        for (int k = 2; k < 34; ++k) {
          rng = rng * 1664525u + 1013904223u;
          blk[k] = static_cast<uint8_t>(static_cast<int8_t>((rng >> 24) & 0x7Fu) - 64);
        }
      }
    }
    std::vector<float> h_x(R_q * K_q), h_y0(R_q * M_q);
    for (auto& v : h_x) v = lcg(rng) * 0.6f;
    for (auto& v : h_y0) v = lcg(rng) * 0.3f;

    std::vector<float> ref(R_q * M_q, 0.0f), ref_add(R_q * M_q, 0.0f);
    for (int r = 0; r < R_q; ++r) {
      for (int m = 0; m < M_q; ++m) {
        double acc = 0.0;
        const uint8_t* wrow = h_wq8.data() + static_cast<size_t>(m) * nb * 34;
        for (int b = 0; b < nb; ++b) {
          for (int k = 0; k < 32; ++k) {
            const int8_t q = static_cast<int8_t>(wrow[b * 34 + 2 + k]);
            acc += static_cast<double>(df * q) * static_cast<double>(h_x[r * K_q + b * 32 + k]);
          }
        }
        ref[r * M_q + m] = static_cast<float>(acc);
        ref_add[r * M_q + m] = h_y0[r * M_q + m] + static_cast<float>(acc);
      }
    }

    uint8_t* d_w = nullptr;
    float *d_x = nullptr, *d_y = nullptr, *d_ya = nullptr, *d_y1 = nullptr, *d_y2 = nullptr;
    void* d_q8x = nullptr;
    VX_CK(cudaMalloc(&d_w, h_wq8.size()));
    VX_CK(cudaMalloc(&d_x, h_x.size() * sizeof(float)));
    VX_CK(cudaMalloc(&d_y, ref.size() * sizeof(float)));
    VX_CK(cudaMalloc(&d_ya, ref.size() * sizeof(float)));
    VX_CK(cudaMalloc(&d_y1, static_cast<size_t>(R_q) * split_m * sizeof(float)));
    VX_CK(cudaMalloc(&d_y2, static_cast<size_t>(R_q) * (M_q - split_m) * sizeof(float)));
    VX_CK(cudaMalloc(&d_q8x, static_cast<size_t>(R_q) * nb * 36));
    VX_CK(cudaMemcpyAsync(d_w, h_wq8.data(), h_wq8.size(), cudaMemcpyHostToDevice, s));
    VX_CK(cudaMemcpyAsync(d_x, h_x.data(), h_x.size() * sizeof(float), cudaMemcpyHostToDevice, s));
    VX_CK(cudaMemcpyAsync(d_ya, h_y0.data(), h_y0.size() * sizeof(float), cudaMemcpyHostToDevice, s));

    launch_m5_linear(nullptr, static_cast<uint32_t>(GgmlType::Q8_0), d_w, d_x, d_y, R_q, M_q, K_q, K_q, M_q, false, false, false, d_q8x, s);
    launch_m5_linear(nullptr, static_cast<uint32_t>(GgmlType::Q8_0), d_w, d_x, d_ya, R_q, M_q, K_q, K_q, M_q, true, false, false, d_q8x, s);
    launch_m5_linear_split2(nullptr, static_cast<uint32_t>(GgmlType::Q8_0), d_w, d_x, d_y1, split_m, d_y2, M_q - split_m,
                            R_q, split_m, M_q, K_q, K_q, false, false, d_q8x, s);

    std::vector<float> o_y(ref.size()), o_ya(ref.size()), o_y1(R_q * split_m), o_y2(R_q * (M_q - split_m));
    VX_CK(cudaMemcpyAsync(o_y.data(), d_y, o_y.size() * sizeof(float), cudaMemcpyDeviceToHost, s));
    VX_CK(cudaMemcpyAsync(o_ya.data(), d_ya, o_ya.size() * sizeof(float), cudaMemcpyDeviceToHost, s));
    VX_CK(cudaMemcpyAsync(o_y1.data(), d_y1, o_y1.size() * sizeof(float), cudaMemcpyDeviceToHost, s));
    VX_CK(cudaMemcpyAsync(o_y2.data(), d_y2, o_y2.size() * sizeof(float), cudaMemcpyDeviceToHost, s));
    VX_CK(cudaStreamSynchronize(s));

    auto cmp_l2 = [](const std::vector<float>& a, const std::vector<float>& b, double& ma, double& rl2) {
      ma = 0.0;
      double e2 = 0.0, r2 = 0.0;
      for (size_t i = 0; i < a.size(); ++i) {
        const double d = static_cast<double>(a[i]) - static_cast<double>(b[i]);
        ma = std::max(ma, std::fabs(d));
        e2 += d * d;
        r2 += static_cast<double>(b[i]) * static_cast<double>(b[i]);
      }
      rl2 = std::sqrt(e2 / std::max(r2, 1e-12));
    };
    double ma = 0.0, rl2 = 0.0;
    cmp_l2(o_y, ref, ma, rl2);
    check_report("Dense Q8_0 IMMA GEMM vs CPU", rl2 < 2e-2, ma, rl2);
    cmp_l2(o_ya, ref_add, ma, rl2);
    check_report("Dense Q8_0 IMMA add_to_y vs CPU", rl2 < 2e-2, ma, rl2);
    double max_sp = 0.0;
    for (int r = 0; r < R_q; ++r) {
      for (int m = 0; m < split_m; ++m)
        max_sp = std::max(max_sp, std::fabs(static_cast<double>(o_y1[r * split_m + m] - o_y[r * M_q + m])));
      for (int m = split_m; m < M_q; ++m)
        max_sp = std::max(max_sp, std::fabs(static_cast<double>(o_y2[r * (M_q - split_m) + (m - split_m)] - o_y[r * M_q + m])));
    }
    check_report("Dense Q8_0 IMMA split2 exact match", max_sp < 1e-5, max_sp, 0.0);

    cudaFree(d_w); cudaFree(d_x); cudaFree(d_y); cudaFree(d_ya); cudaFree(d_y1); cudaFree(d_y2); cudaFree(d_q8x);
  }

  // 6. Ampere 16x64 TC DSA Prefill Scorer + Radix Select (R=48, kv_len=2560 -> topk=2048) vs Exact Kernel
  {
    constexpr int R_d = 48, max_ctx = 2560, topk = 2048, idx_H = 4, idx_D = 128;
    uint32_t rng = 0x778899AAu;
    std::vector<float> h_q(R_d * idx_H * idx_D), h_w(R_d * idx_H);
    std::vector<__half> h_k(max_ctx * idx_D);
    // Use exact FP16-representable values for Q and K so TC MMA matches FP32 reference without FP16 rounding jitter!
    for (auto& v : h_q) v = __half2float(__float2half_rn(lcg(rng) * 0.5f));
    for (auto& v : h_w) v = 0.25f + 0.5f * std::fabs(lcg(rng));
    for (auto& v : h_k) v = __float2half_rn(lcg(rng) * 0.5f);
    std::vector<int32_t> h_sids(R_d, 0), h_pids(R_d);
    for (int r = 0; r < R_d; ++r) h_pids[r] = max_ctx - R_d + r;  // 2512..2559 (> topk)

    float *d_q = nullptr, *d_w = nullptr, *d_sc = nullptr;
    __half* d_k = nullptr;
    int32_t *d_sid = nullptr, *d_pid = nullptr, *d_out_tc = nullptr, *d_out_ref = nullptr;
    VX_CK(cudaMalloc(&d_q, h_q.size() * sizeof(float)));
    VX_CK(cudaMalloc(&d_w, h_w.size() * sizeof(float)));
    VX_CK(cudaMalloc(&d_k, h_k.size() * sizeof(__half)));
    VX_CK(cudaMalloc(&d_sc, static_cast<size_t>(R_d) * max_ctx * sizeof(float)));
    VX_CK(cudaMalloc(&d_sid, R_d * sizeof(int32_t)));
    VX_CK(cudaMalloc(&d_pid, R_d * sizeof(int32_t)));
    VX_CK(cudaMalloc(&d_out_tc, static_cast<size_t>(R_d) * topk * sizeof(int32_t)));
    VX_CK(cudaMalloc(&d_out_ref, static_cast<size_t>(R_d) * topk * sizeof(int32_t)));
    VX_CK(cudaMemcpyAsync(d_q, h_q.data(), h_q.size() * sizeof(float), cudaMemcpyHostToDevice, s));
    VX_CK(cudaMemcpyAsync(d_w, h_w.data(), h_w.size() * sizeof(float), cudaMemcpyHostToDevice, s));
    VX_CK(cudaMemcpyAsync(d_k, h_k.data(), h_k.size() * sizeof(__half), cudaMemcpyHostToDevice, s));
    VX_CK(cudaMemcpyAsync(d_sid, h_sids.data(), R_d * sizeof(int32_t), cudaMemcpyHostToDevice, s));
    VX_CK(cudaMemcpyAsync(d_pid, h_pids.data(), R_d * sizeof(int32_t), cudaMemcpyHostToDevice, s));

    launch_m5_dsa_topk(d_q, d_w, d_k, d_sid, d_pid, R_d, max_ctx, 1, 0, idx_H, idx_D, topk, false, d_sc, d_out_tc, s,
                       false, true, max_ctx);
    launch_m5_dsa_topk(d_q, d_w, d_k, d_sid, d_pid, R_d, max_ctx, 1, 0, idx_H, idx_D, topk, false, d_sc, d_out_ref, s,
                       true, false, max_ctx);

    std::vector<int32_t> o_tc(R_d * topk), o_ref(R_d * topk);
    VX_CK(cudaMemcpyAsync(o_tc.data(), d_out_tc, o_tc.size() * sizeof(int32_t), cudaMemcpyDeviceToHost, s));
    VX_CK(cudaMemcpyAsync(o_ref.data(), d_out_ref, o_ref.size() * sizeof(int32_t), cudaMemcpyDeviceToHost, s));
    VX_CK(cudaStreamSynchronize(s));

    int mismatch_rows = 0;
    for (int r = 0; r < R_d; ++r) {
      std::vector<int32_t> a(o_tc.begin() + r * topk, o_tc.begin() + (r + 1) * topk);
      std::vector<int32_t> b(o_ref.begin() + r * topk, o_ref.begin() + (r + 1) * topk);
      std::sort(a.begin(), a.end());
      std::sort(b.begin(), b.end());
      int diff = 0;
      for (int i = 0; i < topk; ++i) if (a[i] != b[i]) ++diff;
      if (diff > 2) ++mismatch_rows;  // allow tiny ULP boundary tie tolerance at 1e-6
    }
    check_report("DSA 16x64 TC prefill vs exact", mismatch_rows == 0, static_cast<double>(mismatch_rows), 0.0);

    cudaFree(d_q); cudaFree(d_w); cudaFree(d_k); cudaFree(d_sc);
    cudaFree(d_sid); cudaFree(d_pid); cudaFree(d_out_tc); cudaFree(d_out_ref);
  }

  // 7. Fused WideRes Write + [Dual]Read + RMSNorm (D=3072 fast path & D=1024 generic path)
  for (int D_wr : {3072, 1024}) {
    constexpr int R_wr = 5;
    uint32_t rng = 0x31415926u + static_cast<uint32_t>(D_wr);
    std::vector<float> h_st(R_wr * 3 * D_wr), h_u1(R_wr * D_wr), h_u2(R_wr * D_wr), h_nwa(D_wr), h_nwb(D_wr);
    for (auto& v : h_st) v = lcg(rng);
    for (auto& v : h_u1) v = lcg(rng) * 0.5f;
    for (auto& v : h_u2) v = lcg(rng) * 0.5f;
    for (auto& v : h_nwa) v = 0.7f + 0.3f * lcg(rng);
    for (auto& v : h_nwb) v = 0.7f + 0.3f * lcg(rng);

    float *d_st_ref = nullptr, *d_st_f = nullptr, *d_u1 = nullptr, *d_u2 = nullptr, *d_nwa = nullptr, *d_nwb = nullptr;
    float *d_oa_ref = nullptr, *d_ob_ref = nullptr, *d_oa_f = nullptr, *d_ob_f = nullptr;
    VX_CK(cudaMalloc(&d_st_ref, h_st.size() * sizeof(float)));
    VX_CK(cudaMalloc(&d_st_f, h_st.size() * sizeof(float)));
    VX_CK(cudaMalloc(&d_u1, h_u1.size() * sizeof(float)));
    VX_CK(cudaMalloc(&d_u2, h_u2.size() * sizeof(float)));
    VX_CK(cudaMalloc(&d_nwa, D_wr * sizeof(float)));
    VX_CK(cudaMalloc(&d_nwb, D_wr * sizeof(float)));
    VX_CK(cudaMalloc(&d_oa_ref, h_u1.size() * sizeof(float)));
    VX_CK(cudaMalloc(&d_ob_ref, h_u1.size() * sizeof(float)));
    VX_CK(cudaMalloc(&d_oa_f, h_u1.size() * sizeof(float)));
    VX_CK(cudaMalloc(&d_ob_f, h_u1.size() * sizeof(float)));
    VX_CK(cudaMemcpyAsync(d_st_ref, h_st.data(), h_st.size() * sizeof(float), cudaMemcpyHostToDevice, s));
    VX_CK(cudaMemcpyAsync(d_st_f, h_st.data(), h_st.size() * sizeof(float), cudaMemcpyHostToDevice, s));
    VX_CK(cudaMemcpyAsync(d_u1, h_u1.data(), h_u1.size() * sizeof(float), cudaMemcpyHostToDevice, s));
    VX_CK(cudaMemcpyAsync(d_u2, h_u2.data(), h_u2.size() * sizeof(float), cudaMemcpyHostToDevice, s));
    VX_CK(cudaMemcpyAsync(d_nwa, h_nwa.data(), D_wr * sizeof(float), cudaMemcpyHostToDevice, s));
    VX_CK(cudaMemcpyAsync(d_nwb, h_nwb.data(), D_wr * sizeof(float), cudaMemcpyHostToDevice, s));

    // Single read
    launch_m5_wide_res_write(d_st_ref, 0.9f, 0.8f, 0.7f, 0.3f, 0.4f, 0.5f, d_u1, d_u2, R_wr, D_wr, s);
    launch_m5_wide_res_read_rmsnorm(d_st_ref, 0.5f, 0.3f, 0.2f, d_nwa, 1e-5f, d_oa_ref, R_wr, D_wr, s);
    launch_m5_wide_res_write_read_rmsnorm(d_st_f, 0.9f, 0.8f, 0.7f, 0.3f, 0.4f, 0.5f, d_u1, d_u2,
                                          0.5f, 0.3f, 0.2f, d_nwa, 1e-5f, d_oa_f, R_wr, D_wr, s);

    std::vector<float> a_ref(h_u1.size()), a_f(h_u1.size()), st_ref(h_st.size()), st_f(h_st.size());
    VX_CK(cudaMemcpyAsync(a_ref.data(), d_oa_ref, a_ref.size() * sizeof(float), cudaMemcpyDeviceToHost, s));
    VX_CK(cudaMemcpyAsync(a_f.data(), d_oa_f, a_f.size() * sizeof(float), cudaMemcpyDeviceToHost, s));
    VX_CK(cudaMemcpyAsync(st_ref.data(), d_st_ref, st_ref.size() * sizeof(float), cudaMemcpyDeviceToHost, s));
    VX_CK(cudaMemcpyAsync(st_f.data(), d_st_f, st_f.size() * sizeof(float), cudaMemcpyDeviceToHost, s));
    VX_CK(cudaStreamSynchronize(s));
    double ma = 0.0;
    for (size_t i = 0; i < a_ref.size(); ++i) ma = std::max(ma, std::fabs(static_cast<double>(a_f[i] - a_ref[i])));
    for (size_t i = 0; i < st_ref.size(); ++i) ma = std::max(ma, std::fabs(static_cast<double>(st_f[i] - st_ref[i])));
    check_report(D_wr == 3072 ? "Fused WideRes Write+Read (D=3072)" : "Fused WideRes Write+Read (D=1024)", ma < 1e-5, ma, 0.0);

    // Dual read
    VX_CK(cudaMemcpyAsync(d_st_ref, h_st.data(), h_st.size() * sizeof(float), cudaMemcpyHostToDevice, s));
    VX_CK(cudaMemcpyAsync(d_st_f, h_st.data(), h_st.size() * sizeof(float), cudaMemcpyHostToDevice, s));
    launch_m5_wide_res_write(d_st_ref, 0.9f, 0.8f, 0.7f, 0.3f, 0.4f, 0.5f, d_u1, nullptr, R_wr, D_wr, s);
    launch_m5_wide_res_dual_read_rmsnorm(d_st_ref, 0.5f, 0.3f, 0.2f, d_nwa, 0.2f, 0.5f, 0.3f, d_nwb,
                                         1e-5f, d_oa_ref, d_ob_ref, R_wr, D_wr, s);
    launch_m5_wide_res_write_dual_read_rmsnorm(d_st_f, 0.9f, 0.8f, 0.7f, 0.3f, 0.4f, 0.5f, d_u1, nullptr,
                                               0.5f, 0.3f, 0.2f, d_nwa, 0.2f, 0.5f, 0.3f, d_nwb,
                                               1e-5f, d_oa_f, d_ob_f, R_wr, D_wr, s);
    std::vector<float> b_ref(h_u1.size()), b_f(h_u1.size());
    VX_CK(cudaMemcpyAsync(a_ref.data(), d_oa_ref, a_ref.size() * sizeof(float), cudaMemcpyDeviceToHost, s));
    VX_CK(cudaMemcpyAsync(a_f.data(), d_oa_f, a_f.size() * sizeof(float), cudaMemcpyDeviceToHost, s));
    VX_CK(cudaMemcpyAsync(b_ref.data(), d_ob_ref, b_ref.size() * sizeof(float), cudaMemcpyDeviceToHost, s));
    VX_CK(cudaMemcpyAsync(b_f.data(), d_ob_f, b_f.size() * sizeof(float), cudaMemcpyDeviceToHost, s));
    VX_CK(cudaStreamSynchronize(s));
    double mab = 0.0;
    for (size_t i = 0; i < a_ref.size(); ++i) {
      mab = std::max(mab, std::fabs(static_cast<double>(a_f[i] - a_ref[i])));
      mab = std::max(mab, std::fabs(static_cast<double>(b_f[i] - b_ref[i])));
    }
    check_report(D_wr == 3072 ? "Fused WideRes Write+DualRead (D=3072)" : "Fused WideRes Write+DualRead (D=1024)",
                 mab < 1e-5, mab, 0.0);

    cudaFree(d_st_ref); cudaFree(d_st_f); cudaFree(d_u1); cudaFree(d_u2); cudaFree(d_nwa); cudaFree(d_nwb);
    cudaFree(d_oa_ref); cudaFree(d_ob_ref); cudaFree(d_oa_f); cudaFree(d_ob_f);
  }

  // 8. GPU Logit Penalties + Masked Argmax + 3-Pass Radix Top-K (including all-masked & ties)
  {
    constexpr int R_t = 3, V_l = 4096, v0 = 128, K_req = 16;
    constexpr int mask_stride = (v0 + V_l + 31) / 32;
    uint32_t rng = 0xDEADBEEFu;
    std::vector<float> h_lg(R_t * V_l);
    for (auto& v : h_lg) v = lcg(rng) * 8.0f;
    // Deliberate ties on row 0
    h_lg[50] = 9.5f; h_lg[100] = 9.5f; h_lg[200] = 9.5f;

    std::vector<uint32_t> h_mask(R_t * mask_stride, 0u);
    auto set_bit = [&](int r, int gid) { h_mask[r * mask_stride + (gid >> 5)] |= (1u << (gid & 31)); };
    // Row 0: every 3rd token allowed + tied tokens 50,100,200
    for (int i = 0; i < V_l; ++i) if ((i % 3) == 0 || i == 50 || i == 100 || i == 200) set_bit(0, v0 + i);
    // Row 1: only 5 tokens allowed (exercises total_valid <= K_req fast path!)
    for (int i : {7, 99, 512, 1024, 4095}) set_bit(1, v0 + i);
    // Row 2: 0 tokens allowed (exercises all-masked -> -1 / cnt==0 path!)

    std::vector<M5PenaltyDesc> h_pen(R_t);
    h_pen[0].n = 2;
    h_pen[0].repeat_penalty = 1.25f;
    h_pen[0].presence_penalty = 0.5f;
    h_pen[0].frequency_penalty = 0.2f;
    h_pen[0].ids[0] = v0 + 50; h_pen[0].cnts[0] = 2;
    h_pen[0].ids[1] = v0 + 200; h_pen[0].cnts[1] = 1;

    // CPU reference
    std::vector<float> cpu_lg = h_lg;
    for (int r = 0; r < R_t; ++r) {
      for (int t = 0; t < h_pen[r].n; ++t) {
        const int loc = h_pen[r].ids[t] - v0;
        if (loc >= 0 && loc < V_l) {
          float& v = cpu_lg[r * V_l + loc];
          v = (v > 0.0f) ? (v / h_pen[r].repeat_penalty) : (v * h_pen[r].repeat_penalty);
          v -= static_cast<float>(h_pen[r].cnts[t]) * h_pen[r].frequency_penalty + h_pen[r].presence_penalty;
        }
      }
    }

    float *d_lg = nullptr, *d_mv = nullptr, *d_tkv = nullptr;
    int32_t *d_am = nullptr, *d_tki = nullptr, *d_tkc = nullptr;
    uint32_t* d_mask = nullptr;
    M5PenaltyDesc* d_pen = nullptr;
    VX_CK(cudaMalloc(&d_lg, h_lg.size() * sizeof(float)));
    VX_CK(cudaMalloc(&d_mv, R_t * sizeof(float)));
    VX_CK(cudaMalloc(&d_am, R_t * sizeof(int32_t)));
    VX_CK(cudaMalloc(&d_tkv, R_t * K_req * sizeof(float)));
    VX_CK(cudaMalloc(&d_tki, R_t * K_req * sizeof(int32_t)));
    VX_CK(cudaMalloc(&d_tkc, R_t * sizeof(int32_t)));
    VX_CK(cudaMalloc(&d_mask, h_mask.size() * sizeof(uint32_t)));
    VX_CK(cudaMalloc(&d_pen, R_t * sizeof(M5PenaltyDesc)));
    VX_CK(cudaMemcpyAsync(d_lg, h_lg.data(), h_lg.size() * sizeof(float), cudaMemcpyHostToDevice, s));
    VX_CK(cudaMemcpyAsync(d_mask, h_mask.data(), h_mask.size() * sizeof(uint32_t), cudaMemcpyHostToDevice, s));
    VX_CK(cudaMemcpyAsync(d_pen, h_pen.data(), R_t * sizeof(M5PenaltyDesc), cudaMemcpyHostToDevice, s));

    launch_m5_apply_logit_penalties(d_lg, R_t, V_l, v0, d_pen, s);
    launch_m5_argmax(d_lg, R_t, V_l, v0, d_mv, d_am, s, d_mask, mask_stride);
    launch_m5_logits_topk(d_lg, R_t, V_l, v0, K_req, d_mask, mask_stride, d_tkv, d_tki, d_tkc, s);

    std::vector<float> o_mv(R_t), o_tkv(R_t * K_req);
    std::vector<int32_t> o_am(R_t), o_tki(R_t * K_req), o_tkc(R_t);
    VX_CK(cudaMemcpyAsync(o_mv.data(), d_mv, R_t * sizeof(float), cudaMemcpyDeviceToHost, s));
    VX_CK(cudaMemcpyAsync(o_am.data(), d_am, R_t * sizeof(int32_t), cudaMemcpyDeviceToHost, s));
    VX_CK(cudaMemcpyAsync(o_tkv.data(), d_tkv, o_tkv.size() * sizeof(float), cudaMemcpyDeviceToHost, s));
    VX_CK(cudaMemcpyAsync(o_tki.data(), d_tki, o_tki.size() * sizeof(int32_t), cudaMemcpyDeviceToHost, s));
    VX_CK(cudaMemcpyAsync(o_tkc.data(), d_tkc, R_t * sizeof(int32_t), cudaMemcpyDeviceToHost, s));
    VX_CK(cudaStreamSynchronize(s));

    bool ok_tk = true;
    for (int r = 0; r < R_t; ++r) {
      std::vector<std::pair<float, int32_t>> cand;
      for (int i = 0; i < V_l; ++i) {
        const int gid = v0 + i;
        if ((h_mask[r * mask_stride + (gid >> 5)] & (1u << (gid & 31))) != 0u) {
          cand.emplace_back(cpu_lg[r * V_l + i], gid);
        }
      }
      std::sort(cand.begin(), cand.end(), [](const auto& a, const auto& b) {
        if (a.first != b.first) return a.first > b.first;
        return a.second < b.second;
      });
      const int exp_cnt = std::min<int>(K_req, static_cast<int>(cand.size()));
      const int32_t exp_am = cand.empty() ? -1 : cand[0].second;
      if (o_am[r] != exp_am || o_tkc[r] != exp_cnt) ok_tk = false;
      std::vector<std::pair<float, int32_t>> got;
      for (int k = 0; k < o_tkc[r]; ++k) got.emplace_back(o_tkv[r * K_req + k], o_tki[r * K_req + k]);
      std::sort(got.begin(), got.end(), [](const auto& a, const auto& b) {
        if (a.first != b.first) return a.first > b.first;
        return a.second < b.second;
      });
      for (int k = 0; k < exp_cnt && ok_tk; ++k) {
        if (got[k].second != cand[k].second || std::fabs(got[k].first - cand[k].first) > 1e-5f) ok_tk = false;
      }
    }
    check_report("Logit penalties + masked argmax + topk", ok_tk, ok_tk ? 0.0 : 1.0, 0.0);

    cudaFree(d_lg); cudaFree(d_mv); cudaFree(d_am); cudaFree(d_tkv); cudaFree(d_tki); cudaFree(d_tkc);
    cudaFree(d_mask); cudaFree(d_pen);
  }

  // 9. All 7 KvModes (F32/F16/K32V16/Int8/K16V8/K8V4/Q4) MQA Decode + Prefill (Dense & Sparse)
  {
    constexpr int T_kv = 36, Q_l = 4, D_kv = 256, topk_s = 16;
    uint32_t rng = 0xABCDEF01u;
    std::vector<float> h_k(T_kv * D_kv), h_v(T_kv * D_kv), h_q(T_kv * Q_l * D_kv);
    for (auto& v : h_k) v = lcg(rng) * 0.7f;
    for (auto& v : h_v) v = lcg(rng) * 0.7f;
    for (auto& v : h_q) v = lcg(rng) * 0.7f;
    std::vector<int32_t> h_sids(T_kv, 0), h_pids(T_kv), h_sidx(T_kv * topk_s);
    for (int t = 0; t < T_kv; ++t) {
      h_pids[t] = t;
      for (int j = 0; j < topk_s; ++j) h_sidx[t * topk_s + j] = (j * 2) % (t + 1);
    }

    float *d_k = nullptr, *d_v = nullptr, *d_q = nullptr, *d_sp = nullptr, *d_out_dec = nullptr, *d_out_pre = nullptr, *d_out_sp = nullptr;
    int32_t *d_sids = nullptr, *d_pids = nullptr, *d_sidx = nullptr;
    VX_CK(cudaMalloc(&d_k, h_k.size() * sizeof(float)));
    VX_CK(cudaMalloc(&d_v, h_v.size() * sizeof(float)));
    VX_CK(cudaMalloc(&d_q, h_q.size() * sizeof(float)));
    VX_CK(cudaMalloc(&d_sp, static_cast<size_t>(16) * Q_l * 258 * sizeof(float)));
    VX_CK(cudaMalloc(&d_out_dec, static_cast<size_t>(Q_l) * D_kv * sizeof(float)));
    VX_CK(cudaMalloc(&d_out_pre, h_q.size() * sizeof(float)));
    VX_CK(cudaMalloc(&d_out_sp, h_q.size() * sizeof(float)));
    VX_CK(cudaMalloc(&d_sids, T_kv * sizeof(int32_t)));
    VX_CK(cudaMalloc(&d_pids, T_kv * sizeof(int32_t)));
    VX_CK(cudaMalloc(&d_sidx, h_sidx.size() * sizeof(int32_t)));
    VX_CK(cudaMemcpyAsync(d_k, h_k.data(), h_k.size() * sizeof(float), cudaMemcpyHostToDevice, s));
    VX_CK(cudaMemcpyAsync(d_v, h_v.data(), h_v.size() * sizeof(float), cudaMemcpyHostToDevice, s));
    VX_CK(cudaMemcpyAsync(d_q, h_q.data(), h_q.size() * sizeof(float), cudaMemcpyHostToDevice, s));
    VX_CK(cudaMemcpyAsync(d_sids, h_sids.data(), T_kv * sizeof(int32_t), cudaMemcpyHostToDevice, s));
    VX_CK(cudaMemcpyAsync(d_pids, h_pids.data(), T_kv * sizeof(int32_t), cudaMemcpyHostToDevice, s));
    VX_CK(cudaMemcpyAsync(d_sidx, h_sidx.data(), h_sidx.size() * sizeof(int32_t), cudaMemcpyHostToDevice, s));

    const KvMode modes[7] = {KvMode::F32, KvMode::F16, KvMode::K32V16, KvMode::Int8, KvMode::K16V8, KvMode::K8V4, KvMode::Q4};
    const double tols[7]  = {1e-5,        5e-3,        5e-3,           3e-2,         3e-2,          1.5e-1,       2.0e-1};
    std::vector<float> ref_dec(Q_l * D_kv), ref_pre(h_q.size()), ref_sp(h_q.size());

    for (int mi = 0; mi < 7; ++mi) {
      const KvMode km = modes[mi];
      const size_t k_bytes = kv_k_span_bytes(km, static_cast<size_t>(T_kv) * D_kv);
      const size_t v_bytes = kv_v_span_bytes(km, static_cast<size_t>(T_kv) * D_kv);
      const size_t ks_bytes = kv_k_scale_span_bytes(km, static_cast<size_t>(T_kv) * D_kv);
      const size_t vs_bytes = kv_v_scale_span_bytes(km, static_cast<size_t>(T_kv) * D_kv);
      void *d_kp = nullptr, *d_vp = nullptr, *d_ks = nullptr, *d_vs = nullptr;
      VX_CK(cudaMalloc(&d_kp, k_bytes));
      VX_CK(cudaMalloc(&d_vp, v_bytes));
      if (ks_bytes > 0) VX_CK(cudaMalloc(&d_ks, ks_bytes));
      if (vs_bytes > 0) VX_CK(cudaMalloc(&d_vs, vs_bytes));

      launch_m5_kv_append(d_k, d_v, nullptr, d_kp, d_vp, nullptr, d_sids, d_pids, T_kv, T_kv, 1, 0, km, s, d_ks, d_vs);
      launch_m5_mqa_decode(d_q + static_cast<size_t>(T_kv - 1) * Q_l * D_kv, d_kp, d_vp,
                           d_sids + (T_kv - 1), d_pids + (T_kv - 1), nullptr, topk_s,
                           1, Q_l, T_kv, 1, 0, T_kv, km, d_sp, d_out_dec, s, 0, d_ks, d_vs);
      launch_m5_mqa_prefill(d_q, d_kp, d_vp, nullptr, topk_s, T_kv, 0, Q_l, km, d_out_pre, s, d_ks, d_vs);
      launch_m5_mqa_prefill(d_q, d_kp, d_vp, d_sidx, topk_s, T_kv, 0, Q_l, km, d_out_sp, s, d_ks, d_vs);

      std::vector<float> o_dec(Q_l * D_kv), o_pre(h_q.size()), o_sp(h_q.size());
      VX_CK(cudaMemcpyAsync(o_dec.data(), d_out_dec, o_dec.size() * sizeof(float), cudaMemcpyDeviceToHost, s));
      VX_CK(cudaMemcpyAsync(o_pre.data(), d_out_pre, o_pre.size() * sizeof(float), cudaMemcpyDeviceToHost, s));
      VX_CK(cudaMemcpyAsync(o_sp.data(), d_out_sp, o_sp.size() * sizeof(float), cudaMemcpyDeviceToHost, s));
      VX_CK(cudaStreamSynchronize(s));

      if (mi == 0) {
        ref_dec = o_dec; ref_pre = o_pre; ref_sp = o_sp;
        // Verify decode row (T_kv-1) matches prefill last row bit-near-identically
        double md = 0.0;
        for (size_t i = 0; i < ref_dec.size(); ++i)
          md = std::max(md, std::fabs(static_cast<double>(ref_dec[i] - ref_pre[static_cast<size_t>(T_kv - 1) * Q_l * D_kv + i])));
        check_report("KV F32 MQA decode vs prefill", md < 1e-5, md, 0.0);
      } else {
        auto rel = [](const std::vector<float>& a, const std::vector<float>& b) {
          double e2 = 0.0, r2 = 0.0;
          for (size_t i = 0; i < a.size(); ++i) {
            const double d = static_cast<double>(a[i]) - static_cast<double>(b[i]);
            e2 += d * d;
            r2 += static_cast<double>(b[i]) * static_cast<double>(b[i]);
          }
          return std::sqrt(e2 / std::max(r2, 1e-12));
        };
        const double r_dec = rel(o_dec, ref_dec);
        const double r_pre = rel(o_pre, ref_pre);
        const double r_sp = rel(o_sp, ref_sp);
        const double worst = std::max({r_dec, r_pre, r_sp});
        check_report((std::string("KV ") + kv_mode_name(km) + " MQA dec/pre/sparse vs F32").c_str(),
                     worst < tols[mi], r_dec, worst);
      }
      cudaFree(d_kp); cudaFree(d_vp);
      if (d_ks) cudaFree(d_ks);
      if (d_vs) cudaFree(d_vs);
    }

    cudaFree(d_k); cudaFree(d_v); cudaFree(d_q); cudaFree(d_sp);
    cudaFree(d_out_dec); cudaFree(d_out_pre); cudaFree(d_out_sp);
    cudaFree(d_sids); cudaFree(d_pids); cudaFree(d_sidx);
  }

  cudaStreamDestroy(s);
  return fails;
}

}  // namespace vx::mistral5::kern
