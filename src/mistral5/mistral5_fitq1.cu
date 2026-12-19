// Native Ampere sm_80/sm_86 CUDA kernels for Morrowmake FITQ 1.0 (.fitq) containers.
#include "mistral5/mistral5_fitq1.cuh"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <vector>

#include "core/error.h"
#include "fitq/fitq_file.h"
#include "gpu/arch_policy.cuh"
#include "kern/kcommon.cuh"

namespace vx::mistral5::fitq1 {
namespace {

__device__ constexpr uint32_t kSyAvK[4] = {0x229C08B7u, 0x1721C301u, 0x1CBE79B1u, 0xEF93FDEDu};
__device__ constexpr uint32_t kFitqK0[4] = {0xA4B0A0D3u, 0x56A38BFBu, 0x67BC822Du, 0xED744423u};
__device__ constexpr uint32_t kFitqK1[4] = {0xCA260199u, 0xE0A3BAE7u, 0x30541CA5u, 0x6764AA37u};

template <int CODE>
struct CodeTraits;

template <> struct CodeTraits<kCodeT2> {
  static constexpr int W = 16;
  static constexpr int kS = 8;
  static constexpr int L = 32;
  static constexpr int c256 = 32347;
  static constexpr bool is_split = false;
  static constexpr int W_c = 16;
};
template <> struct CodeTraits<kCodeT2P5> {
  static constexpr int W = 20;
  static constexpr int kS = 10;
  static constexpr int L = 32;
  static constexpr int c256 = 32347;
  static constexpr bool is_split = false;
  static constexpr int W_c = 20;
};
template <> struct CodeTraits<kCodeT3> {
  static constexpr int W = 24;
  static constexpr int kS = 12;
  static constexpr int L = 32;
  static constexpr int c256 = 32347;
  static constexpr bool is_split = false;
  static constexpr int W_c = 24;
};
template <> struct CodeTraits<kCodeT3P5> {
  static constexpr int W = 28;
  static constexpr int kS = 6;
  static constexpr int L = 24;
  static constexpr int c256 = 5376;
  static constexpr bool is_split = true;
  static constexpr int W_c = 12;
  static constexpr int f_bits = 2;
  static constexpr bool is_q2 = true;
  static constexpr int sc = 1;
  static constexpr int delta = 4;
};
template <> struct CodeTraits<kCodeT4> {
  static constexpr int W = 32;
  static constexpr int kS = 8;
  static constexpr int L = 32;
  static constexpr int c256 = 7296;
  static constexpr bool is_split = true;
  static constexpr int W_c = 16;
  static constexpr int f_bits = 2;
  static constexpr bool is_q2 = false;
  static constexpr int sc = 1;
  static constexpr int delta = 4;
};
template <> struct CodeTraits<kCodeT5> {
  static constexpr int W = 40;
  static constexpr int kS = 8;
  static constexpr int L = 32;
  static constexpr int c256 = 29312;
  static constexpr bool is_split = true;
  static constexpr int W_c = 16;
  static constexpr int f_bits = 3;
  static constexpr bool is_q2 = false;
  static constexpr int sc = 4;
  static constexpr int delta = 7;
};
template <> struct CodeTraits<kCodeT6> {
  static constexpr int W = 48;
  static constexpr int kS = 8;
  static constexpr int L = 32;
  static constexpr int c256 = 28800;
  static constexpr bool is_split = true;
  static constexpr int W_c = 16;
  static constexpr int f_bits = 4;
  static constexpr bool is_q2 = false;
  static constexpr int sc = 4;
  static constexpr int delta = 3;
};

__device__ __forceinline__ float fitq1_f16(uint16_t bits) {
  return __half2float(__ushort_as_half(static_cast<unsigned short>(bits)));
}

__device__ __forceinline__ int32_t dp4a_u8s8(uint32_t u8_4, int32_t s8_4, int32_t acc) {
  int32_t out = acc;
  asm volatile("dp4a.u32.s32 %0, %1, %2, %3;" : "=r"(out) : "r"(u8_4), "r"(s8_4), "r"(acc));
  return out;
}

__device__ __forceinline__ float clamped_relu2(float x, float clamp_c) {
  if (x <= 0.0f) return 0.0f;
  if (clamp_c > 0.0f) {
    const float y = clamp_c * tanhf(x / clamp_c);
    return y * y;
  }
  return x * x;
}

__device__ __forceinline__ float sign_mul(const uint32_t* bits, int idx) {
  if (!bits) return 1.0f;
  return ((__ldg(bits + (idx >> 5)) >> (idx & 31)) & 1u) ? -1.0f : 1.0f;
}

// Decode 4 u8 weights (packed in one u32) for step `step` (0..63) of a 16x16 FITQ 1.0 tile in smem.
template <int CODE>
__device__ __forceinline__ uint32_t decode_tile_step_smem(const uint32_t* sm_tile, int step) {
  using T = CodeTraits<CODE>;
  constexpr int B_c = 64 * T::kS;
  int s0 = (step + 1) * T::kS - T::L;
  if (s0 < 0) s0 += B_c;
  const int j = s0 >> 5;
  const int off = s0 & 31;
  const int j1 = (j + 1 == T::W_c) ? 0 : (j + 1);
  const uint32_t w_hi = sm_tile[j];
  const uint32_t w_lo = sm_tile[j1];
  uint32_t state = __funnelshift_l(w_lo, w_hi, static_cast<uint32_t>(off));
  if constexpr (T::L == 24) state >>= 8;

  if constexpr (!T::is_split) {
    const uint32_t r1 = state * kSyAvK[step & 3];
    return (r1 & 0x87878787u) * 0x11u + r1;
  } else {
    const uint32_t* wf = sm_tile + T::W_c;
    uint32_t f = 0;
    if constexpr (T::f_bits == 2) {
      f = (wf[step >> 2] >> (2 * (step & 3))) & 0x03030303u;
    } else if constexpr (T::f_bits == 4) {
      f = (wf[step >> 1] >> (4 * (step & 1))) & 0x0F0F0F0Fu;
    } else {
      // f_bits == 3
      const int g = step >> 3;
      const int s = step & 7;
      const uint32_t w0 = wf[3 * g];
      const uint32_t w1 = wf[3 * g + 1];
      const uint32_t w2 = wf[3 * g + 2];
      if (s == 0) f = w0 & 0x07070707u;
      else if (s == 1) f = (w0 >> 3) & 0x07070707u;
      else if (s == 2) f = w1 & 0x07070707u;
      else if (s == 3) f = (w1 >> 3) & 0x07070707u;
      else if (s == 4) f = w2 & 0x07070707u;
      else if (s == 5) f = (w2 >> 3) & 0x07070707u;
      else if (s == 6) f = ((w0 >> 6) & 0x03030303u) | ((w1 >> 4) & 0x04040404u);
      else f = ((w1 >> 7) & 0x01010101u) | ((w2 >> 5) & 0x06060606u);
    }
    const uint32_t A = state * kFitqK0[step & 3];
    uint32_t c = (A & 0x0F0F0F0Fu) + ((A >> 4) & 0x0F0F0F0Fu);
    if constexpr (!T::is_q2) {
      const uint32_t B_ = state * kFitqK1[step & 3];
      c += (B_ & 0x0F0F0F0Fu);
    }
    return static_cast<uint32_t>(T::sc) * c + static_cast<uint32_t>(T::delta) * f;
  }
}

template <int W>
__device__ __forceinline__ void load_tile_warp(const uint32_t* src, uint32_t* sm_tile, int lane) {
  constexpr int W4 = W >> 2;  // W is 16/20/24/28/32/40/48; src is >=16B aligned
  if (lane < W4) {
    const uint4 v = __ldg(reinterpret_cast<const uint4*>(src) + lane);
    const int base = lane << 2;
    sm_tile[base + 0] = v.x;
    sm_tile[base + 1] = v.y;
    sm_tile[base + 2] = v.z;
    sm_tile[base + 3] = v.w;
  }
}

__device__ __forceinline__ float fitq1_epilogue_scale(int32_t acc, int32_t sum_a, int32_t c256,
                                                      float x_scale, float sr_unit) {
  const int64_t centered =
      256LL * static_cast<int64_t>(acc) - static_cast<int64_t>(c256) * static_cast<int64_t>(sum_a);
  return static_cast<float>(centered) * (1.0f / 256.0f) * x_scale * sr_unit;
}

// ---- 1. Input Rotation R_in(x) + A8 Quantization / Exact FP32 Rotation ----

// Shared helper: in-CTA Sylvester FWHT of block size `b` (1..4096) in `sm[0..b-1]` using 256 threads.
__device__ __forceinline__ void cta_fwht_256(float* sm, int b, int tid) {
  if (b <= 1) return;
  const int half_b = b >> 1;
  for (int h = 1; h < b; h <<= 1) {
    const int mask = h - 1;
    for (int t = tid; t < half_b; t += 256) {
      const int lo = ((t & ~mask) << 1) | (t & mask);
      const int hi = lo | h;
      const float a = sm[lo];
      const float c = sm[hi];
      sm[lo] = a + c;
      sm[hi] = a - c;
    }
    __syncthreads();
  }
  const float inv_s = rsqrtf(static_cast<float>(b));
  for (int i = tid; i < b; i += 256) {
    sm[i] *= inv_s;
  }
  __syncthreads();
}

__device__ __forceinline__ float cta_reduce_max_256(float v, float* sm_red, int tid) {
  const int warp = tid >> 5;
  const int lane = tid & 31;
  for (int o = 16; o > 0; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xFFFFFFFFu, v, o));
  if (lane == 0) sm_red[warp] = v;
  __syncthreads();
  if (warp == 0) {
    float x = (lane < 8) ? sm_red[lane] : 0.0f;
    for (int o = 4; o > 0; o >>= 1) x = fmaxf(x, __shfl_xor_sync(0xFFFFFFFFu, x, o));
    if (lane == 0) sm_red[0] = x;
  }
  __syncthreads();
  return sm_red[0];
}

__device__ __forceinline__ int32_t cta_reduce_sum_i32_256(int32_t v, int32_t* sm_red, int tid) {
  const int warp = tid >> 5;
  const int lane = tid & 31;
  for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xFFFFFFFFu, v, o);
  if (lane == 0) sm_red[warp] = v;
  __syncthreads();
  if (warp == 0) {
    int32_t x = (lane < 8) ? sm_red[lane] : 0;
    for (int o = 4; o > 0; o >>= 1) x += __shfl_xor_sync(0xFFFFFFFFu, x, o);
    if (lane == 0) sm_red[0] = x;
  }
  __syncthreads();
  return sm_red[0];
}

template <bool ExactOnly>
__global__ void __launch_bounds__(256) m5_fitq1_rot_row_kernel(
    const float* __restrict__ x, const uint32_t* __restrict__ sign_in,
    int R, int K, int rot_in, bool apply_relu2, float clamp_c,
    int8_t* __restrict__ x_i8, float* __restrict__ x_scale, int32_t* __restrict__ x_sum,
    float* __restrict__ f32_buf) {
  extern __shared__ float sm_dyn[];
  __shared__ float sm_rmax[8];
  __shared__ int32_t sm_rsum[8];

  const int row = static_cast<int>(blockIdx.x);
  if (row >= R) return;
  const int tid = static_cast<int>(threadIdx.x);
  const float* xrow = x + static_cast<int64_t>(row) * K;
  const int b = (rot_in > 1) ? rot_in : 1;

  if constexpr (ExactOnly) {
    float* dst = f32_buf + static_cast<int64_t>(row) * K;
    if (b == 1) {
      for (int i = tid; i < K; i += 256) {
        float v = __ldg(xrow + i);
        if (apply_relu2) v = clamped_relu2(v, clamp_c);
        dst[i] = v;
      }
      return;
    }
    for (int blk = 0; blk < K; blk += b) {
      for (int i = tid; i < b; i += 256) {
        float v = __ldg(xrow + blk + i);
        if (apply_relu2) v = clamped_relu2(v, clamp_c);
        sm_dyn[i] = v * sign_mul(sign_in, blk + i);
      }
      __syncthreads();
      cta_fwht_256(sm_dyn, b, tid);
      for (int i = tid; i < b; i += 256) {
        dst[blk + i] = sm_dyn[i];
      }
      __syncthreads();
    }
    return;
  } else {
    float loc_max = 0.0f;
    // Fast 100%-smem path for K <= 4096 (<= 16 KB smem -> 0 B register spill, 3-6 CTAs/SM!).
    if (K <= 4096) {
      if (b == 1) {
        for (int i = tid; i < K; i += 256) {
          float v = __ldg(xrow + i);
          if (apply_relu2) v = clamped_relu2(v, clamp_c);
          sm_dyn[i] = v;
          loc_max = fmaxf(loc_max, fabsf(v));
        }
        __syncthreads();
      } else {
        for (int blk = 0; blk < K; blk += b) {
          float* sb = sm_dyn + blk;
          for (int i = tid; i < b; i += 256) {
            float v = __ldg(xrow + blk + i);
            if (apply_relu2) v = clamped_relu2(v, clamp_c);
            sb[i] = v * sign_mul(sign_in, blk + i);
          }
          __syncthreads();
          cta_fwht_256(sb, b, tid);
          for (int i = tid; i < b; i += 256) {
            loc_max = fmaxf(loc_max, fabsf(sb[i]));
          }
        }
      }
      const float amax = fmaxf(cta_reduce_max_256(loc_max, sm_rmax, tid), 1e-8f);
      const float inv_s = 127.0f / amax;
      int8_t* dst = x_i8 + static_cast<int64_t>(row) * K;
      int32_t loc_sum = 0;
      for (int i = tid; i < K; i += 256) {
        const int q = max(-127, min(127, __float2int_rn(sm_dyn[i] * inv_s)));
        dst[i] = static_cast<int8_t>(q);
        loc_sum += q;
      }
      const int32_t tot_sum = cta_reduce_sum_i32_256(loc_sum, sm_rsum, tid);
      if (tid == 0) {
        x_scale[row] = amax * (1.0f / 127.0f);
        x_sum[row] = tot_sum;
      }
      return;
    }

    // Large-K path (K > 4096, e.g., dense ffn.w2 K=12288): stage x_rot in f32_buf, then quantize.
    float* tmp = f32_buf + static_cast<int64_t>(row) * K;
    if (b == 1) {
      for (int i = tid; i < K; i += 256) {
        float v = __ldg(xrow + i);
        if (apply_relu2) v = clamped_relu2(v, clamp_c);
        tmp[i] = v;
        loc_max = fmaxf(loc_max, fabsf(v));
      }
    } else {
      for (int blk = 0; blk < K; blk += b) {
        for (int i = tid; i < b; i += 256) {
          float v = __ldg(xrow + blk + i);
          if (apply_relu2) v = clamped_relu2(v, clamp_c);
          sm_dyn[i] = v * sign_mul(sign_in, blk + i);
        }
        __syncthreads();
        cta_fwht_256(sm_dyn, b, tid);
        for (int i = tid; i < b; i += 256) {
          const float v = sm_dyn[i];
          tmp[blk + i] = v;
          loc_max = fmaxf(loc_max, fabsf(v));
        }
        __syncthreads();
      }
    }
    const float amax = fmaxf(cta_reduce_max_256(loc_max, sm_rmax, tid), 1e-8f);
    const float inv_s = 127.0f / amax;
    int8_t* dst = x_i8 + static_cast<int64_t>(row) * K;
    int32_t loc_sum = 0;
    for (int i = tid; i < K; i += 256) {
      const int q = max(-127, min(127, __float2int_rn(tmp[i] * inv_s)));
      dst[i] = static_cast<int8_t>(q);
      loc_sum += q;
    }
    const int32_t tot_sum = cta_reduce_sum_i32_256(loc_sum, sm_rsum, tid);
    if (tid == 0) {
      x_scale[row] = amax * (1.0f / 127.0f);
      x_sum[row] = tot_sum;
    }
  }
}

// Grouped MoE per-expert input rotation (each expert g has its own sign_in & rot_in in dn_descs[g]).
template <bool ExactOnly>
__global__ void __launch_bounds__(256) m5_fitq1_moe_rot_cell_kernel(
    const float* __restrict__ h_in, const Fitq1ExpertDesc* __restrict__ dn_descs,
    const int32_t* __restrict__ starts, int ng_max, int cells_max, int K,
    bool apply_relu2, float clamp_c,
    int8_t* __restrict__ x_i8, float* __restrict__ x_scale, int32_t* __restrict__ x_sum,
    float* __restrict__ f32_buf, const int32_t* __restrict__ d_counts) {
  extern __shared__ float sm_dyn[];
  __shared__ float sm_rmax[8];
  __shared__ int32_t sm_rsum[8];
  __shared__ int sm_g;

  const int ng = d_counts ? d_counts[0] : ng_max;
  const int n_cells = d_counts ? d_counts[1] : cells_max;
  const int cell = static_cast<int>(blockIdx.x);
  if (cell >= n_cells || ng <= 0) return;

  const int tid = static_cast<int>(threadIdx.x);
  if (tid == 0) {
    int lo = 0, hi = ng - 1;
    while (lo < hi) {
      const int mid = (lo + hi + 1) >> 1;
      if (starts[mid] <= cell) lo = mid;
      else hi = mid - 1;
    }
    sm_g = lo;
  }
  __syncthreads();
  const int g = sm_g;
  const uint32_t* sign_in = dn_descs[g].sign_in;
  const int b = (dn_descs[g].rot_in > 1) ? static_cast<int>(dn_descs[g].rot_in) : 1;
  const float* xrow = h_in + static_cast<int64_t>(cell) * K;

  if constexpr (ExactOnly) {
    float* dst = f32_buf + static_cast<int64_t>(cell) * K;
    if (b == 1) {
      for (int i = tid; i < K; i += 256) {
        float v = __ldg(xrow + i);
        if (apply_relu2) v = clamped_relu2(v, clamp_c);
        dst[i] = v;
      }
      return;
    }
    for (int blk = 0; blk < K; blk += b) {
      for (int i = tid; i < b; i += 256) {
        float v = __ldg(xrow + blk + i);
        if (apply_relu2) v = clamped_relu2(v, clamp_c);
        sm_dyn[i] = v * sign_mul(sign_in, blk + i);
      }
      __syncthreads();
      cta_fwht_256(sm_dyn, b, tid);
      for (int i = tid; i < b; i += 256) dst[blk + i] = sm_dyn[i];
      __syncthreads();
    }
    return;
  } else {
    float loc_max = 0.0f;
    if (K <= 4096) {
      if (b == 1) {
        for (int i = tid; i < K; i += 256) {
          float v = __ldg(xrow + i);
          if (apply_relu2) v = clamped_relu2(v, clamp_c);
          sm_dyn[i] = v;
          loc_max = fmaxf(loc_max, fabsf(v));
        }
        __syncthreads();
      } else {
        for (int blk = 0; blk < K; blk += b) {
          float* sb = sm_dyn + blk;
          for (int i = tid; i < b; i += 256) {
            float v = __ldg(xrow + blk + i);
            if (apply_relu2) v = clamped_relu2(v, clamp_c);
            sb[i] = v * sign_mul(sign_in, blk + i);
          }
          __syncthreads();
          cta_fwht_256(sb, b, tid);
          for (int i = tid; i < b; i += 256) {
            loc_max = fmaxf(loc_max, fabsf(sb[i]));
          }
        }
      }
      const float amax = fmaxf(cta_reduce_max_256(loc_max, sm_rmax, tid), 1e-8f);
      const float inv_s = 127.0f / amax;
      int8_t* dst = x_i8 + static_cast<int64_t>(cell) * K;
      int32_t loc_sum = 0;
      for (int i = tid; i < K; i += 256) {
        const int q = max(-127, min(127, __float2int_rn(sm_dyn[i] * inv_s)));
        dst[i] = static_cast<int8_t>(q);
        loc_sum += q;
      }
      const int32_t tot_sum = cta_reduce_sum_i32_256(loc_sum, sm_rsum, tid);
      if (tid == 0) {
        x_scale[cell] = amax * (1.0f / 127.0f);
        x_sum[cell] = tot_sum;
      }
      return;
    }
    float* tmp = f32_buf + static_cast<int64_t>(cell) * K;
    for (int blk = 0; blk < K; blk += b) {
      for (int i = tid; i < b; i += 256) {
        float v = __ldg(xrow + blk + i);
        if (apply_relu2) v = clamped_relu2(v, clamp_c);
        sm_dyn[i] = (b > 1) ? (v * sign_mul(sign_in, blk + i)) : v;
      }
      __syncthreads();
      if (b > 1) cta_fwht_256(sm_dyn, b, tid);
      for (int i = tid; i < b; i += 256) {
        const float v = sm_dyn[i];
        tmp[blk + i] = v;
        loc_max = fmaxf(loc_max, fabsf(v));
      }
      __syncthreads();
    }
    const float amax = fmaxf(cta_reduce_max_256(loc_max, sm_rmax, tid), 1e-8f);
    const float inv_s = 127.0f / amax;
    int8_t* dst = x_i8 + static_cast<int64_t>(cell) * K;
    int32_t loc_sum = 0;
    for (int i = tid; i < K; i += 256) {
      const int q = max(-127, min(127, __float2int_rn(tmp[i] * inv_s)));
      dst[i] = static_cast<int8_t>(q);
      loc_sum += q;
    }
    const int32_t tot_sum = cta_reduce_sum_i32_256(loc_sum, sm_rsum, tid);
    if (tid == 0) {
      x_scale[cell] = amax * (1.0f / 127.0f);
      x_sum[cell] = tot_sum;
    }
  }
}

// ---- 2. Output Inverse Rotation R_out^-1(y~) = sigma_out * had_b(y~) ----

__device__ __forceinline__ void warp_fwht128_in_reg(float& v0, float& v1, float& v2, float& v3, int lane) {
  // Stage h=1 (pairs (0,1), (2,3))
  {
    const float a0 = v0 + v1, b0 = v0 - v1;
    const float a1 = v2 + v3, b1 = v2 - v3;
    v0 = a0; v1 = b0; v2 = a1; v3 = b1;
  }
  // Stage h=2 (pairs (0,2), (1,3))
  {
    const float a0 = v0 + v2, b0 = v0 - v2;
    const float a1 = v1 + v3, b1 = v1 - v3;
    v0 = a0; v1 = a1; v2 = b0; v3 = b1;
  }
  // Stages h=4, 8, 16, 32, 64 across warp lanes (masks 1, 2, 4, 8, 16)
#pragma unroll
  for (int m = 1; m <= 16; m <<= 1) {
    const bool hi = (lane & m) != 0;
    const float p0 = __shfl_xor_sync(0xFFFFFFFFu, v0, m);
    const float p1 = __shfl_xor_sync(0xFFFFFFFFu, v1, m);
    const float p2 = __shfl_xor_sync(0xFFFFFFFFu, v2, m);
    const float p3 = __shfl_xor_sync(0xFFFFFFFFu, v3, m);
    v0 = hi ? (p0 - v0) : (v0 + p0);
    v1 = hi ? (p1 - v1) : (v1 + p1);
    v2 = hi ? (p2 - v2) : (v2 + p2);
    v3 = hi ? (p3 - v3) : (v3 + p3);
  }
  constexpr float kInvSqrt128 = 0.08838834764831844f;
  v0 *= kInvSqrt128;
  v1 *= kInvSqrt128;
  v2 *= kInvSqrt128;
  v3 *= kInvSqrt128;
}

__global__ void __launch_bounds__(128) m5_fitq1_inv_rot128_kernel(
    const float* __restrict__ y_in, const uint32_t* __restrict__ out_signs,
    int R, int M, int ld_in, int ld_out, bool add_to_y, float* __restrict__ y_out,
    float* __restrict__ y_out2 = nullptr, int ld_out2 = 0, int split_m = 0) {
  const int nblk = M >> 7;
  const int wid = static_cast<int>(blockIdx.x) * 4 + (static_cast<int>(threadIdx.x) >> 5);
  if (wid >= R * nblk) return;
  const int lane = static_cast<int>(threadIdx.x) & 31;
  const int r = wid / nblk;
  const int blk = wid - r * nblk;
  const int col0 = blk * 128 + lane * 4;

  const bool is_s2 = (y_out2 != nullptr && col0 >= split_m);
  const float* src_p = is_s2 ? (y_out2 + static_cast<int64_t>(r) * ld_out2 + (col0 - split_m))
                             : (y_in + static_cast<int64_t>(r) * ld_in + col0);
  const float4 v = *reinterpret_cast<const float4*>(src_p);
  float v0 = v.x, v1 = v.y, v2 = v.z, v3 = v.w;
  warp_fwht128_in_reg(v0, v1, v2, v3, lane);

  if (out_signs) {
    const uint32_t sw = __ldg(out_signs + (col0 >> 5));
    const int sh = col0 & 31;
    if ((sw >> (sh + 0)) & 1u) v0 = -v0;
    if ((sw >> (sh + 1)) & 1u) v1 = -v1;
    if ((sw >> (sh + 2)) & 1u) v2 = -v2;
    if ((sw >> (sh + 3)) & 1u) v3 = -v3;
  }
  float* dst = is_s2 ? (y_out2 + static_cast<int64_t>(r) * ld_out2 + (col0 - split_m))
                     : (y_out + static_cast<int64_t>(r) * ld_out + col0);
  if (add_to_y) {
    const float4 cur = *reinterpret_cast<const float4*>(dst);
    *reinterpret_cast<float4*>(dst) = make_float4(cur.x + v0, cur.y + v1, cur.z + v2, cur.w + v3);
  } else {
    *reinterpret_cast<float4*>(dst) = make_float4(v0, v1, v2, v3);
  }
}

__global__ void __launch_bounds__(256) m5_fitq1_inv_rot_gen_kernel(
    const float* __restrict__ y_in, const uint32_t* __restrict__ out_signs,
    int R, int M, int ld_in, int ld_out, int rot_out, bool add_to_y, float* __restrict__ y_out,
    float* __restrict__ y_out2 = nullptr, int ld_out2 = 0, int split_m = 0) {
  extern __shared__ float sm[];
  const int nblk = M / rot_out;
  const int bid = static_cast<int>(blockIdx.x);
  if (bid >= R * nblk) return;
  const int tid = static_cast<int>(threadIdx.x);
  const int r = bid / nblk;
  const int blk = bid - r * nblk;
  const int col0 = blk * rot_out;
  const bool is_s2 = (y_out2 != nullptr && col0 >= split_m);
  const float* src_row = is_s2 ? (y_out2 + static_cast<int64_t>(r) * ld_out2 + (col0 - split_m))
                               : (y_in + static_cast<int64_t>(r) * ld_in + col0);
  float* dst_row = is_s2 ? (y_out2 + static_cast<int64_t>(r) * ld_out2 + (col0 - split_m))
                         : (y_out + static_cast<int64_t>(r) * ld_out + col0);
  for (int i = tid; i < rot_out; i += 256) {
    sm[i] = src_row[i];
  }
  __syncthreads();
  cta_fwht_256(sm, rot_out, tid);
  for (int i = tid; i < rot_out; i += 256) {
    const float v = sm[i] * sign_mul(out_signs, col0 + i);
    float* dst = dst_row + i;
    *dst = add_to_y ? (*dst + v) : v;
  }
}

// Grouped MoE output inverse rotation + optional weighted scatter (for Up in-place or Down weighted combine).
// Note: y_in and out intentionally omit __restrict__ because the Up path invokes this kernel in-place (h_out -> h_out).
template <bool IsDown, bool AtomicOut>
__global__ void __launch_bounds__(128) m5_fitq1_moe_inv_rot_kernel(
    const float* y_in, const Fitq1ExpertDesc* __restrict__ descs,
    const int32_t* __restrict__ starts, const int32_t* __restrict__ cell_row,
    const float* __restrict__ cell_w,
    int ng_max, int cells_max, int M, float* out,
    const int32_t* __restrict__ d_counts) {
  const int ng = d_counts ? d_counts[0] : ng_max;
  const int n_cells = d_counts ? d_counts[1] : cells_max;
  const int nblk128 = M >> 7;
  const int wid = static_cast<int>(blockIdx.x) * 4 + (static_cast<int>(threadIdx.x) >> 5);
  if (wid >= n_cells * nblk128 || ng <= 0) return;

  const int lane = static_cast<int>(threadIdx.x) & 31;
  const int cell = wid / nblk128;
  const int blk = wid - cell * nblk128;

  int g = 0;
  if (lane == 0) {
    int lo = 0, hi = ng - 1;
    while (lo < hi) {
      const int mid = (lo + hi + 1) >> 1;
      if (starts[mid] <= cell) lo = mid;
      else hi = mid - 1;
    }
    g = lo;
  }
  g = __shfl_sync(0xFFFFFFFFu, g, 0);

  const int rot_out = static_cast<int>(descs[g].rot_out);
  const uint32_t* out_signs = descs[g].out_signs;
  const int col0 = blk * 128 + lane * 4;

  const float4 v = *reinterpret_cast<const float4*>(y_in + static_cast<int64_t>(cell) * M + col0);
  float v0 = v.x, v1 = v.y, v2 = v.z, v3 = v.w;

  if (rot_out == 128) {
    warp_fwht128_in_reg(v0, v1, v2, v3, lane);
  } else if (rot_out > 1) {
    // Sub-128 power-of-2 block inside the 128-element warp span
    if (rot_out >= 2) {
      const float a0 = v0 + v1, b0 = v0 - v1;
      const float a1 = v2 + v3, b1 = v2 - v3;
      v0 = a0; v1 = b0; v2 = a1; v3 = b1;
    }
    if (rot_out >= 4) {
      const float a0 = v0 + v2, b0 = v0 - v2;
      const float a1 = v1 + v3, b1 = v1 - v3;
      v0 = a0; v1 = a1; v2 = b0; v3 = b1;
    }
    for (int h = 4; h < rot_out; h <<= 1) {
      const int m = h >> 2;
      const bool hi = (lane & m) != 0;
      const float p0 = __shfl_xor_sync(0xFFFFFFFFu, v0, m);
      const float p1 = __shfl_xor_sync(0xFFFFFFFFu, v1, m);
      const float p2 = __shfl_xor_sync(0xFFFFFFFFu, v2, m);
      const float p3 = __shfl_xor_sync(0xFFFFFFFFu, v3, m);
      v0 = hi ? (p0 - v0) : (v0 + p0);
      v1 = hi ? (p1 - v1) : (v1 + p1);
      v2 = hi ? (p2 - v2) : (v2 + p2);
      v3 = hi ? (p3 - v3) : (v3 + p3);
    }
    const float inv_s = rsqrtf(static_cast<float>(rot_out));
    v0 *= inv_s; v1 *= inv_s; v2 *= inv_s; v3 *= inv_s;
  }

  if (rot_out > 1 && out_signs) {
    const uint32_t sw = __ldg(out_signs + (col0 >> 5));
    const int sh = col0 & 31;
    if ((sw >> (sh + 0)) & 1u) v0 = -v0;
    if ((sw >> (sh + 1)) & 1u) v1 = -v1;
    if ((sw >> (sh + 2)) & 1u) v2 = -v2;
    if ((sw >> (sh + 3)) & 1u) v3 = -v3;
  }

  if constexpr (IsDown) {
    const float w = cell_w[cell];
    v0 *= w; v1 *= w; v2 *= w; v3 *= w;
    if constexpr (AtomicOut) {
      float* dst = out + static_cast<int64_t>(cell_row[cell]) * M + col0;
      atomicAdd(dst + 0, v0);
      atomicAdd(dst + 1, v1);
      atomicAdd(dst + 2, v2);
      atomicAdd(dst + 3, v3);
    } else {
      *reinterpret_cast<float4*>(out + static_cast<int64_t>(cell) * M + col0) = make_float4(v0, v1, v2, v3);
    }
  } else {
    *reinterpret_cast<float4*>(out + static_cast<int64_t>(cell) * M + col0) = make_float4(v0, v1, v2, v3);
  }
}

// ---- 3. Dense Packed Linear Kernels (Exact FP32, Decode dp4a, Prefill mma.m16n8k32) ----

template <int CODE>
__global__ void __launch_bounds__(128) m5_fitq1_packed_exact_kernel(
    const uint32_t* __restrict__ streams, const uint16_t* __restrict__ s_row,
    float unit, const float* __restrict__ x_rot,
    int R, int M, int K, int ld_y, bool add_to_y, float* __restrict__ y_out,
    float* __restrict__ y_out2 = nullptr, int ld_y2 = 0, int split_m = 0) {
  using T = CodeTraits<CODE>;
  __shared__ uint32_t sm_tile[4][T::W];

  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int tr = static_cast<int>(blockIdx.x) * 4 + warp;
  const int row0 = tr * 16;
  if (row0 >= M) return;

  const int lr = lane >> 1;    // 0..15 (row within 16x16 tile)
  const int half = lane & 1;   // 0..1 (cols 0..7 vs 8..15)
  const int row = row0 + lr;
  const int tc_n = K >> 4;
  constexpr float kCentre = static_cast<float>(T::c256) / 256.0f;
  const float sr_u = fitq1_f16(__ldg(s_row + row)) * unit;

  for (int r0 = 0; r0 < R; r0 += 4) {
    const int nr = min(4, R - r0);
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (int tc = 0; tc < tc_n; ++tc) {
      const uint32_t* tptr = streams + (static_cast<int64_t>(tr) * tc_n + tc) * T::W;
      load_tile_warp<T::W>(tptr, sm_tile[warp], lane);
      __syncwarp();
      const uint32_t q0 = decode_tile_step_smem<CODE>(sm_tile[warp], lr * 4 + half * 2 + 0);
      const uint32_t q1 = decode_tile_step_smem<CODE>(sm_tile[warp], lr * 4 + half * 2 + 1);
      const float w00 = static_cast<float>(q0 & 0xFFu) - kCentre;
      const float w01 = static_cast<float>((q0 >> 8) & 0xFFu) - kCentre;
      const float w02 = static_cast<float>((q0 >> 16) & 0xFFu) - kCentre;
      const float w03 = static_cast<float>((q0 >> 24) & 0xFFu) - kCentre;
      const float w10 = static_cast<float>(q1 & 0xFFu) - kCentre;
      const float w11 = static_cast<float>((q1 >> 8) & 0xFFu) - kCentre;
      const float w12 = static_cast<float>((q1 >> 16) & 0xFFu) - kCentre;
      const float w13 = static_cast<float>((q1 >> 24) & 0xFFu) - kCentre;
      const int col = tc * 16 + half * 8;
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        if (i < nr) {
          const float* xp = x_rot + static_cast<int64_t>(r0 + i) * K + col;
          const float4 x0 = *reinterpret_cast<const float4*>(xp);
          const float4 x1 = *reinterpret_cast<const float4*>(xp + 4);
          acc[i] = fmaf(w00, x0.x, fmaf(w01, x0.y, fmaf(w02, x0.z, fmaf(w03, x0.w, acc[i]))));
          acc[i] = fmaf(w10, x1.x, fmaf(w11, x1.y, fmaf(w12, x1.z, fmaf(w13, x1.w, acc[i]))));
        }
      }
      __syncwarp();
    }
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      if (i < nr) {
        const float sum = acc[i] + __shfl_xor_sync(0xFFFFFFFFu, acc[i], 1);
        if (half == 0) {
          float* dst = (y_out2 != nullptr && row >= split_m)
                           ? (y_out2 + static_cast<int64_t>(r0 + i) * ld_y2 + (row - split_m))
                           : (y_out + static_cast<int64_t>(r0 + i) * ld_y + row);
          const float val = sum * sr_u;
          *dst = add_to_y ? (*dst + val) : val;
        }
      }
    }
  }
}

template <int CODE, int KS, int R_BLK>
__global__ void __launch_bounds__(256, 4) m5_fitq1_packed_dp4a_ks_kernel(
    const uint32_t* __restrict__ streams, const uint16_t* __restrict__ s_row,
    float unit, const int8_t* __restrict__ x_i8, const float* __restrict__ x_scale,
    const int32_t* __restrict__ x_sum,
    int R, int M, int K, int ld_y, bool add_to_y, float* __restrict__ y_out,
    float* __restrict__ y_out2 = nullptr, int ld_y2 = 0, int split_m = 0) {
  using T = CodeTraits<CODE>;
  constexpr int kTrPerCta = 8 / KS;
  __shared__ uint32_t sm_tile[8][T::W];
  __shared__ int32_t sm_red[kTrPerCta][KS][R_BLK][16];

  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int sub_tr = (KS == 8) ? 0 : (warp / KS);
  const int ks_id = (KS == 8) ? warp : (warp % KS);
  const int tr = static_cast<int>(blockIdx.x) * kTrPerCta + sub_tr;
  const int row0 = tr * 16;
  const bool active_tr = (row0 < M);

  const int lr = lane >> 1;   // 0..15
  const int half = lane & 1;  // 0..1
  const int row = row0 + lr;
  const int tc_n = K >> 4;
  const float sr_u = active_tr ? (fitq1_f16(__ldg(s_row + row)) * unit) : 0.0f;
  const uint32_t* row_tiles = active_tr ? (streams + static_cast<int64_t>(tr) * tc_n * T::W) : nullptr;

  for (int r0 = 0; r0 < R; r0 += R_BLK) {
    const int nr = (R_BLK == 1) ? 1 : min(R_BLK, R - r0);
    int32_t acc[R_BLK];
#pragma unroll
    for (int i = 0; i < R_BLK; ++i) acc[i] = 0;

    if (active_tr) {
      for (int tc = ks_id; tc < tc_n; tc += KS) {
        load_tile_warp<T::W>(row_tiles + static_cast<int64_t>(tc) * T::W, sm_tile[warp], lane);
        __syncwarp();
        const uint32_t q0 = decode_tile_step_smem<CODE>(sm_tile[warp], lr * 4 + half * 2 + 0);
        const uint32_t q1 = decode_tile_step_smem<CODE>(sm_tile[warp], lr * 4 + half * 2 + 1);
        const int col = tc * 16 + half * 8;
#pragma unroll
        for (int i = 0; i < R_BLK; ++i) {
          if (R_BLK == 1 || i < nr) {
            const int2 xv = *reinterpret_cast<const int2*>(x_i8 + static_cast<int64_t>(r0 + i) * K + col);
            acc[i] = dp4a_u8s8(q0, xv.x, acc[i]);
            acc[i] = dp4a_u8s8(q1, xv.y, acc[i]);
          }
        }
        __syncwarp();
      }
#pragma unroll
      for (int i = 0; i < R_BLK; ++i) {
        if (R_BLK == 1 || i < nr) {
          const int32_t sum = acc[i] + __shfl_xor_sync(0xFFFFFFFFu, acc[i], 1);
          if (half == 0) sm_red[sub_tr][ks_id][i][lr] = sum;
        }
      }
    }
    __syncthreads();

    if (active_tr && ks_id == 0 && half == 0) {
#pragma unroll
      for (int i = 0; i < R_BLK; ++i) {
        if (R_BLK == 1 || i < nr) {
          int32_t tot = 0;
#pragma unroll
          for (int k = 0; k < KS; ++k) tot += sm_red[sub_tr][k][i][lr];
          const float val = fitq1_epilogue_scale(tot, __ldg(x_sum + r0 + i), T::c256,
                                                 __ldg(x_scale + r0 + i), sr_u);
          float* dst = (y_out2 != nullptr && row >= split_m)
                           ? (y_out2 + static_cast<int64_t>(r0 + i) * ld_y2 + (row - split_m))
                           : (y_out + static_cast<int64_t>(r0 + i) * ld_y + row);
          *dst = add_to_y ? (*dst + val) : val;
        }
      }
    }
    if (r0 + R_BLK < R) __syncthreads();
  }
}

// Native Ampere sm_80/sm_86 INT8 Tensor Core Prefill GEMM for FITQ 1.0 packed 16x16 tiles!
// ZERO sm_q transpose: 2 adjacent 16x16 tiles map 1-to-1 to mma.m16n8k32.row.col.s32.u8.s8.s32 A-fragments!
template <int CODE>
__global__ void __launch_bounds__(128, 4) m5_fitq1_packed_imma_kernel(
    const uint32_t* __restrict__ streams, const uint16_t* __restrict__ s_row,
    float unit, const int8_t* __restrict__ x_i8, const float* __restrict__ x_scale,
    const int32_t* __restrict__ x_sum,
    int R, int M, int K, int ld_y, bool add_to_y, float* __restrict__ y_out,
    float* __restrict__ y_out2 = nullptr, int ld_y2 = 0, int split_m = 0) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  using T = CodeTraits<CODE>;
  constexpr int kTStride = T::W | 1;
  __shared__ uint32_t sm_tile[4][2][kTStride];

  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int g_id = lane >> 2;  // 0..7
  const int t_id = lane & 3;   // 0..3

  const int tr = static_cast<int>(blockIdx.x) * 4 + warp;
  const int row0 = tr * 16;
  const int r_base = static_cast<int>(blockIdx.y) * 32;
  if (row0 >= M || r_base >= R) return;

  const int nr = min(32, R - r_base);
  const bool has_t1 = (nr > 8);
  const bool has_t2 = (nr > 16);
  const bool has_t3 = (nr > 24);
  const int r_g0 = r_base + min(g_id, nr - 1);
  const int r_g1 = r_base + min(8 + g_id, nr - 1);
  const int r_g2 = r_base + min(16 + g_id, nr - 1);
  const int r_g3 = r_base + min(24 + g_id, nr - 1);

  int32_t id0[4] = {0, 0, 0, 0};
  int32_t id1[4] = {0, 0, 0, 0};
  int32_t id2[4] = {0, 0, 0, 0};
  int32_t id3[4] = {0, 0, 0, 0};

  const int tc_n = K >> 4;
  const uint32_t* row_tiles = streams + static_cast<int64_t>(tr) * tc_n * T::W;

#pragma unroll 1
  for (int tc = 0; tc < tc_n; tc += 2) {
    load_tile_warp<T::W>(row_tiles + static_cast<int64_t>(tc) * T::W, sm_tile[warp][0], lane);
    load_tile_warp<T::W>(row_tiles + static_cast<int64_t>(tc + 1) * T::W, sm_tile[warp][1], lane);
    __syncwarp();

    const uint32_t a0 = decode_tile_step_smem<CODE>(sm_tile[warp][0], lane);
    const uint32_t a1 = decode_tile_step_smem<CODE>(sm_tile[warp][0], lane + 32);
    const uint32_t a2 = decode_tile_step_smem<CODE>(sm_tile[warp][1], lane);
    const uint32_t a3 = decode_tile_step_smem<CODE>(sm_tile[warp][1], lane + 32);

    const int k_off = tc * 16 + t_id * 4;
    {
      const int8_t* xp = x_i8 + static_cast<int64_t>(r_g0) * K + k_off;
      const int32_t b0 = *reinterpret_cast<const int32_t*>(xp);
      const int32_t b1 = *reinterpret_cast<const int32_t*>(xp + 16);
      vx::gpu::mma_m16n8k32_s32_u8_s8(id0[0], id0[1], id0[2], id0[3], a0, a1, a2, a3, b0, b1);
    }
    if (has_t1) {
      const int8_t* xp = x_i8 + static_cast<int64_t>(r_g1) * K + k_off;
      const int32_t b0 = *reinterpret_cast<const int32_t*>(xp);
      const int32_t b1 = *reinterpret_cast<const int32_t*>(xp + 16);
      vx::gpu::mma_m16n8k32_s32_u8_s8(id1[0], id1[1], id1[2], id1[3], a0, a1, a2, a3, b0, b1);
    }
    if (has_t2) {
      const int8_t* xp = x_i8 + static_cast<int64_t>(r_g2) * K + k_off;
      const int32_t b0 = *reinterpret_cast<const int32_t*>(xp);
      const int32_t b1 = *reinterpret_cast<const int32_t*>(xp + 16);
      vx::gpu::mma_m16n8k32_s32_u8_s8(id2[0], id2[1], id2[2], id2[3], a0, a1, a2, a3, b0, b1);
    }
    if (has_t3) {
      const int8_t* xp = x_i8 + static_cast<int64_t>(r_g3) * K + k_off;
      const int32_t b0 = *reinterpret_cast<const int32_t*>(xp);
      const int32_t b1 = *reinterpret_cast<const int32_t*>(xp + 16);
      vx::gpu::mma_m16n8k32_s32_u8_s8(id3[0], id3[1], id3[2], id3[3], a0, a1, a2, a3, b0, b1);
    }
    __syncwarp();
  }

  const int out_lo = row0 + g_id;
  const int out_hi = row0 + g_id + 8;
  const float sr_lo = fitq1_f16(__ldg(s_row + out_lo)) * unit;
  const float sr_hi = fitq1_f16(__ldg(s_row + out_hi)) * unit;

  auto dst_ptr = [&](int col_r, int out_r) -> float* {
    return (y_out2 != nullptr && out_r >= split_m)
               ? (y_out2 + static_cast<int64_t>(col_r) * ld_y2 + (out_r - split_m))
               : (y_out + static_cast<int64_t>(col_r) * ld_y + out_r);
  };
  auto store_ntile = [&](int n_off, const int32_t (&id)[4]) {
    const int c0 = r_base + n_off + 2 * t_id;
    const int c1 = c0 + 1;
    if (c0 < R) {
      const float xs = __ldg(x_scale + c0);
      const int32_t xa = __ldg(x_sum + c0);
      const float v0 = fitq1_epilogue_scale(id[0], xa, T::c256, xs, sr_lo);
      const float v2 = fitq1_epilogue_scale(id[2], xa, T::c256, xs, sr_hi);
      float* p0 = dst_ptr(c0, out_lo);
      float* p2 = dst_ptr(c0, out_hi);
      *p0 = add_to_y ? (*p0 + v0) : v0;
      *p2 = add_to_y ? (*p2 + v2) : v2;
    }
    if (c1 < R) {
      const float xs = __ldg(x_scale + c1);
      const int32_t xa = __ldg(x_sum + c1);
      const float v1 = fitq1_epilogue_scale(id[1], xa, T::c256, xs, sr_lo);
      const float v3 = fitq1_epilogue_scale(id[3], xa, T::c256, xs, sr_hi);
      float* p1 = dst_ptr(c1, out_lo);
      float* p3 = dst_ptr(c1, out_hi);
      *p1 = add_to_y ? (*p1 + v1) : v1;
      *p3 = add_to_y ? (*p3 + v3) : v3;
    }
  };
  store_ntile(0, id0);
  if (has_t1) store_ntile(8, id1);
  if (has_t2) store_ntile(16, id2);
  if (has_t3) store_ntile(24, id3);
#else
  (void)streams; (void)s_row; (void)unit; (void)x_i8; (void)x_scale; (void)x_sum;
  (void)R; (void)M; (void)K; (void)ld_y; (void)add_to_y; (void)y_out;
  (void)y_out2; (void)ld_y2; (void)split_m;
#endif
}

// ---- 4. Plain8 Linear Kernels (Exact FP32, Decode dp4a, Prefill mma.m16n8k32, Fused LM Argmax) ----

__global__ void __launch_bounds__(128) m5_fitq1_plain8_exact_kernel(
    const uint8_t* __restrict__ u8_w, const uint16_t* __restrict__ s_row,
    const float* __restrict__ x_rot, int R, int M, int K, int ld_y,
    bool add_to_y, float* __restrict__ y_out) {
  const int warp = static_cast<int>(threadIdx.x) >> 5;
  const int lane = static_cast<int>(threadIdx.x) & 31;
  const int row = static_cast<int>(blockIdx.x) * 4 + warp;
  if (row >= M) return;
  const uint8_t* wrow = u8_w + static_cast<int64_t>(row) * K;
  const float sr = fitq1_f16(__ldg(s_row + row));

  for (int r0 = 0; r0 < R; r0 += 4) {
    const int nr = min(4, R - r0);
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (int k = lane * 4; k < K; k += 128) {
      const uint32_t uw = *reinterpret_cast<const uint32_t*>(wrow + k);
      const float w0 = static_cast<float>(uw & 0xFFu) - 128.0f;
      const float w1 = static_cast<float>((uw >> 8) & 0xFFu) - 128.0f;
      const float w2 = static_cast<float>((uw >> 16) & 0xFFu) - 128.0f;
      const float w3 = static_cast<float>((uw >> 24) & 0xFFu) - 128.0f;
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        if (i < nr) {
          const float4 xv = *reinterpret_cast<const float4*>(x_rot + static_cast<int64_t>(r0 + i) * K + k);
          acc[i] = fmaf(w0, xv.x, fmaf(w1, xv.y, fmaf(w2, xv.z, fmaf(w3, xv.w, acc[i]))));
        }
      }
    }
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      if (i < nr) {
        float v = acc[i];
        for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xFFFFFFFFu, v, o);
        if (lane == 0) {
          float* dst = y_out + static_cast<int64_t>(r0 + i) * ld_y + row;
          const float val = v * sr;
          *dst = add_to_y ? (*dst + val) : val;
        }
      }
    }
  }
}

__global__ void __launch_bounds__(128) m5_fitq1_plain8_dp4a_kernel(
    const uint8_t* __restrict__ u8_w, const uint16_t* __restrict__ s_row,
    const int8_t* __restrict__ x_i8, const float* __restrict__ x_scale,
    const int32_t* __restrict__ x_sum,
    int R, int M, int K, int ld_y, bool add_to_y, float* __restrict__ y_out) {
  const int warp = static_cast<int>(threadIdx.x) >> 5;
  const int lane = static_cast<int>(threadIdx.x) & 31;
  const int row = static_cast<int>(blockIdx.x) * 4 + warp;
  if (row >= M) return;
  const uint8_t* wrow = u8_w + static_cast<int64_t>(row) * K;
  const float sr = fitq1_f16(__ldg(s_row + row));

  for (int r0 = 0; r0 < R; r0 += 4) {
    const int nr = min(4, R - r0);
    int32_t acc[4] = {0, 0, 0, 0};
    if ((K & 15) == 0) {
      for (int k = lane * 16; k < K; k += 512) {
        const uint4 wv = __ldg(reinterpret_cast<const uint4*>(wrow + k));
#pragma unroll
        for (int i = 0; i < 4; ++i) {
          if (i < nr) {
            const int4 xv = *reinterpret_cast<const int4*>(x_i8 + static_cast<int64_t>(r0 + i) * K + k);
            acc[i] = dp4a_u8s8(wv.x, xv.x, acc[i]);
            acc[i] = dp4a_u8s8(wv.y, xv.y, acc[i]);
            acc[i] = dp4a_u8s8(wv.z, xv.z, acc[i]);
            acc[i] = dp4a_u8s8(wv.w, xv.w, acc[i]);
          }
        }
      }
    } else {
      for (int k = lane * 4; k < K; k += 128) {
        const uint32_t wv = __ldg(reinterpret_cast<const uint32_t*>(wrow + k));
#pragma unroll
        for (int i = 0; i < 4; ++i) {
          if (i < nr) {
            const int32_t xv = *reinterpret_cast<const int32_t*>(x_i8 + static_cast<int64_t>(r0 + i) * K + k);
            acc[i] = dp4a_u8s8(wv, xv, acc[i]);
          }
        }
      }
    }
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      if (i < nr) {
        int32_t sum = acc[i];
        for (int o = 16; o > 0; o >>= 1) sum += __shfl_xor_sync(0xFFFFFFFFu, sum, o);
        if (lane == 0) {
          const int64_t diff = static_cast<int64_t>(sum) - 128LL * static_cast<int64_t>(__ldg(x_sum + r0 + i));
          const float val = static_cast<float>(diff) * __ldg(x_scale + r0 + i) * sr;
          float* dst = y_out + static_cast<int64_t>(r0 + i) * ld_y + row;
          *dst = add_to_y ? (*dst + val) : val;
        }
      }
    }
  }
}

__global__ void __launch_bounds__(128, 4) m5_fitq1_plain8_imma_kernel(
    const uint8_t* __restrict__ u8_w, const uint16_t* __restrict__ s_row,
    const int8_t* __restrict__ x_i8, const float* __restrict__ x_scale,
    const int32_t* __restrict__ x_sum,
    int R, int M, int K, int ld_y, bool add_to_y, float* __restrict__ y_out) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int g_id = lane >> 2;  // 0..7
  const int t_id = lane & 3;   // 0..3

  const int row0 = (static_cast<int>(blockIdx.x) * 4 + warp) * 16;
  const int r_base = static_cast<int>(blockIdx.y) * 32;
  if (row0 >= M || r_base >= R) return;

  const int nr = min(32, R - r_base);
  const bool has_t1 = (nr > 8);
  const bool has_t2 = (nr > 16);
  const bool has_t3 = (nr > 24);
  const int r_g0 = r_base + min(g_id, nr - 1);
  const int r_g1 = r_base + min(8 + g_id, nr - 1);
  const int r_g2 = r_base + min(16 + g_id, nr - 1);
  const int r_g3 = r_base + min(24 + g_id, nr - 1);

  int32_t id0[4] = {0, 0, 0, 0};
  int32_t id1[4] = {0, 0, 0, 0};
  int32_t id2[4] = {0, 0, 0, 0};
  int32_t id3[4] = {0, 0, 0, 0};

  const uint8_t* w_lo = u8_w + static_cast<int64_t>(row0 + g_id) * K;
  const uint8_t* w_hi = u8_w + static_cast<int64_t>(row0 + g_id + 8) * K;

#pragma unroll 1
  for (int k = 0; k < K; k += 32) {
    const int k_off = k + t_id * 4;
    const uint32_t a0 = __ldg(reinterpret_cast<const uint32_t*>(w_lo + k_off));
    const uint32_t a1 = __ldg(reinterpret_cast<const uint32_t*>(w_hi + k_off));
    const uint32_t a2 = __ldg(reinterpret_cast<const uint32_t*>(w_lo + k_off + 16));
    const uint32_t a3 = __ldg(reinterpret_cast<const uint32_t*>(w_hi + k_off + 16));
    {
      const int8_t* xp = x_i8 + static_cast<int64_t>(r_g0) * K + k_off;
      vx::gpu::mma_m16n8k32_s32_u8_s8(id0[0], id0[1], id0[2], id0[3], a0, a1, a2, a3,
                                      *reinterpret_cast<const int32_t*>(xp),
                                      *reinterpret_cast<const int32_t*>(xp + 16));
    }
    if (has_t1) {
      const int8_t* xp = x_i8 + static_cast<int64_t>(r_g1) * K + k_off;
      vx::gpu::mma_m16n8k32_s32_u8_s8(id1[0], id1[1], id1[2], id1[3], a0, a1, a2, a3,
                                      *reinterpret_cast<const int32_t*>(xp),
                                      *reinterpret_cast<const int32_t*>(xp + 16));
    }
    if (has_t2) {
      const int8_t* xp = x_i8 + static_cast<int64_t>(r_g2) * K + k_off;
      vx::gpu::mma_m16n8k32_s32_u8_s8(id2[0], id2[1], id2[2], id2[3], a0, a1, a2, a3,
                                      *reinterpret_cast<const int32_t*>(xp),
                                      *reinterpret_cast<const int32_t*>(xp + 16));
    }
    if (has_t3) {
      const int8_t* xp = x_i8 + static_cast<int64_t>(r_g3) * K + k_off;
      vx::gpu::mma_m16n8k32_s32_u8_s8(id3[0], id3[1], id3[2], id3[3], a0, a1, a2, a3,
                                      *reinterpret_cast<const int32_t*>(xp),
                                      *reinterpret_cast<const int32_t*>(xp + 16));
    }
  }

  const int out_lo = row0 + g_id;
  const int out_hi = row0 + g_id + 8;
  const float sr_lo = fitq1_f16(__ldg(s_row + out_lo));
  const float sr_hi = fitq1_f16(__ldg(s_row + out_hi));

  auto store_ntile = [&](int n_off, const int32_t (&id)[4]) {
    const int c0 = r_base + n_off + 2 * t_id;
    const int c1 = c0 + 1;
    if (c0 < R) {
      const float xs = __ldg(x_scale + c0);
      const int64_t bias = 128LL * static_cast<int64_t>(__ldg(x_sum + c0));
      const float v0 = static_cast<float>(static_cast<int64_t>(id[0]) - bias) * xs * sr_lo;
      const float v2 = static_cast<float>(static_cast<int64_t>(id[2]) - bias) * xs * sr_hi;
      float* p0 = y_out + static_cast<int64_t>(c0) * ld_y + out_lo;
      float* p2 = y_out + static_cast<int64_t>(c0) * ld_y + out_hi;
      *p0 = add_to_y ? (*p0 + v0) : v0;
      *p2 = add_to_y ? (*p2 + v2) : v2;
    }
    if (c1 < R) {
      const float xs = __ldg(x_scale + c1);
      const int64_t bias = 128LL * static_cast<int64_t>(__ldg(x_sum + c1));
      const float v1 = static_cast<float>(static_cast<int64_t>(id[1]) - bias) * xs * sr_lo;
      const float v3 = static_cast<float>(static_cast<int64_t>(id[3]) - bias) * xs * sr_hi;
      float* p1 = y_out + static_cast<int64_t>(c1) * ld_y + out_lo;
      float* p3 = y_out + static_cast<int64_t>(c1) * ld_y + out_hi;
      *p1 = add_to_y ? (*p1 + v1) : v1;
      *p3 = add_to_y ? (*p3 + v3) : v3;
    }
  };
  store_ntile(0, id0);
  if (has_t1) store_ntile(8, id1);
  if (has_t2) store_ntile(16, id2);
  if (has_t3) store_ntile(24, id3);
#else
  (void)u8_w; (void)s_row; (void)x_i8; (void)x_scale; (void)x_sum;
  (void)R; (void)M; (void)K; (void)ld_y; (void)add_to_y; (void)y_out;
#endif
}

// Fused Plain8 LM Head + 2-Stage Masked Argmax (ZERO global d_logits write/read!).
template <bool ExactMode>
__global__ void __launch_bounds__(256) m5_fitq1_plain8_lm_argmax_stage1_kernel(
    const uint8_t* __restrict__ u8_w, const uint16_t* __restrict__ s_row,
    const int8_t* __restrict__ x_i8, const float* __restrict__ x_scale,
    const int32_t* __restrict__ x_sum, const float* __restrict__ x_rot,
    int R, int V_local, int v0, int K,
    const uint32_t* __restrict__ mask_words, int mask_stride_words,
    float* __restrict__ blk_val, int32_t* __restrict__ blk_idx) {
  __shared__ float sm_v[16][8];
  __shared__ int32_t sm_i[16][8];

  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;  // 0..7
  const int lane = tid & 31;
  const int bid = static_cast<int>(blockIdx.x);
  const int n_blks = static_cast<int>(gridDim.x);

  float best_v[16];
  int32_t best_i[16];
#pragma unroll
  for (int r = 0; r < 16; ++r) {
    best_v[r] = -3.402823466e+38f;
    best_i[r] = -1;
  }

  for (int row = bid * 8 + warp; row < V_local; row += n_blks * 8) {
    const int gid = v0 + row;
    uint32_t allow_mask = (1u << R) - 1u;
    if (mask_words) {
      allow_mask = 0u;
      const int wi = gid >> 5;
      const int bi = gid & 31;
      for (int r = 0; r < R; ++r) {
        if ((__ldg(mask_words + static_cast<int64_t>(r) * mask_stride_words + wi) >> bi) & 1u) {
          allow_mask |= (1u << r);
        }
      }
      if (allow_mask == 0u) continue;
    }

    const uint8_t* wrow = u8_w + static_cast<int64_t>(row) * K;
    const float sr = fitq1_f16(__ldg(s_row + row));

    if constexpr (ExactMode) {
      float acc[16];
      for (int r = 0; r < R; ++r) acc[r] = 0.0f;
      for (int k = lane * 4; k < K; k += 128) {
        const uint32_t uw = *reinterpret_cast<const uint32_t*>(wrow + k);
        const float w0 = static_cast<float>(uw & 0xFFu) - 128.0f;
        const float w1 = static_cast<float>((uw >> 8) & 0xFFu) - 128.0f;
        const float w2 = static_cast<float>((uw >> 16) & 0xFFu) - 128.0f;
        const float w3 = static_cast<float>((uw >> 24) & 0xFFu) - 128.0f;
        for (int r = 0; r < R; ++r) {
          if (!(allow_mask & (1u << r))) continue;
          const float4 xv = *reinterpret_cast<const float4*>(x_rot + static_cast<int64_t>(r) * K + k);
          acc[r] = fmaf(w0, xv.x, fmaf(w1, xv.y, fmaf(w2, xv.z, fmaf(w3, xv.w, acc[r]))));
        }
      }
      for (int r = 0; r < R; ++r) {
        if (!(allow_mask & (1u << r))) continue;
        float v = acc[r];
        for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xFFFFFFFFu, v, o);
        if (lane == 0) {
          const float lv = v * sr;
          if (isfinite(lv) && (best_i[r] < 0 || lv > best_v[r] || (lv == best_v[r] && gid < best_i[r]))) {
            best_v[r] = lv;
            best_i[r] = gid;
          }
        }
      }
    } else {
      int32_t acc[16];
      for (int r = 0; r < R; ++r) acc[r] = 0;
      for (int k = lane * 16; k < K; k += 512) {
        const uint4 wv = __ldg(reinterpret_cast<const uint4*>(wrow + k));
        for (int r = 0; r < R; ++r) {
          if (!(allow_mask & (1u << r))) continue;
          const int4 xv = *reinterpret_cast<const int4*>(x_i8 + static_cast<int64_t>(r) * K + k);
          acc[r] = dp4a_u8s8(wv.x, xv.x, acc[r]);
          acc[r] = dp4a_u8s8(wv.y, xv.y, acc[r]);
          acc[r] = dp4a_u8s8(wv.z, xv.z, acc[r]);
          acc[r] = dp4a_u8s8(wv.w, xv.w, acc[r]);
        }
      }
      for (int r = 0; r < R; ++r) {
        if (!(allow_mask & (1u << r))) continue;
        int32_t sum = acc[r];
        for (int o = 16; o > 0; o >>= 1) sum += __shfl_xor_sync(0xFFFFFFFFu, sum, o);
        if (lane == 0) {
          const int64_t diff = static_cast<int64_t>(sum) - 128LL * static_cast<int64_t>(__ldg(x_sum + r));
          const float lv = static_cast<float>(diff) * __ldg(x_scale + r) * sr;
          if (isfinite(lv) && (best_i[r] < 0 || lv > best_v[r] || (lv == best_v[r] && gid < best_i[r]))) {
            best_v[r] = lv;
            best_i[r] = gid;
          }
        }
      }
    }
  }

  if (lane == 0) {
    for (int r = 0; r < R; ++r) {
      sm_v[r][warp] = best_v[r];
      sm_i[r][warp] = best_i[r];
    }
  }
  __syncthreads();
  if (tid < R) {
    float bv = -3.402823466e+38f;
    int32_t bi = -1;
    for (int w = 0; w < 8; ++w) {
      const float v = sm_v[tid][w];
      const int32_t id = sm_i[tid][w];
      if (id >= 0 && (bi < 0 || v > bv || (v == bv && id < bi))) {
        bv = v;
        bi = id;
      }
    }
    blk_val[static_cast<int64_t>(tid) * n_blks + bid] = bv;
    blk_idx[static_cast<int64_t>(tid) * n_blks + bid] = bi;
  }
}

__global__ void __launch_bounds__(256) m5_fitq1_lm_argmax_stage2_kernel(
    const float* __restrict__ blk_val, const int32_t* __restrict__ blk_idx,
    int R, int n_blks, float* __restrict__ max_val_out, int32_t* __restrict__ argmax_out) {
  __shared__ float sm_v[8];
  __shared__ int32_t sm_i[8];
  const int r = static_cast<int>(blockIdx.x);
  if (r >= R) return;
  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;

  float bv = -3.402823466e+38f;
  int32_t bi = -1;
  const float* rv = blk_val + static_cast<int64_t>(r) * n_blks;
  const int32_t* ri = blk_idx + static_cast<int64_t>(r) * n_blks;
  for (int i = tid; i < n_blks; i += 256) {
    const float v = rv[i];
    const int32_t id = ri[i];
    if (id >= 0 && (bi < 0 || v > bv || (v == bv && id < bi))) {
      bv = v;
      bi = id;
    }
  }
  for (int o = 16; o > 0; o >>= 1) {
    const float ov = __shfl_xor_sync(0xFFFFFFFFu, bv, o);
    const int32_t oi = __shfl_xor_sync(0xFFFFFFFFu, bi, o);
    if (oi >= 0 && (bi < 0 || ov > bv || (ov == bv && oi < bi))) {
      bv = ov;
      bi = oi;
    }
  }
  if (lane == 0) {
    sm_v[warp] = bv;
    sm_i[warp] = bi;
  }
  __syncthreads();
  if (tid == 0) {
    float fv = -3.402823466e+38f;
    int32_t fi = -1;
    for (int w = 0; w < 8; ++w) {
      const float v = sm_v[w];
      const int32_t id = sm_i[w];
      if (id >= 0 && (fi < 0 || v > fv || (v == fv && id < fi))) {
        fv = v;
        fi = id;
      }
    }
    max_val_out[r] = fv;
    argmax_out[r] = fi;
  }
}

// ---- 5. Grouped MoE FITQ 1.0 Kernels (Mixed-Code T2..T6 Support + CUDA-Graph Safe) ----

template <int CODE, bool IsDown>
__device__ __forceinline__ void moe_tile_dp4a_ks4_code(
    const Fitq1ExpertDesc& desc, const int32_t* cell_row,
    const int8_t* x_i8, const float* x_scale, const int32_t* x_sum,
    int tr, bool active_tr, int sub_tr, int ks_id, int K, int M, int c0, int c1, int lane,
    uint32_t* sm_tile_w, int32_t (&sm_red)[2][4][4][16], float* y_tilde_out) {
  using T = CodeTraits<CODE>;
  const int lr = lane >> 1;
  const int half = lane & 1;
  const int row = tr * 16 + lr;
  const int tc_n = K >> 4;
  const float sr_u = active_tr ? (fitq1_f16(__ldg(desc.s_row + row)) * desc.unit) : 0.0f;
  const uint32_t* row_tiles = active_tr ? (desc.streams + static_cast<int64_t>(tr) * tc_n * T::W) : nullptr;

  if (c1 - c0 == 1) {
    // Fast single-cell path (>99% of active experts on R=1 decode): zero inner cell loop!
    int32_t acc = 0;
    const int ar = IsDown ? c0 : cell_row[c0];
    if (active_tr) {
      const int8_t* xrow = x_i8 + static_cast<int64_t>(ar) * K;
      for (int tc = ks_id; tc < tc_n; tc += 4) {
        load_tile_warp<T::W>(row_tiles + static_cast<int64_t>(tc) * T::W, sm_tile_w, lane);
        __syncwarp();
        const uint32_t q0 = decode_tile_step_smem<CODE>(sm_tile_w, lr * 4 + half * 2 + 0);
        const uint32_t q1 = decode_tile_step_smem<CODE>(sm_tile_w, lr * 4 + half * 2 + 1);
        const int2 xv = *reinterpret_cast<const int2*>(xrow + tc * 16 + half * 8);
        acc = dp4a_u8s8(q0, xv.x, acc);
        acc = dp4a_u8s8(q1, xv.y, acc);
        __syncwarp();
      }
      const int32_t sum = acc + __shfl_xor_sync(0xFFFFFFFFu, acc, 1);
      if (half == 0) sm_red[sub_tr][ks_id][0][lr] = sum;
    }
    __syncthreads();
    if (active_tr && ks_id == 0 && half == 0) {
      const int32_t tot = sm_red[sub_tr][0][0][lr] + sm_red[sub_tr][1][0][lr] +
                          sm_red[sub_tr][2][0][lr] + sm_red[sub_tr][3][0][lr];
      y_tilde_out[static_cast<int64_t>(c0) * M + row] =
          fitq1_epilogue_scale(tot, __ldg(x_sum + ar), T::c256, __ldg(x_scale + ar), sr_u);
    }
    return;
  }

  for (int ec = c0; ec < c1; ec += 4) {
    const int nc = min(4, c1 - ec);
    int32_t acc[4] = {0, 0, 0, 0};
    if (active_tr) {
      for (int tc = ks_id; tc < tc_n; tc += 4) {
        load_tile_warp<T::W>(row_tiles + static_cast<int64_t>(tc) * T::W, sm_tile_w, lane);
        __syncwarp();
        const uint32_t q0 = decode_tile_step_smem<CODE>(sm_tile_w, lr * 4 + half * 2 + 0);
        const uint32_t q1 = decode_tile_step_smem<CODE>(sm_tile_w, lr * 4 + half * 2 + 1);
        const int col = tc * 16 + half * 8;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
          if (i < nc) {
            const int ar = IsDown ? (ec + i) : cell_row[ec + i];
            const int2 xv = *reinterpret_cast<const int2*>(x_i8 + static_cast<int64_t>(ar) * K + col);
            acc[i] = dp4a_u8s8(q0, xv.x, acc[i]);
            acc[i] = dp4a_u8s8(q1, xv.y, acc[i]);
          }
        }
        __syncwarp();
      }
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        if (i < nc) {
          const int32_t sum = acc[i] + __shfl_xor_sync(0xFFFFFFFFu, acc[i], 1);
          if (half == 0) sm_red[sub_tr][ks_id][i][lr] = sum;
        }
      }
    }
    __syncthreads();
    if (active_tr && ks_id == 0 && half == 0) {
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        if (i < nc) {
          const int32_t tot = sm_red[sub_tr][0][i][lr] + sm_red[sub_tr][1][i][lr] +
                              sm_red[sub_tr][2][i][lr] + sm_red[sub_tr][3][i][lr];
          const int ar = IsDown ? (ec + i) : cell_row[ec + i];
          y_tilde_out[static_cast<int64_t>(ec + i) * M + row] =
              fitq1_epilogue_scale(tot, __ldg(x_sum + ar), T::c256, __ldg(x_scale + ar), sr_u);
        }
      }
    }
    if (ec + 4 < c1) __syncthreads();
  }
}

template <int CODE, bool IsDown>
__device__ __forceinline__ void moe_tile_exact_code(
    const Fitq1ExpertDesc& desc, const int32_t* cell_row,
    const float* x_rot, int tr, int K, int M, int c0, int c1, int lane,
    uint32_t* sm_tile_w, float* y_tilde_out) {
  using T = CodeTraits<CODE>;
  const int lr = lane >> 1;
  const int half = lane & 1;
  const int row = tr * 16 + lr;
  const int tc_n = K >> 4;
  constexpr float kCentre = static_cast<float>(T::c256) / 256.0f;
  const float sr_u = fitq1_f16(__ldg(desc.s_row + row)) * desc.unit;
  const uint32_t* row_tiles = desc.streams + static_cast<int64_t>(tr) * tc_n * T::W;

  for (int ec = c0; ec < c1; ec += 4) {
    const int nc = min(4, c1 - ec);
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (int tc = 0; tc < tc_n; ++tc) {
      load_tile_warp<T::W>(row_tiles + static_cast<int64_t>(tc) * T::W, sm_tile_w, lane);
      __syncwarp();
      const uint32_t q0 = decode_tile_step_smem<CODE>(sm_tile_w, lr * 4 + half * 2 + 0);
      const uint32_t q1 = decode_tile_step_smem<CODE>(sm_tile_w, lr * 4 + half * 2 + 1);
      const float w00 = static_cast<float>(q0 & 0xFFu) - kCentre;
      const float w01 = static_cast<float>((q0 >> 8) & 0xFFu) - kCentre;
      const float w02 = static_cast<float>((q0 >> 16) & 0xFFu) - kCentre;
      const float w03 = static_cast<float>((q0 >> 24) & 0xFFu) - kCentre;
      const float w10 = static_cast<float>(q1 & 0xFFu) - kCentre;
      const float w11 = static_cast<float>((q1 >> 8) & 0xFFu) - kCentre;
      const float w12 = static_cast<float>((q1 >> 16) & 0xFFu) - kCentre;
      const float w13 = static_cast<float>((q1 >> 24) & 0xFFu) - kCentre;
      const int col = tc * 16 + half * 8;
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        if (i < nc) {
          const int ar = IsDown ? (ec + i) : cell_row[ec + i];
          const float* xp = x_rot + static_cast<int64_t>(ar) * K + col;
          const float4 x0 = *reinterpret_cast<const float4*>(xp);
          const float4 x1 = *reinterpret_cast<const float4*>(xp + 4);
          acc[i] = fmaf(w00, x0.x, fmaf(w01, x0.y, fmaf(w02, x0.z, fmaf(w03, x0.w, acc[i]))));
          acc[i] = fmaf(w10, x1.x, fmaf(w11, x1.y, fmaf(w12, x1.z, fmaf(w13, x1.w, acc[i]))));
        }
      }
      __syncwarp();
    }
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      if (i < nc) {
        const float sum = acc[i] + __shfl_xor_sync(0xFFFFFFFFu, acc[i], 1);
        if (half == 0) {
          y_tilde_out[static_cast<int64_t>(ec + i) * M + row] = sum * sr_u;
        }
      }
    }
  }
}

template <int CODE, bool IsDown>
__device__ __forceinline__ void moe_tile_imma_code(
    const Fitq1ExpertDesc& desc, const int32_t* cell_row,
    const int8_t* x_i8, const float* x_scale, const int32_t* x_sum,
    int tr, int K, int M, int c0, int c1, int lane,
    uint32_t* sm_t0, uint32_t* sm_t1, float* y_tilde_out) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  using T = CodeTraits<CODE>;
  const int g_id = lane >> 2;
  const int t_id = lane & 3;
  const int row0 = tr * 16;
  const int tc_n = K >> 4;
  const uint32_t* row_tiles = desc.streams + static_cast<int64_t>(tr) * tc_n * T::W;
  const float sr_lo = fitq1_f16(__ldg(desc.s_row + row0 + g_id)) * desc.unit;
  const float sr_hi = fitq1_f16(__ldg(desc.s_row + row0 + g_id + 8)) * desc.unit;

  for (int ec = c0; ec < c1; ec += 32) {
    const int nc = min(32, c1 - ec);
    const bool has_t1 = (nc > 8);
    const bool has_t2 = (nc > 16);
    const bool has_t3 = (nc > 24);
    const int fb = IsDown ? ec : cell_row[ec];
    const int ar0 = (g_id < nc) ? (IsDown ? (ec + g_id) : cell_row[ec + g_id]) : fb;
    const int ar1 = (has_t1 && (8 + g_id) < nc) ? (IsDown ? (ec + 8 + g_id) : cell_row[ec + 8 + g_id]) : fb;
    const int ar2 = (has_t2 && (16 + g_id) < nc) ? (IsDown ? (ec + 16 + g_id) : cell_row[ec + 16 + g_id]) : fb;
    const int ar3 = (has_t3 && (24 + g_id) < nc) ? (IsDown ? (ec + 24 + g_id) : cell_row[ec + 24 + g_id]) : fb;

    int32_t id0[4] = {0, 0, 0, 0};
    int32_t id1[4] = {0, 0, 0, 0};
    int32_t id2[4] = {0, 0, 0, 0};
    int32_t id3[4] = {0, 0, 0, 0};

#pragma unroll 1
    for (int tc = 0; tc < tc_n; tc += 2) {
      load_tile_warp<T::W>(row_tiles + static_cast<int64_t>(tc) * T::W, sm_t0, lane);
      load_tile_warp<T::W>(row_tiles + static_cast<int64_t>(tc + 1) * T::W, sm_t1, lane);
      __syncwarp();
      const uint32_t a0 = decode_tile_step_smem<CODE>(sm_t0, lane);
      const uint32_t a1 = decode_tile_step_smem<CODE>(sm_t0, lane + 32);
      const uint32_t a2 = decode_tile_step_smem<CODE>(sm_t1, lane);
      const uint32_t a3 = decode_tile_step_smem<CODE>(sm_t1, lane + 32);

      const int k_off = tc * 16 + t_id * 4;
      {
        const int8_t* xp = x_i8 + static_cast<int64_t>(ar0) * K + k_off;
        vx::gpu::mma_m16n8k32_s32_u8_s8(id0[0], id0[1], id0[2], id0[3], a0, a1, a2, a3,
                                        *reinterpret_cast<const int32_t*>(xp),
                                        *reinterpret_cast<const int32_t*>(xp + 16));
      }
      if (has_t1) {
        const int8_t* xp = x_i8 + static_cast<int64_t>(ar1) * K + k_off;
        vx::gpu::mma_m16n8k32_s32_u8_s8(id1[0], id1[1], id1[2], id1[3], a0, a1, a2, a3,
                                        *reinterpret_cast<const int32_t*>(xp),
                                        *reinterpret_cast<const int32_t*>(xp + 16));
      }
      if (has_t2) {
        const int8_t* xp = x_i8 + static_cast<int64_t>(ar2) * K + k_off;
        vx::gpu::mma_m16n8k32_s32_u8_s8(id2[0], id2[1], id2[2], id2[3], a0, a1, a2, a3,
                                        *reinterpret_cast<const int32_t*>(xp),
                                        *reinterpret_cast<const int32_t*>(xp + 16));
      }
      if (has_t3) {
        const int8_t* xp = x_i8 + static_cast<int64_t>(ar3) * K + k_off;
        vx::gpu::mma_m16n8k32_s32_u8_s8(id3[0], id3[1], id3[2], id3[3], a0, a1, a2, a3,
                                        *reinterpret_cast<const int32_t*>(xp),
                                        *reinterpret_cast<const int32_t*>(xp + 16));
      }
      __syncwarp();
    }

    auto store_ntile = [&](int n_off, const int32_t (&id)[4]) {
      const int k0 = n_off + 2 * t_id;
      const int k1 = k0 + 1;
      if (k0 < nc) {
        const int cell = ec + k0;
        const int ar = IsDown ? cell : cell_row[cell];
        const float xs = __ldg(x_scale + ar);
        const int32_t xa = __ldg(x_sum + ar);
        y_tilde_out[static_cast<int64_t>(cell) * M + row0 + g_id] =
            fitq1_epilogue_scale(id[0], xa, T::c256, xs, sr_lo);
        y_tilde_out[static_cast<int64_t>(cell) * M + row0 + g_id + 8] =
            fitq1_epilogue_scale(id[2], xa, T::c256, xs, sr_hi);
      }
      if (k1 < nc) {
        const int cell = ec + k1;
        const int ar = IsDown ? cell : cell_row[cell];
        const float xs = __ldg(x_scale + ar);
        const int32_t xa = __ldg(x_sum + ar);
        y_tilde_out[static_cast<int64_t>(cell) * M + row0 + g_id] =
            fitq1_epilogue_scale(id[1], xa, T::c256, xs, sr_lo);
        y_tilde_out[static_cast<int64_t>(cell) * M + row0 + g_id + 8] =
            fitq1_epilogue_scale(id[3], xa, T::c256, xs, sr_hi);
      }
    };
    store_ntile(0, id0);
    if (has_t1) store_ntile(8, id1);
    if (has_t2) store_ntile(16, id2);
    if (has_t3) store_ntile(24, id3);
  }
#else
  (void)desc; (void)cell_row; (void)x_i8; (void)x_scale; (void)x_sum;
  (void)tr; (void)K; (void)M; (void)c0; (void)c1; (void)lane;
  (void)sm_t0; (void)sm_t1; (void)y_tilde_out;
#endif
}

template <bool IsDown>
__global__ void __launch_bounds__(128, 4) m5_fitq1_moe_exact_kernel(
    const Fitq1ExpertDesc* __restrict__ descs, const int32_t* __restrict__ starts,
    const int32_t* __restrict__ cell_row, const float* __restrict__ x_rot,
    int ng_max, int K, int M, float* __restrict__ y_tilde_out,
    const int32_t* __restrict__ d_counts) {
  __shared__ uint32_t sm_tile[4][49];

  const int ng = d_counts ? d_counts[0] : ng_max;
  const int g = static_cast<int>(blockIdx.y);
  if (g >= ng) return;

  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int tr = static_cast<int>(blockIdx.x) * 4 + warp;
  if (tr * 16 >= M) return;

  const int c0 = starts[g];
  const int c1 = starts[g + 1];
  if (c0 >= c1) return;

  const Fitq1ExpertDesc desc = descs[g];
  switch (desc.code) {
    case kCodeT2:   moe_tile_exact_code<kCodeT2, IsDown>(desc, cell_row, x_rot, tr, K, M, c0, c1, lane, sm_tile[warp], y_tilde_out); break;
    case kCodeT2P5: moe_tile_exact_code<kCodeT2P5, IsDown>(desc, cell_row, x_rot, tr, K, M, c0, c1, lane, sm_tile[warp], y_tilde_out); break;
    case kCodeT3:   moe_tile_exact_code<kCodeT3, IsDown>(desc, cell_row, x_rot, tr, K, M, c0, c1, lane, sm_tile[warp], y_tilde_out); break;
    case kCodeT3P5: moe_tile_exact_code<kCodeT3P5, IsDown>(desc, cell_row, x_rot, tr, K, M, c0, c1, lane, sm_tile[warp], y_tilde_out); break;
    case kCodeT4:   moe_tile_exact_code<kCodeT4, IsDown>(desc, cell_row, x_rot, tr, K, M, c0, c1, lane, sm_tile[warp], y_tilde_out); break;
    case kCodeT5:   moe_tile_exact_code<kCodeT5, IsDown>(desc, cell_row, x_rot, tr, K, M, c0, c1, lane, sm_tile[warp], y_tilde_out); break;
    case kCodeT6:   moe_tile_exact_code<kCodeT6, IsDown>(desc, cell_row, x_rot, tr, K, M, c0, c1, lane, sm_tile[warp], y_tilde_out); break;
    default: break;
  }
}

template <bool IsDown>
__global__ void __launch_bounds__(256, 4) m5_fitq1_moe_dp4a_ks4_kernel(
    const Fitq1ExpertDesc* __restrict__ descs, const int32_t* __restrict__ starts,
    const int32_t* __restrict__ cell_row,
    const int8_t* __restrict__ x_i8, const float* __restrict__ x_scale,
    const int32_t* __restrict__ x_sum,
    int ng_max, int K, int M, float* __restrict__ y_tilde_out,
    const int32_t* __restrict__ d_counts) {
  __shared__ uint32_t sm_tile[8][49];
  __shared__ int32_t sm_red[2][4][4][16];

  const int ng = d_counts ? d_counts[0] : ng_max;
  const int g = static_cast<int>(blockIdx.y);
  if (g >= ng) return;

  const int c0 = starts[g];
  const int c1 = starts[g + 1];
  if (c0 >= c1) return;

  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int sub_tr = warp >> 2;  // 0..1
  const int ks_id = warp & 3;    // 0..3
  const int tr = static_cast<int>(blockIdx.x) * 2 + sub_tr;
  const bool active_tr = (tr * 16 < M);

  const Fitq1ExpertDesc desc = descs[g];
  switch (desc.code) {
    case kCodeT2:   moe_tile_dp4a_ks4_code<kCodeT2, IsDown>(desc, cell_row, x_i8, x_scale, x_sum, tr, active_tr, sub_tr, ks_id, K, M, c0, c1, lane, sm_tile[warp], sm_red, y_tilde_out); break;
    case kCodeT2P5: moe_tile_dp4a_ks4_code<kCodeT2P5, IsDown>(desc, cell_row, x_i8, x_scale, x_sum, tr, active_tr, sub_tr, ks_id, K, M, c0, c1, lane, sm_tile[warp], sm_red, y_tilde_out); break;
    case kCodeT3:   moe_tile_dp4a_ks4_code<kCodeT3, IsDown>(desc, cell_row, x_i8, x_scale, x_sum, tr, active_tr, sub_tr, ks_id, K, M, c0, c1, lane, sm_tile[warp], sm_red, y_tilde_out); break;
    case kCodeT3P5: moe_tile_dp4a_ks4_code<kCodeT3P5, IsDown>(desc, cell_row, x_i8, x_scale, x_sum, tr, active_tr, sub_tr, ks_id, K, M, c0, c1, lane, sm_tile[warp], sm_red, y_tilde_out); break;
    case kCodeT4:   moe_tile_dp4a_ks4_code<kCodeT4, IsDown>(desc, cell_row, x_i8, x_scale, x_sum, tr, active_tr, sub_tr, ks_id, K, M, c0, c1, lane, sm_tile[warp], sm_red, y_tilde_out); break;
    case kCodeT5:   moe_tile_dp4a_ks4_code<kCodeT5, IsDown>(desc, cell_row, x_i8, x_scale, x_sum, tr, active_tr, sub_tr, ks_id, K, M, c0, c1, lane, sm_tile[warp], sm_red, y_tilde_out); break;
    case kCodeT6:   moe_tile_dp4a_ks4_code<kCodeT6, IsDown>(desc, cell_row, x_i8, x_scale, x_sum, tr, active_tr, sub_tr, ks_id, K, M, c0, c1, lane, sm_tile[warp], sm_red, y_tilde_out); break;
    default: break;
  }
}

template <bool IsDown>
__global__ void __launch_bounds__(128, 4) m5_fitq1_moe_imma_kernel(
    const Fitq1ExpertDesc* __restrict__ descs, const int32_t* __restrict__ starts,
    const int32_t* __restrict__ cell_row,
    const int8_t* __restrict__ x_i8, const float* __restrict__ x_scale,
    const int32_t* __restrict__ x_sum,
    int ng_max, int K, int M, float* __restrict__ y_tilde_out,
    const int32_t* __restrict__ d_counts) {
  __shared__ uint32_t sm_tile[4][2][49];

  const int ng = d_counts ? d_counts[0] : ng_max;
  const int g = static_cast<int>(blockIdx.y);
  if (g >= ng) return;

  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int tr = static_cast<int>(blockIdx.x) * 4 + warp;
  if (tr * 16 >= M) return;

  const int c0 = starts[g];
  const int c1 = starts[g + 1];
  if (c0 >= c1) return;

  const Fitq1ExpertDesc desc = descs[g];
  switch (desc.code) {
    case kCodeT2:   moe_tile_imma_code<kCodeT2, IsDown>(desc, cell_row, x_i8, x_scale, x_sum, tr, K, M, c0, c1, lane, sm_tile[warp][0], sm_tile[warp][1], y_tilde_out); break;
    case kCodeT2P5: moe_tile_imma_code<kCodeT2P5, IsDown>(desc, cell_row, x_i8, x_scale, x_sum, tr, K, M, c0, c1, lane, sm_tile[warp][0], sm_tile[warp][1], y_tilde_out); break;
    case kCodeT3:   moe_tile_imma_code<kCodeT3, IsDown>(desc, cell_row, x_i8, x_scale, x_sum, tr, K, M, c0, c1, lane, sm_tile[warp][0], sm_tile[warp][1], y_tilde_out); break;
    case kCodeT3P5: moe_tile_imma_code<kCodeT3P5, IsDown>(desc, cell_row, x_i8, x_scale, x_sum, tr, K, M, c0, c1, lane, sm_tile[warp][0], sm_tile[warp][1], y_tilde_out); break;
    case kCodeT4:   moe_tile_imma_code<kCodeT4, IsDown>(desc, cell_row, x_i8, x_scale, x_sum, tr, K, M, c0, c1, lane, sm_tile[warp][0], sm_tile[warp][1], y_tilde_out); break;
    case kCodeT5:   moe_tile_imma_code<kCodeT5, IsDown>(desc, cell_row, x_i8, x_scale, x_sum, tr, K, M, c0, c1, lane, sm_tile[warp][0], sm_tile[warp][1], y_tilde_out); break;
    case kCodeT6:   moe_tile_imma_code<kCodeT6, IsDown>(desc, cell_row, x_i8, x_scale, x_sum, tr, K, M, c0, c1, lane, sm_tile[warp][0], sm_tile[warp][1], y_tilde_out); break;
    default: break;
  }
}

// Fused Router Top-K + Resident FITQ 1.0 Expert Bucketing (zero host sync, CUDA-Graph safe!).
__global__ void __launch_bounds__(256) m5_fitq1_router_topk_bucket_resident_kernel(
    const float* __restrict__ router_logits, const float* __restrict__ exp_bias,
    int R, int n_exp, int K_top, bool bias_in_logits, bool weights_norm, float routed_scale,
    int e0, int E_l, int D_lat,
    const Fitq1ExpertDesc* __restrict__ all_up, const Fitq1ExpertDesc* __restrict__ all_dn,
    int32_t* __restrict__ top_ids, float* __restrict__ top_w,
    Fitq1ExpertDesc* __restrict__ active_up, Fitq1ExpertDesc* __restrict__ active_dn,
    int32_t* __restrict__ starts, int32_t* __restrict__ cell_row, float* __restrict__ cell_w,
    int32_t* __restrict__ counts, float* __restrict__ ar_buf_zero) {
  __shared__ int32_t sm_cnt[512];
  __shared__ int32_t sm_off[512];

  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;

  // 1. Zero z_out region [R, D_lat] of d_ar_buf
  const int n_zero = R * D_lat;
  for (int i = tid; i < n_zero; i += 256) ar_buf_zero[i] = 0.0f;
  for (int i = tid; i < E_l; i += 256) sm_cnt[i] = 0;
  __syncthreads();

  // 2. Normalized Sigmoid Top-K per row (lowest-index tie-break, exact §9.4!)
  for (int row = warp; row < R; row += 8) {
    const float* lg = router_logits + static_cast<int64_t>(row) * n_exp;
    float sc[16], sl[16];
    int n_loc = 0;
    for (int e = lane; e < n_exp; e += 32) {
      const float lv = __ldg(lg + e);
      const float sv = 1.0f / (1.0f + expf(-lv));
      const float bv = exp_bias ? __ldg(exp_bias + e) : 0.0f;
      sc[n_loc] = sv;
      sl[n_loc] = (bias_in_logits ? lv : sv) + bv;
      ++n_loc;
    }
    int32_t picked[32];
    float picked_w[32];
    float sum_w = 0.0f;
    for (int k = 0; k < K_top; ++k) {
      float bv = -3.402823466e+38f;
      int32_t bi = n_exp;
      float bs = 0.0f;
      for (int i = 0; i < n_loc; ++i) {
        const int ge = lane + i * 32;
        if (sl[i] > bv || (sl[i] == bv && ge < bi)) {
          bv = sl[i];
          bi = ge;
          bs = sc[i];
        }
      }
      for (int o = 16; o > 0; o >>= 1) {
        const float ov = __shfl_xor_sync(0xFFFFFFFFu, bv, o);
        const int32_t oi = __shfl_xor_sync(0xFFFFFFFFu, bi, o);
        const float os = __shfl_xor_sync(0xFFFFFFFFu, bs, o);
        if (ov > bv || (ov == bv && oi < bi)) {
          bv = ov;
          bi = oi;
          bs = os;
        }
      }
      if ((bi & 31) == lane) {
        const int li = bi >> 5;
        if (li < n_loc) sl[li] = -3.402823466e+38f;
      }
      if (lane == 0) {
        picked[k] = bi;
        picked_w[k] = bs;
        sum_w += bs;
      }
    }
    if (lane == 0) {
      const float scale = weights_norm ? (routed_scale / fmaxf(sum_w, 1e-20f)) : routed_scale;
      int32_t* g_ids = top_ids + static_cast<int64_t>(row) * K_top;
      float* g_w = top_w + static_cast<int64_t>(row) * K_top;
      for (int k = 0; k < K_top; ++k) {
        g_ids[k] = picked[k];
        g_w[k] = picked_w[k] * scale;
        const int le = picked[k] - e0;
        if (le >= 0 && le < E_l) atomicAdd(&sm_cnt[le], 1);
      }
    }
  }
  __syncthreads();

  // 3. Prefix sum active local experts on tid 0
  if (tid == 0) {
    int ng = 0;
    int total = 0;
    starts[0] = 0;
    for (int le = 0; le < E_l; ++le) {
      const int c = sm_cnt[le];
      if (c > 0) {
        active_up[ng] = all_up[le];
        active_dn[ng] = all_dn[le];
        sm_off[le] = total;
        total += c;
        ++ng;
        starts[ng] = total;
      } else {
        sm_off[le] = 0;
      }
    }
    counts[0] = ng;
    counts[1] = total;
  }
  __syncthreads();

  // 4. Deterministic row-order cell fill on tid 0 (keeps order identical across runs)
  if (tid == 0) {
    const int tot_rk = R * K_top;
    for (int idx = 0; idx < tot_rk; ++idx) {
      const int le = top_ids[idx] - e0;
      if (le >= 0 && le < E_l) {
        const int p = sm_off[le]++;
        cell_row[p] = idx / K_top;
        cell_w[p] = top_w[idx];
      }
    }
  }
}

}  // namespace

// ---- Host Launchers ----

void launch_m5_fitq1_rot_a8(const float* x, const uint32_t* sign_in, int R, int K, int rot_in,
                            bool apply_relu2, float clamp_c,
                            int8_t* x_i8_out, float* x_scale_out, int32_t* x_sum_out,
                            float* f32_tmp, cudaStream_t s) {
  if (R <= 0 || K <= 0) return;
  if (K > 4096 && !f32_tmp) {
    fail("mistral5 fitq1: launch_m5_fitq1_rot_a8 K={} > 4096 requires non-null f32_tmp", K);
  }
  const int b = (rot_in > 1) ? rot_in : 1;
  const size_t smem = static_cast<size_t>((K <= 4096) ? std::max(K, 256) : std::max(b, 256)) * sizeof(float);
  m5_fitq1_rot_row_kernel<false><<<static_cast<unsigned>(R), 256, smem, s>>>(
      x, sign_in, R, K, rot_in, apply_relu2, clamp_c, x_i8_out, x_scale_out, x_sum_out, f32_tmp);
}

void launch_m5_fitq1_rot_f32(const float* x, const uint32_t* sign_in, int R, int K, int rot_in,
                             bool apply_relu2, float clamp_c,
                             float* x_rot_out, cudaStream_t s) {
  if (R <= 0 || K <= 0) return;
  if (!x_rot_out) {
    fail("mistral5 fitq1: launch_m5_fitq1_rot_f32 requires non-null x_rot_out");
  }
  const int b = (rot_in > 1) ? rot_in : 1;
  const size_t smem = static_cast<size_t>(std::max(b, 256)) * sizeof(float);
  m5_fitq1_rot_row_kernel<true><<<static_cast<unsigned>(R), 256, smem, s>>>(
      x, sign_in, R, K, rot_in, apply_relu2, clamp_c, nullptr, nullptr, nullptr, x_rot_out);
}

void launch_m5_fitq1_moe_rot_a8(const float* h_in, const Fitq1ExpertDesc* dn_descs,
                                const int32_t* starts, int ng_max, int cells_max, int K,
                                bool apply_relu2, float clamp_c,
                                int8_t* x_i8_out, float* x_scale_out, int32_t* x_sum_out,
                                float* f32_tmp, cudaStream_t s, const int32_t* d_counts) {
  if (cells_max <= 0 || ng_max <= 0 || K <= 0) return;
  if (K > 4096 && !f32_tmp) {
    fail("mistral5 fitq1: launch_m5_fitq1_moe_rot_a8 K={} > 4096 requires non-null f32_tmp", K);
  }
  const int max_b = std::min(4096, K & (-K));
  const size_t smem = static_cast<size_t>((K <= 4096) ? std::max(K, 256) : std::max(max_b, 256)) * sizeof(float);
  m5_fitq1_moe_rot_cell_kernel<false><<<static_cast<unsigned>(cells_max), 256, smem, s>>>(
      h_in, dn_descs, starts, ng_max, cells_max, K, apply_relu2, clamp_c,
      x_i8_out, x_scale_out, x_sum_out, f32_tmp, d_counts);
}

void launch_m5_fitq1_moe_rot_f32(const float* h_in, const Fitq1ExpertDesc* dn_descs,
                                 const int32_t* starts, int ng_max, int cells_max, int K,
                                 bool apply_relu2, float clamp_c,
                                 float* x_rot_out, cudaStream_t s, const int32_t* d_counts) {
  if (cells_max <= 0 || ng_max <= 0 || K <= 0) return;
  if (!x_rot_out) {
    fail("mistral5 fitq1: launch_m5_fitq1_moe_rot_f32 requires non-null x_rot_out");
  }
  const int max_b = std::min(4096, K & (-K));
  const size_t smem = static_cast<size_t>(std::max(max_b, 256)) * sizeof(float);
  m5_fitq1_moe_rot_cell_kernel<true><<<static_cast<unsigned>(cells_max), 256, smem, s>>>(
      h_in, dn_descs, starts, ng_max, cells_max, K, apply_relu2, clamp_c,
      nullptr, nullptr, nullptr, x_rot_out, d_counts);
}

void launch_m5_fitq1_inv_rot_out(const float* y_tilde, const uint32_t* out_signs,
                                 int R, int M, int ld_in, int ld_out, int rot_out,
                                 bool add_to_y, float* y_out, cudaStream_t s) {
  if (R <= 0 || M <= 0 || rot_out <= 1) return;
  if (rot_out == 128 && (M & 127) == 0) {
    const int n_warps = R * (M >> 7);
    const int grid = (n_warps + 3) >> 2;
    m5_fitq1_inv_rot128_kernel<<<static_cast<unsigned>(grid), 128, 0, s>>>(
        y_tilde, out_signs, R, M, ld_in, ld_out, add_to_y, y_out);
    return;
  }
  const int grid = R * (M / rot_out);
  const size_t smem = static_cast<size_t>(std::max(rot_out, 256)) * sizeof(float);
  m5_fitq1_inv_rot_gen_kernel<<<static_cast<unsigned>(grid), 256, smem, s>>>(
      y_tilde, out_signs, R, M, ld_in, ld_out, rot_out, add_to_y, y_out);
}

void launch_m5_fitq1_packed_linear(uint8_t code, const uint32_t* streams, const uint16_t* s_row,
                                   const uint32_t* out_signs, float unit, int32_t /*c256*/, int rot_out,
                                   const int8_t* x_i8, const float* x_scale, const int32_t* x_sum,
                                   const float* x_rot_f32,
                                   int R, int M, int K, int ld_y, bool add_to_y,
                                   bool exact_mode, bool det_mode,
                                   float* y_out, float* y_tmp, cudaStream_t s) {
  if (R <= 0 || M <= 0 || K <= 0) return;
  const bool need_rot_out = (rot_out > 1);
  // If rot_out > 1 and add_to_y == true, compute y~ into y_tmp so we don't clobber y_out before adding!
  float* raw_dst = (need_rot_out && add_to_y) ? y_tmp : y_out;
  const int raw_ld = (need_rot_out && add_to_y) ? M : ld_y;
  const bool raw_add = (!need_rot_out) && add_to_y;

  const bool use_imma = !exact_mode && !det_mode && (R >= 8) && ((K & 31) == 0);
  const int gx_tile = (M + 63) >> 6;
  const int tr_n = (M + 15) >> 4;
  const bool use_ks8 = (tr_n < 288);

  auto dispatch = [&]<int C>() {
    if (exact_mode) {
      m5_fitq1_packed_exact_kernel<C><<<static_cast<unsigned>(gx_tile), 128, 0, s>>>(
          streams, s_row, unit, x_rot_f32, R, M, K, raw_ld, raw_add, raw_dst);
    } else if (use_imma) {
      const dim3 grid(static_cast<unsigned>(gx_tile), static_cast<unsigned>((R + 31) >> 5));
      m5_fitq1_packed_imma_kernel<C><<<grid, 128, 0, s>>>(
          streams, s_row, unit, x_i8, x_scale, x_sum, R, M, K, raw_ld, raw_add, raw_dst);
    } else if (use_ks8) {
      if (R == 1) {
        m5_fitq1_packed_dp4a_ks_kernel<C, 8, 1><<<static_cast<unsigned>(tr_n), 256, 0, s>>>(
            streams, s_row, unit, x_i8, x_scale, x_sum, R, M, K, raw_ld, raw_add, raw_dst);
      } else {
        m5_fitq1_packed_dp4a_ks_kernel<C, 8, 4><<<static_cast<unsigned>(tr_n), 256, 0, s>>>(
            streams, s_row, unit, x_i8, x_scale, x_sum, R, M, K, raw_ld, raw_add, raw_dst);
      }
    } else {
      const unsigned gx4 = static_cast<unsigned>((tr_n + 1) >> 1);
      if (R == 1) {
        m5_fitq1_packed_dp4a_ks_kernel<C, 4, 1><<<gx4, 256, 0, s>>>(
            streams, s_row, unit, x_i8, x_scale, x_sum, R, M, K, raw_ld, raw_add, raw_dst);
      } else {
        m5_fitq1_packed_dp4a_ks_kernel<C, 4, 4><<<gx4, 256, 0, s>>>(
            streams, s_row, unit, x_i8, x_scale, x_sum, R, M, K, raw_ld, raw_add, raw_dst);
      }
    }
  };

  switch (code) {
    case kCodeT2:   dispatch.template operator()<kCodeT2>(); break;
    case kCodeT2P5: dispatch.template operator()<kCodeT2P5>(); break;
    case kCodeT3:   dispatch.template operator()<kCodeT3>(); break;
    case kCodeT3P5: dispatch.template operator()<kCodeT3P5>(); break;
    case kCodeT4:   dispatch.template operator()<kCodeT4>(); break;
    case kCodeT5:   dispatch.template operator()<kCodeT5>(); break;
    case kCodeT6:   dispatch.template operator()<kCodeT6>(); break;
    default: fail("mistral5 fitq1: unsupported code id {}", static_cast<int>(code));
  }

  if (need_rot_out) {
    launch_m5_fitq1_inv_rot_out(raw_dst, out_signs, R, M, raw_ld, ld_y, rot_out, add_to_y, y_out, s);
  }
}

void launch_m5_fitq1_plain8_linear(const uint8_t* u8_w, const uint16_t* s_row,
                                   const uint32_t* out_signs, int rot_out,
                                   const int8_t* x_i8, const float* x_scale, const int32_t* x_sum,
                                   const float* x_rot_f32,
                                   int R, int M, int K, int ld_y, bool add_to_y,
                                   bool exact_mode, bool det_mode,
                                   float* y_out, float* y_tmp, cudaStream_t s) {
  if (R <= 0 || M <= 0 || K <= 0) return;
  const bool need_rot_out = (rot_out > 1);
  float* raw_dst = (need_rot_out && add_to_y) ? y_tmp : y_out;
  const int raw_ld = (need_rot_out && add_to_y) ? M : ld_y;
  const bool raw_add = (!need_rot_out) && add_to_y;

  const bool use_imma = !exact_mode && !det_mode && (R >= 8) && ((K & 31) == 0) && ((M & 15) == 0);
  if (exact_mode) {
    const int gx = (M + 3) >> 2;
    m5_fitq1_plain8_exact_kernel<<<static_cast<unsigned>(gx), 128, 0, s>>>(
        u8_w, s_row, x_rot_f32, R, M, K, raw_ld, raw_add, raw_dst);
  } else if (use_imma) {
    const dim3 grid(static_cast<unsigned>((M + 63) >> 6), static_cast<unsigned>((R + 31) >> 5));
    m5_fitq1_plain8_imma_kernel<<<grid, 128, 0, s>>>(
        u8_w, s_row, x_i8, x_scale, x_sum, R, M, K, raw_ld, raw_add, raw_dst);
  } else {
    const int gx = (M + 3) >> 2;
    m5_fitq1_plain8_dp4a_kernel<<<static_cast<unsigned>(gx), 128, 0, s>>>(
        u8_w, s_row, x_i8, x_scale, x_sum, R, M, K, raw_ld, raw_add, raw_dst);
  }

  if (need_rot_out) {
    launch_m5_fitq1_inv_rot_out(raw_dst, out_signs, R, M, raw_ld, ld_y, rot_out, add_to_y, y_out, s);
  }
}

void launch_m5_fitq1_packed_linear_split2(uint8_t code, const uint32_t* streams, const uint16_t* s_row,
                                          const uint32_t* out_signs, float unit, int32_t /*c256*/, int rot_out,
                                          const int8_t* x_i8, const float* x_scale, const int32_t* x_sum,
                                          const float* x_rot_f32,
                                          int R, int split_m, int M, int K,
                                          float* y1, int ld_y1, float* y2, int ld_y2,
                                          bool exact_mode, bool det_mode, cudaStream_t s) {
  if (R <= 0 || M <= 0 || K <= 0) return;
  const bool use_imma = !exact_mode && !det_mode && (R >= 8) && ((K & 31) == 0);
  const int gx_tile = (M + 63) >> 6;
  const int tr_n = (M + 15) >> 4;
  const bool use_ks8 = (tr_n < 288);

  auto dispatch = [&]<int C>() {
    if (exact_mode) {
      m5_fitq1_packed_exact_kernel<C><<<static_cast<unsigned>(gx_tile), 128, 0, s>>>(
          streams, s_row, unit, x_rot_f32, R, M, K, ld_y1, false, y1, y2, ld_y2, split_m);
    } else if (use_imma) {
      const dim3 grid(static_cast<unsigned>(gx_tile), static_cast<unsigned>((R + 31) >> 5));
      m5_fitq1_packed_imma_kernel<C><<<grid, 128, 0, s>>>(
          streams, s_row, unit, x_i8, x_scale, x_sum, R, M, K, ld_y1, false, y1, y2, ld_y2, split_m);
    } else if (use_ks8) {
      if (R == 1) {
        m5_fitq1_packed_dp4a_ks_kernel<C, 8, 1><<<static_cast<unsigned>(tr_n), 256, 0, s>>>(
            streams, s_row, unit, x_i8, x_scale, x_sum, R, M, K, ld_y1, false, y1, y2, ld_y2, split_m);
      } else {
        m5_fitq1_packed_dp4a_ks_kernel<C, 8, 4><<<static_cast<unsigned>(tr_n), 256, 0, s>>>(
            streams, s_row, unit, x_i8, x_scale, x_sum, R, M, K, ld_y1, false, y1, y2, ld_y2, split_m);
      }
    } else {
      const unsigned gx4 = static_cast<unsigned>((tr_n + 1) >> 1);
      if (R == 1) {
        m5_fitq1_packed_dp4a_ks_kernel<C, 4, 1><<<gx4, 256, 0, s>>>(
            streams, s_row, unit, x_i8, x_scale, x_sum, R, M, K, ld_y1, false, y1, y2, ld_y2, split_m);
      } else {
        m5_fitq1_packed_dp4a_ks_kernel<C, 4, 4><<<gx4, 256, 0, s>>>(
            streams, s_row, unit, x_i8, x_scale, x_sum, R, M, K, ld_y1, false, y1, y2, ld_y2, split_m);
      }
    }
  };

  switch (code) {
    case kCodeT2:   dispatch.template operator()<kCodeT2>(); break;
    case kCodeT2P5: dispatch.template operator()<kCodeT2P5>(); break;
    case kCodeT3:   dispatch.template operator()<kCodeT3>(); break;
    case kCodeT3P5: dispatch.template operator()<kCodeT3P5>(); break;
    case kCodeT4:   dispatch.template operator()<kCodeT4>(); break;
    case kCodeT5:   dispatch.template operator()<kCodeT5>(); break;
    case kCodeT6:   dispatch.template operator()<kCodeT6>(); break;
    default: fail("mistral5 fitq1: unsupported code id {}", static_cast<int>(code));
  }

  if (rot_out > 1) {
    if (rot_out == 128 && (M & 127) == 0 && (split_m & 127) == 0) {
      const int n_warps = R * (M >> 7);
      const int grid = (n_warps + 3) >> 2;
      m5_fitq1_inv_rot128_kernel<<<static_cast<unsigned>(grid), 128, 0, s>>>(
          y1, out_signs, R, M, ld_y1, ld_y1, false, y1, y2, ld_y2, split_m);
    } else {
      const int grid = R * (M / rot_out);
      const size_t smem = static_cast<size_t>(std::max(rot_out, 256)) * sizeof(float);
      m5_fitq1_inv_rot_gen_kernel<<<static_cast<unsigned>(grid), 256, smem, s>>>(
          y1, out_signs, R, M, ld_y1, ld_y1, rot_out, false, y1, y2, ld_y2, split_m);
    }
  }
}

bool launch_m5_fitq1_plain8_lm_argmax(const uint8_t* u8_w, const uint16_t* s_row,
                                      const int8_t* x_i8, const float* x_scale, const int32_t* x_sum,
                                      const float* x_rot_f32,
                                      int R, int V_local, int v0, int K, bool exact_mode,
                                      float* blk_val_scratch, int32_t* blk_idx_scratch,
                                      float* max_val_out, int32_t* argmax_out, cudaStream_t s,
                                      const uint32_t* mask_words, int mask_stride_words) {
  if (R <= 0 || R > 16 || V_local <= 0 || (K & 15) != 0) return false;
  const int n_blks = std::min(1024, std::max(1, (V_local + 7) >> 3));
  if (exact_mode) {
    m5_fitq1_plain8_lm_argmax_stage1_kernel<true><<<static_cast<unsigned>(n_blks), 256, 0, s>>>(
        u8_w, s_row, nullptr, nullptr, nullptr, x_rot_f32, R, V_local, v0, K,
        mask_words, mask_stride_words, blk_val_scratch, blk_idx_scratch);
  } else {
    m5_fitq1_plain8_lm_argmax_stage1_kernel<false><<<static_cast<unsigned>(n_blks), 256, 0, s>>>(
        u8_w, s_row, x_i8, x_scale, x_sum, nullptr, R, V_local, v0, K,
        mask_words, mask_stride_words, blk_val_scratch, blk_idx_scratch);
  }
  m5_fitq1_lm_argmax_stage2_kernel<<<static_cast<unsigned>(R), 256, 0, s>>>(
      blk_val_scratch, blk_idx_scratch, R, n_blks, max_val_out, argmax_out);
  return true;
}

void launch_m5_fitq1_router_topk_bucket_resident(
    const float* router_logits, const float* exp_bias,
    int R, int n_exp, int K_top, bool bias_in_logits,
    bool weights_norm, float routed_scale,
    int e0, int E_l, int D_lat,
    const Fitq1ExpertDesc* d_all_up_descs, const Fitq1ExpertDesc* d_all_dn_descs,
    int32_t* top_ids, float* top_w,
    Fitq1ExpertDesc* d_active_up_descs, Fitq1ExpertDesc* d_active_dn_descs,
    int32_t* d_starts, int32_t* d_cell_row, float* d_cell_w,
    int32_t* d_counts, float* d_ar_buf_zero, cudaStream_t s) {
  if (R <= 0 || n_exp <= 0 || K_top <= 0) return;
  m5_fitq1_router_topk_bucket_resident_kernel<<<1, 256, 0, s>>>(
      router_logits, exp_bias, R, n_exp, K_top, bias_in_logits, weights_norm, routed_scale,
      e0, E_l, D_lat, d_all_up_descs, d_all_dn_descs, top_ids, top_w,
      d_active_up_descs, d_active_dn_descs, d_starts, d_cell_row, d_cell_w, d_counts, d_ar_buf_zero);
}

void launch_m5_fitq1_moe_up(int ng_max, int cells_max, int K, int M,
                            bool exact_mode, bool det_mode, bool decode_fast,
                            const Fitq1ExpertDesc* d_up_descs, const int32_t* d_starts,
                            const int32_t* d_cell_row,
                            const int8_t* z_i8, const float* z_scale, const int32_t* z_sum,
                            const float* z_rot_f32,
                            float* h_out, cudaStream_t s, const int32_t* d_counts) {
  if (ng_max <= 0 || cells_max <= 0 || K <= 0 || M <= 0) return;
  const dim3 grid4(static_cast<unsigned>((M + 63) >> 6), static_cast<unsigned>(ng_max));
  const bool use_imma = !exact_mode && !det_mode && !decode_fast && ((K & 31) == 0);
  if (exact_mode) {
    m5_fitq1_moe_exact_kernel<false><<<grid4, 128, 0, s>>>(
        d_up_descs, d_starts, d_cell_row, z_rot_f32,
        ng_max, K, M, h_out, d_counts);
  } else if (use_imma) {
    m5_fitq1_moe_imma_kernel<false><<<grid4, 128, 0, s>>>(
        d_up_descs, d_starts, d_cell_row, z_i8, z_scale, z_sum,
        ng_max, K, M, h_out, d_counts);
  } else {
    const dim3 grid_ks4(static_cast<unsigned>((M + 31) >> 5), static_cast<unsigned>(ng_max));
    m5_fitq1_moe_dp4a_ks4_kernel<false><<<grid_ks4, 256, 0, s>>>(
        d_up_descs, d_starts, d_cell_row, z_i8, z_scale, z_sum,
        ng_max, K, M, h_out, d_counts);
  }
  const int n_warps = cells_max * (M >> 7);
  const int rgrid = (n_warps + 3) >> 2;
  m5_fitq1_moe_inv_rot_kernel<false, false><<<static_cast<unsigned>(rgrid), 128, 0, s>>>(
      h_out, d_up_descs, d_starts, d_cell_row, nullptr, ng_max, cells_max, M, h_out, d_counts);
}

void launch_m5_fitq1_moe_down(int ng_max, int cells_max, int K, int M,
                              bool exact_mode, bool det_mode, bool atomic_out, bool decode_fast,
                              const Fitq1ExpertDesc* d_dn_descs, const int32_t* d_starts,
                              const int32_t* d_cell_row, const float* d_cell_w,
                              const int8_t* h_i8, const float* h_scale, const int32_t* h_sum,
                              const float* h_rot_f32,
                              float* cell_tmp, float* z_out, cudaStream_t s,
                              const int32_t* d_counts) {
  if (ng_max <= 0 || cells_max <= 0 || K <= 0 || M <= 0) return;
  const dim3 grid4(static_cast<unsigned>((M + 63) >> 6), static_cast<unsigned>(ng_max));
  const bool use_imma = !exact_mode && !det_mode && !decode_fast && ((K & 31) == 0);
  if (exact_mode) {
    m5_fitq1_moe_exact_kernel<true><<<grid4, 128, 0, s>>>(
        d_dn_descs, d_starts, d_cell_row, h_rot_f32,
        ng_max, K, M, cell_tmp, d_counts);
  } else if (use_imma) {
    m5_fitq1_moe_imma_kernel<true><<<grid4, 128, 0, s>>>(
        d_dn_descs, d_starts, d_cell_row, h_i8, h_scale, h_sum,
        ng_max, K, M, cell_tmp, d_counts);
  } else {
    const dim3 grid_ks4(static_cast<unsigned>((M + 31) >> 5), static_cast<unsigned>(ng_max));
    m5_fitq1_moe_dp4a_ks4_kernel<true><<<grid_ks4, 256, 0, s>>>(
        d_dn_descs, d_starts, d_cell_row, h_i8, h_scale, h_sum,
        ng_max, K, M, cell_tmp, d_counts);
  }
  const int n_warps = cells_max * (M >> 7);
  const int rgrid = (n_warps + 3) >> 2;
  if (atomic_out) {
    m5_fitq1_moe_inv_rot_kernel<true, true><<<static_cast<unsigned>(rgrid), 128, 0, s>>>(
        cell_tmp, d_dn_descs, d_starts, d_cell_row, d_cell_w, ng_max, cells_max, M, z_out, d_counts);
  } else {
    m5_fitq1_moe_inv_rot_kernel<true, false><<<static_cast<unsigned>(rgrid), 128, 0, s>>>(
        cell_tmp, d_dn_descs, d_starts, d_cell_row, d_cell_w, ng_max, cells_max, M, z_out, d_counts);
  }
}

// ---- 6. Synthetic Ampere GPU Conformance & Kernel Self-Check ----

int run_fitq1_synthetic_kcheck(int dev) {
  VX_CK(cudaSetDevice(dev));
  int fails = 0;

  auto next_u32 = [](uint64_t& st) -> uint32_t {
    st = st * 6364136223846793005ULL + 1442695040888963407ULL;
    return static_cast<uint32_t>(st >> 32);
  };
  auto f32_to_f16 = [](float f) -> uint16_t {
    __half h = __float2half_rn(f);
    uint16_t b = 0;
    std::memcpy(&b, &h, 2);
    return b;
  };
  auto cpu_rot_x = [](const std::vector<float>& x, int R, int K, const std::vector<uint32_t>& sin, int rot_in) {
    std::vector<double> xd(x.size());
    for (int r = 0; r < R; ++r) {
      for (int c = 0; c < K; ++c) {
        const double s = (rot_in > 1 && ((sin[static_cast<size_t>(c >> 5)] >> (c & 31)) & 1u)) ? -1.0 : 1.0;
        xd[static_cast<size_t>(r) * K + c] = static_cast<double>(x[static_cast<size_t>(r) * K + c]) * s;
      }
    }
    vx::fitq::fwht_rows_f64(xd.data(), R, K, rot_in);
    std::vector<float> out(x.size());
    for (size_t i = 0; i < x.size(); ++i) out[i] = static_cast<float>(xd[i]);
    return out;
  };
  auto cpu_inv_rot_y = [](const std::vector<float>& y, int R, int M, const std::vector<uint32_t>& sout, int rot_out) {
    std::vector<double> yd(y.size());
    for (size_t i = 0; i < y.size(); ++i) yd[i] = static_cast<double>(y[i]);
    vx::fitq::fwht_rows_f64(yd.data(), R, M, rot_out);
    std::vector<float> out(y.size());
    for (int r = 0; r < R; ++r) {
      for (int c = 0; c < M; ++c) {
        const double s = (rot_out > 1 && ((sout[static_cast<size_t>(c >> 5)] >> (c & 31)) & 1u)) ? -1.0 : 1.0;
        out[static_cast<size_t>(r) * M + c] = static_cast<float>(yd[static_cast<size_t>(r) * M + c] * s);
      }
    }
    return out;
  };

  uint64_t rng = 0xF17010012026ULL;
  // 1. Test ALL 7 packed code types (t2..t6) on R=1, 3 (dp4a) and R=17 (mma.m16n8k32), plus exact FP32!
  const int M = 256, K = 512, rot_in = 512, rot_out = 128;
  std::vector<uint32_t> h_sin(static_cast<size_t>(K / 32));
  std::vector<uint32_t> h_sout(static_cast<size_t>(M / 32));
  for (auto& w : h_sin) w = next_u32(rng);
  for (auto& w : h_sout) w = next_u32(rng);

  uint32_t *d_sin = nullptr, *d_sout = nullptr;
  VX_CK_ALLOC(cudaMalloc(&d_sin, h_sin.size() * 4));
  VX_CK_ALLOC(cudaMalloc(&d_sout, h_sout.size() * 4));
  VX_CK(cudaMemcpy(d_sin, h_sin.data(), h_sin.size() * 4, cudaMemcpyHostToDevice));
  VX_CK(cudaMemcpy(d_sout, h_sout.data(), h_sout.size() * 4, cudaMemcpyHostToDevice));

  const int R_max = 17;
  std::vector<float> h_x(static_cast<size_t>(R_max) * K);
  for (float& v : h_x) v = (static_cast<float>(next_u32(rng) & 0xFFFFu) / 32768.0f - 1.0f) * 1.5f;

  float *d_x = nullptr, *d_xrot = nullptr, *d_xs = nullptr, *d_y = nullptr, *d_ytmp = nullptr;
  int8_t* d_xi8 = nullptr;
  int32_t* d_xsum = nullptr;
  VX_CK_ALLOC(cudaMalloc(&d_x, h_x.size() * 4));
  VX_CK_ALLOC(cudaMalloc(&d_xrot, h_x.size() * 4));
  VX_CK_ALLOC(cudaMalloc(&d_xi8, h_x.size()));
  VX_CK_ALLOC(cudaMalloc(&d_xs, R_max * 4));
  VX_CK_ALLOC(cudaMalloc(&d_xsum, R_max * 4));
  VX_CK_ALLOC(cudaMalloc(&d_y, static_cast<size_t>(R_max) * M * 4));
  VX_CK_ALLOC(cudaMalloc(&d_ytmp, static_cast<size_t>(R_max) * M * 4));
  VX_CK(cudaMemcpy(d_x, h_x.data(), h_x.size() * 4, cudaMemcpyHostToDevice));

  const auto h_xrot_ref = cpu_rot_x(h_x, R_max, K, h_sin, rot_in);
  // Precompute CPU A8 reference matching FORMAT.md §9.2
  std::vector<int8_t> h_xi8_ref(static_cast<size_t>(R_max) * K);
  std::vector<float> h_xs_ref(R_max);
  std::vector<int32_t> h_xsum_ref(R_max, 0);
  for (int r = 0; r < R_max; ++r) {
    float am = 1e-8f;
    for (int c = 0; c < K; ++c) am = std::max(am, std::fabs(h_xrot_ref[static_cast<size_t>(r) * K + c]));
    const float inv_s = 127.0f / am;
    h_xs_ref[r] = am / 127.0f;
    int32_t sm = 0;
    for (int c = 0; c < K; ++c) {
      const int q = std::clamp(static_cast<int>(std::nearbyint(h_xrot_ref[static_cast<size_t>(r) * K + c] * inv_s)), -127, 127);
      h_xi8_ref[static_cast<size_t>(r) * K + c] = static_cast<int8_t>(q);
      sm += q;
    }
    h_xsum_ref[r] = sm;
  }

  for (int ci = kCodeT2; ci <= kCodeT6; ++ci) {
    const auto* cs = vx::fitq::code_spec(static_cast<vx::fitq::CodeType>(ci));
    const int n_tiles = (M / 16) * (K / 16);
    std::vector<uint32_t> h_streams(static_cast<size_t>(n_tiles) * cs->W);
    for (auto& w : h_streams) w = next_u32(rng);
    std::vector<uint16_t> h_srow(M);
    for (int r = 0; r < M; ++r) h_srow[r] = f32_to_f16(0.25f + 0.01f * (r % 17));
    const float unit = 0.02f;

    // CPU reference decoded rotated weight matrix
    std::vector<float> w_rot(static_cast<size_t>(M) * K);
    std::vector<uint8_t> q_tiles(static_cast<size_t>(n_tiles) * 256);
    vx::fitq::decode_rings(h_streams.data(), static_cast<size_t>(n_tiles), 256, cs->code, q_tiles.data());
    for (int tr = 0; tr < M / 16; ++tr) {
      for (int tc = 0; tc < K / 16; ++tc) {
        const uint8_t* qt = q_tiles.data() + (tr * (K / 16) + tc) * 256;
        for (int lr = 0; lr < 16; ++lr) {
          const int row = tr * 16 + lr;
          const float sr = vx::fitq::f16_bits_to_f32(h_srow[row]);
          for (int lc = 0; lc < 16; ++lc) {
            w_rot[static_cast<size_t>(row) * K + tc * 16 + lc] =
                ((static_cast<float>(qt[lr * 16 + lc]) - cs->centre) * unit) * sr;
          }
        }
      }
    }

    uint32_t* d_streams = nullptr;
    uint16_t* d_srow = nullptr;
    VX_CK_ALLOC(cudaMalloc(&d_streams, h_streams.size() * 4));
    VX_CK_ALLOC(cudaMalloc(&d_srow, h_srow.size() * 2));
    VX_CK(cudaMemcpy(d_streams, h_streams.data(), h_streams.size() * 4, cudaMemcpyHostToDevice));
    VX_CK(cudaMemcpy(d_srow, h_srow.data(), h_srow.size() * 2, cudaMemcpyHostToDevice));

    for (int test_r : {3, 17}) {
      // Exact FP32 check
      launch_m5_fitq1_rot_f32(d_x, d_sin, test_r, K, rot_in, false, 0.0f, d_xrot, nullptr);
      launch_m5_fitq1_packed_linear(static_cast<uint8_t>(ci), d_streams, d_srow, d_sout,
                                    unit, cs->c256, rot_out, nullptr, nullptr, nullptr, d_xrot,
                                    test_r, M, K, M, false, true, true, d_y, d_ytmp, nullptr);
      VX_CK(cudaDeviceSynchronize());
      std::vector<float> h_y_exact(static_cast<size_t>(test_r) * M);
      VX_CK(cudaMemcpy(h_y_exact.data(), d_y, h_y_exact.size() * 4, cudaMemcpyDeviceToHost));

      std::vector<float> y_tilde_ref(static_cast<size_t>(test_r) * M, 0.0f);
      for (int r = 0; r < test_r; ++r) {
        for (int o = 0; o < M; ++o) {
          double s = 0.0;
          for (int k = 0; k < K; ++k) {
            s += static_cast<double>(w_rot[static_cast<size_t>(o) * K + k]) *
                 static_cast<double>(h_xrot_ref[static_cast<size_t>(r) * K + k]);
          }
          y_tilde_ref[static_cast<size_t>(r) * M + o] = static_cast<float>(s);
        }
      }
      const auto y_ref = cpu_inv_rot_y(y_tilde_ref, test_r, M, h_sout, rot_out);
      double max_exact = 0.0;
      for (size_t i = 0; i < y_ref.size(); ++i) {
        max_exact = std::max(max_exact, std::fabs(static_cast<double>(h_y_exact[i]) - static_cast<double>(y_ref[i])));
      }

      // Fast A8 check (dp4a for R=3, IMMA m16n8k32 for R=17)
      launch_m5_fitq1_rot_a8(d_x, d_sin, test_r, K, rot_in, false, 0.0f, d_xi8, d_xs, d_xsum, d_xrot, nullptr);
      launch_m5_fitq1_packed_linear(static_cast<uint8_t>(ci), d_streams, d_srow, d_sout,
                                    unit, cs->c256, rot_out, d_xi8, d_xs, d_xsum, nullptr,
                                    test_r, M, K, M, false, false, false, d_y, d_ytmp, nullptr);
      VX_CK(cudaDeviceSynchronize());
      std::vector<float> h_y_a8(static_cast<size_t>(test_r) * M);
      VX_CK(cudaMemcpy(h_y_a8.data(), d_y, h_y_a8.size() * 4, cudaMemcpyDeviceToHost));

      // Compare against CPU A8 integer formula (§9.3)
      std::vector<float> y_a8_tilde_ref(static_cast<size_t>(test_r) * M, 0.0f);
      for (int r = 0; r < test_r; ++r) {
        for (int o = 0; o < M; ++o) {
          int64_t acc = 0;
          const int tr = o / 16, lr = o % 16;
          for (int tc = 0; tc < K / 16; ++tc) {
            const uint8_t* qt = q_tiles.data() + (tr * (K / 16) + tc) * 256 + lr * 16;
            for (int lc = 0; lc < 16; ++lc) {
              acc += static_cast<int64_t>(qt[lc]) *
                     static_cast<int64_t>(h_xi8_ref[static_cast<size_t>(r) * K + tc * 16 + lc]);
            }
          }
          const int64_t ctd = 256LL * acc - static_cast<int64_t>(cs->c256) * h_xsum_ref[r];
          y_a8_tilde_ref[static_cast<size_t>(r) * M + o] =
              static_cast<float>(ctd) * (1.0f / 256.0f) * h_xs_ref[r] * unit * vx::fitq::f16_bits_to_f32(h_srow[o]);
        }
      }
      const auto y_a8_ref = cpu_inv_rot_y(y_a8_tilde_ref, test_r, M, h_sout, rot_out);
      double max_a8 = 0.0;
      for (size_t i = 0; i < y_a8_ref.size(); ++i) {
        max_a8 = std::max(max_a8, std::fabs(static_cast<double>(h_y_a8[i]) - static_cast<double>(y_a8_ref[i])));
      }

      const bool ok = (max_exact < 2e-3) && (max_a8 < 5e-3);
      if (!ok) ++fails;
      std::printf("  fitq1 %-4s R=%2d (%s): exact_err=%.3e a8_err=%.3e [%s]\n",
                  cs->name, test_r, test_r >= 8 ? "IMMA" : "dp4a", max_exact, max_a8, ok ? "PASS" : "FAIL");
    }
    if (ci == kCodeT2) {
      // Verify fused split2 output (exact FP32 + dp4a R=3 + IMMA R=17) bit-identically matches single output!
      float *d_y1 = nullptr, *d_y2 = nullptr;
      const int split_m = 128;
      VX_CK_ALLOC(cudaMalloc(&d_y1, static_cast<size_t>(R_max) * split_m * 4));
      VX_CK_ALLOC(cudaMalloc(&d_y2, static_cast<size_t>(R_max) * (M - split_m) * 4));
      for (int test_r : {3, 17}) {
        launch_m5_fitq1_rot_a8(d_x, d_sin, test_r, K, rot_in, false, 0.0f, d_xi8, d_xs, d_xsum, d_xrot, nullptr);
        launch_m5_fitq1_packed_linear(static_cast<uint8_t>(ci), d_streams, d_srow, d_sout,
                                      unit, cs->c256, rot_out, d_xi8, d_xs, d_xsum, nullptr,
                                      test_r, M, K, M, false, false, false, d_y, d_ytmp, nullptr);
        launch_m5_fitq1_packed_linear_split2(static_cast<uint8_t>(ci), d_streams, d_srow, d_sout,
                                             unit, cs->c256, rot_out, d_xi8, d_xs, d_xsum, nullptr,
                                             test_r, split_m, M, K, d_y1, split_m, d_y2, M - split_m,
                                             false, false, nullptr);
        VX_CK(cudaDeviceSynchronize());
        std::vector<float> hy(static_cast<size_t>(test_r) * M);
        std::vector<float> hy1(static_cast<size_t>(test_r) * split_m);
        std::vector<float> hy2(static_cast<size_t>(test_r) * (M - split_m));
        VX_CK(cudaMemcpy(hy.data(), d_y, hy.size() * 4, cudaMemcpyDeviceToHost));
        VX_CK(cudaMemcpy(hy1.data(), d_y1, hy1.size() * 4, cudaMemcpyDeviceToHost));
        VX_CK(cudaMemcpy(hy2.data(), d_y2, hy2.size() * 4, cudaMemcpyDeviceToHost));
        double max_sp = 0.0;
        for (int r = 0; r < test_r; ++r) {
          for (int c = 0; c < split_m; ++c)
            max_sp = std::max(max_sp, std::fabs(static_cast<double>(hy[static_cast<size_t>(r) * M + c]) -
                                                static_cast<double>(hy1[static_cast<size_t>(r) * split_m + c])));
          for (int c = split_m; c < M; ++c)
            max_sp = std::max(max_sp, std::fabs(static_cast<double>(hy[static_cast<size_t>(r) * M + c]) -
                                                static_cast<double>(hy2[static_cast<size_t>(r) * (M - split_m) + (c - split_m)])));
        }
        const bool ok_sp = (max_sp == 0.0);
        if (!ok_sp) ++fails;
        std::printf("  fitq1 t2 split2 R=%2d: max_diff=%.3e [%s]\n", test_r, max_sp, ok_sp ? "PASS" : "FAIL");
      }
      cudaFree(d_y1);
      cudaFree(d_y2);
    }
    cudaFree(d_streams);
    cudaFree(d_srow);
  }

  // 2. Test Plain8 (dp4a + IMMA + Fused Masked LM Argmax)
  {
    std::vector<uint8_t> h_u8(static_cast<size_t>(M) * K);
    for (uint8_t& b : h_u8) b = static_cast<uint8_t>(next_u32(rng) & 0xFFu);
    std::vector<uint16_t> h_srow(M);
    for (int r = 0; r < M; ++r) h_srow[r] = f32_to_f16(0.01f * (1 + (r % 19)));
    uint8_t* d_u8 = nullptr;
    uint16_t* d_srow = nullptr;
    VX_CK_ALLOC(cudaMalloc(&d_u8, h_u8.size()));
    VX_CK_ALLOC(cudaMalloc(&d_srow, h_srow.size() * 2));
    VX_CK(cudaMemcpy(d_u8, h_u8.data(), h_u8.size(), cudaMemcpyHostToDevice));
    VX_CK(cudaMemcpy(d_srow, h_srow.data(), h_srow.size() * 2, cudaMemcpyHostToDevice));

    launch_m5_fitq1_rot_a8(d_x, d_sin, 17, K, rot_in, false, 0.0f, d_xi8, d_xs, d_xsum, d_xrot, nullptr);
    launch_m5_fitq1_plain8_linear(d_u8, d_srow, d_sout, rot_out, d_xi8, d_xs, d_xsum, nullptr,
                                  17, M, K, M, false, false, false, d_y, d_ytmp, nullptr);
    VX_CK(cudaDeviceSynchronize());
    std::vector<float> h_y_p8(17 * M);
    VX_CK(cudaMemcpy(h_y_p8.data(), d_y, h_y_p8.size() * 4, cudaMemcpyDeviceToHost));

    std::vector<float> yt_ref(17 * M);
    for (int r = 0; r < 17; ++r) {
      for (int o = 0; o < M; ++o) {
        int64_t acc = 0;
        for (int k = 0; k < K; ++k) {
          acc += static_cast<int64_t>(h_u8[static_cast<size_t>(o) * K + k]) *
                 static_cast<int64_t>(h_xi8_ref[static_cast<size_t>(r) * K + k]);
        }
        yt_ref[static_cast<size_t>(r) * M + o] =
            static_cast<float>(acc - 128LL * h_xsum_ref[r]) * h_xs_ref[r] * vx::fitq::f16_bits_to_f32(h_srow[o]);
      }
    }
    const auto y_p8_ref = cpu_inv_rot_y(yt_ref, 17, M, h_sout, rot_out);
    double max_p8 = 0.0;
    for (size_t i = 0; i < y_p8_ref.size(); ++i) {
      max_p8 = std::max(max_p8, std::fabs(static_cast<double>(h_y_p8[i]) - static_cast<double>(y_p8_ref[i])));
    }

    // Fused LM argmax (rot_out=1) check on R=4
    float *d_bv = nullptr, *d_mv = nullptr;
    int32_t *d_bi = nullptr, *d_mi = nullptr;
    VX_CK_ALLOC(cudaMalloc(&d_bv, 16 * 1024 * 4));
    VX_CK_ALLOC(cudaMalloc(&d_bi, 16 * 1024 * 4));
    VX_CK_ALLOC(cudaMalloc(&d_mv, 16 * 4));
    VX_CK_ALLOC(cudaMalloc(&d_mi, 16 * 4));
    const bool launched = launch_m5_fitq1_plain8_lm_argmax(
        d_u8, d_srow, d_xi8, d_xs, d_xsum, nullptr, 4, M, 1000, K, false,
        d_bv, d_bi, d_mv, d_mi, nullptr);
    VX_CK(cudaDeviceSynchronize());
    int32_t h_mi[4] = {};
    VX_CK(cudaMemcpy(h_mi, d_mi, sizeof(h_mi), cudaMemcpyDeviceToHost));
    bool am_ok = launched;
    for (int r = 0; r < 4; ++r) {
      float bv = -1e38f;
      int32_t bi = -1;
      for (int o = 0; o < M; ++o) {
        const float lv = yt_ref[static_cast<size_t>(r) * M + o];
        if (bi < 0 || lv > bv || (lv == bv && (1000 + o) < bi)) {
          bv = lv;
          bi = 1000 + o;
        }
      }
      if (h_mi[r] != bi) am_ok = false;
    }
    const bool ok = (max_p8 < 5e-3) && am_ok;
    if (!ok) ++fails;
    std::printf("  fitq1 plain8 R=17 (IMMA) + LM-argmax(R=4): err=%.3e argmax=%s [%s]\n",
                max_p8, am_ok ? "MATCH" : "MISMATCH", ok ? "PASS" : "FAIL");
    cudaFree(d_u8);
    cudaFree(d_srow);
    cudaFree(d_bv);
    cudaFree(d_bi);
    cudaFree(d_mv);
    cudaFree(d_mi);
  }

  cudaFree(d_sin);
  cudaFree(d_sout);
  cudaFree(d_x);
  cudaFree(d_xrot);
  cudaFree(d_xi8);
  cudaFree(d_xs);
  cudaFree(d_xsum);
  cudaFree(d_y);
  cudaFree(d_ytmp);
  return fails;
}

}  // namespace vx::mistral5::fitq1
