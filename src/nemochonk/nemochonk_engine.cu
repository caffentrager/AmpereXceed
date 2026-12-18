#include "nemochonk/nemochonk_engine.h"
#include "nemochonk/nemochonk_cpu_moe.h"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <numeric>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

#include "core/error.h"
#include "core/ggml_types.h"
#include "quant/dequant.h"
#include "quant/nvfp4.h"

namespace vx::nemochonk {
namespace {

#define NC_CUDA_CHECK(expr)                                                                  \
  do {                                                                                       \
    cudaError_t _err = (expr);                                                               \
    if (_err != cudaSuccess) {                                                               \
      fail("nemochonk cuda error ({}) at {}: {}", cudaGetErrorString(_err), __LINE__, #expr); \
    }                                                                                        \
  } while (0)

struct DevBuf {
  void* ptr = nullptr;
  size_t bytes = 0;
  DevBuf() = default;
  ~DevBuf() { reset(); }
  DevBuf(const DevBuf&) = delete;
  DevBuf& operator=(const DevBuf&) = delete;
  DevBuf(DevBuf&& o) noexcept : ptr(o.ptr), bytes(o.bytes) {
    o.ptr = nullptr;
    o.bytes = 0;
  }
  DevBuf& operator=(DevBuf&& o) noexcept {
    if (this != &o) {
      reset();
      ptr = o.ptr;
      bytes = o.bytes;
      o.ptr = nullptr;
      o.bytes = 0;
    }
    return *this;
  }
  void alloc(size_t n) {
    reset();
    if (n == 0) return;
    NC_CUDA_CHECK(cudaMalloc(&ptr, n));
    bytes = n;
  }
  void zero(cudaStream_t st = nullptr) {
    if (ptr && bytes) {
      if (st) NC_CUDA_CHECK(cudaMemsetAsync(ptr, 0, bytes, st));
      else NC_CUDA_CHECK(cudaMemset(ptr, 0, bytes));
    }
  }
  void reset() {
    if (ptr) {
      cudaFree(ptr);
      ptr = nullptr;
      bytes = 0;
    }
  }
  template <class T>
  T* as() const {
    return reinterpret_cast<T*>(ptr);
  }
};

struct DevView {
  void* ptr = nullptr;
  size_t bytes = 0;
  template <class T>
  T* as() const {
    return reinterpret_cast<T*>(ptr);
  }
  void bind(void* base, size_t& off, size_t nbytes) {
    off = (off + 255ull) & ~255ull;
    ptr = static_cast<uint8_t*>(base) + off;
    bytes = nbytes;
    off += nbytes;
  }
};

struct PinnedBuf {
  void* ptr = nullptr;
  size_t bytes = 0;
  PinnedBuf() = default;
  ~PinnedBuf() { reset(); }
  PinnedBuf(const PinnedBuf&) = delete;
  PinnedBuf& operator=(const PinnedBuf&) = delete;
  void alloc(size_t n) {
    reset();
    if (n == 0) return;
    NC_CUDA_CHECK(cudaMallocHost(&ptr, n));
    bytes = n;
  }
  void reset() {
    if (ptr) {
      cudaFreeHost(ptr);
      ptr = nullptr;
      bytes = 0;
    }
  }
  template <class T>
  T* as() const {
    return reinterpret_cast<T*>(ptr);
  }
};

// Device matrix representation:
//   - PlanarQ8: 128-bit aligned int8 weights `qs[rows * cols]` + half scales `ds[rows * (cols/32)]` -> peak dp4a speed!
//   - F32 / F16 / BF16 / MXFP4: raw contiguous row-major bytes in VRAM.
enum class DevMatKind : uint8_t { None, F32, F16, BF16, PlanarQ8, MXFP4 };

struct DevMat {
  DevMatKind kind = DevMatKind::None;
  int rows = 0;
  int cols = 0;
  DevBuf data;    // F32/F16/BF16/MXFP4 bytes, or PlanarQ8 int8 qs
  DevBuf scales;  // PlanarQ8 __half scales [rows * (cols/32)]
  size_t total_bytes() const { return data.bytes + scales.bytes; }
};

struct HostTensorRef {
  const uint8_t* data = nullptr;
  uint32_t type = 0;
  int64_t ne0 = 0;
  int64_t ne1 = 0;
  int64_t ne2 = 0;
  size_t row_bytes = 0;
  size_t slice_bytes = 0;
};

HostTensorRef get_host_tensor(const gguf::ModelFiles& mf, const std::string& name) {
  const gguf::TensorInfo* ti = mf.tensor(name);
  if (!ti) fail("nemochonk engine: missing required tensor '{}'", name);
  HostTensorRef r;
  r.data = mf.tensor_data(*ti);
  r.type = ti->type;
  r.ne0 = ti->shape.size() >= 1 ? static_cast<int64_t>(ti->shape[0]) : 1;
  r.ne1 = ti->shape.size() >= 2 ? static_cast<int64_t>(ti->shape[1]) : 1;
  r.ne2 = ti->shape.size() >= 3 ? static_cast<int64_t>(ti->shape[2]) : 1;
  const auto rb_opt = ggml_tensor_bytes(ti->type, static_cast<uint64_t>(r.ne0));
  if (!rb_opt) fail("nemochonk engine: cannot compute row bytes for '{}' (type {}, ne0={})", name, ti->type, r.ne0);
  r.row_bytes = static_cast<size_t>(*rb_opt);
  r.slice_bytes = r.row_bytes * static_cast<size_t>(r.ne1);
  return r;
}

// ---- CUDA Device Helpers ----------------------------------------------------

__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
  for (int mask = 16; mask > 0; mask >>= 1) {
    v += __shfl_xor_sync(0xFFFFFFFFu, v, mask);
  }
  return v;
}

__device__ __forceinline__ float warp_max(float v) {
#pragma unroll
  for (int mask = 16; mask > 0; mask >>= 1) {
    v = fmaxf(v, __shfl_xor_sync(0xFFFFFFFFu, v, mask));
  }
  return v;
}

__device__ __forceinline__ float dev_bf16_to_f32(uint16_t b) {
  return __uint_as_float(static_cast<uint32_t>(b) << 16);
}

__device__ __forceinline__ float dev_silu(float x) {
  return x / (1.0f + expf(-x));
}

__device__ __forceinline__ float dev_sigmoid(float x) {
  return 1.0f / (1.0f + expf(-x));
}

__device__ __forceinline__ float dev_softplus(float x) {
  if (x > 20.0f) return x;
  if (x < -20.0f) return expf(x);
  return log1pf(expf(x));
}

__device__ __forceinline__ float dev_clamp_relu_sqr(float x, float limit) {
  if (x <= 0.0f) return 0.0f;
  if (limit > 0.0f) x = limit * tanhf(x / limit);
  return x * x;
}

// ---- Input Q8_1 quantization kernel for PlanarQ8 dp4a -----------------------

__global__ void quantize_x_q8_1_kernel(const float* __restrict__ x,
                                       int8_t* __restrict__ qx,
                                       float* __restrict__ dx,
                                       int T, int K) {
  const int nb = K >> 5;
  const int blk_id = blockIdx.x;
  const int t = blk_id / nb;
  const int b = blk_id % nb;
  if (t >= T) return;
  const int lane = threadIdx.x;  // 0..31
  const int idx = (t * K) + (b << 5) + lane;
  const float v = x[idx];
  const float amax = warp_max(fabsf(v));
  const float d = amax * (1.0f / 127.0f);
  const float id = (d > 0.0f) ? (1.0f / d) : 0.0f;
  int q = __float2int_rn(v * id);
  q = max(-127, min(127, q));
  qx[idx] = static_cast<int8_t>(q);
  if (lane == 0) dx[t * nb + b] = d;
}

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
__device__ __forceinline__ void nc_cp_async_16B(void* smem_ptr, const void* glob_ptr) {
  const unsigned smem_addr = static_cast<unsigned>(__cvta_generic_to_shared(smem_ptr));
  asm volatile("cp.async.ca.shared.global [%0], [%1], 16;\n" ::"r"(smem_addr), "l"(glob_ptr) : "memory");
}
__device__ __forceinline__ void nc_cp_async_commit() {
  asm volatile("cp.async.commit_group;\n" ::: "memory");
}
template <int N>
__device__ __forceinline__ void nc_cp_async_wait() {
  asm volatile("cp.async.wait_group %0;\n" ::"n"(N) : "memory");
}
__device__ __forceinline__ void nc_mma_m16n8k32_s32_s8(
    int32_t& d0, int32_t& d1, int32_t& d2, int32_t& d3,
    int32_t a0, int32_t a1, int32_t a2, int32_t a3,
    int32_t b0, int32_t b1) {
  asm volatile(
      "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
      "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
      : "+r"(d0), "+r"(d1), "+r"(d2), "+r"(d3)
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
#endif

// ---- PlanarQ8 Ampere INT8 Tensor Core IMMA Prefill GEMM (m16n8k32, T >= 16) --
// 128 threads (4 warps): M_TILE = 64 (16 rows/warp), N_TILE = 32 (4 N-tiles x 8 tok), K_STEP = 128 (4 Q8 blks).
// Planar int8 weights are 32B-aligned per row -> pure 16B cp.async, 100% bank-conflict-free SMEM (W_STR=36), 0 spill.
__global__ void __launch_bounds__(128, 3) gemm_planar_q8_imma_kernel(
    const int8_t* __restrict__ Wq,
    const __half* __restrict__ Wd,
    const int8_t* __restrict__ Xq,
    const float* __restrict__ Xd,
    float* __restrict__ Y,
    int M, int K, int T, bool accum) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  constexpr int W_STR = 36;  // 9 x int4 = 36 int32: 16B aligned + 32-way bank-conflict-free for m16n8k32 loads
  __shared__ int32_t sm_w[2][64][W_STR];
  __shared__ int32_t sm_x[2][32][W_STR];
  __shared__ __half sm_wd[2][64][4];
  __shared__ float sm_xd[2][32][4];

  const int m_tile = static_cast<int>(blockIdx.x) * 64;
  const int n_tile = static_cast<int>(blockIdx.y) * 32;
  if (m_tile >= M || n_tile >= T) return;

  const int ntok = min(32, T - n_tile);
  const int nb32 = K >> 5;
  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int g_id = lane >> 2;  // 0..7
  const int t_id = lane & 3;   // 0..3

  auto stage_chunk = [&](int b0, int stg) {
    const int rem = min(4, nb32 - b0);
    const int rem_v4 = rem << 1;  // 2..8 int4s (16B each)
    const size_t k_byte_off = static_cast<size_t>(b0) << 5;
#pragma unroll
    for (int it = 0; it < 4; ++it) {
      const int idx = tid + it * 128;
      const int r = idx >> 3;  // 0..63
      const int v = idx & 7;   // 0..7
      if (v < rem_v4) {
        const int row = min(m_tile + r, M - 1);
        nc_cp_async_16B(&sm_w[stg][r][v * 4], Wq + static_cast<size_t>(row) * K + k_byte_off + (v << 4));
      }
    }
#pragma unroll
    for (int it = 0; it < 2; ++it) {
      const int idx = tid + it * 128;
      const int c = idx >> 3;  // 0..31
      const int v = idx & 7;   // 0..7
      if (v < rem_v4) {
        if (c < ntok) {
          nc_cp_async_16B(&sm_x[stg][c][v * 4], Xq + static_cast<size_t>(n_tile + c) * K + k_byte_off + (v << 4));
        } else {
          *reinterpret_cast<int4*>(&sm_x[stg][c][v * 4]) = make_int4(0, 0, 0, 0);
        }
      }
    }
#pragma unroll
    for (int it = 0; it < 2; ++it) {
      const int idx = tid + it * 128;
      const int r = idx >> 2;  // 0..63
      const int s = idx & 3;   // 0..3
      const int row = min(m_tile + r, M - 1);
      sm_wd[stg][r][s] = (s < rem) ? Wd[static_cast<size_t>(row) * nb32 + b0 + s] : __float2half(0.0f);
    }
    {
      const int c = tid >> 2;  // 0..31
      const int s = tid & 3;   // 0..3
      sm_xd[stg][c][s] = (c < ntok && s < rem) ? Xd[static_cast<size_t>(n_tile + c) * nb32 + b0 + s] : 0.0f;
    }
    nc_cp_async_commit();
  };

  stage_chunk(0, 0);

  float acc[4][4];
#pragma unroll
  for (int nt = 0; nt < 4; ++nt) {
    acc[nt][0] = 0.0f;
    acc[nt][1] = 0.0f;
    acc[nt][2] = 0.0f;
    acc[nt][3] = 0.0f;
  }

  const int r_lo_loc = warp * 16 + g_id;
  const int r_hi_loc = r_lo_loc + 8;

  for (int b0 = 0, stg_i = 0; b0 < nb32; b0 += 4, ++stg_i) {
    const int cur = stg_i & 1;
    const int rem = min(4, nb32 - b0);
    if (b0 + 4 < nb32) {
      stage_chunk(b0 + 4, cur ^ 1);
      nc_cp_async_wait<1>();
    } else {
      nc_cp_async_wait<0>();
    }
    __syncthreads();

    for (int s32 = 0; s32 < rem; ++s32) {
      const float sc_lo = __half2float(sm_wd[cur][r_lo_loc][s32]);
      const float sc_hi = __half2float(sm_wd[cur][r_hi_loc][s32]);
      const int k0 = (s32 << 3) + t_id;
      const int k1 = k0 + 4;
      const int32_t a0 = sm_w[cur][r_lo_loc][k0];
      const int32_t a1 = sm_w[cur][r_hi_loc][k0];
      const int32_t a2 = sm_w[cur][r_lo_loc][k1];
      const int32_t a3 = sm_w[cur][r_hi_loc][k1];
#pragma unroll
      for (int nt = 0; nt < 4; ++nt) {
        const int col_g = (nt << 3) + g_id;
        const int32_t b0_v = sm_x[cur][col_g][k0];
        const int32_t b1_v = sm_x[cur][col_g][k1];
        int32_t d0 = 0, d1 = 0, d2 = 0, d3 = 0;
        nc_mma_m16n8k32_s32_s8(d0, d1, d2, d3, a0, a1, a2, a3, b0_v, b1_v);
        const int c0 = (nt << 3) + (t_id << 1);
        const int c1 = c0 + 1;
        const float as0 = sm_xd[cur][c0][s32];
        const float as1 = sm_xd[cur][c1][s32];
        acc[nt][0] = fmaf(static_cast<float>(d0), sc_lo * as0, acc[nt][0]);
        acc[nt][1] = fmaf(static_cast<float>(d1), sc_lo * as1, acc[nt][1]);
        acc[nt][2] = fmaf(static_cast<float>(d2), sc_hi * as0, acc[nt][2]);
        acc[nt][3] = fmaf(static_cast<float>(d3), sc_hi * as1, acc[nt][3]);
      }
    }
    __syncthreads();
  }

  const int r_lo = m_tile + r_lo_loc;
  const int r_hi = m_tile + r_hi_loc;
#pragma unroll
  for (int nt = 0; nt < 4; ++nt) {
    const int c0 = (nt << 3) + (t_id << 1);
    const int c1 = c0 + 1;
    if (r_lo < M) {
      if (c0 < ntok) {
        float& dst = Y[static_cast<size_t>(n_tile + c0) * M + r_lo];
        dst = accum ? (dst + acc[nt][0]) : acc[nt][0];
      }
      if (c1 < ntok) {
        float& dst = Y[static_cast<size_t>(n_tile + c1) * M + r_lo];
        dst = accum ? (dst + acc[nt][1]) : acc[nt][1];
      }
    }
    if (r_hi < M) {
      if (c0 < ntok) {
        float& dst = Y[static_cast<size_t>(n_tile + c0) * M + r_hi];
        dst = accum ? (dst + acc[nt][2]) : acc[nt][2];
      }
      if (c1 < ntok) {
        float& dst = Y[static_cast<size_t>(n_tile + c1) * M + r_hi];
        dst = accum ? (dst + acc[nt][3]) : acc[nt][3];
      }
    }
  }
#else
  (void)Wq; (void)Wd; (void)Xq; (void)Xd; (void)Y; (void)M; (void)K; (void)T; (void)accum;
#endif
}

// ---- PlanarQ8 (coalesced 128-bit LDG + dp4a) Batched GEMM / GEMV ------------
// Each 32-element Q8 block = 2 consecutive 16-byte int4 half-blocks sharing 1 scale.
// Consecutive lanes read consecutive int4s (512B coalesced per warp) and keep all 32 lanes
// busy even at K=768 (48 half-blocks). Supports 2D grid (blockIdx.y tiles tokens by BT).

template <int BT>
__global__ void gemm_planar_q8_dp4a_kernel(const int8_t* __restrict__ Wq,
                                           const __half* __restrict__ Wd,
                                           const int8_t* __restrict__ Xq,
                                           const float* __restrict__ Xd,
                                           float* __restrict__ Y,
                                           int M, int K, int T, int t_base, bool accum) {
  const int warp_id = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int row = blockIdx.x * 4 + warp_id;
  const int tb = t_base + static_cast<int>(blockIdx.y) * BT;
  if (row >= M || tb >= T) return;

  const int nb = K >> 5;
  const int nhb = K >> 4;
  const int nt = min(BT, T - tb);
  const int4* Wq4 = reinterpret_cast<const int4*>(Wq + static_cast<size_t>(row) * K);
  const __half* Wdr = Wd + static_cast<size_t>(row) * nb;

  float acc[BT];
#pragma unroll
  for (int m = 0; m < BT; ++m) acc[m] = 0.0f;

  for (int hb = lane; hb < nhb; hb += 32) {
    const int b = hb >> 1;
    const float dw = __half2float(Wdr[b]);
    const int4 wv = Wq4[hb];

#pragma unroll
    for (int m = 0; m < BT; ++m) {
      if (m < nt) {
        const int t = tb + m;
        const int4* Xq4 = reinterpret_cast<const int4*>(Xq + static_cast<size_t>(t) * K);
        const int4 xv = Xq4[hb];
        int dp = 0;
        dp = __dp4a(wv.x, xv.x, dp);
        dp = __dp4a(wv.y, xv.y, dp);
        dp = __dp4a(wv.z, xv.z, dp);
        dp = __dp4a(wv.w, xv.w, dp);
        acc[m] += static_cast<float>(dp) * (dw * Xd[static_cast<size_t>(t) * nb + b]);
      }
    }
  }

#pragma unroll
  for (int m = 0; m < BT; ++m) {
    if (m < nt) {
      const float s = warp_sum(acc[m]);
      if (lane == 0) {
        float& dst = Y[static_cast<size_t>(tb + m) * M + row];
        dst = accum ? (dst + s) : s;
      }
    }
  }
}

// ---- BF16 Batched GEMM / GEMV (vectorized 128-bit uint4 = 8 BF16s) ----------

template <int BT>
__global__ void gemm_bf16_kernel(const uint16_t* __restrict__ W,
                                 const float* __restrict__ X,
                                 float* __restrict__ Y,
                                 int M, int K, int T, int t_base, bool accum) {
  const int warp_id = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int row = blockIdx.x * 4 + warp_id;
  const int tb = t_base + static_cast<int>(blockIdx.y) * BT;
  if (row >= M || tb >= T) return;

  const int nt = min(BT, T - tb);
  const uint16_t* Wr = W + static_cast<size_t>(row) * K;
  float acc[BT];
#pragma unroll
  for (int m = 0; m < BT; ++m) acc[m] = 0.0f;

  const int k8 = ((K & 7) == 0) ? (K >> 3) : 0;
  const uint4* Wr8 = reinterpret_cast<const uint4*>(Wr);
  for (int i = lane; i < k8; i += 32) {
    const uint4 wv = Wr8[i];
    const float w0 = dev_bf16_to_f32(static_cast<uint16_t>(wv.x & 0xFFFFu));
    const float w1 = dev_bf16_to_f32(static_cast<uint16_t>(wv.x >> 16));
    const float w2 = dev_bf16_to_f32(static_cast<uint16_t>(wv.y & 0xFFFFu));
    const float w3 = dev_bf16_to_f32(static_cast<uint16_t>(wv.y >> 16));
    const float w4 = dev_bf16_to_f32(static_cast<uint16_t>(wv.z & 0xFFFFu));
    const float w5 = dev_bf16_to_f32(static_cast<uint16_t>(wv.z >> 16));
    const float w6 = dev_bf16_to_f32(static_cast<uint16_t>(wv.w & 0xFFFFu));
    const float w7 = dev_bf16_to_f32(static_cast<uint16_t>(wv.w >> 16));
#pragma unroll
    for (int m = 0; m < BT; ++m) {
      if (m < nt) {
        const float4* X4 = reinterpret_cast<const float4*>(X + static_cast<size_t>(tb + m) * K);
        const float4 xa = X4[2 * i + 0];
        const float4 xb = X4[2 * i + 1];
        float a = acc[m];
        a = fmaf(w0, xa.x, a);
        a = fmaf(w1, xa.y, a);
        a = fmaf(w2, xa.z, a);
        a = fmaf(w3, xa.w, a);
        a = fmaf(w4, xb.x, a);
        a = fmaf(w5, xb.y, a);
        a = fmaf(w6, xb.z, a);
        a = fmaf(w7, xb.w, a);
        acc[m] = a;
      }
    }
  }
  for (int c = (k8 << 3) + lane; c < K; c += 32) {
    const float wf = dev_bf16_to_f32(Wr[c]);
#pragma unroll
    for (int m = 0; m < BT; ++m) {
      if (m < nt) acc[m] = fmaf(wf, X[static_cast<size_t>(tb + m) * K + c], acc[m]);
    }
  }
#pragma unroll
  for (int m = 0; m < BT; ++m) {
    if (m < nt) {
      const float s = warp_sum(acc[m]);
      if (lane == 0) {
        float& dst = Y[static_cast<size_t>(tb + m) * M + row];
        dst = accum ? (dst + s) : s;
      }
    }
  }
}

// ---- F16 Batched GEMM / GEMV (vectorized 128-bit uint4 = 8 F16s, 2D grid) ---

template <int BT>
__global__ void gemm_f16_kernel(const __half* __restrict__ W,
                                const float* __restrict__ X,
                                float* __restrict__ Y,
                                int M, int K, int T, int t_base, bool accum) {
  const int warp_id = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int row = blockIdx.x * 4 + warp_id;
  const int tb = t_base + static_cast<int>(blockIdx.y) * BT;
  if (row >= M || tb >= T) return;

  const int nt = min(BT, T - tb);
  const __half* Wr = W + static_cast<size_t>(row) * K;
  float acc[BT];
#pragma unroll
  for (int m = 0; m < BT; ++m) acc[m] = 0.0f;

  const int k8 = ((K & 7) == 0) ? (K >> 3) : 0;
  const uint4* Wr8 = reinterpret_cast<const uint4*>(Wr);
  for (int i = lane; i < k8; i += 32) {
    const uint4 wv = Wr8[i];
    const float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&wv.x));
    const float2 f1 = __half22float2(*reinterpret_cast<const __half2*>(&wv.y));
    const float2 f2 = __half22float2(*reinterpret_cast<const __half2*>(&wv.z));
    const float2 f3 = __half22float2(*reinterpret_cast<const __half2*>(&wv.w));
#pragma unroll
    for (int m = 0; m < BT; ++m) {
      if (m < nt) {
        const float4* X4 = reinterpret_cast<const float4*>(X + static_cast<size_t>(tb + m) * K);
        const float4 xa = X4[2 * i + 0];
        const float4 xb = X4[2 * i + 1];
        float a = acc[m];
        a = fmaf(f0.x, xa.x, a);
        a = fmaf(f0.y, xa.y, a);
        a = fmaf(f1.x, xa.z, a);
        a = fmaf(f1.y, xa.w, a);
        a = fmaf(f2.x, xb.x, a);
        a = fmaf(f2.y, xb.y, a);
        a = fmaf(f3.x, xb.z, a);
        a = fmaf(f3.y, xb.w, a);
        acc[m] = a;
      }
    }
  }
  for (int c = (k8 << 3) + lane; c < K; c += 32) {
    const float wf = __half2float(Wr[c]);
#pragma unroll
    for (int m = 0; m < BT; ++m) {
      if (m < nt) acc[m] = fmaf(wf, X[static_cast<size_t>(tb + m) * K + c], acc[m]);
    }
  }
#pragma unroll
  for (int m = 0; m < BT; ++m) {
    if (m < nt) {
      const float s = warp_sum(acc[m]);
      if (lane == 0) {
        float& dst = Y[static_cast<size_t>(tb + m) * M + row];
        dst = accum ? (dst + s) : s;
      }
    }
  }
}

// ---- F32 Batched GEMM / GEMV (vectorized float4, 2D grid) -------------------

template <int BT>
__global__ void gemm_f32_kernel(const float* __restrict__ W,
                                const float* __restrict__ X,
                                float* __restrict__ Y,
                                int M, int K, int T, int t_base, bool accum) {
  const int warp_id = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int row = blockIdx.x * 4 + warp_id;
  const int tb = t_base + static_cast<int>(blockIdx.y) * BT;
  if (row >= M || tb >= T) return;

  const int nt = min(BT, T - tb);
  const float* Wr = W + static_cast<size_t>(row) * K;
  float acc[BT];
#pragma unroll
  for (int m = 0; m < BT; ++m) acc[m] = 0.0f;

  const int k4 = ((K & 3) == 0) ? (K >> 2) : 0;
  const float4* W4 = reinterpret_cast<const float4*>(Wr);
  for (int i = lane; i < k4; i += 32) {
    const float4 wv = W4[i];
#pragma unroll
    for (int m = 0; m < BT; ++m) {
      if (m < nt) {
        const float4 xv = reinterpret_cast<const float4*>(X + static_cast<size_t>(tb + m) * K)[i];
        float a = acc[m];
        a = fmaf(wv.x, xv.x, a);
        a = fmaf(wv.y, xv.y, a);
        a = fmaf(wv.z, xv.z, a);
        a = fmaf(wv.w, xv.w, a);
        acc[m] = a;
      }
    }
  }
  for (int c = (k4 << 2) + lane; c < K; c += 32) {
    const float wf = Wr[c];
#pragma unroll
    for (int m = 0; m < BT; ++m) {
      if (m < nt) acc[m] = fmaf(wf, X[static_cast<size_t>(tb + m) * K + c], acc[m]);
    }
  }
#pragma unroll
  for (int m = 0; m < BT; ++m) {
    if (m < nt) {
      const float s = warp_sum(acc[m]);
      if (lane == 0) {
        float& dst = Y[static_cast<size_t>(tb + m) * M + row];
        dst = accum ? (dst + s) : s;
      }
    }
  }
}

// ---- GPU MXFP4 Expert Kernels (zero-LDS __byte_perm nibble decode, exact FP32 FMA) ----

__device__ __forceinline__ float dot_mxfp4_block_f32(const uint8_t* blk, const float* xb) {
  const float d = quant::nvfp::ue8m0_to_f32_half(blk[0]);
  float bsum = 0.0f;
#pragma unroll
  for (int g = 0; g < 4; ++g) {
    const uint32_t raw = static_cast<uint32_t>(blk[1 + 4 * g + 0]) |
                         (static_cast<uint32_t>(blk[1 + 4 * g + 1]) << 8) |
                         (static_cast<uint32_t>(blk[1 + 4 * g + 2]) << 16) |
                         (static_cast<uint32_t>(blk[1 + 4 * g + 3]) << 24);
    const uint32_t lo_i8 = quant::nvfp::e2m1_nibbles4_to_i8x4(raw & 0x0F0F0F0Fu);
    const uint32_t hi_i8 = quant::nvfp::e2m1_nibbles4_to_i8x4((raw >> 4) & 0x0F0F0F0Fu);
    const float4 xlo = *reinterpret_cast<const float4*>(xb + 4 * g);
    const float4 xhi = *reinterpret_cast<const float4*>(xb + 16 + 4 * g);
    bsum = fmaf(static_cast<float>(static_cast<int8_t>(lo_i8 & 0xFFu)), xlo.x, bsum);
    bsum = fmaf(static_cast<float>(static_cast<int8_t>((lo_i8 >> 8) & 0xFFu)), xlo.y, bsum);
    bsum = fmaf(static_cast<float>(static_cast<int8_t>((lo_i8 >> 16) & 0xFFu)), xlo.z, bsum);
    bsum = fmaf(static_cast<float>(static_cast<int8_t>((lo_i8 >> 24) & 0xFFu)), xlo.w, bsum);
    bsum = fmaf(static_cast<float>(static_cast<int8_t>(hi_i8 & 0xFFu)), xhi.x, bsum);
    bsum = fmaf(static_cast<float>(static_cast<int8_t>((hi_i8 >> 8) & 0xFFu)), xhi.y, bsum);
    bsum = fmaf(static_cast<float>(static_cast<int8_t>((hi_i8 >> 16) & 0xFFu)), xhi.z, bsum);
    bsum = fmaf(static_cast<float>(static_cast<int8_t>((hi_i8 >> 24) & 0xFFu)), xhi.w, bsum);
  }
  return bsum * d;
}

struct GpuExpertHitDesc {
  int32_t cache_slot;
  int32_t token_idx;
  float weight;
};

struct GpuExpertTile {
  int32_t cache_slot;
  int32_t hit_off;
  int32_t cnt;  // 1..4
  int32_t pad;
};

struct GpuReduceTok {
  int32_t token_idx;
  int32_t off;
  int32_t cnt;
  int32_t pad;
};

__device__ __forceinline__ void decode_mxfp4_block_i8x32(const uint8_t* blk, int4& wlo, int4& whi) {
  auto load_u32 = [&](int g) -> uint32_t {
    const int o = 1 + (g << 2);
    return static_cast<uint32_t>(blk[o + 0]) | (static_cast<uint32_t>(blk[o + 1]) << 8) |
           (static_cast<uint32_t>(blk[o + 2]) << 16) | (static_cast<uint32_t>(blk[o + 3]) << 24);
  };
  const uint32_t r0 = load_u32(0);
  const uint32_t r1 = load_u32(1);
  const uint32_t r2 = load_u32(2);
  const uint32_t r3 = load_u32(3);
  wlo.x = static_cast<int32_t>(quant::nvfp::e2m1_nibbles4_to_i8x4(r0 & 0x0F0F0F0Fu));
  wlo.y = static_cast<int32_t>(quant::nvfp::e2m1_nibbles4_to_i8x4(r1 & 0x0F0F0F0Fu));
  wlo.z = static_cast<int32_t>(quant::nvfp::e2m1_nibbles4_to_i8x4(r2 & 0x0F0F0F0Fu));
  wlo.w = static_cast<int32_t>(quant::nvfp::e2m1_nibbles4_to_i8x4(r3 & 0x0F0F0F0Fu));
  whi.x = static_cast<int32_t>(quant::nvfp::e2m1_nibbles4_to_i8x4((r0 >> 4) & 0x0F0F0F0Fu));
  whi.y = static_cast<int32_t>(quant::nvfp::e2m1_nibbles4_to_i8x4((r1 >> 4) & 0x0F0F0F0Fu));
  whi.z = static_cast<int32_t>(quant::nvfp::e2m1_nibbles4_to_i8x4((r2 >> 4) & 0x0F0F0F0Fu));
  whi.w = static_cast<int32_t>(quant::nvfp::e2m1_nibbles4_to_i8x4((r3 >> 4) & 0x0F0F0F0Fu));
}

__device__ __forceinline__ float dp4a_mxfp4_i8x32(const int4& wlo, const int4& whi,
                                                  const int8_t* xq32, float scale) {
  const int4 xlo = *reinterpret_cast<const int4*>(xq32);
  const int4 xhi = *reinterpret_cast<const int4*>(xq32 + 16);
  int dp = 0;
  dp = __dp4a(wlo.x, xlo.x, dp);
  dp = __dp4a(wlo.y, xlo.y, dp);
  dp = __dp4a(wlo.z, xlo.z, dp);
  dp = __dp4a(wlo.w, xlo.w, dp);
  dp = __dp4a(whi.x, xhi.x, dp);
  dp = __dp4a(whi.y, xhi.y, dp);
  dp = __dp4a(whi.z, xhi.z, dp);
  dp = __dp4a(whi.w, xhi.w, dp);
  return static_cast<float>(dp) * scale;
}

// Fast grouped (up to 4 tokens per cache_slot tile) MXFP4 x Q8 dp4a up-projection + clamped ReLU^2.
// Reads each VRAM expert row ONCE for up to 4 tokens and runs 8x __dp4a per 32-block; zero stack/spill.
__global__ void gpu_expert_up_mxfp4_dp4a_grouped_kernel(
    const uint8_t* __restrict__ cache_pool,
    size_t slot_stride,
    size_t up_row_bytes,
    const GpuExpertTile* __restrict__ tiles,
    int n_tiles,
    const GpuExpertHitDesc* __restrict__ hits,
    const int8_t* __restrict__ lat_q8,
    const float* __restrict__ lat_qd,
    float* __restrict__ hidden_out,
    int D, int FF, float relu_clamp) {
  const int tile_idx = blockIdx.y;
  if (tile_idx >= n_tiles) return;
  const int warp_id = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int row = blockIdx.x * 4 + warp_id;
  if (row >= FF) return;

  const GpuExpertTile tl = tiles[tile_idx];
  const int cnt = tl.cnt;
  const int ho = tl.hit_off;
  const int32_t t0 = hits[ho + 0].token_idx;
  const int32_t t1 = (cnt > 1) ? hits[ho + 1].token_idx : t0;
  const int32_t t2 = (cnt > 2) ? hits[ho + 2].token_idx : t0;
  const int32_t t3 = (cnt > 3) ? hits[ho + 3].token_idx : t0;

  const uint8_t* up_row = cache_pool + static_cast<size_t>(tl.cache_slot) * slot_stride +
                          static_cast<size_t>(row) * up_row_bytes;
  const int nb = D >> 5;
  float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;

  for (int b = lane; b < nb; b += 32) {
    const uint8_t* blk = up_row + static_cast<size_t>(b) * 17;
    const float dw = quant::nvfp::ue8m0_to_f32_half(blk[0]);
    int4 wlo, whi;
    decode_mxfp4_block_i8x32(blk, wlo, whi);
    const int off = b << 5;
    a0 += dp4a_mxfp4_i8x32(wlo, whi, lat_q8 + static_cast<size_t>(t0) * D + off,
                           dw * lat_qd[static_cast<size_t>(t0) * nb + b]);
    if (cnt > 1) {
      a1 += dp4a_mxfp4_i8x32(wlo, whi, lat_q8 + static_cast<size_t>(t1) * D + off,
                             dw * lat_qd[static_cast<size_t>(t1) * nb + b]);
    }
    if (cnt > 2) {
      a2 += dp4a_mxfp4_i8x32(wlo, whi, lat_q8 + static_cast<size_t>(t2) * D + off,
                             dw * lat_qd[static_cast<size_t>(t2) * nb + b]);
    }
    if (cnt > 3) {
      a3 += dp4a_mxfp4_i8x32(wlo, whi, lat_q8 + static_cast<size_t>(t3) * D + off,
                             dw * lat_qd[static_cast<size_t>(t3) * nb + b]);
    }
  }

  const float s0 = warp_sum(a0);
  if (lane == 0) hidden_out[static_cast<size_t>(ho + 0) * FF + row] = dev_clamp_relu_sqr(s0, relu_clamp);
  if (cnt > 1) {
    const float s1 = warp_sum(a1);
    if (lane == 0) hidden_out[static_cast<size_t>(ho + 1) * FF + row] = dev_clamp_relu_sqr(s1, relu_clamp);
  }
  if (cnt > 2) {
    const float s2 = warp_sum(a2);
    if (lane == 0) hidden_out[static_cast<size_t>(ho + 2) * FF + row] = dev_clamp_relu_sqr(s2, relu_clamp);
  }
  if (cnt > 3) {
    const float s3 = warp_sum(a3);
    if (lane == 0) hidden_out[static_cast<size_t>(ho + 3) * FF + row] = dev_clamp_relu_sqr(s3, relu_clamp);
  }
}

// Fast grouped (up to 4 tokens per cache_slot tile) MXFP4 x Q8 dp4a down-projection with zero-block skip.
__global__ void gpu_expert_down_mxfp4_dp4a_grouped_kernel(
    const uint8_t* __restrict__ cache_pool,
    size_t slot_stride,
    size_t down_offset,
    size_t down_row_bytes,
    const GpuExpertTile* __restrict__ tiles,
    int n_tiles,
    const GpuExpertHitDesc* __restrict__ hits,
    const int8_t* __restrict__ exp_q8,
    const float* __restrict__ exp_qd,
    float* __restrict__ exp_out,
    int D, int FF) {
  const int tile_idx = blockIdx.y;
  if (tile_idx >= n_tiles) return;
  const int warp_id = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int row = blockIdx.x * 4 + warp_id;
  if (row >= D) return;

  const GpuExpertTile tl = tiles[tile_idx];
  const int cnt = tl.cnt;
  const int ho = tl.hit_off;
  const uint8_t* dn_row = cache_pool + static_cast<size_t>(tl.cache_slot) * slot_stride +
                          down_offset + static_cast<size_t>(row) * down_row_bytes;
  const int nb = FF >> 5;
  float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;

  for (int b = lane; b < nb; b += 32) {
    const float d0 = exp_qd[static_cast<size_t>(ho + 0) * nb + b];
    const float d1 = (cnt > 1) ? exp_qd[static_cast<size_t>(ho + 1) * nb + b] : 0.0f;
    const float d2 = (cnt > 2) ? exp_qd[static_cast<size_t>(ho + 2) * nb + b] : 0.0f;
    const float d3 = (cnt > 3) ? exp_qd[static_cast<size_t>(ho + 3) * nb + b] : 0.0f;
    if (d0 == 0.0f && d1 == 0.0f && d2 == 0.0f && d3 == 0.0f) continue;

    const uint8_t* blk = dn_row + static_cast<size_t>(b) * 17;
    const float dw = quant::nvfp::ue8m0_to_f32_half(blk[0]);
    int4 wlo, whi;
    decode_mxfp4_block_i8x32(blk, wlo, whi);
    const int off = b << 5;
    if (d0 != 0.0f) a0 += dp4a_mxfp4_i8x32(wlo, whi, exp_q8 + static_cast<size_t>(ho + 0) * FF + off, dw * d0);
    if (d1 != 0.0f) a1 += dp4a_mxfp4_i8x32(wlo, whi, exp_q8 + static_cast<size_t>(ho + 1) * FF + off, dw * d1);
    if (d2 != 0.0f) a2 += dp4a_mxfp4_i8x32(wlo, whi, exp_q8 + static_cast<size_t>(ho + 2) * FF + off, dw * d2);
    if (d3 != 0.0f) a3 += dp4a_mxfp4_i8x32(wlo, whi, exp_q8 + static_cast<size_t>(ho + 3) * FF + off, dw * d3);
  }

  const float s0 = warp_sum(a0);
  if (lane == 0) exp_out[static_cast<size_t>(ho + 0) * D + row] = hits[ho + 0].weight * s0;
  if (cnt > 1) {
    const float s1 = warp_sum(a1);
    if (lane == 0) exp_out[static_cast<size_t>(ho + 1) * D + row] = hits[ho + 1].weight * s1;
  }
  if (cnt > 2) {
    const float s2 = warp_sum(a2);
    if (lane == 0) exp_out[static_cast<size_t>(ho + 2) * D + row] = hits[ho + 2].weight * s2;
  }
  if (cnt > 3) {
    const float s3 = warp_sum(a3);
    if (lane == 0) exp_out[static_cast<size_t>(ho + 3) * D + row] = hits[ho + 3].weight * s3;
  }
}

// Stage 1 for VRAM-cached experts: up_exps + clamped ReLU^2 -> hidden[hit_idx, FF]
__global__ void gpu_expert_up_relu2_kernel(const uint8_t* __restrict__ cache_pool,
                                           size_t slot_stride,
                                           uint32_t up_type,
                                           size_t up_row_bytes,
                                           const GpuExpertHitDesc* __restrict__ hits,
                                           int n_hits,
                                           const float* __restrict__ latent_in,
                                           float* __restrict__ hidden_out,
                                           int D, int FF, float relu_clamp) {
  const int hit_idx = blockIdx.y;
  if (hit_idx >= n_hits) return;
  const int warp_id = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int row = blockIdx.x * 4 + warp_id;
  if (row >= FF) return;

  const GpuExpertHitDesc h = hits[hit_idx];
  const uint8_t* up_row = cache_pool + static_cast<size_t>(h.cache_slot) * slot_stride +
                          static_cast<size_t>(row) * up_row_bytes;
  const float* x = latent_in + static_cast<size_t>(h.token_idx) * D;
  float acc = 0.0f;

  if (up_type == static_cast<uint32_t>(GgmlType::MXFP4)) {
    const int nb = D >> 5;
    for (int b = lane; b < nb; b += 32) {
      acc += dot_mxfp4_block_f32(up_row + static_cast<size_t>(b) * 17, x + (b << 5));
    }
  } else if (up_type == static_cast<uint32_t>(GgmlType::BF16)) {
    const auto* w = reinterpret_cast<const uint16_t*>(up_row);
    for (int c = lane; c < D; c += 32) acc = fmaf(dev_bf16_to_f32(w[c]), x[c], acc);
  } else if (up_type == static_cast<uint32_t>(GgmlType::F16)) {
    const auto* w = reinterpret_cast<const __half*>(up_row);
    for (int c = lane; c < D; c += 32) acc = fmaf(__half2float(w[c]), x[c], acc);
  } else if (up_type == static_cast<uint32_t>(GgmlType::F32)) {
    const auto* w = reinterpret_cast<const float*>(up_row);
    for (int c = lane; c < D; c += 32) acc = fmaf(w[c], x[c], acc);
  } else if (up_type == static_cast<uint32_t>(GgmlType::Q8_0)) {
    const int nb = D >> 5;
    for (int b = lane; b < nb; b += 32) {
      const uint8_t* blk = up_row + static_cast<size_t>(b) * 34;
      const uint16_t d16 = static_cast<uint16_t>(blk[0]) | (static_cast<uint16_t>(blk[1]) << 8);
      const float d = __half2float(__ushort_as_half(d16));
      const auto* qs = reinterpret_cast<const int8_t*>(blk + 2);
      const float* xb = x + (b << 5);
      float bs = 0.0f;
#pragma unroll
      for (int j = 0; j < 32; ++j) bs = fmaf(static_cast<float>(qs[j]), xb[j], bs);
      acc += bs * d;
    }
  }

  const float sum = warp_sum(acc);
  if (lane == 0) {
    hidden_out[static_cast<size_t>(hit_idx) * FF + row] = dev_clamp_relu_sqr(sum, relu_clamp);
  }
}

// Stage 2 for VRAM-cached experts: deterministic weighted output into exp_out[hit_idx, D] (zero atomicAdd!)
__global__ void gpu_expert_down_out_kernel(const uint8_t* __restrict__ cache_pool,
                                           size_t slot_stride,
                                           size_t down_offset,
                                           uint32_t down_type,
                                           size_t down_row_bytes,
                                           const GpuExpertHitDesc* __restrict__ hits,
                                           int n_hits,
                                           const float* __restrict__ hidden_in,
                                           float* __restrict__ exp_out,
                                           int D, int FF) {
  const int hit_idx = blockIdx.y;
  if (hit_idx >= n_hits) return;
  const int warp_id = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int row = blockIdx.x * 4 + warp_id;
  if (row >= D) return;

  const GpuExpertHitDesc h = hits[hit_idx];
  const uint8_t* dn_row = cache_pool + static_cast<size_t>(h.cache_slot) * slot_stride +
                          down_offset + static_cast<size_t>(row) * down_row_bytes;
  const float* x = hidden_in + static_cast<size_t>(hit_idx) * FF;
  float acc = 0.0f;

  if (down_type == static_cast<uint32_t>(GgmlType::MXFP4)) {
    const int nb = FF >> 5;
    for (int b = lane; b < nb; b += 32) {
      acc += dot_mxfp4_block_f32(dn_row + static_cast<size_t>(b) * 17, x + (b << 5));
    }
  } else if (down_type == static_cast<uint32_t>(GgmlType::BF16)) {
    const auto* w = reinterpret_cast<const uint16_t*>(dn_row);
    for (int c = lane; c < FF; c += 32) acc = fmaf(dev_bf16_to_f32(w[c]), x[c], acc);
  } else if (down_type == static_cast<uint32_t>(GgmlType::F16)) {
    const auto* w = reinterpret_cast<const __half*>(dn_row);
    for (int c = lane; c < FF; c += 32) acc = fmaf(__half2float(w[c]), x[c], acc);
  } else if (down_type == static_cast<uint32_t>(GgmlType::F32)) {
    const auto* w = reinterpret_cast<const float*>(dn_row);
    for (int c = lane; c < FF; c += 32) acc = fmaf(w[c], x[c], acc);
  } else if (down_type == static_cast<uint32_t>(GgmlType::Q8_0)) {
    const int nb = FF >> 5;
    for (int b = lane; b < nb; b += 32) {
      const uint8_t* blk = dn_row + static_cast<size_t>(b) * 34;
      const uint16_t d16 = static_cast<uint16_t>(blk[0]) | (static_cast<uint16_t>(blk[1]) << 8);
      const float d = __half2float(__ushort_as_half(d16));
      const auto* qs = reinterpret_cast<const int8_t*>(blk + 2);
      const float* xb = x + (b << 5);
      float bs = 0.0f;
#pragma unroll
      for (int j = 0; j < 32; ++j) bs = fmaf(static_cast<float>(qs[j]), xb[j], bs);
      acc += bs * d;
    }
  }

  const float sum = warp_sum(acc);
  if (lane == 0) {
    exp_out[static_cast<size_t>(hit_idx) * D + row] = h.weight * sum;
  }
}

// Deterministic O(n_hits * D) CSR reduction accumulating GPU cached expert outputs into latent_gpu[T, D].
__global__ void reduce_gpu_hits_csr_kernel(const float* __restrict__ exp_out,
                                           const GpuReduceTok* __restrict__ red_toks,
                                           const int32_t* __restrict__ red_idx,
                                           int n_red_toks,
                                           float* __restrict__ latent_gpu,
                                           int D) {
  const int row = blockIdx.x * blockDim.x + threadIdx.x;
  const int ti = blockIdx.y;
  if (row >= D || ti >= n_red_toks) return;
  const GpuReduceTok rt = red_toks[ti];
  float s = 0.0f;
  for (int i = 0; i < rt.cnt; ++i) {
    const int hi = red_idx[rt.off + i];
    s += exp_out[static_cast<size_t>(hi) * D + row];
  }
  latent_gpu[static_cast<size_t>(rt.token_idx) * D + row] += s;
}

// ---- Static 3-Stream Wide Residual Kernels ----------------------------------

__global__ void embed_to_streams_kernel(const float* __restrict__ emb,
                                        float* __restrict__ streams,
                                        int T, int S, int H) {
  const int idx = blockIdx.x * blockDim.x + threadIdx.x;
  const int total = T * H;
  if (idx >= total) return;
  const int t = idx / H;
  const int c = idx % H;
  const float v = emb[idx];
  for (int s = 0; s < S; ++s) {
    streams[(static_cast<size_t>(t) * S + s) * H + c] = v;
  }
}

// streams layout: [T, S, H]
__global__ void hc_read_rmsnorm_kernel(const float* __restrict__ streams,
                                       const float* __restrict__ hc_w,
                                       const float* __restrict__ norm_w,
                                       float* __restrict__ out,
                                       int T, int S, int H, float eps) {
  const int t = blockIdx.x;
  if (t >= T) return;
  const int tid = threadIdx.x;
  const float* st = streams + static_cast<size_t>(t) * S * H;
  float* dst = out + static_cast<size_t>(t) * H;

  float ss = 0.0f;
  for (int c = tid; c < H; c += blockDim.x) {
    float v = 0.0f;
    for (int s = 0; s < S; ++s) v = fmaf(hc_w[s], st[s * H + c], v);
    dst[c] = v;
    ss = fmaf(v, v, ss);
  }
  ss = warp_sum(ss);
  __shared__ float smem[8];
  const int warp = tid >> 5;
  if ((tid & 31) == 0) smem[warp] = ss;
  __syncthreads();
  float tot = (tid < (blockDim.x >> 5)) ? smem[tid] : 0.0f;
  if (warp == 0) {
    tot = warp_sum(tot);
    if (tid == 0) smem[0] = rsqrtf(tot / static_cast<float>(H) + eps);
  }
  __syncthreads();
  const float inv = smem[0];
  for (int c = tid; c < H; c += blockDim.x) {
    dst[c] = dst[c] * inv * norm_w[c];
  }
}

template <int S_VAL>
__global__ void hc_write_mix_kernel(float* __restrict__ streams,
                                    const float* __restrict__ mix,
                                    const float* __restrict__ hc_w,
                                    const float* __restrict__ upd,
                                    int T, int H) {
  const int idx = blockIdx.x * blockDim.x + threadIdx.x;
  const int total = T * H;
  if (idx >= total) return;
  const int t = idx / H;
  const int c = idx % H;
  float* st = streams + static_cast<size_t>(t) * S_VAL * H;
  const float u = upd[idx];

  float old_s[S_VAL];
#pragma unroll
  for (int s = 0; s < S_VAL; ++s) old_s[s] = st[s * H + c];
#pragma unroll
  for (int m = 0; m < S_VAL; ++m) {
    float v = hc_w[m] * u;
#pragma unroll
    for (int k = 0; k < S_VAL; ++k) v = fmaf(mix[m * S_VAL + k], old_s[k], v);
    st[m * H + c] = v;
  }
}

void launch_hc_write_mix(float* streams, const float* mix, const float* hc_w, const float* upd,
                         int T, int S, int H, cudaStream_t stream) {
  const int grid = (T * H + 255) / 256;
  switch (S) {
    case 1: hc_write_mix_kernel<1><<<grid, 256, 0, stream>>>(streams, mix, hc_w, upd, T, H); break;
    case 2: hc_write_mix_kernel<2><<<grid, 256, 0, stream>>>(streams, mix, hc_w, upd, T, H); break;
    case 3: hc_write_mix_kernel<3><<<grid, 256, 0, stream>>>(streams, mix, hc_w, upd, T, H); break;
    case 4: hc_write_mix_kernel<4><<<grid, 256, 0, stream>>>(streams, mix, hc_w, upd, T, H); break;
    case 5: hc_write_mix_kernel<5><<<grid, 256, 0, stream>>>(streams, mix, hc_w, upd, T, H); break;
    case 6: hc_write_mix_kernel<6><<<grid, 256, 0, stream>>>(streams, mix, hc_w, upd, T, H); break;
    case 7: hc_write_mix_kernel<7><<<grid, 256, 0, stream>>>(streams, mix, hc_w, upd, T, H); break;
    default: hc_write_mix_kernel<8><<<grid, 256, 0, stream>>>(streams, mix, hc_w, upd, T, H); break;
  }
}

// ---- Fused Rectangular 128x64 Gated DeltaProduct (r=3) Kernels --------------

template <int CONV_K>
__global__ void gdp_conv_silu_kernel(const float* __restrict__ d_q,
                                     const float* __restrict__ d_k,
                                     const float* __restrict__ d_v,
                                     const float* __restrict__ conv_w,
                                     float* __restrict__ conv_state,
                                     float* __restrict__ q_out,
                                     float* __restrict__ k_out,
                                     float* __restrict__ v_out,
                                     int T, int q_dim, int k_dim, int v_dim,
                                     float* __restrict__ conv_ckpt = nullptr,
                                     size_t conv_ckpt_stride = 0) {
  const int channels = q_dim + k_dim + v_dim;
  const int ch = blockIdx.x * blockDim.x + threadIdx.x;
  if (ch >= channels) return;

  constexpr int HIST = CONV_K - 1;
  float w[CONV_K];
#pragma unroll
  for (int j = 0; j < CONV_K; ++j) w[j] = conv_w[static_cast<size_t>(ch) * CONV_K + j];
  float h[HIST > 0 ? HIST : 1];
#pragma unroll
  for (int j = 0; j < HIST; ++j) h[j] = conv_state[static_cast<size_t>(j) * channels + ch];

  const bool is_q = (ch < q_dim);
  const bool is_k = (!is_q && ch < q_dim + k_dim);
  const int local_c = is_q ? ch : (is_k ? (ch - q_dim) : (ch - q_dim - k_dim));

  for (int t = 0; t < T; ++t) {
    float cur = 0.0f;
    if (is_q) cur = d_q[static_cast<size_t>(t) * q_dim + local_c];
    else if (is_k) cur = d_k[static_cast<size_t>(t) * k_dim + local_c];
    else cur = d_v[static_cast<size_t>(t) * v_dim + local_c];

    float acc = w[HIST] * cur;
#pragma unroll
    for (int j = 0; j < HIST; ++j) acc = fmaf(w[j], h[j], acc);
    const float y = dev_silu(acc);

    if (is_q) q_out[static_cast<size_t>(t) * q_dim + local_c] = y;
    else if (is_k) k_out[static_cast<size_t>(t) * k_dim + local_c] = y;
    else v_out[static_cast<size_t>(t) * v_dim + local_c] = y;

    if constexpr (HIST > 0) {
#pragma unroll
      for (int j = 0; j + 1 < HIST; ++j) h[j] = h[j + 1];
      h[HIST - 1] = cur;
      if (conv_ckpt && t + 1 < T) {
        float* ck = conv_ckpt + static_cast<size_t>(t) * conv_ckpt_stride;
#pragma unroll
        for (int j = 0; j < HIST; ++j) ck[static_cast<size_t>(j) * channels + ch] = h[j];
      }
    }
  }
  if constexpr (HIST > 0) {
#pragma unroll
    for (int j = 0; j < HIST; ++j) conv_state[static_cast<size_t>(j) * channels + ch] = h[j];
  }
}

void launch_gdp_conv_silu(const float* d_q, const float* d_k, const float* d_v, const float* conv_w,
                          float* conv_state, float* q_out, float* k_out, float* v_out,
                          int T, int q_dim, int k_dim, int v_dim, int conv_k,
                          float* conv_ckpt, size_t conv_ckpt_stride, cudaStream_t stream) {
  const int channels = q_dim + k_dim + v_dim;
  const int grid = (channels + 255) / 256;
  switch (conv_k) {
    case 1:
      gdp_conv_silu_kernel<1><<<grid, 256, 0, stream>>>(d_q, d_k, d_v, conv_w, conv_state, q_out, k_out, v_out,
                                                        T, q_dim, k_dim, v_dim, conv_ckpt, conv_ckpt_stride);
      break;
    case 2:
      gdp_conv_silu_kernel<2><<<grid, 256, 0, stream>>>(d_q, d_k, d_v, conv_w, conv_state, q_out, k_out, v_out,
                                                        T, q_dim, k_dim, v_dim, conv_ckpt, conv_ckpt_stride);
      break;
    case 3:
      gdp_conv_silu_kernel<3><<<grid, 256, 0, stream>>>(d_q, d_k, d_v, conv_w, conv_state, q_out, k_out, v_out,
                                                        T, q_dim, k_dim, v_dim, conv_ckpt, conv_ckpt_stride);
      break;
    default:
      gdp_conv_silu_kernel<4><<<grid, 256, 0, stream>>>(d_q, d_k, d_v, conv_w, conv_state, q_out, k_out, v_out,
                                                        T, q_dim, k_dim, v_dim, conv_ckpt, conv_ckpt_stride);
      break;
  }
}

// L2 norm over d=128 (or any d <= 256): 1 warp per vector.
__global__ void gdp_l2norm_kernel(float* __restrict__ q_all,
                                  float* __restrict__ k_all,
                                  int T, int n_q_vecs, int n_k_vecs, int d) {
  const int total_per_t = n_q_vecs + n_k_vecs;
  const int vid = blockIdx.x;
  const int t = vid / total_per_t;
  const int local = vid % total_per_t;
  if (t >= T) return;

  float* vec = (local < n_q_vecs)
                   ? (q_all + (static_cast<size_t>(t) * n_q_vecs + local) * d)
                   : (k_all + (static_cast<size_t>(t) * n_k_vecs + (local - n_q_vecs)) * d);
  const int lane = threadIdx.x;
  float ss = 0.0f;
  for (int i = lane; i < d; i += 32) {
    const float v = vec[i];
    ss = fmaf(v, v, ss);
  }
  ss = warp_sum(ss);
  const float inv = rsqrtf(ss + 1e-6f);
  for (int i = lane; i < d; i += 32) vec[i] *= inv;
}

// Star kernel: 128x64 rectangular GDP r=3 recurrence + silu output gate, register-resident across T tokens & r=3 steps!
// Layout of gdp_state: M[head, j, i] with j in [0..vd-1], i in [0..127] (kd == 128).
// Grid: h * (vd / 4) blocks, blockDim = 128 (4 warps = 4 j-rows per block).
__global__ void gdp_recurrence_gate_128_kernel(const float* __restrict__ q_all,
                                               const float* __restrict__ k_all,
                                               const float* __restrict__ v_all,
                                               const float* __restrict__ alpha_raw,
                                               const float* __restrict__ beta_raw,
                                               const float* __restrict__ gate_raw,
                                               const float* __restrict__ ssm_a,
                                               const float* __restrict__ ssm_dt_b,
                                               float* __restrict__ gdp_state,
                                               float* __restrict__ out_gated,
                                               int T, int h, int vd, int r, float decay_min,
                                               float* __restrict__ gdp_ckpt = nullptr,
                                               size_t gdp_ckpt_stride = 0) {
  const int blocks_per_h = (vd + 3) >> 2;
  const int ih = blockIdx.x / blocks_per_h;
  const int jb = (blockIdx.x % blocks_per_h) * 4;
  const int warp_id = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int j = jb + warp_id;
  if (ih >= h || j >= vd) return;

  constexpr int kd = 128;
  const size_t row_off = (static_cast<size_t>(ih) * vd + j) * kd;
  float* Mj = gdp_state + row_off;
  float s0 = Mj[lane + 0];
  float s1 = Mj[lane + 32];
  float s2 = Mj[lane + 64];
  float s3 = Mj[lane + 96];

  const float a_h = ssm_a[ih];
  const float dt_b_h = ssm_dt_b[ih];
  const float q_scale = 0.08838834764831844f;  // 1 / sqrt(128)
  const int q_stride = h * kd;
  const int k_stride = r * h * kd;
  const int v_stride = r * h * vd;
  const int o_stride = h * vd;

  for (int t = 0; t < T; ++t) {
    float g = dev_softplus(alpha_raw[static_cast<size_t>(t) * h + ih] + dt_b_h) * a_h;
    if (decay_min < 0.0f) g = fminf(fmaxf(g, decay_min), 0.0f);
    const float decay = expf(g);
    s0 *= decay;
    s1 *= decay;
    s2 *= decay;
    s3 *= decay;

    for (int step = 0; step < r; ++step) {
      const float* kv = k_all + static_cast<size_t>(t) * k_stride + static_cast<size_t>(step * h + ih) * kd;
      const float k0 = kv[lane + 0];
      const float k1 = kv[lane + 32];
      const float k2 = kv[lane + 64];
      const float k3 = kv[lane + 96];
      const float dot = warp_sum(fmaf(s0, k0, fmaf(s1, k1, fmaf(s2, k2, s3 * k3))));
      const float v_val = v_all[static_cast<size_t>(t) * v_stride + static_cast<size_t>(step * h + ih) * vd + j];
      const float beta = dev_sigmoid(beta_raw[static_cast<size_t>(t) * (r * h) + step * h + ih]);
      const float delta = (v_val - dot) * beta;
      s0 = fmaf(delta, k0, s0);
      s1 = fmaf(delta, k1, s1);
      s2 = fmaf(delta, k2, s2);
      s3 = fmaf(delta, k3, s3);
    }

    const float* qv = q_all + static_cast<size_t>(t) * q_stride + static_cast<size_t>(ih) * kd;
    const float q0 = qv[lane + 0];
    const float q1 = qv[lane + 32];
    const float q2 = qv[lane + 64];
    const float q3 = qv[lane + 96];
    const float o = warp_sum(fmaf(s0, q0, fmaf(s1, q1, fmaf(s2, q2, s3 * q3)))) * q_scale;
    if (lane == 0) {
      const size_t oidx = static_cast<size_t>(t) * o_stride + ih * vd + j;
      out_gated[oidx] = o * dev_silu(gate_raw[oidx]);
    }
    if (gdp_ckpt && t + 1 < T) {
      float* ck = gdp_ckpt + static_cast<size_t>(t) * gdp_ckpt_stride + row_off;
      ck[lane + 0] = s0;
      ck[lane + 32] = s1;
      ck[lane + 64] = s2;
      ck[lane + 96] = s3;
    }
  }

  Mj[lane + 0] = s0;
  Mj[lane + 32] = s1;
  Mj[lane + 64] = s2;
  Mj[lane + 96] = s3;
}

// Per-head RMSNorm over vd (64) * ssm_norm[h * vd]: 1 warp per (t, ih).
__global__ void gdp_rmsnorm_kernel(float* __restrict__ x,
                                   const float* __restrict__ ssm_norm,
                                   int T, int h, int vd, float eps) {
  const int vid = blockIdx.x;
  const int t = vid / h;
  const int ih = vid % h;
  if (t >= T) return;
  const int lane = threadIdx.x;
  float* v = x + (static_cast<size_t>(t) * h + ih) * vd;
  const float* w = ssm_norm + ih * vd;

  float ss = 0.0f;
  for (int j = lane; j < vd; j += 32) {
    const float a = v[j];
    ss = fmaf(a, a, ss);
  }
  ss = warp_sum(ss);
  const float inv = rsqrtf(ss / static_cast<float>(vd) + eps);
  for (int j = lane; j < vd; j += 32) {
    v[j] = v[j] * inv * w[j];
  }
}

// ---- NoPE MQA + DSA Lightning Indexer Kernels -------------------------------

__global__ void layernorm_kernel(const float* __restrict__ x,
                                 const float* __restrict__ w,
                                 const float* __restrict__ b,
                                 float* __restrict__ y,
                                 int T, int D, float eps) {
  const int t = blockIdx.x;
  if (t >= T) return;
  const int tid = threadIdx.x;
  const float* xr = x + static_cast<size_t>(t) * D;
  float* yr = y + static_cast<size_t>(t) * D;

  float sum = 0.0f;
  for (int i = tid; i < D; i += blockDim.x) sum += xr[i];
  sum = warp_sum(sum);
  __shared__ float smem[8];
  __shared__ float s_mean;
  const int warp = tid >> 5;
  if ((tid & 31) == 0) smem[warp] = sum;
  __syncthreads();
  float tot = (tid < (blockDim.x >> 5)) ? smem[tid] : 0.0f;
  if (warp == 0) {
    tot = warp_sum(tot);
    if (tid == 0) s_mean = tot / static_cast<float>(D);
  }
  __syncthreads();
  const float mean = s_mean;

  float vs = 0.0f;
  for (int i = tid; i < D; i += blockDim.x) {
    const float d = xr[i] - mean;
    vs = fmaf(d, d, vs);
  }
  vs = warp_sum(vs);
  if ((tid & 31) == 0) smem[warp] = vs;
  __syncthreads();
  float vtot = (tid < (blockDim.x >> 5)) ? smem[tid] : 0.0f;
  if (warp == 0) {
    vtot = warp_sum(vtot);
    if (tid == 0) s_mean = rsqrtf(vtot / static_cast<float>(D) + eps);
  }
  __syncthreads();
  const float inv = s_mean;
  for (int i = tid; i < D; i += blockDim.x) {
    yr[i] = (xr[i] - mean) * inv * w[i] + b[i];
  }
}

template <typename KvT>
__device__ __forceinline__ KvT f32_to_kv(float v);
template <>
__device__ __forceinline__ float f32_to_kv<float>(float v) { return v; }
template <>
__device__ __forceinline__ __half f32_to_kv<__half>(float v) { return __float2half(v); }

template <typename KvT>
__device__ __forceinline__ float kv_to_f32(KvT v);
template <>
__device__ __forceinline__ float kv_to_f32<float>(float v) { return v; }
template <>
__device__ __forceinline__ float kv_to_f32<__half>(__half v) { return __half2float(v); }

template <typename KvT>
__global__ void kv_append_kernel(const float* __restrict__ k_in,
                                 const float* __restrict__ v_in,
                                 const float* __restrict__ ik_in,
                                 KvT* __restrict__ k_cache,
                                 KvT* __restrict__ v_cache,
                                 KvT* __restrict__ ik_cache,
                                 int pos0, int T, int kv_dim, int ix_dim) {
  const int idx = blockIdx.x * blockDim.x + threadIdx.x;
  const int total_kv = T * kv_dim;
  if (idx < total_kv) {
    const int t = idx / kv_dim;
    const int c = idx % kv_dim;
    const size_t dst = static_cast<size_t>(pos0 + t) * kv_dim + c;
    k_cache[dst] = f32_to_kv<KvT>(k_in[idx]);
    v_cache[dst] = f32_to_kv<KvT>(v_in[idx]);
  }
  const int total_ix = T * ix_dim;
  if (idx < total_ix) {
    const int t = idx / ix_dim;
    const int c = idx % ix_dim;
    ik_cache[static_cast<size_t>(pos0 + t) * ix_dim + c] = f32_to_kv<KvT>(ik_in[idx]);
  }
}

template <typename KvT>
__global__ void dsa_score_kernel(const float* __restrict__ iq,
                                 const float* __restrict__ iw,
                                 const KvT* __restrict__ ik_cache,
                                 float* __restrict__ scores,
                                 int pos0, int T, int n_kv_max, int ix_h, int ix_d) {
  const int warp_id = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int p = blockIdx.x * 4 + warp_id;
  const int t = blockIdx.y;
  if (t >= T || p >= n_kv_max) return;
  if (p > pos0 + t) {
    if (lane == 0) scores[static_cast<size_t>(t) * n_kv_max + p] = -1e30f;
    return;
  }

  const float iw_scale = rsqrtf(static_cast<float>(ix_h * ix_d));
  const KvT* kp = ik_cache + static_cast<size_t>(p) * ix_d;
  const float* iqt = iq + static_cast<size_t>(t) * ix_h * ix_d;
  const float* iwt = iw + static_cast<size_t>(t) * ix_h;

  float total = 0.0f;
  for (int ih = 0; ih < ix_h; ++ih) {
    const float* qp = iqt + ih * ix_d;
    float dot = 0.0f;
    for (int d = lane; d < ix_d; d += 32) {
      dot = fmaf(qp[d], kv_to_f32(kp[d]), dot);
    }
    dot = warp_sum(dot);
    total += fmaxf(dot, 0.0f) * (iwt[ih] * iw_scale);
  }
  if (lane == 0) scores[static_cast<size_t>(t) * n_kv_max + p] = total;
}

__device__ __forceinline__ uint32_t dsa_f32_to_ord(float f) {
  if (isnan(f)) return 0u;  // map NaN strictly below -inf so +NaN can never beat finite scores
  if (f == 0.0f) f = 0.0f;  // canonicalize -0.0f to +0.0f so tie-breaks match host std::nth_element
  const uint32_t u = __float_as_uint(f);
  const uint32_t mask = (u & 0x80000000u) ? 0xFFFFFFFFu : 0x80000000u;
  return u ^ mask;
}

// 100% GPU exact top-k DSA selector (4-pass 8-bit radix threshold + ascending-position emit).
// Matches host comparator (score desc, pos asc) + ascending output order bit-for-bit; 0 stack/spill.
__global__ void dsa_topk_select_kernel(const float* __restrict__ scores,
                                       int32_t* __restrict__ sel_out,
                                       int pos0, int T, int n_kv_max, int top_k) {
  const int t = static_cast<int>(blockIdx.x);
  if (t >= T) return;
  const int n_causal = pos0 + t + 1;
  if (n_causal <= top_k) return;

  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const float* sc = scores + static_cast<size_t>(t) * n_kv_max;
  int32_t* dst = sel_out + static_cast<size_t>(t) * top_k;

  __shared__ uint32_t s_hist[256];
  __shared__ uint32_t s_prefix;
  __shared__ int s_rem_k;
  __shared__ int s_blk_tot;
  __shared__ int s_eq_taken;
  __shared__ int s_out_written;
  __shared__ int s_warp_cnt[8];

  if (tid == 0) {
    s_prefix = 0u;
    s_rem_k = top_k;
    s_eq_taken = 0;
    s_out_written = 0;
  }
  __syncthreads();

  // 4-pass 8-bit radix histogram to find exact top_k-th largest key & exact tie quota (s_rem_k)
  for (int pass = 0; pass < 4; ++pass) {
    const int shift = 24 - (pass << 3);
    const uint32_t pmask = (pass == 0) ? 0u : (0xFFFFFFFFu << (shift + 8));
    const uint32_t cur_pref = s_prefix;
    s_hist[tid] = 0u;
    __syncthreads();

    for (int p = tid; p < n_causal; p += 256) {
      const uint32_t k = dsa_f32_to_ord(sc[p]);
      if ((k & pmask) == cur_pref) {
        atomicAdd(&s_hist[(k >> shift) & 0xFFu], 1u);
      }
    }
    __syncthreads();

    if (tid == 0) {
      int rem = s_rem_k;
      uint32_t chosen = 0u;
      for (int b = 255; b >= 0; --b) {
        const int c = static_cast<int>(s_hist[b]);
        if (rem <= c) {
          chosen = static_cast<uint32_t>(b);
          break;
        }
        rem -= c;
      }
      s_prefix = cur_pref | (chosen << shift);
      s_rem_k = rem;
    }
    __syncthreads();
  }

  const uint32_t thresh = s_prefix;
  const int n_eq_need = s_rem_k;

  auto scan_bit = [&](int bit, int& blk_tot) -> int {
    const uint32_t m = __ballot_sync(0xFFFFFFFFu, bit != 0);
    const int w_off = __popc(m & ((1u << lane) - 1u));
    if (lane == 31) s_warp_cnt[warp] = w_off + (bit ? 1 : 0);
    __syncthreads();
    if (tid == 0) {
      int acc = 0;
      for (int w = 0; w < 8; ++w) {
        const int c = s_warp_cnt[w];
        s_warp_cnt[w] = acc;
        acc += c;
      }
      s_blk_tot = acc;
    }
    __syncthreads();
    blk_tot = s_blk_tot;
    return s_warp_cnt[warp] + w_off;
  };

  // Emit selected positions in strictly ascending p order (zero sort needed!)
  for (int base = 0; base < n_causal; base += 256) {
    const int p = base + tid;
    int is_gt = 0;
    int is_eq = 0;
    if (p < n_causal) {
      const uint32_t k = dsa_f32_to_ord(sc[p]);
      is_gt = (k > thresh) ? 1 : 0;
      is_eq = (k == thresh) ? 1 : 0;
    }
    int eq_blk = 0;
    const int eq_rank = scan_bit(is_eq, eq_blk);
    const int take_eq = (is_eq && (s_eq_taken + eq_rank < n_eq_need)) ? 1 : 0;
    const int is_sel = (is_gt || take_eq) ? 1 : 0;
    int sel_blk = 0;
    const int sel_rank = scan_bit(is_sel, sel_blk);
    if (is_sel) {
      const int out_i = s_out_written + sel_rank;
      if (out_i < top_k) dst[out_i] = p;
    }
    __syncthreads();
    if (tid == 0) {
      s_eq_taken += eq_blk;
      s_out_written += sel_blk;
    }
    __syncthreads();
  }
}

// Multi-warp online-softmax NoPE MQA kernel (supports hd <= 256, dense or sparse top-k).
// Grid: (n_head, T), Block: 256 (8 warps cooperatively scanning KV positions in parallel!).
template <typename KvT>
__global__ void mqa_attn_kernel(const float* __restrict__ Q,
                                const KvT* __restrict__ K_cache,
                                const KvT* __restrict__ V_cache,
                                const int32_t* __restrict__ sel_pos,  // nullptr -> dense [0..pos0+t], else [T, top_k]
                                float* __restrict__ Out,
                                int pos0, int T, int n_head, int n_kv_heads, int hd, int top_k) {
  const int h = blockIdx.x;
  const int t = blockIdx.y;
  if (h >= n_head || t >= T) return;

  const int gqa = n_head / n_kv_heads;
  const int kvh = h / gqa;
  const int n_pos_causal = pos0 + t + 1;
  const bool sparse = (sel_pos != nullptr) && (n_pos_causal > top_k);
  const int n_attend = sparse ? top_k : n_pos_causal;
  const int32_t* sel_t = sparse ? (sel_pos + static_cast<size_t>(t) * top_k) : nullptr;

  const int warp = threadIdx.x >> 5;  // 0..7
  const int lane = threadIdx.x & 31;  // 0..31
  const float scale = rsqrtf(static_cast<float>(hd));

  const float* qh = Q + (static_cast<size_t>(t) * n_head + h) * hd;
  // Each lane holds hd/32 <= 8 elements of Q and acc in registers!
  float qr[8];
  float acc[8];
#pragma unroll
  for (int e = 0; e < 8; ++e) {
    const int d = e * 32 + lane;
    qr[e] = (d < hd) ? qh[d] : 0.0f;
    acc[e] = 0.0f;
  }

  float m_w = -1e30f;
  float l_w = 0.0f;

  for (int idx = warp; idx < n_attend; idx += 8) {
    const int p = sparse ? sel_t[idx] : idx;
    if (p < 0 || p >= n_pos_causal) continue;
    const size_t kv_off = (static_cast<size_t>(p) * n_kv_heads + kvh) * hd;
    const KvT* kh = K_cache + kv_off;
    const KvT* vh = V_cache + kv_off;

    float dot = 0.0f;
#pragma unroll
    for (int e = 0; e < 8; ++e) {
      const int d = e * 32 + lane;
      if (d < hd) dot = fmaf(qr[e], kv_to_f32(kh[d]), dot);
    }
    const float sc = warp_sum(dot) * scale;
    const float m_new = fmaxf(m_w, sc);
    const float alpha = expf(m_w - m_new);
    const float beta = expf(sc - m_new);
    l_w = l_w * alpha + beta;
#pragma unroll
    for (int e = 0; e < 8; ++e) {
      const int d = e * 32 + lane;
      if (d < hd) acc[e] = acc[e] * alpha + beta * kv_to_f32(vh[d]);
    }
    m_w = m_new;
  }

  // Merge 8 warps in shared memory
  __shared__ float s_m[8];
  __shared__ float s_l[8];
  __shared__ float s_acc[8 * 256];
  if (lane == 0) {
    s_m[warp] = m_w;
    s_l[warp] = l_w;
  }
#pragma unroll
  for (int e = 0; e < 8; ++e) {
    const int d = e * 32 + lane;
    if (d < hd) s_acc[warp * 256 + d] = acc[e];
  }
  __syncthreads();

  const int tid = threadIdx.x;
  if (tid < hd) {
    float m_tot = -1e30f;
    for (int w = 0; w < 8; ++w) {
      if (s_l[w] > 0.0f) m_tot = fmaxf(m_tot, s_m[w]);
    }
    float l_tot = 0.0f;
    float o_tot = 0.0f;
    for (int w = 0; w < 8; ++w) {
      if (s_l[w] > 0.0f) {
        const float factor = expf(s_m[w] - m_tot);
        l_tot += s_l[w] * factor;
        o_tot = fmaf(s_acc[w * 256 + tid], factor, o_tot);
      }
    }
    Out[(static_cast<size_t>(t) * n_head + h) * hd + tid] = (l_tot > 0.0f) ? (o_tot / l_tot) : 0.0f;
  }
}

// ---- Elementwise & MoE Routing Kernels --------------------------------------

__global__ void clamp_relu_sqr_kernel(float* __restrict__ x, size_t n, float limit) {
  const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i < n) x[i] = dev_clamp_relu_sqr(x[i], limit);
}

__global__ void add_rmsnorm_kernel(const float* __restrict__ a,
                                   const float* __restrict__ b,
                                   const float* __restrict__ w,
                                   float* __restrict__ y,
                                   int T, int D, float eps) {
  const int t = blockIdx.x;
  if (t >= T) return;
  const int tid = threadIdx.x;
  const float* ar = a + static_cast<size_t>(t) * D;
  const float* br = b ? (b + static_cast<size_t>(t) * D) : nullptr;
  float* yr = y + static_cast<size_t>(t) * D;

  float ss = 0.0f;
  for (int i = tid; i < D; i += blockDim.x) {
    const float v = br ? (ar[i] + br[i]) : ar[i];
    yr[i] = v;
    ss = fmaf(v, v, ss);
  }
  ss = warp_sum(ss);
  __shared__ float smem[8];
  const int warp = tid >> 5;
  if ((tid & 31) == 0) smem[warp] = ss;
  __syncthreads();
  float tot = (tid < (blockDim.x >> 5)) ? smem[tid] : 0.0f;
  if (warp == 0) {
    tot = warp_sum(tot);
    if (tid == 0) smem[0] = rsqrtf(tot / static_cast<float>(D) + eps);
  }
  __syncthreads();
  const float inv = smem[0];
  for (int i = tid; i < D; i += blockDim.x) {
    yr[i] = yr[i] * inv * w[i];
  }
}

__global__ void vec_add_inplace_kernel(float* __restrict__ dst, const float* __restrict__ src, size_t n) {
  const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i < n) dst[i] += src[i];
}

__global__ void vec_add_out_kernel(const float* __restrict__ a, const float* __restrict__ b,
                                   float* __restrict__ out, size_t n) {
  const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i < n) out[i] = a[i] + b[i];
}

// MTP input fusion: eh_out[t, 0..H-1] = rms_norm(e[t], enorm), eh_out[t, H..2*H-1] = rms_norm(h[t], hnorm).
// Grid: (T, 2), Block: 256.
__global__ void rmsnorm_concat_eh_kernel(const float* __restrict__ e,
                                         const float* __restrict__ h,
                                         const float* __restrict__ enorm,
                                         const float* __restrict__ hnorm,
                                         float* __restrict__ eh_out,
                                         int T, int H, float eps) {
  const int t = blockIdx.x;
  const int half = blockIdx.y;  // 0 = e, 1 = h
  if (t >= T) return;
  const int tid = threadIdx.x;
  const float* src = (half == 0 ? e : h) + static_cast<size_t>(t) * H;
  const float* nw = (half == 0 ? enorm : hnorm);
  float* dst = eh_out + static_cast<size_t>(t) * (2 * H) + (half == 0 ? 0 : H);

  float ss = 0.0f;
  for (int i = tid; i < H; i += blockDim.x) {
    const float v = src[i];
    ss = fmaf(v, v, ss);
  }
  ss = warp_sum(ss);
  __shared__ float smem[8];
  const int warp = tid >> 5;
  if ((tid & 31) == 0) smem[warp] = ss;
  __syncthreads();
  float tot = (tid < (blockDim.x >> 5)) ? smem[tid] : 0.0f;
  if (warp == 0) {
    tot = warp_sum(tot);
    if (tid == 0) smem[0] = rsqrtf(tot / static_cast<float>(H) + eps);
  }
  __syncthreads();
  const float inv = smem[0];
  for (int i = tid; i < H; i += blockDim.x) {
    dst[i] = src[i] * inv * nw[i];
  }
}

// Deterministic GPU argmax over R rows of logits[R, V] (smallest index breaks ties).
constexpr int kArgmaxBlocks = 128;

__global__ void gpu_argmax_stage1_kernel(const float* __restrict__ logits,
                                         float* __restrict__ blk_val,
                                         int32_t* __restrict__ blk_idx,
                                         int R, int V) {
  const int r = blockIdx.y;
  const int b = blockIdx.x;
  if (r >= R) return;
  const float* row = logits + static_cast<size_t>(r) * V;
  const int tid = threadIdx.x;
  const int stride = kArgmaxBlocks * blockDim.x;

  float bv = -1e38f;
  int32_t bi = 0;
  for (int i = b * blockDim.x + tid; i < V; i += stride) {
    const float v = row[i];
    if (v > bv || (v == bv && i < bi)) {
      bv = v;
      bi = i;
    }
  }
  // Warp reduce
  for (int mask = 16; mask > 0; mask >>= 1) {
    const float ov = __shfl_xor_sync(0xFFFFFFFFu, bv, mask);
    const int32_t oi = __shfl_xor_sync(0xFFFFFFFFu, bi, mask);
    if (ov > bv || (ov == bv && oi < bi)) {
      bv = ov;
      bi = oi;
    }
  }
  __shared__ float sv[8];
  __shared__ int32_t si[8];
  const int warp = tid >> 5;
  if ((tid & 31) == 0) {
    sv[warp] = bv;
    si[warp] = bi;
  }
  __syncthreads();
  if (warp == 0) {
    float v = (tid < 8) ? sv[tid] : -1e38f;
    int32_t idx = (tid < 8) ? si[tid] : V;
    for (int mask = 4; mask > 0; mask >>= 1) {
      const float ov = __shfl_xor_sync(0xFFFFFFFFu, v, mask);
      const int32_t oi = __shfl_xor_sync(0xFFFFFFFFu, idx, mask);
      if (ov > v || (ov == v && oi < idx)) {
        v = ov;
        idx = oi;
      }
    }
    if (tid == 0) {
      blk_val[r * kArgmaxBlocks + b] = v;
      blk_idx[r * kArgmaxBlocks + b] = idx;
    }
  }
}

__global__ void gpu_argmax_stage2_kernel(const float* __restrict__ blk_val,
                                         const int32_t* __restrict__ blk_idx,
                                         int32_t* __restrict__ out_id,
                                         float* __restrict__ out_max,
                                         int R) {
  const int r = blockIdx.x;
  if (r >= R) return;
  const int tid = threadIdx.x;  // 0..127
  float bv = blk_val[r * kArgmaxBlocks + tid];
  int32_t bi = blk_idx[r * kArgmaxBlocks + tid];
  for (int mask = 16; mask > 0; mask >>= 1) {
    const float ov = __shfl_xor_sync(0xFFFFFFFFu, bv, mask);
    const int32_t oi = __shfl_xor_sync(0xFFFFFFFFu, bi, mask);
    if (ov > bv || (ov == bv && oi < bi)) {
      bv = ov;
      bi = oi;
    }
  }
  __shared__ float sv[4];
  __shared__ int32_t si[4];
  const int warp = tid >> 5;
  if ((tid & 31) == 0) {
    sv[warp] = bv;
    si[warp] = bi;
  }
  __syncthreads();
  if (tid == 0) {
    float best_v = sv[0];
    int32_t best_i = si[0];
    for (int w = 1; w < 4; ++w) {
      if (sv[w] > best_v || (sv[w] == best_v && si[w] < best_i)) {
        best_v = sv[w];
        best_i = si[w];
      }
    }
    out_id[r] = best_i;
    if (out_max) out_max[r] = best_v;
  }
}

__global__ void gpu_softmax_denom_kernel(const float* __restrict__ logits,
                                         const float* __restrict__ max_val,
                                         float* __restrict__ denom_out,
                                         int V) {
  const float mx = *max_val;
  const int tid = threadIdx.x;
  const int stride = gridDim.x * blockDim.x;
  float s = 0.0f;
  for (int i = blockIdx.x * blockDim.x + tid; i < V; i += stride) {
    s += expf(logits[i] - mx);
  }
  s = warp_sum(s);
  __shared__ float smem[8];
  const int warp = tid >> 5;
  if ((tid & 31) == 0) smem[warp] = s;
  __syncthreads();
  if (warp == 0) {
    float tot = (tid < 8) ? smem[tid] : 0.0f;
    tot = warp_sum(tot);
    if (tid == 0) atomicAdd(denom_out, tot);
  }
}

// Deterministic MoE router (E <= 1024, K <= 32): 1 block per token, 256 threads.
__global__ void moe_route_kernel(const float* __restrict__ logits,
                                 const float* __restrict__ bias,
                                 int32_t* __restrict__ topk_ids,
                                 float* __restrict__ topk_w,
                                 int T, int E, int K,
                                 bool bias_on_logits, bool norm_w, float w_scale) {
  const int t = blockIdx.x;
  if (t >= T) return;
  const int tid = threadIdx.x;
  const float* lg = logits + static_cast<size_t>(t) * E;

  __shared__ float s_prob[1024];
  __shared__ float s_sel[1024];
  for (int e = tid; e < E; e += blockDim.x) {
    const float l = lg[e];
    const float p = dev_sigmoid(l);
    s_prob[e] = p;
    s_sel[e] = (bias_on_logits ? l : p) + bias[e];
  }
  __syncthreads();

  if (tid == 0) {
    int32_t* ids = topk_ids + static_cast<size_t>(t) * K;
    float* ws = topk_w + static_cast<size_t>(t) * K;
    float wsum = 0.0f;
    for (int k = 0; k < K; ++k) {
      int best_e = -1;
      float best_v = -1e30f;
      for (int e = 0; e < E; ++e) {
        const float v = s_sel[e];
        if (v > best_v) {
          best_v = v;
          best_e = e;
        }
      }
      ids[k] = best_e;
      const float pr = (best_e >= 0) ? s_prob[best_e] : 0.0f;
      ws[k] = pr;
      wsum += pr;
      if (best_e >= 0) s_sel[best_e] = -2e30f;
    }
    const float denom = norm_w ? fmaxf(wsum, 6.103515625e-5f) : 1.0f;
    const float mul = w_scale / denom;
    for (int k = 0; k < K; ++k) ws[k] *= mul;
  }
}

// ---- Dynamic Exact-LFU VRAM Hot-Expert Cache (4-slot async pinned ring) -----

struct ExpertCache {
  struct SlotMeta {
    int layer = -1;
    int32_t expert = -1;
    uint32_t freq = 0;
  };
  static constexpr int kStageRing = 4;
  struct StageSlot {
    PinnedBuf buf;
    cudaEvent_t ev_done = nullptr;
    bool in_flight = false;
    int pend_slot = -1;
    int pend_layer = -1;
    int32_t pend_expert = -1;
    uint32_t pend_freq = 0;
  };
  DevBuf pool;
  StageSlot ring[kStageRing];
  int ring_cursor = 0;
  cudaEvent_t ev_wait_compute = nullptr;
  size_t slot_stride = 0;
  size_t down_offset = 0;
  int capacity = 0;
  int next_free = 0;
  std::vector<SlotMeta> slots;
  // Key = (uint64_t(layer) << 32) | uint32_t(expert) -> cache slot index
  std::unordered_map<uint64_t, int> map;
  std::unordered_map<uint64_t, uint32_t> freq_tbl;
  uint64_t lookups = 0;
  uint64_t last_age_lookups = 0;
  static constexpr uint64_t kAgePeriod = 65536;

  ~ExpertCache() {
    for (int i = 0; i < kStageRing; ++i) {
      if (ring[i].ev_done) {
        if (ring[i].in_flight) cudaEventSynchronize(ring[i].ev_done);
        cudaEventDestroy(ring[i].ev_done);
      }
    }
    if (ev_wait_compute) cudaEventDestroy(ev_wait_compute);
  }

  static uint64_t make_key(int layer, int32_t expert) {
    return (static_cast<uint64_t>(static_cast<uint32_t>(layer)) << 32) | static_cast<uint32_t>(expert);
  }

  bool slot_in_flight(int slot_idx) const {
    for (int i = 0; i < kStageRing; ++i) {
      if (ring[i].in_flight && ring[i].pend_slot == slot_idx) return true;
    }
    return false;
  }

  bool key_in_flight(int layer, int32_t expert) const {
    for (int i = 0; i < kStageRing; ++i) {
      if (ring[i].in_flight && ring[i].pend_layer == layer && ring[i].pend_expert == expert) return true;
    }
    return false;
  }

  void init(int cap, size_t up_bytes, size_t down_bytes) {
    capacity = cap;
    down_offset = ((up_bytes + 255) / 256) * 256;
    slot_stride = ((down_offset + down_bytes + 255) / 256) * 256;
    next_free = 0;
    ring_cursor = 0;
    for (int i = 0; i < kStageRing; ++i) {
      ring[i].in_flight = false;
      ring[i].pend_slot = -1;
    }
    slots.assign(static_cast<size_t>(cap), SlotMeta{});
    map.clear();
    freq_tbl.clear();
    lookups = 0;
    last_age_lookups = 0;
    if (cap > 0) {
      pool.alloc(static_cast<size_t>(cap) * slot_stride);
      for (int i = 0; i < kStageRing; ++i) {
        ring[i].buf.alloc(slot_stride);
        if (!ring[i].ev_done) NC_CUDA_CHECK(cudaEventCreateWithFlags(&ring[i].ev_done, cudaEventDisableTiming));
      }
      map.reserve(static_cast<size_t>(cap) * 2);
      if (!ev_wait_compute) NC_CUDA_CHECK(cudaEventCreateWithFlags(&ev_wait_compute, cudaEventDisableTiming));
    }
  }

  void commit_stage(int ri) {
    auto& st = ring[ri];
    if (!st.in_flight) return;
    auto& sm = slots[static_cast<size_t>(st.pend_slot)];
    sm.layer = st.pend_layer;
    sm.expert = st.pend_expert;
    sm.freq = st.pend_freq;
    map[make_key(st.pend_layer, st.pend_expert)] = st.pend_slot;
    st.in_flight = false;
    st.pend_slot = -1;
  }

  void poll_pending() {
    for (int i = 0; i < kStageRing; ++i) {
      if (!ring[i].in_flight) continue;
      const cudaError_t q = cudaEventQuery(ring[i].ev_done);
      if (q == cudaSuccess) {
        commit_stage(i);
      } else if (q != cudaErrorNotReady) {
        ring[i].in_flight = false;
        ring[i].pend_slot = -1;
        NC_CUDA_CHECK(q);
      }
    }
  }

  void sync_stage(int ri) {
    auto& st = ring[ri];
    if (!st.in_flight) return;
    const cudaError_t q = cudaEventSynchronize(st.ev_done);
    if (q != cudaSuccess) {
      st.in_flight = false;
      st.pend_slot = -1;
      NC_CUDA_CHECK(q);
    }
    commit_stage(ri);
  }

  int acquire_stage(bool wait_if_busy) {
    poll_pending();
    for (int k = 0; k < kStageRing; ++k) {
      const int idx = (ring_cursor + k) % kStageRing;
      if (!ring[idx].in_flight) {
        ring_cursor = (idx + 1) % kStageRing;
        return idx;
      }
    }
    if (!wait_if_busy) return -1;
    const int idx = ring_cursor;
    sync_stage(idx);
    ring_cursor = (idx + 1) % kStageRing;
    return idx;
  }

  void drain_noexcept() noexcept {
    for (int i = 0; i < kStageRing; ++i) {
      if (ring[i].in_flight && ring[i].ev_done) {
        (void)cudaEventSynchronize(ring[i].ev_done);
        ring[i].in_flight = false;
        ring[i].pend_slot = -1;
      }
    }
  }

  void age_frequencies() {
    for (auto& kv : freq_tbl) kv.second >>= 1;
    for (int i = 0; i < capacity; ++i) {
      auto& sm = slots[static_cast<size_t>(i)];
      if (sm.layer >= 0) {
        auto it = freq_tbl.find(make_key(sm.layer, sm.expert));
        sm.freq = (it != freq_tbl.end()) ? it->second : 0;
      }
    }
    for (int i = 0; i < kStageRing; ++i) {
      if (ring[i].in_flight) ring[i].pend_freq >>= 1;
    }
  }

  void maybe_age_after_chunk() {
    if (capacity > 0 && lookups >= last_age_lookups + kAgePeriod) {
      age_frequencies();
      last_age_lookups = lookups;
    }
  }

  int lookup_and_bump(int layer, int32_t expert) {
    if (capacity <= 0) return -1;
    ++lookups;
    const uint64_t key = make_key(layer, expert);
    const uint32_t f = ++freq_tbl[key];
    for (int i = 0; i < kStageRing; ++i) {
      if (ring[i].in_flight && layer == ring[i].pend_layer && expert == ring[i].pend_expert) {
        ring[i].pend_freq = f;
      }
    }
    auto it = map.find(key);
    if (it != map.end()) {
      slots[static_cast<size_t>(it->second)].freq = f;
      return it->second;
    }
    return -1;
  }

  int find_victim(uint32_t cand_freq, uint32_t min_margin = 2, int only_layer = -1) {
    if (next_free < capacity) return next_free++;
    if (cand_freq < 2) return -1;
    // Exact global (or per-layer) minimum frequency scan (capacity ~400-1000 fits in L1 cache: ~150 ns!).
    uint32_t min_f = UINT32_MAX;
    int target = -1;
    for (int i = 0; i < capacity; ++i) {
      if (slot_in_flight(i)) continue;
      if (only_layer >= 0 && slots[static_cast<size_t>(i)].layer != only_layer) continue;
      const uint32_t sf = slots[static_cast<size_t>(i)].freq;
      if (sf < min_f) {
        min_f = sf;
        target = i;
        if (min_f <= 1) break;
      }
    }
    if (target < 0 || cand_freq <= min_f || (cand_freq - min_f) < min_margin) return -1;
    return target;
  }

  // Zero-stall async admission on copy_stream using 4-slot pinned staging ring.
  bool maybe_admit_async(int layer, const std::vector<int32_t>& candidates,
                         const HostExpertMatrix& hm,
                         cudaStream_t compute_stream, cudaStream_t copy_stream) {
    if (capacity <= 0 || candidates.empty()) return false;
    const int ri = acquire_stage(/*wait_if_busy=*/false);
    if (ri < 0) return false;

    int32_t best_e = -1;
    uint32_t best_f = 0;
    for (int32_t e : candidates) {
      const uint64_t key = make_key(layer, e);
      if (map.count(key) || key_in_flight(layer, e)) continue;
      const uint32_t f = freq_tbl[key];
      if (f > best_f) {
        best_f = f;
        best_e = e;
      }
    }
    if (best_e < 0) return false;

    const int target = find_victim(best_f);
    if (target < 0) return false;

    auto& sm = slots[static_cast<size_t>(target)];
    if (sm.layer >= 0) {
      map.erase(make_key(sm.layer, sm.expert));
      sm.layer = -1;
      sm.expert = -1;
    }

    // Ensure compute_stream is done reading any evicted slot before copy_stream overwrites it.
    NC_CUDA_CHECK(cudaEventRecord(ev_wait_compute, compute_stream));
    NC_CUDA_CHECK(cudaStreamWaitEvent(copy_stream, ev_wait_compute, 0));

    auto& st = ring[ri];
    uint8_t* stg = st.buf.as<uint8_t>();
    const uint8_t* src_up = hm.up_data + static_cast<size_t>(best_e) * hm.up_slice_bytes;
    const uint8_t* src_dn = hm.down_data + static_cast<size_t>(best_e) * hm.down_slice_bytes;
    std::memcpy(stg, src_up, hm.up_slice_bytes);
    std::memcpy(stg + down_offset, src_dn, hm.down_slice_bytes);

    uint8_t* dst = pool.as<uint8_t>() + static_cast<size_t>(target) * slot_stride;
    NC_CUDA_CHECK(cudaMemcpyAsync(dst, stg, down_offset + hm.down_slice_bytes,
                                  cudaMemcpyHostToDevice, copy_stream));
    NC_CUDA_CHECK(cudaEventRecord(st.ev_done, copy_stream));

    st.in_flight = true;
    st.pend_slot = target;
    st.pend_layer = layer;
    st.pend_expert = best_e;
    st.pend_freq = best_f;
    return true;
  }

  // Zero-PCIe-reread admission/replacement from an already-streamed VRAM slot on compute_stream.
  // Safe vs copy_stream: find_victim skips in-flight slots, run_gpu_hits_batched already ran earlier on compute_stream,
  // and any future copy_stream eviction waits on ev_wait_compute recorded on compute_stream.
  bool admit_from_device(int layer, int32_t expert, const void* d_src, size_t copy_bytes,
                         cudaStream_t compute_stream, bool allow_evict, int max_layer_slots) {
    if (capacity <= 0) return false;
    poll_pending();
    const bool filling = (next_free < capacity);
    if (!filling && !allow_evict) return false;
    const uint64_t key = make_key(layer, expert);
    if (map.count(key) || key_in_flight(layer, expert)) return false;
    auto fit = freq_tbl.find(key);
    const uint32_t f = (fit != freq_tbl.end()) ? fit->second : 1u;
    int only_layer = -1;
    if (!filling && max_layer_slots > 0) {
      int owned = 0;
      for (int i = 0; i < capacity; ++i) {
        if (slots[static_cast<size_t>(i)].layer == layer) ++owned;
      }
      for (int i = 0; i < kStageRing; ++i) {
        if (ring[i].in_flight && ring[i].pend_layer == layer) ++owned;
      }
      if (owned >= max_layer_slots) only_layer = layer;
    }
    const int target = find_victim(f, filling ? 1u : 2u, only_layer);
    if (target < 0) return false;
    auto& sm = slots[static_cast<size_t>(target)];
    if (sm.layer >= 0) {
      map.erase(make_key(sm.layer, sm.expert));
      sm.layer = -1;
      sm.expert = -1;
    }
    uint8_t* dst = pool.as<uint8_t>() + static_cast<size_t>(target) * slot_stride;
    NC_CUDA_CHECK(cudaMemcpyAsync(dst, d_src, copy_bytes, cudaMemcpyDeviceToDevice, compute_stream));
    sm.layer = layer;
    sm.expert = expert;
    sm.freq = f;
    map[key] = target;
    return true;
  }

  // Pipelined async batch admission during multi-token prefill:
  // - While cache has empty slots: fills up to 16 hot experts/layer via 4-deep ring (fills 444 slots on chunk 1!).
  // - Once cache is full: admits up to 2 hot evictions 100% asynchronously with zero stream sync!
  int admit_prefill_top(int layer, const std::vector<int32_t>& candidates, int fill_cap,
                        const HostExpertMatrix& hm,
                        cudaStream_t compute_stream, cudaStream_t copy_stream) {
    if (capacity <= 0 || candidates.empty()) return 0;
    poll_pending();
    uint8_t seen[1024] = {};
    std::vector<std::pair<uint32_t, int32_t>> uniq;
    uniq.reserve(512);
    for (int32_t e : candidates) {
      if (e >= 0 && e < 1024) {
        if (seen[e]) continue;
        seen[e] = 1;
      }
      const uint64_t key = make_key(layer, e);
      if (map.count(key) || key_in_flight(layer, e)) continue;
      uniq.emplace_back(freq_tbl[key], e);
    }
    if (uniq.empty()) return 0;
    std::sort(uniq.begin(), uniq.end(), [](const auto& a, const auto& b) {
      return a.first != b.first ? a.first > b.first : a.second < b.second;
    });

    const bool filling = (next_free < capacity);
    const int max_admits = filling ? std::min(std::max(1, fill_cap), capacity - next_free) : 2;
    int admitted = 0;
    bool waited_compute = false;
    int32_t last_e = -1;
    for (const auto& [f, e] : uniq) {
      if (admitted >= max_admits) break;
      if (e == last_e) continue;
      last_e = e;
      const uint64_t key = make_key(layer, e);
      if (map.count(key) || key_in_flight(layer, e)) continue;
      const bool cur_fill = (next_free < capacity);
      const int ri = acquire_stage(/*wait_if_busy=*/cur_fill);
      if (ri < 0) break;
      const int target = find_victim(f, cur_fill ? 1 : 2);
      if (target < 0) break;
      auto& sm = slots[static_cast<size_t>(target)];
      if (sm.layer >= 0) {
        map.erase(make_key(sm.layer, sm.expert));
        sm.layer = -1;
        sm.expert = -1;
      }
      if (!waited_compute) {
        NC_CUDA_CHECK(cudaEventRecord(ev_wait_compute, compute_stream));
        NC_CUDA_CHECK(cudaStreamWaitEvent(copy_stream, ev_wait_compute, 0));
        waited_compute = true;
      }
      auto& st = ring[ri];
      uint8_t* stg = st.buf.as<uint8_t>();
      std::memcpy(stg, hm.up_data + static_cast<size_t>(e) * hm.up_slice_bytes, hm.up_slice_bytes);
      std::memcpy(stg + down_offset, hm.down_data + static_cast<size_t>(e) * hm.down_slice_bytes, hm.down_slice_bytes);
      uint8_t* dst = pool.as<uint8_t>() + static_cast<size_t>(target) * slot_stride;
      NC_CUDA_CHECK(cudaMemcpyAsync(dst, stg, down_offset + hm.down_slice_bytes, cudaMemcpyHostToDevice, copy_stream));
      NC_CUDA_CHECK(cudaEventRecord(st.ev_done, copy_stream));
      st.in_flight = true;
      st.pend_slot = target;
      st.pend_layer = layer;
      st.pend_expert = e;
      st.pend_freq = f;
      ++admitted;
    }
    return admitted;
  }
};

}  // namespace

struct Engine::Impl {
  model::HParams hp;
  EngineConfig cfg;
  EngineStats st;
  std::atomic<uint64_t> a_expert_hits{0};
  std::atomic<uint64_t> a_expert_misses{0};
  std::atomic<uint64_t> a_expert_admits{0};
  std::atomic<uint64_t> a_expert_streamed_jobs{0};
  std::atomic<uint64_t> a_expert_d2d_admits{0};
  std::atomic<uint64_t> a_mtp_drafted{0};
  std::atomic<uint64_t> a_mtp_accepted{0};
  std::atomic<uint64_t> a_mtp_steps{0};
  std::unique_ptr<CpuMoePool> cpu_pool;

  cudaStream_t compute_stream = nullptr;
  cudaStream_t copy_stream = nullptr;
  bool profile_enabled = false;
  struct ProfAcc {
    uint64_t calls = 0;
    uint64_t tokens = 0;
    double emb_ms = 0, router_sync_ms = 0, lookup_launch_ms = 0;
    double gpu_overlap_ms = 0, gpu_hits_ms = 0, dsa_host_ms = 0;
    double cpu_moe_ms = 0, cpu_wait_ms = 0;
    double combine_ms = 0, admit_ms = 0, mtp_ms = 0, head_ms = 0, total_ms = 0;
    double dense_ffn_ms = 0;
  } prof_dec, prof_pf;
  cudaEvent_t ev_a = nullptr, ev_b = nullptr, ev_c = nullptr, ev_h0 = nullptr;

  HostTensorRef token_embd_host;
  HostTensorRef output_host;
  DevMat d_output;
  DevBuf d_output_norm;
  DevBuf d_hc_head_read;

  struct LayerDev {
    bool is_mqa = false;
    bool has_dense_ffn = false;
    bool has_moe = false;
    int gdp_idx = -1;
    int mqa_idx = -1;
    int moe_idx = -1;

    DevBuf attn_norm, hc_attn_read, hc_attn_write, hc_attn_mix;
    DevMat wq, wk, wv, wo;

    // GDP
    DevMat wg, ssm_alpha, ssm_beta;
    DevBuf ssm_conv1d, ssm_a, ssm_dt_b, ssm_norm;

    // MQA + DSA
    DevBuf idx_q_norm, idx_q_norm_b, idx_k_norm, idx_k_norm_b;
    DevMat idx_attn_q_b, idx_attn_k, idx_proj;

    // FFN
    DevBuf ffn_norm, hc_ffn_read, hc_ffn_write, hc_ffn_mix;
    DevMat ffn_up, ffn_down;

    // Latent Shortcut MoE
    DevBuf hc_moe_read, ffn_pre_exp_norm, exp_probs_b, ffn_routed_norm;
    DevMat ffn_gate_inp, ffn_latent_down, ffn_latent_up;
    DevMat ffn_up_shexp, ffn_down_shexp;
    HostExpertMatrix host_exps;
    bool gpu_cacheable_exps = false;
  };
  std::vector<LayerDev> layers;
  int n_gdp_layers = 0;
  int n_mqa_layers = 0;
  int n_moe_layers = 0;

  // Embedded blk.{n_layer}.* MTP speculative drafter (1 MQA+DSA + Latent MoE layer)
  struct MtpLayerDev {
    bool active = false;
    int layer_id = 0;
    int max_draft_k = 0;
    bool has_pre_exp_norm = false;
    DevBuf enorm, hnorm, shared_head_norm;
    DevMat eh_proj;
    DevBuf attn_norm;
    DevMat wq, wk, wv, wo;
    DevBuf idx_q_norm, idx_q_norm_b, idx_k_norm, idx_k_norm_b;
    DevMat idx_attn_q_b, idx_attn_k, idx_proj;
    DevBuf ffn_norm, ffn_pre_exp_norm, exp_probs_b, ffn_routed_norm;
    DevMat ffn_gate_inp, ffn_latent_down, ffn_latent_up;
    DevMat ffn_up_shexp, ffn_down_shexp;
    HostExpertMatrix host_exps;
    bool gpu_cacheable_exps = false;
  } mtp;

  ExpertCache exp_cache;

  // Per-slot state in VRAM
  struct Slot {
    bool open = false;
    int pos = 0;
    int mtp_pos = 0;
    std::vector<DevBuf> conv_state;  // [n_gdp_layers] float[(conv_k-1) * channels]
    std::vector<DevBuf> gdp_state;   // [n_gdp_layers] float[h * vd * kd]
    std::vector<DevBuf> k_cache;     // [n_mqa_layers] KvT[max_ctx * kv_h * hd]
    std::vector<DevBuf> v_cache;     // [n_mqa_layers] KvT[max_ctx * kv_h * hd]
    std::vector<DevBuf> idx_k_cache; // [n_mqa_layers] KvT[max_ctx * ix_d]
    // Embedded MTP per-slot KV + pending target hidden state h_tgt[pos-1]
    DevBuf mtp_k_cache;
    DevBuf mtp_v_cache;
    DevBuf mtp_idx_k_cache;
    DevBuf pending_h;  // [H] float
  };
  std::vector<Slot> slots;

  // Decoupled prefill batch size (max_T = batch_T) vs GPU activation sub-chunk (sub_T <= 64)
  // and micro-batched GPU expert hit cap (hit_cap = 256) with single shared workspace_A arena:
  // allows prefill_chunk = 512 with LESS total GPU scratch VRAM than naive T = 64!
  int max_T = 512;
  int sub_T = 64;
  int hit_cap = 256;
  int dev_cc_major = 0;
  bool imma_ready = false;

  // Full batch_T owning buffers (span across sub-chunks inside a layer)
  DevBuf d_streams;      // [max_T, max(S, mtp?3:S), H]
  DevBuf d_ffn_out;      // [max_T, H]
  DevBuf d_latent_in;    // [max_T, D]
  DevBuf d_latent_gpu;   // [max_T, D]
  DevBuf d_lat_qx_i8;    // [max_T, D]
  DevBuf d_lat_qx_d;     // [max_T, (D+31)/32]

  // Small sub_T owning buffers
  DevBuf d_tmp_h0;       // [sub_T, H] (shared for d_emb / d_attn_in / d_shortcut / d_ffn_in)
  DevBuf d_tmp_h1;       // [sub_T, H] (shared for d_attn_out / d_routed_out)
  DevBuf d_latent_cpu;   // [sub_T, D]
  DevBuf d_latent_norm;  // [sub_T, D]
  static constexpr int kRoutePackMaxT = 5;
  DevBuf d_route_pack;   // contiguous pack for T <= kRoutePackMaxT: [T*K i32 | T*K f32 | pad | T*D f32]
  DevBuf d_qx_i8;        // [sub_T, max_K_dim]
  DevBuf d_qx_d;         // [sub_T, max_K_dim / 32]
  DevBuf d_logits;       // [n_vocab] (or [(k_max+1)*n_vocab] when MTP active)

  // Single owning workspace_A arena for mutually-exclusive GPU phases on compute_stream:
  //   Phase 1: Router (sub_T)
  //   Phase 2: GDP attention (sub_T)
  //   Phase 3: MQA + DSA (sub_T)
  //   Phase 4: Dense / Shared FFN up (sub_T)
  //   Phase 5: GPU-hit experts (hit_cap)
  //   Phase 6: MTP eh_cat (sub_T)
  DevBuf d_workspace_a;
  DevView d_router_logits, d_topk_ids, d_topk_w;
  DevView d_gdp_q, d_gdp_k, d_gdp_v, d_gdp_qm, d_gdp_km, d_gdp_vm;
  DevView d_gdp_alpha, d_gdp_beta, d_gdp_gate, d_gdp_out;
  DevView d_mqa_q, d_mqa_k, d_mqa_v, d_mqa_out;
  DevView d_idx_xnorm, d_idx_q, d_idx_k, d_idx_k_ln, d_idx_w;
  DevView d_dsa_scores, d_dsa_sel;
  DevView d_shared_up;
  DevView d_gpu_hits, d_gpu_tiles, d_gpu_red_toks, d_gpu_red_idx;
  DevView d_gpu_exp_h, d_gpu_exp_out, d_gpu_exp_q8, d_gpu_exp_qd;
  DevView d_eh_cat;

  // Non-owning MTP views aliased into d_streams slices 0, 1, 2 (when MTP active; d_streams is dead during MTP)
  DevView d_mtp_h_in;    // [max_T, H] -> d_streams slice 0
  DevView d_mtp_res;     // [max_T, H] -> d_streams slice 0 (live only AFTER eh_proj consumes d_mtp_h_in)
  DevView d_mtp_x;       // [max_T, H] -> d_streams slice 1
  DevView d_mtp_h_out;   // [max_T, H] -> d_streams slice 2

  // GPU argmax + MTP verify staging
  DevBuf d_argmax_v;      // [max_verify_rows * kArgmaxBlocks]
  DevBuf d_argmax_i;      // [max_verify_rows * kArgmaxBlocks]
  DevBuf d_argmax_out_id; // [max_verify_rows]
  DevBuf d_argmax_out_mx; // [max_verify_rows]
  DevBuf d_softmax_denom; // [1]
  DevBuf d_verify_h;      // [max_verify_rows, H]
  std::vector<DevBuf> ckpt_conv;  // [n_gdp_layers] float[k_max * (conv_k-1) * channels]
  std::vector<DevBuf> ckpt_gdp;   // [n_gdp_layers] float[k_max * h * vd * kd]

  // Pinned host staging buffers for low-latency D2H/H2D overlap
  PinnedBuf h_emb;
  PinnedBuf h_topk_ids;
  PinnedBuf h_topk_w;
  PinnedBuf h_latent_in;
  PinnedBuf h_route_pack;
  PinnedBuf h_latent_cpu;
  PinnedBuf h_gpu_hits;
  PinnedBuf h_gpu_tiles;
  PinnedBuf h_gpu_red_toks;
  PinnedBuf h_gpu_red_idx;
  PinnedBuf h_logits;
  PinnedBuf h_argmax_id;
  PinnedBuf h_argmax_mx;
  PinnedBuf h_softmax_denom;

  // Hybrid PCIe Gen4 4-slot ping-pong streaming offloader for heavy missed experts during prefill!
  // Streams highest-M missed experts (17+ GB/s) to idle GPU while 6 physical CPU cores compute light experts.
  static constexpr int kStreamRing = 4;
  float gpu_stream_frac = -1.0f;  // < 0 = adaptive by T (0.55..0.86), 0 = off, (0..1] = explicit
  int gpu_stream_min_m = 4;
  DevBuf d_stream_pool;
  size_t stream_slot_stride = 0;
  size_t stream_down_offset = 0;
  struct StreamSlot {
    PinnedBuf h_wt;
    PinnedBuf h_hits;
    PinnedBuf h_tiles;
    PinnedBuf h_red_toks;
    PinnedBuf h_red_idx;
    cudaEvent_t ev_h2d = nullptr;
    cudaEvent_t ev_comp = nullptr;
    bool busy = false;
  };
  StreamSlot stream_ring[kStreamRing];
  struct StreamExpJob {
    int32_t expert_id = 0;
    int off = 0;
    int cnt = 0;
  };

  struct PendingSpec {
    bool active = false;
    int slot_id = -1;
    int pos0 = 0;
    std::vector<int32_t> drafts;
  } pending_spec;

  ~Impl() {
    if (profile_enabled && prof_dec.calls > 0) {
      const double n = static_cast<double>(prof_dec.calls);
      std::fprintf(stderr,
                   "[nemochonk-prof] decode calls=%llu avg=%.2f ms/tok (%.2f tok/s)\n"
                   "  emb=%.2f  router+sync=%.2f  lookup+launch=%.2f  dense_ffn=%.2f\n"
                   "  gpu_overlap=%.2f (gpu_hits=%.2f)  dsa_host=%.2f  cpu_moe=%.2f  cpu_wait=%.2f\n"
                   "  combine=%.2f  admit=%.2f  mtp=%.2f  head+d2h=%.2f\n",
                   static_cast<unsigned long long>(prof_dec.calls), prof_dec.total_ms / n,
                   prof_dec.total_ms > 0 ? (1000.0 * n / prof_dec.total_ms) : 0.0,
                   prof_dec.emb_ms / n, prof_dec.router_sync_ms / n, prof_dec.lookup_launch_ms / n, prof_dec.dense_ffn_ms / n,
                   prof_dec.gpu_overlap_ms / n, prof_dec.gpu_hits_ms / n, prof_dec.dsa_host_ms / n,
                   prof_dec.cpu_moe_ms / n, prof_dec.cpu_wait_ms / n,
                   prof_dec.combine_ms / n, prof_dec.admit_ms / n, prof_dec.mtp_ms / n, prof_dec.head_ms / n);
    }
    if (profile_enabled && prof_pf.calls > 0) {
      const double n = static_cast<double>(prof_pf.calls);
      const double toks = static_cast<double>(prof_pf.tokens);
      std::fprintf(stderr,
                   "[nemochonk-prof] prefill chunks=%llu tokens=%llu total=%.1f ms (%.2f tok/s, avg %.1f ms/chunk)\n"
                   "  emb=%.1f  router+sync=%.1f  lookup+launch=%.1f  dense_ffn=%.1f\n"
                   "  gpu_overlap=%.1f (gpu_hits=%.1f)  dsa_host=%.1f  cpu_moe=%.1f  cpu_wait=%.1f\n"
                   "  combine=%.1f  admit=%.1f  mtp=%.1f  head+d2h=%.1f  (all ms/chunk)\n",
                   static_cast<unsigned long long>(prof_pf.calls), static_cast<unsigned long long>(prof_pf.tokens),
                   prof_pf.total_ms, prof_pf.total_ms > 0 ? (1000.0 * toks / prof_pf.total_ms) : 0.0, prof_pf.total_ms / n,
                   prof_pf.emb_ms / n, prof_pf.router_sync_ms / n, prof_pf.lookup_launch_ms / n, prof_pf.dense_ffn_ms / n,
                   prof_pf.gpu_overlap_ms / n, prof_pf.gpu_hits_ms / n, prof_pf.dsa_host_ms / n,
                   prof_pf.cpu_moe_ms / n, prof_pf.cpu_wait_ms / n,
                   prof_pf.combine_ms / n, prof_pf.admit_ms / n, prof_pf.mtp_ms / n, prof_pf.head_ms / n);
    }
    if (cpu_pool) {
      try {
        cpu_pool->wait();
      } catch (...) {
      }
    }
    exp_cache.drain_noexcept();
    if (compute_stream) cudaStreamSynchronize(compute_stream);
    if (copy_stream) cudaStreamSynchronize(copy_stream);
    for (int i = 0; i < kStreamRing; ++i) {
      if (stream_ring[i].ev_h2d) cudaEventDestroy(stream_ring[i].ev_h2d);
      if (stream_ring[i].ev_comp) cudaEventDestroy(stream_ring[i].ev_comp);
    }
    if (ev_a) cudaEventDestroy(ev_a);
    if (ev_b) cudaEventDestroy(ev_b);
    if (ev_c) cudaEventDestroy(ev_c);
    if (ev_h0) cudaEventDestroy(ev_h0);
    if (compute_stream) cudaStreamDestroy(compute_stream);
    if (copy_stream) cudaStreamDestroy(copy_stream);
  }

  DevBuf upload_f32_vec(const gguf::ModelFiles& mf, const std::string& name) {
    const HostTensorRef t = get_host_tensor(mf, name);
    const size_t total = static_cast<size_t>(t.ne0 * t.ne1 * t.ne2);
    std::vector<float> host(total);
    const int64_t nrows = t.ne1 * t.ne2;
    for (int64_t r = 0; r < nrows; ++r) {
      quant::dequant_row(t.type, t.data + static_cast<size_t>(r) * t.row_bytes,
                         host.data() + static_cast<size_t>(r) * t.ne0, t.ne0);
    }
    DevBuf buf;
    buf.alloc(total * sizeof(float));
    NC_CUDA_CHECK(cudaMemcpy(buf.ptr, host.data(), buf.bytes, cudaMemcpyHostToDevice));
    return buf;
  }

  DevMat upload_matrix(const HostTensorRef& t, bool quantize_to_q8) {
    DevMat dm;
    dm.cols = static_cast<int>(t.ne0);
    dm.rows = static_cast<int>(t.ne1);
    const bool can_q8 = (dm.cols % 32 == 0);
    const bool already_f32 = (t.type == static_cast<uint32_t>(GgmlType::F32));
    const bool already_bf16 = (t.type == static_cast<uint32_t>(GgmlType::BF16));
    const bool already_f16 = (t.type == static_cast<uint32_t>(GgmlType::F16));
    const bool already_q8 = (t.type == static_cast<uint32_t>(GgmlType::Q8_0));

    // Use PlanarQ8 only when quantize_to_q8 is enabled (and cols%32==0); exact mode (quantize_to_q8=false)
    // must keep native FP32/BF16/F16 or dequantize to FP32 so activations are never quantized to INT8.
    const bool want_planar_q8 =
        quantize_to_q8 && can_q8 && (already_q8 || !already_f32);

    if (want_planar_q8) {
      const int nb = dm.cols / 32;
      std::vector<uint8_t> tmp_q8;
      const uint8_t* q8_src = nullptr;
      if (already_q8) {
        q8_src = t.data;
      } else {
        tmp_q8.resize(static_cast<size_t>(dm.rows) * nb * 34);
        cpu_pool->convert_matrix_to_q8_0(t.data, t.type, dm.rows, dm.cols, t.row_bytes, tmp_q8.data());
        q8_src = tmp_q8.data();
      }
      // Repack 34B interleaved Q8_0 blocks into 128-bit aligned planar (qs_i8 + ds_f16)
      std::vector<int8_t> qs(static_cast<size_t>(dm.rows) * dm.cols);
      std::vector<uint16_t> ds(static_cast<size_t>(dm.rows) * nb);
      cpu_pool->parallel_for(dm.rows, [&](int64_t r0, int64_t r1, int) {
        for (int64_t r = r0; r < r1; ++r) {
          const uint8_t* srow = q8_src + static_cast<size_t>(r) * nb * 34;
          int8_t* qdst = qs.data() + static_cast<size_t>(r) * dm.cols;
          uint16_t* ddst = ds.data() + static_cast<size_t>(r) * nb;
          for (int b = 0; b < nb; ++b) {
            const uint8_t* blk = srow + static_cast<size_t>(b) * 34;
            std::memcpy(&ddst[b], blk, 2);
            std::memcpy(qdst + static_cast<size_t>(b) * 32, blk + 2, 32);
          }
        }
      });
      dm.kind = DevMatKind::PlanarQ8;
      dm.data.alloc(qs.size());
      dm.scales.alloc(ds.size() * sizeof(uint16_t));
      NC_CUDA_CHECK(cudaMemcpy(dm.data.ptr, qs.data(), dm.data.bytes, cudaMemcpyHostToDevice));
      NC_CUDA_CHECK(cudaMemcpy(dm.scales.ptr, ds.data(), dm.scales.bytes, cudaMemcpyHostToDevice));
      return dm;
    }

    if (already_f32) {
      dm.kind = DevMatKind::F32;
      dm.data.alloc(t.slice_bytes);
      NC_CUDA_CHECK(cudaMemcpy(dm.data.ptr, t.data, t.slice_bytes, cudaMemcpyHostToDevice));
    } else if (already_bf16) {
      dm.kind = DevMatKind::BF16;
      dm.data.alloc(t.slice_bytes);
      NC_CUDA_CHECK(cudaMemcpy(dm.data.ptr, t.data, t.slice_bytes, cudaMemcpyHostToDevice));
    } else if (already_f16) {
      dm.kind = DevMatKind::F16;
      dm.data.alloc(t.slice_bytes);
      NC_CUDA_CHECK(cudaMemcpy(dm.data.ptr, t.data, t.slice_bytes, cudaMemcpyHostToDevice));
    } else {
      // Fallback: dequantize to F32
      std::vector<float> host(static_cast<size_t>(dm.rows) * dm.cols);
      cpu_pool->parallel_for(dm.rows, [&](int64_t r0, int64_t r1, int) {
        for (int64_t r = r0; r < r1; ++r) {
          quant::dequant_row(t.type, t.data + static_cast<size_t>(r) * t.row_bytes,
                             host.data() + static_cast<size_t>(r) * dm.cols, dm.cols);
        }
      });
      dm.kind = DevMatKind::F32;
      dm.data.alloc(host.size() * sizeof(float));
      NC_CUDA_CHECK(cudaMemcpy(dm.data.ptr, host.data(), dm.data.bytes, cudaMemcpyHostToDevice));
    }
    return dm;
  }

  DevMat upload_matrix_f16(const HostTensorRef& t) {
    DevMat dm;
    dm.cols = static_cast<int>(t.ne0);
    dm.rows = static_cast<int>(t.ne1);
    std::vector<__half> h16(static_cast<size_t>(dm.rows) * dm.cols);
    cpu_pool->parallel_for(dm.rows, [&](int64_t r0, int64_t r1, int) {
      std::vector<float> row_f(static_cast<size_t>(dm.cols));
      for (int64_t r = r0; r < r1; ++r) {
        quant::dequant_row(t.type, t.data + static_cast<size_t>(r) * t.row_bytes, row_f.data(), dm.cols);
        __half* dst = h16.data() + static_cast<size_t>(r) * dm.cols;
        for (int c = 0; c < dm.cols; ++c) dst[c] = __float2half(row_f[static_cast<size_t>(c)]);
      }
    });
    dm.kind = DevMatKind::F16;
    dm.data.alloc(h16.size() * sizeof(__half));
    NC_CUDA_CHECK(cudaMemcpy(dm.data.ptr, h16.data(), dm.data.bytes, cudaMemcpyHostToDevice));
    return dm;
  }

  void prepare_qx(const float* d_x, int T, int K) {
    const int nb = K >> 5;
    quantize_x_q8_1_kernel<<<T * nb, 32, 0, compute_stream>>>(
        d_x, d_qx_i8.as<int8_t>(), d_qx_d.as<float>(), T, K);
  }

  void mat_mul(const DevMat& W, const float* d_x, float* d_y, int T, bool accum = false, bool qx_ready = false) {
    const int M = W.rows;
    const int K = W.cols;
    const int grid_m = (M + 3) / 4;
    if (W.kind == DevMatKind::PlanarQ8) {
      if (!qx_ready) prepare_qx(d_x, T, K);
      if (T == 1) {
        gemm_planar_q8_dp4a_kernel<1><<<grid_m, 128, 0, compute_stream>>>(
            W.data.as<int8_t>(), W.scales.as<__half>(),
            d_qx_i8.as<int8_t>(), d_qx_d.as<float>(), d_y, M, K, 1, 0, accum);
      } else if (T <= 4) {
        gemm_planar_q8_dp4a_kernel<4><<<grid_m, 128, 0, compute_stream>>>(
            W.data.as<int8_t>(), W.scales.as<__half>(),
            d_qx_i8.as<int8_t>(), d_qx_d.as<float>(), d_y, M, K, T, 0, accum);
      } else if (T >= 16 && imma_ready && (K % 32 == 0)) {
        const dim3 grid_tc((M + 63) / 64, (T + 31) / 32);
        gemm_planar_q8_imma_kernel<<<grid_tc, 128, 0, compute_stream>>>(
            W.data.as<int8_t>(), W.scales.as<__half>(),
            d_qx_i8.as<int8_t>(), d_qx_d.as<float>(), d_y, M, K, T, accum);
      } else {
        const dim3 grid2d(grid_m, (T + 7) / 8);
        gemm_planar_q8_dp4a_kernel<8><<<grid2d, 128, 0, compute_stream>>>(
            W.data.as<int8_t>(), W.scales.as<__half>(),
            d_qx_i8.as<int8_t>(), d_qx_d.as<float>(), d_y, M, K, T, 0, accum);
      }
    } else if (W.kind == DevMatKind::BF16) {
      if (T == 1) {
        gemm_bf16_kernel<1><<<grid_m, 128, 0, compute_stream>>>(
            W.data.as<uint16_t>(), d_x, d_y, M, K, 1, 0, accum);
      } else {
        const dim3 grid2d(grid_m, (T + 3) / 4);
        gemm_bf16_kernel<4><<<grid2d, 128, 0, compute_stream>>>(
            W.data.as<uint16_t>(), d_x, d_y, M, K, T, 0, accum);
      }
    } else if (W.kind == DevMatKind::F16) {
      if (T == 1) {
        gemm_f16_kernel<1><<<grid_m, 128, 0, compute_stream>>>(
            W.data.as<__half>(), d_x, d_y, M, K, 1, 0, accum);
      } else {
        const dim3 grid2d(grid_m, (T + 3) / 4);
        gemm_f16_kernel<4><<<grid2d, 128, 0, compute_stream>>>(
            W.data.as<__half>(), d_x, d_y, M, K, T, 0, accum);
      }
    } else if (W.kind == DevMatKind::F32) {
      if (T == 1) {
        gemm_f32_kernel<1><<<grid_m, 128, 0, compute_stream>>>(
            W.data.as<float>(), d_x, d_y, M, K, 1, 0, accum);
      } else {
        const dim3 grid2d(grid_m, (T + 3) / 4);
        gemm_f32_kernel<4><<<grid2d, 128, 0, compute_stream>>>(
            W.data.as<float>(), d_x, d_y, M, K, T, 0, accum);
      }
    } else {
      fail("nemochonk engine: uninitialized DevMat");
    }
  }

  // 100% GPU exact top-k DSA selection (zero D2H/H2D, zero host sync, bit-exact tie-break & ascending order).
  void run_dsa_select_gpu(int pos_base, int n, int n_kv_max, int top_k) {
    dsa_topk_select_kernel<<<n, 256, 0, compute_stream>>>(
        d_dsa_scores.as<float>(), d_dsa_sel.as<int32_t>(), pos_base, n, n_kv_max, top_k);
  }

  // Splits missed prefill entries into heavy experts (streamed over PCIe Gen4 to GPU) vs light experts (CPU AVX2).
  // Highest-M experts are selected first using a physical GPU/CPU cost balance (accounting for n_gpu_hits!).
  void split_missed_for_stream(const HostExpertMatrix& hm, int T, int E, int n_gpu_hits,
                               std::vector<CpuBatchExpertEntry>& cpu_entries,
                               std::vector<StreamExpJob>& stream_jobs,
                               std::vector<GpuExpertHitDesc>& stream_hits) {
    stream_jobs.clear();
    stream_hits.clear();
    if (!d_stream_pool.ptr || gpu_stream_frac == 0.0f || T < 32 || cpu_entries.empty()) return;
    if (!st.trunk_quantized_q8 || E > 1024) return;
    if (hm.up_type != static_cast<uint32_t>(GgmlType::MXFP4) ||
        hm.down_type != static_cast<uint32_t>(GgmlType::MXFP4) ||
        (hm.latent_dim % 32 != 0) || (hm.ff_dim % 32 != 0)) {
      return;
    }

    int cnt[1024] = {};
    for (const auto& e : cpu_entries) ++cnt[e.expert_id];
    std::pair<int, int32_t> heavy[1024];
    int n_heavy = 0;
    float cpu_t = 0.0f;
    for (int e = 0; e < E; ++e) {
      if (cnt[e] > 0) {
        cpu_t += 0.092f + 0.0235f * static_cast<float>(cnt[e]);
        if (cnt[e] >= gpu_stream_min_m) heavy[n_heavy++] = {cnt[e], e};
      }
    }
    if (n_heavy == 0) return;
    std::sort(heavy, heavy + n_heavy, [](const auto& a, const auto& b) {
      return a.first != b.first ? a.first > b.first : a.second < b.second;
    });

    uint8_t on_stream[1024] = {};
    int stream_rank[1024];
    int n_sel = 0;
    if (gpu_stream_frac > 0.0f) {
      const int target_toks = static_cast<int>(static_cast<float>(cpu_entries.size()) * gpu_stream_frac);
      int acc_toks = 0;
      for (int i = 0; i < n_heavy; ++i) {
        if (acc_toks >= target_toks) break;
        const int32_t eid = heavy[i].second;
        on_stream[eid] = 1;
        stream_rank[eid] = n_sel++;
        acc_toks += heavy[i].first;
      }
    } else {
      // Closed-form makespan minimizer: move heaviest experts from CPU -> GPU streamed while max(gpu_t, cpu_t) drops.
      float gpu_t = 0.0095f * static_cast<float>(T) + 0.0008f * static_cast<float>(n_gpu_hits);
      for (int i = 0; i < n_heavy; ++i) {
        const float m_f = static_cast<float>(heavy[i].first);
        const float d_gpu = 0.193f + 0.0008f * m_f;
        const float d_cpu = 0.092f + 0.0235f * m_f;
        const float cur_max = std::max(gpu_t, cpu_t);
        const float nxt_max = std::max(gpu_t + d_gpu, std::max(0.0f, cpu_t - d_cpu));
        if (nxt_max >= cur_max) break;
        const int32_t eid = heavy[i].second;
        on_stream[eid] = 1;
        stream_rank[eid] = n_sel++;
        gpu_t += d_gpu;
        cpu_t = std::max(0.0f, cpu_t - d_cpu);
      }
    }
    if (n_sel == 0) return;

    stream_jobs.resize(static_cast<size_t>(n_sel));
    int cur_off = 0;
    for (int i = 0; i < n_sel; ++i) {
      stream_jobs[static_cast<size_t>(i)] = {heavy[i].second, cur_off, heavy[i].first};
      cur_off += heavy[i].first;
    }
    stream_hits.resize(static_cast<size_t>(cur_off));
    int write_pos[1024];
    for (int i = 0; i < n_sel; ++i) write_pos[i] = stream_jobs[static_cast<size_t>(i)].off;

    size_t keep = 0;
    for (size_t i = 0; i < cpu_entries.size(); ++i) {
      const auto& it = cpu_entries[i];
      if (on_stream[it.expert_id]) {
        const int r = stream_rank[it.expert_id];
        stream_hits[static_cast<size_t>(write_pos[r]++)] = {0, it.token_idx, it.weight};
      } else {
        cpu_entries[keep++] = it;
      }
    }
    cpu_entries.resize(keep);
  }

  // Pipelined 4-slot PCIe Gen4 H2D + grouped dp4a execution for heavy missed experts (accumulates into d_latent_gpu).
  // When cache still has empty slots, admits the hottest streamed experts via D2D copy (zero PCIe reread!).
  int run_streamed_experts(int layer_id,
                           const HostExpertMatrix& hm,
                           const std::vector<StreamExpJob>& jobs,
                           const std::vector<GpuExpertHitDesc>& hits,
                           const float* lat_dev_ptr,
                           int T, int D,
                           bool lat_gpu_ready, bool lat_q8_ready) {
    if (jobs.empty()) return 0;
    a_expert_streamed_jobs.fetch_add(static_cast<uint64_t>(jobs.size()), std::memory_order_relaxed);
    if (!lat_gpu_ready) {
      NC_CUDA_CHECK(cudaMemsetAsync(d_latent_gpu.ptr, 0, static_cast<size_t>(T) * D * sizeof(float), compute_stream));
    }
    if (!lat_q8_ready) {
      quantize_x_q8_1_kernel<<<T * (D >> 5), 32, 0, compute_stream>>>(
          lat_dev_ptr, d_lat_qx_i8.as<int8_t>(), d_lat_qx_d.as<float>(), T, D);
    }

    const int FF = hm.ff_dim;
    const size_t copy_bytes = stream_down_offset + hm.down_slice_bytes;
    uint8_t* pool_base = d_stream_pool.as<uint8_t>();
    int d2d_admits = 0;
    const int total_moe = std::max(1, n_moe_layers + (mtp.active ? 1 : 0));
    const int per_layer_share = std::max(1, (exp_cache.capacity + total_moe - 1) / total_moe);
    const int d2d_cap = (exp_cache.next_free < exp_cache.capacity)
                            ? std::min(per_layer_share, std::max(1, T / 16))
                            : std::min(per_layer_share, std::max(2, T / 128));
    const bool allow_d2d = (exp_cache.capacity > 0) &&
                           (exp_cache.down_offset == stream_down_offset) &&
                           (copy_bytes <= exp_cache.slot_stride);

    for (size_t ji = 0; ji < jobs.size(); ++ji) {
      const auto& jb = jobs[ji];
      const int s = static_cast<int>(ji) & (kStreamRing - 1);
      auto& slot = stream_ring[s];
      if (slot.busy) {
        NC_CUDA_CHECK(cudaEventSynchronize(slot.ev_comp));
        slot.busy = false;
      }

      // Copy expert up + down weights into L3-hot pinned ring slot, then async H2D on copy_stream
      uint8_t* h_wt = slot.h_wt.as<uint8_t>();
      std::memcpy(h_wt, hm.up_data + static_cast<size_t>(jb.expert_id) * hm.up_slice_bytes, hm.up_slice_bytes);
      std::memcpy(h_wt + stream_down_offset,
                  hm.down_data + static_cast<size_t>(jb.expert_id) * hm.down_slice_bytes, hm.down_slice_bytes);
      NC_CUDA_CHECK(cudaMemcpyAsync(pool_base + static_cast<size_t>(s) * stream_slot_stride,
                                    h_wt, copy_bytes, cudaMemcpyHostToDevice, copy_stream));
      NC_CUDA_CHECK(cudaEventRecord(slot.ev_h2d, copy_stream));
      NC_CUDA_CHECK(cudaStreamWaitEvent(compute_stream, slot.ev_h2d, 0));

      auto* hh = slot.h_hits.as<GpuExpertHitDesc>();
      auto* ht = slot.h_tiles.as<GpuExpertTile>();
      auto* hrt = slot.h_red_toks.as<GpuReduceTok>();
      auto* hri = slot.h_red_idx.as<int32_t>();

      for (int s_beg = 0; s_beg < jb.cnt; s_beg += hit_cap) {
        if (s_beg > 0) NC_CUDA_CHECK(cudaStreamSynchronize(compute_stream));
        const int s_cnt = std::min(hit_cap, jb.cnt - s_beg);
        for (int i = 0; i < s_cnt; ++i) {
          hh[i] = hits[static_cast<size_t>(jb.off + s_beg + i)];
          hh[i].cache_slot = s;
        }
        int n_tiles = 0;
        for (int i = 0; i < s_cnt; i += 4) {
          ht[n_tiles++] = {s, i, std::min(4, s_cnt - i), 0};
        }
        // Hits inside a single expert already have unique ascending token_idx -> 1:1 CSR!
        for (int i = 0; i < s_cnt; ++i) {
          hrt[i] = {hh[i].token_idx, i, 1, 0};
          hri[i] = i;
        }
        NC_CUDA_CHECK(cudaMemcpyAsync(d_gpu_hits.ptr, hh, static_cast<size_t>(s_cnt) * sizeof(GpuExpertHitDesc),
                                      cudaMemcpyHostToDevice, compute_stream));
        NC_CUDA_CHECK(cudaMemcpyAsync(d_gpu_tiles.ptr, ht, static_cast<size_t>(n_tiles) * sizeof(GpuExpertTile),
                                      cudaMemcpyHostToDevice, compute_stream));
        NC_CUDA_CHECK(cudaMemcpyAsync(d_gpu_red_toks.ptr, hrt, static_cast<size_t>(s_cnt) * sizeof(GpuReduceTok),
                                      cudaMemcpyHostToDevice, compute_stream));
        NC_CUDA_CHECK(cudaMemcpyAsync(d_gpu_red_idx.ptr, hri, static_cast<size_t>(s_cnt) * sizeof(int32_t),
                                      cudaMemcpyHostToDevice, compute_stream));

        dim3 g_up((FF + 3) / 4, n_tiles);
        gpu_expert_up_mxfp4_dp4a_grouped_kernel<<<g_up, 128, 0, compute_stream>>>(
            pool_base, stream_slot_stride, hm.up_row_bytes,
            d_gpu_tiles.as<GpuExpertTile>(), n_tiles, d_gpu_hits.as<GpuExpertHitDesc>(),
            d_lat_qx_i8.as<int8_t>(), d_lat_qx_d.as<float>(),
            d_gpu_exp_h.as<float>(), D, FF, hp.relu_clamp);

        quantize_x_q8_1_kernel<<<s_cnt * (FF >> 5), 32, 0, compute_stream>>>(
            d_gpu_exp_h.as<float>(), d_gpu_exp_q8.as<int8_t>(), d_gpu_exp_qd.as<float>(), s_cnt, FF);

        dim3 g_dn((D + 3) / 4, n_tiles);
        gpu_expert_down_mxfp4_dp4a_grouped_kernel<<<g_dn, 128, 0, compute_stream>>>(
            pool_base, stream_slot_stride, stream_down_offset, hm.down_row_bytes,
            d_gpu_tiles.as<GpuExpertTile>(), n_tiles, d_gpu_hits.as<GpuExpertHitDesc>(),
            d_gpu_exp_q8.as<int8_t>(), d_gpu_exp_qd.as<float>(),
            d_gpu_exp_out.as<float>(), D, FF);

        dim3 g_red((D + 255) / 256, s_cnt);
        reduce_gpu_hits_csr_kernel<<<g_red, 256, 0, compute_stream>>>(
            d_gpu_exp_out.as<float>(), d_gpu_red_toks.as<GpuReduceTok>(), d_gpu_red_idx.as<int32_t>(),
            s_cnt, d_latent_gpu.as<float>(), D);
      }
      if (allow_d2d && d2d_admits < d2d_cap) {
        if (exp_cache.admit_from_device(layer_id, jb.expert_id,
                                        pool_base + static_cast<size_t>(s) * stream_slot_stride,
                                        copy_bytes, compute_stream, /*allow_evict=*/true, per_layer_share)) {
          ++d2d_admits;
          a_expert_admits.fetch_add(1, std::memory_order_relaxed);
          a_expert_d2d_admits.fetch_add(1, std::memory_order_relaxed);
        }
      }
      NC_CUDA_CHECK(cudaEventRecord(slot.ev_comp, compute_stream));
      slot.busy = true;
    }
    return d2d_admits;
  }

  // Micro-batched (<= hit_cap hits/slice) VRAM-cached GPU expert execution with CSR reduction.
  // In default Q8 mode with MXFP4 experts, groups hits by cache_slot (up to 4 tokens/tile) and uses __dp4a!
  void run_gpu_hits_batched(const HostExpertMatrix& hm,
                            std::vector<GpuExpertHitDesc>& hits_vec,
                            const float* lat_dev_ptr,
                            int T, int D) {
    const int n_hits = static_cast<int>(hits_vec.size());
    if (n_hits <= 0) return;

    NC_CUDA_CHECK(cudaMemsetAsync(d_latent_gpu.ptr, 0, static_cast<size_t>(T) * D * sizeof(float), compute_stream));

    const int FF = hm.ff_dim;
    const bool fast_dp4a = st.trunk_quantized_q8 &&
                           (hm.up_type == static_cast<uint32_t>(GgmlType::MXFP4)) &&
                           (hm.down_type == static_cast<uint32_t>(GgmlType::MXFP4)) &&
                           (D % 32 == 0) && (FF % 32 == 0);

    if (fast_dp4a) {
      // Group hits by cache_slot so each cached VRAM expert is read once for up to 4 tokens!
      std::stable_sort(hits_vec.begin(), hits_vec.end(), [](const GpuExpertHitDesc& a, const GpuExpertHitDesc& b) {
        return a.cache_slot < b.cache_slot;
      });
      quantize_x_q8_1_kernel<<<T * (D >> 5), 32, 0, compute_stream>>>(
          lat_dev_ptr, d_lat_qx_i8.as<int8_t>(), d_lat_qx_d.as<float>(), T, D);
    }

    auto* hh = h_gpu_hits.as<GpuExpertHitDesc>();
    auto* ht = h_gpu_tiles.as<GpuExpertTile>();
    auto* hrt = h_gpu_red_toks.as<GpuReduceTok>();
    auto* hri = h_gpu_red_idx.as<int32_t>();
    std::memcpy(hh, hits_vec.data(), static_cast<size_t>(n_hits) * sizeof(GpuExpertHitDesc));

    // Reuse small temporary vectors on stack across slices (zero inner heap churn via reserve)
    std::vector<std::pair<int32_t, int32_t>> tok_hit_pairs;
    tok_hit_pairs.reserve(static_cast<size_t>(hit_cap));

    int tile_cursor = 0;
    int rt_cursor = 0;
    int ri_cursor = 0;

    for (int s_beg = 0; s_beg < n_hits; s_beg += hit_cap) {
      const int s_cnt = std::min(hit_cap, n_hits - s_beg);
      const GpuExpertHitDesc* sh = hh + s_beg;

      NC_CUDA_CHECK(cudaMemcpyAsync(d_gpu_hits.ptr, sh,
                                    static_cast<size_t>(s_cnt) * sizeof(GpuExpertHitDesc),
                                    cudaMemcpyHostToDevice, compute_stream));

      if (fast_dp4a) {
        // Pack up to 4 consecutive hits sharing the same cache_slot into one tile
        const int t_beg = tile_cursor;
        int i = 0;
        while (i < s_cnt) {
          const int32_t cs = sh[i].cache_slot;
          int cnt = 1;
          while (cnt < 4 && (i + cnt) < s_cnt && sh[i + cnt].cache_slot == cs) ++cnt;
          ht[tile_cursor++] = {cs, i, cnt, 0};
          i += cnt;
        }
        const int n_tiles = tile_cursor - t_beg;
        NC_CUDA_CHECK(cudaMemcpyAsync(d_gpu_tiles.ptr, ht + t_beg,
                                      static_cast<size_t>(n_tiles) * sizeof(GpuExpertTile),
                                      cudaMemcpyHostToDevice, compute_stream));

        dim3 g_up((FF + 3) / 4, n_tiles);
        gpu_expert_up_mxfp4_dp4a_grouped_kernel<<<g_up, 128, 0, compute_stream>>>(
            exp_cache.pool.as<uint8_t>(), exp_cache.slot_stride, hm.up_row_bytes,
            d_gpu_tiles.as<GpuExpertTile>(), n_tiles, d_gpu_hits.as<GpuExpertHitDesc>(),
            d_lat_qx_i8.as<int8_t>(), d_lat_qx_d.as<float>(),
            d_gpu_exp_h.as<float>(), D, FF, hp.relu_clamp);

        quantize_x_q8_1_kernel<<<s_cnt * (FF >> 5), 32, 0, compute_stream>>>(
            d_gpu_exp_h.as<float>(), d_gpu_exp_q8.as<int8_t>(), d_gpu_exp_qd.as<float>(), s_cnt, FF);

        dim3 g_dn((D + 3) / 4, n_tiles);
        gpu_expert_down_mxfp4_dp4a_grouped_kernel<<<g_dn, 128, 0, compute_stream>>>(
            exp_cache.pool.as<uint8_t>(), exp_cache.slot_stride, exp_cache.down_offset, hm.down_row_bytes,
            d_gpu_tiles.as<GpuExpertTile>(), n_tiles, d_gpu_hits.as<GpuExpertHitDesc>(),
            d_gpu_exp_q8.as<int8_t>(), d_gpu_exp_qd.as<float>(),
            d_gpu_exp_out.as<float>(), D, FF);
      } else {
        dim3 g_up((FF + 3) / 4, s_cnt);
        gpu_expert_up_relu2_kernel<<<g_up, 128, 0, compute_stream>>>(
            exp_cache.pool.as<uint8_t>(), exp_cache.slot_stride,
            hm.up_type, hm.up_row_bytes,
            d_gpu_hits.as<GpuExpertHitDesc>(), s_cnt,
            lat_dev_ptr, d_gpu_exp_h.as<float>(), D, FF, hp.relu_clamp);
        dim3 g_dn((D + 3) / 4, s_cnt);
        gpu_expert_down_out_kernel<<<g_dn, 128, 0, compute_stream>>>(
            exp_cache.pool.as<uint8_t>(), exp_cache.slot_stride, exp_cache.down_offset,
            hm.down_type, hm.down_row_bytes,
            d_gpu_hits.as<GpuExpertHitDesc>(), s_cnt,
            d_gpu_exp_h.as<float>(), d_gpu_exp_out.as<float>(), D, FF);
      }

      // Build CSR reduction table for tokens touched in this slice (disjoint pinned offsets -> zero sync!)
      tok_hit_pairs.clear();
      for (int i = 0; i < s_cnt; ++i) tok_hit_pairs.emplace_back(sh[i].token_idx, i);
      std::stable_sort(tok_hit_pairs.begin(), tok_hit_pairs.end(),
                       [](const auto& a, const auto& b) { return a.first < b.first; });
      const int rt_beg = rt_cursor;
      const int ri_beg = ri_cursor;
      int j = 0;
      while (j < s_cnt) {
        const int32_t tok = tok_hit_pairs[static_cast<size_t>(j)].first;
        const int local_off = ri_cursor - ri_beg;
        int cnt = 0;
        while (j < s_cnt && tok_hit_pairs[static_cast<size_t>(j)].first == tok) {
          hri[ri_cursor++] = tok_hit_pairs[static_cast<size_t>(j)].second;
          ++cnt;
          ++j;
        }
        hrt[rt_cursor++] = {tok, local_off, cnt, 0};
      }
      const int n_rt = rt_cursor - rt_beg;
      NC_CUDA_CHECK(cudaMemcpyAsync(d_gpu_red_toks.ptr, hrt + rt_beg,
                                    static_cast<size_t>(n_rt) * sizeof(GpuReduceTok),
                                    cudaMemcpyHostToDevice, compute_stream));
      NC_CUDA_CHECK(cudaMemcpyAsync(d_gpu_red_idx.ptr, hri + ri_beg,
                                    static_cast<size_t>(s_cnt) * sizeof(int32_t),
                                    cudaMemcpyHostToDevice, compute_stream));
      dim3 g_red((D + 255) / 256, n_rt);
      reduce_gpu_hits_csr_kernel<<<g_red, 256, 0, compute_stream>>>(
          d_gpu_exp_out.as<float>(), d_gpu_red_toks.as<GpuReduceTok>(), d_gpu_red_idx.as<int32_t>(),
          n_rt, d_latent_gpu.as<float>(), D);
    }
  }

  void run_gpu_argmax(const float* d_log, int R, int32_t* ids_out, float* top1_prob_out = nullptr) {
    const int V = hp.n_vocab;
    gpu_argmax_stage1_kernel<<<dim3(kArgmaxBlocks, R), 256, 0, compute_stream>>>(
        d_log, d_argmax_v.as<float>(), d_argmax_i.as<int32_t>(), R, V);
    gpu_argmax_stage2_kernel<<<R, kArgmaxBlocks, 0, compute_stream>>>(
        d_argmax_v.as<float>(), d_argmax_i.as<int32_t>(),
        d_argmax_out_id.as<int32_t>(), d_argmax_out_mx.as<float>(), R);
    if (top1_prob_out && R == 1) {
      NC_CUDA_CHECK(cudaMemsetAsync(d_softmax_denom.ptr, 0, sizeof(float), compute_stream));
      gpu_softmax_denom_kernel<<<128, 256, 0, compute_stream>>>(
          d_log, d_argmax_out_mx.as<float>(), d_softmax_denom.as<float>(), V);
      NC_CUDA_CHECK(cudaMemcpyAsync(h_softmax_denom.ptr, d_softmax_denom.ptr, sizeof(float),
                                    cudaMemcpyDeviceToHost, compute_stream));
    }
    NC_CUDA_CHECK(cudaMemcpyAsync(h_argmax_id.ptr, d_argmax_out_id.ptr,
                                  static_cast<size_t>(R) * sizeof(int32_t),
                                  cudaMemcpyDeviceToHost, compute_stream));
    NC_CUDA_CHECK(cudaStreamSynchronize(compute_stream));
    std::memcpy(ids_out, h_argmax_id.ptr, static_cast<size_t>(R) * sizeof(int32_t));
    if (top1_prob_out && R == 1) {
      const float den = *h_softmax_denom.as<float>();
      *top1_prob_out = (den > 0.0f && std::isfinite(den)) ? (1.0f / den) : 0.0f;
    }
  }

  // Runs the embedded blk.{n_layer} MTP layer for T tokens at MTP KV positions [mtp_pos0 .. mtp_pos0+T-1].
  // Writes h_mtp[T, H] into d_mtp_h_out. If draft_tok_out != nullptr (requires T == 1), projects through
  // output head and returns greedy draft token (and optional top-1 softmax prob).
  void run_mtp_chunk(Slot& slot, const int32_t* tokens, const float* d_h_in, int mtp_pos0, int T,
                     int32_t* draft_tok_out, float* draft_prob_out) {
    const int H = hp.n_embd;
    const int n_head = hp.n_head;
    const int n_kv = hp.n_head_kv;
    const int hd = hp.key_length;
    const int ix_h = hp.indexer_heads;
    const int ix_d = hp.indexer_key_length;
    const int top_k = hp.indexer_top_k;
    const int E = hp.n_expert;
    const int K = hp.n_expert_used;
    const int D = hp.moe_latent_size;
    const float rms_eps = static_cast<float>(hp.rms_eps);
    const float norm_eps = static_cast<float>(hp.norm_eps);

    // 1. Gather embeddings -> sub_T H2D -> concat(rms_norm(e), rms_norm(h)) -> eh_proj -> d_mtp_x[T, H]
    float* emb_dst = h_emb.as<float>();
    for (int t = 0; t < T; ++t) {
      const int32_t tok = tokens[t];
      if (tok < 0 || tok >= hp.n_vocab) fail("nemochonk mtp: token {} out of range [0..{})", tok, hp.n_vocab);
      quant::dequant_row(token_embd_host.type,
                         token_embd_host.data + static_cast<size_t>(tok) * token_embd_host.row_bytes,
                         emb_dst + static_cast<size_t>(t) * H, H);
    }
    for (int off = 0; off < T; off += sub_T) {
      const int n = std::min(sub_T, T - off);
      NC_CUDA_CHECK(cudaMemcpyAsync(d_tmp_h0.ptr, emb_dst + static_cast<size_t>(off) * H,
                                    static_cast<size_t>(n) * H * sizeof(float),
                                    cudaMemcpyHostToDevice, compute_stream));
      rmsnorm_concat_eh_kernel<<<dim3(n, 2), 256, 0, compute_stream>>>(
          d_tmp_h0.as<float>(), d_h_in + static_cast<size_t>(off) * H,
          mtp.enorm.as<float>(), mtp.hnorm.as<float>(),
          d_eh_cat.as<float>(), n, H, rms_eps);
      mat_mul(mtp.eh_proj, d_eh_cat.as<float>(), d_mtp_x.as<float>() + static_cast<size_t>(off) * H, n);
    }

    // Helper to dispatch MTP MoE experts across full T (single CPU sweep for T=512!)
    std::vector<CpuExpertJob> cpu_dec;
    std::vector<CpuBatchExpertEntry> cpu_pf;
    std::vector<GpuExpertHitDesc> gpu_hits;
    std::vector<StreamExpJob> stream_jobs;
    std::vector<GpuExpertHitDesc> stream_hits;
    std::vector<int32_t> admit_cands;
    struct CpuPoolGuard {
      CpuMoePool* pool = nullptr;
      bool active = false;
      ~CpuPoolGuard() {
        if (active && pool) {
          try {
            pool->wait();
          } catch (...) {
          }
        }
      }
    };
    CpuPoolGuard cpu_guard{cpu_pool.get(), false};
    int n_gpu_hits = 0;
    const float* lat_dev_ptr = nullptr;

    auto dispatch_mtp_moe = [&](const float* d_src_h, const float* d_norm_w) {
      const int32_t* ids = nullptr;
      const float* ws = nullptr;
      const float* lat_host = nullptr;
      if (T <= kRoutePackMaxT) {
        add_rmsnorm_kernel<<<T, 256, 0, compute_stream>>>(
            d_src_h, nullptr, d_norm_w, d_tmp_h0.as<float>(), T, H, rms_eps);
        mat_mul(mtp.ffn_gate_inp, d_tmp_h0.as<float>(), d_router_logits.as<float>(), T);
        const size_t tk = static_cast<size_t>(T) * K;
        const size_t lat_off = ((tk * 2 + 7) / 8) * 8;
        int32_t* d_ids_p = d_route_pack.as<int32_t>();
        float* d_ws_p = reinterpret_cast<float*>(d_ids_p + tk);
        float* d_lat_p = d_route_pack.as<float>() + lat_off;
        moe_route_kernel<<<T, 256, 0, compute_stream>>>(
            d_router_logits.as<float>(), mtp.exp_probs_b.as<float>(),
            d_ids_p, d_ws_p, T, E, K, hp.router_bias_on_logits, hp.expert_weights_norm,
            static_cast<float>(hp.expert_weights_scale));
        mat_mul(mtp.ffn_latent_down, d_tmp_h0.as<float>(), d_lat_p, T);
        const size_t pack_bytes = (lat_off + static_cast<size_t>(T) * D) * sizeof(float);
        NC_CUDA_CHECK(cudaMemcpyAsync(h_route_pack.ptr, d_route_pack.ptr, pack_bytes,
                                      cudaMemcpyDeviceToHost, compute_stream));
        NC_CUDA_CHECK(cudaStreamSynchronize(compute_stream));
        ids = h_route_pack.as<int32_t>();
        ws = reinterpret_cast<const float*>(ids + tk);
        lat_host = h_route_pack.as<float>() + lat_off;
        lat_dev_ptr = d_lat_p;
      } else {
        for (int off = 0; off < T; off += sub_T) {
          const int n = std::min(sub_T, T - off);
          add_rmsnorm_kernel<<<n, 256, 0, compute_stream>>>(
              d_src_h + static_cast<size_t>(off) * H, nullptr, d_norm_w, d_tmp_h0.as<float>(), n, H, rms_eps);
          mat_mul(mtp.ffn_gate_inp, d_tmp_h0.as<float>(), d_router_logits.as<float>(), n);
          moe_route_kernel<<<n, 256, 0, compute_stream>>>(
              d_router_logits.as<float>(), mtp.exp_probs_b.as<float>(),
              d_topk_ids.as<int32_t>(), d_topk_w.as<float>(),
              n, E, K, hp.router_bias_on_logits, hp.expert_weights_norm,
              static_cast<float>(hp.expert_weights_scale));
          float* d_lat_s = d_latent_in.as<float>() + static_cast<size_t>(off) * D;
          mat_mul(mtp.ffn_latent_down, d_tmp_h0.as<float>(), d_lat_s, n);
          NC_CUDA_CHECK(cudaMemcpyAsync(h_topk_ids.as<int32_t>() + static_cast<size_t>(off) * K, d_topk_ids.ptr,
                                        static_cast<size_t>(n) * K * sizeof(int32_t),
                                        cudaMemcpyDeviceToHost, compute_stream));
          NC_CUDA_CHECK(cudaMemcpyAsync(h_topk_w.as<float>() + static_cast<size_t>(off) * K, d_topk_w.ptr,
                                        static_cast<size_t>(n) * K * sizeof(float),
                                        cudaMemcpyDeviceToHost, compute_stream));
          NC_CUDA_CHECK(cudaMemcpyAsync(h_latent_in.as<float>() + static_cast<size_t>(off) * D, d_lat_s,
                                        static_cast<size_t>(n) * D * sizeof(float),
                                        cudaMemcpyDeviceToHost, compute_stream));
        }
        NC_CUDA_CHECK(cudaStreamSynchronize(compute_stream));
        ids = h_topk_ids.as<int32_t>();
        ws = h_topk_w.as<float>();
        lat_host = h_latent_in.as<float>();
        lat_dev_ptr = d_latent_in.as<float>();
      }

      exp_cache.poll_pending();
      gpu_hits.clear();
      cpu_dec.clear();
      cpu_pf.clear();
      admit_cands.clear();
      for (int t = 0; t < T; ++t) {
        for (int k = 0; k < K; ++k) {
          const int32_t e = ids[t * K + k];
          const float w = ws[t * K + k];
          if (e < 0 || e >= E || !std::isfinite(w)) {
            fail("nemochonk mtp: invalid router output (expert={}, weight={})", e, w);
          }
          const int cslot = mtp.gpu_cacheable_exps ? exp_cache.lookup_and_bump(mtp.layer_id, e) : -1;
          if (cslot >= 0) {
            gpu_hits.push_back({cslot, t, w});
            a_expert_hits.fetch_add(1, std::memory_order_relaxed);
          } else {
            if (T == 1) cpu_dec.push_back({e, w});
            else cpu_pf.push_back({e, t, w});
            a_expert_misses.fetch_add(1, std::memory_order_relaxed);
            if (mtp.gpu_cacheable_exps && exp_cache.capacity > 0) admit_cands.push_back(e);
          }
        }
      }
      n_gpu_hits = static_cast<int>(gpu_hits.size());
      stream_jobs.clear();
      stream_hits.clear();
      if (T >= 32 && mtp.gpu_cacheable_exps && !cpu_pf.empty()) {
        split_missed_for_stream(mtp.host_exps, T, E, n_gpu_hits, cpu_pf, stream_jobs, stream_hits);
      }
      if (T == 1 && !cpu_dec.empty()) {
        cpu_pool->launch_decode(mtp.host_exps, lat_host,
                                cpu_dec.data(), static_cast<int>(cpu_dec.size()),
                                hp.relu_clamp, h_latent_cpu.as<float>());
        cpu_guard.active = true;
      } else if (T > 1 && !cpu_pf.empty()) {
        cpu_pool->launch_prefill(mtp.host_exps, lat_host, T,
                                 cpu_pf.data(), static_cast<int>(cpu_pf.size()),
                                 hp.relu_clamp, h_latent_cpu.as<float>());
        cpu_guard.active = true;
      }
    };

    // 2. Pre-attention shortcut MoE launch (overlaps CPU MoE with blk.40 MQA + shared expert!)
    if (mtp.has_pre_exp_norm) {
      dispatch_mtp_moe(d_mtp_x.as<float>(), mtp.ffn_pre_exp_norm.as<float>());
    }

    // 3. MQA + DSA on slot's MTP KV cache (sub_T slices -> d_mtp_res[T, H])
    for (int off = 0; off < T; off += sub_T) {
      const int n = std::min(sub_T, T - off);
      const int p_sub = mtp_pos0 + off;
      const float* x_sub = d_mtp_x.as<float>() + static_cast<size_t>(off) * H;
      add_rmsnorm_kernel<<<n, 256, 0, compute_stream>>>(
          x_sub, nullptr, mtp.attn_norm.as<float>(), d_tmp_h0.as<float>(), n, H, rms_eps);
      const bool qx_attn = (mtp.wq.kind == DevMatKind::PlanarQ8);
      if (qx_attn) prepare_qx(d_tmp_h0.as<float>(), n, H);
      mat_mul(mtp.wq, d_tmp_h0.as<float>(), d_mqa_q.as<float>(), n, false, qx_attn);
      mat_mul(mtp.wk, d_tmp_h0.as<float>(), d_mqa_k.as<float>(), n, false, qx_attn);
      mat_mul(mtp.wv, d_tmp_h0.as<float>(), d_mqa_v.as<float>(), n, false, qx_attn);
      mat_mul(mtp.idx_attn_k, d_tmp_h0.as<float>(), d_idx_k.as<float>(), n, false, qx_attn);
      layernorm_kernel<<<n, 256, 0, compute_stream>>>(
          d_idx_k.as<float>(), mtp.idx_k_norm.as<float>(), mtp.idx_k_norm_b.as<float>(),
          d_idx_k_ln.as<float>(), n, ix_d, norm_eps);

      const int n_app = std::max(n * n_kv * hd, n * ix_d);
      if (cfg.kv_fp32) {
        kv_append_kernel<float><<<(n_app + 255) / 256, 256, 0, compute_stream>>>(
            d_mqa_k.as<float>(), d_mqa_v.as<float>(), d_idx_k_ln.as<float>(),
            slot.mtp_k_cache.as<float>(), slot.mtp_v_cache.as<float>(), slot.mtp_idx_k_cache.as<float>(),
            p_sub, n, n_kv * hd, ix_d);
      } else {
        kv_append_kernel<__half><<<(n_app + 255) / 256, 256, 0, compute_stream>>>(
            d_mqa_k.as<float>(), d_mqa_v.as<float>(), d_idx_k_ln.as<float>(),
            slot.mtp_k_cache.as<__half>(), slot.mtp_v_cache.as<__half>(), slot.mtp_idx_k_cache.as<__half>(),
            p_sub, n, n_kv * hd, ix_d);
      }

      const int n_kv_max = p_sub + n;
      const int32_t* sel_ptr = nullptr;
      if (n_kv_max > top_k) {
        layernorm_kernel<<<n, 256, 0, compute_stream>>>(
            d_tmp_h0.as<float>(), mtp.idx_q_norm.as<float>(), mtp.idx_q_norm_b.as<float>(),
            d_idx_xnorm.as<float>(), n, H, norm_eps);
        mat_mul(mtp.idx_attn_q_b, d_idx_xnorm.as<float>(), d_idx_q.as<float>(), n);
        mat_mul(mtp.idx_proj, d_tmp_h0.as<float>(), d_idx_w.as<float>(), n);
        dim3 g_sc((n_kv_max + 3) / 4, n);
        if (cfg.kv_fp32) {
          dsa_score_kernel<float><<<g_sc, 128, 0, compute_stream>>>(
              d_idx_q.as<float>(), d_idx_w.as<float>(), slot.mtp_idx_k_cache.as<float>(),
              d_dsa_scores.as<float>(), p_sub, n, n_kv_max, ix_h, ix_d);
        } else {
          dsa_score_kernel<__half><<<g_sc, 128, 0, compute_stream>>>(
              d_idx_q.as<float>(), d_idx_w.as<float>(), slot.mtp_idx_k_cache.as<__half>(),
              d_dsa_scores.as<float>(), p_sub, n, n_kv_max, ix_h, ix_d);
        }
        run_dsa_select_gpu(p_sub, n, n_kv_max, top_k);
        sel_ptr = d_dsa_sel.as<int32_t>();
      }

      dim3 g_att(n_head, n);
      if (cfg.kv_fp32) {
        mqa_attn_kernel<float><<<g_att, 256, 0, compute_stream>>>(
            d_mqa_q.as<float>(), slot.mtp_k_cache.as<float>(), slot.mtp_v_cache.as<float>(),
            sel_ptr, d_mqa_out.as<float>(), p_sub, n, n_head, n_kv, hd, top_k);
      } else {
        mqa_attn_kernel<__half><<<g_att, 256, 0, compute_stream>>>(
            d_mqa_q.as<float>(), slot.mtp_k_cache.as<__half>(), slot.mtp_v_cache.as<__half>(),
            sel_ptr, d_mqa_out.as<float>(), p_sub, n, n_head, n_kv, hd, top_k);
      }
      mat_mul(mtp.wo, d_mqa_out.as<float>(), d_tmp_h1.as<float>(), n);
      vec_add_out_kernel<<<(n * H + 255) / 256, 256, 0, compute_stream>>>(
          x_sub, d_tmp_h1.as<float>(), d_mtp_res.as<float>() + static_cast<size_t>(off) * H,
          static_cast<size_t>(n) * H);
    }

    // 4. FFN Shared + Routed MoE
    if (!mtp.has_pre_exp_norm) {
      dispatch_mtp_moe(d_mtp_res.as<float>(), mtp.ffn_norm.as<float>());
    }
    for (int off = 0; off < T; off += sub_T) {
      const int n = std::min(sub_T, T - off);
      add_rmsnorm_kernel<<<n, 256, 0, compute_stream>>>(
          d_mtp_res.as<float>() + static_cast<size_t>(off) * H, nullptr, mtp.ffn_norm.as<float>(),
          d_tmp_h0.as<float>(), n, H, rms_eps);
      mat_mul(mtp.ffn_up_shexp, d_tmp_h0.as<float>(), d_shared_up.as<float>(), n);
      const size_t n_sh = static_cast<size_t>(n) * mtp.ffn_up_shexp.rows;
      clamp_relu_sqr_kernel<<<(n_sh + 255) / 256, 256, 0, compute_stream>>>(
          d_shared_up.as<float>(), n_sh, hp.relu_clamp);
      mat_mul(mtp.ffn_down_shexp, d_shared_up.as<float>(),
              d_ffn_out.as<float>() + static_cast<size_t>(off) * H, n);
    }

    if (n_gpu_hits > 0) {
      run_gpu_hits_batched(mtp.host_exps, gpu_hits, lat_dev_ptr, T, D);
    }
    int d2d_admits = 0;
    if (!stream_jobs.empty()) {
      d2d_admits = run_streamed_experts(mtp.layer_id, mtp.host_exps, stream_jobs, stream_hits, lat_dev_ptr, T, D,
                                        /*lat_gpu_ready=*/n_gpu_hits > 0, /*lat_q8_ready=*/n_gpu_hits > 0);
    }
    const bool has_gpu_routed = (n_gpu_hits > 0) || !stream_jobs.empty();
    const bool had_cpu = cpu_guard.active;
    if (cpu_guard.active) {
      cpu_guard.active = false;
      cpu_pool->wait();
    }

    // 5. Combine + Final MTP residual + shared_head_norm -> d_mtp_h_out[T, H] (sub_T slices)
    for (int off = 0; off < T; off += sub_T) {
      const int n = std::min(sub_T, T - off);
      if (had_cpu) {
        NC_CUDA_CHECK(cudaMemcpyAsync(d_latent_cpu.ptr, h_latent_cpu.as<float>() + static_cast<size_t>(off) * D,
                                      static_cast<size_t>(n) * D * sizeof(float),
                                      cudaMemcpyHostToDevice, compute_stream));
      }
      const float* lat_a = has_gpu_routed ? (d_latent_gpu.as<float>() + static_cast<size_t>(off) * D)
                                          : d_latent_cpu.as<float>();
      const float* lat_b = (has_gpu_routed && had_cpu) ? d_latent_cpu.as<float>() : nullptr;
      add_rmsnorm_kernel<<<n, 256, 0, compute_stream>>>(
          lat_a, lat_b, mtp.ffn_routed_norm.as<float>(), d_latent_norm.as<float>(), n, D, rms_eps);
      mat_mul(mtp.ffn_latent_up, d_latent_norm.as<float>(), d_tmp_h1.as<float>(), n);
      float* ffn_o = d_ffn_out.as<float>() + static_cast<size_t>(off) * H;
      vec_add_inplace_kernel<<<(n * H + 255) / 256, 256, 0, compute_stream>>>(
          ffn_o, d_tmp_h1.as<float>(), static_cast<size_t>(n) * H);
      add_rmsnorm_kernel<<<n, 256, 0, compute_stream>>>(
          d_mtp_res.as<float>() + static_cast<size_t>(off) * H, ffn_o, mtp.shared_head_norm.as<float>(),
          d_mtp_h_out.as<float>() + static_cast<size_t>(off) * H, n, H, rms_eps);
    }

    if (!admit_cands.empty() && d2d_admits == 0) {
      if (T <= 8) {
        if (exp_cache.maybe_admit_async(mtp.layer_id, admit_cands, mtp.host_exps, compute_stream, copy_stream)) {
          a_expert_admits.fetch_add(1, std::memory_order_relaxed);
        }
      } else {
        const int total_moe = std::max(1, n_moe_layers + (mtp.active ? 1 : 0));
        const int per_layer_share = std::max(1, (exp_cache.capacity + total_moe - 1) / total_moe);
        const int fill_cap = std::min(per_layer_share, std::max(1, T / 16));
        const int n_adm = exp_cache.admit_prefill_top(mtp.layer_id, admit_cands, fill_cap, mtp.host_exps, compute_stream, copy_stream);
        if (n_adm > 0) a_expert_admits.fetch_add(static_cast<uint64_t>(n_adm), std::memory_order_relaxed);
      }
    }

    // 6. Optional draft token projection via shared d_output (T == 1)
    if (draft_tok_out) {
      if (!st.output_on_host) {
        mat_mul(d_output, d_mtp_h_out.as<float>(), d_logits.as<float>(), 1);
        run_gpu_argmax(d_logits.as<float>(), 1, draft_tok_out, draft_prob_out);
      } else {
        std::vector<float> head_h(static_cast<size_t>(H));
        std::vector<float> z(static_cast<size_t>(hp.n_vocab));
        NC_CUDA_CHECK(cudaMemcpyAsync(head_h.data(), d_mtp_h_out.ptr, static_cast<size_t>(H) * sizeof(float),
                                      cudaMemcpyDeviceToHost, compute_stream));
        NC_CUDA_CHECK(cudaStreamSynchronize(compute_stream));
        cpu_pool->gemv(output_host.data, output_host.type, hp.n_vocab, H, output_host.row_bytes,
                       head_h.data(), z.data());
        int32_t best = 0;
        float bv = -std::numeric_limits<float>::infinity();
        for (int32_t i = 0; i < hp.n_vocab; ++i) {
          if (z[static_cast<size_t>(i)] > bv) {
            bv = z[static_cast<size_t>(i)];
            best = i;
          }
        }
        *draft_tok_out = best;
        if (draft_prob_out) {
          double den = 0.0;
          for (int32_t i = 0; i < hp.n_vocab; ++i) den += std::exp(static_cast<double>(z[static_cast<size_t>(i)] - bv));
          *draft_prob_out = den > 0.0 ? static_cast<float>(1.0 / den) : 0.0f;
        }
      }
    }
  }

  void run_chunk(int slot_id, const int32_t* tokens, int T, bool want_logits, std::vector<float>* logits_out,
                 int32_t* argmax_ids_out = nullptr, bool verify_mode = false) {
    NC_CUDA_CHECK(cudaSetDevice(cfg.device));
    auto& slot = slots.at(static_cast<size_t>(slot_id));
    if (!slot.open) fail("nemochonk engine: slot {} is not open", slot_id);
    if (slot.pos + T > cfg.max_context) {
      fail("nemochonk engine: context overflow ({} + {} > {})", slot.pos, T, cfg.max_context);
    }

    const int H = hp.n_embd;
    const int S = hp.hc_count;
    const int ssm_h = hp.ssm_group;
    const int ssm_d = hp.ssm_state;
    const int ssm_vd = hp.ssm_inner / ssm_h;
    const int ssm_r = hp.ssm_householder_count;
    const int q_dim = ssm_h * ssm_d;
    const int k_dim = ssm_h * ssm_d * ssm_r;
    const int v_dim = ssm_h * ssm_vd * ssm_r;
    const int channels = q_dim + k_dim + v_dim;
    const int n_head = hp.n_head;
    const int n_kv = hp.n_head_kv;
    const int hd = hp.key_length;
    const int ix_h = hp.indexer_heads;
    const int ix_d = hp.indexer_key_length;
    const int top_k = hp.indexer_top_k;
    const int E = hp.n_expert;
    const int K = hp.n_expert_used;
    const int D = hp.moe_latent_size;
    const float rms_eps = static_cast<float>(hp.rms_eps);
    const float norm_eps = static_cast<float>(hp.norm_eps);
    const int pos0 = slot.pos;

    const bool P = profile_enabled && ((T == 1) || (!verify_mode && T > 1));
    ProfAcc& prof = (T == 1) ? prof_dec : prof_pf;
    using Clk = std::chrono::steady_clock;
    auto ms_diff = [](Clk::time_point a, Clk::time_point b) -> double {
      return std::chrono::duration<double, std::milli>(b - a).count();
    };
    const auto t_chunk0 = P ? Clk::now() : Clk::time_point{};

    // 1. Gather embeddings on host RAM -> sub_T H2D -> broadcast to S streams
    float* emb_dst = h_emb.as<float>();
    for (int t = 0; t < T; ++t) {
      const int32_t tok = tokens[t];
      if (tok < 0 || tok >= hp.n_vocab) fail("nemochonk engine: token {} out of range [0..{})", tok, hp.n_vocab);
      quant::dequant_row(token_embd_host.type,
                         token_embd_host.data + static_cast<size_t>(tok) * token_embd_host.row_bytes,
                         emb_dst + static_cast<size_t>(t) * H, H);
    }
    for (int off = 0; off < T; off += sub_T) {
      const int n = std::min(sub_T, T - off);
      NC_CUDA_CHECK(cudaMemcpyAsync(d_tmp_h0.ptr, emb_dst + static_cast<size_t>(off) * H,
                                    static_cast<size_t>(n) * H * sizeof(float),
                                    cudaMemcpyHostToDevice, compute_stream));
      embed_to_streams_kernel<<<(n * H + 255) / 256, 256, 0, compute_stream>>>(
          d_tmp_h0.as<float>(), d_streams.as<float>() + static_cast<size_t>(off) * S * H, n, S, H);
    }
    if (P) {
      NC_CUDA_CHECK(cudaStreamSynchronize(compute_stream));
      prof.emb_ms += ms_diff(t_chunk0, Clk::now());
    }

    std::vector<CpuExpertJob> cpu_decode_jobs;
    std::vector<CpuBatchExpertEntry> cpu_prefill_entries;
    std::vector<GpuExpertHitDesc> gpu_hits_vec;
    std::vector<StreamExpJob> stream_jobs;
    std::vector<GpuExpertHitDesc> stream_hits;
    std::vector<int32_t> admit_candidates;

    // 2. Layer loop
    for (int l = 0; l < hp.n_layer; ++l) {
      auto& L = layers[static_cast<size_t>(l)];
      const auto t_l0 = P ? Clk::now() : Clk::time_point{};
      Clk::time_point t_cpu_launch{};

      // ---- shortcut_moe_pos1: route full T in sub_T slices -> launch CPU missed experts ONCE BEFORE attention/GDP! ----
      struct CpuPoolGuard {
        CpuMoePool* pool = nullptr;
        bool active = false;
        ~CpuPoolGuard() {
          if (active && pool) {
            try {
              pool->wait();
            } catch (...) {
            }
          }
        }
      };
      CpuPoolGuard cpu_guard{cpu_pool.get(), false};
      int n_gpu_hits = 0;
      const float* lat_dev_ptr = nullptr;
      admit_candidates.clear();
      if (L.has_moe) {
        const int32_t* ids = nullptr;
        const float* ws = nullptr;
        const float* lat_host = nullptr;

        if (T <= kRoutePackMaxT) {
          hc_read_rmsnorm_kernel<<<T, 256, 0, compute_stream>>>(
              d_streams.as<float>(), L.hc_moe_read.as<float>(), L.ffn_pre_exp_norm.as<float>(),
              d_tmp_h0.as<float>(), T, S, H, rms_eps);
          mat_mul(L.ffn_gate_inp, d_tmp_h0.as<float>(), d_router_logits.as<float>(), T);
          const size_t tk = static_cast<size_t>(T) * K;
          const size_t lat_off = ((tk * 2 + 7) / 8) * 8;
          int32_t* d_ids_p = d_route_pack.as<int32_t>();
          float* d_ws_p = reinterpret_cast<float*>(d_ids_p + tk);
          float* d_lat_p = d_route_pack.as<float>() + lat_off;
          moe_route_kernel<<<T, 256, 0, compute_stream>>>(
              d_router_logits.as<float>(), L.exp_probs_b.as<float>(),
              d_ids_p, d_ws_p,
              T, E, K, hp.router_bias_on_logits, hp.expert_weights_norm,
              static_cast<float>(hp.expert_weights_scale));
          mat_mul(L.ffn_latent_down, d_tmp_h0.as<float>(), d_lat_p, T);
          const size_t pack_bytes = (lat_off + static_cast<size_t>(T) * D) * sizeof(float);
          NC_CUDA_CHECK(cudaMemcpyAsync(h_route_pack.ptr, d_route_pack.ptr, pack_bytes,
                                        cudaMemcpyDeviceToHost, compute_stream));
          NC_CUDA_CHECK(cudaStreamSynchronize(compute_stream));
          ids = h_route_pack.as<int32_t>();
          ws = reinterpret_cast<const float*>(ids + tk);
          lat_host = h_route_pack.as<float>() + lat_off;
          lat_dev_ptr = d_lat_p;
        } else {
          for (int off = 0; off < T; off += sub_T) {
            const int n = std::min(sub_T, T - off);
            hc_read_rmsnorm_kernel<<<n, 256, 0, compute_stream>>>(
                d_streams.as<float>() + static_cast<size_t>(off) * S * H,
                L.hc_moe_read.as<float>(), L.ffn_pre_exp_norm.as<float>(),
                d_tmp_h0.as<float>(), n, S, H, rms_eps);
            mat_mul(L.ffn_gate_inp, d_tmp_h0.as<float>(), d_router_logits.as<float>(), n);
            moe_route_kernel<<<n, 256, 0, compute_stream>>>(
                d_router_logits.as<float>(), L.exp_probs_b.as<float>(),
                d_topk_ids.as<int32_t>(), d_topk_w.as<float>(),
                n, E, K, hp.router_bias_on_logits, hp.expert_weights_norm,
                static_cast<float>(hp.expert_weights_scale));
            float* d_lat_s = d_latent_in.as<float>() + static_cast<size_t>(off) * D;
            mat_mul(L.ffn_latent_down, d_tmp_h0.as<float>(), d_lat_s, n);
            NC_CUDA_CHECK(cudaMemcpyAsync(h_topk_ids.as<int32_t>() + static_cast<size_t>(off) * K, d_topk_ids.ptr,
                                          static_cast<size_t>(n) * K * sizeof(int32_t),
                                          cudaMemcpyDeviceToHost, compute_stream));
            NC_CUDA_CHECK(cudaMemcpyAsync(h_topk_w.as<float>() + static_cast<size_t>(off) * K, d_topk_w.ptr,
                                          static_cast<size_t>(n) * K * sizeof(float),
                                          cudaMemcpyDeviceToHost, compute_stream));
            NC_CUDA_CHECK(cudaMemcpyAsync(h_latent_in.as<float>() + static_cast<size_t>(off) * D, d_lat_s,
                                          static_cast<size_t>(n) * D * sizeof(float),
                                          cudaMemcpyDeviceToHost, compute_stream));
          }
          NC_CUDA_CHECK(cudaStreamSynchronize(compute_stream));
          ids = h_topk_ids.as<int32_t>();
          ws = h_topk_w.as<float>();
          lat_host = h_latent_in.as<float>();
          lat_dev_ptr = d_latent_in.as<float>();
        }
        const auto t_rs = P ? Clk::now() : Clk::time_point{};
        if (P) prof.router_sync_ms += ms_diff(t_l0, t_rs);

        exp_cache.poll_pending();
        gpu_hits_vec.clear();
        cpu_decode_jobs.clear();
        cpu_prefill_entries.clear();

        for (int t = 0; t < T; ++t) {
          for (int k = 0; k < K; ++k) {
            const int32_t e = ids[t * K + k];
            const float w = ws[t * K + k];
            if (e < 0 || e >= E || !std::isfinite(w)) {
              fail("nemochonk engine: invalid router output at layer {} (expert={}, weight={})", l, e, w);
            }
            const int cslot = L.gpu_cacheable_exps ? exp_cache.lookup_and_bump(l, e) : -1;
            if (cslot >= 0) {
              gpu_hits_vec.push_back({cslot, t, w});
              a_expert_hits.fetch_add(1, std::memory_order_relaxed);
            } else {
              if (T == 1) cpu_decode_jobs.push_back({e, w});
              else cpu_prefill_entries.push_back({e, t, w});
              a_expert_misses.fetch_add(1, std::memory_order_relaxed);
              if (L.gpu_cacheable_exps && exp_cache.capacity > 0) admit_candidates.push_back(e);
            }
          }
        }
        n_gpu_hits = static_cast<int>(gpu_hits_vec.size());
        stream_jobs.clear();
        stream_hits.clear();
        if (!verify_mode && T >= 32 && L.gpu_cacheable_exps && !cpu_prefill_entries.empty()) {
          split_missed_for_stream(L.host_exps, T, E, n_gpu_hits, cpu_prefill_entries, stream_jobs, stream_hits);
        }
        if (T == 1 && !cpu_decode_jobs.empty()) {
          cpu_pool->launch_decode(L.host_exps, lat_host,
                                  cpu_decode_jobs.data(), static_cast<int>(cpu_decode_jobs.size()),
                                  hp.relu_clamp, h_latent_cpu.as<float>());
          cpu_guard.active = true;
        } else if (T > 1 && !cpu_prefill_entries.empty()) {
          cpu_pool->launch_prefill(L.host_exps, lat_host, T,
                                   cpu_prefill_entries.data(), static_cast<int>(cpu_prefill_entries.size()),
                                   hp.relu_clamp, h_latent_cpu.as<float>());
          cpu_guard.active = true;
        }
        if (P) {
          t_cpu_launch = Clk::now();
          prof.lookup_launch_ms += ms_diff(t_rs, t_cpu_launch);
          NC_CUDA_CHECK(cudaEventRecord(ev_a, compute_stream));
        }
      }

      // ---- Attention / GDP on GPU in sub_T slices (runs CONCURRENTLY with CPU MoE workers!) ----
      for (int off = 0; off < T; off += sub_T) {
        const int n = std::min(sub_T, T - off);
        float* st_sub = d_streams.as<float>() + static_cast<size_t>(off) * S * H;
        hc_read_rmsnorm_kernel<<<n, 256, 0, compute_stream>>>(
            st_sub, L.hc_attn_read.as<float>(), L.attn_norm.as<float>(),
            d_tmp_h0.as<float>(), n, S, H, rms_eps);
        if (!L.is_mqa) {
          const bool qx_attn = (L.wq.kind == DevMatKind::PlanarQ8);
          if (qx_attn) prepare_qx(d_tmp_h0.as<float>(), n, H);
          mat_mul(L.wq, d_tmp_h0.as<float>(), d_gdp_q.as<float>(), n, false, qx_attn);
          mat_mul(L.wk, d_tmp_h0.as<float>(), d_gdp_k.as<float>(), n, false, qx_attn);
          mat_mul(L.wv, d_tmp_h0.as<float>(), d_gdp_v.as<float>(), n, false, qx_attn);
          mat_mul(L.ssm_alpha, d_tmp_h0.as<float>(), d_gdp_alpha.as<float>(), n, false, qx_attn);
          mat_mul(L.ssm_beta, d_tmp_h0.as<float>(), d_gdp_beta.as<float>(), n, false, qx_attn);
          mat_mul(L.wg, d_tmp_h0.as<float>(), d_gdp_gate.as<float>(), n, false, qx_attn);

          const bool do_ckpt = verify_mode && (T > 1) && mtp.active;
          const size_t gi = static_cast<size_t>(L.gdp_idx);
          const size_t conv_stride = static_cast<size_t>(hp.ssm_conv_kernel - 1) * channels;
          const size_t gdp_stride = static_cast<size_t>(ssm_h) * ssm_vd * ssm_d;

          launch_gdp_conv_silu(
              d_gdp_q.as<float>(), d_gdp_k.as<float>(), d_gdp_v.as<float>(),
              L.ssm_conv1d.as<float>(), slot.conv_state[gi].as<float>(),
              d_gdp_qm.as<float>(), d_gdp_km.as<float>(), d_gdp_vm.as<float>(),
              n, q_dim, k_dim, v_dim, hp.ssm_conv_kernel,
              do_ckpt ? ckpt_conv[gi].as<float>() : nullptr, conv_stride, compute_stream);

          gdp_l2norm_kernel<<<n * (ssm_h + ssm_r * ssm_h), 32, 0, compute_stream>>>(
              d_gdp_qm.as<float>(), d_gdp_km.as<float>(), n, ssm_h, ssm_r * ssm_h, ssm_d);

          const int blocks_per_h = (ssm_vd + 3) / 4;
          gdp_recurrence_gate_128_kernel<<<ssm_h * blocks_per_h, 128, 0, compute_stream>>>(
              d_gdp_qm.as<float>(), d_gdp_km.as<float>(), d_gdp_vm.as<float>(),
              d_gdp_alpha.as<float>(), d_gdp_beta.as<float>(), d_gdp_gate.as<float>(),
              L.ssm_a.as<float>(), L.ssm_dt_b.as<float>(),
              slot.gdp_state[gi].as<float>(),
              d_gdp_out.as<float>(), n, ssm_h, ssm_vd, ssm_r, hp.ssm_decay_min,
              do_ckpt ? ckpt_gdp[gi].as<float>() : nullptr, gdp_stride);

          gdp_rmsnorm_kernel<<<n * ssm_h, 32, 0, compute_stream>>>(
              d_gdp_out.as<float>(), L.ssm_norm.as<float>(), n, ssm_h, ssm_vd, rms_eps);

          mat_mul(L.wo, d_gdp_out.as<float>(), d_tmp_h1.as<float>(), n);
        } else {
          const size_t mi = static_cast<size_t>(L.mqa_idx);
          const int p_sub = pos0 + off;
          const bool qx_attn = (L.wq.kind == DevMatKind::PlanarQ8);
          if (qx_attn) prepare_qx(d_tmp_h0.as<float>(), n, H);
          mat_mul(L.wq, d_tmp_h0.as<float>(), d_mqa_q.as<float>(), n, false, qx_attn);
          mat_mul(L.wk, d_tmp_h0.as<float>(), d_mqa_k.as<float>(), n, false, qx_attn);
          mat_mul(L.wv, d_tmp_h0.as<float>(), d_mqa_v.as<float>(), n, false, qx_attn);

          // Indexer K update
          mat_mul(L.idx_attn_k, d_tmp_h0.as<float>(), d_idx_k.as<float>(), n, false, qx_attn);
          layernorm_kernel<<<n, 256, 0, compute_stream>>>(
              d_idx_k.as<float>(), L.idx_k_norm.as<float>(), L.idx_k_norm_b.as<float>(),
              d_idx_k_ln.as<float>(), n, ix_d, norm_eps);

          const int n_app = std::max(n * n_kv * hd, n * ix_d);
          if (cfg.kv_fp32) {
            kv_append_kernel<float><<<(n_app + 255) / 256, 256, 0, compute_stream>>>(
                d_mqa_k.as<float>(), d_mqa_v.as<float>(), d_idx_k_ln.as<float>(),
                slot.k_cache[mi].as<float>(), slot.v_cache[mi].as<float>(), slot.idx_k_cache[mi].as<float>(),
                p_sub, n, n_kv * hd, ix_d);
          } else {
            kv_append_kernel<__half><<<(n_app + 255) / 256, 256, 0, compute_stream>>>(
                d_mqa_k.as<float>(), d_mqa_v.as<float>(), d_idx_k_ln.as<float>(),
                slot.k_cache[mi].as<__half>(), slot.v_cache[mi].as<__half>(), slot.idx_k_cache[mi].as<__half>(),
                p_sub, n, n_kv * hd, ix_d);
          }

          const int n_kv_max = p_sub + n;
          const int32_t* sel_ptr = nullptr;
          if (n_kv_max > top_k) {
            layernorm_kernel<<<n, 256, 0, compute_stream>>>(
                d_tmp_h0.as<float>(), L.idx_q_norm.as<float>(), L.idx_q_norm_b.as<float>(),
                d_idx_xnorm.as<float>(), n, H, norm_eps);
            mat_mul(L.idx_attn_q_b, d_idx_xnorm.as<float>(), d_idx_q.as<float>(), n);
            mat_mul(L.idx_proj, d_tmp_h0.as<float>(), d_idx_w.as<float>(), n);

            dim3 g_sc((n_kv_max + 3) / 4, n);
            if (cfg.kv_fp32) {
              dsa_score_kernel<float><<<g_sc, 128, 0, compute_stream>>>(
                  d_idx_q.as<float>(), d_idx_w.as<float>(), slot.idx_k_cache[mi].as<float>(),
                  d_dsa_scores.as<float>(), p_sub, n, n_kv_max, ix_h, ix_d);
            } else {
              dsa_score_kernel<__half><<<g_sc, 128, 0, compute_stream>>>(
                  d_idx_q.as<float>(), d_idx_w.as<float>(), slot.idx_k_cache[mi].as<__half>(),
                  d_dsa_scores.as<float>(), p_sub, n, n_kv_max, ix_h, ix_d);
            }
            run_dsa_select_gpu(p_sub, n, n_kv_max, top_k);
            sel_ptr = d_dsa_sel.as<int32_t>();
          }

          dim3 g_att(n_head, n);
          if (cfg.kv_fp32) {
            mqa_attn_kernel<float><<<g_att, 256, 0, compute_stream>>>(
                d_mqa_q.as<float>(), slot.k_cache[mi].as<float>(), slot.v_cache[mi].as<float>(),
                sel_ptr, d_mqa_out.as<float>(), p_sub, n, n_head, n_kv, hd, top_k);
          } else {
            mqa_attn_kernel<__half><<<g_att, 256, 0, compute_stream>>>(
                d_mqa_q.as<float>(), slot.k_cache[mi].as<__half>(), slot.v_cache[mi].as<__half>(),
                sel_ptr, d_mqa_out.as<float>(), p_sub, n, n_head, n_kv, hd, top_k);
          }
          mat_mul(L.wo, d_mqa_out.as<float>(), d_tmp_h1.as<float>(), n);
        }

        launch_hc_write_mix(
            st_sub, L.hc_attn_mix.as<float>(), L.hc_attn_write.as<float>(),
            d_tmp_h1.as<float>(), n, S, H, compute_stream);
      }

      // ---- FFN (Dense or Latent Shortcut MoE) ----
      if (L.has_dense_ffn) {
        for (int off = 0; off < T; off += sub_T) {
          const int n = std::min(sub_T, T - off);
          float* st_sub = d_streams.as<float>() + static_cast<size_t>(off) * S * H;
          hc_read_rmsnorm_kernel<<<n, 256, 0, compute_stream>>>(
              st_sub, L.hc_ffn_read.as<float>(), L.ffn_norm.as<float>(),
              d_tmp_h0.as<float>(), n, S, H, rms_eps);
          mat_mul(L.ffn_up, d_tmp_h0.as<float>(), d_shared_up.as<float>(), n);
          const size_t n_up = static_cast<size_t>(n) * L.ffn_up.rows;
          clamp_relu_sqr_kernel<<<(n_up + 255) / 256, 256, 0, compute_stream>>>(
              d_shared_up.as<float>(), n_up, hp.relu_clamp);
          mat_mul(L.ffn_down, d_shared_up.as<float>(), d_tmp_h1.as<float>(), n);
          launch_hc_write_mix(
              st_sub, L.hc_ffn_mix.as<float>(), L.hc_ffn_write.as<float>(),
              d_tmp_h1.as<float>(), n, S, H, compute_stream);
        }
        if (P) {
          NC_CUDA_CHECK(cudaStreamSynchronize(compute_stream));
          prof.dense_ffn_ms += ms_diff(t_l0, Clk::now());
        }
      } else if (L.has_moe) {
        // Shared expert on GPU in sub_T slices (STILL overlapping with CPU MoE workers!)
        for (int off = 0; off < T; off += sub_T) {
          const int n = std::min(sub_T, T - off);
          hc_read_rmsnorm_kernel<<<n, 256, 0, compute_stream>>>(
              d_streams.as<float>() + static_cast<size_t>(off) * S * H,
              L.hc_ffn_read.as<float>(), L.ffn_norm.as<float>(),
              d_tmp_h0.as<float>(), n, S, H, rms_eps);
          mat_mul(L.ffn_up_shexp, d_tmp_h0.as<float>(), d_shared_up.as<float>(), n);
          const size_t n_sh = static_cast<size_t>(n) * L.ffn_up_shexp.rows;
          clamp_relu_sqr_kernel<<<(n_sh + 255) / 256, 256, 0, compute_stream>>>(
              d_shared_up.as<float>(), n_sh, hp.relu_clamp);
          mat_mul(L.ffn_down_shexp, d_shared_up.as<float>(),
                  d_ffn_out.as<float>() + static_cast<size_t>(off) * H, n);
        }

        // GPU VRAM-hit experts + Hybrid PCIe Gen4 streamed missed experts (overlapping with CPU light experts!)
        if (P) NC_CUDA_CHECK(cudaEventRecord(ev_h0, compute_stream));
        if (n_gpu_hits > 0) {
          run_gpu_hits_batched(L.host_exps, gpu_hits_vec, lat_dev_ptr, T, D);
        }
        int d2d_admits = 0;
        if (!stream_jobs.empty()) {
          d2d_admits = run_streamed_experts(l, L.host_exps, stream_jobs, stream_hits, lat_dev_ptr, T, D,
                                            /*lat_gpu_ready=*/n_gpu_hits > 0, /*lat_q8_ready=*/n_gpu_hits > 0);
        }
        const bool has_gpu_routed = (n_gpu_hits > 0) || !stream_jobs.empty();

        // Join CPU missed experts and combine on GPU in sub_T slices
        if (P) NC_CUDA_CHECK(cudaEventRecord(ev_b, compute_stream));
        const auto t_cw0 = P ? Clk::now() : Clk::time_point{};
        const bool had_cpu = cpu_guard.active;
        if (cpu_guard.active) {
          cpu_guard.active = false;
          cpu_pool->wait();
          if (P) {
            const auto t_cw1 = Clk::now();
            prof.cpu_wait_ms += ms_diff(t_cw0, t_cw1);
            prof.cpu_moe_ms += ms_diff(t_cpu_launch, t_cw1);
          }
        }

        for (int off = 0; off < T; off += sub_T) {
          const int n = std::min(sub_T, T - off);
          if (had_cpu) {
            NC_CUDA_CHECK(cudaMemcpyAsync(d_latent_cpu.ptr, h_latent_cpu.as<float>() + static_cast<size_t>(off) * D,
                                          static_cast<size_t>(n) * D * sizeof(float),
                                          cudaMemcpyHostToDevice, compute_stream));
          }
          const float* lat_a = has_gpu_routed ? (d_latent_gpu.as<float>() + static_cast<size_t>(off) * D)
                                              : d_latent_cpu.as<float>();
          const float* lat_b = (has_gpu_routed && had_cpu) ? d_latent_cpu.as<float>() : nullptr;
          add_rmsnorm_kernel<<<n, 256, 0, compute_stream>>>(
              lat_a, lat_b, L.ffn_routed_norm.as<float>(), d_latent_norm.as<float>(), n, D, rms_eps);
          mat_mul(L.ffn_latent_up, d_latent_norm.as<float>(), d_tmp_h1.as<float>(), n);
          float* ffn_o = d_ffn_out.as<float>() + static_cast<size_t>(off) * H;
          vec_add_inplace_kernel<<<(n * H + 255) / 256, 256, 0, compute_stream>>>(
              ffn_o, d_tmp_h1.as<float>(), static_cast<size_t>(n) * H);
          launch_hc_write_mix(
              d_streams.as<float>() + static_cast<size_t>(off) * S * H,
              L.hc_ffn_mix.as<float>(), L.hc_ffn_write.as<float>(),
              ffn_o, n, S, H, compute_stream);
        }
        if (P) {
          NC_CUDA_CHECK(cudaEventRecord(ev_c, compute_stream));
          NC_CUDA_CHECK(cudaEventSynchronize(ev_c));
          float gpu_ov = 0.0f, gpu_ht = 0.0f, gpu_cb = 0.0f;
          cudaEventElapsedTime(&gpu_ov, ev_a, ev_b);
          cudaEventElapsedTime(&gpu_ht, ev_h0, ev_b);
          cudaEventElapsedTime(&gpu_cb, ev_b, ev_c);
          prof.gpu_overlap_ms += gpu_ov;
          prof.gpu_hits_ms += gpu_ht;
          prof.combine_ms += gpu_cb;
        }

        // Exact-LFU admission into VRAM hot-expert cache: zero-stall async ring!
        if (!admit_candidates.empty() && d2d_admits == 0) {
          const auto t_ad0 = P ? Clk::now() : Clk::time_point{};
          if (T <= 8 || verify_mode) {
            if (exp_cache.maybe_admit_async(l, admit_candidates, L.host_exps, compute_stream, copy_stream)) {
              a_expert_admits.fetch_add(1, std::memory_order_relaxed);
            }
          } else {
            const int total_moe = std::max(1, n_moe_layers + (mtp.active ? 1 : 0));
            const int per_layer_share = std::max(1, (exp_cache.capacity + total_moe - 1) / total_moe);
            const int fill_cap = std::min(per_layer_share, std::max(1, T / 16));
            const int n_adm = exp_cache.admit_prefill_top(l, admit_candidates, fill_cap, L.host_exps, compute_stream, copy_stream);
            if (n_adm > 0) a_expert_admits.fetch_add(static_cast<uint64_t>(n_adm), std::memory_order_relaxed);
          }
          if (P) prof.admit_ms += ms_diff(t_ad0, Clk::now());
        }
      } else if (P) {
        NC_CUDA_CHECK(cudaStreamSynchronize(compute_stream));
        prof.dense_ffn_ms += ms_diff(t_l0, Clk::now());
      }
    }

    slot.pos += T;

    // 3. Final Head + MTP catch-up + Logits / Argmax
    const auto t_hd0 = P ? Clk::now() : Clk::time_point{};
    if (verify_mode) {
      // Speculative verify: compute h_tgt[0..T-1] into d_verify_h and project ALL T rows at once!
      hc_read_rmsnorm_kernel<<<T, 256, 0, compute_stream>>>(
          d_streams.as<float>(), d_hc_head_read.as<float>(), d_output_norm.as<float>(),
          d_verify_h.as<float>(), T, S, H, rms_eps);
      if (!st.output_on_host) {
        mat_mul(d_output, d_verify_h.as<float>(), d_logits.as<float>(), T);
        if (argmax_ids_out) {
          run_gpu_argmax(d_logits.as<float>(), T, argmax_ids_out, nullptr);
        } else if (want_logits && logits_out) {
          const size_t n_floats = static_cast<size_t>(T) * static_cast<size_t>(hp.n_vocab);
          logits_out->resize(n_floats);
          NC_CUDA_CHECK(cudaMemcpyAsync(h_logits.ptr, d_logits.ptr, n_floats * sizeof(float),
                                        cudaMemcpyDeviceToHost, compute_stream));
          NC_CUDA_CHECK(cudaStreamSynchronize(compute_stream));
          std::memcpy(logits_out->data(), h_logits.ptr, n_floats * sizeof(float));
        } else {
          NC_CUDA_CHECK(cudaStreamSynchronize(compute_stream));
        }
      } else {
        std::vector<float> head_h(static_cast<size_t>(T) * H);
        NC_CUDA_CHECK(cudaMemcpyAsync(head_h.data(), d_verify_h.ptr, head_h.size() * sizeof(float),
                                      cudaMemcpyDeviceToHost, compute_stream));
        NC_CUDA_CHECK(cudaStreamSynchronize(compute_stream));
        std::vector<float> all_z(static_cast<size_t>(T) * hp.n_vocab);
        for (int t = 0; t < T; ++t) {
          cpu_pool->gemv(output_host.data, output_host.type, hp.n_vocab, H, output_host.row_bytes,
                         head_h.data() + static_cast<size_t>(t) * H,
                         all_z.data() + static_cast<size_t>(t) * hp.n_vocab);
        }
        if (argmax_ids_out) {
          for (int t = 0; t < T; ++t) {
            const float* zr = all_z.data() + static_cast<size_t>(t) * hp.n_vocab;
            int32_t best = 0;
            float bv = -std::numeric_limits<float>::infinity();
            for (int32_t i = 0; i < hp.n_vocab; ++i) {
              if (zr[i] > bv) {
                bv = zr[i];
                best = i;
              }
            }
            argmax_ids_out[t] = best;
          }
        } else if (want_logits && logits_out) {
          *logits_out = std::move(all_z);
        }
      }
    } else {
      const float* head_in_ptr = nullptr;
      if (mtp.active) {
        // Compute all T h_tgt rows into d_ffn_out (disjoint from d_streams!), then shift into d_mtp_h_in (d_streams slice 0)!
        hc_read_rmsnorm_kernel<<<T, 256, 0, compute_stream>>>(
            d_streams.as<float>(), d_hc_head_read.as<float>(), d_output_norm.as<float>(),
            d_ffn_out.as<float>(), T, S, H, rms_eps);
        NC_CUDA_CHECK(cudaMemcpyAsync(d_mtp_h_in.ptr, slot.pending_h.ptr,
                                      static_cast<size_t>(H) * sizeof(float),
                                      cudaMemcpyDeviceToDevice, compute_stream));
        if (T > 1) {
          NC_CUDA_CHECK(cudaMemcpyAsync(d_mtp_h_in.as<float>() + H, d_ffn_out.ptr,
                                        static_cast<size_t>(T - 1) * H * sizeof(float),
                                        cudaMemcpyDeviceToDevice, compute_stream));
        }
        NC_CUDA_CHECK(cudaMemcpyAsync(slot.pending_h.ptr,
                                      d_ffn_out.as<float>() + static_cast<size_t>(T - 1) * H,
                                      static_cast<size_t>(H) * sizeof(float),
                                      cudaMemcpyDeviceToDevice, compute_stream));
        const auto t_mtp0 = P ? Clk::now() : Clk::time_point{};
        run_mtp_chunk(slot, tokens, d_mtp_h_in.as<float>(), pos0, T, nullptr, nullptr);
        if (P) {
          NC_CUDA_CHECK(cudaStreamSynchronize(compute_stream));
          prof.mtp_ms += ms_diff(t_mtp0, Clk::now());
        }
        slot.mtp_pos = pos0 + T;
        head_in_ptr = slot.pending_h.as<float>();
      } else if (want_logits || argmax_ids_out) {
        const float* last_streams = d_streams.as<float>() + static_cast<size_t>(T - 1) * S * H;
        hc_read_rmsnorm_kernel<<<1, 256, 0, compute_stream>>>(
            last_streams, d_hc_head_read.as<float>(), d_output_norm.as<float>(),
            d_tmp_h0.as<float>(), 1, S, H, rms_eps);
        head_in_ptr = d_tmp_h0.as<float>();
      }

      if (argmax_ids_out) {
        if (!st.output_on_host) {
          mat_mul(d_output, head_in_ptr, d_logits.as<float>(), 1);
          run_gpu_argmax(d_logits.as<float>(), 1, argmax_ids_out, nullptr);
        } else {
          std::vector<float> head_h(static_cast<size_t>(H));
          std::vector<float> z(static_cast<size_t>(hp.n_vocab));
          NC_CUDA_CHECK(cudaMemcpyAsync(head_h.data(), head_in_ptr, static_cast<size_t>(H) * sizeof(float),
                                        cudaMemcpyDeviceToHost, compute_stream));
          NC_CUDA_CHECK(cudaStreamSynchronize(compute_stream));
          cpu_pool->gemv(output_host.data, output_host.type, hp.n_vocab, H, output_host.row_bytes,
                         head_h.data(), z.data());
          int32_t best = 0;
          float bv = -std::numeric_limits<float>::infinity();
          for (int32_t i = 0; i < hp.n_vocab; ++i) {
            if (z[static_cast<size_t>(i)] > bv) {
              bv = z[static_cast<size_t>(i)];
              best = i;
            }
          }
          *argmax_ids_out = best;
        }
      } else if (want_logits && logits_out) {
        logits_out->resize(static_cast<size_t>(hp.n_vocab));
        if (!st.output_on_host) {
          mat_mul(d_output, head_in_ptr, d_logits.as<float>(), 1);
          NC_CUDA_CHECK(cudaMemcpyAsync(h_logits.ptr, d_logits.ptr,
                                        static_cast<size_t>(hp.n_vocab) * sizeof(float),
                                        cudaMemcpyDeviceToHost, compute_stream));
          NC_CUDA_CHECK(cudaStreamSynchronize(compute_stream));
          std::memcpy(logits_out->data(), h_logits.ptr, static_cast<size_t>(hp.n_vocab) * sizeof(float));
        } else {
          std::vector<float> head_h(static_cast<size_t>(H));
          NC_CUDA_CHECK(cudaMemcpyAsync(head_h.data(), head_in_ptr,
                                        static_cast<size_t>(H) * sizeof(float),
                                        cudaMemcpyDeviceToHost, compute_stream));
          NC_CUDA_CHECK(cudaStreamSynchronize(compute_stream));
          cpu_pool->gemv(output_host.data, output_host.type, hp.n_vocab, H, output_host.row_bytes,
                         head_h.data(), logits_out->data());
        }
      } else {
        NC_CUDA_CHECK(cudaStreamSynchronize(compute_stream));
      }
    }
    exp_cache.maybe_age_after_chunk();
    if (P) {
      const auto t_end = Clk::now();
      prof.head_ms += ms_diff(t_hd0, t_end);
      prof.total_ms += ms_diff(t_chunk0, t_end);
      prof.calls++;
      prof.tokens += static_cast<uint64_t>(T);
    }
  }
};

Engine::Engine(const gguf::ModelFiles& mf, const model::ModelBinding& mb, const EngineConfig& cfg_in)
    : impl_(std::make_unique<Impl>()) {
  if (!mb.hp.is_nemochonk()) fail("nemochonk engine: model arch '{}' is not nemochonk", mb.hp.arch);
  if (!mb.missing.empty()) {
    fail("nemochonk engine: model is missing {} required tensors (first: {})", mb.missing.size(), mb.missing.front());
  }
  auto& m = *impl_;
  m.hp = mb.hp;
  if (m.hp.ssm_state != 128) fail("nemochonk engine: requires ssm_state == 128 (got {})", m.hp.ssm_state);
  if (m.hp.key_length > 256) fail("nemochonk engine: requires key_length <= 256 (got {})", m.hp.key_length);
  if (m.hp.hc_count < 1 || m.hp.hc_count > 8) fail("nemochonk engine: requires hc_count in [1..8] (got {})", m.hp.hc_count);
  if (m.hp.ssm_conv_kernel < 1 || m.hp.ssm_conv_kernel > 4)
    fail("nemochonk engine: requires ssm_conv_kernel in [1..4] (got {})", m.hp.ssm_conv_kernel);
  if (m.hp.n_expert > 1024) fail("nemochonk engine: requires n_expert <= 1024 (got {})", m.hp.n_expert);
  if (m.hp.n_expert_used > 32) fail("nemochonk engine: requires n_expert_used <= 32 (got {})", m.hp.n_expert_used);
  m.cfg = cfg_in;
  if (m.cfg.max_slots < 1) m.cfg.max_slots = 1;
  if (m.cfg.max_context < 16) m.cfg.max_context = 16;
  if (m.cfg.prefill_chunk < 1) m.cfg.prefill_chunk = 1;
  m.max_T = m.cfg.prefill_chunk;

  // Optional environment overrides
  if (const char* e = std::getenv("VX_NEMOCHONK_TRUNK_Q8")) {
    if (std::strcmp(e, "0") == 0) m.cfg.trunk_q8 = 0;
    else if (std::strcmp(e, "1") == 0) m.cfg.trunk_q8 = 1;
  }
  if (const char* e = std::getenv("VX_NEMOCHONK_KV_FP32")) {
    if (std::strcmp(e, "1") == 0) m.cfg.kv_fp32 = true;
  }
  if (const char* e = std::getenv("VX_NEMOCHONK_PROFILE")) {
    if (std::strcmp(e, "1") == 0) m.profile_enabled = true;
  }
  if (const char* e = std::getenv("VX_NEMOCHONK_THREADS")) {
    const int th = std::atoi(e);
    if (th > 0) m.cfg.cpu_threads = th;
  }
  if (const char* e = std::getenv("VX_NEMOCHONK_PREFILL_CHUNK")) {
    const int pc = std::atoi(e);
    if (pc > 0) m.cfg.prefill_chunk = pc;
  }
  if (const char* e = std::getenv("VX_NEMOCHONK_GPU_STREAM_FRAC")) {
    const float v = static_cast<float>(std::atof(e));
    m.gpu_stream_frac = (v < 0.0f) ? -1.0f : std::clamp(v, 0.0f, 1.0f);
  }
  if (const char* e = std::getenv("VX_NEMOCHONK_GPU_STREAM_MIN_M")) {
    m.gpu_stream_min_m = std::max(1, std::atoi(e));
  }
  if (const char* e = std::getenv("VX_NEMOCHONK_MTP")) {
    const int v = std::atoi(e);
    m.cfg.mtp_draft_k = (v < 0) ? -1 : std::clamp(v, 0, 4);
  }
  if (const char* e = std::getenv("VX_NEMOCHONK_MTP_PMIN")) {
    const float v = static_cast<float>(std::atof(e));
    m.cfg.mtp_p_min = (v < 0.0f) ? -1.0f : std::clamp(v, 0.0f, 1.0f);
  }
  if (m.cfg.mtp_draft_k > 4) m.cfg.mtp_draft_k = 4;
  if (m.cfg.mtp_draft_k < -1) m.cfg.mtp_draft_k = -1;
  if (m.cfg.mtp_p_min > 1.0f) m.cfg.mtp_p_min = 1.0f;
  m.max_T = std::max(m.cfg.prefill_chunk, std::max(0, m.cfg.mtp_draft_k) + 1);

  NC_CUDA_CHECK(cudaSetDevice(m.cfg.device));
  NC_CUDA_CHECK(cudaDeviceGetAttribute(&m.dev_cc_major, cudaDevAttrComputeCapabilityMajor, m.cfg.device));
  {
    cudaFuncAttributes imma_attr{};
    if (m.dev_cc_major >= 8 && cudaFuncGetAttributes(&imma_attr, gemm_planar_q8_imma_kernel) == cudaSuccess) {
      m.imma_ready = (imma_attr.ptxVersion >= 80 && imma_attr.binaryVersion >= 80);
    }
  }
  NC_CUDA_CHECK(cudaStreamCreate(&m.compute_stream));
  NC_CUDA_CHECK(cudaStreamCreate(&m.copy_stream));
  if (m.profile_enabled) {
    NC_CUDA_CHECK(cudaEventCreate(&m.ev_a));
    NC_CUDA_CHECK(cudaEventCreate(&m.ev_b));
    NC_CUDA_CHECK(cudaEventCreate(&m.ev_c));
    NC_CUDA_CHECK(cudaEventCreate(&m.ev_h0));
  }
  m.cpu_pool = std::make_unique<CpuMoePool>(m.cfg.cpu_threads);

  // Measure available VRAM before loading weights
  size_t free_vram = 0, total_vram = 0;
  NC_CUDA_CHECK(cudaMemGetInfo(&free_vram, &total_vram));

  // Estimate native dense trunk + output bytes vs Q8_0 bytes
  const uint64_t native_dense_bytes = mb.bytes.dense;  // includes output.weight, excludes token_embd & routed experts
  const int NL = m.hp.n_layer;
  int n_gdp = 0, n_mqa = 0;
  for (int l = 0; l < NL; ++l) {
    if (m.hp.n_head_kv_arr[static_cast<size_t>(l)] > 0) ++n_mqa;
    else ++n_gdp;
  }
  const int ssm_h = m.hp.ssm_group;
  const int ssm_d = m.hp.ssm_state;
  const int ssm_vd = m.hp.ssm_inner / ssm_h;
  const int channels = ssm_h * (ssm_d + m.hp.ssm_householder_count * (ssm_d + ssm_vd));
  const size_t kv_elem = m.cfg.kv_fp32 ? sizeof(float) : sizeof(__half);
  const uint64_t per_slot_state =
      static_cast<uint64_t>(n_gdp) * (static_cast<uint64_t>(m.hp.ssm_conv_kernel - 1) * channels +
                                      static_cast<uint64_t>(ssm_h) * ssm_vd * ssm_d) * sizeof(float) +
      static_cast<uint64_t>(n_mqa) * static_cast<uint64_t>(m.cfg.max_context) *
          (2ull * m.hp.n_head_kv * m.hp.key_length + m.hp.indexer_key_length) * kv_elem;
  const uint64_t est_state_and_scratch = per_slot_state * static_cast<uint64_t>(m.cfg.max_slots) + (96ull << 20);

  bool use_q8 = false;
  if (m.cfg.trunk_q8 == 1) {
    use_q8 = true;
  } else if (m.cfg.trunk_q8 == 0) {
    use_q8 = false;
  } else {
    // Auto: keep native BF16 if it comfortably fits with margin + >= 1 GiB headroom; else quantize trunk to Q8_0
    use_q8 = (native_dense_bytes + est_state_and_scratch + m.cfg.vram_margin_bytes + (512ull << 20) > free_vram);
  }
  m.st.trunk_quantized_q8 = use_q8;
  bool cpu_fast_int8 = use_q8;
  if (const char* e = std::getenv("VX_NEMOCHONK_CPU_INT8")) {
    if (std::strcmp(e, "0") == 0) cpu_fast_int8 = false;
    else if (std::strcmp(e, "1") == 0) cpu_fast_int8 = true;
  }
  m.cpu_pool->set_fast_int8_act(cpu_fast_int8);

  // Bind host-resident embeddings & global tensors
  m.token_embd_host = get_host_tensor(mf, "token_embd.weight");
  m.output_host = get_host_tensor(mf, "output.weight");
  m.d_output_norm = m.upload_f32_vec(mf, "output_norm.weight");
  m.d_hc_head_read = m.upload_f32_vec(mf, "hc_head_read.weight");
  m.st.dense_vram_bytes += m.d_output_norm.bytes + m.d_hc_head_read.bytes;

  // Load all 40 body layers onto GPU (dense trunk) + bind host pointers for routed experts
  m.layers.resize(static_cast<size_t>(NL));
  size_t max_exp_up_bytes = 0, max_exp_dn_bytes = 0;
  int max_ff = 0;
  int max_exp_ff = std::max(1, m.hp.expert_ff);
  int max_k_dim = m.hp.n_embd;

  for (int l = 0; l < NL; ++l) {
    auto& L = m.layers[static_cast<size_t>(l)];
    const std::string p = "blk." + std::to_string(l) + ".";
    L.is_mqa = m.hp.n_head_kv_arr[static_cast<size_t>(l)] > 0;
    L.has_dense_ffn = m.hp.n_ff_arr[static_cast<size_t>(l)] > 0;
    L.has_moe = m.hp.n_ff_exp_arr[static_cast<size_t>(l)] > 0;
    if (!L.is_mqa) L.gdp_idx = m.n_gdp_layers++;
    else L.mqa_idx = m.n_mqa_layers++;
    if (L.has_moe) L.moe_idx = m.n_moe_layers++;

    L.attn_norm = m.upload_f32_vec(mf, p + "attn_norm.weight");
    L.hc_attn_read = m.upload_f32_vec(mf, p + "hc_attn_read.weight");
    L.hc_attn_write = m.upload_f32_vec(mf, p + "hc_attn_write.weight");
    L.hc_attn_mix = m.upload_f32_vec(mf, p + "hc_attn_mix.weight");
    L.wq = m.upload_matrix(get_host_tensor(mf, p + "attn_q.weight"), use_q8);
    L.wk = m.upload_matrix(get_host_tensor(mf, p + "attn_k.weight"), use_q8);
    L.wv = m.upload_matrix(get_host_tensor(mf, p + "attn_v.weight"), use_q8);
    L.wo = m.upload_matrix(get_host_tensor(mf, p + "attn_output.weight"), use_q8);
    max_k_dim = std::max({max_k_dim, L.wq.cols, L.wk.cols, L.wv.cols, L.wo.cols});
    m.st.dense_vram_bytes += L.attn_norm.bytes + L.hc_attn_read.bytes + L.hc_attn_write.bytes + L.hc_attn_mix.bytes +
                             L.wq.total_bytes() + L.wk.total_bytes() + L.wv.total_bytes() + L.wo.total_bytes();

    if (!L.is_mqa) {
      L.wg = m.upload_matrix(get_host_tensor(mf, p + "attn_gate.weight"), use_q8);
      L.ssm_alpha = m.upload_matrix(get_host_tensor(mf, p + "ssm_alpha.weight"), use_q8);
      L.ssm_beta = m.upload_matrix(get_host_tensor(mf, p + "ssm_beta.weight"), use_q8);
      L.ssm_conv1d = m.upload_f32_vec(mf, p + "ssm_conv1d.weight");
      L.ssm_a = m.upload_f32_vec(mf, p + "ssm_a.weight");
      L.ssm_dt_b = m.upload_f32_vec(mf, p + "ssm_dt.bias");
      L.ssm_norm = m.upload_f32_vec(mf, p + "ssm_norm.weight");
      m.st.dense_vram_bytes += L.wg.total_bytes() + L.ssm_alpha.total_bytes() + L.ssm_beta.total_bytes() +
                               L.ssm_conv1d.bytes + L.ssm_a.bytes + L.ssm_dt_b.bytes + L.ssm_norm.bytes;
    } else {
      L.idx_q_norm = m.upload_f32_vec(mf, p + "indexer.q_norm.weight");
      L.idx_q_norm_b = m.upload_f32_vec(mf, p + "indexer.q_norm.bias");
      L.idx_k_norm = m.upload_f32_vec(mf, p + "indexer.k_norm.weight");
      L.idx_k_norm_b = m.upload_f32_vec(mf, p + "indexer.k_norm.bias");
      L.idx_attn_q_b = m.upload_matrix(get_host_tensor(mf, p + "indexer.attn_q_b.weight"), use_q8);
      L.idx_attn_k = m.upload_matrix(get_host_tensor(mf, p + "indexer.attn_k.weight"), use_q8);
      L.idx_proj = m.upload_matrix(get_host_tensor(mf, p + "indexer.proj.weight"), false);  // keep F32
      m.st.dense_vram_bytes += L.idx_q_norm.bytes + L.idx_q_norm_b.bytes + L.idx_k_norm.bytes + L.idx_k_norm_b.bytes +
                               L.idx_attn_q_b.total_bytes() + L.idx_attn_k.total_bytes() + L.idx_proj.total_bytes();
    }

    if (L.has_dense_ffn || L.has_moe) {
      auto chk_body_shape = [&](const std::string& nm, int64_t ne0, int64_t ne1 = 1) {
        const auto* ti = mf.tensor(nm);
        if (!ti) fail("nemochonk engine: missing tensor '{}'", nm);
        const int64_t got0 = ti->shape.size() >= 1 ? static_cast<int64_t>(ti->shape[0]) : 1;
        const int64_t got1 = ti->shape.size() >= 2 ? static_cast<int64_t>(ti->shape[1]) : 1;
        if (got0 != ne0 || got1 != ne1) {
          fail("nemochonk engine: tensor '{}' shape [{}, {}] != expected [{}, {}]", nm, got0, got1, ne0, ne1);
        }
      };
      chk_body_shape(p + "ffn_norm.weight", m.hp.n_embd);
      chk_body_shape(p + "hc_ffn_read.weight", m.hp.hc_count);
      chk_body_shape(p + "hc_ffn_write.weight", m.hp.hc_count);
      chk_body_shape(p + "hc_ffn_mix.weight", m.hp.hc_count, m.hp.hc_count);
      L.ffn_norm = m.upload_f32_vec(mf, p + "ffn_norm.weight");
      L.hc_ffn_read = m.upload_f32_vec(mf, p + "hc_ffn_read.weight");
      L.hc_ffn_write = m.upload_f32_vec(mf, p + "hc_ffn_write.weight");
      L.hc_ffn_mix = m.upload_f32_vec(mf, p + "hc_ffn_mix.weight");
      m.st.dense_vram_bytes += L.ffn_norm.bytes + L.hc_ffn_read.bytes + L.hc_ffn_write.bytes + L.hc_ffn_mix.bytes;
    }
    if (L.has_dense_ffn) {
      L.ffn_up = m.upload_matrix(get_host_tensor(mf, p + "ffn_up.weight"), use_q8);
      L.ffn_down = m.upload_matrix(get_host_tensor(mf, p + "ffn_down.weight"), use_q8);
      max_ff = std::max(max_ff, L.ffn_up.rows);
      max_k_dim = std::max({max_k_dim, L.ffn_up.cols, L.ffn_down.cols});
      m.st.dense_vram_bytes += L.ffn_up.total_bytes() + L.ffn_down.total_bytes();
    } else if (L.has_moe) {
      L.hc_moe_read = m.upload_f32_vec(mf, p + "hc_moe_read.weight");
      L.ffn_pre_exp_norm = m.upload_f32_vec(mf, p + "ffn_pre_exp_norm.weight");
      L.exp_probs_b = m.upload_f32_vec(mf, p + "exp_probs_b.bias");
      L.ffn_routed_norm = m.upload_f32_vec(mf, p + "ffn_routed_norm.weight");
      L.ffn_gate_inp = use_q8
                           ? m.upload_matrix_f16(get_host_tensor(mf, p + "ffn_gate_inp.weight"))
                           : m.upload_matrix(get_host_tensor(mf, p + "ffn_gate_inp.weight"), false);
      L.ffn_latent_down = m.upload_matrix(get_host_tensor(mf, p + "ffn_latent_down.weight"), use_q8);
      L.ffn_latent_up = m.upload_matrix(get_host_tensor(mf, p + "ffn_latent_up.weight"), use_q8);
      L.ffn_up_shexp = m.upload_matrix(get_host_tensor(mf, p + "ffn_up_shexp.weight"), use_q8);
      L.ffn_down_shexp = m.upload_matrix(get_host_tensor(mf, p + "ffn_down_shexp.weight"), use_q8);
      max_ff = std::max(max_ff, L.ffn_up_shexp.rows);
      max_k_dim = std::max({max_k_dim, L.ffn_up_shexp.cols, L.ffn_down_shexp.cols,
                            L.ffn_latent_down.cols, L.ffn_latent_up.cols});
      m.st.dense_vram_bytes += L.hc_moe_read.bytes + L.ffn_pre_exp_norm.bytes + L.exp_probs_b.bytes +
                               L.ffn_routed_norm.bytes + L.ffn_gate_inp.total_bytes() +
                               L.ffn_latent_down.total_bytes() + L.ffn_latent_up.total_bytes() +
                               L.ffn_up_shexp.total_bytes() + L.ffn_down_shexp.total_bytes();

      const HostTensorRef up_e = get_host_tensor(mf, p + "ffn_up_exps.weight");
      const HostTensorRef dn_e = get_host_tensor(mf, p + "ffn_down_exps.weight");
      if (up_e.ne0 != m.hp.moe_latent_size || up_e.ne2 != m.hp.n_expert ||
          dn_e.ne0 != up_e.ne1 || dn_e.ne1 != m.hp.moe_latent_size || dn_e.ne2 != m.hp.n_expert) {
        fail("nemochonk engine: layer {} expert shape mismatch up=[{},{},{}] dn=[{},{},{}] vs D={}, E={}",
             l, up_e.ne0, up_e.ne1, up_e.ne2, dn_e.ne0, dn_e.ne1, dn_e.ne2, m.hp.moe_latent_size, m.hp.n_expert);
      }
      L.host_exps.up_data = up_e.data;
      L.host_exps.down_data = dn_e.data;
      L.host_exps.up_type = up_e.type;
      L.host_exps.down_type = dn_e.type;
      L.host_exps.latent_dim = static_cast<int>(up_e.ne0);
      L.host_exps.ff_dim = static_cast<int>(up_e.ne1);
      max_exp_ff = std::max(max_exp_ff, L.host_exps.ff_dim);
      L.host_exps.up_row_bytes = up_e.row_bytes;
      L.host_exps.down_row_bytes = dn_e.row_bytes;
      L.host_exps.up_slice_bytes = up_e.slice_bytes;
      L.host_exps.down_slice_bytes = dn_e.slice_bytes;

      auto is_gpu_type = [](uint32_t tp) {
        return tp == static_cast<uint32_t>(GgmlType::MXFP4) || tp == static_cast<uint32_t>(GgmlType::BF16) ||
               tp == static_cast<uint32_t>(GgmlType::F16) || tp == static_cast<uint32_t>(GgmlType::F32) ||
               tp == static_cast<uint32_t>(GgmlType::Q8_0);
      };
      L.gpu_cacheable_exps = is_gpu_type(up_e.type) && is_gpu_type(dn_e.type);
      if (L.gpu_cacheable_exps) {
        max_exp_up_bytes = std::max(max_exp_up_bytes, up_e.slice_bytes);
        max_exp_dn_bytes = std::max(max_exp_dn_bytes, dn_e.slice_bytes);
      }
    }
  }

  // Decide whether output.weight fits in VRAM (or falls back to host RAM if VRAM is extremely tight)
  NC_CUDA_CHECK(cudaMemGetInfo(&free_vram, &total_vram));
  const uint64_t out_bytes_est = use_q8
                                     ? (static_cast<uint64_t>(m.hp.n_vocab) * (m.hp.n_embd / 32) * 34ull)
                                     : m.output_host.slice_bytes;
  if (free_vram > out_bytes_est + est_state_and_scratch + m.cfg.vram_margin_bytes) {
    m.d_output = m.upload_matrix(m.output_host, use_q8);
    m.st.dense_vram_bytes += m.d_output.total_bytes();
    m.st.output_on_host = false;
  } else {
    m.st.output_on_host = true;
  }

  // Optional Embedded blk.{NL}.* MTP Speculative Drafter (lossless next-token prediction)
  if (m.cfg.mtp_draft_k != 0 && mb.has_embedded_mtp) {
    const std::string mp = "blk." + std::to_string(NL) + ".";
    static const char* kMtpReq[] = {
        "nextn.eh_proj.weight", "nextn.enorm.weight", "nextn.hnorm.weight", "nextn.shared_head_norm.weight",
        "attn_norm.weight", "attn_q.weight", "attn_k.weight", "attn_v.weight", "attn_output.weight",
        "indexer.q_norm.weight", "indexer.q_norm.bias", "indexer.k_norm.weight", "indexer.k_norm.bias",
        "indexer.attn_q_b.weight", "indexer.attn_k.weight", "indexer.proj.weight",
        "ffn_norm.weight", "ffn_gate_inp.weight", "exp_probs_b.bias",
        "ffn_latent_down.weight", "ffn_latent_up.weight", "ffn_routed_norm.weight",
        "ffn_up_shexp.weight", "ffn_down_shexp.weight", "ffn_up_exps.weight", "ffn_down_exps.weight"};
    bool all_present = true;
    for (const char* suf : kMtpReq) {
      if (!mf.tensor(mp + suf)) {
        all_present = false;
        break;
      }
    }
    if (all_present) {
      auto mtp_shape_ok = [&](const char* suf, int64_t e0, int64_t e1 = 1, int64_t e2 = 1) -> bool {
        const auto* ti = mf.tensor(mp + suf);
        if (!ti) return false;
        const int64_t g0 = ti->shape.size() >= 1 ? static_cast<int64_t>(ti->shape[0]) : 1;
        const int64_t g1 = ti->shape.size() >= 2 ? static_cast<int64_t>(ti->shape[1]) : 1;
        const int64_t g2 = ti->shape.size() >= 3 ? static_cast<int64_t>(ti->shape[2]) : 1;
        return g0 == e0 && g1 == e1 && g2 == e2;
      };
      const int64_t H64 = m.hp.n_embd;
      const int64_t D64 = m.hp.moe_latent_size;
      const int64_t E64 = m.hp.n_expert;
      const int64_t qd64 = static_cast<int64_t>(m.hp.n_head) * m.hp.key_length;
      const int64_t kvd64 = static_cast<int64_t>(m.hp.n_head_kv) * m.hp.key_length;
      const int64_t ixd64 = m.hp.indexer_key_length;
      const int64_t ixh64 = m.hp.indexer_heads;
      const auto* up_ti = mf.tensor(mp + "ffn_up_exps.weight");
      const auto* dn_ti = mf.tensor(mp + "ffn_down_exps.weight");
      const auto* sh_up_ti = mf.tensor(mp + "ffn_up_shexp.weight");
      const auto* sh_dn_ti = mf.tensor(mp + "ffn_down_shexp.weight");
      const bool exps_ok =
          up_ti && dn_ti && up_ti->shape.size() >= 3 && dn_ti->shape.size() >= 3 &&
          static_cast<int64_t>(up_ti->shape[0]) == D64 && static_cast<int64_t>(up_ti->shape[2]) == E64 &&
          static_cast<int64_t>(dn_ti->shape[0]) == static_cast<int64_t>(up_ti->shape[1]) &&
          static_cast<int64_t>(dn_ti->shape[1]) == D64 && static_cast<int64_t>(dn_ti->shape[2]) == E64 &&
          sh_up_ti && sh_dn_ti && sh_up_ti->shape.size() >= 2 && sh_dn_ti->shape.size() >= 2 &&
          static_cast<int64_t>(sh_up_ti->shape[0]) == H64 &&
          static_cast<int64_t>(sh_dn_ti->shape[0]) == static_cast<int64_t>(sh_up_ti->shape[1]) &&
          static_cast<int64_t>(sh_dn_ti->shape[1]) == H64;
      const bool pre_exp_ok =
          !mf.tensor(mp + "ffn_pre_exp_norm.weight") || mtp_shape_ok("ffn_pre_exp_norm.weight", H64);
      all_present = exps_ok && pre_exp_ok &&
                    mtp_shape_ok("nextn.enorm.weight", H64) &&
                    mtp_shape_ok("nextn.hnorm.weight", H64) &&
                    mtp_shape_ok("nextn.shared_head_norm.weight", H64) &&
                    mtp_shape_ok("nextn.eh_proj.weight", 2 * H64, H64) &&
                    mtp_shape_ok("attn_norm.weight", H64) &&
                    mtp_shape_ok("attn_q.weight", H64, qd64) &&
                    mtp_shape_ok("attn_k.weight", H64, kvd64) &&
                    mtp_shape_ok("attn_v.weight", H64, kvd64) &&
                    mtp_shape_ok("attn_output.weight", qd64, H64) &&
                    mtp_shape_ok("indexer.q_norm.weight", H64) &&
                    mtp_shape_ok("indexer.q_norm.bias", H64) &&
                    mtp_shape_ok("indexer.k_norm.weight", ixd64) &&
                    mtp_shape_ok("indexer.k_norm.bias", ixd64) &&
                    mtp_shape_ok("indexer.attn_q_b.weight", H64, ixh64 * ixd64) &&
                    mtp_shape_ok("indexer.attn_k.weight", H64, ixd64) &&
                    mtp_shape_ok("indexer.proj.weight", H64, ixh64) &&
                    mtp_shape_ok("ffn_norm.weight", H64) &&
                    mtp_shape_ok("ffn_gate_inp.weight", H64, E64) &&
                    mtp_shape_ok("exp_probs_b.bias", E64) &&
                    mtp_shape_ok("ffn_latent_down.weight", H64, D64) &&
                    mtp_shape_ok("ffn_latent_up.weight", D64, H64) &&
                    mtp_shape_ok("ffn_routed_norm.weight", D64);
    }
    if (all_present) {
      NC_CUDA_CHECK(cudaMemGetInfo(&free_vram, &total_vram));
      // Estimate VRAM expert residency to pick optimal auto draft depth & confidence cutoff:
      //   - Low-VRAM offload (< 25% residency, e.g. 8-16GB GPUs): k=2, p_min=0.75 (minimizes wasted DDR4 misses)
      //   - High-VRAM residency (>= 25%, e.g. 24-80GB GPUs): k=3, p_min=0.50 (aggressive drafting)
      const uint64_t avail_for_mtp_and_cache =
          (free_vram > est_state_and_scratch + m.cfg.vram_margin_bytes)
              ? (free_vram - est_state_and_scratch - m.cfg.vram_margin_bytes)
              : 0ull;
      const double est_residency =
          (mb.bytes.routed_expert > 0)
              ? std::min(1.0, static_cast<double>(avail_for_mtp_and_cache) / static_cast<double>(mb.bytes.routed_expert))
              : 1.0;
      const int resolved_k = (m.cfg.mtp_draft_k < 0) ? (est_residency >= 0.25 ? 3 : 2) : m.cfg.mtp_draft_k;
      const float resolved_pmin = (m.cfg.mtp_p_min < 0.0f) ? (est_residency >= 0.25 ? 0.50f : 0.75f) : m.cfg.mtp_p_min;

      const uint64_t one_ckpt_bytes =
          static_cast<uint64_t>(m.n_gdp_layers) *
          (static_cast<uint64_t>(m.hp.ssm_conv_kernel - 1) * channels +
           static_cast<uint64_t>(ssm_h) * ssm_vd * ssm_d) * sizeof(float);
      const uint64_t mtp_kv_bytes =
          static_cast<uint64_t>(m.cfg.max_slots) * static_cast<uint64_t>(m.cfg.max_context) *
          (2ull * m.hp.n_head_kv * m.hp.key_length + m.hp.indexer_key_length) * kv_elem;
      const uint64_t mtp_wt_est = std::min<uint64_t>(110ull << 20, mb.bytes.mtp > 0 ? mb.bytes.mtp : (110ull << 20));
      const uint64_t est_mtp_vram = mtp_wt_est + static_cast<uint64_t>(resolved_k) * one_ckpt_bytes + mtp_kv_bytes;
      if (free_vram > est_state_and_scratch + est_mtp_vram + m.cfg.vram_margin_bytes) {
        m.cfg.mtp_draft_k = resolved_k;
        m.cfg.mtp_p_min = resolved_pmin;
        m.max_T = std::max(m.cfg.prefill_chunk, m.cfg.mtp_draft_k + 1);
        auto& M = m.mtp;
        M.active = true;
        M.layer_id = NL;
        M.max_draft_k = m.cfg.mtp_draft_k;
        M.enorm = m.upload_f32_vec(mf, mp + "nextn.enorm.weight");
        M.hnorm = m.upload_f32_vec(mf, mp + "nextn.hnorm.weight");
        M.shared_head_norm = m.upload_f32_vec(mf, mp + "nextn.shared_head_norm.weight");
        M.eh_proj = m.upload_matrix(get_host_tensor(mf, mp + "nextn.eh_proj.weight"), use_q8);
        M.attn_norm = m.upload_f32_vec(mf, mp + "attn_norm.weight");
        M.wq = m.upload_matrix(get_host_tensor(mf, mp + "attn_q.weight"), use_q8);
        M.wk = m.upload_matrix(get_host_tensor(mf, mp + "attn_k.weight"), use_q8);
        M.wv = m.upload_matrix(get_host_tensor(mf, mp + "attn_v.weight"), use_q8);
        M.wo = m.upload_matrix(get_host_tensor(mf, mp + "attn_output.weight"), use_q8);
        M.idx_q_norm = m.upload_f32_vec(mf, mp + "indexer.q_norm.weight");
        M.idx_q_norm_b = m.upload_f32_vec(mf, mp + "indexer.q_norm.bias");
        M.idx_k_norm = m.upload_f32_vec(mf, mp + "indexer.k_norm.weight");
        M.idx_k_norm_b = m.upload_f32_vec(mf, mp + "indexer.k_norm.bias");
        M.idx_attn_q_b = m.upload_matrix(get_host_tensor(mf, mp + "indexer.attn_q_b.weight"), use_q8);
        M.idx_attn_k = m.upload_matrix(get_host_tensor(mf, mp + "indexer.attn_k.weight"), use_q8);
        M.idx_proj = m.upload_matrix(get_host_tensor(mf, mp + "indexer.proj.weight"), false);
        M.ffn_norm = m.upload_f32_vec(mf, mp + "ffn_norm.weight");
        if (mf.tensor(mp + "ffn_pre_exp_norm.weight")) {
          M.ffn_pre_exp_norm = m.upload_f32_vec(mf, mp + "ffn_pre_exp_norm.weight");
          M.has_pre_exp_norm = true;
        }
        M.exp_probs_b = m.upload_f32_vec(mf, mp + "exp_probs_b.bias");
        M.ffn_routed_norm = m.upload_f32_vec(mf, mp + "ffn_routed_norm.weight");
        M.ffn_gate_inp = use_q8
                             ? m.upload_matrix_f16(get_host_tensor(mf, mp + "ffn_gate_inp.weight"))
                             : m.upload_matrix(get_host_tensor(mf, mp + "ffn_gate_inp.weight"), false);
        M.ffn_latent_down = m.upload_matrix(get_host_tensor(mf, mp + "ffn_latent_down.weight"), use_q8);
        M.ffn_latent_up = m.upload_matrix(get_host_tensor(mf, mp + "ffn_latent_up.weight"), use_q8);
        M.ffn_up_shexp = m.upload_matrix(get_host_tensor(mf, mp + "ffn_up_shexp.weight"), use_q8);
        M.ffn_down_shexp = m.upload_matrix(get_host_tensor(mf, mp + "ffn_down_shexp.weight"), use_q8);

        max_ff = std::max(max_ff, M.ffn_up_shexp.rows);
        max_k_dim = std::max({max_k_dim, M.eh_proj.cols, M.wq.cols, M.wo.cols,
                              M.ffn_up_shexp.cols, M.ffn_down_shexp.cols,
                              M.ffn_latent_down.cols, M.ffn_latent_up.cols});

        const HostTensorRef up_e = get_host_tensor(mf, mp + "ffn_up_exps.weight");
        const HostTensorRef dn_e = get_host_tensor(mf, mp + "ffn_down_exps.weight");
        M.host_exps.up_data = up_e.data;
        M.host_exps.down_data = dn_e.data;
        M.host_exps.up_type = up_e.type;
        M.host_exps.down_type = dn_e.type;
        M.host_exps.latent_dim = static_cast<int>(up_e.ne0);
        M.host_exps.ff_dim = static_cast<int>(up_e.ne1);
        max_exp_ff = std::max(max_exp_ff, M.host_exps.ff_dim);
        M.host_exps.up_row_bytes = up_e.row_bytes;
        M.host_exps.down_row_bytes = dn_e.row_bytes;
        M.host_exps.up_slice_bytes = up_e.slice_bytes;
        M.host_exps.down_slice_bytes = dn_e.slice_bytes;
        auto is_gpu_type = [](uint32_t tp) {
          return tp == static_cast<uint32_t>(GgmlType::MXFP4) || tp == static_cast<uint32_t>(GgmlType::BF16) ||
                 tp == static_cast<uint32_t>(GgmlType::F16) || tp == static_cast<uint32_t>(GgmlType::F32) ||
                 tp == static_cast<uint32_t>(GgmlType::Q8_0);
        };
        M.gpu_cacheable_exps = is_gpu_type(up_e.type) && is_gpu_type(dn_e.type);
        if (M.gpu_cacheable_exps) {
          max_exp_up_bytes = std::max(max_exp_up_bytes, up_e.slice_bytes);
          max_exp_dn_bytes = std::max(max_exp_dn_bytes, dn_e.slice_bytes);
        }

        m.st.mtp_active = true;
        m.st.mtp_vram_bytes += M.enorm.bytes + M.hnorm.bytes + M.shared_head_norm.bytes + M.eh_proj.total_bytes() +
                               M.attn_norm.bytes + M.wq.total_bytes() + M.wk.total_bytes() + M.wv.total_bytes() +
                               M.wo.total_bytes() + M.idx_q_norm.bytes + M.idx_q_norm_b.bytes + M.idx_k_norm.bytes +
                               M.idx_k_norm_b.bytes + M.idx_attn_q_b.total_bytes() + M.idx_attn_k.total_bytes() +
                               M.idx_proj.total_bytes() + M.ffn_norm.bytes + M.ffn_pre_exp_norm.bytes +
                               M.exp_probs_b.bytes + M.ffn_routed_norm.bytes + M.ffn_gate_inp.total_bytes() +
                               M.ffn_latent_down.total_bytes() + M.ffn_latent_up.total_bytes() +
                               M.ffn_up_shexp.total_bytes() + M.ffn_down_shexp.total_bytes();
      }
    }
  }
  if (!m.mtp.active) {
    m.cfg.mtp_draft_k = 0;
    m.cfg.mtp_p_min = 0.0f;
  }

  // Allocate per-slot recurrent & KV state in VRAM
  m.slots.resize(static_cast<size_t>(m.cfg.max_slots));
  for (int s = 0; s < m.cfg.max_slots; ++s) {
    auto& sl = m.slots[static_cast<size_t>(s)];
    sl.conv_state.resize(static_cast<size_t>(m.n_gdp_layers));
    sl.gdp_state.resize(static_cast<size_t>(m.n_gdp_layers));
    for (int g = 0; g < m.n_gdp_layers; ++g) {
      sl.conv_state[static_cast<size_t>(g)].alloc(static_cast<size_t>(m.hp.ssm_conv_kernel - 1) * channels * sizeof(float));
      sl.gdp_state[static_cast<size_t>(g)].alloc(static_cast<size_t>(ssm_h) * ssm_vd * ssm_d * sizeof(float));
      m.st.state_vram_bytes += sl.conv_state[static_cast<size_t>(g)].bytes + sl.gdp_state[static_cast<size_t>(g)].bytes;
    }
    sl.k_cache.resize(static_cast<size_t>(m.n_mqa_layers));
    sl.v_cache.resize(static_cast<size_t>(m.n_mqa_layers));
    sl.idx_k_cache.resize(static_cast<size_t>(m.n_mqa_layers));
    for (int q = 0; q < m.n_mqa_layers; ++q) {
      const size_t kv_sz = static_cast<size_t>(m.cfg.max_context) * m.hp.n_head_kv * m.hp.key_length * kv_elem;
      const size_t ix_sz = static_cast<size_t>(m.cfg.max_context) * m.hp.indexer_key_length * kv_elem;
      sl.k_cache[static_cast<size_t>(q)].alloc(kv_sz);
      sl.v_cache[static_cast<size_t>(q)].alloc(kv_sz);
      sl.idx_k_cache[static_cast<size_t>(q)].alloc(ix_sz);
      m.st.state_vram_bytes += kv_sz * 2 + ix_sz;
    }
    if (m.mtp.active) {
      const size_t kv_sz = static_cast<size_t>(m.cfg.max_context) * m.hp.n_head_kv * m.hp.key_length * kv_elem;
      const size_t ix_sz = static_cast<size_t>(m.cfg.max_context) * m.hp.indexer_key_length * kv_elem;
      sl.mtp_k_cache.alloc(kv_sz);
      sl.mtp_v_cache.alloc(kv_sz);
      sl.mtp_idx_k_cache.alloc(ix_sz);
      sl.pending_h.alloc(static_cast<size_t>(m.hp.n_embd) * sizeof(float));
      m.st.mtp_vram_bytes += kv_sz * 2 + ix_sz + sl.pending_h.bytes;
    }
  }

  // Allocate decoupled GPU scratch (full batch_T + sub_T<=64 + hit_cap=256 + single workspace_A arena)
  const int max_verify_rows = m.mtp.active ? (m.mtp.max_draft_k + 1) : 1;
  const int H = m.hp.n_embd;
  const int S = m.hp.hc_count;
  const int D = std::max(1, m.hp.moe_latent_size);
  const int K = std::max(1, m.hp.n_expert_used);
  const int E = std::max(1, m.hp.n_expert);
  const int q_dim = ssm_h * ssm_d;
  const int k_dim = ssm_h * ssm_d * m.hp.ssm_householder_count;
  const int v_dim = ssm_h * ssm_vd * m.hp.ssm_householder_count;
  const int mqa_q_dim = m.hp.n_head * m.hp.key_length;
  const int mqa_kv_dim = m.hp.n_head_kv * m.hp.key_length;
  const int ix_q_dim = m.hp.indexer_heads * m.hp.indexer_key_length;
  const int exp_ff = max_exp_ff;
  const int hit_cap = 256;

  auto align256 = [](size_t x) -> size_t { return (x + 255ull) & ~255ull; };
  auto add_sz = [&](size_t& cur, size_t n) { cur = align256(cur) + n; };
  auto calc_ws_bytes = [&](int s_t) -> size_t {
    size_t w1 = 0, w2 = 0, w3 = 0, w4 = 0, w5 = 0, w6 = 0;
    add_sz(w1, static_cast<size_t>(s_t) * E * sizeof(float));
    add_sz(w1, static_cast<size_t>(s_t) * K * sizeof(int32_t));
    add_sz(w1, static_cast<size_t>(s_t) * K * sizeof(float));
    add_sz(w2, static_cast<size_t>(s_t) * q_dim * sizeof(float));
    add_sz(w2, static_cast<size_t>(s_t) * k_dim * sizeof(float));
    add_sz(w2, static_cast<size_t>(s_t) * v_dim * sizeof(float));
    add_sz(w2, static_cast<size_t>(s_t) * q_dim * sizeof(float));
    add_sz(w2, static_cast<size_t>(s_t) * k_dim * sizeof(float));
    add_sz(w2, static_cast<size_t>(s_t) * v_dim * sizeof(float));
    add_sz(w2, static_cast<size_t>(s_t) * ssm_h * sizeof(float));
    add_sz(w2, static_cast<size_t>(s_t) * ssm_h * m.hp.ssm_householder_count * sizeof(float));
    add_sz(w2, static_cast<size_t>(s_t) * m.hp.ssm_inner * sizeof(float));
    add_sz(w2, static_cast<size_t>(s_t) * m.hp.ssm_inner * sizeof(float));
    add_sz(w3, static_cast<size_t>(s_t) * mqa_q_dim * sizeof(float));
    add_sz(w3, static_cast<size_t>(s_t) * mqa_kv_dim * sizeof(float));
    add_sz(w3, static_cast<size_t>(s_t) * mqa_kv_dim * sizeof(float));
    add_sz(w3, static_cast<size_t>(s_t) * mqa_q_dim * sizeof(float));
    add_sz(w3, static_cast<size_t>(s_t) * H * sizeof(float));
    add_sz(w3, static_cast<size_t>(s_t) * ix_q_dim * sizeof(float));
    add_sz(w3, static_cast<size_t>(s_t) * m.hp.indexer_key_length * sizeof(float));
    add_sz(w3, static_cast<size_t>(s_t) * m.hp.indexer_key_length * sizeof(float));
    add_sz(w3, static_cast<size_t>(s_t) * m.hp.indexer_heads * sizeof(float));
    add_sz(w3, static_cast<size_t>(s_t) * m.cfg.max_context * sizeof(float));
    add_sz(w3, static_cast<size_t>(s_t) * m.hp.indexer_top_k * sizeof(int32_t));
    add_sz(w4, static_cast<size_t>(s_t) * std::max(1, max_ff) * sizeof(float));
    add_sz(w5, static_cast<size_t>(hit_cap) * sizeof(GpuExpertHitDesc));
    add_sz(w5, static_cast<size_t>(hit_cap) * sizeof(GpuExpertTile));
    add_sz(w5, static_cast<size_t>(hit_cap) * sizeof(GpuReduceTok));
    add_sz(w5, static_cast<size_t>(hit_cap) * sizeof(int32_t));
    add_sz(w5, static_cast<size_t>(hit_cap) * exp_ff * sizeof(float));
    add_sz(w5, static_cast<size_t>(hit_cap) * D * sizeof(float));
    add_sz(w5, static_cast<size_t>(hit_cap) * exp_ff);
    add_sz(w5, static_cast<size_t>(hit_cap) * ((exp_ff + 31) / 32) * sizeof(float));
    if (m.mtp.active) add_sz(w6, static_cast<size_t>(s_t) * 2 * H * sizeof(float));
    return std::max({w1, w2, w3, w4, w5, w6, size_t{256}});
  };

  // Auto-cap sub_T and max_T accounting for actual DSA workspace, logits, and MTP checkpoints so tight VRAM never OOMs!
  int sub_T = std::max(std::min(m.max_T, 64), max_verify_rows);
  {
    NC_CUDA_CHECK(cudaMemGetInfo(&free_vram, &total_vram));
    const uint64_t avail = (free_vram > m.cfg.vram_margin_bytes) ? (free_vram - m.cfg.vram_margin_bytes) : 0ull;
    const uint64_t fixed_head_ckpt =
        (m.st.output_on_host ? 0ull : static_cast<uint64_t>(max_verify_rows) * m.hp.n_vocab * sizeof(float)) +
        (m.mtp.active
             ? static_cast<uint64_t>(m.mtp.max_draft_k) * static_cast<uint64_t>(m.n_gdp_layers) *
                   (static_cast<uint64_t>(m.hp.ssm_conv_kernel - 1) * channels +
                    static_cast<uint64_t>(ssm_h) * ssm_vd * ssm_d) * sizeof(float)
             : 0ull);
    const uint64_t avail_after_fixed = (avail > fixed_head_ckpt) ? (avail - fixed_head_ckpt) : 0ull;
    while (sub_T > max_verify_rows && calc_ws_bytes(sub_T) > avail_after_fixed / 2) {
      sub_T = std::max(max_verify_rows, sub_T / 2);
    }
    const size_t ws_est = calc_ws_bytes(sub_T);
    const uint64_t avail_for_batch = (avail_after_fixed > ws_est) ? (avail_after_fixed - ws_est) : 0ull;
    const size_t per_tok_b =
        (static_cast<size_t>(m.mtp.active ? std::max(S, 3) : S) + 1) * H * sizeof(float) +
        static_cast<size_t>(D) * (2 * sizeof(float) + 2);
    if (per_tok_b > 0 && m.max_T > sub_T && static_cast<uint64_t>(m.max_T) * per_tok_b > avail_for_batch / 6) {
      const int capped = std::max({sub_T, max_verify_rows, static_cast<int>((avail_for_batch / 6) / per_tok_b)});
      m.max_T = std::min(m.max_T, capped);
      m.cfg.prefill_chunk = std::min(m.cfg.prefill_chunk, m.max_T);
    }
  }
  const int T = m.max_T;
  sub_T = std::max(std::min(T, sub_T), max_verify_rows);
  m.sub_T = sub_T;
  m.hit_cap = hit_cap;

  // Full batch_T owning buffers (only 4 buffers + tiny latent Q8 quant!)
  const int stream_slices = m.mtp.active ? std::max(S, 3) : S;
  m.d_streams.alloc(static_cast<size_t>(T) * stream_slices * H * sizeof(float));
  m.d_ffn_out.alloc(static_cast<size_t>(T) * H * sizeof(float));
  m.d_latent_in.alloc(static_cast<size_t>(T) * D * sizeof(float));
  m.d_latent_gpu.alloc(static_cast<size_t>(T) * D * sizeof(float));
  m.d_lat_qx_i8.alloc(static_cast<size_t>(T) * D);
  m.d_lat_qx_d.alloc(static_cast<size_t>(T) * ((D + 31) / 32) * sizeof(float));

  // Small sub_T owning buffers
  m.d_tmp_h0.alloc(static_cast<size_t>(sub_T) * H * sizeof(float));
  m.d_tmp_h1.alloc(static_cast<size_t>(sub_T) * H * sizeof(float));
  m.d_latent_cpu.alloc(static_cast<size_t>(sub_T) * D * sizeof(float));
  m.d_latent_norm.alloc(static_cast<size_t>(sub_T) * D * sizeof(float));
  const size_t route_pack_floats =
      ((static_cast<size_t>(Impl::kRoutePackMaxT) * K * 2 + 7) / 8) * 8 +
      static_cast<size_t>(Impl::kRoutePackMaxT) * D;
  const size_t route_pack_bytes = route_pack_floats * sizeof(float);
  m.d_route_pack.alloc(route_pack_bytes);
  m.d_qx_i8.alloc(static_cast<size_t>(sub_T) * max_k_dim);
  m.d_qx_d.alloc(static_cast<size_t>(sub_T) * ((max_k_dim + 31) / 32) * sizeof(float));

  const size_t ws_total = calc_ws_bytes(sub_T);
  m.d_workspace_a.alloc(ws_total);
  void* wbase = m.d_workspace_a.ptr;
  {
    size_t o = 0;
    m.d_router_logits.bind(wbase, o, static_cast<size_t>(sub_T) * E * sizeof(float));
    m.d_topk_ids.bind(wbase, o, static_cast<size_t>(sub_T) * K * sizeof(int32_t));
    m.d_topk_w.bind(wbase, o, static_cast<size_t>(sub_T) * K * sizeof(float));
  }
  {
    size_t o = 0;
    m.d_gdp_q.bind(wbase, o, static_cast<size_t>(sub_T) * q_dim * sizeof(float));
    m.d_gdp_k.bind(wbase, o, static_cast<size_t>(sub_T) * k_dim * sizeof(float));
    m.d_gdp_v.bind(wbase, o, static_cast<size_t>(sub_T) * v_dim * sizeof(float));
    m.d_gdp_qm.bind(wbase, o, static_cast<size_t>(sub_T) * q_dim * sizeof(float));
    m.d_gdp_km.bind(wbase, o, static_cast<size_t>(sub_T) * k_dim * sizeof(float));
    m.d_gdp_vm.bind(wbase, o, static_cast<size_t>(sub_T) * v_dim * sizeof(float));
    m.d_gdp_alpha.bind(wbase, o, static_cast<size_t>(sub_T) * ssm_h * sizeof(float));
    m.d_gdp_beta.bind(wbase, o, static_cast<size_t>(sub_T) * ssm_h * m.hp.ssm_householder_count * sizeof(float));
    m.d_gdp_gate.bind(wbase, o, static_cast<size_t>(sub_T) * m.hp.ssm_inner * sizeof(float));
    m.d_gdp_out.bind(wbase, o, static_cast<size_t>(sub_T) * m.hp.ssm_inner * sizeof(float));
  }
  {
    size_t o = 0;
    m.d_mqa_q.bind(wbase, o, static_cast<size_t>(sub_T) * mqa_q_dim * sizeof(float));
    m.d_mqa_k.bind(wbase, o, static_cast<size_t>(sub_T) * mqa_kv_dim * sizeof(float));
    m.d_mqa_v.bind(wbase, o, static_cast<size_t>(sub_T) * mqa_kv_dim * sizeof(float));
    m.d_mqa_out.bind(wbase, o, static_cast<size_t>(sub_T) * mqa_q_dim * sizeof(float));
    m.d_idx_xnorm.bind(wbase, o, static_cast<size_t>(sub_T) * H * sizeof(float));
    m.d_idx_q.bind(wbase, o, static_cast<size_t>(sub_T) * ix_q_dim * sizeof(float));
    m.d_idx_k.bind(wbase, o, static_cast<size_t>(sub_T) * m.hp.indexer_key_length * sizeof(float));
    m.d_idx_k_ln.bind(wbase, o, static_cast<size_t>(sub_T) * m.hp.indexer_key_length * sizeof(float));
    m.d_idx_w.bind(wbase, o, static_cast<size_t>(sub_T) * m.hp.indexer_heads * sizeof(float));
    m.d_dsa_scores.bind(wbase, o, static_cast<size_t>(sub_T) * m.cfg.max_context * sizeof(float));
    m.d_dsa_sel.bind(wbase, o, static_cast<size_t>(sub_T) * m.hp.indexer_top_k * sizeof(int32_t));
  }
  {
    size_t o = 0;
    m.d_shared_up.bind(wbase, o, static_cast<size_t>(sub_T) * std::max(1, max_ff) * sizeof(float));
  }
  {
    size_t o = 0;
    m.d_gpu_hits.bind(wbase, o, static_cast<size_t>(hit_cap) * sizeof(GpuExpertHitDesc));
    m.d_gpu_tiles.bind(wbase, o, static_cast<size_t>(hit_cap) * sizeof(GpuExpertTile));
    m.d_gpu_red_toks.bind(wbase, o, static_cast<size_t>(hit_cap) * sizeof(GpuReduceTok));
    m.d_gpu_red_idx.bind(wbase, o, static_cast<size_t>(hit_cap) * sizeof(int32_t));
    m.d_gpu_exp_h.bind(wbase, o, static_cast<size_t>(hit_cap) * exp_ff * sizeof(float));
    m.d_gpu_exp_out.bind(wbase, o, static_cast<size_t>(hit_cap) * D * sizeof(float));
    m.d_gpu_exp_q8.bind(wbase, o, static_cast<size_t>(hit_cap) * exp_ff);
    m.d_gpu_exp_qd.bind(wbase, o, static_cast<size_t>(hit_cap) * ((exp_ff + 31) / 32) * sizeof(float));
  }
  if (m.mtp.active) {
    size_t o = 0;
    m.d_eh_cat.bind(wbase, o, static_cast<size_t>(sub_T) * 2 * H * sizeof(float));
    // Alias MTP full-batch activations into d_streams slices 0, 1, 2 (d_streams is dead during MTP!)
    const size_t slice_b = static_cast<size_t>(T) * H * sizeof(float);
    uint8_t* sb = m.d_streams.as<uint8_t>();
    m.d_mtp_h_in = {sb + 0 * slice_b, slice_b};
    m.d_mtp_res = {sb + 0 * slice_b, slice_b};
    m.d_mtp_x = {sb + 1 * slice_b, slice_b};
    m.d_mtp_h_out = {sb + 2 * slice_b, slice_b};
  }

  if (!m.st.output_on_host) m.d_logits.alloc(static_cast<size_t>(max_verify_rows) * m.hp.n_vocab * sizeof(float));
  m.d_argmax_v.alloc(static_cast<size_t>(max_verify_rows) * kArgmaxBlocks * sizeof(float));
  m.d_argmax_i.alloc(static_cast<size_t>(max_verify_rows) * kArgmaxBlocks * sizeof(int32_t));
  m.d_argmax_out_id.alloc(static_cast<size_t>(max_verify_rows) * sizeof(int32_t));
  m.d_argmax_out_mx.alloc(static_cast<size_t>(max_verify_rows) * sizeof(float));
  m.d_softmax_denom.alloc(sizeof(float));

  if (m.mtp.active) {
    m.d_verify_h.alloc(static_cast<size_t>(max_verify_rows) * H * sizeof(float));
    m.ckpt_conv.resize(static_cast<size_t>(m.n_gdp_layers));
    m.ckpt_gdp.resize(static_cast<size_t>(m.n_gdp_layers));
    for (int g = 0; g < m.n_gdp_layers; ++g) {
      m.ckpt_conv[static_cast<size_t>(g)].alloc(static_cast<size_t>(m.mtp.max_draft_k) *
                                                static_cast<size_t>(m.hp.ssm_conv_kernel - 1) * channels * sizeof(float));
      m.ckpt_gdp[static_cast<size_t>(g)].alloc(static_cast<size_t>(m.mtp.max_draft_k) *
                                               static_cast<size_t>(ssm_h) * ssm_vd * ssm_d * sizeof(float));
      m.st.mtp_vram_bytes += m.ckpt_conv[static_cast<size_t>(g)].bytes + m.ckpt_gdp[static_cast<size_t>(g)].bytes;
    }
  }

  m.h_emb.alloc(static_cast<size_t>(T) * H * sizeof(float));
  m.h_topk_ids.alloc(static_cast<size_t>(T) * K * sizeof(int32_t));
  m.h_topk_w.alloc(static_cast<size_t>(T) * K * sizeof(float));
  m.h_latent_in.alloc(static_cast<size_t>(T) * D * sizeof(float));
  m.h_route_pack.alloc(route_pack_bytes);
  m.h_latent_cpu.alloc(static_cast<size_t>(T) * D * sizeof(float));
  m.h_gpu_hits.alloc(static_cast<size_t>(T) * K * sizeof(GpuExpertHitDesc));
  m.h_gpu_tiles.alloc(static_cast<size_t>(T) * K * sizeof(GpuExpertTile));
  m.h_gpu_red_toks.alloc(static_cast<size_t>(T) * K * sizeof(GpuReduceTok));
  m.h_gpu_red_idx.alloc(static_cast<size_t>(T) * K * sizeof(int32_t));
  m.h_logits.alloc(static_cast<size_t>(max_verify_rows) * m.hp.n_vocab * sizeof(float));
  m.h_argmax_id.alloc(static_cast<size_t>(max_verify_rows) * sizeof(int32_t));
  m.h_argmax_mx.alloc(static_cast<size_t>(max_verify_rows) * sizeof(float));
  m.h_softmax_denom.alloc(sizeof(float));

  // Allocate 4-slot PCIe Gen4 streaming ring for heavy missed prefill experts (13.4 MiB VRAM, default Q8 mode only)
  if (use_q8 && m.gpu_stream_frac != 0.0f && (m.n_moe_layers > 0 || m.mtp.active) &&
      max_exp_up_bytes > 0 && max_exp_dn_bytes > 0 && m.cfg.expert_vram_bytes != 0) {
    NC_CUDA_CHECK(cudaMemGetInfo(&free_vram, &total_vram));
    const size_t down_off = ((max_exp_up_bytes + 255) / 256) * 256;
    const size_t s_stride = ((down_off + max_exp_dn_bytes + 255) / 256) * 256;
    const size_t need = static_cast<size_t>(Impl::kStreamRing) * s_stride;
    if (free_vram > need + m.cfg.vram_margin_bytes + (64ull << 20)) {
      m.stream_down_offset = down_off;
      m.stream_slot_stride = s_stride;
      m.d_stream_pool.alloc(need);
      for (int i = 0; i < Impl::kStreamRing; ++i) {
        auto& sl = m.stream_ring[i];
        sl.h_wt.alloc(s_stride);
        sl.h_hits.alloc(static_cast<size_t>(hit_cap) * sizeof(GpuExpertHitDesc));
        sl.h_tiles.alloc(static_cast<size_t>(hit_cap) * sizeof(GpuExpertTile));
        sl.h_red_toks.alloc(static_cast<size_t>(hit_cap) * sizeof(GpuReduceTok));
        sl.h_red_idx.alloc(static_cast<size_t>(hit_cap) * sizeof(int32_t));
        NC_CUDA_CHECK(cudaEventCreateWithFlags(&sl.ev_h2d, cudaEventDisableTiming));
        NC_CUDA_CHECK(cudaEventCreateWithFlags(&sl.ev_comp, cudaEventDisableTiming));
      }
    }
  }

  // Allocate Dynamic LFU VRAM Hot-Expert Cache from remaining free VRAM!
  if ((m.n_moe_layers > 0 || m.mtp.active) && max_exp_up_bytes > 0 && max_exp_dn_bytes > 0 && m.cfg.expert_vram_bytes != 0) {
    NC_CUDA_CHECK(cudaMemGetInfo(&free_vram, &total_vram));
    const size_t slot_stride =
        (((max_exp_up_bytes + 255) / 256) * 256 + ((max_exp_dn_bytes + 255) / 256) * 256);
    uint64_t budget = 0;
    if (m.cfg.expert_vram_bytes > 0) {
      budget = static_cast<uint64_t>(m.cfg.expert_vram_bytes);
      if (free_vram > m.cfg.vram_margin_bytes) {
        budget = std::min<uint64_t>(budget, free_vram - m.cfg.vram_margin_bytes);
      } else {
        budget = 0;
      }
    } else if (free_vram > m.cfg.vram_margin_bytes) {
      budget = free_vram - m.cfg.vram_margin_bytes;
    }
    const int max_total_exps = (m.n_moe_layers + (m.mtp.active ? 1 : 0)) * m.hp.n_expert;
    const int cap = static_cast<int>(std::min<uint64_t>(budget / slot_stride, static_cast<uint64_t>(max_total_exps)));
    if (cap > 0) {
      m.exp_cache.init(cap, max_exp_up_bytes, max_exp_dn_bytes);
      m.st.expert_cache_slots = cap;
      m.st.expert_cache_vram_bytes = m.exp_cache.pool.bytes;
    }
  }
}

Engine::~Engine() = default;

const model::HParams& Engine::hp() const { return impl_->hp; }
const EngineConfig& Engine::config() const { return impl_->cfg; }
bool Engine::has_mtp() const { return impl_->mtp.active; }

EngineStats Engine::stats() const {
  EngineStats out = impl_->st;
  out.expert_hits = impl_->a_expert_hits.load(std::memory_order_relaxed);
  out.expert_misses = impl_->a_expert_misses.load(std::memory_order_relaxed);
  out.expert_admits = impl_->a_expert_admits.load(std::memory_order_relaxed);
  out.expert_streamed_jobs = impl_->a_expert_streamed_jobs.load(std::memory_order_relaxed);
  out.expert_d2d_admits = impl_->a_expert_d2d_admits.load(std::memory_order_relaxed);
  out.mtp_drafted = impl_->a_mtp_drafted.load(std::memory_order_relaxed);
  out.mtp_accepted = impl_->a_mtp_accepted.load(std::memory_order_relaxed);
  out.mtp_steps = impl_->a_mtp_steps.load(std::memory_order_relaxed);
  return out;
}

int Engine::open_slot() {
  for (int i = 0; i < static_cast<int>(impl_->slots.size()); ++i) {
    if (!impl_->slots[static_cast<size_t>(i)].open) {
      impl_->slots[static_cast<size_t>(i)].open = true;
      reset_slot(i);
      return i;
    }
  }
  return -1;
}

void Engine::close_slot(int slot) {
  if (slot < 0 || slot >= static_cast<int>(impl_->slots.size())) return;
  if (impl_->pending_spec.active && impl_->pending_spec.slot_id == slot) {
    impl_->pending_spec.active = false;
  }
  impl_->slots[static_cast<size_t>(slot)].open = false;
  impl_->slots[static_cast<size_t>(slot)].pos = 0;
  impl_->slots[static_cast<size_t>(slot)].mtp_pos = 0;
}

void Engine::reset_slot(int slot) {
  NC_CUDA_CHECK(cudaSetDevice(impl_->cfg.device));
  auto& sl = impl_->slots.at(static_cast<size_t>(slot));
  if (impl_->pending_spec.active && impl_->pending_spec.slot_id == slot) {
    impl_->pending_spec.active = false;
  }
  sl.pos = 0;
  sl.mtp_pos = 0;
  for (auto& b : sl.conv_state) b.zero(impl_->compute_stream);
  for (auto& b : sl.gdp_state) b.zero(impl_->compute_stream);
  if (impl_->mtp.active) sl.pending_h.zero(impl_->compute_stream);
  NC_CUDA_CHECK(cudaStreamSynchronize(impl_->compute_stream));
}

int Engine::position(int slot) const {
  return impl_->slots.at(static_cast<size_t>(slot)).pos;
}

std::vector<float> Engine::decode_one(int slot, int32_t token) {
  if (impl_->pending_spec.active) fail("nemochonk engine: uncommitted speculative verification pending");
  std::vector<float> logits;
  impl_->run_chunk(slot, &token, 1, true, &logits);
  return logits;
}

int32_t Engine::decode_one_argmax(int slot, int32_t token) {
  if (impl_->pending_spec.active) fail("nemochonk engine: uncommitted speculative verification pending");
  int32_t tok = 0;
  impl_->run_chunk(slot, &token, 1, false, nullptr, &tok);
  return tok;
}

std::vector<int32_t> Engine::decode_spec_greedy(int slot, int32_t root_token, int max_draft) {
  auto& m = *impl_;
  if (m.pending_spec.active) fail("nemochonk engine: uncommitted speculative verification pending");
  NC_CUDA_CHECK(cudaSetDevice(m.cfg.device));
  auto& sl = m.slots.at(static_cast<size_t>(slot));
  if (!sl.open) fail("nemochonk engine: slot {} is not open", slot);

  if (!m.mtp.active) {
    return {decode_one_argmax(slot, root_token)};
  }
  const int req_k = (max_draft >= 0) ? std::min(max_draft, m.mtp.max_draft_k) : m.mtp.max_draft_k;
  const int avail = m.cfg.max_context - sl.pos - 1;
  const int k = std::min(req_k, std::max(0, avail));
  if (k <= 0) {
    return {decode_one_argmax(slot, root_token)};
  }

  const int pos0 = sl.pos;
  const int H = m.hp.n_embd;
  std::vector<int32_t> drafts;
  drafts.reserve(static_cast<size_t>(k));

  // Step A: Draft up to k tokens via embedded blk.{n_layer} MTP
  int32_t cur_tok = root_token;
  const float* cur_h = sl.pending_h.as<float>();
  const bool check_prob = (m.cfg.mtp_p_min > 0.0f);
  for (int step = 0; step < k; ++step) {
    int32_t d_tok = 0;
    float d_prob = 1.0f;
    m.run_mtp_chunk(sl, &cur_tok, cur_h, pos0 + step, 1, &d_tok, check_prob ? &d_prob : nullptr);
    if (check_prob && d_prob < m.cfg.mtp_p_min) break;
    drafts.push_back(d_tok);
    if (step + 1 < k) {
      NC_CUDA_CHECK(cudaMemcpyAsync(m.d_mtp_h_in.ptr, m.d_mtp_h_out.ptr,
                                    static_cast<size_t>(H) * sizeof(float),
                                    cudaMemcpyDeviceToDevice, m.compute_stream));
      cur_h = m.d_mtp_h_in.as<float>();
      cur_tok = d_tok;
    }
  }
  const int n_dft = static_cast<int>(drafts.size());
  if (n_dft == 0) {
    // MTP pos0 was already written with exact (root_token, pending_h) during step 0!
    // Run 1-token verify and commit 0 drafts cleanly.
    int32_t tgt_tok = 0;
    m.run_chunk(slot, &root_token, 1, false, nullptr, &tgt_tok, /*verify_mode=*/true);
    NC_CUDA_CHECK(cudaMemcpyAsync(sl.pending_h.ptr, m.d_verify_h.ptr,
                                  static_cast<size_t>(H) * sizeof(float),
                                  cudaMemcpyDeviceToDevice, m.compute_stream));
    sl.mtp_pos = pos0 + 1;
    m.a_mtp_steps.fetch_add(1, std::memory_order_relaxed);
    return {tgt_tok};
  }

  // Step B: Verify [root_token, d_0 .. d_{n_dft-1}] in ONE batched target forward pass
  std::vector<int32_t> vtoks;
  vtoks.reserve(static_cast<size_t>(1 + n_dft));
  vtoks.push_back(root_token);
  vtoks.insert(vtoks.end(), drafts.begin(), drafts.end());
  const int T = 1 + n_dft;

  std::vector<int32_t> tgt_toks(static_cast<size_t>(T), 0);
  m.run_chunk(slot, vtoks.data(), T, false, nullptr, tgt_toks.data(), /*verify_mode=*/true);

  // Exact greedy acceptance
  int accepted = 0;
  for (int i = 0; i < n_dft; ++i) {
    if (tgt_toks[static_cast<size_t>(i)] == drafts[static_cast<size_t>(i)]) {
      ++accepted;
    } else {
      break;
    }
  }
  m.a_mtp_drafted.fetch_add(static_cast<uint64_t>(n_dft), std::memory_order_relaxed);
  m.a_mtp_accepted.fetch_add(static_cast<uint64_t>(accepted), std::memory_order_relaxed);
  m.a_mtp_steps.fetch_add(1, std::memory_order_relaxed);

  // Step C: Exact GDP/KV/MTP rollback to pos0 + accepted + 1
  if (accepted < n_dft) {
    const int ssm_h = m.hp.ssm_group;
    const int ssm_d = m.hp.ssm_state;
    const int ssm_vd = m.hp.ssm_inner / ssm_h;
    const int channels = ssm_h * (ssm_d + m.hp.ssm_householder_count * (ssm_d + ssm_vd));
    const size_t conv_bytes = static_cast<size_t>(m.hp.ssm_conv_kernel - 1) * channels * sizeof(float);
    const size_t gdp_bytes = static_cast<size_t>(ssm_h) * ssm_vd * ssm_d * sizeof(float);
    for (int g = 0; g < m.n_gdp_layers; ++g) {
      const size_t gi = static_cast<size_t>(g);
      NC_CUDA_CHECK(cudaMemcpyAsync(sl.conv_state[gi].ptr,
                                    m.ckpt_conv[gi].as<uint8_t>() + static_cast<size_t>(accepted) * conv_bytes,
                                    conv_bytes, cudaMemcpyDeviceToDevice, m.compute_stream));
      NC_CUDA_CHECK(cudaMemcpyAsync(sl.gdp_state[gi].ptr,
                                    m.ckpt_gdp[gi].as<uint8_t>() + static_cast<size_t>(accepted) * gdp_bytes,
                                    gdp_bytes, cudaMemcpyDeviceToDevice, m.compute_stream));
    }
  }
  sl.pos = pos0 + accepted + 1;
  NC_CUDA_CHECK(cudaMemcpyAsync(sl.pending_h.ptr,
                                m.d_verify_h.as<float>() + static_cast<size_t>(accepted) * H,
                                static_cast<size_t>(H) * sizeof(float),
                                cudaMemcpyDeviceToDevice, m.compute_stream));
  // MTP KV pos0 already holds exact (root_token, old pending_h); refresh positions [pos0+1 .. pos0+accepted] with exact h_tgt!
  if (accepted > 0) {
    m.run_mtp_chunk(sl, drafts.data(), m.d_verify_h.as<float>(), pos0 + 1, accepted, nullptr, nullptr);
  }
  sl.mtp_pos = pos0 + accepted + 1;

  std::vector<int32_t> out;
  out.reserve(static_cast<size_t>(accepted + 1));
  for (int i = 0; i < accepted; ++i) out.push_back(drafts[static_cast<size_t>(i)]);
  out.push_back(tgt_toks[static_cast<size_t>(accepted)]);
  return out;
}

SpecVerifyBatch Engine::spec_draft_and_verify(int slot, int32_t root_token, int max_draft) {
  auto& m = *impl_;
  NC_CUDA_CHECK(cudaSetDevice(m.cfg.device));
  auto& sl = m.slots.at(static_cast<size_t>(slot));
  if (!sl.open) fail("nemochonk engine: slot {} is not open", slot);
  if (m.pending_spec.active) fail("nemochonk engine: previous spec_draft_and_verify was not committed");

  SpecVerifyBatch res;
  const int req_k = (max_draft >= 0) ? std::min(max_draft, m.mtp.max_draft_k) : m.mtp.max_draft_k;
  const int avail = m.cfg.max_context - sl.pos - 1;
  const int k = m.mtp.active ? std::min(req_k, std::max(0, avail)) : 0;
  if (k <= 0) {
    res.target_logits = decode_one(slot, root_token);
    m.pending_spec.active = false;
    return res;
  }

  const int pos0 = sl.pos;
  const int H = m.hp.n_embd;
  int32_t cur_tok = root_token;
  const float* cur_h = sl.pending_h.as<float>();
  for (int step = 0; step < k; ++step) {
    int32_t d_tok = 0;
    float d_prob = 0.0f;
    m.run_mtp_chunk(sl, &cur_tok, cur_h, pos0 + step, 1, &d_tok, &d_prob);
    if (m.cfg.mtp_p_min > 0.0f && d_prob < m.cfg.mtp_p_min) break;
    res.drafts.push_back(d_tok);
    res.draft_probs.push_back(d_prob);
    if (step + 1 < k) {
      NC_CUDA_CHECK(cudaMemcpyAsync(m.d_mtp_h_in.ptr, m.d_mtp_h_out.ptr,
                                    static_cast<size_t>(H) * sizeof(float),
                                    cudaMemcpyDeviceToDevice, m.compute_stream));
      cur_h = m.d_mtp_h_in.as<float>();
      cur_tok = d_tok;
    }
  }

  std::vector<int32_t> vtoks;
  vtoks.reserve(1 + res.drafts.size());
  vtoks.push_back(root_token);
  vtoks.insert(vtoks.end(), res.drafts.begin(), res.drafts.end());
  m.run_chunk(slot, vtoks.data(), static_cast<int>(vtoks.size()), true, &res.target_logits, nullptr, /*verify_mode=*/true);

  m.pending_spec.active = true;
  m.pending_spec.slot_id = slot;
  m.pending_spec.pos0 = pos0;
  m.pending_spec.drafts = res.drafts;
  return res;
}

void Engine::spec_commit(int slot, int accepted_drafts) {
  auto& m = *impl_;
  if (!m.pending_spec.active) return;  // fallback T=1 path already committed
  if (m.pending_spec.slot_id != slot) fail("nemochonk engine: spec_commit slot mismatch");
  NC_CUDA_CHECK(cudaSetDevice(m.cfg.device));
  auto& sl = m.slots.at(static_cast<size_t>(slot));

  const int n_dft = static_cast<int>(m.pending_spec.drafts.size());
  if (accepted_drafts < 0 || accepted_drafts > n_dft) {
    fail("nemochonk engine: spec_commit accepted {} out of range [0..{}]", accepted_drafts, n_dft);
  }
  const int pos0 = m.pending_spec.pos0;
  const int H = m.hp.n_embd;

  if (n_dft > 0) {
    m.a_mtp_drafted.fetch_add(static_cast<uint64_t>(n_dft), std::memory_order_relaxed);
    m.a_mtp_accepted.fetch_add(static_cast<uint64_t>(accepted_drafts), std::memory_order_relaxed);
  }
  m.a_mtp_steps.fetch_add(1, std::memory_order_relaxed);

  if (accepted_drafts < n_dft) {
    const int ssm_h = m.hp.ssm_group;
    const int ssm_d = m.hp.ssm_state;
    const int ssm_vd = m.hp.ssm_inner / ssm_h;
    const int channels = ssm_h * (ssm_d + m.hp.ssm_householder_count * (ssm_d + ssm_vd));
    const size_t conv_bytes = static_cast<size_t>(m.hp.ssm_conv_kernel - 1) * channels * sizeof(float);
    const size_t gdp_bytes = static_cast<size_t>(ssm_h) * ssm_vd * ssm_d * sizeof(float);
    for (int g = 0; g < m.n_gdp_layers; ++g) {
      const size_t gi = static_cast<size_t>(g);
      NC_CUDA_CHECK(cudaMemcpyAsync(sl.conv_state[gi].ptr,
                                    m.ckpt_conv[gi].as<uint8_t>() + static_cast<size_t>(accepted_drafts) * conv_bytes,
                                    conv_bytes, cudaMemcpyDeviceToDevice, m.compute_stream));
      NC_CUDA_CHECK(cudaMemcpyAsync(sl.gdp_state[gi].ptr,
                                    m.ckpt_gdp[gi].as<uint8_t>() + static_cast<size_t>(accepted_drafts) * gdp_bytes,
                                    gdp_bytes, cudaMemcpyDeviceToDevice, m.compute_stream));
    }
  }
  sl.pos = pos0 + accepted_drafts + 1;
  NC_CUDA_CHECK(cudaMemcpyAsync(sl.pending_h.ptr,
                                m.d_verify_h.as<float>() + static_cast<size_t>(accepted_drafts) * H,
                                static_cast<size_t>(H) * sizeof(float),
                                cudaMemcpyDeviceToDevice, m.compute_stream));
  if (accepted_drafts > 0) {
    m.run_mtp_chunk(sl, m.pending_spec.drafts.data(), m.d_verify_h.as<float>(), pos0 + 1, accepted_drafts, nullptr, nullptr);
  }
  sl.mtp_pos = pos0 + accepted_drafts + 1;
  m.pending_spec.active = false;
}

void Engine::spec_abort(int slot) {
  auto& m = *impl_;
  if (!m.pending_spec.active || m.pending_spec.slot_id != slot) return;
  // Roll back to root-only state (0 drafts accepted) and release pending transaction cleanly.
  spec_commit(slot, 0);
}

std::vector<float> Engine::prefill(int slot, const std::vector<int32_t>& tokens, bool want_logits) {
  if (impl_->pending_spec.active) fail("nemochonk engine: uncommitted speculative verification pending");
  std::vector<float> logits;
  const int n = static_cast<int>(tokens.size());
  for (int off = 0; off < n; off += impl_->max_T) {
    const int chunk = std::min(impl_->max_T, n - off);
    const bool is_last = (off + chunk == n);
    impl_->run_chunk(slot, tokens.data() + off, chunk, want_logits && is_last, is_last ? &logits : nullptr);
  }
  return logits;
}

SlotSnapshot Engine::save_slot(int slot) const {
  if (impl_->pending_spec.active) fail("nemochonk engine: cannot save_slot while speculative verification is pending");
  NC_CUDA_CHECK(cudaSetDevice(impl_->cfg.device));
  const auto& sl = impl_->slots.at(static_cast<size_t>(slot));
  if (!sl.open) fail("nemochonk engine: save_slot on closed slot {}", slot);
  NC_CUDA_CHECK(cudaStreamSynchronize(impl_->compute_stream));

  const size_t kv_elem = impl_->cfg.kv_fp32 ? sizeof(float) : sizeof(__half);
  const size_t kv_used_bytes = static_cast<size_t>(sl.pos) * impl_->hp.n_head_kv * impl_->hp.key_length * kv_elem;
  const size_t ix_used_bytes = static_cast<size_t>(sl.pos) * impl_->hp.indexer_key_length * kv_elem;

  size_t total = 0;
  for (const auto& b : sl.conv_state) total += b.bytes;
  for (const auto& b : sl.gdp_state) total += b.bytes;
  total += static_cast<size_t>(impl_->n_mqa_layers) * (kv_used_bytes * 2 + ix_used_bytes);
  if (impl_->mtp.active) {
    total += kv_used_bytes * 2 + ix_used_bytes + sl.pending_h.bytes;
  }

  SlotSnapshot snap;
  snap.pos = sl.pos;
  snap.bytes.resize(total);
  uint8_t* dst = snap.bytes.data();
  for (const auto& b : sl.conv_state) {
    NC_CUDA_CHECK(cudaMemcpy(dst, b.ptr, b.bytes, cudaMemcpyDeviceToHost));
    dst += b.bytes;
  }
  for (const auto& b : sl.gdp_state) {
    NC_CUDA_CHECK(cudaMemcpy(dst, b.ptr, b.bytes, cudaMemcpyDeviceToHost));
    dst += b.bytes;
  }
  for (int q = 0; q < impl_->n_mqa_layers; ++q) {
    if (kv_used_bytes) {
      NC_CUDA_CHECK(cudaMemcpy(dst, sl.k_cache[static_cast<size_t>(q)].ptr, kv_used_bytes, cudaMemcpyDeviceToHost));
      dst += kv_used_bytes;
      NC_CUDA_CHECK(cudaMemcpy(dst, sl.v_cache[static_cast<size_t>(q)].ptr, kv_used_bytes, cudaMemcpyDeviceToHost));
      dst += kv_used_bytes;
    }
    if (ix_used_bytes) {
      NC_CUDA_CHECK(cudaMemcpy(dst, sl.idx_k_cache[static_cast<size_t>(q)].ptr, ix_used_bytes, cudaMemcpyDeviceToHost));
      dst += ix_used_bytes;
    }
  }
  if (impl_->mtp.active) {
    if (kv_used_bytes) {
      NC_CUDA_CHECK(cudaMemcpy(dst, sl.mtp_k_cache.ptr, kv_used_bytes, cudaMemcpyDeviceToHost));
      dst += kv_used_bytes;
      NC_CUDA_CHECK(cudaMemcpy(dst, sl.mtp_v_cache.ptr, kv_used_bytes, cudaMemcpyDeviceToHost));
      dst += kv_used_bytes;
    }
    if (ix_used_bytes) {
      NC_CUDA_CHECK(cudaMemcpy(dst, sl.mtp_idx_k_cache.ptr, ix_used_bytes, cudaMemcpyDeviceToHost));
      dst += ix_used_bytes;
    }
    NC_CUDA_CHECK(cudaMemcpy(dst, sl.pending_h.ptr, sl.pending_h.bytes, cudaMemcpyDeviceToHost));
    dst += sl.pending_h.bytes;
  }
  return snap;
}

void Engine::load_slot(int slot, const SlotSnapshot& snap) {
  if (impl_->pending_spec.active) fail("nemochonk engine: cannot load_slot while speculative verification is pending");
  NC_CUDA_CHECK(cudaSetDevice(impl_->cfg.device));
  auto& sl = impl_->slots.at(static_cast<size_t>(slot));
  if (!sl.open) fail("nemochonk engine: load_slot on closed slot {}", slot);
  if (snap.pos < 0 || snap.pos > impl_->cfg.max_context) {
    fail("nemochonk engine: snapshot pos {} out of range [0..{}]", snap.pos, impl_->cfg.max_context);
  }
  NC_CUDA_CHECK(cudaStreamSynchronize(impl_->compute_stream));

  const size_t kv_elem = impl_->cfg.kv_fp32 ? sizeof(float) : sizeof(__half);
  const size_t kv_used_bytes = static_cast<size_t>(snap.pos) * impl_->hp.n_head_kv * impl_->hp.key_length * kv_elem;
  const size_t ix_used_bytes = static_cast<size_t>(snap.pos) * impl_->hp.indexer_key_length * kv_elem;

  size_t expected = 0;
  for (const auto& b : sl.conv_state) expected += b.bytes;
  for (const auto& b : sl.gdp_state) expected += b.bytes;
  expected += static_cast<size_t>(impl_->n_mqa_layers) * (kv_used_bytes * 2 + ix_used_bytes);
  if (impl_->mtp.active) {
    expected += kv_used_bytes * 2 + ix_used_bytes + sl.pending_h.bytes;
  }
  if (snap.bytes.size() != expected) {
    fail("nemochonk engine: snapshot size mismatch ({} != {})", snap.bytes.size(), expected);
  }

  const uint8_t* src = snap.bytes.data();
  for (auto& b : sl.conv_state) {
    NC_CUDA_CHECK(cudaMemcpy(b.ptr, src, b.bytes, cudaMemcpyHostToDevice));
    src += b.bytes;
  }
  for (auto& b : sl.gdp_state) {
    NC_CUDA_CHECK(cudaMemcpy(b.ptr, src, b.bytes, cudaMemcpyHostToDevice));
    src += b.bytes;
  }
  for (int q = 0; q < impl_->n_mqa_layers; ++q) {
    if (kv_used_bytes) {
      NC_CUDA_CHECK(cudaMemcpy(sl.k_cache[static_cast<size_t>(q)].ptr, src, kv_used_bytes, cudaMemcpyHostToDevice));
      src += kv_used_bytes;
      NC_CUDA_CHECK(cudaMemcpy(sl.v_cache[static_cast<size_t>(q)].ptr, src, kv_used_bytes, cudaMemcpyHostToDevice));
      src += kv_used_bytes;
    }
    if (ix_used_bytes) {
      NC_CUDA_CHECK(cudaMemcpy(sl.idx_k_cache[static_cast<size_t>(q)].ptr, src, ix_used_bytes, cudaMemcpyHostToDevice));
      src += ix_used_bytes;
    }
  }
  if (impl_->mtp.active) {
    if (kv_used_bytes) {
      NC_CUDA_CHECK(cudaMemcpy(sl.mtp_k_cache.ptr, src, kv_used_bytes, cudaMemcpyHostToDevice));
      src += kv_used_bytes;
      NC_CUDA_CHECK(cudaMemcpy(sl.mtp_v_cache.ptr, src, kv_used_bytes, cudaMemcpyHostToDevice));
      src += kv_used_bytes;
    }
    if (ix_used_bytes) {
      NC_CUDA_CHECK(cudaMemcpy(sl.mtp_idx_k_cache.ptr, src, ix_used_bytes, cudaMemcpyHostToDevice));
      src += ix_used_bytes;
    }
    NC_CUDA_CHECK(cudaMemcpy(sl.pending_h.ptr, src, sl.pending_h.bytes, cudaMemcpyHostToDevice));
    src += sl.pending_h.bytes;
    sl.mtp_pos = snap.pos;
  }
  sl.pos = snap.pos;
}

}  // namespace vx::nemochonk
