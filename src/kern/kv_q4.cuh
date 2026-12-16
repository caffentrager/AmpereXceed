#pragma once
// 4-bit KV cache (`KvMode::Q4`, `--kv q4 --opt-in kv_q4`):
// Orthonormal 256-point Walsh-Hadamard transform (H^T = H, H^2 = I) on Q & K + NVFP4 micro-scaled E2M1 codes
// (16 values per E4M3 scale byte = 9 B / 16 values = 4.50 bits/value; -71.9% KV VRAM vs FP16).
//
// Zero-attention-overhead orthogonality trick:
//   - Prep (qsa_prep / pf_qsa_prep / tree_qsa_prep / r5_qsa_phase1_prep):
//       q' = H_256(q) -> written to q_out (used solely for Q . K^T dot products)
//       k' = H_256(k) -> quantized to per-16 E4M3 NVFP4 in K cache
//       v  -> quantized directly to per-16 E4M3 NVFP4 in V cache (fine-grained 16-elem micro-scales handle V cleanly)
//   - Attention (all decode, split-K, R5 mega-kernel, tree-spec, FA2, Sparse-QSA, TC prefill kernels):
//       q' . dequant(k'_t) == (H q) . (H k) == q . k   with ZERO Hadamard code inside any attention kernel,
//       sum p_t * dequant(v_t) -> directly fed to fused sigmoid(qg) output gate with ZERO inverse Hadamard!
//   - 100% compatible with DFlash2/MTP speculative tree verification (M=16/32) and CoW Paged KV.
//
// Layout:
//   - codes (`uint8_t*`): 2 E2M1 nibbles per byte (low nibble = even element, high nibble = odd element),
//     offset `e >> 1` for element index `e` (where `e` is always even / 8-aligned in vector loads).
//   - scales (`uint8_t*` stored in `P.k_scale`/`P.v_scale` buffer): 1 E4M3 byte per 16 elements (`e >> 4`).

#include <cuda_fp16.h>

#include <cmath>
#include <cstdint>

#include "core/kv_mode.h"
#include "quant/nvfp4.h"

namespace vx::kern {

inline constexpr uint32_t kKvTypeQ4 = 54;   // NVFP4 ggml type id (E4M3 per-16 + E2M1 nibbles)
inline constexpr int kKvQ4Group = 16;       // values per E4M3 micro-scale
inline constexpr int kKvQ4ScaleBytes = 1;   // 1 byte E4M3 scale per 16 values

// Nearest E2M1 4-bit code (magnitudes {0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0}, bit 3 = sign), ties to even.
__device__ __forceinline__ uint32_t kvq4_e2m1_code(float v) {
  const float a = fabsf(v);
  uint32_t m;
  if (a <= 0.25f) m = 0u;
  else if (a < 0.75f) m = 1u;
  else if (a <= 1.25f) m = 2u;
  else if (a < 1.75f) m = 3u;
  else if (a <= 2.5f) m = 4u;
  else if (a < 3.5f) m = 5u;
  else if (a <= 5.0f) m = 6u;
  else m = 7u;
  return m | ((__float_as_uint(v) >> 31) << 3);
}

// Decode E2M1 code via exact bit placement into FP16 (value * 2^-14), matching kv_fp4 arithmetic.
__device__ __forceinline__ float kvq4_e2m1_val14(uint32_t c) {
  return __half2float(__ushort_as_half(static_cast<unsigned short>(((c & 8u) << 12) | ((c & 7u) << 9))));
}

// Compute 1-byte E4M3 scale for a 16-element group whose max |x| is `amax`.
__device__ __forceinline__ uint8_t kvq4_scale_byte(float amax) {
  if (!isfinite(amax) || amax <= 0.0f) return 0u;
  const float s = fmaxf(amax, 6.0f * 0.001953125f) * (1.0f / 6.0f);
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
  uint16_t out = 0;
  asm("cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1;\n" : "=h"(out) : "f"(s), "f"(0.0f));
  return static_cast<uint8_t>(out & 0xffu);
#else
  return quant::nvfp::f32_to_e4m3_rn_satfinite(s);
#endif
}

__device__ __forceinline__ float kvq4_scale_f32(uint8_t sb) {
  if (sb == 0u) return 0.0f;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
  uint32_t h2 = 0;
  asm("cvt.rn.f16x2.e4m3x2 %0, %1;\n" : "=r"(h2) : "h"(static_cast<uint16_t>(sb)));
  const float s = __half2float(__ushort_as_half(static_cast<uint16_t>(h2 & 0xffffu)));
#else
  const float s = quant::nvfp::e4m3_to_f32(sb);
#endif
  return isfinite(s) ? s : 0.0f;
}

// In-place orthonormal 256-point Walsh-Hadamard transform on shared `x[0..255]` with 256 threads (`i = threadIdx.x`).
// Orthonormal (scale 1/sqrt(256) = 1/16) and self-inverse (H_256(H_256(x)) == x).
__device__ __forceinline__ void kvq4_hadamard256_inplace(float* x, int i) {
  if (!isfinite(x[i])) x[i] = 0.0f;
  __syncthreads();
#pragma unroll
  for (int h = 1; h < 256; h <<= 1) {
    const float a = x[i];
    const float b = x[i ^ h];
    __syncthreads();
    x[i] = (i & h) ? (b - a) : (a + b);
    __syncthreads();
  }
  x[i] *= 0.0625f;
  __syncthreads();
}

// In-place orthonormal 256-point Walsh-Hadamard transform on shared `x[0..255]` with 128 threads (`tid = 0..127`,
// used by `r5_qsa_phase1_prep`). Bitwise equivalent to `kvq4_hadamard256_inplace`.
__device__ __forceinline__ void kvq4_hadamard256_inplace128(float* x, int tid) {
  if (!isfinite(x[tid])) x[tid] = 0.0f;
  if (!isfinite(x[tid + 128])) x[tid + 128] = 0.0f;
  __syncthreads();
#pragma unroll
  for (int h = 1; h < 128; h <<= 1) {
    const float a0 = x[tid], b0 = x[tid ^ h];
    const float a1 = x[tid + 128], b1 = x[(tid ^ h) + 128];
    __syncthreads();
    x[tid] = (tid & h) ? (b0 - a0) : (a0 + b0);
    x[tid + 128] = (tid & h) ? (b1 - a1) : (a1 + b1);
    __syncthreads();
  }
  const float a = x[tid];
  const float b = x[tid + 128];
  x[tid] = (a + b) * 0.0625f;
  x[tid + 128] = (a - b) * 0.0625f;
  __syncthreads();
}

// Orthonormal 256-point Walsh-Hadamard transform over blockDim.x == 256 threads using shared scratch `sh[256]`.
__device__ __forceinline__ float kvq4_hadamard256_block(float y, float* sh, int i) {
  __syncthreads();
  sh[i] = isfinite(y) ? y : 0.0f;
  __syncthreads();
  kvq4_hadamard256_inplace(sh, i);
  return sh[i];
}

// Warp-level orthonormal 256-point Walsh-Hadamard transform: 32 lanes each holding 8 consecutive elements
// `v[0..7]` covering indices `[lane*8 .. lane*8 + 7]`. Zero shared memory, 5 warp XOR shuffles!
__device__ __forceinline__ void kvq4_hadamard256_warp8(float (&v)[8], int lane) {
  // Stages 0, 1, 2 (strides 1, 2, 4) purely in registers!
  float a0 = v[0] + v[1], a1 = v[0] - v[1];
  float a2 = v[2] + v[3], a3 = v[2] - v[3];
  float a4 = v[4] + v[5], a5 = v[4] - v[5];
  float a6 = v[6] + v[7], a7 = v[6] - v[7];

  float b0 = a0 + a2, b1 = a1 + a3, b2 = a0 - a2, b3 = a1 - a3;
  float b4 = a4 + a6, b5 = a5 + a7, b6 = a4 - a6, b7 = a5 - a7;

  v[0] = b0 + b4; v[1] = b1 + b5; v[2] = b2 + b6; v[3] = b3 + b7;
  v[4] = b0 - b4; v[5] = b1 - b5; v[6] = b2 - b6; v[7] = b3 - b7;

  // Stages 3..7 (strides 8, 16, 32, 64, 128 -> lane XOR masks 1, 2, 4, 8, 16)
#pragma unroll
  for (int mask = 1; mask <= 16; mask <<= 1) {
    const bool hi = (lane & mask) != 0;
#pragma unroll
    for (int k = 0; k < 8; ++k) {
      const float peer = __shfl_xor_sync(0xffffffffu, v[k], mask);
      v[k] = hi ? (peer - v[k]) : (v[k] + peer);
    }
  }
#pragma unroll
  for (int k = 0; k < 8; ++k) v[k] *= 0.0625f;
}

// Store one 256-element head row (threadIdx.x = 0..255) directly into NVFP4 codes + E4M3 scales (no Hadamard;
// caller rotates K via `kvq4_hadamard256_inplace` beforehand and passes V directly). Zero SMEM, zero barriers.
__device__ __forceinline__ void kvq4_store_row_nohad(uint8_t* codes, uint8_t* scales, int64_t e0, float x) {
  const int i = threadIdx.x;
  const float y = isfinite(x) ? x : 0.0f;
  // 16-lane subgroup amax reduction (no barriers needed: 16 <= warpSize).
  float amax = fabsf(y);
#pragma unroll
  for (int o = 8; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o, 16));
  const uint8_t sb = kvq4_scale_byte(amax);
  const float s = kvq4_scale_f32(sb);
  const uint32_t q = (s > 0.0f) ? kvq4_e2m1_code(fminf(fmaxf(y / s, -6.0f), 6.0f)) : 0u;
  const uint32_t q_hi = __shfl_down_sync(0xffffffffu, q, 1);
  if ((i & 1) == 0) {
    codes[(e0 + i) >> 1] = static_cast<uint8_t>((q & 0xfu) | ((q_hi & 0xfu) << 4));
  }
  if ((i & 15) == 0) {
    scales[(e0 + i) >> 4] = sb;
  }
}

// Store one 256-element head row with 128 threads (4 warps x 32 lanes; each lane stores `y0` at `warp*64 + lane`
// and `y1` at `warp*64 + 32 + lane`), matching `r5_qsa_kvq8_store_row128` calling convention. Zero SMEM, zero barriers.
__device__ __forceinline__ void kvq4_store_row_nohad128(
    uint8_t* codes, uint8_t* scales, int64_t e0, float x0, float x1, int warp, int lane) {
  auto store32 = [&](int64_t base, float x) {
    const float y = isfinite(x) ? x : 0.0f;
    float amax = fabsf(y);
#pragma unroll
    for (int o = 8; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o, 16));
    const uint8_t sb = kvq4_scale_byte(amax);
    const float s = kvq4_scale_f32(sb);
    const uint32_t q = (s > 0.0f) ? kvq4_e2m1_code(fminf(fmaxf(y / s, -6.0f), 6.0f)) : 0u;
    const uint32_t q_hi = __shfl_down_sync(0xffffffffu, q, 1);
    const int64_t idx = base + lane;
    if ((lane & 1) == 0) {
      codes[idx >> 1] = static_cast<uint8_t>((q & 0xfu) | ((q_hi & 0xfu) << 4));
    }
    if ((lane & 15) == 0) {
      scales[idx >> 4] = sb;
    }
  };
  const int64_t base0 = e0 + static_cast<int64_t>(warp) * 64;
  store32(base0, x0);
  store32(base0 + 32, x1);
}

// Store one 256-element head row (threadIdx.x = 0..255) into NVFP4 codes + E4M3 scales after 256-pt Hadamard.
// `sh` must hold at least 256 floats of shared memory.
__device__ __forceinline__ void kvq4_store_row(uint8_t* codes, uint8_t* scales, int64_t e0, float x, float* sh) {
  const float y = kvq4_hadamard256_block(x, sh, threadIdx.x);
  kvq4_store_row_nohad(codes, scales, e0, y);
}

// Load 8 consecutive elements starting at `e` (e % 8 == 0, stays inside one 16-element scale group) as floats.
__device__ __forceinline__ void kvq4_load8(const uint8_t* codes, const uint8_t* scales, int64_t e, float (&f)[8]) {
  const uint32_t packed = __ldg(reinterpret_cast<const uint32_t*>(codes + (e >> 1)));
  const uint8_t sb = __ldg(scales + (e >> 4));
  const float s = kvq4_scale_f32(sb) * 16384.0f;
#pragma unroll
  for (int k = 0; k < 4; ++k) {
    const uint32_t b = (packed >> (8 * k)) & 0xffu;
    f[2 * k]     = kvq4_e2m1_val14(b & 0xfu) * s;
    f[2 * k + 1] = kvq4_e2m1_val14(b >> 4) * s;
  }
}

// Load 8 consecutive elements starting at `e` (e % 8 == 0) as 4 half2 words (for FP16 tensor-core prefill).
__device__ __forceinline__ uint4 kvq4_half8(const uint8_t* codes, const uint8_t* scales, int64_t e) {
  float f[8];
  kvq4_load8(codes, scales, e, f);
  __half2 h[4];
#pragma unroll
  for (int k = 0; k < 4; ++k) {
    h[k] = __floats2half2_rn(f[2 * k], f[2 * k + 1]);
  }
  uint4 out;
  out.x = *reinterpret_cast<const uint32_t*>(&h[0]);
  out.y = *reinterpret_cast<const uint32_t*>(&h[1]);
  out.z = *reinterpret_cast<const uint32_t*>(&h[2]);
  out.w = *reinterpret_cast<const uint32_t*>(&h[3]);
  return out;
}

// Single element access (for diagnostic/scalar fallback paths).
__device__ __forceinline__ float kvq4_get(const uint8_t* codes, const uint8_t* scales, int64_t e) {
  const uint8_t b = __ldg(codes + (e >> 1));
  const uint32_t c = (e & 1) ? static_cast<uint32_t>(b >> 4) : static_cast<uint32_t>(b & 0xfu);
  const float s = kvq4_scale_f32(__ldg(scales + (e >> 4))) * 16384.0f;
  return kvq4_e2m1_val14(c) * s;
}

// Host helpers for `dump_kv`: dequantize NVFP4 element and apply inverse orthonormal 256-pt Hadamard on K.
inline float kvq4_dequant_elem_host(const uint8_t* codes, const uint8_t* scales, size_t e) {
  static constexpr float kE2M1Mag[8] = {0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f};
  const uint8_t b = codes[e >> 1];
  const uint32_t c = (e & 1u) ? static_cast<uint32_t>(b >> 4) : static_cast<uint32_t>(b & 0xfu);
  const uint8_t sb = scales[e >> 4];
  if (sb == 0u) return 0.0f;
  const float s = quant::nvfp::e4m3_to_f32(sb);
  if (!std::isfinite(s)) return 0.0f;
  const float mag = kE2M1Mag[c & 7u] * s;
  return (c & 8u) ? -mag : mag;
}

inline void kvq4_hadamard256_host(float* x) {
  for (int h = 1; h < 256; h <<= 1) {
    for (int i = 0; i < 256; i += (h << 1)) {
      for (int j = 0; j < h; ++j) {
        const float a = x[i + j];
        const float b = x[i + j + h];
        x[i + j] = a + b;
        x[i + j + h] = a - b;
      }
    }
  }
  for (int i = 0; i < 256; ++i) x[i] *= 0.0625f;
}

}  // namespace vx::kern
