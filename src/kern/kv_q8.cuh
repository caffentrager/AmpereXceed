#pragma once
// KV int8 (opt-in build VX_KV_INT8, registry feature "kv_int8", lossy - evaluated via the quality gate):
// the QSA layers' K and V stored as int8 codes with one fp16 scale per 64 values of one (token, KV head) -
// format after Strata (commit 8183c6b6, include/strata/kernels/kv_q8.hpp, src/kernels/cuda/kv_q8.cu; MIT
// (c) 2026 Niko1221 and the Strata contributors):
//   scale = fp16(max |x| / 127) over the 64 values, code = clamp(rint(x / s), -127, 127) with s = the STORED scale
// Read back as code * s in fp32 - exact (8 x 11 significant bits); the TC prefill attention rounds that product to fp16
// for its fp16 attention fragments (kvq8_half8).
// Layout: codes in the fp16 / fp32 pools' element order (kv_index), the scale of element e at e >> 6 (64 values of a
// head never straddle a token or a head: hd % 64 == 0). Per QSA layer and token: kv_heads x hd x (K, V) bytes + 2 B
// per 64 values: 2 x 256 x 2 + 16 x 2 = 1,056 B (fp16 2,048 B); 12 layers = 12,672 B.
#include <cuda_fp16.h>

#include <cstdint>

#include "core/kv_mode.h"
#include "quant/nvfp4.h"

namespace vx::kern {

inline constexpr uint32_t kKvTypeI8 = 24;       // ggml I8: the KV pair id of the int8 store (registry kv_format(I8, I8))
inline constexpr uint32_t kKvTypeFp8E4M3 = 25;  // FP8 (e4m3) KV store (hardware cvt on sm_89+, exact IEEE e4m3 fallback on sm_70)
inline constexpr int kKvQ8Group = 64;       // values per scale
inline constexpr int kKvQ8ScaleBytes = 2;   // fp16 scale per group (ledger: StateConfig::kv_group_scale_bytes)

__device__ __forceinline__ uint16_t kvq8_scale_bits(float amax) {
  if (!isfinite(amax) || amax <= 0.f) return 0u;
  const float sc = fminf(amax * (1.0f / 127.0f), 65504.0f);
  return __half_as_ushort(__float2half_rn(sc));
}
__device__ __forceinline__ int8_t kvq8_code(float x, float s) {
  if (!isfinite(x) || !isfinite(s) || !(s > 0.f)) return 0;
  int q = __float2int_rn(x / s);
  q = q < -127 ? -127 : (q > 127 ? 127 : q);
  return static_cast<int8_t>(q);
}
// Store one 64-value group per pair of warps of a block whose thread i holds value i of a 256-value head row (the QSA
// prep kernels: blockDim 256 = hd). Every thread of the block calls it (it has two barriers); sh = >= 8 floats of
// shared scratch. codes[e0 + i] = code, scales[(e0 + i) >> 6] = scale (thread i % 64 == 0).
__device__ __forceinline__ void kvq8_store_row(int8_t* codes, __half* scales, int64_t e0, float x, float* sh) {
  const int i = threadIdx.x, lane = i & 31, w = i >> 5;
  const float a = warp_max_pos_f32(fabsf(x));
  __syncthreads();  // sh may still be read by the caller's previous step
  if (lane == 0) sh[w] = a;
  __syncthreads();
  const float amax = fmaxf(sh[w & ~1], sh[w | 1]);  // the group's two warps, fixed order
  const uint16_t sb = kvq8_scale_bits(amax);
  const float s = __half2float(__ushort_as_half(sb));
  codes[e0 + i] = kvq8_code(x, s);
  if ((i & (kKvQ8Group - 1)) == 0) scales[(e0 + i) >> 6] = __ushort_as_half(sb);
}
// value e (any element) as float
__device__ __forceinline__ float kvq8_get(const int8_t* codes, const __half* scales, int64_t e) {
  const float s_raw = __half2float(scales[e >> 6]);
  const float s = isfinite(s_raw) ? s_raw : 0.0f;
  return static_cast<float>(codes[e]) * s;
}
// 8 consecutive values from e (e % 8 == 0: one group, 8-byte aligned) as floats
__device__ __forceinline__ void kvq8_load8(const int8_t* codes, const __half* scales, int64_t e, float (&f)[8]) {
  const uint2 c = __ldg(reinterpret_cast<const uint2*>(codes + e));
  const float s_raw = __half2float(__ldg(scales + (e >> 6)));
  const float s = isfinite(s_raw) ? s_raw : 0.0f;
#pragma unroll
  for (int k = 0; k < 4; ++k) {
    f[k] = static_cast<float>(static_cast<int8_t>(c.x >> (8 * k))) * s;
    f[4 + k] = static_cast<float>(static_cast<int8_t>(c.y >> (8 * k))) * s;
  }
}
// Fast zero-cancellation int8x8 -> 4 half2 words (IEEE-754 exact: 7-bit int8 * 11-bit fp16 scale <= 18 bits):
// raw = 1024 + (q + 128), h_int = raw - 1152 = exact q in [-128..127], out = h_int * scale.
__device__ __forceinline__ uint4 kvq8_u2_to_half8(uint32_t w0, uint32_t w1, __half scale) {
  const uint16_t sb = __half_as_ushort(scale);
  const __half s_clean = ((sb & 0x7c00u) == 0x7c00u) ? __ushort_as_half(0u) : scale;
  const __half2 sc2 = __halves2half2(s_clean, s_clean);
  const uint32_t c1152 = 0x64806480u;
  const __half2 h1152 = *reinterpret_cast<const __half2*>(&c1152);
  auto dec2 = [&](uint32_t ux, uint32_t sel) -> uint32_t {
    const uint32_t raw = __byte_perm(ux, 0x64646464u, sel);
    const __half2 h = __hmul2(__hsub2(*reinterpret_cast<const __half2*>(&raw), h1152), sc2);
    return *reinterpret_cast<const uint32_t*>(&h);
  };
  const uint32_t u0 = w0 ^ 0x80808080u;
  const uint32_t u1 = w1 ^ 0x80808080u;
  return make_uint4(dec2(u0, 0x4140u), dec2(u0, 0x4342u), dec2(u1, 0x4140u), dec2(u1, 0x4342u));
}

// 8 consecutive values from e as 4 half2 words (fp16(code * s)) - used by the fp16 tensor-core attention paths
__device__ __forceinline__ uint4 kvq8_half8(const int8_t* codes, const __half* scales, int64_t e) {
  const uint2 c = __ldg(reinterpret_cast<const uint2*>(codes + e));
  const __half s = __ldg(scales + (e >> 6));
  return kvq8_u2_to_half8(c.x, c.y, s);
}

// Quantize a lane's 8 query dims into a 64-element (8-lane subgroup) symmetric int8 vector + fp32 subgroup scale
// for vectorized __dp4a INT8 KV attention (replaces 96 fp32 qv regs with 36 regs and removes I2F/FMUL from the K loop).
__device__ __forceinline__ void kvq8_quant_q_sub64(const float (&qf)[8], int2& q_i8, float& q_scale) {
  float amax = 0.0f;
#pragma unroll
  for (int i = 0; i < 8; ++i) amax = fmaxf(amax, fabsf(qf[i]));
#pragma unroll
  for (int o = 4; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o, 8));
  const float s = (isfinite(amax) && amax > 0.0f) ? (amax * (1.0f / 127.0f)) : 0.0f;
  const float inv = s > 0.0f ? (1.0f / s) : 0.0f;
  q_scale = s;
  uint32_t w0 = 0u, w1 = 0u;
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    int q0 = s > 0.0f ? __float2int_rn(qf[i] * inv) : 0;
    q0 = q0 < -127 ? -127 : (q0 > 127 ? 127 : q0);
    w0 |= (static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(q0))) << (8 * i));
    int q1 = s > 0.0f ? __float2int_rn(qf[4 + i] * inv) : 0;
    q1 = q1 < -127 ? -127 : (q1 > 127 ? 127 : q1);
    w1 |= (static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(q1))) << (8 * i));
  }
  q_i8.x = static_cast<int>(w0);
  q_i8.y = static_cast<int>(w1);
}

// Load raw 8 int8 K codes + fp32 subgroup scale without per-element I2F/FMUL dequantization.
__device__ __forceinline__ void kvq8_load8_raw(const int8_t* codes, const __half* scales, int64_t e,
                                               uint2& k_raw, float& k_scale) {
  k_raw = __ldg(reinterpret_cast<const uint2*>(codes + e));
  const float s_raw = __half2float(__ldg(scales + (e >> 6)));
  k_scale = isfinite(s_raw) ? s_raw : 0.0f;
}

// Warp-level 256-dim dot product via __dp4a over four 64-element (8-lane) scale groups.
__device__ __forceinline__ float kvq8_dot_dp4a_sub64(int2 q_i8, float q_scale, uint2 k_raw, float k_scale) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 610
  int dot = __dp4a(q_i8.x, static_cast<int>(k_raw.x), 0);
  dot = __dp4a(q_i8.y, static_cast<int>(k_raw.y), dot);
#else
  int dot = 0;
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    dot += static_cast<int>(static_cast<int8_t>((q_i8.x >> (8 * i)) & 0xff)) *
           static_cast<int>(static_cast<int8_t>((k_raw.x >> (8 * i)) & 0xff));
    dot += static_cast<int>(static_cast<int8_t>((q_i8.y >> (8 * i)) & 0xff)) *
           static_cast<int>(static_cast<int8_t>((k_raw.y >> (8 * i)) & 0xff));
  }
#endif
#pragma unroll
  for (int o = 4; o > 0; o >>= 1) dot += __shfl_xor_sync(0xffffffffu, dot, o, 8);
  float gsum = static_cast<float>(dot) * (q_scale * k_scale);
  gsum += __shfl_xor_sync(0xffffffffu, gsum, 8);
  gsum += __shfl_xor_sync(0xffffffffu, gsum, 16);
  return gsum;
}

// FP8 (e4m3) KV conversion & cache helpers (hardware cvt on sm_89+, exact software e4m3 on sm_70)
__device__ __forceinline__ uint16_t kvfp8_pack2(float a, float b) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
  uint16_t out = 0;
  asm("cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1;\n" : "=h"(out) : "f"(a), "f"(b));
  return out;
#else
  const uint8_t qa = quant::nvfp::f32_to_e4m3_rn_satfinite(a);
  const uint8_t qb = quant::nvfp::f32_to_e4m3_rn_satfinite(b);
  return static_cast<uint16_t>(qa) | (static_cast<uint16_t>(qb) << 8);
#endif
}

__device__ __forceinline__ uint32_t kvfp8_unpack2(uint16_t packed) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
  uint32_t out = 0;
  asm("cvt.rn.f16x2.e4m3x2 %0, %1;\n" : "=r"(out) : "h"(packed));
  return out;
#else
  const uint16_t h0 = quant::nvfp::e4m3_to_f16_bits(static_cast<uint8_t>(packed & 0xffu));
  const uint16_t h1 = quant::nvfp::e4m3_to_f16_bits(static_cast<uint8_t>(packed >> 8));
  return static_cast<uint32_t>(h0) | (static_cast<uint32_t>(h1) << 16);
#endif
}

__device__ __forceinline__ uint16_t kvfp8_scale_bits(float amax) {
  if (!isfinite(amax) || amax <= 0.f) return 0u;
  return __half_as_ushort(__float2half_rn(fminf(amax * (1.0f / 448.0f), 65504.0f)));
}

__device__ __forceinline__ uint8_t kvfp8_code(float x, float s) {
  if (!isfinite(x) || !isfinite(s) || !(s > 0.f)) return 0u;
  return static_cast<uint8_t>(kvfp8_pack2(x / s, 0.0f) & 0xffu);
}

__device__ __forceinline__ void kvfp8_store_row(uint8_t* codes, __half* scales, int64_t e0, float x, float* sh) {
  const int i = threadIdx.x, lane = i & 31, w = i >> 5;
  const float a = warp_max_pos_f32(fabsf(x));
  __syncthreads();
  if (lane == 0) sh[w] = a;
  __syncthreads();
  const float amax = fmaxf(sh[w & ~1], sh[w | 1]);
  const uint16_t sb = kvfp8_scale_bits(amax);
  const float s = __half2float(__ushort_as_half(sb));
  codes[e0 + i] = kvfp8_code(x, s);
  if ((i & (kKvQ8Group - 1)) == 0) scales[(e0 + i) >> 6] = __ushort_as_half(sb);
}

__device__ __forceinline__ float kvfp8_get(const uint8_t* codes, const __half* scales, int64_t e) {
  const uint32_t u = kvfp8_unpack2(static_cast<uint16_t>(codes[e]));
  const float s_raw = __half2float(scales[e >> 6]);
  const float s = isfinite(s_raw) ? s_raw : 0.0f;
  return __half2float(__ushort_as_half(static_cast<uint16_t>(u & 0xffffu))) * s;
}

__device__ __forceinline__ void kvfp8_load8(const uint8_t* codes, const __half* scales, int64_t e, float (&f)[8]) {
  const uint2 c = __ldg(reinterpret_cast<const uint2*>(codes + e));
  const float s_raw = __half2float(__ldg(scales + (e >> 6)));
  const float s = isfinite(s_raw) ? s_raw : 0.0f;
  auto unpack2_f = [&](uint16_t pk, float& o0, float& o1) {
    const uint32_t u = kvfp8_unpack2(pk);
    const float2 p = __half22float2(*reinterpret_cast<const __half2*>(&u));
    o0 = p.x * s;
    o1 = p.y * s;
  };
  unpack2_f(static_cast<uint16_t>(c.x & 0xffffu), f[0], f[1]);
  unpack2_f(static_cast<uint16_t>(c.x >> 16), f[2], f[3]);
  unpack2_f(static_cast<uint16_t>(c.y & 0xffffu), f[4], f[5]);
  unpack2_f(static_cast<uint16_t>(c.y >> 16), f[6], f[7]);
}

__device__ __forceinline__ uint4 kvfp8_half8(const uint8_t* codes, const __half* scales, int64_t e) {
  const uint2 c = __ldg(reinterpret_cast<const uint2*>(codes + e));
  const __half s = __ldg(scales + (e >> 6));
  const __half2 s2 = __halves2half2(s, s);
  auto unpack_scale = [&](uint16_t pk) {
    const uint32_t u = kvfp8_unpack2(pk);
    const __half2 h = __hmul2(*reinterpret_cast<const __half2*>(&u), s2);
    return *reinterpret_cast<const uint32_t*>(&h);
  };
  return make_uint4(unpack_scale(static_cast<uint16_t>(c.x & 0xffffu)),
                    unpack_scale(static_cast<uint16_t>(c.x >> 16)),
                    unpack_scale(static_cast<uint16_t>(c.y & 0xffffu)),
                    unpack_scale(static_cast<uint16_t>(c.y >> 16)));
}

// Store `n_tok` rows of `hd = 256` K and V into FP8 (e4m3) KV cache (1 block per token, 256 threads)
[[maybe_unused]] static __global__ void __launch_bounds__(256) kvfp8_store_kv_kernel(const float* k_in, const float* v_in, uint8_t* k_codes,
                                                             __half* k_scales, uint8_t* v_codes, __half* v_scales,
                                                             int n_tok) {
  __shared__ float sh[8];
  const int t = blockIdx.x;
  if (t >= n_tok) return;
  const int64_t e0 = static_cast<int64_t>(t) * 256;
  kvfp8_store_row(k_codes, k_scales, e0, k_in[e0 + threadIdx.x], sh);
  kvfp8_store_row(v_codes, v_scales, e0, v_in[e0 + threadIdx.x], sh);
}

// Compute QSA single-query attention over `n_tok` rows of `hd = 256` stored in FP8 (e4m3) KV cache (1 block, 256 threads)
[[maybe_unused]] static __global__ void __launch_bounds__(256) qsa_fp8_kv_attn_kernel(const float* q, const uint8_t* k_codes,
                                                              const __half* k_scales, const uint8_t* v_codes,
                                                              const __half* v_scales, int n_tok, float scale,
                                                              float* out) {
  __shared__ float sh_red[32];
  const int d = threadIdx.x;
  if (n_tok <= 0) {
    out[d] = 0.0f;
    return;
  }
  const float qd = q[d];
  float max_logit = -INFINITY;
  for (int t = 0; t < n_tok; ++t) {
    const float kd = kvfp8_get(k_codes, k_scales, static_cast<int64_t>(t) * 256 + d);
    const float dot = block_sum(qd * kd, sh_red) * scale;
    if (dot > max_logit) max_logit = dot;
  }
  float denom = 0.0f;
  float acc = 0.0f;
  for (int t = 0; t < n_tok; ++t) {
    const float kd = kvfp8_get(k_codes, k_scales, static_cast<int64_t>(t) * 256 + d);
    const float dot = block_sum(qd * kd, sh_red) * scale;
    const float w = expf(dot - max_logit);
    denom += w;
    const float vd = kvfp8_get(v_codes, v_scales, static_cast<int64_t>(t) * 256 + d);
    acc = fmaf(w, vd, acc);
  }
  out[d] = (denom > 0.0f) ? (acc / denom) : 0.0f;
}

}  // namespace vx::kern
