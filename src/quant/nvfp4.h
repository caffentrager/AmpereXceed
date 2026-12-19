#pragma once
// Custom 3-bit and 4-bit micro-scaled formats for VoltaXceed (host and device):
//   - MXFP4 (GgmlType::MXFP4 = 39, 4.25 bpw, 32 elems = 17 B): 1B UE8M0 scale + 16B E2M1 nibbles
//   - NVFP4 (GgmlType::NVFP4 = 54, 4.50 bpw, 32 elems = 18 B): 2B dual E4M3 micro-scales (16 elems each) + 16B E2M1 nibbles
//   - NVFP3 (GgmlType::NVFP3 = 55, 3.50 bpw, 32 elems = 14 B): 2B dual E4M3 micro-scales (16 elems each) + 12B NL3_16 3-bit codes
// On Blackwell (sm_120a+), E2M1 and E4M3 conversions use native PTX instructions (`cvt.rn.f16x2.e2m1x2`,
// `cvt.rn.f16x2.e4m3x2`, `cvt.rn.satfinite.e4m3x2.f32`); on Volta (sm_70) and host, bit-exact arithmetic /
// `__byte_perm` register-only decoding (0 shared-memory LDS) is used.
#include <cmath>
#include <cstdint>
#include <cstring>

#if defined(__CUDACC__)
#include <cuda_fp16.h>
#define VX_NVFP_HD __host__ __device__ __forceinline__
#else
#define VX_NVFP_HD inline
#endif

namespace vx::quant::nvfp {

inline constexpr int kBlockElems = 32;
inline constexpr int kMxfp4BlockBytes = 17;
inline constexpr int kNvfp4BlockBytes = 18;
inline constexpr int kNvfp3BlockBytes = 14;

VX_NVFP_HD float u32_as_f32(uint32_t u) {
#if defined(__CUDA_ARCH__)
  return __uint_as_float(u);
#else
  float f;
  std::memcpy(&f, &u, sizeof(float));
  return f;
#endif
}

VX_NVFP_HD uint32_t f32_as_u32(float f) {
#if defined(__CUDA_ARCH__)
  return __float_as_uint(f);
#else
  uint32_t u;
  std::memcpy(&u, &f, sizeof(uint32_t));
  return u;
#endif
}

// ---- Exact IEEE/OCP FP8 E4M3 <-> FP16 / FP32 conversions (matches cvt.rn.f16x2.e4m3x2 bit-for-bit) ----------------
VX_NVFP_HD uint16_t e4m3_to_f16_bits(uint8_t b) {
  const uint32_t s = (static_cast<uint32_t>(b) >> 7) & 1u;
  const uint32_t e = (static_cast<uint32_t>(b) >> 3) & 0x0fu;
  const uint32_t m = static_cast<uint32_t>(b) & 0x07u;
  const uint32_t sign = s << 15;
  if (e == 0u) {
    if (m == 0u) return static_cast<uint16_t>(sign);
    if (m == 1u) return static_cast<uint16_t>(sign | (6u << 10));
    if (m == 2u) return static_cast<uint16_t>(sign | (7u << 10));
    if (m == 3u) return static_cast<uint16_t>(sign | (7u << 10) | (1u << 9));
    return static_cast<uint16_t>(sign | (8u << 10) | ((m & 3u) << 8));
  }
  if (e == 15u && m == 7u) return static_cast<uint16_t>(sign | 0x7e00u);
  return static_cast<uint16_t>(sign | ((e + 8u) << 10) | (m << 7));
}

VX_NVFP_HD float e4m3_to_f32(uint8_t b) {
  const uint32_t s = (static_cast<uint32_t>(b) >> 7) & 1u;
  const uint32_t e = (static_cast<uint32_t>(b) >> 3) & 0x0fu;
  const uint32_t m = static_cast<uint32_t>(b) & 0x07u;
  const uint32_t sign = s << 31;
  if (e == 0u) {
    if (m == 0u) return u32_as_f32(sign);
    if (m == 1u) return u32_as_f32(sign | ((127u - 9u) << 23));
    if (m == 2u) return u32_as_f32(sign | ((127u - 8u) << 23));
    if (m == 3u) return u32_as_f32(sign | ((127u - 8u) << 23) | (1u << 22));
    return u32_as_f32(sign | ((127u - 7u) << 23) | ((m & 3u) << 21));
  }
  if (e == 15u && m == 7u) return u32_as_f32(sign | 0x7fc00000u);
  return u32_as_f32(sign | ((e + 120u) << 23) | (m << 20));
}

// Round-to-nearest-even, saturating to max finite E4M3 (+/-448.0, 0x7e / 0xfe), matching cvt.rn.satfinite.e4m3x2.f32
VX_NVFP_HD uint8_t f32_to_e4m3_rn_satfinite(float x) {
  const uint32_t bits = f32_as_u32(x);
  const uint32_t sign = (bits >> 24) & 0x80u;
  const uint32_t abs_bits = bits & 0x7fffffffu;
  if (abs_bits > 0x7f800000u) return static_cast<uint8_t>(sign | 0x7eu);  // saturate NaN to max finite for scale safety
  const float ax = u32_as_f32(abs_bits);
  if (ax >= 448.0f) return static_cast<uint8_t>(sign | 0x7eu);
  if (ax < u32_as_f32((127u - 10u) << 23)) return static_cast<uint8_t>(sign);  // < 2^-10 rounds to 0
  // Subnormal range: [2^-10, 2^-6)
  if (ax < u32_as_f32((127u - 6u) << 23)) {
    // Scaled by 2^9: integer in [0.5, 8.0)
    const float scaled = ax * 512.0f;
    uint32_t m = static_cast<uint32_t>(scaled);
    const float frac = scaled - static_cast<float>(m);
    if (frac > 0.5f || (frac == 0.5f && (m & 1u))) ++m;
    if (m >= 8u) return static_cast<uint8_t>(sign | (1u << 3));
    return static_cast<uint8_t>(sign | m);
  }
  const int exp_f32 = static_cast<int>((abs_bits >> 23) & 0xffu) - 127;
  int e = exp_f32 + 7;
  const uint32_t mant_f32 = abs_bits & 0x7fffffu;
  uint32_t m = mant_f32 >> 20;
  const uint32_t rem = mant_f32 & 0xfffffu;
  if (rem > 0x80000u || (rem == 0x80000u && (m & 1u))) {
    ++m;
    if (m == 8u) {
      m = 0u;
      ++e;
    }
  }
  if (e > 15 || (e == 15 && m >= 7u)) return static_cast<uint8_t>(sign | 0x7eu);
  return static_cast<uint8_t>(sign | (static_cast<uint32_t>(e) << 3) | m);
}

// ---- UE8M0 scale (MXFP4: 2^(e - 127); half-scale 2^(e - 128) matches ggml's GGML_E8M0_TO_FP32_HALF incl. e=0xff) ----
VX_NVFP_HD float ue8m0_to_f32_half(uint8_t e) {
  if (e < 2u) return u32_as_f32(0x00200000u << e);  // 2^-128 (e=0), 2^-127 (e=1)
  return u32_as_f32(static_cast<uint32_t>(e - 1u) << 23);  // 2^(e - 128); 2^127 at e=255
}

VX_NVFP_HD float ue8m0_to_f32(uint8_t e) {
  if (e == 0u) return u32_as_f32(0x00400000u);  // 2^-127 (fp32 subnormal)
  if (e == 0xffu) return u32_as_f32(0x7fc00000u);  // OCP MX NaN scale
  return u32_as_f32(static_cast<uint32_t>(e) << 23);
}

// Unsigned UE4M3 half-scale (upstream ggml GGML_TYPE_NVFP4 id 40: 4 exp bits bias 7, 3 mantissa bits, * 0.5 for kMxfp4Val2)
VX_NVFP_HD float ue4m3_to_f32_half(uint8_t x) {
  if ((x & 0x7fu) == 0u || (x & 0x7fu) == 0x7fu) return 0.0f;
  const int exp = (x >> 3) & 0x0f;
  const int man = x & 0x07;
  if (exp == 0) return static_cast<float>(man) * u32_as_f32((127u - 10u) << 23);
  return (1.0f + static_cast<float>(man) * 0.125f) * u32_as_f32(static_cast<uint32_t>(127 + exp - 8) << 23);
}

inline constexpr int8_t kMxfp4Val2[16] = {0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12};

VX_NVFP_HD uint8_t f32_to_ue8m0(float amax) {
  if (!(amax > 0.0f)) return 0u;
  // Max E2M1 magnitude is 6.0; choose smallest power of two >= amax / 6.0
  const float target = amax / 6.0f;
  const uint32_t u = f32_as_u32(target);
  int exp = static_cast<int>((u >> 23) & 0xffu);
  if ((u & 0x7fffffu) != 0u && exp < 254) ++exp;
  if (exp < 1) exp = 1;
  if (exp > 254) exp = 254;
  return static_cast<uint8_t>(exp);
}

// ---- E2M1 (FP4) conversions ---------------------------------------------------------------------------------------
// E2M1 4-bit code: bit 3 = sign, bits 2..0 = {0: 0.0, 1: 0.5, 2: 1.0, 3: 1.5, 4: 2.0, 5: 3.0, 6: 4.0, 7: 6.0}
VX_NVFP_HD float e2m1_to_f32(uint8_t code) {
  constexpr float kMag[8] = {0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f};
  const float v = kMag[code & 7u];
  return (code & 8u) ? -v : v;
}

// Convert a packed byte of two E2M1 nibbles (low nibble = elem 0, high nibble = elem 1) to two floats.
// Uses hardware `cvt.rn.f16x2.e2m1x2` on sm_100a / sm_120a when compiled for Blackwell architecture-accelerated target.
VX_NVFP_HD void e2m1x2_to_f32x2(uint8_t byte_val, float& out_lo, float& out_hi) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1000) && (defined(__CUDA_ARCH_FEAT_SM100_ALL) || defined(__CUDA_ARCH_FEAT_SM120_ALL))
  uint32_t h2 = 0;
  const uint16_t b16 = static_cast<uint16_t>(byte_val);
  asm("{\n\t"
      ".reg .b8 e;\n\t"
      "mov.b16 {e, _}, %1;\n\t"
      "cvt.rn.f16x2.e2m1x2 %0, e;\n\t"
      "}"
      : "=r"(h2)
      : "h"(b16));
  const __half2 f16x2 = *reinterpret_cast<const __half2*>(&h2);
  const float2 f2 = __half22float2(f16x2);
  out_lo = f2.x;
  out_hi = f2.y;
#else
  out_lo = e2m1_to_f32(byte_val & 0x0fu);
  out_hi = e2m1_to_f32(byte_val >> 4);
#endif
}

// Exact integer representation: 2 * E2M1 in {-12, -8, -6, -4, -3, -2, -1, 0, +1, +2, +3, +4, +6, +8, +12} (fits in int8!).
// For 4 packed bytes (8 E2M1 nibbles), returns packed int8x4 for the 4 low nibbles and packed int8x4 for the 4 high nibbles,
// enabling zero-LDS register decoding for dp4a and IMMA.16832 (compensating scale by 0.5f).
#if defined(__CUDACC__)
__device__ __forceinline__ uint32_t e2m1_nibbles4_to_i8x4(uint32_t nibs_0f0f0f0f) {
  // 7-op branchless signed LUT: pos = {0,1,2,3,4,6,8,12}, neg = {0,-1,-2,-3,-4,-6,-8,-12} (-0.0 maps to 0).
  const uint32_t v = nibs_0f0f0f0f & 0x07070707u;
  const uint32_t t = v | (v >> 4);
  const uint32_t sel = (t & 0xffu) | ((t >> 8) & 0xff00u);
  const uint32_t pos = __byte_perm(0x03020100u, 0x0c080604u, sel);
  const uint32_t neg = __byte_perm(0xfdfeff00u, 0xf4f8fafcu, sel);
  uint32_t smask;
  asm("prmt.b32 %0, %1, 0, 0xBA98;" : "=r"(smask) : "r"(nibs_0f0f0f0f << 4));
  return (pos & ~smask) | (neg & smask);
}
#endif

VX_NVFP_HD uint8_t f32_to_e2m1_rn(float x) {
  const uint8_t sign = x < 0.0f ? 8u : 0u;
  const float ax = x < 0.0f ? -x : x;
  // Midpoints between {0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0}:
  // 0.25 (tie->0 even), 0.75 (tie->2 even), 1.25 (tie->2 even), 1.75 (tie->4 even), 2.5 (tie->4 even), 3.5 (tie->6 even), 5.0 (tie->7)
  uint8_t mag = 0u;
  if (ax <= 0.25f) mag = 0u;
  else if (ax < 0.75f) mag = 1u;
  else if (ax <= 1.25f) mag = 2u;
  else if (ax < 1.75f) mag = 3u;
  else if (ax <= 2.50f) mag = 4u;
  else if (ax < 3.50f) mag = 5u;
  else if (ax <= 5.00f) mag = 6u;
  else mag = 7u;
  return static_cast<uint8_t>(sign | mag);
}

// ---- NVFP3 non-linear 3-bit code table (NL3_16 table {-113, -72, -41, -13, +13, +41, +72, +113} * 1/64) -----------
inline constexpr float kNvfp3InvScale = 0.015625f;  // exact 1/64

VX_NVFP_HD int8_t nvfp3_code_to_i8(uint8_t c) {
  constexpr int8_t kTab[8] = {-113, -72, -41, -13, 13, 41, 72, 113};
  return kTab[c & 7u];
}

VX_NVFP_HD float nvfp3_code_to_f32(uint8_t c) {
  return static_cast<float>(nvfp3_code_to_i8(c)) * kNvfp3InvScale;
}

// Register-only 4-code int8 decode on device via __byte_perm (0 shared-memory LDS):
#if defined(__CUDACC__)
// Unpacks 4 consecutive elements (g = 0..3 -> elems 4g..4g+3) from (L_word, H_word, half_idx 0 or 1) into int8x4
__device__ __forceinline__ uint32_t nvfp3_unpack_i8x4(uint32_t L_word, uint32_t H_word, int half_idx, int g) {
  // In NL3 / NVFP3 item layout:
  // For v = 16 * half_idx + u (where u = 4 * g + b, b = 0..3):
  // Wait: let's support linear 4-element groups u = 4*g + b (b = 0..3):
  // If we pack NVFP3 codes so byte b of word g holds code[4*g + b], or use the NL3 bit layout:
  // In NL3 bit layout: u = v & 15; lw_shift = 4 * (u & 7) + 2 * (u >> 3); H_shift = 4 * (v & 7) + (v >> 3).
  uint32_t idx4 = 0u;
#pragma unroll
  for (int b = 0; b < 4; ++b) {
    const int u = 4 * g + b;
    const int v = 16 * half_idx + u;
    const uint32_t lo2 = (L_word >> (4 * (u & 7) + 2 * (u >> 3))) & 3u;
    const uint32_t hi1 = (H_word >> (4 * (v & 7) + (v >> 3))) & 1u;
    const uint32_t code = lo2 | (hi1 << 2);
    idx4 |= (code << (8 * b));
  }
  // code in 0..7: a = (code < 4) ? (3 - code) : (code - 4)
  // Notice: 3 - code = (~code) & 3!
  const uint32_t sign_bit = (idx4 >> 2) & 0x01010101u;  // 1 if code >= 4 (positive), 0 if code < 4 (negative)
  const uint32_t neg_mask = (0x01010101u - sign_bit) * 0xffu;  // 0xff if negative, 0x00 if positive
  const uint32_t a4 = (idx4 ^ neg_mask) & 0x03030303u;
  const uint32_t t = a4 | (a4 >> 4);
  const uint32_t sel = (t & 0xffu) | ((t >> 8) & 0xff00u);
  const uint32_t mag = __byte_perm(0x7148290du, 0u, sel);  // {13, 41, 72, 113}
  return (mag ^ neg_mask) + (0x01010101u - sign_bit);
}
#endif

// ---- Block Dequantizers -------------------------------------------------------------------------------------------
VX_NVFP_HD void dequant_block_mxfp4(const uint8_t* b, float* y) {
  constexpr int8_t kVal2[16] = {0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12};
  const float d = ue8m0_to_f32_half(b[0]);
  for (int j = 0; j < 16; ++j) {
    y[j] = static_cast<float>(kVal2[b[1 + j] & 0x0fu]) * d;
    y[j + 16] = static_cast<float>(kVal2[b[1 + j] >> 4]) * d;
  }
}

// Upstream ggml GGML_TYPE_NVFP4 (id 40): 64 elements, 36 bytes (4 x UE4M3 scales + 4 x 8B E2M1 sub-blocks of 16 elems)
VX_NVFP_HD void dequant_block_ggml_nvfp4(const uint8_t* b, float* y) {
  constexpr int8_t kVal2[16] = {0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12};
  for (int s = 0; s < 4; ++s) {
    const float d = ue4m3_to_f32_half(b[s]);
    float* yb = y + 16 * s;
    const uint8_t* qs = b + 4 + 8 * s;
    for (int j = 0; j < 8; ++j) {
      yb[j] = static_cast<float>(kVal2[qs[j] & 0x0fu]) * d;
      yb[j + 8] = static_cast<float>(kVal2[qs[j] >> 4]) * d;
    }
  }
}

VX_NVFP_HD void dequant_block_nvfp4(const uint8_t* b, float* y) {
  const float s0 = e4m3_to_f32(b[0]);
  const float s1 = e4m3_to_f32(b[1]);
  for (int j = 0; j < 16; ++j) {
    float lo, hi;
    e2m1x2_to_f32x2(b[2 + j], lo, hi);
    y[j] = s0 * lo;
    y[j + 16] = s1 * hi;
  }
}

VX_NVFP_HD void dequant_block_nvfp3(const uint8_t* b, float* y) {
  const float s0 = e4m3_to_f32(b[0]) * kNvfp3InvScale;
  const float s1 = e4m3_to_f32(b[1]) * kNvfp3InvScale;
  uint32_t L0, L1, H;
  std::memcpy(&L0, b + 2, 4);
  std::memcpy(&L1, b + 6, 4);
  std::memcpy(&H, b + 10, 4);
  for (int v = 0; v < 32; ++v) {
    const int u = v & 15;
    const uint32_t lw = v < 16 ? L0 : L1;
    const uint8_t code = static_cast<uint8_t>(((lw >> (4 * (u & 7) + 2 * (u >> 3))) & 3u) |
                                              (((H >> (4 * (v & 7) + (v >> 3))) & 1u) << 2));
    const float sc = v < 16 ? s0 : s1;
    y[v] = sc * static_cast<float>(nvfp3_code_to_i8(code));
  }
}

// ---- Host Encoders (MSE grid-search over E4M3 micro-scales for 16-element sub-blocks) -----------------------------
inline void quantize_row_mxfp4(const float* x, int64_t n_elems, uint8_t* out) {
  const int64_t n_blocks = n_elems / kBlockElems;
  for (int64_t bi = 0; bi < n_blocks; ++bi) {
    const float* xb = x + bi * kBlockElems;
    uint8_t* dst = out + bi * kMxfp4BlockBytes;
    float amax = 0.0f;
    for (int i = 0; i < 32; ++i) {
      const float a = std::fabs(xb[i]);
      if (a > amax) amax = a;
    }
    const uint8_t e = f32_to_ue8m0(amax);
    dst[0] = e;
    const float d = ue8m0_to_f32(e);
    const float id = d > 0.0f ? 1.0f / d : 0.0f;
    for (int j = 0; j < 16; ++j) {
      const uint8_t lo = f32_to_e2m1_rn(xb[j] * id);
      const uint8_t hi = f32_to_e2m1_rn(xb[j + 16] * id);
      dst[1 + j] = static_cast<uint8_t>((lo & 0x0fu) | ((hi & 0x0fu) << 4));
    }
  }
}

inline void quantize_row_nvfp4(const float* x, int64_t n_elems, uint8_t* out) {
  const int64_t n_blocks = n_elems / kBlockElems;
  for (int64_t bi = 0; bi < n_blocks; ++bi) {
    const float* xb = x + bi * kBlockElems;
    uint8_t* dst = out + bi * kNvfp4BlockBytes;
    uint8_t best_s[2] = {0, 0};
    uint8_t best_q[2][16]{};

    for (int sub = 0; sub < 2; ++sub) {
      const float* xs = xb + sub * 16;
      float amax = 0.0f;
      for (int j = 0; j < 16; ++j) {
        const float a = std::fabs(xs[j]);
        if (a > amax) amax = a;
      }
      if (amax == 0.0f) continue;
      const uint8_t s_init = f32_to_e4m3_rn_satfinite(amax / 6.0f);
      float best_err = 1e30f;
      // Search E4M3 codes around s_init (-6 .. +3) to minimize 16-element L2 reconstruction error
      const int c_min = ( static_cast<int>(s_init) > 6 ) ? static_cast<int>(s_init) - 6 : 1;
      const int c_max = ( static_cast<int>(s_init) + 3 < 0x7e ) ? static_cast<int>(s_init) + 3 : 0x7e;
      for (int sc_code = c_min; sc_code <= c_max; ++sc_code) {
        const uint8_t cand_s = static_cast<uint8_t>(sc_code);
        const float s = e4m3_to_f32(cand_s);
        if (!(s > 0.0f)) continue;
        const float is = 1.0f / s;
        float err = 0.0f;
        uint8_t q_tmp[16];
        for (int j = 0; j < 16; ++j) {
          const uint8_t q = f32_to_e2m1_rn(xs[j] * is);
          q_tmp[j] = q;
          const float diff = xs[j] - s * e2m1_to_f32(q);
          err += diff * diff;
        }
        if (err < best_err) {
          best_err = err;
          best_s[sub] = cand_s;
          std::memcpy(best_q[sub], q_tmp, 16);
        }
      }
    }
    dst[0] = best_s[0];
    dst[1] = best_s[1];
    for (int j = 0; j < 16; ++j) {
      dst[2 + j] = static_cast<uint8_t>((best_q[0][j] & 0x0fu) | ((best_q[1][j] & 0x0fu) << 4));
    }
  }
}

inline void quantize_row_nvfp3(const float* x, int64_t n_elems, uint8_t* out) {
  constexpr float kLevels[8] = {
      -113.0f * kNvfp3InvScale, -72.0f * kNvfp3InvScale, -41.0f * kNvfp3InvScale, -13.0f * kNvfp3InvScale,
      +13.0f * kNvfp3InvScale,  +41.0f * kNvfp3InvScale, +72.0f * kNvfp3InvScale, +113.0f * kNvfp3InvScale,
  };
  constexpr float kMaxLevel = 113.0f * kNvfp3InvScale;  // 1.765625f
  const int64_t n_blocks = n_elems / kBlockElems;
  for (int64_t bi = 0; bi < n_blocks; ++bi) {
    const float* xb = x + bi * kBlockElems;
    uint8_t* dst = out + bi * kNvfp3BlockBytes;
    uint8_t best_s[2] = {0, 0};
    uint8_t best_c[32]{};

    for (int sub = 0; sub < 2; ++sub) {
      const float* xs = xb + sub * 16;
      float amax = 0.0f;
      for (int j = 0; j < 16; ++j) {
        const float a = std::fabs(xs[j]);
        if (a > amax) amax = a;
      }
      const uint8_t s_init = amax > 0.0f ? f32_to_e4m3_rn_satfinite(amax / kMaxLevel) : 0u;
      float best_err = 1e30f;
      const int c_min = (static_cast<int>(s_init) > 6) ? static_cast<int>(s_init) - 6 : 0;
      const int c_max = (static_cast<int>(s_init) + 3 < 0x7e) ? static_cast<int>(s_init) + 3 : 0x7e;
      for (int sc_code = c_min; sc_code <= c_max; ++sc_code) {
        const uint8_t cand_s = static_cast<uint8_t>(sc_code);
        const float s = e4m3_to_f32(cand_s);
        float err = 0.0f;
        uint8_t c_tmp[16];
        for (int j = 0; j < 16; ++j) {
          const float xv = xs[j];
          uint8_t bc = xv >= 0.0f ? 4u : 3u;
          float be = 1e30f;
          for (uint8_t cc = 0; cc < 8; ++cc) {
            const float diff = xv - s * kLevels[cc];
            const float e2 = diff * diff;
            if (e2 < be) {
              be = e2;
              bc = cc;
            }
          }
          c_tmp[j] = bc;
          err += be;
        }
        if (err < best_err) {
          best_err = err;
          best_s[sub] = cand_s;
          std::memcpy(best_c + sub * 16, c_tmp, 16);
        }
      }
    }

    dst[0] = best_s[0];
    dst[1] = best_s[1];
    uint32_t L0 = 0, L1 = 0, H = 0;
    for (int v = 0; v < 32; ++v) {
      const int u = v & 15;
      const uint32_t c_lo = static_cast<uint32_t>(best_c[v] & 3u) << (4 * (u & 7) + 2 * (u >> 3));
      if (v < 16) L0 |= c_lo;
      else L1 |= c_lo;
      H |= static_cast<uint32_t>((best_c[v] >> 2) & 1u) << (4 * (v & 7) + (v >> 3));
    }
    std::memcpy(dst + 2, &L0, 4);
    std::memcpy(dst + 6, &L1, 4);
    std::memcpy(dst + 10, &H, 4);
  }
}

}  // namespace vx::quant::nvfp
