#include "nemochonk/nemochonk_cpu_moe.h"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <condition_variable>
#include <cstring>
#include <mutex>
#include <thread>
#include <vector>

#if defined(__x86_64__) || defined(_M_X64)
#include <immintrin.h>
#define VX_NC_X86 1
#if defined(_MSC_VER)
#include <intrin.h>
#endif
#else
#define VX_NC_X86 0
#endif

#ifndef VX_NC_AVX2_COMPILE
#if VX_NC_X86 && (defined(__GNUC__) || defined(__clang__))
#define VX_NC_AVX2_COMPILE 1
#elif VX_NC_X86 && defined(_MSC_VER) && defined(__AVX2__)
#define VX_NC_AVX2_COMPILE 1
#else
#define VX_NC_AVX2_COMPILE 0
#endif
#endif

#if VX_NC_AVX2_COMPILE && (defined(__GNUC__) || defined(__clang__))
#define VX_NC_AVX2_ATTR __attribute__((target("avx2,fma")))
#else
#define VX_NC_AVX2_ATTR
#endif

#include "core/ggml_types.h"
#include "platform/platform.h"
#include "quant/dequant.h"
#include "quant/nvfp4.h"

namespace vx::nemochonk {

// Reused by one worker across expert groups and launches. Only exact or
// mixed projections need to retain an entire FP32 hidden matrix.
struct PrefillScratch {
  std::vector<float> h32, hidden, out_tmp;
  std::vector<uint8_t> hu_all, group_any_nz, tile_nz;
  std::vector<float> hd_all;
#if VX_NC_AVX2_COMPILE
  struct alignas(32) Pair { int8_t w0[32], w1[32]; };
  struct Scales { float d0, d1; };
  std::vector<Pair> weights;
  std::vector<Scales> scales;
#endif
};

namespace {

inline void cpu_pause() {
#if VX_NC_X86
  _mm_pause();
#elif defined(__aarch64__)
  asm volatile("yield" ::: "memory");
#else
  std::this_thread::yield();
#endif
}

bool detect_avx2_fma() {
#if VX_NC_X86 && (defined(__GNUC__) || defined(__clang__))
  return (__builtin_cpu_supports("avx2") != 0) && (__builtin_cpu_supports("fma") != 0);
#elif VX_NC_X86 && defined(_MSC_VER)
  int info[4] = {0, 0, 0, 0};
  __cpuid(info, 0);
  if (info[0] < 7) return false;
  __cpuid(info, 1);
  const bool osxsave = (info[2] & (1 << 27)) != 0;
  const bool fma = (info[2] & (1 << 12)) != 0;
  if (!osxsave || !fma) return false;
  const unsigned long long xcr0 = _xgetbv(0);
  if ((xcr0 & 0x6ull) != 0x6ull) return false;
  __cpuidex(info, 7, 0);
  return (info[1] & (1 << 5)) != 0;
#else
  return false;
#endif
}

inline float clamp_relu_sqr_f32(float x, float limit) {
  if (x <= 0.0f) return 0.0f;
  if (limit > 0.0f) x = limit * std::tanh(x / limit);
  return x * x;
}

inline uint16_t f32_to_f16_bits(float f) {
  uint32_t x = 0;
  std::memcpy(&x, &f, 4);
  const uint32_t sign = (x >> 16) & 0x8000u;
  const uint32_t exp = (x >> 23) & 0xFFu;
  const uint32_t mant = x & 0x7FFFFFu;
  if (exp == 255u) {
    return static_cast<uint16_t>(sign | 0x7C00u | (mant ? 0x0200u : 0u));
  }
  const int e = static_cast<int>(exp) - 127 + 15;
  if (e >= 31) return static_cast<uint16_t>(sign | 0x7BFFu);
  if (e <= 0) {
    if (e < -10) return static_cast<uint16_t>(sign);
    // Exact IEEE-754 round-to-nearest-even for FP16 subnormals (e in [-10..0]):
    // Value is (1.mant) * 2^(e - 15). Subnormal ULP is 2^-24, so shift = 14 - e puts ULP at bit 0.
    const uint32_t sig = mant | 0x800000u;
    const unsigned shift = static_cast<unsigned>(14 - e);  // in [14..24]
    const uint32_t q = sig >> shift;
    const uint32_t rem = sig & ((1u << shift) - 1u);
    const uint32_t half = 1u << (shift - 1u);
    const uint32_t round_up = (rem > half || (rem == half && (q & 1u))) ? 1u : 0u;
    return static_cast<uint16_t>(sign | (q + round_up));
  }
  const uint32_t r = mant + 0x0FFFu + ((mant >> 13) & 1u);
  if (r & 0x800000u) {
    const int e2 = e + 1;
    if (e2 >= 31) return static_cast<uint16_t>(sign | 0x7BFFu);
    return static_cast<uint16_t>(sign | (static_cast<uint32_t>(e2) << 10));
  }
  return static_cast<uint16_t>(sign | (static_cast<uint32_t>(e) << 10) | (r >> 13));
}

inline float f16_bits_to_f32(uint16_t h) {
  return quant::f16_to_f32(h);
}

// Quantize a signed FP32 vector (n % 32 == 0) into per-32-block:
//   x_abs[i] in [0..127] (uint8), x_sgn[i] in [-127..127] (int8), dx[b] = amax / 127.0f.
// Invariant: x_abs[i] * sign(w, x_sgn[i]) == w * x_sgn[i] with zero int16 overflow for |w| <= 12.
void quantize_signed_q8_blocks(const float* x, int n, uint8_t* x_abs, int8_t* x_sgn, float* dx) {
  const int nb = n >> 5;
  for (int b = 0; b < nb; ++b) {
    const float* xb = x + (b << 5);
    float amax = 0.0f;
    for (int i = 0; i < 32; ++i) {
      const float a = std::fabs(xb[i]);
      if (a > amax) amax = a;
    }
    const float d = amax * (1.0f / 127.0f);
    const float id = (d > 0.0f) ? (127.0f / amax) : 0.0f;
    dx[b] = d;
    uint8_t* ab = x_abs + (b << 5);
    int8_t* sb = x_sgn + (b << 5);
    for (int i = 0; i < 32; ++i) {
      int q = static_cast<int>(std::lrintf(xb[i] * id));
      if (q > 127) q = 127;
      else if (q < -127) q = -127;
      sb[i] = static_cast<int8_t>(q);
      ab[i] = static_cast<uint8_t>(q < 0 ? -q : q);
    }
  }
}

// Quantize a single 32-element non-negative block (output of clamp_relu_sqr) into unsigned uint8 [0..255].
inline void quantize_nonneg_u8_block32(const float* h32, uint8_t* u32, float& d_out, uint8_t& nz_out) {
  float amax = 0.0f;
  for (int i = 0; i < 32; ++i) {
    if (h32[i] > amax) amax = h32[i];
  }
  if (amax <= 0.0f) {
    d_out = 0.0f;
    nz_out = 0;
    std::memset(u32, 0, 32);
    return;
  }
  d_out = amax * (1.0f / 255.0f);
  nz_out = 1;
  const float id = 255.0f / amax;
  for (int i = 0; i < 32; ++i) {
    int q = static_cast<int>(std::lrintf(h32[i] * id));
    if (q > 255) q = 255;
    else if (q < 0) q = 0;
    u32[i] = static_cast<uint8_t>(q);
  }
}

// ---- Scalar dot kernels -----------------------------------------------------

float dot_mxfp4_scalar(const uint8_t* row, const float* x, int n) {
  const int nb = n / 32;
  float sum = 0.0f;
  for (int b = 0; b < nb; ++b) {
    const uint8_t* blk = row + static_cast<size_t>(b) * 17;
    const float d = quant::nvfp::ue8m0_to_f32_half(blk[0]);
    const float* xb = x + b * 32;
    float bsum = 0.0f;
    for (int j = 0; j < 16; ++j) {
      const uint8_t q = blk[1 + j];
      bsum += static_cast<float>(quant::nvfp::kMxfp4Val2[q & 0x0Fu]) * xb[j];
      bsum += static_cast<float>(quant::nvfp::kMxfp4Val2[q >> 4]) * xb[j + 16];
    }
    sum += bsum * d;
  }
  return sum;
}

float dot_q8_0_scalar(const uint8_t* row, const float* x, int n) {
  const int nb = n / 32;
  float sum = 0.0f;
  for (int b = 0; b < nb; ++b) {
    const uint8_t* blk = row + static_cast<size_t>(b) * 34;
    uint16_t d16 = 0;
    std::memcpy(&d16, blk, 2);
    const float d = f16_bits_to_f32(d16);
    const auto* qs = reinterpret_cast<const int8_t*>(blk + 2);
    const float* xb = x + b * 32;
    float bsum = 0.0f;
    for (int j = 0; j < 32; ++j) bsum += static_cast<float>(qs[j]) * xb[j];
    sum += bsum * d;
  }
  return sum;
}

float dot_bf16_scalar(const uint8_t* row, const float* x, int n) {
  const auto* w = reinterpret_cast<const uint16_t*>(row);
  float sum = 0.0f;
  for (int i = 0; i < n; ++i) sum += quant::bf16_to_f32(w[i]) * x[i];
  return sum;
}

float dot_f32_scalar(const uint8_t* row, const float* x, int n) {
  const auto* w = reinterpret_cast<const float*>(row);
  float sum = 0.0f;
  for (int i = 0; i < n; ++i) sum += w[i] * x[i];
  return sum;
}

// ---- AVX2 + FMA kernels (GCC/Clang target attr or MSVC /arch:AVX2) ----------
#if VX_NC_AVX2_COMPILE

VX_NC_AVX2_ATTR
inline float hsum256_ps(__m256 v) {
  __m128 lo = _mm256_castps256_ps128(v);
  __m128 hi = _mm256_extractf128_ps(v, 1);
  __m128 s = _mm_add_ps(lo, hi);
  __m128 sh = _mm_movehdup_ps(s);
  s = _mm_add_ps(s, sh);
  sh = _mm_movehl_ps(sh, s);
  s = _mm_add_ss(s, sh);
  return _mm_cvtss_f32(s);
}

// Decode 32 MXFP4 weights from 16 nibble bytes into 32x int8 ([-12..+12]) in one YMM register.
// Elements 0..15 (low nibbles) -> low 128-bit lane; elements 16..31 (high nibbles) -> high 128-bit lane.
VX_NC_AVX2_ATTR
inline __m256i decode_mxfp4_i8x32(const uint8_t* blk, __m256i lut256, __m128i mask0f) {
  const __m128i raw = _mm_loadu_si128(reinterpret_cast<const __m128i*>(blk + 1));
  const __m128i lo_idx = _mm_and_si128(raw, mask0f);
  const __m128i hi_idx = _mm_and_si128(_mm_srli_epi16(raw, 4), mask0f);
  const __m256i idx256 = _mm256_inserti128_si256(_mm256_castsi128_si256(lo_idx), hi_idx, 1);
  return _mm256_shuffle_epi8(lut256, idx256);
}

// Fast INT8 VPMADDUBSW block accumulate (signed Q8 activation: x_abs in [0..127], x_sgn in [-127..127]).
VX_NC_AVX2_ATTR
inline void mxfp4_block_i8_accum(const uint8_t* blk, __m256i lut256, __m128i mask0f, __m256i ones16,
                                 __m256i x_abs, __m256i x_sgn, float dx_b, __m256& acc) {
  const float d = quant::nvfp::ue8m0_to_f32_half(blk[0]) * dx_b;
  const __m256i w = decode_mxfp4_i8x32(blk, lut256, mask0f);
  const __m256i sw = _mm256_sign_epi8(w, x_sgn);
  const __m256i p16 = _mm256_maddubs_epi16(x_abs, sw);
  const __m256i p32 = _mm256_madd_epi16(p16, ones16);
  acc = _mm256_fmadd_ps(_mm256_cvtepi32_ps(p32), _mm256_set1_ps(d), acc);
}

// Fast U8 VPMADDUBSW block accumulate (non-negative ReLU^2 activation: x_u8 in [0..255], ZERO sign ops!).
VX_NC_AVX2_ATTR
inline void mxfp4_block_u8_accum(const uint8_t* blk, __m256i lut256, __m128i mask0f, __m256i ones16,
                                 __m256i x_u8, float dx_b, __m256& acc) {
  const float d = quant::nvfp::ue8m0_to_f32_half(blk[0]) * dx_b;
  const __m256i w = decode_mxfp4_i8x32(blk, lut256, mask0f);
  const __m256i p16 = _mm256_maddubs_epi16(x_u8, w);
  const __m256i p32 = _mm256_madd_epi16(p16, ones16);
  acc = _mm256_fmadd_ps(_mm256_cvtepi32_ps(p32), _mm256_set1_ps(d), acc);
}

// 4-row unrolled INT8 VPMADDUBSW MXFP4 GEMV (signed activations, e.g. up_exps).
VX_NC_AVX2_ATTR
void dot4_mxfp4_i8_avx2(const uint8_t* r0, const uint8_t* r1, const uint8_t* r2, const uint8_t* r3,
                        const uint8_t* x_abs, const int8_t* x_sgn, const float* dx, int n, float out[4]) {
  const __m128i lut128 = _mm_setr_epi8(0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12);
  const __m256i lut256 = _mm256_broadcastsi128_si256(lut128);
  const __m128i mask0f = _mm_set1_epi8(0x0F);
  const __m256i ones16 = _mm256_set1_epi16(1);
  const int nb = n >> 5;
  __m256 a0 = _mm256_setzero_ps();
  __m256 a1 = _mm256_setzero_ps();
  __m256 a2 = _mm256_setzero_ps();
  __m256 a3 = _mm256_setzero_ps();

  for (int b = 0; b < nb; ++b) {
    const float dxb = dx[b];
    if (dxb == 0.0f) continue;
    const __m256i xa = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x_abs + (b << 5)));
    const __m256i xs = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x_sgn + (b << 5)));
    const size_t off = static_cast<size_t>(b) * 17;
    if (b + 4 < nb) {
      const size_t poff = static_cast<size_t>(b + 4) * 17;
      _mm_prefetch(reinterpret_cast<const char*>(r0 + poff), _MM_HINT_T0);
      _mm_prefetch(reinterpret_cast<const char*>(r1 + poff), _MM_HINT_T0);
      _mm_prefetch(reinterpret_cast<const char*>(r2 + poff), _MM_HINT_T0);
      _mm_prefetch(reinterpret_cast<const char*>(r3 + poff), _MM_HINT_T0);
    }
    mxfp4_block_i8_accum(r0 + off, lut256, mask0f, ones16, xa, xs, dxb, a0);
    mxfp4_block_i8_accum(r1 + off, lut256, mask0f, ones16, xa, xs, dxb, a1);
    mxfp4_block_i8_accum(r2 + off, lut256, mask0f, ones16, xa, xs, dxb, a2);
    mxfp4_block_i8_accum(r3 + off, lut256, mask0f, ones16, xa, xs, dxb, a3);
  }
  out[0] = hsum256_ps(a0);
  out[1] = hsum256_ps(a1);
  out[2] = hsum256_ps(a2);
  out[3] = hsum256_ps(a3);
}

// 4-row unrolled U8 VPMADDUBSW MXFP4 GEMV with zero-block skip (non-negative activations, e.g. down_exps).
VX_NC_AVX2_ATTR
void dot4_mxfp4_u8_sparse_avx2(const uint8_t* r0, const uint8_t* r1, const uint8_t* r2, const uint8_t* r3,
                               const uint8_t* h_u8, const float* dh, const uint8_t* nz, int n, float out[4]) {
  const __m128i lut128 = _mm_setr_epi8(0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12);
  const __m256i lut256 = _mm256_broadcastsi128_si256(lut128);
  const __m128i mask0f = _mm_set1_epi8(0x0F);
  const __m256i ones16 = _mm256_set1_epi16(1);
  const int nb = n >> 5;
  __m256 a0 = _mm256_setzero_ps();
  __m256 a1 = _mm256_setzero_ps();
  __m256 a2 = _mm256_setzero_ps();
  __m256 a3 = _mm256_setzero_ps();

  for (int b = 0; b < nb; ++b) {
    if (!nz[b]) continue;
    const float dhb = dh[b];
    const __m256i hu = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(h_u8 + (b << 5)));
    const size_t off = static_cast<size_t>(b) * 17;
    if (b + 4 < nb) {
      const size_t poff = static_cast<size_t>(b + 4) * 17;
      _mm_prefetch(reinterpret_cast<const char*>(r0 + poff), _MM_HINT_T0);
      _mm_prefetch(reinterpret_cast<const char*>(r1 + poff), _MM_HINT_T0);
      _mm_prefetch(reinterpret_cast<const char*>(r2 + poff), _MM_HINT_T0);
      _mm_prefetch(reinterpret_cast<const char*>(r3 + poff), _MM_HINT_T0);
    }
    mxfp4_block_u8_accum(r0 + off, lut256, mask0f, ones16, hu, dhb, a0);
    mxfp4_block_u8_accum(r1 + off, lut256, mask0f, ones16, hu, dhb, a1);
    mxfp4_block_u8_accum(r2 + off, lut256, mask0f, ones16, hu, dhb, a2);
    mxfp4_block_u8_accum(r3 + off, lut256, mask0f, ones16, hu, dhb, a3);
  }
  out[0] = hsum256_ps(a0);
  out[1] = hsum256_ps(a1);
  out[2] = hsum256_ps(a2);
  out[3] = hsum256_ps(a3);
}

// Multi-token (2 <= M <= 4) INT8 VPMADDUBSW MXFP4 dot for 1 row (reads weight ONCE for M tokens!).
VX_NC_AVX2_ATTR
void dot_mxfp4_multi_tok_i8_avx2(const uint8_t* row,
                                 const uint8_t* const* x_abs,
                                 const int8_t* const* x_sgn,
                                 const float* const* dx,
                                 int M, int n, float* out) {
  const __m128i lut128 = _mm_setr_epi8(0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12);
  const __m256i lut256 = _mm256_broadcastsi128_si256(lut128);
  const __m128i mask0f = _mm_set1_epi8(0x0F);
  const __m256i ones16 = _mm256_set1_epi16(1);
  const int nb = n >> 5;
  __m256 acc[4] = {_mm256_setzero_ps(), _mm256_setzero_ps(), _mm256_setzero_ps(), _mm256_setzero_ps()};

  for (int b = 0; b < nb; ++b) {
    const uint8_t* blk = row + static_cast<size_t>(b) * 17;
    const float dw = quant::nvfp::ue8m0_to_f32_half(blk[0]);
    const __m256i w = decode_mxfp4_i8x32(blk, lut256, mask0f);
    const int off = b << 5;
    for (int m = 0; m < M; ++m) {
      const float d = dw * dx[m][b];
      const __m256i xa = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x_abs[m] + off));
      const __m256i xs = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x_sgn[m] + off));
      const __m256i sw = _mm256_sign_epi8(w, xs);
      const __m256i p16 = _mm256_maddubs_epi16(xa, sw);
      const __m256i p32 = _mm256_madd_epi16(p16, ones16);
      acc[m] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(p32), _mm256_set1_ps(d), acc[m]);
    }
  }
  for (int m = 0; m < M; ++m) out[m] = hsum256_ps(acc[m]);
}

// Multi-token (2 <= M <= 4) U8 VPMADDUBSW MXFP4 dot for 1 row (non-negative ReLU^2 hidden, reads weight ONCE!).
VX_NC_AVX2_ATTR
void dot_mxfp4_multi_tok_u8_avx2(const uint8_t* row,
                                 const uint8_t* const* h_u8,
                                 const float* const* dh,
                                 const uint8_t* any_nz,
                                 int M, int n, float* out) {
  const __m128i lut128 = _mm_setr_epi8(0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12);
  const __m256i lut256 = _mm256_broadcastsi128_si256(lut128);
  const __m128i mask0f = _mm_set1_epi8(0x0F);
  const __m256i ones16 = _mm256_set1_epi16(1);
  const int nb = n >> 5;
  __m256 acc[4] = {_mm256_setzero_ps(), _mm256_setzero_ps(), _mm256_setzero_ps(), _mm256_setzero_ps()};

  for (int b = 0; b < nb; ++b) {
    if (!any_nz[b]) continue;
    const uint8_t* blk = row + static_cast<size_t>(b) * 17;
    const float dw = quant::nvfp::ue8m0_to_f32_half(blk[0]);
    const __m256i w = decode_mxfp4_i8x32(blk, lut256, mask0f);
    const int off = b << 5;
    for (int m = 0; m < M; ++m) {
      const float d = dw * dh[m][b];
      if (d == 0.0f) continue;
      const __m256i hu = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(h_u8[m] + off));
      const __m256i p16 = _mm256_maddubs_epi16(hu, w);
      const __m256i p32 = _mm256_madd_epi16(p16, ones16);
      acc[m] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(p32), _mm256_set1_ps(d), acc[m]);
    }
  }
  for (int m = 0; m < M; ++m) out[m] = hsum256_ps(acc[m]);
}

// 1-row exact FP32-activation MXFP4 dot product using PSHUFB nibble LUT.
VX_NC_AVX2_ATTR
float dot_mxfp4_avx2(const uint8_t* row, const float* x, int n) {
  const __m128i lut = _mm_setr_epi8(0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12);
  const __m128i mask0f = _mm_set1_epi8(0x0F);
  const int nb = n / 32;
  __m256 acc = _mm256_setzero_ps();

  for (int b = 0; b < nb; ++b) {
    const uint8_t* blk = row + static_cast<size_t>(b) * 17;
    const float d = quant::nvfp::ue8m0_to_f32_half(blk[0]);
    const __m128i raw = _mm_loadu_si128(reinterpret_cast<const __m128i*>(blk + 1));
    const __m128i lo_idx = _mm_and_si128(raw, mask0f);
    const __m128i hi_idx = _mm_and_si128(_mm_srli_epi16(raw, 4), mask0f);
    const __m128i lo_i8 = _mm_shuffle_epi8(lut, lo_idx);
    const __m128i hi_i8 = _mm_shuffle_epi8(lut, hi_idx);

    const float* xb = x + b * 32;
    const __m256 w0 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(lo_i8));
    const __m256 w1 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(lo_i8, 8)));
    const __m256 w2 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(hi_i8));
    const __m256 w3 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(hi_i8, 8)));

    __m256 p0 = _mm256_mul_ps(w0, _mm256_loadu_ps(xb + 0));
    __m256 p1 = _mm256_mul_ps(w1, _mm256_loadu_ps(xb + 8));
    p0 = _mm256_fmadd_ps(w2, _mm256_loadu_ps(xb + 16), p0);
    p1 = _mm256_fmadd_ps(w3, _mm256_loadu_ps(xb + 24), p1);
    const __m256 bsum = _mm256_add_ps(p0, p1);
    acc = _mm256_fmadd_ps(bsum, _mm256_set1_ps(d), acc);
  }
  return hsum256_ps(acc);
}

VX_NC_AVX2_ATTR
inline void mxfp4_block_accum_avx2(const uint8_t* blk, __m128i lut, __m128i mask0f,
                                   __m256 x0, __m256 x1, __m256 x2, __m256 x3, __m256& acc) {
  const float d = quant::nvfp::ue8m0_to_f32_half(blk[0]);
  const __m128i raw = _mm_loadu_si128(reinterpret_cast<const __m128i*>(blk + 1));
  const __m128i lo_i8 = _mm_shuffle_epi8(lut, _mm_and_si128(raw, mask0f));
  const __m128i hi_i8 = _mm_shuffle_epi8(lut, _mm_and_si128(_mm_srli_epi16(raw, 4), mask0f));
  __m256 p0 = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(lo_i8)), x0);
  __m256 p1 = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(lo_i8, 8))), x1);
  p0 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(hi_i8)), x2, p0);
  p1 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(hi_i8, 8))), x3, p1);
  acc = _mm256_fmadd_ps(_mm256_add_ps(p0, p1), _mm256_set1_ps(d), acc);
}

VX_NC_AVX2_ATTR
void dot4_mxfp4_avx2(const uint8_t* r0, const uint8_t* r1, const uint8_t* r2, const uint8_t* r3,
                     const float* x, int n, float out[4]) {
  const __m128i lut = _mm_setr_epi8(0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12);
  const __m128i mask0f = _mm_set1_epi8(0x0F);
  const int nb = n / 32;
  __m256 a0 = _mm256_setzero_ps();
  __m256 a1 = _mm256_setzero_ps();
  __m256 a2 = _mm256_setzero_ps();
  __m256 a3 = _mm256_setzero_ps();

  for (int b = 0; b < nb; ++b) {
    const float* xb = x + b * 32;
    const __m256 x0 = _mm256_loadu_ps(xb + 0);
    const __m256 x1 = _mm256_loadu_ps(xb + 8);
    const __m256 x2 = _mm256_loadu_ps(xb + 16);
    const __m256 x3 = _mm256_loadu_ps(xb + 24);
    const size_t off = static_cast<size_t>(b) * 17;
    mxfp4_block_accum_avx2(r0 + off, lut, mask0f, x0, x1, x2, x3, a0);
    mxfp4_block_accum_avx2(r1 + off, lut, mask0f, x0, x1, x2, x3, a1);
    mxfp4_block_accum_avx2(r2 + off, lut, mask0f, x0, x1, x2, x3, a2);
    mxfp4_block_accum_avx2(r3 + off, lut, mask0f, x0, x1, x2, x3, a3);
  }
  out[0] = hsum256_ps(a0);
  out[1] = hsum256_ps(a1);
  out[2] = hsum256_ps(a2);
  out[3] = hsum256_ps(a3);
}

VX_NC_AVX2_ATTR
void dot4_mxfp4_sparse_avx2(const uint8_t* r0, const uint8_t* r1, const uint8_t* r2, const uint8_t* r3,
                            const float* x, const uint8_t* block_nz, int n, float out[4]) {
  const __m128i lut = _mm_setr_epi8(0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12);
  const __m128i mask0f = _mm_set1_epi8(0x0F);
  const int nb = n / 32;
  __m256 a0 = _mm256_setzero_ps();
  __m256 a1 = _mm256_setzero_ps();
  __m256 a2 = _mm256_setzero_ps();
  __m256 a3 = _mm256_setzero_ps();

  for (int b = 0; b < nb; ++b) {
    if (!block_nz[b]) continue;
    const float* xb = x + b * 32;
    const __m256 x0 = _mm256_loadu_ps(xb + 0);
    const __m256 x1 = _mm256_loadu_ps(xb + 8);
    const __m256 x2 = _mm256_loadu_ps(xb + 16);
    const __m256 x3 = _mm256_loadu_ps(xb + 24);
    const size_t off = static_cast<size_t>(b) * 17;
    mxfp4_block_accum_avx2(r0 + off, lut, mask0f, x0, x1, x2, x3, a0);
    mxfp4_block_accum_avx2(r1 + off, lut, mask0f, x0, x1, x2, x3, a1);
    mxfp4_block_accum_avx2(r2 + off, lut, mask0f, x0, x1, x2, x3, a2);
    mxfp4_block_accum_avx2(r3 + off, lut, mask0f, x0, x1, x2, x3, a3);
  }
  out[0] = hsum256_ps(a0);
  out[1] = hsum256_ps(a1);
  out[2] = hsum256_ps(a2);
  out[3] = hsum256_ps(a3);
}

VX_NC_AVX2_ATTR
void dot_mxfp4_multi_tok_avx2(const uint8_t* row, const float* const* xs, int M, int n, float* out) {
  const __m128i lut = _mm_setr_epi8(0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12);
  const __m128i mask0f = _mm_set1_epi8(0x0F);
  const int nb = n / 32;
  __m256 acc[4] = {_mm256_setzero_ps(), _mm256_setzero_ps(), _mm256_setzero_ps(), _mm256_setzero_ps()};

  for (int b = 0; b < nb; ++b) {
    const uint8_t* blk = row + static_cast<size_t>(b) * 17;
    const __m256 vd = _mm256_set1_ps(quant::nvfp::ue8m0_to_f32_half(blk[0]));
    const __m128i raw = _mm_loadu_si128(reinterpret_cast<const __m128i*>(blk + 1));
    const __m128i lo_i8 = _mm_shuffle_epi8(lut, _mm_and_si128(raw, mask0f));
    const __m128i hi_i8 = _mm_shuffle_epi8(lut, _mm_and_si128(_mm_srli_epi16(raw, 4), mask0f));
    const __m256 w0 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(lo_i8));
    const __m256 w1 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(lo_i8, 8)));
    const __m256 w2 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(hi_i8));
    const __m256 w3 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(hi_i8, 8)));

    const int off = b * 32;
    for (int m = 0; m < M; ++m) {
      const float* xb = xs[m] + off;
      __m256 p0 = _mm256_mul_ps(w0, _mm256_loadu_ps(xb + 0));
      __m256 p1 = _mm256_mul_ps(w1, _mm256_loadu_ps(xb + 8));
      p0 = _mm256_fmadd_ps(w2, _mm256_loadu_ps(xb + 16), p0);
      p1 = _mm256_fmadd_ps(w3, _mm256_loadu_ps(xb + 24), p1);
      acc[m] = _mm256_fmadd_ps(_mm256_add_ps(p0, p1), vd, acc[m]);
    }
  }
  for (int m = 0; m < M; ++m) out[m] = hsum256_ps(acc[m]);
}

VX_NC_AVX2_ATTR
float dot_q8_0_avx2(const uint8_t* row, const float* x, int n) {
  const int nb = n / 32;
  __m256 acc = _mm256_setzero_ps();
  for (int b = 0; b < nb; ++b) {
    const uint8_t* blk = row + static_cast<size_t>(b) * 34;
    uint16_t d16 = 0;
    std::memcpy(&d16, blk, 2);
    const __m256 vd = _mm256_set1_ps(f16_bits_to_f32(d16));
    const __m128i q0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(blk + 2));
    const __m128i q1 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(blk + 18));
    const float* xb = x + b * 32;
    __m256 p0 = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(q0)), _mm256_loadu_ps(xb + 0));
    __m256 p1 = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(q0, 8))), _mm256_loadu_ps(xb + 8));
    p0 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(q1)), _mm256_loadu_ps(xb + 16), p0);
    p1 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(q1, 8))), _mm256_loadu_ps(xb + 24), p1);
    acc = _mm256_fmadd_ps(_mm256_add_ps(p0, p1), vd, acc);
  }
  return hsum256_ps(acc);
}

VX_NC_AVX2_ATTR
float dot_bf16_avx2(const uint8_t* row, const float* x, int n) {
  const auto* w = reinterpret_cast<const uint16_t*>(row);
  __m256 acc = _mm256_setzero_ps();
  int i = 0;
  for (; i + 8 <= n; i += 8) {
    const __m128i b16 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(w + i));
    const __m256i u32 = _mm256_slli_epi32(_mm256_cvtepu16_epi32(b16), 16);
    const __m256 wf = _mm256_castsi256_ps(u32);
    acc = _mm256_fmadd_ps(wf, _mm256_loadu_ps(x + i), acc);
  }
  float s = hsum256_ps(acc);
  for (; i < n; ++i) s += quant::bf16_to_f32(w[i]) * x[i];
  return s;
}

VX_NC_AVX2_ATTR
float dot_f32_avx2(const uint8_t* row, const float* x, int n) {
  const auto* w = reinterpret_cast<const float*>(row);
  __m256 acc = _mm256_setzero_ps();
  int i = 0;
  for (; i + 8 <= n; i += 8) {
    acc = _mm256_fmadd_ps(_mm256_loadu_ps(w + i), _mm256_loadu_ps(x + i), acc);
  }
  float s = hsum256_ps(acc);
  for (; i < n; ++i) s += w[i] * x[i];
  return s;
}

// Large prefill only. Keep the original scalar rounding mode for Q8 and U8.
VX_NC_AVX2_ATTR
inline float max32_avx2(__m256 a, __m256 b, __m256 c, __m256 d) {
  const __m256 v = _mm256_max_ps(_mm256_max_ps(a, b), _mm256_max_ps(c, d));
  __m128 m = _mm_max_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps(v, 1));
  m = _mm_max_ps(m, _mm_movehl_ps(m, m));
  return _mm_cvtss_f32(_mm_max_ss(m, _mm_movehdup_ps(m)));
}

template<bool Signed>
VX_NC_AVX2_ATTR
inline __m256i pack32_avx2(__m256 a, __m256 b, __m256 c, __m256 d, float inv) {
  const __m256 s = _mm256_set1_ps(inv);
  const __m256i ab = _mm256_packs_epi32(_mm256_cvtps_epi32(_mm256_mul_ps(a, s)),
                                         _mm256_cvtps_epi32(_mm256_mul_ps(b, s)));
  const __m256i cd = _mm256_packs_epi32(_mm256_cvtps_epi32(_mm256_mul_ps(c, s)),
                                         _mm256_cvtps_epi32(_mm256_mul_ps(d, s)));
  const __m256i q = Signed ? _mm256_packs_epi16(ab, cd) : _mm256_packus_epi16(ab, cd);
  // Both pack stages operate within 128-bit lanes.
  return _mm256_permutevar8x32_epi32(q, _mm256_setr_epi32(0, 4, 1, 5, 2, 6, 3, 7));
}

VX_NC_AVX2_ATTR
void quantize_signed_q8_blocks_avx2(const float* x, size_t nb, uint8_t* xa, int8_t* xs, float* dx) {
  const __m256 sign = _mm256_set1_ps(-0.0f);
  for (size_t b = 0; b < nb; ++b, x += 32) {
    const __m256 v0 = _mm256_loadu_ps(x);
    const __m256 v1 = _mm256_loadu_ps(x + 8);
    const __m256 v2 = _mm256_loadu_ps(x + 16);
    const __m256 v3 = _mm256_loadu_ps(x + 24);
    const float a = max32_avx2(_mm256_andnot_ps(sign, v0), _mm256_andnot_ps(sign, v1),
                               _mm256_andnot_ps(sign, v2), _mm256_andnot_ps(sign, v3));
    dx[b] = a * (1.0f / 127.0f);
    const __m256i q = pack32_avx2<true>(v0, v1, v2, v3, dx[b] > 0.0f ? 127.0f / a : 0.0f);
    _mm256_storeu_si256(reinterpret_cast<__m256i*>(xs + b * 32), q);
    _mm256_storeu_si256(reinterpret_cast<__m256i*>(xa + b * 32), _mm256_abs_epi8(q));
  }
}

VX_NC_AVX2_ATTR
inline __m256 tanh_nonneg_avx2(__m256 u) {
  // [9/8] Pade from the continued fraction of tanh. Bound the polynomial
  // argument even in lanes that saturate, to avoid overflow for large inputs.
  const __m256 six = _mm256_set1_ps(6.0f);
  const __m256 x = _mm256_min_ps(u, six);
  const __m256 z = _mm256_mul_ps(x, x);
  __m256 p = _mm256_add_ps(z, _mm256_set1_ps(990.0f));
  __m256 q = _mm256_fmadd_ps(z, _mm256_set1_ps(45.0f), _mm256_set1_ps(13860.0f));
  p = _mm256_fmadd_ps(p, z, _mm256_set1_ps(135135.0f));
  q = _mm256_fmadd_ps(q, z, _mm256_set1_ps(945945.0f));
  p = _mm256_fmadd_ps(p, z, _mm256_set1_ps(4729725.0f));
  q = _mm256_fmadd_ps(q, z, _mm256_set1_ps(16216200.0f));
  p = _mm256_fmadd_ps(p, z, _mm256_set1_ps(34459425.0f));
  q = _mm256_fmadd_ps(q, z, _mm256_set1_ps(34459425.0f));
  return _mm256_blendv_ps(_mm256_div_ps(_mm256_mul_ps(x, p), q), _mm256_set1_ps(1.0f),
                          _mm256_cmp_ps(u, six, _CMP_GE_OQ));
}

VX_NC_AVX2_ATTR
inline void clamp_relu_sqr_avx2(float* h, float limit) {
  const __m256 lim = _mm256_set1_ps(limit);
  for (int i = 0; i < 32; i += 8) {
    __m256 x = _mm256_max_ps(_mm256_loadu_ps(h + i), _mm256_setzero_ps());
    if (limit > 0.0f) x = _mm256_mul_ps(lim, tanh_nonneg_avx2(_mm256_div_ps(x, lim)));
    _mm256_storeu_ps(h + i, _mm256_mul_ps(x, x));
  }
}

VX_NC_AVX2_ATTR
inline uint8_t quantize_nonneg_u8_block32_avx2(const float* h, uint8_t* hu, float& dh) {
  const __m256 v0 = _mm256_loadu_ps(h);
  const __m256 v1 = _mm256_loadu_ps(h + 8);
  const __m256 v2 = _mm256_loadu_ps(h + 16);
  const __m256 v3 = _mm256_loadu_ps(h + 24);
  const float a = max32_avx2(v0, v1, v2, v3);
  dh = a * (1.0f / 255.0f);
  const __m256i q = a > 0.0f ? pack32_avx2<false>(v0, v1, v2, v3, 255.0f / a) : _mm256_setzero_si256();
  _mm256_storeu_si256(reinterpret_cast<__m256i*>(hu), q);
  return a > 0.0f;
}

// U8 down projections always have complete 32-element panels. Build
// each tile mask in a register and overwrite it once, including the tail.
VX_NC_AVX2_ATTR
void quantize_panel_avx2(PrefillScratch& s, size_t nm, int b, int nb, float limit,
                         bool fast_up, bool keep_fp32) {
  uint8_t any = 0;
  for (size_t off = 0; off < nm; off += 4) {
    uint8_t mask = 0;
    for (size_t m = off; m < std::min(off + 4, nm); ++m) {
      float* h = s.h32.data() + m * 32;
      if (fast_up) {
        clamp_relu_sqr_avx2(h, limit);
      } else {
        for (int j = 0; j < 32; ++j) h[j] = clamp_relu_sqr_f32(h[j], limit);
      }
      const size_t block = m * nb + b;
      if (keep_fp32) std::memcpy(s.hidden.data() + block * 32, h, 32 * sizeof(float));
      const uint8_t nz = quantize_nonneg_u8_block32_avx2(h, s.hu_all.data() + block * 32, s.hd_all[block]);
      mask |= static_cast<uint8_t>(nz << (m - off));
    }
    s.tile_nz[(off / 4) * nb + b] = mask;
    any |= mask;
  }
  s.group_any_nz[b] = (any != 0);
}

constexpr int kDownBlocks = 1024 / 32;

// Decode each packed block once for the whole group. Worker-owned storage
// also handles D > 4096 without a variable-size stack allocation.
VX_NC_AVX2_ATTR
inline void unpack_pair_avx2(PrefillScratch& s, const uint8_t* row, size_t stride,
                              int nb, const uint8_t* active) {
  const __m256i lut = _mm256_broadcastsi128_si256(
      _mm_setr_epi8(0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12));
  const __m128i mask = _mm_set1_epi8(15);
  for (int b = 0; b < nb; ++b, row += 17) {
    if (active && !active[b]) continue;
    if ((b & 3) == 0 && b + 8 < nb) {
      _mm_prefetch(reinterpret_cast<const char*>(row + 8 * 17), _MM_HINT_T0);
      _mm_prefetch(reinterpret_cast<const char*>(row + stride + 8 * 17), _MM_HINT_T0);
    }
    auto& w = s.weights[b];
    _mm256_store_si256(reinterpret_cast<__m256i*>(w.w0), decode_mxfp4_i8x32(row, lut, mask));
    _mm256_store_si256(reinterpret_cast<__m256i*>(w.w1), decode_mxfp4_i8x32(row + stride, lut, mask));
    s.scales[b] = {quant::nvfp::ue8m0_to_f32_half(row[0]), quant::nvfp::ue8m0_to_f32_half(row[stride])};
  }
}

struct InputTile {
  const uint8_t* q[4];
  const float* d[4];
  const uint8_t* nz;
};

VX_NC_AVX2_ATTR
inline __m256 madd_q8_avx2(__m256 acc, __m256i x, __m256i w, __m256 scale) {
  const __m256i p = _mm256_maddubs_epi16(x, w);
  const __m256i sum = _mm256_madd_epi16(p, _mm256_set1_epi16(1));
  return _mm256_fmadd_ps(_mm256_cvtepi32_ps(sum), scale, acc);
}

// 2 rows x M tokens. Up uses signed Q8, down uses U8. A zero tile mask
// also guards every block omitted by unpack_pair_avx2. For partial masks
// the inactive lanes already have zero bytes and scale, so avoid branching.
template<int M, bool Up>
VX_NC_AVX2_ATTR
void dot_pair_avx2(const PrefillScratch& s, const InputTile& x, int nb, float* dst) {
  __m256 a[M] = {}, c[M] = {};
  for (int b = 0; b < nb; ++b) {
    if constexpr (!Up) {
      if (!x.nz[b]) continue;
    }
    const auto& w = s.weights[b];
    const __m256i w0 = _mm256_load_si256(reinterpret_cast<const __m256i*>(w.w0));
    const __m256i w1 = _mm256_load_si256(reinterpret_cast<const __m256i*>(w.w1));
    const auto& d = s.scales[b];
    for (int m = 0; m < M; ++m) {
      const __m256i q = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x.q[m] + b * 32));
      const __m256 dx = _mm256_set1_ps(x.d[m][b]);
      if constexpr (Up) {
        const __m256i u = _mm256_abs_epi8(q);
        a[m] = madd_q8_avx2(a[m], u, _mm256_sign_epi8(w0, q), _mm256_mul_ps(_mm256_set1_ps(d.d0), dx));
        c[m] = madd_q8_avx2(c[m], u, _mm256_sign_epi8(w1, q), _mm256_mul_ps(_mm256_set1_ps(d.d1), dx));
      } else {
        // Broadcast both scales together to leave room for all eight accumulators.
        const __m128i pair = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(&d));
        const __m256 scales = _mm256_mul_ps(dx, _mm256_castsi256_ps(_mm256_broadcastq_epi64(pair)));
        a[m] = madd_q8_avx2(a[m], q, w0, _mm256_moveldup_ps(scales));
        c[m] = madd_q8_avx2(c[m], q, w1, _mm256_movehdup_ps(scales));
      }
    }
  }
  for (int m = 0; m < M; ++m) {
    if constexpr (Up) {
      dst[32 * m] = hsum256_ps(a[m]);
      dst[32 * m + 1] = hsum256_ps(c[m]);
    } else {
      dst[2 * m] += hsum256_ps(a[m]);
      dst[2 * m + 1] += hsum256_ps(c[m]);
    }
  }
}

template<bool Up>
VX_NC_AVX2_ATTR
inline void dot_tile_avx2(const PrefillScratch& s, const InputTile& x, int nb, int count, float* dst) {
  switch (count) {
    case 4: dot_pair_avx2<4, Up>(s, x, nb, dst); break;
    case 3: dot_pair_avx2<3, Up>(s, x, nb, dst); break;
    case 2: dot_pair_avx2<2, Up>(s, x, nb, dst); break;
    case 1: dot_pair_avx2<1, Up>(s, x, nb, dst); break;
  }
}

VX_NC_AVX2_ATTR
void prefill_up_panel_avx2(PrefillScratch& s, const uint8_t* up, size_t stride, int nr, int D,
                           const CpuBatchExpertEntry* entries, int total_m, const int8_t* xs, const float* dx) {
  const int nb = D / 32;
  for (int r = 0; r < nr; r += 2) {
    unpack_pair_avx2(s, up + r * stride, stride, nb, nullptr);
    for (int off = 0; off < total_m; off += 4) {
      const int count = std::min(4, total_m - off);
      InputTile x;
      for (int m = 0; m < count; ++m) {
        const size_t tok = entries[off + m].token_idx;
        x.q[m] = reinterpret_cast<const uint8_t*>(xs + tok * D);
        x.d[m] = dx + tok * nb;
      }
      dot_tile_avx2<true>(s, x, nb, count, s.h32.data() + static_cast<size_t>(off) * 32 + r);
    }
  }
}

VX_NC_AVX2_ATTR
void prefill_down_pair_avx2(PrefillScratch& s, const uint8_t* row, size_t stride, int FF, int total_m) {
  const int nb = FF / 32;
  std::fill_n(s.out_tmp.data(), static_cast<size_t>(total_m) * 2, 0.0f);
  for (int k = 0; k < nb; k += kDownBlocks) {
    const int nk = std::min(kDownBlocks, nb - k);
    unpack_pair_avx2(s, row + static_cast<size_t>(k) * 17, stride, nk, s.group_any_nz.data() + k);
    for (int off = 0; off < total_m; off += 4) {
      const int count = std::min(4, total_m - off);
      InputTile x;
      x.nz = s.tile_nz.data() + static_cast<size_t>(off / 4) * nb + k;
      for (int m = 0; m < count; ++m) {
        const size_t b = static_cast<size_t>(off + m) * nb + k;
        x.q[m] = s.hu_all.data() + b * 32;
        x.d[m] = s.hd_all.data() + b;
      }
      dot_tile_avx2<false>(s, x, nk, count, s.out_tmp.data() + static_cast<size_t>(off) * 2);
    }
  }
}

VX_NC_AVX2_ATTR
void reduce_prefill_avx2(const std::vector<std::unique_ptr<float[]>>& inputs, float* out, size_t i, size_t end) {
  for (; i + 32 <= end; i += 32) {
    __m256 a = _mm256_setzero_ps(), b = a, c = a, d = a;
    for (const auto& input : inputs) {
      const float* p = input.get() + i;
      a = _mm256_add_ps(a, _mm256_loadu_ps(p));
      b = _mm256_add_ps(b, _mm256_loadu_ps(p + 8));
      c = _mm256_add_ps(c, _mm256_loadu_ps(p + 16));
      d = _mm256_add_ps(d, _mm256_loadu_ps(p + 24));
    }
    _mm256_storeu_ps(out + i, a);
    _mm256_storeu_ps(out + i + 8, b);
    _mm256_storeu_ps(out + i + 16, c);
    _mm256_storeu_ps(out + i + 24, d);
  }
  for (; i < end; ++i) {
    float sum = 0.0f;
    for (const auto& input : inputs) sum += input[i];
    out[i] = sum;
  }
}

#endif  // VX_NC_AVX2_COMPILE

float dot_row_dispatch(const uint8_t* row, uint32_t type, const float* x, int n, bool avx2, std::vector<float>& tmp) {
  (void)avx2;
  if (type == static_cast<uint32_t>(GgmlType::MXFP4) && (n % 32 == 0)) {
#if VX_NC_AVX2_COMPILE
    if (avx2) return dot_mxfp4_avx2(row, x, n);
#endif
    return dot_mxfp4_scalar(row, x, n);
  }
  if (type == static_cast<uint32_t>(GgmlType::Q8_0) && (n % 32 == 0)) {
#if VX_NC_AVX2_COMPILE
    if (avx2) return dot_q8_0_avx2(row, x, n);
#endif
    return dot_q8_0_scalar(row, x, n);
  }
  if (type == static_cast<uint32_t>(GgmlType::BF16)) {
#if VX_NC_AVX2_COMPILE
    if (avx2) return dot_bf16_avx2(row, x, n);
#endif
    return dot_bf16_scalar(row, x, n);
  }
  if (type == static_cast<uint32_t>(GgmlType::F32)) {
#if VX_NC_AVX2_COMPILE
    if (avx2) return dot_f32_avx2(row, x, n);
#endif
    return dot_f32_scalar(row, x, n);
  }
  if (static_cast<int>(tmp.size()) < n) tmp.resize(static_cast<size_t>(n));
  quant::dequant_row(type, row, tmp.data(), n);
#if VX_NC_AVX2_COMPILE
  if (avx2) return dot_f32_avx2(reinterpret_cast<const uint8_t*>(tmp.data()), x, n);
#endif
  return dot_f32_scalar(reinterpret_cast<const uint8_t*>(tmp.data()), x, n);
}

// Keep the packed row hot across all token tiles. The old one-token tail
// used the GEMV summation order, which dot_row_dispatch also implements.
template<bool Up>
void prefill_dot_row(const uint8_t* row, uint32_t type, int n, const float* src,
                     const CpuBatchExpertEntry* entries, int total_m, bool avx2,
                     std::vector<float>& deq, float* dst, int stride) {
  for (int off = 0; off < total_m; off += 4) {
    const int count = std::min(4, total_m - off);
    const float* x[4];
    float y[4];
    for (int m = 0; m < count; ++m) {
      const size_t idx = Up ? entries[off + m].token_idx : off + m;
      x[m] = src + idx * n;
    }
#if VX_NC_AVX2_COMPILE
    if (avx2 && type == static_cast<uint32_t>(GgmlType::MXFP4) && n % 32 == 0 && count > 1) {
      dot_mxfp4_multi_tok_avx2(row, x, count, n, y);
    } else
#endif
    {
      for (int m = 0; m < count; ++m) y[m] = dot_row_dispatch(row, type, x[m], n, avx2, deq);
    }
    for (int m = 0; m < count; ++m) {
      const auto& entry = entries[off + m];
      if constexpr (Up) dst[static_cast<size_t>(off + m) * stride] = y[m];
      else dst[static_cast<size_t>(entry.token_idx) * stride] += entry.weight * y[m];
    }
  }
}

void quantize_row_f32_to_q8_0(const float* src, int n, uint8_t* dst) {
  const int nb = n / 32;
  for (int b = 0; b < nb; ++b) {
    const float* xb = src + b * 32;
    float amax = 0.0f;
    for (int i = 0; i < 32; ++i) {
      const float a = std::fabs(xb[i]);
      if (a > amax) amax = a;
    }
    const float d = amax / 127.0f;
    const float id = d > 0.0f ? (1.0f / d) : 0.0f;
    const uint16_t d16 = f32_to_f16_bits(d);
    uint8_t* blk = dst + static_cast<size_t>(b) * 34;
    std::memcpy(blk, &d16, 2);
    auto* qs = reinterpret_cast<int8_t*>(blk + 2);
    for (int i = 0; i < 32; ++i) {
      const int q = static_cast<int>(std::lrintf(xb[i] * id));
      qs[i] = static_cast<int8_t>(std::clamp(q, -127, 127));
    }
  }
}

}  // namespace

struct CpuMoePool::Impl {
  int n_threads = 1;
  bool avx2_fma = false;
  bool fast_int8 = false;

  // Low-latency hybrid spin-then-sleep pool synchronization
  std::vector<std::thread> workers;
  std::mutex mu;
  std::condition_variable cv_work;
  std::mutex done_mu;
  std::condition_variable cv_done;
  std::atomic<uint64_t> work_gen{0};
  std::atomic<int> remaining{0};
  std::atomic<bool> stop{false};
  std::atomic<int> sleeping{0};
  std::atomic<bool> waiter_sleeping{false};

  // Persistent phase-1 -> phase-2 spin barrier (zero per-layer heap allocations)
  std::atomic<int> bar_cnt{0};
  std::atomic<uint64_t> bar_gen{0};
  std::atomic<bool> bar_abort{false};
  std::mutex err_mu;
  std::exception_ptr worker_err;

  std::function<void(int)> task_fn;

  // Shared job state
  enum class AsyncMode : uint8_t { None, Decode, Prefill };
  AsyncMode async_mode = AsyncMode::None;
  HostExpertMatrix mat{};
  const float* latent_in = nullptr;
  float* out_latent = nullptr;
  float relu_clamp = 16.0f;
  int prefill_T = 0;

  // Persistent decode buffers (sized once, reused across all layers/tokens)
  std::vector<CpuExpertJob> decode_jobs;
  std::vector<uint8_t> dec_x_abs;
  std::vector<int8_t> dec_x_sgn;
  std::vector<float> dec_x_d;
  std::vector<float> dec_all_h;       // [n_jobs * FF]
  std::vector<uint8_t> dec_all_h_u8;  // [n_jobs * FF]
  std::vector<float> dec_all_h_d;     // [n_jobs * (FF/32)]
  std::vector<uint8_t> dec_all_h_nz;  // [n_jobs * (FF/32)]

  // Persistent flat prefill buffers (zero per-layer inner heap allocations!)
  struct FlatGroup {
    int32_t expert_id = -1;
    int32_t off = 0;
    int32_t cnt = 0;
  };
  std::vector<CpuBatchExpertEntry> pf_sorted;
  std::vector<FlatGroup> pf_groups;
  std::vector<uint8_t> pf_x_abs;
  std::vector<int8_t> pf_x_sgn;
  std::vector<float> pf_x_d;
  // Shared 2-phase row-tile buffers for small-T batched verify (T <= 8): eliminates tail stragglers!
  std::vector<float> pf_all_h;
  std::vector<uint8_t> pf_all_h_u8;
  std::vector<float> pf_all_h_d;
  std::vector<uint8_t> pf_all_h_nz;
  size_t acc_capacity = 0;
  std::vector<std::unique_ptr<float[]>> tid_acc;
  std::vector<PrefillScratch> tid_scratch;
  std::vector<std::vector<float>> tid_deq;
  std::atomic<int64_t> next_idx{0};

  explicit Impl(int req_threads) {
    const platform::CpuInfo ci = platform::cpu_info();
    // Collect distinct physical cores (preferring Performance cores on hybrid CPUs) to avoid SMT contention
    // with spin-barriers and saturate DRAM bandwidth cleanly.
    std::vector<platform::LogicalCpu> phys_cpus;
    std::vector<int> seen_cores;
    auto add_core_kind = [&](bool perf_only) {
      for (const auto& c : ci.cpus) {
        if (perf_only && c.kind != platform::CoreKind::Performance) continue;
        if (!perf_only && c.kind == platform::CoreKind::Performance) continue;
        if (std::find(seen_cores.begin(), seen_cores.end(), c.core) != seen_cores.end()) continue;
        seen_cores.push_back(c.core);
        phys_cpus.push_back(c);
      }
    };
    add_core_kind(true);
    add_core_kind(false);

    int phys = ci.physical_cores > 0 ? ci.physical_cores : static_cast<int>(phys_cpus.size());
    if (phys < 1) {
      int hw = static_cast<int>(std::thread::hardware_concurrency());
      phys = std::max(1, hw > 2 ? hw / 2 : hw);
    }
    n_threads = req_threads > 0 ? req_threads : std::min(phys, 16);
    if (n_threads < 1) n_threads = 1;

    avx2_fma = VX_NC_AVX2_COMPILE ? detect_avx2_fma() : false;

    tid_acc.resize(static_cast<size_t>(n_threads));
    tid_scratch.resize(static_cast<size_t>(n_threads));
    tid_deq.resize(static_cast<size_t>(n_threads));

    workers.reserve(static_cast<size_t>(n_threads));
    const bool pin_workers = (n_threads <= static_cast<int>(phys_cpus.size()));
    for (int t = 0; t < n_threads; ++t) {
      const platform::LogicalCpu target_cpu = pin_workers ? phys_cpus[static_cast<size_t>(t)] : platform::LogicalCpu{};
      workers.emplace_back([this, t, pin_workers, target_cpu] {
        if (pin_workers && target_cpu.id >= 0) {
          (void)platform::pin_current_thread(target_cpu);
        }
        worker_loop(t);
      });
    }
  }

  ~Impl() {
    wait_idle();
    stop.store(true, std::memory_order_release);
    work_gen.fetch_add(1, std::memory_order_release);
    {
      std::lock_guard<std::mutex> lk(mu);
    }
    cv_work.notify_all();
    for (auto& w : workers) {
      if (w.joinable()) w.join();
    }
  }

  void worker_loop(int tid) {
    uint64_t my_gen = 0;
    constexpr int kSpinIters = 25000;
    for (;;) {
      uint64_t g = work_gen.load(std::memory_order_acquire);
      if (g == my_gen) {
        int spins = 0;
        while ((g = work_gen.load(std::memory_order_acquire)) == my_gen && spins < kSpinIters) {
          cpu_pause();
          ++spins;
        }
        if (g == my_gen) {
          sleeping.fetch_add(1, std::memory_order_seq_cst);
          std::unique_lock<std::mutex> lk(mu);
          cv_work.wait(lk, [&] {
            return work_gen.load(std::memory_order_seq_cst) != my_gen || stop.load(std::memory_order_acquire);
          });
          sleeping.fetch_sub(1, std::memory_order_seq_cst);
          g = work_gen.load(std::memory_order_acquire);
        }
      }
      if (stop.load(std::memory_order_acquire)) return;
      my_gen = g;
      if (task_fn) {
        try {
          task_fn(tid);
        } catch (...) {
          bar_abort.store(true, std::memory_order_release);
          std::lock_guard<std::mutex> lk(err_mu);
          if (!worker_err) worker_err = std::current_exception();
        }
      }
      if (remaining.fetch_sub(1, std::memory_order_seq_cst) == 1) {
        if (waiter_sleeping.load(std::memory_order_seq_cst)) {
          std::lock_guard<std::mutex> lk(done_mu);
          cv_done.notify_one();
        }
      }
    }
  }

  void dispatch_async(std::function<void(int)> fn) {
    wait_idle();
    bar_abort.store(false, std::memory_order_relaxed);
    bar_cnt.store(0, std::memory_order_relaxed);
    worker_err = nullptr;
    task_fn = std::move(fn);
    remaining.store(n_threads, std::memory_order_release);
    work_gen.fetch_add(1, std::memory_order_seq_cst);
    if (sleeping.load(std::memory_order_seq_cst) > 0) {
      {
        std::lock_guard<std::mutex> lk(mu);
      }
      cv_work.notify_all();
    }
  }

  void wait_idle() {
    if (remaining.load(std::memory_order_acquire) != 0) {
      // Brief spin (~10 us) to catch short jobs, then sleep on cv_done so the main host thread
      // NEVER steals SMT FP/AVX2 pipes from physical-core workers during long MoE bursts!
      bool done = false;
      for (int s = 0; s < 512; ++s) {
        if (remaining.load(std::memory_order_acquire) == 0) {
          done = true;
          break;
        }
        cpu_pause();
      }
      if (!done) {
        waiter_sleeping.store(true, std::memory_order_seq_cst);
        std::unique_lock<std::mutex> lk(done_mu);
        cv_done.wait(lk, [&] { return remaining.load(std::memory_order_seq_cst) == 0; });
        waiter_sleeping.store(false, std::memory_order_relaxed);
      }
    }
    if (worker_err) {
      std::exception_ptr ep = worker_err;
      worker_err = nullptr;
      std::rethrow_exception(ep);
    }
  }

  bool worker_barrier() {
    if (bar_abort.load(std::memory_order_acquire)) return false;
    const uint64_t g = bar_gen.load(std::memory_order_relaxed);
    if (bar_cnt.fetch_add(1, std::memory_order_acq_rel) + 1 == n_threads) {
      bar_cnt.store(0, std::memory_order_relaxed);
      bar_gen.store(g + 1, std::memory_order_release);
    } else {
      int spins = 0;
      while (bar_gen.load(std::memory_order_acquire) == g && !bar_abort.load(std::memory_order_acquire)) {
        if (spins < 8000) {
          cpu_pause();
          ++spins;
        } else {
          std::this_thread::yield();
        }
      }
    }
    return !bar_abort.load(std::memory_order_acquire);
  }
};

CpuMoePool::CpuMoePool(int n_threads) : impl_(std::make_unique<Impl>(n_threads)) {}
CpuMoePool::~CpuMoePool() = default;

int CpuMoePool::num_threads() const { return impl_->n_threads; }
bool CpuMoePool::has_avx2_fma() const { return impl_->avx2_fma; }
void CpuMoePool::set_fast_int8_act(bool enable) { impl_->fast_int8 = enable; }
bool CpuMoePool::fast_int8_act() const { return impl_->fast_int8; }

void CpuMoePool::parallel_for(int64_t count, const std::function<void(int64_t, int64_t, int)>& fn) {
  if (count <= 0) return;
  if (impl_->n_threads <= 1 || count < 16) {
    fn(0, count, 0);
    return;
  }
  const int nt = impl_->n_threads;
  const int64_t chunk = (count + nt - 1) / nt;
  impl_->dispatch_async([&, count, chunk](int tid) {
    const int64_t b = static_cast<int64_t>(tid) * chunk;
    const int64_t e = std::min(count, b + chunk);
    if (b < e) fn(b, e, tid);
  });
  impl_->wait_idle();
}

void CpuMoePool::launch_decode(const HostExpertMatrix& mat,
                               const float* latent_in,
                               const CpuExpertJob* jobs,
                               int n_jobs,
                               float relu_clamp,
                               float* out_latent) {
  impl_->wait_idle();
  const int D = mat.latent_dim;
  const int FF = mat.ff_dim;
  impl_->mat = mat;
  impl_->latent_in = latent_in;
  impl_->out_latent = out_latent;
  impl_->relu_clamp = relu_clamp;

  if (n_jobs <= 0) {
    std::memset(out_latent, 0, static_cast<size_t>(D) * sizeof(float));
    impl_->async_mode = Impl::AsyncMode::None;
    return;
  }

  impl_->decode_jobs.assign(jobs, jobs + n_jobs);
  // Sort jobs by expert_id for deterministic summation order and better page locality.
  std::sort(impl_->decode_jobs.begin(), impl_->decode_jobs.end(),
            [](const CpuExpertJob& a, const CpuExpertJob& b) { return a.expert_id < b.expert_id; });

  const bool mxfp4_up = (mat.up_type == static_cast<uint32_t>(GgmlType::MXFP4)) && (D % 32 == 0) && impl_->avx2_fma;
  const bool mxfp4_dn = (mat.down_type == static_cast<uint32_t>(GgmlType::MXFP4)) && (FF % 32 == 0) && impl_->avx2_fma;
  const bool use_i8_up = mxfp4_up && impl_->fast_int8;
  const bool use_u8_dn = mxfp4_dn && impl_->fast_int8;

  const int n_ff_blks = (FF + 31) / 32;
  const size_t total_h = static_cast<size_t>(n_jobs) * static_cast<size_t>(FF);
  const size_t total_h_blks = static_cast<size_t>(n_jobs) * static_cast<size_t>(n_ff_blks);
  if (impl_->dec_all_h.size() < total_h) impl_->dec_all_h.resize(total_h);
  if (impl_->dec_all_h_nz.size() < total_h_blks) impl_->dec_all_h_nz.resize(total_h_blks);

  if (use_i8_up) {
    if (static_cast<int>(impl_->dec_x_abs.size()) < D) impl_->dec_x_abs.resize(static_cast<size_t>(D));
    if (static_cast<int>(impl_->dec_x_sgn.size()) < D) impl_->dec_x_sgn.resize(static_cast<size_t>(D));
    if (static_cast<int>(impl_->dec_x_d.size()) < (D >> 5)) impl_->dec_x_d.resize(static_cast<size_t>(D >> 5));
    quantize_signed_q8_blocks(latent_in, D, impl_->dec_x_abs.data(), impl_->dec_x_sgn.data(), impl_->dec_x_d.data());
  }
  if (use_u8_dn) {
    if (impl_->dec_all_h_u8.size() < total_h) impl_->dec_all_h_u8.resize(total_h);
    if (impl_->dec_all_h_d.size() < total_h_blks) impl_->dec_all_h_d.resize(total_h_blks);
  }

  // Output is written directly by disjoint Phase-2 row partitions -> zero post-wait reduction!
  impl_->async_mode = Impl::AsyncMode::None;

  impl_->dispatch_async([this, mxfp4_up, mxfp4_dn, use_i8_up, use_u8_dn, n_ff_blks](int tid) {
    const int nt = impl_->n_threads;
    const int D_l = impl_->mat.latent_dim;
    const int FF_l = impl_->mat.ff_dim;
    const int nj = static_cast<int>(impl_->decode_jobs.size());
    auto& deq = impl_->tid_deq[static_cast<size_t>(tid)];
    float* all_h = impl_->dec_all_h.data();
    uint8_t* all_h_u8 = use_u8_dn ? impl_->dec_all_h_u8.data() : nullptr;
    float* all_h_d = use_u8_dn ? impl_->dec_all_h_d.data() : nullptr;
    uint8_t* all_h_nz = impl_->dec_all_h_nz.data();

    // ---- Phase 1: Fine-grained 32-row blocks across ALL (job, ff_blk) pairs ----
    // Guarantees <1% load imbalance for ANY number of missed experts (1..10) AND quantizes
    // each 32-element ReLU^2 block immediately while hot in L1 cache!
    const int total_blks = nj * n_ff_blks;
    const int b0 = (total_blks * tid) / nt;
    const int b1 = (total_blks * (tid + 1)) / nt;
    for (int bi = b0; bi < b1; ++bi) {
      const int j = bi / n_ff_blks;
      const int blk = bi % n_ff_blks;
      const int r_beg = blk * 32;
      const int r_end = std::min(FF_l, r_beg + 32);
      const int32_t e = impl_->decode_jobs[static_cast<size_t>(j)].expert_id;
      const uint8_t* up_base = impl_->mat.up_data + static_cast<size_t>(e) * impl_->mat.up_slice_bytes;
      float* h_dst = all_h + static_cast<size_t>(j) * FF_l + r_beg;

#if VX_NC_AVX2_COMPILE
      if (use_i8_up) {
        int r = r_beg;
        for (; r + 4 <= r_end; r += 4) {
          float o4[4];
          dot4_mxfp4_i8_avx2(up_base + static_cast<size_t>(r + 0) * impl_->mat.up_row_bytes,
                             up_base + static_cast<size_t>(r + 1) * impl_->mat.up_row_bytes,
                             up_base + static_cast<size_t>(r + 2) * impl_->mat.up_row_bytes,
                             up_base + static_cast<size_t>(r + 3) * impl_->mat.up_row_bytes,
                             impl_->dec_x_abs.data(), impl_->dec_x_sgn.data(), impl_->dec_x_d.data(), D_l, o4);
          h_dst[r - r_beg + 0] = clamp_relu_sqr_f32(o4[0], impl_->relu_clamp);
          h_dst[r - r_beg + 1] = clamp_relu_sqr_f32(o4[1], impl_->relu_clamp);
          h_dst[r - r_beg + 2] = clamp_relu_sqr_f32(o4[2], impl_->relu_clamp);
          h_dst[r - r_beg + 3] = clamp_relu_sqr_f32(o4[3], impl_->relu_clamp);
        }
        for (; r < r_end; ++r) {
          h_dst[r - r_beg] = clamp_relu_sqr_f32(
              dot_mxfp4_avx2(up_base + static_cast<size_t>(r) * impl_->mat.up_row_bytes, impl_->latent_in, D_l),
              impl_->relu_clamp);
        }
      } else if (mxfp4_up) {
        int r = r_beg;
        for (; r + 4 <= r_end; r += 4) {
          float o4[4];
          dot4_mxfp4_avx2(up_base + static_cast<size_t>(r + 0) * impl_->mat.up_row_bytes,
                          up_base + static_cast<size_t>(r + 1) * impl_->mat.up_row_bytes,
                          up_base + static_cast<size_t>(r + 2) * impl_->mat.up_row_bytes,
                          up_base + static_cast<size_t>(r + 3) * impl_->mat.up_row_bytes,
                          impl_->latent_in, D_l, o4);
          h_dst[r - r_beg + 0] = clamp_relu_sqr_f32(o4[0], impl_->relu_clamp);
          h_dst[r - r_beg + 1] = clamp_relu_sqr_f32(o4[1], impl_->relu_clamp);
          h_dst[r - r_beg + 2] = clamp_relu_sqr_f32(o4[2], impl_->relu_clamp);
          h_dst[r - r_beg + 3] = clamp_relu_sqr_f32(o4[3], impl_->relu_clamp);
        }
        for (; r < r_end; ++r) {
          h_dst[r - r_beg] = clamp_relu_sqr_f32(
              dot_mxfp4_avx2(up_base + static_cast<size_t>(r) * impl_->mat.up_row_bytes, impl_->latent_in, D_l),
              impl_->relu_clamp);
        }
      } else
#endif
      {
        for (int r = r_beg; r < r_end; ++r) {
          const float v = dot_row_dispatch(up_base + static_cast<size_t>(r) * impl_->mat.up_row_bytes,
                                           impl_->mat.up_type, impl_->latent_in, D_l, impl_->avx2_fma, deq);
          h_dst[r - r_beg] = clamp_relu_sqr_f32(v, impl_->relu_clamp);
        }
      }

      if (use_u8_dn && (r_end - r_beg) == 32) {
        quantize_nonneg_u8_block32(h_dst,
                                   all_h_u8 + static_cast<size_t>(j) * FF_l + r_beg,
                                   all_h_d[static_cast<size_t>(bi)],
                                   all_h_nz[static_cast<size_t>(bi)]);
      } else {
        uint8_t any = 0;
        for (int i = 0; i < r_end - r_beg; ++i) {
          if (h_dst[i] != 0.0f) {
            any = 1;
            break;
          }
        }
        all_h_nz[static_cast<size_t>(bi)] = any;
      }
    }

    if (!impl_->worker_barrier()) return;

    // ---- Phase 2: Disjoint 4-row-aligned D slices, outer loop over expert j for sequential DRAM streaming ----
    const int d_tiles = (D_l + 3) / 4;
    const int dt0 = (d_tiles * tid) / nt;
    const int dt1 = (d_tiles * (tid + 1)) / nt;
    const int r0 = std::min(D_l, dt0 * 4);
    const int r1 = std::min(D_l, dt1 * 4);
    if (r0 >= r1) return;

    std::memset(impl_->out_latent + r0, 0, static_cast<size_t>(r1 - r0) * sizeof(float));

    for (int j = 0; j < nj; ++j) {
      const int32_t e = impl_->decode_jobs[static_cast<size_t>(j)].expert_id;
      const float w = impl_->decode_jobs[static_cast<size_t>(j)].weight;
      const uint8_t* dn_base = impl_->mat.down_data + static_cast<size_t>(e) * impl_->mat.down_slice_bytes;
#if VX_NC_AVX2_COMPILE
      const uint8_t* nz_j = all_h_nz + static_cast<size_t>(j) * n_ff_blks;
      if (use_u8_dn) {
        const uint8_t* hu_j = all_h_u8 + static_cast<size_t>(j) * FF_l;
        const float* hd_j = all_h_d + static_cast<size_t>(j) * n_ff_blks;
        int r = r0;
        for (; r + 4 <= r1; r += 4) {
          float o4[4];
          dot4_mxfp4_u8_sparse_avx2(dn_base + static_cast<size_t>(r + 0) * impl_->mat.down_row_bytes,
                                    dn_base + static_cast<size_t>(r + 1) * impl_->mat.down_row_bytes,
                                    dn_base + static_cast<size_t>(r + 2) * impl_->mat.down_row_bytes,
                                    dn_base + static_cast<size_t>(r + 3) * impl_->mat.down_row_bytes,
                                    hu_j, hd_j, nz_j, FF_l, o4);
          impl_->out_latent[r + 0] += w * o4[0];
          impl_->out_latent[r + 1] += w * o4[1];
          impl_->out_latent[r + 2] += w * o4[2];
          impl_->out_latent[r + 3] += w * o4[3];
        }
        for (; r < r1; ++r) {
          impl_->out_latent[r] += w * dot_mxfp4_avx2(dn_base + static_cast<size_t>(r) * impl_->mat.down_row_bytes,
                                                     all_h + static_cast<size_t>(j) * FF_l, FF_l);
        }
      } else if (mxfp4_dn) {
        const float* h_j = all_h + static_cast<size_t>(j) * FF_l;
        int r = r0;
        for (; r + 4 <= r1; r += 4) {
          float o4[4];
          dot4_mxfp4_sparse_avx2(dn_base + static_cast<size_t>(r + 0) * impl_->mat.down_row_bytes,
                                 dn_base + static_cast<size_t>(r + 1) * impl_->mat.down_row_bytes,
                                 dn_base + static_cast<size_t>(r + 2) * impl_->mat.down_row_bytes,
                                 dn_base + static_cast<size_t>(r + 3) * impl_->mat.down_row_bytes,
                                 h_j, nz_j, FF_l, o4);
          impl_->out_latent[r + 0] += w * o4[0];
          impl_->out_latent[r + 1] += w * o4[1];
          impl_->out_latent[r + 2] += w * o4[2];
          impl_->out_latent[r + 3] += w * o4[3];
        }
        for (; r < r1; ++r) {
          impl_->out_latent[r] += w * dot_mxfp4_avx2(dn_base + static_cast<size_t>(r) * impl_->mat.down_row_bytes,
                                                     h_j, FF_l);
        }
      } else
#endif
      {
        const float* h_j = all_h + static_cast<size_t>(j) * FF_l;
        for (int r = r0; r < r1; ++r) {
          const float v = dot_row_dispatch(dn_base + static_cast<size_t>(r) * impl_->mat.down_row_bytes,
                                           impl_->mat.down_type, h_j, FF_l, impl_->avx2_fma, deq);
          impl_->out_latent[r] += w * v;
        }
      }
    }
  });
}

void CpuMoePool::launch_prefill(const HostExpertMatrix& mat,
                                const float* latent_in,
                                int T,
                                const CpuBatchExpertEntry* entries,
                                int n_entries,
                                float relu_clamp,
                                float* out_latent) {
  impl_->wait_idle();
  const int D = mat.latent_dim;
  const int FF = mat.ff_dim;
  impl_->mat = mat;
  impl_->latent_in = latent_in;
  impl_->out_latent = out_latent;
  impl_->relu_clamp = relu_clamp;
  impl_->prefill_T = T;

  if (n_entries <= 0 || T <= 0) {
    if (T > 0) std::memset(out_latent, 0, static_cast<size_t>(T) * D * sizeof(float));
    impl_->async_mode = Impl::AsyncMode::None;
    return;
  }

  // Group entries by expert_id in persistent flat buffers (zero inner heap allocations!)
  impl_->pf_sorted.assign(entries, entries + n_entries);
  std::sort(impl_->pf_sorted.begin(), impl_->pf_sorted.end(), [](const auto& a, const auto& b) {
    return a.expert_id != b.expert_id ? a.expert_id < b.expert_id : a.token_idx < b.token_idx;
  });

  impl_->pf_groups.clear();
  for (int i = 0; i < n_entries; ++i) {
    const int32_t eid = impl_->pf_sorted[static_cast<size_t>(i)].expert_id;
    if (impl_->pf_groups.empty() || impl_->pf_groups.back().expert_id != eid) {
      impl_->pf_groups.push_back({eid, i, 1});
    } else {
      impl_->pf_groups.back().cnt++;
    }
  }

  const bool mxfp4_up = (mat.up_type == static_cast<uint32_t>(GgmlType::MXFP4)) && (D % 32 == 0) && impl_->avx2_fma;
  const bool mxfp4_dn = (mat.down_type == static_cast<uint32_t>(GgmlType::MXFP4)) && (FF % 32 == 0) && impl_->avx2_fma;
  const bool use_i8_up = mxfp4_up && impl_->fast_int8;
  const bool use_u8_dn = mxfp4_dn && impl_->fast_int8;

  if (use_i8_up) {
    const size_t td = static_cast<size_t>(T) * D;
    const size_t tnb = static_cast<size_t>(T) * static_cast<size_t>(D >> 5);
    if (impl_->pf_x_abs.size() < td) impl_->pf_x_abs.resize(td);
    if (impl_->pf_x_sgn.size() < td) impl_->pf_x_sgn.resize(td);
    if (impl_->pf_x_d.size() < tnb) impl_->pf_x_d.resize(tnb);
#if VX_NC_AVX2_COMPILE
    if (T > 8 || n_entries > 128) {
      quantize_signed_q8_blocks_avx2(latent_in, tnb, impl_->pf_x_abs.data(),
                                     impl_->pf_x_sgn.data(), impl_->pf_x_d.data());
    } else
#endif
    {
      for (int t = 0; t < T; ++t) {
        quantize_signed_q8_blocks(latent_in + static_cast<size_t>(t) * D, D,
                                  impl_->pf_x_abs.data() + static_cast<size_t>(t) * D,
                                  impl_->pf_x_sgn.data() + static_cast<size_t>(t) * D,
                                  impl_->pf_x_d.data() + static_cast<size_t>(t) * (D >> 5));
      }
    }
  }

  const int n_groups = static_cast<int>(impl_->pf_groups.size());
  const int n_ff_blks = (FF + 31) / 32;

  // Small-T batched verify path (T <= 8, e.g. MTP verification):
  // Fine-grained 2-phase row-tile parallelism eliminates whole-expert tail stragglers completely,
  // avoids per-thread accumulation & reduction, and is 100% deterministic!
  if (T <= 8 && n_entries <= 128) {
    const size_t total_h = static_cast<size_t>(n_entries) * static_cast<size_t>(FF);
    const size_t total_h_blks = static_cast<size_t>(n_entries) * static_cast<size_t>(n_ff_blks);
    const size_t total_g_blks = static_cast<size_t>(n_groups) * static_cast<size_t>(n_ff_blks);
    if (impl_->pf_all_h.size() < total_h) impl_->pf_all_h.resize(total_h);
    if (use_u8_dn) {
      if (impl_->pf_all_h_u8.size() < total_h) impl_->pf_all_h_u8.resize(total_h);
      if (impl_->pf_all_h_d.size() < total_h_blks) impl_->pf_all_h_d.resize(total_h_blks);
    }
    if (impl_->pf_all_h_nz.size() < total_g_blks) impl_->pf_all_h_nz.resize(total_g_blks);

    impl_->async_mode = Impl::AsyncMode::None;
    impl_->dispatch_async([this, mxfp4_up, mxfp4_dn, use_i8_up, use_u8_dn, n_groups, n_ff_blks](int tid) {
      const int nt = impl_->n_threads;
      const int D_l = impl_->mat.latent_dim;
      const int FF_l = impl_->mat.ff_dim;
#if VX_NC_AVX2_COMPILE
      const int d_blks = D_l >> 5;
#endif
      const int T_l = impl_->prefill_T;
      auto& deq = impl_->tid_deq[static_cast<size_t>(tid)];
      float* all_h = impl_->pf_all_h.data();
      uint8_t* all_hu = use_u8_dn ? impl_->pf_all_h_u8.data() : nullptr;
      float* all_hd = use_u8_dn ? impl_->pf_all_h_d.data() : nullptr;
      uint8_t* all_gnz = impl_->pf_all_h_nz.data();

      // Phase 1: partition all (group, 32-row ff_blk) pairs evenly across all threads
      const int total_blks = n_groups * n_ff_blks;
      const int b0 = (total_blks * tid) / nt;
      const int b1 = (total_blks * (tid + 1)) / nt;
      for (int bi = b0; bi < b1; ++bi) {
        const int g = bi / n_ff_blks;
        const int blk = bi % n_ff_blks;
        const int r_beg = blk * 32;
        const int r_end = std::min(FF_l, r_beg + 32);
        const auto& grp = impl_->pf_groups[static_cast<size_t>(g)];
        const uint8_t* up_base = impl_->mat.up_data + static_cast<size_t>(grp.expert_id) * impl_->mat.up_slice_bytes;

        uint8_t g_any = 0;
        for (int off_m = 0; off_m < grp.cnt; off_m += 4) {
          const int M = std::min(4, grp.cnt - off_m);
          const float* x_ptrs[4];
          float* h_dsts[4];
#if VX_NC_AVX2_COMPILE
          const uint8_t* xa_ptrs[4];
          const int8_t* xs_ptrs[4];
          const float* xd_ptrs[4];
#endif
          for (int m = 0; m < M; ++m) {
            const int entry_i = grp.off + off_m + m;
            const int32_t tok = impl_->pf_sorted[static_cast<size_t>(entry_i)].token_idx;
            x_ptrs[m] = impl_->latent_in + static_cast<size_t>(tok) * D_l;
            h_dsts[m] = all_h + static_cast<size_t>(entry_i) * FF_l + r_beg;
#if VX_NC_AVX2_COMPILE
            if (use_i8_up) {
              xa_ptrs[m] = impl_->pf_x_abs.data() + static_cast<size_t>(tok) * D_l;
              xs_ptrs[m] = impl_->pf_x_sgn.data() + static_cast<size_t>(tok) * D_l;
              xd_ptrs[m] = impl_->pf_x_d.data() + static_cast<size_t>(tok) * d_blks;
            }
#endif
          }

#if VX_NC_AVX2_COMPILE
          if (use_i8_up && M == 1) {
            int r = r_beg;
            for (; r + 4 <= r_end; r += 4) {
              float o4[4];
              dot4_mxfp4_i8_avx2(up_base + static_cast<size_t>(r + 0) * impl_->mat.up_row_bytes,
                                 up_base + static_cast<size_t>(r + 1) * impl_->mat.up_row_bytes,
                                 up_base + static_cast<size_t>(r + 2) * impl_->mat.up_row_bytes,
                                 up_base + static_cast<size_t>(r + 3) * impl_->mat.up_row_bytes,
                                 xa_ptrs[0], xs_ptrs[0], xd_ptrs[0], D_l, o4);
              h_dsts[0][r - r_beg + 0] = clamp_relu_sqr_f32(o4[0], impl_->relu_clamp);
              h_dsts[0][r - r_beg + 1] = clamp_relu_sqr_f32(o4[1], impl_->relu_clamp);
              h_dsts[0][r - r_beg + 2] = clamp_relu_sqr_f32(o4[2], impl_->relu_clamp);
              h_dsts[0][r - r_beg + 3] = clamp_relu_sqr_f32(o4[3], impl_->relu_clamp);
            }
            for (; r < r_end; ++r) {
              h_dsts[0][r - r_beg] = clamp_relu_sqr_f32(
                  dot_mxfp4_avx2(up_base + static_cast<size_t>(r) * impl_->mat.up_row_bytes, x_ptrs[0], D_l),
                  impl_->relu_clamp);
            }
          } else if (use_i8_up) {
            float tmp4[4];
            for (int r = r_beg; r < r_end; ++r) {
              dot_mxfp4_multi_tok_i8_avx2(up_base + static_cast<size_t>(r) * impl_->mat.up_row_bytes,
                                          xa_ptrs, xs_ptrs, xd_ptrs, M, D_l, tmp4);
              for (int m = 0; m < M; ++m) h_dsts[m][r - r_beg] = clamp_relu_sqr_f32(tmp4[m], impl_->relu_clamp);
            }
          } else if (mxfp4_up && M == 1) {
            int r = r_beg;
            for (; r + 4 <= r_end; r += 4) {
              float o4[4];
              dot4_mxfp4_avx2(up_base + static_cast<size_t>(r + 0) * impl_->mat.up_row_bytes,
                              up_base + static_cast<size_t>(r + 1) * impl_->mat.up_row_bytes,
                              up_base + static_cast<size_t>(r + 2) * impl_->mat.up_row_bytes,
                              up_base + static_cast<size_t>(r + 3) * impl_->mat.up_row_bytes,
                              x_ptrs[0], D_l, o4);
              h_dsts[0][r - r_beg + 0] = clamp_relu_sqr_f32(o4[0], impl_->relu_clamp);
              h_dsts[0][r - r_beg + 1] = clamp_relu_sqr_f32(o4[1], impl_->relu_clamp);
              h_dsts[0][r - r_beg + 2] = clamp_relu_sqr_f32(o4[2], impl_->relu_clamp);
              h_dsts[0][r - r_beg + 3] = clamp_relu_sqr_f32(o4[3], impl_->relu_clamp);
            }
            for (; r < r_end; ++r) {
              h_dsts[0][r - r_beg] = clamp_relu_sqr_f32(
                  dot_mxfp4_avx2(up_base + static_cast<size_t>(r) * impl_->mat.up_row_bytes, x_ptrs[0], D_l),
                  impl_->relu_clamp);
            }
          } else if (mxfp4_up) {
            float tmp4[4];
            for (int r = r_beg; r < r_end; ++r) {
              dot_mxfp4_multi_tok_avx2(up_base + static_cast<size_t>(r) * impl_->mat.up_row_bytes, x_ptrs, M, D_l, tmp4);
              for (int m = 0; m < M; ++m) h_dsts[m][r - r_beg] = clamp_relu_sqr_f32(tmp4[m], impl_->relu_clamp);
            }
          } else
#endif
          {
            for (int r = r_beg; r < r_end; ++r) {
              const uint8_t* row = up_base + static_cast<size_t>(r) * impl_->mat.up_row_bytes;
              for (int m = 0; m < M; ++m) {
                const float v = dot_row_dispatch(row, impl_->mat.up_type, x_ptrs[m], D_l, impl_->avx2_fma, deq);
                h_dsts[m][r - r_beg] = clamp_relu_sqr_f32(v, impl_->relu_clamp);
              }
            }
          }

          for (int m = 0; m < M; ++m) {
            const int entry_i = grp.off + off_m + m;
            if (use_u8_dn && (r_end - r_beg) == 32) {
              uint8_t nz = 0;
              quantize_nonneg_u8_block32(h_dsts[m],
                                         all_hu + static_cast<size_t>(entry_i) * FF_l + r_beg,
                                         all_hd[static_cast<size_t>(entry_i) * n_ff_blks + blk], nz);
              g_any |= nz;
            } else {
              for (int i = 0; i < r_end - r_beg; ++i) {
                if (h_dsts[m][i] != 0.0f) {
                  g_any = 1;
                  break;
                }
              }
            }
          }
        }
        all_gnz[static_cast<size_t>(bi)] = g_any;
      }

      if (!impl_->worker_barrier()) return;

      // Phase 2: Disjoint 4-row-aligned D slices, outer loop over unique experts (sequential DRAM!)
      const int d_tiles = (D_l + 3) / 4;
      const int dt0 = (d_tiles * tid) / nt;
      const int dt1 = (d_tiles * (tid + 1)) / nt;
      const int r0 = std::min(D_l, dt0 * 4);
      const int r1 = std::min(D_l, dt1 * 4);
      if (r0 >= r1) return;

      for (int t = 0; t < T_l; ++t) {
        std::memset(impl_->out_latent + static_cast<size_t>(t) * D_l + r0, 0,
                    static_cast<size_t>(r1 - r0) * sizeof(float));
      }

      for (int g = 0; g < n_groups; ++g) {
        const auto& grp = impl_->pf_groups[static_cast<size_t>(g)];
        const uint8_t* dn_base = impl_->mat.down_data + static_cast<size_t>(grp.expert_id) * impl_->mat.down_slice_bytes;
#if VX_NC_AVX2_COMPILE
        const uint8_t* gnz = all_gnz + static_cast<size_t>(g) * n_ff_blks;
#endif

        for (int off_m = 0; off_m < grp.cnt; off_m += 4) {
          const int M = std::min(4, grp.cnt - off_m);
          const float* h_ptrs[4];
#if VX_NC_AVX2_COMPILE
          const uint8_t* hu_ptrs[4];
          const float* hd_ptrs[4];
#endif
          int32_t toks[4];
          float ws[4];
          for (int m = 0; m < M; ++m) {
            const int entry_i = grp.off + off_m + m;
            toks[m] = impl_->pf_sorted[static_cast<size_t>(entry_i)].token_idx;
            ws[m] = impl_->pf_sorted[static_cast<size_t>(entry_i)].weight;
            h_ptrs[m] = all_h + static_cast<size_t>(entry_i) * FF_l;
#if VX_NC_AVX2_COMPILE
            if (use_u8_dn) {
              hu_ptrs[m] = all_hu + static_cast<size_t>(entry_i) * FF_l;
              hd_ptrs[m] = all_hd + static_cast<size_t>(entry_i) * n_ff_blks;
            }
#endif
          }

#if VX_NC_AVX2_COMPILE
          if (use_u8_dn && M == 1) {
            float* dst = impl_->out_latent + static_cast<size_t>(toks[0]) * D_l;
            const float w = ws[0];
            int r = r0;
            for (; r + 4 <= r1; r += 4) {
              float o4[4];
              dot4_mxfp4_u8_sparse_avx2(dn_base + static_cast<size_t>(r + 0) * impl_->mat.down_row_bytes,
                                        dn_base + static_cast<size_t>(r + 1) * impl_->mat.down_row_bytes,
                                        dn_base + static_cast<size_t>(r + 2) * impl_->mat.down_row_bytes,
                                        dn_base + static_cast<size_t>(r + 3) * impl_->mat.down_row_bytes,
                                        hu_ptrs[0], hd_ptrs[0], gnz, FF_l, o4);
              dst[r + 0] += w * o4[0];
              dst[r + 1] += w * o4[1];
              dst[r + 2] += w * o4[2];
              dst[r + 3] += w * o4[3];
            }
            for (; r < r1; ++r) {
              dst[r] += w * dot_mxfp4_avx2(dn_base + static_cast<size_t>(r) * impl_->mat.down_row_bytes, h_ptrs[0], FF_l);
            }
          } else if (use_u8_dn) {
            float tmp4[4];
            for (int r = r0; r < r1; ++r) {
              dot_mxfp4_multi_tok_u8_avx2(dn_base + static_cast<size_t>(r) * impl_->mat.down_row_bytes,
                                          hu_ptrs, hd_ptrs, gnz, M, FF_l, tmp4);
              for (int m = 0; m < M; ++m) {
                impl_->out_latent[static_cast<size_t>(toks[m]) * D_l + r] += ws[m] * tmp4[m];
              }
            }
          } else if (mxfp4_dn && M == 1) {
            float* dst = impl_->out_latent + static_cast<size_t>(toks[0]) * D_l;
            const float w = ws[0];
            int r = r0;
            for (; r + 4 <= r1; r += 4) {
              float o4[4];
              dot4_mxfp4_sparse_avx2(dn_base + static_cast<size_t>(r + 0) * impl_->mat.down_row_bytes,
                                     dn_base + static_cast<size_t>(r + 1) * impl_->mat.down_row_bytes,
                                     dn_base + static_cast<size_t>(r + 2) * impl_->mat.down_row_bytes,
                                     dn_base + static_cast<size_t>(r + 3) * impl_->mat.down_row_bytes,
                                     h_ptrs[0], gnz, FF_l, o4);
              dst[r + 0] += w * o4[0];
              dst[r + 1] += w * o4[1];
              dst[r + 2] += w * o4[2];
              dst[r + 3] += w * o4[3];
            }
            for (; r < r1; ++r) {
              dst[r] += w * dot_mxfp4_avx2(dn_base + static_cast<size_t>(r) * impl_->mat.down_row_bytes, h_ptrs[0], FF_l);
            }
          } else if (mxfp4_dn) {
            float tmp4[4];
            for (int r = r0; r < r1; ++r) {
              dot_mxfp4_multi_tok_avx2(dn_base + static_cast<size_t>(r) * impl_->mat.down_row_bytes, h_ptrs, M, FF_l, tmp4);
              for (int m = 0; m < M; ++m) {
                impl_->out_latent[static_cast<size_t>(toks[m]) * D_l + r] += ws[m] * tmp4[m];
              }
            }
          } else
#endif
          {
            for (int r = r0; r < r1; ++r) {
              const uint8_t* row = dn_base + static_cast<size_t>(r) * impl_->mat.down_row_bytes;
              for (int m = 0; m < M; ++m) {
                const float v = dot_row_dispatch(row, impl_->mat.down_type, h_ptrs[m], FF_l, impl_->avx2_fma, deq);
                impl_->out_latent[static_cast<size_t>(toks[m]) * D_l + r] += ws[m] * v;
              }
            }
          }
        }
      }
    });
    return;
  }

  // Large prefill: schedule whole experts, largest first. Only grow the
  // allocations here. Each worker first-touches and zeros its own output.
  std::stable_sort(impl_->pf_groups.begin(), impl_->pf_groups.end(),
                   [](const Impl::FlatGroup& a, const Impl::FlatGroup& b) { return a.cnt > b.cnt; });
  const size_t td = static_cast<size_t>(T) * D;
  if (td > impl_->acc_capacity) {
    for (auto& buf : impl_->tid_acc) buf = std::make_unique_for_overwrite<float[]>(td);
    impl_->acc_capacity = td;
  }
  impl_->async_mode = Impl::AsyncMode::Prefill;
  impl_->next_idx.store(0, std::memory_order_relaxed);

  const bool det_exact = !impl_->fast_int8;
  impl_->dispatch_async([this, td, D, FF, n_ff_blks, mxfp4_up, mxfp4_dn, use_i8_up, use_u8_dn, det_exact](int tid) {
    const auto& mat = impl_->mat;
    const int nt = impl_->n_threads;
    float* acc_all = impl_->tid_acc[tid].get();
    std::memset(acc_all, 0, td * sizeof(float));
    auto& s = impl_->tid_scratch[tid];
    auto& deq = impl_->tid_deq[tid];
#if VX_NC_AVX2_COMPILE
    const int nb = std::max(use_i8_up ? D / 32 : 0, use_u8_dn ? kDownBlocks : 0);
    s.weights.resize(nb);
    s.scales.resize(nb);
#else
    (void)mxfp4_up;
    (void)use_i8_up;
#endif

    int64_t det_gidx = tid;
    for (;;) {
      const int64_t gidx = det_exact ? det_gidx : impl_->next_idx.fetch_add(1, std::memory_order_relaxed);
      if (det_exact) det_gidx += nt;
      if (gidx >= static_cast<int64_t>(impl_->pf_groups.size())) break;
      const auto& grp = impl_->pf_groups[gidx];
      const auto* group = impl_->pf_sorted.data() + grp.off;
      const int total_m = grp.cnt;
      const size_t nm = total_m;
      const uint8_t* up = mat.up_data + static_cast<size_t>(grp.expert_id) * mat.up_slice_bytes;
      const uint8_t* dn = mat.down_data + static_cast<size_t>(grp.expert_id) * mat.down_slice_bytes;
      // A mixed-format down matrix may have a final unpaired output
      // row. Its dot_row_dispatch fallback consumes the FP32 activations.
      const bool keep_fp32 = !use_u8_dn || D % (total_m == 1 ? 4 : 2) != 0;
      auto ensure = [](auto& v, size_t n) {
        if (v.size() < n) v.resize(n);
      };
      ensure(s.h32, nm * 32);
      if (keep_fp32) ensure(s.hidden, nm * FF);
      if (use_u8_dn || (mxfp4_dn && total_m == 1)) ensure(s.group_any_nz, n_ff_blks);
      if (use_u8_dn) {
        ensure(s.hu_all, nm * FF);
        ensure(s.hd_all, nm * n_ff_blks);
        ensure(s.tile_nz, ((nm + 3) / 4) * n_ff_blks);
        ensure(s.out_tmp, nm * 2);
      }

      for (int b = 0; b < n_ff_blks; ++b) {
        const int r_beg = b * 32;
        const int nr = std::min(32, FF - r_beg);
        const uint8_t* panel = up + r_beg * mat.up_row_bytes;
        int r = 0;
#if VX_NC_AVX2_COMPILE
        if (mxfp4_up && total_m == 1) {
          const size_t tok = group->token_idx;
          const size_t stride = mat.up_row_bytes;
          for (; r + 4 <= nr; r += 4) {
            const uint8_t* row = panel + r * stride;
            if (use_i8_up) {
              dot4_mxfp4_i8_avx2(row, row + stride, row + 2 * stride, row + 3 * stride,
                                 impl_->pf_x_abs.data() + tok * D, impl_->pf_x_sgn.data() + tok * D,
                                 impl_->pf_x_d.data() + tok * (D / 32), D, s.h32.data() + r);
            } else {
              dot4_mxfp4_avx2(row, row + stride, row + 2 * stride, row + 3 * stride,
                              impl_->latent_in + tok * D, D, s.h32.data() + r);
            }
          }
        } else if (use_i8_up) {
          r = nr & ~1;
          prefill_up_panel_avx2(s, panel, mat.up_row_bytes, r, D, group, total_m,
                                impl_->pf_x_sgn.data(), impl_->pf_x_d.data());
        }
#endif
        for (; r < nr; ++r) {
          prefill_dot_row<true>(panel + r * mat.up_row_bytes, mat.up_type, D, impl_->latent_in,
                               group, total_m, impl_->avx2_fma, deq, s.h32.data() + r, 32);
        }

        // Finish this panel before moving to the next 32 output rows.
#if VX_NC_AVX2_COMPILE
        if (use_u8_dn) {
          quantize_panel_avx2(s, nm, b, n_ff_blks, impl_->relu_clamp, use_i8_up, keep_fp32);
          continue;
        }
#endif
        for (size_t m = 0; m < nm; ++m) {
          float* h = s.h32.data() + m * 32;
#if VX_NC_AVX2_COMPILE
          if (use_i8_up) {
            if (nr < 32) std::fill(h + nr, h + 32, 0.0f);
            clamp_relu_sqr_avx2(h, impl_->relu_clamp);
          } else
#endif
          {
            for (int j = 0; j < nr; ++j) h[j] = clamp_relu_sqr_f32(h[j], impl_->relu_clamp);
          }
          std::memcpy(s.hidden.data() + m * FF + r_beg, h, nr * sizeof(float));
        }
        if (mxfp4_dn && total_m == 1) {
          s.group_any_nz[b] = std::any_of(s.h32.data(), s.h32.data() + nr, [](float v) { return v != 0.0f; });
        }
      }

      int r = 0;
      const size_t stride = mat.down_row_bytes;
#if VX_NC_AVX2_COMPILE
      if (mxfp4_dn && total_m == 1) {
        float* dst = acc_all + static_cast<size_t>(group->token_idx) * D;
        for (; r + 4 <= D; r += 4) {
          const uint8_t* row = dn + r * stride;
          float y[4];
          if (use_u8_dn) {
            dot4_mxfp4_u8_sparse_avx2(row, row + stride, row + 2 * stride, row + 3 * stride,
                                      s.hu_all.data(), s.hd_all.data(), s.group_any_nz.data(), FF, y);
          } else {
            dot4_mxfp4_sparse_avx2(row, row + stride, row + 2 * stride, row + 3 * stride,
                                   s.hidden.data(), s.group_any_nz.data(), FF, y);
          }
          for (int j = 0; j < 4; ++j) dst[r + j] += group->weight * y[j];
        }
      } else if (use_u8_dn) {
        for (; r + 2 <= D; r += 2) {
          prefill_down_pair_avx2(s, dn + r * stride, stride, FF, total_m);
          for (size_t m = 0; m < nm; ++m) {
            float* dst = acc_all + static_cast<size_t>(group[m].token_idx) * D + r;
            dst[0] += group[m].weight * s.out_tmp[2 * m];
            dst[1] += group[m].weight * s.out_tmp[2 * m + 1];
          }
        }
      }
#endif
      for (; r < D; ++r) {
        prefill_dot_row<false>(dn + r * stride, mat.down_type, FF, s.hidden.data(), group, total_m,
                               impl_->avx2_fma, deq, acc_all + r, D);
      }
    }
  });
}

void CpuMoePool::wait() {
  impl_->wait_idle();
  if (impl_->async_mode == Impl::AsyncMode::Prefill) {
    const int T = impl_->prefill_T;
    const size_t D = impl_->mat.latent_dim;
    auto reduce = [this, D](int64_t t0, int64_t t1, int) {
      float* out = impl_->out_latent;
#if VX_NC_AVX2_COMPILE
      if (impl_->avx2_fma) {
        reduce_prefill_avx2(impl_->tid_acc, out, t0 * D, t1 * D);
        return;
      }
#endif
      std::fill(out + t0 * D, out + t1 * D, 0.0f);
      for (const auto& src : impl_->tid_acc) {
        for (size_t i = t0 * D; i < t1 * D; ++i) out[i] += src[i];
      }
    };
    if (T >= 32) parallel_for(T, reduce);
    else reduce(0, T, 0);
    impl_->async_mode = Impl::AsyncMode::None;
  }
}

void CpuMoePool::gemv(const uint8_t* data, uint32_t type, int rows, int cols, size_t row_bytes,
                      const float* x, float* y) {
  parallel_for(rows, [&](int64_t r0, int64_t r1, int tid) {
    auto& deq = impl_->tid_deq[static_cast<size_t>(tid)];
    for (int64_t r = r0; r < r1; ++r) {
      y[r] = dot_row_dispatch(data + static_cast<size_t>(r) * row_bytes, type, x, cols, impl_->avx2_fma, deq);
    }
  });
}

void CpuMoePool::convert_matrix_to_q8_0(const uint8_t* src, uint32_t src_type, int rows, int cols,
                                        size_t src_row_bytes, uint8_t* dst_q8_0) {
  const size_t dst_row_bytes = static_cast<size_t>(cols / 32) * 34;
  parallel_for(rows, [&](int64_t r0, int64_t r1, int tid) {
    auto& deq = impl_->tid_deq[static_cast<size_t>(tid)];
    if (static_cast<int>(deq.size()) < cols) deq.resize(static_cast<size_t>(cols));
    for (int64_t r = r0; r < r1; ++r) {
      const uint8_t* srow = src + static_cast<size_t>(r) * src_row_bytes;
      const float* fp = nullptr;
      if (src_type == static_cast<uint32_t>(GgmlType::F32)) {
        fp = reinterpret_cast<const float*>(srow);
      } else {
        quant::dequant_row(src_type, srow, deq.data(), cols);
        fp = deq.data();
      }
      quantize_row_f32_to_q8_0(fp, cols, dst_q8_0 + static_cast<size_t>(r) * dst_row_bytes);
    }
  });
}

}  // namespace vx::nemochonk
