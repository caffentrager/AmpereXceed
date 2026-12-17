// 4b CPU expert-chunk kernels (S3), see cpu_kernels.h.
#include "offload/cpu_kernels.h"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <type_traits>

#include "core/error.h"
#include "core/ggml_types.h"
#include "kern/expert_lane_layout.h"  // lane::is_nl3
#include "platform/platform.h"
#include "quant/dequant.h"
#include "quant/fitq.h"
#include "quant/ggml_tables.h"
#include "quant/nl3.h"
#include "quant/nl4.h"
#include "quant/nvfp4.h"

#if defined(__x86_64__) || defined(_M_X64)
#include <immintrin.h>
#define VX_X86 1
#elif defined(__aarch64__) || defined(_M_ARM64)
#include <arm_neon.h>
#define VX_ARM64 1
#if defined(__linux__)
#include <sys/auxv.h>
#elif defined(__APPLE__)
#include <sys/sysctl.h>
#elif defined(_WIN32)
#include <windows.h>
#endif
#endif

namespace vx::offload::cpu {
namespace {

constexpr uint32_t kQ4_0 = 2, kQ4_1 = 3, kQ5_0 = 6, kQ5_1 = 7, kQ8_0 = 8, kQ8_1 = 9;
constexpr uint32_t kQ2_K = 10, kQ3_K = 11, kQ4_K = 12, kQ5_K = 13, kQ6_K = 14, kQ8_K = 15;
constexpr uint32_t kIQ2_XXS = 16, kIQ2_XS = 17, kIQ3_XXS = 18, kIQ4_NL = 20, kIQ3_S = 21, kIQ2_S = 22, kIQ4_XS = 23;
constexpr uint32_t kBF16 = 30, kMXFP4 = 39, kQ2_0 = 42;
float g_p2_thr = 0.f;  // set_down_sparsity (lossy opt-in)
bool g_gu_ni = false;  // set_gu_noinline: T = 1 fp32 gate/up through its own (not inlined) function (bits unchanged)
int g_pf_gu = 0, g_pf_down = 32;  // set_prefetch: rows ahead (0 = off; default 32 rows for cold DRAM down slices)

inline uint16_t rd16(const uint8_t* p) { uint16_t v; std::memcpy(&v, p, 2); return v; }
inline uint32_t rd32(const uint8_t* p) { uint32_t v; std::memcpy(&v, p, 4); return v; }
#if defined(VX_ARM64)
inline uint64_t rd64_le(const uint8_t* p) { uint64_t v; std::memcpy(&v, p, 8); return v; }
#endif
inline float silu(float g) { return g / (1.f + std::exp(-g)); }

// value tables of the R4 codes: code n -> V[n]
alignas(16) constexpr int8_t kV3S[16] = {-15, -13, -11, -9, -7, -5, -3, -1, 1, 3, 5, 7, 9, 11, 13, 15};
alignas(16) constexpr int8_t kV3XXS[16] = {-62, -52, -44, -36, -28, -20, -12, -4, 4, 12, 20, 28, 36, 44, 52, 62};
alignas(16) constexpr int8_t kV2[16] = {-43, -25, -8, 8, 25, 43, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0};
const int8_t* vtab(uint32_t t) { return t == kIQ3_S ? kV3S : t == kIQ3_XXS ? kV3XXS : kV2; }
int ncodes(uint32_t t) { return t == kIQ3_S || t == kIQ3_XXS ? 16 : 6; }
int src_block_bytes(uint32_t t) { return t == kIQ3_S ? 110 : t == kIQ3_XXS ? 98 : t == kIQ2_S ? 82 : 0; }

// Sub-block scale of an R4 superblock header, ggml's db expression (exact in fp32).
inline float r4_db(uint32_t t, float d, uint64_t sc, int i32, int half) {
  if (t == kIQ3_S) return d * static_cast<float>(1 + 2 * static_cast<int>((sc >> (4 * i32)) & 15));
  if (t == kIQ3_XXS) return d * (0.5f + static_cast<float>((sc >> (4 * i32)) & 15)) * 0.5f;
  return d * (0.5f + static_cast<float>((sc >> (4 * (2 * i32 + half))) & 15)) * 0.25f;  // IQ2_S: one per 16
}

// Signed grid values (grid byte x sign) of one source superblock + scale nibbles (ggml dequant loops).
void src_ints(uint32_t t, const uint8_t* b, int8_t* v, uint64_t* sc_nib) {
  using namespace vx::quant;
  auto sg = [](uint8_t s, int j) { return (s & (1u << j)) ? -1 : 1; };
  uint64_t sc = 0;
  if (t == kIQ3_S) {
    const uint8_t *qs = b + 2, *qh = b + 66, *signs = b + 74;
    sc = rd32(b + 106);
    for (int ib = 0; ib < 8; ++ib)
      for (int l = 0; l < 4; ++l) {
        const uint8_t* q = qs + 8 * ib;
        const auto* g1 = reinterpret_cast<const uint8_t*>(&iq3s_grid[q[2 * l] | ((qh[ib] << (8 - 2 * l)) & 256)]);
        const auto* g2 = reinterpret_cast<const uint8_t*>(&iq3s_grid[q[2 * l + 1] | ((qh[ib] << (7 - 2 * l)) & 256)]);
        const uint8_t s = signs[4 * ib + l];
        for (int j = 0; j < 4; ++j) {
          v[32 * ib + 8 * l + j] = static_cast<int8_t>(g1[j] * sg(s, j));
          v[32 * ib + 8 * l + j + 4] = static_cast<int8_t>(g2[j] * sg(s, j + 4));
        }
      }
  } else if (t == kIQ3_XXS) {
    const uint8_t* qs = b + 2;
    for (int ib = 0; ib < 8; ++ib) {
      const uint32_t aux = rd32(b + 66 + 4 * ib);
      sc |= static_cast<uint64_t>(aux >> 28) << (4 * ib);
      for (int l = 0; l < 4; ++l) {
        const uint8_t s = ksigns_iq2xs[(aux >> (7 * l)) & 127];
        const auto* g1 = reinterpret_cast<const uint8_t*>(&iq3xxs_grid[qs[8 * ib + 2 * l]]);
        const auto* g2 = reinterpret_cast<const uint8_t*>(&iq3xxs_grid[qs[8 * ib + 2 * l + 1]]);
        for (int j = 0; j < 4; ++j) {
          v[32 * ib + 8 * l + j] = static_cast<int8_t>(g1[j] * sg(s, j));
          v[32 * ib + 8 * l + j + 4] = static_cast<int8_t>(g2[j] * sg(s, j + 4));
        }
      }
    }
  } else {  // IQ2_S
    const uint8_t *qs = b + 2, *signs = b + 34, *qh = b + 66;
    for (int ib = 0; ib < 8; ++ib) {
      sc |= static_cast<uint64_t>(b[74 + ib]) << (8 * ib);
      for (int l = 0; l < 4; ++l) {
        const auto* g = reinterpret_cast<const uint8_t*>(&iq2s_grid[qs[4 * ib + l] | ((qh[ib] << (8 - 2 * l)) & 0x300)]);
        const uint8_t s = signs[4 * ib + l];
        for (int j = 0; j < 8; ++j) v[32 * ib + 8 * l + j] = static_cast<int8_t>(g[j] * sg(s, j));
      }
    }
  }
  *sc_nib = sc;
}

// ---------------------------------------------------------------------------------------------- scalar path
// Exact dequant (src/quant/dequant.cpp) + sequential fp32 dot. Used without AVX2 and for formats the AVX2 path lacks.
float dot_seq(const float* w, const float* x, int n) {
  float s = 0.f;
  for (int i = 0; i < n; ++i) s += w[i] * x[i];
  return s;
}
double dot_d(const float* w, const float* x, int n) {  // src/ref dot(): products exact in double, one chain
  double s = 0;
  for (int i = 0; i < n; ++i) s += static_cast<double>(w[i]) * x[i];
  return s;
}
double dot_fd(const float* w, const float* x, int n) {  // Accum::F32D: float inside each 32-value block, double across
  double s = 0;
  for (int b = 0; b < n; b += 32) s += static_cast<double>(dot_seq(w + b, x + b, n - b < 32 ? n - b : 32));
  return s;
}
double dot_acc(Accum a, const float* w, const float* x, int n) {
  return a == Accum::F64 ? dot_d(w, x, n) : a == Accum::F32D ? dot_fd(w, x, n) : static_cast<double>(dot_seq(w, x, n));
}

void gu_scalar(const GuWeights& w, int nn, int ncols, const float* x, int ldx, int T, float* h, int ldh, Accum acc) {
  thread_local std::vector<float> wg, wu;
  wg.resize(static_cast<size_t>(ncols));
  wu.resize(static_cast<size_t>(ncols));
  const uint32_t bt = static_cast<uint32_t>(kern::lane::base(static_cast<int>(w.type)));
  const int hb = w.r4 ? r4_header_bytes(bt) : 0;
  // NL3: Accum::F32 here is one sequential fp32 sum over 2560 terms (no SIMD partial sums), which has higher rounding
  // drift than fp64; in this scalar loop a double sum has the same cost, so promote F32 to F64.
  if (!w.r4 && acc == Accum::F32 && (kern::lane::is_nl3(static_cast<int>(w.type)) || kern::lane::is_nl4(static_cast<int>(w.type)))) acc = Accum::F64;
  for (int n = 0; n < nn; ++n) {
    if (w.r4) {
      r4_decode_row(bt, w.gate + static_cast<size_t>(n) * ncols / 2, w.gate_hdr + static_cast<size_t>(n) * ncols / 256 * hb, ncols, wg.data());
      r4_decode_row(bt, w.up + static_cast<size_t>(n) * ncols / 2, w.up_hdr + static_cast<size_t>(n) * ncols / 256 * hb, ncols, wu.data());
    } else if (kern::lane::is_nl3(static_cast<int>(w.type)) || kern::lane::is_nl4(static_cast<int>(w.type))) {  // NL3/NL4: row by its index in the L4 matrix
      quant::dequant_row_l4(w.type, w.gate_mat, w.row0 + n, wg.data(), ncols);
      quant::dequant_row_l4(w.type, w.up_mat, w.row0 + n, wu.data(), ncols);
    } else if (kern::lane::is_lane(static_cast<int>(w.type))) {  // L4 (48-50): w.gate / w.up are 4-row-aligned chunk bases
      quant::dequant_row_l4(w.type, w.gate, n, wg.data(), ncols);
      quant::dequant_row_l4(w.type, w.up, n, wu.data(), ncols);
    } else {
      quant::dequant_row(w.type, w.gate + static_cast<size_t>(n) * w.rb, wg.data(), ncols);
      quant::dequant_row(w.type, w.up + static_cast<size_t>(n) * w.rb, wu.data(), ncols);
    }
    for (int t = 0; t < T; ++t) {
      const float* xt = x + static_cast<size_t>(t) * ldx;
      const float g = static_cast<float>(dot_acc(acc, wg.data(), xt, ncols));
      const float u = static_cast<float>(dot_acc(acc, wu.data(), xt, ncols));
      h[static_cast<size_t>(t) * ldh + n] = silu(g) * u;
    }
  }
}

void down_scalar(uint32_t type, const uint8_t* down, size_t rb, int nrows, int nn, const float* h, int ldh, int T, double* out, int ldo,
                 Accum acc) {
  thread_local std::vector<float> wr;
  wr.resize(static_cast<size_t>(nn));
  for (int i = 0; i < nrows; ++i) {
    quant::dequant_row(type, down + static_cast<size_t>(i) * rb, wr.data(), nn);
    for (int t = 0; t < T; ++t) {
      const float* ht = h + static_cast<size_t>(t) * ldh;
      out[static_cast<size_t>(t) * ldo + i] = dot_acc(acc, wr.data(), ht, nn);
    }
  }
}

// ---------------------------------------------------------------------------------------------- AVX2 path
#if defined(VX_X86)
#if defined(__clang__)
#pragma clang attribute push(__attribute__((target("avx2,fma,f16c"))), apply_to = function)
#elif defined(__GNUC__)
#pragma GCC push_options
#pragma GCC target("avx2,fma,f16c")
#endif

inline float h2f(const uint8_t* p) { return _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(rd16(p)))); }

// Prefetch every 64-byte cache line in [p, p + n) into L1 for upcoming cold DRAM chunk rows.
inline void pf_bytes(const uint8_t* p, size_t n) {
  const uintptr_t a = reinterpret_cast<uintptr_t>(p) & ~uintptr_t{63}, e = reinterpret_cast<uintptr_t>(p) + n;
  for (uintptr_t q = a; q < e; q += 64) _mm_prefetch(reinterpret_cast<const char*>(q), _MM_HINT_T0);
}

inline __m256i bcast128(const void* p) { return _mm256_broadcastsi128_si256(_mm_loadu_si128(static_cast<const __m128i*>(p))); }

// 32 sign bits -> 32 bytes of +1 / -1 (bit i set -> value i negative); E2 sgn_vec.
inline __m256i sgn_vec(uint32_t m) {
  const __m256i shuf = _mm256_setr_epi8(0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1, 2, 2, 2, 2, 2, 2, 2, 2, 3, 3, 3, 3, 3, 3, 3, 3);
  const __m256i sel = _mm256_set1_epi64x(static_cast<long long>(0x8040201008040201ull));
  __m256i x = _mm256_shuffle_epi8(_mm256_set1_epi32(static_cast<int>(m)), shuf);
  x = _mm256_cmpeq_epi8(_mm256_and_si256(x, sel), sel);
  return _mm256_or_si256(x, _mm256_set1_epi8(1));
}

// 32 signed int8 values -> 4 x 8 exact floats times the scale(s): values 0..15 x s0, 16..31 x s1.
struct W32 {
  __m256 v[4];
};
inline W32 widen(__m256i q, float s0, float s1) {
  const __m128i lo = _mm256_castsi256_si128(q), hi = _mm256_extracti128_si256(q, 1);
  const __m256 a = _mm256_set1_ps(s0), b = _mm256_set1_ps(s1);
  W32 w;
  w.v[0] = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(lo)), a);
  w.v[1] = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(lo, 8))), a);
  w.v[2] = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(hi)), b);
  w.v[3] = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(hi, 8))), b);
  return w;
}

inline float hsum8(__m256 v) {
  __m128 s = _mm_add_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps(v, 1));
  s = _mm_add_ps(s, _mm_movehl_ps(s, s));
  s = _mm_add_ss(s, _mm_movehdup_ps(s));
  return _mm_cvtss_f32(s);
}

inline float hmax8(__m256 v) {
  __m128 m = _mm_max_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps(v, 1));
  m = _mm_max_ps(m, _mm_movehl_ps(m, m));
  m = _mm_max_ss(m, _mm_movehdup_ps(m));
  return _mm_cvtss_f32(m);
}

inline int32_t hsum8_i32(__m256i v) {
  __m128i s = _mm_add_epi32(_mm256_castsi256_si128(v), _mm256_extracti128_si256(v, 1));
  s = _mm_add_epi32(s, _mm_shuffle_epi32(s, _MM_SHUFFLE(1, 0, 3, 2)));
  s = _mm_add_epi32(s, _mm_shuffle_epi32(s, _MM_SHUFFLE(2, 3, 0, 1)));
  return _mm_cvtsi128_si32(s);
}

// One weight row (gate or up) of ncols values against T <= 4 activation rows. Two accumulators per activation row,
// fixed for every T (batch invariance), w.v[0], w.v[2] -> acc0 and w.v[1], w.v[3] -> acc1.
template <int T>
struct RowAcc {
  __m256 a0[T], a1[T];
  RowAcc() {
    for (int t = 0; t < T; ++t) a0[t] = a1[t] = _mm256_setzero_ps();
  }
  inline void add(const W32& w, const float* x, int ldx, int off) {
    for (int t = 0; t < T; ++t) {
      const float* xt = x + static_cast<size_t>(t) * ldx + off;
      a0[t] = _mm256_fmadd_ps(w.v[0], _mm256_loadu_ps(xt), a0[t]);
      a1[t] = _mm256_fmadd_ps(w.v[1], _mm256_loadu_ps(xt + 8), a1[t]);
      a0[t] = _mm256_fmadd_ps(w.v[2], _mm256_loadu_ps(xt + 16), a0[t]);
      a1[t] = _mm256_fmadd_ps(w.v[3], _mm256_loadu_ps(xt + 24), a1[t]);
    }
  }
  inline void store(float* y, int ldy) const {
    for (int t = 0; t < T; ++t) y[static_cast<size_t>(t) * ldy] = hsum8(_mm256_add_ps(a0[t], a1[t]));
  }
};

// Double accumulation (Accum::F64): the 32 exact float weights widen to 8 x 4 doubles once (shared by the T rows) and
// meet the activations already in double; four accumulators per activation row (two FMAs each per 32 values), fixed for
// every T; the final reduction order is fixed: (a0 + a1) + (a2 + a3), then the four lanes.
inline double hsum4d(__m256d v) {
  const __m128d s = _mm_add_pd(_mm256_castpd256_pd128(v), _mm256_extractf128_pd(v, 1));
  return _mm_cvtsd_f64(_mm_add_sd(s, _mm_unpackhi_pd(s, s)));
}
// Accum::F32D: one 32-value block in fp32 (two chains), its 8 lanes widened to double and added to two double
// accumulators; final (d0 + d1), then the lanes. Fixed for every T.
template <int T>
struct RowAccFD {
  __m256d d0[T], d1[T];
  RowAccFD() {
    for (int t = 0; t < T; ++t) d0[t] = d1[t] = _mm256_setzero_pd();
  }
  inline void add(const W32& w, const float* x, int ldx, int off) {
    for (int t = 0; t < T; ++t) {
      const float* xt = x + static_cast<size_t>(t) * ldx + off;
      __m256 a = _mm256_mul_ps(w.v[0], _mm256_loadu_ps(xt));
      __m256 b = _mm256_mul_ps(w.v[1], _mm256_loadu_ps(xt + 8));
      a = _mm256_fmadd_ps(w.v[2], _mm256_loadu_ps(xt + 16), a);
      b = _mm256_fmadd_ps(w.v[3], _mm256_loadu_ps(xt + 24), b);
      const __m256 s = _mm256_add_ps(a, b);
      d0[t] = _mm256_add_pd(d0[t], _mm256_cvtps_pd(_mm256_castps256_ps128(s)));
      d1[t] = _mm256_add_pd(d1[t], _mm256_cvtps_pd(_mm256_extractf128_ps(s, 1)));
    }
  }
  inline void store(float* y, int ldy) const {
    for (int t = 0; t < T; ++t) y[static_cast<size_t>(t) * ldy] = static_cast<float>(hsum4d(_mm256_add_pd(d0[t], d1[t])));
  }
};

template <int T>
struct RowAccD {
  __m256d a[T][4];
  RowAccD() {
    for (int t = 0; t < T; ++t)
      for (int k = 0; k < 4; ++k) a[t][k] = _mm256_setzero_pd();
  }
  // streamed: each 8-float vector widens to two 4-double halves right before its two FMAs (few live registers)
  inline void add(const W32& w, const double* x, int ldx, int off) {
    for (int k = 0; k < 4; ++k) {
      const __m256d lo = _mm256_cvtps_pd(_mm256_castps256_ps128(w.v[k]));
      const __m256d hi = _mm256_cvtps_pd(_mm256_extractf128_ps(w.v[k], 1));
      for (int t = 0; t < T; ++t) {
        const double* xt = x + static_cast<size_t>(t) * ldx + off + 8 * k;
        a[t][(2 * k) & 3] = _mm256_fmadd_pd(lo, _mm256_loadu_pd(xt), a[t][(2 * k) & 3]);
        a[t][(2 * k + 1) & 3] = _mm256_fmadd_pd(hi, _mm256_loadu_pd(xt + 4), a[t][(2 * k + 1) & 3]);
      }
    }
  }
  inline void store(float* y, int ldy) const {
    for (int t = 0; t < T; ++t)
      y[static_cast<size_t>(t) * ldy] =
          static_cast<float>(hsum4d(_mm256_add_pd(_mm256_add_pd(a[t][0], a[t][1]), _mm256_add_pd(a[t][2], a[t][3]))));
  }
};

// Decoders: one 32-value sub-block ib of superblock b -> W32 (exact weights).
inline W32 dec_iq3s(const uint8_t* b, int ib) {
  const uint8_t* q = b + 2 + 8 * ib;
  const uint32_t h = b[66 + ib];
  const uint32_t* G = vx::quant::iq3s_grid;
  const __m256i g = _mm256_set_epi32(static_cast<int>(G[q[7] | ((h << 1) & 256)]), static_cast<int>(G[q[6] | ((h << 2) & 256)]),
                                     static_cast<int>(G[q[5] | ((h << 3) & 256)]), static_cast<int>(G[q[4] | ((h << 4) & 256)]),
                                     static_cast<int>(G[q[3] | ((h << 5) & 256)]), static_cast<int>(G[q[2] | ((h << 6) & 256)]),
                                     static_cast<int>(G[q[1] | ((h << 7) & 256)]), static_cast<int>(G[q[0] | ((h << 8) & 256)]));
  const __m256i v = _mm256_sign_epi8(g, sgn_vec(rd32(b + 74 + 4 * ib)));
  const float db = h2f(b) * static_cast<float>(1 + 2 * static_cast<int>((rd32(b + 106) >> (4 * ib)) & 15));
  return widen(v, db, db);
}
inline W32 dec_iq3xxs(const uint8_t* b, int ib) {
  const uint8_t* q = b + 2 + 8 * ib;
  const uint32_t aux = rd32(b + 66 + 4 * ib);
  const uint32_t* G = vx::quant::iq3xxs_grid;
  const uint8_t* S = vx::quant::ksigns_iq2xs;
  const uint32_t m = static_cast<uint32_t>(S[aux & 127]) | (static_cast<uint32_t>(S[(aux >> 7) & 127]) << 8) |
                     (static_cast<uint32_t>(S[(aux >> 14) & 127]) << 16) | (static_cast<uint32_t>(S[(aux >> 21) & 127]) << 24);
  const __m256i g = _mm256_set_epi32(static_cast<int>(G[q[7]]), static_cast<int>(G[q[6]]), static_cast<int>(G[q[5]]), static_cast<int>(G[q[4]]),
                                     static_cast<int>(G[q[3]]), static_cast<int>(G[q[2]]), static_cast<int>(G[q[1]]), static_cast<int>(G[q[0]]));
  const __m256i v = _mm256_sign_epi8(g, sgn_vec(m));
  const float db = h2f(b) * (0.5f + static_cast<float>(aux >> 28)) * 0.5f;
  return widen(v, db, db);
}
inline W32 dec_iq2xxs(const uint8_t* b, int ib) {
  const uint8_t* q = b + 2 + 8 * ib;
  const uint32_t a1 = rd32(q + 4);
  const uint64_t* G = vx::quant::iq2xxs_grid;
  const uint8_t* S = vx::quant::ksigns_iq2xs;
  const uint32_t m = static_cast<uint32_t>(S[a1 & 127]) | (static_cast<uint32_t>(S[(a1 >> 7) & 127]) << 8) |
                     (static_cast<uint32_t>(S[(a1 >> 14) & 127]) << 16) | (static_cast<uint32_t>(S[(a1 >> 21) & 127]) << 24);
  const __m256i g = _mm256_set_epi64x(static_cast<long long>(G[q[3]]), static_cast<long long>(G[q[2]]),
                                      static_cast<long long>(G[q[1]]), static_cast<long long>(G[q[0]]));
  const __m256i v = _mm256_sign_epi8(g, sgn_vec(m));
  const float db = h2f(b) * (0.5f + static_cast<float>(a1 >> 28)) * 0.25f;
  return widen(v, db, db);
}
inline W32 dec_iq2xs(const uint8_t* b, int ib) {
  const uint8_t* q = b + 2 + 8 * ib;
  const uint16_t q0 = rd16(q), q1 = rd16(q + 2), q2 = rd16(q + 4), q3 = rd16(q + 6);
  const uint64_t* G = vx::quant::iq2xs_grid;
  const uint8_t* S = vx::quant::ksigns_iq2xs;
  const uint32_t m = static_cast<uint32_t>(S[q0 >> 9]) | (static_cast<uint32_t>(S[q1 >> 9]) << 8) |
                     (static_cast<uint32_t>(S[q2 >> 9]) << 16) | (static_cast<uint32_t>(S[q3 >> 9]) << 24);
  const __m256i g = _mm256_set_epi64x(static_cast<long long>(G[q3 & 511]), static_cast<long long>(G[q2 & 511]),
                                      static_cast<long long>(G[q1 & 511]), static_cast<long long>(G[q0 & 511]));
  const __m256i v = _mm256_sign_epi8(g, sgn_vec(m));
  const float d = h2f(b);
  const uint8_t s = b[66 + ib];
  return widen(v, d * (0.5f + static_cast<float>(s & 15)) * 0.25f, d * (0.5f + static_cast<float>(s >> 4)) * 0.25f);
}
inline W32 dec_iq2s(const uint8_t* b, int ib) {
  const uint8_t* q = b + 2 + 4 * ib;
  const uint32_t h = b[66 + ib];
  const uint64_t* G = vx::quant::iq2s_grid;
  const __m256i g = _mm256_set_epi64x(static_cast<long long>(G[q[3] | ((h << 2) & 0x300)]), static_cast<long long>(G[q[2] | ((h << 4) & 0x300)]),
                                      static_cast<long long>(G[q[1] | ((h << 6) & 0x300)]), static_cast<long long>(G[q[0] | ((h << 8) & 0x300)]));
  const __m256i v = _mm256_sign_epi8(g, sgn_vec(rd32(b + 34 + 4 * ib)));
  const float d = h2f(b);
  const uint8_t s = b[74 + ib];
  return widen(v, d * (0.5f + static_cast<float>(s & 15)) * 0.25f, d * (0.5f + static_cast<float>(s >> 4)) * 0.25f);
}
inline W32 dec_iq4xs(const uint8_t* b, int ib) {
  const __m256i KV = bcast128(vx::quant::kvalues_iq4nl);
  const uint32_t shi = rd16(b + 2);
  const int ls = ((b[4 + ib / 2] >> (4 * (ib % 2))) & 0xf) | (((shi >> (2 * ib)) & 3) << 4);
  const __m256i nib = _mm256_and_si256(_mm256_srlv_epi32(bcast128(b + 8 + 16 * ib), _mm256_setr_epi32(0, 0, 0, 0, 4, 4, 4, 4)),
                                       _mm256_set1_epi8(0x0f));
  const float dl = h2f(b) * static_cast<float>(ls - 32);
  return widen(_mm256_shuffle_epi8(KV, nib), dl, dl);
}
// R4: 32 values of sub-block ib from the 128-byte code group of superblock sb (ggml Q4_K nibble order).
inline W32 dec_r4(uint32_t t, const uint8_t* codes_sb, const uint8_t* hdr_sb, int hb, int ib) {
  const __m256i V = bcast128(vtab(t));
  const __m256i bytes = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(codes_sb + 32 * (ib / 2)));
  const __m256i n = (ib & 1) ? _mm256_and_si256(_mm256_srli_epi16(bytes, 4), _mm256_set1_epi8(0x0f))
                             : _mm256_and_si256(bytes, _mm256_set1_epi8(0x0f));
  const float d = h2f(hdr_sb);
  // the scale nibbles: 4 bytes (HB 6) or 8 (HB 10, IQ2_S). Constant-size copies avoid GCC emitting
  // __memcpy_chk once per 32 values when the copy length is a runtime variable; same bytes, same bits.
  uint64_t sc = 0;
  if (hb == 10) std::memcpy(&sc, hdr_sb + 2, 8);
  else std::memcpy(&sc, hdr_sb + 2, 4);
  return widen(_mm256_shuffle_epi8(V, n), r4_db(t, d, sc, ib, 0), r4_db(t, d, sc, ib, 1));
}

// NL3 (51=NL3_32, 52=NL3_16, 53=NL3_8) AVX2 4-row L4 group decode + dot:
// Fast F32/F32D path unpacks 3-bit codes c[0..31] from 8-byte L01 and 4-byte H via vpsrlvd + vpshufb and maps to
// signed int8 codebook levels via in-lane vpshufb (matches GPU 3-bit expert / pf_gemm kernels).
// Reference F64 path maps to exact fp32 levels (T[c] / 127.f, bit-identical to quant::nl3::level) via vpermps.
alignas(16) constexpr int8_t kVNL3_32[16] = {-108, -68, -38, -12, 12, 38, 68, 108, 0, 0, 0, 0, 0, 0, 0, 0};
alignas(16) constexpr int8_t kVNL3_16[16] = {-113, -72, -41, -13, 13, 41, 72, 113, 0, 0, 0, 0, 0, 0, 0, 0};
alignas(16) constexpr int8_t kVNL3_8[16]  = {-115, -75, -43, -14, 14, 43, 75, 115, 0, 0, 0, 0, 0, 0, 0, 0};
alignas(32) constexpr uint32_t kVNL3_32_U32[8] = {
    0xBF59B367u, 0xBF091224u, 0xBE993265u, 0xBDC18306u,
    0x3DC18306u, 0x3E993265u, 0x3F091224u, 0x3F59B367u};
alignas(32) constexpr uint32_t kVNL3_16_U32[8] = {
    0xBF63C78Fu, 0xBF112245u, 0xBEA54A95u, 0xBDD1A347u,
    0x3DD1A347u, 0x3EA54A95u, 0x3F112245u, 0x3F63C78Fu};
alignas(32) constexpr uint32_t kVNL3_8_U32[8] = {
    0xBF67CF9Fu, 0xBF172E5Du, 0xBEAD5AB5u, 0xBDE1C387u,
    0x3DE1C387u, 0x3EAD5AB5u, 0x3F172E5Du, 0x3F67CF9Fu};
alignas(64) constexpr float kOddF32[16] = {
    1.f, 3.f, 5.f, 7.f, 9.f, 11.f, 13.f, 15.f,
    17.f, 19.f, 21.f, 23.f, 25.f, 27.f, 29.f, 31.f};
alignas(64) constexpr float kOddDiv127[16] = {
    1.f / 127.f,  3.f / 127.f,  5.f / 127.f,  7.f / 127.f,
    9.f / 127.f, 11.f / 127.f, 13.f / 127.f, 15.f / 127.f,
   17.f / 127.f, 19.f / 127.f, 21.f / 127.f, 23.f / 127.f,
   25.f / 127.f, 27.f / 127.f, 29.f / 127.f, 31.f / 127.f};

inline __m256i unpack_nl3_raw32(const uint8_t* lp, const uint8_t* hp) {
  const __m256i kShufL = _mm256_setr_epi8(
      0, 1, 2, 3, 0, 1, 2, 3, 0, 1, 2, 3, 0, 1, 2, 3,
      4, 5, 6, 7, 4, 5, 6, 7, 4, 5, 6, 7, 4, 5, 6, 7);
  const __m256i l_rep = _mm256_shuffle_epi8(
      _mm256_broadcastq_epi64(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(lp))), kShufL);
  const __m256i vl = _mm256_and_si256(
      _mm256_srlv_epi32(l_rep, _mm256_setr_epi32(0, 4, 2, 6, 0, 4, 2, 6)),
      _mm256_set1_epi8(0x03));
  const __m256i vh = _mm256_and_si256(
      _mm256_slli_epi32(
          _mm256_srlv_epi32(_mm256_set1_epi32(static_cast<int>(rd32(hp))),
                            _mm256_setr_epi32(0, 4, 1, 5, 2, 6, 3, 7)),
          2),
      _mm256_set1_epi8(0x04));
  return _mm256_or_si256(vl, vh);
}

inline __m256i unpack_nl3_q32(const uint8_t* lp, const uint8_t* hp, __m256i V) {
  const __m256i kDeint = _mm256_setr_epi8(
      0, 4, 1, 5, 2, 6, 3, 7, 8, 12, 9, 13, 10, 14, 11, 15,
      0, 4, 1, 5, 2, 6, 3, 7, 8, 12, 9, 13, 10, 14, 11, 15);
  return _mm256_shuffle_epi8(_mm256_shuffle_epi8(V, unpack_nl3_raw32(lp, hp)), kDeint);
}

inline __m256i unpack_nl3_idx32(const uint8_t* lp, const uint8_t* hp) {
  const __m256i kDeint = _mm256_setr_epi8(
      0, 4, 1, 5, 2, 6, 3, 7, 8, 12, 9, 13, 10, 14, 11, 15,
      0, 4, 1, 5, 2, 6, 3, 7, 8, 12, 9, 13, 10, 14, 11, 15);
  return _mm256_shuffle_epi8(unpack_nl3_raw32(lp, hp), kDeint);
}

inline W32 widen1(__m256i q, float s0) {
  const __m128i lo = _mm256_castsi256_si128(q), hi = _mm256_extracti128_si256(q, 1);
  const __m256 a = _mm256_set1_ps(s0);
  W32 w;
  w.v[0] = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(lo)), a);
  w.v[1] = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(lo, 8))), a);
  w.v[2] = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(hi)), a);
  w.v[3] = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(hi, 8))), a);
  return w;
}
inline W32 widen4(__m256i q, float s0, float s1, float s2, float s3) {
  const __m128i lo = _mm256_castsi256_si128(q), hi = _mm256_extracti128_si256(q, 1);
  W32 w;
  w.v[0] = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(lo)), _mm256_set1_ps(s0));
  w.v[1] = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(lo, 8))), _mm256_set1_ps(s1));
  w.v[2] = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(hi)), _mm256_set1_ps(s2));
  w.v[3] = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(hi, 8))), _mm256_set1_ps(s3));
  return w;
}
inline W32 widen_nl3_exact(__m256i idx, __m256 vtab, float s0, float s1, float s2, float s3) {
  const __m128i lo = _mm256_castsi256_si128(idx), hi = _mm256_extracti128_si256(idx, 1);
  W32 w;
  w.v[0] = _mm256_mul_ps(_mm256_set1_ps(s0), _mm256_permutevar8x32_ps(vtab, _mm256_cvtepu8_epi32(lo)));
  w.v[1] = _mm256_mul_ps(_mm256_set1_ps(s1), _mm256_permutevar8x32_ps(vtab, _mm256_cvtepu8_epi32(_mm_srli_si128(lo, 8))));
  w.v[2] = _mm256_mul_ps(_mm256_set1_ps(s2), _mm256_permutevar8x32_ps(vtab, _mm256_cvtepu8_epi32(hi)));
  w.v[3] = _mm256_mul_ps(_mm256_set1_ps(s3), _mm256_permutevar8x32_ps(vtab, _mm256_cvtepu8_epi32(_mm_srli_si128(hi, 8))));
  return w;
}

template <int T, class Acc, uint32_t NL3Type, class X>
#if defined(_MSC_VER)
__declspec(noinline)
#else
__attribute__((noinline))
#endif
void gu_rows_nl3_t(const GuWeights& w, int nn, int ncols, const X* x, int ldx, float* g_out, float* u_out) {
  const int nsb = ncols / 256;
  constexpr size_t kGroupBytes = quant::nl3::group_bytes(static_cast<int>(NL3Type));
  const __m256i V_I8 = bcast128(NL3Type == 51 ? kVNL3_32 : NL3Type == 52 ? kVNL3_16 : kVNL3_8);
  const __m256 V_PS = _mm256_castsi256_ps(_mm256_load_si256(reinterpret_cast<const __m256i*>(
      NL3Type == 51 ? kVNL3_32_U32 : NL3Type == 52 ? kVNL3_16_U32 : kVNL3_8_U32)));
  for (int which = 0; which < 2; ++which) {
    const uint8_t* mat = which ? (w.up_mat ? w.up_mat : w.up) : (w.gate_mat ? w.gate_mat : w.gate);
    float* yo = which ? u_out : g_out;
    for (int n = 0; n < nn; ++n) {
      const int r = w.row0 + n;
      const int i = r & 3;
      const uint8_t* gb = mat + static_cast<size_t>(r >> 2) * kGroupBytes;
      Acc acc;
      for (int sb = 0; sb < nsb; ++sb) {
        const int q = sb >> 1, h = sb & 1;
        const int j = (q == 0 ? 0 : q == 1 ? 3 : q == 2 ? 1 : q == 3 ? 4 : 2);
        const float d = h2f(gb + 3840 + i * 20 + h * 10 + 2 * j);
        const uint8_t* lp = gb + i * 768 + (j >> 1) * 256 + 8 * (j & 1) + h * 128;
        const uint8_t* hp = (j < 2) ? (gb + i * 768 + 512 + 8 + 4 * j + h * 128)
                          : (j < 4) ? (gb + 3072 + i * 128 + 4 * (j - 2) + h * 64)
                                    : (gb + 3584 + i * 64 + h * 32);
        const int hp_step = (j < 2) ? 16 : (j < 4) ? 8 : 4;
        if constexpr (std::is_same_v<X, double>) {
          if constexpr (NL3Type == 51) {
            const uint8_t* cp = gb + 3920 + i * 40 + 20 * h + j;
            for (int ib = 0; ib < 8; ++ib) {
              const __m256i idx = unpack_nl3_idx32(lp + ib * 16, hp + ib * hp_step);
              const uint8_t b = cp[(ib >> 1) * 5];
              const float s0 = d * kOddF32[(ib & 1) ? (b >> 4) : (b & 15)];
              acc.add(widen_nl3_exact(idx, V_PS, s0, s0, s0, s0), x, ldx, sb * 256 + ib * 32);
            }
          } else if constexpr (NL3Type == 52) {
            const uint8_t* cp = gb + 3920 + i * 80 + 40 * h + j;
            for (int ib = 0; ib < 8; ++ib) {
              const __m256i idx = unpack_nl3_idx32(lp + ib * 16, hp + ib * hp_step);
              const uint8_t b = cp[ib * 5];
              const float s0 = d * kOddF32[b & 15], s1 = d * kOddF32[b >> 4];
              acc.add(widen_nl3_exact(idx, V_PS, s0, s0, s1, s1), x, ldx, sb * 256 + ib * 32);
            }
          } else {
            const uint8_t* cp = gb + 3920 + i * 160 + 80 * h + 2 * j;
            for (int ib = 0; ib < 8; ++ib) {
              const __m256i idx = unpack_nl3_idx32(lp + ib * 16, hp + ib * hp_step);
              const uint8_t b0 = cp[ib * 10], b1 = cp[ib * 10 + 1];
              const float s0 = d * kOddF32[b0 & 15], s1 = d * kOddF32[b0 >> 4];
              const float s2 = d * kOddF32[b1 & 15], s3 = d * kOddF32[b1 >> 4];
              acc.add(widen_nl3_exact(idx, V_PS, s0, s1, s2, s3), x, ldx, sb * 256 + ib * 32);
            }
          }
        } else if constexpr (NL3Type == 51) {
          const uint8_t* cp = gb + 3920 + i * 40 + 20 * h + j;
#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC unroll 8
#endif
          for (int ib = 0; ib < 8; ++ib) {
            const __m256i qv = unpack_nl3_q32(lp + ib * 16, hp + ib * hp_step, V_I8);
            const uint8_t b = cp[(ib >> 1) * 5];
            const float s0 = d * kOddDiv127[(ib & 1) ? (b >> 4) : (b & 15)];
            acc.add(widen1(qv, s0), x, ldx, sb * 256 + ib * 32);
          }
        } else if constexpr (NL3Type == 52) {
          const uint8_t* cp = gb + 3920 + i * 80 + 40 * h + j;
#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC unroll 8
#endif
          for (int ib = 0; ib < 8; ++ib) {
            const __m256i qv = unpack_nl3_q32(lp + ib * 16, hp + ib * hp_step, V_I8);
            const uint8_t b = cp[ib * 5];
            const float s0 = d * kOddDiv127[b & 15];
            const float s1 = d * kOddDiv127[b >> 4];
            acc.add(widen(qv, s0, s1), x, ldx, sb * 256 + ib * 32);
          }
        } else {
          const uint8_t* cp = gb + 3920 + i * 160 + 80 * h + 2 * j;
#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC unroll 8
#endif
          for (int ib = 0; ib < 8; ++ib) {
            const __m256i qv = unpack_nl3_q32(lp + ib * 16, hp + ib * hp_step, V_I8);
            const uint8_t b0 = cp[ib * 10], b1 = cp[ib * 10 + 1];
            const float s0 = d * kOddDiv127[b0 & 15];
            const float s1 = d * kOddDiv127[b0 >> 4];
            const float s2 = d * kOddDiv127[b1 & 15];
            const float s3 = d * kOddDiv127[b1 >> 4];
            acc.add(widen4(qv, s0, s1, s2, s3), x, ldx, sb * 256 + ib * 32);
          }
        }
      }
      acc.store(yo + n, kChunk);
    }
  }
}

template <int T, class Acc, class X>
void gu_rows_nl3(const GuWeights& w, int nn, int ncols, const X* x, int ldx, float* g_out, float* u_out) {
  if (w.type == 51) gu_rows_nl3_t<T, Acc, 51>(w, nn, ncols, x, ldx, g_out, u_out);
  else if (w.type == 52) gu_rows_nl3_t<T, Acc, 52>(w, nn, ncols, x, ldx, g_out, u_out);
  else gu_rows_nl3_t<T, Acc, 53>(w, nn, ncols, x, ldx, g_out, u_out);
}
alignas(16) constexpr int8_t kVNL4[16] = {-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113};
alignas(32) constexpr uint32_t kVNL4_LO_U32[8] = {
    0xBF800000u, 0xBF51A347u, 0xBF274E9Du, 0xBF03060Cu, 0xBEC58B16u, 0xBE8D1A34u, 0xBE3162C6u, 0xBDA14285u};
alignas(32) constexpr uint32_t kVNL4_HI_U32[8] = {
    0x3C010204u, 0x3DD1A347u, 0x3E499326u, 0x3E993265u, 0x3ED5AB57u, 0x3F0B162Cu, 0x3F3366CEu, 0x3F63C78Fu};
inline __m256i unpack_nl4_idx32(const uint8_t* p) {
  const __m128i raw = _mm_loadu_si128(reinterpret_cast<const __m128i*>(p));
  const __m128i m = _mm_set1_epi8(0x0f);
  const __m128i lo = _mm_and_si128(raw, m);
  const __m128i hi = _mm_and_si128(_mm_srli_epi16(raw, 4), m);
  return _mm256_inserti128_si256(_mm256_castsi128_si256(lo), hi, 1);
}
inline __m256 lookup_nl4_exact8(__m128i u8_8, __m256 tab_lo, __m256 tab_hi) {
  const __m256i idx = _mm256_cvtepu8_epi32(u8_8);
  const __m256i lo_idx = _mm256_and_si256(idx, _mm256_set1_epi32(7));
  const __m256 vlo = _mm256_permutevar8x32_ps(tab_lo, lo_idx);
  const __m256 vhi = _mm256_permutevar8x32_ps(tab_hi, lo_idx);
  const __m256 mask = _mm256_castsi256_ps(_mm256_slli_epi32(idx, 28));
  return _mm256_blendv_ps(vlo, vhi, mask);
}
inline W32 widen_nl4_exact(__m256i idx, __m256 tab_lo, __m256 tab_hi, float s0, float s1) {
  const __m128i lo = _mm256_castsi256_si128(idx), hi = _mm256_extracti128_si256(idx, 1);
  const __m256 a0 = _mm256_set1_ps(s0), a1 = _mm256_set1_ps(s1);
  W32 w;
  w.v[0] = _mm256_mul_ps(a0, lookup_nl4_exact8(lo, tab_lo, tab_hi));
  w.v[1] = _mm256_mul_ps(a0, lookup_nl4_exact8(_mm_srli_si128(lo, 8), tab_lo, tab_hi));
  w.v[2] = _mm256_mul_ps(a1, lookup_nl4_exact8(hi, tab_lo, tab_hi));
  w.v[3] = _mm256_mul_ps(a1, lookup_nl4_exact8(_mm_srli_si128(hi, 8), tab_lo, tab_hi));
  return w;
}
template <int T, class Acc, uint32_t NL4Type, class X>
#if defined(_MSC_VER)
__declspec(noinline)
#else
__attribute__((noinline))
#endif
void gu_rows_nl4_t(const GuWeights& w, int nn, int ncols, const X* x, int ldx, float* g_out, float* u_out) {
  const int nsb = ncols / 256;
  constexpr size_t kGroupBytes = quant::nl4::group_bytes(static_cast<int>(NL4Type));
  const __m256i V_I8 = bcast128(kVNL4);
  const __m256 V_LO = _mm256_castsi256_ps(_mm256_load_si256(reinterpret_cast<const __m256i*>(kVNL4_LO_U32)));
  const __m256 V_HI = _mm256_castsi256_ps(_mm256_load_si256(reinterpret_cast<const __m256i*>(kVNL4_HI_U32)));
  for (int which = 0; which < 2; ++which) {
    const uint8_t* mat = which ? (w.up_mat ? w.up_mat : w.up) : (w.gate_mat ? w.gate_mat : w.gate);
    float* yo = which ? u_out : g_out;
    for (int n = 0; n < nn; ++n) {
      const int r = w.row0 + n;
      const int i = r & 3;
      const uint8_t* gb = mat + static_cast<size_t>(r >> 2) * kGroupBytes;
      Acc acc;
      for (int sb = 0; sb < nsb; ++sb) {
        const int q = sb >> 1, h = sb & 1;
        const int j = (q == 0 ? 0 : q == 1 ? 3 : q == 2 ? 1 : q == 3 ? 4 : 2);
        const float d = h2f(gb + quant::nl4::kDD + i * 20 + h * 10 + 2 * j);
        const uint8_t* wp = gb + (i * 5 + j) * 256 + h * 128;
        if constexpr (std::is_same_v<X, double>) {
          if constexpr (NL4Type == 56) {
            const uint8_t* cp = gb + quant::nl4::kCC + i * 40 + 20 * h + j;
            for (int ib = 0; ib < 8; ++ib) {
              const __m256i idx = unpack_nl4_idx32(wp + ib * 16);
              const uint8_t b = cp[(ib >> 1) * 5];
              const float s0 = d * kOddF32[(ib & 1) ? (b >> 4) : (b & 15)];
              acc.add(widen_nl4_exact(idx, V_LO, V_HI, s0, s0), x, ldx, sb * 256 + ib * 32);
            }
          } else {
            const uint8_t* cp = gb + quant::nl4::kCC + i * 80 + 40 * h + j;
            for (int ib = 0; ib < 8; ++ib) {
              const __m256i idx = unpack_nl4_idx32(wp + ib * 16);
              const uint8_t b = cp[ib * 5];
              const float s0 = d * kOddF32[b & 15], s1 = d * kOddF32[b >> 4];
              acc.add(widen_nl4_exact(idx, V_LO, V_HI, s0, s1), x, ldx, sb * 256 + ib * 32);
            }
          }
        } else if constexpr (NL4Type == 56) {
          const uint8_t* cp = gb + quant::nl4::kCC + i * 40 + 20 * h + j;
          for (int ib = 0; ib < 8; ++ib) {
            const __m256i qv = _mm256_shuffle_epi8(V_I8, unpack_nl4_idx32(wp + ib * 16));
            const uint8_t b = cp[(ib >> 1) * 5];
            const float s0 = d * kOddDiv127[(ib & 1) ? (b >> 4) : (b & 15)];
            acc.add(widen1(qv, s0), x, ldx, sb * 256 + ib * 32);
          }
        } else {
          const uint8_t* cp = gb + quant::nl4::kCC + i * 80 + 40 * h + j;
          for (int ib = 0; ib < 8; ++ib) {
            const __m256i qv = _mm256_shuffle_epi8(V_I8, unpack_nl4_idx32(wp + ib * 16));
            const uint8_t b = cp[ib * 5];
            const float s0 = d * kOddDiv127[b & 15];
            const float s1 = d * kOddDiv127[b >> 4];
            acc.add(widen(qv, s0, s1), x, ldx, sb * 256 + ib * 32);
          }
        }
      }
      acc.store(yo + n, kChunk);
    }
  }
}
template <int T, class Acc, class X>
void gu_rows_nl4(const GuWeights& w, int nn, int ncols, const X* x, int ldx, float* g_out, float* u_out) {
  if (w.type == 56) gu_rows_nl4_t<T, Acc, 56>(w, nn, ncols, x, ldx, g_out, u_out);
  else gu_rows_nl4_t<T, Acc, 57>(w, nn, ncols, x, ldx, g_out, u_out);
}

inline W32 load_w32(const float* p) {
  W32 w;
  w.v[0] = _mm256_loadu_ps(p);
  w.v[1] = _mm256_loadu_ps(p + 8);
  w.v[2] = _mm256_loadu_ps(p + 16);
  w.v[3] = _mm256_loadu_ps(p + 24);
  return w;
}

// Direct AVX2 decoders for 256-element K-quant super-blocks (Q4_K, Q5_K, Q6_K), bit-identical to quant::dequant_row.
inline void scale_min_k4_cpu(int j, const uint8_t* q, uint8_t& d, uint8_t& m) {
  if (j < 4) {
    d = q[j] & 63;
    m = q[j + 4] & 63;
  } else {
    d = static_cast<uint8_t>((q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4));
    m = static_cast<uint8_t>((q[j + 4] >> 4) | ((q[j] >> 6) << 4));
  }
}

inline W32 dec_q4k(const uint8_t* b, int ib) {  // 256: fp16 d, fp16 dmin, scales[12], qs[128]
  const float d = h2f(b), mn = h2f(b + 2);
  uint8_t sc = 0, mv = 0;
  scale_min_k4_cpu(ib, b + 4, sc, mv);
  const __m256 vd = _mm256_set1_ps(d * sc);
  const __m256 vm = _mm256_set1_ps(-mn * mv);
  const __m256i raw = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(b + 16 + 32 * (ib >> 1)));
  const __m256i q8 = (ib & 1) ? _mm256_and_si256(_mm256_srli_epi16(raw, 4), _mm256_set1_epi8(0x0f))
                              : _mm256_and_si256(raw, _mm256_set1_epi8(0x0f));
  const __m128i lo = _mm256_castsi256_si128(q8), hi = _mm256_extracti128_si256(q8, 1);
  W32 w;
  w.v[0] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(lo)), vd, vm);
  w.v[1] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_srli_si128(lo, 8))), vd, vm);
  w.v[2] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(hi)), vd, vm);
  w.v[3] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_srli_si128(hi, 8))), vd, vm);
  return w;
}

inline W32 dec_q5k(const uint8_t* b, int ib) {  // 256: fp16 d, fp16 dmin, scales[12], qh[32], ql[128]
  const float d = h2f(b), mn = h2f(b + 2);
  uint8_t sc = 0, mv = 0;
  scale_min_k4_cpu(ib, b + 4, sc, mv);
  const __m256 vd = _mm256_set1_ps(d * sc);
  const __m256 vm = _mm256_set1_ps(-mn * mv);
  const __m256i raw = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(b + 48 + 32 * (ib >> 1)));
  const __m256i ql = (ib & 1) ? _mm256_and_si256(_mm256_srli_epi16(raw, 4), _mm256_set1_epi8(0x0f))
                              : _mm256_and_si256(raw, _mm256_set1_epi8(0x0f));
  const __m256i qh_raw = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(b + 16));
  const __m256i bit = _mm256_set1_epi8(static_cast<char>(1u << ib));
  const __m256i hi5 = _mm256_and_si256(_mm256_cmpeq_epi8(_mm256_and_si256(qh_raw, bit), bit), _mm256_set1_epi8(16));
  const __m256i q8 = _mm256_or_si256(ql, hi5);
  const __m128i lo = _mm256_castsi256_si128(q8), hi = _mm256_extracti128_si256(q8, 1);
  W32 w;
  w.v[0] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(lo)), vd, vm);
  w.v[1] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_srli_si128(lo, 8))), vd, vm);
  w.v[2] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(hi)), vd, vm);
  w.v[3] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_srli_si128(hi, 8))), vd, vm);
  return w;
}

inline W32 dec_q6k(const uint8_t* b, int ib) {  // 256: ql[128], qh[64], int8 scales[16], fp16 d
  const int n128 = ib >> 2, sub = ib & 3;
  const uint8_t* ql = b + 64 * n128 + ((sub & 1) ? 32 : 0);
  const uint8_t* qh = b + 128 + 32 * n128;
  const int8_t* sc = reinterpret_cast<const int8_t*>(b + 192 + 8 * n128 + 2 * sub);
  const float d = h2f(b + 208);
  const __m256i raw_ql = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(ql));
  const __m256i lo4 = (sub >= 2) ? _mm256_and_si256(_mm256_srli_epi16(raw_ql, 4), _mm256_set1_epi8(0x0f))
                                 : _mm256_and_si256(raw_ql, _mm256_set1_epi8(0x0f));
  const __m256i raw_qh = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(qh));
  __m256i hi2;
  switch (sub) {
    case 0: hi2 = _mm256_and_si256(_mm256_slli_epi16(raw_qh, 4), _mm256_set1_epi8(0x30)); break;
    case 1: hi2 = _mm256_and_si256(_mm256_slli_epi16(raw_qh, 2), _mm256_set1_epi8(0x30)); break;
    case 2: hi2 = _mm256_and_si256(raw_qh, _mm256_set1_epi8(0x30)); break;
    default: hi2 = _mm256_and_si256(_mm256_srli_epi16(raw_qh, 2), _mm256_set1_epi8(0x30)); break;
  }
  const __m256i q8 = _mm256_sub_epi8(_mm256_or_si256(lo4, hi2), _mm256_set1_epi8(32));
  return widen(q8, d * sc[0], d * sc[1]);
}

inline bool has_dec_blk32(uint32_t type) {
  return type == 0 || type == 1 || type == 30 || type == 2 || type == 3 || type == 6 || type == 7 || type == kQ8_0 ||
         type == 9 || type == kIQ4_NL || type == 39 || type == 40 || type == 41 || type == kQ2_0 || type == 54 || type == 55;
}

inline __m256i bit_mask32(uint32_t m) {
  const __m256i shuf = _mm256_setr_epi8(0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1, 2, 2, 2, 2, 2, 2, 2, 2, 3, 3, 3, 3, 3, 3, 3, 3);
  const __m256i sel = _mm256_set1_epi64x(static_cast<long long>(0x8040201008040201ull));
  __m256i x = _mm256_shuffle_epi8(_mm256_set1_epi32(static_cast<int>(m)), shuf);
  return _mm256_cmpeq_epi8(_mm256_and_si256(x, sel), sel);
}

// 32 values of one row at 32-element group gi across all <=128-element block formats.
inline W32 dec_blk32(uint32_t type, const uint8_t* row, int gi) {
  if (type == 0) return load_w32(reinterpret_cast<const float*>(row) + static_cast<size_t>(gi) * 32);
  if (type == 1) {
    const uint8_t* p = row + static_cast<size_t>(gi) * 64;
    W32 w;
    for (int k = 0; k < 4; ++k) w.v[k] = _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(p + 16 * k)));
    return w;
  }
  if (type == 30) {
    const uint8_t* p = row + static_cast<size_t>(gi) * 64;
    W32 w;
    for (int k = 0; k < 4; ++k) {
      const __m128i h = _mm_loadu_si128(reinterpret_cast<const __m128i*>(p + 16 * k));
      w.v[k] = _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(h), 16));
    }
    return w;
  }
  if (type == 2) {  // Q4_0: 18 bytes (fp16 d, 16 nibble bytes)
    const uint8_t* p = row + static_cast<size_t>(gi) * 18;
    const __m256i nib = _mm256_and_si256(_mm256_srlv_epi32(bcast128(p + 2), _mm256_setr_epi32(0, 0, 0, 0, 4, 4, 4, 4)), _mm256_set1_epi8(0x0f));
    const float d = h2f(p);
    return widen(_mm256_sub_epi8(nib, _mm256_set1_epi8(8)), d, d);
  }
  if (type == 3) {  // Q4_1: 20 bytes (fp16 d, fp16 m, 16 nibble bytes)
    const uint8_t* p = row + static_cast<size_t>(gi) * 20;
    const __m256i nib = _mm256_and_si256(_mm256_srlv_epi32(bcast128(p + 4), _mm256_setr_epi32(0, 0, 0, 0, 4, 4, 4, 4)), _mm256_set1_epi8(0x0f));
    const float d = h2f(p), m = h2f(p + 2);
    W32 w = widen(nib, d, d);
    const __m256 vm = _mm256_set1_ps(m);
    for (int k = 0; k < 4; ++k) w.v[k] = _mm256_add_ps(w.v[k], vm);
    return w;
  }
  if (type == 6) {  // Q5_0: 22 bytes (fp16 d, 4B qh, 16B nibbles)
    const uint8_t* p = row + static_cast<size_t>(gi) * 22;
    const __m256i nib = _mm256_and_si256(_mm256_srlv_epi32(bcast128(p + 6), _mm256_setr_epi32(0, 0, 0, 0, 4, 4, 4, 4)), _mm256_set1_epi8(0x0f));
    const __m256i hi = _mm256_and_si256(bit_mask32(rd32(p + 2)), _mm256_set1_epi8(0x10));
    const float d = h2f(p);
    return widen(_mm256_sub_epi8(_mm256_or_si256(nib, hi), _mm256_set1_epi8(16)), d, d);
  }
  if (type == 7) {  // Q5_1: 24 bytes (fp16 d, fp16 m, 4B qh, 16B nibbles)
    const uint8_t* p = row + static_cast<size_t>(gi) * 24;
    const __m256i nib = _mm256_and_si256(_mm256_srlv_epi32(bcast128(p + 8), _mm256_setr_epi32(0, 0, 0, 0, 4, 4, 4, 4)), _mm256_set1_epi8(0x0f));
    const __m256i hi = _mm256_and_si256(bit_mask32(rd32(p + 4)), _mm256_set1_epi8(0x10));
    const float d = h2f(p), m = h2f(p + 2);
    W32 w = widen(_mm256_or_si256(nib, hi), d, d);
    const __m256 vm = _mm256_set1_ps(m);
    for (int k = 0; k < 4; ++k) w.v[k] = _mm256_add_ps(w.v[k], vm);
    return w;
  }
  if (type == kIQ4_NL) {
    const uint8_t* p = row + static_cast<size_t>(gi) * 18;
    const __m256i KV = bcast128(vx::quant::kvalues_iq4nl);
    const __m256i nib = _mm256_and_si256(_mm256_srlv_epi32(bcast128(p + 2), _mm256_setr_epi32(0, 0, 0, 0, 4, 4, 4, 4)), _mm256_set1_epi8(0x0f));
    const float d = h2f(p);
    return widen(_mm256_shuffle_epi8(KV, nib), d, d);
  }
  if (type == kQ8_0) {
    const uint8_t* p = row + static_cast<size_t>(gi) * 34;
    const float d = h2f(p);
    return widen(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(p + 2)), d, d);
  }
  if (type == 9) {  // Q8_1: 36 bytes (fp16 d, fp16 s, 32B int8)
    const uint8_t* p = row + static_cast<size_t>(gi) * 36;
    const float d = h2f(p);
    return widen(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(p + 4)), d, d);
  }
  if (type == 39) {  // MXFP4: 17 bytes (1B UE8M0 + 16B E2M1 nibbles)
    const uint8_t* p = row + static_cast<size_t>(gi) * 17;
    const __m256i KV = bcast128(vx::quant::nvfp::kMxfp4Val2);
    const __m256i nib = _mm256_and_si256(_mm256_srlv_epi32(bcast128(p + 1), _mm256_setr_epi32(0, 0, 0, 0, 4, 4, 4, 4)), _mm256_set1_epi8(0x0f));
    const float d = vx::quant::nvfp::ue8m0_to_f32_half(p[0]);
    return widen(_mm256_shuffle_epi8(KV, nib), d, d);
  }
  if (type == 40) {  // GGML_NVFP4: 64 elems, 36 bytes (4B UE4M3 + 4 x 8B E2M1 nibbles)
    const uint8_t* b = row + static_cast<size_t>(gi / 2) * 36;
    const int half = gi & 1;
    const __m128i q0 = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(b + 4 + 16 * half));
    const __m128i q1 = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(b + 12 + 16 * half));
    const __m128i lo128 = _mm_unpacklo_epi64(q0, _mm_srli_epi16(q0, 4));
    const __m128i hi128 = _mm_unpacklo_epi64(q1, _mm_srli_epi16(q1, 4));
    const __m256i nib = _mm256_and_si256(_mm256_set_m128i(hi128, lo128), _mm256_set1_epi8(0x0f));
    const __m256i KV = bcast128(vx::quant::nvfp::kMxfp4Val2);
    const float d0 = vx::quant::nvfp::ue4m3_to_f32_half(b[2 * half]);
    const float d1 = vx::quant::nvfp::ue4m3_to_f32_half(b[2 * half + 1]);
    return widen(_mm256_shuffle_epi8(KV, nib), d0, d1);
  }
  if (type == 41) {  // Q1_0: 128 elems, 18 bytes (fp16 d + 16B bits; bit ? +d : -d)
    const uint8_t* b = row + static_cast<size_t>(gi / 4) * 18;
    const int qtr = gi & 3;
    const float d = h2f(b);
    return widen(sgn_vec(~rd32(b + 2 + 4 * qtr)), d, d);
  }
  if (type == 54) {  // VX_NVFP4: 18 bytes (2B E4M3 + 16B E2M1 nibbles; code 8 -> -0.0f)
    const uint8_t* p = row + static_cast<size_t>(gi) * 18;
    const __m256i nib = _mm256_and_si256(_mm256_srlv_epi32(bcast128(p + 2), _mm256_setr_epi32(0, 0, 0, 0, 4, 4, 4, 4)), _mm256_set1_epi8(0x0f));
    const __m256 mag8 = _mm256_setr_ps(0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f);
    const __m128i lo = _mm256_castsi256_si128(nib), hi = _mm256_extracti128_si256(nib, 1);
    const float s0 = vx::quant::nvfp::e4m3_to_f32(p[0]);
    const float s1 = vx::quant::nvfp::e4m3_to_f32(p[1]);
    auto dec8 = [&](__m128i c8, float sc) {
      const __m256i idx = _mm256_cvtepu8_epi32(c8);
      const __m256 af = _mm256_permutevar8x32_ps(mag8, _mm256_and_si256(idx, _mm256_set1_epi32(7)));
      const __m256 sf = _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_and_si256(idx, _mm256_set1_epi32(8)), 28));
      return _mm256_mul_ps(_mm256_set1_ps(sc), _mm256_xor_ps(af, sf));
    };
    W32 w;
    w.v[0] = dec8(lo, s0);
    w.v[1] = dec8(_mm_srli_si128(lo, 8), s0);
    w.v[2] = dec8(hi, s1);
    w.v[3] = dec8(_mm_srli_si128(hi, 8), s1);
    return w;
  }
  if (type == 55) {  // VX_NVFP3: 14 bytes (2B E4M3 + 8B L01 + 4B H)
    const uint8_t* p = row + static_cast<size_t>(gi) * 14;
    const float s0 = vx::quant::nvfp::e4m3_to_f32(p[0]) * vx::quant::nvfp::kNvfp3InvScale;
    const float s1 = vx::quant::nvfp::e4m3_to_f32(p[1]) * vx::quant::nvfp::kNvfp3InvScale;
    return widen(unpack_nl3_q32(p + 2, p + 10, bcast128(kVNL3_16)), s0, s1);
  }
  // Q2_0: 64 values per block, code j at byte j / 4 bits 2 * (j % 4); value (code - 1) * d. half 0 = values 0..31.
  const uint8_t* p = row + static_cast<size_t>(gi / 2) * 18;
  const int half = gi & 1;
  const __m128i q8 = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(p + 2 + 8 * half));
  const __m256i b = _mm256_shuffle_epi8(_mm256_broadcastsi128_si256(q8),
                                        _mm256_setr_epi8(0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3, 4, 4, 4, 4, 5, 5, 5, 5, 6, 6, 6, 6, 7, 7, 7, 7));
  const __m256i m3 = _mm256_set1_epi8(3);
  const __m256i f0 = _mm256_and_si256(b, m3), f1 = _mm256_and_si256(_mm256_srli_epi16(b, 2), m3);
  const __m256i f2 = _mm256_and_si256(_mm256_srli_epi16(b, 4), m3), f3 = _mm256_and_si256(_mm256_srli_epi16(b, 6), m3);
  const __m256i pos = _mm256_set1_epi32(0x03020100);
  __m256i v = f0;
  v = _mm256_blendv_epi8(v, f1, _mm256_cmpeq_epi8(pos, _mm256_set1_epi8(1)));
  v = _mm256_blendv_epi8(v, f2, _mm256_cmpeq_epi8(pos, _mm256_set1_epi8(2)));
  v = _mm256_blendv_epi8(v, f3, _mm256_cmpeq_epi8(pos, _mm256_set1_epi8(3)));
  const float d = h2f(p);
  return widen(_mm256_sub_epi8(v, _mm256_set1_epi8(1)), d, d);
}

template <int T, class Acc, class X>
void gu_rows_t(const GuWeights& w, int nn, int ncols, const X* x, int ldx, float* g_out, float* u_out) {
  if (kern::lane::is_nl3(static_cast<int>(w.type))) {
    gu_rows_nl3<T, Acc>(w, nn, ncols, x, ldx, g_out, u_out);
    return;
  }
  if (kern::lane::is_nl4(static_cast<int>(w.type))) {
    gu_rows_nl4<T, Acc>(w, nn, ncols, x, ldx, g_out, u_out);
    return;
  }
  const bool l4 = !w.r4 && kern::lane::is_lane(static_cast<int>(w.type));
  const uint32_t bt = static_cast<uint32_t>(kern::lane::base(static_cast<int>(w.type)));
  const int nsb = ncols / 256;
  const int hb = w.r4 ? r4_header_bytes(bt) : 0;
  const int bb = w.r4 ? 0 : static_cast<int>(ggml_type_info(bt)->block_bytes);
  const size_t sb256_b = (w.r4 || has_dec_blk32(bt)) ? 0 : static_cast<size_t>(*ggml_tensor_bytes(bt, 256));
  uint8_t rbuf[1100];
  alignas(32) float dq[256];
  for (int which = 0; which < 2; ++which) {
    const uint8_t* base = which ? w.up : w.gate;
    const uint8_t* hbase = which ? w.up_hdr : w.gate_hdr;
    float* yo = which ? u_out : g_out;
    for (int n = 0; n < nn; ++n) {
      Acc acc;
      if (w.r4) {
        const uint8_t* crow = base + static_cast<size_t>(n) * ncols / 2;
        const uint8_t* hrow = hbase + static_cast<size_t>(n) * nsb * hb;
        for (int sb = 0; sb < nsb; ++sb)
          for (int ib = 0; ib < 8; ++ib) acc.add(dec_r4(bt, crow + 128 * sb, hrow + hb * sb, hb, ib), x, ldx, sb * 256 + ib * 32);
      } else {
        const uint8_t* row = base + static_cast<size_t>(n) * w.rb;
        if (l4) {
          kern::lane::canonical_row(static_cast<int>(bt), base, n, rbuf);
          row = rbuf;
        } else if (g_pf_gu > 0) {  // one stream: gate rows 0 .. nn-1, then up rows 0 .. nn-1
          const int64_t q = static_cast<int64_t>(n) + g_pf_gu;
          const uint8_t* pr = q < nn ? base + static_cast<size_t>(q) * w.rb
                            : (which == 0 && q - nn < nn ? w.up + static_cast<size_t>(q - nn) * w.rb : nullptr);
          if (pr) pf_bytes(pr, w.rb);
        }
        if (bt == kIQ2_XXS || bt == kIQ2_XS || bt == kIQ3_S || bt == kIQ3_XXS || bt == kIQ2_S || bt == kIQ4_XS ||
            bt == kQ4_K || bt == kQ5_K || bt == kQ6_K) {
          for (int sb = 0; sb < nsb; ++sb) {
            const uint8_t* b = row + static_cast<size_t>(sb) * bb;
            for (int ib = 0; ib < 8; ++ib) {
              W32 wv;
              switch (bt) {
                case kIQ2_XXS: wv = dec_iq2xxs(b, ib); break;
                case kIQ2_XS: wv = dec_iq2xs(b, ib); break;
                case kIQ3_S: wv = dec_iq3s(b, ib); break;
                case kIQ3_XXS: wv = dec_iq3xxs(b, ib); break;
                case kIQ2_S: wv = dec_iq2s(b, ib); break;
                case kQ4_K: wv = dec_q4k(b, ib); break;
                case kQ5_K: wv = dec_q5k(b, ib); break;
                case kQ6_K: wv = dec_q6k(b, ib); break;
                default: wv = dec_iq4xs(b, ib); break;
              }
              acc.add(wv, x, ldx, sb * 256 + ib * 32);
            }
          }
        } else if (has_dec_blk32(bt)) {
          const int ng = ncols / 32;
          for (int gi = 0; gi < ng; ++gi) acc.add(dec_blk32(bt, row, gi), x, ldx, 32 * gi);
        } else {
          for (int sb = 0; sb < nsb; ++sb) {
            quant::dequant_row(bt, row + static_cast<size_t>(sb) * sb256_b, dq, 256);
            for (int ib = 0; ib < 8; ++ib) acc.add(load_w32(dq + 32 * ib), x, ldx, sb * 256 + ib * 32);
          }
        }
      }
      acc.store(yo + n, kChunk);
    }
  }
}

// T = 1 fp32 gate/up (the lane's default case) in a dedicated out-of-line function: when inlined into gu_avx2 next to
// the 11 other (T, accumulation) instantiations, register pressure degrades inner-loop code generation. Same source
// and identical per-value instruction sequence (bit-identical).
#if defined(_MSC_VER)
__declspec(noinline)
#else
__attribute__((noinline))
#endif
void gu_rows_f32_t1(const GuWeights& w, int nn, int ncols, const float* x, int ldx, float* g, float* u) {
  gu_rows_t<1, RowAcc<1>>(w, nn, ncols, x, ldx, g, u);
}

void gu_avx2(const GuWeights& w, int nn, int ncols, const float* x, int ldx, int T, float* h, int ldh, Accum accm) {
  alignas(32) float g[4 * kChunk], u[4 * kChunk];
  thread_local std::vector<double> xd;
  for (int t0 = 0; t0 < T; t0 += 4) {
    const int tn = T - t0 < 4 ? T - t0 : 4;
    const float* xt = x + static_cast<size_t>(t0) * ldx;
    if (accm == Accum::F64) {
      xd.resize(static_cast<size_t>(tn) * ncols);
      for (int t = 0; t < tn; ++t)
        for (int i = 0; i < ncols; ++i) xd[static_cast<size_t>(t) * ncols + i] = xt[static_cast<size_t>(t) * ldx + i];
    }
    for (int n0 = 0; n0 < nn; n0 += kChunk) {
      const int m = nn - n0 < kChunk ? nn - n0 : kChunk;
      GuWeights ws = w;
      if (w.r4) {
        const int hb = r4_header_bytes(w.type);
        ws.gate = w.gate + static_cast<size_t>(n0) * ncols / 2;
        ws.up = w.up + static_cast<size_t>(n0) * ncols / 2;
        ws.gate_hdr = w.gate_hdr + static_cast<size_t>(n0) * ncols / 256 * hb;
        ws.up_hdr = w.up_hdr + static_cast<size_t>(n0) * ncols / 256 * hb;
      } else if (kern::lane::is_nl3(static_cast<int>(w.type)) || kern::lane::is_nl4(static_cast<int>(w.type))) {
        ws.gate_mat = w.gate_mat ? w.gate_mat : w.gate;
        ws.up_mat = w.up_mat ? w.up_mat : w.up;
        ws.row0 = w.row0 + n0;
      } else {
        ws.gate = w.gate + static_cast<size_t>(n0) * w.rb;
        ws.up = w.up + static_cast<size_t>(n0) * w.rb;
      }
      if (accm == Accum::F64) {
        const double* x0 = xd.data();
        switch (tn) {
          case 1: gu_rows_t<1, RowAccD<1>>(ws, m, ncols, x0, ncols, g, u); break;
          case 2: gu_rows_t<2, RowAccD<2>>(ws, m, ncols, x0, ncols, g, u); break;
          case 3: gu_rows_t<3, RowAccD<3>>(ws, m, ncols, x0, ncols, g, u); break;
          default: gu_rows_t<4, RowAccD<4>>(ws, m, ncols, x0, ncols, g, u); break;
        }
      } else if (accm == Accum::F32D) {
        switch (tn) {
          case 1: gu_rows_t<1, RowAccFD<1>>(ws, m, ncols, xt, ldx, g, u); break;
          case 2: gu_rows_t<2, RowAccFD<2>>(ws, m, ncols, xt, ldx, g, u); break;
          case 3: gu_rows_t<3, RowAccFD<3>>(ws, m, ncols, xt, ldx, g, u); break;
          default: gu_rows_t<4, RowAccFD<4>>(ws, m, ncols, xt, ldx, g, u); break;
        }
      } else {
        switch (tn) {
          case 1: g_gu_ni ? gu_rows_f32_t1(ws, m, ncols, xt, ldx, g, u) : gu_rows_t<1, RowAcc<1>>(ws, m, ncols, xt, ldx, g, u); break;
          case 2: gu_rows_t<2, RowAcc<2>>(ws, m, ncols, xt, ldx, g, u); break;
          case 3: gu_rows_t<3, RowAcc<3>>(ws, m, ncols, xt, ldx, g, u); break;
          default: gu_rows_t<4, RowAcc<4>>(ws, m, ncols, xt, ldx, g, u); break;
        }
      }
      for (int t = 0; t < tn; ++t)
        for (int n = 0; n < m; ++n) h[static_cast<size_t>(t0 + t) * ldh + n0 + n] = silu(g[t * kChunk + n]) * u[t * kChunk + n];
    }
  }
}

// Down rows: 8 rows at a time, each row's nn values decoded once (exact) and dotted with T <= 4 rows of h; one FMA chain
// per (row, t) in column order, then an 8-row transposed reduction (fixed order).
inline __m256 reduce8(const __m256* v) {
  const __m256 t0 = _mm256_hadd_ps(v[0], v[1]), t1 = _mm256_hadd_ps(v[2], v[3]);
  const __m256 t2 = _mm256_hadd_ps(v[4], v[5]), t3 = _mm256_hadd_ps(v[6], v[7]);
  const __m256 u0 = _mm256_hadd_ps(t0, t1), u1 = _mm256_hadd_ps(t2, t3);
  return _mm256_add_ps(_mm256_permute2f128_ps(u0, u1, 0x20), _mm256_permute2f128_ps(u0, u1, 0x31));
}

template <int T>
void down_rows_t(uint32_t type, const uint8_t* down, size_t rb, int nrows, int nn, const float* h, int ldh, double* out, int ldo) {
  const int ng = nn / 32;  // 32-value groups per row (2 for a 64-neuron chunk)
  const bool blk32 = has_dec_blk32(type);
  const auto info = ggml_type_info(type);
  const size_t seg = info ? static_cast<size_t>(nn / static_cast<int>(info->block_elems)) * info->block_bytes : 0;
  alignas(32) float dq_stack[256];
  thread_local std::vector<float> dq_vec;
  float* dq_row = nn <= 256 ? dq_stack : (dq_vec.resize(static_cast<size_t>(nn)), dq_vec.data());
  bool gskip[8] = {};       // shared weight decode can be skipped only if every row skips the group
  bool rskip[T][8] = {};    // P2 arithmetic decision is per row: companions must not change this row's target
  if (g_p2_thr > 0.f)
    for (int gi = 0; gi < ng && gi < 8; ++gi) {
      bool all = true;
      for (int t = 0; t < T; ++t) {
        float mx = 0.f;
        for (int q = 0; q < 32; ++q) mx = std::fmax(mx, std::fabs(h[static_cast<size_t>(t) * ldh + 32 * gi + q]));
        rskip[t][gi] = mx < g_p2_thr;
        all &= rskip[t][gi];
      }
      gskip[gi] = all;
    }
  for (int i0 = 0; i0 < nrows; i0 += 8) {
    __m256 acc[T][8];
    for (int t = 0; t < T; ++t)
      for (int r = 0; r < 8; ++r) acc[t][r] = _mm256_setzero_ps();
    const int nr = nrows - i0 < 8 ? nrows - i0 : 8;
    if (g_pf_down > 0 && seg > 0) {  // the column slice of the rows g_pf_down ahead
      const int64_t r0 = static_cast<int64_t>(i0) + g_pf_down;
      const int64_t r1 = std::min<int64_t>(r0 + 8, nrows);
      for (int64_t r = r0; r < r1; ++r) pf_bytes(down + static_cast<size_t>(r) * rb, seg);
    }
    for (int r = 0; r < nr; ++r) {
      const uint8_t* row = down + static_cast<size_t>(i0 + r) * rb;
      if (!blk32) quant::dequant_row(type, row, dq_row, nn);
      for (int gi = 0; gi < ng; ++gi) {
        if (gi < 8 && gskip[gi]) continue;
        const W32 w = blk32 ? dec_blk32(type, row, gi) : load_w32(dq_row + 32 * gi);
        for (int t = 0; t < T; ++t) {
          if (gi < 8 && rskip[t][gi]) continue;
          const float* ht = h + static_cast<size_t>(t) * ldh + 32 * gi;
          __m256 a = acc[t][r];
          a = _mm256_fmadd_ps(w.v[0], _mm256_loadu_ps(ht), a);
          a = _mm256_fmadd_ps(w.v[1], _mm256_loadu_ps(ht + 8), a);
          a = _mm256_fmadd_ps(w.v[2], _mm256_loadu_ps(ht + 16), a);
          a = _mm256_fmadd_ps(w.v[3], _mm256_loadu_ps(ht + 24), a);
          acc[t][r] = a;
        }
      }
    }
    for (int t = 0; t < T; ++t) {
      alignas(32) float s[8];
      _mm256_store_ps(s, reduce8(acc[t]));
      for (int r = 0; r < nr; ++r) out[static_cast<size_t>(t) * ldo + i0 + r] = s[r];
    }
  }
}

// Double accumulation of down rows: each row's nn exact weights widen to doubles once; two accumulators per (row, t),
// column order, then (a0 + a1) and the four lanes - one fixed order for every T.
template <int T>
void down_rows_d(uint32_t type, const uint8_t* down, size_t rb, int nrows, int nn, const double* hd, int ldh, double* out, int ldo) {
  const int ng = nn / 32;
  const bool blk32 = has_dec_blk32(type);
  alignas(32) float dq_stack[256];
  thread_local std::vector<float> dq_vec;
  float* dq_row = nn <= 256 ? dq_stack : (dq_vec.resize(static_cast<size_t>(nn)), dq_vec.data());
  for (int i = 0; i < nrows; ++i) {
    const uint8_t* row = down + static_cast<size_t>(i) * rb;
    if (!blk32) quant::dequant_row(type, row, dq_row, nn);
    __m256d a0[T], a1[T];
    for (int t = 0; t < T; ++t) a0[t] = a1[t] = _mm256_setzero_pd();
    for (int gi = 0; gi < ng; ++gi) {
      const W32 w = blk32 ? dec_blk32(type, row, gi) : load_w32(dq_row + 32 * gi);
      for (int k = 0; k < 4; ++k) {
        const __m256d lo = _mm256_cvtps_pd(_mm256_castps256_ps128(w.v[k]));
        const __m256d hi = _mm256_cvtps_pd(_mm256_extractf128_ps(w.v[k], 1));
        for (int t = 0; t < T; ++t) {
          const double* ht = hd + static_cast<size_t>(t) * ldh + 32 * gi + 8 * k;
          a0[t] = _mm256_fmadd_pd(lo, _mm256_loadu_pd(ht), a0[t]);
          a1[t] = _mm256_fmadd_pd(hi, _mm256_loadu_pd(ht + 4), a1[t]);
        }
      }
    }
    for (int t = 0; t < T; ++t) out[static_cast<size_t>(t) * ldo + i] = hsum4d(_mm256_add_pd(a0[t], a1[t]));
  }
}

// Accum::F32D down rows: each 32-value group of a row summed in fp32 (two chains), the 8 lanes widened and added in
// double; then (a0 + a1) and the lanes.
template <int T>
void down_rows_fd(uint32_t type, const uint8_t* down, size_t rb, int nrows, int nn, const float* h, int ldh, double* out, int ldo) {
  const int ng = nn / 32;
  const bool blk32 = has_dec_blk32(type);
  alignas(32) float dq_stack[256];
  thread_local std::vector<float> dq_vec;
  float* dq_row = nn <= 256 ? dq_stack : (dq_vec.resize(static_cast<size_t>(nn)), dq_vec.data());
  for (int i = 0; i < nrows; ++i) {
    const uint8_t* row = down + static_cast<size_t>(i) * rb;
    if (!blk32) quant::dequant_row(type, row, dq_row, nn);
    __m256d a0[T], a1[T];
    for (int t = 0; t < T; ++t) a0[t] = a1[t] = _mm256_setzero_pd();
    for (int gi = 0; gi < ng; ++gi) {
      const W32 w = blk32 ? dec_blk32(type, row, gi) : load_w32(dq_row + 32 * gi);
      for (int t = 0; t < T; ++t) {
        const float* ht = h + static_cast<size_t>(t) * ldh + 32 * gi;
        __m256 a = _mm256_mul_ps(w.v[0], _mm256_loadu_ps(ht));
        __m256 b = _mm256_mul_ps(w.v[1], _mm256_loadu_ps(ht + 8));
        a = _mm256_fmadd_ps(w.v[2], _mm256_loadu_ps(ht + 16), a);
        b = _mm256_fmadd_ps(w.v[3], _mm256_loadu_ps(ht + 24), b);
        const __m256 s = _mm256_add_ps(a, b);
        a0[t] = _mm256_add_pd(a0[t], _mm256_cvtps_pd(_mm256_castps256_ps128(s)));
        a1[t] = _mm256_add_pd(a1[t], _mm256_cvtps_pd(_mm256_extractf128_ps(s, 1)));
      }
    }
    for (int t = 0; t < T; ++t) out[static_cast<size_t>(t) * ldo + i] = hsum4d(_mm256_add_pd(a0[t], a1[t]));
  }
}

void down_avx2(uint32_t type, const uint8_t* down, size_t rb, int nrows, int nn, const float* h, int ldh, int T, double* out, int ldo,
               Accum accm) {
  thread_local std::vector<double> hd;
  for (int t0 = 0; t0 < T; t0 += 4) {
    const int tn = T - t0 < 4 ? T - t0 : 4;
    const float* ht = h + static_cast<size_t>(t0) * ldh;
    double* ot = out + static_cast<size_t>(t0) * ldo;
    if (accm == Accum::F64) {
      hd.resize(static_cast<size_t>(tn) * nn);
      for (int t = 0; t < tn; ++t)
        for (int n = 0; n < nn; ++n) hd[static_cast<size_t>(t) * nn + n] = ht[static_cast<size_t>(t) * ldh + n];
      switch (tn) {
        case 1: down_rows_d<1>(type, down, rb, nrows, nn, hd.data(), nn, ot, ldo); break;
        case 2: down_rows_d<2>(type, down, rb, nrows, nn, hd.data(), nn, ot, ldo); break;
        case 3: down_rows_d<3>(type, down, rb, nrows, nn, hd.data(), nn, ot, ldo); break;
        default: down_rows_d<4>(type, down, rb, nrows, nn, hd.data(), nn, ot, ldo); break;
      }
      continue;
    }
    if (accm == Accum::F32D) {
      switch (tn) {
        case 1: down_rows_fd<1>(type, down, rb, nrows, nn, ht, ldh, ot, ldo); break;
        case 2: down_rows_fd<2>(type, down, rb, nrows, nn, ht, ldh, ot, ldo); break;
        case 3: down_rows_fd<3>(type, down, rb, nrows, nn, ht, ldh, ot, ldo); break;
        default: down_rows_fd<4>(type, down, rb, nrows, nn, ht, ldh, ot, ldo); break;
      }
      continue;
    }
    switch (tn) {
      case 1: down_rows_t<1>(type, down, rb, nrows, nn, ht, ldh, ot, ldo); break;
      case 2: down_rows_t<2>(type, down, rb, nrows, nn, ht, ldh, ot, ldo); break;
      case 3: down_rows_t<3>(type, down, rb, nrows, nn, ht, ldh, ot, ldo); break;
      default: down_rows_t<4>(type, down, rb, nrows, nn, ht, ldh, ot, ldo); break;
    }
  }
}

// Rotated-activation full 8-wide AVX2/FMA/F16C kernels for all 6 FITQ formats (types 58-63, 128-element superblocks).
// Uses R_128^T R_128 = I_128: rotate activation rows once per chunk instead of running scalar FWHT128 on every
// weight block (~12-40x faster on CPU expert lane), while preserving strict T=1 vs T=N bit invariance.
void fitq_prepare_x_avx2(const float* x, int ldx, int T, int ncols, float* x_rot, float* x_sum) {
  const int nb = ncols / 128;
  for (int r = 0; r < T; ++r) {
    const float* xt = x + static_cast<size_t>(r) * ldx;
    float* xr = x_rot + static_cast<size_t>(r) * ncols;
    float* xs = x_sum + static_cast<size_t>(r) * nb;
    for (int b = 0; b < nb; ++b) {
      float tmp[128];
      std::memcpy(tmp, xt + static_cast<size_t>(b) * 128, sizeof(tmp));
      quant::fitq::rot128_fwd(tmp);
      float* blk = xr + static_cast<size_t>(b) * 128;
      std::memcpy(blk, tmp, sizeof(tmp));
      __m256 s0 = _mm256_setzero_ps(), s1 = _mm256_setzero_ps();
      for (int i = 0; i < 128; i += 16) {
        s0 = _mm256_add_ps(s0, _mm256_loadu_ps(tmp + i));
        s1 = _mm256_add_ps(s1, _mm256_loadu_ps(tmp + i + 8));
      }
      xs[b] = hsum8(_mm256_add_ps(s0, s1));
    }
  }
}

// Decode one 128-element FITQ block into 4 x __m256i of exact signed int8 values (q - Tr::kBiasInt).
// Exhaustively verified exact in int8_t across all 6 formats:
//   T2/T2P5/T3: q in [0..255], bias 128 -> [-128..+127] (mod-256 sub_epi8 exact)
//   T3P5:       q in [0..42],  bias  21 -> [-21..+21]
//   T4:         q in [0..57],  bias  28 -> [-28..+29]
//   T5:         q in [0..229], bias 114 -> [-114..+115]
template <int TYPE>
inline void fitq_decode_blk_i8_avx2(const uint8_t* blk, __m256i (&qs)[4]) {
  using Tr = quant::fitq::Traits<TYPE>;
  const __m256i v_bias8 = _mm256_set1_epi8(static_cast<char>(Tr::kBiasInt));
  const __m256i vK_syav = _mm256_setr_epi32(
      static_cast<int>(0x229C08B7u), static_cast<int>(0x1721C301u), static_cast<int>(0x1CBE79B1u), static_cast<int>(0xEF93FDEDu),
      static_cast<int>(0x229C08B7u), static_cast<int>(0x1721C301u), static_cast<int>(0x1CBE79B1u), static_cast<int>(0xEF93FDEDu));
  const __m256i vK0 = _mm256_setr_epi32(
      static_cast<int>(0xA4B0A0D3u), static_cast<int>(0x56A38BFBu), static_cast<int>(0x67BC822Du), static_cast<int>(0xED744423u),
      static_cast<int>(0xA4B0A0D3u), static_cast<int>(0x56A38BFBu), static_cast<int>(0x67BC822Du), static_cast<int>(0xED744423u));
  const __m256i vK1 = _mm256_setr_epi32(
      static_cast<int>(0xCA260199u), static_cast<int>(0xE0A3BAE7u), static_cast<int>(0x30541CA5u), static_cast<int>(0x6764AA37u),
      static_cast<int>(0xCA260199u), static_cast<int>(0xE0A3BAE7u), static_cast<int>(0x30541CA5u), static_cast<int>(0x6764AA37u));
  const __m256i v87 = _mm256_set1_epi32(static_cast<int>(0x87878787u));
  const __m256i v0F = _mm256_set1_epi32(0x0F0F0F0F);
  const __m256i v03 = _mm256_set1_epi32(0x03030303);
  const __m256i vsh_f2 = _mm256_setr_epi32(0, 2, 4, 6, 0, 2, 4, 6);
  (void)vK_syav; (void)vK0; (void)vK1; (void)v87; (void)v0F; (void)v03; (void)vsh_f2;

  if constexpr (TYPE == quant::fitq::kFITQ_T2 || TYPE == quant::fitq::kFITQ_T4 || TYPE == quant::fitq::kFITQ_T5) {
    const __m256i vsh_l = _mm256_setr_epi32(8, 16, 24, 0, 8, 16, 24, 0);
    const __m256i vsh_r = _mm256_setr_epi32(24, 16, 8, 32, 24, 16, 8, 32);
    const __m256i idx_wi[4] = {
        _mm256_setr_epi32(7, 7, 7, 0, 0, 0, 0, 1),
        _mm256_setr_epi32(1, 1, 1, 2, 2, 2, 2, 3),
        _mm256_setr_epi32(3, 3, 3, 4, 4, 4, 4, 5),
        _mm256_setr_epi32(5, 5, 5, 6, 6, 6, 6, 7),
    };
    const __m256i idx_wn[4] = {
        _mm256_setr_epi32(0, 0, 0, 1, 1, 1, 1, 2),
        _mm256_setr_epi32(2, 2, 2, 3, 3, 3, 3, 4),
        _mm256_setr_epi32(4, 4, 4, 5, 5, 5, 5, 6),
        _mm256_setr_epi32(6, 6, 6, 7, 7, 7, 7, 0),
    };
    const __m256i vw = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(blk + 2));
    for (int j = 0; j < 4; ++j) {
      const __m256i vx_hi = _mm256_permutevar8x32_epi32(vw, idx_wi[j]);
      const __m256i vx_lo = _mm256_permutevar8x32_epi32(vw, idx_wn[j]);
      const __m256i vx = _mm256_or_si256(_mm256_sllv_epi32(vx_hi, vsh_l), _mm256_srlv_epi32(vx_lo, vsh_r));
      __m256i vq;
      if constexpr (TYPE == quant::fitq::kFITQ_T2) {
        const __m256i vr1 = _mm256_mullo_epi32(vx, vK_syav);
        const __m256i vm = _mm256_and_si256(vr1, v87);
        vq = _mm256_add_epi32(_mm256_add_epi32(_mm256_slli_epi32(vm, 4), vm), vr1);
      } else {
        const __m256i vA = _mm256_mullo_epi32(vx, vK0);
        const __m256i vB = _mm256_mullo_epi32(vx, vK1);
        const __m256i vAh = _mm256_and_si256(_mm256_srli_epi32(vA, 4), v0F);
        const __m256i v15 = _mm256_sub_epi32(_mm256_slli_epi32(vAh, 4), vAh);
        const __m256i vcv = _mm256_add_epi32(_mm256_sub_epi32(vA, v15), _mm256_and_si256(vB, v0F));
        if constexpr (TYPE == quant::fitq::kFITQ_T4) {
          const int wf0 = static_cast<int>(rd32(blk + 34 + 8 * j));
          const int wf1 = static_cast<int>(rd32(blk + 34 + 8 * j + 4));
          const __m256i vwf = _mm256_setr_epi32(wf0, wf0, wf0, wf0, wf1, wf1, wf1, wf1);
          const __m256i vfv = _mm256_and_si256(_mm256_srlv_epi32(vwf, vsh_f2), v03);
          vq = _mm256_add_epi32(vcv, _mm256_slli_epi32(vfv, 2));
        } else {
          const uint32_t u0 = rd32(blk + 34 + 12 * j);
          const uint32_t u1 = rd32(blk + 34 + 12 * j + 4);
          const uint32_t u2 = rd32(blk + 34 + 12 * j + 8);
          const __m256i vfv = _mm256_setr_epi32(
              static_cast<int>(u0 & 0x07070707u),
              static_cast<int>((u0 >> 3) & 0x07070707u),
              static_cast<int>(u1 & 0x07070707u),
              static_cast<int>((u1 >> 3) & 0x07070707u),
              static_cast<int>(u2 & 0x07070707u),
              static_cast<int>((u2 >> 3) & 0x07070707u),
              static_cast<int>(((u0 >> 6) & 0x03030303u) | ((u1 >> 4) & 0x04040404u)),
              static_cast<int>(((u1 >> 7) & 0x01010101u) | ((u2 >> 5) & 0x06060606u)));
          const __m256i v7 = _mm256_sub_epi32(_mm256_slli_epi32(vfv, 3), vfv);
          vq = _mm256_add_epi32(_mm256_slli_epi32(vcv, 2), v7);
        }
      }
      qs[j] = _mm256_sub_epi8(vq, v_bias8);
    }
  } else if constexpr (TYPE == quant::fitq::kFITQ_T3P5) {
    // 6 coarse words (192 bits) fit in one __m256i (blk+2..33 inside 58B block); 8 fine words at blk+26..57.
    const __m256i vsh_l[2] = {
        _mm256_setr_epi32(14, 20, 26, 0, 6, 12, 18, 24),
        _mm256_setr_epi32(30, 4, 10, 16, 22, 28, 2, 8),
    };
    const __m256i vsh_r[2] = {
        _mm256_setr_epi32(18, 12, 6, 32, 26, 20, 14, 8),
        _mm256_setr_epi32(2, 28, 22, 16, 10, 4, 30, 24),
    };
    const __m256i idx_wi[4] = {
        _mm256_setr_epi32(5, 5, 5, 0, 0, 0, 0, 0),
        _mm256_setr_epi32(0, 1, 1, 1, 1, 1, 2, 2),
        _mm256_setr_epi32(2, 2, 2, 3, 3, 3, 3, 3),
        _mm256_setr_epi32(3, 4, 4, 4, 4, 4, 5, 5),
    };
    const __m256i idx_wn[4] = {
        _mm256_setr_epi32(0, 0, 0, 1, 1, 1, 1, 1),
        _mm256_setr_epi32(1, 2, 2, 2, 2, 2, 3, 3),
        _mm256_setr_epi32(3, 3, 3, 4, 4, 4, 4, 4),
        _mm256_setr_epi32(4, 5, 5, 5, 5, 5, 0, 0),
    };
    const __m256i vw = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(blk + 2));
    for (int j = 0; j < 4; ++j) {
      const __m256i vx_hi = _mm256_permutevar8x32_epi32(vw, idx_wi[j]);
      const __m256i vx_lo = _mm256_permutevar8x32_epi32(vw, idx_wn[j]);
      const __m256i vxtop = _mm256_or_si256(_mm256_sllv_epi32(vx_hi, vsh_l[j & 1]),
                                            _mm256_srlv_epi32(vx_lo, vsh_r[j & 1]));
      const __m256i vx = _mm256_srli_epi32(vxtop, 8);
      const __m256i vA = _mm256_mullo_epi32(vx, vK0);
      const __m256i vAh = _mm256_and_si256(_mm256_srli_epi32(vA, 4), v0F);
      const __m256i v15 = _mm256_sub_epi32(_mm256_slli_epi32(vAh, 4), vAh);
      const __m256i vcv = _mm256_sub_epi32(vA, v15);
      const int wf0 = static_cast<int>(rd32(blk + 26 + 8 * j));
      const int wf1 = static_cast<int>(rd32(blk + 26 + 8 * j + 4));
      const __m256i vwf = _mm256_setr_epi32(wf0, wf0, wf0, wf0, wf1, wf1, wf1, wf1);
      const __m256i vfv = _mm256_and_si256(_mm256_srlv_epi32(vwf, vsh_f2), v03);
      qs[j] = _mm256_sub_epi8(_mm256_add_epi32(vcv, _mm256_slli_epi32(vfv, 2)), v_bias8);
    }
  } else if constexpr (TYPE == quant::fitq::kFITQ_T2P5) {
    // 10 words: vw0 = w[0..7] (blk+2..33), vw1 = w[2..9] (blk+10..41), both strictly inside 42B block.
    const __m256i vsh_l0 = _mm256_setr_epi32(10, 20, 30, 8, 18, 28, 6, 16);
    const __m256i vsh_r0 = _mm256_setr_epi32(22, 12, 2, 24, 14, 4, 26, 16);
    const __m256i vsh_l1 = _mm256_setr_epi32(26, 4, 14, 24, 2, 12, 22, 0);
    const __m256i vsh_r1 = _mm256_setr_epi32(6, 28, 18, 8, 30, 20, 10, 32);
    const __m256i vw0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(blk + 2));
    const __m256i vw1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(blk + 10));
    auto syav = [&](const __m256i vx_hi, const __m256i vx_lo, const __m256i sl, const __m256i sr) -> __m256i {
      const __m256i vx = _mm256_or_si256(_mm256_sllv_epi32(vx_hi, sl), _mm256_srlv_epi32(vx_lo, sr));
      const __m256i vr1 = _mm256_mullo_epi32(vx, vK_syav);
      const __m256i vm = _mm256_and_si256(vr1, v87);
      const __m256i vq = _mm256_add_epi32(_mm256_add_epi32(_mm256_slli_epi32(vm, 4), vm), vr1);
      return _mm256_sub_epi8(vq, v_bias8);
    };
    qs[0] = syav(_mm256_blend_epi32(_mm256_permutevar8x32_epi32(vw0, _mm256_setr_epi32(0, 0, 0, 0, 0, 0, 1, 1)),
                                    _mm256_permutevar8x32_epi32(vw1, _mm256_setr_epi32(7, 7, 7, 0, 0, 0, 0, 0)), 0x07),
                 _mm256_permutevar8x32_epi32(vw0, _mm256_setr_epi32(0, 0, 0, 1, 1, 1, 2, 2)), vsh_l0, vsh_r0);
    qs[1] = syav(_mm256_permutevar8x32_epi32(vw0, _mm256_setr_epi32(1, 2, 2, 2, 3, 3, 3, 4)),
                 _mm256_permutevar8x32_epi32(vw0, _mm256_setr_epi32(2, 3, 3, 3, 4, 4, 4, 5)), vsh_l1, vsh_r1);
    qs[2] = syav(_mm256_permutevar8x32_epi32(vw0, _mm256_setr_epi32(4, 4, 4, 5, 5, 5, 6, 6)),
                 _mm256_permutevar8x32_epi32(vw0, _mm256_setr_epi32(5, 5, 5, 6, 6, 6, 7, 7)), vsh_l0, vsh_r0);
    qs[3] = syav(_mm256_blend_epi32(_mm256_permutevar8x32_epi32(vw0, _mm256_setr_epi32(6, 7, 7, 7, 0, 0, 0, 0)),
                                    _mm256_permutevar8x32_epi32(vw1, _mm256_setr_epi32(0, 0, 0, 0, 6, 6, 6, 7)), 0xF0),
                 _mm256_blend_epi32(_mm256_permutevar8x32_epi32(vw0, _mm256_setr_epi32(7, 0, 0, 0, 0, 0, 0, 0)),
                                    _mm256_permutevar8x32_epi32(vw1, _mm256_setr_epi32(0, 6, 6, 6, 7, 7, 7, 0)), 0x7E),
                 vsh_l1, vsh_r1);
  } else {
    // FITQ_T3: 12 words: vw0 = w[0..7] (blk+2..33), vw1 = w[4..11] (blk+18..49), both strictly inside 50B block.
    const __m256i vsh_l = _mm256_setr_epi32(12, 24, 4, 16, 28, 8, 20, 0);
    const __m256i vsh_r = _mm256_setr_epi32(20, 8, 28, 16, 4, 24, 12, 32);
    const __m256i vw0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(blk + 2));
    const __m256i vw1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(blk + 18));
    auto syav = [&](const __m256i vx_hi, const __m256i vx_lo) -> __m256i {
      const __m256i vx = _mm256_or_si256(_mm256_sllv_epi32(vx_hi, vsh_l), _mm256_srlv_epi32(vx_lo, vsh_r));
      const __m256i vr1 = _mm256_mullo_epi32(vx, vK_syav);
      const __m256i vm = _mm256_and_si256(vr1, v87);
      const __m256i vq = _mm256_add_epi32(_mm256_add_epi32(_mm256_slli_epi32(vm, 4), vm), vr1);
      return _mm256_sub_epi8(vq, v_bias8);
    };
    qs[0] = syav(_mm256_blend_epi32(_mm256_permutevar8x32_epi32(vw0, _mm256_setr_epi32(0, 0, 0, 0, 0, 1, 1, 2)),
                                    _mm256_permutevar8x32_epi32(vw1, _mm256_setr_epi32(7, 7, 0, 0, 0, 0, 0, 0)), 0x03),
                 _mm256_permutevar8x32_epi32(vw0, _mm256_setr_epi32(0, 0, 1, 1, 1, 2, 2, 3)));
    qs[1] = syav(_mm256_permutevar8x32_epi32(vw0, _mm256_setr_epi32(2, 2, 3, 3, 3, 4, 4, 5)),
                 _mm256_permutevar8x32_epi32(vw0, _mm256_setr_epi32(3, 3, 4, 4, 4, 5, 5, 6)));
    qs[2] = syav(_mm256_blend_epi32(_mm256_permutevar8x32_epi32(vw0, _mm256_setr_epi32(5, 5, 6, 6, 6, 7, 7, 0)),
                                    _mm256_permutevar8x32_epi32(vw1, _mm256_setr_epi32(0, 0, 0, 0, 0, 0, 0, 4)), 0x80),
                 _mm256_blend_epi32(_mm256_permutevar8x32_epi32(vw0, _mm256_setr_epi32(6, 6, 7, 7, 7, 0, 0, 0)),
                                    _mm256_permutevar8x32_epi32(vw1, _mm256_setr_epi32(0, 0, 0, 0, 0, 4, 4, 5)), 0xE0));
    qs[3] = syav(_mm256_permutevar8x32_epi32(vw1, _mm256_setr_epi32(4, 4, 5, 5, 5, 6, 6, 7)),
                 _mm256_blend_epi32(_mm256_permutevar8x32_epi32(vw0, _mm256_setr_epi32(0, 0, 0, 0, 0, 0, 0, 0)),
                                    _mm256_permutevar8x32_epi32(vw1, _mm256_setr_epi32(5, 5, 6, 6, 6, 7, 7, 0)), 0x7F));
  }
}

template <int TYPE, int T, bool F32D>
inline void fitq_dot_row_avx2(const uint8_t* row, int nb, const float* x_rot, int ncols, const float* x_sum, double* out_d) {
  using Tr = quant::fitq::Traits<TYPE>;
  double sum_d[T];
  float sum_f[T];
  for (int r = 0; r < T; ++r) {
    sum_d[r] = 0.0;
    sum_f[r] = 0.0f;
  }
  for (int b = 0; b < nb; ++b) {
    const uint8_t* blk = row + static_cast<size_t>(b) * Tr::kBlockBytes;
    const float d = h2f(blk);
    __m256i qs[4];
    fitq_decode_blk_i8_avx2<TYPE>(blk, qs);
    __m256 a0[T], a1[T];
    for (int r = 0; r < T; ++r) a0[r] = a1[r] = _mm256_setzero_ps();
    for (int j = 0; j < 4; ++j) {
      const __m128i lo = _mm256_castsi256_si128(qs[j]);
      const __m128i hi = _mm256_extracti128_si256(qs[j], 1);
      const __m256 f0 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(lo));
      const __m256 f1 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(lo, 8)));
      const __m256 f2 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(hi));
      const __m256 f3 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(hi, 8)));
      const int xoff = b * 128 + j * 32;
      for (int r = 0; r < T; ++r) {
        const float* xr = x_rot + static_cast<size_t>(r) * ncols + xoff;
        a0[r] = _mm256_fmadd_ps(f0, _mm256_loadu_ps(xr), a0[r]);
        a1[r] = _mm256_fmadd_ps(f1, _mm256_loadu_ps(xr + 8), a1[r]);
        a0[r] = _mm256_fmadd_ps(f2, _mm256_loadu_ps(xr + 16), a0[r]);
        a1[r] = _mm256_fmadd_ps(f3, _mm256_loadu_ps(xr + 24), a1[r]);
      }
    }
    for (int r = 0; r < T; ++r) {
      float dot_b = hsum8(_mm256_add_ps(a0[r], a1[r]));
      if constexpr (Tr::kCentreRem != 0.0f) dot_b -= Tr::kCentreRem * x_sum[static_cast<size_t>(r) * nb + b];
      const float val = d * dot_b;
      if constexpr (F32D) sum_d[r] += static_cast<double>(val);
      else sum_f[r] += val;
    }
  }
  for (int r = 0; r < T; ++r) out_d[r] = F32D ? sum_d[r] : static_cast<double>(sum_f[r]);
}

// Dual-row dot product: shares L1d x_rot loads across 2 rows (gate+up pair or 2 adjacent down rows) and doubles FMA ILP
// while keeping bit-identical summation order to fitq_dot_row_avx2 and strict T=1 vs T=N batch invariance.
template <int TYPE, int T, bool F32D>
inline void fitq_dot_row2_avx2(const uint8_t* row0, const uint8_t* row1, int nb, const float* x_rot, int ncols,
                               const float* x_sum, double* out0, double* out1) {
  using Tr = quant::fitq::Traits<TYPE>;
  double s0d[T], s1d[T];
  float s0f[T], s1f[T];
  for (int r = 0; r < T; ++r) {
    s0d[r] = s1d[r] = 0.0;
    s0f[r] = s1f[r] = 0.0f;
  }
  for (int b = 0; b < nb; ++b) {
    const uint8_t* blk0 = row0 + static_cast<size_t>(b) * Tr::kBlockBytes;
    const uint8_t* blk1 = row1 + static_cast<size_t>(b) * Tr::kBlockBytes;
    const float d0 = h2f(blk0), d1 = h2f(blk1);
    __m256i q0[4], q1[4];
    fitq_decode_blk_i8_avx2<TYPE>(blk0, q0);
    fitq_decode_blk_i8_avx2<TYPE>(blk1, q1);
    __m256 a0[T], a1[T], b0[T], b1[T];
    for (int r = 0; r < T; ++r) {
      a0[r] = a1[r] = _mm256_setzero_ps();
      b0[r] = b1[r] = _mm256_setzero_ps();
    }
    for (int j = 0; j < 4; ++j) {
      const __m128i lo0 = _mm256_castsi256_si128(q0[j]);
      const __m128i hi0 = _mm256_extracti128_si256(q0[j], 1);
      const __m128i lo1 = _mm256_castsi256_si128(q1[j]);
      const __m128i hi1 = _mm256_extracti128_si256(q1[j], 1);
      const __m256 f0 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(lo0));
      const __m256 f1 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(lo0, 8)));
      const __m256 f2 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(hi0));
      const __m256 f3 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(hi0, 8)));
      const __m256 g0 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(lo1));
      const __m256 g1 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(lo1, 8)));
      const __m256 g2 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(hi1));
      const __m256 g3 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(hi1, 8)));
      const int xoff = b * 128 + j * 32;
      for (int r = 0; r < T; ++r) {
        const float* xr = x_rot + static_cast<size_t>(r) * ncols + xoff;
        const __m256 x0 = _mm256_loadu_ps(xr);
        const __m256 x1 = _mm256_loadu_ps(xr + 8);
        const __m256 x2 = _mm256_loadu_ps(xr + 16);
        const __m256 x3 = _mm256_loadu_ps(xr + 24);
        a0[r] = _mm256_fmadd_ps(f0, x0, a0[r]);
        b0[r] = _mm256_fmadd_ps(g0, x0, b0[r]);
        a1[r] = _mm256_fmadd_ps(f1, x1, a1[r]);
        b1[r] = _mm256_fmadd_ps(g1, x1, b1[r]);
        a0[r] = _mm256_fmadd_ps(f2, x2, a0[r]);
        b0[r] = _mm256_fmadd_ps(g2, x2, b0[r]);
        a1[r] = _mm256_fmadd_ps(f3, x3, a1[r]);
        b1[r] = _mm256_fmadd_ps(g3, x3, b1[r]);
      }
    }
    for (int r = 0; r < T; ++r) {
      float dot0 = hsum8(_mm256_add_ps(a0[r], a1[r]));
      float dot1 = hsum8(_mm256_add_ps(b0[r], b1[r]));
      if constexpr (Tr::kCentreRem != 0.0f) {
        const float rem = Tr::kCentreRem * x_sum[static_cast<size_t>(r) * nb + b];
        dot0 -= rem;
        dot1 -= rem;
      }
      const float v0 = d0 * dot0, v1 = d1 * dot1;
      if constexpr (F32D) {
        s0d[r] += static_cast<double>(v0);
        s1d[r] += static_cast<double>(v1);
      } else {
        s0f[r] += v0;
        s1f[r] += v1;
      }
    }
  }
  for (int r = 0; r < T; ++r) {
    out0[r] = F32D ? s0d[r] : static_cast<double>(s0f[r]);
    out1[r] = F32D ? s1d[r] : static_cast<double>(s1f[r]);
  }
}

template <int TYPE, int T, bool F32D>
void gu_fitq_rows_avx2(const GuWeights& w, int nn, int ncols, const float* x_rot, const float* x_sum, float* h, int ldh) {
  const int nb = ncols / 128;
  const int pfa = g_pf_gu > 0 ? g_pf_gu : 2;
  double gv[T], uv[T];
  for (int n = 0; n < nn; ++n) {
    if (n + pfa < nn) {
      pf_bytes(w.gate + static_cast<size_t>(n + pfa) * w.rb, w.rb);
      pf_bytes(w.up + static_cast<size_t>(n + pfa) * w.rb, w.rb);
    }
    fitq_dot_row2_avx2<TYPE, T, F32D>(w.gate + static_cast<size_t>(n) * w.rb, w.up + static_cast<size_t>(n) * w.rb,
                                      nb, x_rot, ncols, x_sum, gv, uv);
    for (int r = 0; r < T; ++r) {
      h[static_cast<size_t>(r) * ldh + n] = silu(static_cast<float>(gv[r])) * static_cast<float>(uv[r]);
    }
  }
}

template <int TYPE, int T, bool F32D>
void down_fitq_rows_avx2(const uint8_t* down, size_t rb, int nrows, int nn, const float* h_rot, const float* h_sum, double* out, int ldo) {
  const int nb = nn / 128;
  const size_t chunk_bytes = static_cast<size_t>(nb) * quant::fitq::Traits<TYPE>::kBlockBytes;
  double dv0[T], dv1[T];
  int i = 0;
  for (; i + 1 < nrows; i += 2) {
    if (g_pf_down > 0 && i + g_pf_down + 1 < nrows) {
      pf_bytes(down + static_cast<size_t>(i + g_pf_down) * rb, chunk_bytes);
      pf_bytes(down + static_cast<size_t>(i + g_pf_down + 1) * rb, chunk_bytes);
    }
    fitq_dot_row2_avx2<TYPE, T, F32D>(down + static_cast<size_t>(i) * rb, down + static_cast<size_t>(i + 1) * rb,
                                      nb, h_rot, nn, h_sum, dv0, dv1);
    for (int r = 0; r < T; ++r) {
      out[static_cast<size_t>(r) * ldo + i] = dv0[r];
      out[static_cast<size_t>(r) * ldo + i + 1] = dv1[r];
    }
  }
  if (i < nrows) {
    fitq_dot_row_avx2<TYPE, T, F32D>(down + static_cast<size_t>(i) * rb, nb, h_rot, nn, h_sum, dv0);
    for (int r = 0; r < T; ++r) out[static_cast<size_t>(r) * ldo + i] = dv0[r];
  }
}

// Per-128-block FWHT-128 rotation + symmetric int8 quantization [-127..+127] matching GPU fitq_hc3 INT8 activations.
// Clamping to [-127..+127] guarantees VPSIGNB(xq, qs) + VPMADDUBSW(abs(qs), sx) is 100% overflow-free for all 6 FITQ formats
// (max pairwise sum = 128*127*2 = 32,512 < 32,767).
void fitq_prepare_x_i8_avx2(const float* x, int ldx, int T, int ncols, int8_t* x_q, float* x_d, float* x_sum) {
  const int nb = ncols / 128;
  const __m256 v_abs_mask = _mm256_castsi256_ps(_mm256_set1_epi32(0x7FFFFFFF));
  const __m256i v_min127 = _mm256_set1_epi8(-127);
  for (int r = 0; r < T; ++r) {
    const float* xt = x + static_cast<size_t>(r) * ldx;
    int8_t* xqr = x_q + static_cast<size_t>(r) * ncols;
    float* xdr = x_d + static_cast<size_t>(r) * nb;
    float* xsr = x_sum + static_cast<size_t>(r) * nb;
    for (int b = 0; b < nb; ++b) {
      float tmp[128];
      std::memcpy(tmp, xt + static_cast<size_t>(b) * 128, sizeof(tmp));
      quant::fitq::rot128_fwd(tmp);
      __m256 s0 = _mm256_setzero_ps(), s1 = _mm256_setzero_ps();
      __m256 m0 = _mm256_setzero_ps(), m1 = _mm256_setzero_ps();
      for (int i = 0; i < 128; i += 16) {
        const __m256 v0 = _mm256_loadu_ps(tmp + i);
        const __m256 v1 = _mm256_loadu_ps(tmp + i + 8);
        s0 = _mm256_add_ps(s0, v0);
        s1 = _mm256_add_ps(s1, v1);
        m0 = _mm256_max_ps(m0, _mm256_and_ps(v0, v_abs_mask));
        m1 = _mm256_max_ps(m1, _mm256_and_ps(v1, v_abs_mask));
      }
      xsr[b] = hsum8(_mm256_add_ps(s0, s1));
      const float amax = hmax8(_mm256_max_ps(m0, m1));
      const float d = amax / 127.0f;
      const float inv = (d > 0.0f) ? (1.0f / d) : 0.0f;
      xdr[b] = d;
      const __m256 v_inv = _mm256_set1_ps(inv);
      int8_t* dst = xqr + static_cast<size_t>(b) * 128;
      for (int j = 0; j < 4; ++j) {
        const float* p = tmp + j * 32;
        const __m256i i0 = _mm256_cvtps_epi32(_mm256_mul_ps(_mm256_loadu_ps(p), v_inv));
        const __m256i i1 = _mm256_cvtps_epi32(_mm256_mul_ps(_mm256_loadu_ps(p + 8), v_inv));
        const __m256i i2 = _mm256_cvtps_epi32(_mm256_mul_ps(_mm256_loadu_ps(p + 16), v_inv));
        const __m256i i3 = _mm256_cvtps_epi32(_mm256_mul_ps(_mm256_loadu_ps(p + 24), v_inv));
        const __m256i p01 = _mm256_permute4x64_epi64(_mm256_packs_epi32(i0, i1), 0xD8);
        const __m256i p23 = _mm256_permute4x64_epi64(_mm256_packs_epi32(i2, i3), 0xD8);
        const __m256i q32 = _mm256_max_epi8(_mm256_permute4x64_epi64(_mm256_packs_epi16(p01, p23), 0xD8), v_min127);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + j * 32), q32);
      }
    }
  }
}

template <int TYPE, int T>
inline void fitq_dot_row_i8_avx2(const uint8_t* row, int nb, const int8_t* x_q, int ncols, const float* x_d,
                                 const float* x_sum, double* out_d) {
  using Tr = quant::fitq::Traits<TYPE>;
  const __m256i v_ones = _mm256_set1_epi16(1);
  float sum_f[T];
  for (int r = 0; r < T; ++r) sum_f[r] = 0.0f;
  for (int b = 0; b < nb; ++b) {
    const uint8_t* blk = row + static_cast<size_t>(b) * Tr::kBlockBytes;
    const float d = h2f(blk);
    __m256i qs[4];
    fitq_decode_blk_i8_avx2<TYPE>(blk, qs);
    __m256i acc[T];
    for (int r = 0; r < T; ++r) acc[r] = _mm256_setzero_si256();
    for (int j = 0; j < 4; ++j) {
      const __m256i aw = _mm256_abs_epi8(qs[j]);
      const int xoff = b * 128 + j * 32;
      for (int r = 0; r < T; ++r) {
        const __m256i xv = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x_q + static_cast<size_t>(r) * ncols + xoff));
        const __m256i sx = _mm256_sign_epi8(xv, qs[j]);
        const __m256i p16 = _mm256_maddubs_epi16(aw, sx);
        acc[r] = _mm256_add_epi32(acc[r], _mm256_madd_epi16(p16, v_ones));
      }
    }
    for (int r = 0; r < T; ++r) {
      float dot_b = static_cast<float>(hsum8_i32(acc[r])) * x_d[static_cast<size_t>(r) * nb + b];
      if constexpr (Tr::kCentreRem != 0.0f) dot_b -= Tr::kCentreRem * x_sum[static_cast<size_t>(r) * nb + b];
      sum_f[r] += d * dot_b;
    }
  }
  for (int r = 0; r < T; ++r) out_d[r] = static_cast<double>(sum_f[r]);
}

template <int TYPE, int T>
inline void fitq_dot_row2_i8_avx2(const uint8_t* row0, const uint8_t* row1, int nb, const int8_t* x_q, int ncols,
                                  const float* x_d, const float* x_sum, double* out0, double* out1) {
  using Tr = quant::fitq::Traits<TYPE>;
  const __m256i v_ones = _mm256_set1_epi16(1);
  float s0f[T], s1f[T];
  for (int r = 0; r < T; ++r) s0f[r] = s1f[r] = 0.0f;
  for (int b = 0; b < nb; ++b) {
    const uint8_t* blk0 = row0 + static_cast<size_t>(b) * Tr::kBlockBytes;
    const uint8_t* blk1 = row1 + static_cast<size_t>(b) * Tr::kBlockBytes;
    const float d0 = h2f(blk0), d1 = h2f(blk1);
    __m256i q0[4], q1[4];
    fitq_decode_blk_i8_avx2<TYPE>(blk0, q0);
    fitq_decode_blk_i8_avx2<TYPE>(blk1, q1);
    __m256i a0[T], a1[T];
    for (int r = 0; r < T; ++r) a0[r] = a1[r] = _mm256_setzero_si256();
    for (int j = 0; j < 4; ++j) {
      const __m256i aw0 = _mm256_abs_epi8(q0[j]);
      const __m256i aw1 = _mm256_abs_epi8(q1[j]);
      const int xoff = b * 128 + j * 32;
      for (int r = 0; r < T; ++r) {
        const __m256i xv = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x_q + static_cast<size_t>(r) * ncols + xoff));
        const __m256i sx0 = _mm256_sign_epi8(xv, q0[j]);
        const __m256i sx1 = _mm256_sign_epi8(xv, q1[j]);
        a0[r] = _mm256_add_epi32(a0[r], _mm256_madd_epi16(_mm256_maddubs_epi16(aw0, sx0), v_ones));
        a1[r] = _mm256_add_epi32(a1[r], _mm256_madd_epi16(_mm256_maddubs_epi16(aw1, sx1), v_ones));
      }
    }
    for (int r = 0; r < T; ++r) {
      const float xd = x_d[static_cast<size_t>(r) * nb + b];
      float dot0 = static_cast<float>(hsum8_i32(a0[r])) * xd;
      float dot1 = static_cast<float>(hsum8_i32(a1[r])) * xd;
      if constexpr (Tr::kCentreRem != 0.0f) {
        const float rem = Tr::kCentreRem * x_sum[static_cast<size_t>(r) * nb + b];
        dot0 -= rem;
        dot1 -= rem;
      }
      s0f[r] += d0 * dot0;
      s1f[r] += d1 * dot1;
    }
  }
  for (int r = 0; r < T; ++r) {
    out0[r] = static_cast<double>(s0f[r]);
    out1[r] = static_cast<double>(s1f[r]);
  }
}

template <int TYPE, int T>
void gu_fitq_rows_i8_avx2(const GuWeights& w, int nn, int ncols, const int8_t* x_q, const float* x_d,
                          const float* x_sum, float* h, int ldh) {
  const int nb = ncols / 128;
  const int pfa = g_pf_gu > 0 ? g_pf_gu : 2;
  double gv[T], uv[T];
  for (int n = 0; n < nn; ++n) {
    if (n + pfa < nn) {
      pf_bytes(w.gate + static_cast<size_t>(n + pfa) * w.rb, w.rb);
      pf_bytes(w.up + static_cast<size_t>(n + pfa) * w.rb, w.rb);
    }
    fitq_dot_row2_i8_avx2<TYPE, T>(w.gate + static_cast<size_t>(n) * w.rb, w.up + static_cast<size_t>(n) * w.rb,
                                   nb, x_q, ncols, x_d, x_sum, gv, uv);
    for (int r = 0; r < T; ++r) {
      h[static_cast<size_t>(r) * ldh + n] = silu(static_cast<float>(gv[r])) * static_cast<float>(uv[r]);
    }
  }
}

template <int TYPE, int T>
void down_fitq_rows_i8_avx2(const uint8_t* down, size_t rb, int nrows, int nn, const int8_t* h_q, const float* h_d,
                            const float* h_sum, double* out, int ldo) {
  const int nb = nn / 128;
  const size_t chunk_bytes = static_cast<size_t>(nb) * quant::fitq::Traits<TYPE>::kBlockBytes;
  double dv0[T], dv1[T];
  int i = 0;
  for (; i + 1 < nrows; i += 2) {
    if (g_pf_down > 0 && i + g_pf_down + 1 < nrows) {
      pf_bytes(down + static_cast<size_t>(i + g_pf_down) * rb, chunk_bytes);
      pf_bytes(down + static_cast<size_t>(i + g_pf_down + 1) * rb, chunk_bytes);
    }
    fitq_dot_row2_i8_avx2<TYPE, T>(down + static_cast<size_t>(i) * rb, down + static_cast<size_t>(i + 1) * rb,
                                   nb, h_q, nn, h_d, h_sum, dv0, dv1);
    for (int r = 0; r < T; ++r) {
      out[static_cast<size_t>(r) * ldo + i] = dv0[r];
      out[static_cast<size_t>(r) * ldo + i + 1] = dv1[r];
    }
  }
  if (i < nrows) {
    fitq_dot_row_i8_avx2<TYPE, T>(down + static_cast<size_t>(i) * rb, nb, h_q, nn, h_d, h_sum, dv0);
    for (int r = 0; r < T; ++r) out[static_cast<size_t>(r) * ldo + i] = dv0[r];
  }
}

template <int TYPE>
void gu_fitq_type_q8_avx2(const GuWeights& w, int nn, int ncols, const float* x, int ldx, int T, float* h, int ldh) {
  const int nb = ncols / 128;
  thread_local std::vector<int8_t> x_q;
  thread_local std::vector<float> x_d, x_sum;
  for (int t0 = 0; t0 < T; t0 += 4) {
    const int tn = T - t0 < 4 ? T - t0 : 4;
    x_q.resize(static_cast<size_t>(tn) * ncols);
    x_d.resize(static_cast<size_t>(tn) * nb);
    x_sum.resize(static_cast<size_t>(tn) * nb);
    fitq_prepare_x_i8_avx2(x + static_cast<size_t>(t0) * ldx, ldx, tn, ncols, x_q.data(), x_d.data(), x_sum.data());
    float* ht = h + static_cast<size_t>(t0) * ldh;
    switch (tn) {
      case 1: gu_fitq_rows_i8_avx2<TYPE, 1>(w, nn, ncols, x_q.data(), x_d.data(), x_sum.data(), ht, ldh); break;
      case 2: gu_fitq_rows_i8_avx2<TYPE, 2>(w, nn, ncols, x_q.data(), x_d.data(), x_sum.data(), ht, ldh); break;
      case 3: gu_fitq_rows_i8_avx2<TYPE, 3>(w, nn, ncols, x_q.data(), x_d.data(), x_sum.data(), ht, ldh); break;
      default: gu_fitq_rows_i8_avx2<TYPE, 4>(w, nn, ncols, x_q.data(), x_d.data(), x_sum.data(), ht, ldh); break;
    }
  }
}

template <int TYPE>
void down_fitq_type_q8_avx2(const uint8_t* down, size_t rb, int nrows, int nn, const float* h, int ldh, int T, double* out, int ldo) {
  const int nb = nn / 128;
  thread_local std::vector<int8_t> h_q;
  thread_local std::vector<float> h_d, h_sum;
  for (int t0 = 0; t0 < T; t0 += 4) {
    const int tn = T - t0 < 4 ? T - t0 : 4;
    h_q.resize(static_cast<size_t>(tn) * nn);
    h_d.resize(static_cast<size_t>(tn) * nb);
    h_sum.resize(static_cast<size_t>(tn) * nb);
    fitq_prepare_x_i8_avx2(h + static_cast<size_t>(t0) * ldh, ldh, tn, nn, h_q.data(), h_d.data(), h_sum.data());
    double* ot = out + static_cast<size_t>(t0) * ldo;
    switch (tn) {
      case 1: down_fitq_rows_i8_avx2<TYPE, 1>(down, rb, nrows, nn, h_q.data(), h_d.data(), h_sum.data(), ot, ldo); break;
      case 2: down_fitq_rows_i8_avx2<TYPE, 2>(down, rb, nrows, nn, h_q.data(), h_d.data(), h_sum.data(), ot, ldo); break;
      case 3: down_fitq_rows_i8_avx2<TYPE, 3>(down, rb, nrows, nn, h_q.data(), h_d.data(), h_sum.data(), ot, ldo); break;
      default: down_fitq_rows_i8_avx2<TYPE, 4>(down, rb, nrows, nn, h_q.data(), h_d.data(), h_sum.data(), ot, ldo); break;
    }
  }
}

void gu_fitq_q8_avx2(const GuWeights& w, int nn, int ncols, const float* x, int ldx, int T, float* h, int ldh) {
  switch (static_cast<int>(w.type)) {
    case quant::fitq::kFITQ_T2: gu_fitq_type_q8_avx2<quant::fitq::kFITQ_T2>(w, nn, ncols, x, ldx, T, h, ldh); break;
    case quant::fitq::kFITQ_T2P5: gu_fitq_type_q8_avx2<quant::fitq::kFITQ_T2P5>(w, nn, ncols, x, ldx, T, h, ldh); break;
    case quant::fitq::kFITQ_T3: gu_fitq_type_q8_avx2<quant::fitq::kFITQ_T3>(w, nn, ncols, x, ldx, T, h, ldh); break;
    case quant::fitq::kFITQ_T3P5: gu_fitq_type_q8_avx2<quant::fitq::kFITQ_T3P5>(w, nn, ncols, x, ldx, T, h, ldh); break;
    case quant::fitq::kFITQ_T4: gu_fitq_type_q8_avx2<quant::fitq::kFITQ_T4>(w, nn, ncols, x, ldx, T, h, ldh); break;
    case quant::fitq::kFITQ_T5: gu_fitq_type_q8_avx2<quant::fitq::kFITQ_T5>(w, nn, ncols, x, ldx, T, h, ldh); break;
    default: gu_scalar(w, nn, ncols, x, ldx, T, h, ldh, Accum::F32); break;
  }
}

void down_fitq_q8_avx2(uint32_t type, const uint8_t* down, size_t rb, int nrows, int nn, const float* h, int ldh, int T,
                       double* out, int ldo) {
  switch (static_cast<int>(type)) {
    case quant::fitq::kFITQ_T2: down_fitq_type_q8_avx2<quant::fitq::kFITQ_T2>(down, rb, nrows, nn, h, ldh, T, out, ldo); break;
    case quant::fitq::kFITQ_T2P5: down_fitq_type_q8_avx2<quant::fitq::kFITQ_T2P5>(down, rb, nrows, nn, h, ldh, T, out, ldo); break;
    case quant::fitq::kFITQ_T3: down_fitq_type_q8_avx2<quant::fitq::kFITQ_T3>(down, rb, nrows, nn, h, ldh, T, out, ldo); break;
    case quant::fitq::kFITQ_T3P5: down_fitq_type_q8_avx2<quant::fitq::kFITQ_T3P5>(down, rb, nrows, nn, h, ldh, T, out, ldo); break;
    case quant::fitq::kFITQ_T4: down_fitq_type_q8_avx2<quant::fitq::kFITQ_T4>(down, rb, nrows, nn, h, ldh, T, out, ldo); break;
    case quant::fitq::kFITQ_T5: down_fitq_type_q8_avx2<quant::fitq::kFITQ_T5>(down, rb, nrows, nn, h, ldh, T, out, ldo); break;
    default: down_scalar(type, down, rb, nrows, nn, h, ldh, T, out, ldo, Accum::F32); break;
  }
}

template <int TYPE>
void gu_fitq_type_avx2(const GuWeights& w, int nn, int ncols, const float* x, int ldx, int T, float* h, int ldh, Accum accm) {
  const int nb = ncols / 128;
  thread_local std::vector<float> x_rot, x_sum;
  const bool f32d = (accm == Accum::F32D);
  for (int t0 = 0; t0 < T; t0 += 4) {
    const int tn = T - t0 < 4 ? T - t0 : 4;
    x_rot.resize(static_cast<size_t>(tn) * ncols);
    x_sum.resize(static_cast<size_t>(tn) * nb);
    fitq_prepare_x_avx2(x + static_cast<size_t>(t0) * ldx, ldx, tn, ncols, x_rot.data(), x_sum.data());
    float* ht = h + static_cast<size_t>(t0) * ldh;
    if (f32d) {
      switch (tn) {
        case 1: gu_fitq_rows_avx2<TYPE, 1, true>(w, nn, ncols, x_rot.data(), x_sum.data(), ht, ldh); break;
        case 2: gu_fitq_rows_avx2<TYPE, 2, true>(w, nn, ncols, x_rot.data(), x_sum.data(), ht, ldh); break;
        case 3: gu_fitq_rows_avx2<TYPE, 3, true>(w, nn, ncols, x_rot.data(), x_sum.data(), ht, ldh); break;
        default: gu_fitq_rows_avx2<TYPE, 4, true>(w, nn, ncols, x_rot.data(), x_sum.data(), ht, ldh); break;
      }
    } else {
      switch (tn) {
        case 1: gu_fitq_rows_avx2<TYPE, 1, false>(w, nn, ncols, x_rot.data(), x_sum.data(), ht, ldh); break;
        case 2: gu_fitq_rows_avx2<TYPE, 2, false>(w, nn, ncols, x_rot.data(), x_sum.data(), ht, ldh); break;
        case 3: gu_fitq_rows_avx2<TYPE, 3, false>(w, nn, ncols, x_rot.data(), x_sum.data(), ht, ldh); break;
        default: gu_fitq_rows_avx2<TYPE, 4, false>(w, nn, ncols, x_rot.data(), x_sum.data(), ht, ldh); break;
      }
    }
  }
}

template <int TYPE>
void down_fitq_type_avx2(const uint8_t* down, size_t rb, int nrows, int nn, const float* h, int ldh, int T, double* out, int ldo, Accum accm) {
  const int nb = nn / 128;
  thread_local std::vector<float> h_rot, h_sum;
  const bool f32d = (accm == Accum::F32D);
  for (int t0 = 0; t0 < T; t0 += 4) {
    const int tn = T - t0 < 4 ? T - t0 : 4;
    h_rot.resize(static_cast<size_t>(tn) * nn);
    h_sum.resize(static_cast<size_t>(tn) * nb);
    fitq_prepare_x_avx2(h + static_cast<size_t>(t0) * ldh, ldh, tn, nn, h_rot.data(), h_sum.data());
    double* ot = out + static_cast<size_t>(t0) * ldo;
    if (f32d) {
      switch (tn) {
        case 1: down_fitq_rows_avx2<TYPE, 1, true>(down, rb, nrows, nn, h_rot.data(), h_sum.data(), ot, ldo); break;
        case 2: down_fitq_rows_avx2<TYPE, 2, true>(down, rb, nrows, nn, h_rot.data(), h_sum.data(), ot, ldo); break;
        case 3: down_fitq_rows_avx2<TYPE, 3, true>(down, rb, nrows, nn, h_rot.data(), h_sum.data(), ot, ldo); break;
        default: down_fitq_rows_avx2<TYPE, 4, true>(down, rb, nrows, nn, h_rot.data(), h_sum.data(), ot, ldo); break;
      }
    } else {
      switch (tn) {
        case 1: down_fitq_rows_avx2<TYPE, 1, false>(down, rb, nrows, nn, h_rot.data(), h_sum.data(), ot, ldo); break;
        case 2: down_fitq_rows_avx2<TYPE, 2, false>(down, rb, nrows, nn, h_rot.data(), h_sum.data(), ot, ldo); break;
        case 3: down_fitq_rows_avx2<TYPE, 3, false>(down, rb, nrows, nn, h_rot.data(), h_sum.data(), ot, ldo); break;
        default: down_fitq_rows_avx2<TYPE, 4, false>(down, rb, nrows, nn, h_rot.data(), h_sum.data(), ot, ldo); break;
      }
    }
  }
}

void gu_fitq_avx2(const GuWeights& w, int nn, int ncols, const float* x, int ldx, int T, float* h, int ldh, Accum accm) {
  switch (static_cast<int>(w.type)) {
    case quant::fitq::kFITQ_T2: gu_fitq_type_avx2<quant::fitq::kFITQ_T2>(w, nn, ncols, x, ldx, T, h, ldh, accm); break;
    case quant::fitq::kFITQ_T2P5: gu_fitq_type_avx2<quant::fitq::kFITQ_T2P5>(w, nn, ncols, x, ldx, T, h, ldh, accm); break;
    case quant::fitq::kFITQ_T3: gu_fitq_type_avx2<quant::fitq::kFITQ_T3>(w, nn, ncols, x, ldx, T, h, ldh, accm); break;
    case quant::fitq::kFITQ_T3P5: gu_fitq_type_avx2<quant::fitq::kFITQ_T3P5>(w, nn, ncols, x, ldx, T, h, ldh, accm); break;
    case quant::fitq::kFITQ_T4: gu_fitq_type_avx2<quant::fitq::kFITQ_T4>(w, nn, ncols, x, ldx, T, h, ldh, accm); break;
    case quant::fitq::kFITQ_T5: gu_fitq_type_avx2<quant::fitq::kFITQ_T5>(w, nn, ncols, x, ldx, T, h, ldh, accm); break;
    default: gu_scalar(w, nn, ncols, x, ldx, T, h, ldh, accm); break;
  }
}

void down_fitq_avx2(uint32_t type, const uint8_t* down, size_t rb, int nrows, int nn, const float* h, int ldh, int T, double* out, int ldo,
                    Accum accm) {
  switch (static_cast<int>(type)) {
    case quant::fitq::kFITQ_T2: down_fitq_type_avx2<quant::fitq::kFITQ_T2>(down, rb, nrows, nn, h, ldh, T, out, ldo, accm); break;
    case quant::fitq::kFITQ_T2P5: down_fitq_type_avx2<quant::fitq::kFITQ_T2P5>(down, rb, nrows, nn, h, ldh, T, out, ldo, accm); break;
    case quant::fitq::kFITQ_T3: down_fitq_type_avx2<quant::fitq::kFITQ_T3>(down, rb, nrows, nn, h, ldh, T, out, ldo, accm); break;
    case quant::fitq::kFITQ_T3P5: down_fitq_type_avx2<quant::fitq::kFITQ_T3P5>(down, rb, nrows, nn, h, ldh, T, out, ldo, accm); break;
    case quant::fitq::kFITQ_T4: down_fitq_type_avx2<quant::fitq::kFITQ_T4>(down, rb, nrows, nn, h, ldh, T, out, ldo, accm); break;
    case quant::fitq::kFITQ_T5: down_fitq_type_avx2<quant::fitq::kFITQ_T5>(down, rb, nrows, nn, h, ldh, T, out, ldo, accm); break;
    default: down_scalar(type, down, rb, nrows, nn, h, ldh, T, out, ldo, accm); break;
  }
}

#if defined(__clang__)
#pragma clang attribute pop
#elif defined(__GNUC__)
#pragma GCC pop_options
#endif

// ---------------------------------------------------------------------------------------------- AVX-512 path
// Per-function target attributes on GCC/Clang; on MSVC, _mm512_* intrinsics compile cleanly without global /arch:AVX512
// so non-AVX512 functions never emit opportunistic EVEX instructions on AVX2-only CPUs.
#if defined(__clang__)
#pragma clang attribute push(__attribute__((target("avx512f,avx512bw,avx512vl,avx512dq,fma,f16c"))), apply_to = function)
#elif defined(__GNUC__)
#pragma GCC push_options
#pragma GCC target("avx512f,avx512bw,avx512vl,avx512dq,fma,f16c")
#endif

struct W32_512 {
  __m512 v[2];
};

inline __m512 pack256_to_512(__m256 lo, __m256 hi) {
  return _mm512_castpd_ps(_mm512_insertf64x4(_mm512_castps_pd(_mm512_castps256_ps512(lo)), _mm256_castps_pd(hi), 1));
}

inline __m256 hi256_ps(__m512 v) {
  return _mm256_castpd_ps(_mm512_extractf64x4_pd(_mm512_castps_pd(v), 1));
}

inline W32_512 pack512(const W32& w) {
  return {pack256_to_512(w.v[0], w.v[1]), pack256_to_512(w.v[2], w.v[3])};
}

inline W32_512 load_w32_512(const float* p) {
  return {_mm512_loadu_ps(p), _mm512_loadu_ps(p + 16)};
}

inline W32_512 widen512(__m256i q, float s0, float s1) {
  const __m128i lo = _mm256_castsi256_si128(q), hi = _mm256_extracti128_si256(q, 1);
  return {_mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(lo)), _mm512_set1_ps(s0)),
          _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(hi)), _mm512_set1_ps(s1))};
}

inline W32_512 widen512_1(__m256i q, float s0) {
  const __m128i lo = _mm256_castsi256_si128(q), hi = _mm256_extracti128_si256(q, 1);
  const __m512 vs = _mm512_set1_ps(s0);
  return {_mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(lo)), vs),
          _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(hi)), vs)};
}

inline float hsum16_512(__m512 v) {
  return hsum8(_mm256_add_ps(_mm512_castps512_ps256(v), hi256_ps(v)));
}

inline double hsum8d_512(__m512d v) {
  return hsum4d(_mm256_add_pd(_mm512_castpd512_pd256(v), _mm512_extractf64x4_pd(v, 1)));
}

inline W32_512 dec_blk32_512(uint32_t type, const uint8_t* row, int gi) {
  if (type == 0) return load_w32_512(reinterpret_cast<const float*>(row) + static_cast<size_t>(gi) * 32);
  if (type == 1) {
    const uint8_t* p = row + static_cast<size_t>(gi) * 64;
    return {_mm512_cvtph_ps(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(p))),
            _mm512_cvtph_ps(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(p + 32)))};
  }
  if (type == 30) {
    const uint8_t* p = row + static_cast<size_t>(gi) * 64;
    const __m512i i0 = _mm512_slli_epi32(_mm512_cvtepu16_epi32(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(p))), 16);
    const __m512i i1 = _mm512_slli_epi32(_mm512_cvtepu16_epi32(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(p + 32))), 16);
    return {_mm512_castsi512_ps(i0), _mm512_castsi512_ps(i1)};
  }
  if (type == kQ8_0) {
    const uint8_t* p = row + static_cast<size_t>(gi) * 34;
    const float d = h2f(p);
    return widen512(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(p + 2)), d, d);
  }
  if (type == 9) {
    const uint8_t* p = row + static_cast<size_t>(gi) * 36;
    const float d = h2f(p);
    return widen512(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(p + 4)), d, d);
  }
  return pack512(dec_blk32(type, row, gi));
}

template <int T>
struct RowAcc512 {
  __m512 a0[T], a1[T];
  RowAcc512() {
    for (int t = 0; t < T; ++t) a0[t] = a1[t] = _mm512_setzero_ps();
  }
  inline void add(const W32_512& w, const float* x, int ldx, int off) {
    for (int t = 0; t < T; ++t) {
      const float* xt = x + static_cast<size_t>(t) * ldx + off;
      a0[t] = _mm512_fmadd_ps(w.v[0], _mm512_loadu_ps(xt), a0[t]);
      a1[t] = _mm512_fmadd_ps(w.v[1], _mm512_loadu_ps(xt + 16), a1[t]);
    }
  }
  inline void add(const W32& w, const float* x, int ldx, int off) { add(pack512(w), x, ldx, off); }
  inline void store(float* y, int ldy) const {
    for (int t = 0; t < T; ++t) y[static_cast<size_t>(t) * ldy] = hsum16_512(_mm512_add_ps(a0[t], a1[t]));
  }
};

template <int T>
struct RowAcc512FD {
  __m512d d0[T], d1[T];
  RowAcc512FD() {
    for (int t = 0; t < T; ++t) d0[t] = d1[t] = _mm512_setzero_pd();
  }
  inline void add(const W32_512& w, const float* x, int ldx, int off) {
    for (int t = 0; t < T; ++t) {
      const float* xt = x + static_cast<size_t>(t) * ldx + off;
      const __m512 s = _mm512_fmadd_ps(w.v[1], _mm512_loadu_ps(xt + 16), _mm512_mul_ps(w.v[0], _mm512_loadu_ps(xt)));
      d0[t] = _mm512_add_pd(d0[t], _mm512_cvtps_pd(_mm512_castps512_ps256(s)));
      d1[t] = _mm512_add_pd(d1[t], _mm512_cvtps_pd(hi256_ps(s)));
    }
  }
  inline void add(const W32& w, const float* x, int ldx, int off) { add(pack512(w), x, ldx, off); }
  inline void store(float* y, int ldy) const {
    for (int t = 0; t < T; ++t) y[static_cast<size_t>(t) * ldy] = static_cast<float>(hsum8d_512(_mm512_add_pd(d0[t], d1[t])));
  }
};

template <int T>
struct RowAcc512D {
  __m512d a0[T], a1[T];
  RowAcc512D() {
    for (int t = 0; t < T; ++t) a0[t] = a1[t] = _mm512_setzero_pd();
  }
  inline void add(const W32_512& w, const double* x, int ldx, int off) {
    for (int k = 0; k < 2; ++k) {
      const __m512d dlo = _mm512_cvtps_pd(_mm512_castps512_ps256(w.v[k]));
      const __m512d dhi = _mm512_cvtps_pd(hi256_ps(w.v[k]));
      for (int t = 0; t < T; ++t) {
        const double* xt = x + static_cast<size_t>(t) * ldx + off + 16 * k;
        a0[t] = _mm512_fmadd_pd(dlo, _mm512_loadu_pd(xt), a0[t]);
        a1[t] = _mm512_fmadd_pd(dhi, _mm512_loadu_pd(xt + 8), a1[t]);
      }
    }
  }
  inline void add(const W32& w, const double* x, int ldx, int off) {
    for (int k = 0; k < 2; ++k) {
      const __m512d dlo = _mm512_cvtps_pd(w.v[2 * k]);
      const __m512d dhi = _mm512_cvtps_pd(w.v[2 * k + 1]);
      for (int t = 0; t < T; ++t) {
        const double* xt = x + static_cast<size_t>(t) * ldx + off + 16 * k;
        a0[t] = _mm512_fmadd_pd(dlo, _mm512_loadu_pd(xt), a0[t]);
        a1[t] = _mm512_fmadd_pd(dhi, _mm512_loadu_pd(xt + 8), a1[t]);
      }
    }
  }
  inline void store(float* y, int ldy) const {
    for (int t = 0; t < T; ++t) y[static_cast<size_t>(t) * ldy] = static_cast<float>(hsum8d_512(_mm512_add_pd(a0[t], a1[t])));
  }
};

template <int T, class Acc, uint32_t NL3Type, class X>
#if defined(_MSC_VER)
__declspec(noinline)
#else
__attribute__((noinline))
#endif
void gu_rows512_nl3_t(const GuWeights& w, int nn, int ncols, const X* x, int ldx, float* g_out, float* u_out) {
  const int nsb = ncols / 256;
  constexpr size_t kGroupBytes = quant::nl3::group_bytes(static_cast<int>(NL3Type));
  const __m256i V_I8 = bcast128(NL3Type == 51 ? kVNL3_32 : NL3Type == 52 ? kVNL3_16 : kVNL3_8);
  const __m256 V_PS = _mm256_castsi256_ps(_mm256_load_si256(reinterpret_cast<const __m256i*>(
      NL3Type == 51 ? kVNL3_32_U32 : NL3Type == 52 ? kVNL3_16_U32 : kVNL3_8_U32)));
  for (int which = 0; which < 2; ++which) {
    const uint8_t* mat = which ? (w.up_mat ? w.up_mat : w.up) : (w.gate_mat ? w.gate_mat : w.gate);
    float* yo = which ? u_out : g_out;
    for (int n = 0; n < nn; ++n) {
      const int r = w.row0 + n;
      const int i = r & 3;
      const uint8_t* gb = mat + static_cast<size_t>(r >> 2) * kGroupBytes;
      Acc acc;
      for (int sb = 0; sb < nsb; ++sb) {
        const int q = sb >> 1, h = sb & 1;
        const int j = (q == 0 ? 0 : q == 1 ? 3 : q == 2 ? 1 : q == 3 ? 4 : 2);
        const float d = h2f(gb + 3840 + i * 20 + h * 10 + 2 * j);
        const uint8_t* lp = gb + i * 768 + (j >> 1) * 256 + 8 * (j & 1) + h * 128;
        const uint8_t* hp = (j < 2) ? (gb + i * 768 + 512 + 8 + 4 * j + h * 128)
                          : (j < 4) ? (gb + 3072 + i * 128 + 4 * (j - 2) + h * 64)
                                    : (gb + 3584 + i * 64 + h * 32);
        const int hp_step = (j < 2) ? 16 : (j < 4) ? 8 : 4;
        if constexpr (std::is_same_v<X, double>) {
          if constexpr (NL3Type == 51) {
            const uint8_t* cp = gb + 3920 + i * 40 + 20 * h + j;
            for (int ib = 0; ib < 8; ++ib) {
              const __m256i idx = unpack_nl3_idx32(lp + ib * 16, hp + ib * hp_step);
              const uint8_t b = cp[(ib >> 1) * 5];
              const float s0 = d * kOddF32[(ib & 1) ? (b >> 4) : (b & 15)];
              acc.add(widen_nl3_exact(idx, V_PS, s0, s0, s0, s0), x, ldx, sb * 256 + ib * 32);
            }
          } else if constexpr (NL3Type == 52) {
            const uint8_t* cp = gb + 3920 + i * 80 + 40 * h + j;
            for (int ib = 0; ib < 8; ++ib) {
              const __m256i idx = unpack_nl3_idx32(lp + ib * 16, hp + ib * hp_step);
              const uint8_t b = cp[ib * 5];
              const float s0 = d * kOddF32[b & 15], s1 = d * kOddF32[b >> 4];
              acc.add(widen_nl3_exact(idx, V_PS, s0, s0, s1, s1), x, ldx, sb * 256 + ib * 32);
            }
          } else {
            const uint8_t* cp = gb + 3920 + i * 160 + 80 * h + 2 * j;
            for (int ib = 0; ib < 8; ++ib) {
              const __m256i idx = unpack_nl3_idx32(lp + ib * 16, hp + ib * hp_step);
              const uint8_t b0 = cp[ib * 10], b1 = cp[ib * 10 + 1];
              const float s0 = d * kOddF32[b0 & 15], s1 = d * kOddF32[b0 >> 4];
              const float s2 = d * kOddF32[b1 & 15], s3 = d * kOddF32[b1 >> 4];
              acc.add(widen_nl3_exact(idx, V_PS, s0, s1, s2, s3), x, ldx, sb * 256 + ib * 32);
            }
          }
        } else if constexpr (NL3Type == 51) {
          const uint8_t* cp = gb + 3920 + i * 40 + 20 * h + j;
          for (int ib = 0; ib < 8; ++ib) {
            const __m256i qv = unpack_nl3_q32(lp + ib * 16, hp + ib * hp_step, V_I8);
            const uint8_t b = cp[(ib >> 1) * 5];
            const float s0 = d * kOddDiv127[(ib & 1) ? (b >> 4) : (b & 15)];
            acc.add(widen512_1(qv, s0), x, ldx, sb * 256 + ib * 32);
          }
        } else if constexpr (NL3Type == 52) {
          const uint8_t* cp = gb + 3920 + i * 80 + 40 * h + j;
          for (int ib = 0; ib < 8; ++ib) {
            const __m256i qv = unpack_nl3_q32(lp + ib * 16, hp + ib * hp_step, V_I8);
            const uint8_t b = cp[ib * 5];
            const float s0 = d * kOddDiv127[b & 15];
            const float s1 = d * kOddDiv127[b >> 4];
            acc.add(widen512(qv, s0, s1), x, ldx, sb * 256 + ib * 32);
          }
        } else {
          const uint8_t* cp = gb + 3920 + i * 160 + 80 * h + 2 * j;
          for (int ib = 0; ib < 8; ++ib) {
            const __m256i qv = unpack_nl3_q32(lp + ib * 16, hp + ib * hp_step, V_I8);
            const uint8_t b0 = cp[ib * 10], b1 = cp[ib * 10 + 1];
            const float s0 = d * kOddDiv127[b0 & 15];
            const float s1 = d * kOddDiv127[b0 >> 4];
            const float s2 = d * kOddDiv127[b1 & 15];
            const float s3 = d * kOddDiv127[b1 >> 4];
            acc.add(widen4(qv, s0, s1, s2, s3), x, ldx, sb * 256 + ib * 32);
          }
        }
      }
      acc.store(yo + n, kChunk);
    }
  }
}

template <int T, class Acc, class X>
void gu_rows512_nl3(const GuWeights& w, int nn, int ncols, const X* x, int ldx, float* g_out, float* u_out) {
  if (w.type == 51) gu_rows512_nl3_t<T, Acc, 51>(w, nn, ncols, x, ldx, g_out, u_out);
  else if (w.type == 52) gu_rows512_nl3_t<T, Acc, 52>(w, nn, ncols, x, ldx, g_out, u_out);
  else gu_rows512_nl3_t<T, Acc, 53>(w, nn, ncols, x, ldx, g_out, u_out);
}
template <int T, class Acc, uint32_t NL4Type, class X>
#if defined(_MSC_VER)
__declspec(noinline)
#else
__attribute__((noinline))
#endif
void gu_rows512_nl4_t(const GuWeights& w, int nn, int ncols, const X* x, int ldx, float* g_out, float* u_out) {
  const int nsb = ncols / 256;
  constexpr size_t kGroupBytes = quant::nl4::group_bytes(static_cast<int>(NL4Type));
  const __m256i V_I8 = bcast128(kVNL4);
  const __m256 V_LO = _mm256_castsi256_ps(_mm256_load_si256(reinterpret_cast<const __m256i*>(kVNL4_LO_U32)));
  const __m256 V_HI = _mm256_castsi256_ps(_mm256_load_si256(reinterpret_cast<const __m256i*>(kVNL4_HI_U32)));
  for (int which = 0; which < 2; ++which) {
    const uint8_t* mat = which ? (w.up_mat ? w.up_mat : w.up) : (w.gate_mat ? w.gate_mat : w.gate);
    float* yo = which ? u_out : g_out;
    for (int n = 0; n < nn; ++n) {
      const int r = w.row0 + n;
      const int i = r & 3;
      const uint8_t* gb = mat + static_cast<size_t>(r >> 2) * kGroupBytes;
      Acc acc;
      for (int sb = 0; sb < nsb; ++sb) {
        const int q = sb >> 1, h = sb & 1;
        const int j = (q == 0 ? 0 : q == 1 ? 3 : q == 2 ? 1 : q == 3 ? 4 : 2);
        const float d = h2f(gb + quant::nl4::kDD + i * 20 + h * 10 + 2 * j);
        const uint8_t* wp = gb + (i * 5 + j) * 256 + h * 128;
        if constexpr (std::is_same_v<X, double>) {
          if constexpr (NL4Type == 56) {
            const uint8_t* cp = gb + quant::nl4::kCC + i * 40 + 20 * h + j;
            for (int ib = 0; ib < 8; ++ib) {
              const __m256i idx = unpack_nl4_idx32(wp + ib * 16);
              const uint8_t b = cp[(ib >> 1) * 5];
              const float s0 = d * kOddF32[(ib & 1) ? (b >> 4) : (b & 15)];
              acc.add(widen_nl4_exact(idx, V_LO, V_HI, s0, s0), x, ldx, sb * 256 + ib * 32);
            }
          } else {
            const uint8_t* cp = gb + quant::nl4::kCC + i * 80 + 40 * h + j;
            for (int ib = 0; ib < 8; ++ib) {
              const __m256i idx = unpack_nl4_idx32(wp + ib * 16);
              const uint8_t b = cp[ib * 5];
              const float s0 = d * kOddF32[b & 15], s1 = d * kOddF32[b >> 4];
              acc.add(widen_nl4_exact(idx, V_LO, V_HI, s0, s1), x, ldx, sb * 256 + ib * 32);
            }
          }
        } else if constexpr (NL4Type == 56) {
          const uint8_t* cp = gb + quant::nl4::kCC + i * 40 + 20 * h + j;
          for (int ib = 0; ib < 8; ++ib) {
            const __m256i qv = _mm256_shuffle_epi8(V_I8, unpack_nl4_idx32(wp + ib * 16));
            const uint8_t b = cp[(ib >> 1) * 5];
            const float s0 = d * kOddDiv127[(ib & 1) ? (b >> 4) : (b & 15)];
            acc.add(widen512_1(qv, s0), x, ldx, sb * 256 + ib * 32);
          }
        } else {
          const uint8_t* cp = gb + quant::nl4::kCC + i * 80 + 40 * h + j;
          for (int ib = 0; ib < 8; ++ib) {
            const __m256i qv = _mm256_shuffle_epi8(V_I8, unpack_nl4_idx32(wp + ib * 16));
            const uint8_t b = cp[ib * 5];
            const float s0 = d * kOddDiv127[b & 15];
            const float s1 = d * kOddDiv127[b >> 4];
            acc.add(widen512(qv, s0, s1), x, ldx, sb * 256 + ib * 32);
          }
        }
      }
      acc.store(yo + n, kChunk);
    }
  }
}
template <int T, class Acc, class X>
void gu_rows512_nl4(const GuWeights& w, int nn, int ncols, const X* x, int ldx, float* g_out, float* u_out) {
  if (w.type == 56) gu_rows512_nl4_t<T, Acc, 56>(w, nn, ncols, x, ldx, g_out, u_out);
  else gu_rows512_nl4_t<T, Acc, 57>(w, nn, ncols, x, ldx, g_out, u_out);
}

template <int T, class Acc, class X>
void gu_rows512_t(const GuWeights& w, int nn, int ncols, const X* x, int ldx, float* g_out, float* u_out) {
  if (kern::lane::is_nl3(static_cast<int>(w.type))) {
    gu_rows512_nl3<T, Acc>(w, nn, ncols, x, ldx, g_out, u_out);
    return;
  }
  if (kern::lane::is_nl4(static_cast<int>(w.type))) {
    gu_rows512_nl4<T, Acc>(w, nn, ncols, x, ldx, g_out, u_out);
    return;
  }
  const bool l4 = !w.r4 && kern::lane::is_lane(static_cast<int>(w.type));
  const uint32_t bt = static_cast<uint32_t>(kern::lane::base(static_cast<int>(w.type)));
  const int nsb = ncols / 256;
  const int hb = w.r4 ? r4_header_bytes(bt) : 0;
  const int bb = w.r4 ? 0 : static_cast<int>(ggml_type_info(bt)->block_bytes);
  const size_t sb256_b = (w.r4 || has_dec_blk32(bt)) ? 0 : static_cast<size_t>(*ggml_tensor_bytes(bt, 256));
  uint8_t rbuf[1100];
  alignas(64) float dq[256];
  for (int which = 0; which < 2; ++which) {
    const uint8_t* base = which ? w.up : w.gate;
    const uint8_t* hbase = which ? w.up_hdr : w.gate_hdr;
    float* yo = which ? u_out : g_out;
    for (int n = 0; n < nn; ++n) {
      Acc acc;
      if (w.r4) {
        const uint8_t* crow = base + static_cast<size_t>(n) * ncols / 2;
        const uint8_t* hrow = hbase + static_cast<size_t>(n) * nsb * hb;
        for (int sb = 0; sb < nsb; ++sb)
          for (int ib = 0; ib < 8; ++ib) acc.add(dec_r4(bt, crow + 128 * sb, hrow + hb * sb, hb, ib), x, ldx, sb * 256 + ib * 32);
      } else {
        const uint8_t* row = base + static_cast<size_t>(n) * w.rb;
        if (l4) {
          kern::lane::canonical_row(static_cast<int>(bt), base, n, rbuf);
          row = rbuf;
        } else if (g_pf_gu > 0) {
          const int64_t q = static_cast<int64_t>(n) + g_pf_gu;
          const uint8_t* pr = q < nn ? base + static_cast<size_t>(q) * w.rb
                            : (which == 0 && q - nn < nn ? w.up + static_cast<size_t>(q - nn) * w.rb : nullptr);
          if (pr) pf_bytes(pr, w.rb);
        }
        if (bt == kIQ2_XXS || bt == kIQ2_XS || bt == kIQ3_S || bt == kIQ3_XXS || bt == kIQ2_S || bt == kIQ4_XS) {
          for (int sb = 0; sb < nsb; ++sb) {
            const uint8_t* b = row + static_cast<size_t>(sb) * bb;
            for (int ib = 0; ib < 8; ++ib) {
              W32 wv;
              switch (bt) {
                case kIQ2_XXS: wv = dec_iq2xxs(b, ib); break;
                case kIQ2_XS: wv = dec_iq2xs(b, ib); break;
                case kIQ3_S: wv = dec_iq3s(b, ib); break;
                case kIQ3_XXS: wv = dec_iq3xxs(b, ib); break;
                case kIQ2_S: wv = dec_iq2s(b, ib); break;
                default: wv = dec_iq4xs(b, ib); break;
              }
              acc.add(wv, x, ldx, sb * 256 + ib * 32);
            }
          }
        } else if (has_dec_blk32(bt)) {
          const int ng = ncols / 32;
          for (int gi = 0; gi < ng; ++gi) acc.add(dec_blk32_512(bt, row, gi), x, ldx, 32 * gi);
        } else {
          for (int sb = 0; sb < nsb; ++sb) {
            quant::dequant_row(bt, row + static_cast<size_t>(sb) * sb256_b, dq, 256);
            for (int ib = 0; ib < 8; ++ib) acc.add(load_w32_512(dq + 32 * ib), x, ldx, sb * 256 + ib * 32);
          }
        }
      }
      acc.store(yo + n, kChunk);
    }
  }
}

#if defined(_MSC_VER)
__declspec(noinline)
#else
__attribute__((noinline))
#endif
void gu_rows512_f32_t1(const GuWeights& w, int nn, int ncols, const float* x, int ldx, float* g, float* u) {
  gu_rows512_t<1, RowAcc512<1>>(w, nn, ncols, x, ldx, g, u);
}

void gu_avx512(const GuWeights& w, int nn, int ncols, const float* x, int ldx, int T, float* h, int ldh, Accum accm) {
  alignas(64) float g[4 * kChunk], u[4 * kChunk];
  thread_local std::vector<double> xd;
  for (int t0 = 0; t0 < T; t0 += 4) {
    const int tn = T - t0 < 4 ? T - t0 : 4;
    const float* xt = x + static_cast<size_t>(t0) * ldx;
    if (accm == Accum::F64) {
      xd.resize(static_cast<size_t>(tn) * ncols);
      for (int t = 0; t < tn; ++t)
        for (int i = 0; i < ncols; ++i) xd[static_cast<size_t>(t) * ncols + i] = xt[static_cast<size_t>(t) * ldx + i];
    }
    for (int n0 = 0; n0 < nn; n0 += kChunk) {
      const int m = nn - n0 < kChunk ? nn - n0 : kChunk;
      GuWeights ws = w;
      if (w.r4) {
        const int hb = r4_header_bytes(w.type);
        ws.gate = w.gate + static_cast<size_t>(n0) * ncols / 2;
        ws.up = w.up + static_cast<size_t>(n0) * ncols / 2;
        ws.gate_hdr = w.gate_hdr + static_cast<size_t>(n0) * ncols / 256 * hb;
        ws.up_hdr = w.up_hdr + static_cast<size_t>(n0) * ncols / 256 * hb;
      } else if (kern::lane::is_nl3(static_cast<int>(w.type)) || kern::lane::is_nl4(static_cast<int>(w.type))) {
        ws.gate_mat = w.gate_mat ? w.gate_mat : w.gate;
        ws.up_mat = w.up_mat ? w.up_mat : w.up;
        ws.row0 = w.row0 + n0;
      } else {
        ws.gate = w.gate + static_cast<size_t>(n0) * w.rb;
        ws.up = w.up + static_cast<size_t>(n0) * w.rb;
      }
      if (accm == Accum::F64) {
        const double* x0 = xd.data();
        switch (tn) {
          case 1: gu_rows512_t<1, RowAcc512D<1>>(ws, m, ncols, x0, ncols, g, u); break;
          case 2: gu_rows512_t<2, RowAcc512D<2>>(ws, m, ncols, x0, ncols, g, u); break;
          case 3: gu_rows512_t<3, RowAcc512D<3>>(ws, m, ncols, x0, ncols, g, u); break;
          default: gu_rows512_t<4, RowAcc512D<4>>(ws, m, ncols, x0, ncols, g, u); break;
        }
      } else if (accm == Accum::F32D) {
        switch (tn) {
          case 1: gu_rows512_t<1, RowAcc512FD<1>>(ws, m, ncols, xt, ldx, g, u); break;
          case 2: gu_rows512_t<2, RowAcc512FD<2>>(ws, m, ncols, xt, ldx, g, u); break;
          case 3: gu_rows512_t<3, RowAcc512FD<3>>(ws, m, ncols, xt, ldx, g, u); break;
          default: gu_rows512_t<4, RowAcc512FD<4>>(ws, m, ncols, xt, ldx, g, u); break;
        }
      } else {
        switch (tn) {
          case 1: g_gu_ni ? gu_rows512_f32_t1(ws, m, ncols, xt, ldx, g, u) : gu_rows512_t<1, RowAcc512<1>>(ws, m, ncols, xt, ldx, g, u); break;
          case 2: gu_rows512_t<2, RowAcc512<2>>(ws, m, ncols, xt, ldx, g, u); break;
          case 3: gu_rows512_t<3, RowAcc512<3>>(ws, m, ncols, xt, ldx, g, u); break;
          default: gu_rows512_t<4, RowAcc512<4>>(ws, m, ncols, xt, ldx, g, u); break;
        }
      }
      for (int t = 0; t < tn; ++t)
        for (int n = 0; n < m; ++n) h[static_cast<size_t>(t0 + t) * ldh + n0 + n] = silu(g[t * kChunk + n]) * u[t * kChunk + n];
    }
  }
}

template <int T>
void down_rows512_t(uint32_t type, const uint8_t* down, size_t rb, int nrows, int nn, const float* h, int ldh, double* out, int ldo) {
  const int ng = nn / 32;
  const bool blk32 = has_dec_blk32(type);
  const auto info = ggml_type_info(type);
  const size_t seg = info ? static_cast<size_t>(nn / static_cast<int>(info->block_elems)) * info->block_bytes : 0;
  alignas(64) float dq_stack[256];
  thread_local std::vector<float> dq_vec;
  float* dq_row = nn <= 256 ? dq_stack : (dq_vec.resize(static_cast<size_t>(nn)), dq_vec.data());
  bool gskip[8] = {};
  bool rskip[T][8] = {};
  if (g_p2_thr > 0.f)
    for (int gi = 0; gi < ng && gi < 8; ++gi) {
      bool all = true;
      for (int t = 0; t < T; ++t) {
        float mx = 0.f;
        for (int q = 0; q < 32; ++q) mx = std::fmax(mx, std::fabs(h[static_cast<size_t>(t) * ldh + 32 * gi + q]));
        rskip[t][gi] = mx < g_p2_thr;
        all &= rskip[t][gi];
      }
      gskip[gi] = all;
    }
  for (int i0 = 0; i0 < nrows; i0 += 8) {
    __m512 acc[T][8];
    for (int t = 0; t < T; ++t)
      for (int r = 0; r < 8; ++r) acc[t][r] = _mm512_setzero_ps();
    const int nr = nrows - i0 < 8 ? nrows - i0 : 8;
    if (g_pf_down > 0 && seg > 0) {
      const int64_t r0 = static_cast<int64_t>(i0) + g_pf_down;
      const int64_t r1 = std::min<int64_t>(r0 + 8, nrows);
      for (int64_t r = r0; r < r1; ++r) pf_bytes(down + static_cast<size_t>(r) * rb, seg);
    }
    for (int r = 0; r < nr; ++r) {
      const uint8_t* row = down + static_cast<size_t>(i0 + r) * rb;
      if (!blk32) quant::dequant_row(type, row, dq_row, nn);
      for (int gi = 0; gi < ng; ++gi) {
        if (gi < 8 && gskip[gi]) continue;
        const W32_512 w = blk32 ? dec_blk32_512(type, row, gi) : load_w32_512(dq_row + 32 * gi);
        for (int t = 0; t < T; ++t) {
          if (gi < 8 && rskip[t][gi]) continue;
          const float* ht = h + static_cast<size_t>(t) * ldh + 32 * gi;
          __m512 a = acc[t][r];
          a = _mm512_fmadd_ps(w.v[0], _mm512_loadu_ps(ht), a);
          a = _mm512_fmadd_ps(w.v[1], _mm512_loadu_ps(ht + 16), a);
          acc[t][r] = a;
        }
      }
    }
    for (int t = 0; t < T; ++t) {
      __m256 v8[8];
      for (int r = 0; r < 8; ++r) v8[r] = _mm256_add_ps(_mm512_castps512_ps256(acc[t][r]), hi256_ps(acc[t][r]));
      alignas(32) float s[8];
      _mm256_store_ps(s, reduce8(v8));
      for (int r = 0; r < nr; ++r) out[static_cast<size_t>(t) * ldo + i0 + r] = s[r];
    }
  }
}

template <int T>
void down_rows512_d(uint32_t type, const uint8_t* down, size_t rb, int nrows, int nn, const double* hd, int ldh, double* out, int ldo) {
  const int ng = nn / 32;
  const bool blk32 = has_dec_blk32(type);
  alignas(64) float dq_stack[256];
  thread_local std::vector<float> dq_vec;
  float* dq_row = nn <= 256 ? dq_stack : (dq_vec.resize(static_cast<size_t>(nn)), dq_vec.data());
  for (int i = 0; i < nrows; ++i) {
    const uint8_t* row = down + static_cast<size_t>(i) * rb;
    if (!blk32) quant::dequant_row(type, row, dq_row, nn);
    __m512d a0[T], a1[T];
    for (int t = 0; t < T; ++t) a0[t] = a1[t] = _mm512_setzero_pd();
    for (int gi = 0; gi < ng; ++gi) {
      const W32_512 w = blk32 ? dec_blk32_512(type, row, gi) : load_w32_512(dq_row + 32 * gi);
      for (int k = 0; k < 2; ++k) {
        const __m512d dlo = _mm512_cvtps_pd(_mm512_castps512_ps256(w.v[k]));
        const __m512d dhi = _mm512_cvtps_pd(hi256_ps(w.v[k]));
        for (int t = 0; t < T; ++t) {
          const double* ht = hd + static_cast<size_t>(t) * ldh + 32 * gi + 16 * k;
          a0[t] = _mm512_fmadd_pd(dlo, _mm512_loadu_pd(ht), a0[t]);
          a1[t] = _mm512_fmadd_pd(dhi, _mm512_loadu_pd(ht + 8), a1[t]);
        }
      }
    }
    for (int t = 0; t < T; ++t) out[static_cast<size_t>(t) * ldo + i] = hsum8d_512(_mm512_add_pd(a0[t], a1[t]));
  }
}

template <int T>
void down_rows512_fd(uint32_t type, const uint8_t* down, size_t rb, int nrows, int nn, const float* h, int ldh, double* out, int ldo) {
  const int ng = nn / 32;
  const bool blk32 = has_dec_blk32(type);
  alignas(64) float dq_stack[256];
  thread_local std::vector<float> dq_vec;
  float* dq_row = nn <= 256 ? dq_stack : (dq_vec.resize(static_cast<size_t>(nn)), dq_vec.data());
  for (int i = 0; i < nrows; ++i) {
    const uint8_t* row = down + static_cast<size_t>(i) * rb;
    if (!blk32) quant::dequant_row(type, row, dq_row, nn);
    __m512d a0[T], a1[T];
    for (int t = 0; t < T; ++t) a0[t] = a1[t] = _mm512_setzero_pd();
    for (int gi = 0; gi < ng; ++gi) {
      const W32_512 w = blk32 ? dec_blk32_512(type, row, gi) : load_w32_512(dq_row + 32 * gi);
      for (int t = 0; t < T; ++t) {
        const float* ht = h + static_cast<size_t>(t) * ldh + 32 * gi;
        const __m512 s = _mm512_fmadd_ps(w.v[1], _mm512_loadu_ps(ht + 16), _mm512_mul_ps(w.v[0], _mm512_loadu_ps(ht)));
        a0[t] = _mm512_add_pd(a0[t], _mm512_cvtps_pd(_mm512_castps512_ps256(s)));
        a1[t] = _mm512_add_pd(a1[t], _mm512_cvtps_pd(hi256_ps(s)));
      }
    }
    for (int t = 0; t < T; ++t) out[static_cast<size_t>(t) * ldo + i] = hsum8d_512(_mm512_add_pd(a0[t], a1[t]));
  }
}

void down_avx512(uint32_t type, const uint8_t* down, size_t rb, int nrows, int nn, const float* h, int ldh, int T, double* out, int ldo,
                 Accum accm) {
  thread_local std::vector<double> hd;
  for (int t0 = 0; t0 < T; t0 += 4) {
    const int tn = T - t0 < 4 ? T - t0 : 4;
    const float* ht = h + static_cast<size_t>(t0) * ldh;
    double* ot = out + static_cast<size_t>(t0) * ldo;
    if (accm == Accum::F64) {
      hd.resize(static_cast<size_t>(tn) * nn);
      for (int t = 0; t < tn; ++t)
        for (int n = 0; n < nn; ++n) hd[static_cast<size_t>(t) * nn + n] = ht[static_cast<size_t>(t) * ldh + n];
      switch (tn) {
        case 1: down_rows512_d<1>(type, down, rb, nrows, nn, hd.data(), nn, ot, ldo); break;
        case 2: down_rows512_d<2>(type, down, rb, nrows, nn, hd.data(), nn, ot, ldo); break;
        case 3: down_rows512_d<3>(type, down, rb, nrows, nn, hd.data(), nn, ot, ldo); break;
        default: down_rows512_d<4>(type, down, rb, nrows, nn, hd.data(), nn, ot, ldo); break;
      }
      continue;
    }
    if (accm == Accum::F32D) {
      switch (tn) {
        case 1: down_rows512_fd<1>(type, down, rb, nrows, nn, ht, ldh, ot, ldo); break;
        case 2: down_rows512_fd<2>(type, down, rb, nrows, nn, ht, ldh, ot, ldo); break;
        case 3: down_rows512_fd<3>(type, down, rb, nrows, nn, ht, ldh, ot, ldo); break;
        default: down_rows512_fd<4>(type, down, rb, nrows, nn, ht, ldh, ot, ldo); break;
      }
      continue;
    }
    switch (tn) {
      case 1: down_rows512_t<1>(type, down, rb, nrows, nn, ht, ldh, ot, ldo); break;
      case 2: down_rows512_t<2>(type, down, rb, nrows, nn, ht, ldh, ot, ldo); break;
      case 3: down_rows512_t<3>(type, down, rb, nrows, nn, ht, ldh, ot, ldo); break;
      default: down_rows512_t<4>(type, down, rb, nrows, nn, ht, ldh, ot, ldo); break;
    }
  }
}

#if defined(__clang__)
#pragma clang attribute pop
#elif defined(__GNUC__)
#pragma GCC pop_options
#endif
#endif  // VX_X86

// ---------------------------------------------------------------------------------------------- ARM64 NEON + SDOT + I8MM
#if defined(VX_ARM64)

inline int arm64_hw_level() noexcept {
  bool sdot = false, i8mm = false;
#if defined(__linux__) && defined(__aarch64__)
#ifndef HWCAP_ASIMDDP
#define HWCAP_ASIMDDP (1UL << 20)
#endif
#ifndef HWCAP2_I8MM
#define HWCAP2_I8MM (1UL << 13)
#endif
  const unsigned long hw1 = getauxval(AT_HWCAP);
  const unsigned long hw2 = getauxval(AT_HWCAP2);
  sdot = (hw1 & HWCAP_ASIMDDP) != 0;
#if defined(__GNUC__) || defined(__clang__)
  i8mm = sdot && ((hw2 & HWCAP2_I8MM) != 0);
#endif
#elif defined(__APPLE__) && defined(__aarch64__)
  int v = 0;
  size_t sz = sizeof(v);
  if (sysctlbyname("hw.optional.arm.FEAT_DotProd", &v, &sz, nullptr, 0) == 0 && v != 0) sdot = true;
  else {
    v = 0; sz = sizeof(v);
    if (sysctlbyname("hw.optional.AdvSIMD_HPFPCvt", &v, &sz, nullptr, 0) == 0 && v != 0) sdot = true;
  }
#if defined(__GNUC__) || defined(__clang__)
  v = 0; sz = sizeof(v);
  if (sdot && sysctlbyname("hw.optional.arm.FEAT_I8MM", &v, &sz, nullptr, 0) == 0 && v != 0) i8mm = true;
#endif
#elif defined(_WIN32) && defined(_M_ARM64)
#ifndef PF_ARM_V82_DP_INSTRUCTIONS_AVAILABLE
#define PF_ARM_V82_DP_INSTRUCTIONS_AVAILABLE 43
#endif
  sdot = IsProcessorFeaturePresent(PF_ARM_V82_DP_INSTRUCTIONS_AVAILABLE) != 0;
#endif
  return i8mm ? 2 : (sdot ? 1 : 0);
}

inline int arm64_isa_level() noexcept {
  static const int lvl = []() {
    const int hw = arm64_hw_level();
    int req = hw;
    if (const char* e = std::getenv("VX_ARM64_ISA")) {
      if (e[0] == '0' || std::strcmp(e, "neon") == 0) req = 0;
      else if (e[0] == '1' || std::strcmp(e, "sdot") == 0 || std::strcmp(e, "dotprod") == 0) req = 1;
      else if (e[0] == '2' || std::strcmp(e, "i8mm") == 0) req = 2;
    } else if (const char* c = std::getenv("VX_CPU_ISA")) {
      if (std::strcmp(c, "neon") == 0) req = 0;
      else if (std::strcmp(c, "sdot") == 0 || std::strcmp(c, "dotprod") == 0) req = 1;
      else if (std::strcmp(c, "i8mm") == 0) req = 2;
    }
    return req < hw ? req : hw;
  }();
  return lvl;
}

// 0 = pure NEON fp32 FMA (always when !force_q8); 1 = single-plane q8_1 (when engine selects act_q8);
// 3 = 3-plane q8_1 (sub-variant via VX_ARM64_Q8=3 only after engine approves force_q8)
inline int arm64_q8_planes(bool force_q8) noexcept {
  if (!force_q8) return 0;
  if (const char* e = std::getenv("VX_ARM64_Q8")) {
    if (e[0] == '0') return 0;
    if (e[0] == '3') return 3;
  }
  return 1;
}

inline void neon_pf_bytes(const uint8_t* p, size_t n) {
  const uintptr_t a = reinterpret_cast<uintptr_t>(p) & ~uintptr_t{63}, e = reinterpret_cast<uintptr_t>(p) + n;
  for (uintptr_t q = a; q < e; q += 64) {
#if defined(_MSC_VER)
    __prefetch(reinterpret_cast<const void*>(q));
#else
    __builtin_prefetch(reinterpret_cast<const void*>(q), 0, 3);
#endif
  }
}

struct W32Neon {
  float32x4_t v[8];
};

struct S8Blk32 {
  int8x16_t q0;
  int8x16_t q1;
  float s0;
  float s1;
  float m0;
  float m1;
  bool has_min;
};

inline W32Neon load_w32_neon(const float* p) {
  W32Neon w;
  for (int k = 0; k < 8; ++k) w.v[k] = vld1q_f32(p + 4 * k);
  return w;
}

inline W32Neon neon_widen_s8(int8x16_t q0, int8x16_t q1, float s0, float s1) {
  const int16x8_t l0 = vmovl_s8(vget_low_s8(q0));
  const int16x8_t h0 = vmovl_s8(vget_high_s8(q0));
  const int16x8_t l1 = vmovl_s8(vget_low_s8(q1));
  const int16x8_t h1 = vmovl_s8(vget_high_s8(q1));
  const float32x4_t vs0 = vdupq_n_f32(s0), vs1 = vdupq_n_f32(s1);
  W32Neon w;
  w.v[0] = vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(l0))), vs0);
  w.v[1] = vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_high_s16(l0))), vs0);
  w.v[2] = vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(h0))), vs0);
  w.v[3] = vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_high_s16(h0))), vs0);
  w.v[4] = vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(l1))), vs1);
  w.v[5] = vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_high_s16(l1))), vs1);
  w.v[6] = vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(h1))), vs1);
  w.v[7] = vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_high_s16(h1))), vs1);
  return w;
}

inline W32Neon s8_to_w32_neon(const S8Blk32& b) {
  W32Neon w = neon_widen_s8(b.q0, b.q1, b.s0, b.s1);
  if (b.has_min) {
    const float32x4_t vm0 = vdupq_n_f32(b.m0), vm1 = vdupq_n_f32(b.m1);
    for (int k = 0; k < 4; ++k) w.v[k] = vaddq_f32(w.v[k], vm0);
    for (int k = 4; k < 8; ++k) w.v[k] = vaddq_f32(w.v[k], vm1);
  }
  return w;
}

// 4 x 7-bit ksigns_iq2xs lookup in 2 NEON vqtbl4q_u8 instructions (128B table in registers, 0 scalar table loads).
inline uint32_t neon_ksigns4(uint32_t i0, uint32_t i1, uint32_t i2, uint32_t i3) {
  const uint8_t* ks = vx::quant::ksigns_iq2xs;
  const uint8x16x4_t t_lo = {{vld1q_u8(ks), vld1q_u8(ks + 16), vld1q_u8(ks + 32), vld1q_u8(ks + 48)}};
  const uint8x16x4_t t_hi = {{vld1q_u8(ks + 64), vld1q_u8(ks + 80), vld1q_u8(ks + 96), vld1q_u8(ks + 112)}};
  const uint32_t packed = (i0 & 127u) | ((i1 & 127u) << 8) | ((i2 & 127u) << 16) | ((i3 & 127u) << 24);
  const uint8x16_t idx = vreinterpretq_u8_u32(vdupq_n_u32(packed));
  const uint8x16_t r = vorrq_u8(vqtbl4q_u8(t_lo, idx), vqtbl4q_u8(t_hi, vsubq_u8(idx, vdupq_n_u8(64))));
  return vgetq_lane_u32(vreinterpretq_u32_u8(r), 0);
}

inline void neon_apply_signs32(int8x16_t g0, int8x16_t g1, uint32_t sw, int8x16_t& q0, int8x16_t& q1) {
  alignas(16) static constexpr uint8_t kIdx0[16] = {0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1};
  alignas(16) static constexpr uint8_t kIdx1[16] = {2, 2, 2, 2, 2, 2, 2, 2, 3, 3, 3, 3, 3, 3, 3, 3};
  alignas(16) static constexpr uint8_t kBits[16] = {1, 2, 4, 8, 16, 32, 64, 128, 1, 2, 4, 8, 16, 32, 64, 128};
  const uint8x16_t sb = vreinterpretq_u8_u32(vdupq_n_u32(sw));
  const uint8x16_t bm = vld1q_u8(kBits);
  const uint8x16_t n0 = vtstq_u8(vqtbl1q_u8(sb, vld1q_u8(kIdx0)), bm);
  const uint8x16_t n1 = vtstq_u8(vqtbl1q_u8(sb, vld1q_u8(kIdx1)), bm);
  q0 = vbslq_s8(n0, vnegq_s8(g0), g0);
  q1 = vbslq_s8(n1, vnegq_s8(g1), g1);
}

inline void neon_scale_min_k4(int j, const uint8_t* q, uint8_t& d, uint8_t& m) {
  if (j < 4) {
    d = q[j] & 63;
    m = q[j + 4] & 63;
  } else {
    d = static_cast<uint8_t>((q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4));
    m = static_cast<uint8_t>((q[j + 4] >> 4) | ((q[j] >> 6) << 4));
  }
}

inline bool neon_has_s8_blk32(uint32_t t) {
  switch (t) {
    case kQ4_0: case kQ4_1: case kQ5_0: case kQ5_1: case kQ8_0: case kQ8_1:
    case kQ2_K: case kQ3_K: case kQ4_K: case kQ5_K: case kQ6_K: case kQ8_K:
    case kIQ2_XXS: case kIQ2_XS: case kIQ2_S: case kIQ3_XXS: case kIQ3_S:
    case kIQ4_NL: case kIQ4_XS: case kMXFP4: case kQ2_0:
      return true;
    default:
      return false;
  }
}

// Register-level NEON vectorized decoder for all integer/grid/K-quant formats (0 heap allocations).
inline S8Blk32 neon_dec_s8_blk32(uint32_t type, const uint8_t* row, int gi) {
  switch (type) {
    case kQ8_0: {
      const uint8_t* p = row + static_cast<size_t>(gi) * 34;
      const float d = quant::f16_to_f32(rd16(p));
      return {vld1q_s8(reinterpret_cast<const int8_t*>(p + 2)),
              vld1q_s8(reinterpret_cast<const int8_t*>(p + 18)), d, d, 0.f, 0.f, false};
    }
    case kQ8_1: {
      const uint8_t* p = row + static_cast<size_t>(gi) * 36;
      const float d = quant::f16_to_f32(rd16(p));
      return {vld1q_s8(reinterpret_cast<const int8_t*>(p + 4)),
              vld1q_s8(reinterpret_cast<const int8_t*>(p + 20)), d, d, 0.f, 0.f, false};
    }
    case kQ8_K: {
      const uint8_t* b = row + static_cast<size_t>(gi >> 3) * 292;
      float d;
      std::memcpy(&d, b, 4);
      const int8_t* qs = reinterpret_cast<const int8_t*>(b + 4 + (gi & 7) * 32);
      return {vld1q_s8(qs), vld1q_s8(qs + 16), d, d, 0.f, 0.f, false};
    }
    case kQ4_0: {
      const uint8_t* p = row + static_cast<size_t>(gi) * 18;
      const uint8x16_t qb = vld1q_u8(p + 2);
      const int8x16_t q0 = vsubq_s8(vreinterpretq_s8_u8(vandq_u8(qb, vdupq_n_u8(0x0f))), vdupq_n_s8(8));
      const int8x16_t q1 = vsubq_s8(vreinterpretq_s8_u8(vshrq_n_u8(qb, 4)), vdupq_n_s8(8));
      const float d = quant::f16_to_f32(rd16(p));
      return {q0, q1, d, d, 0.f, 0.f, false};
    }
    case kQ4_1: {
      const uint8_t* p = row + static_cast<size_t>(gi) * 20;
      const uint8x16_t qb = vld1q_u8(p + 4);
      const float d = quant::f16_to_f32(rd16(p)), m = quant::f16_to_f32(rd16(p + 2));
      return {vreinterpretq_s8_u8(vandq_u8(qb, vdupq_n_u8(0x0f))),
              vreinterpretq_s8_u8(vshrq_n_u8(qb, 4)), d, d, m, m, true};
    }
    case kQ5_0:
    case kQ5_1: {
      const bool has_m = (type == kQ5_1);
      const uint8_t* p = row + static_cast<size_t>(gi) * (has_m ? 24 : 22);
      const float d = quant::f16_to_f32(rd16(p));
      const float m = has_m ? quant::f16_to_f32(rd16(p + 2)) : 0.f;
      const uint32_t qh = rd32(p + (has_m ? 4 : 2));
      const uint8x16_t qb = vld1q_u8(p + (has_m ? 8 : 6));
      alignas(16) static constexpr uint8_t kIdx0[16] = {0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1};
      alignas(16) static constexpr uint8_t kIdx1[16] = {2, 2, 2, 2, 2, 2, 2, 2, 3, 3, 3, 3, 3, 3, 3, 3};
      alignas(16) static constexpr uint8_t kBits[16] = {1, 2, 4, 8, 16, 32, 64, 128, 1, 2, 4, 8, 16, 32, 64, 128};
      const uint8x16_t qhv = vreinterpretq_u8_u32(vdupq_n_u32(qh));
      const uint8x16_t bm = vld1q_u8(kBits), v16 = vdupq_n_u8(0x10);
      const uint8x16_t h0 = vandq_u8(vtstq_u8(vqtbl1q_u8(qhv, vld1q_u8(kIdx0)), bm), v16);
      const uint8x16_t h1 = vandq_u8(vtstq_u8(vqtbl1q_u8(qhv, vld1q_u8(kIdx1)), bm), v16);
      int8x16_t q0 = vreinterpretq_s8_u8(vorrq_u8(vandq_u8(qb, vdupq_n_u8(0x0f)), h0));
      int8x16_t q1 = vreinterpretq_s8_u8(vorrq_u8(vshrq_n_u8(qb, 4), h1));
      if (!has_m) {
        q0 = vsubq_s8(q0, vdupq_n_s8(16));
        q1 = vsubq_s8(q1, vdupq_n_s8(16));
      }
      return {q0, q1, d, d, m, m, has_m};
    }
    case kQ2_0: {
      const uint8_t* b = row + static_cast<size_t>(gi >> 1) * 18;
      const float d = quant::f16_to_f32(rd16(b));
      const uint8x16_t raw = vcombine_u8(vld1_u8(b + 2 + (gi & 1) * 8), vdup_n_u8(0));
      alignas(16) static constexpr uint8_t kRep0[16] = {0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3};
      alignas(16) static constexpr uint8_t kRep1[16] = {4, 4, 4, 4, 5, 5, 5, 5, 6, 6, 6, 6, 7, 7, 7, 7};
      alignas(16) static constexpr int8_t kSh[16] = {0, -2, -4, -6, 0, -2, -4, -6, 0, -2, -4, -6, 0, -2, -4, -6};
      const int8x16_t sh = vld1q_s8(kSh);
      const uint8x16_t m3 = vdupq_n_u8(3);
      const int8x16_t q0 = vsubq_s8(vreinterpretq_s8_u8(vandq_u8(vshlq_u8(vqtbl1q_u8(raw, vld1q_u8(kRep0)), sh), m3)), vdupq_n_s8(1));
      const int8x16_t q1 = vsubq_s8(vreinterpretq_s8_u8(vandq_u8(vshlq_u8(vqtbl1q_u8(raw, vld1q_u8(kRep1)), sh), m3)), vdupq_n_s8(1));
      return {q0, q1, d, d, 0.f, 0.f, false};
    }
    case kIQ4_NL: {
      const uint8_t* p = row + static_cast<size_t>(gi) * 18;
      const int8x16_t kv = vld1q_s8(vx::quant::kvalues_iq4nl);
      const uint8x16_t qb = vld1q_u8(p + 2);
      const float d = quant::f16_to_f32(rd16(p));
      return {vqtbl1q_s8(kv, vandq_u8(qb, vdupq_n_u8(0x0f))),
              vqtbl1q_s8(kv, vshrq_n_u8(qb, 4)), d, d, 0.f, 0.f, false};
    }
    case kMXFP4: {
      const uint8_t* p = row + static_cast<size_t>(gi) * 17;
      const int8x16_t kv = vld1q_s8(vx::quant::nvfp::kMxfp4Val2);
      const uint8x16_t qb = vld1q_u8(p + 1);
      const float d = vx::quant::nvfp::ue8m0_to_f32_half(p[0]);
      return {vqtbl1q_s8(kv, vandq_u8(qb, vdupq_n_u8(0x0f))),
              vqtbl1q_s8(kv, vshrq_n_u8(qb, 4)), d, d, 0.f, 0.f, false};
    }
    case kIQ4_XS: {
      const uint8_t* b = row + static_cast<size_t>(gi >> 3) * 136;
      const int ib = gi & 7;
      const float d = quant::f16_to_f32(rd16(b));
      const uint16_t sh = rd16(b + 2);
      const int ls = ((b[4 + ib / 2] >> (4 * (ib & 1))) & 0xF) | (((sh >> (2 * ib)) & 3) << 4);
      const float dl = d * static_cast<float>(ls - 32);
      const int8x16_t kv = vld1q_s8(vx::quant::kvalues_iq4nl);
      const uint8x16_t qb = vld1q_u8(b + 8 + 16 * ib);
      return {vqtbl1q_s8(kv, vandq_u8(qb, vdupq_n_u8(0x0f))),
              vqtbl1q_s8(kv, vshrq_n_u8(qb, 4)), dl, dl, 0.f, 0.f, false};
    }
    case kQ2_K: {
      const uint8_t* b = row + static_cast<size_t>(gi >> 3) * 84;
      const int ib = gi & 7, n = ib >> 2, j = ib & 3;
      const float dall = quant::f16_to_f32(rd16(b + 80)), dmin = quant::f16_to_f32(rd16(b + 82));
      const uint8_t s_lo = b[2 * ib], s_hi = b[2 * ib + 1];
      const uint8_t* qs = b + 16 + 32 * n;
      const int8x16_t sh = vdupq_n_s8(static_cast<int8_t>(-2 * j));
      const uint8x16_t m3 = vdupq_n_u8(3);
      const int8x16_t q0 = vreinterpretq_s8_u8(vandq_u8(vshlq_u8(vld1q_u8(qs), sh), m3));
      const int8x16_t q1 = vreinterpretq_s8_u8(vandq_u8(vshlq_u8(vld1q_u8(qs + 16), sh), m3));
      return {q0, q1, dall * static_cast<float>(s_lo & 0xF), dall * static_cast<float>(s_hi & 0xF),
              -dmin * static_cast<float>(s_lo >> 4), -dmin * static_cast<float>(s_hi >> 4), true};
    }
    case kQ3_K: {
      const uint8_t* b = row + static_cast<size_t>(gi >> 3) * 110;
      const int sub = gi & 7, n = sub >> 2, j = sub & 3;
      const uint8_t* sc = b + 96;
      auto unpack_sc = [&](int is) -> int {
        if (is < 4) return (sc[is] & 0xF) | (((sc[is + 8] >> 0) & 3) << 4);
        if (is < 8) return (sc[is] & 0xF) | (((sc[is + 4] >> 2) & 3) << 4);
        if (is < 12) return (sc[is - 8] >> 4) | (((sc[is] >> 4) & 3) << 4);
        return (sc[is - 8] >> 4) | (((sc[is - 4] >> 6) & 3) << 4);
      };
      const float dall = quant::f16_to_f32(rd16(b + 108));
      const float dl0 = dall * static_cast<float>(unpack_sc(2 * sub) - 32);
      const float dl1 = dall * static_cast<float>(unpack_sc(2 * sub + 1) - 32);
      const uint8_t* qs = b + 32 + 32 * n;
      const int8x16_t sh = vdupq_n_s8(static_cast<int8_t>(-2 * j));
      const uint8x16_t um = vdupq_n_u8(static_cast<uint8_t>(1u << sub)), m3 = vdupq_n_u8(3), v4 = vdupq_n_u8(4);
      const uint8x16_t sub0 = vandq_u8(vmvnq_u8(vtstq_u8(vld1q_u8(b), um)), v4);
      const uint8x16_t sub1 = vandq_u8(vmvnq_u8(vtstq_u8(vld1q_u8(b + 16), um)), v4);
      const int8x16_t q0 = vsubq_s8(vreinterpretq_s8_u8(vandq_u8(vshlq_u8(vld1q_u8(qs), sh), m3)), vreinterpretq_s8_u8(sub0));
      const int8x16_t q1 = vsubq_s8(vreinterpretq_s8_u8(vandq_u8(vshlq_u8(vld1q_u8(qs + 16), sh), m3)), vreinterpretq_s8_u8(sub1));
      return {q0, q1, dl0, dl1, 0.f, 0.f, false};
    }
    case kQ4_K: {
      const uint8_t* b = row + static_cast<size_t>(gi >> 3) * 144;
      const int ib = gi & 7;
      const float d = quant::f16_to_f32(rd16(b)), mn = quant::f16_to_f32(rd16(b + 2));
      uint8_t sc_b, mn_b;
      neon_scale_min_k4(ib, b + 4, sc_b, mn_b);
      const uint8_t* q = b + 16 + 32 * (ib >> 1);
      const uint8x16_t qb0 = vld1q_u8(q), qb1 = vld1q_u8(q + 16);
      const int8x16_t q0 = vreinterpretq_s8_u8((ib & 1) ? vshrq_n_u8(qb0, 4) : vandq_u8(qb0, vdupq_n_u8(0x0f)));
      const int8x16_t q1 = vreinterpretq_s8_u8((ib & 1) ? vshrq_n_u8(qb1, 4) : vandq_u8(qb1, vdupq_n_u8(0x0f)));
      const float dl = d * static_cast<float>(sc_b), ml = -mn * static_cast<float>(mn_b);
      return {q0, q1, dl, dl, ml, ml, true};
    }
    case kQ5_K: {
      const uint8_t* b = row + static_cast<size_t>(gi >> 3) * 176;
      const int ib = gi & 7;
      const float d = quant::f16_to_f32(rd16(b)), mn = quant::f16_to_f32(rd16(b + 2));
      uint8_t sc_b, mn_b;
      neon_scale_min_k4(ib, b + 4, sc_b, mn_b);
      const uint8_t* ql = b + 48 + 32 * (ib >> 1);
      const uint8x16_t ql0 = vld1q_u8(ql), ql1 = vld1q_u8(ql + 16);
      const uint8x16_t qh0 = vld1q_u8(b + 16), qh1 = vld1q_u8(b + 32);
      const uint8x16_t ubit = vdupq_n_u8(static_cast<uint8_t>(1u << ib)), v16 = vdupq_n_u8(16);
      const uint8x16_t l0 = (ib & 1) ? vshrq_n_u8(ql0, 4) : vandq_u8(ql0, vdupq_n_u8(0x0f));
      const uint8x16_t l1 = (ib & 1) ? vshrq_n_u8(ql1, 4) : vandq_u8(ql1, vdupq_n_u8(0x0f));
      const int8x16_t q0 = vreinterpretq_s8_u8(vorrq_u8(l0, vandq_u8(vtstq_u8(qh0, ubit), v16)));
      const int8x16_t q1 = vreinterpretq_s8_u8(vorrq_u8(l1, vandq_u8(vtstq_u8(qh1, ubit), v16)));
      const float dl = d * static_cast<float>(sc_b), ml = -mn * static_cast<float>(mn_b);
      return {q0, q1, dl, dl, ml, ml, true};
    }
    case kQ6_K: {
      const uint8_t* b = row + static_cast<size_t>(gi >> 3) * 210;
      const int ib = gi & 7, half128 = ib >> 2, quad = ib & 3;
      const uint8_t* ql = b + 64 * half128 + ((quad & 1) ? 32 : 0);
      const uint8_t* qh = b + 128 + 32 * half128;
      const int8_t* sc = reinterpret_cast<const int8_t*>(b + 192) + 8 * half128 + 2 * quad;
      const float d = quant::f16_to_f32(rd16(b + 208));
      const uint8x16_t ql0 = vld1q_u8(ql), ql1 = vld1q_u8(ql + 16);
      const uint8x16_t l0 = (quad >= 2) ? vshrq_n_u8(ql0, 4) : vandq_u8(ql0, vdupq_n_u8(0x0f));
      const uint8x16_t l1 = (quad >= 2) ? vshrq_n_u8(ql1, 4) : vandq_u8(ql1, vdupq_n_u8(0x0f));
      const int8x16_t hsh = vdupq_n_s8(static_cast<int8_t>(4 - 2 * quad));
      const uint8x16_t m30 = vdupq_n_u8(0x30);
      const uint8x16_t h0 = vandq_u8(vshlq_u8(vld1q_u8(qh), hsh), m30);
      const uint8x16_t h1 = vandq_u8(vshlq_u8(vld1q_u8(qh + 16), hsh), m30);
      const int8x16_t q0 = vsubq_s8(vreinterpretq_s8_u8(vorrq_u8(l0, h0)), vdupq_n_s8(32));
      const int8x16_t q1 = vsubq_s8(vreinterpretq_s8_u8(vorrq_u8(l1, h1)), vdupq_n_s8(32));
      return {q0, q1, d * static_cast<float>(sc[0]), d * static_cast<float>(sc[1]), 0.f, 0.f, false};
    }
    case kIQ3_S: {
      const uint8_t* b = row + static_cast<size_t>(gi >> 3) * 110;
      const int ib = gi & 7;
      const float d = quant::f16_to_f32(rd16(b));
      const uint8_t* qs = b + 2 + 8 * ib;
      const uint32_t h = b[66 + ib], sw = rd32(b + 74 + 4 * ib);
      const uint8_t scb = b[106 + (ib >> 1)];
      const float db = d * static_cast<float>(1 + 2 * ((ib & 1) ? (scb >> 4) : (scb & 0xF)));
      const uint32_t* G = vx::quant::iq3s_grid;
      const uint32x4_t u0 = {G[qs[0] | ((h << 8) & 256)], G[qs[1] | ((h << 7) & 256)],
                             G[qs[2] | ((h << 6) & 256)], G[qs[3] | ((h << 5) & 256)]};
      const uint32x4_t u1 = {G[qs[4] | ((h << 4) & 256)], G[qs[5] | ((h << 3) & 256)],
                             G[qs[6] | ((h << 2) & 256)], G[qs[7] | ((h << 1) & 256)]};
      int8x16_t q0, q1;
      neon_apply_signs32(vreinterpretq_s8_u32(u0), vreinterpretq_s8_u32(u1), sw, q0, q1);
      return {q0, q1, db, db, 0.f, 0.f, false};
    }
    case kIQ3_XXS: {
      const uint8_t* b = row + static_cast<size_t>(gi >> 3) * 98;
      const int ib = gi & 7;
      const float d = quant::f16_to_f32(rd16(b));
      const uint8_t* qs = b + 2 + 8 * ib;
      const uint32_t aux = rd32(b + 66 + 4 * ib);
      const float db = d * (0.5f + static_cast<float>(aux >> 28)) * 0.5f;
      const uint32_t sw = neon_ksigns4(aux & 127u, (aux >> 7) & 127u, (aux >> 14) & 127u, (aux >> 21) & 127u);
      const uint32_t* G = vx::quant::iq3xxs_grid;
      const uint32x4_t u0 = {G[qs[0]], G[qs[1]], G[qs[2]], G[qs[3]]};
      const uint32x4_t u1 = {G[qs[4]], G[qs[5]], G[qs[6]], G[qs[7]]};
      int8x16_t q0, q1;
      neon_apply_signs32(vreinterpretq_s8_u32(u0), vreinterpretq_s8_u32(u1), sw, q0, q1);
      return {q0, q1, db, db, 0.f, 0.f, false};
    }
    case kIQ2_S: {
      const uint8_t* b = row + static_cast<size_t>(gi >> 3) * 82;
      const int ib = gi & 7;
      const float d = quant::f16_to_f32(rd16(b));
      const uint8_t* qs = b + 2 + 4 * ib;
      const uint32_t sw = rd32(b + 34 + 4 * ib), h = b[66 + ib];
      const uint8_t scb = b[74 + ib];
      const float db0 = d * (0.5f + static_cast<float>(scb & 0xF)) * 0.25f;
      const float db1 = d * (0.5f + static_cast<float>(scb >> 4)) * 0.25f;
      const uint64_t* G = vx::quant::iq2s_grid;
      const uint64x2_t u0 = {G[qs[0] | ((h << 8) & 0x300)], G[qs[1] | ((h << 6) & 0x300)]};
      const uint64x2_t u1 = {G[qs[2] | ((h << 4) & 0x300)], G[qs[3] | ((h << 2) & 0x300)]};
      int8x16_t q0, q1;
      neon_apply_signs32(vreinterpretq_s8_u64(u0), vreinterpretq_s8_u64(u1), sw, q0, q1);
      return {q0, q1, db0, db1, 0.f, 0.f, false};
    }
    case kIQ2_XS: {
      const uint8_t* b = row + static_cast<size_t>(gi >> 3) * 74;
      const int ib = gi & 7;
      const float d = quant::f16_to_f32(rd16(b));
      const uint64_t qw = rd64_le(b + 2 + 8 * ib);
      const uint32_t q0w = static_cast<uint32_t>(qw & 0xffffu), q1w = static_cast<uint32_t>((qw >> 16) & 0xffffu),
                     q2w = static_cast<uint32_t>((qw >> 32) & 0xffffu), q3w = static_cast<uint32_t>(qw >> 48);
      const uint32_t sw = neon_ksigns4(q0w >> 9, q1w >> 9, q2w >> 9, q3w >> 9);
      const uint8_t scb = b[66 + ib];
      const float db0 = d * (0.5f + static_cast<float>(scb & 0xF)) * 0.25f;
      const float db1 = d * (0.5f + static_cast<float>(scb >> 4)) * 0.25f;
      const uint64_t* G = vx::quant::iq2xs_grid;
      const uint64x2_t u0 = {G[q0w & 511u], G[q1w & 511u]};
      const uint64x2_t u1 = {G[q2w & 511u], G[q3w & 511u]};
      int8x16_t q0, q1;
      neon_apply_signs32(vreinterpretq_s8_u64(u0), vreinterpretq_s8_u64(u1), sw, q0, q1);
      return {q0, q1, db0, db1, 0.f, 0.f, false};
    }
    default: {  // kIQ2_XXS
      const uint8_t* b = row + static_cast<size_t>(gi >> 3) * 66;
      const int ib = gi & 7;
      const float d = quant::f16_to_f32(rd16(b));
      const uint8_t* aux8 = b + 2 + 8 * ib;
      const uint32_t a1 = rd32(aux8 + 4);
      const float db = d * (0.5f + static_cast<float>(a1 >> 28)) * 0.25f;
      const uint32_t sw = neon_ksigns4(a1 & 127u, (a1 >> 7) & 127u, (a1 >> 14) & 127u, (a1 >> 21) & 127u);
      const uint64_t* G = vx::quant::iq2xxs_grid;
      const uint64x2_t u0 = {G[aux8[0]], G[aux8[1]]};
      const uint64x2_t u1 = {G[aux8[2]], G[aux8[3]]};
      int8x16_t q0, q1;
      neon_apply_signs32(vreinterpretq_s8_u64(u0), vreinterpretq_s8_u64(u1), sw, q0, q1);
      return {q0, q1, db, db, 0.f, 0.f, false};
    }
  }
}

inline S8Blk32 neon_dec_s8_r4(uint32_t t, const uint8_t* codes_sb, const uint8_t* hdr_sb, int hb, int ib) {
  const int8x16_t vt = vld1q_s8(vtab(t));
  const uint8x16_t b0 = vld1q_u8(codes_sb + 32 * (ib / 2));
  const uint8x16_t b1 = vld1q_u8(codes_sb + 32 * (ib / 2) + 16);
  const uint8x16_t n0 = (ib & 1) ? vshrq_n_u8(b0, 4) : vandq_u8(b0, vdupq_n_u8(0x0f));
  const uint8x16_t n1 = (ib & 1) ? vshrq_n_u8(b1, 4) : vandq_u8(b1, vdupq_n_u8(0x0f));
  const float d = quant::f16_to_f32(rd16(hdr_sb));
  uint64_t sc = 0;
  if (hb == 10) std::memcpy(&sc, hdr_sb + 2, 8);
  else std::memcpy(&sc, hdr_sb + 2, 4);
  return {vqtbl1q_s8(vt, n0), vqtbl1q_s8(vt, n1), r4_db(t, d, sc, ib, 0), r4_db(t, d, sc, ib, 1), 0.f, 0.f, false};
}

inline bool neon_has_blk32(uint32_t type) {
  return type == 0 || type == 1 || type == kBF16 || neon_has_s8_blk32(type);
}

inline W32Neon neon_dec_blk32(uint32_t type, const uint8_t* row, int gi) {
  if (type == 0) return load_w32_neon(reinterpret_cast<const float*>(row) + static_cast<size_t>(gi) * 32);
  if (type == 1) {
    const uint8_t* p = row + static_cast<size_t>(gi) * 64;
    alignas(16) float tmp[32];
    for (int j = 0; j < 32; ++j) tmp[j] = quant::f16_to_f32(rd16(p + 2 * j));
    return load_w32_neon(tmp);
  }
  if (type == kBF16) {
    const uint8_t* p = row + static_cast<size_t>(gi) * 64;
    W32Neon w;
    for (int k = 0; k < 4; ++k) {
      const uint16x8_t h = vld1q_u16(reinterpret_cast<const uint16_t*>(p + 16 * k));
      w.v[2 * k] = vreinterpretq_f32_u32(vshll_n_u16(vget_low_u16(h), 16));
      w.v[2 * k + 1] = vreinterpretq_f32_u32(vshll_n_u16(vget_high_u16(h), 16));
    }
    return w;
  }
  return s8_to_w32_neon(neon_dec_s8_blk32(type, row, gi));
}

inline W32Neon neon_dec_r4(uint32_t t, const uint8_t* codes_sb, const uint8_t* hdr_sb, int hb, int ib) {
  return s8_to_w32_neon(neon_dec_s8_r4(t, codes_sb, hdr_sb, hb, ib));
}

// ---- Stack-local q8_1 activation quantizers (0 heap allocations) ------------------------------------------------
struct BlkQ8_1 {
  int8_t q[32];
  float d;
  float sum0;
  float sum1;
  float pad;
};  // 48 B

inline void quantize_blk_q8_1_planes(const float* xt, BlkQ8_1* out, int nplanes) {
  float32x4_t v[8];
  for (int k = 0; k < 8; ++k) v[k] = vld1q_f32(xt + 4 * k);
  const float sum0 = vaddvq_f32(vaddq_f32(vaddq_f32(v[0], v[1]), vaddq_f32(v[2], v[3])));
  const float sum1 = vaddvq_f32(vaddq_f32(vaddq_f32(v[4], v[5]), vaddq_f32(v[6], v[7])));
  float32x4_t m0 = vmaxq_f32(vmaxq_f32(vabsq_f32(v[0]), vabsq_f32(v[1])), vmaxq_f32(vabsq_f32(v[2]), vabsq_f32(v[3])));
  float32x4_t m1 = vmaxq_f32(vmaxq_f32(vabsq_f32(v[4]), vabsq_f32(v[5])), vmaxq_f32(vabsq_f32(v[6]), vabsq_f32(v[7])));
  const float amax = vmaxvq_f32(vmaxq_f32(m0, m1));
  if (amax <= 0.f) {
    for (int p = 0; p < nplanes; ++p) std::memset(&out[p], 0, sizeof(BlkQ8_1));
    return;
  }
  float d = amax * (1.0f / 127.0f);
  float inv = 127.0f / amax;
  for (int p = 0; p < nplanes; ++p) {
    const float32x4_t vinv = vdupq_n_f32(inv), vd = vdupq_n_f32(d);
    int32x4_t qi[8];
    for (int k = 0; k < 8; ++k) qi[k] = vcvtnq_s32_f32(vmulq_f32(v[k], vinv));
    const int16x8_t s01 = vcombine_s16(vqmovn_s32(qi[0]), vqmovn_s32(qi[1]));
    const int16x8_t s23 = vcombine_s16(vqmovn_s32(qi[2]), vqmovn_s32(qi[3]));
    const int16x8_t s45 = vcombine_s16(vqmovn_s32(qi[4]), vqmovn_s32(qi[5]));
    const int16x8_t s67 = vcombine_s16(vqmovn_s32(qi[6]), vqmovn_s32(qi[7]));
    vst1q_s8(out[p].q, vcombine_s8(vqmovn_s16(s01), vqmovn_s16(s23)));
    vst1q_s8(out[p].q + 16, vcombine_s8(vqmovn_s16(s45), vqmovn_s16(s67)));
    out[p].d = d;
    out[p].sum0 = (p == 0) ? sum0 : 0.f;
    out[p].sum1 = (p == 0) ? sum1 : 0.f;
    out[p].pad = 0.f;
    if (p + 1 < nplanes) {
      for (int k = 0; k < 8; ++k) v[k] = vfmsq_f32(v[k], vd, vcvtq_f32_s32(qi[k]));
      d *= (1.0f / 254.0f);
      inv = 1.0f / d;
    }
  }
}

// ---- SDOT (`vdotq_s32`) kernels ---------------------------------------------------------------------------------
#if defined(__clang__) && defined(__aarch64__)
#pragma clang attribute push(__attribute__((target("dotprod"))), apply_to = function)
#elif defined(__GNUC__) && defined(__aarch64__)
#pragma GCC push_options
#pragma GCC target("+dotprod")
#endif

template <int T, int NP>
inline void accum_sdot_row1(const S8Blk32& w, const BlkQ8_1 xq[T][NP], float* acc) {
  const bool same_s = (w.s0 == w.s1);
  for (int t = 0; t < T; ++t) {
    float s = acc[t];
    if (w.has_min) s += w.m0 * xq[t][0].sum0 + w.m1 * xq[t][0].sum1;
    for (int p = 0; p < NP; ++p) {
      const int8x16_t a0 = vld1q_s8(xq[t][p].q), a1 = vld1q_s8(xq[t][p].q + 16);
      const float dx = xq[t][p].d;
      if (same_s) {
        const int32_t d32 = vaddvq_s32(vdotq_s32(vdotq_s32(vdupq_n_s32(0), w.q0, a0), w.q1, a1));
        s += static_cast<float>(d32) * (w.s0 * dx);
      } else {
        const int32_t d0 = vaddvq_s32(vdotq_s32(vdupq_n_s32(0), w.q0, a0));
        const int32_t d1 = vaddvq_s32(vdotq_s32(vdupq_n_s32(0), w.q1, a1));
        s = s + static_cast<float>(d0) * (w.s0 * dx) + static_cast<float>(d1) * (w.s1 * dx);
      }
    }
    acc[t] = s;
  }
}

#if defined(__clang__) && defined(__aarch64__)
#pragma clang attribute pop
#elif defined(__GNUC__) && defined(__aarch64__)
#pragma GCC pop_options
#endif

// ---- I8MM (`vmmlaq_s32`) 2x2 matrix-multiply kernels (Linux/Apple GCC & Clang) ----------------------------------
#if defined(__aarch64__) && (defined(__GNUC__) || defined(__clang__))
#if defined(__clang__)
#pragma clang attribute push(__attribute__((target("dotprod,i8mm"))), apply_to = function)
#else
#pragma GCC push_options
#pragma GCC target("+dotprod+i8mm")
#endif

inline int32x4_t smmla_16_2x2(int32x4_t c, int8x16_t w0, int8x16_t w1, int8x16_t x0, int8x16_t x1) {
  const int8x16_t alo = vreinterpretq_s8_s64(vzip1q_s64(vreinterpretq_s64_s8(w0), vreinterpretq_s64_s8(w1)));
  const int8x16_t ahi = vreinterpretq_s8_s64(vzip2q_s64(vreinterpretq_s64_s8(w0), vreinterpretq_s64_s8(w1)));
  const int8x16_t blo = vreinterpretq_s8_s64(vzip1q_s64(vreinterpretq_s64_s8(x0), vreinterpretq_s64_s8(x1)));
  const int8x16_t bhi = vreinterpretq_s8_s64(vzip2q_s64(vreinterpretq_s64_s8(x0), vreinterpretq_s64_s8(x1)));
  return vmmlaq_s32(vmmlaq_s32(c, alo, blo), ahi, bhi);
}

// 2 weight rows (wA, wB) x T tokens simultaneously via vmmlaq_s32 (100% batch-invariant across T).
template <int T, int NP>
inline void accum_i8mm_row2(const S8Blk32& wA, const S8Blk32& wB, const BlkQ8_1 xq[T][NP], float* accA, float* accB) {
  const bool same_s = (wA.s0 == wA.s1) && (wB.s0 == wB.s1);
  if (wA.has_min) {
    for (int t = 0; t < T; ++t) {
      accA[t] += wA.m0 * xq[t][0].sum0 + wA.m1 * xq[t][0].sum1;
      accB[t] += wB.m0 * xq[t][0].sum0 + wB.m1 * xq[t][0].sum1;
    }
  }
  int t = 0;
  for (; t + 1 < T; t += 2) {
    for (int p = 0; p < NP; ++p) {
      const int8x16_t x0_0 = vld1q_s8(xq[t][p].q), x0_1 = vld1q_s8(xq[t][p].q + 16);
      const int8x16_t x1_0 = vld1q_s8(xq[t + 1][p].q), x1_1 = vld1q_s8(xq[t + 1][p].q + 16);
      const float dx0 = xq[t][p].d, dx1 = xq[t + 1][p].d;
      if (same_s) {
        int32x4_t c = smmla_16_2x2(vdupq_n_s32(0), wA.q0, wB.q0, x0_0, x1_0);
        c = smmla_16_2x2(c, wA.q1, wB.q1, x0_1, x1_1);
        accA[t] += static_cast<float>(vgetq_lane_s32(c, 0)) * (wA.s0 * dx0);
        accA[t + 1] += static_cast<float>(vgetq_lane_s32(c, 1)) * (wA.s0 * dx1);
        accB[t] += static_cast<float>(vgetq_lane_s32(c, 2)) * (wB.s0 * dx0);
        accB[t + 1] += static_cast<float>(vgetq_lane_s32(c, 3)) * (wB.s0 * dx1);
      } else {
        const int32x4_t c0 = smmla_16_2x2(vdupq_n_s32(0), wA.q0, wB.q0, x0_0, x1_0);
        const int32x4_t c1 = smmla_16_2x2(vdupq_n_s32(0), wA.q1, wB.q1, x0_1, x1_1);
        accA[t] = accA[t] + static_cast<float>(vgetq_lane_s32(c0, 0)) * (wA.s0 * dx0)
                          + static_cast<float>(vgetq_lane_s32(c1, 0)) * (wA.s1 * dx0);
        accA[t + 1] = accA[t + 1] + static_cast<float>(vgetq_lane_s32(c0, 1)) * (wA.s0 * dx1)
                                  + static_cast<float>(vgetq_lane_s32(c1, 1)) * (wA.s1 * dx1);
        accB[t] = accB[t] + static_cast<float>(vgetq_lane_s32(c0, 2)) * (wB.s0 * dx0)
                          + static_cast<float>(vgetq_lane_s32(c1, 2)) * (wB.s1 * dx0);
        accB[t + 1] = accB[t + 1] + static_cast<float>(vgetq_lane_s32(c0, 3)) * (wB.s0 * dx1)
                                  + static_cast<float>(vgetq_lane_s32(c1, 3)) * (wB.s1 * dx1);
      }
    }
  }
  if (t < T) {
    // Odd remaining token (including T == 1): pair planes (p, p+1) in B's two columns for full 2x2 SMMLA utilization!
    int p = 0;
    for (; p + 1 < NP; p += 2) {
      const int8x16_t xp0_0 = vld1q_s8(xq[t][p].q), xp0_1 = vld1q_s8(xq[t][p].q + 16);
      const int8x16_t xp1_0 = vld1q_s8(xq[t][p + 1].q), xp1_1 = vld1q_s8(xq[t][p + 1].q + 16);
      const float dx0 = xq[t][p].d, dx1 = xq[t][p + 1].d;
      if (same_s) {
        int32x4_t c = smmla_16_2x2(vdupq_n_s32(0), wA.q0, wB.q0, xp0_0, xp1_0);
        c = smmla_16_2x2(c, wA.q1, wB.q1, xp0_1, xp1_1);
        accA[t] = accA[t] + static_cast<float>(vgetq_lane_s32(c, 0)) * (wA.s0 * dx0)
                          + static_cast<float>(vgetq_lane_s32(c, 1)) * (wA.s0 * dx1);
        accB[t] = accB[t] + static_cast<float>(vgetq_lane_s32(c, 2)) * (wB.s0 * dx0)
                          + static_cast<float>(vgetq_lane_s32(c, 3)) * (wB.s0 * dx1);
      } else {
        const int32x4_t c0 = smmla_16_2x2(vdupq_n_s32(0), wA.q0, wB.q0, xp0_0, xp1_0);
        const int32x4_t c1 = smmla_16_2x2(vdupq_n_s32(0), wA.q1, wB.q1, xp0_1, xp1_1);
        accA[t] = accA[t] + static_cast<float>(vgetq_lane_s32(c0, 0)) * (wA.s0 * dx0)
                          + static_cast<float>(vgetq_lane_s32(c1, 0)) * (wA.s1 * dx0)
                          + static_cast<float>(vgetq_lane_s32(c0, 1)) * (wA.s0 * dx1)
                          + static_cast<float>(vgetq_lane_s32(c1, 1)) * (wA.s1 * dx1);
        accB[t] = accB[t] + static_cast<float>(vgetq_lane_s32(c0, 2)) * (wB.s0 * dx0)
                          + static_cast<float>(vgetq_lane_s32(c1, 2)) * (wB.s1 * dx0)
                          + static_cast<float>(vgetq_lane_s32(c0, 3)) * (wB.s0 * dx1)
                          + static_cast<float>(vgetq_lane_s32(c1, 3)) * (wB.s1 * dx1);
      }
    }
    for (; p < NP; ++p) {
      const int8x16_t x0 = vld1q_s8(xq[t][p].q), x1 = vld1q_s8(xq[t][p].q + 16), z = vdupq_n_s8(0);
      const float dx = xq[t][p].d;
      if (same_s) {
        int32x4_t c = smmla_16_2x2(vdupq_n_s32(0), wA.q0, wB.q0, x0, z);
        c = smmla_16_2x2(c, wA.q1, wB.q1, x1, z);
        accA[t] += static_cast<float>(vgetq_lane_s32(c, 0)) * (wA.s0 * dx);
        accB[t] += static_cast<float>(vgetq_lane_s32(c, 2)) * (wB.s0 * dx);
      } else {
        const int32x4_t c0 = smmla_16_2x2(vdupq_n_s32(0), wA.q0, wB.q0, x0, z);
        const int32x4_t c1 = smmla_16_2x2(vdupq_n_s32(0), wA.q1, wB.q1, x1, z);
        accA[t] = accA[t] + static_cast<float>(vgetq_lane_s32(c0, 0)) * (wA.s0 * dx)
                          + static_cast<float>(vgetq_lane_s32(c1, 0)) * (wA.s1 * dx);
        accB[t] = accB[t] + static_cast<float>(vgetq_lane_s32(c0, 2)) * (wB.s0 * dx)
                          + static_cast<float>(vgetq_lane_s32(c1, 2)) * (wB.s1 * dx);
      }
    }
  }
}

#if defined(__clang__)
#pragma clang attribute pop
#else
#pragma GCC pop_options
#endif
#endif  // __aarch64__ && (GNUC || clang)

// Stack-tiled SDOT / I8MM gate_up & down drivers (kQ8Tile = 80 blocks = 2560 cols -> 0 heap allocations for any ncols).
constexpr int kArmQ8Tile = 80;

template <int T, int NP>
void gu_rows_sdot_i8mm(const GuWeights& w, int nn, int ncols, const float* x, int ldx, float* g_out, float* u_out, int arm_isa) {
  const bool l4 = !w.r4 && kern::lane::is_lane(static_cast<int>(w.type));
  const uint32_t bt = static_cast<uint32_t>(kern::lane::base(static_cast<int>(w.type)));
  const int nsb = ncols / 256, ng = ncols / 32;
  const int hb = w.r4 ? r4_header_bytes(bt) : 0;
  float g_acc[kChunk][T] = {}, u_acc[kChunk][T] = {};
  alignas(16) BlkQ8_1 xq_tile[kArmQ8Tile][T][NP];
  alignas(16) uint8_t canonA[10 * 110], canonB[10 * 110];

  for (int g0 = 0; g0 < ng; g0 += kArmQ8Tile) {
    const int gn = (ng - g0 < kArmQ8Tile) ? (ng - g0) : kArmQ8Tile;
    for (int gi = 0; gi < gn; ++gi)
      for (int t = 0; t < T; ++t)
        quantize_blk_q8_1_planes(x + static_cast<size_t>(t) * ldx + static_cast<size_t>(g0 + gi) * 32, xq_tile[gi][t], NP);

    for (int which = 0; which < 2; ++which) {
      const uint8_t* base = which ? w.up : w.gate;
      const uint8_t* hbase = which ? w.up_hdr : w.gate_hdr;
      auto& out_acc = which ? u_acc : g_acc;
      auto dec_one = [&](int row_idx, const uint8_t* cbuf, int gi_abs) -> S8Blk32 {
        if (w.r4) {
          const uint8_t* crow = base + static_cast<size_t>(row_idx) * ncols / 2;
          const uint8_t* hrow = hbase + static_cast<size_t>(row_idx) * nsb * hb;
          return neon_dec_s8_r4(bt, crow + 128 * (gi_abs >> 3), hrow + hb * (gi_abs >> 3), hb, gi_abs & 7);
        }
        const uint8_t* rptr = l4 ? cbuf : (base + static_cast<size_t>(row_idx) * w.rb);
        return neon_dec_s8_blk32(bt, rptr, gi_abs);
      };
      int n = 0;
#if defined(__aarch64__) && (defined(__GNUC__) || defined(__clang__))
      if (arm_isa >= 2) {
        for (; n + 1 < nn; n += 2) {
          if (l4) {
            kern::lane::canonical_row(static_cast<int>(bt), base, n, canonA);
            kern::lane::canonical_row(static_cast<int>(bt), base, n + 1, canonB);
          } else if (!w.r4 && g_pf_gu > 0 && g0 == 0 && n + g_pf_gu + 1 < nn) {
            neon_pf_bytes(base + static_cast<size_t>(n + g_pf_gu) * w.rb, 2 * w.rb);
          }
          for (int gi = 0; gi < gn; ++gi) {
            accum_i8mm_row2<T, NP>(dec_one(n, canonA, g0 + gi), dec_one(n + 1, canonB, g0 + gi),
                                   xq_tile[gi], out_acc[n], out_acc[n + 1]);
          }
        }
      }
#else
      (void)arm_isa;
      (void)canonB;
#endif
      for (; n < nn; ++n) {
        if (l4) kern::lane::canonical_row(static_cast<int>(bt), base, n, canonA);
        else if (!w.r4 && g_pf_gu > 0 && g0 == 0 && n + g_pf_gu < nn) neon_pf_bytes(base + static_cast<size_t>(n + g_pf_gu) * w.rb, w.rb);
        for (int gi = 0; gi < gn; ++gi)
          accum_sdot_row1<T, NP>(dec_one(n, canonA, g0 + gi), xq_tile[gi], out_acc[n]);
      }
    }
  }
  for (int t = 0; t < T; ++t)
    for (int n = 0; n < nn; ++n) {
      g_out[t * kChunk + n] = g_acc[n][t];
      u_out[t * kChunk + n] = u_acc[n][t];
    }
}

template <int T, int NP>
void down_rows_sdot_i8mm(uint32_t type, const uint8_t* down, size_t rb, int nrows, int nn, const float* h, int ldh,
                         double* out, int ldo, int arm_isa) {
  const int ng = nn / 32;
  const auto info = ggml_type_info(type);
  const size_t seg = info ? static_cast<size_t>(nn / static_cast<int>(info->block_elems)) * info->block_bytes : 0;
  for (int i = 0; i < nrows; ++i)
    for (int t = 0; t < T; ++t) out[static_cast<size_t>(t) * ldo + i] = 0.0;

  alignas(16) BlkQ8_1 hq_tile[kArmQ8Tile][T][NP];
  for (int g0 = 0; g0 < ng; g0 += kArmQ8Tile) {
    const int gn = (ng - g0 < kArmQ8Tile) ? (ng - g0) : kArmQ8Tile;
    for (int gi = 0; gi < gn; ++gi)
      for (int t = 0; t < T; ++t)
        quantize_blk_q8_1_planes(h + static_cast<size_t>(t) * ldh + static_cast<size_t>(g0 + gi) * 32, hq_tile[gi][t], NP);

    int i = 0;
#if defined(__aarch64__) && (defined(__GNUC__) || defined(__clang__))
    if (arm_isa >= 2) {
      for (; i + 1 < nrows; i += 2) {
        if (g_pf_down > 0 && seg > 0 && i + g_pf_down + 1 < nrows) {
          neon_pf_bytes(down + static_cast<size_t>(i + g_pf_down) * rb, seg);
          neon_pf_bytes(down + static_cast<size_t>(i + g_pf_down + 1) * rb, seg);
        }
        const uint8_t* r0 = down + static_cast<size_t>(i) * rb;
        const uint8_t* r1 = down + static_cast<size_t>(i + 1) * rb;
        float acc0[T] = {}, acc1[T] = {};
        for (int gi = 0; gi < gn; ++gi)
          accum_i8mm_row2<T, NP>(neon_dec_s8_blk32(type, r0, g0 + gi), neon_dec_s8_blk32(type, r1, g0 + gi),
                                 hq_tile[gi], acc0, acc1);
        for (int t = 0; t < T; ++t) {
          out[static_cast<size_t>(t) * ldo + i] += static_cast<double>(acc0[t]);
          out[static_cast<size_t>(t) * ldo + i + 1] += static_cast<double>(acc1[t]);
        }
      }
    }
#else
    (void)arm_isa;
#endif
    for (; i < nrows; ++i) {
      if (g_pf_down > 0 && seg > 0 && g_pf_down < nrows - i) neon_pf_bytes(down + static_cast<size_t>(i + g_pf_down) * rb, seg);
      const uint8_t* r0 = down + static_cast<size_t>(i) * rb;
      float acc0[T] = {};
      for (int gi = 0; gi < gn; ++gi)
        accum_sdot_row1<T, NP>(neon_dec_s8_blk32(type, r0, g0 + gi), hq_tile[gi], acc0);
      for (int t = 0; t < T; ++t) out[static_cast<size_t>(t) * ldo + i] += static_cast<double>(acc0[t]);
    }
  }
}

// ---- Exact fp32 / fp64 NEON accumulators (0 heap allocations) ---------------------------------------------------
template <int T>
struct RowAccNeon {
  float32x4_t a0[T], a1[T];
  RowAccNeon() {
    for (int t = 0; t < T; ++t) a0[t] = a1[t] = vdupq_n_f32(0.f);
  }
  inline void add(const W32Neon& w, const float* x, int ldx, int off) {
    for (int t = 0; t < T; ++t) {
      const float* xt = x + static_cast<size_t>(t) * ldx + off;
      for (int k = 0; k < 4; ++k) {
        a0[t] = vfmaq_f32(a0[t], w.v[2 * k], vld1q_f32(xt + 8 * k));
        a1[t] = vfmaq_f32(a1[t], w.v[2 * k + 1], vld1q_f32(xt + 8 * k + 4));
      }
    }
  }
  inline void store(float* y, int ldy) const {
    for (int t = 0; t < T; ++t) y[static_cast<size_t>(t) * ldy] = vaddvq_f32(vaddq_f32(a0[t], a1[t]));
  }
};

template <int T>
struct RowAccNeonFD {
  float64x2_t d0[T], d1[T];
  RowAccNeonFD() {
    for (int t = 0; t < T; ++t) d0[t] = d1[t] = vdupq_n_f64(0.0);
  }
  inline void add(const W32Neon& w, const float* x, int ldx, int off) {
    for (int t = 0; t < T; ++t) {
      const float* xt = x + static_cast<size_t>(t) * ldx + off;
      float32x4_t s0 = vmulq_f32(w.v[0], vld1q_f32(xt));
      float32x4_t s1 = vmulq_f32(w.v[1], vld1q_f32(xt + 4));
      for (int k = 1; k < 4; ++k) {
        s0 = vfmaq_f32(s0, w.v[2 * k], vld1q_f32(xt + 8 * k));
        s1 = vfmaq_f32(s1, w.v[2 * k + 1], vld1q_f32(xt + 8 * k + 4));
      }
      const float32x4_t s = vaddq_f32(s0, s1);
      d0[t] = vaddq_f64(d0[t], vcvt_f64_f32(vget_low_f32(s)));
      d1[t] = vaddq_f64(d1[t], vcvt_f64_f32(vget_high_f32(s)));
    }
  }
  inline void store(float* y, int ldy) const {
    for (int t = 0; t < T; ++t) y[static_cast<size_t>(t) * ldy] = static_cast<float>(vaddvq_f64(vaddq_f64(d0[t], d1[t])));
  }
};

template <int T>
struct RowAccNeonD {
  float64x2_t a0[T], a1[T];
  RowAccNeonD() {
    for (int t = 0; t < T; ++t) a0[t] = a1[t] = vdupq_n_f64(0.0);
  }
  // Widens float x directly in NEON registers: eliminates heap std::vector<double> xd!
  inline void add(const W32Neon& w, const float* x, int ldx, int off) {
    for (int k = 0; k < 8; ++k) {
      const float64x2_t dlo = vcvt_f64_f32(vget_low_f32(w.v[k]));
      const float64x2_t dhi = vcvt_f64_f32(vget_high_f32(w.v[k]));
      for (int t = 0; t < T; ++t) {
        const float32x4_t xv = vld1q_f32(x + static_cast<size_t>(t) * ldx + off + 4 * k);
        a0[t] = vfmaq_f64(a0[t], dlo, vcvt_f64_f32(vget_low_f32(xv)));
        a1[t] = vfmaq_f64(a1[t], dhi, vcvt_f64_f32(vget_high_f32(xv)));
      }
    }
  }
  inline void store(float* y, int ldy) const {
    for (int t = 0; t < T; ++t) y[static_cast<size_t>(t) * ldy] = static_cast<float>(vaddvq_f64(vaddq_f64(a0[t], a1[t])));
  }
};

template <int T, class Acc>
void gu_rows_neon_t(const GuWeights& w, int nn, int ncols, const float* x, int ldx, float* g_out, float* u_out) {
  const bool nl3 = kern::lane::is_nl3(static_cast<int>(w.type)) || kern::lane::is_nl4(static_cast<int>(w.type));
  const bool l4 = !w.r4 && !nl3 && kern::lane::is_lane(static_cast<int>(w.type));
  const uint32_t bt = static_cast<uint32_t>(kern::lane::base(static_cast<int>(w.type)));
  const int nsb = ncols / 256;
  const int ng = ncols / 32;
  const int hb = w.r4 ? r4_header_bytes(bt) : 0;
  const bool blk32 = !w.r4 && !nl3 && !l4 && neon_has_blk32(bt);
  const auto info = (!blk32 && !w.r4 && !nl3 && !l4) ? ggml_type_info(bt) : std::nullopt;
  alignas(16) float dq_blk[256];
  alignas(16) float dq_nl3[2560];
  alignas(16) uint8_t canon_row[10 * 110];
  for (int which = 0; which < 2; ++which) {
    const uint8_t* base = which ? w.up : w.gate;
    const uint8_t* hbase = which ? w.up_hdr : w.gate_hdr;
    const uint8_t* mbase = which ? (w.up_mat ? w.up_mat : w.up) : (w.gate_mat ? w.gate_mat : w.gate);
    float* yo = which ? u_out : g_out;
    for (int n = 0; n < nn; ++n) {
      Acc acc;
      if (w.r4) {
        const uint8_t* crow = base + static_cast<size_t>(n) * ncols / 2;
        const uint8_t* hrow = hbase + static_cast<size_t>(n) * nsb * hb;
        for (int sb = 0; sb < nsb; ++sb)
          for (int ib = 0; ib < 8; ++ib) acc.add(neon_dec_r4(bt, crow + 128 * sb, hrow + hb * sb, hb, ib), x, ldx, sb * 256 + ib * 32);
      } else if (nl3) {
        if (kern::lane::is_nl4(static_cast<int>(w.type))) quant::nl4::row(static_cast<int>(w.type), mbase, w.row0 + n, dq_nl3);
        else quant::nl3::row(static_cast<int>(w.type), mbase, w.row0 + n, dq_nl3);
        for (int gi = 0; gi < ng; ++gi) acc.add(load_w32_neon(dq_nl3 + 32 * gi), x, ldx, 32 * gi);
      } else if (l4) {
        kern::lane::canonical_row(static_cast<int>(bt), base, n, canon_row);
        for (int gi = 0; gi < ng; ++gi) acc.add(neon_dec_blk32(bt, canon_row, gi), x, ldx, 32 * gi);
      } else {
        const uint8_t* row = base + static_cast<size_t>(n) * w.rb;
        if (g_pf_gu > 0) {
          const int64_t q = static_cast<int64_t>(n) + g_pf_gu;
          const uint8_t* pr = q < nn ? base + static_cast<size_t>(q) * w.rb
                            : (which == 0 && q - nn < nn ? w.up + static_cast<size_t>(q - nn) * w.rb : nullptr);
          if (pr) neon_pf_bytes(pr, w.rb);
        }
        if (blk32) {
          for (int gi = 0; gi < ng; ++gi) acc.add(neon_dec_blk32(bt, row, gi), x, ldx, 32 * gi);
        } else {
          const int be = static_cast<int>(info->block_elems), bb = static_cast<int>(info->block_bytes);
          for (int col = 0; col < ncols; col += be) {
            quant::dequant_row(bt, row + static_cast<size_t>(col / be) * bb, dq_blk, be);
            for (int sub = 0; sub < be; sub += 32) acc.add(load_w32_neon(dq_blk + sub), x, ldx, col + sub);
          }
        }
      }
      acc.store(yo + n, kChunk);
    }
  }
}

void gu_neon(const GuWeights& w, int nn, int ncols, const float* x, int ldx, int T, float* h, int ldh, Accum accm,
             bool force_q8 = false) {
  alignas(16) float g[4 * kChunk], u[4 * kChunk];
  const uint32_t bt = static_cast<uint32_t>(kern::lane::base(static_cast<int>(w.type)));
  const bool nl3 = kern::lane::is_nl3(static_cast<int>(w.type)) || kern::lane::is_nl4(static_cast<int>(w.type));
  const bool l4 = !w.r4 && !nl3 && kern::lane::is_lane(static_cast<int>(w.type));
  const int arm_isa = arm64_isa_level();
  const int q8p = (accm == Accum::F32 && arm_isa >= 1 && !nl3 && (w.r4 || neon_has_s8_blk32(bt)) && (!l4 || ncols == 2560))
                      ? arm64_q8_planes(force_q8)
                      : 0;
  for (int t0 = 0; t0 < T; t0 += 4) {
    const int tn = T - t0 < 4 ? T - t0 : 4;
    const float* xt = x + static_cast<size_t>(t0) * ldx;
    for (int n0 = 0; n0 < nn; n0 += kChunk) {
      const int m = nn - n0 < kChunk ? nn - n0 : kChunk;
      GuWeights ws = w;
      if (w.r4) {
        const int hb = r4_header_bytes(w.type);
        ws.gate = w.gate + static_cast<size_t>(n0) * ncols / 2;
        ws.up = w.up + static_cast<size_t>(n0) * ncols / 2;
        ws.gate_hdr = w.gate_hdr + static_cast<size_t>(n0) * ncols / 256 * hb;
        ws.up_hdr = w.up_hdr + static_cast<size_t>(n0) * ncols / 256 * hb;
      } else if (nl3) {
        ws.gate_mat = w.gate_mat ? w.gate_mat : w.gate;
        ws.up_mat = w.up_mat ? w.up_mat : w.up;
        ws.row0 = w.row0 + n0;
      } else {
        ws.gate = w.gate + static_cast<size_t>(n0) * w.rb;
        ws.up = w.up + static_cast<size_t>(n0) * w.rb;
      }
      if (q8p == 1) {
        switch (tn) {
          case 1: gu_rows_sdot_i8mm<1, 1>(ws, m, ncols, xt, ldx, g, u, arm_isa); break;
          case 2: gu_rows_sdot_i8mm<2, 1>(ws, m, ncols, xt, ldx, g, u, arm_isa); break;
          case 3: gu_rows_sdot_i8mm<3, 1>(ws, m, ncols, xt, ldx, g, u, arm_isa); break;
          default: gu_rows_sdot_i8mm<4, 1>(ws, m, ncols, xt, ldx, g, u, arm_isa); break;
        }
      } else if (q8p == 3) {
        switch (tn) {
          case 1: gu_rows_sdot_i8mm<1, 3>(ws, m, ncols, xt, ldx, g, u, arm_isa); break;
          case 2: gu_rows_sdot_i8mm<2, 3>(ws, m, ncols, xt, ldx, g, u, arm_isa); break;
          case 3: gu_rows_sdot_i8mm<3, 3>(ws, m, ncols, xt, ldx, g, u, arm_isa); break;
          default: gu_rows_sdot_i8mm<4, 3>(ws, m, ncols, xt, ldx, g, u, arm_isa); break;
        }
      } else if (accm == Accum::F64) {
        switch (tn) {
          case 1: gu_rows_neon_t<1, RowAccNeonD<1>>(ws, m, ncols, xt, ldx, g, u); break;
          case 2: gu_rows_neon_t<2, RowAccNeonD<2>>(ws, m, ncols, xt, ldx, g, u); break;
          case 3: gu_rows_neon_t<3, RowAccNeonD<3>>(ws, m, ncols, xt, ldx, g, u); break;
          default: gu_rows_neon_t<4, RowAccNeonD<4>>(ws, m, ncols, xt, ldx, g, u); break;
        }
      } else if (accm == Accum::F32D) {
        switch (tn) {
          case 1: gu_rows_neon_t<1, RowAccNeonFD<1>>(ws, m, ncols, xt, ldx, g, u); break;
          case 2: gu_rows_neon_t<2, RowAccNeonFD<2>>(ws, m, ncols, xt, ldx, g, u); break;
          case 3: gu_rows_neon_t<3, RowAccNeonFD<3>>(ws, m, ncols, xt, ldx, g, u); break;
          default: gu_rows_neon_t<4, RowAccNeonFD<4>>(ws, m, ncols, xt, ldx, g, u); break;
        }
      } else {
        switch (tn) {
          case 1: gu_rows_neon_t<1, RowAccNeon<1>>(ws, m, ncols, xt, ldx, g, u); break;
          case 2: gu_rows_neon_t<2, RowAccNeon<2>>(ws, m, ncols, xt, ldx, g, u); break;
          case 3: gu_rows_neon_t<3, RowAccNeon<3>>(ws, m, ncols, xt, ldx, g, u); break;
          default: gu_rows_neon_t<4, RowAccNeon<4>>(ws, m, ncols, xt, ldx, g, u); break;
        }
      }
      for (int t = 0; t < tn; ++t)
        for (int n = 0; n < m; ++n) h[static_cast<size_t>(t0 + t) * ldh + n0 + n] = silu(g[t * kChunk + n]) * u[t * kChunk + n];
    }
  }
}

template <int T>
void down_rows_neon_t(uint32_t type, const uint8_t* down, size_t rb, int nrows, int nn, const float* h, int ldh, double* out, int ldo) {
  const int ng = nn / 32;
  const bool blk32 = neon_has_blk32(type);
  const auto info = ggml_type_info(type);
  const size_t seg = info ? static_cast<size_t>(nn / static_cast<int>(info->block_elems)) * info->block_bytes : 0;
  const int be = info ? static_cast<int>(info->block_elems) : 32;
  const int bb = info ? static_cast<int>(info->block_bytes) : 0;
  alignas(16) float dq_blk[256];
  for (int i = 0; i < nrows; ++i) {
    if (g_pf_down > 0 && seg > 0 && g_pf_down < nrows - i) neon_pf_bytes(down + static_cast<size_t>(i + g_pf_down) * rb, seg);
    const uint8_t* row = down + static_cast<size_t>(i) * rb;
    float32x4_t a0[T], a1[T];
    for (int t = 0; t < T; ++t) a0[t] = a1[t] = vdupq_n_f32(0.f);
    if (blk32) {
      for (int gi = 0; gi < ng; ++gi) {
        const W32Neon w = neon_dec_blk32(type, row, gi);
        for (int t = 0; t < T; ++t) {
          const float* ht = h + static_cast<size_t>(t) * ldh + 32 * gi;
          for (int k = 0; k < 4; ++k) {
            a0[t] = vfmaq_f32(a0[t], w.v[2 * k], vld1q_f32(ht + 8 * k));
            a1[t] = vfmaq_f32(a1[t], w.v[2 * k + 1], vld1q_f32(ht + 8 * k + 4));
          }
        }
      }
    } else {
      for (int col = 0; col < nn; col += be) {
        quant::dequant_row(type, row + static_cast<size_t>(col / be) * bb, dq_blk, be);
        for (int sub = 0; sub < be; sub += 32) {
          const W32Neon w = load_w32_neon(dq_blk + sub);
          for (int t = 0; t < T; ++t) {
            const float* ht = h + static_cast<size_t>(t) * ldh + col + sub;
            for (int k = 0; k < 4; ++k) {
              a0[t] = vfmaq_f32(a0[t], w.v[2 * k], vld1q_f32(ht + 8 * k));
              a1[t] = vfmaq_f32(a1[t], w.v[2 * k + 1], vld1q_f32(ht + 8 * k + 4));
            }
          }
        }
      }
    }
    for (int t = 0; t < T; ++t) out[static_cast<size_t>(t) * ldo + i] = static_cast<double>(vaddvq_f32(vaddq_f32(a0[t], a1[t])));
  }
}

template <int T>
void down_rows_neon_d(uint32_t type, const uint8_t* down, size_t rb, int nrows, int nn, const float* h, int ldh, double* out, int ldo) {
  const int ng = nn / 32;
  const bool blk32 = neon_has_blk32(type);
  const auto info = blk32 ? std::nullopt : ggml_type_info(type);
  const int be = info ? static_cast<int>(info->block_elems) : 32;
  const int bb = info ? static_cast<int>(info->block_bytes) : 0;
  alignas(16) float dq_blk[256];
  for (int i = 0; i < nrows; ++i) {
    const uint8_t* row = down + static_cast<size_t>(i) * rb;
    float64x2_t a0[T], a1[T];
    for (int t = 0; t < T; ++t) a0[t] = a1[t] = vdupq_n_f64(0.0);
    auto accum_w = [&](const W32Neon& w, int off) {
      for (int k = 0; k < 8; ++k) {
        const float64x2_t dlo = vcvt_f64_f32(vget_low_f32(w.v[k]));
        const float64x2_t dhi = vcvt_f64_f32(vget_high_f32(w.v[k]));
        for (int t = 0; t < T; ++t) {
          const float32x4_t hv = vld1q_f32(h + static_cast<size_t>(t) * ldh + off + 4 * k);
          a0[t] = vfmaq_f64(a0[t], dlo, vcvt_f64_f32(vget_low_f32(hv)));
          a1[t] = vfmaq_f64(a1[t], dhi, vcvt_f64_f32(vget_high_f32(hv)));
        }
      }
    };
    if (blk32) {
      for (int gi = 0; gi < ng; ++gi) accum_w(neon_dec_blk32(type, row, gi), 32 * gi);
    } else {
      for (int col = 0; col < nn; col += be) {
        quant::dequant_row(type, row + static_cast<size_t>(col / be) * bb, dq_blk, be);
        for (int sub = 0; sub < be; sub += 32) accum_w(load_w32_neon(dq_blk + sub), col + sub);
      }
    }
    for (int t = 0; t < T; ++t) out[static_cast<size_t>(t) * ldo + i] = vaddvq_f64(vaddq_f64(a0[t], a1[t]));
  }
}

template <int T>
void down_rows_neon_fd(uint32_t type, const uint8_t* down, size_t rb, int nrows, int nn, const float* h, int ldh, double* out, int ldo) {
  const int ng = nn / 32;
  const bool blk32 = neon_has_blk32(type);
  const auto info = blk32 ? std::nullopt : ggml_type_info(type);
  const int be = info ? static_cast<int>(info->block_elems) : 32;
  const int bb = info ? static_cast<int>(info->block_bytes) : 0;
  alignas(16) float dq_blk[256];
  for (int i = 0; i < nrows; ++i) {
    const uint8_t* row = down + static_cast<size_t>(i) * rb;
    float64x2_t a0[T], a1[T];
    for (int t = 0; t < T; ++t) a0[t] = a1[t] = vdupq_n_f64(0.0);
    auto accum_w = [&](const W32Neon& w, int off) {
      for (int t = 0; t < T; ++t) {
        const float* ht = h + static_cast<size_t>(t) * ldh + off;
        float32x4_t s0 = vmulq_f32(w.v[0], vld1q_f32(ht));
        float32x4_t s1 = vmulq_f32(w.v[1], vld1q_f32(ht + 4));
        for (int k = 1; k < 4; ++k) {
          s0 = vfmaq_f32(s0, w.v[2 * k], vld1q_f32(ht + 8 * k));
          s1 = vfmaq_f32(s1, w.v[2 * k + 1], vld1q_f32(ht + 8 * k + 4));
        }
        const float32x4_t s = vaddq_f32(s0, s1);
        a0[t] = vaddq_f64(a0[t], vcvt_f64_f32(vget_low_f32(s)));
        a1[t] = vaddq_f64(a1[t], vcvt_f64_f32(vget_high_f32(s)));
      }
    };
    if (blk32) {
      for (int gi = 0; gi < ng; ++gi) accum_w(neon_dec_blk32(type, row, gi), 32 * gi);
    } else {
      for (int col = 0; col < nn; col += be) {
        quant::dequant_row(type, row + static_cast<size_t>(col / be) * bb, dq_blk, be);
        for (int sub = 0; sub < be; sub += 32) accum_w(load_w32_neon(dq_blk + sub), col + sub);
      }
    }
    for (int t = 0; t < T; ++t) out[static_cast<size_t>(t) * ldo + i] = vaddvq_f64(vaddq_f64(a0[t], a1[t]));
  }
}

void down_neon(uint32_t type, const uint8_t* down, size_t rb, int nrows, int nn, const float* h, int ldh, int T, double* out, int ldo,
               Accum accm, bool force_q8 = false) {
  const int arm_isa = arm64_isa_level();
  const int q8p = (accm == Accum::F32 && arm_isa >= 1 && neon_has_s8_blk32(type)) ? arm64_q8_planes(force_q8) : 0;
  for (int t0 = 0; t0 < T; t0 += 4) {
    const int tn = T - t0 < 4 ? T - t0 : 4;
    const float* ht = h + static_cast<size_t>(t0) * ldh;
    double* ot = out + static_cast<size_t>(t0) * ldo;
    if (q8p == 1) {
      switch (tn) {
        case 1: down_rows_sdot_i8mm<1, 1>(type, down, rb, nrows, nn, ht, ldh, ot, ldo, arm_isa); break;
        case 2: down_rows_sdot_i8mm<2, 1>(type, down, rb, nrows, nn, ht, ldh, ot, ldo, arm_isa); break;
        case 3: down_rows_sdot_i8mm<3, 1>(type, down, rb, nrows, nn, ht, ldh, ot, ldo, arm_isa); break;
        default: down_rows_sdot_i8mm<4, 1>(type, down, rb, nrows, nn, ht, ldh, ot, ldo, arm_isa); break;
      }
      continue;
    }
    if (q8p == 3) {
      switch (tn) {
        case 1: down_rows_sdot_i8mm<1, 3>(type, down, rb, nrows, nn, ht, ldh, ot, ldo, arm_isa); break;
        case 2: down_rows_sdot_i8mm<2, 3>(type, down, rb, nrows, nn, ht, ldh, ot, ldo, arm_isa); break;
        case 3: down_rows_sdot_i8mm<3, 3>(type, down, rb, nrows, nn, ht, ldh, ot, ldo, arm_isa); break;
        default: down_rows_sdot_i8mm<4, 3>(type, down, rb, nrows, nn, ht, ldh, ot, ldo, arm_isa); break;
      }
      continue;
    }
    if (accm == Accum::F64) {
      switch (tn) {
        case 1: down_rows_neon_d<1>(type, down, rb, nrows, nn, ht, ldh, ot, ldo); break;
        case 2: down_rows_neon_d<2>(type, down, rb, nrows, nn, ht, ldh, ot, ldo); break;
        case 3: down_rows_neon_d<3>(type, down, rb, nrows, nn, ht, ldh, ot, ldo); break;
        default: down_rows_neon_d<4>(type, down, rb, nrows, nn, ht, ldh, ot, ldo); break;
      }
      continue;
    }
    if (accm == Accum::F32D) {
      switch (tn) {
        case 1: down_rows_neon_fd<1>(type, down, rb, nrows, nn, ht, ldh, ot, ldo); break;
        case 2: down_rows_neon_fd<2>(type, down, rb, nrows, nn, ht, ldh, ot, ldo); break;
        case 3: down_rows_neon_fd<3>(type, down, rb, nrows, nn, ht, ldh, ot, ldo); break;
        default: down_rows_neon_fd<4>(type, down, rb, nrows, nn, ht, ldh, ot, ldo); break;
      }
      continue;
    }
    switch (tn) {
      case 1: down_rows_neon_t<1>(type, down, rb, nrows, nn, ht, ldh, ot, ldo); break;
      case 2: down_rows_neon_t<2>(type, down, rb, nrows, nn, ht, ldh, ot, ldo); break;
      case 3: down_rows_neon_t<3>(type, down, rb, nrows, nn, ht, ldh, ot, ldo); break;
      default: down_rows_neon_t<4>(type, down, rb, nrows, nn, ht, ldh, ot, ldo); break;
    }
  }
}

#endif  // VX_ARM64

inline Isa clamp_isa(Isa isa) {
  if (isa == Isa::Scalar) return Isa::Scalar;
#if defined(VX_X86)
  static const platform::IsaFlags f = platform::isa_flags();
  const bool has512 = f.avx512f && f.avx512dq && f.avx512bw && f.avx512vl && f.fma && f.f16c;
  const bool has2 = f.avx2 && f.fma && f.f16c;
  if (isa == Isa::Avx512) return has512 ? Isa::Avx512 : (has2 ? Isa::Avx2 : Isa::Scalar);
  if (isa == Isa::Avx2) return has2 ? Isa::Avx2 : Isa::Scalar;
  return Isa::Scalar;
#elif defined(VX_ARM64)
  static const platform::IsaFlags f = platform::isa_flags();
  if (isa == Isa::Neon) return f.neon ? Isa::Neon : Isa::Scalar;
  return Isa::Scalar;
#else
  return Isa::Scalar;
#endif
}

}  // namespace

// ------------------------------------------------------------------------------------------------- public
Isa select_isa() {
  const auto f = platform::isa_flags();
  if (const char* e = std::getenv("VX_CPU_ISA")) {
    if (*e != '\0' && std::strcmp(e, "auto") != 0) {
      if (!std::strcmp(e, "scalar")) return Isa::Scalar;
      if (!std::strcmp(e, "avx512")) {
#if defined(VX_X86)
        if (f.avx512f && f.avx512dq && f.avx512bw && f.avx512vl && f.fma && f.f16c) return Isa::Avx512;
        if (f.avx2 && f.fma && f.f16c) return Isa::Avx2;
#endif
        return Isa::Scalar;
      }
      if (!std::strcmp(e, "avx2")) {
#if defined(VX_X86)
        if (f.avx2 && f.fma && f.f16c) return Isa::Avx2;
#endif
        return Isa::Scalar;
      }
      if (!std::strcmp(e, "neon") || !std::strcmp(e, "sdot") || !std::strcmp(e, "dotprod") || !std::strcmp(e, "i8mm")) {
#if defined(VX_ARM64)
        if (f.neon) return Isa::Neon;
#endif
        return Isa::Scalar;
      }
    }
  }
#if defined(VX_X86)
  // Default to verified AVX2+FMA+F16C on x86-64; AVX-512 remains opt-in via VX_CPU_ISA=avx512.
  if (f.avx2 && f.fma && f.f16c) return Isa::Avx2;
  if (f.avx512f && f.avx512dq && f.avx512bw && f.avx512vl && f.fma && f.f16c) return Isa::Avx512;
#elif defined(VX_ARM64)
  if (f.neon) return Isa::Neon;
#endif
  (void)f;
  return Isa::Scalar;
}

bool arm64_has_sdot() {
#if defined(VX_ARM64)
  return arm64_isa_level() >= 1;
#else
  return false;
#endif
}

bool arm64_has_i8mm() {
#if defined(VX_ARM64)
  return arm64_isa_level() >= 2;
#else
  return false;
#endif
}

const char* isa_name(Isa i) {
  switch (i) {
    case Isa::Avx512: return "avx512";
    case Isa::Avx2: return "avx2";
    case Isa::Neon: return "neon";
    default: return "scalar";
  }
}

// whitelists: NL3 (51-53) uses AVX2 L4 group decode (gu_rows_nl3_t); L4 grid (48-50) resolves to base.
// Runtime kill-switch: VX_NL3_FAST_GU=0 disables fast_gu for NL3 (default 1 = enabled).
bool fast_gu(uint32_t t) {
  t = static_cast<uint32_t>(kern::lane::base(static_cast<int>(t)));
  if (t == kIQ2_XXS || t == kIQ2_XS || t == kIQ3_S || t == kIQ3_XXS || t == kIQ2_S || t == kIQ4_XS ||
      t == kQ8_0 || t == kIQ4_NL)
    return true;
#if defined(VX_X86)
  if (quant::fitq::is_fitq(static_cast<int>(t))) return true;
#endif
  if (kern::lane::is_nl3(static_cast<int>(t)) || kern::lane::is_nl4(static_cast<int>(t))) {
    static const bool nl3_en = []() {
      const char* s = std::getenv("VX_NL3_FAST_GU");
      return !s || !*s || std::atoi(s) != 0;
    }();
    return nl3_en;
  }
  return false;
}
bool fast_down(uint32_t t) {
  if (t == kIQ4_NL || t == kQ8_0 || t == kQ2_0) return true;
#if defined(VX_X86)
  if (quant::fitq::is_fitq(static_cast<int>(t))) return true;
#endif
  return false;
}
bool r4_supported(uint32_t t) {
  t = static_cast<uint32_t>(kern::lane::base(static_cast<int>(t)));
  return t == kIQ3_S || t == kIQ3_XXS || t == kIQ2_S;
}
int r4_header_bytes(uint32_t t) { return kern::lane::base(static_cast<int>(t)) == static_cast<int>(kIQ2_S) ? 10 : 6; }

void set_prefetch(int gu_rows, int down_rows) {
  g_pf_gu = std::clamp(gu_rows, 0, 4096);
  g_pf_down = std::clamp(down_rows, 0, 4096);
}
void set_gu_noinline(bool on) { g_gu_ni = on; }
void set_down_sparsity(float thr) { g_p2_thr = thr; }

long down_col_offset(uint32_t type, int n0) {
  const auto info = ggml_type_info(type);
  if (!info || n0 % static_cast<int>(info->block_elems)) return -1;
  return static_cast<long>(n0 / static_cast<int>(info->block_elems)) * static_cast<long>(info->block_bytes);
}

long r4_recode(uint32_t t, const uint8_t* rows, size_t row_bytes, int nrows, int ncols, uint8_t* codes, uint8_t* hdr) {
  const bool l4 = kern::lane::is_lane(static_cast<int>(t));
  t = static_cast<uint32_t>(kern::lane::base(static_cast<int>(t)));
  if (!r4_supported(t) || ncols % 256 || (l4 && ncols != 2560)) return -1;
  int8_t inv[256];
  std::memset(inv, -1, sizeof inv);
  for (int n = 0; n < ncodes(t); ++n) inv[vtab(t)[n] + 128] = static_cast<int8_t>(n);
  const int nsb = ncols / 256, bb = src_block_bytes(t), hb = r4_header_bytes(t);
  long bad = 0;
  int8_t v[256];
  uint8_t n[256];
  std::vector<uint8_t> rbuf(l4 ? row_bytes : 0);
  for (int r = 0; r < nrows; ++r) {
    if (l4) kern::lane::canonical_row(static_cast<int>(t), rows, r, rbuf.data());
    const uint8_t* row = l4 ? rbuf.data() : rows + static_cast<size_t>(r) * row_bytes;
    for (int sb = 0; sb < nsb; ++sb) {
      const uint8_t* b = row + static_cast<size_t>(sb) * bb;
      uint64_t sc;
      src_ints(t, b, v, &sc);
      for (int i = 0; i < 256; ++i) {
        const int c = inv[v[i] + 128];
        if (c < 0) ++bad;
        n[i] = static_cast<uint8_t>(c < 0 ? 0 : c);
      }
      uint8_t* q = codes + (static_cast<size_t>(r) * nsb + sb) * 128;
      for (int p = 0; p < 4; ++p)
        for (int j = 0; j < 32; ++j) q[32 * p + j] = static_cast<uint8_t>(n[64 * p + j] | (n[64 * p + 32 + j] << 4));
      uint8_t* h = hdr + (static_cast<size_t>(r) * nsb + sb) * hb;
      std::memcpy(h, b, 2);
      std::memcpy(h + 2, &sc, static_cast<size_t>(hb - 2));
    }
  }
  return bad;
}

void r4_decode_row(uint32_t t, const uint8_t* codes, const uint8_t* hdr, int ncols, float* y) {
  t = static_cast<uint32_t>(kern::lane::base(static_cast<int>(t)));
  const int nsb = ncols / 256, hb = r4_header_bytes(t);
  const int8_t* V = vtab(t);
  for (int sb = 0; sb < nsb; ++sb) {
    const uint8_t* q = codes + static_cast<size_t>(sb) * 128;
    const uint8_t* h = hdr + static_cast<size_t>(sb) * hb;
    const float d = quant::f16_to_f32(rd16(h));
    uint64_t sc = 0;
    std::memcpy(&sc, h + 2, static_cast<size_t>(hb - 2));
    for (int i = 0; i < 256; ++i) {
      const int p = i / 64, k = i % 64;
      const uint8_t byte = q[32 * p + (k % 32)];
      const int c = k < 32 ? (byte & 15) : (byte >> 4);
      y[sb * 256 + i] = r4_db(t, d, sc, i / 32, (i % 32) / 16) * static_cast<float>(V[c]);
    }
  }
}

void chunk_gate_up(Isa isa, const GuWeights& w, int nn, int ncols, const float* x, int ldx, int T, float* h, int ldh, Accum acc) {
  isa = clamp_isa(isa);
  const bool is_l4_fmt = kern::lane::is_lane(static_cast<int>(w.type)) ||
                         kern::lane::is_nl3(static_cast<int>(w.type)) ||
                         kern::lane::is_nl4(static_cast<int>(w.type));
  if (is_l4_fmt && (ncols != 2560 || nn <= 0 || (nn & 3) != 0))
    fail("cpu_kernels: lane/NL3/NL4 gate_up type {} requires ncols == 2560 and nn % 4 == 0 (got ncols={}, nn={})",
         w.type, ncols, nn);
#if defined(VX_X86)
  if ((isa == Isa::Avx512 || isa == Isa::Avx2) && !w.r4 && acc != Accum::F64 &&
      quant::fitq::is_fitq(static_cast<int>(w.type)) && ncols > 0 && (ncols % 128 == 0)) {
    gu_fitq_avx2(w, nn, ncols, x, ldx, T, h, ldh, acc);
    return;
  }
  const uint32_t bt = static_cast<uint32_t>(kern::lane::base(static_cast<int>(w.type)));
  const bool width_ok = (ncols % 256 == 0) ||
                        (!w.r4 && !kern::lane::is_lane(static_cast<int>(w.type)) &&
                         !kern::lane::is_nl3(static_cast<int>(w.type)) &&
                         !kern::lane::is_nl4(static_cast<int>(w.type)) &&
                         ncols > 0 && ncols % 32 == 0 && down_col_offset(bt, ncols) >= 0 && has_dec_blk32(bt));
  if ((isa == Isa::Avx512 || isa == Isa::Avx2) && width_ok &&
      (w.r4 ? r4_supported(w.type) : (fast_gu(w.type) || quant::dequant_supported(bt)))) {
    if (isa == Isa::Avx512) gu_avx512(w, nn, ncols, x, ldx, T, h, ldh, acc);
    else gu_avx2(w, nn, ncols, x, ldx, T, h, ldh, acc);
    return;
  }
#elif defined(VX_ARM64)
  const uint32_t bt = static_cast<uint32_t>(kern::lane::base(static_cast<int>(w.type)));
  const bool width_ok = (ncols % 256 == 0) ||
                        (!w.r4 && !kern::lane::is_lane(static_cast<int>(w.type)) &&
                         !kern::lane::is_nl3(static_cast<int>(w.type)) &&
                         !kern::lane::is_nl4(static_cast<int>(w.type)) &&
                         ncols > 0 && ncols % 32 == 0 && down_col_offset(bt, ncols) >= 0);
  if (isa == Isa::Neon && width_ok &&
      (w.r4 ? r4_supported(w.type) : (kern::lane::is_nl3(static_cast<int>(w.type)) || kern::lane::is_nl4(static_cast<int>(w.type)) || quant::dequant_supported(bt)))) {
    gu_neon(w, nn, ncols, x, ldx, T, h, ldh, acc);
    return;
  }
#endif
  gu_scalar(w, nn, ncols, x, ldx, T, h, ldh, acc);
}

void chunk_down(Isa isa, uint32_t type, const uint8_t* down, size_t rb, int nrows, int nn, const float* h, int ldh, int T,
                double* out, int ldo, Accum acc) {
  isa = clamp_isa(isa);
#if defined(VX_X86)
  if ((isa == Isa::Avx512 || isa == Isa::Avx2) && acc != Accum::F64 &&
      quant::fitq::is_fitq(static_cast<int>(type)) && nn > 0 && (nn % 128 == 0)) {
    down_fitq_avx2(type, down, rb, nrows, nn, h, ldh, T, out, ldo, acc);
    return;
  }
  if ((isa == Isa::Avx512 || isa == Isa::Avx2) && nn % 32 == 0 && down_col_offset(type, nn) > 0 &&
      (fast_down(type) || quant::dequant_supported(type))) {
    if (isa == Isa::Avx512) down_avx512(type, down, rb, nrows, nn, h, ldh, T, out, ldo, acc);
    else down_avx2(type, down, rb, nrows, nn, h, ldh, T, out, ldo, acc);
    return;
  }
#elif defined(VX_ARM64)
  if (isa == Isa::Neon && nn % 32 == 0 && down_col_offset(type, nn) > 0 &&
      (fast_down(type) || quant::dequant_supported(type))) {
    down_neon(type, down, rb, nrows, nn, h, ldh, T, out, ldo, acc);
    return;
  }
#endif
  down_scalar(type, down, rb, nrows, nn, h, ldh, T, out, ldo, acc);
}

void chunk_gate_up_q8(Isa isa, const GuWeights& w, int nn, int ncols, const float* x, int ldx, int T, float* h, int ldh) {
  isa = clamp_isa(isa);
  const bool is_l4_fmt = kern::lane::is_lane(static_cast<int>(w.type)) ||
                         kern::lane::is_nl3(static_cast<int>(w.type)) ||
                         kern::lane::is_nl4(static_cast<int>(w.type));
  if (is_l4_fmt && (ncols != 2560 || nn <= 0 || (nn & 3) != 0))
    fail("cpu_kernels: lane/NL3/NL4 gate_up_q8 type {} requires ncols == 2560 and nn % 4 == 0 (got ncols={}, nn={})",
         w.type, ncols, nn);
#if defined(VX_X86)
  if ((isa == Isa::Avx512 || isa == Isa::Avx2) && !w.r4 &&
      quant::fitq::is_fitq(static_cast<int>(w.type)) && ncols > 0 && (ncols % 128 == 0)) {
    gu_fitq_q8_avx2(w, nn, ncols, x, ldx, T, h, ldh);
    return;
  }
#elif defined(VX_ARM64)
  const uint32_t bt = static_cast<uint32_t>(kern::lane::base(static_cast<int>(w.type)));
  const bool width_ok = (ncols % 256 == 0) ||
                        (!w.r4 && !kern::lane::is_lane(static_cast<int>(w.type)) &&
                         !kern::lane::is_nl3(static_cast<int>(w.type)) &&
                         !kern::lane::is_nl4(static_cast<int>(w.type)) &&
                         ncols > 0 && ncols % 32 == 0 && down_col_offset(bt, ncols) >= 0);
  if (isa == Isa::Neon && width_ok &&
      (w.r4 ? r4_supported(w.type) : (kern::lane::is_nl3(static_cast<int>(w.type)) || kern::lane::is_nl4(static_cast<int>(w.type)) || quant::dequant_supported(bt)))) {
    gu_neon(w, nn, ncols, x, ldx, T, h, ldh, Accum::F32, true);
    return;
  }
#endif
  chunk_gate_up(isa, w, nn, ncols, x, ldx, T, h, ldh, Accum::F32);
}

void chunk_down_q8(Isa isa, uint32_t type, const uint8_t* down, size_t rb, int nrows, int nn, const float* h, int ldh, int T,
                   double* out, int ldo) {
  isa = clamp_isa(isa);
#if defined(VX_X86)
  if ((isa == Isa::Avx512 || isa == Isa::Avx2) &&
      quant::fitq::is_fitq(static_cast<int>(type)) && nn > 0 && (nn % 128 == 0)) {
    down_fitq_q8_avx2(type, down, rb, nrows, nn, h, ldh, T, out, ldo);
    return;
  }
#elif defined(VX_ARM64)
  if (isa == Isa::Neon && nn % 32 == 0 && down_col_offset(type, nn) > 0 &&
      (fast_down(type) || quant::dequant_supported(type))) {
    down_neon(type, down, rb, nrows, nn, h, ldh, T, out, ldo, Accum::F32, true);
    return;
  }
#endif
  chunk_down(isa, type, down, rb, nrows, nn, h, ldh, T, out, ldo, Accum::F32);
}

}  // namespace vx::offload::cpu
