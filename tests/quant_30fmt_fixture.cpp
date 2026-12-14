// Host fixture covering all 32 quantized/float tensor formats plus 4-bit recode and NL3 across
// Scalar, AVX2, AVX-512, and ARM64 NEON CPU expert kernels, ISA selection, and safe fallback.
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <format>
#include <random>
#include <string>
#include <string_view>
#include <vector>
#if defined(__APPLE__)
#include <crt_externs.h>
#elif !defined(_WIN32)
extern "C" char** environ;
#endif

#include "core/error.h"
#include "core/ggml_types.h"
#include "kern/expert_lane_layout.h"
#include "offload/cpu_kernels.h"
#include "platform/platform.h"
#include "quant/dequant.h"
#include "quant/fitq.h"
#include "quant/ggml_tables.h"
#include "quant/nl3.h"
#include "quant/nl4.h"
#include "quant/nvfp4.h"

namespace {

using namespace vx;
using namespace vx::offload::cpu;

#define VX_DEF_FMT_ID(id, name) constexpr uint32_t T_##name = id;
VX_ALL_FORMATS(VX_DEF_FMT_ID)
#undef VX_DEF_FMT_ID

void clear_env_var(const char* name) {
#if defined(_WIN32)
  _putenv_s(name, "");
#else
  ::unsetenv(name);
#endif
}

void scrub_vx_environment() {
  std::vector<std::string> keys;
#if defined(_WIN32)
  char** env = _environ;
#elif defined(__APPLE__)
  char** env = *_NSGetEnviron();
#else
  char** env = environ;
#endif
  if (env != nullptr) {
    for (; *env != nullptr; ++env) {
      std::string_view entry(*env);
      if (entry.rfind("VX_", 0) == 0) {
        const size_t eq = entry.find('=');
        if (eq != std::string_view::npos && eq > 0) keys.emplace_back(entry.substr(0, eq));
      }
    }
  }
  for (const auto& k : keys) clear_env_var(k.c_str());
}

void set_env_isa(const char* v) {
#if defined(_WIN32)
  _putenv_s("VX_CPU_ISA", v ? v : "");
#else
  if (v) ::setenv("VX_CPU_ISA", v, 1);
  else ::unsetenv("VX_CPU_ISA");
#endif
}

void put_u16(uint8_t* p, uint16_t v) {
  p[0] = static_cast<uint8_t>(v & 0xffu);
  p[1] = static_cast<uint8_t>(v >> 8);
}

std::vector<uint16_t> valid_iq2s_indices() {
  std::vector<uint16_t> out;
  out.reserve(1024);
  for (uint16_t idx = 0; idx < 1024; ++idx) {
    const uint64_t g = quant::iq2s_grid[idx];
    bool ok = true;
    for (int j = 0; j < 8; ++j) {
      const uint8_t b = static_cast<uint8_t>((g >> (8 * j)) & 0xffu);
      if (b != 8u && b != 25u && b != 43u) {
        ok = false;
        break;
      }
    }
    if (ok) out.push_back(idx);
  }
  return out;
}

void build_synthetic_matrix(uint32_t ftype, int nrows, int ncols, std::mt19937& rng, std::vector<uint8_t>& qbuf) {
  std::normal_distribution<float> nd(0.f, 0.5f);
  const auto info = ggml_type_info(ftype);
  const size_t rb = static_cast<size_t>(*ggml_tensor_bytes(ftype, ncols));
  qbuf.assign(static_cast<size_t>(nrows) * rb + 64, 0u);

  if (ftype == T_F32) {
    for (int r = 0; r < nrows; ++r) {
      float* dst = reinterpret_cast<float*>(qbuf.data() + static_cast<size_t>(r) * rb);
      for (int c = 0; c < ncols; ++c) dst[c] = nd(rng);
    }
    return;
  }
  if (ftype == T_F16) {
    for (int r = 0; r < nrows; ++r) {
      uint8_t* dst = qbuf.data() + static_cast<size_t>(r) * rb;
      for (int c = 0; c < ncols; ++c) {
        const uint16_t sign = (rng() & 1u) ? 0x8000u : 0x0000u;
        const uint16_t mag = static_cast<uint16_t>(0x3000u + (rng() & 0x0bffu));
        put_u16(dst + 2 * c, static_cast<uint16_t>(sign | mag));
      }
    }
    return;
  }
  if (ftype == T_BF16) {
    for (int r = 0; r < nrows; ++r) {
      uint8_t* dst = qbuf.data() + static_cast<size_t>(r) * rb;
      for (int c = 0; c < ncols; ++c) {
        const uint16_t sign = (rng() & 1u) ? 0x8000u : 0x0000u;
        const uint16_t mag = static_cast<uint16_t>(0x3d80u + (rng() & 0x01ffu));
        put_u16(dst + 2 * c, static_cast<uint16_t>(sign | mag));
      }
    }
    return;
  }
  if (ftype == T_MXFP4 || ftype == T_NVFP4 || ftype == T_NVFP3) {
    std::vector<float> src(static_cast<size_t>(ncols));
    for (int r = 0; r < nrows; ++r) {
      for (int c = 0; c < ncols; ++c) src[static_cast<size_t>(c)] = nd(rng);
      uint8_t* dst = qbuf.data() + static_cast<size_t>(r) * rb;
      if (ftype == T_MXFP4) quant::nvfp::quantize_row_mxfp4(src.data(), ncols, dst);
      else if (ftype == T_NVFP4) quant::nvfp::quantize_row_nvfp4(src.data(), ncols, dst);
      else quant::nvfp::quantize_row_nvfp3(src.data(), ncols, dst);
    }
    return;
  }

  for (size_t i = 0; i < static_cast<size_t>(nrows) * rb; ++i) {
    qbuf[i] = static_cast<uint8_t>(rng() & 0xffu);
  }

  const auto iq2s_valid = (ftype == T_IQ2_S) ? valid_iq2s_indices() : std::vector<uint16_t>{};
  const int nblk = ncols / static_cast<int>(info->block_elems);
  for (int r = 0; r < nrows; ++r) {
    for (int blk = 0; blk < nblk; ++blk) {
      uint8_t* b = qbuf.data() + static_cast<size_t>(r) * rb + static_cast<size_t>(blk) * info->block_bytes;
      const uint16_t h0 = static_cast<uint16_t>(0x3200u + ((r * 31 + blk * 17) & 0x05ffu));
      const uint16_t h1 = static_cast<uint16_t>(0x3000u + ((r * 13 + blk * 29) & 0x03ffu));
      switch (ftype) {
        case T_Q4_0:
        case T_Q5_0:
        case T_Q8_0:
        case T_IQ2_XXS:
        case T_IQ2_XS:
        case T_IQ3_XXS:
        case T_IQ1_S:
        case T_IQ4_NL:
        case T_IQ3_S:
        case T_IQ4_XS:
        case T_Q1_0:
        case T_Q2_0:
          put_u16(b, h0);
          break;
        case T_FITQ_T2:
        case T_FITQ_T2P5:
        case T_FITQ_T3:
        case T_FITQ_T3P5:
        case T_FITQ_T4:
        case T_FITQ_T5:
          put_u16(b, static_cast<uint16_t>(0x2000u + ((r * 31 + blk * 17) & 0x03ffu)));
          break;
        case T_IQ2_S:
          put_u16(b, h0);
          if (!iq2s_valid.empty()) {
            for (int ib = 0; ib < 8; ++ib) {
              uint8_t qh_b = 0;
              for (int l = 0; l < 4; ++l) {
                const uint16_t idx = iq2s_valid[rng() % iq2s_valid.size()];
                b[2 + 4 * ib + l] = static_cast<uint8_t>(idx & 0xffu);
                qh_b = static_cast<uint8_t>(qh_b | (((idx >> 8) & 3u) << (2 * l)));
              }
              b[66 + ib] = qh_b;
            }
          }
          break;
        case T_Q4_1:
        case T_Q5_1:
        case T_Q8_1:
          put_u16(b, h0);
          put_u16(b + 2, static_cast<uint16_t>(h1 | 0x8000u));
          break;
        case T_Q2_K:
          for (int s = 0; s < 16; ++s) b[s] = static_cast<uint8_t>(0x11u | (b[s] & 0xeeu));
          put_u16(b + 80, h0);
          put_u16(b + 82, h1);
          break;
        case T_Q3_K:
          put_u16(b + 108, h0);
          break;
        case T_Q4_K:
        case T_Q5_K:
          put_u16(b, h0);
          put_u16(b + 2, h1);
          for (int s = 0; s < 12; ++s) b[4 + s] = static_cast<uint8_t>(b[4 + s] | 0x11u);
          break;
        case T_Q6_K:
          for (int s = 0; s < 16; ++s) {
            if (b[192 + s] == 0 || b[192 + s] == 0x80u) b[192 + s] = static_cast<uint8_t>(1 + (s & 7));
          }
          put_u16(b + 208, h0);
          break;
        case T_Q8_K: {
          const float df = 0.02f + 0.005f * static_cast<float>((r + blk) & 7);
          std::memcpy(b, &df, 4);
          break;
        }
        case T_IQ1_M:
          for (int k = 0; k < 4; ++k) {
            uint16_t sc = static_cast<uint16_t>(b[48 + 2 * k] | (b[48 + 2 * k + 1] << 8));
            sc = static_cast<uint16_t>((sc & 0x0fffu) | (((h0 >> (4 * k)) & 0xfu) << 12));
            put_u16(b + 48 + 2 * k, sc);
          }
          break;
        case T_TQ1_0:
          for (int i = 0; i < 52; ++i) b[i] = static_cast<uint8_t>(b[i] % 243u);
          put_u16(b + 52, h0);
          break;
        case T_TQ2_0:
          for (int i = 0; i < 64; ++i) {
            uint8_t p = 0;
            for (int k = 0; k < 4; ++k) p = static_cast<uint8_t>(p | (((b[i] >> (2 * k)) % 3u) << (2 * k)));
            b[i] = p;
          }
          put_u16(b + 64, h0);
          break;
        case T_GGML_NVFP4:
          for (int s = 0; s < 4; ++s) b[s] = static_cast<uint8_t>(0x30u + ((r * 7 + blk * 3 + s) & 0x1fu));
          break;
        default:
          break;
      }
    }
  }
}

struct CheckState {
  int fails = 0;
  void check(bool ok, const std::string& msg) {
    if (!ok) ++fails;
    std::printf("%s %s\n", ok ? "ok  " : "FAIL", msg.c_str());
    std::fflush(stdout);
  }
};

uint8_t odd_parity_sign_byte(uint8_t s7) {
  uint8_t x = static_cast<uint8_t>(s7 & 0x7fu);
  uint8_t p = 0u;
  for (int b = 0; b < 7; ++b) p ^= static_cast<uint8_t>((x >> b) & 1u);
  return static_cast<uint8_t>(x | (p << 7));
}

void put_u32(uint8_t* p, uint32_t v) {
  p[0] = static_cast<uint8_t>(v & 0xffu);
  p[1] = static_cast<uint8_t>((v >> 8) & 0xffu);
  p[2] = static_cast<uint8_t>((v >> 16) & 0xffu);
  p[3] = static_cast<uint8_t>((v >> 24) & 0xffu);
}

// Independent golden-vector verification for all supported quantization/float formats, scalar metadata types,
// and 4-row lane / NL3 group formats. Expected floats are computed directly from upstream format formulas and
// explicit specification constants without calling vx::quant::dequant_row or internal conversion helpers.
void test_independent_golden_vectors(CheckState& ck) {
  auto verify_golden = [&](const char* name, uint32_t type_id, const std::vector<uint8_t>& raw,
                           const std::vector<float>& expected, float tol) {
    const auto expect_bytes = ggml_tensor_bytes(type_id, static_cast<uint64_t>(expected.size()));
    if (!expect_bytes || *expect_bytes != raw.size()) {
      ck.check(false, std::format("golden {} byte size mismatch (raw={})", name, raw.size()));
      return;
    }
    std::vector<float> got(expected.size(), -999.0f);
    quant::dequant_row(type_id, raw.data(), got.data(), static_cast<int64_t>(expected.size()));
    bool ok = true;
    float max_diff = 0.0f;
    size_t worst_i = 0;
    for (size_t i = 0; i < expected.size(); ++i) {
      if (!std::isfinite(got[i]) || !std::isfinite(expected[i])) {
        ok = false;
        worst_i = i;
        break;
      }
      const float diff = std::fabs(got[i] - expected[i]);
      if (diff > max_diff) {
        max_diff = diff;
        worst_i = i;
      }
      if (diff > tol) ok = false;
    }
    ck.check(ok, std::format("golden {:<11} (id {:>2}): n={:<4} max_diff={:.2e} tol={:.1e}{}",
                             name, type_id, expected.size(), max_diff, tol,
                             ok ? "" : std::format(" [idx={} got={} exp={}]", worst_i, got[worst_i], expected[worst_i])));
  };

  // F32 (id 0)
  {
    const std::vector<float> exp = {-3.25f, 0.0f, 1.5f, 42.125f};
    std::vector<uint8_t> raw(exp.size() * sizeof(float));
    std::memcpy(raw.data(), exp.data(), raw.size());
    verify_golden("F32", T_F32, raw, exp, 0.0f);
  }

  // F16 (id 1): normal +1.0, -1.0, +3.0, and subnormal 2^-15 (0x0200)
  {
    const uint16_t words[4] = {0x3C00u, 0xBC00u, 0x4200u, 0x0200u};
    std::vector<uint8_t> raw(8);
    for (int i = 0; i < 4; ++i) put_u16(&raw[static_cast<size_t>(2 * i)], words[i]);
    const std::vector<float> exp = {1.0f, -1.0f, 3.0f, 1.0f / 32768.0f};
    verify_golden("F16", T_F16, raw, exp, 0.0f);
  }

  // BF16 (id 30): +1.0, -2.5, +3.0, +0.0
  {
    const uint16_t words[4] = {0x3F80u, 0xC020u, 0x4040u, 0x0000u};
    std::vector<uint8_t> raw(8);
    for (int i = 0; i < 4; ++i) put_u16(&raw[static_cast<size_t>(2 * i)], words[i]);
    const std::vector<float> exp = {1.0f, -2.5f, 3.0f, 0.0f};
    verify_golden("BF16", T_BF16, raw, exp, 0.0f);
  }

  // Q4_0 (id 2, 32 elems, 18 B): y[j] = (lo - 8) * d, y[j+16] = (hi - 8) * d
  {
    std::vector<uint8_t> raw(18, 0);
    std::vector<float> exp(32, 0.0f);
    put_u16(raw.data(), 0x3800u);  // d = 0.5f
    for (int j = 0; j < 16; ++j) {
      const int lo = j;
      const int hi = 15 - j;
      raw[static_cast<size_t>(2 + j)] = static_cast<uint8_t>(lo | (hi << 4));
      exp[static_cast<size_t>(j)] = static_cast<float>(lo - 8) * 0.5f;
      exp[static_cast<size_t>(j + 16)] = static_cast<float>(hi - 8) * 0.5f;
    }
    verify_golden("Q4_0", T_Q4_0, raw, exp, 0.0f);
  }

  // Q4_1 (id 3, 32 elems, 20 B): y[j] = lo * d + m, y[j+16] = hi * d + m
  {
    std::vector<uint8_t> raw(20, 0);
    std::vector<float> exp(32, 0.0f);
    put_u16(raw.data(), 0x3400u);      // d = 0.25f
    put_u16(raw.data() + 2, 0xBC00u);  // m = -1.0f
    for (int j = 0; j < 16; ++j) {
      const int lo = (3 * j + 2) & 15;
      const int hi = (5 * j + 1) & 15;
      raw[static_cast<size_t>(4 + j)] = static_cast<uint8_t>(lo | (hi << 4));
      exp[static_cast<size_t>(j)] = static_cast<float>(lo) * 0.25f - 1.0f;
      exp[static_cast<size_t>(j + 16)] = static_cast<float>(hi) * 0.25f - 1.0f;
    }
    verify_golden("Q4_1", T_Q4_1, raw, exp, 0.0f);
  }

  // Q5_0 (id 6, 32 elems, 22 B): 5-bit unsigned - 16 scaled by d
  {
    std::vector<uint8_t> raw(22, 0);
    std::vector<float> exp(32, 0.0f);
    const uint32_t qh = 0xA55AA55Au;
    put_u16(raw.data(), 0x3800u);  // d = 0.5f
    put_u32(raw.data() + 2, qh);
    for (int j = 0; j < 16; ++j) {
      const int lo = j;
      const int hi = 15 - j;
      raw[static_cast<size_t>(6 + j)] = static_cast<uint8_t>(lo | (hi << 4));
      const int q0 = lo | (static_cast<int>((qh >> j) & 1u) << 4);
      const int q1 = hi | (static_cast<int>((qh >> (j + 16)) & 1u) << 4);
      exp[static_cast<size_t>(j)] = static_cast<float>(q0 - 16) * 0.5f;
      exp[static_cast<size_t>(j + 16)] = static_cast<float>(q1 - 16) * 0.5f;
    }
    verify_golden("Q5_0", T_Q5_0, raw, exp, 0.0f);
  }

  // Q5_1 (id 7, 32 elems, 24 B): 5-bit unsigned * d + m
  {
    std::vector<uint8_t> raw(24, 0);
    std::vector<float> exp(32, 0.0f);
    const uint32_t qh = 0x5AA55AA5u;
    put_u16(raw.data(), 0x3400u);      // d = 0.25f
    put_u16(raw.data() + 2, 0xB800u);  // m = -0.5f
    put_u32(raw.data() + 4, qh);
    for (int j = 0; j < 16; ++j) {
      const int lo = (j * 7) & 15;
      const int hi = (j * 11 + 3) & 15;
      raw[static_cast<size_t>(8 + j)] = static_cast<uint8_t>(lo | (hi << 4));
      const int q0 = lo | (static_cast<int>((qh >> j) & 1u) << 4);
      const int q1 = hi | (static_cast<int>((qh >> (j + 16)) & 1u) << 4);
      exp[static_cast<size_t>(j)] = static_cast<float>(q0) * 0.25f - 0.5f;
      exp[static_cast<size_t>(j + 16)] = static_cast<float>(q1) * 0.25f - 0.5f;
    }
    verify_golden("Q5_1", T_Q5_1, raw, exp, 0.0f);
  }

  // Q8_0 (id 8, 32 elems, 34 B): signed int8 * d
  {
    std::vector<uint8_t> raw(34, 0);
    std::vector<float> exp(32, 0.0f);
    put_u16(raw.data(), 0x3000u);  // d = 0.125f
    for (int j = 0; j < 32; ++j) {
      const int8_t q = static_cast<int8_t>(j * 8 - 124);
      raw[static_cast<size_t>(2 + j)] = static_cast<uint8_t>(q);
      exp[static_cast<size_t>(j)] = static_cast<float>(q) * 0.125f;
    }
    verify_golden("Q8_0", T_Q8_0, raw, exp, 0.0f);
  }

  // Q8_1 (id 9, 32 elems, 36 B): fp16 d, fp16 s, int8 q[32] -> q * d
  {
    std::vector<uint8_t> raw(36, 0);
    std::vector<float> exp(32, 0.0f);
    put_u16(raw.data(), 0x3400u);      // d = 0.25f
    put_u16(raw.data() + 2, 0x4200u);  // sum header (3.0f)
    for (int j = 0; j < 32; ++j) {
      const int8_t q = static_cast<int8_t>(j * 7 - 105);
      raw[static_cast<size_t>(4 + j)] = static_cast<uint8_t>(q);
      exp[static_cast<size_t>(j)] = static_cast<float>(q) * 0.25f;
    }
    verify_golden("Q8_1", T_Q8_1, raw, exp, 0.0f);
  }

  // Q2_K (id 10, 256 elems, 84 B): scales[16], qs[64], fp16 dall, fp16 dmin
  {
    std::vector<uint8_t> raw(84, 0);
    std::vector<float> exp(256, 0.0f);
    for (int s = 0; s < 16; ++s) {
      raw[static_cast<size_t>(s)] = static_cast<uint8_t>(((s % 7) + 1) | (((s % 5) + 1) << 4));
    }
    for (int m = 0; m < 64; ++m) {
      raw[static_cast<size_t>(16 + m)] = static_cast<uint8_t>(
          (m & 3) | (((m + 1) & 3) << 2) | (((m + 2) & 3) << 4) | (((m + 3) & 3) << 6));
    }
    put_u16(raw.data() + 80, 0x3800u);  // dall = 0.5f
    put_u16(raw.data() + 82, 0x3400u);  // dmin = 0.25f
    for (int sub = 0; sub < 16; ++sub) {
      const int n = sub >> 3;
      const int j = (sub >> 1) & 3;
      const int h = sub & 1;
      const uint8_t sc = raw[static_cast<size_t>(sub)];
      const float dl = 0.5f * static_cast<float>(sc & 0x0fu);
      const float ml = 0.25f * static_cast<float>(sc >> 4);
      for (int u = 0; u < 16; ++u) {
        const uint8_t qb = raw[static_cast<size_t>(16 + 32 * n + 16 * h + u)];
        const int q = (qb >> (2 * j)) & 3;
        exp[static_cast<size_t>(16 * sub + u)] = dl * static_cast<float>(q) - ml;
      }
    }
    verify_golden("Q2_K", T_Q2_K, raw, exp, 0.0f);
  }

  // Q3_K (id 11, 256 elems, 110 B): hmask[32], qs[64], 6-bit packed scales[12], fp16 dall
  {
    std::vector<uint8_t> raw(110, 0);
    std::vector<float> exp(256, 0.0f);
    for (int l = 0; l < 32; ++l) raw[static_cast<size_t>(l)] = static_cast<uint8_t>(0xA5u ^ static_cast<uint8_t>(l));
    for (int m = 0; m < 64; ++m) raw[static_cast<size_t>(32 + m)] = static_cast<uint8_t>(0xE4u ^ static_cast<uint8_t>(m * 3));
    int raw_sc[16] = {};
    for (int is = 0; is < 16; ++is) raw_sc[is] = (is * 5 + 3) & 63;
    uint8_t* sp = raw.data() + 96;
    for (int k = 0; k < 4; ++k) {
      sp[k] = static_cast<uint8_t>((raw_sc[k] & 0x0f) | ((raw_sc[k + 8] & 0x0f) << 4));
      sp[k + 4] = static_cast<uint8_t>((raw_sc[k + 4] & 0x0f) | ((raw_sc[k + 12] & 0x0f) << 4));
      sp[k + 8] = static_cast<uint8_t>(((raw_sc[k] >> 4) & 3) | (((raw_sc[k + 4] >> 4) & 3) << 2) |
                                       (((raw_sc[k + 8] >> 4) & 3) << 4) | (((raw_sc[k + 12] >> 4) & 3) << 6));
    }
    put_u16(raw.data() + 108, 0x3800u);  // dall = 0.5f
    for (int sub = 0; sub < 8; ++sub) {
      const int n = sub >> 2;
      const int j = sub & 3;
      for (int l = 0; l < 32; ++l) {
        const float dl = 0.5f * static_cast<float>(raw_sc[2 * sub + (l >= 16 ? 1 : 0)] - 32);
        const int low2 = (raw[static_cast<size_t>(32 + 32 * n + l)] >> (2 * j)) & 3;
        const int hbit = (raw[static_cast<size_t>(l)] >> sub) & 1;
        const int q = low2 - (hbit ? 0 : 4);
        exp[static_cast<size_t>(32 * sub + l)] = dl * static_cast<float>(q);
      }
    }
    verify_golden("Q3_K", T_Q3_K, raw, exp, 0.0f);
  }

  // Q4_K (id 12, 256 elems, 144 B): fp16 d, fp16 dmin, 6-bit scales/mins[12], qs[128]
  {
    std::vector<uint8_t> raw(144, 0);
    std::vector<float> exp(256, 0.0f);
    put_u16(raw.data(), 0x3800u);      // d = 0.5f
    put_u16(raw.data() + 2, 0x3400u);  // dmin = 0.25f
    const int sc6[8] = {3, 19, 35, 51, 9, 25, 41, 57};
    const int mn6[8] = {2, 18, 34, 50, 7, 23, 39, 55};
    for (int j = 0; j < 4; ++j) {
      raw[static_cast<size_t>(4 + j)] = static_cast<uint8_t>((sc6[j] & 63) | ((sc6[j + 4] >> 4) << 6));
      raw[static_cast<size_t>(8 + j)] = static_cast<uint8_t>((mn6[j] & 63) | ((mn6[j + 4] >> 4) << 6));
      raw[static_cast<size_t>(12 + j)] = static_cast<uint8_t>((sc6[j + 4] & 15) | ((mn6[j + 4] & 15) << 4));
    }
    for (int m = 0; m < 128; ++m) {
      const int lo = (m * 3 + 1) & 15;
      const int hi = (15 - (m & 15));
      raw[static_cast<size_t>(16 + m)] = static_cast<uint8_t>(lo | (hi << 4));
    }
    for (int grp = 0; grp < 4; ++grp) {
      const float d0 = 0.5f * static_cast<float>(sc6[2 * grp]);
      const float m0 = 0.25f * static_cast<float>(mn6[2 * grp]);
      const float d1 = 0.5f * static_cast<float>(sc6[2 * grp + 1]);
      const float m1 = 0.25f * static_cast<float>(mn6[2 * grp + 1]);
      for (int l = 0; l < 32; ++l) {
        const uint8_t qb = raw[static_cast<size_t>(16 + 32 * grp + l)];
        exp[static_cast<size_t>(64 * grp + l)] = d0 * static_cast<float>(qb & 15) - m0;
        exp[static_cast<size_t>(64 * grp + 32 + l)] = d1 * static_cast<float>(qb >> 4) - m1;
      }
    }
    verify_golden("Q4_K", T_Q4_K, raw, exp, 0.0f);
  }

  // Q5_K (id 13, 256 elems, 176 B): fp16 d, fp16 dmin, 6-bit scales/mins[12], qh[32], ql[128]
  {
    std::vector<uint8_t> raw(176, 0);
    std::vector<float> exp(256, 0.0f);
    put_u16(raw.data(), 0x3800u);      // d = 0.5f
    put_u16(raw.data() + 2, 0x3400u);  // dmin = 0.25f
    const int sc6[8] = {5, 21, 37, 53, 11, 27, 43, 59};
    const int mn6[8] = {4, 20, 36, 52, 6, 22, 38, 54};
    for (int j = 0; j < 4; ++j) {
      raw[static_cast<size_t>(4 + j)] = static_cast<uint8_t>((sc6[j] & 63) | ((sc6[j + 4] >> 4) << 6));
      raw[static_cast<size_t>(8 + j)] = static_cast<uint8_t>((mn6[j] & 63) | ((mn6[j + 4] >> 4) << 6));
      raw[static_cast<size_t>(12 + j)] = static_cast<uint8_t>((sc6[j + 4] & 15) | ((mn6[j + 4] & 15) << 4));
    }
    for (int l = 0; l < 32; ++l) raw[static_cast<size_t>(16 + l)] = static_cast<uint8_t>(0x96u ^ static_cast<uint8_t>(l));
    for (int m = 0; m < 128; ++m) raw[static_cast<size_t>(48 + m)] = static_cast<uint8_t>(((m * 5) & 15) | (((m * 9 + 2) & 15) << 4));
    for (int grp = 0; grp < 4; ++grp) {
      const float d0 = 0.5f * static_cast<float>(sc6[2 * grp]);
      const float m0 = 0.25f * static_cast<float>(mn6[2 * grp]);
      const float d1 = 0.5f * static_cast<float>(sc6[2 * grp + 1]);
      const float m1 = 0.25f * static_cast<float>(mn6[2 * grp + 1]);
      for (int l = 0; l < 32; ++l) {
        const uint8_t qhb = raw[static_cast<size_t>(16 + l)];
        const uint8_t qlb = raw[static_cast<size_t>(48 + 32 * grp + l)];
        const int q0 = (qlb & 15) + (((qhb >> (2 * grp)) & 1) ? 16 : 0);
        const int q1 = (qlb >> 4) + (((qhb >> (2 * grp + 1)) & 1) ? 16 : 0);
        exp[static_cast<size_t>(64 * grp + l)] = d0 * static_cast<float>(q0) - m0;
        exp[static_cast<size_t>(64 * grp + 32 + l)] = d1 * static_cast<float>(q1) - m1;
      }
    }
    verify_golden("Q5_K", T_Q5_K, raw, exp, 0.0f);
  }

  // Q6_K (id 14, 256 elems, 210 B): ql[128], qh[64], int8 sc[16], fp16 d
  {
    std::vector<uint8_t> raw(210, 0);
    std::vector<float> exp(256, 0.0f);
    for (int m = 0; m < 128; ++m) raw[static_cast<size_t>(m)] = static_cast<uint8_t>(((m * 3) & 15) | (((m * 7 + 5) & 15) << 4));
    for (int m = 0; m < 64; ++m) raw[static_cast<size_t>(128 + m)] = static_cast<uint8_t>(0xB4u ^ static_cast<uint8_t>(m));
    int8_t sc[16] = {};
    for (int k = 0; k < 16; ++k) {
      sc[k] = static_cast<int8_t>((k & 1 ? -1 : 1) * (k + 2));
      raw[static_cast<size_t>(192 + k)] = static_cast<uint8_t>(sc[k]);
    }
    put_u16(raw.data() + 208, 0x3400u);  // d = 0.25f
    for (int h = 0; h < 2; ++h) {
      for (int l = 0; l < 32; ++l) {
        const int is = l / 16;
        const uint8_t ql0 = raw[static_cast<size_t>(64 * h + l)];
        const uint8_t ql1 = raw[static_cast<size_t>(64 * h + l + 32)];
        const uint8_t qhb = raw[static_cast<size_t>(128 + 32 * h + l)];
        const int q1 = static_cast<int>((ql0 & 15) | (((qhb >> 0) & 3) << 4)) - 32;
        const int q2 = static_cast<int>((ql1 & 15) | (((qhb >> 2) & 3) << 4)) - 32;
        const int q3 = static_cast<int>((ql0 >> 4) | (((qhb >> 4) & 3) << 4)) - 32;
        const int q4 = static_cast<int>((ql1 >> 4) | (((qhb >> 6) & 3) << 4)) - 32;
        exp[static_cast<size_t>(128 * h + l)] = 0.25f * static_cast<float>(sc[8 * h + is]) * static_cast<float>(q1);
        exp[static_cast<size_t>(128 * h + l + 32)] = 0.25f * static_cast<float>(sc[8 * h + is + 2]) * static_cast<float>(q2);
        exp[static_cast<size_t>(128 * h + l + 64)] = 0.25f * static_cast<float>(sc[8 * h + is + 4]) * static_cast<float>(q3);
        exp[static_cast<size_t>(128 * h + l + 96)] = 0.25f * static_cast<float>(sc[8 * h + is + 6]) * static_cast<float>(q4);
      }
    }
    verify_golden("Q6_K", T_Q6_K, raw, exp, 0.0f);
  }

  // Q8_K (id 15, 256 elems, 292 B): f32 d, int8 qs[256], int16 bsums[16]
  {
    std::vector<uint8_t> raw(292, 0);
    std::vector<float> exp(256, 0.0f);
    const float d = 0.125f;
    std::memcpy(raw.data(), &d, sizeof(float));
    for (int j = 0; j < 256; ++j) {
      const int8_t q = static_cast<int8_t>((j * 5) - 120);
      raw[static_cast<size_t>(4 + j)] = static_cast<uint8_t>(q);
      exp[static_cast<size_t>(j)] = d * static_cast<float>(q);
    }
    for (int s = 0; s < 16; ++s) put_u16(raw.data() + 260 + 2 * s, static_cast<uint16_t>(s * 17));
    verify_golden("Q8_K", T_Q8_K, raw, exp, 0.0f);
  }

  // IQ2_XXS (id 16, 256 elems, 66 B): grid[0]=0x0808080808080808, grid[1]=0x080808080808082b
  {
    constexpr uint8_t kGrid[2][8] = {{8, 8, 8, 8, 8, 8, 8, 8}, {43, 8, 8, 8, 8, 8, 8, 8}};
    std::vector<uint8_t> raw(66, 0);
    std::vector<float> exp(256, 0.0f);
    put_u16(raw.data(), 0x4000u);  // d = 2.0f
    for (int ib = 0; ib < 8; ++ib) {
      const uint32_t sc4 = static_cast<uint32_t>((ib + 2) & 15);
      uint32_t a1 = sc4 << 28;
      const float db = 2.0f * (0.5f + static_cast<float>(sc4)) * 0.25f;
      for (int l = 0; l < 4; ++l) {
        const int gidx = (ib + l) & 1;
        const uint8_t s7 = static_cast<uint8_t>((ib * 13 + l * 29 + 1) & 127);
        raw[static_cast<size_t>(2 + 8 * ib + l)] = static_cast<uint8_t>(gidx);
        a1 |= static_cast<uint32_t>(s7) << (7 * l);
        const uint8_t signs = odd_parity_sign_byte(s7);
        for (int j = 0; j < 8; ++j) {
          const float sg = ((signs >> j) & 1u) ? -1.0f : 1.0f;
          exp[static_cast<size_t>(32 * ib + 8 * l + j)] = db * static_cast<float>(kGrid[gidx][j]) * sg;
        }
      }
      put_u32(raw.data() + 2 + 8 * ib + 4, a1);
    }
    verify_golden("IQ2_XXS", T_IQ2_XXS, raw, exp, 1e-6f);
  }

  // IQ2_XS (id 17, 256 elems, 74 B): grid[0]=0x08..08, grid[1]=0x08..2b, grid[2]=0x08..1919
  {
    constexpr uint8_t kGrid[3][8] = {
        {8, 8, 8, 8, 8, 8, 8, 8},
        {43, 8, 8, 8, 8, 8, 8, 8},
        {25, 25, 8, 8, 8, 8, 8, 8},
    };
    std::vector<uint8_t> raw(74, 0);
    std::vector<float> exp(256, 0.0f);
    put_u16(raw.data(), 0x4000u);  // d = 2.0f
    for (int ib = 0; ib < 8; ++ib) {
      const int sc_lo = (ib + 1) & 15;
      const int sc_hi = (14 - ib) & 15;
      raw[static_cast<size_t>(66 + ib)] = static_cast<uint8_t>(sc_lo | (sc_hi << 4));
      for (int l = 0; l < 4; ++l) {
        const int gidx = (ib + l) % 3;
        const uint8_t s7 = static_cast<uint8_t>((ib * 17 + l * 23 + 3) & 127);
        const uint16_t q16 = static_cast<uint16_t>(gidx | (static_cast<uint16_t>(s7) << 9));
        put_u16(raw.data() + 2 + 2 * (4 * ib + l), q16);
        const float db = 2.0f * (0.5f + static_cast<float>(l < 2 ? sc_lo : sc_hi)) * 0.25f;
        const uint8_t signs = odd_parity_sign_byte(s7);
        for (int j = 0; j < 8; ++j) {
          const float sg = ((signs >> j) & 1u) ? -1.0f : 1.0f;
          exp[static_cast<size_t>(32 * ib + 8 * l + j)] = db * static_cast<float>(kGrid[gidx][j]) * sg;
        }
      }
    }
    verify_golden("IQ2_XS", T_IQ2_XS, raw, exp, 1e-6f);
  }

  // IQ3_XXS (id 18, 256 elems, 98 B): grid[0]=0x04040404, grid[1]=0x04040414, grid[3]=0x04040c0c
  {
    constexpr uint8_t kGrid[3][4] = {{4, 4, 4, 4}, {20, 4, 4, 4}, {12, 12, 4, 4}};
    constexpr uint8_t kIdxMap[3] = {0u, 1u, 3u};
    std::vector<uint8_t> raw(98, 0);
    std::vector<float> exp(256, 0.0f);
    put_u16(raw.data(), 0x3C00u);  // d = 1.0f
    for (int ib = 0; ib < 8; ++ib) {
      const uint32_t sc4 = static_cast<uint32_t>((ib * 2 + 1) & 15);
      uint32_t aux32 = sc4 << 28;
      const float db = 1.0f * (0.5f + static_cast<float>(sc4)) * 0.5f;
      for (int l = 0; l < 4; ++l) {
        const int c0 = (ib + l) % 3;
        const int c1 = (ib + l + 1) % 3;
        raw[static_cast<size_t>(2 + 8 * ib + 2 * l + 0)] = kIdxMap[c0];
        raw[static_cast<size_t>(2 + 8 * ib + 2 * l + 1)] = kIdxMap[c1];
        const uint8_t s7 = static_cast<uint8_t>((ib * 19 + l * 31 + 5) & 127);
        aux32 |= static_cast<uint32_t>(s7) << (7 * l);
        const uint8_t signs = odd_parity_sign_byte(s7);
        for (int j = 0; j < 4; ++j) {
          const float sg0 = ((signs >> j) & 1u) ? -1.0f : 1.0f;
          const float sg1 = ((signs >> (j + 4)) & 1u) ? -1.0f : 1.0f;
          exp[static_cast<size_t>(32 * ib + 8 * l + j)] = db * static_cast<float>(kGrid[c0][j]) * sg0;
          exp[static_cast<size_t>(32 * ib + 8 * l + j + 4)] = db * static_cast<float>(kGrid[c1][j]) * sg1;
        }
      }
      put_u32(raw.data() + 66 + 4 * ib, aux32);
    }
    verify_golden("IQ3_XXS", T_IQ3_XXS, raw, exp, 1e-6f);
  }

  // IQ1_S (id 19, 256 elems, 50 B): grid[0]=0, grid[1]=0x00000002, grid[256]=0x01120120 (exercises qh high bits + delta sign)
  {
    constexpr uint8_t kGrid[3][8] = {
        {0, 0, 0, 0, 0, 0, 0, 0},
        {2, 0, 0, 0, 0, 0, 0, 0},
        {0, 1, 2, 1, 2, 0, 1, 0},  // iq1s_grid_gpu[256] = 0x01120120
    };
    std::vector<uint8_t> raw(50, 0);
    std::vector<float> exp(256, 0.0f);
    put_u16(raw.data(), 0x3800u);  // dall = 0.5f
    for (int ib = 0; ib < 8; ++ib) {
      const uint16_t sub_sc = static_cast<uint16_t>(ib & 7);
      const bool neg_delta = (ib & 1) != 0;
      uint16_t qh = static_cast<uint16_t>((sub_sc << 12) | (neg_delta ? 0x8000u : 0u));
      const float dl = 0.5f * static_cast<float>(2 * sub_sc + 1);
      const float delta = neg_delta ? -1.125f : -0.875f;
      for (int il = 0; il < 4; ++il) {
        const int c = (ib + il) % 3;
        raw[static_cast<size_t>(2 + 4 * ib + il)] = (c == 1) ? 1u : 0u;
        if (c == 2) qh |= static_cast<uint16_t>(1u << (3 * il));  // idx = 256
        for (int j = 0; j < 8; ++j) {
          exp[static_cast<size_t>(32 * ib + 8 * il + j)] = dl * (static_cast<float>(kGrid[c][j]) + delta);
        }
      }
      put_u16(raw.data() + 34 + 2 * ib, qh);
    }
    verify_golden("IQ1_S", T_IQ1_S, raw, exp, 1e-6f);
  }

  // IQ4_NL (id 20, 32 elems, 18 B): explicit kvalues_iq4nl[16] lookup
  {
    constexpr int kIq4Nl[16] = {-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113};
    std::vector<uint8_t> raw(18, 0);
    std::vector<float> exp(32, 0.0f);
    put_u16(raw.data(), 0x3400u);  // d = 0.25f
    for (int j = 0; j < 16; ++j) {
      const int lo = j;
      const int hi = 15 - j;
      raw[static_cast<size_t>(2 + j)] = static_cast<uint8_t>(lo | (hi << 4));
      exp[static_cast<size_t>(j)] = 0.25f * static_cast<float>(kIq4Nl[lo]);
      exp[static_cast<size_t>(j + 16)] = 0.25f * static_cast<float>(kIq4Nl[hi]);
    }
    verify_golden("IQ4_NL", T_IQ4_NL, raw, exp, 0.0f);
  }

  // IQ3_S (id 21, 256 elems, 110 B): grid[0]=0x01010101, grid[1]=0x01010103, grid[256]=0x05090507 (qh high bit)
  {
    constexpr uint8_t kGrid[3][4] = {{1, 1, 1, 1}, {3, 1, 1, 1}, {7, 5, 9, 5}};
    std::vector<uint8_t> raw(110, 0);
    std::vector<float> exp(256, 0.0f);
    put_u16(raw.data(), 0x3800u);  // d = 0.5f
    for (int pair = 0; pair < 4; ++pair) {
      const int sc_lo = (pair * 3 + 1) & 15;
      const int sc_hi = (12 - pair * 2) & 15;
      raw[static_cast<size_t>(106 + pair)] = static_cast<uint8_t>(sc_lo | (sc_hi << 4));
      for (int half = 0; half < 2; ++half) {
        const int ib = 2 * pair + half;
        const float db = 0.5f * static_cast<float>(1 + 2 * (half ? sc_hi : sc_lo));
        uint8_t qhb = 0u;
        for (int l = 0; l < 4; ++l) {
          const int c0 = (ib + l) % 3;
          const int c1 = (ib + l + 2) % 3;
          raw[static_cast<size_t>(2 + 8 * ib + 2 * l + 0)] = (c0 == 1) ? 1u : 0u;
          raw[static_cast<size_t>(2 + 8 * ib + 2 * l + 1)] = (c1 == 1) ? 1u : 0u;
          if (c0 == 2) qhb |= static_cast<uint8_t>(1u << (2 * l));
          if (c1 == 2) qhb |= static_cast<uint8_t>(1u << (2 * l + 1));
          const uint8_t signs = static_cast<uint8_t>(0x5Au ^ static_cast<uint8_t>(4 * ib + l));
          raw[static_cast<size_t>(74 + 4 * ib + l)] = signs;
          for (int j = 0; j < 4; ++j) {
            const float sg0 = ((signs >> j) & 1u) ? -1.0f : 1.0f;
            const float sg1 = ((signs >> (j + 4)) & 1u) ? -1.0f : 1.0f;
            exp[static_cast<size_t>(32 * ib + 8 * l + j)] = db * static_cast<float>(kGrid[c0][j]) * sg0;
            exp[static_cast<size_t>(32 * ib + 8 * l + j + 4)] = db * static_cast<float>(kGrid[c1][j]) * sg1;
          }
        }
        raw[static_cast<size_t>(66 + ib)] = qhb;
      }
    }
    verify_golden("IQ3_S", T_IQ3_S, raw, exp, 1e-6f);
  }

  // IQ2_S (id 22, 256 elems, 82 B): grid[0]=0x08..08, grid[1]=0x08..2b, grid[256]=0x0819081919191919 (qh high bits)
  {
    constexpr uint8_t kGrid[3][8] = {
        {8, 8, 8, 8, 8, 8, 8, 8},
        {43, 8, 8, 8, 8, 8, 8, 8},
        {25, 25, 25, 25, 25, 8, 25, 8},
    };
    std::vector<uint8_t> raw(82, 0);
    std::vector<float> exp(256, 0.0f);
    put_u16(raw.data(), 0x4000u);  // d = 2.0f
    for (int ib = 0; ib < 8; ++ib) {
      const int sc_lo = (ib + 2) & 15;
      const int sc_hi = (15 - ib) & 15;
      raw[static_cast<size_t>(74 + ib)] = static_cast<uint8_t>(sc_lo | (sc_hi << 4));
      uint8_t qhb = 0u;
      for (int l = 0; l < 4; ++l) {
        const int c = (ib + l) % 3;
        raw[static_cast<size_t>(2 + 4 * ib + l)] = (c == 1) ? 1u : 0u;
        if (c == 2) qhb |= static_cast<uint8_t>(1u << (2 * l));  // idx = 256
        const uint8_t signs = static_cast<uint8_t>(0xC3u ^ static_cast<uint8_t>(4 * ib + l));
        raw[static_cast<size_t>(34 + 4 * ib + l)] = signs;
        const float dl = 2.0f * (0.5f + static_cast<float>(l < 2 ? sc_lo : sc_hi)) * 0.25f;
        for (int j = 0; j < 8; ++j) {
          const float sg = ((signs >> j) & 1u) ? -1.0f : 1.0f;
          exp[static_cast<size_t>(32 * ib + 8 * l + j)] = dl * static_cast<float>(kGrid[c][j]) * sg;
        }
      }
      raw[static_cast<size_t>(66 + ib)] = qhb;
    }
    verify_golden("IQ2_S", T_IQ2_S, raw, exp, 1e-6f);
  }

  // IQ4_XS (id 23, 256 elems, 136 B): fp16 d, u16 scales_h, u8 scales_l[4], qs[128]
  {
    constexpr int kIq4Nl[16] = {-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113};
    std::vector<uint8_t> raw(136, 0);
    std::vector<float> exp(256, 0.0f);
    put_u16(raw.data(), 0x3400u);  // d = 0.25f
    const int ls[8] = {5, 19, 31, 33, 42, 50, 58, 63};
    uint16_t sh = 0u;
    for (int ib = 0; ib < 8; ++ib) {
      raw[static_cast<size_t>(4 + ib / 2)] |= static_cast<uint8_t>((ls[ib] & 15) << (4 * (ib & 1)));
      sh |= static_cast<uint16_t>(((ls[ib] >> 4) & 3) << (2 * ib));
    }
    put_u16(raw.data() + 2, sh);
    for (int ib = 0; ib < 8; ++ib) {
      const float dl = 0.25f * static_cast<float>(ls[ib] - 32);
      for (int j = 0; j < 16; ++j) {
        const int lo = (ib + j) & 15;
        const int hi = (15 - ((ib * 3 + j) & 15));
        raw[static_cast<size_t>(8 + 16 * ib + j)] = static_cast<uint8_t>(lo | (hi << 4));
        exp[static_cast<size_t>(32 * ib + j)] = dl * static_cast<float>(kIq4Nl[lo]);
        exp[static_cast<size_t>(32 * ib + j + 16)] = dl * static_cast<float>(kIq4Nl[hi]);
      }
    }
    verify_golden("IQ4_XS", T_IQ4_XS, raw, exp, 0.0f);
  }

  // IQ1_M (id 29, 256 elems, 56 B): qs[32], qh[16], scales[8] (top nibbles form fp16 dall = 0x3800 = 0.5f)
  {
    constexpr uint8_t kGrid[3][8] = {
        {0, 0, 0, 0, 0, 0, 0, 0},
        {2, 0, 0, 0, 0, 0, 0, 0},
        {0, 1, 2, 1, 2, 0, 1, 0},  // iq1s_grid_gpu[256]
    };
    std::vector<uint8_t> raw(56, 0);
    std::vector<float> exp(256, 0.0f);
    const uint16_t dall_bits = 0x3800u;  // 0.5f
    uint16_t sc_words[4] = {};
    for (int w = 0; w < 4; ++w) {
      const uint16_t top4 = static_cast<uint16_t>(((dall_bits >> (4 * w)) & 0x0fu) << 12);
      const uint16_t s0 = static_cast<uint16_t>((w + 1) & 7);
      const uint16_t s1 = static_cast<uint16_t>((w + 2) & 7);
      const uint16_t s2 = static_cast<uint16_t>((w + 3) & 7);
      const uint16_t s3 = static_cast<uint16_t>((w + 4) & 7);
      sc_words[w] = static_cast<uint16_t>(top4 | s0 | (s1 << 3) | (s2 << 6) | (s3 << 9));
      put_u16(raw.data() + 48 + 2 * w, sc_words[w]);
    }
    for (int ib = 0; ib < 8; ++ib) {
      const uint16_t s16 = sc_words[ib >> 1];
      const int sh_base = 6 * (ib & 1);
      for (int pair = 0; pair < 2; ++pair) {
        uint8_t qhb = 0u;
        for (int sub = 0; sub < 2; ++sub) {
          const int il = 2 * pair + sub;
          const int c = (ib + il) % 3;
          const bool neg_delta = ((ib + il) & 1) != 0;
          raw[static_cast<size_t>(4 * ib + il)] = (c == 1) ? 1u : 0u;
          if (c == 2) qhb |= static_cast<uint8_t>(1u << (4 * sub));
          if (neg_delta) qhb |= static_cast<uint8_t>(0x08u << (4 * sub));
          const int sub_sc = (s16 >> (sh_base + 3 * pair)) & 7;
          const float dl = 0.5f * static_cast<float>(2 * sub_sc + 1);
          const float delta = neg_delta ? -1.125f : -0.875f;
          for (int j = 0; j < 8; ++j) {
            exp[static_cast<size_t>(32 * ib + 8 * il + j)] = dl * (static_cast<float>(kGrid[c][j]) + delta);
          }
        }
        raw[static_cast<size_t>(32 + 2 * ib + pair)] = qhb;
      }
    }
    verify_golden("IQ1_M", T_IQ1_M, raw, exp, 1e-6f);
  }

  // TQ1_0 (id 34, 256 elems, 54 B): base-3 packed qs[48] (5 trits) + qh[4] (4 trits) + fp16 d
  // Byte 183 decodes to the 5 ternary values [+1, -1, 0, -1, +1]; bytes 0 -> [-1..], 128 -> [0..], 255 -> [+1..].
  {
    constexpr uint8_t kBytes[4] = {0u, 128u, 255u, 183u};
    constexpr int kTrits[4][5] = {
        {-1, -1, -1, -1, -1},
        {0, 0, 0, 0, 0},
        {1, 1, 1, 1, 1},
        {1, -1, 0, -1, 1},
    };
    std::vector<uint8_t> raw(54, 0);
    std::vector<float> exp(256, 0.0f);
    for (int i = 0; i < 52; ++i) raw[static_cast<size_t>(i)] = kBytes[i & 3];
    put_u16(raw.data() + 52, 0x3800u);  // d = 0.5f
    for (int j = 0; j < 256; ++j) {
      int byte_idx = 0, digit = 0;
      if (j < 160) {
        byte_idx = j & 31;
        digit = j >> 5;
      } else if (j < 240) {
        byte_idx = 32 + ((j - 160) & 15);
        digit = (j - 160) >> 4;
      } else {
        byte_idx = 48 + ((j - 240) & 3);
        digit = (j - 240) >> 2;
      }
      exp[static_cast<size_t>(j)] = 0.5f * static_cast<float>(kTrits[byte_idx & 3][digit]);
    }
    verify_golden("TQ1_0", T_TQ1_0, raw, exp, 0.0f);
  }

  // TQ2_0 (id 35, 256 elems, 66 B): 2-bit ternary qs[64], fp16 d
  {
    std::vector<uint8_t> raw(66, 0);
    std::vector<float> exp(256, 0.0f);
    for (int m = 0; m < 64; ++m) {
      const int c0 = m % 3, c1 = (m + 1) % 3, c2 = (m + 2) % 3, c3 = (m * 2) % 3;
      raw[static_cast<size_t>(m)] = static_cast<uint8_t>(c0 | (c1 << 2) | (c2 << 4) | (c3 << 6));
    }
    put_u16(raw.data() + 64, 0x3800u);  // d = 0.5f
    for (int j = 0; j < 256; ++j) {
      const int byte_idx = (j >> 7) * 32 + (j & 31);
      const int shift = 2 * ((j & 127) >> 5);
      const int code = ((raw[static_cast<size_t>(byte_idx)] >> shift) & 3) - 1;
      exp[static_cast<size_t>(j)] = 0.5f * static_cast<float>(code);
    }
    verify_golden("TQ2_0", T_TQ2_0, raw, exp, 0.0f);
  }

  // MXFP4 (id 39, 32 elems, 17 B): 1B UE8M0 scale (2^(e-127)) + 16B E2M1 nibbles
  {
    constexpr float kE2m1[16] = {
        0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f,
        -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f,
    };
    std::vector<uint8_t> raw(17, 0);
    std::vector<float> exp(32, 0.0f);
    raw[0] = 128u;  // 2^(128 - 127) = 2.0f
    for (int j = 0; j < 16; ++j) {
      const int lo = j;
      const int hi = 15 - j;
      raw[static_cast<size_t>(1 + j)] = static_cast<uint8_t>(lo | (hi << 4));
      exp[static_cast<size_t>(j)] = 2.0f * kE2m1[lo];
      exp[static_cast<size_t>(j + 16)] = 2.0f * kE2m1[hi];
    }
    verify_golden("MXFP4", T_MXFP4, raw, exp, 0.0f);
  }

  // GGML_NVFP4 (id 40, 64 elems, 36 B): 4 x UE4M3 scales + 4 x 8B E2M1 sub-blocks of 16 elems
  {
    constexpr float kE2m1[16] = {
        0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f,
        -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f,
    };
    const uint8_t ue4m3_raw[4] = {0x38u, 0x44u, 0x32u, 0x04u};
    const float scales[4] = {1.0f, 3.0f, 0.625f, 0.0078125f};
    std::vector<uint8_t> raw(36, 0);
    std::vector<float> exp(64, 0.0f);
    for (int s = 0; s < 4; ++s) {
      raw[static_cast<size_t>(s)] = ue4m3_raw[s];
      for (int j = 0; j < 8; ++j) {
        const int lo = (2 * s + j) & 15;
        const int hi = (15 - ((s + 2 * j) & 15));
        raw[static_cast<size_t>(4 + 8 * s + j)] = static_cast<uint8_t>(lo | (hi << 4));
        exp[static_cast<size_t>(16 * s + j)] = scales[s] * kE2m1[lo];
        exp[static_cast<size_t>(16 * s + j + 8)] = scales[s] * kE2m1[hi];
      }
    }
    verify_golden("GGML_NVFP4", T_GGML_NVFP4, raw, exp, 0.0f);
    // Regression: UE4M3 half-scale must treat bit-7-masked zero/NaN codes (0x00, 0x7f, 0x80, 0xff) as 0.0f.
    ck.check(vx::quant::nvfp::ue4m3_to_f32_half(0x00u) == 0.0f &&
             vx::quant::nvfp::ue4m3_to_f32_half(0x7fu) == 0.0f &&
             vx::quant::nvfp::ue4m3_to_f32_half(0x80u) == 0.0f &&
             vx::quant::nvfp::ue4m3_to_f32_half(0xffu) == 0.0f,
             std::format("ue4m3_to_f32_half NaN/zero handling (0xff={:.6f})",
                         vx::quant::nvfp::ue4m3_to_f32_half(0xffu)));
  }

  // Q1_0 (id 41, 128 elems, 18 B): fp16 d + 16B bitset (bit ? +d : -d)
  {
    std::vector<uint8_t> raw(18, 0);
    std::vector<float> exp(128, 0.0f);
    put_u16(raw.data(), 0x3A00u);  // d = 0.75f
    for (int k = 0; k < 16; ++k) raw[static_cast<size_t>(2 + k)] = static_cast<uint8_t>(0xA5u ^ static_cast<uint8_t>(k * 13));
    for (int j = 0; j < 128; ++j) {
      const uint8_t bit = (raw[static_cast<size_t>(2 + (j >> 3))] >> (j & 7)) & 1u;
      exp[static_cast<size_t>(j)] = bit ? 0.75f : -0.75f;
    }
    verify_golden("Q1_0", T_Q1_0, raw, exp, 0.0f);
  }

  // Q2_0 (id 42, 64 elems, 18 B): fp16 d + 16B 2-bit codes ((q - 1) * d)
  {
    std::vector<uint8_t> raw(18, 0);
    std::vector<float> exp(64, 0.0f);
    put_u16(raw.data(), 0x3800u);  // d = 0.5f
    for (int k = 0; k < 16; ++k) {
      raw[static_cast<size_t>(2 + k)] = static_cast<uint8_t>(
          (k & 3) | (((k + 1) & 3) << 2) | (((k + 2) & 3) << 4) | (((k + 3) & 3) << 6));
    }
    for (int j = 0; j < 64; ++j) {
      const int q = (raw[static_cast<size_t>(2 + j / 4)] >> (2 * (j % 4))) & 3;
      exp[static_cast<size_t>(j)] = static_cast<float>(q - 1) * 0.5f;
    }
    verify_golden("Q2_0", T_Q2_0, raw, exp, 0.0f);
  }

  // VX_NVFP4 (id 54, 32 elems, 18 B): dual FP8 E4M3 micro-scales + 16B E2M1 nibbles
  {
    constexpr float kE2m1[16] = {
        0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f,
        -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f,
    };
    std::vector<uint8_t> raw(18, 0);
    std::vector<float> exp(32, 0.0f);
    raw[0] = 0x38u;  // +1.0f
    raw[1] = 0xC4u;  // -3.0f
    for (int j = 0; j < 16; ++j) {
      const int lo = j;
      const int hi = 15 - j;
      raw[static_cast<size_t>(2 + j)] = static_cast<uint8_t>(lo | (hi << 4));
      exp[static_cast<size_t>(j)] = 1.0f * kE2m1[lo];
      exp[static_cast<size_t>(j + 16)] = -3.0f * kE2m1[hi];
    }
    verify_golden("VX_NVFP4", T_NVFP4, raw, exp, 0.0f);
  }

  // VX_NVFP3 (id 55, 32 elems, 14 B): dual FP8 E4M3 micro-scales + 12B NL3_16 3-bit codes
  {
    constexpr int kTab[8] = {-113, -72, -41, -13, 13, 41, 72, 113};
    std::vector<uint8_t> raw(14, 0);
    std::vector<float> exp(32, 0.0f);
    raw[0] = 0x38u;  // +1.0f
    raw[1] = 0x40u;  // +2.0f
    uint32_t L0 = 0u, L1 = 0u, H = 0u;
    for (int v = 0; v < 32; ++v) {
      const uint32_t code = static_cast<uint32_t>((v * 3 + 1) & 7);
      const int u = v & 15;
      const uint32_t lo2 = (code & 3u) << (4 * (u & 7) + 2 * (u >> 3));
      if (v < 16) L0 |= lo2;
      else L1 |= lo2;
      H |= ((code >> 2) & 1u) << (4 * (v & 7) + (v >> 3));
      const float sc = (v < 16 ? 1.0f : 2.0f) * (1.0f / 64.0f);
      exp[static_cast<size_t>(v)] = sc * static_cast<float>(kTab[code]);
    }
    put_u32(raw.data() + 2, L0);
    put_u32(raw.data() + 6, L1);
    put_u32(raw.data() + 10, H);
    verify_golden("VX_NVFP3", T_NVFP3, raw, exp, 0.0f);
  }

  // Scalar integer/float metadata types I8 (24), I16 (25), I32 (26), I64 (27), F64 (28):
  // verify exact GgmlTypeInfo table metadata and explicit non-weight rejection in dequant_row.
  {
    struct ScalarTypeSpec {
      uint32_t id;
      const char* name;
      uint32_t bytes;
    };
    const ScalarTypeSpec specs[5] = {
        {24u, "I8", 1u}, {25u, "I16", 2u}, {26u, "I32", 4u}, {27u, "I64", 8u}, {28u, "F64", 8u}};
    bool scalar_meta_ok = true;
    for (const auto& sp : specs) {
      const auto info = ggml_type_info(sp.id);
      const auto tb = ggml_tensor_bytes(sp.id, 64u);
      bool rejected = false;
      uint8_t dummy[8] = {};
      float out_f = 0.0f;
      try {
        quant::dequant_row(sp.id, dummy, &out_f, 1);
      } catch (const vx::Error&) {
        rejected = true;
      }
      if (!info || info->name != sp.name || info->block_elems != 1u || info->block_bytes != sp.bytes ||
          !tb || *tb != 64u * sp.bytes || quant::dequant_supported(sp.id) || !rejected) {
        scalar_meta_ok = false;
      }
    }
    ck.check(scalar_meta_ok, "golden scalar metadata types I8/I16/I32/I64/F64 (ids 24..28): exact sizes + clean rejection");
  }

  // Internal 4-row lane formats IQ3_XXS_L4 (48), IQ3_S_L4 (49), IQ2_S_L4 (50) via dequant_row_l4 (ncols = 2560)
  {
    struct L4Case {
      uint32_t l4_id;
      int base_id;
      const char* name;
    };
    const L4Case l4_cases[3] = {
        {48u, 18, "IQ3_XXS_L4"},
        {49u, 21, "IQ3_S_L4"},
        {50u, 22, "IQ2_S_L4"},
    };
    for (const auto& lc : l4_cases) {
      const int blk_bytes = kern::lane::block_bytes(lc.base_id);
      const int64_t rb = 10 * blk_bytes;
      std::vector<uint8_t> canon4(static_cast<size_t>(4 * rb), 0);
      std::vector<float> exp4(4 * 2560, 0.0f);
      for (int r = 0; r < 4; ++r) {
        for (int sb = 0; sb < 10; ++sb) {
          uint8_t* b = canon4.data() + static_cast<size_t>(r * rb + sb * blk_bytes);
          float* ey = exp4.data() + static_cast<size_t>(r * 2560 + sb * 256);
          put_u16(b, 0x3800u);  // d = 0.5f
          if (lc.base_id == 18) {
            for (int ib = 0; ib < 8; ++ib) {
              const uint32_t sc4 = static_cast<uint32_t>((r + sb + ib) & 15);
              uint32_t aux32 = sc4 << 28;
              const float db = 0.5f * (0.5f + static_cast<float>(sc4)) * 0.5f;
              for (int l = 0; l < 4; ++l) {
                const int g0 = (r + ib + l) & 1;
                const int g1 = (sb + ib + l) & 1;
                b[2 + 8 * ib + 2 * l + 0] = static_cast<uint8_t>(g0);
                b[2 + 8 * ib + 2 * l + 1] = static_cast<uint8_t>(g1);
                const uint8_t s7 = static_cast<uint8_t>((r * 29 + sb * 11 + ib * 7 + l) & 127);
                aux32 |= static_cast<uint32_t>(s7) << (7 * l);
                const uint8_t signs = odd_parity_sign_byte(s7);
                for (int j = 0; j < 4; ++j) {
                  const float v0 = static_cast<float>((g0 == 1 && j == 0) ? 20 : 4);
                  const float v1 = static_cast<float>((g1 == 1 && j == 0) ? 20 : 4);
                  ey[32 * ib + 8 * l + j] = db * v0 * (((signs >> j) & 1u) ? -1.0f : 1.0f);
                  ey[32 * ib + 8 * l + j + 4] = db * v1 * (((signs >> (j + 4)) & 1u) ? -1.0f : 1.0f);
                }
              }
              put_u32(b + 66 + 4 * ib, aux32);
            }
          } else if (lc.base_id == 21) {
            for (int pair = 0; pair < 4; ++pair) {
              const int sc_lo = (r + sb + pair) & 15;
              const int sc_hi = (15 - ((r * 2 + sb + pair) & 15));
              b[106 + pair] = static_cast<uint8_t>(sc_lo | (sc_hi << 4));
              for (int half = 0; half < 2; ++half) {
                const int ib = 2 * pair + half;
                const float db = 0.5f * static_cast<float>(1 + 2 * (half ? sc_hi : sc_lo));
                for (int l = 0; l < 4; ++l) {
                  const int g0 = (r + ib + l) & 1;
                  const int g1 = (sb + ib + l + 1) & 1;
                  b[2 + 8 * ib + 2 * l + 0] = static_cast<uint8_t>(g0);
                  b[2 + 8 * ib + 2 * l + 1] = static_cast<uint8_t>(g1);
                  const uint8_t signs = static_cast<uint8_t>(0x3Cu ^ static_cast<uint8_t>(r * 9 + sb * 3 + 4 * ib + l));
                  b[74 + 4 * ib + l] = signs;
                  for (int j = 0; j < 4; ++j) {
                    const float v0 = static_cast<float>((g0 == 1 && j == 0) ? 3 : 1);
                    const float v1 = static_cast<float>((g1 == 1 && j == 0) ? 3 : 1);
                    ey[32 * ib + 8 * l + j] = db * v0 * (((signs >> j) & 1u) ? -1.0f : 1.0f);
                    ey[32 * ib + 8 * l + j + 4] = db * v1 * (((signs >> (j + 4)) & 1u) ? -1.0f : 1.0f);
                  }
                }
              }
            }
          } else {
            for (int ib = 0; ib < 8; ++ib) {
              const int sc_lo = (r + sb + ib) & 15;
              const int sc_hi = (14 - ((r + sb * 2 + ib) & 15)) & 15;
              b[74 + ib] = static_cast<uint8_t>(sc_lo | (sc_hi << 4));
              for (int l = 0; l < 4; ++l) {
                const int g0 = (r + sb + ib + l) & 1;
                b[2 + 4 * ib + l] = static_cast<uint8_t>(g0);
                const uint8_t signs = static_cast<uint8_t>(0x69u ^ static_cast<uint8_t>(r * 7 + sb * 5 + 4 * ib + l));
                b[34 + 4 * ib + l] = signs;
                const float dl = 0.5f * (0.5f + static_cast<float>(l < 2 ? sc_lo : sc_hi)) * 0.25f;
                for (int j = 0; j < 8; ++j) {
                  const float v0 = static_cast<float>((g0 == 1 && j == 0) ? 43 : 8);
                  ey[32 * ib + 8 * l + j] = dl * v0 * (((signs >> j) & 1u) ? -1.0f : 1.0f);
                }
              }
            }
          }
        }
      }
      std::vector<uint8_t> group(static_cast<size_t>(kern::lane::group_bytes(lc.base_id)), 0);
      kern::lane::to_lane_group(lc.base_id, canon4.data(), rb, group.data());
      float max_diff = 0.0f;
      bool ok = true;
      for (int r = 0; r < 4; ++r) {
        std::vector<float> got(2560, -999.0f);
        quant::dequant_row_l4(lc.l4_id, group.data(), r, got.data(), 2560);
        for (int c = 0; c < 2560; ++c) {
          const float diff = std::fabs(got[static_cast<size_t>(c)] - exp4[static_cast<size_t>(r * 2560 + c)]);
          if (!std::isfinite(diff) || diff > 1e-6f) ok = false;
          if (diff > max_diff) max_diff = diff;
        }
      }
      ck.check(ok, std::format("golden {:<11} (id {:>2}): 4x2560 max_diff={:.2e}", lc.name, lc.l4_id, max_diff));
    }
  }

  // Internal NL3 4-row group formats NL3_32 (51), NL3_16 (52), NL3_8 (53) via dequant_row_l4 (ncols = 2560)
  {
    struct Nl3Spec {
      uint32_t id;
      const char* name;
      int grain;
      int grp_bytes;
      int levels[4];
    };
    const Nl3Spec nl_specs[3] = {
        {51u, "NL3_32", 32, 4080, {12, 38, 68, 108}},
        {52u, "NL3_16", 16, 4240, {13, 41, 72, 113}},
        {53u, "NL3_8", 8, 4560, {14, 43, 75, 115}},
    };
    auto set_nl3_chunk_u32 = [](uint8_t* gb, int i, int t, int o, uint32_t w) {
      for (int b = 0; b < 4; ++b) {
        const int ob = o + b;
        const uint8_t val = static_cast<uint8_t>((w >> (8 * b)) & 0xffu);
        if (ob < 48) gb[((i * 3 + (ob >> 4)) * 16 + t) * 16 + (ob & 15)] = val;
        else if (ob < 56) gb[3072 + i * 128 + 8 * t + (ob - 48)] = val;
        else gb[3584 + i * 64 + 4 * t + (ob - 56)] = val;
      }
    };
    for (const auto& sp : nl_specs) {
      std::vector<uint8_t> gb(static_cast<size_t>(sp.grp_bytes), 0);
      std::vector<float> exp4(4 * 2560, 0.0f);
      // Set all superblock scales d = 0.5f (0x3800) in the d-tail [3840..3919]
      for (int off = 3840; off < 3920; off += 2) put_u16(gb.data() + off, 0x3800u);
      // Populate deterministic 4-bit multipliers m in [3920..grp_bytes)
      for (int off = 3920; off < sp.grp_bytes; ++off) {
        const int m_lo = (off * 3 + 1) & 15;
        const int m_hi = (off * 5 + 2) & 15;
        gb[static_cast<size_t>(off)] = static_cast<uint8_t>(m_lo | (m_hi << 4));
      }
      // Populate deterministic 3-bit codes for every (row i, item k) and compute expected floats from spec formula
      for (int r = 0; r < 4; ++r) {
        for (int k = 0; k < 80; ++k) {
          const int q = k >> 4;
          const int t = k & 15;
          const int j = (q == 0) ? 0 : (q == 1) ? 3 : (q == 2) ? 1 : (q == 3) ? 4 : 2;
          uint32_t L0 = 0u, L1 = 0u, H = 0u;
          int mults[4] = {};
          const uint8_t* cc = gb.data() + 3920;
          if (sp.grain == 32) {
            const uint8_t mb = cc[r * 40 + (4 * (t >> 3) + ((t & 7) >> 1)) * 5 + j];
            mults[0] = (t & 1) ? (mb >> 4) : (mb & 15);
          } else if (sp.grain == 16) {
            const uint8_t mb = cc[r * 80 + 5 * t + j];
            mults[0] = mb & 15;
            mults[1] = mb >> 4;
          } else {
            for (int s = 0; s < 2; ++s) {
              const uint8_t mb = cc[r * 160 + 10 * t + 2 * j + s];
              mults[2 * s] = mb & 15;
              mults[2 * s + 1] = mb >> 4;
            }
          }
          for (int v = 0; v < 32; ++v) {
            const int code = (r * 3 + k * 5 + v) & 7;
            const int u = v & 15;
            const uint32_t lo2 = static_cast<uint32_t>(code & 3) << (4 * (u & 7) + 2 * (u >> 3));
            if (v < 16) L0 |= lo2;
            else L1 |= lo2;
            H |= static_cast<uint32_t>((code >> 2) & 1) << (4 * (v & 7) + (v >> 3));
            const int mag = sp.levels[code < 4 ? (3 - code) : (code - 4)];
            const float lvl = static_cast<float>(code < 4 ? -mag : mag) / 127.0f;
            const float sc = 0.5f * static_cast<float>(1 + 2 * mults[v / sp.grain]);
            exp4[static_cast<size_t>(r * 2560 + 32 * k + v)] = sc * lvl;
          }
          set_nl3_chunk_u32(gb.data(), r, t, 8 * j, L0);
          set_nl3_chunk_u32(gb.data(), r, t, 8 * j + 4, L1);
          set_nl3_chunk_u32(gb.data(), r, t, 40 + 4 * j, H);
        }
      }
      float max_diff = 0.0f;
      bool ok = true;
      for (int r = 0; r < 4; ++r) {
        std::vector<float> got(2560, -999.0f);
        quant::dequant_row_l4(sp.id, gb.data(), r, got.data(), 2560);
        for (int c = 0; c < 2560; ++c) {
          const float diff = std::fabs(got[static_cast<size_t>(c)] - exp4[static_cast<size_t>(r * 2560 + c)]);
          if (!std::isfinite(diff) || diff > 1e-5f) ok = false;
          if (diff > max_diff) max_diff = diff;
        }
      }
      ck.check(ok, std::format("golden {:<11} (id {:>2}): 4x2560 max_diff={:.2e}", sp.name, sp.id, max_diff));
    }
  }
}

}  // namespace

int main() {
  scrub_vx_environment();
  clear_env_var("VX_KV_DTYPE");
  clear_env_var("VX_CPU_ISA");

  CheckState ck;
  test_independent_golden_vectors(ck);

  const auto flags = platform::isa_flags();
  const auto ci = platform::cpu_info();

  // 1. isa_name() & platform::cpu_info() sanity
  const bool names_ok = std::strcmp(isa_name(Isa::Scalar), "scalar") == 0 &&
                        std::strcmp(isa_name(Isa::Avx2), "avx2") == 0 &&
                        std::strcmp(isa_name(Isa::Avx512), "avx512") == 0 &&
                        std::strcmp(isa_name(Isa::Neon), "neon") == 0;
  ck.check(names_ok && !ci.cpus.empty(),
           std::format("isa_name table + cpu_info ({} logical CPUs, avx2={}, avx512f={}, neon={})",
                       ci.cpus.size(), flags.avx2, flags.avx512f, flags.neon));

  // 2. select_isa() overrides & safe fallback on non-AVX512 / non-NEON CPUs
  bool hw_avx512 = false;
  bool hw_avx2 = false;
  bool hw_neon = false;
#if defined(__x86_64__) || defined(_M_X64)
  hw_avx512 = flags.avx512f && flags.avx512bw && flags.avx512vl && flags.fma && flags.f16c;
  hw_avx2 = flags.avx2 && flags.fma && flags.f16c;
#elif defined(__aarch64__) || defined(_M_ARM64)
  hw_neon = flags.neon;
#endif
  const bool hw_avx512_dq = hw_avx512 && flags.avx512dq;
  const Isa expected_avx2_req = hw_avx2 ? Isa::Avx2 : Isa::Scalar;
  const Isa expected_neon_req = hw_neon ? Isa::Neon : Isa::Scalar;

  set_env_isa("scalar");
  const Isa got_scalar = select_isa();
  set_env_isa("avx2");
  const Isa got_avx2 = select_isa();
  set_env_isa("avx512");
  const Isa got_avx512 = select_isa();
  set_env_isa("neon");
  const Isa got_neon = select_isa();
  set_env_isa("auto");
  const Isa got_auto = select_isa();
  set_env_isa(nullptr);
  const Isa got_unset = select_isa();

  const bool avx512_req_ok = hw_avx512
                                 ? (got_avx512 == Isa::Avx512 || (!hw_avx512_dq && got_avx512 == expected_avx2_req))
                                 : (got_avx512 == expected_avx2_req);
  const bool auto_ok = (got_auto == got_unset) &&
                       (hw_avx2 ? (got_auto == Isa::Avx2 || (hw_avx512 && got_auto == Isa::Avx512))
                                : hw_neon ? (got_auto == Isa::Neon)
                                          : (got_auto == Isa::Scalar));

  ck.check(got_scalar == Isa::Scalar &&
               got_avx2 == expected_avx2_req &&
               avx512_req_ok &&
               got_neon == expected_neon_req &&
               auto_ok,
           std::format("select_isa overrides: scalar={}, avx2={}, avx512={} (safe fallback), neon={}, auto={}",
                       isa_name(got_scalar), isa_name(got_avx2), isa_name(got_avx512), isa_name(got_neon), isa_name(got_auto)));

  // 3. Explicit SIGILL-guard check when Isa::Avx512 and Isa::Neon are passed directly to chunk_gate_up / chunk_down
  std::mt19937 rng(20261111u);
  {
    const int ncols = 256, nn = 64, nrows = 16, T = 2;
    std::vector<uint8_t> gate_b, up_b, down_b;
    build_synthetic_matrix(T_Q8_0, nn, ncols, rng, gate_b);
    build_synthetic_matrix(T_Q8_0, nn, ncols, rng, up_b);
    build_synthetic_matrix(T_Q8_0, nrows, nn, rng, down_b);
    const size_t gu_rb = static_cast<size_t>(*ggml_tensor_bytes(T_Q8_0, ncols));
    const size_t dn_rb = static_cast<size_t>(*ggml_tensor_bytes(T_Q8_0, nn));
    std::vector<float> x(static_cast<size_t>(T) * ncols, 0.25f);
    std::vector<float> h_ref(static_cast<size_t>(T) * nn, 0.f), h_512(static_cast<size_t>(T) * nn, 0.f), h_neon(static_cast<size_t>(T) * nn, 0.f);
    std::vector<double> o_ref(static_cast<size_t>(T) * nrows, 0.0), o_512(static_cast<size_t>(T) * nrows, 0.0), o_neon(static_cast<size_t>(T) * nrows, 0.0);
    GuWeights gw{};
    gw.type = T_Q8_0, gw.gate = gate_b.data(), gw.up = up_b.data(), gw.rb = gu_rb;
    chunk_gate_up(Isa::Scalar, gw, nn, ncols, x.data(), ncols, T, h_ref.data(), nn, Accum::F64);
    chunk_gate_up(Isa::Avx512, gw, nn, ncols, x.data(), ncols, T, h_512.data(), nn, Accum::F64);
    chunk_gate_up(Isa::Neon, gw, nn, ncols, x.data(), ncols, T, h_neon.data(), nn, Accum::F64);
    chunk_down(Isa::Scalar, T_Q8_0, down_b.data(), dn_rb, nrows, nn, h_ref.data(), nn, T, o_ref.data(), nrows, Accum::F64);
    chunk_down(Isa::Avx512, T_Q8_0, down_b.data(), dn_rb, nrows, nn, h_ref.data(), nn, T, o_512.data(), nrows, Accum::F64);
    chunk_down(Isa::Neon, T_Q8_0, down_b.data(), dn_rb, nrows, nn, h_ref.data(), nn, T, o_neon.data(), nrows, Accum::F64);
    double err = 0.0;
    for (size_t i = 0; i < o_ref.size(); ++i) {
      const double den = std::fabs(o_ref[i]) + 1e-6;
      err = std::max(err, std::fabs(o_512[i] - o_ref[i]) / den);
      err = std::max(err, std::fabs(o_neon[i] - o_ref[i]) / den);
    }
    ck.check(err < 1e-12, std::format("direct Isa::Avx512 / Isa::Neon clamp_isa guard (err {:.2e})", err));
  }

  // 4. All 32 formats: dequant_row + Scalar/SIMD batch invariance (T=1 vs T=3) + accuracy across Accum::{F64, F32D, F32}
  const uint32_t all_32_formats[32] = {
      T_F32,     T_F16,        T_BF16,    T_Q4_0,    T_Q4_1,       T_Q5_0,   T_Q5_1,    T_Q8_0,
      T_Q8_1,    T_Q2_K,       T_Q3_K,    T_Q4_K,    T_Q5_K,       T_Q6_K,   T_Q8_K,    T_IQ2_XXS,
      T_IQ2_XS,  T_IQ3_XXS,    T_IQ1_S,   T_IQ4_NL,  T_IQ3_S,      T_IQ2_S,  T_IQ4_XS,  T_IQ1_M,
      T_TQ1_0,   T_TQ2_0,      T_MXFP4,   T_GGML_NVFP4, T_Q1_0,    T_Q2_0,   T_NVFP4,   T_NVFP3,
  };

  std::vector<Isa> test_isas = {Isa::Scalar};
  if (hw_avx2) test_isas.push_back(Isa::Avx2);
  if (hw_avx512) test_isas.push_back(Isa::Avx512);
  if (hw_neon) test_isas.push_back(Isa::Neon);

  const int ncols = 256, gu_nn = 64, dn_nrows = 16, dn_nn = 256, R = 3;
  std::normal_distribution<float> xnd(0.f, 1.f);
  std::vector<float> x_in(static_cast<size_t>(R) * ncols);
  std::vector<float> h_in(static_cast<size_t>(R) * dn_nn);
  for (auto& v : x_in) v = xnd(rng);
  for (auto& v : h_in) v = xnd(rng);

  for (uint32_t ft : all_32_formats) {
    std::vector<uint8_t> gate_b, up_b, down_b;
    build_synthetic_matrix(ft, gu_nn, ncols, rng, gate_b);
    build_synthetic_matrix(ft, gu_nn, ncols, rng, up_b);
    build_synthetic_matrix(ft, dn_nrows, dn_nn, rng, down_b);
    const size_t gu_rb = static_cast<size_t>(*ggml_tensor_bytes(ft, ncols));
    const size_t dn_rb = static_cast<size_t>(*ggml_tensor_bytes(ft, dn_nn));

    std::vector<float> dq(ncols, 0.f);
    quant::dequant_row(ft, gate_b.data(), dq.data(), ncols);
    double l1 = 0.0;
    bool finite_ok = true;
    for (float v : dq) {
      if (!std::isfinite(v)) finite_ok = false;
      l1 += std::fabs(v);
    }

    GuWeights gw{};
    gw.type = ft, gw.gate = gate_b.data(), gw.up = up_b.data(), gw.rb = gu_rb;

    std::vector<float> gu_ref(static_cast<size_t>(R) * gu_nn);
    std::vector<double> dn_ref(static_cast<size_t>(R) * dn_nrows);
    chunk_gate_up(Isa::Scalar, gw, gu_nn, ncols, x_in.data(), ncols, R, gu_ref.data(), gu_nn, Accum::F64);
    chunk_down(Isa::Scalar, ft, down_b.data(), dn_rb, dn_nrows, dn_nn, h_in.data(), dn_nn, R, dn_ref.data(), dn_nrows, Accum::F64);

    double max_gu_abs = 1e-3, max_dn_abs = 1e-3;
    for (float v : gu_ref) max_gu_abs = std::max(max_gu_abs, std::fabs(static_cast<double>(v)));
    for (double v : dn_ref) max_dn_abs = std::max(max_dn_abs, std::fabs(v));

    size_t inv_diffs = 0;
    double worst_f64_gu = 0.0, worst_f64_dn = 0.0, worst_f32_gu = 0.0, worst_f32_dn = 0.0;

    for (Isa isa : test_isas) {
      for (Accum acc : {Accum::F64, Accum::F32D, Accum::F32}) {
        std::vector<float> gu3(static_cast<size_t>(R) * gu_nn, 0.f), gu1(gu_nn, 0.f);
        std::vector<double> dn3(static_cast<size_t>(R) * dn_nrows, 0.0), dn1(dn_nrows, 0.0);
        chunk_gate_up(isa, gw, gu_nn, ncols, x_in.data(), ncols, R, gu3.data(), gu_nn, acc);
        chunk_gate_up(isa, gw, gu_nn, ncols, x_in.data(), ncols, 1, gu1.data(), gu_nn, acc);
        chunk_down(isa, ft, down_b.data(), dn_rb, dn_nrows, dn_nn, h_in.data(), dn_nn, R, dn3.data(), dn_nrows, acc);
        chunk_down(isa, ft, down_b.data(), dn_rb, dn_nrows, dn_nn, h_in.data(), dn_nn, 1, dn1.data(), dn_nrows, acc);

        for (int n = 0; n < gu_nn; ++n) inv_diffs += std::memcmp(&gu1[static_cast<size_t>(n)], &gu3[static_cast<size_t>(n)], sizeof(float)) != 0;
        for (int i = 0; i < dn_nrows; ++i) inv_diffs += std::memcmp(&dn1[static_cast<size_t>(i)], &dn3[static_cast<size_t>(i)], sizeof(double)) != 0;

        if (isa == Isa::Scalar && acc == Accum::F64) continue;
        for (size_t i = 0; i < gu_ref.size(); ++i) {
          const double den = std::max(std::fabs(static_cast<double>(gu_ref[i])), 0.1 * max_gu_abs) + 1e-3;
          const double rel = std::fabs(static_cast<double>(gu3[i]) - static_cast<double>(gu_ref[i])) / den;
          if (acc == Accum::F64) worst_f64_gu = std::max(worst_f64_gu, rel);
          else worst_f32_gu = std::max(worst_f32_gu, rel);
        }
        for (size_t i = 0; i < dn_ref.size(); ++i) {
          const double den = std::max(std::fabs(dn_ref[i]), 0.1 * max_dn_abs) + 1e-3;
          const double rel = std::fabs(dn3[i] - dn_ref[i]) / den;
          if (acc == Accum::F64) worst_f64_dn = std::max(worst_f64_dn, rel);
          else worst_f32_dn = std::max(worst_f32_dn, rel);
        }
      }
    }

    const bool ok = finite_ok && l1 > 0.0 && inv_diffs == 0 &&
                    worst_f64_gu < 1e-6 && worst_f64_dn < 1e-12 &&
                    worst_f32_gu < 1e-4 && worst_f32_dn < 1e-5;
    ck.check(ok, std::format("32fmt {:10} (id {:2}): l1={:.2f}, inv={}, f64={:.2e}/{:.2e}, f32={:.2e}/{:.2e}",
                             ggml_type_name(ft), ft, l1, inv_diffs, worst_f64_gu, worst_f64_dn, worst_f32_gu, worst_f32_dn));
  }

  // 5. Lossless 4-bit recode + chunk_gate_up across all active SIMD ISAs
  for (uint32_t ft : {T_IQ3_S, T_IQ3_XXS, T_IQ2_S}) {
    std::vector<uint8_t> gate_b, up_b;
    build_synthetic_matrix(ft, gu_nn, ncols, rng, gate_b);
    build_synthetic_matrix(ft, gu_nn, ncols, rng, up_b);
    const size_t gu_rb = static_cast<size_t>(*ggml_tensor_bytes(ft, ncols));
    const int hb = r4_header_bytes(ft);
    std::vector<uint8_t> g_codes(static_cast<size_t>(gu_nn) * ncols / 2), u_codes(static_cast<size_t>(gu_nn) * ncols / 2);
    std::vector<uint8_t> g_hdr(static_cast<size_t>(gu_nn) * (ncols / 256) * hb), u_hdr(static_cast<size_t>(gu_nn) * (ncols / 256) * hb);
    const long bad_g = r4_recode(ft, gate_b.data(), gu_rb, gu_nn, ncols, g_codes.data(), g_hdr.data());
    const long bad_u = r4_recode(ft, up_b.data(), gu_rb, gu_nn, ncols, u_codes.data(), u_hdr.data());

    GuWeights gw_raw{}, gw_r4{};
    gw_raw.type = ft, gw_raw.gate = gate_b.data(), gw_raw.up = up_b.data(), gw_raw.rb = gu_rb;
    gw_r4.type = ft, gw_r4.gate = g_codes.data(), gw_r4.up = u_codes.data();
    gw_r4.gate_hdr = g_hdr.data(), gw_r4.up_hdr = u_hdr.data(), gw_r4.r4 = true;

    std::vector<float> ref(static_cast<size_t>(R) * gu_nn);
    chunk_gate_up(Isa::Scalar, gw_raw, gu_nn, ncols, x_in.data(), ncols, R, ref.data(), gu_nn, Accum::F64);
    double max_r4_abs = 1e-3;
    for (float v : ref) max_r4_abs = std::max(max_r4_abs, std::fabs(static_cast<double>(v)));

    size_t inv = 0;
    double worst = 0.0;
    for (Isa isa : test_isas) {
      for (Accum acc : {Accum::F64, Accum::F32D, Accum::F32}) {
        std::vector<float> y3(static_cast<size_t>(R) * gu_nn), y1(gu_nn);
        chunk_gate_up(isa, gw_r4, gu_nn, ncols, x_in.data(), ncols, R, y3.data(), gu_nn, acc);
        chunk_gate_up(isa, gw_r4, gu_nn, ncols, x_in.data(), ncols, 1, y1.data(), gu_nn, acc);
        for (int n = 0; n < gu_nn; ++n) inv += std::memcmp(&y1[static_cast<size_t>(n)], &y3[static_cast<size_t>(n)], sizeof(float)) != 0;
        for (size_t i = 0; i < ref.size(); ++i) {
          const double den = std::max(std::fabs(static_cast<double>(ref[i])), 0.1 * max_r4_abs) + 1e-3;
          worst = std::max(worst, std::fabs(static_cast<double>(y3[i]) - static_cast<double>(ref[i])) / den);
        }
      }
    }
    ck.check(bad_g == 0 && bad_u == 0 && inv == 0 && worst < 1e-4,
             std::format("recode4 {:10}: bad={}/{}, inv={}, worst={:.2e}", ggml_type_name(ft), bad_g, bad_u, inv, worst));
  }

  // 6. NL3 (51..53) and NL4 (56..57) 4-row group layout across all active SIMD ISAs (ncols = 2560)
  {
    const int nl_cols = 2560, nl_nn = 64;
    std::vector<float> g4(4 * nl_cols), u4(4 * nl_cols), x_nl(static_cast<size_t>(R) * nl_cols);
    for (auto& v : g4) v = 0.4f * xnd(rng);
    for (auto& v : u4) v = 0.4f * xnd(rng);
    for (auto& v : x_nl) v = xnd(rng);
    for (uint32_t nl_type : {51u, 52u, 53u, 56u, 57u}) {
      const bool is_nl4 = (nl_type == 56u || nl_type == 57u);
      const int gb = is_nl4 ? quant::nl4::group_bytes(static_cast<int>(nl_type)) : quant::nl3::group_bytes(static_cast<int>(nl_type));
      std::vector<uint8_t> g_grp(static_cast<size_t>(gb)), u_grp(static_cast<size_t>(gb));
      if (is_nl4) {
        quant::nl4::quantize_group4_nl4(static_cast<int>(nl_type), g4.data(), g_grp.data());
        quant::nl4::quantize_group4_nl4(static_cast<int>(nl_type), u4.data(), u_grp.data());
        // Verify dequant_row_l4 matches quant::nl4::deq32 bit-for-bit across all 4 rows
        std::vector<float> r_dq(nl_cols), r_deq32(nl_cols);
        size_t l4_diff = 0;
        for (int rr = 0; rr < 4; ++rr) {
          quant::dequant_row_l4(nl_type, g_grp.data(), rr, r_dq.data(), nl_cols);
          for (int it = 0; it < 80; ++it) {
            float blk32[32];
            quant::nl4::deq32(static_cast<int>(nl_type), g_grp.data(), rr, it, blk32);
            std::memcpy(r_deq32.data() + 32 * it, blk32, sizeof(blk32));
          }
          for (int cc = 0; cc < nl_cols; ++cc) l4_diff += (std::memcmp(&r_dq[cc], &r_deq32[cc], sizeof(float)) != 0);
        }
        ck.check(l4_diff == 0, std::format("NL4 type {} dequant_row_l4 vs deq32 bit diffs={}", nl_type, l4_diff));
      } else {
        quant::nl3::quantize_group4_nl3(static_cast<int>(nl_type), g4.data(), g_grp.data());
        quant::nl3::quantize_group4_nl3(static_cast<int>(nl_type), u4.data(), u_grp.data());
      }
      std::vector<uint8_t> g_mat(static_cast<size_t>(nl_nn / 4) * gb), u_mat(static_cast<size_t>(nl_nn / 4) * gb);
      for (int grp = 0; grp < nl_nn / 4; ++grp) {
        std::memcpy(g_mat.data() + static_cast<size_t>(grp) * gb, g_grp.data(), static_cast<size_t>(gb));
        std::memcpy(u_mat.data() + static_cast<size_t>(grp) * gb, u_grp.data(), static_cast<size_t>(gb));
      }
      GuWeights gw{};
      gw.type = nl_type;
      gw.gate = g_mat.data(), gw.up = u_mat.data();
      gw.gate_mat = g_mat.data(), gw.up_mat = u_mat.data();
      gw.row0 = 0;

      std::vector<float> ref(static_cast<size_t>(R) * nl_nn);
      chunk_gate_up(Isa::Scalar, gw, nl_nn, nl_cols, x_nl.data(), nl_cols, R, ref.data(), nl_nn, Accum::F64);

      size_t inv = 0;
      double worst = 0.0;
      for (Isa isa : test_isas) {
        for (Accum acc : {Accum::F64, Accum::F32D, Accum::F32}) {
          std::vector<float> y3(static_cast<size_t>(R) * nl_nn), y1(nl_nn);
          chunk_gate_up(isa, gw, nl_nn, nl_cols, x_nl.data(), nl_cols, R, y3.data(), nl_nn, acc);
          chunk_gate_up(isa, gw, nl_nn, nl_cols, x_nl.data(), nl_cols, 1, y1.data(), nl_nn, acc);
          for (int n = 0; n < nl_nn; ++n) inv += std::memcmp(&y1[static_cast<size_t>(n)], &y3[static_cast<size_t>(n)], sizeof(float)) != 0;
          for (size_t i = 0; i < ref.size(); ++i) {
            worst = std::max(worst, std::fabs(static_cast<double>(y3[i]) - static_cast<double>(ref[i])) / (std::fabs(static_cast<double>(ref[i])) + 1e-3));
          }
        }
      }
      ck.check(inv == 0 && worst < 1e-4,
               std::format("NL3 type {}: inv={}, worst={:.2e}", nl_type, inv, worst));

      // Non-zero row0 = 4 with distinct groups in g_mat / u_mat (compared against independent row0=0 group-1 reference)
      {
        std::vector<float> g4_b(4 * nl_cols), u4_b(4 * nl_cols);
        for (auto& v : g4_b) v = -0.35f * xnd(rng);
        for (auto& v : u4_b) v = 0.25f * xnd(rng);
        std::vector<uint8_t> g_grp_b(static_cast<size_t>(gb)), u_grp_b(static_cast<size_t>(gb));
        if (is_nl4) {
          quant::nl4::quantize_group4_nl4(static_cast<int>(nl_type), g4_b.data(), g_grp_b.data());
          quant::nl4::quantize_group4_nl4(static_cast<int>(nl_type), u4_b.data(), u_grp_b.data());
        } else {
          quant::nl3::quantize_group4_nl3(static_cast<int>(nl_type), g4_b.data(), g_grp_b.data());
          quant::nl3::quantize_group4_nl3(static_cast<int>(nl_type), u4_b.data(), u_grp_b.data());
        }
        // Group 0 uses g_grp, groups 1.. use g_grp_b so ignoring row0 = 4 produces a clear mismatch
        for (int grp = 1; grp < nl_nn / 4; ++grp) {
          std::memcpy(g_mat.data() + static_cast<size_t>(grp) * gb, g_grp_b.data(), static_cast<size_t>(gb));
          std::memcpy(u_mat.data() + static_cast<size_t>(grp) * gb, u_grp_b.data(), static_cast<size_t>(gb));
        }
        const int sub_nn = 8;
        GuWeights gw_ref_b = gw;
        gw_ref_b.gate = g_mat.data() + gb;
        gw_ref_b.up = u_mat.data() + gb;
        gw_ref_b.gate_mat = g_mat.data() + gb;
        gw_ref_b.up_mat = u_mat.data() + gb;
        gw_ref_b.row0 = 0;
        std::vector<float> ref_off(static_cast<size_t>(R) * sub_nn);
        chunk_gate_up(Isa::Scalar, gw_ref_b, sub_nn, nl_cols, x_nl.data(), nl_cols, R, ref_off.data(), sub_nn, Accum::F64);
        bool finite_off = true;
        double diff_from_grp0 = 0.0;
        for (int t = 0; t < R; ++t) {
          for (int n = 0; n < sub_nn; ++n) {
            const float rv = ref_off[static_cast<size_t>(t) * sub_nn + n];
            const float g0 = ref[static_cast<size_t>(t) * nl_nn + n];
            if (!std::isfinite(rv) || !std::isfinite(g0)) finite_off = false;
            else diff_from_grp0 = std::max(diff_from_grp0, std::fabs(static_cast<double>(rv) - static_cast<double>(g0)));
          }
        }
        GuWeights gw_off = gw;
        gw_off.row0 = 4;
        double worst_off = 0.0;
        for (Isa isa : test_isas) {
          std::vector<float> y_off(static_cast<size_t>(R) * sub_nn);
          chunk_gate_up(isa, gw_off, sub_nn, nl_cols, x_nl.data(), nl_cols, R, y_off.data(), sub_nn, Accum::F32);
          for (size_t i = 0; i < ref_off.size(); ++i) {
            if (!std::isfinite(y_off[i])) {
              finite_off = false;
            } else {
              worst_off = std::max(worst_off, std::fabs(static_cast<double>(y_off[i]) - static_cast<double>(ref_off[i])) /
                                                  (std::fabs(static_cast<double>(ref_off[i])) + 1e-3));
            }
          }
        }
        ck.check(finite_off && diff_from_grp0 > 1e-3 && worst_off < 1e-4,
                 std::format("NL type {} row0=4 finite={} diff0={:.2e} worst={:.2e}", nl_type, finite_off, diff_from_grp0, worst_off));
      }
    }

    // L4 formats (48..50) through chunk_gate_up with valid canonical->lane matrices & independent canonical reference
    for (uint32_t l4_type : {48u, 49u, 50u}) {
      const int bt = kern::lane::base(static_cast<int>(l4_type));
      const size_t rb = static_cast<size_t>(10 * kern::lane::block_bytes(bt));
      const int l4_rows = 12;
      std::vector<uint8_t> canon_g, canon_u;
      build_synthetic_matrix(static_cast<uint32_t>(bt), l4_rows, nl_cols, rng, canon_g);
      build_synthetic_matrix(static_cast<uint32_t>(bt), l4_rows, nl_cols, rng, canon_u);
      std::vector<uint8_t> g_l4(static_cast<size_t>(l4_rows) * rb), u_l4(static_cast<size_t>(l4_rows) * rb);
      for (int grp = 0; grp < l4_rows / 4; ++grp) {
        const size_t off = static_cast<size_t>(grp) * 4 * rb;
        kern::lane::to_lane_group(bt, canon_g.data() + off, rb, g_l4.data() + off);
        kern::lane::to_lane_group(bt, canon_u.data() + off, rb, u_l4.data() + off);
      }
      const int sub_nn = 8;
      // Independent canonical reference for rows [4, 4 + sub_nn) with row0 = 0
      GuWeights gw_canon{};
      gw_canon.type = static_cast<uint32_t>(bt);
      gw_canon.rb = rb;
      gw_canon.gate = canon_g.data() + 4 * rb;
      gw_canon.up = canon_u.data() + 4 * rb;
      gw_canon.row0 = 0;
      std::vector<float> ref_l4(static_cast<size_t>(R) * sub_nn);
      chunk_gate_up(Isa::Scalar, gw_canon, sub_nn, nl_cols, x_nl.data(), nl_cols, R, ref_l4.data(), sub_nn, Accum::F64);

      GuWeights gw_l4{};
      gw_l4.type = l4_type;
      gw_l4.rb = rb;
      gw_l4.gate = g_l4.data() + 4 * rb;
      gw_l4.up = u_l4.data() + 4 * rb;
      gw_l4.gate_mat = g_l4.data();
      gw_l4.up_mat = u_l4.data();
      gw_l4.row0 = 4;  // chunk base already offset to row 4; must NOT double-offset
      bool finite_l4 = true;
      for (float rv : ref_l4) {
        if (!std::isfinite(rv)) finite_l4 = false;
      }
      double worst_l4 = 0.0;
      for (Isa isa : test_isas) {
        std::vector<float> y_l4(static_cast<size_t>(R) * sub_nn);
        chunk_gate_up(isa, gw_l4, sub_nn, nl_cols, x_nl.data(), nl_cols, R, y_l4.data(), sub_nn, Accum::F32);
        for (size_t i = 0; i < ref_l4.size(); ++i) {
          if (!std::isfinite(y_l4[i])) {
            finite_l4 = false;
          } else {
            worst_l4 = std::max(worst_l4, std::fabs(static_cast<double>(y_l4[i]) - static_cast<double>(ref_l4[i])) /
                                              (std::fabs(static_cast<double>(ref_l4[i])) + 1e-3));
          }
        }
      }
      ck.check(finite_l4 && worst_l4 < 1e-4,
               std::format("L4 type {} row0=4 finite={} worst={:.2e}", l4_type, finite_l4, worst_l4));
    }

    // Invalid dimension guards for L4 (48..50), NL3 (51..53), NL4 (56..57) across all active ISAs
    {
      std::vector<float> y_bad(static_cast<size_t>(R) * 16, 0.0f);
      auto expect_vx_err = [&](auto&& fn, const char* label) {
        bool threw = false;
        try {
          fn();
        } catch (const vx::Error& e) {
          threw = (std::string(e.what()).find("cpu_kernels:") != std::string::npos);
        }
        ck.check(threw, label);
      };
      for (Isa isa : test_isas) {
        for (uint32_t bad_t : {48u, 51u, 56u}) {
          GuWeights gwb{};
          gwb.type = bad_t;
          expect_vx_err([&] { chunk_gate_up(isa, gwb, 8, 512, x_nl.data(), 512, 1, y_bad.data(), 8, Accum::F32); }, "chunk_gate_up ncols!=2560 throws");
          expect_vx_err([&] { chunk_gate_up(isa, gwb, 6, 2560, x_nl.data(), 2560, 1, y_bad.data(), 6, Accum::F32); }, "chunk_gate_up nn%4!=0 throws");
          expect_vx_err([&] { chunk_gate_up(isa, gwb, 0, 2560, x_nl.data(), 2560, 1, y_bad.data(), 8, Accum::F32); }, "chunk_gate_up nn<=0 throws");
          expect_vx_err([&] { chunk_gate_up_q8(isa, gwb, 8, 512, x_nl.data(), 512, 1, y_bad.data(), 8); }, "chunk_gate_up_q8 ncols!=2560 throws");
          expect_vx_err([&] { chunk_gate_up_q8(isa, gwb, 6, 2560, x_nl.data(), 2560, 1, y_bad.data(), 6); }, "chunk_gate_up_q8 nn%4!=0 throws");
          expect_vx_err([&] { chunk_gate_up_q8(isa, gwb, 0, 2560, x_nl.data(), 2560, 1, y_bad.data(), 8); }, "chunk_gate_up_q8 nn<=0 throws");
        }
      }
    }
  }

  // Normative FITQ 1.0 (FORMAT.md section 6.8) decoder vectors + ring-128 parity + R_128 orthogonality
  {
    struct FitqVec {
      int type;
      const char* name;
      int w256;
      uint32_t exp_sum;
      uint32_t exp_chk;
    };
    const FitqVec vecs[] = {
        {quant::fitq::kFITQ_T2,   "FITQ_T2",   16, 32953u, 0x0043D88Eu},
        {quant::fitq::kFITQ_T2P5, "FITQ_T2P5", 20, 31815u, 0x003F11F1u},
        {quant::fitq::kFITQ_T3,   "FITQ_T3",   24, 33981u, 0x0040FF36u},
        {quant::fitq::kFITQ_T3P5, "FITQ_T3P5", 28,  5395u, 0x000A6906u},
        {quant::fitq::kFITQ_T4,   "FITQ_T4",   32,  7444u, 0x000E8E63u},
        {quant::fitq::kFITQ_T5,   "FITQ_T5",   40, 29464u, 0x00395CEAu},
    };
    uint32_t words[48];
    uint32_t xs = 0x12345678u;
    for (int i = 0; i < 48; ++i) {
      xs ^= xs << 13;
      xs ^= xs >> 17;
      xs ^= xs << 5;
      words[i] = xs;
    }
    for (const FitqVec& v : vecs) {
      uint8_t q256[256];
      quant::fitq::decode_ring_ref(v.type, words, 256, q256);
      uint32_t sum = 0u, chk = 0u;
      for (int p = 0; p < 256; ++p) {
        sum += q256[p];
        chk += static_cast<uint32_t>(p + 1) * q256[p];
      }
      ck.check(sum == v.exp_sum && chk == v.exp_chk,
               std::format("FITQ {} FORMAT.md 6.8 vector sum={} (exp {}) check={:#010x} (exp {:#010x})",
                           v.name, sum, v.exp_sum, chk, v.exp_chk));

      // Verify fast ring-128 decode_step matches general decode_ring_ref bit-for-bit across all 128 values
      uint8_t q128_ref[128], q128_fast[128];
      quant::fitq::decode_ring_ref(v.type, words, 128, q128_ref);
      for (int t = 0; t < 32; ++t) {
        uint32_t r = 0u;
        if (v.type == quant::fitq::kFITQ_T2) r = quant::fitq::Traits<quant::fitq::kFITQ_T2>::decode_step(words, t);
        else if (v.type == quant::fitq::kFITQ_T2P5) r = quant::fitq::Traits<quant::fitq::kFITQ_T2P5>::decode_step(words, t);
        else if (v.type == quant::fitq::kFITQ_T3) r = quant::fitq::Traits<quant::fitq::kFITQ_T3>::decode_step(words, t);
        else if (v.type == quant::fitq::kFITQ_T3P5) r = quant::fitq::Traits<quant::fitq::kFITQ_T3P5>::decode_step(words, t);
        else if (v.type == quant::fitq::kFITQ_T4) r = quant::fitq::Traits<quant::fitq::kFITQ_T4>::decode_step(words, t);
        else r = quant::fitq::Traits<quant::fitq::kFITQ_T5>::decode_step(words, t);
        q128_fast[4 * t + 0] = static_cast<uint8_t>(r & 0xFFu);
        q128_fast[4 * t + 1] = static_cast<uint8_t>((r >> 8) & 0xFFu);
        q128_fast[4 * t + 2] = static_cast<uint8_t>((r >> 16) & 0xFFu);
        q128_fast[4 * t + 3] = static_cast<uint8_t>((r >> 24) & 0xFFu);
      }
      ck.check(std::memcmp(q128_ref, q128_fast, 128) == 0,
               std::format("FITQ {} ring-128 fast decode_step matches normative decode_ring_ref", v.name));
    }

    // R_128 = D(s_128) * H_128 orthogonality: inv(fwd(v)) == v and dot(fwd(x), fwd(w)) == dot(x, w)
    float x128[128], w128[128], xr[128], wr[128];
    for (int i = 0; i < 128; ++i) {
      x128[i] = std::sin(0.17f * static_cast<float>(i + 1));
      w128[i] = std::cos(0.23f * static_cast<float>(i + 3));
      xr[i] = x128[i];
      wr[i] = w128[i];
    }
    quant::fitq::rot128_fwd(xr);
    quant::fitq::rot128_fwd(wr);
    double d_orig = 0.0, d_rot = 0.0;
    for (int i = 0; i < 128; ++i) {
      d_orig += static_cast<double>(x128[i]) * static_cast<double>(w128[i]);
      d_rot += static_cast<double>(xr[i]) * static_cast<double>(wr[i]);
    }
    quant::fitq::rot128_inv(xr);
    double max_rt = 0.0;
    for (int i = 0; i < 128; ++i) max_rt = std::max(max_rt, std::fabs(static_cast<double>(xr[i]) - static_cast<double>(x128[i])));
    ck.check(max_rt < 1e-5 && std::fabs(d_orig - d_rot) < 1e-4,
             std::format("FITQ R_128 orthogonality roundtrip={:.2e} dot_err={:.2e}", max_rt, std::fabs(d_orig - d_rot)));

    // Verify all 6 FITQ rotated-activation 8-wide AVX2/AVX512 chunk_gate_up & chunk_down parity + T=1 vs T=5 bit invariance
    // (using exact-sized row buffers with zero tail padding, odd nrows=17 tail, and R=5 (4+1 chunks) under ASan).
    {
      const int f_ncols = 256, f_gu_nn = 8, f_dn_nrows = 17, f_dn_nn = 128, f_R = 5;
      std::vector<float> fx(static_cast<size_t>(f_R) * f_ncols), fh(static_cast<size_t>(f_R) * f_dn_nn);
      for (size_t i = 0; i < fx.size(); ++i) fx[i] = std::sin(0.11f * static_cast<float>(i + 1));
      for (size_t i = 0; i < fh.size(); ++i) fh[i] = std::cos(0.19f * static_cast<float>(i + 2));
      for (uint32_t ft : {T_FITQ_T2, T_FITQ_T2P5, T_FITQ_T3, T_FITQ_T3P5, T_FITQ_T4, T_FITQ_T5}) {
        std::vector<uint8_t> g_b, u_b, d_b;
        build_synthetic_matrix(ft, f_gu_nn, f_ncols, rng, g_b);
        build_synthetic_matrix(ft, f_gu_nn, f_ncols, rng, u_b);
        build_synthetic_matrix(ft, f_dn_nrows, f_dn_nn, rng, d_b);
        const size_t gu_rb = static_cast<size_t>(*ggml_tensor_bytes(ft, f_ncols));
        const size_t dn_rb = static_cast<size_t>(*ggml_tensor_bytes(ft, f_dn_nn));
        // Trim to exact allocation sizes (0 extra padding) for strict ASan bounds testing.
        g_b.resize(static_cast<size_t>(f_gu_nn) * gu_rb);
        u_b.resize(static_cast<size_t>(f_gu_nn) * gu_rb);
        d_b.resize(static_cast<size_t>(f_dn_nrows) * dn_rb);
        GuWeights gw{};
        gw.type = ft, gw.gate = g_b.data(), gw.up = u_b.data(), gw.rb = gu_rb;
        std::vector<float> gu_ref(static_cast<size_t>(f_R) * f_gu_nn);
        std::vector<double> dn_ref(static_cast<size_t>(f_R) * f_dn_nrows);
        chunk_gate_up(Isa::Scalar, gw, f_gu_nn, f_ncols, fx.data(), f_ncols, f_R, gu_ref.data(), f_gu_nn, Accum::F64);
        chunk_down(Isa::Scalar, ft, d_b.data(), dn_rb, f_dn_nrows, f_dn_nn, fh.data(), f_dn_nn, f_R, dn_ref.data(), f_dn_nrows, Accum::F64);
        double max_g = 1e-3, max_d = 1e-3;
        for (float v : gu_ref) max_g = std::max(max_g, std::fabs(static_cast<double>(v)));
        for (double v : dn_ref) max_d = std::max(max_d, std::fabs(v));
        size_t inv = 0;
        double wg = 0.0, wd = 0.0;
        for (Isa isa : test_isas) {
          for (Accum acc : {Accum::F64, Accum::F32D, Accum::F32}) {
            std::vector<float> gu3(static_cast<size_t>(f_R) * f_gu_nn), gu1(f_gu_nn);
            std::vector<double> dn3(static_cast<size_t>(f_R) * f_dn_nrows), dn1(f_dn_nrows);
            chunk_gate_up(isa, gw, f_gu_nn, f_ncols, fx.data(), f_ncols, f_R, gu3.data(), f_gu_nn, acc);
            chunk_gate_up(isa, gw, f_gu_nn, f_ncols, fx.data(), f_ncols, 1, gu1.data(), f_gu_nn, acc);
            chunk_down(isa, ft, d_b.data(), dn_rb, f_dn_nrows, f_dn_nn, fh.data(), f_dn_nn, f_R, dn3.data(), f_dn_nrows, acc);
            chunk_down(isa, ft, d_b.data(), dn_rb, f_dn_nrows, f_dn_nn, fh.data(), f_dn_nn, 1, dn1.data(), f_dn_nrows, acc);
            for (int n = 0; n < f_gu_nn; ++n) inv += std::memcmp(&gu1[static_cast<size_t>(n)], &gu3[static_cast<size_t>(n)], sizeof(float)) != 0;
            for (int i = 0; i < f_dn_nrows; ++i) inv += std::memcmp(&dn1[static_cast<size_t>(i)], &dn3[static_cast<size_t>(i)], sizeof(double)) != 0;
            for (size_t i = 0; i < gu_ref.size(); ++i) {
              const double den = std::max(std::fabs(static_cast<double>(gu_ref[i])), 0.1 * max_g) + 1e-3;
              wg = std::max(wg, std::fabs(static_cast<double>(gu3[i]) - static_cast<double>(gu_ref[i])) / den);
            }
            for (size_t i = 0; i < dn_ref.size(); ++i) {
              const double den = std::max(std::fabs(dn_ref[i]), 0.1 * max_d) + 1e-3;
              wd = std::max(wd, std::fabs(dn3[i] - dn_ref[i]) / den);
            }
          }
        }
        ck.check(inv == 0 && wg < 1e-4 && wd < 1e-5,
                 std::format("FITQ-CPU {:10} (id {:2}): inv={}, gu_rel={:.2e}, dn_rel={:.2e}",
                             ggml_type_name(ft), ft, inv, wg, wd));
      }
    }
  }

  if (ck.fails != 0) {
    std::fprintf(stderr, "quant_30fmt_fixture FAILED (%d checks)\n", ck.fails);
    return 1;
  }
  std::printf("quant_30fmt_fixture ALL PASSED\n");
  return 0;
}
