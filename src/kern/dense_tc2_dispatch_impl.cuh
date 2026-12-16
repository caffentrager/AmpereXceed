#pragma once
// Default-mode Tensor Core GEMV dispatcher: R4 smem variant verified against the full-model reference check; other R buckets ungraded.
// The lookup is the existing Q6_K micro result, not a new quality/performance verdict. No production verdict is set.
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

#include "gpu/arch_policy.cuh"
#include "arch_tc2_table.cuh"
#include "kern/ops.cuh"
#include "kern/dense_tc2_v3.cuh"
#include "kern/dense_tc2_16816.cuh"
#include "kern/dense_tc2x.cuh"  // extended TC2 format support (VX_TC2_EXT)
#include "kern/dense_register.h"
#include "kern/registry.h"
#include "platform/platform.h"

namespace vx::gpu { void engine_set_fast_fp32_math(bool enable); }
namespace vx::kern::dense {
// kNumShapeClasses, kTc2FmtSuperBytes, kTc2FmtLabels, kTc2StaticDeviceBytes, Tc2AutotuneState live in kern/dense_tc2_dispatch.cuh

inline bool tc2_out_r2_on() {
  static const bool on = [] { const char* e = std::getenv("VX_TC2_OUT_R2"); return !(e && e[0] == '0'); }();
  return on;
}

inline std::mutex& tc2_autotune_mutex() {
  static std::mutex mu;
  return mu;
}

inline Tc2AutotuneState& tc2_autotune_state_locked(int dev) {
  static Tc2AutotuneState states[64];
  auto& st = states[static_cast<unsigned>(dev) % 64u];
  if (st.cc_major == 0) {
    const auto traits = vx::gpu::device_arch_traits(dev);
    st.cc_major = traits.cc / 10;
    st.cc_minor = traits.cc % 10;
  }
  return st;
}

Tc2AutotuneState tc2_autotune_state(int dev) {
  if (dev < 0) {
    dev = 0;
    (void)cudaGetDevice(&dev);
  }
  std::lock_guard<std::mutex> g(tc2_autotune_mutex());
  return tc2_autotune_state_locked(dev);
}

int tc2_shape_class(int K, int M) {
  if (K <= 0 || M < 16 || (K % 128) != 0 || (M % 16) != 0) return -1;
  if ((K == 6144 && M == 2560) || (K == 4096 && M == 2048)) return 0;
  if (K == 2560) {
    if (M == 248320) return 1;
    if (M == 12288) return 2;
    if (M == 10240) return 3;
    if (M == 6144) return 4;
    if (M == 640 || M == 512) return 5;
  }
  if (K == 2048) {
    if (M >= 100000) return 1;  // Qwen4-35B-A3B lm_head (2048 x 248320)
    if (M >= 12288) return 2;
    if (M >= 8192) return 3;    // Qwen4-35B-A3B wide q/qkv projections
    if (M >= 4096) return 4;    // Qwen4-35B-A3B mid projections (4096..6144)
    if (M <= 1024) return 5;    // Qwen4-35B-A3B shared expert (512) & router (256)
  }
  return 6;
}

bool tc2_dispatch_winner(int type, int K, int M, int R) {
  const int fi = tc2_fmt_idx(type);
  if (fi < 0 || R <= 1 || R > 8) return false;
  const int T = R <= 2 ? 2 : R <= 4 ? 4 : 8;
  const int sc = tc2_shape_class(K, M);
  if (sc < 0) return false;
  const auto& st = tc2_autotune_state();
  if (st.cc_major < 7) return false;  // Pascal (sm_61) has no Tensor Cores; use native SIMT/__dp4a gemv2 instead of emulated m8n8k4
  const int b = T == 2 ? 0 : T == 4 ? 1 : 2;
  if (st.tuned_mask & (1u << static_cast<unsigned>(fi))) {
    const uint8_t w = st.win_fmt[fi][sc][b];
    if (w == 3) return tc2_16816::enabled() && tc2_16816::compiled_sm75() && (st.cc_major > 7 || (st.cc_major == 7 && st.cc_minor >= 5));
    return w != 0;
  }
  if (type != T_Q6_K) return false;
  if (st.active) return st.win[sc][b] != 0;
  static const bool force_tc2 = [] { const char* e = std::getenv("VX_FORCE_TC2"); return e && e[0] == '1'; }();
  return vx::arch::tc2_static_winner(type, K, M, T, st.cc_major, st.cc_minor, tc2_out_r2_on(), force_tc2);
}
inline GemvArgs tc2_dispatch_segment(const GemvArgs& a, int s) {
  GemvArgs one = a;
  one.nseg = 1;
  one.seg[0] = a.seg[s];
  one.total_rows = a.seg[s].rows;
  return one;
}
inline bool tc2_dispatch_safe(int type, const GemvArgs& a, int R = 4) {
  if (!tc2_supported(type, a.ncols, a.total_rows)) return false;
  const int np = R > 4 ? 2 : 1;
  if (type == T_Q6_K && !tc2_np_fits(a.ncols, a.total_rows, Tc2<T_Q6_K>::QK, np)) return false;
  // A warp owns eight rows. The original kernel's segment resolver must not cross a segment inside that warp.
  for (int s = 0; s < a.nseg; ++s)
    if (a.seg[s].rows % 8 || a.seg[s].row_bytes % 2) return false;
  return true;
}

inline bool tc2_dispatch_use_16816(int type, const GemvArgs& a, int R) {
  const int fi = tc2_fmt_idx(type);
  if (fi < 0 || R < 2 || R > 8 || !tc2_16816::supported(type, a, R)) return false;
  const int sc = tc2_shape_class(a.ncols, a.total_rows);
  if (sc < 0) return false;
  const auto& st = tc2_autotune_state();
  if (!(st.tuned_mask & (1u << static_cast<unsigned>(fi)))) return false;
  const int b = R <= 2 ? 0 : R <= 4 ? 1 : 2;
  return st.win_fmt[fi][sc][b] == 3;
}

inline bool tc2_dispatch_use_v3(int type, const GemvArgs& a, int R) {
  if (type != T_Q6_K || R < 2 || R > 8) return false;
  const int sc = tc2_shape_class(a.ncols, a.total_rows);
  const auto& st = tc2_autotune_state();
  if ((st.tuned_mask & 1u) && sc >= 0) {
    const int b = R <= 2 ? 0 : R <= 4 ? 1 : 2;
    return st.win_fmt[0][sc][b] == 2 && tc2v3::tc2_supported(type, a, R);
  }
  if (st.active && sc >= 0) {
    const int b = R <= 2 ? 0 : R <= 4 ? 1 : 2;
    return st.win[sc][b] == 2 && tc2v3::tc2_supported(type, a, R);
  }
  return vx::arch::tc2_static_use_v3(R, a.ncols, a.total_rows, tc2_out_r2_on()) &&
         tc2_dispatch_winner(type, a.ncols, a.total_rows, R) &&
         tc2v3::tc2_supported(type, a, R);
}

inline int tc2_dispatch_variant(int type, const GemvArgs& one, int R) {
  const int fi = tc2_fmt_idx(type);
  if (fi < 0 || R < 2 || R > 8) return 0;
  const int sc = tc2_shape_class(one.ncols, one.total_rows);
  if (sc < 0) return 0;
  const auto& st = tc2_autotune_state();
  if (st.cc_major < 7) return 0;
  const int b = R <= 2 ? 0 : R <= 4 ? 1 : 2;
  if (st.tuned_mask & (1u << static_cast<unsigned>(fi))) {
    const uint8_t w = st.win_fmt[fi][sc][b];
    if (w == 3) return tc2_16816::supported(type, one, R) ? 3 : 0;
#if !defined(CX_ARCH_PACK_AMPERE)
    if (w == 2) return (type == T_Q6_K && tc2v3::tc2_supported(type, one, R)) ? 2 : 0;
    if (w == 1) return (type == T_Q6_K && tc2_dispatch_safe(type, one, R)) ? 1 : 0;
#endif
    return 0;
  }
#if defined(CX_ARCH_PACK_AMPERE)
  return 0;
#else
  if (type != T_Q6_K) return 0;
  if (st.active) {
    const uint8_t w = st.win[sc][b];
    if (w == 2) return tc2v3::tc2_supported(type, one, R) ? 2 : 0;
    if (w == 1) return tc2_dispatch_safe(type, one, R) ? 1 : 0;
    return 0;
  }
  if (!tc2_dispatch_winner(type, one.ncols, one.total_rows, R)) return 0;
  if (tc2_dispatch_use_v3(type, one, R)) return 2;
  return tc2_dispatch_safe(type, one, R) ? 1 : 0;
#endif
}

inline void record_tc2_autotune_into_registry(Registry& reg, const CardKey& card, int dev = -1) {
  const auto& state = tc2_autotune_state(dev);
  if (!state.active) return;
  constexpr int kRRange[3][2] = {{2, 2}, {3, 4}, {5, 8}};
  struct ShapeMeta {
    int sc;
    const char* name;
    double scale;
  };
  constexpr ShapeMeta kMeta[8] = {
      {0, "6144x2560", 1.0},
      {1, "2560x248320", 248320.0 / 16384.0},
      {2, "2560x12288", 1.0},
      {3, "2560x10240", 1.0},
      {4, "2560x6144", 1.0},
      {5, "2560x640", 1.0},
      {5, "2560x512", 512.0 / 640.0},
      {6, "2560x4096", 1.0},
  };
  const uint32_t mask = state.tuned_mask ? state.tuned_mask : 1u;
  for (int fi = 0; fi < kNumTc2Fmts; ++fi) {
    if (!(mask & (1u << static_cast<unsigned>(fi)))) continue;
    const uint32_t fmt = static_cast<uint32_t>(kTc2Fmts[fi]);
    const auto& win_tab = (state.tuned_mask & (1u << static_cast<unsigned>(fi))) ? state.win_fmt[fi] : state.win;
    const auto& best_tab = (state.tuned_mask & (1u << static_cast<unsigned>(fi))) ? state.best_us_fmt[fi] : state.best_us;
    const auto& gemv_tab = (state.tuned_mask & (1u << static_cast<unsigned>(fi))) ? state.gemv_us_fmt[fi] : state.gemv_us;
    const double sb_bytes = static_cast<double>(kTc2FmtSuperBytes[fi]);
    const double bytes_lo = static_cast<double>(640) * (2560 / 256) * sb_bytes;
    const double bytes_hi = static_cast<double>(12288) * (2560 / 256) * sb_bytes;
    for (int b = 0; b < 3; ++b) {
      const int r_lo = kRRange[b][0], r_hi = kRRange[b][1];
      bool any_win = false;
      double sum_best = 0.0, sum_gemv = 0.0;
      for (int sc = 0; sc < kNumShapeClasses; ++sc) {
        if (win_tab[sc][b] != 0) any_win = true;
        sum_best += static_cast<double>(best_tab[sc][b]);
        sum_gemv += static_cast<double>(gemv_tab[sc][b]);
      }
      const double g_lo = gemv_tab[5][b], g_hi = gemv_tab[2][b];
      double dense_fixed = 0.5;
      if (g_lo > 0.0 && g_hi > 0.0) {
        const double g_slope = std::max(0.0, (g_hi - g_lo) * 1e6 / (bytes_hi - bytes_lo));
        dense_fixed = std::max(0.5, g_lo - g_slope * 1e-6 * bytes_lo);
        CostRecord gen_d;
        gen_d.r_lo = r_lo, gen_d.r_hi = r_hi;
        gen_d.shape = "";
        gen_d.source = "tc2_maybe_autotune L2-cold fit";
        gen_d.cost = Cost{dense_fixed, g_slope, 0.0, true, gen_d.source, r_lo, r_hi, 0, 0, 0.08};
        (void)reg.set_measured("gemv", "dense2", fmt, card, gen_d);
        if (gemv_tab[0][b] > 0.0f) {
          CostRecord inj_d = gen_d;
          inj_d.cost = Cost{static_cast<double>(gemv_tab[0][b]), 0.0, 0.0, true, gen_d.source, r_lo, r_hi, 0, 0, 0.05};
          (void)reg.set_measured("gemv_inject", "dense2", fmt, card, std::move(inj_d));
        }
      }
      const double b_lo = best_tab[5][b], b_hi = best_tab[2][b];
      if (b_lo > 0.0 && b_hi > 0.0) {
        const double b_slope = std::max(0.0, (b_hi - b_lo) * 1e6 / (bytes_hi - bytes_lo));
        double tc_fixed = std::max(0.5, b_lo - b_slope * 1e-6 * bytes_lo);
        // Registry::find("gemv", fmt, R, card, sel) queries bytes = 0 (fixed_us) when picking the family per R bucket:
        // keep tc2's intercept below dense2 iff at least one shape won in this bucket, else above dense2.
        if (any_win && sum_gemv > 0.0) {
          const double ratio = std::min(0.99, sum_best / sum_gemv);
          tc_fixed = std::min(tc_fixed, std::max(0.25, dense_fixed * ratio));
        } else if (!any_win) {
          tc_fixed = dense_fixed + 0.05;
        }
        CostRecord gen_t;
        gen_t.r_lo = r_lo, gen_t.r_hi = r_hi;
        gen_t.shape = "";
        gen_t.source = "tc2_maybe_autotune L2-cold fit";
        gen_t.cost = Cost{tc_fixed, b_slope, 0.0, true, gen_t.source, r_lo, r_hi, 0, 0, 0.08};
        (void)reg.set_measured("gemv", kTc2Impl, fmt, card, gen_t);
        if (best_tab[0][b] > 0.0f) {
          CostRecord inj_t = gen_t;
          const double inj_us = (win_tab[0][b] != 0) ? static_cast<double>(best_tab[0][b])
                                                     : static_cast<double>(gemv_tab[0][b]) + 0.05;
          inj_t.cost = Cost{inj_us, 0.0, 0.0, true, gen_t.source, r_lo, r_hi, 0, 0, 0.05};
          (void)reg.set_measured("gemv_inject", kTc2Impl, fmt, card, std::move(inj_t));
        }
      }
      auto record_shapes = [&](const char* impl_name, const float (&us_tab)[kNumShapeClasses][3]) {
        for (const auto& m : kMeta) {
          const double us = static_cast<double>(us_tab[m.sc][b]) * m.scale;
          if (us <= 0.0) continue;
          CostRecord rec;
          rec.r_lo = r_lo, rec.r_hi = r_hi;
          rec.shape = m.name;
          rec.source = "tc2_maybe_autotune L2-cold";
          rec.cost = Cost{us, 0.0, 0.0, true, rec.source, r_lo, r_hi, 0, 0, 0.05};
          (void)reg.set_measured("gemv", impl_name, fmt, card, std::move(rec));
        }
      };
      record_shapes(kTc2Impl, best_tab);
      record_shapes("dense2", gemv_tab);
    }
  }
}

inline std::filesystem::path tc2_autotune_cache_path(int dev, int cc) {
  std::filesystem::path base_dir;
  if (const char* e = std::getenv("VX_PROBE_CACHE_DIR"); e && *e) {
    base_dir = e;
  } else if (const char* xdg = std::getenv("XDG_CACHE_HOME"); xdg && *xdg) {
    base_dir = std::filesystem::path(xdg) / "voltaxceed";
  } else if (const char* home = std::getenv("HOME"); home && *home) {
    base_dir = std::filesystem::path(home) / ".cache" / "voltaxceed";
#if defined(_WIN32)
  } else if (const char* la = std::getenv("LOCALAPPDATA"); la && *la) {
    base_dir = std::filesystem::path(la) / "voltaxceed";
  } else if (const char* up = std::getenv("USERPROFILE"); up && *up) {
    base_dir = std::filesystem::path(up) / ".cache" / "voltaxceed";
#endif
  }
  if (base_dir.empty()) return {};

  cudaDeviceProp prop{};
  std::string dev_tag = "sm" + std::to_string(cc) + "_d" + std::to_string(dev);
  if (cudaGetDeviceProperties(&prop, dev) == cudaSuccess) {
    bool has_uuid = false;
    char hex_uuid[33] = {};
    for (int i = 0; i < 16; ++i) {
      const unsigned char b = static_cast<unsigned char>(prop.uuid.bytes[i]);
      if (b != 0) has_uuid = true;
      std::snprintf(hex_uuid + 2 * i, 3, "%02x", static_cast<unsigned>(b));
    }
    if (has_uuid) {
      dev_tag = std::string(hex_uuid, 16) + "_sm" + std::to_string(cc);
    } else {
      std::string san;
      for (char ch : std::string(prop.name)) {
        if ((ch >= 'a' && ch <= 'z') || (ch >= 'A' && ch <= 'Z') || (ch >= '0' && ch <= '9')) san.push_back(ch);
        else if (!san.empty() && san.back() != '_') san.push_back('_');
      }
      if (!san.empty()) dev_tag = "sm" + std::to_string(cc) + "_" + san;
    }
  } else {
    (void)cudaGetLastError();
  }
  std::string bid = ::vx::platform::build_id();
  for (char& ch : bid) {
    if (!((ch >= 'a' && ch <= 'z') || (ch >= 'A' && ch <= 'Z') || (ch >= '0' && ch <= '9') || ch == '-' || ch == '_'))
      ch = '_';
  }
  if (bid.empty()) bid = "nobuild";
  return base_dir / ("autotune-" + dev_tag + "-" + bid + ".json");
}

inline bool load_tc2_autotune_cache(int dev, int cc, Tc2AutotuneState& state) {
  if (const char* nc = std::getenv("VX_AUTOTUNE_TC2_NOCACHE"); nc && nc[0] == '1') return false;
  const auto p = tc2_autotune_cache_path(dev, cc);
  if (p.empty()) return false;
  std::ifstream in(p);
  if (!in) return false;
  std::ostringstream ss;
  ss << in.rdbuf();
  const std::string text = ss.str();
  if (text.empty()) return false;

  auto find_int_field = [&](const std::string& s, const char* key, long long& out) -> bool {
    const std::string pat = std::string("\"") + key + "\"";
    const size_t pos = s.find(pat);
    if (pos == std::string::npos) return false;
    const size_t col = s.find(':', pos + pat.size());
    if (col == std::string::npos) return false;
    char* endp = nullptr;
    out = std::strtoll(s.c_str() + col + 1, &endp, 10);
    return endp != s.c_str() + col + 1;
  };
  auto find_float_field = [&](const std::string& s, const char* key, float& out) -> bool {
    const std::string pat = std::string("\"") + key + "\"";
    const size_t pos = s.find(pat);
    if (pos == std::string::npos) return false;
    const size_t col = s.find(':', pos + pat.size());
    if (col == std::string::npos) return false;
    char* endp = nullptr;
    out = std::strtof(s.c_str() + col + 1, &endp);
    return endp != s.c_str() + col + 1 && std::isfinite(out);
  };

  long long schema = 0, file_cc = 0, mask_ll = 0;
  if (!find_int_field(text, "schema", schema) || schema != 4) return false;
  if (!find_int_field(text, "cc", file_cc) || file_cc != cc) return false;
  if (!find_int_field(text, "tuned_mask", mask_ll) || mask_ll <= 0) return false;
  const std::string expected_bid = "\"build_id\": \"" + std::string(::vx::platform::build_id()) + "\"";
  if (text.find(expected_bid) == std::string::npos) return false;

  const size_t ent_pos = text.find("\"entries\"");
  if (ent_pos == std::string::npos) return false;
  const bool sm75_compiled = tc2_16816::compiled_sm75();

  Tc2AutotuneState tmp = state;
  uint32_t seen_mask = 0;
  size_t cur = ent_pos;
  while ((cur = text.find('{', cur)) != std::string::npos) {
    const size_t end = text.find('}', cur);
    if (end == std::string::npos) break;
    const std::string obj = text.substr(cur, end - cur + 1);
    cur = end + 1;
    long long fi = -1, sc = -1, b = -1, win = -1;
    float best_us = 0.f, gemv_us = 0.f, tc16_us = 0.f;
    if (!find_int_field(obj, "fi", fi) || !find_int_field(obj, "sc", sc) ||
        !find_int_field(obj, "b", b) || !find_int_field(obj, "win", win))
      continue;
    if (fi < 0 || fi >= kNumTc2Fmts || sc < 0 || sc >= kNumShapeClasses || b < 0 || b >= 3 || win < 0 || win > 3)
      return false;
    if (win == 3 && (!tc2_16816::enabled() || !sm75_compiled || cc < 75)) return false;
    if (!find_float_field(obj, "best_us", best_us) || !find_float_field(obj, "gemv_us", gemv_us)) return false;
    (void)find_float_field(obj, "tc16816_us", tc16_us);
    if (best_us <= 0.f || gemv_us <= 0.f) return false;
    tmp.win_fmt[fi][sc][b] = static_cast<uint8_t>(win);
    tmp.best_us_fmt[fi][sc][b] = best_us;
    tmp.gemv_us_fmt[fi][sc][b] = gemv_us;
    tmp.tc16816_us_fmt[fi][sc][b] = tc16_us;
    if (fi == 0) {
      tmp.win[sc][b] = static_cast<uint8_t>(win);
      tmp.best_us[sc][b] = best_us;
      tmp.gemv_us[sc][b] = gemv_us;
    }
    seen_mask |= (1u << static_cast<unsigned>(fi));
  }
  const uint32_t valid_mask = static_cast<uint32_t>(mask_ll) & seen_mask;
  if (valid_mask == 0u) return false;
  tmp.tuned_mask |= valid_mask;
  tmp.tried_mask |= valid_mask;
  tmp.active = true;
  state = tmp;
  return true;
}

inline void save_tc2_autotune_cache(int dev, int cc, const Tc2AutotuneState& state) {
  if (const char* nc = std::getenv("VX_AUTOTUNE_TC2_NOCACHE"); nc && nc[0] == '1') return;
  if (state.tuned_mask == 0u) return;
  const auto p = tc2_autotune_cache_path(dev, cc);
  if (p.empty()) return;
  std::error_code ec;
  std::filesystem::create_directories(p.parent_path(), ec);
  if (ec) return;
  const auto tmp_p = std::filesystem::path(p.string() + ".tmp." + std::to_string(::vx::platform::now_ns()));
  {
    std::ofstream out(tmp_p, std::ios::binary | std::ios::trunc);
    if (!out) return;
    out << "{\n"
        << "  \"schema\": 4,\n"
        << "  \"cc\": " << cc << ",\n"
        << "  \"build_id\": \"" << ::vx::platform::build_id() << "\",\n"
        << "  \"tuned_mask\": " << state.tuned_mask << ",\n"
        << "  \"entries\": [\n";
    bool first = true;
    for (int fi = 0; fi < kNumTc2Fmts; ++fi) {
      if (!(state.tuned_mask & (1u << static_cast<unsigned>(fi)))) continue;
      for (int sc = 0; sc < kNumShapeClasses; ++sc) {
        for (int b = 0; b < 3; ++b) {
          if (!first) out << ",\n";
          first = false;
          out << "    {\"fi\": " << fi
              << ", \"sc\": " << sc
              << ", \"b\": " << b
              << ", \"win\": " << static_cast<unsigned>(state.win_fmt[fi][sc][b])
              << ", \"best_us\": " << state.best_us_fmt[fi][sc][b]
              << ", \"gemv_us\": " << state.gemv_us_fmt[fi][sc][b]
              << ", \"tc16816_us\": " << state.tc16816_us_fmt[fi][sc][b] << "}";
        }
      }
    }
    out << "\n  ]\n}\n";
    out.flush();
    if (!out) {
      out.close();
      std::filesystem::remove(tmp_p, ec);
      return;
    }
  }
  std::filesystem::rename(tmp_p, p, ec);
  if (ec) {
    ec.clear();
    std::filesystem::remove(p, ec);
    ec.clear();
    std::filesystem::rename(tmp_p, p, ec);
    if (ec) std::filesystem::remove(tmp_p, ec);
  }
}

void tc2_maybe_autotune(cudaStream_t st, Registry* reg, const CardKey* card, uint32_t fmt_mask) {
  int dev = 0;
  VX_CK(cudaGetDevice(&dev));
  const auto arch_traits = vx::gpu::device_arch_traits(dev);
  const int cc = arch_traits.cc;
  const char* env = std::getenv("VX_AUTOTUNE_TC2");
  const bool run_tune = (cc >= 70) && (env ? (env[0] != '0') : (cc >= 75));
  const uint32_t cap_mask = (cc >= 75 && tc2_16816::enabled() && tc2_16816::compiled_sm75())
                                ? ((1u << kNumTc2Fmts) - 1u)
                                : 0x1u;
  const uint32_t eff_mask = (fmt_mask & cap_mask);
  uint32_t todo = 0u;
  Tc2AutotuneState state{};
  {
    std::lock_guard<std::mutex> lk(tc2_autotune_mutex());
    auto& shared = tc2_autotune_state_locked(dev);
    if (!run_tune) {
      shared.done = true;
      return;
    }
    if ((eff_mask & ~shared.tried_mask) != 0u) {
      (void)load_tc2_autotune_cache(dev, cc, shared);
    }
    todo = eff_mask & ~shared.tried_mask;
    if (todo == 0u) {
      shared.done = ((shared.tried_mask & cap_mask) == cap_mask);
      const bool was_active = shared.active;
      if (was_active && reg && card) {
        // release lock before recording into registry
        state = shared;
      } else {
        return;
      }
    } else {
      shared.tried_mask |= todo;
      shared.done = ((shared.tried_mask & cap_mask) == cap_mask);
      state = shared;
    }
  }
  if (todo == 0u) {
    if (state.active && reg && card) record_tc2_autotune_into_registry(*reg, *card, dev);
    return;
  }

  constexpr int kShapes[kNumShapeClasses][2] = {
      {6144, 2560},
      {2560, 16384},  // scaled proxy for (2560, 248320) head
      {2560, 12288},
      {2560, 10240},
      {2560, 6144},
      {2560, 640},
      {2560, 4096},   // proxy for generic / TP-sharded shapes
  };
  constexpr int kBuckets[3] = {2, 4, 8};
  int max_sb_bytes = 210;
  for (int fi = 0; fi < kNumTc2Fmts; ++fi)
    if (todo & (1u << static_cast<unsigned>(fi))) max_sb_bytes = std::max(max_sb_bytes, kTc2FmtSuperBytes[fi]);
  const size_t max_superblocks = static_cast<size_t>(16384) * (2560 / 256);
  const size_t max_w_bytes = max_superblocks * static_cast<size_t>(max_sb_bytes) + 1024;
  const size_t max_x_bytes = static_cast<size_t>(8) * 6144 * sizeof(float);
  const size_t max_y_bytes = static_cast<size_t>(8) * 16384 * sizeof(float);
  int l2_bytes = 0;
  (void)cudaDeviceGetAttribute(&l2_bytes, cudaDevAttrL2CacheSize, dev);
  const size_t flush_bytes = std::max<size_t>(8ULL << 20, 2ULL * static_cast<size_t>(std::max(0, l2_bytes)));

  constexpr int kMaxEvents = 4 * 3 * 5 * 2;
  struct TuneGuard {
    uint8_t* d_buf = nullptr;
    uint8_t* d_l2_flush = nullptr;
    cudaEvent_t ev_pool[kMaxEvents]{};
    cudaEvent_t t_start = nullptr;
    cudaEvent_t t_end = nullptr;
    ~TuneGuard() {
      for (int i = 0; i < kMaxEvents; ++i)
        if (ev_pool[i]) (void)cudaEventDestroy(ev_pool[i]);
      if (t_start) (void)cudaEventDestroy(t_start);
      if (t_end) (void)cudaEventDestroy(t_end);
      if (d_l2_flush) (void)cudaFree(d_l2_flush);
      if (d_buf) (void)cudaFree(d_buf);
    }
  } tg;
  if (cudaMalloc(reinterpret_cast<void**>(&tg.d_buf), max_w_bytes + max_x_bytes + max_y_bytes + 512) != cudaSuccess) {
    (void)cudaGetLastError();
    return;
  }
  if (cudaMalloc(reinterpret_cast<void**>(&tg.d_l2_flush), flush_bytes) != cudaSuccess) {
    (void)cudaGetLastError();
    return;
  }
  uint8_t* const d_buf = tg.d_buf;
  uint8_t* const d_l2_flush = tg.d_l2_flush;

  uint32_t rng = 0x9e3779b9u;
  auto next_u32 = [&]() -> uint32_t {
    rng ^= rng << 13;
    rng ^= rng >> 17;
    rng ^= rng << 5;
    return rng;
  };

  uint8_t* d_w = d_buf;
  float* d_x = reinterpret_cast<float*>(d_buf + max_w_bytes);
  float* d_y = reinterpret_cast<float*>(d_buf + max_w_bytes + max_x_bytes);
  exec::WindowHeader* d_hdr = reinterpret_cast<exec::WindowHeader*>(d_buf + max_w_bytes + max_x_bytes + max_y_bytes);

  std::vector<float> h_x(8 * 6144);
  for (size_t i = 0; i < h_x.size(); ++i) {
    const int iv = static_cast<int>(next_u32() & 1023u) - 512;
    h_x[i] = (static_cast<float>(iv) + 0.5f) * (1.0f / 512.0f);
  }
  VX_CK(cudaMemcpyAsync(d_x, h_x.data(), max_x_bytes, cudaMemcpyHostToDevice, st));
  VX_CK(cudaMemsetAsync(d_y, 0, max_y_bytes + 256, st));

  exec::WindowHeader h_hdrs[3]{};
  for (int b = 0; b < 3; ++b) h_hdrs[b].n_rows = kBuckets[b];
  VX_CK(cudaMemcpyAsync(d_hdr, h_hdrs, sizeof(h_hdrs), cudaMemcpyHostToDevice, st));

  const int timed_iters = 5;
  // Max 4 candidates x 3 buckets x 5 timed iterations = 60 start/stop event pairs per shape.
  cudaEvent_t* const ev_pool = tg.ev_pool;
  for (int i = 0; i < kMaxEvents; ++i) VX_CK(cudaEventCreate(&ev_pool[i]));
  VX_CK(cudaEventCreate(&tg.t_start));
  VX_CK(cudaEventCreate(&tg.t_end));
  cudaEvent_t const t_start = tg.t_start;
  cudaEvent_t const t_end = tg.t_end;
  VX_CK(cudaEventRecord(t_start, st));

  constexpr size_t kSeedBlocks = 64;
  std::vector<uint8_t> h_seed;
  auto fill_format_weights = [&](int fi) {
    const int fmt = kTc2Fmts[fi];
    const size_t sb_bytes = static_cast<size_t>(kTc2FmtSuperBytes[fi]);
    const size_t seed_bytes = kSeedBlocks * sb_bytes;
    h_seed.assign(seed_bytes, 0);
    for (size_t sb = 0; sb < kSeedBlocks; ++sb) {
      uint8_t* blk = h_seed.data() + sb * sb_bytes;
      if (fmt == T_Q6_K) {
        for (int i = 0; i < 192; i += 4) {
          const uint32_t w = next_u32();
          std::memcpy(blk + i, &w, 4);
        }
        for (int j = 0; j < 16; ++j) {
          int sc_val = static_cast<int>(next_u32() % 30u) - 15;
          if (sc_val >= 0) ++sc_val;
          blk[192 + j] = static_cast<uint8_t>(static_cast<int8_t>(sc_val));
        }
        blk[208] = 0x00u;
        blk[209] = 0x30u;
      } else if (fmt == T_Q5_K || fmt == T_Q4_K) {
        blk[0] = 0x00u;
        blk[1] = 0x30u;
        blk[2] = 0x00u;
        blk[3] = 0x28u;
        for (int i = 4; i < 16; i += 4) {
          const uint32_t w = (next_u32() & 0x3f3f3f3fu) | 0x11111111u;
          std::memcpy(blk + i, &w, 4);
        }
        for (size_t i = 16; i < sb_bytes; i += 4) {
          const uint32_t w = next_u32();
          std::memcpy(blk + i, &w, 4);
        }
      } else if (fmt == T_Q8_0) {
        for (int b8 = 0; b8 < 8; ++b8) {
          uint8_t* p = blk + 34 * b8;
          p[0] = 0x00u;
          p[1] = 0x2cu;
          for (int i = 0; i < 32; i += 4) {
            const uint32_t w = next_u32();
            std::memcpy(p + 2 + i, &w, 4);
          }
        }
      } else if (fmt == T_IQ4_NL) {
        for (int b8 = 0; b8 < 8; ++b8) {
          uint8_t* p = blk + 18 * b8;
          p[0] = 0x00u;
          p[1] = 0x2cu;
          for (int i = 0; i < 16; i += 4) {
            const uint32_t w = next_u32();
            std::memcpy(p + 2 + i, &w, 4);
          }
        }
      } else if (fmt == T_IQ4_XS || fmt == T_IQ3_S || fmt == T_IQ3_XXS || fmt == T_IQ2_S) {
        blk[0] = 0x00u;
        blk[1] = 0x30u;
        for (size_t i = 2; i < sb_bytes; ++i) blk[i] = static_cast<uint8_t>(next_u32());
      } else if (fmt == T_Q3_K) {
        for (size_t i = 0; i < 108; ++i) blk[i] = static_cast<uint8_t>(next_u32());
        blk[108] = 0x00u;
        blk[109] = 0x30u;
      } else if (fmt == T_Q2_K) {
        for (size_t i = 0; i < 80; ++i) blk[i] = static_cast<uint8_t>(next_u32());
        blk[80] = 0x00u;
        blk[81] = 0x30u;
        blk[82] = 0x00u;
        blk[83] = 0x28u;
      } else if (fmt == T_BF16) {
        for (int i = 0; i < 256; ++i) {
          const uint32_t r = next_u32();
          const uint16_t v = static_cast<uint16_t>(((r & 1u) << 15) | (0x3d80u + (r & 0x01ffu)));
          std::memcpy(blk + 2 * i, &v, 2);
        }
      } else if (fmt == T_F16) {
        for (int i = 0; i < 256; ++i) {
          const uint32_t r = next_u32();
          const uint16_t v = static_cast<uint16_t>(((r & 1u) << 15) | (0x2c00u + (r & 0x0fffu)));
          std::memcpy(blk + 2 * i, &v, 2);
        }
      } else if (fmt == T_MXFP4) {
        for (int b8 = 0; b8 < 8; ++b8) {
          uint8_t* p = blk + 17 * b8;
          p[0] = static_cast<uint8_t>(125u + (next_u32() & 3u));
          for (int i = 0; i < 16; i += 4) {
            const uint32_t w = next_u32();
            std::memcpy(p + 1 + i, &w, 4);
          }
        }
      } else if (fmt == T_NVFP4) {
        for (int b8 = 0; b8 < 8; ++b8) {
          uint8_t* p = blk + 18 * b8;
          p[0] = static_cast<uint8_t>(0x28u + (next_u32() & 0x0fu));
          p[1] = static_cast<uint8_t>(0x28u + (next_u32() & 0x0fu));
          for (int i = 0; i < 16; i += 4) {
            const uint32_t w = next_u32();
            std::memcpy(p + 2 + i, &w, 4);
          }
        }
      }
    }
    const size_t fill_bytes = max_superblocks * sb_bytes;
    const size_t first_copy = std::min(seed_bytes, fill_bytes);
    VX_CK(cudaMemcpyAsync(d_w, h_seed.data(), first_copy, cudaMemcpyHostToDevice, st));
    for (size_t filled = first_copy; filled < fill_bytes;) {
      const size_t chunk = std::min(filled, fill_bytes - filled);
      VX_CK(cudaMemcpyAsync(d_w + filled, d_w, chunk, cudaMemcpyDeviceToDevice, st));
      filled += chunk;
    }
    VX_CK(cudaMemsetAsync(d_w + fill_bytes, 0, max_w_bytes - fill_bytes, st));
  };

  for (int fi = 0; fi < kNumTc2Fmts; ++fi) {
    if (!(todo & (1u << static_cast<unsigned>(fi)))) continue;
    const int fmt = kTc2Fmts[fi];
    const int64_t sb_bytes = kTc2FmtSuperBytes[fi];
    fill_format_weights(fi);

    // Output validation against gemv2 before timing/accepting any candidate for this format.
    bool valid_code[3][4] = {{true, false, false, false}, {true, false, false, false}, {true, false, false, false}};
    {
      const int vK = kShapes[0][0], vM = kShapes[0][1];
      std::vector<float> h_ref(static_cast<size_t>(8) * vM);
      std::vector<float> h_cand(static_cast<size_t>(8) * vM);
      for (int b = 0; b < 3; ++b) {
        const int T = kBuckets[b];
        const size_t n_out = static_cast<size_t>(T) * static_cast<size_t>(vM);
        GemvArgs va{};
        va.hdr = d_hdr + b;
        va.rows = T;
        va.x = d_x;
        va.ldx = vK;
        va.ncols = vK;
        va.total_rows = vM;
        va.nseg = 1;
        va.seg[0] = {d_w, static_cast<int64_t>(vK / 256) * sb_bytes, vM, d_y, vM, EPI_NONE};

        VX_CK(cudaMemsetAsync(d_y, 0, n_out * sizeof(float), st));
        launch_gemv2_ep(fmt, va, T, EpStore{}, st);
        VX_CK(cudaMemcpyAsync(h_ref.data(), d_y, n_out * sizeof(float), cudaMemcpyDeviceToHost, st));
        VX_CK(cudaStreamSynchronize(st));

        double ref_norm2 = 0.0;
        bool ref_ok = true;
        for (size_t idx = 0; idx < n_out; ++idx) {
          if (!std::isfinite(h_ref[idx])) { ref_ok = false; break; }
          const double rv = static_cast<double>(h_ref[idx]);
          ref_norm2 += rv * rv;
        }
        if (!ref_ok || !(ref_norm2 > 0.0)) continue;

        auto check_cand = [&](uint8_t code, auto&& launch_fn) {
          VX_CK(cudaMemsetAsync(d_y, 0x7f, n_out * sizeof(float), st));
          launch_fn();
          const cudaError_t lerr = cudaGetLastError();
          if (lerr != cudaSuccess) {
            (void)cudaGetLastError();
            std::fprintf(stderr, "[autotune-tc2] warning: candidate code=%u launch error on %s T=%d (%s); rejecting\n",
                         static_cast<unsigned>(code), kTc2FmtLabels[fi], T, cudaGetErrorString(lerr));
            return;
          }
          VX_CK(cudaMemcpyAsync(h_cand.data(), d_y, n_out * sizeof(float), cudaMemcpyDeviceToHost, st));
          VX_CK(cudaStreamSynchronize(st));
          double cand_norm2 = 0.0, diff_norm2 = 0.0;
          bool finite_ok = true;
          for (size_t idx = 0; idx < n_out; ++idx) {
            const float cv = h_cand[idx];
            if (!std::isfinite(cv)) { finite_ok = false; break; }
            const double d = static_cast<double>(cv) - static_cast<double>(h_ref[idx]);
            cand_norm2 += static_cast<double>(cv) * static_cast<double>(cv);
            diff_norm2 += d * d;
          }
          const double rel_l2 = (finite_ok && cand_norm2 > 0.0) ? std::sqrt(diff_norm2 / ref_norm2) : 1.0;
          if (finite_ok && cand_norm2 > 0.0 && rel_l2 < 1e-2) {
            valid_code[b][code] = true;
          } else {
            std::fprintf(stderr, "[autotune-tc2] warning: candidate code=%u failed output validation on %s T=%d (finite=%d rel_l2=%.4g); rejecting\n",
                         static_cast<unsigned>(code), kTc2FmtLabels[fi], T, finite_ok ? 1 : 0, rel_l2);
          }
        };

#if !defined(CX_ARCH_PACK_AMPERE)
        if (fmt == T_Q6_K && tc2_supported(T_Q6_K, vK, vM) && tc2_np_fits(vK, vM, Tc2<T_Q6_K>::QK, T > 4 ? 2 : 1)) {
          check_cand(1, [&] { launch_tc2_ep(T_Q6_K, va, T, EpStore{}, st); });
        }
        if (fmt == T_Q6_K && T <= 4 && tc2v3::tc2_supported(T_Q6_K, va, T)) {
          check_cand(2, [&] { tc2v3::launch_tc2_ep(T_Q6_K, va, T, EpStore{}, st); });
        }
#endif
        if (cc >= 75 && tc2_16816::supported(fmt, va, T)) {
          check_cand(3, [&] { tc2_16816::launch_ep_tpl(fmt, va, T, EpStore{}, st); });
        }
      }
    }

    for (int sc = 0; sc < kNumShapeClasses; ++sc) {
      const int K = kShapes[sc][0], M = kShapes[sc][1];
      struct CandRec {
        uint8_t code;
        int ev_base;
      };
      CandRec cands[3][4]{};
      int n_cands[3] = {0, 0, 0};

      // 1. Untimed warmup pass: populates host occupancy caches before recording any stream event pairs.
      for (int b = 0; b < 3; ++b) {
        const int T = kBuckets[b];
        GemvArgs a{};
        a.hdr = d_hdr + b;
        a.rows = T;
        a.x = d_x;
        a.ldx = K;
        a.ncols = K;
        a.total_rows = M;
        a.nseg = 1;
        a.seg[0] = {d_w, static_cast<int64_t>(K / 256) * sb_bytes, M, d_y, M, EPI_NONE};

        launch_gemv2_ep(fmt, a, T, EpStore{}, st);
        cands[b][n_cands[b]++].code = 0;

#if !defined(CX_ARCH_PACK_AMPERE)
        if (valid_code[b][1] && fmt == T_Q6_K && tc2_supported(T_Q6_K, K, M) && tc2_np_fits(K, M, Tc2<T_Q6_K>::QK, T > 4 ? 2 : 1)) {
          launch_tc2_ep(T_Q6_K, a, T, EpStore{}, st);
          cands[b][n_cands[b]++].code = 1;
        }
        if (valid_code[b][2] && fmt == T_Q6_K && T <= 4 && tc2v3::tc2_supported(T_Q6_K, a, T)) {
          tc2v3::launch_tc2_ep(T_Q6_K, a, T, EpStore{}, st);
          cands[b][n_cands[b]++].code = 2;
        }
#endif
        if (valid_code[b][3] && cc >= 75 && tc2_16816::supported(fmt, a, T)) {
          tc2_16816::launch_ep_tpl(fmt, a, T, EpStore{}, st);
          cands[b][n_cands[b]++].code = 3;
        }
      }

      // 2. Cold-L2 timed pass: batch all event pairs for this shape and synchronize once.
      int ev_cursor = 0;
      for (int b = 0; b < 3; ++b) {
        const int T = kBuckets[b];
        GemvArgs a{};
        a.hdr = d_hdr + b;
        a.rows = T;
        a.x = d_x;
        a.ldx = K;
        a.ncols = K;
        a.total_rows = M;
        a.nseg = 1;
        a.seg[0] = {d_w, static_cast<int64_t>(K / 256) * sb_bytes, M, d_y, M, EPI_NONE};

        for (int ci = 0; ci < n_cands[b]; ++ci) {
          cands[b][ci].ev_base = ev_cursor;
          const uint8_t code = cands[b][ci].code;
          for (int it = 0; it < timed_iters; ++it) {
            VX_CK(cudaMemsetAsync(d_l2_flush, 0x5a + it + ci, flush_bytes, st));
            VX_CK(cudaEventRecord(ev_pool[ev_cursor], st));
            if (code == 0) launch_gemv2_ep(fmt, a, T, EpStore{}, st);
            else if (code == 1) launch_tc2_ep(T_Q6_K, a, T, EpStore{}, st);
            else if (code == 2) tc2v3::launch_tc2_ep(T_Q6_K, a, T, EpStore{}, st);
            else tc2_16816::launch_ep_tpl(fmt, a, T, EpStore{}, st);
            VX_CK(cudaEventRecord(ev_pool[ev_cursor + 1], st));
            ev_cursor += 2;
          }
        }
      }
      VX_CK(cudaStreamSynchronize(st));

      for (int b = 0; b < 3; ++b) {
        float cand_ms[4] = {};
        for (int ci = 0; ci < n_cands[b]; ++ci) {
          float samples[timed_iters] = {};
          const int base = cands[b][ci].ev_base;
          for (int it = 0; it < timed_iters; ++it) {
            float ms = 0.f;
            VX_CK(cudaEventElapsedTime(&ms, ev_pool[base + 2 * it], ev_pool[base + 2 * it + 1]));
            samples[it] = ms;
          }
          std::sort(samples, samples + timed_iters);
          cand_ms[ci] = samples[timed_iters / 2];
        }
        const float t_gemv = cand_ms[0];
        float thresh_ms = t_gemv * (cc >= 80 ? 0.93f : 0.90f);  // >= 7% cold-L2 win on sm_80+ filters out warm-L2 staging losses on marginal shapes
        float chosen_ms = t_gemv;
        uint8_t best_v = 0;
        float t_16816_us = 0.f;
        for (int ci = 1; ci < n_cands[b]; ++ci) {
          if (cands[b][ci].code == 3) t_16816_us = cand_ms[ci] * 1000.0f;
          if (cand_ms[ci] < thresh_ms) {
            thresh_ms = cand_ms[ci];
            chosen_ms = cand_ms[ci];
            best_v = cands[b][ci].code;
          }
        }
        state.win_fmt[fi][sc][b] = best_v;
        state.best_us_fmt[fi][sc][b] = chosen_ms * 1000.0f;
        state.gemv_us_fmt[fi][sc][b] = t_gemv * 1000.0f;
        state.tc16816_us_fmt[fi][sc][b] = t_16816_us;
        if (fi == 0) {
          state.win[sc][b] = best_v;
          state.best_us[sc][b] = chosen_ms * 1000.0f;
          state.gemv_us[sc][b] = t_gemv * 1000.0f;
        }
      }
    }
    state.tuned_mask |= (1u << static_cast<unsigned>(fi));
  }

  VX_CK(cudaEventRecord(t_end, st));
  VX_CK(cudaEventSynchronize(t_end));
  float total_ms = 0.f;
  VX_CK(cudaEventElapsedTime(&total_ms, t_start, t_end));
  state.active = true;
  {
    std::lock_guard<std::mutex> lk(tc2_autotune_mutex());
    auto& shared = tc2_autotune_state_locked(dev);
    for (int fi = 0; fi < kNumTc2Fmts; ++fi) {
      if (!(todo & (1u << static_cast<unsigned>(fi)))) continue;
      for (int sc = 0; sc < kNumShapeClasses; ++sc) {
        for (int b = 0; b < 3; ++b) {
          shared.win_fmt[fi][sc][b] = state.win_fmt[fi][sc][b];
          shared.best_us_fmt[fi][sc][b] = state.best_us_fmt[fi][sc][b];
          shared.gemv_us_fmt[fi][sc][b] = state.gemv_us_fmt[fi][sc][b];
          shared.tc16816_us_fmt[fi][sc][b] = state.tc16816_us_fmt[fi][sc][b];
          if (fi == 0) {
            shared.win[sc][b] = state.win[sc][b];
            shared.best_us[sc][b] = state.best_us[sc][b];
            shared.gemv_us[sc][b] = state.gemv_us[sc][b];
          }
        }
      }
      shared.tuned_mask |= (1u << static_cast<unsigned>(fi));
    }
    shared.active = true;
    state = shared;
  }
  save_tc2_autotune_cache(dev, cc, state);
  if (reg && card) record_tc2_autotune_into_registry(*reg, *card, dev);

  std::fprintf(stderr, "[autotune-tc2] dev=%d sm_%d (mma_k=%d smem_rec=%dKB l2_flush=%.1fMB) elapsed=%.2fms",
               dev, cc, arch_traits.mma_k_fp16, arch_traits.recommended_cta_smem_bytes / 1024,
               static_cast<double>(flush_bytes) / (1024.0 * 1024.0), total_ms);
  for (int fi = 0; fi < kNumTc2Fmts; ++fi) {
    if (!(todo & (1u << static_cast<unsigned>(fi)))) continue;
    const auto& w = state.win_fmt[fi];
    std::fprintf(stderr, " %s=[(%u,%u,%u),(%u,%u,%u),(%u,%u,%u),(%u,%u,%u),(%u,%u,%u),(%u,%u,%u),(%u,%u,%u)]",
                 kTc2FmtLabels[fi],
                 w[0][0], w[0][1], w[0][2], w[1][0], w[1][1], w[1][2],
                 w[2][0], w[2][1], w[2][2], w[3][0], w[3][1], w[3][2],
                 w[4][0], w[4][1], w[4][2], w[5][0], w[5][1], w[5][2],
                 w[6][0], w[6][1], w[6][2]);
  }
  std::fprintf(stderr, "\n");
}

inline bool tc2_fuse_segs_enabled() {
  static const bool on = [] {
    const char* e = std::getenv("VX_TC2_FUSE_SEGS");
#if defined(CX_ARCH_PACK_AMPERE)
    return !(e && e[0] == '0');
#else
    return e && *e && std::atoi(e) != 0;
#endif
  }();
  return on;
}

template <class EP>
inline void launch_tc2_dispatch_ep_impl(int type, const GemvArgs& a, int R, const EP& ep, cudaStream_t st) {
  // Ampere v5: check multi-segment fused launch using total_rows BEFORE per-segment rejection
  // (e.g. shared_gate[512]+shared_up[512] = 1024x2048 wins TC2 1.33-1.40x over gemv2_wide at R=8!).
  if (a.nseg > 1 && tc2_fuse_segs_enabled() && gemv2_sm61_dp4a_flag() != 0 &&
      tc2_16816::supported(type, a, R)) {
    bool use_v3 = (tc2_dispatch_variant(type, a, R) == 3);
    if (!use_v3) {
      for (int s = 0; s < a.nseg; ++s) {
        if (tc2_dispatch_variant(type, tc2_dispatch_segment(a, s), R) == 3) {
          use_v3 = true;
          break;
        }
      }
    }
    if (use_v3) {
      tc2_16816::launch_ep_tpl(type, a, R, ep, st);
      return;
    }
  }
  bool any = false;
  for (int s = 0; s < a.nseg; ++s)
    any = any || tc2_dispatch_winner(type, a.ncols, a.seg[s].rows, R);
  if (!any) return launch_gemv2_ep(type, a, R, ep, st);
  // Preserve the tensor decision when gemv_args grouped adjacent weights of equal format/K.
  // Splitting a grouped launch is deliberate and is part of the future engine A/B, not counted as a micro gain.
  for (int s = 0; s < a.nseg; ++s) {
    const GemvArgs one = tc2_dispatch_segment(a, s);
    const int v = tc2_dispatch_variant(type, one, R);
    if (v == 3) tc2_16816::launch_ep_tpl(type, one, R, ep, st);
    else if (v == 2) tc2v3::launch_tc2_ep(type, one, R, ep, st);
    else if (v == 1) launch_tc2_ep(type, one, R, ep, st);
    else launch_gemv2_ep(type, one, R, ep, st);
  }
}
void launch_tc2_dispatch(int type, const GemvArgs& a, int R, cudaStream_t st) {
  launch_tc2_dispatch_ep_impl(type, a, R, EpStore{}, st);
}

template <class EP>
inline void prepare_tc2_dispatch_impl(int type, const GemvArgs& a, int R, cudaStream_t st) {
  if (a.nseg > 1 && tc2_fuse_segs_enabled() && tc2_16816::supported(type, a, R)) {
    tc2_16816::prepare_ep_tpl<EP>(type, a, R, st);
  }
  for (int s = 0; s < a.nseg; ++s) {
    const GemvArgs one = tc2_dispatch_segment(a, s);
    const int v = tc2_dispatch_variant(type, one, R);
    if (v == 3) {
      tc2_16816::prepare_ep_tpl<EP>(type, one, R, st);
    } else if (v == 2) {
      const int NP = R > 4 ? 2 : 1;
      const int S = tc2v3::tc2_splits<T_Q6_K>(one.ncols, one.total_rows);
      const size_t smem = tc2v3::tc2_smem<T_Q6_K>(one.ncols, S, NP);
      if (S > 1) (void)tc2_slot(st);
      if (NP == 1) (void)tc2v3::tc2_prepare<T_Q6_K, 1, EP>(smem);
      else (void)tc2v3::tc2_prepare<T_Q6_K, 2, EP>(smem);
    } else if (v == 1) {
      const int NP = R > 4 ? 2 : 1;
      const int S = tc2_splits(one.ncols, one.total_rows, Tc2<T_Q6_K>::QK, NP);
      const size_t smem = tc2_smem(one.ncols, Tc2<T_Q6_K>::QK, S, NP);
      (void)tc2_sms();
      if (S > 1) (void)tc2_slot(st);
      if (NP == 1) (void)tc2_prepare<T_Q6_K, 1, EP>(smem);
      else (void)tc2_prepare<T_Q6_K, 2, EP>(smem);
    }
  }
}

void register_tc2_dispatch(Registry& reg) {
  {
    int n_dev = 0;
    if (cudaGetDeviceCount(&n_dev) == cudaSuccess && n_dev > 0) {
      ::vx::gpu::engine_set_fast_fp32_math(false);
    } else {
      (void)cudaGetLastError();
    }
  }
  const char* s_r8 = std::getenv("VX_TC2_R8");
  const bool tc2_r8_on = (s_r8 && *s_r8) ? (s_r8[0] != '0') : tc2x::tx_is_sm70();
  register_tc2_dispatch_meta(reg, reinterpret_cast<const void*>(&launch_gemv2),
                             reinterpret_cast<const void*>(&launch_tc2_dispatch),
                             tc2_16816::enabled(), tc2_out_r2_on(), tc2_r8_on);
}
}  // namespace vx::kern::dense
