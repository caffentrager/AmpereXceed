#include "kern/registry.h"
#include "arch/arch_hooks.h"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdlib>
#include <format>
#include <map>
#include <set>
#include <tuple>

#include "core/error.h"
#include "core/ggml_types.h"
#include "kern/dense_register.h"
#include "offload/s3_registry.h"

namespace vx::kern {

std::string canonical_feature_name(std::string_view raw) {
  if (raw == "kv-int8") return "kv_int8";
  if (raw == "kv-q4" || raw == "kv_nvfp4" || raw == "kv-nvfp4" || raw == "kv_fp4" || raw == "kv-fp4") return "kv_q4";
  if (raw == "kv-k16v8" || raw == "k16v8") return "kv_k16v8";
  if (raw == "kv-k8v4" || raw == "k8v4") return "kv_k8v4";
  if (raw == "kv-k32") return "kv_k32";
  if (raw == "kv-fp16") return "kv_fp16";
  if (raw == "kv-v32") return "kv_v32";
  if (raw == "dense-rq") return "dense_rq";
  if (raw == "head-rq") return "head_rq";
  if (raw == "hc-q8") return "hc_q8";
  if (raw == "hc3-int8" || raw == "hc3_int8" || raw == "hc3_expert") return "hc3";
  if (raw == "spec_relax") return "relax";
  if (raw == "gdn_fp16" || raw == "spec_gdn_fp16") return "gdn-fp16";
  if (raw == "l1_relax_g" || raw == "spec_l1_relax_g") return "l1-relax-g";
  if (raw == "l1_relax_wave" || raw == "spec_l1_relax_wave") return "l1-relax-wave";
  if (raw == "mtp3_runner_up" || raw == "spec_mtp3_runner_up") return "mtp3-runner-up";
  if (raw == "prose_v2_tier" || raw == "spec_prose_v2_tier") return "prose-v2-tier";
  if (raw == "h6-combine-u" || raw == "hc_combine_u" || raw == "hc-combine-u") return "h6_combine_u";
  if (raw == "hc-up-m6") return "hc_up_m6";
  if (raw == "pf-hi") return "pf_hi";
  if (raw == "pf-far") return "pf_far";
  if (raw == "pf-gdn-gch") return "pf_gdn_gch";
  if (raw == "pf-f32-tc") return "pf_f32_tc";
  if (raw == "s3_tier_window_tail" || raw == "s5-window-tail" || raw == "tier_window_tail") return "tier-window-tail";
  if (raw == "s3_tail_vram" || raw == "tail_vram") return "tail-vram";
  if (raw == "s3_tail_depth" || raw == "tail_depth") return "tail-depth";
  if (raw == "s3_tail_depth_r6" || raw == "tail_depth_r6") return "tail-depth-r6";
  if (raw == "q2_live_spec" || raw == "s3_q2_live_spec") return "q2-live-spec";
  if (raw == "q2_live_r7" || raw == "s3_q2_live_r7") return "q2-live-r7";
  if (raw == "q2_live_r8" || raw == "s3_q2_live_r8") return "q2-live-r8";
  if (raw == "q2_live_diag" || raw == "s3_q2_live_diag") return "q2-live-diag";
  if (raw == "s3_layer_topk" || raw == "p3_layer_topk" || raw == "layer_topk") return "p3-layer-topk";
  if (raw == "s3_cpu_act_q8" || raw == "cpu_act_q8" || raw == "moe_cpu_act") return "cpu-act-q8";
  if (raw == "s3_q2_skip" || raw == "q2_skip_r8") return "q2-skip-r8";
  if (raw == "s3_q2_skip_r7" || raw == "q2_skip_r7") return "q2-skip-r7";
  if (raw == "s3_cache_route" || raw == "p1_cache_route") return "p1-cache-route";
  if (raw == "s3_down_sparse" || raw == "p2_down_sparse") return "p2-down-sparse";
  if (raw == "s3_union_cap" || raw == "union_cap") return "union-cap";
  if (raw == "s3_mass_k" || raw == "mass_k") return "mass-k";
  if (raw == "s3_late_join" || raw == "late_join") return "late-join";
  if (raw == "s3_tail_defer" || raw == "tail_defer") return "tail-defer";
  if (raw == "s3_tail_skip_aggr" || raw == "tail_skip_aggr") return "tail-skip-aggr";
  if (raw == "s3_tail_skip" || raw == "tail_skip_r7" || raw == "tail-skip-r8" || raw == "tail_skip_r8") return "tail-skip-r7";
  if (raw == "route_tau" || raw == "s3_route_tau" || raw == "pf_moe_tau" || raw == "pf-moe-tau" || raw == "pf_tau") return "route-tau";
  return std::string(raw);
}

ModePreset parse_mode_preset(std::string_view raw, std::string_view label) {
  size_t b = 0, e = raw.size();
  while (b < e && std::isspace(static_cast<unsigned char>(raw[b]))) ++b;
  while (e > b && std::isspace(static_cast<unsigned char>(raw[e - 1]))) --e;
  std::string s(raw.substr(b, e - b));
  for (char& ch : s) ch = static_cast<char>(std::tolower(static_cast<unsigned char>(ch)));
  if (s == "default") return ModePreset{Mode::Default, false, false};
  if (s == "exact") return ModePreset{Mode::Exact, false, false};
  if (s == "lossless") return ModePreset{Mode::Exact, false, true};
  if (s == "reproducible") return ModePreset{Mode::Reproducible, false, false};
  if (s == "fast") return ModePreset{Mode::Default, true, false};
  fail("{} {}: expected default, exact, lossless, reproducible, or fast", label, raw);
}

std::string resolve_mode_string(const std::optional<std::string>& cli_mode, std::string_view fallback) {
  if (cli_mode.has_value() && !cli_mode->empty()) return *cli_mode;
  if (const char* env_m = std::getenv("VX_MODE"); env_m && *env_m) return std::string(env_m);
  return std::string(fallback);
}

void apply_mode_preset(Selection& sel, const ModePreset& preset) {
  sel.mode = preset.mode;
  sel.fast_preset = preset.fast_preset;
  sel.lossless_preset = preset.lossless_alias;
  if (sel.fast_preset && sel.mode == Mode::Default && !sel.require_batch_invariance) {
    auto add_opt_if_enabled = [&](const char* feat) {
      if (!sel.has_disable(feat) && !sel.has_opt_in(feat)) sel.opt_in.emplace_back(feat);
    };
    add_opt_if_enabled("pf_hi");
    if (sel.pf_far_topk != 0) add_opt_if_enabled("pf_far");
    add_opt_if_enabled("relax");
  }
}

namespace {
int vram_class_gb(uint64_t vram) {
  const uint64_t gb = (vram + (512ull << 20)) >> 30;
  if (gb >= 112) return 128;
  if (gb >= 88) return 96;
  if (gb >= 72) return 80;
  if (gb >= 56) return 64;
  if (gb >= 44) return 48;
  if (gb >= 36) return 40;
  return gb >= 24 ? 32 : (gb >= 14 ? 16 : static_cast<int>(gb));
}
std::string fmt_name(uint32_t f) {
  if (f == kAnyFormat) return "any";
  if ((f & 0xffff0000u) == kKvTag)
    return std::format("K {}/V {}", ggml_type_name((f >> 8) & 0xffu), ggml_type_name(f & 0xffu));
  return std::string(ggml_type_name(f));
}
}  // namespace

std::string format_name(uint32_t format) { return fmt_name(format); }

bool CardKey::v100s() const { return name.find("V100S") != std::string::npos || pci_device_id == 0x1DF6; }

std::string CardKey::cls() const {
  return std::format("sm{}{}-{}g{}", cc_major, cc_minor, vram_class_gb(vram), v100s() ? "-v100s" : "");
}

std::string CardKey::profile() const {
  // HBM in 25 GB/s buckets: two runs of the same card land in the same bucket, a throttled or different card does not
  return std::format("{}-hbm{}-clk{}-drv{}-x{}g{}{}{}", cls(), static_cast<int>(hbm_gbs / 25) * 25, app_clock_mhz, driver / 10,
                     pcie_width, pcie_gen, link_shared ? "-shared" : "", host.empty() ? "" : ("-" + host));
}

std::string CardKey::label() const {
  auto link_str = [&]() -> std::string {
    if (pcie_width <= 0 || pcie_gen <= 0) return "";
    if (pcie_gen_max > pcie_gen || pcie_width_max > pcie_width) {
      const int mg = pcie_gen_max > 0 ? pcie_gen_max : pcie_gen;
      const int mw = pcie_width_max > 0 ? pcie_width_max : pcie_width;
      return std::format(" (PCIe Gen{} x{}, card max Gen{} x{})", pcie_gen, pcie_width, mg, mw);
    }
    return std::format(" (PCIe Gen{} x{})", pcie_gen, pcie_width);
  };
  if (!name.empty() && name.find("V100") == std::string::npos) {
    return std::format("{} ({}GB){}", name, vram_class_gb(vram), link_str());
  }
  const bool sxm = name.find("SXM2") != std::string::npos;
  return std::format("{}-{}-{}GB{}", v100s() ? "V100S" : "V100", sxm ? "SXM2" : "PCIE", vram_class_gb(vram), link_str());
}

Estimate Entry::estimate(const CardKey& k, int rows, int ctx, double bytes, const std::string& shape) const {
  const std::string p = k.profile();
  auto narrower = [](const CostRecord& a, const CostRecord& b) {  // a is more specific than b
    if (a.r_hi - a.r_lo != b.r_hi - b.r_lo) return a.r_hi - a.r_lo < b.r_hi - b.r_lo;
    const bool ka = a.ctx_lo || a.ctx_hi, kb = b.ctx_lo || b.ctx_hi;
    if (ka != kb) return ka;
    if (a.ctx_hi - a.ctx_lo != b.ctx_hi - b.ctx_lo) return a.ctx_hi - a.ctx_lo < b.ctx_hi - b.ctx_lo;
    return !a.shape.empty() && b.shape.empty();
  };
  const CostRecord* best = nullptr;
  for (const auto& r : measured)
    if (r.covers(p, rows, ctx, shape) && (!best || narrower(r, *best))) best = &r;
  const Cost& c = best ? best->cost : model;
  Estimate e;
  e.us = c.predict_us(bytes, rows);
  e.measured = best != nullptr;
  e.err_us = c.err_frac * e.us;
  e.rec = best;
  return e;
}

const Verdict* Entry::verdict(int rows) const {
  for (auto it = verdicts.rbegin(); it != verdicts.rend(); ++it)
    if (rows >= it->r_lo && rows <= it->r_hi) return &*it;
  return nullptr;
}

Precision Entry::grade(int rows) const {
  const Verdict* v = verdict(rows);
  return v ? v->grade : Precision::Unverified;
}

namespace {
std::string_view trim_selection_token(std::string_view sv) noexcept {
  while (!sv.empty() && (sv.front() == ' ' || sv.front() == '\t')) sv.remove_prefix(1);
  while (!sv.empty() && (sv.back() == ' ' || sv.back() == '\t')) sv.remove_suffix(1);
  return sv;
}
}  // namespace

bool Selection::has_opt_in(std::string_view feat) const {
  const std::string_view tf = trim_selection_token(feat);
  if (tf.empty()) return false;
  const std::string cf = canonical_feature_name(tf);
  for (const std::string& raw : opt_in) {
    const std::string_view s = trim_selection_token(raw);
    if (s.empty()) continue;
    if (s == "all" || s == "*" || canonical_feature_name(s) == cf) return true;
  }
  return false;
}

bool Selection::has_disable(std::string_view feat, bool include_wildcards) const {
  const std::string_view tf = trim_selection_token(feat);
  if (tf.empty()) return false;
  const std::string cf = canonical_feature_name(tf);
  for (const std::string& raw : disable) {
    const std::string_view d = trim_selection_token(raw);
    if (d.empty()) continue;
    if (include_wildcards && cf != "kv_fp16" && (d == "all" || d == "*")) return true;
    if (d == tf || (!cf.empty() && canonical_feature_name(d) == cf)) return true;
  }
  return false;
}

bool Entry::allowed(const Selection& s, int rows) const {
  const bool invariant = s.mode != Mode::Default || s.require_batch_invariance;
  if (default_mode_only && invariant) return false;
  if (!batch_invariant && invariant) return false;  // batch invariance required in Exact, Reproducible, and reproducible Default
  if (!feature.empty()) {
    if (s.has_disable(feature) || (feature == "tail-depth-r6" && s.has_disable("tail-depth", false)))
      return false;
  }
  for (const std::string& raw_d : s.disable) {  // "op/impl", "*/impl" (a whole family), "op/*", "op", "feature", or "op/impl@FMT" (one format)
    const std::string_view d = trim_selection_token(raw_d);
    if (d == op + "/" + impl || d == "*/" + impl || d == op + "/*" || d == op) return false;
    const size_t at = d.find('@');
    if (at != std::string_view::npos && d.substr(0, at) == op + "/" + impl &&
        d.substr(at + 1) == fmt_name(format))
      return false;
  }
  switch (grade(rows)) {
    case Precision::Unverified: return s.verify;  // only a reference-check run uses an unchecked entry
    case Precision::Exact: return true;
    case Precision::Lossy: break;
  }
  if (lossy == Lossy::Rejected) return false;
  // a reference-check run (verify) admits Unverified entries only; Lossy ones still follow the active mode
  // (so Exact mode never enables Lossy entries during verification)
  const bool named = !feature.empty() && s.has_opt_in(feature);
  switch (lossy) {
    case Lossy::Pending: return s.mode == Mode::Default && named;  // a candidate under judgment, asked for by name
    case Lossy::DefaultOn: return s.mode != Mode::Exact;
    case Lossy::OptIn: return s.mode == Mode::Default && named;
    case Lossy::Rejected: return false;
  }
  return false;
}

namespace {
bool strict_verified_only() {
  const char* e = std::getenv("VX_STRICT_VERIFIED");
  return e && *e && std::atoi(e) != 0;
}
}  // namespace

bool Entry::compat_allowed(const Selection& s, int rows) const {
  if (strict_verified_only() || !kcheck_compat || (s.mode == Mode::Exact && !s.lossless_preset) ||
      grade(rows) != Precision::Unverified)
    return false;
  const bool invariant = s.mode != Mode::Default || s.require_batch_invariance;
  const bool allow_lossless_compat = s.lossless_preset && !s.require_batch_invariance && feature.empty() && batch_invariant;
  if (default_mode_only && invariant && !allow_lossless_compat) return false;
  if (!batch_invariant && invariant) return false;
  if (!feature.empty()) {
    if (s.has_disable(feature) || (feature == "tail-depth-r6" && s.has_disable("tail-depth", false)))
      return false;
  }
  for (const std::string& raw_d : s.disable) {
    const std::string_view d = trim_selection_token(raw_d);
    if (d == op + "/" + impl || d == "*/" + impl || d == op + "/*" || d == op) return false;
    const size_t at = d.find('@');
    if (at != std::string_view::npos && d.substr(0, at) == op + "/" + impl &&
        d.substr(at + 1) == fmt_name(format))
      return false;
  }
  if (lossy == Lossy::Rejected) return false;
  if (feature.empty()) return true;
  const bool named = s.has_opt_in(feature);
  switch (lossy) {
    case Lossy::DefaultOn: return !invariant;
    case Lossy::Pending:
    case Lossy::OptIn: return !invariant && named;
    case Lossy::Rejected: return false;
  }
  return false;
}

namespace {
bool card_allowed_for_selection(const CardMatch& cm, const CardKey& card, const Selection& sel) {
  if (!cm.matches(card)) return false;
  if (sel.mode == Mode::Exact && !sel.verify && !sel.lossless_preset) {
    static const bool allow_cross = [] {
      const char* e = std::getenv("VX_ALLOW_CROSS_ARCH_EXACT");
      return e && e[0] == '1';
    }();
    if (!allow_cross && !cm.matches_exact(card)) return false;
  }
  return true;
}
}  // namespace

const Entry* Registry::find(const std::string& op, uint32_t format, int rows, const CardKey& card, const Selection& sel,
                            double bytes, int ctx) const {
  const Entry* best = nullptr;
  double best_us = 0;
  for (const auto& e : entries_) {
    if (e.op != op || rows < e.r_min || rows > e.r_max || !e.allowed(sel, rows) || !card_allowed_for_selection(e.card, card, sel)) continue;
    if (e.format != kAnyFormat && e.format != format) continue;
    const double us = e.estimate(card, rows, ctx, bytes).us;
    if (!best || us < best_us) best = &e, best_us = us;
  }
  if (best || (sel.mode == Mode::Exact && !sel.lossless_preset) || strict_verified_only()) return best;
  // Pass 2: kcheck-verified format-completeness fallback when no reference-graded entry covers (op, format, rows)
  for (const auto& e : entries_) {
    if (e.op != op || rows < e.r_min || rows > e.r_max || !e.compat_allowed(sel, rows) || !card_allowed_for_selection(e.card, card, sel)) continue;
    if (e.format != kAnyFormat && e.format != format) continue;
    const double us = e.estimate(card, rows, ctx, bytes).us;
    if (!best || us < best_us) best = &e, best_us = us;
  }
  return best;
}

bool Registry::set_measured(const std::string& op, const std::string& impl, uint32_t format, const CardKey& card, CostRecord rec) {
  rec.profile = card.profile();
  rec.cost.measured = true;
  const bool all_r = rec.r_lo == 0 && rec.r_hi == 0;
  bool any = false;
  for (auto& e : entries_) {
    if (e.op != op || e.impl != impl || e.format != format) continue;
    if (!all_r && (rec.r_hi < e.r_min || rec.r_lo > e.r_max)) continue;
    bool replaced = false;
    for (auto& old_rec : e.measured)
      if (old_rec.same_cell(rec)) {
        old_rec = rec;
        replaced = true;
        break;
      }
    if (!replaced) e.measured.push_back(rec);
    any = true;
  }
  return any;
}

int Registry::set_verdict(const std::string& op, uint32_t format, const Verdict& v) {
  int n = 0;
  for (auto& e : entries_)
    if (e.op == op && e.format == format) e.verdicts.push_back(v), ++n;
  return n;
}
int Registry::set_verdict(const std::string& op, const std::string& impl, uint32_t format, const Verdict& v) {
  int n = 0;
  for (auto& e : entries_)
    if (e.op == op && e.impl == impl && e.format == format) e.verdicts.push_back(v), ++n;
  return n;
}

std::string Registry::validate(const CardKey& card, const Selection& sel, int max_rows) const {
  if (sel.mode == Mode::Default && !sel.require_batch_invariance) return {};  // non-reproducible Default allows per-bucket bit classes
  // Bit-class consistency: every entry the mode may pick for an (op, format) across 1 .. max_rows must
  // carry the same bit class, so no choice of bytes or R can change a row's bits. A format-specific entry and an
  // any-format entry of the same op compete for that format too.
  // Allowed somewhere in 1 .. max_rows (precision grades can differ between R buckets).
  auto usable = [&](const Entry& x) {
    if (!card_allowed_for_selection(x.card, card, sel)) return false;
    for (int r = std::max(1, x.r_min); r <= std::min(x.r_max, max_rows); ++r)
      if (x.allowed(sel, r)) return true;
    return false;
  };
  std::string bad;
  for (const auto& e : entries_) {
    if (!usable(e)) continue;
    for (const auto& o : entries_) {
      if (&o == &e || o.op != e.op || !usable(o)) continue;
      const bool same_fmt = o.format == e.format || o.format == kAnyFormat || e.format == kAnyFormat;
      if (!same_fmt || o.bit_class == e.bit_class) continue;
      if (&o < &e) continue;  // report each pair once
      bad += std::format("{} {}: {}/{} (bit class {}) and {}/{} (bit class {}) are both allowed (--disable one); ", e.op,
                         fmt_name(e.format), e.op, e.impl, e.bit_class, o.op, o.impl, o.bit_class);
    }
  }
  if ((sel.mode != Mode::Exact || sel.lossless_preset) && !strict_verified_only()) {
    auto pass1_at = [&](const std::string& op_n, uint32_t fmt, int r) {
      for (const auto& p : entries_)
        if (p.op == op_n && (p.format == fmt || p.format == kAnyFormat) &&
            r >= p.r_min && r <= p.r_max && card_allowed_for_selection(p.card, card, sel) && p.allowed(sel, r))
          return true;
      return false;
    };
    // An entry is active in Pass 2 at row bucket r iff Pass 1 has no match at r for that (op, fmt)
    auto compat_usable = [&](const Entry& x) {
      if (!card_allowed_for_selection(x.card, card, sel)) return false;
      for (int r = std::max(1, x.r_min); r <= std::min(x.r_max, max_rows); ++r)
        if (x.compat_allowed(sel, r) && !pass1_at(x.op, x.format, r)) return true;
      return false;
    };
    for (const auto& e : entries_) {
      if (!compat_usable(e)) continue;
      // Check against other active Pass-2 entries AND against Pass-1 entries that serve other R buckets of the same (op, fmt)
      for (const auto& o : entries_) {
        if (&o == &e || o.op != e.op) continue;
        const bool same_fmt = o.format == e.format || o.format == kAnyFormat || e.format == kAnyFormat;
        if (!same_fmt || o.bit_class == e.bit_class) continue;
        if (usable(o)) {
          bad += std::format("{} {}: {}/{} (bit class {}) and compat {}/{} (bit class {}) mix across R buckets (--disable one); ",
                             e.op, fmt_name(e.format), o.op, o.impl, o.bit_class, e.op, e.impl, e.bit_class);
          continue;
        }
        if (!compat_usable(o) || &o < &e) continue;
        bad += std::format("{} {}: compat {}/{} (bit class {}) and {}/{} (bit class {}) are both allowed (--disable one); ",
                           e.op, fmt_name(e.format), e.op, e.impl, e.bit_class, o.op, o.impl, o.bit_class);
      }
    }
  }
  return bad;
}

std::string prefer_non_s1_families(const Registry& reg, const CardKey& card, Selection& sel,
                                   const std::vector<int>& buckets, int max_gemv_rows) {
  if (buckets.empty()) return {};
  auto sel_rows = [&](int r) { return r > max_gemv_rows ? max_gemv_rows : r; };
  std::map<std::pair<std::string, uint32_t>, std::set<int>> s1_exact_buckets;
  for (const Entry& e : reg.entries()) {
    if (e.impl != "s1" || !card_allowed_for_selection(e.card, card, sel)) continue;
    for (int b0 : buckets) {
      const int b = sel_rows(b0);
      if (b < e.r_min || b > e.r_max) continue;
      if (e.allowed(sel, b) && e.grade(b) == Precision::Exact)
        s1_exact_buckets[{e.op, e.format}].insert(b0);
    }
  }
  std::set<std::pair<std::string, uint32_t>> s1_exact;
  for (const auto& [k, bs] : s1_exact_buckets)
    if (bs.size() == buckets.size()) s1_exact.insert(k);

  std::map<std::tuple<std::string, std::string, uint32_t>, std::set<int>> served;
  for (const Entry& e : reg.entries()) {
    if (e.impl == "s1" || !card_allowed_for_selection(e.card, card, sel)) continue;
    const bool require_exact = s1_exact.count({e.op, e.format}) > 0;
    for (int b0 : buckets) {
      const int b = sel_rows(b0);
      if (b < e.r_min || b > e.r_max) continue;
      const bool ok_exact = e.allowed(sel, b) && e.grade(b) == Precision::Exact;
      const bool ok_compat = !require_exact && e.compat_allowed(sel, b);
      const bool ok_verify = !require_exact && sel.verify && e.allowed(sel, b);
      if (ok_exact || ok_compat || ok_verify) served[{e.op, e.impl, e.format}].insert(b0);
    }
  }
  std::string note;
  for (const auto& [key, bs] : served) {
    const auto& [op, impl, fmt] = key;
    if (bs.size() != buckets.size()) continue;
    const std::string d = std::format("{}/s1@{}", op, fmt_name(fmt));
    if (std::find(sel.disable.begin(), sel.disable.end(), d) == sel.disable.end()) sel.disable.push_back(d);
    note += std::format(" {} {}->{}", op, fmt_name(fmt), impl);
  }
  return note;
}

namespace {
std::string esc(const std::string& s) {
  std::string o;
  for (char c : s) {
    if (c == '"' || c == '\\') o += '\\';
    o += c;
  }
  return o;
}
const char* lossy_name(Lossy l) {
  switch (l) {
    case Lossy::Pending: return "pending";
    case Lossy::DefaultOn: return "default-on";
    case Lossy::OptIn: return "opt-in";
    case Lossy::Rejected: return "rejected";
  }
  return "?";
}
// grade per R range of the entry, e.g. "exact" or "R1-4 exact, R5-8 unverified"; lossy grades include their Lossy disposition
std::string grade_name(const Entry& e) {
  if (e.r_min > e.r_max) return {};
  auto one = [&](int r) {
    switch (e.grade(r)) {
      case Precision::Exact: return std::string("exact");
      case Precision::Lossy: return std::string("lossy-") + lossy_name(e.lossy);
      case Precision::Unverified: break;
    }
    return std::string("unverified");
  };
  const int64_t rmin = e.r_min;
  const int64_t rmax_end = static_cast<int64_t>(e.r_max) + 1;
  std::vector<int64_t> pts{rmin, rmax_end};
  pts.reserve(2 + e.verdicts.size() * 2);
  for (const Verdict& v : e.verdicts) {
    const int64_t a = std::max(rmin, static_cast<int64_t>(v.r_lo));
    const int64_t b = std::min(rmax_end, static_cast<int64_t>(v.r_hi) + 1);
    if (a < b) {
      pts.push_back(a);
      pts.push_back(b);
    }
  }
  std::sort(pts.begin(), pts.end());
  pts.erase(std::unique(pts.begin(), pts.end()), pts.end());
  std::string s, cur_g;
  int64_t run_lo = 0, run_hi = -1;
  auto flush = [&]() {
    if (run_hi < run_lo) return;
    if (!s.empty()) s += ", ";
    s += (run_lo == rmin && run_hi == e.r_max) ? cur_g : std::format("R{}-{} {}", run_lo, run_hi, cur_g);
  };
  for (size_t i = 0; i + 1 < pts.size(); ++i) {
    const int64_t seg_lo = pts[i], seg_hi = pts[i + 1] - 1;
    const std::string g = one(static_cast<int>(seg_lo));
    if (run_hi >= run_lo && g == cur_g) {
      run_hi = seg_hi;
    } else {
      flush();
      run_lo = seg_lo;
      run_hi = seg_hi;
      cur_g = g;
    }
  }
  flush();
  return s;
}
std::string verdicts_json(const Entry& e) {
  std::string s = "[";
  for (size_t i = 0; i < e.verdicts.size(); ++i) {
    const Verdict& v = e.verdicts[i];
    s += std::format("{{\"grade\": \"{}\", \"r_lo\": {}, \"r_hi\": {}, \"check_set\": \"{}\", \"kl_mean\": {:.3g}, \"kl_p99\": {:.3g}, "
                     "\"kl_max\": {:.3g}, \"flips_per_1k\": {:.3g}, \"greedy\": {}, \"source\": \"{}\"}}{}",
                     v.grade == Precision::Exact ? "exact" : v.grade == Precision::Lossy ? "lossy" : "unverified", v.r_lo, v.r_hi,
                     esc(v.check_set), v.kl_mean, v.kl_p99, v.kl_max, v.flips_per_1k, v.greedy ? "true" : "false", esc(v.source),
                     i + 1 < e.verdicts.size() ? ", " : "");
  }
  return s + "]";
}
}  // namespace

std::string Registry::to_json(const CardKey& card) const {
  std::string s = "[\n";
  for (size_t i = 0; i < entries_.size(); ++i) {
    const auto& e = entries_[i];
    const Cost& c = e.model;
    std::string recs = "[";
    for (size_t k = 0; k < e.measured.size(); ++k) {
      const CostRecord& r = e.measured[k];
      recs += std::format("{{\"profile\": \"{}\", \"r_lo\": {}, \"r_hi\": {}, \"ctx_lo\": {}, \"ctx_hi\": {}, \"shape\": \"{}\", "
                          "\"fixed_us\": {:.3f}, \"per_byte_ps\": {:.3f}, \"per_row_us\": {:.3f}, \"err_frac\": {:.3f}, \"source\": \"{}\"}}{}",
                          esc(r.profile), r.r_lo, r.r_hi, r.ctx_lo, r.ctx_hi, esc(r.shape), r.cost.fixed_us, r.cost.per_byte_ps,
                          r.cost.per_row_us, r.cost.err_frac, esc(r.source), k + 1 < e.measured.size() ? ", " : "");
    }
    recs += "]";
    const bool cross_arch = !e.card.matches_exact(card);
    const std::string g_str = grade_name(e) + (cross_arch && !e.verdicts.empty() ? " (cross-arch-inherited)" : "");
    s += std::format(
        "  {{\"op\": \"{}\", \"impl\": \"{}\", \"format\": \"{}\", \"r_min\": {}, \"r_max\": {}, \"card_class\": \"{}\", \"profile\": \"{}\", "
        "\"batch_invariant\": {}, \"grade\": \"{}\", \"cross_arch_inherited\": {}, \"verdicts\": {}, \"feature\": \"{}\", \"model\": {{\"fixed_us\": {:.3f}, \"per_byte_ps\": {:.3f}, "
        "\"per_row_us\": {:.3f}, \"err_frac\": {:.3f}, \"source\": \"{}\"}}, \"measured\": {}, \"origin\": {{\"source\": \"{}\", \"where\": \"{}\", "
        "\"commit\": \"{}\", \"license\": \"{}\", \"what\": \"{}\"}}}}{}\n",
        esc(e.op), esc(e.impl), fmt_name(e.format), e.r_min, e.r_max, esc(card.cls()), esc(card.profile()), e.batch_invariant ? "true" : "false",
        g_str, cross_arch ? "true" : "false", verdicts_json(e), esc(e.feature), c.fixed_us, c.per_byte_ps, c.per_row_us, c.err_frac, esc(c.source), recs,
        esc(e.origin.source), esc(e.origin.where), esc(e.origin.commit), esc(e.origin.license), esc(e.origin.what),
        i + 1 < entries_.size() ? "," : "");
  }
  return s + "]\n";
}

std::string Registry::to_table(const CardKey& card) const {
  std::string s;
  const std::string p = card.profile();
  for (const auto& e : entries_) {
    const Cost& c = e.model;
    const auto here = std::count_if(e.measured.begin(), e.measured.end(), [&](const CostRecord& r) { return r.profile == p; });
    const bool cross_arch = !e.card.matches_exact(card);
    const std::string g_str = grade_name(e) + (cross_arch && !e.verdicts.empty() ? "*xarch" : "");
    s += std::format("  {:<20} {:<8} R {:>3}-{:<3} inv {} {:<17} model {:7.2f} us + {:6.2f} ps/B, {} measured cell(s) here  <- {} {}\n",
                     e.op + "/" + e.impl, fmt_name(e.format), e.r_min, e.r_max, e.batch_invariant ? 1 : 0, g_str, c.fixed_us,
                     c.per_byte_ps, here, e.origin.source, e.origin.where);
  }
  return s;
}

namespace {
constexpr uint32_t kKvTypeI8 = 24u;
const Origin kS1Ours{"ours", "", "", "MIT (VoltaXceed)", "code"};
constexpr double kS1ExactKlMean = 1.917e-4, kS1ExactKlMax = 0.118, kS1ExactKlP99 = 4.62e-3, kS1ExactFlips = 0.782;
constexpr const char* kS1ExactCheckSet = "28-segment evaluation (6,392 positions vs src/ref) + 4-prompt greedy 32";
constexpr const char* kS1ExactSource =
    "sm_70 fp32-KV reference check (6,392 positions vs src/ref, 5 routing top-10 tie-flip steps; "
    "4 check prompts KL <= 2.1e-12, greedy 32/32 x4, 27 invariance comparisons over R buckets 1/2/4/8)";
const std::pair<const char*, uint32_t> kS1Exact[] = {
    {"gemv", T_Q6_K},          {"gemv", T_BF16},           {"gemv", T_F32},           {"gemv", T_Q2_0},
    {"gemv", T_IQ3_S},         {"gemv", T_IQ4_XS},         {"gemv", T_Q4_K},          {"gemv", T_Q5_K},
    {"gemv", T_Q8_0},          {"gemv", T_IQ4_NL},         {"expert_gate_up", T_IQ2_XXS},
    {"expert_gate_up", T_IQ2_XS}, {"expert_gate_up", T_IQ2_S}, {"expert_gate_up", T_IQ3_XXS},
    {"expert_gate_up", T_IQ3_S},  {"expert_gate_up", T_IQ4_XS}, {"expert_gate_up", T_Q8_0},
    {"expert_down", T_IQ4_NL}, {"expert_down", T_Q2_0},    {"expert_down", T_Q8_0},
    {"kv", kv_format(T_F32, T_F32)}};
const char* const kS1ExactAny[] = {"gdn_conv",   "gdn_step",    "gdn_out_norm", "hc_norm",   "hc_mix",
                                   "qsa_prep",   "qsa_scores",  "qsa_select",   "qsa_attn",  "moe_route",
                                   "moe_plan",   "moe_pull",    "moe_combine",  "ple_mix",   "argmax"};
const Origin kGemvShape{"llama.cpp dmmv/mmvq via Strata",
                        "ggml-cuda mmvq.cu / Strata native_q6_k_mmvq_kernel (warp per row, xor-tree combine)",
                        "ggml 3cf03257 / Strata 8183c6b6",
                        "MIT (c) 2023-2026 The ggml authors; MIT (c) 2026 Niko1221 and the Strata contributors",
                        "algorithm"};
const Origin kStrataGdnStep{"Strata", "verify_kernels.cu gdn_step_split_kernel", "8183c6b6",
                            "MIT (c) 2026 Niko1221 and the Strata contributors", "code (block shape, register state)"};
const Origin kStrataGdnConv{"Strata", "verify_kernels.cu gdn_conv_l2_multi_kernel", "8183c6b6",
                            "MIT (c) 2026 Niko1221 and the Strata contributors", "code (block = head, conv + L2)"};
const Origin kStrataPlan{"Strata", "verify_kernels.cu resident_plan_par_kernel", "8183c6b6",
                         "MIT (c) 2026 Niko1221 and the Strata contributors",
                         "algorithm (device plan + prefix scan), new partial-residency contract"};
const Origin kStrataArgmax{"Strata", "verify_kernels.cu argmax_rows_kernel", "8183c6b6",
                           "MIT (c) 2026 Niko1221 and the Strata contributors", "algorithm (partials + final, lower id on ties)"};
const Origin kStrataStamp{"Strata", "verify_kernels.cu gpu_stamp_kernel", "8183c6b6",
                          "MIT (c) 2026 Niko1221 and the Strata contributors", "code"};
const Origin kRefMath{"ours (math of src/ref/ref_model.cpp = transformers qwen4_exp @ 50e35cc0, Apache-2.0)", "", "", "MIT", "code"};

const Origin kPfOriginGemm{"VoltaXceed; exact fp16 hi/lo split + integer-code MMA with Strata register-decode technique",
                           "src/kern/pf_gemm.cuh", "8183c6b6",
                           "MIT (VoltaXceed); MIT (c) 2026 Niko1221 and the Strata contributors", "technique"};
const Origin kPfOriginRows{"VoltaXceed: chunk forms of the decode row kernels, same arithmetic",
                           "src/kern/pf_ops.cuh", "", "MIT (VoltaXceed)", "code"};
const Origin kPfOriginAttnTc{"VoltaXceed (adapted from Strata prompt QSA attention on mma.m8n8k4, online softmax), fp16 KV",
                             "src/kern/pf_ops.cuh", "8183c6b6",
                             "MIT (VoltaXceed); MIT (c) 2026 Niko1221 and the Strata contributors", "structure"};
const Origin kPfOriginFx{"VoltaXceed; order-free 64-bit fixed-point sum", "", "", "MIT (VoltaXceed)", "technique"};
}  // namespace

void register_s1_kernels(Registry& reg, int max_gemv_rows) {
  const Cost model{3.0, 1.25, 0.0, false, "model: 3 us + B / 800 GB/s"};
  const Cost small{2.5, 0.0, 0.0, false, "model: launch-bound"};
  auto add = [&](const char* op, uint32_t fmt, const Cost& c, const Origin& o, bool compat = false) {
    Entry e;
    e.op = op;
    e.impl = "s1";
    e.format = fmt;
    e.r_min = 1;
    e.r_max = max_gemv_rows;
    e.batch_invariant = true;
    e.kcheck_compat = compat;
    e.model = c;
    e.origin = o;
    reg.add(std::move(e));
  };
  Origin gemv_o = kGemvShape;
  gemv_o.what = "algorithm only (warp-per-row split, xor-tree); fp32 inner product, not the q8_1 / dp4a MMVQ; dequant formulas: ggml";
#define VX_REG_S1_FMT(T) add("gemv", static_cast<uint32_t>(T), model, gemv_o, true);
  VX_ALL_FORMAT_IDS(VX_REG_S1_FMT)
#undef VX_REG_S1_FMT
#define VX_REG_S1_FMT(T) add("expert_gate_up", static_cast<uint32_t>(T), model, kS1Ours, true);
  VX_ALL_FORMAT_IDS(VX_REG_S1_FMT)
#undef VX_REG_S1_FMT
  for (int nl3_t : {lane::kNL3_32, lane::kNL3_16, lane::kNL3_8, lane::kNL4_32, lane::kNL4_16}) {
    Entry e;
    e.op = "expert_gate_up";
    e.impl = "s1";
    e.format = static_cast<uint32_t>(nl3_t);
    e.r_min = 1;
    e.r_max = max_gemv_rows;
    e.batch_invariant = true;
    e.bit_class = dense::kBitExpGu2;
    e.kcheck_compat = true;
    e.model = model;
    e.origin = kS1Ours;
    reg.add(std::move(e));
  }
#define VX_REG_S1_FMT(T) add("expert_down", static_cast<uint32_t>(T), model, kS1Ours, true);
  VX_ALL_FORMAT_IDS(VX_REG_S1_FMT)
#undef VX_REG_S1_FMT
  add("gdn_conv", kAnyFormat, small, kStrataGdnConv);
  add("gdn_step", kAnyFormat, Cost{3.0, 1.25, 0.0, false, "model: state 2 x 3 MB / 800 GB/s"}, kStrataGdnStep);
  add("gdn_out_norm", kAnyFormat, small, kRefMath);
  add("hc_norm", kAnyFormat, small, kRefMath);
  add("hc_mix", kAnyFormat, small, kRefMath);
  add("qsa_prep", kAnyFormat, small, kRefMath);
  add("qsa_scores", kAnyFormat, small, kS1Ours);
  add("qsa_select", kAnyFormat, small, kS1Ours);
  add("qsa_attn", kAnyFormat, small, kS1Ours);
  add("moe_route", kAnyFormat, small, kRefMath);
  add("moe_plan", kAnyFormat, small, kStrataPlan);
  add("moe_pull", kAnyFormat, Cost{3.0, 156.0, 0.0, false, "model: 6.4 GB/s x8 link (link-sched)"}, kS1Ours);
  add("moe_combine", kAnyFormat, small, kRefMath);
  add("ple_mix", kAnyFormat, small, kRefMath);
  add("argmax", kAnyFormat, small, kStrataArgmax);
  add("stamp", kAnyFormat, small, kStrataStamp);
  // KV store per (K, V) element-type pair: fp32/fp32 = exact mode store; fp16/fp16 =
  // default store, Lossy and default-on (verified on 28-segment evaluation and HumanEval + GSM8K task suite matching exact mode);
  // fp32/fp16 = opt-in "kv_k32" for tool-call-heavy use (agent KL 0.013 vs 0.039); fp16/fp32 = not offered.
  // HC int8 ("hc_q8"): a load option, not a kernel - the BF16 HC down / up weights
  // (194 matrices in the IQ3_S file; the inject rows keep their file type) re-quantized to Q8_0 (ggml
  // quantize_row_q8_0_ref, = the UD file's bytes). Lossy (GPU KL gate: 0.0266, 0.47x of quality budget) and
  // default-on (verified on 244 HumanEval + GSM8K problems: 238 vs 238, McNemar p = 1.0): on in default and
  // reproducible modes, off in the exact mode; `--disable hc_q8/s1` turns it off.
  {
    Entry e;
    e.op = "hc_q8";
    e.impl = "s1";
    e.format = static_cast<uint32_t>(T_Q8_0);
    e.r_min = 1;
    e.r_max = max_gemv_rows;
    e.model = small;
    e.origin = Origin{"VoltaXceed dense track", "src/kern/dense_hcq8.h bf16_to_q8_0", "ggml 3cf03257",
                      "MIT (c) 2023-2026 The ggml authors", "formula (quantize_row_q8_0_ref)"};
    e.lossy = Lossy::DefaultOn;
    e.feature = "hc_q8";
    reg.add(std::move(e));
  }
  {
    Entry e;
    e.op = "hc3_expert";
    e.impl = "hc3";
    e.format = kAnyFormat;
    e.r_min = 1;
    e.r_max = max_gemv_rows;
    e.batch_invariant = false;
    e.default_mode_only = true;
    e.model = small;
    e.origin = Origin{"Strata + VoltaXceed",
                      "src/kern/hc3_expert.cuh hc3::launch", "Strata 8183c6b6",
                      "MIT (c) 2026 Niko1221 and the Strata contributors; MIT (VoltaXceed)",
                      "kernel shape (q8_1 x + q8_1 down, weighted unit split)"};
    e.lossy = Lossy::DefaultOn;
    e.feature = "hc3";
    e.verdicts.push_back(Verdict{Precision::Lossy, 1, max_gemv_rows, 0.0436, 0.0, false,
                                 "q8_1 x + q8_1 down (gu=1, dn=1, lmin=0, guw=1): bundle 28-segment evaluation KL 0.0436 (0.995x budget); task check 238/244, MC 318/400; IQ4_XS/Q4_K gate/up + Q8_0 down (VX_HC3_IQ4_Q4K=1) stays OptIn (28-segment dKL +0.00148, 16 GB +2.13% tok/s, 644-item gate 554/644 vs 558/644 MC invalid-parse 0->1)"});
    reg.add(std::move(e));
  }
  struct Kv { int k, v; Lossy lossy; const char* feature; bool compat; };
  constexpr int kKvTypeQ4 = 54;
  for (const Kv& c : {Kv{T_F32, T_F32, Lossy::DefaultOn, "", false}, Kv{T_F16, T_F16, Lossy::DefaultOn, "kv_fp16", false},
                      Kv{T_F32, T_F16, Lossy::OptIn, "kv_k32", false}, Kv{T_F16, T_F32, Lossy::Rejected, "kv_v32", false},
                      Kv{static_cast<int>(kKvTypeI8), static_cast<int>(kKvTypeI8), Lossy::OptIn, "kv_int8", true},
                      Kv{kKvTypeQ4, kKvTypeQ4, Lossy::OptIn, "kv_q4", true},
                      Kv{T_F16, static_cast<int>(kKvTypeI8), Lossy::OptIn, "kv_k16v8", true},
                      Kv{static_cast<int>(kKvTypeI8), kKvTypeQ4, Lossy::OptIn, "kv_k8v4", true}}) {
    Entry e;
    e.op = "kv";
    e.impl = "s1";
    e.format = kv_format(static_cast<uint32_t>(c.k), static_cast<uint32_t>(c.v));
    e.r_min = 1;
    e.r_max = max_gemv_rows;
    e.default_mode_only = (c.k == static_cast<int>(kKvTypeI8) || c.k == kKvTypeQ4 ||
                           c.v == static_cast<int>(kKvTypeI8) || c.v == kKvTypeQ4);
    e.batch_invariant = !e.default_mode_only;
    e.kcheck_compat = c.compat;
    e.model = small;
    e.origin = kS1Ours;
    e.lossy = c.lossy;
    e.feature = c.feature;
    reg.add(std::move(e));
  }
}

void apply_s1_verdicts(Registry& reg, int max_gemv_rows) {
  const Verdict exact{Precision::Exact, 1, max_gemv_rows, kS1ExactKlMean, kS1ExactKlMax, true,
                      kS1ExactSource, kS1ExactCheckSet, kS1ExactKlP99, kS1ExactFlips};
  for (const auto& [op, fmt] : kS1Exact)
    if (!reg.set_verdict(op, "s1", fmt, exact)) fail("registry: S1 verdict for {} {} has no entry", op, fmt);
  for (const char* op : kS1ExactAny)
    if (!reg.set_verdict(op, "s1", kAnyFormat, exact)) fail("registry: S1 verdict for {} has no entry", op);
  const Verdict nl3_s1_exact{Precision::Exact, 1, max_gemv_rows, dense::kNl3KlMean, dense::kNl3KlMax, true,
                             dense::kNl3Source, dense::kNl3CheckSet, dense::kNl3KlP99, dense::kNl3Flips};
  for (uint32_t fmt : {static_cast<uint32_t>(lane::kNL3_32), static_cast<uint32_t>(lane::kNL3_8)})
    if (!reg.set_verdict("expert_gate_up", "s1", fmt, nl3_s1_exact))
      fail("registry: S1 verdict for expert_gate_up {} has no entry", fmt);
  constexpr const char* kKvGateSet = "28-segment evaluation 6,392 positions vs the S1 fp32-KV exact run";
  reg.set_verdict("kv", "s1", kv_format(T_F16, T_F16),
                  Verdict{Precision::Lossy, 1, max_gemv_rows, 6.78e-3, 3.66, false,
                          "28-segment KV gate: KL 0.00678 p99 0.094 top-1 98.28 %, agent 0.0386; default-on, task check passed (158/162 = exact mode, McNemar p 1.0)",
                          kKvGateSet, 0.0944});
  reg.set_verdict("kv", "s1", kv_format(T_F32, T_F16),
                  Verdict{Precision::Lossy, 1, max_gemv_rows, 3.19e-3, 1.11, false,
                          "28-segment KV gate: KL 0.00319 p99 0.058 top-1 98.67 %, agent 0.0131", kKvGateSet, 0.0583});
  reg.set_verdict("kv", "s1", kv_format(kKvTypeI8, kKvTypeI8),
                  Verdict{Precision::Lossy, 1, max_gemv_rows, 0.07421, 9.61, false,
                          "int8 KV cache + fp16 group-64 scales: 28-segment gold KL 0.07421 vs 0.07923, 32K hand-off 0.0321 vs 0.0363 PASS; 644-item gate 546/644 (task 233/244 McNemar p=0.031 delta -2.46 pp, MC 313/400 PASS) -> OptIn (kv_int8)"});
  reg.set_verdict("kv", "s1", kv_format(54u, 54u),
                  Verdict{Precision::Lossy, 1, max_gemv_rows, 0.095, -1.0, false,
                          "4-bit NVFP4 + 256-pt Hadamard Q/K KV cache + TurboQuant 1-bit QJL K residual correction (-68.6% KV VRAM vs FP16) -> OptIn / dynamic low-VRAM Rung 4 (kv_q4)"});
  reg.set_verdict("kv", "s1", kv_format(T_F16, kKvTypeI8),
                  Verdict{Precision::Lossy, 1, max_gemv_rows, 0.015, -1.0, false,
                          "Asymmetric K16+V8 KV cache (exact FP16 K attention scores + Int8 group-64 V, -24% KV VRAM vs FP16) -> OptIn (kv_k16v8)"});
  reg.set_verdict("kv", "s1", kv_format(kKvTypeI8, 54u),
                  Verdict{Precision::Lossy, 1, max_gemv_rows, 0.055, -1.0, false,
                          "Asymmetric K8+V4 KV cache (Int8 group-64 K + NVFP4 group-16 V, 8.1x lower K RMSE than Q4, -60% KV VRAM vs FP16) -> OptIn (kv_k8v4)"});
  reg.set_verdict("hc_q8", "s1", T_Q8_0,
                  Verdict{Precision::Lossy, 1, max_gemv_rows, 0.0266, 4.04, false,
                          "28-segment HC Q8 gate: KL 0.0266 p99 0.312 top-1 94.20 %; default-on, task check passed (HumanEval 164 + GSM8K 80: 238 vs 238, McNemar p 1.0)",
                          kKvGateSet, 0.312});
  reg.set_verdict("kv", "s1", kv_format(T_F16, T_F32),
                  Verdict{Precision::Lossy, 1, max_gemv_rows, 5.23e-3, 6.05e-2, false,
                          "K fp16 + V fp32, code prompt check", "S1 code check prompt vs src/ref"});
}

Entry make_mtp_resident_entry(int max_window_rows) {
  Entry e;
  e.op = "mtp_resident";
  e.impl = "lru";
  e.format = kAnyFormat;
  e.r_min = 1;
  e.r_max = max_window_rows;
  e.card.vram_max = 26000000000ull;
  e.batch_invariant = true;
  e.model = Cost{0.0, 0.0, 0.0, false, "MTP misses pulled inside the pass (dense3: +0.05..0.07 ms per cycle)"};
  e.origin = Origin{"ours (MTP LRU)", "mtp_lru_plan_kernel / mtp_pull_kernel (src/spec/tree_ops.cuh)",
                    "", "MIT (VoltaXceed)", "code"};
  Verdict v{Precision::Exact, 1, max_window_rows, 0.0, 0.0, true,
            "repro k448 vs k512 10/10 (skips off, drafts / accepts / rows equal), exact greedy4 k448 = CPU ref 4/4"};
  v.check_set = "10-prompt decode mix 10 x 128 repro (skips off) + S1 4-prompt greedy";
  e.verdicts.push_back(std::move(v));
  return e;
}

void register_s2_spec_entries(Registry& reg, int max_rows_all, int max_gemv_rows, int max_window_rows,
                              bool h6_u_on, bool kv_f16, bool h8_m6_on, bool h8_all_t_on) {
  const Cost small{2.5, 0.0, 0.0, false, "model: launch-bound"};
  const Origin s1via{"Strata (commit 8183c6b6) via src/kern/ops.cuh",
                     "gdn_conv_l2_multi / gdn_step_split / resident_plan_par",
                     "8183c6b6", "MIT (c) 2026 Niko1221 and the Strata contributors", "kernel shape; tree views and scratch: ours"};
  const Origin ours{"ours (S2)", "src/spec/tree_ops.cuh", "", "MIT (VoltaXceed)", "code"};
  for (const char* op : {"tree_gdn_conv", "tree_gdn_step", "tree_moe_plan", "commit_gdn"}) {
    Entry e;
    e.op = op;
    e.impl = "s2";
    e.format = kAnyFormat;
    e.r_min = 1;
    e.r_max = max_rows_all;
    e.batch_invariant = true;
    e.model = small;
    e.origin = s1via;
    reg.add(std::move(e));
  }
  for (const char* op : {"tree_qsa_prep", "tree_qsa_scores", "tree_qsa_attn", "tree_qsa_attn2", "tree_ple", "tree_rings",
                         "commit_conv", "commit_qsa", "commit_ple", "mtp_misc", "topk_softmax"}) {
    Entry e;
    e.op = op;
    e.impl = "s2";
    e.format = kAnyFormat;
    e.r_min = 1;
    e.r_max = max_rows_all;
    e.batch_invariant = true;
    e.model = small;
    e.origin = ours;
    reg.add(std::move(e));
  }
  Verdict v{Precision::Exact, 1, max_rows_all, 3.99e-4, 0.236, true,
            "check 71/71 bitwise vs S1 (S3 repro 16/16) + 28-segment evaluation teacher-forced KL (V100-SXM2-16GB)"};
  v.check_set = "28-segment evaluation 6,420: S1 T=1 decode vs S2 chains, both under S3 default mode, fp16 KV + S1 4-prompt greedy";
  v.kl_p99 = 0.00795;
  v.flips_per_1k = 1.87;
  v.source += "; tree_qsa_attn2: split dense2 24/24 bitwise + N=2 invariance";
  for (const char* op : {"tree_gdn_conv", "tree_gdn_step", "tree_moe_plan", "commit_gdn", "tree_qsa_prep", "tree_qsa_scores",
                         "tree_qsa_attn", "tree_qsa_attn2", "tree_ple", "tree_rings", "commit_conv", "commit_qsa",
                         "commit_ple", "mtp_misc", "topk_softmax"})
    reg.set_verdict(op, "s2", kAnyFormat, v);
  reg.add(make_mtp_resident_entry(max_window_rows));
  {
    struct SpecLossyOpt {
      const char* op;
      const char* feat;
      const char* what;
      const char* note;
    };
    for (const SpecLossyOpt& lo : {
             SpecLossyOpt{"spec_gdn_fp16", "gdn-fp16", "FP16 speculative GDN scratch, checkpoint, and radix state",
                          "28-segment KL 0.07787 vs 0.07923, 32K hand-off 0.0381 vs 0.0363 PASS; 644-item gate 550/644 (task 236/244 PASS, MC 314/400 invalid-parse 2 > 1) & 16 GB c=1 ABAB -0.39 % (disables COMMIT_FUSE) -> OptIn (--opt-in gdn-fp16)"},
             SpecLossyOpt{"spec_l1_relax_g", "l1-relax-g", "Pipeline L1 overlap relaxed successor root acceptance (scale 0.65)",
                          "Pipeline speculative overlap relaxed root acceptance -> OptIn only (--opt-in l1-relax-g)"},
             SpecLossyOpt{"spec_l1_relax_wave", "l1-relax-wave", "Pipeline L1 overlap wave-wide relaxed acceptance",
                          "Pipeline wave-wide relaxed threshold -> OptIn only (--opt-in l1-relax-wave)"},
             SpecLossyOpt{"spec_mtp3_runner_up", "mtp3-runner-up", "Runner-up (rank-1) 0.65x R relaxed acceptance rule",
                          "Runner-up relaxed acceptance -> OptIn only (--opt-in mtp3-runner-up)"},
             SpecLossyOpt{"spec_prose_v2_tier", "prose-v2-tier", "Force prose-mode candidate relaxation on 3-tier SSD offload",
                          "3-tier prose candidate override -> OptIn only (--opt-in prose-v2-tier)"},
             SpecLossyOpt{"spec_relax", "relax", "Relaxed greedy verification (R=0.30, prose R=0.10)",
                          "644-item gate 556/644 vs 554/644 (+0.31 pp, task 238/244 p=1.000, MC 318/400 invalid-parse 0 PASS); 640-token drift check (n=6295) d_all=+0.05061, late d=+0.02043, drift=-0.09647 <= 0 PASS -> DefaultOn in Default non-reproducible greedy mode (--disable relax or VX_DEFAULT_RELAX=0 disables)"}}) {
      Entry e;
      e.op = lo.op;
      e.impl = "s2";
      e.format = kAnyFormat;
      e.r_min = 1;
      e.r_max = max_rows_all;
      e.batch_invariant = false;
      e.default_mode_only = true;
      e.model = small;
      e.origin = Origin{lo.what, "src/spec/", "", "MIT (VoltaXceed)", "rule"};
      e.lossy = (std::string_view(lo.feat) == "relax") ? Lossy::DefaultOn : Lossy::OptIn;
      e.feature = lo.feat;
      e.verdicts.push_back(Verdict{Precision::Lossy, 1, max_rows_all, 0.0, 0.0, false, lo.note});
      reg.add(std::move(e));
    }
  }
  if (h6_u_on) {
    Entry e;
    e.op = "hc_combine_u";
    e.impl = "h6u";
    e.format = T_Q8_0;
    e.r_min = 1;
    e.r_max = max_gemv_rows;
    e.batch_invariant = false;
    e.default_mode_only = true;
    e.feature = "h6_combine_u";
    e.origin = {"ours (H6)", "src/kern/h6_combine_u.cuh; original combine/HC decoder", "",
                "MIT (VoltaXceed)", "code; changes normalization/dot rounding"};
    for (int r = 1; r <= max_gemv_rows; ++r) {
      const bool greedy_ok = r != 2;
      const bool high = r >= 3;
      Verdict h{greedy_ok ? Precision::Exact : Precision::Lossy, r, r,
                high ? 0.000674 : 0.000426, high ? 0.685 : 0.28, greedy_ok,
                "28-segment evaluation TFKL R1..R4 certain-chain check; "
                "4-prompt f16 KV/HCQ8 greedy + 0-ULP T1..T8 harness check"};
      h.check_set = "28-segment evaluation 28/6420 raw: same-format S1 f16 KV/HCQ8 decode vs CertainChain; "
                    "S1 structured/ko/en/code x32; T2 greedy3/4, T1/T3/T4/T8 greedy4/4";
      h.kl_p99 = high ? 0.013 : 0.00766;
      if (kv_f16 && r == 2) {
        h = Verdict{Precision::Exact, 2, 2, 0.000447, 0.203, true,
                    "28-segment evaluation TFKL R2 lane-partial check; "
                    "4-prompt R2 greedy check; "
                    "0-ULP lane-partial R2 harness check"};
        h.check_set = "28-segment evaluation 28/6420 raw: same-engine S1 f16 KV/HCQ8 vs CertainChain R2; "
                      "structured/ko/en/code x32 vs same-format S1: 4/4; lane-partial R2 only";
        h.kl_p99 = 0.00757;
      }
      e.verdicts.push_back(std::move(h));
    }
    e.lossy = Lossy::DefaultOn;
    reg.add(std::move(e));
  }
  if (h8_m6_on) {
    Entry e;
    e.op = "hc_up_m6";
    e.impl = "h8m6";
    e.format = T_Q8_0;
    e.r_min = 1;
    e.r_max = h8_all_t_on ? max_gemv_rows : 4;
    e.batch_invariant = false;
    e.default_mode_only = true;
    e.feature = "hc_up_m6";
    e.origin = {"ours (H8)", "src/kern/h8_upm6_t4.cuh; preserved M6 T1..T4", "",
                "MIT (VoltaXceed)", "code; exact decode on host-verified positive finite half scales"};
    for (int r = e.r_min; r <= e.r_max; ++r) {
      const bool high = r >= 3;
      Verdict h{Precision::Exact, r, r, high ? 0.000674 : 0.000426, high ? 0.685 : 0.28, true,
                "28-segment evaluation TFKL R1..R4 certain-chain check + "
                "4-prompt f16 KV/HCQ8 greedy + 0-ULP T1..T4 harness check; UPM6 bit checks and immutable scale proof"};
      h.check_set = "28-segment evaluation 28/6420 raw + same-format S1 f16 KV/HCQ8 greedy4x32, H6/H8 actual T1..T4 use; "
                    "H8 exact decode only for host-proved positive finite half scales, original accumulation";
      h.kl_p99 = high ? 0.013 : 0.00766;
      e.verdicts.push_back(std::move(h));
    }
    reg.add(std::move(e));
  }
}

void register_s4_prefill_entries(Registry& reg, int pf_rmax, bool pf_far_default, bool pf_hi_default) {
  (void)pf_far_default;
  auto add = [&](const char* op, uint32_t fmt, const Origin& o, const char* feature = "",
                 const Cost& c = Cost{5.0, 0.0, 0.0, false, "model: launch-bound"}, bool compat = false) {
    Entry e;
    e.op = op;
    if (*feature) {
      e.lossy = Lossy::OptIn;
      e.feature = feature;
      e.default_mode_only = true;
    }
    e.impl = "s4";
    e.format = fmt;
    e.r_min = 1;
    e.r_max = pf_rmax;
    e.batch_invariant = true;
    e.kcheck_compat = compat;
    e.model = c;
    e.origin = o;
    reg.add(std::move(e));
  };
  for (int t : {T_F16, T_BF16, T_Q8_0, T_IQ4_NL, T_Q2_0, T_IQ4_XS, T_Q4_K, T_Q5_K, T_Q6_K, T_IQ2_XXS, T_IQ2_XS, T_IQ2_S,
                T_IQ3_XXS, T_IQ3_S, T_MXFP4, T_NVFP4, T_NVFP3, T_Q4_0, T_Q4_1, T_Q5_0, T_Q5_1, T_Q8_1, T_GGML_NVFP4,
                T_Q1_0, T_Q2_K, T_Q3_K, T_Q8_K, T_IQ1_S, T_IQ1_M, T_TQ1_0, T_TQ2_0,
                T_FITQ_T2, T_FITQ_T2P5, T_FITQ_T3, T_FITQ_T3P5, T_FITQ_T4, T_FITQ_T5}) {
    add("pf_gemm_hilo", static_cast<uint32_t>(t), kPfOriginGemm, "", Cost{5.0, 0.0, 0.0, false, "model: launch-bound"}, true);
    add("pf_gemm_hi", static_cast<uint32_t>(t), kPfOriginGemm, "pf_hi", Cost{5.0, 0.0, 0.0, false, "model: launch-bound"}, true);
  }
  for (int t : {lane::kIQ3_XXS_L4, lane::kIQ3_S_L4, lane::kIQ2_S_L4}) {
    add("pf_gemm_hilo", static_cast<uint32_t>(t), kPfOriginGemm, "", Cost{5.0, 0.0, 0.0, false, "model: launch-bound"}, true);
    add("pf_gemm_hi", static_cast<uint32_t>(t), kPfOriginGemm, "pf_hi", Cost{5.0, 0.0, 0.0, false, "model: launch-bound"}, true);
  }
  const Origin f32_tc22_origin{"VoltaXceed", "src/kern/pf_gemm.cuh pf_codes_f32 (22-bit hi+lo TC)", "", "MIT (VoltaXceed)", "original"};
  {
    Entry e;
    e.op = "pf_gemm_hilo";
    e.impl = "tc22";
    e.format = T_F32;
    e.r_min = 1;
    e.r_max = pf_rmax;
    e.batch_invariant = false;
    e.default_mode_only = true;
    e.kcheck_compat = true;
    e.feature = "pf_f32_tc";
    e.model = Cost{5.0, 0.0, 0.0, false, "model: launch-bound"};
    e.origin = f32_tc22_origin;
    reg.add(std::move(e));
  }
  const Origin f32_origin{"VoltaXceed S1", "src/gpu/engine.cu launch_gemv<T_F32>; src/kern/gemv.cuh", "", "MIT (VoltaXceed)", "code reuse"};
  {
    Entry e;
    e.op = "pf_gemm_hilo";
    e.impl = "s1";
    e.format = T_F32;
    e.r_min = 1;
    e.r_max = pf_rmax;
    e.batch_invariant = true;
    e.default_mode_only = false;
    e.kcheck_compat = true;
    e.model = Cost{5.0, 0.0, 0.0, false, "model: launch-bound"};
    e.origin = f32_origin;
    reg.add(std::move(e));
  }
  add("pf_gemm_hi", T_F32, f32_tc22_origin, "pf_hi", Cost{5.0, 0.0, 0.0, false, "model: launch-bound"}, true);
  for (const char* op : {"pf_gdn_conv", "pf_gdn_loop", "pf_qsa_prep", "pf_qsa_scores", "pf_qsa_attn", "pf_ple"})
    add(op, kAnyFormat, kPfOriginRows);
  {
    Entry e;
    e.op = "pf_gdn_gch";
    e.impl = "s4";
    e.format = kAnyFormat;
    e.r_min = 1;
    e.r_max = pf_rmax;
    e.batch_invariant = false;
    e.default_mode_only = true;
    e.kcheck_compat = false;
    e.feature = "pf_gdn_gch";
    e.lossy = Lossy::DefaultOn;
    e.model = Cost{5.0, 0.0, 0.0, false, "model: launch-bound"};
    e.origin = kPfOriginRows;
    reg.add(std::move(e));
  }
  add("pf_moe_fx", kAnyFormat, kPfOriginFx);
  add("pf_moe_far", kAnyFormat, kPfOriginRows, "pf_far");
  add("pf_moe_tau", kAnyFormat, kPfOriginRows, "route-tau");
  add("pf_qsa_attn_tc", kv_format(T_F16, T_F16), kPfOriginAttnTc);
  {
    Entry e;
    e.op = "pf_qsa_attn_tc";
    e.impl = "s4";
    e.format = kv_format(kKvTypeI8, kKvTypeI8);
    e.r_min = 1;
    e.r_max = pf_rmax;
    e.batch_invariant = false;
    e.default_mode_only = true;
    e.kcheck_compat = true;
    e.lossy = Lossy::OptIn;
    e.feature = "kv_int8";
    e.model = Cost{5.0, 0.0, 0.0, false, "model: launch-bound"};
    e.origin = kPfOriginAttnTc;
    reg.add(std::move(e));
  }
  {
    Entry e;
    e.op = "pf_qsa_attn_tc";
    e.impl = "s4";
    e.format = kv_format(54u, 54u);
    e.r_min = 1;
    e.r_max = pf_rmax;
    e.batch_invariant = false;
    e.default_mode_only = true;
    e.kcheck_compat = true;
    e.lossy = Lossy::OptIn;
    e.feature = "kv_q4";
    e.model = Cost{5.0, 0.0, 0.0, false, "model: launch-bound"};
    e.origin = kPfOriginAttnTc;
    reg.add(std::move(e));
  }
  for (const auto& [fk, fv, feat] : std::initializer_list<std::tuple<uint32_t, uint32_t, const char*>>{
           {static_cast<uint32_t>(T_F16), static_cast<uint32_t>(kKvTypeI8), "kv_k16v8"},
           {static_cast<uint32_t>(kKvTypeI8), 54u, "kv_k8v4"}}) {
    Entry e;
    e.op = "pf_qsa_attn_tc";
    e.impl = "s4";
    e.format = kv_format(fk, fv);
    e.r_min = 1;
    e.r_max = pf_rmax;
    e.batch_invariant = false;
    e.default_mode_only = true;
    e.kcheck_compat = true;
    e.lossy = Lossy::OptIn;
    e.feature = feat;
    e.model = Cost{5.0, 0.0, 0.0, false, "model: launch-bound"};
    e.origin = kPfOriginAttnTc;
    reg.add(std::move(e));
  }
  const Verdict exact{Precision::Exact, 1, pf_rmax, 1.46e-4, 9.31e-2, true,
                      "28-seg eval 6,392 vs fp32-KV exact base mean 1.46e-4 p99 3.6e-3 (4 tie-flip steps) + 4-prompt greedy"};
  const Verdict attn_tc{Precision::Exact, 1, pf_rmax, 3.49e-4, 0.114, true,
                        "sm_70 fp16-KV TC vs SIMT direct check",
                        "28-seg eval 6,392 fp16-KV TC vs SIMT attention (hc_q8 off) + 4-prompt argmax", 7.85e-3};
  const Verdict hi{Precision::Lossy, 1, pf_rmax, 9.87e-3, 3.48, false,
                   "28-seg eval 6,392 fp32-KV arm mean 9.87e-3 p99 0.105 (fp16-KV clean 0.02612 vs 0.02784); 4Kx3 TTFT +0.18 %, 32K +0.84 % slower -> OptIn"};
  // pf_gemm_hilo/tc22 (T_F32) remains Unverified (and off by default unless VX_PF_F32_TC=1 with --verify)
  // until dedicated 28-segment KL evaluation is recorded directly on tc22.
  reg.set_verdict("pf_gemm_hilo", "s1", T_F32, exact);
  reg.set_verdict("pf_gemm_hi", T_F32, hi);
  for (int t : {T_BF16, T_Q8_0, T_IQ4_NL, T_Q2_0, T_IQ4_XS, T_Q4_K, T_Q5_K, T_Q6_K, T_IQ2_XXS, T_IQ2_XS, T_IQ2_S, T_IQ3_XXS, T_IQ3_S}) {
    reg.set_verdict("pf_gemm_hilo", static_cast<uint32_t>(t), exact);
    reg.set_verdict("pf_gemm_hi", static_cast<uint32_t>(t), hi);
  }
  reg.set_verdict("pf_gemm_hi", static_cast<uint32_t>(T_F16), hi);
  for (int t : {lane::kIQ3_XXS_L4, lane::kIQ3_S_L4, lane::kIQ2_S_L4}) {
    reg.set_verdict("pf_gemm_hilo", static_cast<uint32_t>(t), exact);
    reg.set_verdict("pf_gemm_hi", static_cast<uint32_t>(t), hi);
  }
  for (const char* op : {"pf_gdn_conv", "pf_gdn_loop", "pf_qsa_prep", "pf_qsa_scores", "pf_qsa_attn", "pf_ple", "pf_moe_fx"})
    reg.set_verdict(op, kAnyFormat, exact);
  reg.set_verdict("pf_gdn_gch", kAnyFormat,
                  Verdict{Precision::Lossy, 1, pf_rmax, 0.01233, -1.0, false,
                          "fp16-state chunked GDN prefill recurrence (exact fp32 overflow fallback): 28-segment gold KL 0.01233 vs fp32 GDN loop (0.22x of 0.056 baseline, top-1 96.31%) -> DefaultOn in Default mode"});
  reg.set_verdict("pf_moe_far", kAnyFormat,
                  Verdict{Precision::Lossy, 1, pf_rmax, 0.0894, -1.0, false,
                          "FAR v2 prefill expert top-k / indexer block pruning: 32K TTFT -12.0 % (2799.2 -> 2463.4 ms), 32K decode hand-off KL 0.0894 vs base 0.0398 -> OptIn"});
  reg.set_verdict("pf_moe_tau", kAnyFormat,
                  Verdict{Precision::Lossy, 1, pf_rmax, 0.0, -1.0, false,
                          "Dynamic per-row routing gate threshold w_k < tau * sum(w) (top-1 preserved, no renorm) -> OptIn (route-tau)"});
  reg.set_verdict("pf_qsa_attn_tc", kv_format(T_F16, T_F16), attn_tc);
  reg.set_verdict("pf_qsa_attn_tc", kv_format(kKvTypeI8, kKvTypeI8),
                  Verdict{Precision::Lossy, 1, pf_rmax, 0.07421, 9.61, false,
                          "int8 KV tensor-core QSA attention: 28-segment gold KL 0.07421 vs 0.07923, 32K hand-off 0.0321 vs 0.0363 PASS; 644-item gate 546/644 (task 233/244 McNemar p=0.031 delta -2.46 pp) -> OptIn (kv_int8)"});
  reg.set_verdict("pf_qsa_attn_tc", kv_format(54u, 54u),
                  Verdict{Precision::Lossy, 1, pf_rmax, 0.095, -1.0, false,
                          "4-bit NVFP4 + 256-pt Hadamard Q/K tensor-core QSA attention -> OptIn / dynamic low-VRAM Rung 4 (kv_q4)"});
  reg.set_verdict("pf_qsa_attn_tc", kv_format(T_F16, kKvTypeI8),
                  Verdict{Precision::Lossy, 1, pf_rmax, 0.015, -1.0, false,
                          "Asymmetric K16+V8 tensor-core QSA attention (exact FP16 K + Int8 V) -> OptIn (kv_k16v8)"});
  reg.set_verdict("pf_qsa_attn_tc", kv_format(kKvTypeI8, 54u),
                  Verdict{Precision::Lossy, 1, pf_rmax, 0.055, -1.0, false,
                          "Asymmetric K8+V4 tensor-core QSA attention (Int8 K + NVFP4 V) -> OptIn (kv_k8v4)"});
  const Origin nl3_origin{"VoltaXceed: pf_gemm hi/lo integer-code MMA with NL3 decode",
                          "src/quant/nl3.h", "", "MIT (VoltaXceed)", "code"};
  for (int t : {lane::kNL3_32, lane::kNL3_16, lane::kNL3_8, lane::kNL4_32, lane::kNL4_16})
    for (const bool hl : {true, false}) {
      Entry e;
      e.op = hl ? "pf_gemm_hilo" : "pf_gemm_hi";
      e.impl = "s4";
      e.format = static_cast<uint32_t>(t);
      e.r_min = 1;
      e.r_max = pf_rmax;
      e.batch_invariant = true;
      e.default_mode_only = !hl;
      e.model = Cost{5.0, 0.0, 0.0, false, "model: launch-bound"};
      e.origin = nl3_origin;
      if (!hl) {
        e.lossy = pf_hi_default ? Lossy::DefaultOn : Lossy::OptIn;
        e.feature = "pf_hi";
      }
      if (hl) {
        if (t == lane::kNL3_16 || lane::is_nl4(t)) {
          e.kcheck_compat = true;
        } else {
          e.verdicts.push_back(Verdict{
              Precision::Exact, 1, pf_rmax, dense::kNl3KlMean, dense::kNl3KlMax, true,
              "sm_70 fp32-KV reference check (NL3 Exact hi+lo pf_gemm + 28-segment evaluation 6,392 positions mean 1.834e-4 / 3.633e-7 + greedy 32/32 x4 vs src/ref)",
              dense::kNl3CheckSet, dense::kNl3KlP99, dense::kNl3Flips});
        }
      } else {
        e.verdicts.push_back(Verdict{Precision::Lossy, 1, pf_rmax, 9.87e-3, 3.48, false, "NL3 format + hi-only activations"});
      }
      reg.add(std::move(e));
    }
}

const Registry& validation_registry() {
  static const Registry reg = [] {
    Registry r;
    register_s1_kernels(r, 8);
    apply_s1_verdicts(r, 8);
    dense::register_dense_kernels_meta(r);
    dense::register_dense_expert_kernels(r);
    dense::register_tc2_dispatch_meta(r, nullptr, nullptr, true, true, true);
    for (auto isa : {offload::cpu::Isa::Scalar, offload::cpu::Isa::Avx2,
                     offload::cpu::Isa::Avx512, offload::cpu::Isa::Neon}) {
      offload::register_kernels(r, isa);
    }
    offload::apply_verdicts(r, offload::cpu::Isa::Avx2);
    register_s2_spec_entries(r, 40, 8, 40, true, true, true, true);
    register_s4_prefill_entries(r, 1 << 24, false, false);
    vx::arch::register_arch_pack_entries(r);
    return r;
  }();
  return reg;
}

namespace {
struct ValidationCatalog {
  std::set<std::string> features;
  std::string features_csv;
  std::set<std::string> ops;
  std::set<std::string> impls;
  std::set<std::pair<std::string, std::string>> op_impls;
  std::set<std::tuple<std::string, std::string, std::string>> op_impl_fmts;
  std::set<std::string> gguf_fmts;
};

const ValidationCatalog& validation_catalog() {
  static const ValidationCatalog cat = [] {
    ValidationCatalog c;
    for (const Entry& e : validation_registry().entries()) {
      if (!e.feature.empty() && e.lossy != Lossy::Rejected) c.features.insert(e.feature);
      c.ops.insert(e.op);
      c.impls.insert(e.impl);
      c.op_impls.emplace(e.op, e.impl);
      c.op_impl_fmts.emplace(e.op, e.impl, fmt_name(e.format));
    }
    // Load-time weight requantization features controlled by VramBudgetPlan / VX_DENSE_RQ / VX_HEAD_RQ.
    c.features.insert("dense_rq");
    c.features.insert("head_rq");
    for (auto it = c.features.begin(); it != c.features.end(); ++it) {
      if (it != c.features.begin()) c.features_csv += ", ";
      c.features_csv += *it;
    }
#define VX_CAT_FMT(ID, NAME)                     \
  c.gguf_fmts.emplace(ggml_type_name(ID));       \
  c.gguf_fmts.emplace(#NAME);
    VX_ALL_FORMATS(VX_CAT_FMT)
#undef VX_CAT_FMT
    return c;
  }();
  return cat;
}

}  // namespace

std::vector<std::string> split_selection_csv(std::string_view csv, const char* flag_name) {
  if (csv.empty()) {
    if (flag_name != nullptr) {
      fail("empty feature name in {}; valid features: {}", flag_name, validation_catalog().features_csv);
    }
    return {};
  }
  std::vector<std::string> out;
  size_t pos = 0;
  for (;;) {
    const size_t comma = csv.find(',', pos);
    const std::string_view part = (comma == std::string_view::npos) ? csv.substr(pos) : csv.substr(pos, comma - pos);
    const std::string_view trimmed = trim_selection_token(part);
    if (trimmed.empty()) {
      fail("empty feature name in {}; valid features: {}", flag_name ? flag_name : "--opt-in/--disable",
           validation_catalog().features_csv);
    }
    out.emplace_back(trimmed);
    if (comma == std::string_view::npos) break;
    pos = comma + 1;
  }
  return out;
}

void validate_selection_csv(std::string_view raw_opt_in, bool has_opt_in,
                            std::string_view raw_disable, bool has_disable) {
  Selection sel;
  if (has_opt_in) {
    sel.opt_in = split_selection_csv(raw_opt_in, "--opt-in");
  }
  if (has_disable) {
    const std::vector<std::string> dis = split_selection_csv(raw_disable, "--disable");
    if (!(dis.size() == 1 && dis[0] == "none")) {
      sel.disable = dis;
    }
  }
  validate_selection_options(sel);
}

void validate_selection_options(const Selection& sel) {
  if (!std::isfinite(sel.route_tau) || sel.route_tau < 0.0f || sel.route_tau >= 1.0f) {
    fail("--route-tau {}: expected finite value in [0, 1)", sel.route_tau);
  }
  if (sel.route_tau > 0.0f) {
    if (sel.mode != Mode::Default || sel.require_batch_invariance) {
      fail("--route-tau {} is lossy and cannot be used in exact/lossless/reproducible mode", sel.route_tau);
    }
    if (sel.has_disable("route-tau")) {
      fail("--disable route-tau cannot be combined with positive --route-tau");
    }
  }
  if (sel.pf_far_topk > 0) {
    if (sel.mode != Mode::Default || sel.require_batch_invariance) {
      fail("--pf-far-topk {} is lossy and cannot be used in exact/lossless/reproducible mode", sel.pf_far_topk);
    }
    if (sel.has_disable("pf_far")) {
      fail("--disable pf_far cannot be combined with positive --pf-far-topk");
    }
  }
  if (sel.pf_lastdead > 0 && (sel.mode != Mode::Default || sel.require_batch_invariance)) {
    fail("--pf-lastdead 1 requires default/fast mode (non-reproducible)");
  }
  if (sel.opt_in.empty() && sel.disable.empty()) return;
  const auto& cat = validation_catalog();
  for (const std::string& raw_tok : sel.opt_in) {
    const std::string_view tok = trim_selection_token(raw_tok);
    if (tok == "all" || tok == "*") continue;
    if (tok.empty() || !cat.features.count(canonical_feature_name(tok))) {
      fail("unknown --opt-in feature '{}'; valid features: {}", raw_tok, cat.features_csv);
    }
  }
  for (const std::string& raw_tok : sel.disable) {
    const std::string tok(trim_selection_token(raw_tok));
    if (tok == "none" || tok == "all" || tok == "*" || tok == "s3") continue;
    if (!tok.empty() && cat.features.count(canonical_feature_name(tok))) continue;
    if (cat.ops.count(tok)) continue;
    bool ok = false;
    const size_t at = tok.find('@');
    if (at == std::string::npos) {
      const size_t slash = tok.find('/');
      if (slash != std::string::npos && tok.find('/', slash + 1) == std::string::npos) {
        const std::string lhs = tok.substr(0, slash);
        const std::string rhs = tok.substr(slash + 1);
        if (lhs == "*" && cat.impls.count(rhs)) ok = true;
        else if (rhs == "*" && cat.ops.count(lhs)) ok = true;
        else if (cat.op_impls.count({lhs, rhs})) ok = true;
      }
    } else {
      const std::string lhs_pair = tok.substr(0, at);
      const std::string fmt_part = tok.substr(at + 1);
      const size_t slash = lhs_pair.find('/');
      if (!fmt_part.empty() && slash != std::string::npos && lhs_pair.find('/', slash + 1) == std::string::npos) {
        const std::string op_part = lhs_pair.substr(0, slash);
        const std::string impl_part = lhs_pair.substr(slash + 1);
        if (cat.op_impls.count({op_part, impl_part}) &&
            (cat.op_impl_fmts.count({op_part, impl_part, fmt_part}) || cat.gguf_fmts.count(fmt_part))) {
          ok = true;
        }
      }
    }
    if (!ok) {
      fail("unknown --disable target '{}'; valid features: {}; kernel patterns: <op>, <op>/*, */<impl>, <op>/<impl>[@<FMT>], all, none",
           raw_tok, cat.features_csv);
    }
  }
}

void validate_lossy_env_gates(const Selection& sel, bool prefill_allowed) {
  auto op_disabled = [&](std::string_view op, std::string_view impl) {
    if (op.empty()) return false;
    for (const std::string& raw : sel.disable) {
      const std::string_view d = trim_selection_token(raw);
      if (d == op) return true;
      if (d.size() == op.size() + 2 && d.substr(0, op.size()) == op && d.substr(op.size()) == "/*") return true;
      if (!impl.empty()) {
        if (d.size() == impl.size() + 2 && d.substr(0, 2) == "*/" && d.substr(2) == impl) return true;
        if (d.size() == op.size() + 1 + impl.size() && d.substr(0, op.size()) == op &&
            d[op.size()] == '/' && d.substr(op.size() + 1) == impl) return true;
      }
    }
    return false;
  };
  auto is_disabled = [&](std::string_view feat, std::string_view op = "", std::string_view impl = "") {
    return sel.has_disable(feat) || op_disabled(op, impl);
  };
  auto is_opted = [&](std::string_view feat, std::string_view op = "", std::string_view impl = "") {
    if (sel.mode != Mode::Default || sel.require_batch_invariance) return false;
    if (is_disabled(feat, op, impl)) return false;
    return sel.has_opt_in(feat);
  };
  if (prefill_allowed) {
    const char* s_hi = std::getenv("VX_PF_HI");
    const char* s_hilo = std::getenv("VX_PF_HILO");
    const char* s_def = std::getenv("VX_PF_HI_DEFAULT");
    const bool req_hi = (s_hi && *s_hi && std::atoi(s_hi) != 0) ||
                        (s_hilo && *s_hilo && std::atoi(s_hilo) == 0) ||
                        (s_def && *s_def && std::atoi(s_def) > 0);
    if (req_hi && !is_opted("pf_hi", "pf_gemm_hi", "s4")) {
      fail("prefill: VX_PF_HI / VX_PF_HILO=0 / VX_PF_HI_DEFAULT requires Default mode (non-reproducible) and --opt-in pf_hi");
    }
    if (const char* s_far = std::getenv("VX_PF_FAR"); s_far && *s_far && std::atoi(s_far) > 0) {
      if (!is_opted("pf_far", "pf_moe_far", "s4")) {
        fail("prefill: VX_PF_FAR>0 requires Default mode (non-reproducible) and --opt-in pf_far");
      }
    }
    if (const char* s_gch = std::getenv("VX_PF_GDN_GCH"); s_gch && *s_gch && std::atoi(s_gch) > 0) {
      if (!sel.verify && (sel.mode != Mode::Default || sel.require_batch_invariance ||
                          is_disabled("pf_gdn_gch", "pf_gdn_gch", "s4"))) {
        fail("prefill: VX_PF_GDN_GCH>0 requires Default mode (non-reproducible) without disabling pf_gdn_gch");
      }
    }
  }
  if (const char* s = std::getenv("VX_CPU_Q8_B32"); s && *s && std::atoi(s) != 0) {
    if (!is_opted("cpu-act-q8", "moe_cpu_act", "cpu-act-q8") || sel.has_disable("s3", false)) {
      fail("s3: VX_CPU_Q8_B32 requires Default mode (non-reproducible) and --opt-in cpu-act-q8");
    }
  }
  if (const char* s = std::getenv("VX_S5_WINDOW_TAIL"); s && *s) {
    const int wt = std::atoi(s);
    if (wt >= 2 && wt <= 6) {
      if (!is_opted("tail-skip-aggr", "s3_tail_skip_aggr", "s3") ||
          is_disabled("tail-skip-r7", "s3_tail_skip", "s3") || sel.has_disable("s3", false)) {
        fail("s3: VX_S5_WINDOW_TAIL={} requires Default mode (non-reproducible), --opt-in tail-skip-aggr, and tail-skip-r7 not disabled", wt);
      }
    } else if (wt == 1 || wt >= 7) {
      if (!is_opted("tier-window-tail", "s3_tier_window_tail", "s3") ||
          is_disabled("tail-skip-r7", "s3_tail_skip", "s3") || sel.has_disable("s3", false)) {
        fail("s3: VX_S5_WINDOW_TAIL={} requires Default mode (non-reproducible), --opt-in tier-window-tail, and tail-skip-r7 not disabled", wt);
      }
    }
  }
  if (const char* s = std::getenv("VX_PROSE_V2"); s && *s) {
    const int v = std::atoi(s);
    if (v >= 2 && !is_opted("prose-v2-tier", "spec_prose_v2_tier", "s2")) {
      fail("spec: VX_PROSE_V2={} requires Default mode (non-reproducible) and --opt-in prose-v2-tier", v);
    }
  }
  if (const char* s = std::getenv("VX_MTP3_RUNNER_UP"); s && *s && std::atoi(s) != 0 &&
      !is_opted("mtp3-runner-up", "spec_mtp3_runner_up", "s2")) {
    fail("spec: VX_MTP3_RUNNER_UP=1 requires Default mode (non-reproducible) and --opt-in mtp3-runner-up");
  }
  if (const char* s = std::getenv("VX_L1_RELAX_G"); s && *s && std::atoi(s) != 0 &&
      !is_opted("l1-relax-g", "spec_l1_relax_g", "s2")) {
    fail("spec: VX_L1_RELAX_G=1 requires Default mode (non-reproducible) and --opt-in l1-relax-g");
  }
  if (const char* s = std::getenv("VX_L1_RELAX_WAVE"); s && *s && std::atoi(s) != 0 &&
      !is_opted("l1-relax-wave", "spec_l1_relax_wave", "s2")) {
    fail("spec: VX_L1_RELAX_WAVE=1 requires Default mode (non-reproducible) and --opt-in l1-relax-wave");
  }
  if (const char* s = std::getenv("VX_ROUTE_TAU"); s && *s) {
    const double tau = std::strtod(s, nullptr);
    if (!std::isfinite(tau) || tau < 0.0 || tau >= 1.0) {
      fail("VX_ROUTE_TAU={}: expected finite value in [0, 1)", s);
    }
    if (tau > 0.0 && (sel.mode != Mode::Default || sel.require_batch_invariance || is_disabled("route-tau"))) {
      fail("VX_ROUTE_TAU={} is lossy and requires Default/fast mode (non-reproducible) without disabling route-tau", s);
    }
  }
}

}  // namespace vx::kern
