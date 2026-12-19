// S7 start-up planner (see split_plan.h).
#include "multi/split_plan.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <format>
#include <limits>
#include <map>
#include <mutex>
#include <sstream>

#include "core/error.h"
#include "core/ggml_types.h"
#include "core/kv_mode.h"
#include "kern/registry.h"
#include "plan/hw_profile.h"
#include "plan/ledger.h"
#include "platform/ram_probe.h"
#include "probe/probe.h"
#include "spec/dmtp_policy.h"
#if !defined(VX_HOST_ONLY_STUBS)
#include "spec/dflash2_bridge.h"
#endif
#include "spec/stage_attachment.h"

namespace vx::multi {
namespace {

int64_t llround_clamped(double v) {
  if (!std::isfinite(v)) {
    return (v > 0.0) ? std::numeric_limits<int64_t>::max()
                     : (v < 0.0 ? std::numeric_limits<int64_t>::min() : 0);
  }
  constexpr double kLo = -9223372036854774784.0;
  constexpr double kHi =  9223372036854774784.0;
  if (v <= kLo) return std::numeric_limits<int64_t>::min();
  if (v >= kHi) return std::numeric_limits<int64_t>::max();
  return static_cast<int64_t>(std::llround(v));
}

double interp(const std::vector<std::pair<double, double>>& c, double f) {
  if (c.empty()) return f;
  if (f <= c.front().first) return c.front().second;
  for (size_t i = 1; i < c.size(); ++i)
    if (f <= c[i].first) {
      const auto& [x0, y0] = c[i - 1];
      const auto& [x1, y1] = c[i];
      if (x1 == x0) return y1;
      return y0 + (y1 - y0) * (f - x0) / (x1 - x0);
    }
  return c.back().second;
}

int parse_int_strict(const std::string& s, const char* what) {
  size_t pos = 0;
  int v = 0;
  try {
    v = std::stoi(s, &pos);
  } catch (const std::exception&) {
    fail("s7: invalid integer '{}' for {}", s, what);
  }
  if (pos != s.size()) fail("s7: invalid integer '{}' for {}", s, what);
  return v;
}

double parse_double_strict(const std::string& s, const char* what) {
  size_t pos = 0;
  double v = 0.0;
  try {
    v = std::stod(s, &pos);
  } catch (const std::exception&) {
    fail("s7: invalid number '{}' for {}", s, what);
  }
  if (pos != s.size() || !std::isfinite(v)) fail("s7: invalid number '{}' for {}", s, what);
  return v;
}

std::vector<std::string> split_str(const std::string& s, char ch) {
  std::vector<std::string> out;
  std::stringstream ss(s);
  std::string t;
  while (std::getline(ss, t, ch)) out.push_back(t);
  return out;
}
std::vector<int> int_list(const std::string& s) {
  std::vector<int> out;
  if (s == "auto") {
    probe::Result pr;
    probe::Options po;
    po.measure_memory = false;
    po.measure_links = false;
    probe::probe_gpus(pr, po);
    int n_wide = 0;
    uint64_t max_wide_vram = 0;
    for (const auto& g : pr.gpus) {
      if (!g.error.empty()) continue;
      kern::CardKey ck;
      ck.set_pcie_link(g.pcie_gen, g.pcie_width, g.pcie_gen_max, g.pcie_width_max, false);
      const int eff_gen = ck.pcie_gen;
      const int eff_width = ck.pcie_width;
      const double lane_gbs = (eff_gen >= 4) ? 1.8 : 0.8;
      const double est_h2d = eff_width > 0 ? static_cast<double>(eff_width) * lane_gbs : 0.0;
      const bool narrow_link = plan::is_narrow_pcie_link(est_h2d) ||
                               (est_h2d <= 0.0 && eff_gen <= 3 && eff_width > 0 && eff_width <= 4);
      if (!narrow_link) {
        ++n_wide;
        max_wide_vram = std::max(max_wide_vram, g.vram_total);
      }
    }
    static std::mutex narrow_log_mu;
    static std::map<int, bool> narrow_logged;
    for (const auto& g : pr.gpus) {
      if (!g.error.empty()) continue;
      kern::CardKey ck;
      ck.set_pcie_link(g.pcie_gen, g.pcie_width, g.pcie_gen_max, g.pcie_width_max, false);
      const int eff_gen = ck.pcie_gen;
      const int eff_width = ck.pcie_width;
      const double lane_gbs = (eff_gen >= 4) ? 1.8 : 0.8;
      const double est_h2d = eff_width > 0 ? static_cast<double>(eff_width) * lane_gbs : 0.0;
      const bool narrow_link = plan::is_narrow_pcie_link(est_h2d) ||
                               (est_h2d <= 0.0 && eff_gen <= 3 && eff_width > 0 && eff_width <= 4);
      if (n_wide >= 2 && narrow_link && g.vram_total <= max_wide_vram) {
        bool first_notice = false;
        {
          std::lock_guard<std::mutex> lk(narrow_log_mu);
          if (!narrow_logged[g.index]) {
            narrow_logged[g.index] = true;
            first_notice = true;
          }
        }
        if (first_notice) {
          std::fprintf(stderr,
                       "s7: excluding narrow-link GPU %d (%s, %.1f GB, est %.1f GB/s) from --stages auto; pass explicit --stages to include\n",
                       g.index, g.name.c_str(), static_cast<double>(g.vram_total) / 1e9, est_h2d);
        }
        continue;
      }
      out.push_back(g.index);
    }
    return out;
  }
  constexpr int kMaxListId = 65535;
  constexpr size_t kMaxListCount = 4096;
  for (const auto& part : split_str(s, ',')) {
    if (part.empty()) continue;
    const size_t d = part.find('-');
    if (d == std::string::npos) {
      const int id = parse_int_strict(part, "device/cpu list");
      if (id < 0 || id > kMaxListId) fail("s7: invalid device/cpu id '{}'", part);
      if (out.size() >= kMaxListCount) fail("s7: device/cpu list exceeds maximum size ({})", kMaxListCount);
      out.push_back(id);
    } else {
      if (part.find('-', d + 1) != std::string::npos) fail("s7: invalid integer range '{}'", part);
      const int lo = parse_int_strict(part.substr(0, d), "range start");
      const int hi = parse_int_strict(part.substr(d + 1), "range end");
      if (lo < 0 || hi < lo || hi > kMaxListId) fail("s7: invalid integer range '{}'", part);
      const size_t span = static_cast<size_t>(hi - lo) + 1u;
      if (span > kMaxListCount || out.size() > kMaxListCount - span)
        fail("s7: device/cpu list exceeds maximum size ({})", kMaxListCount);
      for (int i = lo; i <= hi; ++i) out.push_back(i);
    }
  }
  return out;
}

std::vector<double> explicit_stage_ram(const std::map<std::string, std::string>& options, size_t count) {
  const auto it = options.find("stage-expert-ram-gb");
  if (it == options.end()) return {};
  const auto parts = split_str(it->second, '/');
  if (it->second.empty() || it->second.back() == '/' || parts.size() != count)
    fail("--stage-expert-ram-gb: provide one nonnegative GB cap per listed stage/card");
  std::vector<double> caps;
  for (const auto& part : parts) {
    const double cap = parse_double_strict(part, "--stage-expert-ram-gb");
    if (cap < 0.0 || cap > 1e6)
      fail("--stage-expert-ram-gb: invalid explicit GB cap");
    caps.push_back(cap);
  }
  return caps;
}

bool dflash2_primary_on_card(const PlanIn& in, int card_dev, int target_dev) {
  if (!in.dflash2_devices.empty()) {
    return std::find(in.dflash2_devices.begin(), in.dflash2_devices.end(), card_dev) != in.dflash2_devices.end();
  }
  const int d2_dev = (in.dflash2_device >= 0) ? in.dflash2_device : target_dev;
  return card_dev == d2_dev;
}

uint64_t resolve_dflash2_plan_bytes(const PlanIn& in, int target_dev, bool for_engine2 = false, int primary_card_dev = -1) {
  if (!in.prefer_tp_for_dflash2) return 0ull;
  const int d1_dev = (primary_card_dev >= 0) ? primary_card_dev : ((in.dflash2_device >= 0) ? in.dflash2_device : target_dev);
  const int exec_dev = (for_engine2 && in.dflash2_device2 >= 0) ? in.dflash2_device2 : d1_dev;
  uint64_t d1_phys_vram = 0ull;
  uint64_t exec_phys_vram = 0ull;
  int exec_cc_major = 0;
  for (const auto& card : in.cards) {
    if (card.device == d1_dev) {
      d1_phys_vram = (card.phys_vram > 0) ? card.phys_vram : card.vram;
    }
    if (card.device == exec_dev) {
      exec_phys_vram = (card.phys_vram > 0) ? card.phys_vram : card.vram;
      if (card.arch_cc > 0) exec_cc_major = card.arch_cc / 10;
    }
  }
  if (d1_phys_vram == 0 && in.dflash2_device >= 0) d1_phys_vram = in.dflash2_dev1_phys_vram;
  if (exec_phys_vram == 0) {
    exec_phys_vram = (for_engine2 && in.dflash2_device2 >= 0) ? in.dflash2_dev2_phys_vram : d1_phys_vram;
  }
  if (exec_cc_major <= 0) {
    exec_cc_major = (for_engine2 && in.dflash2_device2 >= 0) ? in.dflash2_dev2_cc_major : in.dflash2_dev1_cc_major;
  }
  const bool prefer_128k = (d1_phys_vram == 0 || d1_phys_vram >= spec::dflash2::kPrefer128kVramBytes);
  const bool low_vram_128k =
      prefer_128k && d1_phys_vram > 0 && d1_phys_vram <= spec::dflash2::kAutoHostEmbMaxVramBytes;
  const bool q4_ok = (exec_cc_major <= 0 || exec_cc_major >= 7);
  if (for_engine2) {
    const uint64_t cached2 = q4_ok ? (prefer_128k ? in.dflash2_bytes2_128k : in.dflash2_bytes2_64k)
                                   : (prefer_128k ? in.dflash2_bytes2_128k_noq4 : in.dflash2_bytes2_64k_noq4);
    if (cached2 > 0) return cached2;
    if (in.dflash2_bytes2 > 0) return in.dflash2_bytes2;
  }
  const uint64_t cached1 = q4_ok
      ? (prefer_128k ? ((low_vram_128k && in.dflash2_bytes_128k_low > 0) ? in.dflash2_bytes_128k_low : in.dflash2_bytes_128k)
                     : in.dflash2_bytes_64k)
      : (prefer_128k ? ((low_vram_128k && in.dflash2_bytes_128k_low_noq4 > 0) ? in.dflash2_bytes_128k_low_noq4 : in.dflash2_bytes_128k_noq4)
                     : in.dflash2_bytes_64k_noq4);
  if (cached1 > 0) return cached1;
  if (in.dflash2_bytes > 0) return in.dflash2_bytes;
  spec::dflash2::CheckpointShape shape;
  shape.hidden_size = 2048;
  shape.intermediate_size = 6144;
  spec::dflash2::EngineVramParams vp;
  vp.max_req_slots = for_engine2 ? 1 : in.requests;
  vp.max_ctx = in.context;
  vp.use_q8 = true;
  if (const char* q8 = std::getenv("VX_DFLASH2_Q8"); q8 && *q8) vp.use_q8 = (std::atoi(q8) != 0);
  vp.cc_major = exec_cc_major > 0 ? exec_cc_major : 8;
  vp.q4_mode = spec::dflash2::env_q4_mode(vp.cc_major, exec_phys_vram, vp.use_q8);
  vp.host_emb = spec::dflash2::env_host_emb(exec_phys_vram);
  vp.host_cb = spec::dflash2::env_host_cb(exec_phys_vram);
  return spec::dflash2::estimate_engine_vram_bytes(shape, vp);
}

// One stage: card c over layers [a, b). Infinite time when its dense part and state do not fit the card.
StagePlan stage_cost(const PlanIn& in, int c, int a, int b, bool last, double* ms, std::string* why,
                     bool require_full_residency = false, double* dp_penalty_ms = nullptr,
                     bool penult = false, int n_stages = 0, const std::vector<int>* order = nullptr) {
  if (dp_penalty_ms) *dp_penalty_ms = 0.0;
  const CardIn& cd = in.cards[static_cast<size_t>(c)];
  StagePlan s;
  s.card = c, s.layer_begin = a, s.layer_end = b;
  uint64_t dense = last ? in.head_bytes : 0, experts = 0, state = 0;
  uint64_t tree = in.tree_stage_bytes + (a == 0 ? in.tree_first_bytes : 0) + (last ? in.tree_last_bytes : 0);
  uint64_t mtp = last ? in.mtp_last_bytes : 0;
  double dense_ms = 0, miss_bytes = 0, hit_bytes = 0;
  const double eff_speed = std::max(0.1, cd.speed);
  for (int l = a; l < b; ++l) {
    const LayerIn& L = in.layers[static_cast<size_t>(l)];
    dense += L.dense;
    experts += L.experts;
    state += L.qsa ? in.kv_per_qsa_layer + in.indexer_ring_per_qsa_layer : in.state_per_gdn_layer;
    tree += L.tree_scratch;
    dense_ms += (static_cast<double>(L.dense) / (in.dense_gbs * eff_speed * 1e6) + in.layer_us * 1e-3);
  }
  if (!in.spec_stage_bytes.empty()) {
    const auto it = in.spec_stage_bytes.find({cd.device, a, b});
    if (it == in.spec_stage_bytes.end()) fail("s7: missing S2 allocation size for device {} layers [{}, {})", cd.device, a, b);
    tree = it->second.tree;
    mtp = it->second.mtp;
  }
  if (last) {
    dense_ms += static_cast<double>(in.head_bytes) / (in.dense_gbs * eff_speed * 1e6) + 2 * in.layer_us * 1e-3;
    if (mtp > 0) dense_ms += static_cast<double>(mtp) * 0.15 / (in.dense_gbs * eff_speed * 1e6);
  }
  if (in.prefer_tp_for_dflash2 && a == 0 && last) {
    if (dflash2_primary_on_card(in, cd.device, cd.device)) {
      mtp += resolve_dflash2_plan_bytes(in, cd.device, /*for_engine2=*/false, cd.device);
    }
  }
  if (a <= in.ple_layer && in.ple_layer < b) state += in.ple_history_bytes;
  const uint64_t base_fixed = (!in.spec_stage_bytes.empty())
                                  ? static_cast<uint64_t>(std::max<int64_t>(0, llround_clamped(static_cast<double>(in.per_card_fixed) *
                                                                               (last ? (1000.0 / 2300.0) : (850.0 / 2300.0)))))
                                  : in.per_card_fixed;
  const uint64_t card_fixed = (cd.vram > 0)
                                  ? std::min<uint64_t>(base_fixed, std::max<uint64_t>(std::min<uint64_t>(384000000ull, cd.vram / 3), cd.vram / 4))
                                  : base_fixed;
  const uint64_t held = card_fixed + dense + state + tree + mtp + in.per_card_workspace;
  s.fixed = card_fixed, s.dense = dense, s.state = state, s.tree = tree, s.mtp = mtp, s.workspace = in.per_card_workspace, s.expert_total = experts;
  const double left = static_cast<double>(cd.vram) - static_cast<double>(held);
  if (left < 0) {
    *ms = std::numeric_limits<double>::infinity();
    if (why) *why = std::format("card {} ({}): layers [{}, {}) need {:.2f} GB of dense + state + fixed + Tree + MTP, the card has {:.2f} GB", cd.device,
                                cd.label, a, b, held / 1e9, cd.vram / 1e9);
    return s;
  }
  const double cap = in.expert_vram_caps_gb.empty() ? -1 : in.expert_vram_caps_gb.at(static_cast<size_t>(c));
  const double expert_left = cap < 0 ? left : std::min(left, cap * 1e9);
  s.expert_vram = static_cast<uint64_t>(std::min(expert_left, static_cast<double>(experts)));
  if (require_full_residency && s.expert_vram < s.expert_total) {
    *ms = std::numeric_limits<double>::infinity();
    if (why) *why = std::format("card {} ({}): layers [{}, {}) require {:.2f} GB experts > {:.2f} GB available for 100% residency",
                                cd.device, cd.label, a, b, experts / 1e9, expert_left / 1e9);
    return s;
  }
  s.resident = experts ? std::min(1.0, expert_left / static_cast<double>(experts)) : 1.0;
  s.hit = s.expert_vram >= s.expert_total ? 1.0 : interp(in.hit, s.resident);
  for (int l = a; l < b; ++l) {
    const double active_b = static_cast<double>(in.n_used) * static_cast<double>(in.layers[static_cast<size_t>(l)].blob);
    hit_bytes += s.hit * active_b;
    miss_bytes += (1.0 - s.hit) * active_b;
  }
  // Resident MoE execution time in local VRAM (scales with card compute/VRAM speed)
  const double resident_moe_ms = hit_bytes / (in.dense_gbs * eff_speed * 1e6);
  s.dense_ms = dense_ms + resident_moe_ms;
  const double solo_link_gbs = (cd.upstream_group >= 0 && cd.upstream_cap_gbs > 0.0)
                                   ? std::min(cd.link_gbs, cd.upstream_cap_gbs)
                                   : cd.link_gbs;
  double min_link = solo_link_gbs, max_link = solo_link_gbs;
  const int eff_k = n_stages > 0 ? n_stages : (order ? static_cast<int>(order->size()) : static_cast<int>(in.cards.size()));
  uint64_t min_vram = cd.vram, max_vram = cd.vram;
  double max_speed = eff_speed;
  auto accum_card = [&](const CardIn& oc) {
    if (oc.link_gbs > 0.0) {
      min_link = std::min(min_link, oc.link_gbs);
      max_link = std::max(max_link, oc.link_gbs);
    }
    if (oc.vram > 0) {
      min_vram = std::min(min_vram, oc.vram);
      max_vram = std::max(max_vram, oc.vram);
    }
    max_speed = std::max(max_speed, oc.speed);
  };
  if (order && !order->empty()) {
    for (int ci : *order) accum_card(in.cards[static_cast<size_t>(ci)]);
  } else {
    for (const auto& oc : in.cards) accum_card(oc);
  }
  const bool has_het_links = (min_link > 0.0 && min_link < 0.85 * max_link);
  const bool link_disadvantaged = (solo_link_gbs < 0.85 * max_link);
  const bool speed_disadvantaged = (in.layers.size() >= 16 && eff_speed < 0.85 * max_speed);
  const int n_phys = in.host_physical_cores > 0 ? in.host_physical_cores : 32;
  const double cpu_lane_gbs = plan::estimate_stage_cpu_lane_gbs(in.host_cpu_bw_gbs, n_phys, eff_k);
  if (s.expert_vram >= s.expert_total || miss_bytes <= 0.0) {
    s.miss_ms = 0.0;
  } else if (in.layers.size() < 16) {
    const double eff_miss_bw = std::max(0.1, solo_link_gbs);
    const double full_miss_ms = miss_bytes / (eff_miss_bw * 1e6);
    const double raw_miss_ms = full_miss_ms * in.miss_exposure;
    const double unhidden_miss_ms = std::max(raw_miss_ms, full_miss_ms - 0.85 * (dense_ms + resident_moe_ms));
    s.miss_ms = unhidden_miss_ms + 0.018 * unhidden_miss_ms * unhidden_miss_ms;
  } else {
    // In S3 hybrid offload (water-fill / all-cpu), the host CPU lane works in parallel with PCIe when solo_link_gbs > 0.
    // Overlap cannot exceed the stage's resident HBM work (`0.85 * (dense_ms + resident_moe_ms)`), and spilling
    // multi-stage pipelines incur cross-stage L1 wave synchronization when miss service exceeds resident HBM compute.
    const double eff_miss_bw = (!require_full_residency && solo_link_gbs > 0.0)
                                   ? std::max(0.1, 0.80 * (cpu_lane_gbs + solo_link_gbs))
                                   : std::max(0.1, solo_link_gbs);
    const double full_miss_ms = (miss_bytes * 3.4) / (eff_miss_bw * 1e6);
    const double eff_exposure = (in.miss_exposure >= 0.999) ? 0.35 : in.miss_exposure;
    const double raw_miss_ms = full_miss_ms * eff_exposure;
    const double overlap_budget_ms = 0.85 * (dense_ms + resident_moe_ms);
    const double unhidden_miss_ms = std::max(raw_miss_ms, full_miss_ms - overlap_budget_ms);
    const double stall_excess_ms = std::max(0.0, full_miss_ms - overlap_budget_ms);
    const double wave_sync_ms = (eff_k >= 2) ? std::min(1.5, 0.25 * stall_excess_ms) : 0.0;
    s.miss_ms = unhidden_miss_ms + wave_sync_ms + 0.015 * unhidden_miss_ms * unhidden_miss_ms;
  }
  const double nl_d = std::max(1.0, static_cast<double>(in.layers.size()));
  double total_exp_all = 0.0;
  for (const auto& L : in.layers) total_exp_all += static_cast<double>(L.experts);
  const bool asym_cap_tight = require_full_residency && min_vram > 0 && (max_vram > 5 * (min_vram / 4)) &&
                              (total_exp_all > 0.60 * static_cast<double>(eff_k) * static_cast<double>(min_vram));
  const bool spec_full = require_full_residency && (!in.spec_stage_bytes.empty() || in.mtp_last_bytes > 0);
  // Tail-Light Latency-Balanced Layer Split:
  // On the terminal stage (last), LM Head + MTP Drafter + Sampler add ~1.1-1.3 ms of fixed stage work (~2.8-3.4 layer-equivalents).
  // Shifting 2-3 layers off the tail stage onto earlier stages balances per-stage busy time and frees tail VRAM headroom.
  const double first_off = (spec_full && a == 0 && !last && (asym_cap_tight || eff_k >= 5)) ? 0.60 : 0.0;
  const double last_off = (spec_full && last && a > 0)
                              ? (asym_cap_tight ? (eff_k >= 8 ? 2.20 : 1.40) : (eff_k >= 4 ? 2.80 : 2.20))
                              : 0.0;
  const double penult_off = (spec_full && eff_k >= 8 && penult) ? 0.80 : 0.0;
  const double eff_layers = static_cast<double>(b - a) +
                            (require_full_residency
                                 ? (0.05 * (static_cast<double>(b) / nl_d) + first_off + penult_off +
                                    (spec_full ? last_off : (last ? 0.25 : 0.0)))
                                 : (last && mtp > 0 ? 4.5 : (last ? 2.0 : 0.0)));
  const double cap_scale = asym_cap_tight ? std::pow(static_cast<double>(cd.vram) / static_cast<double>(min_vram), 0.85) : 1.0;
  const double bal_weight = (require_full_residency && (!in.spec_stage_bytes.empty() || in.cards.size() >= 4)) ? 0.02 : 1e-4;
  const double bal_ms = bal_weight * (eff_layers * eff_layers) / (std::max(0.25, cd.speed) * std::max(1.0, cap_scale));
  double pen_ms = bal_ms;
  if (require_full_residency && eff_k >= 2 && cd.vram >= 12'000'000'000ull && b > a) {
    // Preserve runtime & prefill headroom on full-residency PP stages: starving a stage below ~1.0 GB
    // (or ~1.8 GB on the terminal Head+MTP+S4-workspace stage) causes dynamic-offload spill and chunk=512 collapse.
    const double free_b = std::max(0.0, expert_left - static_cast<double>(experts));
    const double min_hr = last ? 1.8e9 : 1.0e9;
    if (free_b < min_hr) {
      const double frac = (min_hr - free_b) / min_hr;
      // Bounded tie-break (<= 0.15 ms/stage) so headroom guidance balances near-equal-speed
      // asymmetric rigs (e.g. 16+16+32 GB -> 13+13+22) without distorting steep speed-ratio DP cuts.
      pen_ms += 0.15 * frac * frac;
    }
  }
  const int sat_layer_cap = (!link_disadvantaged && !last && eff_k == 2) ? 26 : ((has_het_links && !link_disadvantaged && !last) ? 26 : 24);
  if (!in.spec_stage_bytes.empty() && !require_full_residency &&
      plan::is_tight_vram_stage(cd.vram) && s.resident < 0.65 && (b - a) > sat_layer_cap) {
    // In L1_PW multi-stage offloading (e.g. PP-2 2x16GB), pushing > 26 layers onto a spilling 16GB stage
    // crosses the S3 CPU worker saturation threshold (fallback chunks spike on back-to-back X+Y windows).
    const double over = static_cast<double>((b - a) - sat_layer_cap);
    pen_ms += 4.0 * over * over;
  }
  if (!in.spec_stage_bytes.empty() && !require_full_residency && min_vram == max_vram && s.resident < 0.999 && b > a) {
    // Latency-balanced pipeline split on equal-VRAM spilling stages (e.g. 2x16GB PP-2):
    // Include the last stage's LM Head + MTP + Drafter busy overhead (~3.2 ms) and penalize per-stage latency variance (T_s^2)
    // so front stages absorb 25~26 layers while the MTP-heavy last stage runs 22~23 layers.
    const double mtp_head_busy_ms = (last && (mtp > 0 || !in.spec_stage_bytes.empty())) ? 3.2 : 0.0;
    const double stage_lat_ms = s.dense_ms + s.miss_ms + mtp_head_busy_ms;
    pen_ms += 0.15 * stage_lat_ms * stage_lat_ms;
  }
  if (!require_full_residency && expert_left > static_cast<double>(experts) && b > a) {
    // In Pass 2 (global offloading regime), any idle VRAM on a full-speed link stage forces an equal number of
    // expert bytes to spill to RAM on other stages. When a stage has a slower link (e.g. PCIe x4 vs x16) or slower compute,
    // allow < 1-layer discrete slack at the 100%-residency boundary so Case 2 can pin it at 0 misses.
    auto layer_need = [&](int idx) -> double {
      const auto& L = in.layers[static_cast<size_t>(idx)];
      if (in.layers.size() < 16) return static_cast<double>(L.experts);
      const uint64_t st_b = L.qsa ? in.kv_per_qsa_layer + in.indexer_ring_per_qsa_layer : in.state_per_gdn_layer;
      return static_cast<double>(L.experts + L.dense + st_b + L.tree_scratch);
    };
    const double next_layer_exp = (b < static_cast<int>(in.layers.size()))
                                      ? layer_need(b)
                                      : (a > 0 ? layer_need(a - 1) : 0.0);
    const double wasted_bytes = expert_left - static_cast<double>(experts);
    const bool allow_slack = link_disadvantaged || speed_disadvantaged || in.layers.size() >= 16;
    if (!speed_disadvantaged && (!allow_slack || wasted_bytes >= next_layer_exp)) {
      pen_ms += (wasted_bytes / 1e9) * 100.0;
    }
  }
  if (dp_penalty_ms) *dp_penalty_ms = pen_ms;
  *ms = s.dense_ms + s.miss_ms + pen_ms;
  return s;
}

thread_local const std::vector<probe::PairTopologyInfo>* tls_topo_pairs = nullptr;

struct ScopedPairTopo {
  const std::vector<probe::PairTopologyInfo>* prev = nullptr;
  explicit ScopedPairTopo(const std::vector<probe::PairTopologyInfo>* p) : prev(tls_topo_pairs) {
    tls_topo_pairs = p;
  }
  void reset(const std::vector<probe::PairTopologyInfo>* p) { tls_topo_pairs = p; }
  ~ScopedPairTopo() { tls_topo_pairs = prev; }
};

const std::vector<probe::PairTopologyInfo>* active_topo_pairs(const PlanIn& in) {
  return !in.topo_pairs.empty() ? &in.topo_pairs : tls_topo_pairs;
}

double pair_p2p_bi_gbs(const std::vector<probe::PairTopologyInfo>* pairs, int dev_a, int dev_b) {
  if (!pairs || dev_a == dev_b) return 0.0;
  for (const auto& p : *pairs) {
    if ((p.dev_a == dev_a && p.dev_b == dev_b) || (p.dev_a == dev_b && p.dev_b == dev_a)) {
      return p.p2p_bi_gbs;
    }
  }
  return 0.0;
}

bool pair_nvlink(const std::vector<probe::PairTopologyInfo>* pairs, int dev_a, int dev_b) {
  if (!pairs || dev_a == dev_b) return false;
  for (const auto& p : *pairs) {
    if ((p.dev_a == dev_a && p.dev_b == dev_b) || (p.dev_a == dev_b && p.dev_b == dev_a)) {
      return p.nvlink_active;
    }
  }
  return false;
}

double stage_hop_ms(const PlanIn& in, int card_a, int card_b) {
  if (card_a == card_b) return 0.0;
  const CardIn& ca = in.cards[static_cast<size_t>(card_a)];
  const CardIn& cb = in.cards[static_cast<size_t>(card_b)];
  if (ca.device >= 0 && ca.device == cb.device) return 0.0;
  const auto* pairs = active_topo_pairs(in);
  const double raw_p2p_bw = pairs
                                ? pair_p2p_bi_gbs(pairs, ca.device, cb.device)
                                : ((ca.p2p_bw_gbs > 0.0 && cb.p2p_bw_gbs > 0.0) ? std::min(ca.p2p_bw_gbs, cb.p2p_bw_gbs) : 0.0);
  const bool has_pair_nvlink = pairs ? pair_nvlink(pairs, ca.device, cb.device) : (ca.nvlink && cb.nvlink);
  const double host_staged_bw = std::min({in.hop_gbs, std::max(0.5, ca.link_gbs), std::max(0.5, cb.link_gbs)});
  const bool degraded_p2p = (raw_p2p_bw > 0.0 && raw_p2p_bw < 0.85 * std::min(ca.link_gbs, cb.link_gbs));
  const double p2p_bw = degraded_p2p ? 0.0 : raw_p2p_bw;
  const double pair_bw = (has_pair_nvlink && !degraded_p2p)
                             ? (p2p_bw > 0.0 ? p2p_bw : 50.0)
                             : (p2p_bw > 0.0 ? p2p_bw : host_staged_bw);
  double h = in.hop_us * 1e-3 + in.rows * 40960.0 / (pair_bw * 1e6);
  const int n0 = ca.numa_node, n1 = cb.numa_node;
  const int p0 = ca.socket_id, p1 = cb.socket_id;
  if (p0 >= 0 && p1 >= 0) {
    if (p0 != p1) h += 0.08;
    else if (n0 >= 0 && n1 >= 0 && n0 != n1) h += 0.02;
  } else if (n0 >= 0 && n1 >= 0 && n0 != n1) {
    h += 0.02;
  }
  return h;
}

bool all_stages_full_resident(const PlanOut& p) {
  if (!p.fits || p.stages.empty()) return false;
  for (const auto& st : p.stages)
    if (st.expert_vram < st.expert_total) return false;
  return true;
}

// Only the already chosen subset/layout is evaluated. The existing subset enumerator and timing order stay unchanged.
void evaluate_startup_budget(const PlanIn& in, PlanOut& out) {
  if (!in.startup_budget) return;
  const auto& cfg = *in.startup_budget;
  plan::Inputs ledger = cfg.ledger;
  ledger.cards.clear();
  ledger.dense = ledger.mtp_bytes = ledger.workspace_bytes = 0;
  ledger.per_card_fixed = 0;
  plan::Candidate placement;
  placement.name = "configured S7 split [calculated]";
  placement.ple_ram = cfg.ple_ram;
  placement.ple_row_cache = cfg.ple_row_cache;
  placement.kv_ctx = ledger.ctx;
  std::vector<int> ids;
  uint64_t auto_nonresident = 0, explicit_ram = 0, requested_explicit_ram = 0;
  uint64_t integrated_used = 0;
  for (const auto& stage : out.stages) {
    const auto& card = in.cards[static_cast<size_t>(stage.card)];
    ledger.cards.push_back({card.vram, card.label, card.integrated});
    ids.push_back(stage.card);
    if (card.integrated) {
      const uint64_t c_used = std::min<uint64_t>(
          card.vram, stage.fixed + stage.dense + stage.state + stage.tree + stage.mtp + stage.workspace + stage.expert_vram);
      integrated_used += c_used;
    }
    auto sat_add_u64 = [](uint64_t a, uint64_t b) -> uint64_t {
      return b > std::numeric_limits<uint64_t>::max() - a ? std::numeric_limits<uint64_t>::max() : a + b;
    };
    ledger.dense += stage.dense;
    ledger.mtp_bytes += stage.mtp;
    ledger.workspace_bytes += stage.fixed + stage.tree + stage.workspace;
    placement.expert_vram = std::min(ledger.routed_expert, sat_add_u64(placement.expert_vram, stage.expert_vram));
    const uint64_t nonresident = stage.expert_total - stage.expert_vram;
    const double stage_ram = in.expert_ram_caps_gb.empty() ? cfg.expert_ram_gb : in.expert_ram_caps_gb.at(static_cast<size_t>(stage.card));
    if (!std::isfinite(stage_ram) || stage_ram < 0.0) {
      auto_nonresident += nonresident;
    } else {
      const double scaled = stage_ram * 1e9;
      const uint64_t req_b = (!std::isfinite(scaled) || scaled >= static_cast<double>(std::numeric_limits<uint64_t>::max()))
                                 ? std::numeric_limits<uint64_t>::max()
                                 : static_cast<uint64_t>(scaled);
      requested_explicit_ram = sat_add_u64(requested_explicit_ram, req_b);
      explicit_ram += std::min(nonresident, req_b);
    }
  }
  auto sat_add = [](uint64_t a, uint64_t b) -> uint64_t {
    return b > std::numeric_limits<uint64_t>::max() - a ? std::numeric_limits<uint64_t>::max() : a + b;
  };
  placement.mtp = ledger.mtp_bytes ? plan::MtpMode::Body : plan::MtpMode::Off;
  const uint64_t eff_ram_res = (ledger.ram_total > 0)
                                   ? std::min<uint64_t>(ledger.ram_reserved,
                                                        std::max<uint64_t>(std::min<uint64_t>(512000000ull, ledger.ram_total / 2),
                                                                           (ledger.ram_total / 30) * 7))
                                   : ledger.ram_reserved;
  const uint64_t raw_ram_have = ledger.ram_available ? std::min(ledger.ram_total, ledger.ram_available + eff_ram_res) : ledger.ram_total;
  const uint64_t stage_ram_have = raw_ram_have > integrated_used ? raw_ram_have - integrated_used : 0;
  const uint64_t eval_ram_have = plan::evaluate(ledger, placement).ram_have;
  const uint64_t ram_have = std::min(stage_ram_have, eval_ram_have);
  const uint64_t embd_ram = ram_have > eff_ram_res + ledger.host_fixed
                                ? std::min(ledger.token_embd, ram_have - eff_ram_res - ledger.host_fixed)
                                : 0;
  const uint64_t host_base_need = eff_ram_res + ledger.host_fixed + embd_ram + placement.kv_ram + placement.state_ram;
  const uint64_t base_plus_req = sat_add(host_base_need, requested_explicit_ram);
  const uint64_t avail_for_exp_and_ple = ram_have > base_plus_req ? ram_have - base_plus_req : 0;
  if (cfg.ple_row_cache) {
    const uint64_t avail_exp = avail_for_exp_and_ple > placement.ple_ram ? avail_for_exp_and_ple - placement.ple_ram : 0;
    placement.expert_ram = explicit_ram + std::min(auto_nonresident, avail_exp);
    const uint64_t rem_after_exp = avail_for_exp_and_ple > placement.expert_ram ? avail_for_exp_and_ple - placement.expert_ram : 0;
    if (requested_explicit_ram == 0 && placement.expert_ram >= auto_nonresident && rem_after_exp >= ledger.ple_table) {
      placement.ple_row_cache = false;
      placement.ple_ram = ledger.ple_table;
    }
  } else {
    const uint64_t auto_taken = std::min(auto_nonresident, avail_for_exp_and_ple);
    placement.expert_ram = explicit_ram + auto_taken;
    const uint64_t rem_after_exp = avail_for_exp_and_ple > auto_taken ? avail_for_exp_and_ple - auto_taken : 0;
    placement.ple_ram = std::min(ledger.ple_table, rem_after_exp);
  }
  const uint64_t host_fixed_need = sat_add(host_base_need, placement.ple_ram);
  auto status = plan::classify(ledger, placement, cfg.policy);
  status.cards = std::move(ids);
  if (integrated_used > 0 && status.budget.ram_have > stage_ram_have) {
    status.budget.ram_have = stage_ram_have;
    if (status.budget.ram_need > status.budget.ram_have) {
      status.budget.fits = false;
      status.feasible = false;
    }
  }
  const uint64_t fixed_plus_req = sat_add(host_fixed_need, requested_explicit_ram);
  if (fixed_plus_req > ram_have) {
    status.feasible = false;
    status.budget.fits = false;
    status.budget.ram_need = fixed_plus_req;
    status.guidance.push_back("explicit stage expert RAM pool caps exceed available host RAM");
  }
  if (!cfg.runtime_options_supported || (status.budget.ssd_expert && !cfg.expert_ssd_supported)) {
    status.feasible = false;
    status.budget.execution_supported = false;
    status.guidance.push_back("configured S3/tier options cannot execute this expert SSD share");
  }
  status.budget.notes.push_back("S7 calculated startup budget; fixed/workspace assumptions are not actual-stage admission");
  out.startup = std::move(status);
  if (!out.startup->feasible) {
    out.fits = false;
    out.why = std::format("whole startup budget: VRAM {:.2f}/{:.2f} GB, RAM {:.2f}/{:.2f} GB, regime {}", 
        out.startup->budget.vram_need / 1e9, out.startup->budget.vram_have / 1e9,
        out.startup->budget.ram_need / 1e9, out.startup->budget.ram_have / 1e9, out.startup->budget.regime);
    for (const auto& note : out.startup->guidance) out.why += "; " + note;
  }
}

void measure_spec_ranges(PlanIn& in, const gguf::ModelFiles& mf, const model::ModelBinding& mb,
                         const gpu::Config& base, const spec::SpecConfig& spec_cfg) {
  if (base.spec_stage) fail("s7: automatic S2 sizing requires the unprepared base config");
  // Pure TP+EP uses spec_measure_tp_fn only and never inspects O(L^2) PP spec_stage_bytes.
  // For PP/Auto/Hybrid, deduplicate identical card profiles (label, arch_cc, vram, integrated)
  // so homogeneous N-GPU nodes measure each [a, b) layer range once instead of N times.
  if (in.parallel_mode != ParallelMode::TpEp) {
    using CardSig = std::tuple<std::string, int, uint64_t, bool>;
    std::map<CardSig, int> rep_dev_by_sig;
    for (const auto& card : in.cards) {
      const CardSig sig{card.label, card.arch_cc, card.vram, card.integrated};
      auto it_rep = rep_dev_by_sig.find(sig);
      if (it_rep != rep_dev_by_sig.end()) {
        const int rep_dev = it_rep->second;
        if (rep_dev != card.device) {
          for (int a = 0; a < mb.hp.n_layer; ++a)
            for (int b = a + 1; b <= mb.hp.n_layer; ++b)
              in.spec_stage_bytes[{card.device, a, b}] = in.spec_stage_bytes[{rep_dev, a, b}];
        }
        continue;
      }
      rep_dev_by_sig[sig] = card.device;
      const char* ppl_env = std::getenv("VX_PP_LANES");
      const bool ppl_on = !ppl_env || !*ppl_env || std::atoi(ppl_env) != 0;
      spec::SpecConfig range_sc = spec_cfg;
      if (in.cards.size() >= 2 && range_sc.l1_pw < 0) {
        const char* e = std::getenv("VX_L1_PW");
        std::string es = (e && *e) ? std::string(e) : std::string();
        for (char& ch : es)
          if (ch >= 'A' && ch <= 'Z') ch = static_cast<char>(ch - 'A' + 'a');
        if (!es.empty() && es != "auto") {
          range_sc.l1_pw = std::atoi(e);
          range_sc.l1_pw_auto = false;
        } else {
          range_sc.l1_pw = 1;
          range_sc.l1_pw_auto = true;
        }
      }
      range_sc.pp_lanes_budget = (in.parallel_mode != ParallelMode::Hybrid) && (in.cards.size() >= 2) && ppl_on &&
                                 base.max_requests >= 2 && base.sel.mode == kern::Mode::Default &&
                                 !base.sel.require_batch_invariance;
      for (int a = 0; a < mb.hp.n_layer; ++a)
        for (int b = a + 1; b <= mb.hp.n_layer; ++b) {
          gpu::Config cfg = base;
          cfg.device = card.device;
          cfg.card.vram = card.vram;
          cfg.layer_begin = a;
          cfg.layer_end = b;
          const auto ledger = spec::internal::measure_stage(mf, mb, cfg, range_sc);
          if (ledger.device != cfg.device || ledger.layer_begin != a || ledger.layer_end != b ||
              ledger.last_stage != (b == mb.hp.n_layer) || ledger.mtp_bytes > ledger.total_device_bytes ||
              (b != mb.hp.n_layer && (ledger.has_drafter || ledger.mtp_bytes)))
            fail("s7: S2 allocation size does not match device {} layers [{}, {})", cfg.device, a, b);
          in.spec_stage_bytes[{cfg.device, a, b}] = {ledger.total_device_bytes - ledger.mtp_bytes, ledger.mtp_bytes};
        }
    }
  }
  using TpSpecKey = std::tuple<int, uint64_t, int, int, bool, int, bool>;
  auto tp_cache = std::make_shared<std::map<TpSpecKey, SpecStageBytes>>();
  in.spec_measure_tp_fn = [&mf, &mb, base, spec_cfg, tp_cache](
      int dev, uint64_t card_vram, int lb, int le, int ep_rank, int ep_world, bool is_hybrid) -> SpecStageBytes {
    const bool is_last_rank = (ep_rank + 1 == ep_world);
    const TpSpecKey key{dev, card_vram, lb, le, is_last_rank, ep_world, is_hybrid};
    if (auto it = tp_cache->find(key); it != tp_cache->end()) return it->second;
    gpu::Config cfg = base;
    cfg.device = dev;
    cfg.card.vram = card_vram;
    cfg.layer_begin = lb;
    cfg.layer_end = le;
    cfg.ep_rank = ep_rank;
    cfg.ep_world = ep_world;
    if (std::find(cfg.tracks_off.begin(), cfg.tracks_off.end(), "s3") == cfg.tracks_off.end())
      cfg.tracks_off.push_back("s3");
    spec::SpecConfig stage_sc = spec_cfg;
    if (is_hybrid) {
      if (cfg.prefill_workspace_bytes < 0) cfg.prefill_workspace_bytes = 0;
      if (stage_sc.l1_pw < 0) {
        const char* e = std::getenv("VX_L1_PW");
        std::string es = (e && *e) ? std::string(e) : std::string();
        for (char& ch : es) if (ch >= 'A' && ch <= 'Z') ch = static_cast<char>(ch - 'A' + 'a');
        if (!es.empty() && es != "auto") {
          stage_sc.l1_pw = std::atoi(e);
          stage_sc.l1_pw_auto = false;
        } else {
          stage_sc.l1_pw = 1;
          stage_sc.l1_pw_auto = true;
        }
      }
    } else {
      stage_sc.l1_pw = 0;
      stage_sc.l1_pw_auto = false;
    }
    if (le < mb.hp.n_layer) {
      stage_sc.drafter.clear();
      stage_sc.draft_vocab.clear();
      stage_sc.device_sampler = false;
    }
    const auto ledger = spec::internal::measure_stage(mf, mb, cfg, stage_sc);
    const SpecStageBytes res{ledger.total_device_bytes - ledger.mtp_bytes, ledger.mtp_bytes};
    (*tp_cache)[key] = res;
    return res;
  };
  in.rows = std::min(spec_cfg.max_rows, base.max_rows);
}

PlanOut plan_split_pass(const PlanIn& in, const std::vector<int>& raw_order, bool require_full_residency) {
  const int raw_K = static_cast<int>(raw_order.size()), NL = static_cast<int>(in.layers.size());
  PlanOut out;
  if (raw_K < 1) {
    out.why = "no cards";
    return out;
  }
  if (NL < 1) {
    out.why = "no layers";
    return out;
  }
  std::vector<int> order = raw_order;
  if (raw_K > NL) {
    // Cap stage count per replica to NL (48 layers): select the top NL cards by (vram, link_gbs, speed)
    // while preserving their relative stage order from `raw_order`.
    std::vector<size_t> rank_idx(static_cast<size_t>(raw_K));
    for (int i = 0; i < raw_K; ++i) rank_idx[static_cast<size_t>(i)] = static_cast<size_t>(i);
    std::stable_sort(rank_idx.begin(), rank_idx.end(), [&](size_t ia, size_t ib) {
      const CardIn& ca = in.cards[static_cast<size_t>(raw_order[ia])];
      const CardIn& cb = in.cards[static_cast<size_t>(raw_order[ib])];
      const int64_t la = llround_clamped(ca.link_gbs * 1e4), lb = llround_clamped(cb.link_gbs * 1e4);
      const int64_t sa = llround_clamped(ca.speed * 1e4), sb = llround_clamped(cb.speed * 1e4);
      return std::make_tuple(ca.vram, la, sa) > std::make_tuple(cb.vram, lb, sb);
    });
    rank_idx.resize(static_cast<size_t>(NL));
    std::sort(rank_idx.begin(), rank_idx.end());
    order.clear();
    order.reserve(static_cast<size_t>(NL));
    for (size_t idx : rank_idx) order.push_back(raw_order[idx]);
  }
  const int K = static_cast<int>(order.size());
  const double inf = std::numeric_limits<double>::infinity();
  const bool use_l1_blend = (in.requests <= 1 && in.layers.size() >= 16 && !in.spec_stage_bytes.empty() && K >= 2);
  const bool dp_l1_blend = use_l1_blend && !require_full_residency;
  struct PrefixCand {
    double cost = 0.0;
    double sum_stage_ms = 0.0;
    double max_stage_ms = 0.0;
    double sum_hop_ms = 0.0;
    double sum_pen_ms = 0.0;
    std::vector<int> cuts;
    std::map<int, std::pair<double, double>> grp_state;  // grp -> (sum_bw, sum_miss_ms)
  };
  auto dominates = [dp_l1_blend](const PrefixCand& a, const PrefixCand& b) {
    if (a.cost > b.cost + 1e-12) return false;
    if (dp_l1_blend && (a.max_stage_ms > b.max_stage_ms + 1e-12 || a.sum_stage_ms > b.sum_stage_ms + 1e-12)) return false;
    for (const auto& [g, av] : a.grp_state) {
      if (av.first <= 1e-12 && av.second <= 1e-12) continue;
      const auto it = b.grp_state.find(g);
      if (it == b.grp_state.end()) return false;
      if (av.first > it->second.first + 1e-12 || av.second > it->second.second + 1e-12) return false;
    }
    return true;
  };
  // dp[k][j]: Pareto-optimal prefixes covering the first j layers on the first k cards of `order`
  std::vector<std::vector<std::vector<PrefixCand>>> dp(
      static_cast<size_t>(K + 1), std::vector<std::vector<PrefixCand>>(static_cast<size_t>(NL + 1)));
  dp[0][0].push_back(PrefixCand{0.0, 0.0, 0.0, 0.0, 0.0, {0}, {}});
  std::string why;
  for (int k = 1; k <= K; ++k) {
    const int c_curr = order[static_cast<size_t>(k - 1)];
    const CardIn& cd_curr = in.cards[static_cast<size_t>(c_curr)];
    const double hop_k = k > 1 ? stage_hop_ms(in, order[static_cast<size_t>(k - 2)], c_curr) : 0.0;
    auto group_in_suffix = [&](int grp) {
      for (int f = k; f < K; ++f) {
        const CardIn& cf = in.cards[static_cast<size_t>(order[static_cast<size_t>(f)])];
        if (cf.upstream_group == grp && cf.upstream_cap_gbs > 0.0) return true;
      }
      return false;
    };
    for (int j = k; j <= NL - (K - k); ++j)
      for (int i = k - 1; i < j; ++i) {
        if (dp[static_cast<size_t>(k - 1)][static_cast<size_t>(i)].empty()) continue;
        double ms = 0;
        double pen_ms = 0;
        std::string w;
        const StagePlan st_curr = stage_cost(in, c_curr, i, j, j == NL, &ms, &w, require_full_residency, &pen_ms, k == K - 1, K, &order);
        if (ms == inf) {
          if (why.empty()) why = w;
          continue;
        }
        const bool curr_active_grp = !require_full_residency && cd_curr.upstream_group >= 0 &&
                                     cd_curr.upstream_cap_gbs > 0.0 && st_curr.expert_vram < st_curr.expert_total;
        const int grp = cd_curr.upstream_group;
        const double cap_gbs = cd_curr.upstream_cap_gbs;
        const double solo_curr = curr_active_grp ? std::min(cd_curr.link_gbs, cap_gbs) : 0.0;
        for (const auto& prev : dp[static_cast<size_t>(k - 1)][static_cast<size_t>(i)]) {
          double group_delta_ms = 0.0;
          if (curr_active_grp) {
            const auto it = prev.grp_state.find(grp);
            if (it != prev.grp_state.end() && it->second.first > 0.0) {
              const double prev_sum_bw = it->second.first;
              const double prev_sum_miss_ms = it->second.second;
              const double prev_scale = std::max(1.0, prev_sum_bw / cap_gbs);
              const double new_scale = std::max(1.0, (prev_sum_bw + solo_curr) / cap_gbs);
              group_delta_ms = new_scale * (prev_sum_miss_ms + st_curr.miss_ms) - prev_scale * prev_sum_miss_ms - st_curr.miss_ms;
            }
          }
          const double stage_raw_ms = st_curr.dense_ms + st_curr.miss_ms + group_delta_ms;
          PrefixCand cand;
          cand.sum_stage_ms = prev.sum_stage_ms + stage_raw_ms;
          cand.max_stage_ms = std::max(prev.max_stage_ms, stage_raw_ms);
          cand.sum_hop_ms = prev.sum_hop_ms + hop_k;
          cand.sum_pen_ms = prev.sum_pen_ms + pen_ms;
          if (dp_l1_blend) {
            const double eff_k_step = static_cast<double>(k);
            cand.cost = 0.65 * cand.max_stage_ms * eff_k_step + 0.35 * cand.sum_stage_ms + cand.sum_hop_ms + cand.sum_pen_ms;
          } else {
            cand.cost = prev.cost + ms + group_delta_ms + hop_k;
          }
          cand.cuts = prev.cuts;
          cand.cuts.push_back(j);
          for (const auto& [g, gv] : prev.grp_state)
            if (group_in_suffix(g)) cand.grp_state[g] = gv;
          if (curr_active_grp && group_in_suffix(grp)) {
            auto& entry = cand.grp_state[grp];
            entry.first += solo_curr;
            entry.second += st_curr.miss_ms;
          }
          auto& bucket = dp[static_cast<size_t>(k)][static_cast<size_t>(j)];
          bool dominated = false;
          for (const auto& ex : bucket)
            if (dominates(ex, cand)) {
              dominated = true;
              break;
            }
          if (dominated) continue;
          bucket.erase(std::remove_if(bucket.begin(), bucket.end(), [&](const PrefixCand& ex) { return dominates(cand, ex); }),
                       bucket.end());
          bucket.push_back(std::move(cand));
          constexpr size_t kMaxParetoBucket = 16;
          if (bucket.size() > kMaxParetoBucket) {
            std::stable_sort(bucket.begin(), bucket.end(),
                             [](const PrefixCand& a, const PrefixCand& b) { return a.cost < b.cost; });
            bucket.resize(kMaxParetoBucket);
          }
        }
      }
  }
  if (dp[static_cast<size_t>(K)][static_cast<size_t>(NL)].empty()) {
    out.why = why.empty() ? "no split fits" : why;
    return out;
  }
  out.fits = true;
  const auto& best = *std::min_element(
      dp[static_cast<size_t>(K)][static_cast<size_t>(NL)].begin(),
      dp[static_cast<size_t>(K)][static_cast<size_t>(NL)].end(),
      [](const PrefixCand& a, const PrefixCand& b) { return a.cost < b.cost; });
  for (int k = 1; k <= K; ++k) {
    const int i = best.cuts[static_cast<size_t>(k - 1)];
    const int j = best.cuts[static_cast<size_t>(k)];
    double ms = 0;
    out.stages.push_back(stage_cost(in, order[static_cast<size_t>(k - 1)], i, j, j == NL, &ms, nullptr, require_full_residency, nullptr, k == K - 1, K, &order));
  }
  // Apply shared upstream_group bandwidth cap only across stages that simultaneously have miss_bytes > 0.
  std::map<int, std::vector<size_t>> active_by_group;
  for (size_t si = 0; si < out.stages.size(); ++si) {
    const CardIn& cd = in.cards[static_cast<size_t>(out.stages[si].card)];
    if (cd.upstream_group >= 0 && cd.upstream_cap_gbs > 0.0 && out.stages[si].expert_vram < out.stages[si].expert_total) {
      active_by_group[cd.upstream_group].push_back(si);
    }
  }
  for (const auto& [grp, idxs] : active_by_group) {
    if (idxs.size() < 2) continue;  // 0 or 1 active miss stage in the PLX group -> no contention!
    double sum_bw = 0.0, cap_gbs = 0.0;
    for (size_t si : idxs) {
      const CardIn& cd = in.cards[static_cast<size_t>(out.stages[si].card)];
      cap_gbs = cd.upstream_cap_gbs;
      sum_bw += std::min(cd.link_gbs, cd.upstream_cap_gbs);
    }
    if (cap_gbs > 0.0 && sum_bw > cap_gbs) {
      const double scale = sum_bw / cap_gbs;
      for (size_t si : idxs) out.stages[si].miss_ms *= scale;
    }
  }
  double sum_stage_ms = 0.0;
  double max_stage_ms = 0.0;
  double sum_hop_ms = 0.0;
  for (size_t si = 0; si < out.stages.size(); ++si) {
    const double st_ms = out.stages[si].dense_ms + out.stages[si].miss_ms;
    sum_stage_ms += st_ms;
    max_stage_ms = std::max(max_stage_ms, st_ms);
    if (si > 0) sum_hop_ms += stage_hop_ms(in, out.stages[si - 1].card, out.stages[si].card);
  }
  out.token_ms = sum_stage_ms + sum_hop_ms;
  (void)max_stage_ms;
  evaluate_startup_budget(in, out);
  return out;
}

}  // namespace

std::string PlanOut::describe(const PlanIn& in) const {
  if (!fits) return "does not fit: " + why;
  const char* mode_tag = mode == ParallelMode::TpEp ? "tp_ep " : (mode == ParallelMode::Hybrid ? "hybrid " : "");
  std::string s = std::format("{:.2f} ms/token [{}{}]:", token_ms, mode_tag, "model");
  for (const auto& st : stages) {
    const CardIn& c = in.cards[static_cast<size_t>(st.card)];
    s += std::format(" | dev {} [{},{}) f {:.2f} h {:.3f} dense {:.2f} + miss {:.2f} ms", c.device, st.layer_begin, st.layer_end, st.resident,
                     st.hit, st.dense_ms, st.miss_ms);
  }
  s += "\n    ledger per card (GB): card | fixed + dense + state + Tree + MTP + workspace = held | expert cache / its layers' experts";
  for (const auto& st : stages) {
    const CardIn& c = in.cards[static_cast<size_t>(st.card)];
    s += std::format("\n    dev {} ({:.1f} GB) | {:.2f} + {:.2f} + {:.2f} + {:.2f} + {:.2f} + {:.2f} = {:.2f} | {:.2f} / {:.2f}", c.device, c.vram / 1e9,
                     st.fixed / 1e9, st.dense / 1e9, st.state / 1e9, st.tree / 1e9, st.mtp / 1e9, st.workspace / 1e9,
                     (st.fixed + st.dense + st.state + st.tree + st.mtp + st.workspace) / 1e9, st.expert_vram / 1e9, st.expert_total / 1e9);
  }
  if (!stages.empty()) {
    const bool full_res = all_stages_full_resident(*this);
    bool any_pinned_full = false, any_offload = false;
    std::map<int, std::pair<int, double>> grp_active;
    for (const auto& st : stages) {
      const CardIn& c = in.cards[static_cast<size_t>(st.card)];
      if (st.expert_vram >= st.expert_total) any_pinned_full = true;
      else any_offload = true;
      if (c.upstream_group >= 0 && c.upstream_cap_gbs > 0.0) {
        auto& entry = grp_active[c.upstream_group];
        entry.second = c.upstream_cap_gbs;
        if (st.expert_vram < st.expert_total) ++entry.first;
      }
    }
    const char* case_tag = full_res ? (stages.size() == 1 ? "Case 4 (single/subset 100% VRAM full-load, 0 misses)"
                                                          : "Case 1 (multi-card 100% VRAM full-load, 0 misses, full-load-first)")
                                    : (any_pinned_full && any_offload
                                           ? "Case 2 (asymmetric offload: sub-card 100% resident 0 misses, fast link pulls misses)"
                                           : "Case 3 (balanced multi-stage offload across links)");
    const CardIn& last_c = in.cards[static_cast<size_t>(stages.back().card)];
    s += std::format("\n    multi-arch policy: {}; Head+MTP on last stage dev {} (speed {:.2f}, {:.1f} GB)", case_tag, last_c.device,
                     last_c.speed, last_c.vram / 1e9);
    for (const auto& [grp, info] : grp_active) {
      if (info.first <= 1)
        s += std::format("; PLX/upstream grp {} ({} active miss stage -> no double penalty, full {:.2f} GB/s)", grp, info.first, info.second);
      else
        s += std::format("; PLX/upstream grp {} ({} active miss stages sharing {:.2f} GB/s cap)", grp, info.first, info.second);
    }
  }
  if (startup) {
    const auto& b = startup->budget;
    s += std::format("\n    whole budget [calculated]: {} property {} VRAM {:.2f}/{:.2f} GB RAM {:.2f}/{:.2f} GB SSD expert {:.2f} PLE {:.2f} KV {:.2f} GB; actual stage admission is separate",
        b.regime, startup->property, b.vram_need / 1e9, b.vram_have / 1e9, b.ram_need / 1e9, b.ram_have / 1e9,
        b.ssd_expert / 1e9, b.ssd_ple / 1e9, b.ssd_kv / 1e9);
  }
  return s;
}

PlanIn plan_input(const gguf::ModelFiles& mf, const model::ModelBinding& mb, const std::vector<CardIn>& cards, int ctx, int requests,
                  int kv_bytes_per_elem, std::optional<KvMode> kv_mode) {
  (void)mf;
  PlanIn in;
  in.cards = cards;
  in.context = ctx;
  in.requests = requests;
  in.kv_bytes_per_elem = kv_bytes_per_elem;
  in.kv_mode = kv_mode;
  const int NL = mb.hp.n_layer;
  in.k_heads = mb.hp.ssm_group;
  in.v_heads = mb.hp.ssm_dt_rank;
  in.q_heads = mb.hp.n_head;
  in.kv_heads = mb.hp.n_head_kv;
  in.hc_count = mb.hp.hc_count;
  in.vocab = mb.hp.n_vocab;
  in.vd = (mb.hp.ssm_dt_rank > 0) ? (mb.hp.ssm_inner / mb.hp.ssm_dt_rank) : 0;
  in.hd = mb.hp.key_length;
  in.layers.assign(static_cast<size_t>(NL), {});
  for (int l = 0; l < NL; ++l) in.layers[static_cast<size_t>(l)].qsa = mb.kinds[static_cast<size_t>(l)] == model::LayerKind::QSA;
  const char* env_shc_in = std::getenv("VX_TP_SHARD_HC");
  const bool shc_in = env_shc_in && *env_shc_in && std::atoi(env_shc_in) != 0;
  auto is_tp_sharded_dense = [shc_in](const std::string& name) {
    if (name.find("attn_qkv") != std::string::npos || name.find("attn_gate") != std::string::npos ||
        name.find("ssm_alpha") != std::string::npos || name.find("ssm_beta") != std::string::npos ||
        name.find("ssm_out") != std::string::npos || name.find("ssm_conv1d") != std::string::npos ||
        name.find("attn_q.") != std::string::npos || name.find("attn_k.") != std::string::npos ||
        name.find("attn_v.") != std::string::npos || name.find("attn_output") != std::string::npos ||
        name.ends_with(".attn_q") || name.ends_with(".attn_k") || name.ends_with(".attn_v") ||
        name.find("ffn_gate_shexp") != std::string::npos || name.find("ffn_up_shexp") != std::string::npos ||
        name.find("ffn_down_shexp") != std::string::npos ||
        name.find("ffn_up.") != std::string::npos || name.find("ffn_down.") != std::string::npos ||
        name.ends_with(".ffn_up") || name.ends_with(".ffn_down") ||
        name.find("ffn_routed_down") != std::string::npos || name.find("ffn_routed_up") != std::string::npos)
      return true;
    if (shc_in && (name.find("hc_attn_down") != std::string::npos || name.find("hc_attn_up") != std::string::npos ||
                   name.find("hc_attn_inject") != std::string::npos || name.find("hc_ffn_down") != std::string::npos ||
                   name.find("hc_ffn_up") != std::string::npos || name.find("hc_ffn_inject") != std::string::npos))
      return true;
    return false;
  };
  in.has_hc_q8_info = true;
  auto hc_q8_bf16_savings = [&](const gguf::TensorInfo& ti) -> uint64_t {
    if (ti.type != static_cast<uint32_t>(vx::GgmlType::BF16) || ti.shape.size() < 2) return 0ull;
    const uint64_t nc = ti.shape[0];
    if (nc == 0 || (nc % 32ull) != 0 || (ti.n_elems % 32ull) != 0) return 0ull;
    const uint64_t nr = ti.n_elems / nc;
    const std::string& tn = ti.name;
    if (tn.find("hc_") == std::string::npos) return 0ull;
    const uint64_t hc = static_cast<uint64_t>(std::max(0, mb.hp.hc_count));
    const bool merged_down = (tn.ends_with("_down_inject.weight") || tn.ends_with("_down_inject")) && nr > hc;
    const bool hc_du = merged_down || tn.ends_with("_down.weight") || tn.ends_with("_up.weight") ||
                       tn.ends_with("_down") || tn.ends_with("_up");
    if (!hc_du) return 0ull;
    const uint64_t eff_rows = (merged_down && hc > 0 && nr > hc) ? (nr - hc) : nr;
    const uint64_t ne = nc * eff_rows;
    if ((ne % 32ull) != 0) return 0ull;
    const uint64_t raw_b = ne * 2ull;
    const uint64_t q8_b = (ne / 32ull) * 34ull;
    return raw_b > q8_b ? (raw_b - q8_b) : 0ull;
  };
  for (const auto& t : mb.tensors) {
    if (t.category == model::Category::RoutedExpert && t.layer >= 0 && t.layer < NL) in.layers[static_cast<size_t>(t.layer)].experts += t.info->nbytes;
    else if (t.category == model::Category::Dense) {
      const uint64_t q8_save = hc_q8_bf16_savings(*t.info);
      if (t.layer >= 0 && t.layer < NL) {
        in.layers[static_cast<size_t>(t.layer)].dense += t.info->nbytes;
        if (is_tp_sharded_dense(t.info->name)) in.layers[static_cast<size_t>(t.layer)].dense_sharded += t.info->nbytes;
        in.layers[static_cast<size_t>(t.layer)].hc_q8_save += q8_save;
      } else if (t.layer < 0) {
        in.head_bytes += t.info->nbytes;
        in.head_hc_q8_save += q8_save;
      }
    }
  }
  for (auto& L : in.layers) {
    L.blob = (mb.hp.n_expert > 0 && L.experts > 0) ? (L.experts / static_cast<uint64_t>(mb.hp.n_expert)) : 0;
  }
  if (!mb.hp.ple_layers.empty()) in.ple_layer = mb.hp.ple_layers[0];
  plan::StateConfig sc;
  sc.ctx = ctx;
  sc.requests = requests;
  sc.n_used = mb.hp.n_expert_used;
  sc.n_expert = mb.hp.n_expert;
  if (kv_mode.has_value()) {
    sc.set_kv(*kv_mode);
  } else {
    sc.kv_k_bytes = kv_bytes_per_elem;
    sc.kv_v_bytes = kv_bytes_per_elem;
  }
  const auto shape = plan::state_shape(mb);
  const auto sb = plan::state_bytes(shape, sc);
  if (shape.n_qsa) {
    in.kv_per_qsa_layer = sb.kv_per_request * static_cast<uint64_t>(requests) / static_cast<uint64_t>(shape.n_qsa);
    in.indexer_ring_per_qsa_layer = sb.ring_per_request * static_cast<uint64_t>(requests) / static_cast<uint64_t>(shape.n_qsa);
  }
  in.ple_history_bytes = sb.ple_per_request * static_cast<uint64_t>(requests);
  if (shape.n_gdn)
    in.state_per_gdn_layer = (sb.gdn_per_request + sb.conv_per_request) * static_cast<uint64_t>(requests) / static_cast<uint64_t>(shape.n_gdn);
  in.n_used = mb.hp.n_expert_used;
  // h(f) from the expert market's measured hit rates (N = 1, leave-one-out popularity across benchmark prompts):
  // f 0.212 -> 0.783 (16 GB SXM2), f 0.52 -> 0.873 (32 GB SXM2); static trace replay
  // (plan::default_hit_curve: 0.82 / 0.95 there) was optimistic by 2-3x in misses. Between and above: linear to (1, 1).
  in.hit = {{0.0, 0.0}, {0.05, 0.45}, {0.212, 0.783}, {0.52, 0.873}, {0.8, 0.95}, {1.0, 1.0}};
  return in;
}

void configure_startup_budget(PlanIn& in, const gguf::ModelFiles& mf, const model::ModelBinding& mb,
                              const std::map<std::string, std::string>& options, const gpu::Config* base) {
  auto get = [&](const char* key, const std::string& fallback) {
    const auto it = options.find(key); return it == options.end() ? fallback : it->second;
  };
  gpu::Config cfg = base ? *base : gpu::Config{};
  if (options.count("opt-in") || options.count("disable")) {
    kern::validate_selection_csv(get("opt-in", ""), options.count("opt-in") != 0,
                                 get("disable", ""), options.count("disable") != 0);
  }
  if (!base) {
    cfg.expert_vram_gb = parse_double_strict(get("expert-vram-gb", std::to_string(cfg.expert_vram_gb)), "--expert-vram-gb");
    cfg.expert_ram_gb = parse_double_strict(get("expert-ram-gb", std::to_string(cfg.expert_ram_gb)), "--expert-ram-gb");
    cfg.ple_cache_gb = parse_double_strict(get("ple-cache-gb", std::to_string(cfg.ple_cache_gb)), "--ple-cache-gb");
    cfg.ple_direct = get("ple-direct", cfg.ple_direct ? "1" : "0") != "0";
    if (options.count("mode")) {
      const kern::ModePreset mp = kern::parse_mode_preset(get("mode", "default"), "--mode");
      cfg.sel.mode = mp.mode;
      cfg.sel.fast_preset = mp.fast_preset;
      cfg.sel.lossless_preset = mp.lossless_alias;
    }
    if (options.count("opt-in")) cfg.sel.opt_in = kern::split_selection_csv(get("opt-in", ""), "--opt-in");
    const std::string dis = get("disable", "");
    if (options.count("disable") && dis != "none") cfg.sel.disable = kern::split_selection_csv(dis, "--disable");
    if (const auto it = options.find("track-opt"); it != options.end() && it->second.starts_with("s3:"))
      cfg.track_opts["s3"] = it->second.substr(3);
    if (options.count("track-off")) cfg.tracks_off = split_str(get("track-off", ""), ',');
  }
  kern::validate_selection_options(cfg.sel);
  if (options.count("kv")) {
    const std::string kv_opt = get("kv", "");
    if (!kv_opt.empty() && kv_opt != "auto") {
      const auto parsed = parse_kv_mode(kv_opt);
      if (!parsed.has_value()) fail("--kv {}: expected f16, k32, f32, i8, q4, or auto", kv_opt);
      cfg.kv_mode = parsed;
    }
  }
  if (in.kv_mode.has_value() && !cfg.kv_mode.has_value()) cfg.kv_mode = in.kv_mode;
  std::map<std::string, std::string> s3;
  if (cfg.track_opts.count("s3"))
    for (const auto& text : split_str(cfg.track_opts.at("s3"), ';')) {
      if (text.empty()) continue;
      const size_t equals = text.find('=');
      s3[text.substr(0, equals)] = equals == std::string::npos ? "1" : text.substr(equals + 1);
    }
  const double vram_gb = s3.count("vram_gb") ? parse_double_strict(s3.at("vram_gb"), "s3:vram_gb") : cfg.expert_vram_gb;
  const double ram_gb = s3.count("ram_gb") ? parse_double_strict(s3.at("ram_gb"), "s3:ram_gb") : cfg.expert_ram_gb;
  auto valid_gb = [](double value) {
    return std::isfinite(value) && (value < 0.0 || value <= 1e6);
  };
  if (!valid_gb(vram_gb) || !valid_gb(ram_gb) || !valid_gb(cfg.ple_cache_gb) || cfg.ple_cache_gb < 0)
    fail("s7: invalid configured startup memory budget");
  StartupBudgetIn budget;
  plan::StateConfig state;
  state.ctx = in.context; state.requests = in.requests;
  state.kv_k_bytes = state.kv_v_bytes = in.kv_bytes_per_elem;
  const char* env_kv_dtype = std::getenv("VX_KV_DTYPE");
  if (base || cfg.kv_mode.has_value() || options.count("kv") || options.count("mode") || options.count("opt-in") ||
      options.count("disable") || (env_kv_dtype && *env_kv_dtype)) {
    const KvMode km = gpu::resolve_kv_mode(cfg);
    state.set_kv(km);
  }
  const auto shape = plan::state_shape(mb);
  const auto state_budget = plan::state_bytes(shape, state);
  if (shape.n_qsa)
    in.kv_per_qsa_layer = state_budget.kv_per_request * static_cast<uint64_t>(in.requests) / static_cast<uint64_t>(shape.n_qsa);
  budget.ledger = state.kv_mode.has_value() ? plan::inputs_from_model(mb, *state.kv_mode)
                                            : plan::inputs_from_model(mb, state.kv_k_bytes, state.kv_v_bytes);
  budget.ledger.kv_bytes_per_token = state_budget.kv_per_token;  // includes the existing q8 scale term
  budget.ledger.ctx = in.context; budget.ledger.requests = in.requests;
  budget.ledger.per_card_fixed = in.per_card_fixed;
  budget.ledger.hit_curve = in.hit;
  budget.ledger.hit_curve_label = "existing S7 measured hit curve; calculated startup budget";
  // Match the existing vx plan what-if RAM input; a run's real memory comes from the same platform inventory.
  // Integrated/unified-memory stage allocations are deducted per candidate in evaluate_startup_budget().
  if (options.count("ram") || options.count("what-if")) {
    const double gib = parse_double_strict(get("ram", "64"), "--ram");
    if (!std::isfinite(gib) || gib < 0.0 || gib > 1e6)
      fail("s7: invalid startup --ram GiB");
    budget.ledger.ram_total = static_cast<uint64_t>(gib * (1ull << 30));
  } else {
    const auto memory = platform::memory_info();
    const auto rp = platform::ram_probe();
    budget.ledger.ram_total = rp.cg_limit > 0 && rp.cg_limit < memory.total ? rp.cg_limit : memory.total;
    budget.ledger.ram_available = rp.avail > 0 ? rp.avail : memory.available;
  }
  if (options.count("storage")) {
    const auto storage = get("storage", "unknown");
    if (storage == "ssd") budget.policy.storage = plan::Storage::Ssd;
    else if (storage == "hdd") budget.policy.storage = plan::Storage::HddOnly;
    else if (storage != "unknown") fail("--storage: ssd, hdd or unknown");
  } else if (options.count("what-if")) {
    budget.policy.storage = plan::Storage::Ssd;
  } else if (!mf.shards().empty()) {
    const auto storage = platform::storage_for(mf.shards().front().path);
    const bool allow_hdd = cfg.allow_hdd || (options.count("allow-hdd") && get("allow-hdd", "1") != "0");
    // Map Network (NFS/CIFS/9p/virtiofs, e.g. WSL2 drvfs/9p) and Other to Ssd so random-access file shares do not fail with Storage::Unknown.
    if (storage.kind == platform::StorageKind::NVMe || storage.kind == platform::StorageKind::SataSsd ||
        storage.kind == platform::StorageKind::Network || storage.kind == platform::StorageKind::Other || allow_hdd)
      budget.policy.storage = plan::Storage::Ssd;
    else if (storage.kind == platform::StorageKind::Hdd) budget.policy.storage = plan::Storage::HddOnly;
  }
  const double margin = parse_double_strict(get("plan-margin-gb", "0.5"), "--plan-margin-gb");
  if (!valid_gb(margin) || margin < 0) fail("s7: invalid startup plan margin");
  budget.policy.margin = static_cast<uint64_t>(margin * 1e9);
  budget.policy.hit_threshold = parse_double_strict(get("plan-hit-threshold", "0.8"), "--plan-hit-threshold");
  if (!std::isfinite(budget.policy.hit_threshold) || budget.policy.hit_threshold < 0 || budget.policy.hit_threshold > 1)
    fail("s7: startup hit threshold must be in [0,1]");
  budget.expert_ram_gb = ram_gb;
  budget.expert_vram_track_override = s3.count("vram_gb") != 0;
  budget.ple_row_cache = cfg.ple_direct;
  budget.ple_ram = cfg.ple_direct ? std::min(budget.ledger.ple_table, static_cast<uint64_t>(cfg.ple_cache_gb * 1e9)) : 0;
  const std::string tier = s3.count("tier") ? s3.at("tier") : "auto";
  const bool s3_off = s3.count("off") && s3.at("off") != "0" && s3.at("off") != "false";
  const bool s3_enabled = !s3_off && std::find(cfg.tracks_off.begin(), cfg.tracks_off.end(), "s3") == cfg.tracks_off.end();
  budget.expert_ssd_supported = s3_enabled && tier != "0";
  const auto stage_ram = explicit_stage_ram(options, in.cards.size());
  budget.runtime_options_supported = tier != "1" || ram_gb >= 0 || !stage_ram.empty();
  in.expert_ram_caps_gb = stage_ram.empty() ? std::vector<double>(in.cards.size(), ram_gb) : stage_ram;
  in.expert_vram_caps_gb.assign(in.cards.size(), vram_gb);
  const bool s4_enabled = cfg.prefill_allowed && std::find(cfg.tracks_off.begin(), cfg.tracks_off.end(), "s4") == cfg.tracks_off.end();
  in.per_card_workspace = s4_enabled && cfg.prefill_workspace_bytes >= 0 ? static_cast<uint64_t>(cfg.prefill_workspace_bytes) : 0;
  if (s3.count("reserve_gb")) {
    const double reserve = parse_double_strict(s3.at("reserve_gb"), "s3:reserve_gb");
    if (!valid_gb(reserve) || reserve < 0) fail("s7: invalid configured S3 workspace reserve");
    in.per_card_workspace = static_cast<uint64_t>(reserve * 1e9);  // existing S3 override replaces its default S4 reserve
  }
  // An unspecified S4 bound remains an original fixed-workspace assumption; actual stage admission does not use this estimate.
  in.startup_budget = std::move(budget);
}

PlanOut plan_split(const PlanIn& in, const std::vector<int>& order) {
  const uint64_t t0_ns = platform::now_ns();
  // 2-Pass Lexicographic Full-Load-First DP:
  // Pass 1 requires 100% expert VRAM residency (resident == 1.0, 0 misses) on every stage.
  // If physically feasible, never allow compute-speed balancing to spill any stage into offloading.
  PlanOut pass1 = plan_split_pass(in, order, true);
  if (pass1.fits) {
    if (const char* dbg = std::getenv("VX_PLAN_DEBUG"); dbg && std::atoi(dbg) != 0)
      std::fprintf(stderr, "s7: plan_split (pass1, K=%zu) elapsed %.3f ms\n", order.size(),
                   static_cast<double>(platform::now_ns() - t0_ns) * 1e-6);
    return pass1;
  }
  // Pass 2: offloading is physically unavoidable for this card sequence; optimize split with S3 cliff & upstream caps.
  PlanOut pass2 = plan_split_pass(in, order, false);
  if (const char* dbg = std::getenv("VX_PLAN_DEBUG"); dbg && std::atoi(dbg) != 0)
    std::fprintf(stderr, "s7: plan_split (pass2, K=%zu) elapsed %.3f ms\n", order.size(),
                 static_cast<double>(platform::now_ns() - t0_ns) * 1e-6);
  return pass2;
}

namespace {

double min_order_p2p_bi_gbs(const PlanIn& in, const std::vector<int>& order) {
  if (order.size() < 2) return 0.0;
  const auto* pairs = active_topo_pairs(in);
  double min_bw = std::numeric_limits<double>::infinity();
  for (size_t i = 0; i < order.size(); ++i) {
    const CardIn& ci = in.cards[static_cast<size_t>(order[i])];
    for (size_t j = i + 1; j < order.size(); ++j) {
      const CardIn& cj = in.cards[static_cast<size_t>(order[j])];
      if (ci.device >= 0 && ci.device == cj.device) return 0.0;
      double bw = 0.0;
      if (pairs) bw = pair_p2p_bi_gbs(pairs, ci.device, cj.device);
      if (bw <= 0.0 && ci.p2p_bw_gbs > 0.0 && cj.p2p_bw_gbs > 0.0) bw = std::min(ci.p2p_bw_gbs, cj.p2p_bw_gbs);
      min_bw = std::min(min_bw, bw);
    }
  }
  return std::isfinite(min_bw) ? min_bw : 0.0;
}

}  // namespace

PlanOut plan_tp_ep_range(const PlanIn& in, const std::vector<int>& order, int layer_begin, int layer_end,
                         bool is_first, bool is_last) {
  PlanOut out;
  out.mode = ParallelMode::TpEp;
  const int K = static_cast<int>(order.size());
  const int NL = static_cast<int>(in.layers.size());
  if (K < 2) {
    out.why = "tp_ep requires >= 2 cards";
    return out;
  }
  if (K > 64) {
    out.why = std::format("tp_ep supports at most 64 peers (got {})", K);
    return out;
  }
  if (NL < 1 || layer_begin < 0 || layer_begin >= layer_end || layer_end > NL) {
    out.why = "invalid layer range";
    return out;
  }
  const int NL_span = layer_end - layer_begin;
  const bool has_head = is_last && (layer_end == NL);
  const char* env_tpd = std::getenv("VX_TP_DENSE");
  const char* env_shc_p = std::getenv("VX_TP_SHARD_HC");
  const bool shc_p = (is_first && has_head) && env_shc_p && *env_shc_p && std::atoi(env_shc_p) != 0;
  const bool tp_dense_on =
      (!env_tpd || !*env_tpd || std::atoi(env_tpd) != 0) &&
      in.k_heads > 0 && in.k_heads % K == 0 && in.v_heads > 0 && in.v_heads % K == 0 &&
      in.q_heads > 0 && in.q_heads % K == 0 &&
      in.kv_heads > 0 && (in.kv_heads % K == 0 || K % in.kv_heads == 0) &&
      (!in.vd || ((in.k_heads / K) * in.vd) % 256 == 0) &&
      (!in.hd || ((in.q_heads / K) * in.hd) % 256 == 0) &&
      (!shc_p || (in.hc_count > 0 && in.hc_count % K == 0)) &&
      (!has_head || (in.vocab > 0 && in.vocab % K == 0 && (in.vocab / K) % 4 == 0));
  const bool has_ple = (in.ple_layer >= layer_begin && in.ple_layer < layer_end);
  uint64_t dense_repl = has_ple ? in.ple_bytes : 0;
  uint64_t dense_sh = 0;
  uint64_t state_all = has_ple ? in.ple_history_bytes : 0;
  uint64_t experts_all = 0;
  uint64_t tree_scratch_all = 0;
  double routed_active_bytes = 0.0;
  const int kv_div = tp_dense_on ? std::min(K, std::max(1, in.kv_heads)) : 1;
  for (int l = layer_begin; l < layer_end; ++l) {
    const LayerIn& L = in.layers[static_cast<size_t>(l)];
    if (tp_dense_on && L.dense_sharded > 0) {
      dense_sh += L.dense_sharded;
      dense_repl += (L.dense > L.dense_sharded) ? (L.dense - L.dense_sharded) : 0;
    } else {
      dense_repl += L.dense;
    }
    experts_all += L.experts;
    if (L.qsa) {
      state_all += (in.kv_per_qsa_layer + static_cast<uint64_t>(kv_div) - 1) / static_cast<uint64_t>(kv_div) +
                   in.indexer_ring_per_qsa_layer;
    } else {
      state_all += tp_dense_on ? ((in.state_per_gdn_layer + static_cast<uint64_t>(K) - 1) / static_cast<uint64_t>(K))
                               : in.state_per_gdn_layer;
    }
    tree_scratch_all += L.tree_scratch;
    routed_active_bytes += static_cast<double>(L.blob) * static_cast<double>(std::max(1, in.n_used));
  }
  // When HC is replicated (default), default-on hc_q8 re-quantizes BF16 HC down/up -> Q8_0 (saves 30/64 = 46.875% of
  // BF16 HC down/up tensors only). Use exact BF16 savings from GGUF metadata when available so models whose HC tensors
  // are already quantized (e.g. FITQ models with Q8_0 HC -> 0.000 GB saved) do not receive phantom VRAM headroom that
  // would cause silent RAM expert spills on TP+EP ranks where S3 is off.
  uint64_t hc_q8_save_span = has_head ? in.head_hc_q8_save : 0ull;
  for (int l = layer_begin; l < layer_end; ++l) hc_q8_save_span += in.layers[static_cast<size_t>(l)].hc_q8_save;
  const char* env_hcq8 = std::getenv("VX_HC_Q8");
  const bool hcq8_allowed = !env_hcq8 || !*env_hcq8 || std::atoi(env_hcq8) != 0;
  uint64_t hc_q8_discount = 0ull;
  if (tp_dense_on && !shc_p && hcq8_allowed) {
    if (in.has_hc_q8_info || hc_q8_save_span > 0ull) {
      hc_q8_discount = std::min<uint64_t>(dense_repl, hc_q8_save_span);
    } else {
      const double span_frac = static_cast<double>(NL_span) / static_cast<double>(std::max(1, NL));
      const uint64_t hc_q8_thresh = static_cast<uint64_t>(800'000'000.0 * span_frac);
      const uint64_t hc_q8_cap = static_cast<uint64_t>(550'000'000.0 * span_frac);
      if (dense_repl > hc_q8_thresh) hc_q8_discount = std::min<uint64_t>(dense_repl / 2, hc_q8_cap);
    }
  }
  const uint64_t dense_repl_eff = dense_repl >= hc_q8_discount ? (dense_repl - hc_q8_discount) : dense_repl;
  const uint64_t dense_all = dense_repl_eff + (tp_dense_on ? ((dense_sh + static_cast<uint64_t>(K) - 1) / static_cast<uint64_t>(K)) : 0);
  const uint64_t head_per_rank =
      has_head ? (tp_dense_on ? ((in.head_bytes + static_cast<uint64_t>(K) - 1) / static_cast<uint64_t>(K)) : in.head_bytes)
               : 0ull;
  const uint64_t slice_experts_base = experts_all / static_cast<uint64_t>(K);
  const uint64_t slice_experts_rem = experts_all % static_cast<uint64_t>(K);
  const double raw_p2p = min_order_p2p_bi_gbs(in, order);
  double min_card_link = 1e9;
  for (int ci : order) {
    const double lg = in.cards[static_cast<size_t>(ci)].link_gbs;
    if (lg > 0.0) min_card_link = std::min(min_card_link, lg);
  }
  if (min_card_link > 1e8) min_card_link = 6.4;
  const bool is_nvlink_clique = (raw_p2p >= 40.0);
  const double p2p_bw = is_nvlink_clique ? raw_p2p : std::max(5.0, min_card_link);
  // Calibrated per-layer all-reduce latency: NVLink P2P (~5 us) vs Host-L3 PCIe zero-bounce (~24 us K=2, ~44 us K=4).
  const double ar_lat = is_nvlink_clique
                            ? (shc_p ? 0.014 : 0.005)
                            : (K <= 2 ? (shc_p ? 0.032 : 0.024) : (shc_p ? 0.055 : 0.044));
  const double reduce_ms_per_layer = tp_dense_on
      ? (ar_lat + (static_cast<double>(std::max(1, in.rows)) * (shc_p ? 43520.0 : 20480.0) * static_cast<double>(K - 1)) / (p2p_bw * 1e6))
      : ((is_nvlink_clique ? 0.002 : 0.020) + (static_cast<double>(std::max(1, in.rows)) * 8192.0 * static_cast<double>(K - 1)) / (p2p_bw * 1e6));

  auto estimate_spec_from_table = [&](int dev, uint64_t& out_tree, uint64_t& out_mtp) -> bool {
    const auto exact = in.spec_stage_bytes.find({dev, layer_begin, layer_end});
    if (exact != in.spec_stage_bytes.end()) {
      out_tree = exact->second.tree;
      out_mtp = has_head ? exact->second.mtp : 0ull;
      return true;
    }
    if (in.spec_stage_bytes.empty()) return false;
    int best_diff = std::numeric_limits<int>::max();
    uint64_t best_tree = 0, found_mtp = 0;
    bool found_any = false;
    for (const auto& [key, val] : in.spec_stage_bytes) {
      const auto [kd, klb, kle] = key;
      if (kd != dev) continue;
      found_any = true;
      const int diff = std::abs((kle - klb) - NL_span);
      if (diff < best_diff) {
        best_diff = diff;
        best_tree = val.tree;
      }
      if (kle == NL && val.mtp > found_mtp) found_mtp = val.mtp;
    }
    if (!found_any) return false;
    out_tree = best_tree;
    out_mtp = has_head ? found_mtp : 0ull;
    return true;
  };

  double max_stage_ms = 0.0;
  out.stages.reserve(static_cast<size_t>(K));
  for (int k = 0; k < K; ++k) {
    const int c_idx = order[static_cast<size_t>(k)];
    const CardIn& cd = in.cards[static_cast<size_t>(c_idx)];
    const bool terminal = has_head && (k == K - 1);
    StagePlan st;
    st.card = c_idx;
    st.layer_begin = layer_begin;
    st.layer_end = layer_end;
    // TP+EP skips S1/S2 miss staging, S3 offload, and S4 workspace; reserve ~900 MB (+ extra-bucket graph headroom when rows > 8).
    const uint64_t tp_fixed = 900'000'000ull +
        (in.rows > 8 ? static_cast<uint64_t>(std::min(in.rows - 8, 24)) * 8'000'000ull : 0ull);
    st.fixed = tp_dense_on ? std::min<uint64_t>(in.per_card_fixed, tp_fixed) : in.per_card_fixed;
    st.dense = dense_all + (has_head && (tp_dense_on || terminal) ? head_per_rank : 0ull);
    st.state = state_all;
    st.workspace = 0;  // S4 workspace disabled on TP+EP ranks
    const char* env_tpm = std::getenv("VX_TP_MTP");
    const bool tp_mtp_on = tp_dense_on && (!env_tpm || !*env_tpm || std::atoi(env_tpm) != 0);
    const bool is_hybrid_group = !(is_first && is_last);
    uint64_t spec_tree = 0, spec_mtp = 0;
    if (in.spec_measure_tp_fn) {
      const auto sb = in.spec_measure_tp_fn(cd.device, cd.vram, layer_begin, layer_end, k, K, is_hybrid_group);
      st.tree = sb.tree;
      st.mtp = has_head ? sb.mtp : 0ull;
    } else if (estimate_spec_from_table(cd.device, spec_tree, spec_mtp)) {
      st.tree = spec_tree;
      const uint64_t raw_mtp = has_head ? (spec_mtp ? spec_mtp : in.mtp_last_bytes) : 0ull;
      if (has_head && tp_mtp_on && raw_mtp > 0) {
        st.mtp = (raw_mtp + static_cast<uint64_t>(K) - 1) / static_cast<uint64_t>(K) + 120'000'000ull;
      } else {
        st.mtp = terminal ? raw_mtp : 0ull;
      }
    } else {
      st.tree = in.tree_stage_bytes + tree_scratch_all + ((is_first && k == 0) ? in.tree_first_bytes : 0) +
                (terminal ? in.tree_last_bytes : 0);
      if (has_head && tp_mtp_on && in.mtp_last_bytes > 0) {
        st.mtp = (in.mtp_last_bytes + static_cast<uint64_t>(K) - 1) / static_cast<uint64_t>(K) + 120'000'000ull;
      } else {
        st.mtp = terminal ? in.mtp_last_bytes : 0ull;
      }
    }
    if (in.prefer_tp_for_dflash2 && is_first && is_last) {
      const int target_dev = in.cards[static_cast<size_t>(order.back())].device;
      const bool on_prim = dflash2_primary_on_card(in, cd.device, target_dev);
      if (on_prim) st.mtp += resolve_dflash2_plan_bytes(in, target_dev, /*for_engine2=*/false, cd.device);
      const int d2_dev = (in.dflash2_device >= 0) ? in.dflash2_device : target_dev;
      if (!on_prim && in.dflash2_device2 >= 0 && in.dflash2_device2 != d2_dev &&
          in.dflash2_device2 != target_dev && cd.device == in.dflash2_device2) {
        st.mtp += resolve_dflash2_plan_bytes(in, target_dev, /*for_engine2=*/true);
      }
    }
    st.expert_total = slice_experts_base + (static_cast<uint64_t>(k) < slice_experts_rem ? 1ull : 0ull);
    const uint64_t held = st.fixed + st.dense + st.state + st.tree + st.mtp + st.workspace;
    if (held >= cd.vram) {
      out.fits = false;
      out.why = std::format("tp_ep rank {} (dev {}) held {:.2f} GB exceeds VRAM {:.2f} GB",
                            k, cd.device, held / 1e9, cd.vram / 1e9);
      out.stages.clear();
      return out;
    }
    uint64_t avail_exp = cd.vram - held;
    if (static_cast<size_t>(c_idx) < in.expert_vram_caps_gb.size()) {
      const double cap = in.expert_vram_caps_gb[static_cast<size_t>(c_idx)];
      if (std::isfinite(cap) && cap >= 0.0) {
        const double scaled = cap * 1e9;
        const uint64_t cap_b = (!std::isfinite(scaled) || scaled >= static_cast<double>(std::numeric_limits<uint64_t>::max()))
                                   ? std::numeric_limits<uint64_t>::max()
                                   : static_cast<uint64_t>(scaled);
        avail_exp = std::min<uint64_t>(avail_exp, cap_b);
      }
    }
    st.expert_vram = std::min<uint64_t>(avail_exp, st.expert_total);
    st.resident = st.expert_total > 0 ? static_cast<double>(st.expert_vram) / static_cast<double>(st.expert_total) : 1.0;
    st.hit = st.resident >= 0.999999 ? 1.0 : interp(in.hit, st.resident);
    const double spd = std::max(0.1, cd.speed);
    const double read_bytes = static_cast<double>(st.dense) + routed_active_bytes / static_cast<double>(K);
    st.dense_ms = read_bytes / (in.dense_gbs * spd * 1e6) + static_cast<double>(NL_span) * (in.layer_us * 1e-3 + reduce_ms_per_layer);
    if (st.expert_vram < st.expert_total) {
      const double miss_bytes = (1.0 - st.hit) * (routed_active_bytes / static_cast<double>(K));
      st.miss_ms = miss_bytes / (std::max(0.5, cd.link_gbs) * 1e6);
    }
    max_stage_ms = std::max(max_stage_ms, st.dense_ms + st.miss_ms);
    out.stages.push_back(st);
  }
  out.fits = true;
  out.token_ms = max_stage_ms;
  return out;
}

PlanOut plan_tp_ep(const PlanIn& in, const std::vector<int>& order) {
  PlanOut out = plan_tp_ep_range(in, order, 0, static_cast<int>(in.layers.size()), true, true);
  if (out.fits) evaluate_startup_budget(in, out);
  return out;
}

std::vector<std::vector<int>> find_nvlink_islands(const PlanIn& in, const std::vector<int>& pool) {
  const size_t M = pool.size();
  std::vector<std::vector<int>> islands;
  if (M < 2) return islands;
  const auto* pairs = active_topo_pairs(in);
  auto has_fast_edge = [&](int ca, int cb) -> bool {
    const CardIn& a = in.cards[static_cast<size_t>(ca)];
    const CardIn& b = in.cards[static_cast<size_t>(cb)];
    if (a.device >= 0 && a.device == b.device) return false;
    if (pairs) {
      for (const auto& p : *pairs) {
        if ((p.dev_a == a.device && p.dev_b == b.device) || (p.dev_a == b.device && p.dev_b == a.device)) {
          if (p.topo == probe::PairTopo::NvLink || p.nvlink_active) {
            return (p.p2p_bi_gbs <= 0.0 || p.p2p_bi_gbs >= 35.0);
          }
          return p.p2p_bi_gbs >= 50.0;
        }
      }
      return false;
    }
    if (a.nvlink && b.nvlink && a.p2p_bw_gbs > 0.0 && b.p2p_bw_gbs > 0.0) {
      return std::min(a.p2p_bw_gbs, b.p2p_bw_gbs) >= 40.0;
    }
    return false;
  };
  // Connected components under >= 50 GB/s bidirectional P2P edges.
  std::vector<uint8_t> vis(M, 0);
  for (size_t i = 0; i < M; ++i) {
    if (vis[i]) continue;
    std::vector<size_t> q{i};
    vis[i] = 1;
    std::vector<int> comp;
    for (size_t qi = 0; qi < q.size(); ++qi) {
      const size_t u = q[qi];
      comp.push_back(pool[u]);
      for (size_t v = 0; v < M; ++v) {
        if (!vis[v] && has_fast_edge(pool[u], pool[v])) {
          vis[v] = 1;
          q.push_back(v);
        }
      }
    }
    if (comp.size() < 2) continue;
    std::sort(comp.begin(), comp.end());
    // Partition component into homogeneous-VRAM, pairwise-clique islands.
    std::vector<uint8_t> used(comp.size(), 0);
    for (size_t a = 0; a < comp.size(); ++a) {
      if (used[a]) continue;
      std::vector<int> clq{comp[a]};
      used[a] = 1;
      uint64_t vmin = in.cards[static_cast<size_t>(comp[a])].vram;
      uint64_t vmax = vmin;
      double smin = in.cards[static_cast<size_t>(comp[a])].speed;
      double smax = smin;
      for (size_t b = a + 1; b < comp.size(); ++b) {
        if (used[b]) continue;
        const CardIn& cb = in.cards[static_cast<size_t>(comp[b])];
        const uint64_t nmin = std::min(vmin, cb.vram), nmax = std::max(vmax, cb.vram);
        const double nsmin = std::min(smin, cb.speed), nsmax = std::max(smax, cb.speed);
        if (nmax == 0 || static_cast<double>(nmin) < 0.85 * static_cast<double>(nmax)) continue;
        if (nsmax <= 0.0 || nsmin < 0.70 * nsmax) continue;
        bool all_adj = true;
        for (int m : clq) {
          if (!has_fast_edge(m, comp[b])) { all_adj = false; break; }
        }
        if (all_adj) {
          clq.push_back(comp[b]);
          used[b] = 1;
          vmin = nmin; vmax = nmax; smin = nsmin; smax = nsmax;
        }
      }
      if (clq.size() >= 2) islands.push_back(std::move(clq));
    }
  }
  auto island_key = [&](const std::vector<int>& isl) {
    uint64_t sum_v = 0;
    for (int c : isl) sum_v += in.cards[static_cast<size_t>(c)].vram;
    const double p2p = min_order_p2p_bi_gbs(in, isl);
    return std::make_tuple(isl.size(), sum_v, llround_clamped(p2p * 10.0),
                           isl.empty() ? 0 : -isl.front());
  };
  std::stable_sort(islands.begin(), islands.end(), [&](const auto& a, const auto& b) {
    return island_key(a) > island_key(b);
  });
  return islands;
}

ParallelMode select_parallel_mode(const PlanIn& in, const std::vector<int>& order,
                                  double* out_min_p2p_gbs, bool* out_tp_ep_fits) {
  const double min_p2p = min_order_p2p_bi_gbs(in, order);
  const PlanOut tp_plan = plan_tp_ep(in, order);
  const bool full_vram = tp_plan.fits && all_stages_full_resident(tp_plan);
  if (out_min_p2p_gbs) *out_min_p2p_gbs = min_p2p;
  if (out_tp_ep_fits) *out_tp_ep_fits = full_vram;

  ParallelMode req = in.parallel_mode;
  if (req == ParallelMode::Auto) {
    if (const char* env_pm = std::getenv("VX_PARALLEL_MODE"); env_pm && *env_pm) {
      ParallelMode parsed = ParallelMode::Auto;
      if (try_parse_parallel_mode(env_pm, parsed)) req = parsed;
    }
  }
  if (order.size() < 2) return ParallelMode::Pipeline;
  if (req == ParallelMode::Pipeline) return ParallelMode::Pipeline;
  if (req == ParallelMode::TpEp) return ParallelMode::TpEp;

  const size_t K = order.size();
  const bool valid_nv_k = (K == 2 || K == 4 || K == 8);
  // NVLink / Gen5-P2P full-VRAM: auto-select TP+EP for power-of-2 worlds (2, 4, 8).
  if (min_p2p >= 50.0 && full_vram && valid_nv_k) return ParallelMode::TpEp;
  // Pure-PCIe Host-L3 Multi-SM Zero-Bounce + NUMA-local TP+EP (72dace1):
  // Proven 2.01-2.31x serving, +19-28% TG, and 1.53x 32K prefill over PP on Gen3 x16 single-switch & Cross-NUMA SYS.
  // Require full-VRAM residency, K in {2, 4}, non-narrow PCIe link (>= 6.0 GB/s), and near-homogeneous VRAM/speed.
  if (full_vram && (K == 2 || K == 4)) {
    double min_link = 1e9, min_spd = 1e9, max_spd = 0.0;
    uint64_t min_v = UINT64_MAX, max_v = 0;
    for (int c_idx : order) {
      const CardIn& cd = in.cards[static_cast<size_t>(c_idx)];
      min_link = (cd.link_gbs > 0.0) ? std::min(min_link, cd.link_gbs) : 0.0;
      min_spd = std::min(min_spd, cd.speed);
      max_spd = std::max(max_spd, cd.speed);
      min_v = std::min(min_v, cd.vram);
      max_v = std::max(max_v, cd.vram);
    }
    const bool fast_pcie = (min_link >= 6.0);
    // When standalone DFlash2/DMTP is active (`prefer_tp_for_dflash2`), `full_vram` already guarantees the smallest
    // card fits 100% of its expert slice — allow heterogeneous VRAM (e.g. 16+32 GB PCIe) if compute speed matches.
    const bool hom_vram = in.prefer_tp_for_dflash2 ||
                          (max_v > 0 && static_cast<double>(min_v) >= 0.85 * static_cast<double>(max_v));
    const bool hom_spd = (max_spd > 0.0 && min_spd >= 0.70 * max_spd);
    if (fast_pcie && hom_vram && hom_spd) return ParallelMode::TpEp;
  }
  return ParallelMode::Pipeline;
}

namespace {

// Heterogeneous DP over `prefix_order` covering model layers [0, cut_layer) with last=false.
// When `require_full_residency` is true (default), every prefix stage must hold 100% of its experts in VRAM
// with Hybrid workspace=0; when false, prefix stages may spill excess experts to host RAM (S3 offload) while
// the terminal NVLink TP+EP island stays 100% ALL-VRAM.
PlanOut plan_prefix_dp(const PlanIn& in, const std::vector<int>& prefix_order, int cut_layer,
                       bool require_full_residency = true) {
  PlanOut out;
  out.mode = ParallelMode::Pipeline;
  const int P = static_cast<int>(prefix_order.size());
  if (P < 1 || cut_layer < P || cut_layer >= static_cast<int>(in.layers.size())) return out;
  PlanIn pin = in;
  if (require_full_residency) {
    pin.per_card_workspace = 0;  // Full-VRAM Hybrid prefix uses zero deferred S4 reservation (lazy live-free S4 sizing)
  }
  struct DpNode {
    double cost = std::numeric_limits<double>::infinity();
    double sum_ms = 0.0;
    double max_ms = 0.0;
    double hop_ms = 0.0;
    int prev = -1;
    StagePlan st;
  };
  std::vector<std::vector<DpNode>> dp(static_cast<size_t>(P + 1), std::vector<DpNode>(static_cast<size_t>(cut_layer + 1)));
  dp[0][0].cost = 0.0;
  for (int k = 1; k <= P; ++k) {
    const int c_curr = prefix_order[static_cast<size_t>(k - 1)];
    const double hop_k = k > 1 ? stage_hop_ms(pin, prefix_order[static_cast<size_t>(k - 2)], c_curr) : 0.0;
    for (int j = k; j <= cut_layer - (P - k); ++j) {
      for (int i = k - 1; i < j; ++i) {
        if (!std::isfinite(dp[static_cast<size_t>(k - 1)][static_cast<size_t>(i)].cost)) continue;
        double ms = 0.0;
        double pen_ms = 0.0;
        const int eff_n_stages = require_full_residency ? (P + 1) : P;
        const StagePlan st = stage_cost(pin, c_curr, i, j, /*last=*/false, &ms, nullptr,
                                        /*require_full_residency=*/require_full_residency, &pen_ms, /*penultimate=*/false,
                                        eff_n_stages, &prefix_order);
        if (!std::isfinite(ms) || (require_full_residency && st.expert_vram < st.expert_total)) continue;
        const double st_ms = st.dense_ms + st.miss_ms;
        const auto& prev = dp[static_cast<size_t>(k - 1)][static_cast<size_t>(i)];
        const double n_sum = prev.sum_ms + st_ms;
        const double n_max = std::max(prev.max_ms, st_ms);
        const double n_hop = prev.hop_ms + hop_k;
        const double n_cost = 0.50 * n_max * static_cast<double>(k) + 0.50 * n_sum + n_hop + pen_ms;
        if (n_cost < dp[static_cast<size_t>(k)][static_cast<size_t>(j)].cost) {
          dp[static_cast<size_t>(k)][static_cast<size_t>(j)] = {n_cost, n_sum, n_max, n_hop, i, st};
        }
      }
    }
  }
  const auto& fin = dp[static_cast<size_t>(P)][static_cast<size_t>(cut_layer)];
  if (!std::isfinite(fin.cost)) return out;
  out.stages.resize(static_cast<size_t>(P));
  int cur = cut_layer;
  for (int k = P; k >= 1; --k) {
    const auto& nd = dp[static_cast<size_t>(k)][static_cast<size_t>(cur)];
    out.stages[static_cast<size_t>(k - 1)] = nd.st;
    cur = nd.prev;
  }
  out.fits = true;
  out.token_ms = fin.sum_ms + fin.hop_ms;
  return out;
}

size_t plan_num_groups(const PlanOut& p) {
  size_t ng = 0;
  size_t i = 0;
  while (i < p.stages.size()) {
    size_t j = i + 1;
    while (j < p.stages.size() &&
           p.stages[j].layer_begin == p.stages[i].layer_begin &&
           p.stages[j].layer_end == p.stages[i].layer_end) {
      ++j;
    }
    ++ng;
    i = j;
  }
  return ng;
}

double plan_max_group_ms(const PlanOut& p) {
  double mx = 0.0;
  size_t i = 0;
  while (i < p.stages.size()) {
    size_t j = i + 1;
    double gmx = p.stages[i].dense_ms + p.stages[i].miss_ms;
    while (j < p.stages.size() &&
           p.stages[j].layer_begin == p.stages[i].layer_begin &&
           p.stages[j].layer_end == p.stages[i].layer_end) {
      gmx = std::max(gmx, p.stages[j].dense_ms + p.stages[j].miss_ms);
      ++j;
    }
    mx = std::max(mx, gmx);
    i = j;
  }
  return mx;
}

PlanOut plan_dual_tpep_pair(const PlanIn& in, const std::vector<int>& isl_a, const std::vector<int>& isl_b) {
  PlanOut best;
  const int NL = static_cast<int>(in.layers.size());
  if (isl_a.size() < 2 || isl_b.size() < 2 || NL < 2) return best;
  const double hop = stage_hop_ms(in, isl_a.back(), isl_b.front());
  auto min_free_gb = [&](const PlanOut& po) {
    double mf = 1e9;
    for (const auto& st : po.stages) {
      const uint64_t cv = in.cards[static_cast<size_t>(st.card)].vram;
      const uint64_t used = st.fixed + st.dense + st.state + st.tree + st.mtp + st.workspace + st.expert_total;
      const double f = cv > used ? static_cast<double>(cv - used) / 1e9 : 0.0;
      mf = std::min(mf, f);
    }
    return mf;
  };
  double best_obj = std::numeric_limits<double>::infinity();
  for (int cut = 1; cut < NL; ++cut) {
    const PlanOut p0 = plan_tp_ep_range(in, isl_a, 0, cut, true, false);
    if (!p0.fits || !all_stages_full_resident(p0)) continue;
    const PlanOut p1 = plan_tp_ep_range(in, isl_b, cut, NL, false, true);
    if (!p1.fits || !all_stages_full_resident(p1)) continue;
    const double sum_ms = p0.token_ms + p1.token_ms + hop;
    const double max_ms = std::max(p0.token_ms, p1.token_ms);
    const double m_free = std::min(min_free_gb(p0), min_free_gb(p1));
    const double hr_pen = (m_free < 0.85 ? (0.85 - m_free) * 40.0 : 0.0);
    // Balance macro-stage latency for L1 pipeline overlap while minimizing total token time and avoiding OOM starvation.
    const double obj = 0.65 * max_ms * 2.0 + 0.35 * sum_ms + hr_pen;
    if (obj < best_obj) {
      best_obj = obj;
      best = PlanOut{};
      best.mode = ParallelMode::Hybrid;
      best.fits = true;
      best.token_ms = sum_ms;
      best.stages = p0.stages;
      best.stages.insert(best.stages.end(), p1.stages.begin(), p1.stages.end());
    }
  }
  if (best.fits) evaluate_startup_budget(in, best);
  return best;
}

PlanOut plan_hybrid_prefix_island(const PlanIn& in, const std::vector<int>& prefix_cards, const std::vector<int>& isl,
                                  bool allow_prefix_offload = false) {
  PlanOut best;
  const int NL = static_cast<int>(in.layers.size());
  const int P = static_cast<int>(prefix_cards.size());
  if (P < 1 || isl.size() < 2 || NL <= P) return best;
  const double hop = stage_hop_ms(in, prefix_cards.back(), isl.front());
  const double eff_groups = static_cast<double>(P + 1);
  auto min_free_gb = [&](const PlanOut& po) {
    double mf = 1e9;
    for (const auto& st : po.stages) {
      const uint64_t cv = in.cards[static_cast<size_t>(st.card)].vram;
      const uint64_t used = st.fixed + st.dense + st.state + st.tree + st.mtp + st.workspace + st.expert_vram;
      const double f = cv > used ? static_cast<double>(cv - used) / 1e9 : 0.0;
      mf = std::min(mf, f);
    }
    return mf;
  };
  double best_obj = std::numeric_limits<double>::infinity();
  for (int cut = P; cut < NL; ++cut) {
    const PlanOut p_suf = plan_tp_ep_range(in, isl, cut, NL, false, true);
    if (!p_suf.fits || !all_stages_full_resident(p_suf)) continue;
    const PlanOut p_pre = plan_prefix_dp(in, prefix_cards, cut, /*require_full_residency=*/!allow_prefix_offload);
    if (!p_pre.fits || (!allow_prefix_offload && !all_stages_full_resident(p_pre))) continue;
    const double sum_ms = p_pre.token_ms + p_suf.token_ms + hop;
    double max_ms = p_suf.token_ms;
    for (const auto& st : p_pre.stages) max_ms = std::max(max_ms, st.dense_ms + st.miss_ms);
    const double suf_free = min_free_gb(p_suf);
    const double pre_free = min_free_gb(p_pre);
    // Penalize cuts leaving tight headroom on any stage; full-residency prefix PP stages also need ~1.35 GB
    // planner headroom to avoid 1-2% dynamic expert spill (which would force a 1.3 GB S4 stream buffer OOM).
    const bool pre_full_res = all_stages_full_resident(p_pre);
    const double pre_pen = pre_full_res
                               ? ((pre_free < 1.35 ? (1.35 - pre_free) * 80.0 : 0.0) +
                                  (pre_free < 0.85 ? (0.85 - pre_free) * 200.0 : 0.0))
                               : 0.0;
    const double hr_pen = (suf_free < 0.85 ? (0.85 - suf_free) * 40.0 : 0.0) +
                          (suf_free < 0.55 ? (0.55 - suf_free) * 200.0 : 0.0) + pre_pen;
    // L1 pipeline cadence blend balances prefix PP and terminal TP+EP stages (matching plan_split_pass).
    const double obj = 0.65 * max_ms * eff_groups + 0.35 * sum_ms + hr_pen;
    if (obj < best_obj) {
      best_obj = obj;
      best = PlanOut{};
      best.mode = ParallelMode::Hybrid;
      best.fits = true;
      best.token_ms = sum_ms;
      best.stages = p_pre.stages;
      best.stages.insert(best.stages.end(), p_suf.stages.begin(), p_suf.stages.end());
    }
  }
  if (best.fits) evaluate_startup_budget(in, best);
  return best;
}

PlanOut plan_hybrid_prefix_dual_tpep(const PlanIn& in, const std::vector<int>& prefix_cards,
                                     const std::vector<int>& isl_a, const std::vector<int>& isl_b) {
  PlanOut best;
  const int NL = static_cast<int>(in.layers.size());
  const int P = static_cast<int>(prefix_cards.size());
  if (P < 1 || isl_a.size() < 2 || isl_b.size() < 2 || NL < P + 2) return best;
  const double hop0 = stage_hop_ms(in, prefix_cards.back(), isl_a.front());
  const double hop1 = stage_hop_ms(in, isl_a.back(), isl_b.front());
  const double eff_groups = static_cast<double>(P + 2);
  auto min_free_gb = [&](const PlanOut& po) {
    double mf = 1e9;
    for (const auto& st : po.stages) {
      const uint64_t cv = in.cards[static_cast<size_t>(st.card)].vram;
      const uint64_t used = st.fixed + st.dense + st.state + st.tree + st.mtp + st.workspace + st.expert_total;
      const double f = cv > used ? static_cast<double>(cv - used) / 1e9 : 0.0;
      mf = std::min(mf, f);
    }
    return mf;
  };
  // Precompute valid suffix cuts [c2, NL) on isl_b once (O(NL)).
  std::vector<PlanOut> suf_b(static_cast<size_t>(NL));
  for (int c2 = P + 1; c2 < NL; ++c2) {
    PlanOut pb = plan_tp_ep_range(in, isl_b, c2, NL, false, true);
    if (pb.fits && all_stages_full_resident(pb)) suf_b[static_cast<size_t>(c2)] = std::move(pb);
  }
  double best_obj = std::numeric_limits<double>::infinity();
  for (int c1 = P; c1 <= NL - 2; ++c1) {
    const PlanOut p_pre = plan_prefix_dp(in, prefix_cards, c1);
    if (!p_pre.fits || !all_stages_full_resident(p_pre)) break;  // monotonic: more layers on prefix won't fit
    double pre_max = 0.0;
    for (const auto& st : p_pre.stages) pre_max = std::max(pre_max, st.dense_ms + st.miss_ms);
    const double pre_free = min_free_gb(p_pre);
    for (int c2 = c1 + 1; c2 < NL; ++c2) {
      if (!suf_b[static_cast<size_t>(c2)].fits) continue;
      const PlanOut p_mid = plan_tp_ep_range(in, isl_a, c1, c2, false, false);
      if (!p_mid.fits || !all_stages_full_resident(p_mid)) break;  // monotonic in c2
      const auto& p_end = suf_b[static_cast<size_t>(c2)];
      const double sum_ms = p_pre.token_ms + p_mid.token_ms + p_end.token_ms + hop0 + hop1;
      const double max_ms = std::max({pre_max, p_mid.token_ms, p_end.token_ms});
      const double m_free = std::min({pre_free, min_free_gb(p_mid), min_free_gb(p_end)});
      const double hr_pen = (m_free < 0.85 ? (0.85 - m_free) * 40.0 : 0.0);
      const double obj = 0.65 * max_ms * eff_groups + 0.35 * sum_ms + hr_pen;
      if (obj < best_obj) {
        best_obj = obj;
        best = PlanOut{};
        best.mode = ParallelMode::Hybrid;
        best.fits = true;
        best.token_ms = sum_ms;
        best.stages = p_pre.stages;
        best.stages.insert(best.stages.end(), p_mid.stages.begin(), p_mid.stages.end());
        best.stages.insert(best.stages.end(), p_end.stages.begin(), p_end.stages.end());
      }
    }
  }
  if (best.fits) evaluate_startup_budget(in, best);
  return best;
}

bool better_global_plan(const PlanIn& in, const PlanOut& cand, const PlanOut& cur) {
  const bool c_fits = cand.fits && std::isfinite(cand.token_ms);
  const bool b_fits = cur.fits && std::isfinite(cur.token_ms);
  if (c_fits != b_fits) return c_fits;
  if (!c_fits) return false;
  const bool c_full = all_stages_full_resident(cand);
  const bool b_full = all_stages_full_resident(cur);
  if (c_full != b_full) return c_full;
  if (!c_full) return cand.token_ms < cur.token_ms;
  // Both fit 100% in VRAM: compare effective token_ms (0.25 ms bucket), then fewer macro-stages,
  // then lower max macro-stage latency (better L1 balance), then fewer cards, then exact token_ms.
  // When standalone DFlash2 / DMTP is active (`prefer_tp_for_dflash2`), single-card and single-clique TP+EP keep all
  // tap layers on one rank and activate DFlash2 (+47-80% over PP @embedded MTP), whereas PP/Hybrid cannot attach it.
  auto eff_ms = [&](const PlanOut& p) -> double {
    if (!in.prefer_tp_for_dflash2) return p.token_ms;
    const bool d2_ok = (p.stages.size() == 1 || p.mode == ParallelMode::TpEp);
    return d2_ok ? (p.token_ms * 0.70) : p.token_ms;
  };
  const double c_eff = eff_ms(cand);
  const double b_eff = eff_ms(cur);
  const int64_t c_ms = llround_clamped(c_eff * 4.0);
  const int64_t b_ms = llround_clamped(b_eff * 4.0);
  const size_t c_ng = plan_num_groups(cand);
  const size_t b_ng = plan_num_groups(cur);
  const int64_t c_mx = llround_clamped(plan_max_group_ms(cand) * 10.0);
  const int64_t b_mx = llround_clamped(plan_max_group_ms(cur) * 10.0);
  return std::make_tuple(c_ms, c_ng, c_mx, cand.stages.size(), c_eff) <
         std::make_tuple(b_ms, b_ng, b_mx, cur.stages.size(), b_eff);
}

}  // namespace

PlanOut select_optimal_auto_plan(const PlanIn& in, const std::vector<int>& pool,
                                 bool allow_subset, bool allow_auto_tpep) {
  PlanOut best;
  if (in.layers.empty() || pool.empty()) return best;

  ParallelMode req = in.parallel_mode;
  if (req == ParallelMode::Auto) {
    if (const char* env_pm = std::getenv("VX_PARALLEL_MODE"); env_pm && *env_pm) {
      ParallelMode parsed = ParallelMode::Auto;
      if (try_parse_parallel_mode(env_pm, parsed)) req = parsed;
    }
  }
  if (pool.size() >= 2 && req == ParallelMode::TpEp) {
    PlanOut p = plan_tp_ep(in, pool);
    if ((!p.fits || !all_stages_full_resident(p)) && in.dflash2_device < 0) {
      std::vector<int> tp_asc = pool;
      std::stable_sort(tp_asc.begin(), tp_asc.end(), [&](int a, int b) {
        return in.cards[static_cast<size_t>(a)].vram < in.cards[static_cast<size_t>(b)].vram;
      });
      if (tp_asc != pool) {
        PlanOut p_asc = plan_tp_ep(in, tp_asc);
        if (p_asc.fits && all_stages_full_resident(p_asc)) return p_asc;
      }
    }
    return p;
  }

  // Family 0: Baseline PP plan (exact existing subset/order logic).
  if (allow_subset && pool.size() == in.cards.size()) {
    best = select_auto_stage_plan(in);
  } else if (allow_subset) {
    PlanIn sub_in = in;
    sub_in.cards.clear();
    sub_in.expert_vram_caps_gb.clear();
    sub_in.expert_ram_caps_gb.clear();
    for (int ci : pool) {
      sub_in.cards.push_back(in.cards[static_cast<size_t>(ci)]);
      if (static_cast<size_t>(ci) < in.expert_vram_caps_gb.size())
        sub_in.expert_vram_caps_gb.push_back(in.expert_vram_caps_gb[static_cast<size_t>(ci)]);
      if (static_cast<size_t>(ci) < in.expert_ram_caps_gb.size())
        sub_in.expert_ram_caps_gb.push_back(in.expert_ram_caps_gb[static_cast<size_t>(ci)]);
    }
    best = select_auto_stage_plan(sub_in);
    for (auto& st : best.stages) st.card = pool[static_cast<size_t>(st.card)];
  } else {
    best = plan_split(in, pool);
    std::vector<int> ord_desc = pool;
    std::stable_sort(ord_desc.begin(), ord_desc.end(), [&](int a, int b) {
      if (in.cards[static_cast<size_t>(a)].vram != in.cards[static_cast<size_t>(b)].vram)
        return in.cards[static_cast<size_t>(a)].vram > in.cards[static_cast<size_t>(b)].vram;
      return in.cards[static_cast<size_t>(a)].link_gbs > in.cards[static_cast<size_t>(b)].link_gbs;
    });
    if (ord_desc != pool) {
      PlanOut p2 = plan_split(in, ord_desc);
      if (better_global_plan(in, p2, best)) best = std::move(p2);
    }
  }

  if (pool.size() < 2 || req == ParallelMode::Pipeline || (req == ParallelMode::Auto && !allow_auto_tpep)) {
    return best;
  }

  auto consider = [&](PlanOut&& cand) {
    if (!cand.fits || !all_stages_full_resident(cand)) return;
    if (req == ParallelMode::Hybrid && cand.mode != ParallelMode::Hybrid) return;
    if (better_global_plan(in, cand, best) || (req == ParallelMode::Hybrid && best.mode != ParallelMode::Hybrid)) {
      best = std::move(cand);
    }
  };

  const auto islands = find_nvlink_islands(in, pool);

  // Family 1: Single-Clique TP+EP (NVLink islands / valid power-of-2 sub-cliques, plus homogeneous fast PCIe K in {2,4}).
  if (req != ParallelMode::Hybrid) {
    auto order_largest_vram_last = [&](std::vector<int>& ord) {
      if (in.dflash2_device < 0) {
        // Place the largest-VRAM card LAST (terminal rank = default target_device for DFlash2 & head/MTP).
        std::stable_sort(ord.begin(), ord.end(), [&](int a, int b) {
          return in.cards[static_cast<size_t>(a)].vram < in.cards[static_cast<size_t>(b)].vram;
        });
      }
    };
    for (const auto& isl : islands) {
      const size_t sz = isl.size();
      for (size_t W : {size_t{8}, size_t{4}, size_t{2}}) {
        if (W > sz) continue;
        if (!allow_subset && W != pool.size()) continue;
        std::vector<int> sub(isl.begin(), isl.begin() + static_cast<std::ptrdiff_t>(W));
        order_largest_vram_last(sub);
        consider(plan_tp_ep(in, sub));
      }
    }
    if (!allow_subset) {
      std::vector<int> tp_ord = pool;
      order_largest_vram_last(tp_ord);
      if (select_parallel_mode(in, tp_ord) == ParallelMode::TpEp) {
        consider(plan_tp_ep(in, tp_ord));
      } else if (tp_ord != pool && select_parallel_mode(in, pool) == ParallelMode::TpEp) {
        consider(plan_tp_ep(in, pool));
      }
    } else {
      // Pure-PCIe fast homogeneous subset K in {4, 2} (only when no NVLink island already covers it).
      std::vector<int> by_perf = pool;
      std::stable_sort(by_perf.begin(), by_perf.end(), [&](int a, int b) {
        const auto& ca = in.cards[static_cast<size_t>(a)];
        const auto& cb = in.cards[static_cast<size_t>(b)];
        return std::make_tuple(ca.vram, llround_clamped(ca.link_gbs * 10.0),
                               llround_clamped(ca.speed * 100.0)) >
               std::make_tuple(cb.vram, llround_clamped(cb.link_gbs * 10.0),
                               llround_clamped(cb.speed * 100.0));
      });
      for (size_t K : {size_t{4}, size_t{2}}) {
        if (by_perf.size() < K) continue;
        std::vector<int> sub(by_perf.begin(), by_perf.begin() + static_cast<std::ptrdiff_t>(K));
        order_largest_vram_last(sub);
        if (select_parallel_mode(in, sub) == ParallelMode::TpEp) {
          consider(plan_tp_ep(in, sub));
        }
      }
    }
  }

  // Helper: trim an island to largest valid TP+EP world W in {8, 4, 2} (when allow_subset, or exact match).
  // For prefix+island hybrid plans, skip W == pool.size() when !allow_subset so a 4-GPU NVLink clique
  // still considers W = 2 (2+2 Hybrid) when --parallel hybrid is explicitly requested.
  auto valid_worlds_of = [&](const std::vector<int>& isl, bool need_prefix_cards = false) {
    std::vector<std::vector<int>> out;
    const size_t sz = isl.size();
    for (size_t W : {size_t{8}, size_t{4}, size_t{2}}) {
      if (W <= sz) {
        if (need_prefix_cards && W >= pool.size()) continue;
        out.emplace_back(isl.begin(), isl.begin() + static_cast<std::ptrdiff_t>(W));
        if (!allow_subset) break;
      }
    }
    return out;
  };

  // Family 2: Multi-Island Chained Dual-TP+EP (I_a [0, cut) -> I_b [cut, NL)).
  {
    std::vector<std::pair<std::vector<int>, std::vector<int>>> pairs_to_try;
    for (size_t a = 0; a < islands.size(); ++a) {
      for (size_t b = 0; b < islands.size(); ++b) {
        if (a == b) continue;
        for (const auto& wa : valid_worlds_of(islands[a])) {
          for (const auto& wb : valid_worlds_of(islands[b])) {
            if (!allow_subset && (wa.size() + wb.size() != pool.size())) continue;
            pairs_to_try.emplace_back(wa, wb);
          }
        }
      }
    }
    // Also consider splitting an 8-GPU NVLink island into Dual TP-4 -> TP-4 if helpful.
    for (const auto& isl : islands) {
      if (isl.size() == 8 && (allow_subset || pool.size() == 8)) {
        pairs_to_try.emplace_back(std::vector<int>(isl.begin(), isl.begin() + 4),
                                  std::vector<int>(isl.begin() + 4, isl.end()));
      }
    }
    for (const auto& [wa, wb] : pairs_to_try) {
      consider(plan_dual_tpep_pair(in, wa, wb));
    }
  }

  auto remaining_excluding = [&](const std::vector<int>& used_cards) {
    std::vector<int> rem;
    for (int ci : pool) {
      if (std::find(used_cards.begin(), used_cards.end(), ci) == used_cards.end()) rem.push_back(ci);
    }
    std::stable_sort(rem.begin(), rem.end(), [&](int a, int b) {
      const auto& ca = in.cards[static_cast<size_t>(a)];
      const auto& cb = in.cards[static_cast<size_t>(b)];
      return std::make_tuple(ca.vram, llround_clamped(ca.link_gbs * 10.0),
                             llround_clamped(ca.speed * 100.0)) >
             std::make_tuple(cb.vram, llround_clamped(cb.link_gbs * 10.0),
                             llround_clamped(cb.speed * 100.0));
    });
    return rem;
  };

  // Family 3: Clique-Aware Hybrid (Heterogeneous PP Prefix + Terminal NVLink TP+EP).
  for (const auto& isl : islands) {
    for (const auto& w_isl : valid_worlds_of(isl, /*need_prefix_cards=*/true)) {
      const auto rem = remaining_excluding(w_isl);
      if (rem.empty()) continue;
      if (!allow_subset) {
        if (rem.size() + w_isl.size() != pool.size()) continue;
        consider(plan_hybrid_prefix_island(in, rem, w_isl));
        if (rem.size() >= 2) {
          std::vector<int> rem_asc = rem;
          std::reverse(rem_asc.begin(), rem_asc.end());
          consider(plan_hybrid_prefix_island(in, rem_asc, w_isl));
        }
      } else {
        const size_t max_p = std::min<size_t>(rem.size(), 4);
        for (size_t p_cnt = 1; p_cnt <= max_p; ++p_cnt) {
          std::vector<int> p_sub(rem.begin(), rem.begin() + static_cast<std::ptrdiff_t>(p_cnt));
          consider(plan_hybrid_prefix_island(in, p_sub, w_isl));
        }
      }
    }
  }

  // Family 4: PP Prefix + Multi-Island Dual-TP+EP (e.g. 1 PCIe + NV2_A + NV2_B, or 1 PCIe + NV4_A + NV4_B).
  if (islands.size() >= 2) {
    const size_t lim_i = std::min<size_t>(islands.size(), 3);
    for (size_t a = 0; a < lim_i; ++a) {
      for (size_t b = 0; b < lim_i; ++b) {
        if (a == b) continue;
        const auto wa_list = valid_worlds_of(islands[a]);
        const auto wb_list = valid_worlds_of(islands[b]);
        if (wa_list.empty() || wb_list.empty()) continue;
        const auto& wa = wa_list.front();
        const auto& wb = wb_list.front();
        std::vector<int> used = wa;
        used.insert(used.end(), wb.begin(), wb.end());
        const auto rem = remaining_excluding(used);
        if (rem.empty()) continue;
        if (!allow_subset) {
          if (rem.size() + used.size() != pool.size()) continue;
          consider(plan_hybrid_prefix_dual_tpep(in, rem, wa, wb));
        } else {
          const size_t max_p = std::min<size_t>(rem.size(), 2);
          for (size_t p_cnt = 1; p_cnt <= max_p; ++p_cnt) {
            std::vector<int> p_sub(rem.begin(), rem.begin() + static_cast<std::ptrdiff_t>(p_cnt));
            consider(plan_hybrid_prefix_dual_tpep(in, p_sub, wa, wb));
          }
        }
      }
    }
  }

  // Family 3b: Prefix-Offload Hybrid fallback (only when NO 100% ALL-VRAM plan fits, or --parallel hybrid was
  // explicitly requested and all-VRAM Hybrid did not fit — e.g. 5.1bpw on 1+4 where the 4x NVLink island stays
  // 100% ALL-VRAM TP-4+EP-4 while the prefix card absorbs the excess via S3 RAM offload + ws_lend).
  if (!best.fits || !all_stages_full_resident(best) || (req == ParallelMode::Hybrid && best.mode != ParallelMode::Hybrid)) {
    auto consider_offload = [&](PlanOut&& cand) {
      if (!cand.fits || cand.mode != ParallelMode::Hybrid) return;
      if (better_global_plan(in, cand, best) || (req == ParallelMode::Hybrid && best.mode != ParallelMode::Hybrid)) {
        best = std::move(cand);
      }
    };
    for (const auto& isl : islands) {
      for (const auto& w_isl : valid_worlds_of(isl, /*need_prefix_cards=*/true)) {
        const auto rem = remaining_excluding(w_isl);
        if (rem.empty()) continue;
        if (!allow_subset) {
          if (rem.size() + w_isl.size() != pool.size()) continue;
          consider_offload(plan_hybrid_prefix_island(in, rem, w_isl, /*allow_prefix_offload=*/true));
          if (rem.size() >= 2) {
            std::vector<int> rem_asc = rem;
            std::reverse(rem_asc.begin(), rem_asc.end());
            consider_offload(plan_hybrid_prefix_island(in, rem_asc, w_isl, /*allow_prefix_offload=*/true));
          }
        } else {
          const size_t max_p = std::min<size_t>(rem.size(), 4);
          for (size_t p_cnt = 1; p_cnt <= max_p; ++p_cnt) {
            std::vector<int> p_sub(rem.begin(), rem.begin() + static_cast<std::ptrdiff_t>(p_cnt));
            consider_offload(plan_hybrid_prefix_island(in, p_sub, w_isl, /*allow_prefix_offload=*/true));
          }
        }
      }
    }
  }

  return best;
}

namespace {

double plan_imbalance_score(const PlanIn& in, const PlanOut& po) {
  double sum_sq = 0.0;
  const int k_st = static_cast<int>(po.stages.size());
  const bool spec_imb = !in.spec_stage_bytes.empty() || in.mtp_last_bytes > 0;
  for (size_t idx = 0; idx < po.stages.size(); ++idx) {
    const auto& st = po.stages[idx];
    double l = static_cast<double>(st.layer_end - st.layer_begin);
    if (spec_imb && k_st > 1) {
      if (idx == 0) l += 0.60;
      else if (idx + 1 == po.stages.size()) l += (k_st >= 8 ? 2.20 : 1.40);
      else if (k_st >= 8 && idx + 2 == po.stages.size()) l += 1.10;
    }
    sum_sq += l * l;
  }
  return sum_sq;
}

auto unified_plan_sort_key(const PlanIn& in, const PlanOut& p, const std::map<int, int>* dev_share_cnt = nullptr) {
  const bool fits = p.fits;
  const bool full = fits && all_stages_full_resident(p);
  const bool fin = fits && std::isfinite(p.token_ms);
  int adj_same = 0;
  for (size_t k = 0; k + 1 < p.stages.size(); ++k) {
    const int da = in.cards[static_cast<size_t>(p.stages[k].card)].device;
    const int db = in.cards[static_cast<size_t>(p.stages[k + 1].card)].device;
    if (da >= 0 && da == db) ++adj_same;
  }
  int tail_shared = 0;
  if (dev_share_cnt) {
    const size_t ns = p.stages.size();
    const size_t start = ns > 3 ? ns - 3 : 0;
    for (size_t k = start; k < ns; ++k) {
      const int d = in.cards[static_cast<size_t>(p.stages[k].card)].device;
      auto it = dev_share_cnt->find(d);
      if (it != dev_share_cnt->end() && it->second > 1) ++tail_shared;
    }
  }
  double max_st_ms = 0.0;
  for (const auto& st : p.stages) max_st_ms = std::max(max_st_ms, st.dense_ms + st.miss_ms);
  const bool heavy_tail = (in.mtp_last_bytes > 0 || !in.spec_stage_bytes.empty());
  // In L1 pipelined speculative decoding (heavy_tail == true, K >= 2), ~65% of windows end with a doomed
  // overlapped successor: any earlier stage slower than the terminal stage triggers deferred undos and a
  // settle stall of max(0, max_{k < K-1} T_k - T_{K-1}) before the fresh window enters the pipeline.
  // Rank candidates by effective L1 cadence (p.token_ms + 0.65 * settle_stall_ms) while keeping
  // PlanOut::token_ms untouched as pure serial sum_stage_ms + sum_hop_ms.
  double settle_stall_ms = 0.0;
  if (fin && heavy_tail && p.stages.size() >= 2) {
    double prefix_max_ms = 0.0;
    for (size_t k = 0; k + 1 < p.stages.size(); ++k) {
      prefix_max_ms = std::max(prefix_max_ms, p.stages[k].dense_ms + p.stages[k].miss_ms);
    }
    const double last_ms = p.stages.back().dense_ms + p.stages.back().miss_ms;
    settle_stall_ms = std::max(0.0, prefix_max_ms - last_ms);
  }
  const double d2_mult =
      (in.prefer_tp_for_dflash2 && full && (p.stages.size() == 1 || p.mode == ParallelMode::TpEp)) ? 0.70 : 1.0;
  const double rank_ms = fin ? ((p.token_ms + 0.65 * settle_stall_ms) * d2_mult) : std::numeric_limits<double>::max();
  const double off_rank_st_ms = fin ? (max_st_ms + 0.65 * settle_stall_ms) : std::numeric_limits<double>::max();
  const int64_t ms_bucket = !fin ? std::numeric_limits<int64_t>::max()
                                 : llround_clamped(rank_ms * 4.0);
  const int64_t off_max_st_bucket = (!full && fin)
                                        ? llround_clamped(off_rank_st_ms * 20.0)
                                        : 0;
  int starved_stages = 0;
  if (full && p.stages.size() >= 2) {
    for (size_t idx = 0; idx < p.stages.size(); ++idx) {
      const auto& st = p.stages[idx];
      const uint64_t cv = in.cards[static_cast<size_t>(st.card)].vram;
      if (cv < 12'000'000'000ull) continue;
      const uint64_t used = st.fixed + st.dense + st.state + st.tree + st.mtp + st.workspace + st.expert_total;
      const uint64_t free_b = cv > used ? (cv - used) : 0ull;
      const uint64_t min_hr = (idx + 1 == p.stages.size()) ? 1'500'000'000ull : 750'000'000ull;
      if (free_b < min_hr) ++starved_stages;
    }
  }
  const size_t full_stages = full ? p.stages.size() : 0u;
  // When terminal stage carries MTP/spec overhead, prefer largest-VRAM card LAST (both full-VRAM and
  // offloading) to absorb Head+MTP+terminal S4 workspace and eliminate front-stage L1 settle stalls;
  // without MTP and with ample headroom, preserve 32G-first tie-break.
  const int64_t tail_pref = (!p.stages.empty() && (full || heavy_tail))
                                ? (heavy_tail
                                       ? -static_cast<int64_t>(in.cards[static_cast<size_t>(p.stages.back().card)].vram >> 10)
                                       : static_cast<int64_t>(in.cards[static_cast<size_t>(p.stages.back().card)].vram >> 10))
                                : 0;
  const int64_t head_pref = (!p.stages.empty() && (full || heavy_tail))
                                ? (heavy_tail
                                       ? static_cast<int64_t>(in.cards[static_cast<size_t>(p.stages.front().card)].vram >> 10)
                                       : -static_cast<int64_t>(in.cards[static_cast<size_t>(p.stages.front().card)].vram >> 10))
                                : 0;
  const int64_t imb_bucket = fin ? llround_clamped(plan_imbalance_score(in, p) * 100.0)
                                 : std::numeric_limits<int64_t>::max();
  const double exact_ms = rank_ms;
  return std::make_tuple(fits ? 0 : 1, full ? 0 : 1, adj_same, tail_shared, starved_stages, ms_bucket,
                         off_max_st_bucket, full_stages, tail_pref, head_pref, imb_bucket, exact_ms, p.stages.size());
}

}  // namespace

std::vector<PlanOut> plan_candidates(const PlanIn& in, int keep) {
  const int n = static_cast<int>(in.cards.size());
  std::vector<PlanOut> all;
  auto pkg_of_card = [&](int c) {
    const int s = in.cards[static_cast<size_t>(c)].socket_id;
    return s >= 0 ? s : 999;
  };
  auto better_plan = [&](const PlanOut& a, const PlanOut& b) {
    return unified_plan_sort_key(in, a) < unified_plan_sort_key(in, b);
  };
  std::vector<std::vector<int>> subsets;
  if (n <= 10) {
    for (int mask = 1; mask < (1 << n); ++mask) {
      std::vector<int> s;
      for (int c = 0; c < n; ++c)
        if (mask & (1 << c)) s.push_back(c);
      subsets.push_back(std::move(s));
    }
  } else {
    for (int c = 0; c < n; ++c) subsets.push_back({c});
    std::vector<int> by_vram(static_cast<size_t>(n));
    for (int c = 0; c < n; ++c) by_vram[static_cast<size_t>(c)] = c;
    std::stable_sort(by_vram.begin(), by_vram.end(), [&](int a, int b) {
      const auto& ca = in.cards[static_cast<size_t>(a)];
      const auto& cb = in.cards[static_cast<size_t>(b)];
      const int64_t la = llround_clamped(ca.link_gbs * 1e4), lb = llround_clamped(cb.link_gbs * 1e4);
      const int64_t sa = llround_clamped(ca.speed * 1e4), sb = llround_clamped(cb.speed * 1e4);
      return std::make_tuple(ca.vram, la, sa) > std::make_tuple(cb.vram, lb, sb);
    });
    const int max_k = in.layers.empty() ? n : std::min(n, static_cast<int>(in.layers.size()));
    for (int k = 2; k <= max_k; ++k) {
      std::vector<int> s(static_cast<size_t>(k));
      for (int c = 0; c < k; ++c) s[static_cast<size_t>(c)] = c;
      subsets.push_back(s);
      std::vector<int> vs(by_vram.begin(), by_vram.begin() + k);
      std::sort(vs.begin(), vs.end());
      if (vs != s) subsets.push_back(std::move(vs));
    }
  }
  for (const auto& base_order : subsets) {

    // Order A: existing PCI / NUMA topology order
    std::vector<int> ord_pci = base_order;
    std::stable_sort(ord_pci.begin(), ord_pci.end(), [&](int a, int b) {
      const int pa = pkg_of_card(a), pb = pkg_of_card(b);
      if (pa != pb) return pa < pb;
      const int na = in.cards[static_cast<size_t>(a)].numa_node, nb = in.cards[static_cast<size_t>(b)].numa_node;
      if (na != nb && na >= 0 && nb >= 0) return na < nb;
      return a < b;
    });

    // Order B: compute speed ascending (fastest card at the last stage for Head + MTP)
    std::vector<int> ord_speed = ord_pci;
    std::stable_sort(ord_speed.begin(), ord_speed.end(), [&](int a, int b) {
      const auto& ca = in.cards[static_cast<size_t>(a)];
      const auto& cb = in.cards[static_cast<size_t>(b)];
      const int64_t sa = llround_clamped(ca.speed * 1e4), sb = llround_clamped(cb.speed * 1e4);
      const int64_t la = llround_clamped(ca.link_gbs * 1e4), lb = llround_clamped(cb.link_gbs * 1e4);
      return std::make_tuple(sa, ca.vram, la) < std::make_tuple(sb, cb.vram, lb);
    });

    // Order C: VRAM capacity ascending (largest-VRAM card at the last stage for Head + MTP when spilling)
    std::vector<int> ord_vram = ord_pci;
    std::stable_sort(ord_vram.begin(), ord_vram.end(), [&](int a, int b) {
      const auto& ca = in.cards[static_cast<size_t>(a)];
      const auto& cb = in.cards[static_cast<size_t>(b)];
      const int64_t sa = llround_clamped(ca.speed * 1e4), sb = llround_clamped(cb.speed * 1e4);
      const int64_t la = llround_clamped(ca.link_gbs * 1e4), lb = llround_clamped(cb.link_gbs * 1e4);
      return std::make_tuple(ca.vram, sa, la) < std::make_tuple(cb.vram, sb, lb);
    });

    // VRAM-descending order: VRAM capacity descending (largest-VRAM dual-rank card at Stage 0, fast single-rank card at Stage N-1 when 100% resident)
    std::vector<int> ord_vram_desc = ord_pci;
    std::stable_sort(ord_vram_desc.begin(), ord_vram_desc.end(), [&](int a, int b) {
      const auto& ca = in.cards[static_cast<size_t>(a)];
      const auto& cb = in.cards[static_cast<size_t>(b)];
      const int64_t sa = llround_clamped(ca.speed * 1e4), sb = llround_clamped(cb.speed * 1e4);
      const int64_t la = llround_clamped(ca.link_gbs * 1e4), lb = llround_clamped(cb.link_gbs * 1e4);
      return std::make_tuple(-static_cast<int64_t>(ca.vram >> 10), sa, la) <
             std::make_tuple(-static_cast<int64_t>(cb.vram >> 10), sb, lb);
    });

    // Order C3: lead socket first, VRAM descending within each socket
    int lead_pkg = 999;
    uint64_t max_vram_seen = 0;
    for (int c_idx : ord_pci) {
      const uint64_t v = in.cards[static_cast<size_t>(c_idx)].vram;
      if (v > max_vram_seen) {
        max_vram_seen = v;
        lead_pkg = pkg_of_card(c_idx);
      }
    }
    std::vector<int> ord_pkg_vram_desc = ord_pci;
    std::stable_sort(ord_pkg_vram_desc.begin(), ord_pkg_vram_desc.end(), [&](int a, int b) {
      const int pa = pkg_of_card(a), pb = pkg_of_card(b);
      if (pa != pb) {
        if (pa == lead_pkg) return true;
        if (pb == lead_pkg) return false;
        return pa < pb;
      }
      return in.cards[static_cast<size_t>(a)].vram > in.cards[static_cast<size_t>(b)].vram;
    });

    // Order C4: non-lead sockets first, lead socket last, VRAM ascending within each socket (<=1 cross-socket hop, largest VRAM last)
    std::vector<int> ord_pkg_vram_asc = ord_pci;
    std::stable_sort(ord_pkg_vram_asc.begin(), ord_pkg_vram_asc.end(), [&](int a, int b) {
      const int pa = pkg_of_card(a), pb = pkg_of_card(b);
      if (pa != pb) {
        if (pa == lead_pkg) return false;
        if (pb == lead_pkg) return true;
        return pa < pb;
      }
      return in.cards[static_cast<size_t>(a)].vram < in.cards[static_cast<size_t>(b)].vram;
    });

    // Order D: effective PCIe link bandwidth ascending (accounts for PLX shared upstream cap)
    auto eff_link = [](const CardIn& c) {
      return (c.upstream_group >= 0 && c.upstream_cap_gbs > 0.0)
                 ? std::min(c.link_gbs, c.upstream_cap_gbs * 0.5)
                 : c.link_gbs;
    };
    std::vector<int> ord_link = ord_pci;
    std::stable_sort(ord_link.begin(), ord_link.end(), [&](int a, int b) {
      const auto& ca = in.cards[static_cast<size_t>(a)];
      const auto& cb = in.cards[static_cast<size_t>(b)];
      const int64_t la = llround_clamped(eff_link(ca) * 1e4), lb = llround_clamped(eff_link(cb) * 1e4);
      const int64_t sa = llround_clamped(ca.speed * 1e4), sb = llround_clamped(cb.speed * 1e4);
      return std::make_tuple(la, sa, ca.vram) < std::make_tuple(lb, sb, cb.vram);
    });

    std::vector<std::vector<int>> unique_orders;
    auto add_ord = [&](const std::vector<int>& o) {
      if (std::find(unique_orders.begin(), unique_orders.end(), o) == unique_orders.end())
        unique_orders.push_back(o);
    };
    for (auto& cand_ord : {ord_pci, ord_speed, ord_vram, ord_vram_desc, ord_pkg_vram_desc, ord_pkg_vram_asc, ord_link}) add_ord(cand_ord);
    if (base_order.size() <= 3) {
      std::vector<int> perm = base_order;
      std::sort(perm.begin(), perm.end());
      do {
        add_ord(perm);
      } while (std::next_permutation(perm.begin(), perm.end()));
    }

    PlanOut best_for_subset;
    for (const auto& ord : unique_orders) {
      PlanOut p = plan_split(in, ord);
      if (!p.fits) continue;
      if (!best_for_subset.fits || better_plan(p, best_for_subset)) best_for_subset = std::move(p);
    }
    if (best_for_subset.fits) all.push_back(std::move(best_for_subset));
  }
  std::sort(all.begin(), all.end(), better_plan);
  if (static_cast<int>(all.size()) > keep) all.resize(static_cast<size_t>(keep));
  return all;
}

PlanOut select_auto_stage_plan(const PlanIn& in) {
  if (in.layers.empty() || in.cards.empty()) return {};
  const auto cands = plan_candidates(in, 1);
  if (!cands.empty() && cands.front().fits) return cands.front();
  return {};
}

std::vector<int> select_auto_stages(const PlanIn& in) {
  if (!in.layers.empty()) {
    const PlanOut best = select_auto_stage_plan(in);
    if (best.fits) {
      std::vector<int> out;
      out.reserve(best.stages.size());
      for (const auto& stage : best.stages) out.push_back(stage.card);
      return out;
    }
  }
  int n_wide = 0;
  uint64_t max_wide_vram = 0;
  for (const auto& c : in.cards) {
    if (!plan::is_narrow_pcie_link(c.link_gbs)) {
      ++n_wide;
      max_wide_vram = std::max(max_wide_vram, c.vram);
    }
  }
  static std::mutex narrow_log_mu;
  static std::map<int, bool> narrow_logged;
  std::vector<int> out;
  for (size_t i = 0; i < in.cards.size(); ++i) {
    const auto& c = in.cards[i];
    if (n_wide >= 2 && plan::is_narrow_pcie_link(c.link_gbs) && c.vram <= max_wide_vram) {
      bool first_notice = false;
      {
        std::lock_guard<std::mutex> lk(narrow_log_mu);
        if (!narrow_logged[c.device]) {
          narrow_logged[c.device] = true;
          first_notice = true;
        }
      }
      if (first_notice) {
        std::fprintf(stderr,
                     "s7: excluding narrow-link card %d (%s, %.1f GB, %.1f GB/s) from auto stage selection; pass explicit --stages to include\n",
                     c.device, c.label.c_str(), static_cast<double>(c.vram) / 1e9, c.link_gbs);
      }
      continue;
    }
    out.push_back(static_cast<int>(i));
  }
  std::stable_sort(out.begin(), out.end(), [&](int a, int b) {
    const auto& ca = in.cards[static_cast<size_t>(a)];
    const auto& cb = in.cards[static_cast<size_t>(b)];
    const int64_t sa = llround_clamped(ca.speed * 1e4), sb = llround_clamped(cb.speed * 1e4);
    const int64_t la = llround_clamped(ca.link_gbs * 1e4), lb = llround_clamped(cb.link_gbs * 1e4);
    return std::make_tuple(ca.vram, sa, la) > std::make_tuple(cb.vram, sb, lb);
  });
  return out;
}

PipelineConfig pipeline_from_options(const std::map<std::string, std::string>& o, const gpu::Config& base, const gguf::ModelFiles& mf,
                                     const model::ModelBinding& mb, const spec::SpecConfig* spec_cfg) {
  auto get = [&](const char* k, const std::string& d) {
    const auto it = o.find(k);
    return it == o.end() ? d : it->second;
  };
  PipelineConfig pc;
  pc.base = base;
  if (o.count("opt-in") || o.count("disable")) {
    kern::validate_selection_csv(get("opt-in", ""), o.count("opt-in") != 0,
                                 get("disable", ""), o.count("disable") != 0);
    if (o.count("opt-in")) {
      const auto extra = kern::split_selection_csv(get("opt-in", ""), "--opt-in");
      if (pc.base.sel.fast_preset) {
        for (const auto& f : extra) {
          if (!pc.base.sel.has_opt_in(f)) pc.base.sel.opt_in.push_back(f);
        }
      } else {
        pc.base.sel.opt_in = extra;
      }
    }
    if (o.count("disable")) {
      const std::string dis = get("disable", "");
      pc.base.sel.disable = (dis == "none") ? std::vector<std::string>{} : kern::split_selection_csv(dis, "--disable");
    }
  }
  kern::validate_selection_options(pc.base.sel);
  if (o.count("kv")) {
    const std::string kv_opt = get("kv", "");
    if (!kv_opt.empty() && kv_opt != "auto") {
      pc.base.kv_mode = parse_kv_mode(kv_opt);
      pc.base.kv_auto_selected = false;
      if (!pc.base.kv_mode.has_value()) {
        fail("--kv {}: expected f16, k32, f32, i8, q4, or auto", kv_opt);
      }
    }
  }
  const std::vector<int> devs = int_list(get("stages", ""));
  if (devs.empty()) fail("--stages: list the CUDA devices of the stages, e.g. 0,1");
  const int n = static_cast<int>(devs.size());
  const auto stage_ram = explicit_stage_ram(o, devs.size());  // validate before any inventory or stage preparation
  const auto cpus = split_str(get("stage-cpus", ""), '/');
  if (!cpus.empty() && cpus.size() != devs.size())
    fail("s7: stage-cpus needs {} entries (/ separated), got {}", devs.size(), cpus.size());
  const auto lcpus = split_str(get("stage-load-cpus", ""), '/');
  if (!lcpus.empty() && lcpus.size() != devs.size())
    fail("s7: stage-load-cpus needs {} entries (/ separated), got {}", devs.size(), lcpus.size());
  const auto vram = split_str(get("stage-expert-vram-gb", ""), '/');
  if (!vram.empty() && vram.size() != devs.size())
    fail("s7: stage-expert-vram-gb needs {} entries (/ separated), got {}", devs.size(), vram.size());
  const std::string split = get("split", "auto");
  ParallelMode req_pm = ParallelMode::Auto;
  if (const char* env_pm = std::getenv("VX_PARALLEL_MODE"); env_pm && *env_pm) {
    if (!try_parse_parallel_mode(env_pm, req_pm))
      fail("VX_PARALLEL_MODE={}: expected auto, pp, tp_ep, or hybrid", env_pm);
  }
  if (o.count("parallel")) {
    const std::string pm_str = get("parallel", "");
    if (!pm_str.empty()) {
      const bool numeric = std::all_of(pm_str.begin(), pm_str.end(), [](unsigned char ch) { return ch >= '0' && ch <= '9'; });
      if (!numeric && !try_parse_parallel_mode(pm_str, req_pm))
        fail("--parallel {}: expected auto, pp, tp_ep, hybrid, or a replica count", pm_str);
    }
  }
  std::vector<std::pair<int, int>> ranges;
  std::vector<int> chosen_order(static_cast<size_t>(n));
  for (int i = 0; i < n; ++i) chosen_order[static_cast<size_t>(i)] = i;
  probe::Options po;
  if (get("stages", "") != "auto") po.devices = devs;
  const probe::Result pr = probe::load_or_run_cached(po, &probe::probe_gpus);
  for (const auto& mbw : pr.membw) {
    if (mbw.node < 0 && mbw.read_gbs > pc.base.cached_cpu_bw_gbs) pc.base.cached_cpu_bw_gbs = mbw.read_gbs;
  }
  std::map<int, int> dev_share_cnt;
  for (int d : devs) dev_share_cnt[d]++;
  std::vector<double> sim_link_gbs;
  if (const char* el = std::getenv("VX_SIM_STAGE_LINK_GBS"); el && *el) {
    for (const auto& tok : split_str(el, ','))
      if (!tok.empty()) sim_link_gbs.push_back(parse_double_strict(tok, "VX_SIM_STAGE_LINK_GBS"));
  } else if (const char* el1 = std::getenv("VX_SIM_LINK_GBS"); el1 && *el1) {
    for (const auto& tok : split_str(el1, ','))
      if (!tok.empty()) sim_link_gbs.push_back(parse_double_strict(tok, "VX_SIM_LINK_GBS"));
  }
  const bool quiet_preselect = o.count("vx_quiet_preselect") > 0;
  std::vector<uint64_t> card_vram_by_idx(static_cast<size_t>(n), 0);
  std::vector<bool> sim_vram_by_idx(static_cast<size_t>(n), false);
  std::vector<bool> wddm_stage_by_idx(static_cast<size_t>(n), false);
  for (int idx = 0; idx < n; ++idx) {
    const int d = devs[static_cast<size_t>(idx)];
    uint64_t v = 0;
    std::string drv_model;
    for (const auto& g : pr.gpus)
      if (g.index == d) {
        v = g.vram_total;
        drv_model = g.driver_model;
      }
    if (!v) fail("--stages: no CUDA device {}", d);
    const uint64_t raw_v = v;
    const int share = std::max(1, dev_share_cnt[d]);
    if (share > 1) v /= static_cast<uint64_t>(share);
    const uint64_t sim_v = gpu::sim_vram_bytes_for_device(idx, v);
    if (sim_v > 0 && sim_v != v) {
      v = sim_v;
      sim_vram_by_idx[static_cast<size_t>(idx)] = true;
      if (!quiet_preselect) {
        std::printf("s7: [SIM_VRAM stage %d (device %d): %.2f GiB]\n", idx, d, static_cast<double>(v) / 1073741824.0);
      }
    } else {
#if defined(_WIN32)
      if (drv_model != "TCC") {
        v = std::min<uint64_t>(v, gpu::wddm_proc_cap_bytes(raw_v, false) / static_cast<uint64_t>(share));
        wddm_stage_by_idx[static_cast<size_t>(idx)] = true;
      }
#else
      (void)raw_v;
      (void)drv_model;
#endif
    }
    card_vram_by_idx[static_cast<size_t>(idx)] = v;
  }
#if defined(_WIN32)
  if (n > 1) {
    uint64_t sum_wddm_vram = 0;
    int n_wddm = 0;
    for (int idx = 0; idx < n; ++idx) {
      if (wddm_stage_by_idx[static_cast<size_t>(idx)]) {
        sum_wddm_vram += card_vram_by_idx[static_cast<size_t>(idx)];
        ++n_wddm;
      }
    }
    if (n_wddm > 1) {
      const auto mi = platform::memory_info();
      if (mi.commit_avail > 0) {
        const uint64_t wddm_commit_cap =
            mi.commit_avail > (4ULL << 30) ? (mi.commit_avail - (4ULL << 30)) : (mi.commit_avail * 3ULL / 4ULL);
        if (sum_wddm_vram > wddm_commit_cap && sum_wddm_vram > 0) {
          const double scale = static_cast<double>(wddm_commit_cap) / static_cast<double>(sum_wddm_vram);
          for (int idx = 0; idx < n; ++idx) {
            if (wddm_stage_by_idx[static_cast<size_t>(idx)]) {
              card_vram_by_idx[static_cast<size_t>(idx)] =
                  static_cast<uint64_t>(static_cast<double>(card_vram_by_idx[static_cast<size_t>(idx)]) * scale);
            }
          }
        }
      }
    }
  }
#else
  (void)wddm_stage_by_idx;
#endif
  bool prefer_host_link = false;
  if (split == "auto") {
    const auto ci_auto = platform::cpu_info();
    auto pkg_of_node = [&](int node) {
      if (node < 0) return -1;
      for (const auto& lc : ci_auto.cpus)
        if (lc.numa_node == node) return lc.package;
      return -1;
    };
    std::vector<CardIn> cards;
    std::vector<int> card_sm_clk;
    std::vector<double> solo_h2d;
    struct BwCache { double h2d = 0.0, d2h = 0.0, hbm = 0.0; };
    static std::mutex bw_mu;
    static std::map<int, BwCache> bw_cache;
    static std::map<std::pair<std::vector<int>, std::vector<double>>, probe::MultiGpuProbe> topo_cache;
    static double cached_host_bw_gbs = -1.0;
    probe::MultiGpuProbe mtopo;
    ScopedPairTopo pair_scope(nullptr);
    for (int idx = 0; idx < n; ++idx) {
      const int d = devs[static_cast<size_t>(idx)];
      CardIn c;
      c.device = d;
      int sm_clk = 0;
      for (const auto& g : pr.gpus)
        if (g.index == d) {
          c.label = g.name;
          c.vram = card_vram_by_idx[static_cast<size_t>(idx)];
          c.phys_vram = sim_vram_by_idx[static_cast<size_t>(idx)] ? card_vram_by_idx[static_cast<size_t>(idx)] : g.vram_total;
          c.numa_node = g.numa_node;
          c.socket_id = pkg_of_node(g.numa_node);
          c.arch_cc = g.cc_major * 10 + g.cc_minor;
          c.integrated = g.integrated;
          sm_clk = g.sm_clock_max_mhz;
          // Reuse cached probe H2D/D2H/HBM first; fall back to direct DMA measurement only if missing.
          double h2d = 0.0, d2h = 0.0, hbm = 0.0;
          for (const auto& lm : pr.links) {
            if (lm.gpu == d) {
              h2d = lm.h2d_gbs;
              d2h = lm.d2h_gbs;
              hbm = lm.hbm_gbs;
              break;
            }
          }
          if (h2d == 0.0 && d2h == 0.0 && hbm == 0.0) {
            std::lock_guard<std::mutex> lk(bw_mu);
            auto it_bw = bw_cache.find(d);
            if (it_bw != bw_cache.end()) {
              h2d = it_bw->second.h2d;
              d2h = it_bw->second.d2h;
              hbm = it_bw->second.hbm;
            }
          }
          if (h2d == 0.0 && d2h == 0.0 && hbm == 0.0) {
            probe::measure_device_bandwidth(d, h2d, d2h, hbm);
            std::lock_guard<std::mutex> lk(bw_mu);
            bw_cache[d] = {h2d, d2h, hbm};
          }
          kern::CardKey ck;
          ck.set_pcie_link(g.pcie_gen, g.pcie_width, g.pcie_gen_max, g.pcie_width_max, h2d > 0.0);
          const int eff_gen = ck.pcie_gen;
          const int eff_width = ck.pcie_width;
          const double lane = eff_gen >= 4 ? 1.97 : eff_gen == 3 ? 0.985 : 0.5;
          const double nom_link = eff_width > 0 ? 0.81 * lane * eff_width : 6.4;
          const double h2d_q = std::round(h2d * 5.0) * 0.2;
          const double hbm_q = std::round(hbm / 25.0) * 25.0;
          c.link_gbs = h2d_q > 0.0 ? h2d_q : nom_link;
          if (!sim_link_gbs.empty()) {
            const double sl = sim_link_gbs[std::min<size_t>(static_cast<size_t>(idx), sim_link_gbs.size() - 1)];
            if (sl > 0.0) c.link_gbs = sl;
          }
          const double est_hbm = plan::estimate_unprobed_hbm_gbs(
              g.cc_major, g.cc_minor, c.vram, g.mem_clock_max_mhz, g.integrated);
          c.vram_bw_gbs = hbm_q > 0.0 ? hbm_q : est_hbm;
          const double bw_ratio = c.vram_bw_gbs / 825.0;
          const double clk_ratio = g.sm_clock_max_mhz > 0 ? (static_cast<double>(g.sm_clock_max_mhz) / 1530.0) : bw_ratio;
          c.speed = (hbm_q > 0.0 && g.sm_clock_max_mhz > 0) ? (0.65 * bw_ratio + 0.35 * clk_ratio)
                                                            : (hbm_q > 0.0 ? bw_ratio : (0.65 * bw_ratio + 0.35 * clk_ratio));
        }
      if (!c.vram) fail("--stages: no CUDA device {}", d);
      solo_h2d.push_back(c.link_gbs);
      cards.push_back(c);
      card_sm_clk.push_back(sm_clk);
    }
    // Snap single-shot HBM bandwidth measurement jitter across cards of the same architecture (within 2.5% of arch max
    // and only when SM clock is also within 3% so PCIe V100 1380 MHz and SXM2 V100 1530 MHz retain distinct speeds).
    for (size_t i = 0; i < cards.size(); ++i) {
      double max_bw = cards[i].vram_bw_gbs, max_spd = cards[i].speed;
      int max_clk = card_sm_clk[i];
      for (size_t j = 0; j < cards.size(); ++j) {
        if (cards[j].arch_cc == cards[i].arch_cc && cards[j].vram_bw_gbs > max_bw) {
          max_bw = cards[j].vram_bw_gbs;
          max_spd = cards[j].speed;
          max_clk = card_sm_clk[j];
        }
      }
      const bool clk_close = (card_sm_clk[i] <= 0 || max_clk <= 0) ||
                             (std::abs(card_sm_clk[i] - max_clk) <= 0.03 * static_cast<double>(max_clk));
      if (max_bw > 0.0 && std::abs(cards[i].vram_bw_gbs - max_bw) <= 0.025 * max_bw && clk_close) {
        cards[i].vram_bw_gbs = max_bw;
        cards[i].speed = max_spd;
      }
    }
    if (devs.size() >= 2) {
      bool have_topo = false;
      const auto topo_key = std::make_pair(devs, solo_h2d);
      {
        std::lock_guard<std::mutex> lk(bw_mu);
        auto it_tp = topo_cache.find(topo_key);
        if (it_tp != topo_cache.end()) {
          mtopo = it_tp->second;
          have_topo = true;
        }
      }
      if (!have_topo) {
        mtopo = probe::probe_multi_topology(devs, pr.gpus, solo_h2d);
        std::lock_guard<std::mutex> lk(bw_mu);
        topo_cache[topo_key] = mtopo;
      }
      pair_scope.reset(&mtopo.pairs);
      for (size_t i = 0; i < cards.size(); ++i) {
        if (i < mtopo.upstream_group.size()) cards[i].upstream_group = mtopo.upstream_group[i];
        if (i < mtopo.upstream_cap_gbs.size()) cards[i].upstream_cap_gbs = mtopo.upstream_cap_gbs[i];
        if (i < mtopo.has_nvlink.size()) cards[i].nvlink = mtopo.has_nvlink[i];
        cards[i].p2p_bw_gbs = 0.0;
        if (i < mtopo.topo_notes.size()) cards[i].topo_note = mtopo.topo_notes[i];
      }
    }
    double host_dram_bw_gbs = pc.base.cached_cpu_bw_gbs;
    if (const char* shbw = std::getenv("VX_SIM_HOST_BW_GBS"); shbw && *shbw) {
      host_dram_bw_gbs = std::max(0.0, std::atof(shbw));
    } else if (host_dram_bw_gbs <= 0.0) {
      {
        std::lock_guard<std::mutex> lk(bw_mu);
        host_dram_bw_gbs = cached_host_bw_gbs;
      }
      if (host_dram_bw_gbs < 0.0) {
        probe::Options hpo;
        hpo.measure_memory = true;
        hpo.measure_links = false;
        const probe::Result hpr = probe::probe_host(hpo);
        double measured_bw = 0.0;
        for (const auto& mbw : hpr.membw) {
          if (mbw.node < 0) measured_bw = std::max(measured_bw, mbw.read_gbs);
        }
        std::lock_guard<std::mutex> lk(bw_mu);
        cached_host_bw_gbs = measured_bw;
        host_dram_bw_gbs = measured_bw;
      }
    }
    if (host_dram_bw_gbs > 0.0 && pc.base.cached_cpu_bw_gbs <= 0.0) pc.base.cached_cpu_bw_gbs = host_dram_bw_gbs;
    const KvMode km = gpu::resolve_kv_mode(pc.base);
    PlanIn in = plan_input(mf, mb, cards, pc.base.max_context, pc.base.max_requests, kv_k_bytes(km), km);
    in.host_cpu_bw_gbs = host_dram_bw_gbs;
    in.host_physical_cores = ci_auto.physical_cores;
    in.topo_pairs = mtopo.pairs;
    in.parallel_mode = req_pm;
    {
      const auto d2m_opt = platform::env_utf8("VX_DFLASH2_MODEL");
      // Only S2 callers (spec_cfg != nullptr with allow_dflash2) ever attach a DFlash2 session;
      // plain MultiEngine callers (`vx run`, `vx prefill`) pass spec_cfg == nullptr and must not reserve DFlash2 VRAM.
      // Check runtime/build eligibility via spec::dflash2::live_enabled() so -DCX_ENABLE_DFLASH2=OFF never reserves.
      const bool caller_allows_d2 = (spec_cfg != nullptr) && spec_cfg->allow_dflash2;
#if !defined(VX_HOST_ONLY_STUBS)
      const bool d2_build_live = spec::dflash2::live_enabled();
#else
      const bool d2_build_live = (d2m_opt && !d2m_opt->empty());
#endif
      const bool d2_eligible = !mb.hp.is_mistral5() && caller_allows_d2 && d2_build_live && d2m_opt && !d2m_opt->empty() &&
                               !o.count("no-drafter") && get("draft", "auto") != "0" &&
                               get("policies", "") != "none" &&
                               (pc.base.sel.mode == kern::Mode::Default || pc.base.sel.lossless_preset) &&
                               !pc.base.sel.require_batch_invariance && !pc.base.sel.verify;
      in.prefer_tp_for_dflash2 = d2_eligible;
      if (d2_eligible) {
        const auto da = spec::dflash2::resolve_env_device_assignment();
        const int eff_dev2 = da.resolved_dev2(-1);
        in.dflash2_device = da.dev1;
        in.dflash2_devices = da.dev1_list;
        in.dflash2_device2 = eff_dev2;
        const auto d2_shape = spec::dflash2::read_checkpoint_shape(*d2m_opt, mb.hp.n_embd, mb.hp.n_vocab);
        const std::filesystem::path gguf_dir =
            mf.shards().empty() ? std::filesystem::path() : mf.shards().front().path.parent_path();
        const auto* emb_t = mf.tensor("token_embd.weight") ? mf.tensor("token_embd.weight") : mf.tensor("token_embd");
        const int emb_type = emb_t ? static_cast<int>(emb_t->type) : 8;
        const uint64_t emb_rows = (emb_t && emb_t->shape.size() >= 2) ? emb_t->shape[1] : 0ULL;
        const auto* out_t = mf.tensor("output.weight") ? mf.tensor("output.weight")
                          : (mf.tensor("output") ? mf.tensor("output") : emb_t);
        const int out_type = out_t ? static_cast<int>(out_t->type) : emb_type;
        const uint64_t out_rows = (out_t && out_t->shape.size() >= 2) ? out_t->shape[1] : 0ULL;
        if (da.dev1 >= 0) {
          for (const auto& g : pr.gpus) {
            if (g.index == da.dev1 && g.error.empty()) {
              in.dflash2_dev1_phys_vram = spec::dflash2::effective_draft_vram_bytes(da.dev1, g.vram_total);
              in.dflash2_dev1_cc_major = g.cc_major;
              break;
            }
          }
        }
        if (eff_dev2 >= 0) {
          for (const auto& g : pr.gpus) {
            if (g.index == eff_dev2 && g.error.empty()) {
              in.dflash2_dev2_phys_vram = spec::dflash2::effective_draft_vram_bytes(eff_dev2, g.vram_total);
              in.dflash2_dev2_cc_major = g.cc_major;
              break;
            }
          }
        }
        // Cache all 3 VRAM tiers ({>13.5 GB VRAM emb, 10-12 GiB host emb, <10 GiB 64K+host emb+auto Q4})
        // x cc_q4={cc>=7, cc<7} estimates so each candidate order evaluates exact head vocab, host_emb,
        // and Q4 mode matching dflash2_engine.cuh:init() and dflash2_cuda.cu.
        const bool d1_is_aux = (!da.dev1_list.empty())
            ? std::none_of(cards.begin(), cards.end(), [&](const CardIn& cd) {
                return std::find(da.dev1_list.begin(), da.dev1_list.end(), cd.device) != da.dev1_list.end();
              })
            : ((da.dev1 >= 0) &&
               std::none_of(cards.begin(), cards.end(), [&](const CardIn& cd) { return cd.device == da.dev1; }));
        spec::dflash2::DraftPlanOverride sp_plan_ov =
            (spec_cfg && spec_cfg->dflash2_plan.active && !d1_is_aux) ? spec_cfg->dflash2_plan
                                                                      : spec::dflash2::DraftPlanOverride{};
        if (spec_cfg) sp_plan_ov.prefer_en_vocab = spec_cfg->dflash2_plan.prefer_en_vocab;
        const spec::dflash2::ModelFootprintHint sp_model_hint =
            (spec_cfg && !d1_is_aux) ? spec_cfg->dflash2_model_hint : spec::dflash2::ModelFootprintHint{};
        const auto vp1_128k = spec::dflash2::make_env_engine_vram_params(
            *d2m_opt, d2_shape, gguf_dir, emb_type, mb.hp.n_vocab, in.requests, in.context,
            16ULL << 30, {}, out_type, 8, emb_rows, out_rows, 0ULL, sp_model_hint, sp_plan_ov);
        const auto vp1_128k_low = spec::dflash2::make_env_engine_vram_params(
            *d2m_opt, d2_shape, gguf_dir, emb_type, mb.hp.n_vocab, in.requests, in.context,
            12ULL << 30, {}, out_type, 8, emb_rows, out_rows, 0ULL, sp_model_hint, sp_plan_ov);
        const auto vp1_64k = spec::dflash2::make_env_engine_vram_params(
            *d2m_opt, d2_shape, gguf_dir, emb_type, mb.hp.n_vocab, in.requests, in.context,
            8ULL << 30, {}, out_type, 8, emb_rows, out_rows, 0ULL, sp_model_hint, sp_plan_ov);
        auto vp1_128k_noq4 = vp1_128k;
        vp1_128k_noq4.cc_major = 6;
        vp1_128k_noq4.q4_mode = 0;
        auto vp1_128k_low_noq4 = vp1_128k_low;
        vp1_128k_low_noq4.cc_major = 6;
        vp1_128k_low_noq4.q4_mode = 0;
        auto vp1_64k_noq4 = vp1_64k;
        vp1_64k_noq4.cc_major = 6;
        vp1_64k_noq4.q4_mode = 0;
        in.dflash2_bytes_128k = spec::dflash2::estimate_engine_vram_bytes(d2_shape, vp1_128k);
        in.dflash2_bytes_128k_low = spec::dflash2::estimate_engine_vram_bytes(d2_shape, vp1_128k_low);
        in.dflash2_bytes_64k = spec::dflash2::estimate_engine_vram_bytes(d2_shape, vp1_64k);
        in.dflash2_bytes_128k_noq4 = spec::dflash2::estimate_engine_vram_bytes(d2_shape, vp1_128k_noq4);
        in.dflash2_bytes_128k_low_noq4 = spec::dflash2::estimate_engine_vram_bytes(d2_shape, vp1_128k_low_noq4);
        in.dflash2_bytes_64k_noq4 = spec::dflash2::estimate_engine_vram_bytes(d2_shape, vp1_64k_noq4);
        const uint64_t dflt_phys = (da.dev1 >= 0)
                                       ? in.dflash2_dev1_phys_vram
                                       : (cards.empty() ? 0ULL
                                                        : (cards.back().phys_vram > 0 ? cards.back().phys_vram : cards.back().vram));
        const int dflt_cc1 = (da.dev1 >= 0 && in.dflash2_dev1_cc_major > 0)
                                 ? in.dflash2_dev1_cc_major
                                 : (cards.empty() ? 8 : (cards.back().arch_cc / 10));
        const bool dflt_128k = (dflt_phys == 0 || dflt_phys >= spec::dflash2::kPrefer128kVramBytes);
        const bool dflt_low_128k =
            dflt_128k && dflt_phys > 0 && dflt_phys <= spec::dflash2::kAutoHostEmbMaxVramBytes;
        const bool dflt_q4_1 = (dflt_cc1 <= 0 || dflt_cc1 >= 7);
        in.dflash2_bytes = dflt_q4_1
            ? (dflt_128k ? (dflt_low_128k ? in.dflash2_bytes_128k_low : in.dflash2_bytes_128k) : in.dflash2_bytes_64k)
            : (dflt_128k ? (dflt_low_128k ? in.dflash2_bytes_128k_low_noq4 : in.dflash2_bytes_128k_noq4) : in.dflash2_bytes_64k_noq4);
        if (eff_dev2 >= 0) {
          const uint64_t d2_vram = in.dflash2_dev2_phys_vram;
          const int d2_cc = (in.dflash2_dev2_cc_major > 0) ? in.dflash2_dev2_cc_major : 8;
          const bool d2_is_aux =
              std::none_of(cards.begin(), cards.end(), [&](const CardIn& cd) { return cd.device == eff_dev2; });
          spec::dflash2::DraftPlanOverride sp_plan_ov2 =
              (spec_cfg && spec_cfg->dflash2_plan.active && !d2_is_aux) ? spec_cfg->dflash2_plan
                                                                        : spec::dflash2::DraftPlanOverride{};
          if (spec_cfg) sp_plan_ov2.prefer_en_vocab = spec_cfg->dflash2_plan.prefer_en_vocab;
          const spec::dflash2::ModelFootprintHint sp_model_hint2 =
              (spec_cfg && !d2_is_aux) ? spec_cfg->dflash2_model_hint : spec::dflash2::ModelFootprintHint{};
          auto vp2_128k = spec::dflash2::make_env_engine_vram_params(
              *d2m_opt, d2_shape, gguf_dir, emb_type, mb.hp.n_vocab, 1, in.context,
              16ULL << 30, {}, out_type, d2_cc, emb_rows, out_rows, d2_vram, sp_model_hint2, sp_plan_ov2);
          auto vp2_64k = spec::dflash2::make_env_engine_vram_params(
              *d2m_opt, d2_shape, gguf_dir, emb_type, mb.hp.n_vocab, 1, in.context,
              8ULL << 30, {}, out_type, d2_cc, emb_rows, out_rows, d2_vram, sp_model_hint2, sp_plan_ov2);
          // engine2 shares engine1's resolved vocab file (dflash2_cuda.cu:2077,2158).
          vp2_128k.head_vocab_rows = vp1_128k.head_vocab_rows;
          vp2_64k.head_vocab_rows = vp1_64k.head_vocab_rows;
          auto vp2_128k_noq4 = vp2_128k;
          vp2_128k_noq4.cc_major = 6;
          vp2_128k_noq4.q4_mode = 0;
          auto vp2_64k_noq4 = vp2_64k;
          vp2_64k_noq4.cc_major = 6;
          vp2_64k_noq4.q4_mode = 0;
          in.dflash2_bytes2_128k = spec::dflash2::estimate_engine_vram_bytes(d2_shape, vp2_128k);
          in.dflash2_bytes2_64k = spec::dflash2::estimate_engine_vram_bytes(d2_shape, vp2_64k);
          in.dflash2_bytes2_128k_noq4 = spec::dflash2::estimate_engine_vram_bytes(d2_shape, vp2_128k_noq4);
          in.dflash2_bytes2_64k_noq4 = spec::dflash2::estimate_engine_vram_bytes(d2_shape, vp2_64k_noq4);
          const bool dflt_q4_2 = (in.dflash2_dev2_cc_major <= 0 || in.dflash2_dev2_cc_major >= 7);
          in.dflash2_bytes2 = dflt_q4_2 ? (dflt_128k ? in.dflash2_bytes2_128k : in.dflash2_bytes2_64k)
                                        : (dflt_128k ? in.dflash2_bytes2_128k_noq4 : in.dflash2_bytes2_64k_noq4);
        }
      }
    }
    configure_startup_budget(in, mf, mb, o, &pc.base);
    const auto vram_caps = split_str(get("stage-expert-vram-gb", ""), '/');
    for (size_t k = 0; !in.startup_budget->expert_vram_track_override && k < vram_caps.size() && k < in.cards.size(); ++k)
      if (!vram_caps[k].empty()) {
        const double cap = parse_double_strict(vram_caps[k], "--stage-expert-vram-gb");
        if (cap > 1e6)
          fail("s7: invalid per-stage expert VRAM cap");
        in.expert_vram_caps_gb[k] = cap;
      }
    if (spec_cfg) measure_spec_ranges(in, mf, mb, pc.base, *spec_cfg);
    const bool is_auto_stages =
        get("stages", "") == "auto" && cpus.empty() && lcpus.empty() && vram.empty() && stage_ram.empty();
    const char* env_auto_tpep = std::getenv("VX_AUTO_TP_EP");
    const bool allow_auto_tpep = (!env_auto_tpep || !*env_auto_tpep) ? true : (std::atoi(env_auto_tpep) != 0);
    std::vector<int> full_pool(static_cast<size_t>(n));
    for (int i = 0; i < n; ++i) full_pool[static_cast<size_t>(i)] = i;
    PlanOut opt_plan = select_optimal_auto_plan(in, full_pool, is_auto_stages, allow_auto_tpep);

    if (req_pm == ParallelMode::Hybrid && (!opt_plan.fits || opt_plan.mode != ParallelMode::Hybrid)) {
      if (n < 3) fail("--parallel hybrid requires at least 3 cards, got {}", n);
      const int tp_w = (n >= 5) ? 4 : 2;
      const int n_prefix = n - tp_w;
      if (mb.hp.n_layer <= n_prefix)
        fail("--parallel hybrid fallback requires at least {} layers for {} prefix stages + terminal TP+EP group, got {}",
             n_prefix + 1, n_prefix, mb.hp.n_layer);
      const int per_prefix = std::clamp(mb.hp.n_layer / n, 1, (mb.hp.n_layer - 1) / n_prefix);
      int cur = 0;
      for (int k = 0; k < n_prefix; ++k) {
        ranges.emplace_back(cur, cur + per_prefix);
        cur += per_prefix;
      }
      for (int k = n_prefix; k < n; ++k) ranges.emplace_back(cur, mb.hp.n_layer);
      pc.mode = ParallelMode::Hybrid;
      pc.tp_stage_begin = n_prefix;
    } else if (opt_plan.fits && opt_plan.mode == ParallelMode::Hybrid) {
      pc.mode = ParallelMode::Hybrid;
      chosen_order.clear();
      ranges.clear();
      for (const auto& st : opt_plan.stages) {
        chosen_order.push_back(st.card);
        ranges.emplace_back(st.layer_begin, st.layer_end);
      }
      if (!quiet_preselect) {
        std::printf("s7 planner (auto hybrid): %s\n", opt_plan.describe(in).c_str());
      }
    } else if ((req_pm == ParallelMode::TpEp || (opt_plan.fits && opt_plan.mode == ParallelMode::TpEp)) &&
               (req_pm == ParallelMode::TpEp ? full_pool.size() : opt_plan.stages.size()) >= 2) {
      PlanOut tp_p = (req_pm == ParallelMode::TpEp)
                         ? ((opt_plan.fits && opt_plan.mode == ParallelMode::TpEp) ? std::move(opt_plan) : plan_tp_ep(in, full_pool))
                         : std::move(opt_plan);
      if (!tp_p.fits) fail("--parallel tp_ep: {}", tp_p.why);
      const char* env_allow_part_tp = std::getenv("VX_ALLOW_PARTIAL_TP_EP");
      const bool allow_part_tp = env_allow_part_tp && *env_allow_part_tp && std::atoi(env_allow_part_tp) != 0;
      if (!allow_part_tp && !all_stages_full_resident(tp_p)) {
        for (size_t rk = 0; rk < tp_p.stages.size(); ++rk) {
          const auto& st = tp_p.stages[rk];
          if (st.expert_vram < st.expert_total) {
            const auto& cd = in.cards[static_cast<size_t>(st.card)];
            fail("--parallel tp_ep requires full per-rank VRAM residency, but rank {} (dev {}) fits only {:.2f}/{:.2f} GB of its expert slice (expert_vram < expert_total); use --parallel pp or --parallel auto",
                 rk, cd.device, st.expert_vram / 1e9, st.expert_total / 1e9);
          }
        }
        fail("--parallel tp_ep requires full per-rank VRAM residency (expert_vram < expert_total); use --parallel pp or --parallel auto");
      }
      pc.mode = ParallelMode::TpEp;
      if (!quiet_preselect) {
        std::printf("s7 planner (tp_ep): %s\n", tp_p.describe(in).c_str());
      }
      chosen_order.clear();
      ranges.clear();
      for (const auto& st : tp_p.stages) {
        chosen_order.push_back(st.card);
        ranges.emplace_back(st.layer_begin, st.layer_end);
      }
    } else {
    PlanOut p;
    if (is_auto_stages && opt_plan.fits) {
      p = std::move(opt_plan);
    } else {
      std::vector<int> ord_vram_asc = chosen_order;
      std::stable_sort(ord_vram_asc.begin(), ord_vram_asc.end(), [&](int a, int b) {
        return in.cards[static_cast<size_t>(a)].vram < in.cards[static_cast<size_t>(b)].vram;
      });
      std::vector<int> ord_vram_desc = chosen_order;
      std::stable_sort(ord_vram_desc.begin(), ord_vram_desc.end(), [&](int a, int b) {
        if (in.cards[static_cast<size_t>(a)].vram != in.cards[static_cast<size_t>(b)].vram)
          return in.cards[static_cast<size_t>(a)].vram > in.cards[static_cast<size_t>(b)].vram;
        return in.cards[static_cast<size_t>(a)].link_gbs > in.cards[static_cast<size_t>(b)].link_gbs;
      });
      auto pkg_of_card = [&](int c_idx) {
        return in.cards[static_cast<size_t>(c_idx)].socket_id;
      };
      int lead_pkg = -1;
      uint64_t max_vram_seen = 0;
      for (int c_idx : chosen_order) {
        const uint64_t v = in.cards[static_cast<size_t>(c_idx)].vram;
        if (v > max_vram_seen) {
          max_vram_seen = v;
          lead_pkg = pkg_of_card(c_idx);
        }
      }
      std::vector<int> ord_pkg_vram_desc = chosen_order;
      std::stable_sort(ord_pkg_vram_desc.begin(), ord_pkg_vram_desc.end(), [&](int a, int b) {
        const int pa = pkg_of_card(a), pb = pkg_of_card(b);
        if (pa != pb) {
          if (pa == lead_pkg) return true;
          if (pb == lead_pkg) return false;
          return pa < pb;
        }
        return in.cards[static_cast<size_t>(a)].vram > in.cards[static_cast<size_t>(b)].vram;
      });
      std::vector<int> ord_pkg_vram_asc = chosen_order;
      std::stable_sort(ord_pkg_vram_asc.begin(), ord_pkg_vram_asc.end(), [&](int a, int b) {
        const int pa = pkg_of_card(a), pb = pkg_of_card(b);
        if (pa != pb) {
          if (pa == lead_pkg) return false;
          if (pb == lead_pkg) return true;
          return pa < pb;
        }
        return in.cards[static_cast<size_t>(a)].vram < in.cards[static_cast<size_t>(b)].vram;
      });
      auto interleave_by_device = [&](const std::vector<int>& base_ord) {
        std::map<int, int> seen;
        std::vector<std::vector<int>> passes;
        for (int c_idx : base_ord) {
          const int d = in.cards[static_cast<size_t>(c_idx)].device;
          const size_t p_idx = static_cast<size_t>(seen[d]++);
          if (passes.size() <= p_idx) passes.resize(p_idx + 1);
          passes[p_idx].push_back(c_idx);
        }
        std::vector<int> out;
        out.reserve(base_ord.size());
        for (const auto& pass : passes)
          out.insert(out.end(), pass.begin(), pass.end());
        return out;
      };
      const std::vector<int> ord_interleaved_desc = interleave_by_device(ord_vram_desc);
      const std::vector<int> ord_interleaved_asc = interleave_by_device(ord_vram_asc);
      std::vector<int> ord_interleaved_tail;
      {
        std::vector<int> unshared, shared_all;
        for (int c_idx : ord_vram_desc) {
          const int d = in.cards[static_cast<size_t>(c_idx)].device;
          if (dev_share_cnt[d] <= 1) unshared.push_back(c_idx);
          else shared_all.push_back(c_idx);
        }
        if (!unshared.empty() && !shared_all.empty()) {
          const std::vector<int> shared_interleaved = interleave_by_device(shared_all);
          ord_interleaved_tail.push_back(unshared.front());
          ord_interleaved_tail.insert(ord_interleaved_tail.end(), shared_interleaved.begin(), shared_interleaved.end());
          for (size_t u = 1; u < unshared.size(); ++u) ord_interleaved_tail.push_back(unshared[u]);
        } else {
          ord_interleaved_tail = ord_interleaved_desc;
        }
      }
      auto better_explicit = [&](const PlanOut& cand, const PlanOut& cur) {
        return unified_plan_sort_key(in, cand, &dev_share_cnt) < unified_plan_sort_key(in, cur, &dev_share_cnt);
      };
      p = plan_split(in, chosen_order);
      for (const auto& cand_ord : {ord_vram_asc, ord_vram_desc, ord_pkg_vram_desc, ord_pkg_vram_asc, ord_interleaved_desc, ord_interleaved_asc, ord_interleaved_tail}) {
        if (cand_ord == chosen_order) continue;
        PlanOut pcand = plan_split(in, cand_ord);
        if (better_explicit(pcand, p)) p = std::move(pcand);
      }
    }
    if (!p.fits) fail("--split auto: {}", p.why);
    if (!quiet_preselect) {
      std::printf("s7 planner (split auto): %s\n", p.describe(in).c_str());
    }
    chosen_order.clear();
    for (const auto& st : p.stages) {
      chosen_order.push_back(st.card);
      ranges.emplace_back(st.layer_begin, st.layer_end);
    }
    for (size_t k = 0; k + 1 < chosen_order.size(); ++k) {
      const auto& c_u = in.cards[static_cast<size_t>(chosen_order[k])];
      const auto& c_v = in.cards[static_cast<size_t>(chosen_order[k + 1])];
      const auto* pairs_u = active_topo_pairs(in);
      const double pair_p2p = pairs_u
                                  ? pair_p2p_bi_gbs(pairs_u, c_u.device, c_v.device)
                                  : ((c_u.p2p_bw_gbs > 0.0 && c_v.p2p_bw_gbs > 0.0) ? std::min(c_u.p2p_bw_gbs, c_v.p2p_bw_gbs) : 0.0);
      if (pair_p2p > 0.0 && pair_p2p < 0.85 * std::min(c_u.link_gbs, c_v.link_gbs)) {
        prefer_host_link = true;
      }
    }
    }
  } else if (req_pm == ParallelMode::TpEp) {
    fail("--parallel tp_ep replicates [0, {}) across all ranks and cannot be combined with explicit --split {}",
         mb.hp.n_layer, split);
  } else if (req_pm == ParallelMode::Hybrid) {
    if (n < 3) fail("--parallel hybrid requires at least 3 cards, got {}", n);
    const size_t at_pos = split.find('@');
    if (at_pos != std::string::npos) {
      // Explicit multi-group syntax: "CUT1[,CUT2,...]@G0+G1[+G2...]" (e.g. "24@2+2", "24@4+4", "10,29@1+2+2").
      const std::string cuts_s = split.substr(0, at_pos);
      const std::string grps_s = split.substr(at_pos + 1);
      std::vector<int> bounds{0};
      for (const auto& tok : split_str(cuts_s, ',')) {
        if (!tok.empty()) bounds.push_back(parse_int_strict(tok, "--split"));
      }
      bounds.push_back(mb.hp.n_layer);
      std::vector<int> gsizes;
      int sum_g = 0;
      bool any_tp = false;
      for (const auto& tok : split_str(grps_s, '+')) {
        if (tok.empty()) continue;
        const int gw = parse_int_strict(tok, "--split group size");
        if (gw < 1 || gw > n || sum_g > n - gw)
          fail("--parallel hybrid --split '{}': invalid group size {}", split, gw);
        if (gw > 1) any_tp = true;
        gsizes.push_back(gw);
        sum_g += gw;
      }
      if (gsizes.size() < 2 || !any_tp)
        fail("--parallel hybrid --split '{}': need >= 2 macro-stage groups with at least one TP+EP group (size >= 2)", split);
      if (sum_g != n)
        fail("--parallel hybrid --split '{}': group sizes sum to {} != {} cards", split, sum_g, n);
      if (bounds.size() != gsizes.size() + 1)
        fail("--parallel hybrid --split '{}': {} layer cuts for {} groups (expected {})",
             split, bounds.size() - 2, gsizes.size(), gsizes.size() - 1);
      for (size_t gi = 0; gi < gsizes.size(); ++gi) {
        const int lb = bounds[gi], le = bounds[gi + 1];
        if (lb >= le || lb < 0 || le > mb.hp.n_layer)
          fail("--parallel hybrid --split '{}': invalid layer range [{}, {}) for {} layers", split, lb, le, mb.hp.n_layer);
        for (int r = 0; r < gsizes[gi]; ++r) ranges.emplace_back(lb, le);
      }
      pc.mode = ParallelMode::Hybrid;
      pc.tp_stage_begin = (gsizes.back() > 1) ? (n - gsizes.back()) : -1;
    } else {
      std::vector<int> bounds{0};
      {
        std::stringstream ss(split);
        std::string tok;
        while (std::getline(ss, tok, ',')) {
          if (!tok.empty()) bounds.push_back(parse_int_strict(tok, "--split"));
        }
      }
      const int n_prefix = static_cast<int>(bounds.size()) - 1;
      if (n_prefix < 1 || n - n_prefix < 2)
        fail("--parallel hybrid --split '{}': need 1..{} prefix boundaries (leaves >=2 terminal TP+EP ranks for {} cards)",
             split, n - 2, n);
      for (int i = 0; i < n_prefix; ++i) {
        if (bounds[static_cast<size_t>(i)] >= bounds[static_cast<size_t>(i + 1)] || bounds[static_cast<size_t>(i + 1)] >= mb.hp.n_layer)
          fail("--parallel hybrid --split '{}': invalid prefix boundary [{}, {}) for {} layers",
               split, bounds[static_cast<size_t>(i)], bounds[static_cast<size_t>(i + 1)], mb.hp.n_layer);
        ranges.emplace_back(bounds[static_cast<size_t>(i)], bounds[static_cast<size_t>(i + 1)]);
      }
      const int tp_lb = bounds.back();
      for (int k = n_prefix; k < n; ++k) ranges.emplace_back(tp_lb, mb.hp.n_layer);
      pc.mode = ParallelMode::Hybrid;
      pc.tp_stage_begin = n_prefix;
    }
  } else {
    ranges = parse_split(split, mb.hp.n_layer, n);
  }
  for (size_t k = 0; k < chosen_order.size(); ++k) {
    const size_t card_idx = static_cast<size_t>(chosen_order[k]);
    StageSpec s;
    s.device = devs[card_idx];
    s.card_vram = card_vram_by_idx[card_idx];
    s.sim_vram_applied = sim_vram_by_idx[card_idx];
    s.layer_begin = ranges[k].first;
    s.layer_end = ranges[k].second;
    if (card_idx < cpus.size()) s.s3_cpus = cpus[card_idx];
    if (card_idx < lcpus.size()) s.load_cpus = int_list(lcpus[card_idx]);
    if (card_idx < vram.size() && !vram[card_idx].empty()) {
      s.expert_vram_gb = parse_double_strict(vram[card_idx], "--stage-expert-vram-gb");
      if (s.expert_vram_gb > 1e6) fail("--stage-expert-vram-gb {}: expected <= 1000000", s.expert_vram_gb);
    }
    if (!stage_ram.empty()) s.expert_ram_gb = stage_ram[card_idx];
    pc.stages.push_back(s);
  }
  {
    const auto grps = derive_stage_groups(pc.stages);
    for (const auto& grp : grps) {
      for (size_t k = grp.stage_begin; k < grp.stage_end; ++k) {
        pc.stages[k].ep_rank = grp.is_tp_ep() ? static_cast<int>(k - grp.stage_begin) : 0;
        pc.stages[k].ep_world = grp.is_tp_ep() ? static_cast<int>(grp.world()) : 1;
      }
    }
    if (pc.mode == ParallelMode::Hybrid) {
      pc.tp_stage_begin = (!grps.empty() && grps.back().is_tp_ep())
                              ? static_cast<int>(grps.back().stage_begin)
                              : -1;
    }
  }
  pc.load_gap_s = parse_double_strict(get("stage-load-gap", "0"), "--stage-load-gap");
  pc.stop_gap_s = parse_double_strict(get("stage-stop-gap", "0"), "--stage-stop-gap");
  if (pc.load_gap_s < 0.0 || pc.load_gap_s > 86400.0) fail("--stage-load-gap {}: expected in [0, 86400]", pc.load_gap_s);
  if (pc.stop_gap_s < 0.0 || pc.stop_gap_s > 86400.0) fail("--stage-stop-gap {}: expected in [0, 86400]", pc.stop_gap_s);
  pc.link = get("stage-link", prefer_host_link ? "host" : "auto");
  return pc;
}

std::vector<std::pair<int, int>> parse_split(const std::string& s, int n_layer, int n_stages) {
  std::vector<int> b{0};
  if (!s.empty()) {
    std::stringstream ss(s);
    std::string t;
    while (std::getline(ss, t, ',')) b.push_back(parse_int_strict(t, "--split"));
  }
  b.push_back(n_layer);
  if (static_cast<int>(b.size()) != n_stages + 1)
    fail("s7: split '{}' gives {} stages for {} cards", s, b.size() - 1, n_stages);
  std::vector<std::pair<int, int>> r;
  for (size_t i = 0; i + 1 < b.size(); ++i) {
    if (b[i] >= b[i + 1]) fail("s7: split '{}': empty or reversed stage [{}, {})", s, b[i], b[i + 1]);
    r.emplace_back(b[i], b[i + 1]);
  }
  return r;
}

}  // namespace vx::multi

#if defined(VX_HOST_ONLY_STUBS)
namespace vx::probe {
void probe_gpus(Result& r, const Options& o) { probe_gpus_driver_fallback(r, o); }
void measure_device_bandwidth(int, double& h2d_gbs, double& d2h_gbs, double& hbm_gbs) {
  h2d_gbs = d2h_gbs = hbm_gbs = 0.0;
}
MultiGpuProbe probe_multi_topology(const std::vector<int>& devs, const std::vector<GpuInfo>&,
                                   const std::vector<double>&) {
  MultiGpuProbe out;
  const size_t n = devs.size();
  out.upstream_group.assign(n, -1);
  out.upstream_cap_gbs.assign(n, 0.0);
  out.has_nvlink.assign(n, false);
  out.topo_notes.assign(n, "");
  return out;
}
bool all_pairs_nvlink(const std::vector<int>&) { return false; }
}  // namespace vx::probe
namespace vx::spec::internal {
StageLedger measure_stage(const gguf::ModelFiles&, const model::ModelBinding&,
                          const gpu::Config&, const SpecConfig&) {
  return {};
}
}  // namespace vx::spec::internal
#endif
