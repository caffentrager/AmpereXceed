// 4d timetable scheduler v1 (S3), see sched.h.
#include "offload/sched.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <format>

namespace vx::offload {

const char* split_policy_name(SplitPolicy p) {
  switch (p) {
    case SplitPolicy::WaterFill: return "waterfill";
    case SplitPolicy::FreeToken: return "freetoken";
    case SplitPolicy::AllCpu: return "all-cpu";
    case SplitPolicy::AllLink: return "all-link";
    case SplitPolicy::Strata: return "strata";
  }
  return "?";
}

Scheduler::Scheduler(const SchedConfig& c)
    : cfg_(c),
      link_Bpus_(6400.0),
      g2_base_(0),
      join_floor_base_us_(50.0),
      pred_win_base_ms_(0.0),
      pred_win_ms_(0.0) {
  cfg_.n_layers = std::max(0, cfg_.n_layers);
  cfg_.n_chunks = std::clamp(cfg_.n_chunks, 1, kMaxChunks);
  cfg_.pf_max = std::clamp(cfg_.pf_max, 0, kMaxPf);
  cfg_.g2_max = std::clamp(cfg_.g2_max, 0, 1 << 20);
  cfg_.replan_g2_cap = std::clamp(cfg_.replan_g2_cap, 0, 1 << 20);
  cfg_.link_Bpus = (std::isfinite(cfg_.link_Bpus) && cfg_.link_Bpus > 0.0) ? std::clamp(cfg_.link_Bpus, 1.0, 1e9) : 6400.0;
  cfg_.ram_Bpus = (std::isfinite(cfg_.ram_Bpus) && cfg_.ram_Bpus > 0.0) ? std::clamp(cfg_.ram_Bpus, 0.0, 1e9) : 0.0;
  cfg_.chunk_bytes = (std::isfinite(cfg_.chunk_bytes) && cfg_.chunk_bytes > 0.0) ? std::clamp(cfg_.chunk_bytes, 0.0, 1e12) : 0.0;
  cfg_.chunk_us0 = (std::isfinite(cfg_.chunk_us0) && cfg_.chunk_us0 > 0.0) ? std::clamp(cfg_.chunk_us0, 1e-3, 1e6) : 60.0;
  cfg_.join_slack = std::isfinite(cfg_.join_slack) ? std::clamp(cfg_.join_slack, 0.0, 1e3) : 2.0;
  cfg_.join_floor_us = std::isfinite(cfg_.join_floor_us) ? std::clamp(cfg_.join_floor_us, 0.0, 1e6) : 50.0;
  cfg_.tcpu_l0_us = (std::isfinite(cfg_.tcpu_l0_us) && cfg_.tcpu_l0_us >= 0.0) ? std::clamp(cfg_.tcpu_l0_us, 0.0, 1e6) : -1.0;
  cfg_.tcpu_c1_us = (std::isfinite(cfg_.tcpu_c1_us) && cfg_.tcpu_c1_us > 0.0) ? std::clamp(cfg_.tcpu_c1_us, 1e-3, 1e6) : -1.0;
  for (auto& arr : cfg_.cpu_rounds) {
    for (float& r : arr) {
      r = (std::isfinite(r) && r >= 0.0f) ? std::min(r, 1e6f) : 0.0f;
    }
  }
  cfg_.land_credit_us = std::isfinite(cfg_.land_credit_us) ? std::clamp(cfg_.land_credit_us, 0.0, 1e6) : 100.0;
  cfg_.land_credit_big_us = std::isfinite(cfg_.land_credit_big_us) ? std::clamp(cfg_.land_credit_big_us, 0.0, 1e6) : 150.0;
  cfg_.g2_hyst = std::isfinite(cfg_.g2_hyst) ? std::clamp(cfg_.g2_hyst, 0.0, 1e6) : 1.25;
  cfg_.rho_min = std::isfinite(cfg_.rho_min) ? std::clamp(cfg_.rho_min, 0.0, 1.0) : 0.05;
  cfg_.ewma = std::isfinite(cfg_.ewma) ? std::clamp(cfg_.ewma, 0.0, 1.0) : 0.2;
  cfg_.util_target_link = std::isfinite(cfg_.util_target_link) ? std::clamp(cfg_.util_target_link, 0.0, 1.0) : 0.85;
  cfg_.util_target_cpu = std::isfinite(cfg_.util_target_cpu) ? std::clamp(cfg_.util_target_cpu, 0.0, 1.0) : 0.90;
  cfg_.price_step = std::isfinite(cfg_.price_step) ? std::clamp(cfg_.price_step, 0.0, 1e3) : 0.5;
  cfg_.pred_win_ms = (std::isfinite(cfg_.pred_win_ms) && cfg_.pred_win_ms > 0.0) ? std::clamp(cfg_.pred_win_ms, 0.0, 1e9) : 0.0;
  link_Bpus_ = cfg_.link_Bpus;
  g2_base_ = cfg_.g2_max;
  join_floor_base_us_ = cfg_.join_floor_us;
  pred_win_base_ms_ = cfg_.pred_win_ms;
  pred_win_ms_ = cfg_.pred_win_ms;
  const size_t n = static_cast<size_t>(cfg_.n_layers);
  if (cfg_.blob.size() != n) cfg_.blob.assign(n, 2.05e6);
  for (double& b : cfg_.blob) {
    b = (std::isfinite(b) && b > 0.0) ? std::clamp(b, 1.0, 1e12) : 2.05e6;
  }
  chunk_us_.assign(n, cfg_.chunk_us0);
  for (size_t i = 0; i < n && i < cfg_.chunk_us0_layer.size(); ++i) {
    const double v = cfg_.chunk_us0_layer[i];
    if (std::isfinite(v) && v > 0.0) chunk_us_[i] = std::clamp(v, 1e-3, 1e6);
  }
  ov_us_.assign(n, 100.0);
  layer_us_.assign(n, 500.0);
  rho_.assign(n, 1.0);  // initial critical-path exposure ratio before runtime observations
  miss_avg_.assign(n, 2.0);
  pf_prec_.assign(n, 0.5);
  build_tables();
}

void Scheduler::apply_trial_candidate(const TrialCandidate& c) {
  cfg_.g2_max = std::clamp(c.g2_max, 0, std::max(0, cfg_.replan_g2_cap));
  g2_base_ = cfg_.g2_max;
  if (!cfg_.cpu_off) cfg_.policy = c.split;
  cfg_.land_credit_us = std::isfinite(c.land_credit_us) ? std::clamp(c.land_credit_us, 0.0, 1e6) : 100.0;
  join_floor_base_us_ = cfg_.join_floor_us;
  build_tables();
}

void Scheduler::clear_land_credit() {
  const bool changed = (cfg_.land_credit_us != 0.0);
  cfg_.land_credit_us = 0.0;
  cfg_.trial_candidates[0].land_credit_us = 0.0;
  cfg_.trial_candidates[1].land_credit_us = 0.0;
  if (changed) build_tables();
}

double Scheduler::t_cpu(int l, int k) const {
  if (k <= 0) return 0.0;
  const int W = std::max(1, cfg_.cpu_workers);
  const int64_t units = static_cast<int64_t>(k) * static_cast<int64_t>(cfg_.n_chunks);
  const double rounds = cfg_.cpu_rounds.size() > static_cast<size_t>(l) ? cfg_.cpu_rounds[static_cast<size_t>(l)][std::min(k, kMaxItems)]
                                                                        : std::ceil(static_cast<double>(units) / W);
  double t = rounds * cpu_chunk_us(l);
  if (cfg_.ram_Bpus > 0 && cfg_.chunk_bytes > 0) {
    // FreeToken's DRAM term: the workers get what the DMA leaves of the node's bandwidth
    const double ram_left = std::max(cfg_.ram_Bpus * 0.25, cfg_.ram_Bpus - util_link_ * link_Bpus_);
    t = std::max(t, static_cast<double>(units) * cfg_.chunk_bytes / ram_left);
  }
  if (cpu_wait_ewma_us_ > 1.0) {
    // Closed-loop feedback from observed exposed CPU join-wait (e.g., multi-row stragglers / NUMA contention).
    const double scale = static_cast<double>(k) / std::max(1.0, cpu_items_ewma_);
    t += std::min(600.0, cpu_wait_ewma_us_ * scale);
  }
  return t + cpu_l0_us();  // doorbell + last-finisher sum + join poll
}

double Scheduler::t_link(int l, int j) const {
  if (j <= 0) return 0.0;
  if (cfg_.split_model) return link_a_[static_cast<size_t>(rb_)] + j * cfg_.blob[static_cast<size_t>(l)] / link_Bpus_;
  return 3.0 + j * cfg_.blob[static_cast<size_t>(l)] / link_Bpus_;
}

void Scheduler::set_rows(int rows) {
  const int b = rbucket(rows);
  if (b == rb_) return;
  rb_ = b;
  if (cfg_.split_model) build_tables();
}

double Scheduler::price(exec::LaneId k) const {
  switch (k) {
    case exec::LaneId::LinkPull: return price_link_;
    case exec::LaneId::CpuP: return price_cpu_;
    case exec::LaneId::RamBw: return price_ram_;
    default: return 0.0;
  }
}

void Scheduler::build_tables() {
  std::memset(&p_, 0, sizeof p_);
  const int NL = cfg_.n_layers;
  const int W = std::max(1, cfg_.cpu_workers);
  for (int l = 0; l < NL && l < 64; ++l) {
    double gpu = std::max(0.0, ov_us_[static_cast<size_t>(l)]);
    if (cfg_.split_model && static_cast<size_t>(l) < ov_r_.size() && ov_r_[static_cast<size_t>(l)][static_cast<size_t>(rb_)] >= 0)
      gpu = ov_r_[static_cast<size_t>(l)][static_cast<size_t>(rb_)];
    for (int m = 0; m < kSplitM; ++m) {
      int k = 0;
      const int kmax = std::min(m, kMaxItems);
      if (cfg_.cpu_off || cfg_.cpu_workers <= 0) k = 0;
      else if (cfg_.policy == SplitPolicy::AllCpu) k = kmax;
      else if (cfg_.policy == SplitPolicy::AllLink) k = 0;
      else if (cfg_.policy == SplitPolicy::FreeToken) {
        // q* = m x B_P / B_H to the link (B_H: CPU expert bandwidth, B_P: link), at least one fetched
        const int nc = std::max(1, cfg_.n_chunks);
        const double cu = std::max(1e-6, chunk_us_[static_cast<size_t>(l)]);
        const double b_h = W * (cfg_.chunk_bytes > 0 ? cfg_.chunk_bytes : cfg_.blob[static_cast<size_t>(l)] / nc) / cu;
        const double raw_j = m * link_Bpus_ / std::max(1.0, b_h);
        int j = static_cast<int>(std::lround(std::isfinite(raw_j) ? std::clamp(raw_j, 0.0, static_cast<double>(m)) : static_cast<double>(m)));
        if (m >= 1) j = std::max(j, 1);
        k = std::clamp(m - j, 0, kmax);
      } else if (cfg_.policy == SplitPolicy::Strata) {
        // Strata 8183c6b6 (MIT (c) 2026 Niko1221 and the Strata contributors; rule only, src/program/generate.cpp PcieAuto,
        // expert_source.cpp `m = (nmiss * pcie_num) >> 8`): the link's share of the missed experts = link / (link + 1.85 x
        // CPU pool rate), rounded to 0.05, floor(m x share) to the link, the rest to the CPU pool. Pool rate = the
        // lane's expert bytes per us (W workers x chunk bytes / chunk us of this layer, the EWMA the lane measures).
        const int nc = std::max(1, cfg_.n_chunks);
        const double cu = std::max(1e-6, chunk_us_[static_cast<size_t>(l)]);
        const double b_h = W * (cfg_.chunk_bytes > 0 ? cfg_.chunk_bytes : cfg_.blob[static_cast<size_t>(l)] / nc) / cu;
        const double share = std::round(link_Bpus_ / std::max(1e-9, link_Bpus_ + 1.85 * b_h) / 0.05) * 0.05;
        const int j = static_cast<int>(std::floor(m * share + 1e-9));
        k = std::clamp(m - j, 0, kmax);
      } else {
        double best = 1e300;
        // When dynamic VRAM demand-landing is active, keep at least 1 miss on PCIe link for multi-miss layers under
        // speculative verify (rb_ >= 2, where plan_miss_split_order puts multi-row hot experts on link) or idle PCIe,
        // preventing fast CPU lanes from starving dynamic VRAM promotions.
        const int k_hi = (cfg_.land_credit_us > 0.0 && m >= 2 && (rb_ >= 2 || util_link_ < 0.35))
                             ? std::min(kmax, m - 1)
                             : kmax;
        for (int kk = 0; kk <= k_hi; ++kk) {
          const double tc = t_cpu(l, kk), tl = t_link(l, m - kk);
          const double crit = cfg_.pull_async ? std::max({tc, tl, gpu}) : std::max(tc, tl + gpu);
          const double cost = crit + price_link_ * tl + price_cpu_ * tc - cfg_.land_credit_us * (m - kk);
          if (cost <= best) best = cost, k = kk;  // ties: more on the CPU (the link carries the prefetch)
        }
      }
      p_.split[l][m] = static_cast<uint8_t>(k);
    }
  }
  for (int l = 0; l < NL && l < 64; ++l) {
    // prefetch budgets (grade 1): what the link can move in about one layer, minus the expected demand pulls of the
    // target layer, capped (WiSP), and only where a slot pays: its expected critical-path saving
    // (precision x exposure x link time) must beat the link time at the link's shadow price plus the slot's VRAM rent
    if (cfg_.pf_on) {  // prefetch never changes bits (the GPU expert kernel is the same in every slot): also without a CPU lane
      const int tgt = l + 1;
      if (tgt < NL) {
        const double blob = cfg_.blob[static_cast<size_t>(tgt)];
        const double ma_tgt = miss_avg_[static_cast<size_t>(tgt)];
        const int mexp = std::isfinite(ma_tgt) ? static_cast<int>(std::clamp(std::round(ma_tgt), 0.0, static_cast<double>(kSplitM - 1))) : 0;
        const int kexp = p_.split[tgt < 64 ? tgt : 63][mexp];
        const double demand = std::max(0, mexp - kexp) * blob;
        const double room = layer_us_[static_cast<size_t>(l)] * link_Bpus_ * cfg_.util_target_link - demand;
        const int max_pf = std::clamp(cfg_.pf_max, 0, kMaxPf);
        int slots = (blob > 0.0 && std::isfinite(room) && room > 0.0)
                        ? static_cast<int>(std::min(room / blob, static_cast<double>(max_pf)))
                        : 0;
        // M6.1: After initial exploration windows, cap prefetch slots by the target layer's actual expected misses
        // and require EWMA precision >= pf_min_prec so idle-link prefetch never floods PCIe on low-miss / low-precision layers.
        if (windows_ >= 4) {
          const int miss_cap = std::isfinite(ma_tgt) ? static_cast<int>(std::ceil(std::max(0.0, ma_tgt))) : 0;
          slots = std::min(slots, miss_cap);
          if (pf_prec_[static_cast<size_t>(tgt)] < cfg_.pf_min_prec) slots = 0;
        }
        const double t_blob = blob / link_Bpus_;
        const double gain = pf_prec_[static_cast<size_t>(tgt)] * rho_[static_cast<size_t>(tgt)] * t_blob;
        if (gain <= price_link_ * t_blob + (cfg_.pf_no_rent ? 0.0 : rent_us_per_B_ * blob)) slots = 0;
        p_.pf1[l] = static_cast<uint8_t>(std::clamp(slots, 0, max_pf));
      }
    }
  }
  const double cu = [&] {
    const bool all_fixed = std::all_of(cfg_.tcpu_c1_layer.begin(), cfg_.tcpu_c1_layer.end(), [](uint8_t v) { return v != 0; });
    if (cfg_.tcpu_model && cfg_.tcpu_c1_us > 0 && all_fixed) return cfg_.tcpu_c1_us;  // fixed c1 across all layers
    double s = 0, mx = 0;
    for (size_t l = 0; l < chunk_us_.size(); ++l) {
      const double c = cpu_chunk_us(static_cast<int>(l));  // per-layer fixed c1 or measured chunk_us_
      s += c;
      mx = std::max(mx, c);
    }
    const double avg = s / std::max<size_t>(1, chunk_us_.size());
    return cfg_.join_slack > 2.5 ? std::max(avg, mx) : avg;
  }();
  const double max_join_ns = cfg_.join_slack > 2.5 ? 25e6 : 4e6;
  for (int n = 0; n <= kMaxItems; ++n) {
    const int64_t units = static_cast<int64_t>(n) * static_cast<int64_t>(cfg_.n_chunks);
    double rounds = std::ceil(static_cast<double>(units) / W);
    if (!cfg_.cpu_rounds.empty()) {  // the slowest layer's geometry (the deadline must cover every layer)
      rounds = 0;
      for (const auto& r : cfg_.cpu_rounds) rounds = std::max(rounds, static_cast<double>(r[static_cast<size_t>(n)]));
    }
    const double t = rounds * cu + cpu_l0_us();
    const double raw_join_ns = (cfg_.join_slack * t + cfg_.join_floor_us) * 1e3;
    const double clamped_join_ns = std::isfinite(raw_join_ns) ? std::clamp(raw_join_ns, 0.0, max_join_ns) : max_join_ns;
    p_.join_ns[n] = static_cast<uint32_t>(clamped_join_ns);
  }
}

void Scheduler::window(const std::vector<LayerObs>& obs, double window_us, double cpu_busy_us, const double* chunk_us_by_type,
                       const std::vector<uint32_t>& gu_type_of_layer) {
  ++windows_;
  const double a = cfg_.ewma;
  const int NL = std::min<int>(cfg_.n_layers, static_cast<int>(obs.size()));
  double pull_bytes = 0, pull_us = 0, pf_bytes = 0, layers_us = 0, win_wait_fb_us = 0, win_cpu_wait_us = 0;
  uint64_t win_cpu_items = 0, win_link_pulls = 0, win_fb_chunks = 0;
  int cpu_layers = 0, pull_layers = 0;
  // split_model: this window's row bucket (cells per layer = rows x n_used)
  const size_t wb = static_cast<size_t>(rbucket(obs.empty() ? 1 : static_cast<int>(obs[0].cells / static_cast<uint32_t>(std::max(1, cfg_.n_used)))));
  if (cfg_.split_model && ov_r_.size() != static_cast<size_t>(NL)) ov_r_.assign(static_cast<size_t>(NL), {-1.0, -1.0, -1.0, -1.0, -1.0});
  for (int l = 0; l < NL; ++l) {
    const LayerObs& o = obs[static_cast<size_t>(l)];
    const size_t L = static_cast<size_t>(l);
    pull_bytes += o.link_pulls * cfg_.blob[L];
    pull_us += o.pull_ns * 1e-3;
    pf_bytes += o.pf_bytes_kb * 1024.0;
    layers_us += o.layer_ns * 1e-3;
    win_wait_fb_us += (static_cast<double>(o.wait_ns) + static_cast<double>(o.fb_ns)) * 1e-3;
    win_cpu_items += o.cpu_items;
    if (o.cpu_items > 0) {
      ++cpu_layers;
      win_cpu_wait_us += static_cast<double>(o.wait_ns) * 1e-3;
    }
    win_link_pulls += o.link_pulls;
    if (o.link_pulls > 0) ++pull_layers;
    win_fb_chunks += o.fallback_chunks;
    if (chunk_us_by_type && l < static_cast<int>(gu_type_of_layer.size())) {
      const double c = chunk_us_by_type[gu_type_of_layer[L] & 63];
      if (std::isfinite(c) && c > 0.0 && c <= 1e6) chunk_us_[L] = c;
    }
    // pull_async: the main stream's plan end -> join start holds the GPU work and, past it, the wait for the pull stream
    double exposed_pull_us = o.pull_ns * 1e-3;
    if (!cfg_.pull_async) {
      ov_us_[L] = (1 - a) * ov_us_[L] + a * std::max(0.0, (static_cast<double>(o.overlap_ns) - o.pull_ns) * 1e-3);
    } else if (o.link_pulls == 0) {
      ov_us_[L] = (1 - a) * ov_us_[L] + a * o.overlap_ns * 1e-3;
      exposed_pull_us = 0.0;
      if (cfg_.split_model) {
        double& g = ov_r_[L][wb];
        g = g < 0 ? o.overlap_ns * 1e-3 : (1 - a) * g + a * o.overlap_ns * 1e-3;
      }
    } else {
      exposed_pull_us = std::max(0.0, o.overlap_ns * 1e-3 - ov_us_[L]);
      if (cfg_.split_model) {  // the pull branch ended the overlap: what it took beyond the copy itself
        const double g = ov_r_[L][wb] >= 0 ? ov_r_[L][wb] : ov_us_[L];
        const double copy = o.link_pulls * cfg_.blob[L] / link_Bpus_;
        if (o.overlap_ns * 1e-3 > g + 5.0)
          link_a_[wb] = (1 - a) * link_a_[wb] + a * std::clamp(o.overlap_ns * 1e-3 - copy, 0.0, 600.0);
      }
    }
    if (o.layer_ns) layer_us_[L] = (1 - a) * layer_us_[L] + a * o.layer_ns * 1e-3;
    miss_avg_[L] = (1 - a) * miss_avg_[L] + a * o.misses;
    if (o.pf_issued) pf_prec_[L] = (1 - a) * pf_prec_[L] + a * (static_cast<double>(o.pf_hits) / o.pf_issued);
    const double equiv = o.misses * cfg_.blob[L] / link_Bpus_;
    if (equiv > 0) {
      const double r = std::clamp((o.wait_ns * 1e-3 + exposed_pull_us) / equiv, cfg_.rho_min, 1.0);
      rho_[L] = (1 - a) * rho_[L] + a * r;
    }
  }
  if (pull_us > 1 && pull_bytes > 0) {
    const double r = pull_bytes / pull_us;
    link_Bpus_ = std::clamp((1 - a) * link_Bpus_ + a * r, 0.25 * cfg_.link_Bpus, 4.0 * cfg_.link_Bpus);
  }
  const bool valid_win = std::isfinite(window_us) && window_us > 0.0;
  const double safe_raw_win_us = valid_win ? std::min(window_us, 1e12) : 0.0;
  const double safe_cpu_busy_us = (std::isfinite(cpu_busy_us) && cpu_busy_us >= 0.0) ? std::min(cpu_busy_us, 1e12) : 0.0;
  if (valid_win) {
    if (cpu_layers > 0 && safe_cpu_busy_us > 0.0) {
      const double layer_cpu_us = (safe_cpu_busy_us / std::max(1, cfg_.cpu_workers)) / static_cast<double>(cpu_layers);
      cpu_ewma_us_ = cpu_ewma_us_ > 0.0 ? ((1.0 - a) * cpu_ewma_us_ + a * layer_cpu_us) : layer_cpu_us;
    }
    if (cpu_layers > 0) {
      const double w_per_l = std::clamp(win_cpu_wait_us / static_cast<double>(cpu_layers), 0.0, 2000.0);
      const double it_per_l = std::max(1.0, static_cast<double>(win_cpu_items) / static_cast<double>(cpu_layers));
      cpu_wait_ewma_us_ = (1.0 - a) * cpu_wait_ewma_us_ + a * w_per_l;
      cpu_items_ewma_ = (1.0 - a) * cpu_items_ewma_ + a * it_per_l;
    } else {
      cpu_wait_ewma_us_ *= (1.0 - a);
    }
    if (pull_layers > 0 && pull_bytes > 0.0) {
      const double obs_pull_us = pull_us > 0.5 ? pull_us : (pull_bytes / std::max(1.0, link_Bpus_));
      const double layer_pull_us = obs_pull_us / static_cast<double>(pull_layers);
      pull_ewma_us_ = pull_ewma_us_ > 0.0 ? ((1.0 - a) * pull_ewma_us_ + a * layer_pull_us) : layer_pull_us;
    }
    stall_ewma_us_ = windows_ > 1 ? ((1.0 - a) * stall_ewma_us_ + a * win_wait_fb_us) : win_wait_fb_us;
    static const int replan_warm_win = [] {
      const char* s = std::getenv("VX_ONLINE_REPLAN_WARM_WIN");
      return (s && *s) ? std::clamp(std::atoi(s), 2, 256) : 8;
    }();
    static const int replan_init_drift = [] {
      const char* s = std::getenv("VX_ONLINE_REPLAN_INIT_WIN");
      return (s && *s) ? std::clamp(std::atoi(s), 4, 256) : 16;
    }();
    if (windows_ > static_cast<uint64_t>(replan_warm_win)) {
      const double win_ms = safe_raw_win_us * 1e-3;
      ewma_win_ms_ = ewma_win_ms_ > 0.0 ? (0.875 * ewma_win_ms_ + 0.125 * win_ms) : win_ms;
      if (cfg_.online_replan && !cfg_.cpu_off && pred_win_ms_ > 0.0) {
        const double stall_frac = stall_ewma_us_ / std::max(1.0, ewma_win_ms_ * 1e3);
        const int g2_cap = std::max(g2_base_, std::max(0, cfg_.replan_g2_cap));
        const int g2_floor = std::min(g2_base_, std::max(0, g2_base_ / 4));
        const double jf_floor = std::min(35.0, std::max(10.0, join_floor_base_us_));
        const double jf_cap = std::max(cfg_.join_slack > 2.5 ? 2500.0 : 400.0, join_floor_base_us_ * 4.0);
        if (replan_cooldown_ > 0) {
          --replan_cooldown_;
          drift_windows_ = 0;
          calm_windows_ = 0;
        } else {
          if (std::abs(ewma_win_ms_ - pred_win_ms_) > 0.20 * pred_win_ms_) {
            ++drift_windows_;
          } else {
            drift_windows_ = 0;
          }
          const bool off_baseline = (cfg_.g2_max != g2_base_) || (std::abs(cfg_.join_floor_us - join_floor_base_us_) > 1.0);
          if (off_baseline && stall_frac < 0.08 && win_fb_chunks == 0) {
            ++calm_windows_;
          } else {
            calm_windows_ = 0;
          }
        }
        const int drift_trigger = (replan_count_ == 0) ? replan_init_drift : std::max(replan_init_drift, 24);
        if (drift_windows_ >= static_cast<decltype(drift_windows_)>(drift_trigger)) {
          const int prev_g2 = cfg_.g2_max;
          const double prev_jf = cfg_.join_floor_us;
          const double prev_pred = pred_win_ms_;
          if (cfg_.ram_Bpus > 0.0 && cpu_ewma_us_ > 1.0 && win_cpu_items > 0 && cpu_layers > 0) {
            const double avg_items = static_cast<double>(win_cpu_items) / static_cast<double>(cpu_layers);
            const double cb = cfg_.chunk_bytes > 0.0 ? cfg_.chunk_bytes : (2.05e6 / std::max(1, cfg_.n_chunks));
            const double eff_ram = (avg_items * static_cast<double>(cfg_.n_chunks) * cb) / cpu_ewma_us_;
            cfg_.ram_Bpus = std::clamp(0.70 * cfg_.ram_Bpus + 0.30 * eff_ram, 2000.0, 512000.0);
          }
          if (pull_ewma_us_ > 1.0 && win_link_pulls > 0 && pull_layers > 0) {
            double avg_blob_rp = 0.0;
            for (double b : cfg_.blob) avg_blob_rp += b;
            avg_blob_rp /= static_cast<double>(std::max<size_t>(1, cfg_.blob.size()));
            const double avg_pulls = static_cast<double>(win_link_pulls) / static_cast<double>(pull_layers);
            const double eff_link = (avg_pulls * avg_blob_rp) / pull_ewma_us_;
            link_Bpus_ = std::clamp(0.75 * link_Bpus_ + 0.25 * eff_link, 0.25 * cfg_.link_Bpus, 4.0 * cfg_.link_Bpus);
          }
          if (stall_frac > 0.15) {
            cfg_.g2_max = std::clamp(cfg_.g2_max - 2, g2_floor, g2_cap);
            cfg_.join_floor_us = std::clamp(cfg_.join_floor_us * 1.25 + 15.0, jf_floor, jf_cap);
          } else if (pull_ewma_us_ > 1.0 && cpu_ewma_us_ > 0.0 && cpu_ewma_us_ < 0.70 * pull_ewma_us_ && stall_frac < 0.08) {
            cfg_.g2_max = std::clamp(cfg_.g2_max + 1, g2_floor, g2_cap);
            if (win_fb_chunks == 0)
              cfg_.join_floor_us = std::clamp(cfg_.join_floor_us * 0.90, jf_floor, jf_cap);
          } else if (win_fb_chunks > 0) {
            cfg_.join_floor_us = std::clamp(cfg_.join_floor_us + 20.0, jf_floor, jf_cap);
          } else if (pred_win_base_ms_ > 0.0 && ewma_win_ms_ <= 1.10 * pred_win_base_ms_ && stall_frac < 0.08 && win_fb_chunks == 0) {
            if (cfg_.g2_max < g2_base_) cfg_.g2_max = std::min(g2_base_, cfg_.g2_max + 1);
            else if (cfg_.g2_max > g2_base_) cfg_.g2_max = std::max(g2_base_, cfg_.g2_max - 1);
            cfg_.join_floor_us = std::clamp(0.80 * cfg_.join_floor_us + 0.20 * join_floor_base_us_, jf_floor, jf_cap);
          }
          pred_win_ms_ = pred_win_base_ms_ > 0.0 ? (0.75 * ewma_win_ms_ + 0.25 * pred_win_base_ms_) : ewma_win_ms_;
          drift_windows_ = 0;
          calm_windows_ = 0;
          replan_cooldown_ = 64;
          ++replan_count_;
          if (cfg_.log_replan > 0 && (replan_count_ == 1 || cfg_.log_replan > 1)) {
            std::printf("[online-replan] win=%llu ewma=%.2fms pred=%.2f->%.2fms cpu_ewma=%.1fus pull_ewma=%.1fus g2=%d->%d join_floor=%.0f->%.0fus replan_count=%llu\n",
                        static_cast<unsigned long long>(windows_), ewma_win_ms_, prev_pred, pred_win_ms_,
                        cpu_ewma_us_, pull_ewma_us_, prev_g2, cfg_.g2_max, prev_jf, cfg_.join_floor_us,
                        static_cast<unsigned long long>(replan_count_));
          }
        } else if (calm_windows_ >= 16) {
          const int prev_g2 = cfg_.g2_max;
          const double prev_jf = cfg_.join_floor_us;
          const double prev_pred = pred_win_ms_;
          if (cfg_.g2_max < g2_base_) cfg_.g2_max = std::min(g2_base_, cfg_.g2_max + 1);
          else if (cfg_.g2_max > g2_base_) cfg_.g2_max = std::max(g2_base_, cfg_.g2_max - 1);
          cfg_.join_floor_us = std::clamp(0.85 * cfg_.join_floor_us + 0.15 * join_floor_base_us_, jf_floor, jf_cap);
          if (pred_win_base_ms_ > 0.0) pred_win_ms_ = 0.85 * ewma_win_ms_ + 0.15 * pred_win_base_ms_;
          calm_windows_ = 0;
          replan_cooldown_ = 32;
          ++replan_count_;
          if (cfg_.log_replan > 1) {
            std::printf("[online-replan-relax] win=%llu ewma=%.2fms pred=%.2f->%.2fms g2=%d->%d join_floor=%.0f->%.0fus replan_count=%llu\n",
                        static_cast<unsigned long long>(windows_), ewma_win_ms_, prev_pred, pred_win_ms_,
                        prev_g2, cfg_.g2_max, prev_jf, cfg_.join_floor_us,
                        static_cast<unsigned long long>(replan_count_));
          }
        }
      }
    }
    const double safe_win_us = std::max(1e-3, safe_raw_win_us);
    const double safe_link = std::max(1e-6, link_Bpus_);
    util_link_ = (pull_bytes + pf_bytes) / safe_link / safe_win_us;
    util_cpu_ = cfg_.cpu_workers > 0 ? safe_cpu_busy_us / (cfg_.cpu_workers * safe_win_us) : 0.0;
    // grade 2 refills: link capacity in idle window time (demand pulls and prefetch first; refill copies yield to them
    // under g2_yield), or in the window tail slack only (head + host gap)
    double avg_blob = 0;
    for (double b : cfg_.blob) avg_blob += b;
    avg_blob /= std::max<size_t>(1, cfg_.blob.size());
    const double room_us = cfg_.g2_budget_mode == 1 ? std::max(0.0, safe_raw_win_us - (pull_bytes + pf_bytes) / safe_link)
                                                    : std::max(0.0, safe_raw_win_us - layers_us);
    const int g2_cap = std::clamp(cfg_.g2_max, 0, 1 << 20);
    const double raw_cap = (avg_blob > 0.0 && std::isfinite(room_us)) ? (room_us * safe_link * 0.8 / avg_blob) : 0.0;
    const double finite_cap = (std::isfinite(raw_cap) && raw_cap > 0.0) ? raw_cap : 0.0;
    const int link_cap = static_cast<int>(std::min(finite_cap, static_cast<double>(g2_cap)));
    g2_link_bound_ = finite_cap < static_cast<double>(g2_cap);
    g2_ = cfg_.cpu_off ? 0 : cfg_.g2_any ? g2_cap : std::clamp(link_cap, 0, g2_cap);
    if (cfg_.price_mode == 1 && single_) {
      // Window critical-path pricing (single request on one S3 engine): a layer's CPU items and demand pulls complete at
      // its own join, so their intra-layer effect is already captured in crit = max(T_cpu, T_link, T_gpu); shadow prices
      // represent cross-layer opportunity cost only. CPU lane: no competing consumer -> 0. Link: marginal refill value
      // displaced when link bandwidth (rather than g2_max) bounds refills, converted from value-per-byte above
      // rent x hysteresis into value per microsecond of link time. An uncontended link has price 0.
      price_cpu_ = 0.0;
      const double raw_pl = g2_link_bound_ ? std::max(0.0, refill_margin_) * link_Bpus_ : 0.0;
      price_link_ = std::isfinite(raw_pl) ? std::clamp(raw_pl, 0.0, 1e6) : 0.0;
    } else {  // multi-request / multi-engine windows: primal-dual utilisation controller
      auto step = [&](double& p, double u, double tgt) {
        if (!std::isfinite(u) || !std::isfinite(tgt)) return;
        const double d = u - tgt;
        if (std::fabs(d) > 0.05) {
          const double next = p + cfg_.price_step * d;
          p = std::isfinite(next) ? std::clamp(next, 0.0, 1e6) : 0.0;  // hysteresis band
        }
      };
      step(price_link_, util_link_, cfg_.util_target_link);
      step(price_cpu_, util_cpu_, cfg_.util_target_cpu);
    }
  }
  // split_model: the next table follows this window's row bucket until set_rows names the coming one (pre_launch
  // builds the next window before its rows are known, so it keeps this one)
  if (cfg_.split_model) rb_ = static_cast<int>(wb);
  build_tables();
}

int Scheduler::expected_landings(int l) const {
  if (l < 0 || static_cast<size_t>(l) >= miss_avg_.size()) return 0;
  const size_t L = static_cast<size_t>(l);
  const double ma = std::isfinite(miss_avg_[L]) ? std::clamp(miss_avg_[L], 0.0, static_cast<double>(kSplitM - 1)) : 0.0;
  const int m = std::clamp(static_cast<int>(std::ceil(ma + 0.5)), 0, kSplitM - 1);
  const int cl = std::min(l, 63);
  const int k = p_.split[cl][m];
  int n = std::max(0, m - k);
  if (l > 0) n += p_.pf1[std::min(l - 1, 63)];
  n += p_.pf0[cl];
  return n;
}

std::vector<exec::DeviceLane> Scheduler::lanes() const {
  std::vector<exec::DeviceLane> v;
  v.reserve(4);
  const std::string names[4] = {"gpu", "link-pull", "cpu-p", "ram"};
  v.push_back(exec::DeviceLane(exec::LaneRef{exec::LaneId::Gpu, 0}, names[0], exec::LaneState{0, 0, 0, true, -1}));
  v.push_back(exec::DeviceLane(exec::LaneRef{exec::LaneId::LinkPull, 0}, names[1], exec::LaneState{link_Bpus_, price_link_, 0, true, -1}));
  v.push_back(exec::DeviceLane(exec::LaneRef{exec::LaneId::CpuP, 0}, names[2],
                               exec::LaneState{static_cast<double>(cfg_.cpu_workers), price_cpu_, 0, true, -1}));
  v.push_back(exec::DeviceLane(exec::LaneRef{exec::LaneId::RamBw, 0}, names[3], exec::LaneState{cfg_.ram_Bpus, price_ram_, 0, cfg_.ram_Bpus > 0, -1}));
  return v;
}

const char* mix_mode_name(MixChoice::Mode m) {
  switch (m) {
    case MixChoice::Mode::Piggyback: return "piggyback";
    case MixChoice::Mode::EveryK: return "every-k";
    case MixChoice::Mode::Separate: return "separate";
  }
  return "?";
}

MixChoice choose_mix(double gap_budget_us, double ttft_weight, const std::vector<MixChunk>& chunks, double t_dec_us, double piggy_us,
                     long rows_left) {
  const double w = std::isfinite(ttft_weight) ? std::clamp(ttft_weight, 0.0, 1.0) : 0.5;
  const double safe_gap_budget = (std::isfinite(gap_budget_us) && gap_budget_us > 0.0) ? gap_budget_us : 0.0;
  if (!std::isfinite(t_dec_us) || t_dec_us < 0.0) return MixChoice{};
  const bool piggy_ok = std::isfinite(piggy_us) && piggy_us >= 0.0;
  MixChoice best, least_gap;
  bool have = false, have_lg = false;
  auto consider = [&](MixChoice c, double pass_us, int64_t passes) {
    if (!std::isfinite(c.gap_us) || c.gap_us < 0.0 || !std::isfinite(pass_us) || pass_us < 0.0) return;
    c.ttft_us = static_cast<double>(passes) * pass_us;
    c.cost = w * c.ttft_us + (1.0 - w) * c.ttft_us * std::max(0.0, 1.0 - t_dec_us / std::max(c.gap_us, 1e-9));
    if (!std::isfinite(c.ttft_us) || !std::isfinite(c.cost)) return;
    if (!have_lg || c.gap_us < least_gap.gap_us) least_gap = c, have_lg = true;
    if (safe_gap_budget > 0.0 && c.gap_us > safe_gap_budget) return;
    if (!have || c.cost < best.cost) best = c, have = true;
  };
  for (const MixChunk& ch : chunks) {
    if (ch.chunk <= 0 || ch.layer_us.empty()) continue;
    const int L = static_cast<int>(ch.layer_us.size());
    double tp = 0.0;
    bool chunk_ok = true;
    for (double v : ch.layer_us) {
      if (!std::isfinite(v) || v < 0.0) { chunk_ok = false; break; }
      tp += v;
    }
    if (!chunk_ok || !std::isfinite(tp)) continue;
    const int64_t passes = rows_left <= 0 ? 1 : ((static_cast<int64_t>(rows_left) - 1) / static_cast<int64_t>(ch.chunk) + 1);
    MixChoice c;
    c.chunk = ch.chunk;
    if (piggy_ok) {
      c.mode = MixChoice::Mode::Piggyback, c.k = L, c.gap_us = tp + piggy_us;
      consider(c, tp + piggy_us, passes);
    }
    c.mode = MixChoice::Mode::Separate, c.k = L, c.gap_us = tp + t_dec_us;
    consider(c, tp + t_dec_us, passes);
    for (int k = 1; k < L; ++k) {
      double run = 0, worst = 0;
      for (int l = 0; l < L; ++l) {
        run += ch.layer_us[static_cast<size_t>(l)];
        if ((l + 1) % k == 0 || l + 1 == L) worst = std::max(worst, run), run = 0;
      }
      c.mode = MixChoice::Mode::EveryK, c.k = k, c.gap_us = worst + t_dec_us;
      consider(c, tp + static_cast<double>((L + k - 1) / k) * t_dec_us, passes);
    }
  }
  if (!have) {
    least_gap.over_budget = have_lg && safe_gap_budget > 0.0;
    return least_gap;
  }
  return best;
}

std::string Scheduler::describe() const {
  double rho = 0, ch = 0, ov = 0;
  for (size_t l = 0; l < rho_.size(); ++l) rho += rho_[l], ch += chunk_us_[l], ov += ov_us_[l];
  const double n = static_cast<double>(std::max<size_t>(1, rho_.size()));
  std::string s = std::format(
      "sched: policy {}, windows {}, link {:.2f} GB/s (util {:.2f}, price {:.3f}), cpu {} workers (util {:.2f}, price {:.3f}), chunk {:.1f} us, "
      "gpu overlap {:.0f} us/layer, exposure rho {:.3f}, g2 {}, split(m=1..4) of layer 0:",
      split_policy_name(cfg_.policy), windows_, link_Bpus_ / 1e3, util_link_, price_link_, cfg_.cpu_workers, util_cpu_, price_cpu_, ch / n,
      ov / n, rho / n, g2_);
  for (int m = 1; m <= 4; ++m) s += std::format(" {}", p_.split[0][m]);
  s += std::format(", pf1(l0) {}", p_.pf1[0]);
  s += std::format(", prices: {}, g2 budget: {}", cfg_.price_mode == 1 && single_ ? "window model" : "utilisation controller",
                   cfg_.g2_budget_mode == 1 ? (g2_link_bound_ ? "idle link (link-bound)" : "idle link") : "window tail");
  if (cfg_.tcpu_model)
    s += std::format(", T_cpu: L0 {:.1f} us ({}) + rounds x {}", cpu_l0_us(),
                     cfg_.tcpu_l0_us >= 0 ? "fixed" : std::format("15 + measured item sum {:.1f}", cpu_sum_us_),
                     cfg_.tcpu_c1_us > 0
                         ? std::format("fixed c1 {:.1f} us{}", cfg_.tcpu_c1_us,
                                       cfg_.tcpu_c1_layer.empty() || std::all_of(cfg_.tcpu_c1_layer.begin(), cfg_.tcpu_c1_layer.end(), [](uint8_t v) { return v != 0; })
                                           ? std::string()
                                           : std::format(" on {} of {} layers (others measured: no fast gate/up kernel)",
                                                         std::count(cfg_.tcpu_c1_layer.begin(), cfg_.tcpu_c1_layer.end(), uint8_t{1}), cfg_.tcpu_c1_layer.size()))
                         : std::string("measured real chunk"));
  if (cfg_.land_table) s += std::format(", land credit {:.0f} us (regime table)", cfg_.land_credit_us);
  if (cfg_.split_model)
    s += std::format(", split model: T_link a by R {:.0f}/{:.0f}/{:.0f}/{:.0f}/{:.0f} us, table R bucket {}", link_a_[0], link_a_[1], link_a_[2], link_a_[3], link_a_[4], rb_ + 1);
  if (cfg_.online_replan || replan_count_ > 0)
    s += std::format(", online replan: pred {:.2f} ms, ewma {:.2f} ms, replan_count {}", pred_win_ms_, ewma_win_ms_, replan_count_);
  return s;
}

}  // namespace vx::offload
