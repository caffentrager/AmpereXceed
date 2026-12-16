#pragma once
// src/plan/hw_profile.h
// Unified hardware & device profile classification constants and tuning predicates (`vx::plan`).
//
// VoltaXceed dynamically probes GPU VRAM capacity, PCIe/NVLink bandwidth, and host CPU/RAM topology at startup
// without hardcoding assumptions for a specific machine. This header provides a single reference point for
// capacity tiers, link classifications, and stage CPU-lane throughput estimation used across the planner,
// offloader, prefill, and HTTP serving layers.

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>

namespace vx::plan {

// --------------------------------------------------------------------------------------------------------------------
// VRAM Tier Constants
// --------------------------------------------------------------------------------------------------------------------
// NOTE on WDDM / OS per-process residency caps:
//   - Hardware tier classification predicates (`is_*_vram_card`, `recommended_serve_slots`,
//     `recommended_serve_context`, `recommended_engine_max_rows`) expect physical device VRAM (`total_vram`, e.g.,
//     `cudaDeviceProp::totalGlobalMem`) so Windows WDDM's ~82% per-process residency cap does not misclassify a
//     24 GB card (~19.7 GB usable) or 16 GB card (~13.1 GB usable) into a lower hardware tier.
//   - Capacity & workspace allocation solvers (`optimal_serve_kv_budget`, `resolve_kv_budget`) take usable `eff_vram`
//     (`free_vram_b`) for byte-level budgeting while accepting optional `phys_vram_b` for baseline tier defaults.

// Ultra-low VRAM tier (< 7 GB physical, e.g., 4 GB ~ 6 GB mobile/desktop GPUs):
// Defaults to 1 concurrent serving slot and 4096 context length to prevent state pool exhaustion.
inline constexpr uint64_t kUltraLowVramBytes = 7'000'000'000ULL;

// Small VRAM tier (< 13 GB / <= 12 GiB physical, e.g., 8 GiB ~ 12 GiB consumer GPUs such as RTX 3060 12GB, RTX 4070 12GB, RTX 5050 8GB, GTX 1080 Ti 11GB):
// Defaults to 2 concurrent serving slots and 4096 context length.
inline constexpr uint64_t kSmallVramBytes = 13'000'000'000ULL;

// Tight stage VRAM threshold (<= 18 GiB, e.g., 16 GB class cards like V100 16GB, T4 16GB, RTX 4080 16GB):
// Used by placement and workspace budgeting when dense weights + state leave compact headroom for expert caches.
inline constexpr uint64_t kTightStageVramBytes = 18ULL << 30;

// High VRAM tier (>= 23 GB physical, e.g., 24 GB+ class cards like Tesla P40 24GB, RTX 3090/4090 24GB, V100 32GB, A100, CMP 170HX 64GB):
// Enables full-capacity serving defaults (8 slots, 8192 context) and high-residency expert caching.
inline constexpr uint64_t kHighVramBytes = 23'000'000'000ULL;

// Full-residency threshold (fv >= 0.98):
// When >= 98% of MoE expert weights reside in VRAM (V-ALL-VRAM regime), lossy offloading levers
// calibrated to save PCIe transfer time (such as per-layer top-k 8 cold-expert skipping and prefill pass fixed-cost
// penalties) are automatically disabled so quality is never traded away when link bottlenecks are absent.
inline constexpr double kFullResidencyThreshold = 0.98;

// --------------------------------------------------------------------------------------------------------------------
// Hardware Classification & Tuning Helpers
// --------------------------------------------------------------------------------------------------------------------

// Returns true for ultra-low VRAM cards (< 7 GB).
inline constexpr bool is_ultra_low_vram_card(uint64_t vram_b) {
  return vram_b < kUltraLowVramBytes;
}

// Returns true for small VRAM cards (< 13 GB / <= 12 GiB).
inline constexpr bool is_small_vram_card(uint64_t vram_b) {
  return vram_b < kSmallVramBytes;
}

// Returns true when a pipeline stage's VRAM is in the tight 16 GiB-class regime (<= 18 GiB).
inline constexpr bool is_tight_vram_stage(uint64_t vram_b) {
  return vram_b <= kTightStageVramBytes;
}

// Returns true for 24 GB+ class high-VRAM cards (>= 23 GB).
inline constexpr bool is_high_vram_card(uint64_t vram_b) {
  return vram_b >= kHighVramBytes;
}

// Returns true when a measured host-to-device PCIe link is narrow (0 < link_gbs < 5.0 GB/s,
// e.g., PCIe Gen3 x4 mining/riser links or constrained chipset slots).
inline constexpr bool is_narrow_pcie_link(double link_gbs) {
  return link_gbs > 0.0 && link_gbs < 5.0;
}

// Recommended default number of concurrent serving request slots based on physical card VRAM capacity.
inline constexpr int recommended_serve_slots(uint64_t phys_vram_b) {
  return phys_vram_b < kUltraLowVramBytes ? 1 : (phys_vram_b < kSmallVramBytes ? 2 : 8);
}

// Recommended default per-request context length based on physical card VRAM capacity.
inline constexpr int recommended_serve_context(uint64_t phys_vram_b) {
  return phys_vram_b < kSmallVramBytes ? 4096 : 8192;
}

// Recommended default engine verify-window row bucket (`max_rows`) based on multi-stage topology, physical card VRAM,
// and configured request slots. Checks >= 45 GB before >= 23 GB so 48 GB+ cards select 32 rows as intended.
inline constexpr int recommended_engine_max_rows(bool multi_stages, uint64_t phys_vram_b, int req_slots) {
  if (multi_stages) return req_slots <= 1 ? 8 : (req_slots <= 2 ? 16 : 32);
  if (phys_vram_b >= 45'000'000'000ULL && req_slots >= 8) return 32;
  if (phys_vram_b >= 30'000'000'000ULL) return req_slots >= 4 ? 32 : 16;
  if (is_high_vram_card(phys_vram_b) && req_slots >= 4) return 16;
  return 8;
}

// Host CPU SIMD throughput class for host CPU expert worker dequant + GEMV calibration.
enum class CpuIsaClass : uint8_t {
  Scalar = 0,
  NeonFp32 = 1,
  NeonDot = 2,
  Avx2 = 3,
  Avx512 = 4,
};

inline constexpr double cpu_isa_throughput_factor(CpuIsaClass isa) {
  switch (isa) {
    case CpuIsaClass::Scalar: return 0.18;
    case CpuIsaClass::NeonFp32: return 0.55;
    case CpuIsaClass::NeonDot: return 0.85;
    case CpuIsaClass::Avx2: return 1.00;
    case CpuIsaClass::Avx512: return 1.18;
  }
  return 1.00;
}

inline constexpr double per_worker_moe_compute_gbs(CpuIsaClass isa, bool act_q8 = false) {
  switch (isa) {
    case CpuIsaClass::Scalar: return 1.4;
    case CpuIsaClass::NeonFp32: return 4.2;
    case CpuIsaClass::NeonDot: return 6.2;
    case CpuIsaClass::Avx2: return act_q8 ? 7.5 : 6.0;
    case CpuIsaClass::Avx512: return act_q8 ? 8.8 : 7.2;
  }
  return 6.0;
}

inline constexpr double cpu_numa_node_bw_cap_gbs(int nodes_per_pkg) {
  return nodes_per_pkg >= 4 ? 48.0 : (nodes_per_pkg == 2 ? 96.0 : 192.0);
}

// Unified per-stage host CPU MoE worker lane throughput model (in GB/s of compressed expert payload), shared by both
// offline/multi-GPU planning (`calibrate_stage_cpu_lane_gbs`) and live S3 regime calibration (`AutoWinModel`).
// Combines per-stage local DRAM stream bandwidth (`local_stream_gbs`, 0.72 stream-to-gather efficiency), per-worker
// SIMD compute ceiling (`workers * worker_comp_gbs * 1.35`), per-NUMA-node memory-controller cap, and cross-socket factor.
inline double stage_cpu_moe_lane_gbs(double local_stream_gbs, int workers, int n_w_nodes,
                                     double bw_node_cap_gbs, double worker_comp_gbs,
                                     bool cross_socket = false, double h2d_contention = 1.0) {
  if (workers <= 0) return 0.0;
  const double eta = (cross_socket ? 0.78 : 1.0) * std::clamp(h2d_contention, 0.05, 1.0);
  const double w = static_cast<double>(workers);
  const double compute_ceil = eta * std::max(2.0, w * worker_comp_gbs * 1.35);
  const double node_ceil = std::max(1.5, static_cast<double>(std::max(1, n_w_nodes)) * bw_node_cap_gbs *
                                             std::clamp(h2d_contention, 0.05, 1.0));
  if (local_stream_gbs > 2.0) {
    const double dram_gbs = std::max(1.5, 0.72 * local_stream_gbs * eta);
    return std::min({512.0, node_ceil, compute_ceil, dram_gbs});
  }
  const double est_gbs = eta * std::max(2.0, w * worker_comp_gbs);
  return std::min({512.0, node_ceil, est_gbs});
}

inline double calibrate_stage_cpu_lane_gbs(double measured_host_bw_gbs, int physical_cores, int active_stages,
                                           int n_numa_nodes = 0, CpuIsaClass isa = CpuIsaClass::Avx2,
                                           bool cross_socket = false, int n_w_nodes = 1, bool act_q8 = false) {
  const int k = std::max(1, active_stages);
  const int cores = std::max(2, physical_cores);
  const int est_sys_nodes = n_numa_nodes > 0 ? n_numa_nodes : std::max(1, (cores + 7) / 8);
  const int eff_w_nodes = std::clamp(n_w_nodes, 1, est_sys_nodes);
  const int max_stage_workers = 8 * eff_w_nodes;
  const int eff_workers = std::clamp((cores - 2 * k) / k, 1, max_stage_workers);
  const double worker_comp_gbs = per_worker_moe_compute_gbs(isa, act_q8);
  const double bw_node_cap = cpu_numa_node_bw_cap_gbs(std::max(1, est_sys_nodes >= 4 ? 4 : est_sys_nodes));
  double local_raw_gbs = 0.0;
  if (measured_host_bw_gbs > 0.0) {
    const double stage_div =
        std::max(static_cast<double>(k),
                 static_cast<double>(est_sys_nodes) + 0.25 * static_cast<double>(k - 1));
    local_raw_gbs = (measured_host_bw_gbs * static_cast<double>(eff_w_nodes)) / stage_div;
  }
  // Concurrent PCIe H2D DMA + codebook gather shares the local memory controller (h2d_contention = 0.35).
  return std::clamp(
      stage_cpu_moe_lane_gbs(local_raw_gbs, eff_workers, eff_w_nodes, bw_node_cap, worker_comp_gbs, cross_socket, 0.35),
      1.5, 512.0);
}

// Estimates the effective per-stage host CPU worker lane throughput (in GB/s of compressed expert weights)
// by delegating to the unified `calibrate_stage_cpu_lane_gbs` model.
inline double estimate_stage_cpu_lane_gbs(double measured_host_bw_gbs, int physical_cores, int active_stages) {
  return calibrate_stage_cpu_lane_gbs(measured_host_bw_gbs, physical_cores, active_stages);
}

// Estimates device memory bandwidth (GB/s) from GPU architecture, capacity, and memory clock when active DMA
// bandwidth probing was skipped (e.g., --no-gpu or --no-link).
inline double estimate_unprobed_hbm_gbs(int cc_major, int cc_minor, uint64_t vram_total,
                                        int mem_clock_max_mhz = 0, bool integrated = false) {
  if (integrated) {
    return vram_total >= (32ULL << 30) ? 200.0 : 110.0;
  }
  const int cc = cc_major * 10 + cc_minor;
  if (cc == 70) {  // Volta HBM2 (4096-bit)
    if (mem_clock_max_mhz > 0) {
      return std::clamp((2.0 * static_cast<double>(mem_clock_max_mhz) * 512.0 / 1000.0) * 0.92, 650.0, 950.0);
    }
    return 825.0;
  }
  if (cc == 80) {  // Ampere GA100 HBM2e
    return vram_total >= (70ULL << 30) ? 1850.0 : 1450.0;
  }
  if (cc == 90) {  // Hopper HBM3 / HBM3e
    return vram_total >= (120ULL << 30) ? 4200.0 : 3000.0;
  }
  if (cc >= 100 && cc < 120 && vram_total >= (80ULL << 30)) {  // Datacenter Blackwell HBM3e
    return 6500.0;
  }
  // Discrete GDDR5 / GDDR5X / GDDR6 / GDDR6X / GDDR7 bus-width & pin-rate estimate from capacity + architecture
  double bus_bytes = 32.0;  // 256-bit default
  if (vram_total > 0 && vram_total < 7'000'000'000ULL) {
    bus_bytes = (cc == 61) ? 24.0 : 16.0;
  } else if (vram_total < 10'000'000'000ULL) {
    bus_bytes = (cc >= 89) ? 16.0 : 32.0;
  } else if (vram_total < 14'000'000'000ULL) {
    bus_bytes = (cc == 61) ? 44.0 : 24.0;
  } else if (vram_total < 20'000'000'000ULL) {
    bus_bytes = 32.0;
  } else if (vram_total < 36'000'000'000ULL) {
    bus_bytes = (cc >= 120 && vram_total >= 28'000'000'000ULL) ? 64.0 : 48.0;
  } else {
    bus_bytes = 48.0;
  }
  double pin_gbps = 14.0;
  if (cc > 0 && cc <= 62) pin_gbps = 8.5;
  else if (cc <= 75) pin_gbps = 12.5;
  else if (cc <= 86) pin_gbps = (vram_total >= 20'000'000'000ULL && vram_total < 36'000'000'000ULL) ? 17.5 : 14.0;
  else if (cc <= 89) pin_gbps = (vram_total >= 20'000'000'000ULL) ? 19.0 : 16.5;
  else if (cc >= 120) pin_gbps = (vram_total < 10'000'000'000ULL) ? 18.0 : 26.0;
  return std::max(120.0, bus_bytes * pin_gbps * 0.88);
}

// Unified analytical fallback hit-rate curve h(fv) = fv^0.58 when measured routing popularity points are not provided.
inline double canonical_hit_rate(double fv) {
  return fv <= 0.0 ? 0.0 : (fv >= 1.0 ? 1.0 : std::pow(fv, 0.58));
}

// Calibrated popularity-market hit-rate curve h(fv) across MoE expert residency [0, 1].
inline double s3_window_hit_rate(double fv) {
  if (fv <= 0.0) return 0.0;
  if (fv >= 1.0) return 1.0;
  struct Pt { double f, h; };
  constexpr Pt kCurve[] = {
      {0.00, 0.000},
      {0.05, 0.480},
      {0.12, 0.690},
      {0.212, 0.783},
      {0.52, 0.890},
      {0.80, 0.960},
      {1.00, 1.000},
  };
  for (size_t i = 1; i < sizeof(kCurve) / sizeof(kCurve[0]); ++i) {
    if (fv <= kCurve[i].f) {
      const double t = (fv - kCurve[i - 1].f) / (kCurve[i].f - kCurve[i - 1].f);
      return kCurve[i - 1].h + t * (kCurve[i].h - kCurve[i - 1].h);
    }
  }
  return 1.0;
}

// Estimates per-window QSA sparse-attention KV read + full-context pooled-indexer scan HBM time (in ms).
// Each QSA layer reads min(ctx, ix_top_tokens) selected KV tokens (`kv_bytes_per_tok` across QSA layers) plus
// scans pooled fp32 indexer keys over the full `ctx` (12 layers * (ctx / 4) * 128 * 4 B = 1536 B/tok).
inline double estimate_context_attn_ms(int active_slots, int ctx, uint64_t kv_bytes_per_tok, double eff_hbm_gbs,
                                       int ix_top_tokens = 2048) {
  if (active_slots <= 0 || ctx <= 0) return 0.0;
  const uint64_t eff_kv_tok = kv_bytes_per_tok > 0 ? kv_bytes_per_tok : 26112ULL;
  const int sel_toks = std::min(ctx, std::max(1, ix_top_tokens));
  constexpr double kPooledIndexerBytesPerTok = 1536.0;
  const double bytes_per_slot =
      static_cast<double>(sel_toks) * static_cast<double>(eff_kv_tok) +
      static_cast<double>(ctx) * kPooledIndexerBytesPerTok;
  const double fallback_eff_hbm = estimate_unprobed_hbm_gbs(0, 0, 16ULL << 30) * 0.75;
  const double bw_gbs = eff_hbm_gbs > 10.0 ? eff_hbm_gbs : fallback_eff_hbm;
  const double attn_bw_gbs = std::max(10.0, bw_gbs * 0.60);
  return (static_cast<double>(active_slots) * bytes_per_slot) / (attn_bw_gbs * 1e6);
}

// Estimates single-card verification window time (in ms) given expert VRAM residency `fv`, total routed expert bytes,
// PCIe H2D link bandwidth (`link_gbs`), parallel host CPU worker lane bandwidth (`cpu_lane_gbs`), device HBM
// bandwidth (`hbm_gbs`, 0 = architecture-neutral discrete fallback), optional context length / KV precision bytes,
// and optional dense weight bytes (`dense_b`).
inline double estimate_single_card_window_ms(double fv, uint64_t routed_exp_b, double link_gbs, double cpu_lane_gbs,
                                             double hbm_gbs = 0.0, int ctx = 0, uint64_t kv_bytes_per_tok = 0,
                                             int active_slots = 1, uint64_t dense_b = 0) {
  const double clamped_fv = std::clamp(fv, 0.0, 1.0);
  const double hit = s3_window_hit_rate(clamped_fv);
  // Bounded active expert payload across a 4-token speculative verification window (~6.0% of total routed expert bytes).
  const double active_exp_bytes =
      (routed_exp_b > 0 ? static_cast<double>(routed_exp_b) : 50'292'326'400.0) * 0.060;
  const double eff_link_gbs = link_gbs > 0.5 ? link_gbs : 12.0;
  const double eff_cpu_gbs = cpu_lane_gbs > 0.5 ? cpu_lane_gbs : 8.0;
  const double fallback_eff_hbm = estimate_unprobed_hbm_gbs(0, 0, 16ULL << 30) * 0.75;
  const double eff_hbm_gbs = hbm_gbs > 10.0 ? (hbm_gbs * 0.75) : fallback_eff_hbm;
  const double eff_dense_mb = (dense_b > 0 ? static_cast<double>(dense_b) : 4'180'000'000.0) * 1e-6;
  const double dense_scale = std::clamp(eff_dense_mb / 4180.0, 0.25, 4.0);
  const double dense_and_qsa_ms = (eff_dense_mb / eff_hbm_gbs) + 12.2 * dense_scale;
  const double resident_moe_ms = (active_exp_bytes * hit) / (eff_hbm_gbs * 1e6);
  const double miss_bytes = active_exp_bytes * (1.0 - hit);
  const double miss_ms =
      clamped_fv >= 1.0 ? 0.0 : (miss_bytes / (std::max(1.5, eff_cpu_gbs + eff_link_gbs) * 1e6));
  const double attn_ms = estimate_context_attn_ms(active_slots, ctx, kv_bytes_per_tok, eff_hbm_gbs);
  return dense_and_qsa_ms + std::max(resident_moe_ms, miss_ms) + attn_ms;
}

struct ServeKvBudget {
  int slots = 8;
  int ctx = 8192;
  uint64_t kv_total_bytes = 0;
  double fv_with_budget = 1.0;
  double delta_miss_ms = 0.0;
  bool scaled_back = false;
};

// Optional co-resident drafter (e.g. DFlash2/DMTP) memory curve on the bottleneck rank:
// evaluates per-candidate `(slots, ctx)` with its own minimum context floor (`min_ctx = 4096`),
// 4 GiB KV budget cap (`cap_bytes`), load-time init peak (`min_total_b`), and hetero rank headroom (`surplus_b`).
struct ExtraKvCurve {
  uint64_t kv_per_tok = 0;
  int min_ctx = 4096;
  int max_ctx_ring = 0;  // > 0 caps effective context to sliding-window ring capacity (e.g. 4096 for DFlash2 SWA)
  int max_slots = 16;
  uint64_t cap_bytes = 4ULL << 30;
  uint64_t fixed_b = 0;      // steady weights + activations/workspace
  uint64_t min_total_b = 0;  // load-time init peak (e.g. FP16 head packing temp buffer)
  uint64_t surplus_b = 0;    // extra VRAM on drafter rank above bottleneck rank
  int fixed_slots = 0;       // > 0 overrides candidate slot count (e.g. engine2 always uses 1 slot)
  bool requires_auto_mtp = false;  // true for DMTP paired with auto-discovered MTP (freed if auto_mtp disabled)

  bool active() const { return kv_per_tok > 0 || fixed_b > 0 || min_total_b > 0; }

  uint64_t bytes_for(int s, int c) const {
    if (!active()) return 0ULL;
    uint64_t eff_c = static_cast<uint64_t>(std::max(min_ctx, std::max(512, c)));
    if (max_ctx_ring > 0 && eff_c > static_cast<uint64_t>(max_ctx_ring)) {
      eff_c = static_cast<uint64_t>(max_ctx_ring);
    }
    const uint64_t per_sl = eff_c * kv_per_tok;
    const int req_s = fixed_slots > 0 ? fixed_slots : std::max(1, s);
    int eff_s = std::clamp(req_s, 1, std::max(1, max_slots));
    if (eff_s > 1 && cap_bytes > 0 && per_sl > 0) {
      const int by_cap = std::max(1, static_cast<int>(cap_bytes / per_sl));
      eff_s = std::clamp(eff_s, 1, by_cap);
    }
    const uint64_t steady_tot = fixed_b + static_cast<uint64_t>(eff_s) * per_sl;
    const uint64_t req_tot = std::max(steady_tot, min_total_b);
    return (req_tot > surplus_b) ? (req_tot - surplus_b) : 0ULL;
  }
};

// Evaluates the marginal window time cost of reserving `slots * (ctx * kv_b_per_tok + state_b_per_slot)` vs using
// those bytes for expert VRAM cache (`fv`), including explicit context-length attention/indexer HBM read cost.
// Respects user-pinned `pin_slots` / `pin_ctx`. `free_vram_b` is the usable allocation budget (e.g. post-WDDM cap),
// while optional `phys_vram_b` provides the physical card VRAM for hardware tier baseline defaults.
inline ServeKvBudget optimal_serve_kv_budget(uint64_t free_vram_b, uint64_t dense_b, uint64_t routed_exp_b,
                                             uint64_t kv_b_per_tok, uint64_t state_b_per_slot, double link_gbs,
                                             double cpu_lane_gbs, int req_slots_hint, int ctx_hint,
                                             double hbm_gbs = 0.0, bool pin_slots = false, bool pin_ctx = false,
                                             uint64_t extra_fixed_b = 0, uint64_t phys_vram_b = 0,
                                             bool full_residency_cliff = false,
                                             ExtraKvCurve extra_kv = {}) {
  ServeKvBudget out{};
  const uint64_t tier_vram_b = phys_vram_b > 0 ? phys_vram_b : free_vram_b;
  const int base_slots = req_slots_hint > 0 ? req_slots_hint : recommended_serve_slots(tier_vram_b);
  const int base_ctx = ctx_hint > 0 ? ctx_hint : recommended_serve_context(tier_vram_b);
  out.slots = base_slots;
  out.ctx = base_ctx;

  const uint64_t eff_kv_tok = kv_b_per_tok > 0 ? kv_b_per_tok : 26112ULL;
  const uint64_t eff_state_slot = state_b_per_slot > 0 ? state_b_per_slot : 123'000'000ULL;
  const uint64_t eff_exp_b = routed_exp_b > 0 ? routed_exp_b : 50'292'326'400ULL;

  auto calc_kv_bytes = [&](int s, int c) -> uint64_t {
    const uint64_t base_kv = static_cast<uint64_t>(std::max(1, s)) *
                             (static_cast<uint64_t>(std::max(512, c)) * eff_kv_tok + eff_state_slot);
    return base_kv + extra_kv.bytes_for(s, c);
  };

  const uint64_t runtime_reserve_b =
      extra_fixed_b > 0 ? extra_fixed_b : std::min<uint64_t>(free_vram_b / 4, 3'600'000'000ULL);
  const uint64_t fixed_b = dense_b + runtime_reserve_b;
  const uint64_t post_dense_b = (free_vram_b > fixed_b) ? (free_vram_b - fixed_b) : 0ULL;

  out.kv_total_bytes = calc_kv_bytes(out.slots, out.ctx);
  auto eval_fv = [&](uint64_t kv_b) -> double {
    if (post_dense_b <= kv_b) return 0.0;
    return std::clamp(static_cast<double>(post_dense_b - kv_b) / static_cast<double>(eff_exp_b), 0.0, 1.0);
  };
  if (free_vram_b == 0) {
    out.fv_with_budget = 1.0;
    return out;
  }
  if (pin_slots && pin_ctx) {
    out.fv_with_budget = eval_fv(out.kv_total_bytes);
    return out;
  }
  const uint64_t early_base_b = full_residency_cliff ? fixed_b : dense_b;
  if (free_vram_b >= early_base_b + eff_exp_b + out.kv_total_bytes) {
    out.fv_with_budget = 1.0;
    return out;
  }

  const int min_ref_ctx = std::min(base_ctx, 512);
  const uint64_t min_kv_b = calc_kv_bytes(1, min_ref_ctx);
  const double fv_min_kv = eval_fv(min_kv_b);
  const double win_min_kv_ms = estimate_single_card_window_ms(
      fv_min_kv, eff_exp_b, link_gbs, cpu_lane_gbs, hbm_gbs, min_ref_ctx, eff_kv_tok, 1, dense_b);

  const double fv_base = eval_fv(out.kv_total_bytes);
  const double win_base_ms = estimate_single_card_window_ms(
      fv_base, eff_exp_b, link_gbs, cpu_lane_gbs, hbm_gbs, out.ctx, eff_kv_tok, 1, dense_b);
  const double base_headroom_frac =
      post_dense_b > 0 ? (static_cast<double>(out.kv_total_bytes) / static_cast<double>(post_dense_b)) : 2.0;
  const double base_delta_ms = std::max(0.0, win_base_ms - win_min_kv_ms);

  out.fv_with_budget = fv_base;
  out.delta_miss_ms = base_delta_ms;

  const bool cliff_active = full_residency_cliff && fv_min_kv >= 1.0 - 1e-6;
  if (post_dense_b > out.kv_total_bytes && base_headroom_frac <= 0.15 && base_delta_ms <= 2.0 &&
      (!cliff_active || fv_base >= 1.0 - 1e-6)) {
    return out;
  }

  struct Cand {
    int slots;
    int ctx;
    bool cliff_only;
  };
  const Cand cands[] = {
      {base_slots, base_ctx, false},
      {base_slots, std::min(base_ctx, 8192), false},
      {base_slots, std::min(base_ctx, 4096), true},
      {base_slots, std::min(base_ctx, 2048), true},
      {std::min(base_slots, 4), base_ctx, false},
      {std::min(base_slots, 4), std::min(base_ctx, 8192), false},
      {std::min(base_slots, 4), std::min(base_ctx, 4096), false},
      {std::min(base_slots, 2), base_ctx, false},
      {std::min(base_slots, 2), std::min(base_ctx, 4096), false},
      {1, base_ctx, false},
      {1, std::min(base_ctx, 4096), false},
      {1, std::min(base_ctx, 2048), false},
      {1, std::min(base_ctx, 1024), false},
      {1, std::min(base_ctx, 512), false},
  };
  double best_obj_ms = std::numeric_limits<double>::infinity();
  for (const auto& cd : cands) {
    if (cd.cliff_only && !cliff_active) continue;
    if (pin_slots && cd.slots != base_slots) continue;
    if (pin_ctx && cd.ctx != base_ctx) continue;
    const uint64_t kv_b = calc_kv_bytes(cd.slots, cd.ctx);
    const double fv = eval_fv(kv_b);
    const double win_ms = estimate_single_card_window_ms(
        fv, eff_exp_b, link_gbs, cpu_lane_gbs, hbm_gbs, cd.ctx, eff_kv_tok, 1, dense_b);
    const double hr_frac = post_dense_b > 0 ? (static_cast<double>(kv_b) / static_cast<double>(post_dense_b)) : 2.0;
    const double d_ms = std::max(0.0, win_ms - win_min_kv_ms);
    const double conc_pen_ms =
        (base_slots > cd.slots)
            ? 5.50 * (std::log2(static_cast<double>(base_slots)) - std::log2(static_cast<double>(std::max(1, cd.slots))))
            : 0.0;
    const double ctx_pen_ms =
        (base_ctx > cd.ctx)
            ? 3.50 * (std::log2(static_cast<double>(base_ctx)) - std::log2(static_cast<double>(std::max(512, cd.ctx))))
            : 0.0;
    const double cap_pen_ms = (hr_frac > 0.35) ? (hr_frac - 0.35) * 30.0 : 0.0;
    const double overcommit_pen_ms =
        (kv_b > post_dense_b) ? (static_cast<double>(kv_b - post_dense_b) / 1e7) : 0.0;
    // TP+EP lacks an async S3 offload lane: any partial VRAM spill forces synchronous pinned-RAM barrier stalls
    // across all TP ranks (+8..12 ms/win measured even at 2% cold experts). Preserve 100% residency when reachable.
    const double cliff_pen_ms = (cliff_active && fv < 1.0 - 1e-6) ? (8.5 + (1.0 - fv) * 80.0) : 0.0;
    const double obj_ms = win_ms + conc_pen_ms + ctx_pen_ms + cap_pen_ms + overcommit_pen_ms + cliff_pen_ms;
    if (obj_ms + 1e-9 < best_obj_ms) {
      best_obj_ms = obj_ms;
      out.slots = cd.slots;
      out.ctx = cd.ctx;
      out.kv_total_bytes = kv_b;
      out.fv_with_budget = fv;
      out.delta_miss_ms = d_ms;
      out.scaled_back = (cd.slots != base_slots || cd.ctx != base_ctx);
    }
  }
  return out;
}

struct DpReplicaChoice {
  int n_rep = 1;
  int stages_per_rep = 1;
  bool ram_ok = true;
  double est_rep_window_ms = 0.0;
  double throughput_score = 0.0;
};

// Evaluates every valid `DP x PP` divisor `rep` of `n_cards` (`d = n_cards / rep` stages per replica) and selects
// `best_rep` maximizing effective cluster throughput `min(eff_conc, rep) / T_rep(d)` with a 5% hysteresis preference
// for fewer replicas when tied so dense weights are not duplicated in RAM/VRAM without real throughput gain.
// Enforces heterogeneous card VRAM feasibility (`min_card_vram_b` per-stage dense+KV floor and weakest-replica VRAM
// sum when `card_vrams_b` is supplied or conservatively bounded) so mixed-VRAM clusters never slice an undersized
// replica that fails placement. Preserves `n_rep = 1` (`PP-N` lowest single-stream latency) whenever `eff_conc <= 1`.
inline DpReplicaChoice select_optimal_dp_replicas(int n_cards, int eff_conc, uint64_t total_vram_b,
                                                  uint64_t min_card_vram_b, uint64_t avail_ram_b,
                                                  uint64_t dense_b = 4'176'000'000ULL,
                                                  uint64_t routed_exp_b = 50'292'326'400ULL,
                                                  double link_gbs = 12.4, double host_dram_bw_gbs = 120.0,
                                                  int physical_cores = 32, double hbm_gbs = 0.0,
                                                  int max_slots_per_rep = 8,
                                                  int max_stages_per_rep = 48,
                                                  const uint64_t* card_vrams_b = nullptr,
                                                  size_t n_card_vrams = 0) {
  DpReplicaChoice out{};
  const int stage_cap = max_stages_per_rep > 0 ? max_stages_per_rep : std::max(1, n_cards);
  const uint64_t avg_card_vram_b =
      (n_cards > 0 && total_vram_b > 0) ? (total_vram_b / static_cast<uint64_t>(n_cards)) : min_card_vram_b;
  const double eff_hbm = hbm_gbs > 10.0 ? hbm_gbs : estimate_unprobed_hbm_gbs(0, 0, avg_card_vram_b);
  out.n_rep = 1;
  out.stages_per_rep = std::max(1, n_cards);
  if (out.stages_per_rep > stage_cap) {
    bool found_div = false;
    for (int rep = 2; rep <= n_cards; ++rep) {
      if (n_cards % rep == 0 && (n_cards / rep) <= stage_cap) {
        out.n_rep = rep;
        out.stages_per_rep = n_cards / rep;
        found_div = true;
        break;
      }
    }
    if (!found_div) {
      out.n_rep = (n_cards + stage_cap - 1) / stage_cap;
      out.stages_per_rep = std::max(1, std::min(stage_cap, n_cards / out.n_rep));
    }
  }
  if (n_cards < 2 || (eff_conc <= 1 && n_cards <= stage_cap)) {
    const int d0 = out.stages_per_rep;
    const uint64_t rep_vram0 = total_vram_b > 0 ? (total_vram_b / static_cast<uint64_t>(out.n_rep)) : 0ULL;
    const uint64_t fixed0 = dense_b + static_cast<uint64_t>(d0) * 3'000'000'000ULL;
    const uint64_t exp_v0 = rep_vram0 > fixed0 ? std::min(routed_exp_b, rep_vram0 - fixed0) : 0ULL;
    const double fv0 = routed_exp_b > 0 ? static_cast<double>(exp_v0) / static_cast<double>(routed_exp_b) : 1.0;
    const double stg_cpu0 = estimate_stage_cpu_lane_gbs(host_dram_bw_gbs, physical_cores, std::max(1, n_cards));
    const double eff_link0 = link_gbs > 0.5 ? link_gbs : 12.4;
    out.est_rep_window_ms = estimate_single_card_window_ms(fv0, routed_exp_b, static_cast<double>(d0) * eff_link0,
                                                           static_cast<double>(d0) * stg_cpu0, eff_hbm,
                                                           0, 0, 1, dense_b) +
                            static_cast<double>(d0 - 1) * 0.25;
    out.throughput_score = out.est_rep_window_ms > 0.0
                               ? (static_cast<double>(std::min(std::max(1, eff_conc), out.n_rep)) / out.est_rep_window_ms)
                               : 0.0;
    return out;
  }

  constexpr uint64_t kMinReplicaVramBytes = 30'000'000'000ULL;
  const double eff_link = link_gbs > 0.5 ? link_gbs : 12.4;
  const double stage_cpu_gbs = estimate_stage_cpu_lane_gbs(host_dram_bw_gbs, physical_cores, n_cards);
  const bool have_exact_cards = (card_vrams_b != nullptr && n_card_vrams == static_cast<size_t>(n_cards));

  bool have_best = false;
  for (int rep = 1; rep <= n_cards; ++rep) {
    if (n_cards % rep != 0) continue;
    const int d = n_cards / rep;
    if (d > stage_cap) continue;
    const uint64_t per_rep_vram =
        total_vram_b > 0 ? (total_vram_b / static_cast<uint64_t>(rep)) : kMinReplicaVramBytes;
    const uint64_t min_stage_vram_req =
        (dense_b + static_cast<uint64_t>(d) - 1ULL) / static_cast<uint64_t>(d) + 2'200'000'000ULL;
    const uint64_t fixed_vram_est = dense_b + static_cast<uint64_t>(d) * 3'000'000'000ULL;

    uint64_t weakest_rep_vram = per_rep_vram;
    uint64_t weakest_card_vram = min_card_vram_b;
    uint64_t total_exp_ram_b = 0;
    if (have_exact_cards) {
      weakest_rep_vram = std::numeric_limits<uint64_t>::max();
      weakest_card_vram = std::numeric_limits<uint64_t>::max();
      for (int ri = 0; ri < rep; ++ri) {
        uint64_t rep_sum = 0;
        for (int si = 0; si < d; ++si) {
          const uint64_t cv = card_vrams_b[static_cast<size_t>(ri * d + si)];
          rep_sum += cv;
          weakest_card_vram = std::min(weakest_card_vram, cv);
        }
        weakest_rep_vram = std::min(weakest_rep_vram, rep_sum);
        const uint64_t rep_exp_vram =
            rep_sum > fixed_vram_est ? std::min(routed_exp_b, rep_sum - fixed_vram_est) : 0ULL;
        total_exp_ram_b += (routed_exp_b > rep_exp_vram ? (routed_exp_b - rep_exp_vram) : 0ULL);
      }
    } else {
      if (min_card_vram_b > 0) {
        weakest_rep_vram = std::min(per_rep_vram, static_cast<uint64_t>(d) * min_card_vram_b);
      }
      const uint64_t exp_vram_est_avg =
          weakest_rep_vram > fixed_vram_est ? std::min(routed_exp_b, weakest_rep_vram - fixed_vram_est) : 0ULL;
      const uint64_t exp_ram_per_rep = routed_exp_b > exp_vram_est_avg ? (routed_exp_b - exp_vram_est_avg) : 0ULL;
      total_exp_ram_b = static_cast<uint64_t>(rep) * exp_ram_per_rep;
    }

    const bool stage_fit_ok = (weakest_card_vram == 0) || (weakest_card_vram >= min_stage_vram_req);
    const bool vram_ok = (rep == 1) || (stage_fit_ok && weakest_rep_vram >= kMinReplicaVramBytes);
    const uint64_t need_ram =
        6'000'000'000ULL + total_exp_ram_b + static_cast<uint64_t>(rep) * 3'000'000'000ULL;
    const bool cand_ram_ok = (avail_ram_b >= need_ram);
    if (rep > 1 && (!vram_ok || !cand_ram_ok)) continue;

    const uint64_t bottleneck_exp_vram =
        weakest_rep_vram > fixed_vram_est ? std::min(routed_exp_b, weakest_rep_vram - fixed_vram_est) : 0ULL;
    const double fv =
        routed_exp_b > 0 ? std::clamp(static_cast<double>(bottleneck_exp_vram) / static_cast<double>(routed_exp_b), 0.0, 1.0)
                         : 1.0;
    const double t_rep_ms =
        estimate_single_card_window_ms(fv, routed_exp_b, static_cast<double>(d) * eff_link,
                                       static_cast<double>(d) * stage_cpu_gbs, eff_hbm,
                                       0, 0, 1, dense_b) +
        static_cast<double>(d - 1) * 0.25;
    const double max_cluster_slots = static_cast<double>(rep) * static_cast<double>(std::max(1, max_slots_per_rep));
    const double active_streams =
        std::min({static_cast<double>(eff_conc), static_cast<double>(rep), max_cluster_slots});
    const double score = t_rep_ms > 0.0 ? (active_streams / t_rep_ms) : 0.0;

    if (!have_best || score > out.throughput_score * 1.05) {
      have_best = true;
      out.n_rep = rep;
      out.stages_per_rep = d;
      out.ram_ok = cand_ram_ok;
      out.est_rep_window_ms = t_rep_ms;
      out.throughput_score = score;
    }
  }
  return out;
}

struct ServeSafetyFit {
  int slots = 1;
  int ctx = 4096;
  bool disable_auto_mtp = false;
  bool disable_s4_prefill = false;
  bool clamped = false;
  uint64_t fixed_no_kv_bytes = 0;
  uint64_t kv_total_bytes = 0;
};

// Enforces physical VRAM ledger safety before backend initialization across all VRAM tiers (6 GB ~ 80 GB, single/PP):
//   1. If an auto-discovered MTP drafter (`auto_mtp_b > 0`) would leave insufficient VRAM for dense weights + minimum
//      S4 prefill workspace + minimum KV state, disables the auto-discovered drafter cleanly.
//   2. If even without MTP an ultra-low VRAM card (e.g., 6 GB) cannot hold dense weights + minimum S4 workspace
//      (1.57 GB), falls back to 0-workspace decode-chain prefill (`disable_s4_prefill = true`) unless pinned.
//   3. Steps down unpinned `slots` (8 -> 4 -> 2 -> 1) and `ctx` (8192 -> 4096 -> 2048 -> 1024 -> 512) whenever
//      `fixed_no_kv_bytes + kv_total_bytes > eff_vram_b`. Leaves >= 16 GB defaults untouched when they fit.
inline ServeSafetyFit resolve_kv_budget(uint64_t eff_vram_b, uint64_t stage_dense_b, uint64_t s4_min_ws_b,
                                        uint64_t runtime_fixed_b, uint64_t auto_mtp_b, uint64_t kv_b_per_tok,
                                        uint64_t state_b_per_slot, int slots_in, int ctx_in,
                                        bool pin_slots = false, bool pin_ctx = false, bool pin_prefill = false,
                                        ExtraKvCurve extra_kv = {}) {
  ServeSafetyFit out{};
  out.slots = std::max(1, slots_in);
  out.ctx = std::max(512, ctx_in);
  const uint64_t eff_kv_tok = kv_b_per_tok > 0 ? kv_b_per_tok : 26112ULL;
  const uint64_t eff_state_slot = state_b_per_slot > 0 ? state_b_per_slot : 118'100'000ULL;
  auto calc_kv = [&](int s, int c, bool include_extra = true) -> uint64_t {
    const uint64_t base = static_cast<uint64_t>(std::max(1, s)) *
                          (static_cast<uint64_t>(std::max(512, c)) * eff_kv_tok + eff_state_slot);
    return include_extra ? (base + extra_kv.bytes_for(s, c)) : base;
  };
  if (eff_vram_b == 0) {
    out.fixed_no_kv_bytes = stage_dense_b + s4_min_ws_b + runtime_fixed_b + auto_mtp_b;
    out.kv_total_bytes = calc_kv(out.slots, out.ctx, true);
    return out;
  }
  if (auto_mtp_b > 0) {
    const int min_mtp_slots = pin_slots ? out.slots : 1;
    const int min_mtp_ctx = pin_ctx ? out.ctx : std::min(out.ctx, 2048);
    if (eff_vram_b < stage_dense_b + s4_min_ws_b + runtime_fixed_b + auto_mtp_b +
                         calc_kv(min_mtp_slots, min_mtp_ctx, true)) {
      out.disable_auto_mtp = true;
    }
  }
  const uint64_t cur_mtp_b = out.disable_auto_mtp ? 0ULL : auto_mtp_b;
  const bool extra_active = !extra_kv.requires_auto_mtp || !out.disable_auto_mtp;
  if (!pin_prefill && s4_min_ws_b > 0) {
    const int min_s4_slots = pin_slots ? out.slots : 1;
    const int min_s4_ctx = pin_ctx ? out.ctx : std::min(out.ctx, 1024);
    if (eff_vram_b < stage_dense_b + s4_min_ws_b + runtime_fixed_b + cur_mtp_b +
                         calc_kv(min_s4_slots, min_s4_ctx, extra_active)) {
      out.disable_s4_prefill = true;
    }
  }
  const uint64_t cur_s4_b = out.disable_s4_prefill ? 0ULL : s4_min_ws_b;
  out.fixed_no_kv_bytes = stage_dense_b + cur_s4_b + runtime_fixed_b + cur_mtp_b;
  const uint64_t avail_for_kv = eff_vram_b > out.fixed_no_kv_bytes ? (eff_vram_b - out.fixed_no_kv_bytes) : 0ULL;

  if (!pin_slots) {
    constexpr uint64_t kMultiSlotVictimHeadroom = 340'000'000ULL;
    while (out.slots > 1 && calc_kv(out.slots, out.ctx, extra_active) + kMultiSlotVictimHeadroom > avail_for_kv) {
      out.slots = (out.slots > 4) ? 4 : (out.slots > 2 ? 2 : 1);
      out.clamped = true;
    }
  }
  if (!pin_ctx) {
    while (calc_kv(out.slots, out.ctx, extra_active) > avail_for_kv && out.ctx > 512) {
      out.ctx = (out.ctx > 4096) ? 4096 : (out.ctx > 2048 ? 2048 : (out.ctx > 1024 ? 1024 : 512));
      out.clamped = true;
    }
  }
  out.kv_total_bytes = calc_kv(out.slots, out.ctx, extra_active);
  return out;
}

}  // namespace vx::plan
