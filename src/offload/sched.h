#pragma once
// Timetable scheduler (S3). Organized into three timescales:
//   restart : startup placement plan (static residency, core assignment, size classes, and TP/PP topology) - fixed at runtime
//   window  : host update once per window - lane estimates, shadow prices, per-layer miss-split tables,
//             prefetch budgets, join deadlines, per-layer critical-path exposure ratios, and victim counts
//   layer   : GPU kernels that only look up the precomputed window tables (plan / predict / join), with no per-layer search
// Priority grades: 0 = current layer's misses and demand reads (always executed), 1 = l+1 / l+2
// prefetch, 2 = cross-window refill, 3 = background. Demand misses are grade 0 by construction (emitted by the plan
// kernel); grades 1-2 share link bandwidth by shadow price under explicit caps (following WiSP: uncapped prefetch
// without demand priority degrades throughput under contention).
// Shadow prices: p_r of lane r = d(critical-path time per token) / d(use of r), raised when lane utilisation exceeds
// its target and lowered toward 0 when slack remains (primal-dual EWMA with hysteresis). Decision score = critical-path
// time saved x probability - sum_r p_r x use_r, in microseconds of critical-path time per window. Lossy routing options
// are gated separately by the quality registry rather than priced here.
// Single-request window pricing: when a single request runs on one S3 engine, prices come directly from the window
// critical-path model - intra-layer lane usage is already captured in max(T_cpu, T_link, T_gpu), so shadow prices reflect
// cross-layer opportunity cost: CPU = 0, link = marginal refill value displaced when link time bounds the g2 budget
// (otherwise 0). The primal-dual utilisation controller remains active for multi-request / multi-engine execution.
// Split of a layer's m misses (layer cog table, water filling): k on the CPU lane, m - k demand pulls on the link,
// minimising max(T_cpu(k), T_link(m - k) + T_gpu) + prices (pull_async: max(T_cpu, T_link, T_gpu)), with T_cpu taking the DRAM bandwidth the DMA uses
// (FreeToken's B_H - B_P term). Policies for comparison: FreeToken q* (m x B_P / B_H to the link, at least one fetched),
// all-CPU, all-link (S1).
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <string>
#include <vector>

#include "exec/lane.h"
#include "offload/shared.h"

namespace vx::offload {

enum class SplitPolicy : uint8_t { WaterFill = 0, FreeToken = 1, AllCpu = 2, AllLink = 3, Strata = 4 };
const char* split_policy_name(SplitPolicy p);

struct TrialCandidate {
  int g2_max = 8;
  SplitPolicy split = SplitPolicy::WaterFill;
  double land_credit_us = 100.0;
};

inline constexpr int kSplitM = 33;   // split table covers m = 0..32 misses per layer (more: the m = 32 entry scaled)
inline constexpr int kMaxPf = 8;     // prefetch slots per layer and predictor at most

// What the GPU measured in one window for one layer (offload::Report, filled by the window-end kernel).
struct LayerObs {
  uint32_t cells = 0, misses = 0, cpu_items = 0, link_pulls = 0;
  uint32_t pf_hits = 0, pf_issued = 0, fallback_chunks = 0, cpu_sums = 0;
  uint32_t overlap_ns = 0;   // GPU busy between the plan's end and the join's start (pulls + experts + shared expert)
  uint32_t wait_ns = 0;      // exposed join wait
  uint32_t pull_ns = 0;      // demand pull kernel time (exposed: it blocks the main stream)
  uint32_t fb_ns = 0;        // fallback kernel time
  uint32_t layer_ns = 0;     // plan start of this layer -> plan start of the next (whole layer)
  uint32_t pf_bytes_kb = 0;  // prefetch bytes issued for the next layer (KB)
};

struct SchedConfig {
  SplitPolicy policy = SplitPolicy::WaterFill;
  int n_layers = 48, n_chunks = 10;
  int cpu_workers = 0;             // grade-0 workers
  double link_Bpus = 6400;         // bytes per us (probe / load measurement, then EWMA of the pulls)
  double ram_Bpus = 0;             // host DRAM bandwidth of the workers' node(s) (0 = unknown: no DRAM term)
  double chunk_bytes = 0;          // average bytes of one chunk (gate/up rows + down columns)
  double chunk_us0 = 60;           // CPU time of one chunk on one worker before any measurement
  // Optional per-layer initial chunk time (us) before online EWMA observations arrive (e.g., scalar-only FITQ-128
  // CPU dequant ~2400 us/chunk vs ~60 us for AVX2 formats). Empty or non-positive entries fall back to chunk_us0.
  std::vector<double> chunk_us0_layer;
  // Per-layer chunk geometry makespan for k items (k = 0..kMaxItems) in 64-neuron chunk units, assuming equal workers
  // claim chunks in list-schedule order. Empty = ceil(k x n_chunks / W).
  std::vector<std::array<float, kMaxItems + 1>> cpu_rounds;
  std::vector<double> blob;        // blob bytes per layer
  double join_slack = 2.0;         // deadline = slack x predicted CPU time + floor
  double join_floor_us = 50;
  // Linear CPU cost model: T_cpu = L0 + rounds x c1, using the wall-clock time of one chunk across all its rows rather
  // than per-row chunk time (preventing over-allocation of items to the CPU lane at high miss counts). false = legacy model.
  // Coefficients can be supplied from offline calibration so runtime measurements do not Perturb fixed table inputs.
  // < 0 = unset: L0 = 15 us + measured item sum (set_cpu_sum_us), c1 = real-chunk EWMA (chunk_rt_us).
  bool tcpu_model = false;
  double tcpu_l0_us = -1, tcpu_c1_us = -1;
  // per layer: 1 = fixed c1 applies (the layer's gate / up format uses a fast SIMD kernel); 0 = use the lane's measured
  // real-chunk EWMA for that format (e.g., scalar NL3 decoders). Empty = all layers use fixed c1.
  std::vector<uint8_t> tcpu_c1_layer;
  // Regime-dependent landing credit: when T_cpu is calibrated, larger-VRAM cards (>= 24 GB) route more misses to the CPU
  // and benefit from higher link landing credit (land_credit_big_us) to keep the dynamic VRAM cache warm, while smaller
  // cards keep land_credit_us. Applied once at stage initialization from card capacity. false = off.
  bool land_table = false;
  double land_credit_big_us = 150;
  // Water-fill credit per link-pulled miss (us) accounting for the VRAM cache residency value of a link landing
  // (a CPU-lane miss does not populate VRAM). 0 = off.
  double land_credit_us = 100;
  int pf_max = 4;                  // prefetch slots per layer (cap N, WiSP)
  bool pf_on = true;
  bool pf_no_rent = false;         // StageConfig::pf_slots: a wrong prefetch evicts nothing, the slot gate leaves out the rent
  double pf_min_prec = 0.20;       // M6.1: minimum EWMA prefetch precision (after warmup) to avoid saturating PCIe with unused copies
  int g2_max = 8;                  // grade-2 refills per window at most
  bool g2_any = false;             // A/B: the g2 budget is g2_max, not what the link moves in the window tail
  double g2_hyst = 1.25;           // a refill must beat its class's rent (value per byte) by this factor
  double util_target_link = 0.85, util_target_cpu = 0.90;
  double price_step = 0.5, ewma = 0.2;
  // Price controller mode: 1 = in single-request / single-engine mode (set_mode), shadow prices come directly from the
  // window critical-path marginal model, falling back to the utilisation controller for multi-request / multi-engine;
  // 0 = always use the utilisation controller.
  int price_mode = 1;
  // Grade-2 refill budget mode: 1 = link idle capacity across the full window (window - demand pulls - prefetch), capped
  // at g2_max; 0 = window tail slack only.
  int g2_budget_mode = 1;
  double rho_min = 0.05;           // exposure ratio floor (keeps every layer's experts worth something)
  bool cpu_off = false;            // reproducible mode / CPU lane absent: every miss to the link (fixed split)
  // StageConfig::pull_async: the demand pulls (and the pulled cells' kernels) run next to the layer's GPU work, so the
  // split minimises max(T_cpu, T_link, T_gpu); T_gpu is learned from layers without pulls, and a pull's exposed part is
  // the main stream's time past T_gpu
  bool pull_async = false;
  // Row-bucketed link and GPU overlap model (s3:split_model=1): T_link = a_R + j x blob / link, where a_R is the
  // window-row bucket's EWMA of non-copy pull overhead (overlap minus transfer time on pull-dominated layers), and T_gpu
  // is a per-layer x R-bucket EWMA of pull-free overlap. Rebuilds split tables when the window's row bucket changes
  // (set_rows before launch). false = row-independent overlap estimate.
  bool split_model = false;
  int n_used = 10;                 // routed experts per row (cells per layer = rows x n_used: the window's R)
  // Continuous window prediction, startup micro-trial candidates, and online drift re-planning state.
  double pred_win_ms = 0.0;
  bool online_replan = false;
  int log_replan = 1;
  int replan_g2_cap = 16;
  bool startup_trial = false;
  std::array<TrialCandidate, 2> trial_candidates{};
  std::string trial_cache_path;
};

// The tables the layer cog reads, copied to the device by the window-begin kernel.
struct SchedParams {
  uint8_t split[64][kSplitM];      // k_cpu for m misses at layer l
  uint8_t pf1[64];                 // prefetch slots for layer l + 1, predicted at layer l (FFN time)
  uint8_t pf0[64];                 // prefetch slots for layer l, predicted at its attention input
  uint32_t join_ns[kMaxItems + 1]; // join deadline by number of CPU items
  uint32_t reserved[3];
};

class Scheduler {
 public:
  explicit Scheduler(const SchedConfig& c);
  // Window cog: fold the last window's observations in, update prices and tables. `window_us` = the window's GPU time.
  void window(const std::vector<LayerObs>& obs, double window_us, double cpu_busy_us, const double* chunk_us_by_type,
              const std::vector<uint32_t>& gu_type_of_layer);
  const SchedParams& params() const { return p_; }
  // Share of a layer's miss link time exposed on the critical path (EWMA, floor rho_min).
  double exposure(int layer) const { return rho_[static_cast<size_t>(layer)]; }
  double link_us(int layer) const { return cfg_.blob[static_cast<size_t>(layer)] / link_Bpus_; }
  double price(exec::LaneId k) const;
  // expected link pulls (grade 0 + 1) landing per layer next window, for the victim count of the market
  int expected_landings(int layer) const;
  // split_model: the coming window's rows; rebuilds the tables when its R bucket differs from the one they were built for
  void set_rows(int rows);
  int g2_budget() const { return g2_; }
  // the moving market's rent (us of critical path per VRAM byte and window): what a prefetched blob's slot costs
  void set_rent(double us_per_byte) {
    rent_us_per_B_ = (std::isfinite(us_per_byte) && us_per_byte >= 0.0) ? std::min(us_per_byte, 1e9) : 0.0;
  }
  // Next window's pricing mode (one request on one S3 engine = single) and the highest-value refill left out by the
  // g2 budget: excess value per byte above class rent x hysteresis (us of critical path per window and byte; 0 = none).
  void set_mode(bool single) { single_ = single; }
  void set_refill_margin(double us_per_byte) {
    refill_margin_ = (std::isfinite(us_per_byte) && us_per_byte >= 0.0) ? std::min(us_per_byte, 1e9) : 0.0;
  }
  // Measured CPU lane finisher sum time per item (us, EWMA), included in L0 when tcpu_model is enabled (0 = unmeasured).
  void set_cpu_sum_us(double us) {
    cpu_sum_us_ = (std::isfinite(us) && us >= 0.0) ? std::min(us, 1e6) : 0.0;
  }
  double cpu_l0_us() const { return cfg_.tcpu_model ? (cfg_.tcpu_l0_us >= 0 ? cfg_.tcpu_l0_us : 15.0 + cpu_sum_us_) : 5.0; }
  // Chunk duration used by T_cpu round modeling for layer l (uses fixed c1 override when configured).
  double cpu_chunk_us(int l) const {
    const size_t L = static_cast<size_t>(l);
    const bool fixed = cfg_.tcpu_model && cfg_.tcpu_c1_us > 0 && (L >= cfg_.tcpu_c1_layer.size() || cfg_.tcpu_c1_layer[L]);
    return fixed ? cfg_.tcpu_c1_us : chunk_us_[L];
  }
  bool single() const { return single_; }
  std::vector<exec::DeviceLane> lanes() const;    // lane states for diagnostics and status reporting
  std::string describe() const;
  const SchedConfig& config() const { return cfg_; }
  void apply_trial_candidate(const TrialCandidate& c);
  void clear_land_credit();
  uint64_t replan_count() const { return replan_count_; }
  double pred_win_ms() const { return pred_win_ms_; }
  double ewma_win_ms() const { return ewma_win_ms_; }
  double cpu_ewma_us() const { return cpu_ewma_us_; }
  double pull_ewma_us() const { return pull_ewma_us_; }
  // sched_log (diagnostic): the state the current tables were built from (read before window() folds the next window in)
  struct DiagLayer { double chunk_us, ov_us, layer_us, miss_avg, pf_prec, rho; };
  DiagLayer diag_layer(int l) const {
    const size_t L = static_cast<size_t>(l);
    return {chunk_us_[L], ov_us_[L], layer_us_[L], miss_avg_[L], pf_prec_[L], rho_[L]};
  }
  struct DiagGlobal { double link_Bpus, price_link, price_cpu, util_link, util_cpu, rent_us_per_B; int g2; };
  DiagGlobal diag_global() const { return {link_Bpus_, price_link_, price_cpu_, util_link_, util_cpu_, rent_us_per_B_, g2_}; }

 private:
  double t_cpu(int layer, int k) const;
  double t_link(int layer, int j) const;
  void build_tables();

  SchedConfig cfg_;
  SchedParams p_{};
  double link_Bpus_;
  std::vector<double> chunk_us_;   // per layer (by its gate/up type)
  std::vector<double> ov_us_;      // GPU overlap per layer (EWMA)
  std::vector<double> layer_us_;   // whole layer time (EWMA)
  std::vector<double> rho_;        // exposure ratio per layer
  std::vector<double> miss_avg_;   // misses per layer (EWMA)
  std::vector<double> pf_prec_;    // prefetch precision per layer (used / issued, EWMA)
  double price_link_ = 0, price_cpu_ = 0, price_ram_ = 0;
  double rent_us_per_B_ = 0;
  double util_link_ = 0, util_cpu_ = 0;
  int g2_ = 0;
  // split_model state: GPU term per layer and R bucket (-1 = not learned), T_link intercept per R bucket, the bucket the
  // tables are built for
  std::vector<std::array<double, 5>> ov_r_;
  std::array<double, 5> link_a_{3.0, 3.0, 3.0, 3.0, 3.0};
  int rb_ = 0;
  static int rbucket(int rows) { return rows <= 1 ? 0 : rows == 2 ? 1 : rows == 3 ? 2 : rows == 4 ? 3 : 4; }
  bool single_ = true, g2_link_bound_ = false;
  double refill_margin_ = 0;
  double cpu_sum_us_ = 0;  // updated via set_cpu_sum_us
  uint64_t windows_ = 0;
  int g2_base_ = 8;
  double join_floor_base_us_ = 35.0, pred_win_base_ms_ = 0.0;
  double pred_win_ms_ = 0.0, ewma_win_ms_ = 0.0;
  double cpu_ewma_us_ = 0.0, pull_ewma_us_ = 0.0, stall_ewma_us_ = 0.0;
  double cpu_wait_ewma_us_ = 0.0, cpu_items_ewma_ = 1.0;
  uint32_t drift_windows_ = 0, calm_windows_ = 0, replan_cooldown_ = 0;
  uint64_t replan_count_ = 0;
};

// ---- Long prefill scheduling alongside waiting decode rows ----------------------------------------------------------
// Selects the chunking and interleaving strategy purely from measured durations so the prefill subsystem can populate
// candidate inputs directly: per-chunk layer pass durations (`PfTimes`), decode window duration `t_dec` (measured while
// prefill borrows cache workspace), and the incremental Mixed-window overhead added by piggybacked decode rows.
//   Piggyback : decode rows ride every prefill pass (Mixed window)      gap = T_pass(c) + piggy
//   EveryK    : the pass yields at every k-th layer boundary to a decode window (yields occur at layer boundaries
//               between kernel launches)                                gap = max over k-layer runs + t_dec
//   Separate  : whole passes and decode windows take turns              gap = T_pass(c) + t_dec
// Feasible = gap <= configured decode gap budget (`MixPolicy.decode_gap_budget_us`; 0 = unbounded). Cost = w x TTFT + (1 - w) x
// decode loss, where decode loss = TTFT x (1 - t_dec / gap). Enforces k >= 1 (no starvation); if no candidate meets the
// budget, selects the minimum-gap candidate and flags `over_budget`.
struct MixChunk {
  int chunk = 0;                     // rows per pass
  std::vector<double> layer_us;      // measured pass time per layer (S4 PfTimes)
};
struct MixChoice {
  enum class Mode : uint8_t { Piggyback = 0, EveryK = 1, Separate = 2 } mode = Mode::Separate;
  int chunk = 0, k = 0;              // k: layers between decode windows (EveryK)
  double gap_us = 0, ttft_us = 0, cost = 0;
  bool over_budget = false;
};
MixChoice choose_mix(double gap_budget_us, double ttft_weight, const std::vector<MixChunk>& chunks, double t_dec_us, double piggy_us,
                     long rows_left);
const char* mix_mode_name(MixChoice::Mode m);

}  // namespace vx::offload
