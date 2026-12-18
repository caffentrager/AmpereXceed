#pragma once
// Core GPU execution skeleton: loading, expert placement, CUDA graphs per R bucket, and window execution.
// One card or pipeline stage, T = 1 decode or multi-row windows; windows are row sets from the start: every step computes one row per listed request,
// any number of requests up to the largest R bucket, through the same kernels (no single-request path).
//   dense      : GDN, QSA + indexer, HC, PLE, router, shared expert, head - all in VRAM, fp32 activations (lossless)
//   experts    : VRAM static cache filled by popularity (mem::StaticMarket); the rest in pinned RAM
//   misses     : per MoE layer the GPU plans them (work descriptors) and pulls them synchronously over PCIe (SM pull)
//   the 48-layer body is one CUDA graph per R bucket (1/2/4/8); only the window (rows, raw rows) changes per step.
// Host-only header (no CUDA types): the implementation is src/gpu/engine.cu.
// Engine track hook interface (S2 / S3 / S4 / S5 / S7 tracks): the layer loop is a table of steps that a track takes over by registering a
// Track (src/gpu/track.h, compiled into the engine through src/gpu/tracks.cuh); run_window() runs any window kind a
// graph exists for.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <functional>
#include <map>
#include <memory>
#include <mutex>
#include <string>
#include <vector>

#include "core/error.h"
#include "core/kv_mode.h"
#include "exec/sampling.h"
#include "exec/window.h"
#include "gguf/gguf.h"
#include "kern/registry.h"
#include "lora/lora.h"
#include "model/qwen4exp.h"
#include "offload/fixed_loss_policy.h"

namespace vx::spec { struct StageAttachment; }

namespace vx::gpu {

// Largest window of any kind (e.g. S2 Tree windows of tree 32 + root, or N = 2 trees of 16). Above kern::kGemvRows a
// bucket is a multiple of 8: the GEMV family runs per 8-row chunk.
inline constexpr int kMaxWindowRows = 128;

struct Config {
  int device = 0;              // CUDA runtime index (after CUDA_VISIBLE_DEVICES)
  int max_requests = 4;        // request slots (state pools are sized for them)
  int max_context = 4096;      // positions per request
  int max_rows = 8;            // largest Decode R bucket: 1, 2, 4, 8, then multiples of 8 up to kMaxWindowRows
  double expert_vram_gb = -1;  // expert cache size; < 0 = what is left after everything else minus the margin
  double expert_ram_gb = -1;   // cap of the pinned expert pool (RAM share of the machine class); < 0 = no cap
  double vram_margin_gb = 0.5; // left free on the card (driver, fragmentation)
  // A caller that only submits Decode windows can rule out S4 execution before
  // placement. Prefiller rejects that capability before allocating or submitting.
  bool prefill_allowed = true;
  // Deferred S4 workspace, separate from the generic margin. -1 uses the active
  // S4 track's default PfConfig bound; direct callers supply their actual bound.
  int64_t prefill_workspace_bytes = -1;
  std::string popularity;      // routing popularity: "layer expert count" lines; empty = no file (placement by id)
  int pull_ctas = 8;           // CTAs of the synchronous SM-pull kernel
  bool timing = false;         // also capture the timing graphs (GPU timestamps between the phases of every layer)
  int load_threads = 16;       // host threads filling the pinned pool
  bool load_threads_explicit = false;  // true when --load-threads was explicitly supplied by caller
  std::vector<int> load_cpus;  // logical CPUs for those threads (first touch puts the pool on their NUMA node)
  kern::CardKey card;          // what the probe knows about the card (name, VRAM, PCIe); the engine adds the HBM speed
  kern::Selection sel;         // which registry entries may run (mode, opt-in lossy features, verify, disabled families)
  std::vector<std::string> tracks_off;  // tracks left out by name ("s3", ...): their steps run S1's built-in code
  // per-track options, track name -> "key=value;key=value" (CLI --track-opt name:opts); each track parses its own
  std::map<std::string, std::string> track_opts;
  // S2 stage storage is allocated before Engine construction (and S3 placement).
  // S2's on_load attaches this stage's pools/stream before graph capture. The
  // attachment owns S2 buffers only, never an Engine; close drains it before release.
  std::shared_ptr<spec::StageAttachment> spec_stage;
  // PLE rows by direct I/O (no page cache) through a row cache of this size; false = from the mapped file
  bool ple_direct = true;
  int ple_direct_mode = -1;      // -1 = auto by available host RAM, 0 = force mapped file, 1 = force direct I/O
  bool ple_cache_explicit = false;
  double ple_cache_gb = 0.5;
  int ple_io_threads = 16;  // legacy option name; PleTier uses this as SSD queue depth (minimum 16)
  bool allow_hdd = false;   // CLI --allow-hdd override for rotational disk guard on live direct PLE / S5 tier I/O
  bool drop_file_cache = false;  // after load also drop the model files' page cache (affects every process: run alone)
  std::vector<std::string> lora_specs;  // v0.5.0 M6-B: --lora <path.gguf>[:scale] runtime LoRA adapters
  // S7 pipeline stage (multi-card PP, src/multi): this engine holds and runs model layers [layer_begin, layer_end) only
  // (end -1 = the last layer). Its layer tables, state pools, timing stamps and the tracks' layer indices are local
  // (local 0 = layer_begin). A stage that does not start at layer 0 has no embedding step (the S7 track receives the
  // previous stage's HC streams instead); one that does not end at the last layer has no head (the S7 track sends its
  // HC streams on). Popularity and per-layer top-k tables use stage-local layer numbers (the S7 driver slices them).
  // Protected expert masks retain full-model GLOBAL layer numbers; S3 validates the canonical mask before selecting the local slice.
  int layer_begin = 0;
  int layer_end = -1;
  bool mtp_only_carrier = false;  // Patch 12: lightweight side-GPU carrier for standalone MTP drafter
  // Actual allocations made by the controller before this engine's placement.
  // Standalone decode has neither. S2 sets these from its allocation tally.
  uint64_t loss_mtp_bytes = 0, loss_workspace_bytes = 0;
  std::optional<KvMode> kv_mode;  // nullopt = auto (Exact -> F32, opt_in kv_k32 -> K32V16, opt_in kv_int8 -> Int8, opt_in kv_q4 -> Q4, VX_KV_DTYPE, else kDefaultKvMode)
  bool sim_vram_applied = false;
  bool max_context_resolved = false;
  // Cached startup probe measurements (> 0 when injected by CLI/backend from disk probe cache).
  double cached_h2d_gbs = 0.0;
  double cached_d2h_gbs = 0.0;
  double cached_hbm_gbs = 0.0;
  double cached_cpu_bw_gbs = 0.0;
  bool card_integrated = false;
  // Dynamic Paged KV pool overrides (VX_PAGED_KV=1 default): <= 0 / 0 = auto dynamic sizing.
  int kv_pool_pages = 0;
  uint64_t kv_budget_bytes = 0;
  bool kv_ram_overflow = false;  // allow automatic active KvTier::Ram overflow even when kv_pool_pages caps VRAM pages
  // High-bandwidth TP+EP expert-parallel slice (ep_world > 1 partitions [0, n_expert) disjointly across ranks).
  int ep_rank = 0;
  int ep_world = 1;
  // Post-placement VRAM reservation for a co-resident DFlash2 / DMTP draft engine on this device
  // (independent of S4 prefill workspace reserve; honored by S3 even when S4 or s3:reserve_gb is 0).
  uint64_t dflash2_reserve_bytes = 0;
  // Dynamic VramBudgetPlan auto overrides (0 / empty = auto/default; explicit CLI/env vars always win).
  bool kv_auto_selected = false;  // true when VramBudgetPlan dynamically selected Int8/Q4 without mutating user opt_in
  int auto_prefill_bufs = 0;
  std::string auto_dense_rq;
  std::string auto_head_rq;
  // True when multiple pipeline stages share this physical CUDA device (e.g. --stages 0,0); disables
  // device-global single-executor prefill scratch/cuBLAS/native-IMMA routing from load time onward.
  bool shared_device = false;
  // Optional packed 32-bit language-guard ban/soft-penalty bitmasks for native S1 greedy decoding.
  std::vector<uint32_t> lang_guard_ban_bits;
  std::vector<uint32_t> lang_guard_en_soft_bits;
  bool lang_guard_standby = false;  // true when masks are preloaded for per-request overrides (base graphs skip kernel until a slot activates)
};

inline bool sel_is_disabled(const kern::Selection& sel, std::string_view name) {
  return sel.has_disable(name);
}

// Effective Selection used for KV kernel/registry checks without mutating user's cfg.sel.opt_in.
inline kern::Selection effective_selection_for_kv(const Config& cfg) {
  kern::Selection s = cfg.sel;
  if (cfg.kv_auto_selected && cfg.kv_mode.has_value() &&
      s.mode == kern::Mode::Default && !s.require_batch_invariance && !s.verify) {
    if (*cfg.kv_mode == KvMode::Int8 && !s.has_disable("kv_int8") && !s.has_opt_in("kv_int8")) {
      s.opt_in.push_back("kv_int8");
    } else if (*cfg.kv_mode == KvMode::Q4 && !s.has_disable("kv_q4") && !s.has_opt_in("kv_q4")) {
      s.opt_in.push_back("kv_q4");
    } else if (*cfg.kv_mode == KvMode::K16V8 && !s.has_disable("kv_k16v8") && !s.has_opt_in("kv_k16v8")) {
      s.opt_in.push_back("kv_k16v8");
    } else if (*cfg.kv_mode == KvMode::K8V4 && !s.has_disable("kv_k8v4") && !s.has_opt_in("kv_k8v4")) {
      s.opt_in.push_back("kv_k8v4");
    }
  }
  return s;
}

inline KvMode validate_kv_mode(const kern::Selection& sel, KvMode km) {
  if (sel.mode == kern::Mode::Exact && km != KvMode::F32) {
    fail("gpu: --kv {} is not allowed in exact mode (exact mode requires fp32 KV)", kv_mode_name(km));
  }
  if (km == KvMode::Int8) {
    const bool has_i8_opt = sel.has_opt_in("kv_int8") && !sel_is_disabled(sel, "kv_int8");
    if (sel.mode != kern::Mode::Default || sel.require_batch_invariance || !has_i8_opt) {
      fail("gpu: int8 KV cache (kv_int8) requires --mode default (non-reproducible) and explicit --opt-in kv_int8");
    }
  } else if (km == KvMode::Q4) {
    const bool has_q4_opt = sel.has_opt_in("kv_q4") && !sel_is_disabled(sel, "kv_q4");
    if (sel.mode != kern::Mode::Default || sel.require_batch_invariance || !has_q4_opt) {
      fail("gpu: 4-bit NVFP4 KV cache (kv_q4) requires --mode default (non-reproducible) and explicit --opt-in kv_q4");
    }
  } else if (km == KvMode::K16V8) {
    const bool has_opt = sel.has_opt_in("kv_k16v8") && !sel_is_disabled(sel, "kv_k16v8");
    if (sel.mode != kern::Mode::Default || sel.require_batch_invariance || !has_opt) {
      fail("gpu: asymmetric K16+V8 KV cache (kv_k16v8) requires --mode default (non-reproducible) and explicit --opt-in kv_k16v8");
    }
  } else if (km == KvMode::K8V4) {
    const bool has_opt = sel.has_opt_in("kv_k8v4") && !sel_is_disabled(sel, "kv_k8v4");
    if (sel.mode != kern::Mode::Default || sel.require_batch_invariance || !has_opt) {
      fail("gpu: asymmetric K8+V4 KV cache (kv_k8v4) requires --mode default (non-reproducible) and explicit --opt-in kv_k8v4");
    }
  }
  return km;
}

inline KvMode resolve_kv_mode(const kern::Selection& sel, std::optional<KvMode> explicit_kv = std::nullopt) {
  if (explicit_kv.has_value()) return validate_kv_mode(sel, *explicit_kv);
  if (sel.mode == kern::Mode::Exact) {
    if (const char* ev = std::getenv("VX_KV_DTYPE"); ev && *ev && std::string_view(ev) != "auto") {
      auto p = parse_kv_mode(ev);
      if (!p.has_value() || *p != KvMode::F32)
        fail("gpu: VX_KV_DTYPE={} is not allowed in exact mode (exact mode requires fp32 KV)", ev);
    }
    return KvMode::F32;
  }
  if (const char* ev = std::getenv("VX_KV_DTYPE"); ev && *ev && std::string_view(ev) != "auto") {
    auto p = parse_kv_mode(ev);
    if (!p.has_value()) fail("gpu: invalid VX_KV_DTYPE={} (expected f16, k32, f32, i8, q4, k16v8, k8v4, or auto)", ev);
    return validate_kv_mode(sel, *p);
  }
  for (const auto& f : sel.opt_in) {
    std::string_view sv = f;
    while (!sv.empty() && (sv.front() == ' ' || sv.front() == '\t')) sv.remove_prefix(1);
    while (!sv.empty() && (sv.back() == ' ' || sv.back() == '\t')) sv.remove_suffix(1);
    const std::string cf = kern::canonical_feature_name(sv);
    if (cf == "kv_q4" && !sel_is_disabled(sel, "kv_q4")) return validate_kv_mode(sel, KvMode::Q4);
    if (cf == "kv_k8v4" && !sel_is_disabled(sel, "kv_k8v4")) return validate_kv_mode(sel, KvMode::K8V4);
    if (cf == "kv_int8" && !sel_is_disabled(sel, "kv_int8")) return validate_kv_mode(sel, KvMode::Int8);
    if (cf == "kv_k16v8" && !sel_is_disabled(sel, "kv_k16v8")) return validate_kv_mode(sel, KvMode::K16V8);
    if (cf == "kv_k32" && !sel_is_disabled(sel, "kv_k32")) return validate_kv_mode(sel, KvMode::K32V16);
  }
  if (sel.has_opt_in("kv_q4") && !sel_is_disabled(sel, "kv_q4")) return validate_kv_mode(sel, KvMode::Q4);
  if (sel.has_opt_in("kv_k8v4") && !sel_is_disabled(sel, "kv_k8v4")) return validate_kv_mode(sel, KvMode::K8V4);
  if (sel.has_opt_in("kv_int8") && !sel_is_disabled(sel, "kv_int8")) return validate_kv_mode(sel, KvMode::Int8);
  if (sel.has_opt_in("kv_k16v8") && !sel_is_disabled(sel, "kv_k16v8")) return validate_kv_mode(sel, KvMode::K16V8);
  if (sel.has_opt_in("kv_k32") && !sel_is_disabled(sel, "kv_k32")) return validate_kv_mode(sel, KvMode::K32V16);
  if (sel_is_disabled(sel, "kv_fp16")) return KvMode::F32;
  return validate_kv_mode(sel, kDefaultKvMode);
}

inline KvMode resolve_kv_mode(const Config& cfg) {
  return resolve_kv_mode(effective_selection_for_kv(cfg), cfg.kv_mode);
}

inline uint64_t sim_vram_bytes_for_device(int stage_or_dev_idx, uint64_t phys_vram_b) {
  const char* sv = std::getenv("VX_SIM_STAGE_VRAM_GB");
  if (!sv || !*sv) sv = std::getenv("VX_SIM_VRAM_GB");
  if (!sv || !*sv) return phys_vram_b;
  std::vector<double> vals;
  const char* p = sv;
  while (*p) {
    char* end = nullptr;
    const double v = std::strtod(p, &end);
    if (end == p) { ++p; continue; }
    vals.push_back(v);
    p = end;
    while (*p == ',' || *p == ';' || *p == '/' || *p == ' ') ++p;
  }
  if (vals.empty()) return phys_vram_b;
  const size_t idx = stage_or_dev_idx >= 0 && static_cast<size_t>(stage_or_dev_idx) < vals.size()
                         ? static_cast<size_t>(stage_or_dev_idx)
                         : vals.size() - 1;
  if (!std::isfinite(vals[idx]) || vals[idx] <= 0.0) return phys_vram_b;
  const double scaled = std::min(vals[idx] * 1073741824.0, static_cast<double>(1ULL << 52));
  const uint64_t sim_b = static_cast<uint64_t>(scaled);
  return phys_vram_b > 0 ? std::min(phys_vram_b, sim_b) : sim_b;
}

// Schmitt-trigger hysteresis around link-bandwidth thresholds (e.g. 4.0 / 4.5 / 5.0 GB/s):
// avoids threshold-jitter flips across warm/cold PCIe link measurements within +/- band_gbs.
inline bool link_below_hyst(int device, double link_gbs, double threshold_gbs, double cached_gbs = 0.0,
                            int pcie_gen = 0, int pcie_width = 0, double band_gbs = 0.20) {
  if (link_gbs <= 0.0) return false;
  static std::mutex mu;
  static std::map<std::pair<int, int>, bool> state;
  const std::pair<int, int> key{device, static_cast<int>(threshold_gbs * 100.0 + 0.5)};
  std::lock_guard<std::mutex> lk(mu);
  if (link_gbs <= threshold_gbs - band_gbs) {
    state[key] = true;
    return true;
  }
  if (link_gbs > threshold_gbs + band_gbs) {
    state[key] = false;
    return false;
  }
  if (auto it = state.find(key); it != state.end()) return it->second;
  bool dec = false;
  if (cached_gbs > 0.0 && cached_gbs != link_gbs) {
    dec = (cached_gbs <= threshold_gbs);
  } else if (pcie_gen > 0 && pcie_width > 0) {
    const double per_lane = (pcie_gen == 1 ? 0.20 : pcie_gen == 2 ? 0.40 : pcie_gen == 3 ? 0.80 : pcie_gen == 4 ? 1.60 : 3.20);
    dec = (per_lane * static_cast<double>(pcie_width) <= threshold_gbs);
  } else {
    dec = false;
  }
  state[key] = dec;
  return dec;
}

inline size_t wddm_proc_cap_bytes(size_t total_b, bool tcc_driver = false) {
  if (tcc_driver || total_b == 0) return total_b;
  // Reserve 13.5% (~1.16 GB on 8 GiB) for Windows DWM/WDDM non-paging headroom; cudaMemGetInfo further bounds
  // active desktop usage. Override via VX_WDDM_CAP_FRAC in [0.50, 0.95] when running heavy/light desktops.
  double base_frac = 0.865;
  if (const char* s = std::getenv("VX_WDDM_CAP_FRAC"); s && *s) {
    const double v = std::atof(s);
    if (std::isfinite(v) && v >= 0.50 && v <= 0.95) base_frac = v;
  }
  constexpr double kBaseTotal = 8'589'934'592.0;  // 8 GiB reference point
  if (static_cast<double>(total_b) <= kBaseTotal) {
    return static_cast<size_t>(base_frac * static_cast<double>(total_b));
  }
  const double reserve = (1.0 - base_frac) * kBaseTotal + 0.08 * (static_cast<double>(total_b) - kBaseTotal);
  return total_b > static_cast<size_t>(reserve) ? total_b - static_cast<size_t>(reserve) : 0;
}

inline void resolve_max_context(const model::ModelBinding& mb, Config& cfg, uint64_t fallback_vram_b = 0) {
  if (cfg.max_context_resolved) return;
  const char* auto_ctx = std::getenv("VX_AUTO_MAX_CONTEXT");
  if (!auto_ctx || !*auto_ctx || std::atoi(auto_ctx) <= 0) return;
  if (const char* u = std::getenv("VX_CTX_UNBOUNDED"); u && u[0] == '1') return;
  const uint64_t vram_b = cfg.card.vram > 0 ? cfg.card.vram : fallback_vram_b;
  if (vram_b == 0) return;
  const auto& hp = mb.hp;
  const int lb = std::max(0, cfg.layer_begin);
  const int le = (cfg.layer_end < 0 || cfg.layer_end > hp.n_layer) ? hp.n_layer : cfg.layer_end;
  if (lb >= le || hp.n_layer <= 0) return;
  cfg.max_context_resolved = true;
  int n_gdn = 0, n_qsa = 0;
  for (int l = lb; l < le; ++l)
    (mb.kinds[static_cast<size_t>(l)] == model::LayerKind::GDN ? n_gdn : n_qsa)++;
  const double stage_frac = static_cast<double>(le - lb) / static_cast<double>(hp.n_layer);
  const double dense_b = static_cast<double>(mb.bytes.dense) * stage_frac;
  const int slots = std::max(1, cfg.max_requests);
  const double v_heads = hp.ssm_dt_rank > 0 ? static_cast<double>(hp.ssm_dt_rank) : 32.0;
  const double kd = hp.ssm_state > 0 ? static_cast<double>(hp.ssm_state) : 128.0;
  const double vd = (hp.ssm_inner > 0 && hp.ssm_dt_rank > 0)
                        ? static_cast<double>(hp.ssm_inner / hp.ssm_dt_rank)
                        : 128.0;
  const double gdn_slot_b = static_cast<double>(slots) *
      (static_cast<double>(n_gdn) * v_heads * kd * vd * 4.0 + 2.3e6);
  const double s1_fixed_b = vram_b <= 12'000'000'000ULL ? 650e6 : 950e6;
  const double ctrl_est_b = (cfg.loss_mtp_bytes == 0 && cfg.loss_workspace_bytes == 0)
                                ? ((le == hp.n_layer) ? (vram_b <= 12'000'000'000ULL ? 1200e6 : 2350e6) : 250e6)
                                : static_cast<double>(cfg.loss_mtp_bytes + cfg.loss_workspace_bytes);
  const double s4_min_b = cfg.prefill_allowed
                              ? (cfg.prefill_workspace_bytes >= 0
                                     ? static_cast<double>(cfg.prefill_workspace_bytes)
                                     : (vram_b <= 12'000'000'000ULL ? 1650e6 : 2550e6))
                              : 0.0;
  const double buf_margin_b = std::max(0.5, cfg.vram_margin_gb) * 1e9 + s1_fixed_b + ctrl_est_b + s4_min_b;
  const double s3_reserve_b = cfg.expert_vram_gb > 0.0
                                  ? cfg.expert_vram_gb * 1e9
                                  : (vram_b >= 15'000'000'000ULL ? 1500e6 : 400e6);
  const KvMode km = resolve_kv_mode(cfg);
  const double kv_pair_b = 0.5 * static_cast<double>(kv_k_bytes_x2(km) + kv_v_bytes_x2(km)) +
                           static_cast<double>(kv_k_group_scale_bytes(km) + kv_v_group_scale_bytes(km)) / 64.0 +
                           ((km == KvMode::Q4 && kv_qjl_env_enabled()) ? (static_cast<double>(kKvQjlBytesPerHead) / 256.0) : 0.0);
  int ix_ratio = 16;
  for (int r : hp.compress_ratios)
    if (r > 0) ix_ratio = r;
  const int eff_qsa = std::max(1, n_qsa) + ((le == hp.n_layer) ? 1 : 0);
  const double per_tok_b = static_cast<double>(eff_qsa) *
      (static_cast<double>(hp.n_head_kv * hp.key_length * kv_pair_b) +
       static_cast<double>(hp.indexer_key_length / std::max(1, ix_ratio)) * 4.0 +
       (cfg.prefill_allowed ? 65.0 : 0.0));
  const double avail_kv_b = std::max(0.0, static_cast<double>(vram_b) - dense_b - gdn_slot_b - buf_margin_b - s3_reserve_b);
  const double raw_cap = std::clamp(avail_kv_b / (static_cast<double>(slots) * std::max(1.0, per_tok_b)), 1024.0, 262144.0);
  const int cap = std::clamp(static_cast<int>(raw_cap) / 64 * 64, 1024, 262144);
  if (cfg.max_context > cap) {
    const int old_ctx = cfg.max_context;
    cfg.max_context = cap;
    std::fprintf(stderr, "[vx] max_context clamped %d -> %d (VRAM %.2f GB, dense %.2f GB, margin+ws %.2f GB, s3_res %.2f GB, slots %d)\n",
                 old_ctx, cap, static_cast<double>(vram_b) / 1e9, dense_b / 1e9, buf_margin_b / 1e9, s3_reserve_b / 1e9, slots);
  }
}

// Window kinds (hook v1). Each kind has its own graphs per R bucket; S1 builds Decode, the tracks the others.
enum class WindowKind : uint8_t { Decode = 0, Tree = 1, Prefill = 2, Mixed = 3 };
inline constexpr int kWindowKinds = 4;

struct WindowIn {
  WindowKind kind = WindowKind::Decode;
  std::vector<exec::Row> rows;          // request, position, node, parent, token, flags (kRowLogits / kRowCommit / kRowHyper)
  std::vector<exec::RowGroup> groups;   // empty = one group per row (T = 1 decode)
  const void* track_data = nullptr;     // handed to the tracks' begin_window (tree shape, chunk plan, ...)
};
struct StepOut {
  std::vector<int32_t> next;                 // greedy next token per row (argmax on the device)
  std::vector<exec::VerifyOut> verify;       // one per request the window's sampler decided (S2's track fills it)
  std::vector<std::vector<float>> logits;    // per row; filled for rows with kRowLogits (reference checks, diagnosis)
  std::vector<std::vector<float>> hyper;     // per row; filled for rows with kRowHyper (HC streams x n_embd floats)
};

struct StepRow {
  int req = -1;          // request slot
  int32_t token = 0;     // input token
  bool want_logits = false;
};

// Per-layer phase times of the timing graphs (mean over the timed steps, microseconds).
struct LayerTime {
  double attn = 0;    // HC mix + GDN / QSA (+ PLE on its layer) + inject
  double route = 0;   // HC mix + router + routing + residency plan
  double pull = 0;    // synchronous SM pull of the misses (miss wait)
  double experts = 0; // routed experts (resident and pulled)
  double shared = 0;  // shared expert + combine
};

struct Counters {
  uint64_t cells = 0, misses = 0, miss_bytes = 0, windows = 0;  // per layer, summed
};

class Engine {
 public:
  Engine(const gguf::ModelFiles& mf, const model::ModelBinding& mb, const Config& c);
  static std::unique_ptr<Engine> prepare(const gguf::ModelFiles&, const model::ModelBinding&, const Config&);
  const offload::loss::StagePlanRecord& prepared_stage_plan() const;
  const offload::loss::PlanIdentity& prepared_identity_seed() const;
  bool prepared_requires_parent() const;
  void finalize_load(const offload::loss::ProtectedMask& common_parent);
  void finalize_load();  // non-fixed compatibility; rejects a prepared engine that requires the common parent
  ~Engine();
  void close();  // serialized control owner: seal submissions, drain, release tracks; idempotent
  void begin_close();  // nonblocking seal; PP calls on every endpoint before waiting on any
  Engine(const Engine&) = delete;
  Engine& operator=(const Engine&) = delete;

  int open_request();          // a free slot with fresh state, -1 if none
  void close_request(int req);
  void set_slot_lang_guard(int req, bool on);
  void set_slot_lang_guard_code(int req, int32_t code);
  int position(int req) const;
  void set_position(int req, int pos, int last_eos, const std::vector<int32_t>& hist);

  // Dynamic Paged KV & Copy-on-Write (CoW) prefix cache page management.
  bool paged_kv_enabled() const;
  int kv_free_pages() const;
  int kv_total_pages() const;
  int kv_pages_needed(int req, int end_pos, int write_from_pos = -1) const;
  void ensure_kv_pages(int req, int end_pos, int write_from_pos = -1);
  std::vector<int32_t> get_request_kv_pages(int req, int num_pages) const;
  void retain_kv_pages(const std::vector<int32_t>& phys_pages);
  void release_kv_pages(const std::vector<int32_t>& phys_pages);
  void install_request_kv_pages(int req, const std::vector<int32_t>& phys_pages, int pos);
  void set_kv_evict_callback(std::function<int(int)> cb);

  // S4 deferred prefill workspace lending / reclamation across single-card and PP stages.
  uint64_t release_prefill_workspace();
  void acquire_prefill_workspace();

  // One window, one row per entry. next[i] = greedy next token of row i. With `logits`, rows that set want_logits
  // get their logits (vocab floats) in (*logits)[i]. `timed` runs the timing graph (Config::timing).
  void step(const std::vector<StepRow>& rows, std::vector<int32_t>& next, std::vector<std::vector<float>>* logits,
            bool timed = false);
  // Any window kind a graph exists for (hook v1). Decode rows must name open requests at their current position; the
  // engine advances those requests. Other kinds are driven by the track that serves them (it keeps its own state).
  void run_window(const WindowIn& w, StepOut& out, bool timed = false);
  // Validate row invariants and pre-allocate required KV pages before dispatching stage work.
  void prepare_window(const WindowIn& w, bool timed = false);
  // run_window in two halves (S7: the stages of a pipeline are launched one after the other, then completed): begin_run
  // checks the rows, fills the inputs, calls the tracks' begin_window and launches the graph without waiting; end_run
  // waits for the engine's stream, copies the outputs, advances the committed rows and calls end_window. Graph windows
  // only (a kind a track executes itself goes through run_window).
  struct ReqStateSnap {
    int req = -1;
    int pos = 0;
    int last_eos = -1;
    std::vector<int32_t> hist;
  };

  void stage_run(const WindowIn& w, bool timed = false);
  void launch_staged_run();
  bool s1_logits_deferred(int R) const;
  void materialize_s1_logits(int R);
  void abort_staged_run() noexcept;
  void abort_unstaged_window() noexcept;
  void advance_epoch_to(uint32_t target_ep) noexcept;
  void clear_attached_spec_window() noexcept;
  std::vector<ReqStateSnap> snapshot_window_requests(const WindowIn& w) const;
  void restore_window_requests(const std::vector<ReqStateSnap>& snaps) noexcept;
  void begin_run(const WindowIn& w, bool timed = false);
  void end_run(const WindowIn& w, StepOut& out, bool timed = false);
  int device() const;                           // CUDA runtime index the engine runs on (Config::device)

  std::string load_report() const;
  std::string io_report() const;                // host I/O since load: PLE rows (cache hits, direct reads, time)
  std::vector<std::string> active_lossy_levers() const;  // actual runtime-active lossy levers on this engine instance
  std::vector<LayerTime> layer_times() const;   // mean over the timed steps so far
  std::vector<Counters> counters() const;       // misses per layer since load / reset_counters
  void reset_counters();
  const kern::Registry& registry() const;
  double load_seconds() const;
  uint64_t resident_expert_bytes() const;
  uint64_t ram_expert_bytes() const;
  int timed_steps() const;
  double head_us() const;                       // final HC mix + head + argmax, mean over the timed steps
  double window_gap_us() const;                 // head end -> next window's start on the GPU, mean over timed pairs
  double link_gbs() const;                      // H2D measured at load
  const kern::CardKey& card() const;            // with the HBM bandwidth measured at load
  // Diagnosis: K then V of request slot `req`, positions [0, n), every QSA layer, as fp32 [layer][pos][kv_head][hd]
  // (the values as stored: fp16 KV builds give the rounded values).
  std::vector<float> dump_kv(int req, int n) const;
  // v0.5.0 M6-B: Runtime LoRA adapters (live GPU scale update works even with captured CUDA Graphs).
  bool set_lora_scale(const std::string& name_or_idx, float scale);
  std::vector<lora::AdapterInfo> lora_adapters() const;

  struct Impl;
  Impl& impl();  // engine internals for track code (complete type only inside the engine's translation unit)

 private:
  struct PrepareTag {};
  Engine(const gguf::ModelFiles&, const model::ModelBinding&, const Config&, PrepareTag);
  std::unique_ptr<Impl> impl_;
};

// Kernel-level reference check (vx gpu-kcheck): every weight format present in the file is dequantized on the GPU and
// compared bit for bit with src/quant/dequant.cpp, and the GEMV of sample rows is compared with a double CPU dot.
// Returns the number of failures; prints one line per check.
int kernel_check(const gguf::ModelFiles& mf, const model::ModelBinding& mb, int device, int rows_per_tensor, bool timing = false);

void register_engine_kernels(kern::Registry& reg);
size_t set_weight_cache(bool on);
void selftest_engine_repairs(int device = 0);

// Resolves effective S4 prefill activation precision (`true` = exact FP16 hi+lo, `false` = lossy FP16 hi-only),
// shared by S4 `pf_default_cfg`, VRAM planning (`vram_budget.cpp`), and `SpecEngine::prefix_compat_hash`.
inline bool pf_resolve_hilo(const kern::Selection& sel, int cc_major = 0, int cc_minor = 0,
                            bool throw_on_invalid = false) {
  const auto& opt = sel.opt_in;
  const auto& dis = sel.disable;
  const bool allow_lossy_pf = (sel.mode == kern::Mode::Default && !sel.require_batch_invariance);
  const bool pf_hi_opted =
      allow_lossy_pf &&
      (std::find(opt.begin(), opt.end(), "pf_hi") != opt.end() ||
       std::find(opt.begin(), opt.end(), "pf-hi") != opt.end()) &&
      std::find(dis.begin(), dis.end(), "pf_hi") == dis.end() &&
      std::find(dis.begin(), dis.end(), "pf-hi") == dis.end() &&
      std::find(dis.begin(), dis.end(), "all") == dis.end() &&
      std::find(dis.begin(), dis.end(), "*") == dis.end();
  const bool pf_hi_auto = (cc_major > 0) && kern::pf_hi_auto_default(cc_major, cc_minor, sel);
  const char* env_hi = std::getenv("VX_PF_HI");
  const char* env_hilo = std::getenv("VX_PF_HILO");
  const char* env_hi_def = std::getenv("VX_PF_HI_DEFAULT");
  const bool hi_default_on = (env_hi_def && *env_hi_def && std::atoi(env_hi_def) > 0);
  const bool env_req_hi = (env_hilo && *env_hilo && std::atoi(env_hilo) == 0) ||
                          (env_hi && *env_hi && std::atoi(env_hi) != 0) ||
                          hi_default_on;
  if (env_req_hi && !pf_hi_opted && !pf_hi_auto) {
    if (throw_on_invalid) {
      fail("prefill: VX_PF_HI=1 / VX_PF_HILO=0 / VX_PF_HI_DEFAULT=1 is lossy and requires Default mode (non-reproducible) and --opt-in pf_hi");
    }
    return true;
  }
  if (env_hilo && *env_hilo) return std::atoi(env_hilo) != 0;
  if (env_hi && *env_hi) return std::atoi(env_hi) == 0;
  if (pf_hi_opted || pf_hi_auto) return false;
  return true;
}

// Effective S4 Far-MoE & Dense-R-GEMM environment knobs, shared by prefill/decode execution and L3 compat hashing.
struct PfFarEnvConfig {
  bool hi_default_on = false;
  bool far_default_on = false;
  int lastdead_env = -1;
  int keep = -1;
  int head = -1;
  int keep2 = -1;
  int ix_blocks = -1;
  int topk = -1;
  int topk2 = -1;
  int renorm = 0;
  int near_l28_topk = 0;
};

inline PfFarEnvConfig resolve_pf_far_env() {
  auto env_i = [](const char* k, int def) -> int {
    const char* s = std::getenv(k);
    return (s && *s) ? std::atoi(s) : def;
  };
  PfFarEnvConfig out;
  out.hi_default_on = env_i("VX_PF_HI_DEFAULT", 0) > 0;
  out.far_default_on = env_i("VX_PF_FAR", 0) > 0;
  const char* s_ld = std::getenv("VX_PF_LASTDEAD");
  out.lastdead_env = (s_ld && *s_ld) ? (std::atoi(s_ld) != 0 ? 1 : 0) : -1;
  out.keep = env_i("VX_PF_FAR_KEEP", -1);
  out.head = env_i("VX_PF_FAR_HEAD", -1);
  out.keep2 = env_i("VX_PF_FAR_KEEP2", -1);
  out.ix_blocks = env_i("VX_PF_FAR_IX_BLOCKS", -1);
  out.topk = env_i("VX_PF_FAR_TOPK", -1);
  out.topk2 = env_i("VX_PF_FAR_TOPK2", -1);
  out.renorm = env_i("VX_PF_FAR_RENORM", 0);
  out.near_l28_topk = env_i("VX_PF_NEAR_L28_TOPK", 0);
  return out;
}

inline bool pf_hi_dense64_env_on() {
  const char* v = std::getenv("VX_PF_HI_DENSE64");
  return (!v || !*v) ? true : (std::atoi(v) != 0);
}

inline int pf_r_min_rows_env() {
  const char* e = std::getenv("VX_PF_R_MIN");
  return (e && *e) ? std::max(1, std::atoi(e)) : 17;
}

inline int pf_hc_min_rows_env() {
  const char* s = std::getenv("VX_PF_HC_MIN_R");
  return (s && *s) ? std::max(17, std::atoi(s)) : 513;
}

// Deterministic 64-bit digest of all compute-affecting prefill / Dense-R-GEMM / Far-MoE environment settings.
inline uint64_t pf_compute_env_compat_hash(const kern::Selection& sel,
                                           bool pf_r_gemm_on = false,
                                           int pf_r_max_rows = 0,
                                           bool pf_hi_dense64_on = true,
                                           int cc_major = 0,
                                           int cc_minor = 0) {
  auto env_i = [](const char* k, int def) -> int {
    const char* s = std::getenv(k);
    return (s && *s) ? std::atoi(s) : def;
  };
  uint64_t h = 14695981039346656037ULL;
  auto mix_u64 = [&](uint64_t v) {
    const uint8_t* b = reinterpret_cast<const uint8_t*>(&v);
    for (size_t i = 0; i < sizeof(v); ++i) {
      h ^= static_cast<uint64_t>(b[i]);
      h *= 1099511628211ULL;
    }
  };
  const bool eff_hilo = pf_resolve_hilo(sel, cc_major, cc_minor, /*throw_on_invalid=*/false);
  const PfFarEnvConfig far_cfg = resolve_pf_far_env();
  const uint64_t bits =
      (eff_hilo ? 1ULL : 0ULL) |
      (pf_r_gemm_on ? 2ULL : 0ULL) |
      (pf_hi_dense64_on ? 4ULL : 0ULL) |
      (far_cfg.far_default_on ? 8ULL : 0ULL) |
      (pf_hi_dense64_env_on() ? 16ULL : 0ULL) |
      (far_cfg.hi_default_on ? 32ULL : 0ULL);
  mix_u64(0x5658504643464735ULL);  // "VXPFCFG5" (bumped when Ampere auto-pf_hi joined eff_hilo)
  mix_u64(bits);
  mix_u64(static_cast<uint64_t>(static_cast<int64_t>(pf_r_max_rows)));
  mix_u64(static_cast<uint64_t>(static_cast<int64_t>(pf_r_min_rows_env())));
  mix_u64(static_cast<uint64_t>(static_cast<int64_t>(pf_hc_min_rows_env())));
  mix_u64(static_cast<uint64_t>(static_cast<int64_t>(env_i("VX_DENSE_R_GEMM", -1))));
  mix_u64(static_cast<uint64_t>(static_cast<int64_t>(env_i("VX_PF_F32_TC", 0))));
  mix_u64(static_cast<uint64_t>(static_cast<int64_t>(env_i("VX_S4_MTP_BATCH", 1))));
  mix_u64(static_cast<uint64_t>(static_cast<int64_t>(env_i("VX_PF_GDN_GCH", 128))));
  mix_u64(static_cast<uint64_t>(static_cast<int64_t>(env_i("VX_PF_GCH6", 1))));
  mix_u64(static_cast<uint64_t>(static_cast<int64_t>(env_i("VX_PF_GCH_COMPACT", 1))));
  mix_u64(static_cast<uint64_t>(static_cast<int64_t>(env_i("VX_PF_T64_MOE", 1))));
  mix_u64(static_cast<uint64_t>(static_cast<int64_t>(env_i("VX_PF_AMPERE_T64", 1))));
  mix_u64(static_cast<uint64_t>(static_cast<int64_t>(env_i("VX_PF_CHUNK", 0))));
  mix_u64(static_cast<uint64_t>(static_cast<int64_t>(env_i("VX_AUTO_PF_CHUNK", 1))));
  mix_u64(static_cast<uint64_t>(static_cast<int64_t>(env_i("VX_PF_TPEP_CHUNK", 0))));
  mix_u64(static_cast<uint64_t>(static_cast<int64_t>(env_i("VX_PF_TPEP_SUB", 0))));
  mix_u64(static_cast<uint64_t>(static_cast<int64_t>(env_i("VX_PF_TPEP_SEL_ROWS", 0))));
  mix_u64(static_cast<uint64_t>(static_cast<int64_t>(far_cfg.lastdead_env)));
  mix_u64(static_cast<uint64_t>(static_cast<int64_t>(far_cfg.keep)));
  mix_u64(static_cast<uint64_t>(static_cast<int64_t>(far_cfg.head)));
  mix_u64(static_cast<uint64_t>(static_cast<int64_t>(far_cfg.keep2)));
  mix_u64(static_cast<uint64_t>(static_cast<int64_t>(far_cfg.ix_blocks)));
  mix_u64(static_cast<uint64_t>(static_cast<int64_t>(far_cfg.topk)));
  mix_u64(static_cast<uint64_t>(static_cast<int64_t>(far_cfg.topk2)));
  mix_u64(static_cast<uint64_t>(static_cast<int64_t>(far_cfg.renorm)));
  mix_u64(static_cast<uint64_t>(static_cast<int64_t>(far_cfg.near_l28_topk)));
  return h ? h : 1ULL;
}

}  // namespace vx::gpu
