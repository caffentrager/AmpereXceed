#pragma once
// Start-up planner for multi-card pipelines (a cost model narrows the candidates to 2-3, a short real
// trial picks one, and the choice is fixed while running; split by time, not by VRAM capacity).
// What fits (capacity: dense + KV + fixed parts of each card's stage) and how to split (time) are separate steps: the
// split minimises the modelled decode time of one token over contiguous layer ranges (dynamic programming over the
// layers for a given card order); a stage's expert residency f follows from what its card has left, its misses from the
// hit curve h(f), and they cost link time on that card's own link. Cards may be left out (subsets are candidates).
// The model's constants are [assumptions] until the per-card execution curves (CostRecord) replace them; the trial
// decides, not the model.
#include <cstdint>
#include <functional>
#include <map>
#include <optional>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

#include "gguf/gguf.h"
#include "gpu/engine.h"
#include "core/kv_mode.h"
#include "model/qwen4exp.h"
#include "multi/multi_engine.h"
#include "plan/ledger.h"
#include "probe/probe.h"

namespace vx::spec { struct SpecConfig; }

namespace vx::multi {

struct CardIn {
  int device = 0;
  std::string label;
  uint64_t vram = 0;            // usable budget bytes
  double link_gbs = 6.4;        // solo host -> card H2D bandwidth (GB/s)
  double speed = 1.0;           // dense speed relative to a V100-SXM2 at 1530 MHz (SM clock / HBM ratio)
  int numa_node = -1;
  int upstream_group = -1;      // >= 0 when sharing a PLX switch / PCIe root port / upstream bottleneck
  double upstream_cap_gbs = 0;  // shared H2D cap (GB/s) when multiple stages in upstream_group pull misses
  int arch_cc = 70;             // compute capability major*10 + minor (e.g. 70 = V100, 86 = GA106)
  double vram_bw_gbs = 825.0;   // local VRAM bandwidth (GB/s, ~825 for HBM2 V100, ~360 for GDDR6)
  bool nvlink = false;          // true if active NVLink to peer(s)
  std::string topo_note;        // e.g. "PIX(plx0 cap 6.3 GB/s)", "NVLINK", "+ACS-warn"
  double p2p_bw_gbs = 0.0;      // measured bidirectional P2P bandwidth to peer(s) (GB/s)
  bool integrated = false;      // true if unified/integrated host-device memory (cudaDeviceProp::integrated)
  int socket_id = -1;           // CPU socket/package id >= 0 when known (prevents local host leakage in what-if/sim)
  uint64_t phys_vram = 0;       // physical device VRAM bytes (0 = fall back to vram; governs draft 128K vocab eligibility)
};

struct LayerIn {
  uint64_t dense = 0;          // bytes the GPU reads for this layer per window (attention / GDN, HC, router, shared expert)
  uint64_t experts = 0;        // all routed experts of the layer
  uint64_t blob = 0;           // one expert
  bool qsa = false;
  uint64_t tree_scratch = 0;   // extra S2 scratch for this layer; supplied by its actual allocation plan
  uint64_t dense_sharded = 0;  // portion of `dense` sharded across TP ranks (GDN, QSA, HC, shared expert)
  uint64_t hc_q8_save = 0;     // exact bytes saved if BF16 HC down/up tensors re-quantize to Q8_0 (0 if already quantized)
};

struct SpecStageBytes { uint64_t tree = 0, mtp = 0; };

struct StartupBudgetIn {
  plan::Inputs ledger;
  plan::BranchInputs policy;
  double expert_ram_gb = -1;  // existing per-stage Config/S3 cap, not total process RAM
  uint64_t ple_ram = 0;       // configured direct PLE row cache, once for the model
  bool ple_row_cache = true, expert_ssd_supported = true;
  bool runtime_options_supported = true;
  bool expert_vram_track_override = false;  // existing S3 vram_gb has priority over StageSpec/Config
};

struct PlanIn {
  std::vector<CardIn> cards;
  std::vector<LayerIn> layers;
  uint64_t head_bytes = 0;            // output HC + head (last stage, or sharded across all ranks in True TP)
  uint64_t head_hc_q8_save = 0;       // exact bytes saved if BF16 output HC down/up re-quantizes to Q8_0
  bool has_hc_q8_info = false;        // true when populated from actual GGUF tensor types via plan_input()
  int k_heads = 0, v_heads = 0, q_heads = 0, kv_heads = 0, hc_count = 0, vocab = 0;
  int vd = 0, hd = 0;
  uint64_t ple_bytes = 0;             // PLE projections (the stage with the PLE layer)
  int ple_layer = -1;
  uint64_t kv_per_qsa_layer = 0;      // KV + indexer of one QSA layer for all request slots at the planned context
  uint64_t indexer_ring_per_qsa_layer = 0, ple_history_bytes = 0;
  uint64_t per_card_workspace = 0;  // explicit caller reservation, separate from the original fixed assumption
  std::vector<double> expert_vram_caps_gb;  // one per input card; <0 = original automatic budget
  std::vector<double> expert_ram_caps_gb;   // same input-card indices; explicit caps are not a total-process RAM bound
  std::optional<StartupBudgetIn> startup_budget;
  uint64_t state_per_gdn_layer = 0;   // GDN recurrent state + conv history of one layer for all slots
  uint64_t per_card_fixed = 2'300'000'000ull;  // context + driver + buffers + staging + graphs + margin [assumption, S1 load report]
  // Additional resident S2 bytes, disjoint from per_card_fixed and the base KV/state above. The S2 preparation
  // supplies these values; zero preserves the Decode-only plan. MTP weights, KV and pending rows belong only to
  // the last stage. These are capacity inputs, not an estimate of speculative accepted tokens or throughput.
  uint64_t tree_stage_bytes = 0;     // input, activations and layer-independent frontier on each stage
  uint64_t tree_first_bytes = 0;     // any first-stage-only verification allocation
  uint64_t tree_last_bytes = 0;      // final verification output / sampler allocation
  uint64_t mtp_last_bytes = 0;       // additional last-stage drafter allocations (including its scratch)
  // S2's counting allocator measures whole ranges: padding, largest expert and the last stage's row capacity are
  // not linear in the number of layers. A nonempty table replaces ALL additive S2 fields above (including
  // LayerIn::tree_scratch). Key: CUDA device, inclusive layer begin, exclusive layer end.
  std::map<std::tuple<int, int, int>, SpecStageBytes> spec_stage_bytes;
  // Optional exact S2 sizing callback for TP+EP ranks (avoids using unsharded ep_world=1 spec_stage_bytes on TP-K).
  // Args: (device, card_vram, layer_begin, layer_end, ep_rank, ep_world, is_hybrid) -> SpecStageBytes.
  std::function<SpecStageBytes(int, uint64_t, int, int, int, int, bool)> spec_measure_tp_fn;
  int context = 0, requests = 0, kv_bytes_per_elem = 2;
  std::optional<KvMode> kv_mode;
  int n_used = 10;
  std::vector<std::pair<double, double>> hit;  // h(f)
  // time model: dense = bytes / (dense_gbs x speed) + layer_us [assumption, fits the single-card 32 GB non-miss part
  // ~18 ms]; misses cost their link time x miss_exposure (one SXM2 16 GB card, S3 default, N = 1 [measured]: link pulls +
  // join wait 33.3 ms for 104.8 misses = 0.32 ms each = blob / link: the CPU lane shares the misses but hides none);
  // a hop costs hop_us + rows x 40 KB / hop_gbs [assumption until the pipeline's measured send time]
  double dense_gbs = 420, layer_us = 65, miss_exposure = 1.0, hop_us = 12, hop_gbs = 5.0;
  double host_cpu_bw_gbs = 0.0;
  double ssd_read_gbs = 0.0;
  int host_physical_cores = 0;  // <= 0 defaults to 32 (host-independent synthetic default)
  std::vector<probe::PairTopologyInfo> topo_pairs;
  int rows = 1;
  ParallelMode parallel_mode = ParallelMode::Auto;
  bool prefer_tp_for_dflash2 = false;  // true when standalone DFlash2 / DMTP is active (requires single-card or TP+EP; PP cannot attach)
  uint64_t dflash2_bytes = 0;          // estimated DFlash2 weights + KV + workspace VRAM on draft rank (0 = compute default when prefer_tp_for_dflash2)
  uint64_t dflash2_bytes_128k = 0;        // cached primary DFlash2 VRAM when draft device VRAM > 13.5 GB (cc >= 7, VRAM emb)
  uint64_t dflash2_bytes_128k_low = 0;    // cached primary DFlash2 VRAM when draft device VRAM in [10 GiB, 13.5 GB] (cc >= 7, host emb)
  uint64_t dflash2_bytes_64k = 0;         // cached primary DFlash2 VRAM when draft device VRAM < 10 GiB (cc >= 7, host emb + auto Q4)
  uint64_t dflash2_bytes_128k_noq4 = 0;   // cached primary DFlash2 VRAM on cc < 7 (Pascal, Q4 disabled) for > 13.5 GB
  uint64_t dflash2_bytes_128k_low_noq4 = 0;  // cached primary DFlash2 VRAM on cc < 7 (Pascal) for [10 GiB, 13.5 GB]
  uint64_t dflash2_bytes_64k_noq4 = 0;    // cached primary DFlash2 VRAM on cc < 7 (Pascal, Q4 disabled) for < 10 GiB
  uint64_t dflash2_dev1_phys_vram = 0;    // effective VRAM of explicit dflash2_device when not present in cards
  int dflash2_dev1_cc_major = 0;          // compute capability major of explicit dflash2_device when not in cards
  int dflash2_device = -1;
  std::vector<int> dflash2_devices;       // optional comma-separated VX_DFLASH2_DEVICE pool                // explicit VX_DFLASH2_DEVICE index, or -1 for target_device (terminal rank)
  uint64_t dflash2_bytes2 = 0;            // estimated 2nd DFlash2 engine VRAM on dflash2_device2 (0 = inactive)
  uint64_t dflash2_bytes2_128k = 0;       // cached secondary engine2 VRAM matching primary prefer_128k=true (cc >= 7)
  uint64_t dflash2_bytes2_64k = 0;        // cached secondary engine2 VRAM matching primary prefer_128k=false (cc >= 7)
  uint64_t dflash2_bytes2_128k_noq4 = 0;  // cached secondary engine2 VRAM on cc < 7 (Pascal, Q4 disabled) for >= 10 GiB
  uint64_t dflash2_bytes2_64k_noq4 = 0;   // cached secondary engine2 VRAM on cc < 7 (Pascal, Q4 disabled) for < 10 GiB
  uint64_t dflash2_dev2_phys_vram = 0;    // effective VRAM of explicit dflash2_device2
  int dflash2_dev2_cc_major = 0;          // compute capability major of explicit dflash2_device2 when not in cards
  int dflash2_device2 = -1;               // explicit VX_DFLASH2_DEVICE2 index when active, else -1
};

struct StagePlan {
  int card = 0;               // index into PlanIn::cards
  int layer_begin = 0, layer_end = 0;
  double resident = 0;        // expert residency f
  double hit = 0;             // h(f)
  double dense_ms = 0, miss_ms = 0;
  // the card's ledger (across pipeline stages): fixed parts, dense weights of the stage (+ head on the last), request
  // state (KV of its QSA layers + GDN state of its GDN layers, all slots at the planned context), expert cache = the rest
  uint64_t fixed = 0, dense = 0, state = 0, expert_vram = 0, expert_total = 0;
  uint64_t tree = 0, mtp = 0, workspace = 0;  // disjoint additional capacity before expert cache sizing
};
struct PlanOut {
  std::vector<StagePlan> stages;
  ParallelMode mode = ParallelMode::Pipeline;
  double token_ms = 0;        // modelled decode time of one token (one request)
  bool fits = false;
  std::string why;            // when it does not fit
  std::optional<plan::StartupCandidate> startup;  // calculated whole-budget/property, never actual admission
  std::string describe(const PlanIn& in) const;
};

PlanIn plan_input(const gguf::ModelFiles& mf, const model::ModelBinding& mb, const std::vector<CardIn>& cards, int ctx, int requests,
                  int kv_bytes_per_elem, std::optional<KvMode> kv_mode = std::nullopt);
// Existing host/CLI budgets -> existing classify/evaluate inputs. No subset enumeration or ranking here.
void configure_startup_budget(PlanIn&, const gguf::ModelFiles&, const model::ModelBinding&,
                              const std::map<std::string, std::string>& options, const gpu::Config* base = nullptr);
// The best split over the cards in this order (each card one stage, every card at least one layer; caps at NL stages if K > NL).
PlanOut plan_split(const PlanIn& in, const std::vector<int>& order);
// Replicated-dense + sharded-routed-expert TP+EP plan across `order` over layers [layer_begin, layer_end).
PlanOut plan_tp_ep_range(const PlanIn& in, const std::vector<int>& order, int layer_begin, int layer_end,
                         bool is_first = true, bool is_last = true);
// Replicated-dense + sharded-routed-expert TP+EP plan across `order` (all model layers per card, 1/K experts per card).
PlanOut plan_tp_ep(const PlanIn& in, const std::vector<int>& order);
// Extract disjoint NVLink islands (pairwise >= 50 GB/s bidirectional P2P cliques) from `pool`, sorted by size/VRAM desc.
std::vector<std::vector<int>> find_nvlink_islands(const PlanIn& in, const std::vector<int>& pool);
// Unified clique-aware auto planner comparing Single-Clique TP+EP, Multi-Island Dual-TP+EP, Clique-Aware Hybrid
// (heterogeneous PP prefix + NVLink TP+EP / Dual-TP+EP), and PP over the full `pool`.
PlanOut select_optimal_auto_plan(const PlanIn& in, const std::vector<int>& pool,
                                 bool allow_subset = true, bool allow_auto_tpep = true);
// Select Pipeline vs TpEp: Auto picks TpEp ONLY when K >= 2, min_p2p_bi_gbs >= 50.0 (or homogeneous fast PCIe K in {2,4}), AND full-VRAM residency holds.
ParallelMode select_parallel_mode(const PlanIn& in, const std::vector<int>& order,
                                  double* out_min_p2p_gbs = nullptr, bool* out_tp_ep_fits = nullptr);
// Candidates over card subsets (PCI order kept): the best `keep` by modelled time, the 1-card candidates included.
std::vector<PlanOut> plan_candidates(const PlanIn& in, int keep);
// Automatic stage subset and card order selection over candidate subsets (1-card full-residency, 2-card, ..., N-card).
PlanOut select_auto_stage_plan(const PlanIn& in);
std::vector<int> select_auto_stages(const PlanIn& in);

// The CLI's pipeline options (src/cli/vx_gpu_cmd.cpp --stages ...) -> a pipeline configuration.
// The S2 controller supplies its actual SpecConfig for MTP/Tree auto splitting. This only measures; preparation of
// the selected StageAttachments remains with that controller, before MultiEngine construction.
PipelineConfig pipeline_from_options(const std::map<std::string, std::string>& o, const gpu::Config& base, const gguf::ModelFiles& mf,
                                     const model::ModelBinding& mb, const spec::SpecConfig* spec_cfg = nullptr);

}  // namespace vx::multi
