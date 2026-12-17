#pragma once
// S3 offloading core: per-layer MoE execution, moving VRAM market, timetable scheduler, and CPU worker lane behind six engine hooks.
//
// The engine (4a, S1) keeps the dense path and calls, while capturing a window graph:
//   window_begin(st)            first node: device table patches, victims, the window's tables (scheduler output)
//   attn_begin(l, ...)          start of layer l: predictor 0 (router_l on the attention input) -> prefetch for l
//   ffn_mixed(l, ...)           after hc_mix(hc_ffn_l): mean-gate update of l, predictor 1 (+2) -> prefetch for l+1
//                               (and l+2) on the side stream (link lane, 1 SM, grade 1)
//   plan(l, ...) + pull(l)      after routing: hits (static + moving market + landed prefetch), misses split between
//                               the CPU lane (doorbell) and demand pulls (grade 0, SM pull into victim slots)
//                               -- the engine then runs its expert kernels over cells whose cell_ptr != 0, and the
//                               shared expert --
//   join(l, ...)                exactly-once join barrier, GPU fallback of late chunks, assemble the CPU
//                               cells into dbuf (rank-order combine stays the engine's)
//   layer_end(l, st)           after all expert readers: main/side source completion (also when diag=0)
//   window_tail(st, hdr)        after the last layer: grade-2 refills on the side stream (they overlap the head)
//   window_end(st)              graph end: join the side stream, the report for the host
// and on the host around each step: before_launch(epoch) and after_sync(epoch) (window cog, market moves).
// Modes: Default = CPU lane + fallback + moving market (kernels batch invariant, path-dependent rounding allowed and
// verified per path); Reproducible = fixed split: no CPU lane, no fallback (every miss is a GPU pull; bits do
// not depend on timing or cache state); forced paths for the per-path reference checks.
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include "offload/cpu_lane.h"
#include "offload/fixed_loss_policy.h"
#include "offload/layer_drain_owner.h"
#include "offload/market_dyn.h"
#include "offload/sched.h"
#include "offload/ssd_regime.h"

typedef struct CUstream_st* cudaStream_t;

namespace vx::tier {
class ExpertTier;  // S5 (src/tier/expert_tier.h)
struct GateDev;
struct GatePendingLayer;
}

namespace vx::offload {
namespace loss { struct StagePlanRecord; }  // S1 common F1-A record, consumed by reference

enum class PathForce : uint8_t {
  None = 0,       // scheduler decides
  Gpu = 1,        // every miss pulled by the GPU (S1 path through S3 kernels)
  Cpu = 2,        // every miss on the CPU lane, join waits without deadline
  Fallback = 3,   // every CPU chunk taken by the GPU (the CPU lane skips them): the fallback path alone
  Mix = 4,        // random: CPU delays 0..2x deadline + random forced takes (exactly-once test)
};

enum class PredMode : uint8_t { Off = 0, Plain = 1, MeanGate = 2, Learned = 3 };

// Minimum extra HBM margin (MB) kept free alongside a deferred reserve when s3:grow is enabled (CUDA Graphs allocate within it; unused HBM
// they leave becomes slots after capture)
inline constexpr double kGrowPlaceExtraMb = 1024;

struct StageConfig {
  int n_layers = 48, n_model_layers = 48, n_expert = 512, n_used = 10, d_model = 2560, d_ff = 640, hc = 4;
  int max_rows = 8;
  bool layer_drain = false;  // Ph1 opt-in; S1 binds engine identity, owner lifetime and lane0
  exec::LayerDrainIdentity drain_identity;  // S1: engine/lane/global_layer begin; S3 assigns owner_generation
  uint32_t drain_timeout_ms = 5000;
  bool reproducible = false;
  PathForce force = PathForce::None;
  double force_take_prob = 0;          // Mix: probability that the join takes a chunk regardless
  bool count_sums = false;             // exactly-once counters (assemble increments, host checks)
  bool in_place = false;               // test: every link miss read in place from pinned RAM (the R2 (i) overflow path)
  bool uma_zerocopy = false;           // VX_UMA_ZEROCOPY: unified-memory APU zero-copy mode (mapped pool directly in vram_ptr)
  bool g2_async = false;              // opt-in: non-tier fixed RAM only, refill may land across windows
  // g2_yield: cross-window background refill copies yield before each 64 KB slice while the active layer has demand pulls
  // in flight (at most g2_yield_us per piece): demand first, refills in the link's idle time. Same bytes (timing only).
  bool g2_yield = false;
  double g2_yield_us = 300;
  // g2_dma: execute cross-window background refills on the GPU copy engine (one cudaMemcpyAsync per job from the pinned pool)
  // instead of a single-CTA copy kernel: transfers identical bytes to the same slots with lower launch/copy overhead (timing
  // only). Not with g2_yield (that kernel waits for the window's demand pulls).
  bool g2_dma = false;
  // defer_after: after_sync executes only immediate post-window actions (drains, P1 lease release, disarm, landings,
  // market end + refill launch, the invalid-cell check); the rest (p_use / values, scheduler tables, counters) runs at
  // flush_deferred() (spec engine: right after the next pass 0 is issued, under its GPU time) or at the next before_launch
  // at the latest. Same state at every before_launch: bits unchanged. Off with an S5 tier (its gate check stays at once).
  bool defer_after = false;
  // pre_launch (requires defer_after): run the next window's before_launch, after deferred bookkeeping, on a
  // helper thread while the GPU runs the drafter passes. The caller issues it right after the commit (pre_begin) and joins
  // it before that window's graph (pre_join), with no other stage call in between. The helper first waits for the g2
  // refill in flight, unless the join comes first, so the boundary poll sees the refill state it saw in the serial order.
  // Same calls in the same order on the same state: bits unchanged (reproducible mode has no refills).
  // 2 = the same job on the caller's thread at pre_begin (under the issued pass 0's GPU time; no refill wait, no thread).
  // 3 = the helper thread also executes the completed window's after_sync handed over by a late caller
  // (pre_begin_after: S2 --after-late), then the flush and before_launch, with no refill wait (as 2): the stage's whole
  // host cog runs beside the drafter passes; same calls in the same order on the same state.
  int pre_launch = 0;
  bool host_ts = false;  // report the host parts of before_launch / after_sync at exit (timers run anyway)
  // pull_async: the demand pulls and the expert kernels of the pulled cells run on the stage's pull stream next to the
  // hit cells' kernels (caller: DeviceView::cell_ptr_pull + pull_begin); the join waits for that stream. Same cells, same
  // kernels: bits unchanged. shared_async (callers that support it): the shared expert's gate/up + silu on a side stream
  // from the start of the MoE step, next to the router, the plan and the routed experts.
  bool pull_async = false;
  bool shared_async = false;
  // shared_at: fork point for shared_async - 0 at MoE step start, 1 after router GEMV, 2 after
  // the route + plan (the shared gate/up's GEMV blocks no longer hold the SMs the router / top-k need). Timing only.
  int shared_at = 0;
  bool diag = false;                   // two timestamp kernels per layer (shared expert start, assemble end); costs ~0.2 ms
  bool plan_ts = false;                // k_plan phase stamps (thread 0, 9 globaltimer reads per layer), reported at exit
  bool miss_ranks = false;             // Diagnostic: computed miss cells by rank, miss experts by smallest rank
  // Kernel launch fusion mask (`a6`) around routing, planning, and join. Bit 1: fuse router
  // softmax / top-k and the plan in one launch (k_route_plan: the last row block plans the layer from tables read once;
  // not with an S5 tier or P1, which then keep the two launches); bit 2: join + fallback + assemble in one launch (k_post);
  // bit 4: the window-begin kernel reads the host block's counts in one round trip; bit 8: inside the bit-1 launch, the
  // router top-k with two block barriers (kern::moe_route_row_v2). Same cells, same kernels, same sums: bits unchanged
  // (the CPU lane's area words are read in one round trip instead of three, timing only). 0 = before.
  // Optional `a6` extensions (both off by default): bit 16 = enable the lean route + plan
  // instance also for Tree windows (the prune view on: pruning runs out of line, the pruned rows come from shared memory);
  // bit 32 = the host-mapped copies issue their loads together (the CPU rows' activations in the plan, the CPU results in
  // k_post's assemble: one round trip instead of one per element step). Same decisions, same sums: bits unchanged.
  int a6 = 15;
  std::string win_log;                 // one line per window to this file: rows, cells, misses, cpu items, link pulls
  // sched_log (diagnostic): write packed binary trace records per window and layer -
  // the split table's inputs (chunk / overlap / link EWMAs, prices), the chosen k, GPU stamps (plan end, main-stream and
  // pull-stream ends, join), each CPU item's claim / compute / done times (host clock), the refill batches' copy spans
  // and the window's used experts. Two stamp kernels per layer and per refill batch; timing only, bits unchanged.
  std::string sched_log;
  // Q2 cold-expert skip (lossy): a routed cell whose expert belongs to the
  // cold SSD-only mask and whose rank (0 = largest router weight) is >= q2_rank is skipped without renormalizing
  // remaining weights (matching Strata). The cold set is loaded from q2_mask ("layer expert"
  // lines, GLOBAL model layer numbers), fixed for the run. Live SSD membership is never this mask. -1 = off.
  int q2_rank = -1;
  std::string q2_mask;
  // Q2 live-set skip (lossy, default off): when an S5 SSD tier is active, the
  // SSD gate omits reading SSD-only experts whose routed cells in the layer all have rank >= q2_live, and k_plan
  // skips those cells instead of using a static mask (q2_rank = -1). Because live residency and multi-row routing vary
  // across windows, reproducible mode retains the static mask. -1 = off.
  int q2_live = -1;
  // Fixed-loss provenance and memory-budget contract: S1 supplies verified model/format provenance and actual
  // other-owner memory fields. Single-stage plan SHA is finalized at placement;
  // PP supplies the already finalized common full-model identity.
  loss::PlanIdentity loss_identity;
  loss::DigestFn loss_sha256 = nullptr;
  int global_layer_begin = 0;
  std::string q2_payload_sha256;  // expected FULL-model canonical payload SHA, not the text-file SHA
  std::shared_ptr<const loss::ProtectedMask> protected_parent;  // required for PP, full-model immutable plan
  bool tier_active = false;  // S5 MUST set before constructing the stage; old q2_bits alias no longer compiles
  // tail skip (lossy; Strata 8183c6b6's STRATA_ROUTE_TAIL_SKIP, expert_source.cpp 4854-4876): an
  // expert not in VRAM when the layer plans (not resident, not landed this window) that EVERY row of the window routes at
  // rank >= tail_rank is neither computed nor added (all its cells), no renormalisation. tail_where: 0 = any miss (RAM
  // and SSD, Strata's rule), 1 = RAM misses only (not in the SSD set), 2 = SSD-set misses only (the set: q2_mask). -1 = off.
  int tail_rank = -1;
  int tail_where = 0;
  // tail_mode: 0 static = skip cells of rank >= tail_rank whose expert is outside the
  // initial VRAM placement (fixed mask at load, independent of other rows or live residency: batch-invariant);
  // 1 request = skip experts not currently in VRAM when every row of the same request routes them at rank >=
  // tail_rank; 2 window = Strata's rule (every row of the window, live residency; not batch-invariant, never in
  // reproducible mode)
  int tail_mode = 0;
  int tail_vram = 0;  // 1 = tail_skip also drops VRAM-resident experts when every row routes them at rank >= tail_rank
  // Tail-defer (lossy): cells skipped by the tail-skip rule above (loss::Reason::Tail, the
  // same set) are computed from their layer's input and added to the MoE output tail_defer layers later (the last layer
  // computes its own). Experts computed in the layer anyway (other cells, VRAM) take them along; tail-only experts outside
  // VRAM are copied into defer_slots VRAM slots on the defer stream, yielding to demand pulls (defer_yield_us per 64 KB;
  // beyond the slots: read in place). defer_fetch = 0: tail-only experts keep the skip. 0 = off (bits as the tail skip).
  int tail_defer = 0;
  bool defer_fetch = true;
  int defer_slots = 8;
  double defer_yield_us = 2000;
  // defer_cpu = 1 dispatches deferred tail-only experts outside VRAM to the low-priority CPU lane queue (zero PCIe link bytes): background
  // priority work the workers take only when no area has a unit to claim, at most defer_cpu_max workers at once, one
  // slot per cell (offload/defer_queue.h); a cell not finished by its target layer keeps the skip. defer_inj_src = true:
  // the deferred output enters the streams with its source layer's FFN injection weights (hyper_s += d * inj_s(l), what
  // the source layer's combine would have added); false: inject through the target layer's combine.
  bool defer_cpu = false;
  int defer_cpu_max = 0;  // 0 = half of the lane's workers
  bool defer_inj_src = true;
  // defer_skip = S > tail_rank: tail-only non-VRAM experts whose minimum routed rank is >= S remain skipped,
  // while ranks in [tail_rank, S - 1] are deferred. 0 = off (defer all tail-skipped cells).
  int defer_skip = 0;
  // Late join (lossy): a CPU expert item still unfinished late_us after its
  // layer's join begins is not recomputed by the GPU fallback; instead, the next layer carries its completed CPU output
  // into the residual streams using this layer's injection weights, or drops and cancels it if still incomplete. Only
  // items whose rows all have rank >= late_rank (0 = every item); never in the last layer. Off = bits unchanged.
  bool late_join = false;
  double late_us = 0;
  int late_rank = 0;
  // Dynamic routed-cell pruning candidates, default off; requires explicit named opt-ins in default mode only.
  // K3: speculative depth >= tail_depth, missing expert, rank >= tail_depth_rank; same-request high-rank protection.
  int tail_depth = -1, tail_depth_rank = 5;
  int tail_depth_vram_rank = -1;  // > 0 = K3 depth skip also drops VRAM-resident experts at rank >= tail_depth_vram_rank
  // K2: unique non-Ready experts of one layer/window, by remaining routed-weight sum; -1 off, 0 no misses.
  int union_cap = -1;
  // K1: original-rank prefix reaching normalized routed mass; 0 off, 1 retains all; no renormalisation.
  float mass_k = 0.f;
  // Dynamic routing gate weight threshold (rt_dyn_drop): drop w_k < route_tau * sum(w), top-1 preserved.
  float route_tau = 0.f;
  // Additional opt-in lossy pruning / sparsity levers (no weight renormalization, matching Q2 / tail skip):
  //  P3 per-layer top-k: layer l retains routed cells with rank < layer_topk[l] (empty = off; configured from
  //     calibrated per-layer sensitivity tables)
  //  P2 down sparsity (F32 AVX2 CPU lane): each row skips a 32-neuron group whose own max |h| is below p2_thr.
  //     Weight decoding is shared across non-skipping rows (0 = off; other accumulations and GPU fallback keep it).
  //  P1 leased_resident_v1: a missing expert at rank >= p1_rank is replaced by the best leased Ready expert outside the
  //     row's top-k within p1_delta logits. The snapshot follows victim selection, excludes same-window landings, and
  //     lasts through GPU/side completion. The slot keeps its weight; -1 = off. Non-tier only.
  std::vector<uint8_t> layer_topk;
  float p2_thr = 0.f;
  int p1_rank = -1;
  float p1_delta = 0.f;
  // CPU lane
  CpuLaneConfig cpu;
  bool r4 = false;                     // R4 copies of grid gate/up for the CPU (slower than raw with fp32 activations: off)
  bool r4_iq2s = false;                // R4 also for IQ2_S gate/up (r4=2; slower than raw at T 1 on the int8 path)
  bool dn_cc = false;                  // chunk-contiguous down copies for the CPU lane (HostExpert::down_cc), RAM budget room
  // Chunk geometry (ChunkGeom, s3:nc): chunks per expert. 0 = 64-neuron chunks (ff / 64), -1 = the CPU lane's
  // workers (one wave per item), -2 = 2x workers micro-chunks (straggler-free work stealing), N = N chunks
  int cpu_nc = 0;
  int load_threads = 0;                // 0 = auto (all allowed physical cores within process affinity mask)
  // Pin the host window control thread on its first window to the allowed CPU mask excluding CPU lane workers'
  // physical cores (their SMT siblings included). Timing only.
  bool host_pin = true;
  // market
  double vram_budget_gb = -1;          // expert cache (VRAM); < 0 = what the engine leaves
  uint64_t vram_total_cap_bytes = 0;   // per-stage total VRAM cap (when sharing a device or under VX_SIM_VRAM_GB)
  uint64_t engine_dev_bytes = 0;       // bytes already allocated by this stage's Engine + S2 before S3 placement
  double vram_reserve_gb = 0;          // VRAM left for what other tracks allocate after placement (S4's prefill workspace)
  // Post-placement VRAM left free for a co-resident DFlash2 / DMTP draft engine on this device
  // (independent of S4 prefill reserve; honored even when vram_reserve_gb == 0 or S4 is disabled).
  uint64_t dflash2_reserve_bytes = 0;
  // Extra HBM margin (MB) kept free alongside a deferred reserve for post-placement allocations (CUDA Graph
  // variants, ...): the reserve itself is spent by S4's prefill workspace only (s3:reserve_extra_mb; 0 = the old rule)
  double vram_reserve_extra_mb = 256;
  // Post-capture VRAM pool expansion (s3:grow=M): after all CUDA Graphs are captured, any HBM
  // left beyond the deferred reserve + M MB becomes empty dynamic slots (the sealed plan does not change). Placement then
  // keeps at least kGrowPlaceExtraMb beside a deferred reserve, so graphs never eat into it. -1 = off (default).
  double grow_margin_mb = -1;
  double ram_budget_gb = -1;           // pinned expert pool cap; < 0 = every expert
  // RAM pool placement (s3:pool_node): -2 = first touch only (the workers' node, the process policy); N >= 0 = prefer
  // node N for the pool (mbind before the first touch) and move the pages that still landed elsewhere to N with
  // move_pages (a node-bound migration: it reclaims that node's page cache, never the OOM killer; a page that does not
  // fit stays where it is and is counted). The placement and the lane cores' clocks are recorded either way.
  int pool_node = -2;
  // S5 3-tier expert store (RAM + NVMe SSD beneath the VRAM market). When active, there is no static VRAM zone (every expert has
  // its SSD copy), the RAM pool is the tier's slots (exclusive with VRAM by value) and SSD-only misses are read by
  // the tier's gate before the plan. nullptr = S3 alone (RAM must hold every expert outside VRAM).
  tier::ExpertTier* tier = nullptr;
  const uint32_t* tier_error_device = nullptr;  // S5 gate mapped error word, dispatch reads with system acquire
  // Exclusive VRAM / RAM cache partitioning with an S5 tier (s3:excl; -1 = auto, 0 = inclusive rate-based placement, 1 = on).
  // Under inclusive placement, hot VRAM experts duplicate RAM residents, leaving total unique cached capacity bounded by RAM.
  // Exclusive mode models per-expert eviction probability P(leaves VRAM): 1 inside the victim zone (the cheapest excl_zone * the
  // victims a window pops, per class), 0 in the hot core, so hot-core RAM copies go first; a victim must have its RAM copy
  // (or be worth less than the RAM rent: then it drops to the SSD); a zone expert without one is copied back D2H from its
  // VRAM slot one window ahead (at most excl_wb per window). excl_seed: share of the cheapest VRAM seed that keeps its
  // RAM copy at load (the first windows' victims).
  // Auto mode (-1) enables exclusive partitioning only when combined VRAM + tier RAM capacity covers >= kExclAutoCover
  // of all experts (eliminating nearly all SSD misses without inducing excessive RAM write-back churn when RAM is tight);
  // 1 = always on with a tier, 0 = off.
  int excl = 0;  // off by default; -1 = auto (coverage threshold below)
  int static_excl = -1;  // VX_S3_STATIC_EXCL: -1 = auto (tight-RAM non-tier hosts omit static VRAM seed from RAM pool), 0 = off, 1 = on
  // EffectiveCells gate (s3:gate_elide, default on, tier only): the SSD gate reads only experts with a cell the fixed static
  // policy computes - the bytes of cells P3 / static tail skip are not read (they were, by the conservative gate v1)
  bool gate_elide = false;  // off by default (s3:gate_elide=1)
  // Workspace lending (s3:ws_lend): between prefill runs, S4's idle prefill workspace is lent to the VRAM
  // market (copies of RAM experts only), filled at once from the prefill's routing, dropped when the next run starts.
  // Off by default (s3:ws_lend=1); default mode without an S5 tier only. ws_fill_gb: the fill's bytes per lend, -1 = all
  bool ws_lend = false;
  double ws_fill_gb = -1;
  static constexpr double kExclAutoCover = 0.9;  // Minimum combined (VRAM + RAM) expert coverage fraction for auto exclusive mode
  double excl_zone = 2.0;
  double excl_seed = 0.05;
  int excl_wb = 192;
  // SSD lookahead prefetch (s3:ssd_pf=N; tier only, default off): the FFN-time predictor scores layer l + ssd_pf_d at layer
  // l (prep on the main stream, score + pick on the side stream) and posts up to N SSD-only experts that rank among a
  // row's top ssd_pf_top to the tier's prefetch ring
  int ssd_pf = 0;
  int ssd_pf_d = 1;
  int ssd_pf_top = 12;
  // ssd_pf_pred=plain (default): layer m's router on this layer's FFN input; meangate: the online mean-gate predictor
  // (it learns nothing where the fused HC mix writes no mw - the deployed hc_q8 path)
  bool ssd_pf_plain = true;
  double popularity_window = 0;        // windows the popularity counts cover (0 = from the counts)
  std::string auto_pop_cache_path;     // optional persistent EWMA popularity cache path when no static --popularity file is set
  double p_use_ewma = 1.0 / 32;        // half-life ~22 windows
  int land_rec = 0;                    // K3 G1 recency: experts used in the last N windows valued at >= land_rec_p (0 = off)
  double land_rec_p = 0.25;
  double prior_floor = 0.0;            // > 0 = market value keeps at least prior_floor * p_prior[i]
  bool no_demand_land = false;         // true = demand pulls use staging without evicting VRAM victims; only g2 refills pop victims
  // Recency-biased G2 refill selection (g2_pick=recent): prioritize non-VRAM experts activated within the last g2_recent windows
  // (outside VRAM: the misses the CPU computed or pulled without landing), same rent rule; 0 = by value only
  int g2_recent = 0;
  int victims_extra = 2;               // spare victims per class and window
  // predictor
  PredMode pred = PredMode::Off;          // Off by default unless PCIe link bandwidth makes lookahead prefetch net-positive
  bool pred0 = false;                  // attention-time prediction of the current layer
  // pred_side: score + select of layer l+1 on the side stream (the main stream keeps only the prep copy), victim and
  // landing slots taken with atomics as k_plan does; the copy starts after layer l's demand pulls, inside layer l+1's
  // dense compute window without stalling the main stream.
  bool pred_side = false;
  // pf_slots (used with pred_side): prefetches land in dedicated ring slots per size class and layer parity (carved
  // out of the class arena at load) instead of victims, so a wrong prediction evicts nothing. The target layer's plan
  // resolves each one: landed and used = a hit, whose slot is exchanged with a popped victim (the slot joins the cache, the
  // victim becomes the ring's slot: no copy); still copying and used = joined (the demand pull kernel waits for it instead
  // of copying the expert again); queued or unused = cancelled (an unused copy in flight stops at its next 64 KB piece).
  // Same blobs, same expert kernels: bits as the demand path.
  bool pf_slots = false;
  bool pred_noop = false;             // diagnostic: prep / score / select launch and return at once (nodes stay, work goes)
  std::string learned_file;           // Path to folded ridge-predictor weights file (VXLA0001 binary format)
  // scheduler
  SchedConfig sched;
  int pull_ctas = 0;                   // demand pull CTAs (main stream; 0 = auto from SM count, > 0 = explicit override)
  int fb_ctas = 16;                    // fallback CTAs
  double roofline_floor_ms = 0.0;      // physical lower bound per window (ms) from auto_policy ROOFLINE-AUDIT
  double roofline_vram_ms = 0.0;       // dense + VRAM-hit HBM lower bound per window (ms) for causal 3-tier reporting
  double roofline_dense_ms = 0.0;      // dense-only HBM lower bound per window (ms)
  double roofline_vram_exp_ms = 0.0;   // VRAM-hit expert HBM lower bound per window (ms)
  double roofline_bw_hbm_gbs = 0.0;    // measured HBM bandwidth (GB/s)
  double roofline_bw_cpu_gbs = 0.0;    // measured CPU-lane DRAM bandwidth (GB/s)
  // Lag-0 Shadow Quality Compensation & Safety Guardrails:
  //   shadow_tail (default on, s3:shadow_tail=0 to disable): dynamically recover skipped window-tail cells (tail_mode == 2) in Lag-0 when surplus
  //   RAM (tier == nullptr) and CPU/PCIe link slack exist.
  bool shadow_tail = true;
  double shadow_margin_us = 45.0;
  double shadow_util_cap = 0.65;
};

// Per-layer things the stage needs from the engine's binding (device pointers are the engine's dense arena).
struct LayerBind {
  uint32_t t_gu = 0, t_down = 0;
  bool lane_from_canon = false;
  int64_t slab_gu = 0, slab_down = 0, gu_row = 0, down_row = 0, blob = 0;
  const uint8_t* gate_host = nullptr;  // GGUF tensor data (mmap): expert e at + e * slab
  const uint8_t* up_host = nullptr;
  const uint8_t* down_host = nullptr;
  const uint8_t* router_dev = nullptr; // router weights [n_expert rows x d_model] (device)
  uint32_t router_type = 0;
  int64_t router_row = 0;
  const float* hc_ffn_norm_dev = nullptr;  // [hc * d_model] (device)
};

// Tree windows (S2 request R2): miss-aware pruning of deterministic candidate rows (S2's tree_moe_plan_kernel rule).
// Device pointers, fixed for the engine's life; S2 writes their contents per window before the launch. A row in `order`
// whose new misses (experts neither in VRAM, landed this window nor paid by an earlier kept row) cost more than
// lambda_bytes x gain[row] bytes is dropped with its subtree for the rest of the window: its cells are skipped
// (cell_ptr 0) and their expert outputs are zero. Never list rows of sampled drafts (preserves exact target-distribution verification).
struct TreePrune {
  const int32_t* n = nullptr;            // rows in `order` this window (0 = no pruning); nullptr = off
  const float* lambda_bytes = nullptr;
  const int32_t* order = nullptr;        // [R] candidate rows, priority order
  const float* gain = nullptr;           // [R] expected-token gain per row
  const int32_t* subtree = nullptr;      // [R] subtree size in DFS order: dropping r drops rows [r, r + subtree[r])
  int32_t* pruned = nullptr;             // [R] in / out: 1 = dropped (S2 zeroes it per window)
};

// Engine buffers the hooks read / write (device pointers, sized for the largest bucket).
struct DeviceView {
  const void* hdr = nullptr;           // exec::WindowHeader
  const float* hyper = nullptr;        // [R][hc * d_model] residual streams
  const float* mw = nullptr;           // [R][hc * d_model] HC gate pre-activations of the last hc_mix
  const float* mixed = nullptr;        // [R][d_model] the FFN input after hc_mix(hc_ffn)
  const int32_t* chosen = nullptr;     // [R * n_used] routed experts (rank order)
  const float* wts = nullptr;          // [R * n_used]
  uint64_t* cell_ptr = nullptr;        // [R * n_used] expert blob per cell for the engine's expert kernels (0 = skip)
  uint64_t* cell_ptr_pull = nullptr;   // pull_async: [R * n_used] the demand-pulled cells only (cell_ptr then 0 there); nullptr = off
  float* dbuf = nullptr;               // [R * n_used][d_model] expert outputs (rank order)
  unsigned long long* s1_stats = nullptr;  // the engine's per-layer MoE counters {cells, misses, miss bytes, windows}
  TreePrune prune;                     // Tree windows only (n == nullptr: off)
  int32_t* chosen_w = nullptr;         // P1 cache-aware routing only: writable routed expert indices
  const void* rows = nullptr;          // exec::Row[R]; request/window tail explicitly rejects missing mapping
  const float* rlog = nullptr;         // P1 cache-aware routing only: [R][n_expert] router logits
  const float* inj = nullptr;          // : [R][hc] the FFN injection weights of the last hc_mix(hc_ffn) (the combine's)
  float* hyper_rw = nullptr;           // : the residual streams, writable (the deferred outputs enter them at the join)
};

struct StageReport {
  std::vector<LayerObs> obs;           // last window
  uint64_t windows = 0, cells = 0, misses = 0, cpu_items = 0, link_pulls = 0, pf_issued = 0, pf_hits = 0, fallback_chunks = 0,
           cpu_sums = 0;
  uint64_t pf_joined = 0, pf_promoted = 0, pf_cancelled = 0, pf_late = 0;  // pf_slots: hits still copying at the plan (in
  // pf_hits), slot exchanges, unused prefetches, prefetches of routed experts whose copy had not started (cancelled to the
  // miss path); online precision of the prediction = (pf_hits + pf_late) / pf_issued
  // link timing from the stage's own GPU stamps (no tracer): plan end -> first demand pull block of the layer, over the
  // layers with pulls; plan end of layer m-1 -> first prefetch copy block for layer m, over the layers with copies
  double pull_issue_us = 0, pf_start_us = 0;
  uint64_t pull_layers = 0, pf_layers = 0;
  uint64_t pruned_rows = 0;           // Tree windows: rows the miss-aware pruning dropped (counted at the layer that dropped them)
  uint64_t in_place = 0;               // misses read in place from pinned RAM (no victim and no staging slot left)
  uint64_t q2_skipped = 0;             // cells the Q2 cold-expert skip, the tail skip or P3 left out
  uint64_t p1_swapped = 0;             // P1: cells moved to a resident expert
  uint64_t dyn_depth_skipped = 0, dyn_union_skipped = 0, dyn_mass_skipped = 0;
  // policy_tail is the disjoint tail-family counter bucket, including the three dynamic pruning reasons above.
  // Disjoint per-valid-cell accounting. Bucket padding is not passed to k_plan: unavailable here.
  uint64_t policy_raw = 0, policy_invalid = 0, policy_pruned = 0;
  uint64_t policy_p3 = 0, policy_q2 = 0, policy_tail = 0, policy_effective = 0;
  // diag=1: GPU time per window of the plan kernel, the shared expert (gate/up GEMV + silu, up to the join), the join
  // (its exposed wait), and fallback + assemble (join end to assemble end)
  double plan_us = 0, shared_us = 0, join_us = 0, fb_asm_us = 0, down_us = 0;  // down_us: shared down GEMV + combine
  // plan_ts=1: k_plan's phases summed over layers without [0] / with [1] CPU items (LayerStatDev::ph_ns), and the counts
  double ph_us[2][8] = {};
  uint64_t ph_n[2] = {};
  // miss_ranks=1: computed cells of missed experts by rank (0 = largest router weight), and the missed experts by their
  // smallest computed rank (an expert whose every cell has rank >= n_used - D leaves its layer's join under defer=D)
  uint64_t mr_cells[16] = {}, mr_exp[16] = {};
  // tail-defer: deferred cells, of them computed in their own layer, tail-only experts copied on the defer stream / read
  // in place; summed defer-stream copy time (source layers); diag=1: summed time the main stream waited for the defer stream
  uint64_t def_cells = 0, def_inline = 0, def_copied = 0, def_inplace = 0;
  double def_copy_us = 0, def_wait_us = 0;
  // defer_cpu: cells published to the CPU queue, tail-only cells left skipped (no drained slot), and at the target
  // layer: carried (the CPU result was done) / cancelled (not done: the skip stands)
  uint64_t dq_pub = 0, dq_busy = 0, dq_done = 0, dq_cancel = 0;
  // H7 late join: CPU items left to the next layer, and there their cells carried (done) / dropped (not done)
  uint64_t late_items = 0, late_done = 0, late_drop = 0;
  double rt_us = 0;                    // plan_ts=1 with Fuse bit 1: the planning block's own route part (its start to the plan)
  uint64_t rt_n = 0;
  uint64_t a6_lean_captured = 0, a6_generic_captured = 0;  // Fuse bit 1: route + plan launches captured, by instance
  uint64_t a6_lean_prune_captured = 0;                       // a6 bit 16: of them, the lean instance with the prune view
  // diag=1: the join by the layer's CPU items x link pulls (0 / 1 / 2 / 3+ each): layers, summed wait, summed GPU work
  // between the publication and the join (pull + routed experts + shared gate/up), layers that ran into the deadline
  uint64_t jb_n[4][4] = {}, jb_late[4][4] = {};
  double jb_wait_us[4][4] = {}, jb_ov_us[4][4] = {};
  double wait_us = 0, pull_us = 0, fb_us = 0;  // summed exposed time
  // host time per window on the critical path of a decode step: before_launch (victims, g2, patches), after_sync (market
  // end, p_use, scheduler tables); window_us = begin_window .. end_window as the track sees it (launch + GPU + sync)
  double host_before_us = 0, host_after_us = 0, window_us = 0;
  double host_after_def_us = 0;  // defer_after: the deferred part of after_sync (off the critical path when it overlaps)
  // host parts (gap work): before_launch = refill poll, g2 candidates, victims (market begin_window), patches + ctl;
  // after_sync = drains + P1 + disarm, landings + market end + refill launch, the rest (values, scheduler, counters)
  double hb_us[4] = {}, ha_us[3] = {};
  // pre_launch: helper jobs, joins that waited for the helper, the helper's work and refill wait, the join's wait (exposed)
  uint64_t pre_jobs = 0, pre_late = 0;
  double pre_work_us = 0, pre_refill_us = 0, pre_join_us = 0;
  uint64_t sum_violations = 0;         // exactly-once: cells whose assembled contribution count != 1 (or chunk != 1)
  uint64_t shadow_tail_windows = 0, shadow_upgrade_windows = 0, shadow_gated_45us = 0, shadow_gated_util = 0;
};

class MoeStage {
 public:
  MoeStage(const StageConfig& cfg, std::vector<LayerBind> layers, int device);
  ~MoeStage();
  MoeStage(const MoeStage&) = delete;
  MoeStage& operator=(const MoeStage&) = delete;

  // Load: placement (market seed by popularity, static / dynamic zones, size classes), pinned RAM pool, R4, CPU lane.
  // popularity[l * E + e] = routing counts (any scale); link_gbs = measured H2D.
  void place(const std::vector<double>& popularity, double link_gbs, uint64_t vram_free_bytes);

  // F1-A: prepare actual placement before allocating expert arenas/RAM.
  // The immutable full parent is sealed against this snapshot before load().
  struct PreparedPlacement {
    int device = 0, global_layer_begin = 0, layers = 0, experts = 0;
    uint64_t placement_budget_bytes = 0, workspace_bytes = 0, deferred_reserve_bytes = 0, dflash2_reserve_bytes = 0,
             ram_budget_bytes = 0;
    std::vector<size_t> planned_global_ids;  // entire planned set, original order; before cold seed clearing
    bool operator==(const PreparedPlacement&) const = default;
  };
  void prepare(const std::vector<double>& popularity, double link_gbs, uint64_t vram_free_bytes);
  PreparedPlacement prepared_placement() const;
  void seal(const loss::ProtectedMask& parent, const loss::StagePlanRecord& record);
  void seal_local();  // no fixed policy; legacy full-model identity is otherwise finalized by place()
  void load();
  // Expand dynamic VRAM slots into remaining free HBM once after all CUDA Graphs are captured ("" = off)
  std::string grow_after_capture();
  // Mark co-resident DFlash2/DMTP engine already allocated on this device so grow_after_capture() does not subtract
  // dflash2_reserve_bytes a second time from post-allocation cudaMemGetInfo().
  void note_dflash2_allocated();

  // Load-time admission only, serialized with place/unload by the engine owner.
  // Borrowed immutable masks/identity and device views live with this MoeStage;
  // this is not a GPU completion receipt and does not extend storage lifetime.
  struct FixedLossBinding {
    bool ready = false;
    const loss::PlanIdentity* identity = nullptr;  // actual finalized Impl identity; null when both policies are off
    const loss::Q2Mask* q2_mask = nullptr;
    const loss::ProtectedMask* protected_mask = nullptr;
    loss::Q2View q2_targets{};                     // actual kernel arguments, never live SSD membership
    loss::ProtectedView protected_at_plan{};
    int global_layer_begin = 0, layers = 0, experts = 0;
    int q2_rank = -1, tail_rank = -1, tail_mode = 0, tail_where = 0;
  };
  // ready requires successful place, sealed host masks, matching final identity,
  // global slices/ranks and the stage-owned device allocations used by k_plan.
  // Non-static/any tail remains outside this fixed-mask admission endpoint.
  FixedLossBinding fixed_loss_binding() const;
  // Q2 live set (StageConfig::q2_live): the device rows the S5 gate writes and k_plan reads ([NL][16] words, [NL] epochs);
  // null when off
  struct Q2LiveSet {
    uint32_t* words = nullptr;
    uint32_t* epoch = nullptr;
    int rank = -1;
  };
  Q2LiveSet q2_live_set() const;

  // capture-time hooks (the stream is the engine's, capturing)
  void window_begin(cudaStream_t st);
  void attn_begin(int l, int R, cudaStream_t st, const DeviceView& v);
  void ffn_mixed(int l, int R, cudaStream_t st, const DeviceView& v);
  void plan(int l, int R, cudaStream_t st, const DeviceView& v);  // hits, CPU items (doorbell), demand-pull jobs
  // Fuse bit 1: the router softmax / top-k (the engine's moe_route_kernel code: same bits) and plan(l) in one launch, in
  // place of the caller's route kernel and plan(). False = nothing launched (bit off, an S5 tier gate between the route
  // and the plan, P1): the caller routes and plans as before. dims: the engine's kern::Dims (n_expert, n_used).
  struct RouteArgs {
    const float* logits = nullptr;     // [R][n_expert] router logits
    const float* sh_logit = nullptr;   // [R] shared-expert gate logit
    int32_t* chosen = nullptr;         // = DeviceView::chosen, written by the route
    float* wts = nullptr;              // = DeviceView::wts
    float* sg = nullptr;               // [R] shared-expert gate
    const void* dims = nullptr;
    float* sh_logit_mut = nullptr;     // optional writable sh_logit when shg_w is inlined into k_route_plan
    const uint8_t* shg_w = nullptr;    // optional 1xH shared-gate weight (F32/F16/BF16) inlined into k_route_plan
    int shg_type = 0;                  // ggml type of shg_w
    void* fitq_xq = nullptr;           // optional FitqAct128* [R, H/128] quantized in-kernel from mixed
  };
  bool can_route_plan() const;
  bool route_plan(int l, int R, cudaStream_t st, const DeviceView& v, const RouteArgs& ra);
  void pull(int l, cudaStream_t st);                                // the demand pulls of the plan (grade 0)
  // pull_async: the demand pulls on the pull stream, forked from st after the plan; the caller runs the pulled cells'
  // expert kernels (DeviceView::cell_ptr_pull) on the returned stream, join() makes st wait for it
  cudaStream_t pull_begin(int l, cudaStream_t st);
  bool pull_async() const;
  bool all_vram_static() const;
  const uint64_t* static_vram_ptr_fast() const;
  // Record this stage's dynamic S3 kernel nodes within a captured CUDA Graph for runtime static fast-path toggling (true =
  // some, the caller keeps the graph alive for cudaGraphNodeSetEnabled)
  bool register_graph_nodes(cudaGraph_t g, cudaGraphExec_t ge);
  uint32_t* window_open_dev() const;
  void set_defer_cpu_open(bool on, uint32_t* next_wo = nullptr, bool handoff = false);
  void open_cpu_window();
  void close_cpu_window();
  void async_after_begin(uint32_t done_epoch, double window_us);
  void wait_async_after() const;
  bool shared_async() const;
  int shared_at() const;  // StageConfig::shared_at (the caller's fork point of the shared gate/up)
  void join(int l, int R, cudaStream_t st, const DeviceView& v);
  void shared_begin(int l, cudaStream_t st);           // diag=1 only: timestamp before the engine's shared expert
  void layer_end(int l, cudaStream_t st);              // actual source reader completion; optional diagnostic timestamp
  void window_tail(cudaStream_t st, const void* hdr);  // grade-2 pull, or reservation for an async refill
  void window_end(cudaStream_t st);                    // graph end: join the side stream, write the report

  // host, around one window
  void before_launch(uint32_t epoch, int n_rows);
  void after_sync(uint32_t epoch, double window_us);
  void flush_deferred();               // defer_after: the deferred part of the last after_sync now (no-op otherwise)
  void quiesce_for_unload() noexcept;  // cancel any pending pre-launched window and flush deferred bookkeeping safely
  bool pre_launch() const;             // pre_launch on (StageConfig::pre_launch with defer_after, no S5 tier)
  void pre_begin(uint32_t epoch);      // pre_launch: flush + before_launch(epoch) on the helper thread
  bool pre_after() const;              // pre_launch 3: pre_begin_after takes the finished window's after_sync too
  void pre_begin_after(uint32_t epoch, uint32_t done_epoch, double window_us);  // after_sync(done) + flush + before_launch(epoch)
  void pre_join(uint32_t epoch);       // pre_launch: wait for it (in place of before_launch); rethrows its failure
  void sleep(bool on);                // park the CPU workers (no windows coming)
  void abort_window(cudaStream_t main_st = nullptr, bool victims_untouched = false) noexcept;
  void stop_lane();                    // join ONLY after drain_cpu_after_sync and GPU/IO dependencies drain
  exec::LayerDrainSource layer_drain_source() const;
  exec::LayerSourceEndpoint layer_source_endpoint() const;  // same context and actual alias owner as CPU source
  // Aliasing ownership of the real stage allocation. get() matches Source.context; pinned records/shared area
  // survive the MoeStage handle. This owns storage only, not a GPU/CPU/SSD/PP completion receipt.
  std::shared_ptr<void> layer_drain_lifetime() const;
  exec::LayerDrainIdentity layer_drain_identity() const;  // bind engine/lane/owner_generation before gate-before-pub
  // on_unload: after submissions stop, query the owned side stream with this stage device current.
  exec::DrainState poll_side() const;
  // Caller proves GPU main/side/publishers/consumers stopped; CPU/SSD services remain alive.
  void drain_cpu_after_sync(uint32_t timeout_ms);

  std::string load_report() const;
  std::string status() const;          // scheduler, market, lane, last window
  StageReport report() const;
  void reset_report();
  void set_prefill_window(bool on);
  uint64_t vram_bytes() const;
  SsdRegime regime() const;  // after placement: tier, exclusive placement, the SSD-only share (offload/ssd_regime.h)
  const uint8_t* layer_topk_device() const;  // P3 per-layer top-k on the device (null: off), for the gate's cell policy
  uint64_t ram_bytes() const;
  double pred_win_ms() const;
  uint64_t tier_gate_err_count() const;
  // What the stage placed, for the engine's own placement tables (Engine::Impl d_vram_ptr / d_host_ptr / ram_pool /
  // ram_pool_dev), which S1's built-in Moe step, S2's own windows and S4's prefill read:
  //   vram_ptr [layer][expert] = the expert's VRAM blob, 0 = not in VRAM (device table of the moving market)
  //   host_ptr [layer][expert] = its device-mapped pinned RAM blob, 0 = static zone (no RAM copy; always in VRAM)
  //   pool / pool_dev = the pinned pool (host / device address): layer-major, expert id ascending, the static zone left
  //   out, so a layer's RAM experts are one contiguous range. Owned by the stage (the engine must not free it).
  // The VRAM table changes only in the window-begin kernel of an S3 window (victims leave the table before their slots
  // are overwritten, landings enter): it is stable between windows. hold(true): no victims (no expert leaves VRAM).
  struct Placement {
    uint64_t* vram_ptr = nullptr;
    uint64_t* host_ptr = nullptr;
    void* pool = nullptr;
    uint8_t* pool_dev = nullptr;
    size_t pool_bytes = 0;
    std::vector<const uint8_t*> host_blobs;
  };
  Placement placement() const;
  void hold(bool on);
  // W1 (s3:ws_lend): S4 lends its prefill workspace after a run (regions = its own large allocations, fixed for the
  // engine's life; hints = the prefill's experts by value) and takes it back before a run touches it (S3 drops the
  // copies in slot order and rewrites the device table). Both between windows, outside any hold; no-ops when off.
  bool ws_lend_enabled() const;
  void ws_lend(const std::vector<std::pair<void*, size_t>>& regions, const std::vector<std::pair<int, int>>& hints);
  // v0.5.0 M5: Feed S4 prefill's per-layer expert routing histogram into S3 UseModel & MovingMarket
  // (VX_S3_PF_REUSE=1 default in non-repro mode) so decode starts domain-warm on token 0.
  void warm_from_prefill(const std::vector<uint64_t>& route_counts);
  void ws_set_slot_regions(const std::vector<std::pair<void*, size_t>>& regions, bool allow_open_now);
  uint64_t ws_slot_lent_bytes() const;
  void ws_reclaim();
  void ws_uncarve();
  // Per-path reference checks and the exactly-once test switch paths between runs (graphs keep their shape).
  void set_force(PathForce f, double take_prob = 0);
  // S5: rows of each conversation (request slot) in the next window - the RAM market's conversation weight
  void set_conv_rows(std::vector<std::pair<int, double>> rows);
  // Select scheduler pricing mode for the next window from active request count and process-wide S3 stage count (
  // pipeline stages). One request on one engine = single mode (prices from the window model), else the utilisation
  // controller.
  void set_window_mode(int requests, int engines);
  // S5 intra-layer async gate binding (VX_S5_ASYNC_GATE=1): hands immutable GateDev table pointers to MoeStage so pull_begin
  // can reap SSD ACKs and copy SSD-landed blobs on pull_st while CpuLane + VRAM hits + RAM k_pull run in parallel.
  void set_gate_dev(const tier::GateDev& g);
  bool async_gate_active() const;
  tier::GatePendingLayer* ssd_pend_device() const;

  struct Impl;

 private:
  std::shared_ptr<Impl> impl_;
};

// The S3 stage of this process (engine track, offload/engine_track.cuh), nullptr when the track is off.
MoeStage* current_stage();
// Serialized owner access: bind this engine's stage once; hold/release only that instance.
MoeStage* stage_for_engine(uint64_t engine_id);
// Direct standalone S2 with an S5 tier: publish actual request rows after the previous after_sync, before before_launch.
// The stage owns a copy; engine count comes from the same live registry as the ordinary begin_window hook.
void set_tier_window_for_engine(uint64_t engine_id, const std::vector<std::pair<int, double>>& rows);
// End only this request's short use history after its main/after_sync readers have ended, before slot reuse.
void end_tier_conversation_for_engine(uint64_t engine_id, int conv);
// Direct S2 Moe caller: after routing, before plan, on the actual window stream/rows.
void demand_gate_for_engine(uint64_t engine_id, int local_layer, cudaStream_t st, const DeviceView& view);
// S2 hands its pruning inputs once (its on_load, after S3's placement); the Tree windows' Moe steps use them.
void set_tree_prune(const TreePrune& p);
// S4: while a prefill pass runs on ranges it computed from the placement tables, no expert may leave VRAM. Nested calls
// count; S3 windows between them still run (misses go to staging / in place instead of victims).
void hold_placement(bool on);
// Device memory another track keeps resident for experts the S3 market does not own (S2: the MTP layer's 512 experts),
// for the load report only: it is already outside the free bytes S3 places into when allocated before the engine. Any
// time before the S3 track's place (e.g. before the Engine is constructed).
void note_pinned(uint64_t bytes, const std::string& what);
// Reset process-wide S3 state to clean initial defaults when constructing sequential Engine instances in one process (
// other in one process): the pinned-memory notes and the CPU kernels' option globals (P2 threshold, prefetch rows).
void reset_process_state();
void restore_host_thread_affinity();

}  // namespace vx::offload
