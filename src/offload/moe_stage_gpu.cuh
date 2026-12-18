// S3 offloading core: GPU kernels and MoeStage::Impl (offload/moe_stage.h). Included once by src/gpu/engine.cu after
// src/kern/ops.cuh, so the kernels share the S1 translation unit and its device tables (no relocatable device code).
// Kernels per MoE layer: [attention start] predict(l) -> prefetch on the side stream; [after hc_ffn mix] mean-gate
// update + predict(l+1) -> prefetch; [after routing] plan (+ demand pull); [after the shared expert] join -> fallback
// -> assemble. Window: begin (patches, victims, tables), tail (grade-2 refills on the side stream), end (report).
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstring>
#include <deque>
#include <format>
#include <fstream>
#include <sstream>
#include <random>
#include <thread>
#include <unordered_map>

#if defined(__linux__)
#include <sys/mman.h>
#endif

#include "core/error.h"
#include "core/ggml_types.h"
#include "gpu/arch_policy.cuh"
#include "offload/defer_queue.h"
#include "offload/hobbit.h"
#include "offload/moe_stage.h"
#include "offload/loss_policy.h"
#include "offload/p1_leased_policy.h"
#include "offload/p1_window_lease.h"
#include "offload/shared.h"
#include "platform/platform.h"
#include "quant/dequant.h"
#include "quant/nl3.h"
#include "quant/nl4.h"  // NL3 (formats 51-53) gate / up dequantization in the GPU fallback
#include "kern/expert_lane_layout.h"  // L4 lane-interleaved gate / up layout support in the GPU fallback
#include "kern/fitq_common.cuh"       // FitqAct128 + quant_act128_in_reg for fused k_route_plan x quantization
#include "tier/expert_tier.h"  // S5 prefetch ring layout (s3:ssd_pf)
#include "tier/ssd_gate.cuh"   // S5 intra-layer async gate (VX_S5_ASYNC_GATE=1)

namespace vx::offload {
namespace gpu {

using vx::kern::bf16f;
using vx::kern::sigmoid_f;
using vx::kern::silu_f;

inline constexpr int kMaxLand = 64;     // landings per layer and window (prefetch + demand)
inline constexpr int kMaxCls = 16;      // size classes
inline constexpr int kMaxVic = 512;     // victims per class and window
inline constexpr int kMaxPatch = 8192;  // device-table patches per window (more: the full table is uploaded)
inline constexpr int kMaxG2 = 32;
inline constexpr int kMaxPfJobs = 2 * kMaxPf;
inline constexpr uint32_t kLandSkipped = 0xffffffffu;  // a prefetch the side stream dropped untouched (its layer had planned)
// pf_slots: a prefetch's flag moves 0 (queued) -> kLandCopying (k_pfs_pull took it) -> epoch (landed); the target layer's
// plan moves 0 / kLandCopying -> kLandSkipped (cancelled: the copy does not start or stops) or kLandCopying -> kLandJoined
// (used while copying: the copy finishes, then writes the epoch the demand pull kernel waits for)
inline constexpr uint32_t kLandCopying = 0xfffffffeu;
inline constexpr uint32_t kLandJoined = 0xfffffffdu;
inline constexpr uint32_t kLandFailed = 0xfffffffcu;   // demand SSD pull failed (slot zero-filled: never promote in MovingMarket)
inline constexpr int16_t kPfPromoted = 5;  // LandEntry::kind of a used prefetch whose slot was exchanged with a victim
inline constexpr int16_t kPfKept = 6;      // used, no victim left: read in its slot, not promoted (the slot stays in the ring)
inline constexpr int kMaxRows = 64;      // window rows (Tree windows: up to 40)
inline constexpr int kPredRows = 8;      // rows the predictor scores (the first rows: decode rows, the tree's root side)
inline constexpr int16_t kCellDropped = -2;  // cell_item of a pruned row's cell (assemble writes 0)
inline constexpr int kMaxSsdPf = 16;     // s3:ssd_pf picks per layer

// s3:ssd_pf: the tier's prefetch ring (device-mapped) and its device counter; budget picks per layer, row top
struct SsdPfArgs {
  tier::PfRegion* ring = nullptr;
  uint32_t* seq = nullptr;
  int budget = 0, top = 12;
};
inline constexpr uint8_t kSrcLate = 4;     // H7: choice_item of a CPU item joined one layer later (k_carry_inj)
inline constexpr int16_t kCellDeferGpu = -3; // a deferred tail cell computed on the GPU in its layer (assemble moves it to dc)

struct LandEntry {
  int32_t expert;
  int16_t cls;
  int16_t kind;      // 0 = demand, 1 = predictor 1, 2 = predictor 0, 3 = grade 2 copied, 4 = g2 reservation
  int32_t slot;
  uint32_t flag;     // completed epoch; kind 4 certifies reservation ONLY
  uint64_t ptr;
  int32_t layer;
  int32_t pad;
};
// Switches the host may change between windows (graphs keep their shape; kernels read these at run time).
struct RunFlags {
  int32_t force;     // PathForce
  float take_prob;   // Mix: probability that the join takes a chunk regardless of the CPU
  int32_t count_sums;
  uint32_t seed;
  int32_t in_place;  // test: no victim, no staging - every link miss read in place
  int32_t eff_tail_rank;   // Lag-0 Shadow Tail Recovery: effective window tail_rank (-2 = use D.tail_rank)
  int32_t shadow_upgrade;  // Lag-0 Surplus-Only Dual-Precision Shadow Upgrade active this window (0 or 1)
};
struct PullJob {
  uint64_t src, dst;
  uint32_t bytes;
  int32_t land;      // land entry index of the target layer (-1 none)
  int32_t layer, expert;
};
struct LayerStatDev {
  uint32_t cells, misses, cpu_items, link_pulls, pf_hits, pf_issued, fallback, cpu_sums, pf_bytes_kb, pruned, in_place, q2_skip, p1_swap;
  uint32_t policy_raw, policy_invalid, policy_pruned, policy_p3, policy_q2, policy_tail, policy_effective;
  uint32_t dyn_depth_skip, dyn_union_skip, dyn_mass_skip;
  uint32_t pf_join, pf_promo, pf_cancel, pf_late;  // pf_slots: joined hits, slot exchanges, unused, routed but not started
  unsigned long long t_plan0, t_plan1, t_join0, t_join1, t_pull0, t_pull1, t_fb0, t_fb1;
  unsigned long long t_sh0, t_asm1, t_end;  // diagnostics (diag=1): shared expert start, assemble end, Moe step end
  unsigned long long t_pfc0;                // pf_slots: start of the first prefetch copy for this layer (0 = none)
  unsigned long long t_main1, t_pk1;        // sched_log: main-stream GPU work end, pull-stream end (pulls + pulled cells)
  // plan_ts=1: k_plan's phases (ns): duplicate check, source / gate check, cells + split, area check, miss loop, cell
  // pointers + activations, drain_prepare, publication + stats
  uint32_t ph_ns[8];
  unsigned long long t_rt0;  // plan_ts=1 with Fuse bit 1: start of the row block that planned (its route part = t_plan0 - t_rt0)
};
struct ItemDev {
  int32_t expert;
  int32_t n_rows;
};

// Host -> device control block (pinned), read by the window-begin kernel.
struct HostCtl {
  uint32_t epoch;
  int32_t n_patch;
  int32_t n_g2;
  int32_t n_cls;
  int32_t armed;     // 1 from before_launch to after_sync: a window opened without before_launch (e.g., S4 decode ride)
                     // reads no patches, victims or g2 jobs of an older window
  const uint64_t* p1_ready;  // mapped host snapshot, protected by stage-owned leases until drain
  int32_t n_vic[kMaxCls];
  RunFlags flags;
  SchedParams params;
  PullJob g2[kMaxG2];
  int32_t g2_cls[kMaxG2];
  uint64_t vic_ptr[kMaxCls][kMaxVic];
  int32_t vic_slot[kMaxCls][kMaxVic];
  TablePatch patch[kMaxPatch];
};
// Device -> host report (pinned), written by the window-end kernel.
struct HostRep {
  LayerStatDev st[64];
  LandEntry land[64][kMaxLand];
  int32_t land_n[64];
  LandEntry g2land[kMaxG2];
  int32_t g2_n;
  int32_t vic_top[kMaxCls];
  uint32_t used_bits[64][16];
  uint32_t cnt_bad;      // exactly-once violations found on the device (count_sums)
  LandEntry pfl[64][kMaxPf];  // pf_slots: the window's prefetches per layer
  int32_t pfl_n[64];
  int32_t pfr_slot[kMaxCls * 2 * kMaxPf];  // pf_slots: the ring after the window (the market's pf slots)
  uint32_t mrh[64][32];  // miss_ranks: Dev::mrh of the window
  uint32_t dstat[64][8];               // Dev::dstat of the window
  uint32_t lstat[64][4];               // H7: Dev::lstat of the window
  unsigned long long dtime[64][4];     // Dev::dtime of the window
};

struct Dev {
  LayerSourceWindow* source_window = nullptr;  // actual per-epoch main/side reader receipts
  const uint32_t* tier_error_device = nullptr;
  tier::GatePendingLayer* ssd_pend = nullptr;  // VX_S5_ASYNC_GATE: pending SSD misses posted before k_plan, reaped on pull_st
  int s5_cpu_bonus = 0;                        // VX_S5_CPU_BONUS: extra L1-RAM misses routed to CpuLane per pending SSD read
  LayerDrainRecord* drain_records = nullptr;  // mapped host records, one per local layer
  uint64_t* drain_sequence = nullptr;         // GPU-only monotonic generation, includes CPU0 publications
  exec::LayerDrainIdentity drain_identity;
  int NL, E, n_used, H, HC, ff, NC, MR, IR, n_stage, n_cls;  // MR window rows, IR rows per CPU item, n_stage staging slots
  int q2_rank;                // fixed Q2LossTargets, never live SSD; -1 off
  // Q2 live set (StageConfig::q2_live; -1 off): cells of rank >= q2_live whose expert the S5 gate left unread - its row
  // of SSD-only experts with no computed cell below that rank ([NL][16] words), valid for the window whose epoch the
  // gate stamped in q2_live_epoch[l] (no stamp of this window skips nothing)
  int q2_live = -1;
  const uint32_t* q2_live_words = nullptr;
  const uint32_t* q2_live_epoch = nullptr;
  int plan_ts;                // StageConfig::plan_ts: k_plan phase stamps into LayerStatDev::ph_ns
  int a6;                     // StageConfig::a6 (the kernels read bit 32: batched host-mapped copies)
  int all_vram_static;        // VX_S7_OPT: 100% of stage experts are statically resident in VRAM
  const int* avs_rt;          // Runtime static fast-path device flag (nullptr = stage never switches at runtime)
  uint32_t* mrh;              // miss_ranks: [NL][32] miss cells by rank [0,16), miss experts by smallest rank [16,32); nullptr = off
  // tail-defer (StageConfig::tail_defer): the cells the tail skip leaves out are computed from their layer's input and
  // their contribution is added to the MoE output of layer min(l + tdef, NL - 1) (the last layer computes its own).
  // Ring slot = l % def_nb (def_nb = tdef + 1): a layer's deferred state lives until its target layer's join.
  int tdef;                   // delay in layers, 0 = off (the tail skip itself)
  int tdef_fetch;             // 1 = tail-only experts outside VRAM are copied on the defer stream; 0 = they stay skipped
  int def_nb;
  uint8_t* cell_def;          // [MR * n_used] 1 = this layer's cell is deferred and computed here (its output goes to dc)
  float* xdef;                // [def_nb][MR][H] FFN input rows of the layer, for the defer stream
  float* dw;                  // [def_nb][MR * n_used] router weight of each deferred cell (0 = not deferred)
  float* dc;                  // [def_nb][MR * n_used][H] expert outputs of the deferred cells
  uint64_t* dcell;            // [def_nb][MR * n_used] blob of a cell the defer stream computes (0 = none)
  PullJob* djob;              // [def_nb][n_dslot] copies of tail-only experts into the defer slots
  int32_t* dn;                // [def_nb] copies queued per ring slot
  uint64_t dslot;             // n_dslot defer slots of slot_bytes (VRAM); more tail-only experts are read in place
  int n_dslot;
  // : tdef_inj = 1: the carry adds the deferred outputs into the streams with the source layer's injection weights
  int tdef_inj;
  // Tail-defer rank cap: a tail-only non-VRAM expert whose smallest routed rank is >= tdef_skip remains skipped (0 = off), so the
  // window rule at rank R with tdef_skip S defers the experts of smallest rank R..S-1 and skips those of rank >= S
  int tdef_skip;
  float* inj_save;            // [inb][MR][HC] the FFN injection weights of each source layer (saved by its carry)
  // defer_cpu: the CPU queue (offload/defer_queue.h), dq_ns slots in pinned RAM (device views); nullptr = off
  DqSlot* dq;
  float* dq_x;                // [dq_ns][H] the cell's input row
  const float* dq_res;        // [dq_ns][H] the cell's expert output (valid when done == tag)
  uint32_t* dq_head;          // publications so far (the workers' rescan hint)
  uint32_t* dq_cur;           // device: the slot cursor (tag = cursor + 1)
  int dq_ns;
  int32_t* dq_cell;           // [def_nb][MR * n_used] the queue slot of a CPU-deferred cell, -1 = none
  uint32_t* dq_ctag;          // [def_nb][MR * n_used] its tag
  uint32_t* dstat;            // [NL][8] deferred cells, of them computed in their layer, experts copied, experts read in
                              // place; queue cells published, tail cells left skipped (no drained slot), carried, cancelled
  int inb;                    // ring of inj_save (source layers in flight: delay + 1, H7 2)
  // H7 late join (StageConfig::late_join): items not done late_ns after the join start (rows of rank >= late_rank) are
  // joined at the next layer by k_carry_inj; lstat [NL][4]: items left late, their cells carried / dropped
  int late, late_rank;
  unsigned long long late_ns;
  uint32_t* lstat;
  unsigned long long* dtime;  // [NL][4] defer copy start / end (source layer), carry wait start / end (target layer, diag)
  int tail_rank, tail_where, tail_mode, tail_vram;
  int tail_depth, tail_depth_rank, tail_depth_vram_rank, union_cap;
  int no_demand_land;
  float mass_k;
  float route_tau;
  int global_layer_begin;
  loss::ProtectedView protected_at_plan;  // typed immutable model-global slice
  const uint8_t* topk;        // P3 per-layer top-k cap: [NL] cells of rank >= topk[l] dropped; nullptr = off
  int p1_rank;                // P1 cache-aware routing starting rank; -1 = off
  float p1_delta;             // P1: router-logit margin
  uint64_t* p1_ready;         // [NL * E] Ready snapshot copied at window begin; no same-window landing
  uint32_t* p1_window;        // [epoch, armed], written by window begin (epoch 0 is valid)
  loss::Q2View q2_targets;    // typed immutable model-global slice
  float gbar_alpha;
  int learned;
  int pred_mode;
  RunFlags* flags;       // device copy, refreshed by the window-begin kernel
  uint64_t* vram_ptr;    // [NL * E]
  const uint64_t* host_ptr;  // [NL * E] device-mapped RAM blob, 0 = not in RAM
  const int32_t* cls_of_layer;
  const uint32_t* blob;
  const int64_t* slab_gu;
  const int64_t* gu_row;
  const int64_t* down_row;
  const uint32_t* t_gu;
  const uint32_t* t_down;
  uint64_t* vic_ptr;     // [kMaxCls][kMaxVic]
  int32_t* vic_slot;
  int32_t* vic_top;      // [kMaxCls]
  LandEntry* land;       // [NL][kMaxLand]
  int32_t* land_n;       // [NL]
  SchedParams* params;
  uint32_t* ticket;      // [kAreas][kMaxItems]
  int32_t* pub_items;    // [kAreas][kMaxItems]
  int32_t* pub_n;        // [kAreas]
  ItemDev* items;        // [kAreas][kMaxItems]
  uint8_t* choice_item;  // [kAreas][kMaxItems]
  uint8_t* choice_chunk; // [kAreas][kMaxItems][kMaxChunks]
  int32_t* fb_list;      // [kMaxItems * kMaxChunks]
  int32_t* fb_n;
  double* gpu_partial;   // [kMaxItems][IR][NC][H] (double, as the CPU partials)
  uint8_t* fb_stage;     // [fb_ctas][fb_stage_bytes]
  int64_t fb_stage_bytes;
  int16_t* cell_item;    // [MR * n_used]
  int16_t* cell_krow;
  PullJob* pulls;        // [MR * n_used]
  int32_t* n_pulls;
  uint64_t staging;      // demand pull slots without a victim
  uint64_t slot_bytes;
  PullJob* pf;           // [NL][kMaxPfJobs]
  int32_t* pf_n;         // [NL]
  int32_t* pf_done;      // [NL]
  // pf_slots: per layer the prefetch entries (their own list: the plan's demand landings stay in land) and the list's
  // state (0 open, 1 select writing, 2 closed by the plan first, 3 written); the ring [cls][layer parity][k] of slots a
  // prefetch of slot index k lands in. A ring entry is reused two layers later (same class and parity): the select of layer
  // m runs after the main stream passed layer m - 1's attention, so layer m - 2 has planned (and exchanged its hits).
  int pf_slots;
  int pf_no_promo;       // VX_PF_SLOTS_TRANSIENT: hits stay kPfKept in the transient ring without popping victims
  int pred_noop;         // diagnostic: k_pred_prep / k_pred_score / k_pfs_select return at once
  LandEntry* pfl;        // [NL][kMaxPf]
  int32_t* pfl_n;        // [NL]
  int32_t* pfl_open;     // [NL]
  uint64_t* pfr_ptr;     // [kMaxCls][2][kMaxPf]
  int32_t* pfr_slot;
  int32_t* pf_busy;      // pf_slots: 1 while k_pfs_pull copies (the cross-window refill yields to it as to demand pulls)
  PullJob* g2;           // [kMaxG2]
  int32_t* g2_cls;
  int32_t* g2_n;
  LandEntry* g2land;
  float* gbar;           // [NL][HC * H]
  int32_t* gbar_n;       // [NL]
  float* xpred;          // [2][kPredRows][H], half by target layer parity (pred_side: layer l+1 on the side stream)
  float* score;          // [2][kPredRows][E]
  const uint8_t* const* router;  // [NL] (or learned W')
  const uint32_t* router_type;
  const int64_t* router_row;
  const float* const* hc_norm;   // [NL]
  const float* const* lbias;     // [NL] learned bias or nullptr
  const float* const* lgbar;     // [NL] learned gbar or nullptr
  LayerStatDev* st;      // [NL]
  uint32_t* used_bits;   // [NL][16]
  uint32_t* asm_cnt;     // [NL][MR * n_used] assembled contributions per cell
  uint32_t* exp_cnt;     // [NL][MR * n_used] 1 = the plan sent this cell to the CPU lane
  uint32_t* chunk_cnt;   // [NL][MR * n_used][NC]
  View hv;               // the shared region, device addresses
  const ChunkGeom* geom; // chunk geometry by layer (s3:nc; default 64-neuron chunks)
  // words: [0] k_route_plan's row tickets (the planning block resets it), [1] k_post's join tag of the layer
  // (epoch << 8 | layer + 1, released by the join block), [2] k_post's fallback word (tag << 16, + 1 per fallback block)
  unsigned long long* a6w;
};

__device__ __forceinline__ unsigned long long gtime() {
  unsigned long long t;
  asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
  return t;
}
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 700
__device__ __forceinline__ void __nanosleep(unsigned int) {
  asm volatile("" ::: "memory");
}
#endif
__device__ __forceinline__ uint32_t ld_acq_sys(const uint32_t* p) {
  uint32_t v;
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 700
  asm volatile("ld.acquire.sys.global.u32 %0, [%1];" : "=r"(v) : "l"(p) : "memory");
#else
  asm volatile("ld.volatile.global.u32 %0, [%1];\n\tmembar.sys;" : "=r"(v) : "l"(p) : "memory");
#endif
  return v;
}
__device__ __forceinline__ void st_rel_sys(uint32_t* p, uint32_t v) {
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 700
  asm volatile("st.release.sys.global.u32 [%0], %1;" ::"l"(p), "r"(v) : "memory");
#else
  asm volatile("membar.sys;\n\tst.volatile.global.u32 [%0], %1;" ::"l"(p), "r"(v) : "memory");
#endif
}
__device__ __forceinline__ uint64_t ld_vol64(const uint64_t* p) { return *reinterpret_cast<const volatile uint64_t*>(p); }
__device__ __forceinline__ uint32_t ld_vol(const uint32_t* p) { return *reinterpret_cast<const volatile uint32_t*>(p); }
__device__ __forceinline__ uint32_t hash32(uint32_t x) {
  x ^= x >> 16;
  x *= 0x7feb352dU;
  x ^= x >> 15;
  x *= 0x846ca68bU;
  x ^= x >> 16;
  return x;
}

// ---- window begin: patches, victims, tables, per-window resets (1 block) ---------------------------------------------
// Check whether the runtime static fast path is active (toggled by the host between windows after device sync)
__device__ __forceinline__ bool avs_rt_on(const Dev& D) { return D.avs_rt && *reinterpret_cast<const volatile int*>(D.avs_rt) != 0; }
__global__ void __launch_bounds__(512) k_window_begin(Dev D, const HostCtl* ctl) {
  if (avs_rt_on(D)) return;
  const int t = threadIdx.x;
  const bool armed = ctl->armed != 0;
  if (D.p1_ready) {
    for (int i = t; i < D.NL * D.E; i += blockDim.x) D.p1_ready[i] = armed ? ctl->p1_ready[i] : 0;
    if (t == 0) { D.p1_window[0] = ctl->epoch; D.p1_window[1] = armed ? 1u : 0u; }
  }
  const int np = armed ? ctl->n_patch : 0;
  for (int i = t; i < np; i += blockDim.x) D.vram_ptr[ctl->patch[i].index] = ctl->patch[i].value;
  const uint32_t* ps = reinterpret_cast<const uint32_t*>(&ctl->params);
  uint32_t* pd = reinterpret_cast<uint32_t*>(D.params);
  for (int i = t; i < static_cast<int>(sizeof(SchedParams) / 4); i += blockDim.x) pd[i] = ps[i];
  for (int c = 0; c < ctl->n_cls; ++c) {
    const int n = armed ? ctl->n_vic[c] : 0;
    for (int i = t; i < n; i += blockDim.x) {
      D.vic_ptr[c * kMaxVic + i] = ctl->vic_ptr[c][i];
      D.vic_slot[c * kMaxVic + i] = ctl->vic_slot[c][i];
    }
    if (t == 0) D.vic_top[c] = n;
  }
  const int ng2 = armed ? ctl->n_g2 : 0;
  for (int i = t; i < ng2; i += blockDim.x) {
    D.g2[i] = ctl->g2[i];
    D.g2_cls[i] = ctl->g2_cls[i];
  }
  if (t == 0) {
    *D.g2_n = ng2;
    *D.flags = ctl->flags;
    if (!armed) D.flags->eff_tail_rank = -2;
    *D.n_pulls = 0;
    if (D.ssd_pend) {
      D.ssd_pend->layer = -1;
      D.ssd_pend->n = 0;
      D.ssd_pend->n_err = 0;
      D.ssd_pend->sync_fallback = (ctl->flags.force != 0 || ctl->flags.in_place != 0) ? 1 : 0;
    }
  }
  for (int l = t; l < D.NL; l += blockDim.x) {
    D.land_n[l] = 0;
    D.pf_n[l] = 0;
    D.pf_done[l] = 0;
    if (D.pf_slots) D.pfl_n[l] = 0, D.pfl_open[l] = 0;
    LayerStatDev z{};
    D.st[l] = z;
  }
  for (int i = t; i < D.NL * 16; i += blockDim.x) D.used_bits[i] = 0u;
  if (D.mrh)
    for (int i = t; i < D.NL * 32; i += blockDim.x) D.mrh[i] = 0u;
  if (D.tdef)
    for (int i = t; i < D.NL * 8; i += blockDim.x) {
      D.dstat[i] = 0u;
      if (i < D.NL * 4) D.dtime[i] = 0ull;
    }
  if (D.late)
    for (int i = t; i < D.NL * 4; i += blockDim.x) D.lstat[i] = 0u;
  if (ctl->flags.count_sums) {
    for (int i = t; i < D.NL * D.MR * D.n_used; i += blockDim.x) D.asm_cnt[i] = 0u, D.exp_cnt[i] = 0u;
    for (int i = t; i < D.NL * D.MR * D.n_used * D.NC; i += blockDim.x) D.chunk_cnt[i] = 0u;
  }
}

// Fuse bit 4: the same window begin with the host block's counts (mapped pinned memory, one PCIe round trip each) read by
// different threads at once, and the victims of all classes copied in one pass - k_window_begin read n_vic class by class
// before each class's copy (~2 round trips per class). Same values written.
__global__ void __launch_bounds__(512) k_window_begin2(Dev D, const HostCtl* ctl) {
  if (avs_rt_on(D)) return;
  __shared__ int s_armed, s_np, s_ng2, s_ncls, s_cs, s_nvic[kMaxCls], s_vb[kMaxCls + 1];
  __shared__ uint32_t s_epoch;
  const int t = threadIdx.x;
  if (t == 0) s_armed = ctl->armed;
  if (t == 1) s_np = ctl->n_patch;
  if (t == 2) s_ng2 = ctl->n_g2;
  if (t == 3) s_ncls = ctl->n_cls;
  if (t == 4) s_epoch = ctl->epoch;
  if (t == 5) s_cs = ctl->flags.count_sums;
  if (t >= 32 && t < 32 + kMaxCls) s_nvic[t - 32] = ctl->n_vic[t - 32];
  __syncthreads();
  const bool armed = s_armed != 0;
  if (t == 0) {
    int b = 0;
    for (int c = 0; c < s_ncls; ++c) s_vb[c] = b, b += armed ? s_nvic[c] : 0;
    s_vb[s_ncls] = b;
  }
  if (D.p1_ready) {
    for (int i = t; i < D.NL * D.E; i += blockDim.x) D.p1_ready[i] = armed ? ctl->p1_ready[i] : 0;
    if (t == 0) { D.p1_window[0] = s_epoch; D.p1_window[1] = armed ? 1u : 0u; }
  }
  const int np = armed ? s_np : 0;
  for (int i = t; i < np; i += blockDim.x) D.vram_ptr[ctl->patch[i].index] = ctl->patch[i].value;
  const uint32_t* ps = reinterpret_cast<const uint32_t*>(&ctl->params);
  uint32_t* pd = reinterpret_cast<uint32_t*>(D.params);
  for (int i = t; i < static_cast<int>(sizeof(SchedParams) / 4); i += blockDim.x) pd[i] = ps[i];
  const int ng2 = armed ? s_ng2 : 0;
  for (int i = t; i < ng2; i += blockDim.x) {
    D.g2[i] = ctl->g2[i];
    D.g2_cls[i] = ctl->g2_cls[i];
  }
  if (t == 0) {
    *D.g2_n = ng2;
    *D.flags = ctl->flags;
    if (!armed) D.flags->eff_tail_rank = -2;
    *D.n_pulls = 0;
    if (D.ssd_pend) {
      D.ssd_pend->layer = -1;
      D.ssd_pend->n = 0;
      D.ssd_pend->n_err = 0;
      D.ssd_pend->sync_fallback = (ctl->flags.force != 0 || ctl->flags.in_place != 0) ? 1 : 0;
    }
  }
  for (int l = t; l < D.NL; l += blockDim.x) {
    D.land_n[l] = 0;
    D.pf_n[l] = 0;
    D.pf_done[l] = 0;
    if (D.pf_slots) D.pfl_n[l] = 0, D.pfl_open[l] = 0;
    LayerStatDev z{};
    D.st[l] = z;
  }
  for (int i = t; i < D.NL * 16; i += blockDim.x) D.used_bits[i] = 0u;
  // Reset per-window diagnostic and deferral counters (miss_ranks, dstat + dtime, lstat) when k_window_begin handles resets
  if (D.mrh)
    for (int i = t; i < D.NL * 32; i += blockDim.x) D.mrh[i] = 0u;
  if (D.tdef)
    for (int i = t; i < D.NL * 8; i += blockDim.x) {
      D.dstat[i] = 0u;
      if (i < D.NL * 4) D.dtime[i] = 0ull;
    }
  if (D.late)
    for (int i = t; i < D.NL * 4; i += blockDim.x) D.lstat[i] = 0u;
  if (s_cs) {
    for (int i = t; i < D.NL * D.MR * D.n_used; i += blockDim.x) D.asm_cnt[i] = 0u, D.exp_cnt[i] = 0u;
    for (int i = t; i < D.NL * D.MR * D.n_used * D.NC; i += blockDim.x) D.chunk_cnt[i] = 0u;
  }
  __syncthreads();  // s_vb
  const int nv = s_vb[s_ncls];
  for (int q = t; q < nv; q += blockDim.x) {
    int c = 0;
    while (q >= s_vb[c + 1]) ++c;
    const int i = q - s_vb[c];
    D.vic_ptr[c * kMaxVic + i] = ctl->vic_ptr[c][i];
    D.vic_slot[c * kMaxVic + i] = ctl->vic_slot[c][i];
  }
  for (int c = t; c < s_ncls; c += blockDim.x) D.vic_top[c] = s_vb[c + 1] - s_vb[c];
}

// ---- predictor: x_pred = sum_s gbar_m[s] * norm_m[s] * rms_s(hyper) / HC, plus the mean-gate update of layer lg -------
// Blocks 0..R-1: one row each. Blocks R..R+7: EWMA of sigmoid(mw) (layer lg's FFN gates, mean over the rows).
__global__ void __launch_bounds__(256) k_pred_prep(Dev D, const exec::WindowHeader* hdr, const float* hyper, const float* mw,
                                                   const float* mixed, int lg, int m) {
  __shared__ float sh[32];
  __shared__ float inv[8];
  if (D.pred_noop) return;
  const int R = hdr->n_rows;
  const int H = D.H, HC = D.HC, HCH = H * HC;
  if (static_cast<int>(blockIdx.x) < static_cast<int>(gridDim.x) - 8) {
    const int r = blockIdx.x;
    if (r >= min(R, kPredRows) || m < 0) return;
    const float* hr = hyper + static_cast<int64_t>(r) * HCH;
    float* xp = D.xpred + static_cast<int64_t>(m & 1) * kPredRows * H;
    if (D.pred_mode == static_cast<int>(PredMode::Plain)) {  // (a): router_m on this layer's FFN input
      for (int i = threadIdx.x; i < H; i += blockDim.x) xp[static_cast<int64_t>(r) * H + i] = mixed[static_cast<int64_t>(r) * H + i];
      return;
    }
    for (int s = 0; s < HC; ++s) {
      float ss = 0.f;
      for (int i = threadIdx.x; i < H; i += blockDim.x) ss = fmaf(hr[s * H + i], hr[s * H + i], ss);
      ss = vx::kern::block_sum(ss, sh);
      if (threadIdx.x == 0) inv[s] = 1.f / sqrtf(ss / static_cast<float>(H) + 1e-6f);
    }
    __syncthreads();
    const float* gb = D.learned && D.lgbar[m] ? D.lgbar[m] : D.gbar + static_cast<int64_t>(m) * HCH;
    const bool have = (D.learned && D.lgbar[m]) || D.gbar_n[m] > 0;
    const float* nm = D.hc_norm[m];
    for (int i = threadIdx.x; i < H; i += blockDim.x) {
      float x = 0.f;
      for (int s = 0; s < HC; ++s) x += (have ? gb[s * H + i] : 0.5f) * nm[s * H + i] * hr[s * H + i] * inv[s];
      xp[static_cast<int64_t>(r) * H + i] = x / static_cast<float>(HC);
    }
    return;
  }
  if (lg < 0) return;
  const int b = blockIdx.x - (gridDim.x - 8);
  const float a = D.gbar_n[lg] > 0 ? D.gbar_alpha : 1.f;
  float* g = D.gbar + static_cast<int64_t>(lg) * HCH;
  for (int k = b * blockDim.x + threadIdx.x; k < HCH; k += 8 * blockDim.x) {
    float v = 0.f;
    for (int r = 0; r < R; ++r) v += sigmoid_f(mw[static_cast<int64_t>(r) * HCH + k]);
    v /= static_cast<float>(R > 0 ? R : 1);
    g[k] = (1.f - a) * g[k] + a * v;
  }
}

// scores[r][e] = W_m[e] . x_pred[r] (+ bias): 8 experts per block, one warp each, BF16 / F16 / F32 rows.
__global__ void __launch_bounds__(256) k_pred_score(Dev D, const exec::WindowHeader* hdr, int m) {
  const int R = hdr->n_rows;
  const int w = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const int e = blockIdx.x * 8 + w;
  if (e >= D.E || m < 0 || D.pred_noop) return;
  const uint8_t* row = D.router[m] + static_cast<int64_t>(e) * D.router_row[m];
  const uint32_t ty = D.router_type[m];
  float acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};
  const float* xp = D.xpred + static_cast<int64_t>(m & 1) * kPredRows * D.H;
  float* sc = D.score + static_cast<int64_t>(m & 1) * kPredRows * D.E;
  for (int g = lane; g < D.H / 32; g += 32) {
    float wv[32];
    vx::kern::deq32_rt(static_cast<int>(ty), row, g, wv);
    for (int r = 0; r < R && r < kPredRows; ++r) {
      const float* x = xp + static_cast<int64_t>(r) * D.H + 32 * g;
      float s = 0.f;
#pragma unroll
      for (int k = 0; k < 32; ++k) s = fmaf(wv[k], x[k], s);
      acc[r] += s;
    }
  }
  for (int r = 0; r < R && r < kPredRows; ++r) {
    const float v = vx::kern::group_sum<32>(acc[r]);
    if (lane == 0) sc[static_cast<int64_t>(r) * D.E + e] = v + (D.learned && D.lbias[m] ? D.lbias[m][e] : 0.f);
  }
}

// Choose up to `budget` experts of layer m by score that are not in VRAM, not landing and in RAM; pop a victim of the
// layer's class for each, write the prefetch jobs (side stream) and the landing entries (flag set by the pull).
// atomic_pick (pred_side): this kernel runs on the side stream while the main stream's k_plan of another layer may pop
// victims of the same class and append landings, so both take victims and landing slots with atomics (as k_plan does).
__device__ __forceinline__ int pop_victim_atomic(int* vic_top) {
  int cur = *reinterpret_cast<const volatile int*>(vic_top);
  while (cur > 0) {
    const int prev = atomicCAS(vic_top, cur, cur - 1);
    if (prev == cur) return cur - 1;
    cur = prev;
  }
  return -1;
}

__global__ void __launch_bounds__(512) k_pred_select(Dev D, const exec::WindowHeader* hdr, int m, int which, int lg_done,
                                                     int atomic_pick) {
  __shared__ float bv[16];
  __shared__ int bi[16];
  __shared__ int pick[kMaxPf];
  __shared__ int npick;
  const int e = threadIdx.x, lane = e & 31, w = e >> 5;
  const int R = hdr->n_rows;
  if (lg_done >= 0 && e == 0) D.gbar_n[lg_done] += 1;
  if (m < 0 || m >= D.NL) return;
  const int budget = min(kMaxPf, which == 0 ? static_cast<int>(D.params->pf1[m > 0 ? m - 1 : 0]) : static_cast<int>(D.params->pf0[m]));
  if (budget <= 0) return;
  const float* sc = D.score + static_cast<int64_t>(m & 1) * kPredRows * D.E;
  float s = -INFINITY;
  bool cand = e < D.E;
  if (cand) {
    for (int r = 0; r < min(R, kPredRows); ++r) s = fmaxf(s, sc[static_cast<int64_t>(r) * D.E + e]);
    const int64_t ix = static_cast<int64_t>(m) * D.E + e;
    cand = D.vram_ptr[ix] == 0 && D.host_ptr[ix] != 0;
    if (cand)
      for (int i = 0; i < min(D.land_n[m], kMaxLand); ++i)
        if (D.land[m * kMaxLand + i].expert == e) cand = false;
  }
  if (e == 0) npick = 0;
  for (int k = 0; k < budget; ++k) {
    float v = cand ? s : -INFINITY;
    int id = cand ? e : 0x7fffffff;
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
      const float ov = __shfl_xor_sync(0xffffffffu, v, o);
      const int oi = __shfl_xor_sync(0xffffffffu, id, o);
      if (ov > v || (ov == v && oi < id)) v = ov, id = oi;
    }
    __syncthreads();
    if (lane == 0) bv[w] = v, bi[w] = id;
    __syncthreads();
    if (e == 0) {
      float b = -INFINITY;
      int bidx = 0x7fffffff;
      for (int q = 0; q < 16; ++q)
        if (bv[q] > b || (bv[q] == b && bi[q] < bidx)) b = bv[q], bidx = bi[q];
      if (bidx != 0x7fffffff && b > -INFINITY) pick[npick++] = bidx;
    }
    __syncthreads();
    if (npick > k && pick[k] == e) cand = false;
    if (npick <= k) break;
  }
  if (e != 0) return;
  const int c = D.cls_of_layer[m];
  int issued = 0;
  uint32_t kb = 0;
  for (int k = 0; k < npick; ++k) {
    if (D.pf_n[m] >= kMaxPfJobs) break;
    if (D.land_n[m] >= kMaxLand) break;
    int vidx;
    if (atomic_pick) {
      vidx = pop_victim_atomic(&D.vic_top[c]);
      if (vidx < 0) break;
    } else {
      const int top = D.vic_top[c];
      if (top <= 0) break;
      D.vic_top[c] = top - 1;
      vidx = top - 1;
    }
    const int li = D.land_n[m];
    const int ex = pick[k];
    LandEntry le;
    le.expert = ex;
    le.cls = static_cast<int16_t>(c);
    le.kind = static_cast<int16_t>(which == 0 ? 1 : 2);
    le.slot = D.vic_slot[c * kMaxVic + vidx];
    le.flag = 0u;
    le.ptr = D.vic_ptr[c * kMaxVic + vidx];
    le.layer = m;
    le.pad = 0;
    D.land[m * kMaxLand + li] = le;
    PullJob j;
    j.src = D.host_ptr[static_cast<int64_t>(m) * D.E + ex];
    j.dst = le.ptr;
    j.bytes = D.blob[m];
    j.land = li;
    j.layer = m;
    j.expert = ex;
    const int pn = D.pf_n[m];
    D.pf[m * kMaxPfJobs + pn] = j;
    __threadfence();
    D.land_n[m] = li + 1;
    // Release-store job count after publishing the descriptor acquired by k_pf_pull on the side stream
    st_rel_sys(reinterpret_cast<uint32_t*>(&D.pf_n[m]), static_cast<uint32_t>(pn + 1));
    ++issued;
    kb += D.blob[m] / 1024u;
  }
  D.st[m].pf_issued += static_cast<uint32_t>(issued);
  D.st[m].pf_bytes_kb += kb;
}

// pf_slots: the select of layer m on the pred stream, one warp and no shared memory (so it co-runs with the main stream,
// unlike k_pred_select's block reduction): lane q holds experts q, q + 32, ...; up to `budget` warp arg-max rounds (ties:
// the lower expert id, as k_pred_select) over experts not in VRAM, in RAM and not landing. The picks go into the layer's
// own list with the ring's slots; no victim is taken (k_pfs_pull copies, the plan resolves).
__global__ void __launch_bounds__(32) k_pfs_select(Dev D, const exec::WindowHeader* hdr, int m, int lg_done) {
  constexpr int kPer = 512 / 32;
  const int lane = threadIdx.x;
  if (lg_done >= 0 && lane == 0) D.gbar_n[lg_done] += 1;
  if (m < 0 || m >= D.NL || D.pred_noop) return;
  const int budget = min(kMaxPf, static_cast<int>(D.params->pf1[m > 0 ? m - 1 : 0]));
  if (budget <= 0) return;
  const int R = min(hdr->n_rows, kPredRows);
  const float* sc = D.score + static_cast<int64_t>(m & 1) * kPredRows * D.E;
  float s[kPer];
#pragma unroll
  for (int j = 0; j < kPer; ++j) {
    const int e = lane + 32 * j;
    s[j] = -INFINITY;
    if (e >= D.E) continue;
    const int64_t ix = static_cast<int64_t>(m) * D.E + e;
    bool cand = D.vram_ptr[ix] == 0 && D.host_ptr[ix] != 0;
    for (int i = 0; cand && i < min(D.land_n[m], kMaxLand); ++i) cand = D.land[m * kMaxLand + i].expert != e;
    if (!cand) continue;
    float v = -INFINITY;
    for (int r = 0; r < R; ++r) v = fmaxf(v, sc[static_cast<int64_t>(r) * D.E + e]);
    s[j] = v;
  }
  int pick[kMaxPf];
  int npick = 0;
#pragma unroll
  for (int k = 0; k < kMaxPf; ++k) {
    if (k >= budget) break;
    float v = -INFINITY;
    int id = 0x7fffffff;
#pragma unroll
    for (int j = 0; j < kPer; ++j)
      if (s[j] > v) v = s[j], id = lane + 32 * j;  // ascending j: ties keep the lower id
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
      const float ov = __shfl_xor_sync(0xffffffffu, v, o);
      const int oi = __shfl_xor_sync(0xffffffffu, id, o);
      if (ov > v || (ov == v && oi < id)) v = ov, id = oi;
    }
    if (id == 0x7fffffff || !(v > -INFINITY)) break;
    pick[k] = id;
    npick = k + 1;
#pragma unroll
    for (int j = 0; j < kPer; ++j)
      if (lane + 32 * j == id) s[j] = -INFINITY;
  }
  if (lane != 0) return;
  if (atomicCAS(&D.pfl_open[m], 0, 1) != 0) return;  // the plan closed the list first: a late select issues nothing
  const int c = D.cls_of_layer[m];
  const int base = (c * 2 + (m & 1)) * kMaxPf;
  int issued = 0;
  uint32_t kb = 0;
#pragma unroll
  for (int k = 0; k < kMaxPf; ++k) {
    if (k >= npick) break;
    const uint64_t p = D.pfr_ptr[base + k];
    if (!p) break;  // the class has fewer ring slots
    LandEntry le;
    le.expert = pick[k];
    le.cls = static_cast<int16_t>(c);
    le.kind = 1;
    le.slot = D.pfr_slot[base + k];
    le.flag = 0u;
    le.ptr = p;
    le.layer = m;
    le.pad = k;  // ring index
    D.pfl[m * kMaxPf + issued] = le;
    ++issued;
    kb += D.blob[m] / 1024u;
  }
  D.pfl_n[m] = issued;
  D.st[m].pf_issued += static_cast<uint32_t>(issued);
  D.st[m].pf_bytes_kb += kb;
  __threadfence();
  *reinterpret_cast<volatile int32_t*>(&D.pfl_open[m]) = 3;
}

// Side stream, 1 CTA (1 SM, zero static shared memory so it co-schedules alongside main-stream kernels): copy the
// prefetch jobs of layer m not copied yet, then mark their landing entries complete. A job whose layer has already
// planned is dropped before any byte is written (flag kLandSkipped: the victim keeps its old expert), so a link that
// falls behind catches up instead of stretching the window (the window end waits for the side stream).
__global__ void __launch_bounds__(256) k_pf_pull(Dev D, const exec::WindowHeader* hdr, int m) {
  __shared__ int s_from, s_to;
  if (m < 0 || m >= D.NL) return;
  // one thread reads the job count and shares it: with pred0 the main stream's k_pred_select of the same layer may raise
  // pf_n[m] meanwhile, and per-thread reads would give the threads different trip counts (divergent barriers below)
  if (threadIdx.x == 0) {
    s_from = D.pf_done[m];
    s_to = static_cast<int>(ld_acq_sys(reinterpret_cast<const uint32_t*>(&D.pf_n[m])));  // pairs with k_pred_select (C03)
  }
  __syncthreads();
  const int from = s_from, to = s_to;
  const uint32_t ep = hdr->epoch;
  for (int i = from; i < to; ++i) {
    const PullJob j = D.pf[m * kMaxPfJobs + i];
    const bool late = __syncthreads_or(threadIdx.x == 0 && *reinterpret_cast<const volatile unsigned long long*>(&D.st[m].t_plan0) != 0ull);
    if (late) {
      if (threadIdx.x == 0) *reinterpret_cast<volatile uint32_t*>(&D.land[m * kMaxLand + j.land].flag) = kLandSkipped;
      continue;
    }
    const uint4* s4 = reinterpret_cast<const uint4*>(j.src);
    uint4* d4 = reinterpret_cast<uint4*>(j.dst);
    for (uint32_t k = threadIdx.x; k < j.bytes / 16; k += blockDim.x) d4[k] = __ldcs(s4 + k);
    __threadfence();
    __syncthreads();
    if (threadIdx.x == 0) *reinterpret_cast<volatile uint32_t*>(&D.land[m * kMaxLand + j.land].flag) = ep;
  }
  if (threadIdx.x == 0) D.pf_done[m] = to;
}

// pf_slots: the same 1-CTA side copy over layer m's own list (enqueued after layer m - 1's demand pulls). Each entry is
// taken with a CAS (0 -> copying) so the plan can cancel one that has not started; one in flight checks its flag before
// every 64 KB piece and stops when the plan cancelled it (its ring slot holds no cached expert: partial bytes are
// harmless). A joined entry (the plan uses it) is finished and then gets the epoch the demand pull kernel waits for.
// No shared memory (static or dynamic): a side kernel with even 4 B of it never co-runs with the main stream's kernels
// (allocating even 4 B of shared memory prevents concurrent residency with full-shared-memory main-stream kernels) - thread 0's values are broadcast with __syncthreads_or.
__global__ void __launch_bounds__(256) k_pfs_pull(Dev D, const exec::WindowHeader* hdr, int m) {
  if (m < 0 || m >= D.NL) return;
  const unsigned long long t0 = gtime();
  int n = 0;
  {
    const int n0 = threadIdx.x == 0 && ld_vol(reinterpret_cast<const uint32_t*>(&D.pfl_open[m])) == 3u
                       ? min(*reinterpret_cast<const volatile int32_t*>(&D.pfl_n[m]), kMaxPf) : 0;
    for (int b = 0; b < 4; ++b) n |= (__syncthreads_or(threadIdx.x == 0 && ((n0 >> b) & 1)) ? 1 : 0) << b;
  }
  const uint32_t ep = hdr->epoch;
  constexpr uint32_t kPiece = 64 * 1024 / 16;
  for (int i = 0; i < n; ++i) {
    LandEntry* le = &D.pfl[m * kMaxPf + i];
    const bool go = __syncthreads_or(threadIdx.x == 0 && atomicCAS(&le->flag, 0u, kLandCopying) == 0u) != 0;
    if (!go) continue;  // cancelled before it started (uniform)
    if (threadIdx.x == 0 && !D.st[m].t_pfc0) D.st[m].t_pfc0 = t0;
    const uint8_t* src_b = reinterpret_cast<const uint8_t*>(D.host_ptr[static_cast<int64_t>(m) * D.E + le->expert]);
    uint8_t* dst_b = reinterpret_cast<uint8_t*>(le->ptr);
    const uint4* s4 = reinterpret_cast<const uint4*>(src_b);
    uint4* d4 = reinterpret_cast<uint4*>(dst_b);
    const uint32_t n16 = D.blob[m] / 16;
    if (threadIdx.x == 0) *reinterpret_cast<volatile int32_t*>(D.pf_busy) = 1;
    bool stop = false;
    for (uint32_t p0 = 0; p0 < n16 && !stop; p0 += kPiece) {
      stop = __syncthreads_or(threadIdx.x == 0 && ld_vol(&le->flag) == kLandSkipped);
      if (stop) break;
      const uint32_t pe = min(n16, p0 + kPiece);
      for (uint32_t k = p0 + threadIdx.x; k < pe; k += blockDim.x) d4[k] = __ldcs(s4 + k);
    }
    if (!stop && (D.blob[m] & 15u) != 0u) {
      const uint32_t rem0 = D.blob[m] & ~15u;
      if (rem0 + threadIdx.x < D.blob[m]) dst_b[rem0 + threadIdx.x] = src_b[rem0 + threadIdx.x];
    }
    __threadfence();
    __syncthreads();
    if (threadIdx.x == 0 && !stop) {
      const uint32_t was = atomicCAS(&le->flag, kLandCopying, ep);
      if (was == kLandJoined) atomicExch(&le->flag, ep);
    }
    if (threadIdx.x == 0) *reinterpret_cast<volatile int32_t*>(D.pf_busy) = 0;
  }
}

// ---- SSD prefetch pick (s3:ssd_pf), side stream: one warp, no shared memory (a side kernel with static shared memory
// blocks concurrent SM residency with main-stream kernels). Layer m's experts that are SSD-only now (no VRAM entry, no RAM
// entry) and rank among the `top` best predicted scores of some row, best first, at most `budget`, go to the tier's
// prefetch ring (requests, then the head word after __threadfence_system; the host does not answer). Also the mean-gate
// count of layer lg_done (k_pred_select's job, which does not run on this path).
__global__ void __launch_bounds__(32) k_ssd_pf(Dev D, const exec::WindowHeader* hdr, int m, int lg_done, SsdPfArgs P) {
  constexpr int kPer = 16;  // E <= 512 over 32 lanes
  constexpr unsigned kFull = 0xffffffffu;
  const int lane = threadIdx.x;
  if (lg_done >= 0 && lane == 0) D.gbar_n[lg_done] += 1;
  if (m < 0 || m >= D.NL || !P.ring || !P.seq || P.budget <= 0 || D.E > 32 * kPer) return;
  const int E = D.E, R = min(hdr->n_rows, kPredRows);
  const float* sc = D.score + static_cast<int64_t>(m & 1) * kPredRows * E;
  uint32_t ssd = 0u;  // bit k: expert lane + 32 k is SSD-only now
#pragma unroll
  for (int k = 0; k < kPer; ++k) {
    const int e = lane + 32 * k;
    if (e < E) {
      const int64_t ix = static_cast<int64_t>(m) * E + e;
      if (ld_vol64(&D.vram_ptr[ix]) == 0ull && ld_vol64(&D.host_ptr[ix]) == 0ull) ssd |= 1u << k;
    }
  }
  float best[kPer];
#pragma unroll
  for (int k = 0; k < kPer; ++k) best[k] = -INFINITY;
  const bool any_ssd = __any_sync(kFull, ssd != 0u);
  for (int r = 0; any_ssd && r < R; ++r) {
    float v[kPer];
#pragma unroll
    for (int k = 0; k < kPer; ++k) v[k] = lane + 32 * k < E ? sc[static_cast<int64_t>(r) * E + lane + 32 * k] : -INFINITY;
    uint32_t top = 0u;  // bit k: among the row's `top` best
    for (int t = 0; t < P.top; ++t) {
      float lm = -INFINITY;
      int lk = -1;
#pragma unroll
      for (int k = 0; k < kPer; ++k)
        if (!((top >> k) & 1u) && v[k] > lm) lm = v[k], lk = k;
      float wm = lm;
      int wid = lk >= 0 ? lane + 32 * lk : 0x7fffffff;
#pragma unroll
      for (int o = 16; o > 0; o >>= 1) {
        const float ov = __shfl_xor_sync(kFull, wm, o);
        const int oi = __shfl_xor_sync(kFull, wid, o);
        if (ov > wm || (ov == wm && oi < wid)) wm = ov, wid = oi;
      }
      if (wid == 0x7fffffff) break;
      if (lk >= 0 && wid == lane + 32 * lk) top |= 1u << lk;
    }
#pragma unroll
    for (int k = 0; k < kPer; ++k)
      if (((ssd & top) >> k) & 1u) best[k] = fmaxf(best[k], v[k]);
  }
  uint32_t live = 0u;
#pragma unroll
  for (int k = 0; k < kPer; ++k)
    if (best[k] > -INFINITY) live |= 1u << k;
  const uint32_t s0 = __shfl_sync(kFull, lane == 0 ? *P.seq : 0u, 0);
  const int budget = min(P.budget, kMaxSsdPf);
  int n = 0;
  for (; n < budget; ++n) {
    float lm = -INFINITY;
    int lk = -1;
#pragma unroll
    for (int k = 0; k < kPer; ++k)
      if (((live >> k) & 1u) && best[k] > lm) lm = best[k], lk = k;
    float wm = lm;
    int wid = lk >= 0 ? lane + 32 * lk : 0x7fffffff;
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
      const float ov = __shfl_xor_sync(kFull, wm, o);
      const int oi = __shfl_xor_sync(kFull, wid, o);
      if (ov > wm || (ov == wm && oi < wid)) wm = ov, wid = oi;
    }
    if (wid == 0x7fffffff) break;
    if (lk >= 0 && wid == lane + 32 * lk) live &= ~(1u << lk);
    if (lane == 0) {
      const uint32_t s = s0 + 1u + static_cast<uint32_t>(n);
      tier::GateReq* q = &P.ring->req[s % tier::kPfRing];
      q->layer = m;
      q->expert = wid;
      q->epoch = hdr->epoch;
      __threadfence_system();
      st_rel_sys(&q->seq, s);
    }
  }
  if (lane == 0 && n > 0) {
    *P.seq = s0 + static_cast<uint32_t>(n);
    __threadfence_system();
    st_rel_sys(&P.ring->w.head, s0 + static_cast<uint32_t>(n));
  }
}

__device__ __forceinline__ uint64_t drain_load64(const uint64_t* p) {
  uint64_t v;
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 700
  asm volatile("ld.acquire.sys.global.u64 %0, [%1];" : "=l"(v) : "l"(p) : "memory");
#else
  asm volatile("ld.volatile.global.u64 %0, [%1];\n\tmembar.sys;" : "=l"(v) : "l"(p) : "memory");
#endif
  return v;
}
__device__ __forceinline__ void drain_store64(uint64_t* p, uint64_t v) {
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 700
  asm volatile("st.release.sys.global.u64 [%0], %1;" :: "l"(p), "l"(v) : "memory");
#else
  asm volatile("membar.sys;\n\tst.volatile.global.u64 [%0], %1;" :: "l"(p), "l"(v) : "memory");
#endif
}
__device__ uint64_t drain_prepare(Dev D, uint32_t epoch, int l, uint32_t units) {
  if (!D.drain_records) return 0;
  LayerDrainRecord& r = D.drain_records[l];
  st_rel_sys(&r.ready, 0);
  __threadfence_system();
  auto id = D.drain_identity;
  id.epoch = epoch; id.global_layer += l; id.publication = pub_of(epoch, l);
  id.area_generation = ++*D.drain_sequence;
  r.token.id = id; r.token.area = static_cast<uint32_t>(l % kAreas); r.token.expected_units = units;
  r.close_request = 0; r.claimed = 0; r.retired = 0; r.finished = 0; r.fault = 0; r.completed_generation = 0; r.publisher_fault = 0; r.gpu_read_generation = 0;
  __threadfence_system();
  st_rel_sys(&r.ready, 1);
  return id.area_generation;
}
__device__ void drain_close(Dev D, uint32_t epoch, int l) {
  if (!D.drain_records) return;
  LayerDrainRecord& r = D.drain_records[l];
  if (ld_acq_sys(&r.publisher_fault) || r.token.id.epoch != epoch || r.token.id.publication != pub_of(epoch, l)) return;
  st_rel_sys(&r.close_request, 1);
  if (r.token.expected_units) {
    AreaHdr* h = D.hv.hdr(l % kAreas);
    if (h->prog == r.token.id.publication && h->area_generation == r.token.id.area_generation)
      st_rel_sys(&h->close_request, 1);
  }
}
// These markers run on the same captured main stream AFTER its source readers.
// Host layer_end inserts the side event edge before k_source_layer_done.
__global__ void k_source_window_begin(Dev D, const HostCtl* ctl) {
  if (!D.source_window) return;
  const uint64_t key = ctl->armed ? static_cast<uint64_t>(ctl->epoch) + 1 : 0;
  const bool matching = key && drain_load64(&D.source_window->opened_key) == key;
  drain_store64(&D.source_window->gpu_done_key, 0);
  drain_store64(&D.source_window->device_key, matching ? key : 0);
}
__global__ void k_source_layer_done(Dev D, int l) {
  if (!D.source_window || !D.drain_records) return;
  auto& r = D.drain_records[l];
  const uint64_t key = drain_load64(&D.source_window->device_key);
  if (ld_acq_sys(&r.ready) != 1 || !key || r.token.id.epoch != static_cast<uint32_t>(key - 1) ||
      r.token.id.engine != D.drain_identity.engine || r.token.id.owner_generation != D.drain_identity.owner_generation ||
      r.token.id.lane != D.drain_identity.lane || r.token.id.global_layer != D.drain_identity.global_layer + l ||
      !exec::valid_identity(r.token.id) || ld_acq_sys(&r.publisher_fault)) {
    st_rel_sys(&r.publisher_fault, kDrainBadAccounting);
    return;
  }
  __threadfence_system();
  drain_store64(&r.gpu_read_generation, r.token.id.area_generation);
}
__global__ void k_source_window_done(Dev D) {
  if (!D.source_window) return;
  const uint64_t key = drain_load64(&D.source_window->device_key);
  if (key) {
    __threadfence_system();
    drain_store64(&D.source_window->gpu_done_key, key);
  }
}
// ---- plan (1 block, thread e = expert e) ---------------------------------------------------------------------------
// a6 bit 64 (band-ordered CPU/link miss split): when off, missed experts are ordered 0..511 (band 0 for all).
// When on, missed experts are partitioned into 3 priority bands packed in 10-bit fields of wsum/wsum_ok (0..512 < 1024,
// so warp counts sum in a single 32-bit int without cross-field carry):
//   Band 0 (CPU-first): single-row (n_e == 1) and tail rank (min_rk >= 4) -> fastest T=1 chunk on CPU, smallest weight w
//   Band 1 (CPU-second): single-row (n_e == 1) with mid rank (min_rk in 2..3, not root top-3), or multi-row tail (n_e >= 2, min_rk >= 4)
//   Band 2 (Link-first): top-2 rank on any row (min_rk <= 1), root top-3 (rk0 <= 2), or multi-row with min_rk <= 3 -> exact GPU kernel + VRAM landing
// Both mi and ce use the exact same (Band 0, Band 1, Band 2) sequence order so jl = mi - min(ce, k) is a strict bijection.
__device__ __forceinline__ void plan_miss_split_order(
    bool miss, bool cpu_ok, int n_e, const int16_t* cl_e, int NU, bool band_on, int lane, int w,
    int* wsum, int* wsum_ok, int& mi, int& ce, int& tot_m, int& tot_ok) {
  int band = 0;
  if (band_on && miss && n_e > 0) {
    const int n_chk = min(n_e, kItemRows);
    const int c0 = static_cast<int>(cl_e[0]);
    const int rk0 = (c0 / NU == 0) ? (c0 % NU) : 15;
    int min_rk = c0 % NU;
    for (int i = 1; i < n_chk; ++i) min_rk = min(min_rk, static_cast<int>(cl_e[i]) % NU);
    band = (min_rk <= 1 || rk0 <= 2 || (n_e >= 2 && min_rk <= 3)) ? 2 : ((min_rk <= 3 || n_e >= 2) ? 1 : 0);
  }
  const unsigned lmask = (1u << lane) - 1u;
  const unsigned bm0 = __ballot_sync(0xffffffffu, miss && band == 0);
  const unsigned bm1 = __ballot_sync(0xffffffffu, miss && band == 1);
  const unsigned bm2 = __ballot_sync(0xffffffffu, miss && band == 2);
  const unsigned bok0 = __ballot_sync(0xffffffffu, cpu_ok && band == 0);
  const unsigned bok1 = __ballot_sync(0xffffffffu, cpu_ok && band == 1);
  const unsigned bok2 = __ballot_sync(0xffffffffu, cpu_ok && band == 2);
  if (lane == 0) {
    wsum[w] = __popc(bm0) | (__popc(bm1) << 10) | (__popc(bm2) << 20);
    wsum_ok[w] = __popc(bok0) | (__popc(bok1) << 10) | (__popc(bok2) << 20);
  }
  __syncthreads();
  int pm = 0, pok = 0, tm = 0, tok = 0;
#pragma unroll
  for (int k = 0; k < 16; ++k) {
    const int wm = wsum[k], wok = wsum_ok[k];
    if (k < w) pm += wm, pok += wok;
    tm += wm, tok += wok;
  }
  const int tm0 = tm & 0x3ff, tm1 = (tm >> 10) & 0x3ff, tm2 = tm >> 20;
  const int tok0 = tok & 0x3ff, tok1 = (tok >> 10) & 0x3ff, tok2 = tok >> 20;
  tot_m = tm0 + tm1 + tm2;
  tot_ok = tok0 + tok1 + tok2;
  if (band == 0) {
    mi = (pm & 0x3ff) + __popc(bm0 & lmask);
    ce = (pok & 0x3ff) + __popc(bok0 & lmask);
  } else if (band == 1) {
    mi = tm0 + ((pm >> 10) & 0x3ff) + __popc(bm1 & lmask);
    ce = tok0 + ((pok >> 10) & 0x3ff) + __popc(bok1 & lmask);
  } else {
    mi = tm0 + tm1 + (pm >> 20) + __popc(bm2 & lmask);
    ce = tok0 + tok1 + (pok >> 20) + __popc(bok2 & lmask);
  }
}

__global__ void __launch_bounds__(512) k_plan(Dev D, const exec::WindowHeader* hdr, int l, const int32_t* chosen, const float* wts,
                                              const float* mixed, uint64_t* cell_ptr, unsigned long long* s1_stats, TreePrune tp,
                                              int32_t* chosen_w, const float* rlog, const exec::Row* rows,
                                              uint64_t* cell_ptr_pull) {
  __shared__ int16_t cl[512][kItemRows];  // the first cells of each expert (all of them when it can be a CPU item)
  __shared__ int ncl[512];                // cells of each expert (all rows, dropped rows excluded)
  __shared__ uint64_t s_ptr[512];         // the blob a GPU-path expert's cells read: VRAM hit, victim, staging or in place
  __shared__ int8_t s_cpu[512];           // 1 = a CPU item (its owner thread wrote its cells)
  __shared__ int8_t s_pl[512];            // 1 = demand-pulled into a slot this layer (pull_async: its cells to cell_ptr_pull)
  __shared__ int8_t s_live[512];  // actual Ready residency, independent of tail_where
  __shared__ int s_mass_keep[kMaxRows];
  __shared__ float s_union_score[512];
  __shared__ int8_t s_res[512];           // tail skip: 1 = the expert is in VRAM (resident or landed this window)
  __shared__ loss::Reason s_reason[kMaxRows * 16];  // one numerical decision per active cell, after pruning/P1
  __shared__ int wsum[16], wsum_ok[16];
  __shared__ int s_free[kMaxItems];
  __shared__ int s_nfree, s_k, s_area_ok, s_m, s_pfh, s_inplace, s_stage_used, s_rows_cpu[kMaxRows], s_duplicate, s_source_ready;
  __shared__ int s_ndf;                   // tail-only experts this layer hands to the defer stream
  __shared__ int8_t s_inl[512];           // 1 = the expert's deferred cells are computed in this layer (s_ptr / CPU item)
  __shared__ int8_t s_dsk[512];           // 1 = the expert's tail cells keep the skip (smallest tail rank >= tdef_skip)
  __shared__ unsigned int fetched[16];    // pruning: experts of this layer already paid for (512-bit set)
  __shared__ LandEntry s_pfl[kMaxPf];     // pf_slots: this layer's prefetches (read once the list is closed)
  __shared__ int s_pfn;
  const int e = threadIdx.x, lane = e & 31, w = e >> 5;
  const unsigned long long t0 = gtime();
  const uint32_t ep = hdr->epoch;
  const uint32_t P = pub_of(ep, l);
  unsigned long long plan_phase_ns[9];  // plan_ts: thread 0's phase stamps
  const bool pts = D.plan_ts && e == 0;
  if (pts) plan_phase_ns[0] = t0;
  const int R = hdr->n_rows, NU = D.n_used, C = R * NU, E = D.E, NC = D.geom->n[l];  // this layer's chunks per item
  const int a = l % kAreas;
  int32_t* const prn = tp.n ? tp.pruned : nullptr;
  if (e == 0) {
    s_duplicate = 0;
    if (D.drain_records) {
      LayerDrainRecord& r = D.drain_records[l];
      s_duplicate = duplicate_layer_publication(ld_acq_sys(&r.ready), r.token, ep, D.drain_identity.global_layer + l) ? 1 : 0;
      if (s_duplicate) {
        st_rel_sys(&r.publisher_fault, kDrainDuplicatePublication);
        *D.n_pulls = 0; *D.fb_n = 0; D.pub_n[a] = 0;
      }
    }
  }
  __syncthreads();
  if (s_duplicate) {
    // No second claim/header/source publication. Downstream demand work sees dropped cells;
    // after_sync/poll reports Failed. This erroneous window cannot supply a valid result.
    for (int c = e; c < C; c += blockDim.x) {
      cell_ptr[c] = 0;
      if (cell_ptr_pull) cell_ptr_pull[c] = 0;
      D.cell_item[c] = kCellDropped;
      if (D.tdef) {
        const int64_t q = static_cast<int64_t>(l % D.def_nb) * D.MR * D.n_used + c;
        D.dw[q] = 0.f, D.dcell[q] = 0ull, D.cell_def[c] = 0;
        if (D.dq) D.dq_cell[q] = -1;
      }
    }
    if (D.tdef && e == 0) D.dn[l % D.def_nb] = 0;
    return;
  }
  if (e < kMaxRows) s_rows_cpu[e] = 0;
  if (e < 16) fetched[e] = 0u;
  if (e == 0) s_pfh = 0, s_inplace = 0, s_stage_used = 0, s_ndf = 0;
  if (e == 0) {
    s_pfn = 0;
    if (D.pf_slots) {  // close the layer's prefetch list: a select that has not started issues nothing, one writing finishes
      const int was = atomicCAS(&D.pfl_open[l], 0, 2);
      if (was == 1)
        while (ld_vol(reinterpret_cast<const uint32_t*>(&D.pfl_open[l])) != 3u) __nanosleep(200);
      if (was != 0) {
        __threadfence();
        const volatile LandEntry* src = D.pfl + l * kMaxPf;
        s_pfn = min(*reinterpret_cast<const volatile int32_t*>(&D.pfl_n[l]), kMaxPf);
        for (int i = 0; i < s_pfn; ++i) {
          s_pfl[i].expert = src[i].expert, s_pfl[i].cls = src[i].cls, s_pfl[i].slot = src[i].slot;
          s_pfl[i].ptr = src[i].ptr, s_pfl[i].pad = src[i].pad;
        }
      }
    }
  }
  s_cpu[e] = 0;
  s_pl[e] = 0;
  __syncthreads();
  // ---- Tree windows: miss-aware pruning (S2 request R2; the rule and order of S2's tree_moe_plan_kernel, with "paid"
  // also covering this window's landings). One thread, rows in priority order; a dropped row stays dropped. ----
  if (e == 0 && prn && *tp.n > 0) {
    const int pn = *tp.n;
    const float lam = *tp.lambda_bytes;
    auto pay = [&](int ex) { if (ex >= 0 && ex < E) fetched[ex >> 5] |= 1u << (ex & 31); };
    auto paid = [&](int ex) -> bool {
      if (ex < 0 || ex >= E) return true;  // diagnosed below, never index with an active sentinel
      if ((fetched[ex >> 5] >> (ex & 31)) & 1u) return true;
      if (D.vram_ptr[static_cast<int64_t>(l) * E + ex]) return true;
      for (int i = 0; i < min(D.land_n[l], kMaxLand); ++i)
        if (D.land[l * kMaxLand + i].expert == ex && ld_vol(&D.land[l * kMaxLand + i].flag) == ep) return true;
      return false;
    };
    for (int r = 0; r < R; ++r) {  // rows outside the order (root, certain rows, sampled drafts) pay first
      bool listed = false;
      for (int q = 0; q < pn; ++q) listed |= tp.order[q] == r;
      if (listed || prn[r]) continue;
      for (int k = 0; k < NU; ++k) pay(chosen[r * NU + k]);
    }
    uint32_t dropped = 0;
    for (int q = 0; q < pn; ++q) {
      const int r = tp.order[q];
      if (r < 0 || r >= R || prn[r]) continue;
      float bytes = 0.f;
      for (int k = 0; k < NU; ++k) {
        const int ex = chosen[r * NU + k];
        bool dup = false;
        for (int k2 = 0; k2 < k; ++k2) dup |= chosen[r * NU + k2] == ex;
        if (!dup && !paid(ex)) bytes += static_cast<float>(D.blob[l]);
      }
      if (bytes > lam * tp.gain[r]) {
        for (int r2 = r; r2 < r + tp.subtree[r] && r2 < R; ++r2) {
          dropped += prn[r2] ? 0u : 1u;
          prn[r2] = 1;
        }
      } else {
        for (int k = 0; k < NU; ++k) pay(chosen[r * NU + k]);
      }
    }
    D.st[l].pruned += dropped;
  }
  __syncthreads();
  if (pts) plan_phase_ns[1] = gtime();
  // A failed gate or a window that did not open its source owner cannot dispatch
  // a host pointer. Keep the existing Invalid/CPU0/dropped-cell error accounting.
  if (e == 0) {
    const bool opened = !D.source_window || drain_load64(&D.source_window->device_key) == static_cast<uint64_t>(ep) + 1;
    const bool gate_ok = (!D.tier_error_device || ld_acq_sys(D.tier_error_device) == 0) &&
                         (!D.ssd_pend || D.ssd_pend->layer != l || D.ssd_pend->n_err == 0);
    s_source_ready = opened && gate_ok ? 1 : 0;
  }
  __syncthreads();
  if (pts) plan_phase_ns[2] = gtime();
  // P1 uses only this window's leased Ready snapshot. An unarmed/stale window is reported through the existing
  // invalid-cell path, not silently given a different numerical policy or an old snapshot.
  const bool p1_ready = D.p1_rank < 0 || (D.p1_window && D.p1_window[1] && D.p1_window[0] == ep);
  if (D.p1_rank >= 0 && p1_ready && chosen_w && rlog && e < R && !(prn && prn[e])) {
    const float* lg = rlog + static_cast<int64_t>(e) * E;
    int32_t* ch = chosen_w + e * NU;
    const uint32_t nsw = p1_replace_leased_row(ch, NU, E, lg, D.p1_rank, D.p1_delta,
                                              D.p1_ready + static_cast<int64_t>(l) * E);
    if (nsw) atomicAdd(&D.st[l].p1_swap, nsw);
  }
  __syncthreads();
  // Dynamic candidates keep their distinct ready-view semantics. No tier combination is enabled here.
  // Static any does not read live residency; P1 keeps the original slot ranks and weights.
  if (D.mass_k > 0.f && e < R) s_mass_keep[e] = loss_policy::mass_keep(wts + e * NU, NU, D.mass_k);
  const int eff_tr = (!(D.all_vram_static || avs_rt_on(D)) && D.tail_mode == 2 && D.flags && D.flags->eff_tail_rank >= -1)
                         ? D.flags->eff_tail_rank
                         : D.tail_rank;
  if ((eff_tr >= 0 && D.tail_mode != 0) || D.tail_depth >= 0 || D.union_cap >= 0) {
    bool in = (e < E) && (D.vram_ptr[static_cast<int64_t>(l) * E + e] != 0);
    if (e < E) {
      for (int i = 0; !in && i < min(D.land_n[l], kMaxLand); ++i)
        in = D.land[l * kMaxLand + i].expert == e && ld_vol(&D.land[l * kMaxLand + i].flag) == ep;
    }
    s_live[e] = in ? 1 : 0;
    if (e < E && !in && D.tail_where != 0) {
      const bool fixed_target = loss::contains(D.q2_targets, D.global_layer_begin + l, e);
      in = D.tail_where == 1 ? fixed_target : !fixed_target;
    }
    s_res[e] = in ? 1 : 0;
  }
  __syncthreads();
  for (int c = e; c < C; c += blockDim.x) {
    const int ex = chosen[c], r = c / NU, rank = c % NU;
    auto why = !s_source_ready || (!p1_ready && !(prn && prn[r])) ? loss::Reason::Invalid :
        loss::decide_static(true, prn && prn[r], D.global_layer_begin + l, ex, rank, E,
        D.topk ? D.topk[l] : -1, D.q2_rank, D.tail_mode == 0 ? D.tail_rank : -1,
        D.q2_targets, D.protected_at_plan);
    if (why == loss::Reason::Compute && D.q2_live >= 0 && D.q2_live_epoch[l] == ep &&
        ((D.q2_live_words[l * ((E + 31) / 32) + ex / 32] >> (ex % 32)) & 1u))
      why = loss::Reason::Q2;  // Q2 live set: the gate did not read this SSD-only expert (no computed cell below q2_live)
    if (why == loss::Reason::Compute && eff_tr >= 0 && D.tail_mode != 0 && rank >= eff_tr) {
      bool skip = D.tail_vram > 0 ? true : !s_res[ex];
      const int request = rows[r].req;  // host hook rejects a missing mapping
      for (int c2 = 0; skip && c2 < C; ++c2) {
        const int r2 = c2 / NU;
        if (chosen[c2] != ex || (prn && prn[r2]) || c2 % NU >= eff_tr) continue;
        if (D.tail_mode == 2 || rows[r2].req == request) skip = false;
      }
      if (skip) why = loss::Reason::Tail;
    }
    if (why == loss::Reason::Compute && D.tail_depth >= 0) {
      const int d_rank = s_live[ex] != 0 ? D.tail_depth_vram_rank : D.tail_depth_rank;
      if (d_rank > 0 && loss_policy::depth_drop(rows, R, NU, chosen, prn, c, false, D.tail_depth, d_rank))
        why = loss::Reason::Depth;
    }
    if (why == loss::Reason::Compute && D.mass_k > 0.f && rank >= s_mass_keep[r]) why = loss::Reason::Mass;
    if (why == loss::Reason::Compute && D.route_tau > 0.f && loss_policy::tau_drop_slot(wts + r * NU, NU, rank, D.route_tau))
      why = loss::Reason::Mass;
    if (why == loss::Reason::Tail && D.tdef && l == D.NL - 1) why = loss::Reason::Compute;  // no later layer: computed here
    s_reason[c] = why;
    if (D.dq) D.dq_cell[static_cast<int64_t>(l % D.def_nb) * D.MR * NU + c] = -1;  // : queue slots taken below
  }
  __syncthreads();
  // K2 ranks only the remaining distinct misses after the other cell policies. Ready VRAM/landed experts are free.
  if (D.union_cap >= 0) {
    float gain = -1.f;
    if (!s_live[e])
      for (int c = 0; c < C; ++c)
        if (chosen[c] == e && s_reason[c] == loss::Reason::Compute) {
          if (gain < 0.f) gain = 0.f;
          gain += wts[c];  // original slot weights; no renormalisation
        }
    s_union_score[e] = gain;
    __syncthreads();
    if (!loss_policy::union_keep(s_union_score, E, e, D.union_cap))
      for (int c = 0; c < C; ++c)
        if (chosen[c] == e && s_reason[c] == loss::Reason::Compute) s_reason[c] = loss::Reason::Union;
    __syncthreads();
  }
  // Consumers use this already-decided cell result. No counters inside repeatedly called predicates.
  auto q2skip = [&](int c) { return s_reason[c] != loss::Reason::Compute; };
  ncl[e] = 0;
  const bool tdl = D.tdef && l < D.NL - 1;  // this layer defers its tail cells
  int ndf = 0, mtk = 15;                    // this expert's tail cells (rows not pruned), their smallest rank
  for (int c = 0; c < C; ++c)
    if (chosen[c] == e && !(prn && prn[c / NU])) {
      if (!q2skip(c)) {
        if (ncl[e] < kItemRows) cl[e][ncl[e]] = static_cast<int16_t>(c);
        ++ncl[e];
      } else if (tdl && s_reason[c] == loss::Reason::Tail) {
        ++ndf;
        mtk = min(mtk, c % NU);
      }
    }
  const bool used = ncl[e] > 0;
  uint64_t res = used || ndf ? D.vram_ptr[static_cast<int64_t>(l) * E + e] : 0ull;
  bool pending = false;
  if ((used || ndf) && !res) {
    for (int i = 0; i < min(D.land_n[l], kMaxLand); ++i) {
      const LandEntry& le = D.land[l * kMaxLand + i];
      if (le.expert != e) continue;
      if (ld_vol(&le.flag) == ep) {
        res = le.ptr;
        if (used) atomicAdd(&s_pfh, 1);
      } else {
        pending = true;  // the prefetch is still in flight: no second pull of the same expert
      }
      break;
    }
  }
  // pf_slots: resolve this expert's prefetch (thread e owns the entries of expert e, used or not)
  bool pf_joined = false;
  int pfi = -1;
  for (int i = 0; i < s_pfn; ++i)
    if (s_pfl[i].expert == e) { pfi = i; break; }
  if (pfi >= 0) {
    LandEntry* pe = &D.pfl[l * kMaxPf + pfi];
    if (used && !res) {
      uint32_t f = atomicCAS(&pe->flag, 0u, kLandSkipped);  // queued: cancel, the expert takes the miss path (CPU or link)
      if (f == kLandCopying) {
        f = atomicCAS(&pe->flag, kLandCopying, kLandJoined);
        pf_joined = f == kLandCopying;
      }
      if (pf_joined || f == ep) {
        res = s_pfl[pfi].ptr;
        atomicAdd(&s_pfh, 1);
        if (pf_joined) atomicAdd(&D.st[l].pf_join, 1u);
        // exchange: the slot joins the cache at the window end, a popped victim takes its place in the ring
        const int c = D.cls_of_layer[l];
        int16_t kind = kPfKept;
        if (!D.pf_no_promo) {
          const int top = atomicSub(&D.vic_top[c], 1) - 1;
          if (top >= 0) {
            const int ri = (c * 2 + (l & 1)) * kMaxPf + s_pfl[pfi].pad;
            D.pfr_ptr[ri] = D.vic_ptr[c * kMaxVic + top];
            D.pfr_slot[ri] = D.vic_slot[c * kMaxVic + top];
            kind = kPfPromoted;
            atomicAdd(&D.st[l].pf_promo, 1u);
          } else {
            atomicAdd(&D.vic_top[c], 1);
          }
        }
        pe->kind = kind;
      } else {
        atomicAdd(&D.st[l].pf_late, 1u);  // routed, but its copy had not started: the expert takes the miss path
      }
    } else {  // not used (or already in VRAM): stop it; a landed one stays kind 1 (never promoted)
      if (atomicCAS(&pe->flag, 0u, kLandSkipped) == kLandCopying) atomicCAS(&pe->flag, kLandCopying, kLandSkipped);
      atomicAdd(&D.st[l].pf_cancel, 1u);
    }
  }
  if (pf_joined) {  // the demand pull kernel waits for the copy; the expert's cells run after it (pull stream with pull_async)
    s_pl[e] = 1;
    const int pj = atomicAdd(D.n_pulls, 1);
    PullJob wj;
    wj.src = 0;
    wj.dst = res;
    wj.bytes = 0;
    wj.land = pfi;
    wj.layer = l;
    wj.expert = e;
    D.pulls[pj] = wj;
  }
  if (used) atomicOr(&D.used_bits[l * 16 + e / 32], 1u << (e % 32));
  bool miss = used && res == 0;
  const bool ssd_pend = miss && D.ssd_pend && D.ssd_pend->sync_fallback == 0 &&
                        D.ssd_pend->epoch == ep && D.ssd_pend->layer == l && D.ssd_pend->n > 0 &&
                        D.ssd_pend->n_err == 0 && (((D.ssd_pend->need[e >> 5] >> (e & 31)) & 1u) != 0u);
  // S5 tier + EffectiveCells gate (s3:gate_elide): the gate gave every computed cell's expert a source. One without a
  // VRAM or RAM entry here is a gate / plan disagreement: counted invalid (the host rejects the window's output) and
  // never read from address 0.
  if (miss && !pending && !ssd_pend && D.tier_error_device && ld_vol64(&D.host_ptr[static_cast<int64_t>(l) * E + e]) == 0ull) {
    atomicAdd(&D.st[l].policy_invalid, 1u);
    miss = false;
  }
  if (D.mrh && miss) {  // miss_ranks: this missed expert's computed cells by rank, and its smallest rank
    int lo = 15;
    for (int c = 0; c < C; ++c)
      if (chosen[c] == e && !(prn && prn[c / NU]) && !q2skip(c)) {
        const int rk = min(c % NU, 15);
        lo = min(lo, rk);
        atomicAdd(&D.mrh[l * 32 + rk], 1u);
      }
    atomicAdd(&D.mrh[l * 32 + 16 + lo], 1u);
  }
  // an expert this layer computes anyway (other cells) or holds in VRAM takes its tail cells along (no extra bytes);
  // a tail-only expert outside VRAM goes to the defer stream (tdef_fetch = 1) or keeps the tail skip (tdef_fetch = 0)
  const bool inl = ndf > 0 && (used || res != 0);
  const bool dsk = ndf > 0 && !inl && D.tdef_skip > 0 && mtk >= D.tdef_skip;  // the skip stands for this expert
  const bool dfetch = ndf > 0 && !inl && !dsk && D.tdef_fetch;
  s_inl[e] = inl ? 1 : 0;
  s_dsk[e] = dsk ? 1 : 0;
  if (inl)
    for (int c = 0; c < C; ++c)
      if (chosen[c] == e && !(prn && prn[c / NU]) && s_reason[c] == loss::Reason::Tail) {
        if (ncl[e] < kItemRows) cl[e][ncl[e]] = static_cast<int16_t>(c);
        ++ncl[e];
      }
  // defer_cpu: a tail-only expert outside VRAM - each of its tail cells takes the next queue slot when that slot has
  // drained (every chunk of its last publication finished), else the cell keeps the skip (published after the cell loop)
  if (ndf > 0 && !inl && !dsk && D.dq) {
    int nb = 0;
    for (int c = 0; c < C; ++c)
      if (chosen[c] == e && !(prn && prn[c / NU]) && s_reason[c] == loss::Reason::Tail) {
        const uint32_t cur = atomicAdd(D.dq_cur, 1u);
        const int s = static_cast<int>(cur % static_cast<uint32_t>(D.dq_ns));
        DqSlot* q = D.dq + s;
        const uint32_t ot = ld_vol(&q->tag);
        const uint64_t fn = ld_vol64(&q->fin);
        const int onch = static_cast<int>(ld_vol(reinterpret_cast<const uint32_t*>(&q->nch)));
        if (ot == 0u || (static_cast<uint32_t>(fn >> 32) == ot && static_cast<int>(static_cast<uint32_t>(fn)) >= onch)) {
          const int64_t qi = static_cast<int64_t>(l % D.def_nb) * D.MR * NU + c;
          D.dq_cell[qi] = s;
          D.dq_ctag[qi] = cur + 1u ? cur + 1u : 1u;
        } else {
          ++nb;
        }
      }
    if (nb) atomicAdd(&D.dstat[l * 8 + 5], static_cast<uint32_t>(nb));
  }
  const bool cpu_ok = miss && !ssd_pend && ncl[e] <= D.IR;  // more rows than an item holds (or pending SSD read): the link
  int mi = 0, ce = 0, tot_m = 0, tot_ok = 0;
  plan_miss_split_order(miss, cpu_ok, ncl[e], cl[e], NU, (D.a6 & 64) != 0,
                        lane, w, wsum, wsum_ok, mi, ce, tot_m, tot_ok);
  if (e == 0) {
    const int m = tot_m, m_ok = tot_ok;
    s_m = m;
    int k = D.params->split[l < 64 ? l : 63][m < kSplitM ? m : kSplitM - 1];
    const int force = D.flags->force;
    if (force == static_cast<int>(PathForce::Gpu)) k = 0;
    else if (force != static_cast<int>(PathForce::None)) k = m;
    else if (D.s5_cpu_bonus > 0 && D.ssd_pend && D.ssd_pend->sync_fallback == 0 && D.ssd_pend->layer == l && D.ssd_pend->n > 0)
      k = min(m_ok, k + D.ssd_pend->n * D.s5_cpu_bonus);
    s_k = min(k, m_ok);  // what the layer would give the CPU lane, before its area and slots are looked at
  }
  __syncthreads();
  if (pts) plan_phase_ns[3] = gtime();
  // the CPU lane's words (pinned memory, read over PCIe) only when this layer would publish CPU items (s_k uniform)
  if (s_k > 0) {
    if (w == 0) {
      bool drained = false;
      if (lane < kMaxItems) {
        const uint32_t t = D.ticket[a * kMaxItems + lane];
        drained = exec::vx_reached(ld_acq_sys(&D.hv.done_item(a, lane)->by_gpu), t);
      }
      const unsigned fb = __ballot_sync(0xffffffffu, drained);
      if (drained) s_free[__popc(fb & ((1u << lane) - 1u))] = lane;
      if (lane == 0) s_nfree = __popc(fb);
    }
    __syncthreads();
    if (e == 0) {
      const AreaHdr* h = D.hv.hdr(a);
      const uint32_t hp = ld_vol(&h->prog);
      const uint64_t fn = D.drain_records ? drain_load64(D.hv.fin(a)) : ld_vol64(D.hv.fin(a));
      const uint32_t nu = ld_vol(&h->n_units);
      // the area may be rewritten only when every unit of its last publication is finished (no "nothing published last
      // time" shortcut: a layer that published nothing leaves an older, maybe unfinished, publication in place)
      s_area_ok = hp == 0u || (static_cast<uint32_t>(fn >> 32) == hp && static_cast<uint32_t>(fn) >= nu);
      bool same_rec = false;
      int old_l = -1;
      if (s_area_ok && hp != 0u && D.drain_records) {
        const uint64_t cl = drain_load64(D.hv.claim(a));
        const uint32_t claimed = static_cast<uint32_t>(cl) & exec::kClaimCountMask;
        old_l = h->layer;
        bool ok = old_l >= 0 && old_l < D.NL;
        if (ok) {
          LayerDrainRecord& old = D.drain_records[old_l];
          same_rec = old.token.id.publication == hp && old.token.id.area_generation == h->area_generation;
          if (same_rec) {
            ok = static_cast<uint32_t>(fn) == nu && static_cast<uint32_t>(cl >> 32) == hp &&
                 (static_cast<uint32_t>(cl) & exec::kClaimClosed) && claimed <= nu &&
                 ld_acq_sys(&old.close_request) == 1 && ld_acq_sys(&old.claimed) == claimed &&
                 ld_acq_sys(&old.retired) == nu - claimed && ld_acq_sys(&old.fault) == 0 && ld_acq_sys(&old.publisher_fault) == 0;
          } else {
            // Superseded record: layer old_l planned again after this publication in a later window, often with
            // k = 0 (drain_prepare resets the per-layer record even when nothing is published). Once overwritten, the
            // record no longer matches the area's publication and would otherwise wedge the area's CPU lane whenever
            // k = 0 layers occur frequently under tail skip or P3. A subsequent plan of the same layer implies the
            // prior window has already synchronized and accounted any faults
            // already accounted at that window's after_sync; the area's own words decide whether it drained. The record
            // is not written: it belongs to the newer (possibly empty) publication.
            ok = static_cast<uint32_t>(fn) == nu && static_cast<uint32_t>(cl >> 32) == hp &&
                 (static_cast<uint32_t>(cl) & exec::kClaimClosed) && claimed <= nu;
          }
        }
        s_area_ok = ok ? 1 : 0;
      }
      s_k = s_area_ok ? min(s_k, min(s_nfree, kMaxItems)) : 0;
      if (s_k > 0 && hp != 0u) {
        if (D.drain_records && same_rec) {
          LayerDrainRecord& old = D.drain_records[old_l];
          old.finished = nu;  // cached observation of matching fin, not a new completion counter
          drain_store64(&old.completed_generation, h->area_generation);
          __threadfence_system();  // cache proof visible BEFORE rotating-area metadata changes
        }
        // close the claim word only when area `a` will actually be republished (s_k > 0): writing 0xffffffff when
        // s_nfree == 0 would leave hp unchanged with claimed = 0x7fffffff > nu and permanently wedge area `a`.
        *reinterpret_cast<volatile uint64_t*>(D.hv.claim(a)) = (static_cast<uint64_t>(hp) << 32) | 0xffffffffull;
        __threadfence_system();
      }
    }
    __syncthreads();
  }
  const int k = s_k;
  if (pts) plan_phase_ns[4] = gtime();
  s_ptr[e] = res;
  if (miss) {
    const int16_t* mycl = cl[e];
    if (cpu_ok && ce < k) {
      const int j = s_free[ce];
      const uint32_t t = D.ticket[a * kMaxItems + j] + 1u;
      D.ticket[a * kMaxItems + j] = t;
      ItemRec* it = D.hv.item(a, j);
      it->layer = l;
      it->expert = e;
      it->ticket = t;
      it->n_rows = static_cast<uint16_t>(ncl[e]);
      it->pub = P;
      D.items[a * kMaxItems + j] = ItemDev{e, ncl[e]};
      exec::WorkRow* wr = D.hv.rows(a, j);
      bool all_low4 = (ncl[e] > 0);
      for (int q = 0; q < ncl[e]; ++q) {
        const int c = mycl[q];
        exec::WorkRow r;
        r.row = c / NU;
        r.rank = static_cast<int16_t>(c % NU);
        r.reserved = 0;
        r.weight = wts[c];
        wr[q] = r;
        if (all_low4 && hobbit::pick_tier(wts + static_cast<size_t>(r.row) * NU, NU, r.rank) == hobbit::PrecisionTier::Full) {
          all_low4 = false;
        }
        cell_ptr[c] = 0ull;
        D.cell_item[c] = static_cast<int16_t>(j);
        D.cell_krow[c] = static_cast<int16_t>(q);
        s_rows_cpu[r.row] = 1;
        if (D.flags->count_sums) D.exp_cnt[l * D.MR * NU + c] = 1u;
      }
      it->flags = all_low4 ? kItemFlagHobbitLow4 : 0u;
      for (int ch = 0; ch < NC; ++ch) {
        exec::WorkDesc* d = D.hv.desc(a, j, ch);
        d->kind = exec::WorkKind::ExpertCompute;
        d->deadline = exec::Deadline::ThisLayer;
        d->lane = exec::LaneId::CpuP;
        d->flags = exec::kWorkDemand;
        d->layer = static_cast<int16_t>(l);
        d->chunk = static_cast<uint16_t>(ch);
        d->item = e;
        d->n_chunks = static_cast<uint16_t>(NC);
        d->lane_inst = 0;
        d->value_us = 0.f;
        d->epoch = ep;
        d->ticket = t;  // take keeps its last value: an old take never reaches a new ticket
        d->dst = static_cast<uint32_t>(j);
        d->result = static_cast<uint32_t>(j);
        d->rows_off = static_cast<uint32_t>(j * D.IR);
        d->rows_n = static_cast<uint16_t>(ncl[e]);
        d->route = static_cast<uint16_t>(l);
        d->ram_node = 0xff;
      }
      D.pub_items[a * kMaxItems + ce] = j;
      D.hv.hdr(a)->slot[ce] = static_cast<uint8_t>(j);
      s_cpu[e] = 1;
      s_ptr[e] = 0ull;
    }
  }
  if (s_m > 0) {
    // Demand pull (grade 0): 2-phase allocation prioritizes multi-row experts (ncl[e] >= 2) into VRAM victims/staging
    // before single-row misses so speculative verify overflow never amplifies zero-copy PCIe reads 2-4x, and tracks
    // staging slot consumption independently via s_stage_used so victim landings never waste staging slots.
    // Uniform fast-path: skip the entire demand-pull loop and extra barrier when s_m == 0 (all-VRAM hits).
    (void)mi;
    const bool link_miss = miss && !(cpu_ok && ce < k);
    for (int pass = 0; pass < 2; ++pass) {
      if (link_miss && ((pass == 0) ? (ncl[e] >= 2) : (ncl[e] < 2))) {
        const uint64_t hsrc = ssd_pend ? 0ull : D.host_ptr[static_cast<int64_t>(l) * E + e];
        uint64_t dst = 0;
        int li = -1;
        const int c = D.cls_of_layer[l];
        const bool ip = D.flags->in_place != 0;
        if ((hsrc || ssd_pend) && !pending && !ip && !D.no_demand_land) {
          const int top = pop_victim_atomic(&D.vic_top[c]);
          if (top >= 0) {
            dst = D.vic_ptr[c * kMaxVic + top];
            li = atomicAdd(&D.land_n[l], 1);
            if (li < kMaxLand) {
              LandEntry le;
              le.expert = e;
              le.cls = static_cast<int16_t>(c);
              le.kind = 0;
              le.slot = D.vic_slot[c * kMaxVic + top];
              le.flag = ep;  // the pull runs before the experts on this stream
              le.ptr = dst;
              le.layer = l;
              le.pad = 0;
              D.land[l * kMaxLand + li] = le;
            } else {
              atomicSub(&D.land_n[l], 1);  // log full: keep the bytes, do not promote (slot was popped -> lost this window)
              li = -1;
            }
          }
        }
        if ((hsrc || ssd_pend) && !dst && !ip) {
          const int st_idx = atomicAdd(&s_stage_used, 1);
          if (st_idx < D.n_stage) dst = D.staging + static_cast<uint64_t>(st_idx) * D.slot_bytes;
        }
        if (dst) {
          const int pj = atomicAdd(D.n_pulls, 1);
          PullJob pjb;
          pjb.src = hsrc;
          pjb.dst = dst;
          pjb.bytes = D.blob[l];
          pjb.land = li;
          pjb.layer = l;
          pjb.expert = e;
          D.pulls[pj] = pjb;
          s_pl[e] = 1;
        } else {
          dst = hsrc;
          if (hsrc) atomicAdd(&s_inplace, 1);
        }
        s_ptr[e] = dst;
      }
      if (pass == 0) __syncthreads();
    }
  }
  if (dfetch) {  // a defer slot (copied on the defer stream after this plan), else read in place by the defer stream
    const int q = atomicAdd(&s_ndf, 1);
    const uint64_t src = D.host_ptr[static_cast<int64_t>(l) * E + e];
    if (q < D.n_dslot) {
      PullJob pj;
      pj.src = src;
      pj.dst = D.dslot + static_cast<uint64_t>(q) * D.slot_bytes;
      pj.bytes = D.blob[l];
      pj.land = -1;
      pj.layer = l;
      pj.expert = e;
      D.djob[(l % D.def_nb) * D.n_dslot + q] = pj;
      s_ptr[e] = pj.dst;
    } else {
      s_ptr[e] = src;
    }
  }
  __syncthreads();
  if (pts) plan_phase_ns[5] = gtime();
  // the cells of the GPU-path experts (hits, pulls, in place), of dropped rows and Q2-skipped cells (expert output 0);
  // pull_async: the pulled experts' cells go to cell_ptr_pull (their kernels run on the pull stream after the copy)
  int nq2 = 0, ndc = 0, ndi = 0;
  const int sl = D.tdef ? l % D.def_nb : 0;
  for (int c = e; c < C; c += blockDim.x) {
    const int ex = chosen[c];
    const auto why = s_reason[c];
    // a deferred tail cell - computed here (inline) or on the defer stream; its contribution waits in dc
    const bool dqc = D.dq && D.dq_cell[static_cast<int64_t>(sl) * D.MR * NU + c] >= 0;  // : a CPU queue cell
    const bool dfr = tdl && why == loss::Reason::Tail && !(prn && prn[c / NU]) && !s_dsk[ex] && (s_inl[ex] || D.tdef_fetch || dqc);
    const bool q2 = (why == loss::Reason::P3 || why == loss::Reason::Q2 || why == loss::Reason::Tail ||
                     why == loss::Reason::Depth || why == loss::Reason::Union || why == loss::Reason::Mass) && !dfr;
    nq2 += q2 ? 1 : 0;
    if (D.tdef) {
      const int64_t q = static_cast<int64_t>(sl) * D.MR * NU + c;
      D.dw[q] = dfr ? wts[c] : 0.f;
      D.dcell[q] = dfr && !s_inl[ex] && !dqc ? s_ptr[ex] : 0ull;
      D.cell_def[c] = dfr && s_inl[ex] ? 1 : 0;
      ndc += dfr ? 1 : 0;
      ndi += dfr && s_inl[ex] ? 1 : 0;
    }
    if (dfr && s_inl[ex]) {
      if (!s_cpu[ex]) {
        const bool pb = cell_ptr_pull && s_pl[ex];
        cell_ptr[c] = pb ? 0ull : s_ptr[ex];
        if (cell_ptr_pull) cell_ptr_pull[c] = pb ? s_ptr[ex] : 0ull;
        D.cell_item[c] = kCellDeferGpu;
      } else if (cell_ptr_pull) {
        cell_ptr_pull[c] = 0ull;  // a CPU item's row (cell_ptr 0, cell_item / cell_krow written with its rows)
      }
    } else if (why != loss::Reason::Compute) {  // skipped; a defer-stream cell too (dbuf 0 here, dc on the defer stream)
      cell_ptr[c] = 0ull;
      if (cell_ptr_pull) cell_ptr_pull[c] = 0ull;
      D.cell_item[c] = kCellDropped;
    } else if (!s_cpu[ex]) {
      const bool pb = cell_ptr_pull && s_pl[ex];
      cell_ptr[c] = pb ? 0ull : s_ptr[ex];
      if (cell_ptr_pull) cell_ptr_pull[c] = pb ? s_ptr[ex] : 0ull;
      D.cell_item[c] = -1;
    } else if (cell_ptr_pull) {
      cell_ptr_pull[c] = 0ull;  // a CPU item's cell (cell_ptr 0 written with its rows)
    }
  }
  if (nq2) atomicAdd(&D.st[l].q2_skip, static_cast<uint32_t>(nq2));
  if (ndc) atomicAdd(&D.dstat[l * 8 + 0], static_cast<uint32_t>(ndc));
  if (ndi) atomicAdd(&D.dstat[l * 8 + 1], static_cast<uint32_t>(ndi));
  // Priority: P3 -> Q2 -> tail -> depth -> mass -> union. Dynamic pruning reasons share the tail-family total.
  uint32_t ninvalid = 0, npruned = 0, np3 = 0, nfixedq2 = 0, ntail = 0, neffective = 0;
  uint32_t ndepth = 0, nunion = 0, nmass = 0;
  for (int c = e; c < C; c += blockDim.x) {
    const auto why = s_reason[c];
    ninvalid += why == loss::Reason::Invalid;
    npruned += why == loss::Reason::Pruned;
    np3 += why == loss::Reason::P3;
    nfixedq2 += why == loss::Reason::Q2;
    ntail += why == loss::Reason::Tail || why == loss::Reason::Depth || why == loss::Reason::Union || why == loss::Reason::Mass;
    ndepth += why == loss::Reason::Depth; nunion += why == loss::Reason::Union; nmass += why == loss::Reason::Mass;
    neffective += why == loss::Reason::Compute;
  }
  if (e == 0) D.st[l].policy_raw += static_cast<uint32_t>(C);
  if (ninvalid) atomicAdd(&D.st[l].policy_invalid, ninvalid);
  if (npruned) atomicAdd(&D.st[l].policy_pruned, npruned);
  if (np3) atomicAdd(&D.st[l].policy_p3, np3);
  if (nfixedq2) atomicAdd(&D.st[l].policy_q2, nfixedq2);
  if (ntail) atomicAdd(&D.st[l].policy_tail, ntail);
  if (ndepth) atomicAdd(&D.st[l].dyn_depth_skip, ndepth);
  if (nunion) atomicAdd(&D.st[l].dyn_union_skip, nunion);
  if (nmass) atomicAdd(&D.st[l].dyn_mass_skip, nmass);
  if (neffective) atomicAdd(&D.st[l].policy_effective, neffective);
  // activations of the rows the CPU items use
  if (k > 0)
    for (int r = 0; r < R; ++r)
      if (s_rows_cpu[r]) {
        float* xd = D.hv.x(a, r);
        for (int i = e; i < D.H; i += blockDim.x) xd[i] = mixed[static_cast<int64_t>(r) * D.H + i];
      }
  if (D.dq && tdl) {  // : the queue cells' input rows, then (after a system fence) their slot words and tags
    const int64_t qb = static_cast<int64_t>(sl) * D.MR * NU;
    for (int c = 0; c < C; ++c) {
      const int s = D.dq_cell[qb + c];
      if (s < 0) continue;
      const float* xr = mixed + static_cast<int64_t>(c / NU) * D.H;
      for (int i = e; i < D.H; i += blockDim.x) D.dq_x[static_cast<int64_t>(s) * D.H + i] = xr[i];
    }
    __threadfence_system();
    __syncthreads();
    int npub = 0;
    for (int c = e; c < C; c += blockDim.x) {
      const int s = D.dq_cell[qb + c];
      if (s < 0) continue;
      const uint32_t tg = D.dq_ctag[qb + c];
      DqSlot* q = D.dq + s;
      volatile DqSlot* vq = q;
      const int row = c / NU;
      const int rank = c % NU;
      const auto hob_tier = hobbit::pick_tier(wts + static_cast<size_t>(row) * NU, NU, rank);
      vq->layer = l, vq->expert = chosen[c], vq->nch = NC;
      vq->cancel = 0u, vq->done = 0u;
      vq->flags = (hob_tier != hobbit::PrecisionTier::Full) ? static_cast<uint32_t>(kItemFlagHobbitLow4) : 0u;
      vq->agg = static_cast<uint64_t>(tg) << 32;
      vq->fin = static_cast<uint64_t>(tg) << 32;
      __threadfence_system();
      vq->claim = static_cast<uint64_t>(tg) << 32;
      __threadfence_system();
      vq->tag = tg;
      ++npub;
    }
    if (npub) atomicAdd(&D.dstat[l * 8 + 4], static_cast<uint32_t>(npub));
    __syncthreads();
    if (e == 0) {  // the workers' rescan hint: the cursor (mapped word, one writer; the slots' tags are already out)
      __threadfence_system();
      *reinterpret_cast<volatile uint32_t*>(D.dq_head) = *reinterpret_cast<volatile uint32_t*>(D.dq_cur);
    }
  }
  if (D.tdef && s_ndf > 0)  // the defer stream computes from this layer's input (the next layer rewrites `mixed`)
    for (int r = 0; r < R; ++r)
      for (int i = e; i < D.H; i += blockDim.x)
        D.xdef[(static_cast<int64_t>(sl) * D.MR + r) * D.H + i] = mixed[static_cast<int64_t>(r) * D.H + i];
  if (k > 0) __threadfence_system();  // the area's words and activations, before the publication below (k uniform)
  __syncthreads();
  if (pts) plan_phase_ns[6] = gtime();
  if (e == 0) {
    const uint64_t generation = drain_prepare(D, ep, l, static_cast<uint32_t>(k * NC));
    if (pts) plan_phase_ns[7] = gtime();
    D.pub_n[a] = k;
    if (k > 0) {
      AreaHdr* h = D.hv.hdr(a);
      h->n_units = static_cast<uint32_t>(k * NC);
      h->n_items = static_cast<uint32_t>(k);
      h->n_chunks = static_cast<uint32_t>(NC);
      h->layer = l;
      h->epoch = ep;
      h->n_rows = static_cast<uint32_t>(R);
      h->close_request = 0;
      h->area_generation = generation;
      *reinterpret_cast<volatile uint64_t*>(D.hv.claim(a)) = static_cast<uint64_t>(P) << 32;
      *reinterpret_cast<volatile uint64_t*>(D.hv.fin(a)) = static_cast<uint64_t>(P) << 32;
      __threadfence_system();
      *reinterpret_cast<volatile uint32_t*>(&h->prog) = P;
      __threadfence_system();
      st_rel_sys(&D.hv.g()->prog, P);
    }
    if (s1_stats) {  // the engine's counters (S1 MoeStats: cells, misses, miss bytes, windows) keep their meaning
      unsigned long long* q = s1_stats + 4 * l;
      q[0] += static_cast<unsigned long long>(C);
      q[1] += static_cast<unsigned long long>(s_m);
      q[2] += static_cast<unsigned long long>(s_m) * D.blob[l];
      q[3] += 1ull;
    }
    LayerStatDev& st = D.st[l];
    st.cells += static_cast<uint32_t>(C);
    st.misses += static_cast<uint32_t>(s_m);
    st.cpu_items += static_cast<uint32_t>(k);
    st.link_pulls += static_cast<uint32_t>(s_m - k);
    st.pf_hits += static_cast<uint32_t>(s_pfh);
    st.in_place += static_cast<uint32_t>(s_inplace);
    if (D.tdef) {  // the defer stream's copies of this ring slot (read after this kernel), the rest in place
      const int nd = min(s_ndf, D.n_dslot);
      D.dn[sl] = nd;
      D.dstat[l * 8 + 2] += static_cast<uint32_t>(nd);
      D.dstat[l * 8 + 3] += static_cast<uint32_t>(s_ndf - nd);
    }
    st.t_plan0 = t0;
    st.t_plan1 = gtime();
    if (pts) {
      plan_phase_ns[8] = st.t_plan1;
      for (int q = 0; q < 8; ++q) st.ph_ns[q] = static_cast<uint32_t>(plan_phase_ns[q + 1] - plan_phase_ns[q]);
    }
  }
}

// ---- Fuse bit 1: the router top-k and the plan in one launch ---------------------------------------------------------
// Blocks 0..R-1 route row r with the engine's moe_route_row (moe_route_kernel's code: same bits). Each row block then
// takes a ticket after a device fence (no block waits for another); the last of the window's rows plans the layer with
// its 512 threads (thread e = expert e) as k_plan does, without k_plan's launch, with its expert's VRAM entry read before
// the route and the layer's tables (routed cells, masks, split row, flags, requests) read once into shared memory.
// Decisions are k_plan's on the same inputs. Timing-only differences: the tail rule's live set uses the landing log
// read at the plan start, and the CPU lane's area words and item completion words are read in one round trip (lanes in
// parallel, then one system fence: acquire, and the claim close before any rewrite) instead of three. The host keeps the
// two launches with an S5 tier (its SSD gate runs between the route and the plan) and with P1 (it rewrites chosen).
// kLean: specialized smaller-code-footprint kernel instance selected when Tree pruning, dynamic pruning rules
// (depth / union / mass), layer drain records, source / tier gates, and tail_where are all inactive - their
// code is left out at compile time instead of being branched around at run time. Same decisions on the same inputs.
struct RouteK {
  const float* logits;
  const float* sh_logit;
  int32_t* chosen;
  float* wts;
  float* sg;
  vx::kern::Dims d;
  int v2;  // Fuse bit 8: vx::kern::moe_route_row_v2 (same bits, 2 block barriers); the host sets it only when it applies
  float* sh_logit_mut;
  const uint8_t* shg_w;
  int shg_type;
  void* fitq_xq;
};
// a6 bit 16: out-of-line miss-aware Tree pruning helper invoked by the lean route+plan kernel when a prune view is attached,
// out of line (it runs only when prune_n > 0, an `@lambda` policy): the same rule on the cells in shared memory, the
// pruned rows in prn (the block's shared copy; the caller writes it back). Thread 0.
__device__ __noinline__ void route_plan_prune(Dev D, TreePrune tp, int l, int R, int NU, uint32_t ep, int pn, const int32_t* s_ch,
                                              int32_t* prn, unsigned int* fetched) {
  const int E = D.E;
  const float lam = *tp.lambda_bytes;
  auto pay = [&](int ex) { if (ex >= 0 && ex < E) fetched[ex >> 5] |= 1u << (ex & 31); };
  auto paid = [&](int ex) -> bool {
    if (ex < 0 || ex >= E) return true;
    if ((fetched[ex >> 5] >> (ex & 31)) & 1u) return true;
    if (D.vram_ptr[static_cast<int64_t>(l) * E + ex]) return true;
    for (int i = 0; i < min(D.land_n[l], kMaxLand); ++i)
      if (D.land[l * kMaxLand + i].expert == ex && ld_vol(&D.land[l * kMaxLand + i].flag) == ep) return true;
    return false;
  };
  for (int r = 0; r < R; ++r) {
    bool listed = false;
    for (int q = 0; q < pn; ++q) listed |= tp.order[q] == r;
    if (listed || prn[r]) continue;
    for (int k = 0; k < NU; ++k) pay(s_ch[r * NU + k]);
  }
  uint32_t dropped = 0;
  for (int q = 0; q < pn; ++q) {
    const int r = tp.order[q];
    if (r < 0 || r >= R || prn[r]) continue;
    float bytes = 0.f;
    for (int k = 0; k < NU; ++k) {
      const int ex = s_ch[r * NU + k];
      bool dup = false;
      for (int k2 = 0; k2 < k; ++k2) dup |= s_ch[r * NU + k2] == ex;
      if (!dup && !paid(ex)) bytes += static_cast<float>(D.blob[l]);
    }
    if (bytes > lam * tp.gain[r]) {
      for (int r2 = r; r2 < r + tp.subtree[r] && r2 < R; ++r2) {
        dropped += prn[r2] ? 0u : 1u;
        prn[r2] = 1;
      }
    } else {
      for (int k = 0; k < NU; ++k) pay(s_ch[r * NU + k]);
    }
  }
  D.st[l].pruned += dropped;
}
// a6 bit 32: batched copy of n floats from src to host-mapped dst with kV loads in flight per thread before storing
// (the plain loop's store may alias the next load: one round trip per step). Same values.
template <int kV>
__device__ __forceinline__ void copy_to_mapped(float* dst, const float* src, int n, int t, int nt) {
  for (int i0 = t; i0 < n; i0 += nt * kV) {
    float v[kV];
#pragma unroll
    for (int u = 0; u < kV; ++u) {
      const int i = i0 + u * nt;
      v[u] = i < n ? src[i] : 0.f;
    }
#pragma unroll
    for (int u = 0; u < kV; ++u) {
      const int i = i0 + u * nt;
      if (i < n) dst[i] = v[u];
    }
  }
}
template <bool kLean, bool kPrune = false>
__global__ void __launch_bounds__(512) k_route_plan(Dev D, const exec::WindowHeader* hdr, int l, RouteK rk, const float* mixed,
                                                    uint64_t* cell_ptr, unsigned long long* s1_stats, TreePrune tp,
                                                    const exec::Row* rows, uint64_t* cell_ptr_pull) {
  static_assert(kLean || !kPrune, "the prune view instance is a lean one");
  __shared__ int16_t cl[512][kItemRows];  // the expert's cell count stays in a register (n_e): only its thread reads it
  __shared__ uint64_t s_ptr[512];
  __shared__ int8_t s_cpu[512];
  __shared__ int8_t s_pl[512];
  __shared__ int8_t s_live[512];
  __shared__ int8_t s_res[512];
  __shared__ int8_t s_depth_drop_row[kMaxRows];
  __shared__ int s_mass_keep[kMaxRows];
  __shared__ float s_union_score[512];
  __shared__ loss::Reason s_reason[kMaxRows * 16];
  __shared__ int32_t s_ch[kMaxRows * 16];  // the routed cells (this launch's other blocks wrote them: read through L2)
  __shared__ float s_wt[kMaxRows * 16];
  __shared__ int32_t s_req[kMaxRows];
  __shared__ uint32_t s_q2w[16], s_prw[16];  // the layer's mask words (512 experts)
  __shared__ uint8_t s_split[kSplitM];
  __shared__ int32_t s_le[kMaxLand];
  __shared__ uint32_t s_lf[kMaxLand];
  __shared__ int wsum[16], wsum_ok[16];
  __shared__ int s_free[kMaxItems];
  __shared__ int s_nfree, s_k, s_area_ok, s_m, s_pfh, s_inplace, s_stage_used, s_rows_cpu[kMaxRows], s_duplicate, s_source_ready;
  __shared__ int s_nland, s_force, s_ipf, s_cs, s_topk, s_nc, s_last;
  __shared__ LandEntry s_pfl[kMaxPf];
  __shared__ int s_pfn;
  __shared__ uint32_t s_ep;
  __shared__ unsigned int fetched[16];
  __shared__ uint32_t s_hist[16];  // cells per loss::Reason (the policy counters: one shared add per cell)
  __shared__ float s_shg_red[16];
  const unsigned long long tr0 = gtime();
  const int e = threadIdx.x, lane = e & 31, w = e >> 5;
  const int r_blk = static_cast<int>(blockIdx.x);
  const int R = hdr->n_rows;
  // M5.1a: Optional inline 1xH shared-gate dot product (F32 / F16 / BF16) across all 512 threads (16 warps),
  // eliminating a separate 1-row gemv(shg) kernel launch on every S3 MoE layer.
  if (rk.shg_w && r_blk < R) {
    const int n4 = rk.d.H >> 2;
    const float4* xr4 = reinterpret_cast<const float4*>(mixed + static_cast<int64_t>(r_blk) * rk.d.H);
    float dot = 0.f;
    if (rk.shg_type == vx::kern::T_F32) {
      const float4* wr4 = reinterpret_cast<const float4*>(rk.shg_w);
      for (int k4 = e; k4 < n4; k4 += 512) {
        const float4 w4 = __ldg(wr4 + k4);
        const float4 xv = __ldg(xr4 + k4);
        dot = fmaf(w4.x, xv.x, fmaf(w4.y, xv.y, fmaf(w4.z, xv.z, fmaf(w4.w, xv.w, dot))));
      }
    } else if (rk.shg_type == vx::kern::T_F16) {
      const uint2* wr2 = reinterpret_cast<const uint2*>(rk.shg_w);
      for (int k4 = e; k4 < n4; k4 += 512) {
        const uint2 wh = __ldg(wr2 + k4);
        const float4 xv = __ldg(xr4 + k4);
        dot = fmaf(vx::kern::f16f(wh.x & 0xffffu), xv.x, dot);
        dot = fmaf(vx::kern::f16f(wh.x >> 16), xv.y, dot);
        dot = fmaf(vx::kern::f16f(wh.y & 0xffffu), xv.z, dot);
        dot = fmaf(vx::kern::f16f(wh.y >> 16), xv.w, dot);
      }
    } else {
      const uint2* wr2 = reinterpret_cast<const uint2*>(rk.shg_w);
      for (int k4 = e; k4 < n4; k4 += 512) {
        const uint2 wb = __ldg(wr2 + k4);
        const float4 xv = __ldg(xr4 + k4);
        dot = fmaf(__uint_as_float(wb.x << 16), xv.x, dot);
        dot = fmaf(__uint_as_float(wb.x & 0xffff0000u), xv.y, dot);
        dot = fmaf(__uint_as_float(wb.y << 16), xv.z, dot);
        dot = fmaf(__uint_as_float(wb.y & 0xffff0000u), xv.w, dot);
      }
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) dot += __shfl_xor_sync(0xffffffffu, dot, o);
    if (lane == 0) s_shg_red[w] = dot;
    __syncthreads();
    if (w == 0) {
      float s = (lane < 16) ? s_shg_red[lane] : 0.f;
#pragma unroll
      for (int o = 8; o > 0; o >>= 1) s += __shfl_xor_sync(0xffffffffu, s, o);
      if (lane == 0) rk.sh_logit_mut[r_blk] = s;
    }
    __syncthreads();
  }
  // the plan's VRAM entry of expert e, read before the route (the table changes only in the window-begin kernel)
  const uint64_t vres = (e < D.E) ? D.vram_ptr[static_cast<int64_t>(l) * D.E + e] : 0ull;
  if (rk.v2)
    vx::kern::moe_route_row_v2(hdr, rk.logits, rk.sh_logit, rk.d, rk.chosen, rk.wts, rk.sg, r_blk);
  else
    vx::kern::moe_route_row(hdr, rk.logits, rk.sh_logit, rk.d, rk.chosen, rk.wts, rk.sg, r_blk);
  if (r_blk >= R) return;
  // M5.1b: Optional inline 16-warp FWHT128+INT8 quantization of mixed[r_blk] -> FitqAct128* (shared read-only by both
  // c.st and pull_st hc3 launches; eliminates both separate fitq_hc3_quant_x_kernel launches per S3 layer!).
  if (rk.fitq_xq) {
    const int nb = rk.d.H >> 7;
    const float* xr = mixed + static_cast<int64_t>(r_blk) * rk.d.H;
    auto* dst = reinterpret_cast<vx::kern::fitq_k::FitqAct128*>(rk.fitq_xq) + static_cast<int64_t>(r_blk) * nb;
    for (int b = w; b < nb; b += 16) {
      const float4 xv = __ldg(reinterpret_cast<const float4*>(xr + b * 128 + lane * 4));
      vx::kern::fitq_k::quant_act128_in_reg(xv.x, xv.y, xv.z, xv.w, lane, dst + b);
    }
  }
  if ((D.all_vram_static || avs_rt_on(D)) && (!tp.n || *tp.n == 0)) {
    const int r = static_cast<int>(blockIdx.x);
    const int e = static_cast<int>(threadIdx.x);
    const int NU = D.n_used, E = D.E;
    const bool vram_tail = (D.tail_vram > 0 && D.tail_rank >= 0) || (D.tail_depth_vram_rank > 0 && D.tail_depth >= 0);
    if (!vram_tail) {
      if (e < 32) {
        __syncwarp();
        if (e < NU) {
          const int cell = r * NU + e;
          const int topk = D.topk ? static_cast<int>(D.topk[l]) : -1;
          const int ex = rk.chosen[cell];
          if (topk >= 0 && e >= topk) {
            cell_ptr[cell] = 0ull;
            if (cell_ptr_pull) cell_ptr_pull[cell] = 0ull;
            rk.wts[cell] = 0.f;
          } else {
            cell_ptr[cell] = D.vram_ptr[static_cast<int64_t>(l) * E + ex];
            if (cell_ptr_pull) cell_ptr_pull[cell] = 0ull;
          }
        }
        if (r == 0 && e == 0 && s1_stats) {
          unsigned long long* st = s1_stats + static_cast<size_t>(l) * 4;
          st[0] += static_cast<unsigned long long>(R * NU);
          st[3] += 1ull;
        }
      }
      return;
    }
    if (e < 32) {
      __threadfence();  // all warp-0 lanes flush their chosen / wts / sg stores before lane 0 signals
      __syncwarp();
    }
    if (e == 0) {
      const unsigned long long tk = atomicAdd(D.a6w, 1ull);
      s_last = tk + 1ull == static_cast<unsigned long long>(R) ? 1 : 0;
      if (s_last) {
        __threadfence();
        *D.a6w = 0ull;
      }
    }
    __syncthreads();
    if (!s_last) return;
    const int C = R * NU;
    for (int c = e; c < C; c += blockDim.x) s_ch[c] = __ldcg(rk.chosen + c);
    if (e < R) {
      s_req[e] = rows ? rows[e].req : 0;
      s_depth_drop_row[e] = (D.tail_depth_vram_rank > 0 && D.tail_depth >= 0 && rows &&
                             !(rows[e].flags & exec::kRowCommit) && loss_policy::row_depth(rows, R, e) >= D.tail_depth) ? 1 : 0;
    }
    __syncthreads();
    const int topk = D.topk ? static_cast<int>(D.topk[l]) : -1;
    for (int cell = e; cell < C; cell += blockDim.x) {
      const int rr = cell / NU, rank = cell % NU, ex = s_ch[cell];
      bool drop = (topk >= 0 && rank >= topk);
      if (!drop && D.tail_vram > 0 && D.tail_rank >= 0 && D.tail_mode != 0 && rank >= D.tail_rank) {
        bool skip = true;
        const int request = s_req[rr];
        for (int c2 = 0; skip && c2 < C; ++c2) {
          if (s_ch[c2] != ex || c2 % NU >= D.tail_rank) continue;
          if (D.tail_mode == 2 || s_req[c2 / NU] == request) skip = false;
        }
        if (skip) drop = true;
      }
      if (!drop && D.tail_depth_vram_rank > 0 && D.tail_depth >= 0 && rank >= D.tail_depth_vram_rank && s_depth_drop_row[rr]) {
        bool keep = false;
        const int request = s_req[rr];
        for (int other = 0; !keep && other < R; ++other) {
          if (s_req[other] != request) continue;
          for (int k2 = 0; k2 < D.tail_depth_vram_rank && k2 < NU; ++k2)
            if (s_ch[other * NU + k2] == ex) { keep = true; break; }
        }
        if (!keep) drop = true;
      }
      if (drop) {
        cell_ptr[cell] = 0ull;
        if (cell_ptr_pull) cell_ptr_pull[cell] = 0ull;
        rk.wts[cell] = 0.f;
      } else {
        cell_ptr[cell] = D.vram_ptr[static_cast<int64_t>(l) * E + ex];
        if (cell_ptr_pull) cell_ptr_pull[cell] = 0ull;
      }
    }
    if (e == 0 && s1_stats) {
      unsigned long long* st = s1_stats + static_cast<size_t>(l) * 4;
      st[0] += static_cast<unsigned long long>(C);
      st[3] += 1ull;
    }
    return;
  }
  if (e < 32) {  // warp 0 wrote this row's chosen / wts / sg (lanes 0..NU-1 in v2, lane 0 in v1)
    __threadfence();
    __syncwarp();
  }
  if (e == 0) {
    const unsigned long long tk = atomicAdd(D.a6w, 1ull);
    s_last = tk + 1ull == static_cast<unsigned long long>(R) ? 1 : 0;
    if (s_last) {
      __threadfence();  // after the last ticket: every row's cells before the reads below
      *D.a6w = 0ull;    // every row block has its ticket; the next launch starts after this one ends
    }
  }
  __syncthreads();
  if (!s_last) return;
  const unsigned long long t0 = gtime();
  unsigned long long plan_phase_ns[9];
  const bool pts = D.plan_ts && e == 0;
  if (pts) plan_phase_ns[0] = t0;
  const int NU = D.n_used, C = R * NU, E = D.E;
  const int a = l % kAreas;
  const int gl = D.global_layer_begin + l;
  int32_t* const prn = !kLean && tp.n ? tp.pruned : nullptr;  // lean: no Tree pruning (a compile-time null)
  // a6 bit 16: the lean instance with the prune view reads the pruned rows from a shared copy (prq: the rows the decisions
  // below read - the generic instance's prn, the shared copy, or a compile-time null)
  __shared__ int32_t s_prn[kPrune ? kMaxRows : 1];
  __shared__ int s_pn;
  const int32_t* const prq = kPrune ? s_prn : prn;
  const bool drain = !kLean && D.drain_records != nullptr;   // lean: no Ph1 drain records
  const bool q2cov = loss::covers(D.q2_targets, gl, E), prcov = loss::covers(D.protected_at_plan, gl, E);
  // ---- one batch of independent reads ----
  for (int c = e; c < C; c += blockDim.x) {
    s_ch[c] = __ldcg(rk.chosen + c);
    s_wt[c] = __ldcg(rk.wts + c);
  }
  if (e == 0) {
    const uint32_t ep0 = hdr->epoch;
    s_ep = ep0;
    s_nc = D.geom->n[l];
    s_force = D.flags->force;
    s_ipf = D.flags->in_place;
    s_cs = D.flags->count_sums;
    s_topk = D.topk ? D.topk[l] : -1;
    s_nland = min(D.land_n[l], kMaxLand);
    s_pfh = 0, s_inplace = 0, s_stage_used = 0;
    s_pfn = 0;
    if (D.pf_slots) {
      const int was = atomicCAS(&D.pfl_open[l], 0, 2);
      if (was == 1)
        while (ld_vol(reinterpret_cast<const uint32_t*>(&D.pfl_open[l])) != 3u) __nanosleep(200);
      if (was != 0) {
        __threadfence();
        const volatile LandEntry* src = D.pfl + l * kMaxPf;
        s_pfn = min(*reinterpret_cast<const volatile int32_t*>(&D.pfl_n[l]), kMaxPf);
        for (int i = 0; i < s_pfn; ++i) {
          s_pfl[i].expert = src[i].expert, s_pfl[i].cls = src[i].cls, s_pfl[i].slot = src[i].slot;
          s_pfl[i].ptr = src[i].ptr, s_pfl[i].pad = src[i].pad;
        }
      }
    }
    s_duplicate = 0;
    s_source_ready = 1;
    if constexpr (!kLean) {
      if (drain) {
        LayerDrainRecord& r = D.drain_records[l];
        s_duplicate = duplicate_layer_publication(ld_acq_sys(&r.ready), r.token, ep0, D.drain_identity.global_layer + l) ? 1 : 0;
        if (s_duplicate) {
          st_rel_sys(&r.publisher_fault, kDrainDuplicatePublication);
          *D.n_pulls = 0; *D.fb_n = 0; D.pub_n[a] = 0;
        }
      }
      // a failed gate or a window that did not open its source owner cannot dispatch a host pointer (k_plan's rule; the
      // lean instance runs only without a source window and a tier gate)
      const bool opened = !D.source_window || drain_load64(&D.source_window->device_key) == static_cast<uint64_t>(ep0) + 1;
      const bool gate_ok = !D.tier_error_device || ld_acq_sys(D.tier_error_device) == 0;
      s_source_ready = opened && gate_ok ? 1 : 0;
    }
  }
  if (e < 16) s_hist[e] = 0u;
  if (e >= 320 && e < 320 + kMaxLand) {
    s_le[e - 320] = D.land[l * kMaxLand + (e - 320)].expert;
    s_lf[e - 320] = ld_vol(&D.land[l * kMaxLand + (e - 320)].flag);
  }
  if (e >= 96 && e < 96 + R) s_req[e - 96] = rows ? rows[e - 96].req : 0;  // host hook rejects a missing mapping
  if (e >= 128 && e < 128 + R)
    s_depth_drop_row[e - 128] = (D.tail_depth >= 0 && rows && !(rows[e - 128].flags & exec::kRowCommit) &&
                                 loss_policy::row_depth(rows, R, e - 128) >= D.tail_depth) ? 1 : 0;
  if (e >= 192 && e < 192 + kSplitM) s_split[e - 192] = D.params->split[l < 64 ? l : 63][e - 192];
  const int mask_words = (E + 31) / 32;
  if (e >= 256 && e < 272) {
    const int wi = e - 256;
    s_q2w[wi] = (q2cov && wi < mask_words)
                    ? D.q2_targets.words[static_cast<size_t>(gl - D.q2_targets.first_layer) * static_cast<size_t>(mask_words) + wi]
                    : 0u;
  }
  if (e >= 288 && e < 304) {
    const int wi = e - 288;
    s_prw[wi] = (prcov && wi < mask_words)
                    ? D.protected_at_plan.words[static_cast<size_t>(gl - D.protected_at_plan.first_layer) * static_cast<size_t>(mask_words) + wi]
                    : 0u;
  }
  if (e < kMaxRows) s_rows_cpu[e] = 0;
  if constexpr (!kLean || kPrune) {
    if (e < 16) fetched[e] = 0u;
  } else {
    (void)fetched;  // Tree pruning only
  }
  if constexpr (kPrune) {  // the prune view (the host checked tp.n): the rows earlier layers pruned, and prune_n
    if (e < R) s_prn[e] = __ldcg(tp.pruned + e);
    if (e == 0) s_pn = *tp.n;
  }
  s_cpu[e] = 0;
  s_pl[e] = 0;
  __syncthreads();
  const uint32_t ep = s_ep;
  const uint32_t P = pub_of(ep, l);
  if (s_duplicate) {
    for (int c = e; c < C; c += blockDim.x) {
      cell_ptr[c] = 0;
      if (cell_ptr_pull) cell_ptr_pull[c] = 0;
      D.cell_item[c] = kCellDropped;
    }
    return;
  }
  if (pts) plan_phase_ns[1] = gtime();
  // ---- Tree windows: miss-aware pruning (k_plan's, on the cells in shared memory) ----
  if constexpr (!kLean) if (prn) {
    if (e == 0 && *tp.n > 0) {
      const int pn = *tp.n;
      const float lam = *tp.lambda_bytes;
      auto pay = [&](int ex) { if (ex >= 0 && ex < E) fetched[ex >> 5] |= 1u << (ex & 31); };
      auto paid = [&](int ex) -> bool {
        if (ex < 0 || ex >= E) return true;
        if ((fetched[ex >> 5] >> (ex & 31)) & 1u) return true;
        if (D.vram_ptr[static_cast<int64_t>(l) * E + ex]) return true;
        for (int i = 0; i < min(D.land_n[l], kMaxLand); ++i)
          if (D.land[l * kMaxLand + i].expert == ex && ld_vol(&D.land[l * kMaxLand + i].flag) == ep) return true;
        return false;
      };
      for (int r = 0; r < R; ++r) {
        bool listed = false;
        for (int q = 0; q < pn; ++q) listed |= tp.order[q] == r;
        if (listed || prn[r]) continue;
        for (int k = 0; k < NU; ++k) pay(s_ch[r * NU + k]);
      }
      uint32_t dropped = 0;
      for (int q = 0; q < pn; ++q) {
        const int r = tp.order[q];
        if (r < 0 || r >= R || prn[r]) continue;
        float bytes = 0.f;
        for (int k = 0; k < NU; ++k) {
          const int ex = s_ch[r * NU + k];
          bool dup = false;
          for (int k2 = 0; k2 < k; ++k2) dup |= s_ch[r * NU + k2] == ex;
          if (!dup && !paid(ex)) bytes += static_cast<float>(D.blob[l]);
        }
        if (bytes > lam * tp.gain[r]) {
          for (int r2 = r; r2 < r + tp.subtree[r] && r2 < R; ++r2) {
            dropped += prn[r2] ? 0u : 1u;
            prn[r2] = 1;
          }
        } else {
          for (int k = 0; k < NU; ++k) pay(s_ch[r * NU + k]);
        }
      }
      D.st[l].pruned += dropped;
    }
    __syncthreads();
  }
  if constexpr (kPrune) {
    if (s_pn > 0) {  // block-uniform: the same pruning out of line, then the rows back for S2 (h_pruned) and the next layers
      if (e == 0) route_plan_prune(D, tp, l, R, NU, ep, s_pn, s_ch, s_prn, fetched);
      __syncthreads();
      if (e < R) tp.pruned[e] = s_prn[e];
    }
  }
  // P1 never runs here (the host keeps k_plan for it): the leased-snapshot check is k_plan's expression
  const bool p1_ready = kLean || D.p1_rank < 0 || (D.p1_window && D.p1_window[1] && D.p1_window[0] == ep);
  // Dynamic pruning rules and tail_where (compile-time false in kLean)
  const bool k_depth = D.tail_depth >= 0, k_union = !kLean && D.union_cap >= 0, k_mass = !kLean && D.mass_k > 0.f;
  const bool k_tau = !kLean && D.route_tau > 0.f;
  const bool k_where = !kLean && D.tail_where != 0;
  if (k_mass && e < R) s_mass_keep[e] = loss_policy::mass_keep(s_wt + e * NU, NU, D.mass_k);
  const int eff_tr = (!(D.all_vram_static || avs_rt_on(D)) && D.tail_mode == 2 && D.flags && D.flags->eff_tail_rank >= -1)
                         ? D.flags->eff_tail_rank
                         : D.tail_rank;
  if ((eff_tr >= 0 && D.tail_mode != 0) || k_depth || k_union) {
    bool in = vres != 0;
    for (int i = 0; !in && i < s_nland; ++i) in = s_le[i] == e && s_lf[i] == ep;
    s_live[e] = in ? 1 : 0;
    if (!in && k_where) {
      const bool fixed_target = loss::contains(D.q2_targets, gl, e);
      in = D.tail_where == 1 ? fixed_target : !fixed_target;
    }
    s_res[e] = in ? 1 : 0;
  }
  __syncthreads();
  if (pts) plan_phase_ns[2] = gtime();
  // the layer's mask words from shared memory: the same answers (covers / contains) as the model-global views
  loss::Q2View q2v = D.q2_targets;
  loss::ProtectedView prv = D.protected_at_plan;
  if (q2cov) q2v = loss::Q2View{s_q2w, gl, 1, E};
  if (prcov) prv = loss::ProtectedView{s_prw, gl, 1, E};
  for (int c = e; c < C; c += blockDim.x) {
    const int ex = s_ch[c], r = c / NU, rank = c % NU;
    auto why = !s_source_ready || (!p1_ready && !(prq && prq[r])) ? loss::Reason::Invalid :
        loss::decide_static(true, prq && prq[r], gl, ex, rank, E, s_topk, D.q2_rank,
                            D.tail_mode == 0 ? D.tail_rank : -1, q2v, prv);
    if (why == loss::Reason::Compute && eff_tr >= 0 && D.tail_mode != 0 && rank >= eff_tr) {
      bool skip = D.tail_vram > 0 ? true : !s_res[ex];
      const int request = s_req[r];
      for (int c2 = 0; skip && c2 < C; ++c2) {
        const int r2 = c2 / NU;
        if (s_ch[c2] != ex || (prq && prq[r2]) || c2 % NU >= eff_tr) continue;
        if (D.tail_mode == 2 || s_req[r2] == request) skip = false;
      }
      if (skip) why = loss::Reason::Tail;
    }
    if (why == loss::Reason::Compute && k_depth) {
      const int d_rank = s_live[ex] != 0 ? D.tail_depth_vram_rank : D.tail_depth_rank;
      if (d_rank > 0 && rank >= d_rank && s_depth_drop_row[r]) {
        bool keep = false;
        const int request = s_req[r];
        for (int other = 0; !keep && other < R; ++other) {
          if (s_req[other] != request || (prq && prq[other])) continue;
          for (int k2 = 0; k2 < d_rank && k2 < NU; ++k2)
            if (s_ch[other * NU + k2] == ex) { keep = true; break; }
        }
        if (!keep) why = loss::Reason::Depth;
      }
    }
    if (why == loss::Reason::Compute && k_mass && rank >= s_mass_keep[r]) why = loss::Reason::Mass;
    if (why == loss::Reason::Compute && k_tau && loss_policy::tau_drop_slot(s_wt + r * NU, NU, rank, D.route_tau))
      why = loss::Reason::Mass;
    s_reason[c] = why;
  }
  __syncthreads();
  if (k_union) {
    float gain = -1.f;
    if (!s_live[e])
      for (int c = 0; c < C; ++c)
        if (s_ch[c] == e && s_reason[c] == loss::Reason::Compute) {
          if (gain < 0.f) gain = 0.f;
          gain += s_wt[c];
        }
    s_union_score[e] = gain;
    __syncthreads();
    if (!loss_policy::union_keep(s_union_score, E, e, D.union_cap))
      for (int c = 0; c < C; ++c)
        if (s_ch[c] == e && s_reason[c] == loss::Reason::Compute) s_reason[c] = loss::Reason::Union;
    __syncthreads();
  }
  int n_e = 0;
  for (int c = 0; c < C; ++c)
    if (s_ch[c] == e && !(prq && prq[c / NU]) && s_reason[c] == loss::Reason::Compute) {
      if (n_e < kItemRows) cl[e][n_e] = static_cast<int16_t>(c);
      ++n_e;
    }
  const bool used = n_e > 0;
  uint64_t res = used ? vres : 0ull;
  bool pending = false;
  if (used && !res) {  // k_plan's landing check, at the same point (the log as it is now)
    for (int i = 0; i < min(D.land_n[l], kMaxLand); ++i) {
      const LandEntry& le = D.land[l * kMaxLand + i];
      if (le.expert != e) continue;
      if (ld_vol(&le.flag) == ep) {
        res = le.ptr;
        atomicAdd(&s_pfh, 1);
      } else {
        pending = true;
      }
      break;
    }
  }
  bool pf_joined = false;
  int pfi = -1;
  for (int i = 0; i < s_pfn; ++i)
    if (s_pfl[i].expert == e) { pfi = i; break; }
  if (pfi >= 0) {
    LandEntry* pe = &D.pfl[l * kMaxPf + pfi];
    if (used && !res) {
      uint32_t f = atomicCAS(&pe->flag, 0u, kLandSkipped);
      if (f == kLandCopying) {
        f = atomicCAS(&pe->flag, kLandCopying, kLandJoined);
        pf_joined = f == kLandCopying;
      }
      if (pf_joined || f == ep) {
        res = s_pfl[pfi].ptr;
        atomicAdd(&s_pfh, 1);
        if (pf_joined) atomicAdd(&D.st[l].pf_join, 1u);
        const int c = D.cls_of_layer[l];
        int16_t kind = kPfKept;
        if (!D.pf_no_promo) {
          const int top = atomicSub(&D.vic_top[c], 1) - 1;
          if (top >= 0) {
            const int ri = (c * 2 + (l & 1)) * kMaxPf + s_pfl[pfi].pad;
            D.pfr_ptr[ri] = D.vic_ptr[c * kMaxVic + top];
            D.pfr_slot[ri] = D.vic_slot[c * kMaxVic + top];
            kind = kPfPromoted;
            atomicAdd(&D.st[l].pf_promo, 1u);
          } else {
            atomicAdd(&D.vic_top[c], 1);
          }
        }
        pe->kind = kind;
      } else {
        atomicAdd(&D.st[l].pf_late, 1u);
      }
    } else {
      if (atomicCAS(&pe->flag, 0u, kLandSkipped) == kLandCopying) atomicCAS(&pe->flag, kLandCopying, kLandSkipped);
      atomicAdd(&D.st[l].pf_cancel, 1u);
    }
  }
  if (pf_joined) {
    s_pl[e] = 1;
    const int pj = atomicAdd(D.n_pulls, 1);
    PullJob wj;
    wj.src = 0;
    wj.dst = res;
    wj.bytes = 0;
    wj.land = pfi;
    wj.layer = l;
    wj.expert = e;
    D.pulls[pj] = wj;
  }
  const unsigned ub = __ballot_sync(0xffffffffu, used);
  if (lane == 0 && ub) atomicOr(&D.used_bits[l * 16 + w], ub);
  const bool miss = used && res == 0;
  const bool cpu_ok = miss && n_e <= D.IR;
  int mi = 0, ce = 0, tot_m = 0, tot_ok = 0;
  plan_miss_split_order(miss, cpu_ok, n_e, cl[e], NU, (D.a6 & 64) != 0,
                        lane, w, wsum, wsum_ok, mi, ce, tot_m, tot_ok);
  if (e == 0) {
    const int m = tot_m, m_ok = tot_ok;
    s_m = m;
    int k = s_split[m < kSplitM ? m : kSplitM - 1];
    if (s_force == static_cast<int>(PathForce::Gpu)) k = 0;
    else if (s_force != static_cast<int>(PathForce::None)) k = m;
    s_k = min(k, m_ok);
  }
  __syncthreads();
  if (pts) plan_phase_ns[3] = gtime();
  if (s_k > 0) {
    if (drain) {  // Ph1 records (S5 tier / PP): k_plan's sequence
      if (w == 0) {
        bool drained = false;
        if (lane < kMaxItems) {
          const uint32_t t = D.ticket[a * kMaxItems + lane];
          drained = exec::vx_reached(ld_acq_sys(&D.hv.done_item(a, lane)->by_gpu), t);
        }
        const unsigned fb = __ballot_sync(0xffffffffu, drained);
        if (drained) s_free[__popc(fb & ((1u << lane) - 1u))] = lane;
        if (lane == 0) s_nfree = __popc(fb);
      }
      __syncthreads();
      if (e == 0) {
        const AreaHdr* h = D.hv.hdr(a);
        const uint32_t hp = ld_vol(&h->prog);
        const uint64_t fn = drain_load64(D.hv.fin(a));
        const uint32_t nu = ld_vol(&h->n_units);
        s_area_ok = hp == 0u || (static_cast<uint32_t>(fn >> 32) == hp && static_cast<uint32_t>(fn) >= nu);
        bool same_rec = false;
        int old_l = -1;
        if (s_area_ok && hp != 0u) {
          const uint64_t cl64 = drain_load64(D.hv.claim(a));
          const uint32_t claimed = static_cast<uint32_t>(cl64) & exec::kClaimCountMask;
          old_l = h->layer;
          bool ok = old_l >= 0 && old_l < D.NL;
          if (ok) {
            LayerDrainRecord& old = D.drain_records[old_l];
            same_rec = old.token.id.publication == hp && old.token.id.area_generation == h->area_generation;
            if (same_rec) {
              ok = static_cast<uint32_t>(fn) == nu && static_cast<uint32_t>(cl64 >> 32) == hp &&
                   (static_cast<uint32_t>(cl64) & exec::kClaimClosed) && claimed <= nu &&
                   ld_acq_sys(&old.close_request) == 1 && ld_acq_sys(&old.claimed) == claimed &&
                   ld_acq_sys(&old.retired) == nu - claimed && ld_acq_sys(&old.fault) == 0 && ld_acq_sys(&old.publisher_fault) == 0;
            } else {
              ok = static_cast<uint32_t>(fn) == nu && static_cast<uint32_t>(cl64 >> 32) == hp &&
                   (static_cast<uint32_t>(cl64) & exec::kClaimClosed) && claimed <= nu;
            }
          }
          s_area_ok = ok ? 1 : 0;
        }
        s_k = s_area_ok ? min(s_k, min(s_nfree, kMaxItems)) : 0;
        if (s_k > 0 && hp != 0u) {
          if (same_rec) {
            LayerDrainRecord& old = D.drain_records[old_l];
            old.finished = nu;
            drain_store64(&old.completed_generation, h->area_generation);
            __threadfence_system();
          }
          *reinterpret_cast<volatile uint64_t*>(D.hv.claim(a)) = (static_cast<uint64_t>(hp) << 32) | 0xffffffffull;
          __threadfence_system();
        }
      }
      __syncthreads();
    } else {
      if (w == 0) {
        // the area may be rewritten only when every unit of its last publication is finished (k_plan's rule); its words and
        // the item slots' completion words are read by the lanes at once, then one system fence: acquire for the
        // completion words, and the claim close (only when republishing, nk > 0) is ordered before any rewrite of the area
        const AreaHdr* h = D.hv.hdr(a);
        unsigned long long v = 0;
        if (lane == 0) v = ld_vol(&h->prog);
        else if (lane == 1) v = ld_vol64(D.hv.fin(a));
        else if (lane == 2) v = ld_vol(&h->n_units);
        uint32_t t = 0, bc = 0;
        if (lane < kMaxItems) {
          t = D.ticket[a * kMaxItems + lane];
          bc = ld_vol(&D.hv.done_item(a, lane)->by_gpu);
        }
        const uint32_t hp = static_cast<uint32_t>(__shfl_sync(0xffffffffu, v, 0));
        const uint64_t fn = __shfl_sync(0xffffffffu, v, 1);
        const uint32_t nu = static_cast<uint32_t>(__shfl_sync(0xffffffffu, v, 2));
        const bool ok = hp == 0u || (static_cast<uint32_t>(fn >> 32) == hp && static_cast<uint32_t>(fn) >= nu);
        const bool drained = lane < kMaxItems && exec::vx_reached(bc, t);
        const unsigned fb = __ballot_sync(0xffffffffu, drained);
        const int nfree = __popc(fb);
        if (drained) s_free[__popc(fb & ((1u << lane) - 1u))] = lane;
        const int nk = ok ? min(s_k, min(nfree, kMaxItems)) : 0;
        if (nk > 0 && hp != 0u && lane == 0)
          *reinterpret_cast<volatile uint64_t*>(D.hv.claim(a)) = (static_cast<uint64_t>(hp) << 32) | 0xffffffffull;
        __threadfence_system();
        if (lane == 0) s_nfree = nfree, s_area_ok = ok ? 1 : 0, s_k = nk;
      }
      __syncthreads();
    }
  }
  const int k = s_k;
  const int NC = s_nc;
  if (pts) plan_phase_ns[4] = gtime();
  s_ptr[e] = res;
  if (miss) {
    const int16_t* mycl = cl[e];
    if (cpu_ok && ce < k) {
      const int j = s_free[ce];
      const uint32_t t = D.ticket[a * kMaxItems + j] + 1u;
      D.ticket[a * kMaxItems + j] = t;
      ItemRec* it = D.hv.item(a, j);
      it->layer = l;
      it->expert = e;
      it->ticket = t;
      it->n_rows = static_cast<uint16_t>(n_e);
      it->pub = P;
      D.items[a * kMaxItems + j] = ItemDev{e, n_e};
      exec::WorkRow* wr = D.hv.rows(a, j);
      // (F7 v3 tried `#pragma unroll 1` here and on the descriptor loop: the mapped-memory stores then left more slowly
      // and the system fence of the next phase waited for them - misses + cells+x 21.0 -> 24.5 us per CPU layer, 82)
      bool all_low4 = (n_e > 0);
      for (int q = 0; q < n_e; ++q) {
        const int c = mycl[q];
        exec::WorkRow r;
        r.row = c / NU;
        r.rank = static_cast<int16_t>(c % NU);
        r.reserved = 0;
        r.weight = s_wt[c];
        wr[q] = r;
        if (all_low4 && hobbit::pick_tier(s_wt + static_cast<size_t>(r.row) * NU, NU, r.rank) == hobbit::PrecisionTier::Full) {
          all_low4 = false;
        }
        cell_ptr[c] = 0ull;
        D.cell_item[c] = static_cast<int16_t>(j);
        D.cell_krow[c] = static_cast<int16_t>(q);
        s_rows_cpu[r.row] = 1;
        if (s_cs) D.exp_cnt[l * D.MR * NU + c] = 1u;
      }
      it->flags = all_low4 ? kItemFlagHobbitLow4 : 0u;
      for (int ch = 0; ch < NC; ++ch) {
        exec::WorkDesc* d = D.hv.desc(a, j, ch);
        d->kind = exec::WorkKind::ExpertCompute;
        d->deadline = exec::Deadline::ThisLayer;
        d->lane = exec::LaneId::CpuP;
        d->flags = exec::kWorkDemand;
        d->layer = static_cast<int16_t>(l);
        d->chunk = static_cast<uint16_t>(ch);
        d->item = e;
        d->n_chunks = static_cast<uint16_t>(NC);
        d->lane_inst = 0;
        d->value_us = 0.f;
        d->epoch = ep;
        d->ticket = t;
        d->dst = static_cast<uint32_t>(j);
        d->result = static_cast<uint32_t>(j);
        d->rows_off = static_cast<uint32_t>(j * D.IR);
        d->rows_n = static_cast<uint16_t>(n_e);
        d->route = static_cast<uint16_t>(l);
        d->ram_node = 0xff;
      }
      D.pub_items[a * kMaxItems + ce] = j;
      D.hv.hdr(a)->slot[ce] = static_cast<uint8_t>(j);
      s_cpu[e] = 1;
      s_ptr[e] = 0ull;
    }
  }
  if (s_m > 0) {
    // Uniform fast-path: skip the entire demand-pull loop and extra barrier when s_m == 0 (all-VRAM hits).
    (void)mi;
    const bool link_miss = miss && !(cpu_ok && ce < k);
    for (int pass = 0; pass < 2; ++pass) {
      if (link_miss && ((pass == 0) ? (n_e >= 2) : (n_e < 2))) {
        const uint64_t hsrc = D.host_ptr[static_cast<int64_t>(l) * E + e];
        uint64_t dst = 0;
        int li = -1;
        const int c = D.cls_of_layer[l];
        const bool ip = s_ipf != 0;
        if (hsrc && !pending && !ip && !D.no_demand_land) {
          const int top = pop_victim_atomic(&D.vic_top[c]);
          if (top >= 0) {
            dst = D.vic_ptr[c * kMaxVic + top];
            li = atomicAdd(&D.land_n[l], 1);
            if (li < kMaxLand) {
              LandEntry le;
              le.expert = e;
              le.cls = static_cast<int16_t>(c);
              le.kind = 0;
              le.slot = D.vic_slot[c * kMaxVic + top];
              le.flag = ep;
              le.ptr = dst;
              le.layer = l;
              le.pad = 0;
              D.land[l * kMaxLand + li] = le;
            } else {
              atomicSub(&D.land_n[l], 1);
              li = -1;
            }
          }
        }
        if (hsrc && !dst && !ip) {
          const int st_idx = atomicAdd(&s_stage_used, 1);
          if (st_idx < D.n_stage) dst = D.staging + static_cast<uint64_t>(st_idx) * D.slot_bytes;
        }
        if (dst) {
          const int pj = atomicAdd(D.n_pulls, 1);
          PullJob pjb;
          pjb.src = hsrc;
          pjb.dst = dst;
          pjb.bytes = D.blob[l];
          pjb.land = li;
          pjb.layer = l;
          pjb.expert = e;
          D.pulls[pj] = pjb;
          s_pl[e] = 1;
        } else {
          dst = hsrc;
          if (hsrc) atomicAdd(&s_inplace, 1);
        }
        s_ptr[e] = dst;
      }
      if (pass == 0) __syncthreads();
    }
  }
  __syncthreads();
  if (pts) plan_phase_ns[5] = gtime();
  // the cells of the GPU-path experts, of dropped rows and skipped cells (expert output 0), and the per-reason counts
  // (F7: one shared add per cell into s_hist; thread 0 adds k_plan's counters from it below - the per-thread counters and
  // their ten global atomics expanded to warp-aggregation code)
  for (int c = e; c < C; c += blockDim.x) {
    const int ex = s_ch[c];
    const auto why = s_reason[c];
    atomicAdd(&s_hist[static_cast<int>(why) & 15], 1u);
    if (why != loss::Reason::Compute) {
      cell_ptr[c] = 0ull;
      if (cell_ptr_pull) cell_ptr_pull[c] = 0ull;
      D.cell_item[c] = kCellDropped;
      rk.wts[c] = 0.f;
    } else if (!s_cpu[ex]) {
      const bool pb = cell_ptr_pull && s_pl[ex];
      cell_ptr[c] = pb ? 0ull : s_ptr[ex];
      if (cell_ptr_pull) cell_ptr_pull[c] = pb ? s_ptr[ex] : 0ull;
      D.cell_item[c] = -1;
    } else if (cell_ptr_pull) {
      cell_ptr_pull[c] = 0ull;
    }
  }
  if (k > 0)
    for (int r = 0; r < R; ++r)
      if (s_rows_cpu[r]) {
        float* xd = D.hv.x(a, r);
        if (D.a6 & 32)  // a6 bit 32: the row's loads first (H / 512 = 4 for qwen), then its mapped stores
          copy_to_mapped<4>(xd, mixed + static_cast<int64_t>(r) * D.H, D.H, e, blockDim.x);
        else
          for (int i = e; i < D.H; i += blockDim.x) xd[i] = mixed[static_cast<int64_t>(r) * D.H + i];
      }
  if (k > 0) __threadfence_system();  // the area's words and activations, before the publication below (k uniform)
  __syncthreads();
  if (pts) plan_phase_ns[6] = gtime();
  if (e == 0) {
    const uint64_t generation = drain ? drain_prepare(D, ep, l, static_cast<uint32_t>(k * NC)) : 0ull;
    if (pts) plan_phase_ns[7] = gtime();
    D.pub_n[a] = k;
    if (k > 0) {
      AreaHdr* h = D.hv.hdr(a);
      h->n_units = static_cast<uint32_t>(k * NC);
      h->n_items = static_cast<uint32_t>(k);
      h->n_chunks = static_cast<uint32_t>(NC);
      h->layer = l;
      h->epoch = ep;
      h->n_rows = static_cast<uint32_t>(R);
      h->close_request = 0;
      h->area_generation = generation;
      *reinterpret_cast<volatile uint64_t*>(D.hv.claim(a)) = static_cast<uint64_t>(P) << 32;
      *reinterpret_cast<volatile uint64_t*>(D.hv.fin(a)) = static_cast<uint64_t>(P) << 32;
      __threadfence_system();
      *reinterpret_cast<volatile uint32_t*>(&h->prog) = P;
      __threadfence_system();
      st_rel_sys(&D.hv.g()->prog, P);
    }
    {  // the per-reason counters (k_plan's buckets) from the shared histogram; the window-begin kernel zeroed them
      using loss::Reason;
      auto hc = [&](Reason r) { return s_hist[static_cast<int>(r)]; };
      const uint32_t tail_family = hc(Reason::Tail) + hc(Reason::Depth) + hc(Reason::Union) + hc(Reason::Mass);
      LayerStatDev& sp = D.st[l];
      sp.q2_skip += hc(Reason::P3) + hc(Reason::Q2) + tail_family;
      sp.policy_raw += static_cast<uint32_t>(C);
      sp.policy_invalid += hc(Reason::Invalid);
      sp.policy_pruned += hc(Reason::Pruned);
      sp.policy_p3 += hc(Reason::P3);
      sp.policy_q2 += hc(Reason::Q2);
      sp.policy_tail += tail_family;
      sp.dyn_depth_skip += hc(Reason::Depth);
      sp.dyn_union_skip += hc(Reason::Union);
      sp.dyn_mass_skip += hc(Reason::Mass);
      sp.policy_effective += hc(Reason::Compute);
    }
    if (s1_stats) {
      unsigned long long* q = s1_stats + 4 * l;
      q[0] += static_cast<unsigned long long>(C);
      q[1] += static_cast<unsigned long long>(s_m);
      q[2] += static_cast<unsigned long long>(s_m) * D.blob[l];
      q[3] += 1ull;
    }
    LayerStatDev& st = D.st[l];
    st.cells += static_cast<uint32_t>(C);
    st.misses += static_cast<uint32_t>(s_m);
    st.cpu_items += static_cast<uint32_t>(k);
    st.link_pulls += static_cast<uint32_t>(s_m - k);
    st.pf_hits += static_cast<uint32_t>(s_pfh);
    st.in_place += static_cast<uint32_t>(s_inplace);
    st.t_plan0 = t0;
    st.t_plan1 = gtime();
    if (pts) {
      plan_phase_ns[8] = st.t_plan1;
      for (int q = 0; q < 8; ++q) st.ph_ns[q] = static_cast<uint32_t>(plan_phase_ns[q + 1] - plan_phase_ns[q]);
      st.t_rt0 = tr0;
    }
  }
}

// Demand pulls of the current layer (main stream, synchronous like S1), then the count is reset for the next layer.
__global__ void __launch_bounds__(256) k_pull(Dev D, int l) {
  if (avs_rt_on(D)) return;
  const unsigned long long t0 = gtime();
  const int n = *D.n_pulls;
  constexpr uint32_t kChunk = 64 * 1024;
  int total_units = 0;
  for (int i = 0; i < n; ++i)
    if (D.pulls[i].src && D.pulls[i].dst)
      total_units += static_cast<int>((D.pulls[i].bytes + kChunk - 1) / kChunk);
  for (int u = blockIdx.x; u < total_units; u += gridDim.x) {
    int i = 0, base = 0;
    for (; i < n; ++i) {
      if (!D.pulls[i].src || !D.pulls[i].dst) continue;
      const int nu = static_cast<int>((D.pulls[i].bytes + kChunk - 1) / kChunk);
      if (u < base + nu) break;
      base += nu;
    }
    const PullJob& j = D.pulls[i];
    const uint32_t off = static_cast<uint32_t>(u - base) * kChunk;
    const uint32_t len = min(kChunk, j.bytes - off);
    const uint8_t* src_b = reinterpret_cast<const uint8_t*>(j.src + off);
    uint8_t* dst_b = reinterpret_cast<uint8_t*>(j.dst + off);
    if (((reinterpret_cast<uintptr_t>(src_b) | reinterpret_cast<uintptr_t>(dst_b)) & 15u) == 0u) {
      const uint4* s4 = reinterpret_cast<const uint4*>(src_b);
      uint4* d4 = reinterpret_cast<uint4*>(dst_b);
      for (uint32_t k = threadIdx.x; k < len / 16; k += blockDim.x) d4[k] = __ldcs(s4 + k);
      const uint32_t rem0 = len & ~15u;
      if (rem0 + threadIdx.x < len) dst_b[rem0 + threadIdx.x] = src_b[rem0 + threadIdx.x];
    } else {
      for (uint32_t k = threadIdx.x; k < len; k += blockDim.x) dst_b[k] = src_b[k];
    }
  }
  if (blockIdx.x == 0 && threadIdx.x == 0) {
    if (total_units > 0) {  // copies only (a joined prefetch's wait below is not link time of this kernel)
      D.st[l].t_pull0 = t0;
      D.st[l].t_pull1 = gtime();
    }
    // pf_slots: joined prefetches (src 0): the kernels after this one read their slots, so wait for the side copy (it is
    // running: the plan joined it from kLandCopying, and a joined copy is never stopped)
    for (int i = 0; i < n; ++i) {
      const PullJob& j = D.pulls[i];
      if (j.src || j.bytes > 0) continue;
      const uint32_t* f = &D.pfl[j.layer * kMaxPf + j.land].flag;
      for (uint32_t v = ld_vol(f); v == kLandJoined || v == kLandCopying; v = ld_vol(f)) __nanosleep(500);  // -> the epoch
    }
    __threadfence();
  }
}

// VX_S5_ASYNC_GATE: copies SSD-landed demand pulls (j.src == 0 && j.dst != 0 && j.bytes > 0) on pull_st immediately after
// k_ssd_gate_wait publishes D.host_ptr[j.layer * D.E + j.expert], adding only PCIe transfer time to D.st[l].t_pull0/1.
__global__ void __launch_bounds__(256) k_pull_ssd(Dev D, int l) {
  if (avs_rt_on(D) || !D.ssd_pend || D.ssd_pend->sync_fallback != 0 || D.ssd_pend->layer != l || D.ssd_pend->n <= 0) return;
  const unsigned long long t0 = gtime();
  const int n = *D.n_pulls;
  constexpr uint32_t kChunk = 64 * 1024;
  int total_units = 0;
  for (int i = 0; i < n; ++i)
    if (!D.pulls[i].src && D.pulls[i].dst && D.pulls[i].bytes > 0)
      total_units += static_cast<int>((D.pulls[i].bytes + kChunk - 1) / kChunk);
  if (total_units == 0) return;
  const bool has_err = D.ssd_pend->n_err != 0 || (D.tier_error_device && ld_acq_sys(D.tier_error_device) != 0);
  for (int u = blockIdx.x; u < total_units; u += gridDim.x) {
    int i = 0, base = 0;
    for (; i < n; ++i) {
      if (D.pulls[i].src || !D.pulls[i].dst || D.pulls[i].bytes == 0) continue;
      const int nu = static_cast<int>((D.pulls[i].bytes + kChunk - 1) / kChunk);
      if (u < base + nu) break;
      base += nu;
    }
    const PullJob& j = D.pulls[i];
    const uint64_t hsrc = has_err ? 0ull : ld_vol64(&D.host_ptr[static_cast<int64_t>(j.layer) * D.E + j.expert]);
    const uint32_t off = static_cast<uint32_t>(u - base) * kChunk;
    const uint32_t len = min(kChunk, j.bytes - off);
    uint8_t* dst_b = reinterpret_cast<uint8_t*>(j.dst + off);
    if (!hsrc) {
      if (off == 0u && threadIdx.x == 0) {
        if (j.land >= 0 && j.land < kMaxLand)
          *reinterpret_cast<volatile uint32_t*>(&D.land[j.layer * kMaxLand + j.land].flag) = kLandFailed;
        if (D.ssd_pend) atomicAdd(&D.ssd_pend->n_err, 1);
      }
      if ((reinterpret_cast<uintptr_t>(dst_b) & 15u) == 0u) {
        uint4* d4 = reinterpret_cast<uint4*>(dst_b);
        const uint4 z4 = make_uint4(0u, 0u, 0u, 0u);
        for (uint32_t k = threadIdx.x; k < len / 16; k += blockDim.x) d4[k] = z4;
        const uint32_t rem0 = len & ~15u;
        if (rem0 + threadIdx.x < len) dst_b[rem0 + threadIdx.x] = 0u;
      } else {
        for (uint32_t k = threadIdx.x; k < len; k += blockDim.x) dst_b[k] = 0u;
      }
      continue;
    }
    const uint8_t* src_b = reinterpret_cast<const uint8_t*>(hsrc + off);
    if (((reinterpret_cast<uintptr_t>(src_b) | reinterpret_cast<uintptr_t>(dst_b)) & 15u) == 0u) {
      const uint4* s4 = reinterpret_cast<const uint4*>(src_b);
      uint4* d4 = reinterpret_cast<uint4*>(dst_b);
      for (uint32_t k = threadIdx.x; k < len / 16; k += blockDim.x) d4[k] = __ldcs(s4 + k);
      const uint32_t rem0 = len & ~15u;
      if (rem0 + threadIdx.x < len) dst_b[rem0 + threadIdx.x] = src_b[rem0 + threadIdx.x];
    } else {
      for (uint32_t k = threadIdx.x; k < len; k += blockDim.x) dst_b[k] = src_b[k];
    }
  }
  if (blockIdx.x == 0 && threadIdx.x == 0) {
    const unsigned long long t1 = gtime();
    const unsigned long long dur = t1 > t0 ? (t1 - t0) : 0ull;
    if (D.st[l].t_pull0 == 0ull) {
      D.st[l].t_pull0 = t0;
      D.st[l].t_pull1 = t1;
    } else {
      D.st[l].t_pull1 += dur;
    }
    __threadfence();
  }
}

// VX_S5_PIPE_PULL (lossless): per-expert out-of-order pipelined SSD->PCIe pull on `pull_st`. As soon as ANY unread
// expert's GateAck lands (e.g. an OS Standby L2 hit finishing in ~80 us while NAND reads are still in flight), all CTAs
// immediately stripe its 16 KB chunks across PCIe into D.staging, hiding PCIe transfer underneath slower NAND reads.
__global__ void __launch_bounds__(256) k_pull_ssd_pipe(Dev D, tier::GateDev G, int l) {
  if (avs_rt_on(D) || !D.ssd_pend || D.ssd_pend->sync_fallback != 0 || D.ssd_pend->layer != l ||
      D.ssd_pend->n <= 0)
    return;
  if (D.ssd_pend->n_err != 0 || (D.tier_error_device && ld_acq_sys(D.tier_error_device) != 0)) {
    const int n_pulls = *D.n_pulls;
    constexpr uint32_t kPipeChunk = 16 * 1024;
    for (int i = 0; i < n_pulls; ++i) {
      const PullJob& j = D.pulls[i];
      if (j.src || !j.dst || j.bytes == 0 || j.layer != l) continue;
      if (blockIdx.x == 0 && threadIdx.x == 0 && j.land >= 0 && j.land < kMaxLand) {
        *reinterpret_cast<volatile uint32_t*>(&D.land[l * kMaxLand + j.land].flag) = kLandFailed;
      }
      const uint32_t nu = (j.bytes + kPipeChunk - 1u) / kPipeChunk;
      for (uint32_t u = static_cast<uint32_t>(blockIdx.x); u < nu; u += static_cast<uint32_t>(gridDim.x)) {
        const uint32_t off = u * kPipeChunk;
        const uint32_t len = min(kPipeChunk, j.bytes - off);
        uint8_t* dst_b = reinterpret_cast<uint8_t*>(j.dst + off);
        if ((reinterpret_cast<uintptr_t>(dst_b) & 15u) == 0u) {
          uint4* d4 = reinterpret_cast<uint4*>(dst_b);
          const uint4 z4 = make_uint4(0u, 0u, 0u, 0u);
          for (uint32_t k = threadIdx.x; k < len / 16u; k += blockDim.x) d4[k] = z4;
          const uint32_t rem0 = len & ~15u;
          if (rem0 + threadIdx.x < len) dst_b[rem0 + threadIdx.x] = 0u;
        } else {
          for (uint32_t k = threadIdx.x; k < len; k += blockDim.x) dst_b[k] = 0u;
        }
      }
    }
    return;
  }
  __shared__ uint32_t s_done[16];
  __shared__ uint64_t s_src;
  __shared__ uint64_t s_dst;
  __shared__ uint32_t s_bytes;
  if (threadIdx.x < 16) s_done[threadIdx.x] = 0u;
  __syncthreads();
  const int pend_n = min(D.ssd_pend->n, 512);
  const uint32_t first = D.ssd_pend->first;
  const int n_pulls = *D.n_pulls;
  constexpr uint32_t kPipeChunk = 16 * 1024;
  unsigned long long spin_ns = 0ull;
  unsigned long long copy_ns = 0ull;
  unsigned long long first_copy_t0 = 0ull;
  const unsigned long long tw_guard = (threadIdx.x == 0) ? gtime() : 0ull;
  for (int step = 0; step < pend_n; ++step) {
    if (threadIdx.x == 0) {
      const unsigned long long tw0 = (blockIdx.x == 0) ? gtime() : 0ull;
      bool spun = false;
      bool timed_out = false;
      int found = -1;
      while (found < 0) {
        for (int m = 0; m < pend_n; ++m) {
          if ((s_done[m >> 5] >> (m & 31)) & 1u) continue;
          const uint32_t s = first + static_cast<uint32_t>(m);
          if (tier::gate_dev::ld_acq_sys(&G.ring->ack[s % tier::kGateRing].seq) == s) {
            found = m;
            break;
          }
        }
        if (found < 0) {
          if (gtime() - tw_guard > tier::gate_dev::kGateTimeoutNs) {
            for (int m = 0; m < pend_n; ++m) {
              if (!((s_done[m >> 5] >> (m & 31)) & 1u)) {
                found = m;
                break;
              }
            }
            timed_out = true;
            break;
          }
          spun = true;
          __nanosleep(200);
        }
      }
      if (blockIdx.x == 0 && spun) {
        const unsigned long long tw1 = gtime();
        if (tw1 > tw0) spin_ns += (tw1 - tw0);
      }
      s_done[found >> 5] |= (1u << (found & 31));
      const uint32_t s = first + static_cast<uint32_t>(found);
      const volatile tier::GateAck* va = &G.ring->ack[s % tier::kGateRing];
      const int ex = D.ssd_pend->list[found];
      const uint64_t ptr = timed_out ? 0ull : va->ptr;
      const int32_t clear = timed_out ? -1 : va->clear;
      const bool ok = !timed_out &&
                      tier::conservative_gate::ack_payload_valid(va->flags, ptr, clear, G.NL * G.E, l * G.E + ex) &&
                      !(D.tier_error_device && ld_acq_sys(D.tier_error_device) != 0);
      uint64_t dst = 0ull;
      uint32_t bytes = 0u;
      int32_t land = -1;
      for (int i = 0; i < n_pulls; ++i) {
        if (!D.pulls[i].src && D.pulls[i].dst && D.pulls[i].bytes > 0 &&
            D.pulls[i].layer == l && D.pulls[i].expert == ex) {
          dst = D.pulls[i].dst;
          bytes = D.pulls[i].bytes;
          land = D.pulls[i].land;
          break;
        }
      }
      if (!ok) {
        if (land >= 0 && land < kMaxLand)
          *reinterpret_cast<volatile uint32_t*>(&D.land[l * kMaxLand + land].flag) = kLandFailed;
        if (atomicAdd(&D.ssd_pend->n_err, 1) == 0)
          tier::gate_dev::st_rel_sys(&G.ring->w.err, tier::gate_dev::ld_acq_sys(&G.ring->w.err) + 1u);
      }
      s_src = ok ? ptr : 0ull;
      s_dst = dst;
      s_bytes = bytes;
    }
    __syncthreads();
    const uint32_t total_b = s_bytes;
    if (total_b > 0u) {
      unsigned long long tc0 = 0ull;
      if (blockIdx.x == 0 && threadIdx.x == 0) {
        tc0 = gtime();
        if (first_copy_t0 == 0ull) first_copy_t0 = tc0;
      }
      const uint64_t hsrc = s_src;
      const uint64_t dbase = s_dst;
      const uint32_t nu = (total_b + kPipeChunk - 1u) / kPipeChunk;
      for (uint32_t u = static_cast<uint32_t>(blockIdx.x); u < nu; u += static_cast<uint32_t>(gridDim.x)) {
        const uint32_t off = u * kPipeChunk;
        const uint32_t len = min(kPipeChunk, total_b - off);
        uint8_t* dst_b = reinterpret_cast<uint8_t*>(dbase + off);
        if (!hsrc) {
          if ((reinterpret_cast<uintptr_t>(dst_b) & 15u) == 0u) {
            uint4* d4 = reinterpret_cast<uint4*>(dst_b);
            const uint4 z4 = make_uint4(0u, 0u, 0u, 0u);
            for (uint32_t k = threadIdx.x; k < len / 16u; k += blockDim.x) d4[k] = z4;
            const uint32_t rem0 = len & ~15u;
            if (rem0 + threadIdx.x < len) dst_b[rem0 + threadIdx.x] = 0u;
          } else {
            for (uint32_t k = threadIdx.x; k < len; k += blockDim.x) dst_b[k] = 0u;
          }
        } else {
          const uint8_t* src_b = reinterpret_cast<const uint8_t*>(hsrc + off);
          if (((reinterpret_cast<uintptr_t>(src_b) | reinterpret_cast<uintptr_t>(dst_b)) & 15u) == 0u) {
            const uint4* s4 = reinterpret_cast<const uint4*>(src_b);
            uint4* d4 = reinterpret_cast<uint4*>(dst_b);
            for (uint32_t k = threadIdx.x; k < len / 16u; k += blockDim.x) d4[k] = __ldcs(s4 + k);
            const uint32_t rem0 = len & ~15u;
            if (rem0 + threadIdx.x < len) dst_b[rem0 + threadIdx.x] = src_b[rem0 + threadIdx.x];
          } else {
            for (uint32_t k = threadIdx.x; k < len; k += blockDim.x) dst_b[k] = src_b[k];
          }
        }
      }
      __syncthreads();
      if (blockIdx.x == 0 && threadIdx.x == 0) {
        const unsigned long long tc1 = gtime();
        if (tc1 > tc0) copy_ns += (tc1 - tc0);
      }
    }
  }
  if (blockIdx.x == 0 && threadIdx.x == 0) {
    volatile tier::GateWords* gw = &G.ring->w;
    gw->wait_ns = gw->wait_ns + spin_ns;
    gw->n_wait = gw->n_wait + 1u;
    if (copy_ns > 0ull) {
      if (D.st[l].t_pull0 == 0ull) {
        D.st[l].t_pull0 = first_copy_t0;
        D.st[l].t_pull1 = first_copy_t0 + copy_ns;
      } else {
        D.st[l].t_pull1 += copy_ns;
      }
    }
    __threadfence_system();
  }
}
// ---- join (1 block): wait for the CPU items until done or the deadline, decide once per item / chunk ---------------
// Fuse bit 2 (k_post, kPost): the join is block 0 of one launch with the fallback and assemble blocks; when its decisions
// are written it releases the layer's tag (D.a6w[1]) for them, with the fallback word (D.a6w[2]) reset under it.
__device__ __forceinline__ unsigned long long a6_tag(uint32_t epoch, int l) {
  return (static_cast<unsigned long long>(epoch) << 8) | static_cast<unsigned long long>(l + 1);
}
__device__ __forceinline__ void a6_join_release(const Dev& D, unsigned long long tag) {  // thread 0, after a block barrier
  D.a6w[2] = tag << 16;
  __threadfence();
  atomicExch(&D.a6w[1], tag);
}
__device__ __forceinline__ void a6_wait(const unsigned long long* word, unsigned long long want) {  // thread 0
  while (ld_vol64(reinterpret_cast<const uint64_t*>(word)) != want) __nanosleep(64);
  __threadfence();
}
__device__ __forceinline__ void s7_gpu_cpu_handoff(const Dev& D, int l) {
  if (l == D.NL - 1 && D.hv.base && D.hv.g()->pad1[2]) {
    st_rel_sys(&D.hv.g()->window_open, 0u);
    const uint64_t nw = static_cast<uint64_t>(D.hv.g()->pad1[0]) | (static_cast<uint64_t>(D.hv.g()->pad1[1]) << 32);
    if (nw) st_rel_sys(reinterpret_cast<uint32_t*>(nw), 1u);
  }
}
template <bool kPost>
__device__ __forceinline__ void join_body(const Dev& D, const exec::WindowHeader* hdr, int l) {
  __shared__ int s_fb, s_sums, s_late;
  const int a = l % kAreas;
  const int n = D.pub_n[a];
  const unsigned long long t0 = gtime();
  if (threadIdx.x == 0) {
    *D.fb_n = 0;
    *D.n_pulls = 0;
    s_fb = 0;
    s_sums = 0;
    s_late = 0;
    D.st[l].t_join0 = t0;
  }
  __syncthreads();
  if (n == 0) {
    if (threadIdx.x == 0) {
      drain_close(D, hdr->epoch, l);  // explicit CPU0 publication, not an absent old area
      s7_gpu_cpu_handoff(D, l);
      D.st[l].t_join1 = gtime();
      if constexpr (kPost) a6_join_release(D, a6_tag(hdr->epoch, l));
    }
    return;
  }
  const uint32_t ep = hdr->epoch;
  unsigned long long budget = D.params->join_ns[n < kMaxItems ? n : kMaxItems];
  const RunFlags fl = *D.flags;
  if (fl.force == static_cast<int>(PathForce::Cpu)) budget = D.no_demand_land ? 30000000000ull : 2000000000ull;  // bounded 30 s cap: never spin ~0ull on a dead worker
  if (fl.force == static_cast<int>(PathForce::Fallback)) budget = 0ull;
  // H7: an item still running late_ns after the join start (all its rows of rank >= late_rank) is left to the next layer
  // (k_carry_inj); not in the last layer, not under the CPU-only / fallback-only checks
  const bool lj = D.late && l < D.NL - 1 && fl.force != static_cast<int>(PathForce::Cpu) &&
                 fl.force != static_cast<int>(PathForce::Fallback);
  bool elig = false;
  if (lj && static_cast<int>(threadIdx.x) < n) {
    const int j = D.pub_items[a * kMaxItems + threadIdx.x];
    elig = true;
    if (D.late_rank > 0) {
      const exec::WorkRow* wr = D.hv.rows(a, j);
      for (int q = 0; q < D.items[a * kMaxItems + j].n_rows; ++q) elig &= wr[q].rank >= D.late_rank;
    }
  }
  const unsigned long long c0 = clock64();
  constexpr unsigned long long kMaxSpinCycles = 90000000000ull;  // ~30 s ceiling at 3 GHz SM clock
  bool timed_out = false;
  for (;;) {
    const bool late_due = lj && __syncthreads_or(threadIdx.x == 0 && gtime() - t0 > D.late_ns);
    bool ok = true;
    if (static_cast<int>(threadIdx.x) < n) {
      const int j = D.pub_items[a * kMaxItems + threadIdx.x];
      ok = exec::vx_reached(ld_acq_sys(&D.hv.done_item(a, j)->by_cpu), D.ticket[a * kMaxItems + j]) || (elig && late_due);
    }
    if (__syncthreads_and(ok)) break;
    // the deadline is one thread's reading, shared by a barrier: every thread leaves the loop on the same iteration
    // (per-thread clock reads would allow subset exit before the next barrier, causing warp/block barrier divergence)
    if (__syncthreads_or(threadIdx.x == 0 && (gtime() - t0 > budget || clock64() - c0 > kMaxSpinCycles))) {
      timed_out = true;
      break;
    }
    __nanosleep(256);
  }
  // decisions (final, G3): thread per item
  if (static_cast<int>(threadIdx.x) < n) {
    const int j = D.pub_items[a * kMaxItems + threadIdx.x];
    const uint32_t t = D.ticket[a * kMaxItems + j];
    const bool force_fb = fl.force == static_cast<int>(PathForce::Fallback);
    const int NCl = D.geom->n[l];
    bool forced_any = force_fb;
    bool forced[kMaxChunks];
    for (int c = 0; c < NCl; ++c) {
      forced[c] = force_fb;
      if (fl.force == static_cast<int>(PathForce::Mix) && fl.take_prob > 0.f) {
        const uint32_t h = hash32(fl.seed ^ hash32(ep * 977u + static_cast<uint32_t>(l) * 131u + static_cast<uint32_t>(j) * 17u + static_cast<uint32_t>(c)));
        forced[c] = (h & 0xffffffu) < static_cast<uint32_t>(fl.take_prob * 16777216.f);
      }
      forced_any |= forced[c];
    }
    const bool item_done = exec::vx_reached(ld_acq_sys(&D.hv.done_item(a, j)->by_cpu), t);
    if (item_done && !forced_any) {
      D.choice_item[a * kMaxItems + j] = static_cast<uint8_t>(Source::CpuSum);
      for (int c = 0; c < NCl; ++c) D.choice_chunk[(a * kMaxItems + j) * kMaxChunks + c] = static_cast<uint8_t>(Source::CpuPartial);
      atomicAdd(&s_sums, 1);
    } else if (elig && !forced_any) {  // H7: no take, no fallback - the next layer's carry adds it (or drops it)
      D.choice_item[a * kMaxItems + j] = kSrcLate;
      atomicAdd(&s_late, 1);
    } else {
      D.choice_item[a * kMaxItems + j] = static_cast<uint8_t>(Source::None);
      const bool no_gpu_fb = D.no_demand_land && fl.force == static_cast<int>(PathForce::Cpu);
      for (int c = 0; c < NCl; ++c) {
        const bool cd = !forced[c] && exec::vx_reached(ld_acq_sys(&D.hv.done_chunk(a, j, c)->by_cpu), t);
        if (cd) {
          D.choice_chunk[(a * kMaxItems + j) * kMaxChunks + c] = static_cast<uint8_t>(Source::CpuPartial);
        } else if (no_gpu_fb) {
          st_rel_sys(&D.hv.desc(a, j, c)->take, t);
          D.choice_chunk[(a * kMaxItems + j) * kMaxChunks + c] = static_cast<uint8_t>(Source::None);
        } else {
          st_rel_sys(&D.hv.desc(a, j, c)->take, t);  // cancel hint first, then compute it ourselves (rule 3)
          D.choice_chunk[(a * kMaxItems + j) * kMaxChunks + c] = static_cast<uint8_t>(Source::Gpu);
          const int q = atomicAdd(&s_fb, 1);
          D.fb_list[q] = (j << 8) | c;
        }
      }
    }
  }
  if constexpr (kPost) __threadfence();  // this thread's choices / fallback list before the tag below
  __syncthreads();
  if (threadIdx.x == 0) {
    *D.fb_n = s_fb;
    LayerStatDev& st = D.st[l];
    st.fallback += static_cast<uint32_t>(s_fb);
    st.cpu_sums += static_cast<uint32_t>(s_sums);
    if (timed_out && fl.force == static_cast<int>(PathForce::Cpu) && D.no_demand_land) st.policy_invalid += 1u;
    if (D.lstat) D.lstat[l * 4] += static_cast<uint32_t>(s_late);
    drain_close(D, ep, l);  // choices fixed; retiring unclaimed CPU work cannot change GPU contributions
    s7_gpu_cpu_handoff(D, l);
    st.t_join1 = gtime();
    if constexpr (kPost) a6_join_release(D, a6_tag(ep, l));
  }
}
__global__ void __launch_bounds__(256) k_join(Dev D, const exec::WindowHeader* hdr, int l) {
  if (avs_rt_on(D)) return;
  join_body<false>(D, hdr, l);
}

// ---- fallback: the GPU computes the chunks it took, reading the weights from pinned RAM (SM pull into a per-CTA
// stage, then compute from VRAM). Same chunk math as the CPU (the chunk's neurons: gate/up rows, down columns, ChunkGeom),
// its own rounding. kPost: fallback block bi of nb in k_post - it waits for the join's tag, and counts itself done in
// the fallback word when its chunks are written; its chunk loop is out of line (F7: the loop, with every format's
// dequantizer, is ~140 KB that a layer without late chunks never runs - inline it sat in k_post's path).
template <bool kPost>
__device__ __forceinline__ void fallback_loop(const Dev& D, int l, const float* mixed, float* fsm, int bi, int nb, int n) {
  // fsm: [IR][2 x max_nn] gate/up results, then h
  // Same math as the CPU lane's Accum::F64: exact fp32 weights x fp32 activations summed in double, rounded once.
  const int a = l % kAreas;
  const uint32_t tg = D.t_gu[l], td = D.t_down[l];
  const int64_t gur = D.gu_row[l], dr = D.down_row[l], sgu = D.slab_gu[l];
  // L4 lane-interleaved layout check and underlying base format extraction for gate / up weights
  const bool lane_gu = vx::kern::lane::is_lane(static_cast<int>(tg));
  const int tgb = vx::kern::lane::base(static_cast<int>(tg));
  // NL3 (formats 51-53) gate / up weights have no canonical row layout; stage whole L4 groups for quant::nl3::deq32
  const bool nl3_gu = vx::kern::lane::is_nl3(static_cast<int>(tg));
  const bool nl4_gu = vx::kern::lane::is_nl4(static_cast<int>(tg));
  const int H = D.H, NC = D.NC, FS = 2 * D.geom->max_nn;
  uint8_t* stg = D.fb_stage + static_cast<int64_t>(bi) * D.fb_stage_bytes;
  for (int u = bi; u < n; u += nb) {
    const int fl = kPost ? __ldcg(&D.fb_list[u]) : D.fb_list[u];
    const int j = fl >> 8, c = fl & 255;
    const int n0 = D.geom->b[l][c], nn = D.geom->b[l][c + 1] - n0;
    if ((lane_gu || nl3_gu || nl4_gu) && (H != 2560 || ((n0 | nn) & 3))) __trap();  // lane / NL3 / NL4 groups need H==2560 & 4-row chunk bounds
    const int64_t pb = (dr * nn) / D.ff;  // the chunk's bytes of one down row
    uint8_t* sg = stg;
    uint8_t* su = stg + nn * gur;
    uint8_t* sd = stg + 2 * nn * gur;
    const ItemDev it = D.items[a * kMaxItems + j];
    const uint8_t* src = reinterpret_cast<const uint8_t*>(D.host_ptr[static_cast<int64_t>(l) * D.E + it.expert]);
    if (!src) {
      for (int r = 0; r < it.n_rows; ++r)
        for (int i = threadIdx.x; i < H; i += blockDim.x)
          D.gpu_partial[(((static_cast<int64_t>(j) * D.IR + r) * NC) + c) * H + i] = 0.0;
      continue;
    }
    // stage: gate rows [n0, n0 + nn), up rows, down pieces (2-byte words when all strides are even, else byte copy for odd MXFP4 rows)
    {
      const int64_t poff = (dr * n0) / D.ff;
      if (((gur | dr | pb | poff | sgu | static_cast<int64_t>(reinterpret_cast<uintptr_t>(src))) & 1) == 0) {
        const uint16_t* g16 = reinterpret_cast<const uint16_t*>(src + static_cast<int64_t>(n0) * gur);
        const uint16_t* u16 = reinterpret_cast<const uint16_t*>(src + sgu + static_cast<int64_t>(n0) * gur);
        uint16_t* dg = reinterpret_cast<uint16_t*>(sg);
        uint16_t* du = reinterpret_cast<uint16_t*>(su);
        const int64_t nw = nn * gur / 2;
        if (!lane_gu) {
          for (int64_t k = threadIdx.x; k < nw; k += blockDim.x) dg[k] = g16[k], du[k] = u16[k];
        } else {  // Unpack L4 lane groups via temp buffer (past down slices) into canonical rows in sg / su (block-uniform)
          uint8_t* tmp = sd + static_cast<int64_t>(H) * pb;
          uint16_t* dt = reinterpret_cast<uint16_t*>(tmp);
          for (int m = 0; m < 2; ++m) {
            const uint16_t* s16 = m ? u16 : g16;
            for (int64_t k = threadIdx.x; k < nw; k += blockDim.x) dt[k] = s16[k];
            __syncthreads();
            vx::kern::lane::canon_rows_block(tgb, tmp, nn, gur, m ? su : sg);
            __syncthreads();
          }
        }
        const int64_t pw = pb / 2;
        for (int64_t k = threadIdx.x; k < static_cast<int64_t>(H) * pw; k += blockDim.x) {
          const int64_t i = k / pw, q = k % pw;
          reinterpret_cast<uint16_t*>(sd)[k] = reinterpret_cast<const uint16_t*>(src + 2 * sgu + i * dr + poff)[q];
        }
      } else {
        const uint8_t* g8 = src + static_cast<int64_t>(n0) * gur;
        const uint8_t* u8 = src + sgu + static_cast<int64_t>(n0) * gur;
        const int64_t nb_gu = static_cast<int64_t>(nn) * gur;
        for (int64_t k = threadIdx.x; k < nb_gu; k += blockDim.x) sg[k] = g8[k], su[k] = u8[k];
        for (int64_t k = threadIdx.x; k < static_cast<int64_t>(H) * pb; k += blockDim.x) {
          const int64_t i = k / pb, q = k % pb;
          sd[k] = (src + 2 * sgu + i * dr + poff)[q];
        }
      }
    }
    __syncthreads();
    // gate / up: 2 nn dot products of H, one warp per row (lanes over 32-value groups, fixed butterfly)
    const int w = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int nr = it.n_rows;
    const exec::WorkRow* wr = D.hv.rows(a, j);
    int rrow[8];
    for (int k = 0; k < nr && k < 8; ++k) rrow[k] = wr[k].row;
    for (int row = w; row < 2 * nn; row += 8) {
      const uint8_t* base = row < nn ? sg + row * gur : su + (row - nn) * gur;
      double acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};
      for (int g = lane; g < H / 32; g += 32) {
        float wv[32];
        if (nl3_gu) vx::quant::nl3::deq32(static_cast<int>(tg), row < nn ? sg : su, row < nn ? row : row - nn, g, wv);
        else if (nl4_gu) vx::quant::nl4::deq32(static_cast<int>(tg), row < nn ? sg : su, row < nn ? row : row - nn, g, wv);
        else vx::kern::deq32_rt(tgb, base, g, wv);  // tgb = tg unless L4 (then the canonical rows staged above)
        for (int k = 0; k < nr && k < 8; ++k) {
          const float* x = mixed + static_cast<int64_t>(rrow[k]) * H + 32 * g;
          double s = 0.0;
#pragma unroll
          for (int q = 0; q < 32; ++q) s = fma(static_cast<double>(wv[q]), static_cast<double>(x[q]), s);
          acc[k] += s;
        }
      }
      for (int k = 0; k < nr && k < 8; ++k) {
        double v = acc[k];
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
        if (lane == 0) fsm[k * FS + row] = static_cast<float>(v);
      }
    }
    __syncthreads();
    for (int q = threadIdx.x; q < nr * nn; q += blockDim.x) {
      const int k = q / nn, m = q % nn;
      fsm[k * FS + m] = silu_f(fsm[k * FS + m]) * fsm[k * FS + nn + m];
    }
    __syncthreads();
    // down partial: output i = sum over the chunk's nn columns (sequential, column order)
    for (int i = threadIdx.x; i < H; i += blockDim.x) {
      double s[8] = {0, 0, 0, 0, 0, 0, 0, 0};
      for (int g = 0; g < nn / 32; ++g) {
        float t32[32];
        vx::kern::deq32_rt(static_cast<int>(td), sd + static_cast<int64_t>(i) * pb, g, t32);
        for (int k = 0; k < nr && k < 8; ++k)
          for (int q = 0; q < 32; ++q) s[k] = fma(static_cast<double>(t32[q]), static_cast<double>(fsm[k * FS + 32 * g + q]), s[k]);
      }
      for (int k = 0; k < nr && k < 8; ++k) D.gpu_partial[((static_cast<int64_t>(j) * D.IR + k) * NC + c) * H + i] = s[k];
    }
    __syncthreads();
  }
}
__device__ __noinline__ void fallback_loop_post(Dev D, int l, const float* mixed, float* fsm, int bi, int nb, int n) {
  fallback_loop<true>(D, l, mixed, fsm, bi, nb, n);
}
template <bool kPost>
__device__ __forceinline__ void fallback_body(const Dev& D, const exec::WindowHeader* hdr, int l, const float* mixed, float* fsm,
                                              int bi, int nb) {
  if constexpr (kPost) {
    if (threadIdx.x == 0) a6_wait(&D.a6w[1], a6_tag(hdr->epoch, l));
    __syncthreads();
  }
  const int n = kPost ? __ldcg(D.fb_n) : *D.fb_n;
  const unsigned long long t0 = gtime();
  if constexpr (kPost) {
    if (bi < n) fallback_loop_post(D, l, mixed, fsm, bi, nb, n);  // uniform per block
  } else {
    fallback_loop<false>(D, l, mixed, fsm, bi, nb, n);
  }
  if (bi == 0 && threadIdx.x == 0 && n > 0) {
    D.st[l].t_fb0 = t0;
    D.st[l].t_fb1 = gtime();
  }
  if constexpr (kPost) {  // this block's partials before its count in the fallback word
    __threadfence();
    __syncthreads();
    if (threadIdx.x == 0) atomicAdd(&D.a6w[2], 1ull);
  }
}
__global__ void __launch_bounds__(256) k_fallback(Dev D, const exec::WindowHeader* hdr, int l, const float* mixed) {
  if (avs_rt_on(D)) return;
  extern __shared__ float fsm[];  // [IR][2 x max_nn] gate/up results, then h
  fallback_body<false>(D, hdr, l, mixed, fsm, static_cast<int>(blockIdx.x), static_cast<int>(gridDim.x));
}

// ---- assemble: the CPU cells' expert outputs into dbuf (chunk order, chosen sources) -----------------------------
__global__ void __launch_bounds__(256) k_assemble(Dev D, const exec::WindowHeader* hdr, int l, float* dbuf) {
  if (avs_rt_on(D)) return;
  const int cell = blockIdx.y;
  if (cell / D.n_used >= hdr->n_rows) return;
  const int j = D.cell_item[cell];
  if (j == kCellDropped) {  // a pruned row (Tree windows) or a Q2-skipped cell: its expert output is 0
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < D.H) dbuf[static_cast<int64_t>(cell) * D.H + i] = 0.f;
    return;
  }
  if (j == kCellDeferGpu) {  // computed on the GPU in this layer; its output waits in dc for the target layer
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < D.H) {
      const int64_t o = static_cast<int64_t>(cell) * D.H + i;
      D.dc[static_cast<int64_t>(l % D.def_nb) * D.MR * D.n_used * D.H + o] = dbuf[o];
      dbuf[o] = 0.f;
    }
    return;
  }
  if (j < 0) return;
  const int a = l % kAreas;
  const int krow = D.cell_krow[cell];
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  const uint8_t src = D.choice_item[a * kMaxItems + j];
  if (src == kSrcLate) {  // H7: joined at the next layer (k_carry_inj), counted there
    if (i < D.H) dbuf[static_cast<int64_t>(cell) * D.H + i] = 0.f;
    return;
  }
  const int H = D.H, NC = D.NC, NCl = D.geom->n[l];  // NC: the partial arrays' stride; NCl: this layer's chunks
  if (i < H) {
    float s;
    if (src == static_cast<uint8_t>(Source::CpuSum)) {
      s = __ldcv(D.hv.sum(a, j, krow) + i);
    } else {
      double acc = 0.0;
      for (int c = 0; c < NCl; ++c) {
        const double p = D.choice_chunk[(a * kMaxItems + j) * kMaxChunks + c] == static_cast<uint8_t>(Source::Gpu)
                             ? D.gpu_partial[((static_cast<int64_t>(j) * D.IR + krow) * NC + c) * H + i]
                             : __ldcv(D.hv.partial(a, j, krow, c) + i);
        acc = c == 0 ? p : acc + p;
      }
      s = static_cast<float>(acc);
    }
    if (D.cell_def && D.cell_def[cell]) {  // a deferred row of a CPU item
      D.dc[(static_cast<int64_t>(l % D.def_nb) * D.MR * D.n_used + cell) * H + i] = s;
      dbuf[static_cast<int64_t>(cell) * H + i] = 0.f;
    } else {
      dbuf[static_cast<int64_t>(cell) * H + i] = s;
    }
  }
  if (D.flags->count_sums && blockIdx.x == 0 && threadIdx.x == 0) {
    atomicAdd(&D.asm_cnt[l * D.MR * D.n_used + cell], 1u);
    for (int c = 0; c < NCl; ++c) atomicAdd(&D.chunk_cnt[(l * D.MR * D.n_used + cell) * NC + c], 1u);
  }
}

// ---- Fuse bit 2: join + fallback + assemble in one launch -------------------------------------------------------------
// Block 0 = the join (join_body), blocks 1..nfb = the fallback CTAs (fallback_body), then one block per cell = the
// assemble: a GPU cell leaves at once, a dropped / skipped cell writes its zeros at once, a CPU cell waits for the join's
// tag (and, when the join took chunks, for every fallback block's count) and sums as k_assemble does - same sources, same
// order, same rounding. Waiting blocks only wait for lower block indices (dispatched first), so the launch always
// completes. Saves the fallback and assemble launches of every layer (most layers have no CPU item).
__global__ void __launch_bounds__(256) k_post(Dev D, const exec::WindowHeader* hdr, int l, const float* mixed, float* dbuf, int nfb) {
  if (avs_rt_on(D)) return;
  extern __shared__ float fsm[];
  __shared__ uint8_t s_src, s_cc[kMaxChunks];
  const int b = blockIdx.x;
  if (b == 0) {
    join_body<true>(D, hdr, l);
    return;
  }
  if (b <= nfb) {
    fallback_body<true>(D, hdr, l, mixed, fsm, b - 1, nfb);
    return;
  }
  const int cell = b - 1 - nfb;
  if (cell / D.n_used >= hdr->n_rows) return;
  const int j = D.cell_item[cell];
  const int H = D.H;
  if (j == kCellDropped) {  // a pruned row (Tree windows) or a Q2-skipped cell: its expert output is 0
    for (int i = threadIdx.x; i < H; i += blockDim.x) dbuf[static_cast<int64_t>(cell) * H + i] = 0.f;
    return;
  }
  if (j == kCellDeferGpu) {  // computed on the GPU in this layer; its output waits in dc for the target layer
    for (int i = threadIdx.x; i < H; i += blockDim.x) {
      const int64_t o = static_cast<int64_t>(cell) * H + i;
      D.dc[static_cast<int64_t>(l % D.def_nb) * D.MR * D.n_used * H + o] = dbuf[o];
      dbuf[o] = 0.f;
    }
    return;
  }
  if (j < 0) return;
  const int a = l % kAreas;
  const int NC = D.NC, NCl = D.geom->n[l];
  if (threadIdx.x == 0) {
    const unsigned long long tag = a6_tag(hdr->epoch, l);
    a6_wait(&D.a6w[1], tag);
    if (__ldcg(D.fb_n) > 0) a6_wait(&D.a6w[2], (tag << 16) + static_cast<unsigned long long>(nfb));
    s_src = __ldcg(&D.choice_item[a * kMaxItems + j]);
  }
  __syncthreads();  // after thread 0's acquire: the join's choices (read through L2)
  if (static_cast<int>(threadIdx.x) < NCl) s_cc[threadIdx.x] = __ldcg(&D.choice_chunk[(a * kMaxItems + j) * kMaxChunks + threadIdx.x]);
  __syncthreads();
  const int krow = D.cell_krow[cell];
  const uint8_t src = s_src;
  if (src == kSrcLate) {  // H7: joined at the next layer (k_carry_inj), counted there
    for (int i = threadIdx.x; i < H; i += blockDim.x) dbuf[static_cast<int64_t>(cell) * H + i] = 0.f;
    return;
  }
  const bool cdef = D.cell_def && D.cell_def[cell];  // a deferred row of a CPU item (its output waits in dc)
  auto put = [&](int i, float s) {
    if (cdef) {
      D.dc[(static_cast<int64_t>(l % D.def_nb) * D.MR * D.n_used + cell) * H + i] = s;
      dbuf[static_cast<int64_t>(cell) * H + i] = 0.f;
    } else {
      dbuf[static_cast<int64_t>(cell) * H + i] = s;
    }
  };
  if (D.a6 & 32) {
    // a6 bit 32: issue kV host-mapped loads per thread ahead of stores to avoid per-iteration PCIe read-after-write serialization - the
    // loop below waits one PCIe round trip per step (its store may alias the next load). Same sources, order, rounding.
    constexpr int kV = 8;
    const int nt = blockDim.x;
    for (int i0 = threadIdx.x; i0 < H; i0 += nt * kV) {
      float s[kV];
      if (src == static_cast<uint8_t>(Source::CpuSum)) {
        const float* sum = D.hv.sum(a, j, krow);
#pragma unroll
        for (int u = 0; u < kV; ++u) {
          const int i = i0 + u * nt;
          s[u] = i < H ? __ldcv(sum + i) : 0.f;
        }
      } else {
        double acc[kV];
#pragma unroll
        for (int u = 0; u < kV; ++u) acc[u] = 0.0;
        for (int c = 0; c < NCl; ++c) {
          const bool g = s_cc[c] == static_cast<uint8_t>(Source::Gpu);
          const double* part = D.hv.partial(a, j, krow, c);
          const double* gp = D.gpu_partial + ((static_cast<int64_t>(j) * D.IR + krow) * NC + c) * H;
#pragma unroll
          for (int u = 0; u < kV; ++u) {
            const int i = i0 + u * nt;
            if (i < H) {
              const double p = g ? __ldcg(gp + i) : __ldcv(part + i);
              acc[u] = c == 0 ? p : acc[u] + p;
            }
          }
        }
#pragma unroll
        for (int u = 0; u < kV; ++u) s[u] = static_cast<float>(acc[u]);
      }
#pragma unroll
      for (int u = 0; u < kV; ++u) {
        const int i = i0 + u * nt;
        if (i < H) put(i, s[u]);
      }
    }
  } else {
    for (int i = threadIdx.x; i < H; i += blockDim.x) {
      float s;
      if (src == static_cast<uint8_t>(Source::CpuSum)) {
        s = __ldcv(D.hv.sum(a, j, krow) + i);
      } else {
        double acc = 0.0;
        for (int c = 0; c < NCl; ++c) {
          const double p = s_cc[c] == static_cast<uint8_t>(Source::Gpu)
                               ? __ldcg(&D.gpu_partial[((static_cast<int64_t>(j) * D.IR + krow) * NC + c) * H + i])
                               : __ldcv(D.hv.partial(a, j, krow, c) + i);
          acc = c == 0 ? p : acc + p;
        }
        s = static_cast<float>(acc);
      }
      put(i, s);
    }
  }
  if (D.flags->count_sums && threadIdx.x == 0) {
    atomicAdd(&D.asm_cnt[l * D.MR * D.n_used + cell], 1u);
    for (int c = 0; c < NCl; ++c) atomicAdd(&D.chunk_cnt[(l * D.MR * D.n_used + cell) * NC + c], 1u);
  }
}

// ---- defer stream: the layer's tail-only experts into the defer slots, yielding the link to demand pulls ----------
// Before each 64 KB piece a CTA waits while the running layer has demand pulls planned and not yet joined (n_pulls, as
// the g2_yield refill), at most yield_ns per piece; pieces are spread over the CTAs as in k_pull. The S1 expert kernels
// then compute the deferred cells from these slots (and from pinned RAM in place for experts beyond the slots).
__global__ void __launch_bounds__(256) k_defer_pull(Dev D, int l, uint32_t yield_ns) {
  const unsigned long long t0 = gtime();
  const int sl = l % D.def_nb;
  const int n = D.dn[sl];
  const PullJob* jobs = D.djob + static_cast<int64_t>(sl) * D.n_dslot;
  constexpr uint32_t kChunk = 64 * 1024;
  int total_units = 0;
  for (int i = 0; i < n; ++i) total_units += static_cast<int>((jobs[i].bytes + kChunk - 1) / kChunk);
  for (int u = blockIdx.x; u < total_units; u += gridDim.x) {
    if (threadIdx.x == 0) {
      const unsigned long long w0 = gtime();
      while (*reinterpret_cast<const volatile int32_t*>(D.n_pulls) != 0 && gtime() - w0 < yield_ns) __nanosleep(1000);
    }
    __syncthreads();
    int i = 0, base = 0;
    for (; i < n; ++i) {
      const int nu = static_cast<int>((jobs[i].bytes + kChunk - 1) / kChunk);
      if (u < base + nu) break;
      base += nu;
    }
    const PullJob& j = jobs[i];
    const uint32_t off = static_cast<uint32_t>(u - base) * kChunk;
    const uint32_t len = min(kChunk, j.bytes - off);
    const uint8_t* src_b = reinterpret_cast<const uint8_t*>(j.src + off);
    uint8_t* dst_b = reinterpret_cast<uint8_t*>(j.dst + off);
    if (((reinterpret_cast<uintptr_t>(src_b) | reinterpret_cast<uintptr_t>(dst_b)) & 15u) == 0u) {
      const uint4* s4 = reinterpret_cast<const uint4*>(src_b);
      uint4* d4 = reinterpret_cast<uint4*>(dst_b);
      for (uint32_t k = threadIdx.x; k < len / 16; k += blockDim.x) d4[k] = __ldcs(s4 + k);
      const uint32_t rem0 = len & ~15u;
      if (rem0 + threadIdx.x < len) dst_b[rem0 + threadIdx.x] = src_b[rem0 + threadIdx.x];
    } else {
      for (uint32_t k = threadIdx.x; k < len; k += blockDim.x) dst_b[k] = src_b[k];
    }
  }
  if (blockIdx.x == 0 && threadIdx.x == 0 && n > 0) {
    D.dtime[l * 4 + 0] = t0;
    D.dtime[l * 4 + 1] = gtime();
  }
}

// ---- carry: the deferred contributions of source layers [s0, s1] into this layer's MoE output, through each row's
// rank-0 cell (computed in every layer, router weight >= 1 / n_used): dbuf[r, 0] += sum_s sum_k w * d / wts[r, 0], so
// the combine's w0 * dbuf[r, 0] adds them (to rounding) to the routed and shared outputs. Sources and ranks ascending.
__global__ void __launch_bounds__(256) k_carry_add(Dev D, const exec::WindowHeader* hdr, int s0, int s1, const float* wts,
                                                   float* dbuf) {
  const int r = blockIdx.y, i = blockIdx.x * blockDim.x + threadIdx.x;
  if (r >= hdr->n_rows || i >= D.H) return;
  const int NU = D.n_used;
  float acc = 0.f;
  bool any = false;
  for (int s = s0; s <= s1; ++s) {
    const int64_t base = static_cast<int64_t>(s % D.def_nb) * D.MR * NU + static_cast<int64_t>(r) * NU;
    for (int k = 0; k < NU; ++k) {
      const float w = D.dw[base + k];
      if (w != 0.f) acc = fmaf(w, D.dc[(base + k) * D.H + i], acc), any = true;
    }
  }
  if (any) dbuf[static_cast<int64_t>(r) * NU * D.H + i] += acc / wts[r * NU];
}

// ---- Deferred / late-CPU carry: deferred outputs into the streams with each source layer's FFN injection weights,
// hyper_s[r] += inj_s(src)[r] * sum_k w * d - what the source layer's combine would have added (the combine adds y * inj_s:
// ops.cuh moe_combine_kernel). Tail-defer (tdef_inj): the tail cells of source layers [s0, s1]. Late CPU: the CPU items layer l - 1
// left to this layer (choice kSrcLate; their rows, weights and sums are still in the area, rewritten only at layer l + 3).
// One CTA per row, so each cell is decided once: a CPU-queue cell / late item done -> its result; else cancel (queue) or
// take every chunk (late item: the workers skip the rest) and the cell is lost. Fixed slots (group = source, then rank)
// keep the sum order. Then the layer saves its own injection weights (inj holds them from hc_mix(hc_ffn) to the combine).
__global__ void __launch_bounds__(256) k_carry_inj(Dev D, const exec::WindowHeader* hdr, int l, int s0, int s1,
                                                   const float* inj, float* hyper) {
  if (avs_rt_on(D)) return;
  constexpr int kG = 5, kK = 16;  // groups: up to 4 tail-defer source layers, then late-CPU layer l - 1; ranks < 16
  __shared__ float s_w[kG * kK];
  __shared__ const float* s_p[kG * kK];
  __shared__ int s_any;
  const int r = blockIdx.x;
  if (r >= hdr->n_rows) return;
  const int NU = D.n_used, H = D.H, HC = D.HC;
  const int ns = D.tdef_inj && s1 >= s0 ? s1 - s0 + 1 : 0;
  const bool lt = D.late && l >= 1;
  for (int q = threadIdx.x; q < kG * kK; q += blockDim.x) s_w[q] = 0.f;
  if (threadIdx.x == 0) s_any = 0;
  __syncthreads();
  for (int q = threadIdx.x; q < ns * NU; q += blockDim.x) {
    const int si = q / NU, k = q % NU, s = s0 + si;
    const int64_t b = static_cast<int64_t>(s % D.def_nb) * D.MR * NU + static_cast<int64_t>(r) * NU + k;
    float w = D.dw[b];
    const float* p = D.dc + b * H;
    if (w != 0.f && D.dq) {
      const int slot = D.dq_cell[b];
      if (slot >= 0) {
        const uint32_t tg = D.dq_ctag[b];
        DqSlot* qs = D.dq + slot;
        if (ld_acq_sys(&qs->done) == tg) {
          p = D.dq_res + static_cast<int64_t>(slot) * H;
          atomicAdd(&D.dstat[s * 8 + 6], 1u);
        } else {
          st_rel_sys(&qs->cancel, tg);
          w = 0.f;
          atomicAdd(&D.dstat[s * 8 + 7], 1u);
        }
      }
    }
    s_w[si * kK + k] = w;
    s_p[si * kK + k] = p;
    if (w != 0.f) s_any = 1;
  }
  if (lt) {  // H7: the items layer l - 1 left late
    const int ls = l - 1, a = ls % kAreas, n = D.pub_n[a], NCs = D.geom->n[ls];
    for (int x = threadIdx.x; x < n; x += blockDim.x) {
      const int j = D.pub_items[a * kMaxItems + x];
      if (D.choice_item[a * kMaxItems + j] != kSrcLate) continue;
      const uint32_t t = D.ticket[a * kMaxItems + j];
      const exec::WorkRow* wr = D.hv.rows(a, j);
      const int nr = D.items[a * kMaxItems + j].n_rows;
      for (int q = 0; q < nr; ++q) {
        if (wr[q].row != r) continue;
        const int k = wr[q].rank;
        if (exec::vx_reached(ld_acq_sys(&D.hv.done_item(a, j)->by_cpu), t)) {
          s_w[(kG - 1) * kK + k] = wr[q].weight;
          s_p[(kG - 1) * kK + k] = D.hv.sum(a, j, q);
          s_any = 1;
          atomicAdd(&D.lstat[ls * 4 + 1], 1u);
        } else {
          for (int c = 0; c < NCs; ++c) st_rel_sys(&D.hv.desc(a, j, c)->take, t);  // the rest is skipped: the cell is lost
          atomicAdd(&D.lstat[ls * 4 + 2], 1u);
        }
        if (D.flags->count_sums) {  // decided once here (its layer's assemble wrote zeros and did not count it)
          const int64_t ci = static_cast<int64_t>(ls) * D.MR * NU + static_cast<int64_t>(r) * NU + k;
          atomicAdd(&D.asm_cnt[ci], 1u);
          for (int c = 0; c < NCs; ++c) atomicAdd(&D.chunk_cnt[ci * D.NC + c], 1u);
        }
      }
    }
  }
  __syncthreads();
  if (s_any)
    for (int i = threadIdx.x; i < H; i += blockDim.x) {
      float add[4] = {0.f, 0.f, 0.f, 0.f};
      for (int g = 0; g < kG; ++g) {
        if (g < kG - 1 ? g >= ns : !lt) continue;
        float acc = 0.f;
        bool any = false;
        for (int k = 0; k < NU; ++k) {
          const float w = s_w[g * kK + k];
          if (w != 0.f) acc = fmaf(w, __ldcv(s_p[g * kK + k] + i), acc), any = true;
        }
        if (!any) continue;
        const int src = g < kG - 1 ? s0 + g : l - 1;
        const float* js = D.inj_save + (static_cast<int64_t>(src % D.inb) * D.MR + r) * HC;
        for (int h = 0; h < HC; ++h) add[h] = fmaf(acc, js[h], add[h]);
      }
      for (int h = 0; h < HC; ++h) hyper[static_cast<int64_t>(r) * HC * H + static_cast<int64_t>(h) * H + i] += add[h];
    }
  if (l < D.NL - 1 && static_cast<int>(threadIdx.x) < HC)
    D.inj_save[(static_cast<int64_t>(l % D.inb) * D.MR + r) * HC + threadIdx.x] = inj[r * HC + threadIdx.x];
}

// ---- diagnostics (diag=1): one timestamp into the layer's stats (a 1-thread launch on the main stream) ----------
__global__ void k_stamp(unsigned long long* t) { *t = gtime(); }

// ---- grade-2 refills on the window tail (side stream, 1 CTA): pop a victim of the item's class, copy, log ----------
template <bool Deferred>
__global__ void __launch_bounds__(256) k_g2_pull(Dev D, const exec::WindowHeader* hdr) {
  if (avs_rt_on(D)) return;
  __shared__ uint64_t s_dst;
  __shared__ int s_slot;
  const int n = *D.g2_n;
  const uint32_t ep = hdr->epoch;
  int done = 0;
  for (int i = 0; i < n; ++i) {
    PullJob j = D.g2[i];
    const int c = D.g2_cls[i];
    if (threadIdx.x == 0) {
      s_dst = 0;
      const int64_t ix = static_cast<int64_t>(j.layer) * D.E + j.expert;
      bool landed = D.vram_ptr[ix] != 0;
      for (int q = 0; q < min(D.land_n[j.layer], kMaxLand) && !landed; ++q) landed = D.land[j.layer * kMaxLand + q].expert == j.expert;
      if (D.pf_slots)  // a promoted prefetch lands it at this window's end
        for (int q = 0; q < min(D.pfl_n[j.layer], kMaxPf) && !landed; ++q)
          landed = D.pfl[j.layer * kMaxPf + q].expert == j.expert && D.pfl[j.layer * kMaxPf + q].kind == kPfPromoted;
      const int top = D.vic_top[c];
      if (!landed && top > 0) {
        D.vic_top[c] = top - 1;
        s_dst = D.vic_ptr[c * kMaxVic + top - 1];
        s_slot = D.vic_slot[c * kMaxVic + top - 1];
      }
    }
    __syncthreads();
    if (s_dst) {
      if constexpr (!Deferred) {
        const uint4* s4 = reinterpret_cast<const uint4*>(j.src);
        uint4* d4 = reinterpret_cast<uint4*>(s_dst);
        for (uint32_t k = threadIdx.x; k < j.bytes / 16; k += blockDim.x) d4[k] = __ldcs(s4 + k);
        __threadfence();
        __syncthreads();
      }
      if (threadIdx.x == 0) {
        LandEntry le;
        le.expert = j.expert;
        le.cls = static_cast<int16_t>(c);
        le.kind = Deferred ? 4 : 3;
        le.slot = s_slot;
        le.flag = ep;
        le.ptr = s_dst;
        le.layer = j.layer;
        le.pad = 0;
        D.g2land[done] = le;
      }
      ++done;
    }
    __syncthreads();
  }
  if (threadIdx.x == 0) *D.g2_n = done;  // copied/reserved count (the report reads g2land[0..done))
}

// One stage-owned batch, outside the captured graph. Neither jobs nor its fixed RAM sources change until the
// completion event. This kernel touches no per-window Dev/HostCtl/HostRep state or device table.
__global__ void __launch_bounds__(256) k_g2_refill(const PullJob* jobs, int n) {
  for (int i = 0; i < n; ++i) {
    const PullJob j = jobs[i];
    const uint4* s4 = reinterpret_cast<const uint4*>(j.src);
    uint4* d4 = reinterpret_cast<uint4*>(j.dst);
    for (uint32_t k = threadIdx.x; k < j.bytes / 16; k += blockDim.x) d4[k] = __ldcs(s4 + k);
    __syncthreads();
  }
}

// Background refill batch that yields PCIe link bandwidth to active demand pulls (StageConfig::g2_yield): before each 64 KB
// piece it waits while the running window's current layer has demand pulls planned and not yet joined (*busy = the
// stage's n_pulls: k_plan counts them, k_join and the window-begin kernel reset it), at most yield_ns per piece (a guard
// against a stalled window; a refill never blocks anything). So the copy runs between windows and in layers without
// pulls. Same bytes, same destination: the published result is unchanged, only when it lands.
// When pf_slots is active, background refills also yield to lookahead prefetch copies (busy2 = pf_busy): demand > prefetch > refill.
__global__ void __launch_bounds__(256) k_g2_refill_yield(const PullJob* jobs, int n, const int32_t* busy, uint32_t yield_ns,
                                                         const int32_t* busy2) {
  constexpr uint32_t kPiece = 64 * 1024 / 16;
  for (int i = 0; i < n; ++i) {
    const PullJob j = jobs[i];
    const uint4* s4 = reinterpret_cast<const uint4*>(j.src);
    uint4* d4 = reinterpret_cast<uint4*>(j.dst);
    const uint32_t n16 = j.bytes / 16;
    for (uint32_t p0 = 0; p0 < n16; p0 += kPiece) {
      if (threadIdx.x == 0) {
        const unsigned long long t0 = gtime();
        while ((*reinterpret_cast<const volatile int32_t*>(busy) != 0 || (busy2 && *reinterpret_cast<const volatile int32_t*>(busy2) != 0)) &&
               gtime() - t0 < yield_ns)
          __nanosleep(1000);
      }
      __syncthreads();
      const uint32_t pe = min(n16, p0 + kPiece);
      for (uint32_t k = p0 + threadIdx.x; k < pe; k += blockDim.x) d4[k] = __ldcs(s4 + k);
    }
    __syncthreads();
  }
}

// ---- window end: the report for the host (1 block) ------------------------------------------------------------------
__global__ void __launch_bounds__(512) k_window_end(Dev D, HostRep* rep) {
  if (avs_rt_on(D)) return;
  const int t = threadIdx.x;
  for (int l = t; l < D.NL; l += blockDim.x) {
    rep->st[l] = D.st[l];
    rep->land_n[l] = D.land_n[l] < kMaxLand ? D.land_n[l] : kMaxLand;
  }
  for (int i = t; i < D.NL * kMaxLand; i += blockDim.x) rep->land[i / kMaxLand][i % kMaxLand] = D.land[i];
  for (int i = t; i < D.NL * 16; i += blockDim.x) rep->used_bits[i / 16][i % 16] = D.used_bits[i];
  for (int c = t; c < D.n_cls; c += blockDim.x) rep->vic_top[c] = D.vic_top[c];
  if (D.pf_slots) {
    for (int l = t; l < D.NL; l += blockDim.x) rep->pfl_n[l] = min(D.pfl_n[l], kMaxPf);
    for (int i = t; i < D.NL * kMaxPf; i += blockDim.x) rep->pfl[i / kMaxPf][i % kMaxPf] = D.pfl[i];
    for (int i = t; i < kMaxCls * 2 * kMaxPf; i += blockDim.x) rep->pfr_slot[i] = D.pfr_slot[i];
  }
  if (t == 0) rep->g2_n = *D.g2_n;
  for (int i = t; i < kMaxG2; i += blockDim.x) rep->g2land[i] = D.g2land[i];
  if (D.mrh)
    for (int i = t; i < D.NL * 32; i += blockDim.x) rep->mrh[i / 32][i % 32] = D.mrh[i];
  if (D.tdef)
    for (int i = t; i < D.NL * 8; i += blockDim.x) {
      rep->dstat[i / 8][i % 8] = D.dstat[i];
      if (i < D.NL * 4) rep->dtime[i / 4][i % 4] = D.dtime[i];
    }
  if (D.late)
    for (int i = t; i < D.NL * 4; i += blockDim.x) rep->lstat[i / 4][i % 4] = D.lstat[i];
  if (D.flags->count_sums) {
    __shared__ uint32_t bad;
    if (t == 0) bad = 0;
    __syncthreads();
    for (int i = t; i < D.NL * D.MR * D.n_used; i += blockDim.x) {
      const uint32_t c = D.asm_cnt[i];
      if (c != D.exp_cnt[i]) atomicAdd(&bad, 1u);  // a CPU cell assembled 0 or 2+ times, or a GPU cell assembled at all
      const int ncl = D.geom->n[i / (D.MR * D.n_used)];  // the cell's layer's chunks
      for (int q = 0; q < ncl; ++q)
        if (D.chunk_cnt[i * D.NC + q] != c) atomicAdd(&bad, 1u);
    }
    __syncthreads();
    if (t == 0) rep->cnt_bad += bad;
  }
}

}  // namespace gpu
}  // namespace vx::offload

#include "offload/moe_stage_host.cuh"
