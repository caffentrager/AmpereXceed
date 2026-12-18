#pragma once
// S2 speculation on the GPU (module 4f): verify windows with chain / tree rows, commit / rollback, prefill as certain
// chains, and the MTP drafter (all experts resident, small draft head). Host-only header; the implementation lives in
// the engine's translation unit (src/spec/engine_track.cuh, included through src/gpu/tracks.cuh) so it
// can launch the S1 kernels and its own (src/spec/tree_ops.cuh) on the engine's weights and state pools.
//
// One round for a set of requests:
//   draft()  -> per request a DraftTree rooted at the request's next input token (MTP pass 0 = the true steps of the
//               tokens committed since the last round, then one MTP pass per tree level, batched over requests)
//   verify() -> one window: per request the root (certain row: it is kept whatever happens) + the tree's nodes
//               (speculative rows); per row the argmax, and logits when sampling
//   (host) -> verify_tree per request (tree.h): accepted path + final token - or, with the device sampler (
//               SpecConfig::device_sampler and a VerifyItem with its sampler), the walk runs on the device after the
//               Head step and the host reads one exec::VerifyOut per request (VerifyOut::walk)
//   commit() -> the accepted path's KV / indexer / PLE / conv history / GDN state (replay) into the committed state;
//               the rest of the window's scratch is dropped (rollback = nothing to undo)
#include <array>
#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <vector>

#include "gpu/engine.h"
#include "spec/dmtp_policy.h"
#include "spec/drafter_file.h"
#include "spec/sampler.h"
#include "spec/tree.h"
#include "vision/vision_types.h"

namespace vx::multi { class MultiEngine; }
namespace vx::spec::internal { struct PipelineCaller; }

namespace vx::spec {

// Per-call producer selection only. Existing preserves the configured path;
// CertainChain uses the existing certain-row path. Explicit S4 requires an available whole-engine S4 producer.
enum class PrefillRoute { Existing, CertainChain, S4 };

struct SpecConfig {
  int max_rows = 32;           // largest window (verify rows of every request, or a prefill chunk)
  int max_req = 4;             // requests per window
  int max_save = 16;           // GDN frontier slots (branch points) per window
  int staging_slots = 96;      // miss staging slots per layer; more misses are read in place from pinned RAM
  std::string drafter;         // drafter file (.vxd, GGUF v3); "" = no MTP
  std::string drafter_fingerprint;  // expected fingerprint ("" = any)
  std::string draft_vocab;     // sorted 65536 global IDs; "" keeps the entire file head
  bool check_draft_vocab = false;  // check command only: device row bytes, map and scatter fixture
  bool mtp_joint_norm = true;  // RMS over all 4 x H streams (vLLM mtp.py) or per stream (--mtp-norm stream)
  bool draft_with_main_head = false;  // draft with the exact Q6_K head instead of the file's small head
  int mtp_max_rows = 32;       // rows per MTP pass
  int draft_topk = 10;         // candidates per drafted node read back (deterministic trees)
  bool commit_pass0 = true;       // commit issues the next pass 0 (check 28/28 and
                                  // ds-only 32/32 incl. N=2 bitwise); false = diagnosis / A-B only
  bool tree_attn_serial = false;  // diagnosis / A-B: the serial tree attention even where S1 decode uses dense2's split kernel
  int gdn_fork = 15;            // R buckets (mask 1 / 2 / 4 / 8) whose GDN layers run the a/b and z projections on the shared
                                // expert's stream beside qkv + conv (Strata 8183c6b6 GDN stream fork, MIT (c) 2026 Niko1221 and the Strata contributors); same kernels: bits unchanged;
                                // default all buckets, 0 = the serial GDN inputs
  int qsa_fork = 15;            // R buckets (mask 1 / 2 / 4 / 8): a QSA layer's k, v and indexer projections on the shared
                                // expert's stream beside the q projection, the raw-key ring there after the prep (joined before
                                // the output projection); main windows and MTP passes; same kernels: bits unchanged; 0 = serial
  int shared_fork = 15;         // R buckets: the shared expert's down on its stream after gate/up + silu (S3 shared_async, the
                                // combine not fused into it), and the MTP pass's shared expert beside its routed experts; 0 = off
  std::string draft_pph;        // .vxpph preview basis in place of the compact draft head ("" = the compact head)
  bool qsa_short = false;        // short-context graph variant (no indexer query / scores when every row selects all)
  bool qsa_long = false;         // long-context graph variant (shared-prefix QSA scores; start-up threshold per bucket)
  int qsa_fold = 0;             // QSA steps: 1 = S graphs skip the select (part counts its tokens), 2 = + 2 CTAs/SM part elsewhere
  bool mtp_attn_c16 = false;    // MTP pass attention in 16-token chunks (R x chunks within the partial buffers)
  bool mtp_in_fuse = false;     // MTP pass embed+enorm and gather+hnorm as one kernel each (same bits)
  bool mtp_miss_skip = false;   // an MTP pass skips its LRU misses (weight 0, row rescaled), pulls beside the pass
  bool topk_mapped = false;      // draft top-k written to mapped pinned memory by the kernel (no D2H copy nodes)
  std::string mtp_route_log;    // diagnosis: append each MTP pass's routed expert ids to this file ("" = off; adds a read-back)
  int mtp_resident = -1;        // MTP routed experts kept in VRAM slots (LRU over passes, misses pulled from mapped host memory
                                // inside the pass, same bytes: bits unchanged); the freed VRAM goes to S3's cells; >= n_expert = all;
                                // < 0 = the registry decides (entry mtp_resident/lru: <= 24 GB class cards, 448 slots)
  int ple_ahead = 0;            // PLE rows read ahead on the SSD queue (one-step read-ahead): 0 = a main window gathers
                                // its rows in fill, as before; 1 = fill queues them and they are gathered at the graph launch,
                                // after S3's before_launch; 2 = 1 + the next root's rows at commit and every drafted node's rows
                                // right after the drafter pass that made it. Same rows and bytes: the window input is unchanged
  int diag_s1 = 0;              // diagnosis: S1 kernels in place of S2's (1 gdn conv, 2 gdn step, 4 qsa, 8 ple, 16 moe plan);
                                // valid only for windows of single certain rows (S1 kernels write the committed state)
  double prune_lambda_mb = 8.0;  // miss-aware pruning: MB of misses one expected accepted token is worth (S3 prices later)
  bool device_sampler = false;  // sampled drafts and the acceptance walk on the device (dsampler_dev.cuh); DRY and
                                // non-Philox deciders stay on the host path
  bool stage_ts = false;        // diagnosis: GPU stamps at the main window's layer stage boundaries (untraced)
  bool gap_ts = false;          // diagnosis: host wall time of the decode cycle by phase (steady_clock only)
  bool s3_prune = true;         // miss-aware pruning of Tree windows through S3's plan; false = the
                                // old unconnected view (`@lambda` policies then run unpruned with S3 on)
  int topk_parts = 0;           // gap work: the drafter top-k softmax over this many vocabulary slices per row + a merge
                                // (same tokens, p within a few ulps); 0 = one block per row (topk_softmax_kernel)
  bool commit_sync = true;      // false = commit does not wait for its kernels when the caller says
                                // another window follows (stream order keeps them ahead of pass 0 and the drafter; collect_pass0
                                // and the next verify sync before the staging is written again); the last commit always waits
  bool after_late = false;      // a verify window's S3 after_sync runs in commit right after the
                                // commit kernels and pass 0 are issued (the GPU starts them first); same stage call order
  int batch_adapt = -1;         // MTP batch adaptation mode (-1 = read VX_MTP_BATCH_ADAPT, default 1)
  int fuse_chain = 0;           // Adjacent small kernel fusion mask (1=gdn_conv_hist, 2=qsa_prep_ring, 4=ple_conv_ring, 8=embed_pruned; 0 = use VX_FUSE_CHAIN env / default 15 in Default non-reproducible mode; 0x100 | mask = explicit override)
  int l1_pw = -1;               // L1: S7 window overlap mode override (-1 = auto from VX_L1_PW / pipeline topology)
  bool l1_pw_auto = false;      // true when l1_pw was resolved automatically
  bool pp_lanes_budget = false; // pre-budget & allocate per-slot PP-lane rollback snapshots in pw_alloc()
  int pf_short_max = -1;        // runtime short-prefill certain-chain cap (< 0 = use pf_short_max_tokens env/default 32)
  int32_t special_token_start = -1;  // first control/special token id excluded from relaxed acceptance (< 0 = derive from GGUF tokenizer)
  bool allow_dflash2 = true;         // false disables env-configured DFlash2/DMTP sessions (--no-drafter, --draft 0, exact/reproducible)
  std::string pp_fallback_drafter;   // auto-resolved MTP drafter to restore if final multi-GPU plan cannot attach standalone DFlash2
  std::string pp_fallback_draft_vocab;
  bool auto_max_rows = false;        // true when max_rows was auto-selected (safe to clamp <= 64 if final PP/Hybrid plan activates S3)
  std::vector<uint32_t> lang_guard_ban_bits;      // optional packed 1-bit hard foreign-script ban mask (empty = off)
  std::vector<uint32_t> lang_guard_en_soft_bits;  // optional packed 1-bit Korean-only soft English prose penalty mask (empty = off)
  bool lang_guard_standby = false;                // true when masks are preloaded for per-request overrides (base graphs skip kernel until active)
  // Resolved DFlash2/DMTP policy & per-rank footprint propagated from planner/pipeline -> create_session() -> DFlash2Engine::init().
  dflash2::DraftPlanOverride dflash2_plan;
  dflash2::ModelFootprintHint dflash2_model_hint;
  int dflash2_ep_world = 1;
  std::vector<int> dflash2_tp_devices;  // CUDA device indices in the terminal TP+EP group (for dedicated-aux detection)
};

struct RowOut {
  int32_t argmax = -1;         // greedy token of the row (ties: lower id)
  std::vector<float> logits;   // when requested
  bool pruned = false;         // dropped by miss-aware pruning during the window (no valid result)
};

struct VerifyItem {
  int req = -1;
  const DraftTree* tree = nullptr;  // root token = the request's next input token
  bool want_logits = false;         // copy every live row's logits (sampling); else argmax only
  bool allow_pruning = false;       // miss-aware pruning of deterministic candidates
  // device sampler: the request's sampler and its committed state before the root token; the walk's Philox seed
  // (the seed of the request's PhiloxDecider). Set cfg to run the walk on the device (SpecConfig::device_sampler).
  const SamplerConfig* cfg = nullptr;
  const SamplerState* st = nullptr;
  uint64_t seed = 0;
  float relax_r = -1.f;           // per-window override (e.g. prose); negative uses cfg->relax_r
  bool suppress_overlap = false;  // disable speculative next-window overlap for this window
};
// The device walk of one request: accepted draft nodes (root excluded) and the token after them.
struct WalkResult {
  bool done = false;                // false: not decided on the device (kVerifyHost) - the caller samples on the host
  std::vector<int32_t> path;        // node indices
  int32_t bonus = -1;
  uint32_t flags = 0;               // exec::kVerify*
  int32_t relaxed = 0;             // accepted non-argmax drafts
};
struct VerifyOut {
  std::vector<std::vector<RowOut>> nodes;  // [item][tree node]
  double ms = 0;                           // window time (GPU events around the graph)
  int rows = 0;
  uint64_t misses = 0, miss_bytes = 0, overflow = 0, pruned_rows = 0, cells = 0;  // this window, all layers
  std::vector<WalkResult> walk;            // [item] with the device sampler (empty otherwise)
  double post_ms = 0;                      // host time from the end of the window graph to the return (sampler, copies)
  double sampler_gpu_ms = 0;               // device sampler kernels (build + walk), GPU events
  uint64_t d2h_bytes = 0;                  // bytes read back after the window (argmax, pruned flags, VerifyOut / logits)
};

struct WindowStats {
  uint64_t windows = 0, rows = 0, misses = 0, miss_bytes = 0, overflow = 0, pruned_rows = 0, cells = 0;
  uint64_t pass0_taken = 0;  // drafts whose pass 0 came from the commit
  uint64_t qsa_long_main = 0, qsa_long_mtp = 0;  // launches of the long-context graph variant (windows, MTP passes)
  uint64_t qsa_main_graphs[3] = {}, qsa_f1_graphs[3] = {}, qsa_f4_graphs[3] = {};  // completed standalone main graphs, S / M / L; no capture counts
  uint64_t h7_kv_graphs[3] = {}, h7_kv_pairs[3] = {};  // completed main graphs with nodes / executed merged K/V pairs, S / M / L
  uint64_t h6_u_graphs[4] = {}, h6_u_pairs[4] = {};  // completed main graphs / paired nodes, kernel T1/2/3/4
  uint64_t h8_t4_graphs = 0, h8_t4_nodes = 0, h8_t4_contract_fallback = 0;  // actual completed main graph T4 paths
  uint64_t h8_m6_graphs[4] = {}, h8_m6_nodes[4] = {};  // actual completed main graph T1/2/3/4 paths
  // Floor evidence after successful standalone main-graph completion; pipeline, eager and MTP are not counted.
  uint64_t floor_main_graphs[4] = {}, g5_late_graphs[4] = {}, g5_late_layers[4] = {};  // mask classes 1 / 2 / 4 / 8
  uint64_t h5_norm2s_graphs[5] = {}, h5_norm2s_nodes[5] = {};  // actual kernel T 1 / 2 / 3 / 4 / 8, not live row counts
  // Completed graphs only for the two S4 known-HCH callback sites, S/M/L classes, since load or last reset_stats().
  // Full includes OFF/unsupported fallback; prefix does not produce router/root/head outputs. Other MTP calls are not counted.
  struct MtpHchWork {
    uint64_t graphs[3] = {}, rows[3] = {}, bucket_rows[3] = {};
    double ms = 0;  // the existing graph event interval, already included in draft_ms()
  } mtp_hch_full, mtp_hch_prefix;
  uint64_t mtp_head_passes = 0, mtp_head_rows = 0, mtp_head_bucket_rows = 0;  // launched graphs, including unused pass 0
  double ms = 0;
};

class SpecEngine {
 public:
  SpecEngine(const gguf::ModelFiles& mf, const model::ModelBinding& mb, gpu::Config cfg, SpecConfig sc);
  ~SpecEngine();
  // Close the owned base engine and all participating tracks in dependency order.
  // Single control owner, serialized with every request/window operation. Pending
  // MTP/shared buffers remain alive until actual completion. Throws on an unproven
  // drain; repeatable after success. Other public operations reject a closed engine.
  void close();
  SpecEngine(const SpecEngine&) = delete;
  SpecEngine& operator=(const SpecEngine&) = delete;

  gpu::Engine& base();
  bool has_drafter() const;
  bool has_native_mtp() const;
  int mtp_shard_count() const;
  int mtp_shard_kv_heads() const;
  bool mtp_has_k_qjl() const;
  int mtp_committed_tokens(int req) const;
  bool has_dflash2() const;
  bool has_dflash2_session() const;
  int effective_max_rows() const;
  std::string effective_drafter_path() const;
  std::string effective_draft_vocab_path() const;
  bool has_inflight_overlap() const;
  void abort_inflight_overlap();
  void suppress_next_overlap();
  std::string report() const;

  int open_request();
  void close_request(int req);
  int position(int req) const;                       // committed positions
  const std::vector<int32_t>& history(int req) const;  // committed tokens

  // Feed tokens as certain chains (prompt, or forced tokens), in chunks of max_rows. Returns the logits of the last
  // position (the distribution of the next token). The MTP true steps of every position whose next token is known
  // run as well; the last position's step waits for its next token (the first root).
  // Route choice does not change lifetime workspace reservations or the caller
  // obligation to continue_slot() before forcing tokens into a parked decode slot.
  std::vector<float> prefill(int req, const std::vector<int32_t>& tokens, PrefillRoute route = PrefillRoute::Existing,
                             const std::vector<vision::VisionSpan>& vision_spans = {},
                             size_t total_prompt_tokens = 0, size_t prompt_token_offset = 0);
  // the same certain chains, keeping every position's logits (teacher-forced comparisons)
  std::vector<std::vector<float>> prefill_logits(int req, const std::vector<int32_t>& tokens, PrefillRoute route = PrefillRoute::Existing);

  // Drafting: a tree per request rooted at `roots[i]` (the request's next input token, position = position(req)).
  // q = the drafter's distribution after the request's transforms (sampled trees: exact q' from full logits on the
  // host; deterministic trees: top-`draft_topk` of softmax(z / T) from the GPU).
  std::vector<DraftTree> draft(const std::vector<int>& reqs, const std::vector<int32_t>& roots, const std::vector<TreePolicy>& pols,
                               const std::vector<const SamplerConfig*>& cfgs, const std::vector<const SamplerState*>& states,
                               std::vector<Decider*>& decs);

  VerifyOut verify(const std::vector<VerifyItem>& items);
  // draft sampled trees with the device sampler (needs SpecConfig::device_sampler; the windows' items must then
  // carry their sampler, VerifyItem::cfg). Off: the host draws from q' and keeps it in the tree's arena.
  void set_device_sampler(bool on);
  // miss-aware pruning: MB of misses one expected accepted token is worth (SpecConfig::prune_lambda_mb), per run
  void set_prune_lambda(double mb);
  // Runtime short-prefill certain-chain cap (< 0 = use recommended_short_prefill_cap())
  void set_pf_short_max(int cap);
  int recommended_short_prefill_cap() const;
  // Toggle per-request language-guard logit masking (no-op when both ban and en_soft masks are empty).
  void set_slot_lang_guard(int req, bool on);
  // Set bit-packed per-slot guard code (`encode_lang_guard_slot(hard_ban, en_soft_penalty)`).
  void set_slot_lang_guard_code(int req, int32_t code);

  // The drafter over a caller-given tree (no builder, no sampling): the full drafter logits row at each listed node
  // (the distribution of that node's children before the transforms). The request must wait for t.nodes[0].token as
  // its root (as for draft()); the first call runs the waiting true steps, later calls on the same growing tree (node
  // indices stable, parents listed before children or already computed) reuse the drafted nodes' MTP state.
  std::vector<std::vector<float>> drafter_logits(int req, const DraftTree& t, const std::vector<int32_t>& nodes);

  // Commit the accepted path of each item of the last verify() (node indices, root excluded), and the token that
  // follows it (the final token = the next root). Advances position(req) by 1 + path length.
  // more = the caller's next engine calls are draft() + verify() of a further window (the decode loop goes on): S3
  // pre_launch may then prepare that window's stage on its helper thread now.
  void commit(const std::vector<VerifyItem>& items, const std::vector<std::vector<int32_t>>& paths,
              const std::vector<int32_t>& final_tokens, bool more = false);

  // Async 2-lane micro-batch pipelining for multi-stage PP serving (Default mode; disjoint request slots per lane).
  bool pp_lanes_available() const;
  void pp_verify_launch(int lane, const std::vector<VerifyItem>& items);
  VerifyOut pp_verify_finish(int lane, const std::vector<VerifyItem>& items);
  void pp_commit_lane(int lane, const std::vector<VerifyItem>& items, const std::vector<std::vector<int32_t>>& paths,
                      const std::vector<int32_t>& final_tokens, bool more = false);
  void pp_abort_lanes();

  // T = 1 decode of `token` through the tree path (one certain row) - for tests against the S1 path.
  std::vector<float> step_certain(int req, int32_t token);

  // Request-slot snapshots (S6 conversation reuse): what a later turn needs to go on from the request's committed
  // position - S1's pools of the slot (GDN state, conv, PLE ring, raw-key ring, the KV / pooled pages of the positions,
  // their int8 scales in VX_KV_INT8 builds), the drafter's MTP layer (true steps committed, the pending true steps with
  // their hidden rows, raw-key ring, KV / pooled pages) and the request's bookkeeping. Host memory; `bytes` is S2's
  // format for the same engine configuration.
  struct SlotSnapshot {
    int position = 0;
    int32_t mrope_delta = 0;
    std::vector<int32_t> history;
    int n_mtp = 0;
    std::vector<std::array<int32_t, 3>> pend;  // pending true steps: position, next token (-1 = not known), hidden row
    std::vector<uint8_t> bytes;
  };
  SlotSnapshot save_slot(int req);
  // Into an open request (open_request()); whatever it held is replaced, positions after the snapshot are gone.
  // Invalid metadata / payload length is rejected before pass-0 invalidation or device/host state writes. Opaque
  // bytes have no checksum; CUDA failures during a valid restore do not have a transactional rollback guarantee.
  void load_slot(int req, const SlotSnapshot& s);
  // the next turn's first token: fills the last pending true step's next token (as the first root of draft() does)
  void continue_slot(int req, int32_t first_token);

  // CoW Paged KV + compact GDN checkpoint state (IEEE fp16 in Default non-repro mode, fp32 in Exact/Reproducible)
  // for RadixPrefixCache across both single-card and Multi-Stage PP.
  struct StagePrefixState {
    bool gdn_fp16 = false;
    std::vector<int32_t> kv_pages;      // L1 VRAM ref-counted physical page IDs (empty when on_host)
    int32_t kv_num_pages = 0;           // number of KV pages stored in kv_host_bytes (L2/L3)
    uint32_t kv_page_bytes = 0;         // bytes per page in kv_host_bytes (validated on restore)
    std::vector<uint8_t> kv_host_bytes; // L2 Host RAM / L3 serialized KV pages (empty when in L1 VRAM)
    std::vector<uint8_t> gdn_state;
    std::vector<float> gdn_conv;
    std::vector<float> ple_hist;
    std::vector<float> raw_keys;
  };
  struct PrefixCheckpoint {
    int position = 0;
    int32_t mrope_delta = 0;
    bool on_host = false;               // false = L1 VRAM CoW pages retained; true = L2 Host RAM
    std::vector<int32_t> history;
    int n_mtp = 0;
    std::vector<std::array<int32_t, 3>> pend;
    std::vector<uint8_t> mtp_bytes;
    std::vector<StagePrefixState> stages;
    size_t host_bytes() const {
      size_t b = history.size() * sizeof(int32_t) + mtp_bytes.size();
      for (const auto& s : stages) {
        b += s.kv_pages.size() * sizeof(int32_t) + s.kv_host_bytes.size() + s.gdn_state.size() +
             (s.gdn_conv.size() + s.ple_hist.size() + s.raw_keys.size()) * sizeof(float);
      }
      return b;
    }
  };
  bool paged_kv_enabled() const;
  int kv_free_pages() const;
  int kv_total_pages() const;
  int kv_pages_needed(int req, size_t cur_len, size_t add_len) const;
  PrefixCheckpoint save_prefix_checkpoint(int req);
  void restore_prefix_checkpoint(int req, const PrefixCheckpoint& cp);
  void release_prefix_checkpoint(const PrefixCheckpoint& cp);
  uint64_t prefix_checkpoint_demoted_bytes(const PrefixCheckpoint& cp) const;
  bool demote_prefix_checkpoint(PrefixCheckpoint& cp);
  std::vector<uint8_t> serialize_prefix_checkpoint(const PrefixCheckpoint& cp);
  PrefixCheckpoint deserialize_prefix_checkpoint(const uint8_t* data, size_t n) const;
  uint64_t prefix_compat_hash() const;
  void set_kv_evict_callback(std::function<int(int)> cb);
  uint64_t release_prefill_workspace();
  void acquire_prefill_workspace();
  bool set_lora_scale(const std::string& name_or_idx, float scale);
  std::vector<lora::AdapterInfo> lora_adapters() const;

  // Diagnosis: the committed state of a request slot (GDN state + conv history, KV / pooled pages, rings) as bytes,
  // for bit comparisons between a speculative run and a T = 1 run.
  std::vector<uint8_t> dump_state(int req) const;
  std::vector<uint8_t> dump_mtp_state(int req) const;
  // The same state of an S1-driven request (Engine::step) for comparison.
  std::vector<uint8_t> dump_base_state(int base_req, int n_ctx) const;

  // Diagnosis: the committed state split into named parts in layer order (GDN state / conv per GDN layer, K / V / pooled /
  // raw ring per QSA layer, PLE ring), as raw bytes with the element type (f32, f16), for the first-difference search.
  struct StatePart {
    std::string name;
    int elem_bytes = 4;  // 4 = f32, 2 = f16, 1 = int8 KV codes (VX_KV_INT8)
    std::vector<uint8_t> bytes;
  };
  std::vector<StatePart> state_parts(int slot, int n_ctx) const;

  const WindowStats& stats() const;
  void reset_stats();
  double draft_ms() const;  // drafter time since reset (GPU events)
  std::string gap_report() const;  // SpecConfig::gap_ts: the cycle's host phases per window ("" when off)

  struct Impl;

 private:
  friend struct internal::PipelineCaller;
  SpecEngine() = default;  // internal factory keeps the existing public control API
  std::shared_ptr<Impl> impl_;
  std::unique_ptr<multi::MultiEngine> pipeline_;  // destroyed/closed before impl_
};

namespace detail {
inline constexpr bool should_activate_pw(bool l1_pw_enabled, bool more_follows) noexcept {
  return l1_pw_enabled && more_follows;
}
}  // namespace detail

}  // namespace vx::spec
