#pragma once
// Prefill engine: reads prompts layer by layer over large chunks,
// streaming each layer's non-resident experts over the link once per pass, with tensor-core GEMMs for the chunk rows.
// It works on the request slots of a loaded gpu::Engine (same weights, same KV / GDN / PLE state pools), so a request
// read here continues with Engine::step() for decoding.
// Host-only header (no CUDA types): the implementation is src/prefill/pf_engine.cuh, compiled in src/gpu/engine.cu.
#include <array>
#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include "core/error.h"
#include "vision/vision_types.h"

namespace vx::gpu {

class Engine;

struct PfConfig {
  int chunk = 16384;        // rows per pass: experts are streamed once per pass (activation memory = chunk x 40 KB)
  int sub = 4096;           // rows per layer step (temporary buffers); <= 4096 (S1 silu_mul: grid.y = sub x n_used <= 65535); 4096 fills the expert tiles best
  int bufs = 2;             // expert stream buffers (2 = double buffering, 3 = triple)
  bool hilo = true;         // activations as fp16 hi + lo (exact-grade candidate); false = hi only (single fp16)
  bool timing = false;      // GPU timestamps per layer phase (dense / attention / experts / ...)
  int logit_rows = 8;       // rows per head launch when logits are kept (all_logits loops in batches of logit_rows)
  int sel_rows = 256;       // query rows per indexer score tile pass (score buffer = sel_rows x max_blocks floats)
  bool attn_tc = true;      // registry-approved TC attention for this KV format; otherwise SIMT (I8 TC is verify-only)
  bool idx_tc = true;       // indexer selection: certified tensor-core path (v2, same ids as S1), else S1's exact scores (v1)
  double workspace_gb = -1; // cap of the prefill workspace (< 0: what the card has free minus 0.3 GB)
  int far_topk = -1;        // < 0: inherit Selection/env/default (4 when pf_far active), 0: disable far pruning, > 0: explicit k
  int far_near = -1;        // < 0: inherit Selection/env/default (4096), >= 0: protected tail token count
  int last_dead = -1;       // < 0: inherit Selection/env/fast_preset, 0: force off, 1: force on
  float route_tau = -1.0f;  // < 0: inherit Selection::route_tau, 0: off, (0, 1): dynamic gate drop w_k < tau * sum(w)
};

// Borrowed final-target residual, BEFORE output HC/head, FP32 [count][hch]. The producer has checked its flags.
// A callback may read only the accepted prefix, only on its declared stream, and enqueue all reads before returning.
// S4 records that stream's completion even if the callback throws, then waits before reuse/cancel/release.
// Handles are opaque cudaEvent_t/cudaStream_t so this header stays usable by host-only callers.
struct PfHchView {
  uint64_t engine_id = 0, owner_generation = 0, run_epoch = 0, buffer_generation = 0;
  uint64_t request_generation = 0, window_epoch = 0;  // echoed from the consumer's S2 ticket
  int spec_req = -1, base_req = -1;
  int first_pos = 0, token_offset = 0, count = 0, total_tokens = 0;
  int hch = 0, stride_elems = 0;
  const float* device_hch = nullptr;
  void* ready_event = nullptr;  // owned by S4; valid until this run is drained
};
// VX_S4_MTP_BATCH (on by default; VX_S4_MTP_BATCH=0 disables): runs the MTP layer's prefix-cache work of a view's rows directly on the prefill
// compute stream in sub-chunks with its GEMMs (pf_engine.cuh mtp_batch_view), instead of the consumer's per-step graphs.
// Handles are opaque (gpu::W, gpu::HcW, kern::Pools, exec::RequestSlot) so this header stays host-only. commit(view, known)
// runs before the rows are enqueued and keeps S2's host state: `known` rows have their next token in the prompt; a view
// that ends the prompt has one more row, whose HCH S4 copies to pend_row (S2's pending true step).
struct PfMtpBatch {
  const void *fc_e = nullptr, *fc_h = nullptr, *k = nullptr, *v = nullptr, *ik = nullptr;  // gpu::W
  const void* hc_attn = nullptr;                                                           // gpu::HcW
  const float *norm_emb = nullptr, *norm_hid = nullptr, *k_norm = nullptr, *ik_norm = nullptr;
  const void* pools = nullptr;  // kern::Pools of the MTP layer (QSA layer 0)
  const void* slots = nullptr;  // exec::RequestSlot device table of those pools
  int slot = -1;                // the request's MTP slot
  bool joint_norm = true;       // RMS over all HC x H streams (SpecConfig::mtp_joint_norm)
  int hilo = 1;                 // GEMM activations: 1 = hi + lo, 0 = hi only, -1 = the prefill's (PfConfig::hilo)
  float* pend_row = nullptr;    // device [HCH]: the HCH of the prompt's last row
  std::function<void(const PfHchView&, int known)> commit;
};
struct PfHchConsumer {
  int spec_req = -1;
  uint64_t request_generation = 0, window_epoch = 0;
  int max_rows = 0;            // maximum view size; the callback may accept a smaller prefix
  void* stream = nullptr;     // one explicit consumer stream, borrowed until S4 finish/cancel/close
  std::function<int(const PfHchView&)> consume;  // returns 1..view.count; throw to abort (no history-only rollback)
  const PfMtpBatch* mtp_batch = nullptr;  // VX_S4_MTP_BATCH: set = prefill runs the MTP rows (consume is not called)
  bool d2_taps_needed = false;            // DFlash2/DMTP S4 prefill: capture 5-layer HC-mean taps in lockstep across TP+EP
  bool d2_tap_attn_mix = false;           // immutable per-engine tap mode (true = post-attn_hc mixed; false = hc4_mean)
  std::array<int, 5> d2_tap_layers = {5, 15, 25, 35, 45};  // immutable per-engine 0-based target body layer indices
  std::function<void(const void* d_tap_buf, int row_off, int count, int first_pos, int token_offset, void* stream)> d2_tap_commit;
};

struct PfRequest {
  int req = -1;                   // an open request slot of the engine (Engine::open_request)
  std::vector<int32_t> tokens;    // tokens read after the request's committed context
  std::vector<vision::VisionSpan> vision_spans;  // optional multimodal vision spans (empty for text-only)
  bool all_logits = false;        // keep the logits of every row (reference check); else the last row only
  int total_prompt_tokens = 0;    // optional full prompt length across scheduler chunks (0 => tokens.size())
  int prompt_token_offset = 0;    // optional starting token offset of this chunk within the full prompt
  // results
  std::vector<std::vector<float>> logits;  // per kept row
  int32_t next = -1;                       // greedy token after the last row
  PfHchConsumer hch;             // optional per-pass MTP consumer; request/ticket/callback live until finish/cancel
};

// A decode row riding on a prefill pass (mixed window): it runs the decode path's kernels (Engine::step's, so
// its bits are the decode window's) layer by layer between the prefill sub-chunks. S3's begin/end hooks bracket the
// ride. held_experts describes the cache/stream addresses, but S3's current plan still performs its own miss pulls;
// consuming that table is a separate optimization. It costs the decode row the pass's time.
struct PfDecodeRow {
  int req = -1;
  int32_t token = 0;
  bool want_logits = false;
  // results
  int32_t next = -1;
  std::vector<float> logits;
  PfHchConsumer hch;             // optional ride-row HCH consumer, the same completion contract
};

// One (layer, expert) the prefill routed rows to: the decode-cache warm-up input for the VRAM expert market.
struct WarmHint {
  int layer = 0, expert = 0;
  uint64_t rows = 0;      // prefill rows routed to it
  double value_us = 0;    // link time saved per decode window if cached (rows share x link time of the blob)
};

struct PfTimes {
  double total_s = 0;      // run() call: tokens in -> first token out (end to end, host work included)
  double host_s = 0;       // host preparation of the window inputs (embedding / PLE rows)
  double gpu_s = 0;        // compute stream busy span (first to last kernel)
  double link_s = 0;       // sum of expert copy durations (copy stream)
  double link_bytes = 0;   // bytes copied
  double wait_s = 0;       // compute stream stalled waiting for expert copies
  double head_s = 0;       // final rows: output HC + head
  // per phase GPU time (timing only), summed over layers and passes
  double ph_hc = 0, ph_attn = 0, ph_route = 0, ph_experts = 0, ph_shared = 0, ph_ple = 0;
  int passes = 0;
  std::vector<double> layer_s;  // compute stream time per layer, summed over passes (the window saw's t_pf(c, l))
  uint64_t gch_fallbacks = 0;   // GDN fp16 chunk-recurrent sub-chunks recovered via exact fp32 fallback loop
};

// Mixed decode/prefill scheduling: how decode requests share the card with a long prefill. V100 cannot
// preempt a running kernel, so the prefill yields at layer boundaries only.
//   Ride       : decode rows ride on the pass (Prefiller::run_mixed): one token per pass, no extra window.
//   Interleave : the prefill runs k layers, then a decode window runs alone (Prefiller::advance + Engine::step).
//   Separate   : the prefill runs to the end first.
// The window saw (S3 / S6) picks the mode and k (and the chunk) from the measured layer time of the chunk; S4 gives
// the mechanism and the numbers (token gaps against TTFT). S3's chooser is src/offload/sched.h choose_mix(): its
// MixChunk{chunk, layer_us} comes from PfTimes::layer_s / passes (x 1e6) of a run at that chunk; its modes map to
// Piggyback = Ride, EveryK = Interleave with k, Separate (yield at pass ends) = Interleave with k = the layer count.
struct MixPolicy {
  enum class Mode { Ride, Interleave, Separate };
  Mode mode = Mode::Interleave;
  double decode_gap_budget_us = 200000;  // user constraint: the longest wait between a decode request's tokens
  double ttft_weight = 1.0;              // weight of the prefill's TTFT against the decode requests' tok/s
  int layers_per_yield = 0;              // Interleave: k; 0 = the largest k whose layers fit the budget
};
// Interleave: the largest k >= 1 with k x layer_us + decode_window_us <= budget (k = 1 when even one layer does not fit:
// the chunk is then too large for the budget, see max_rows_for_budget)
int pick_layers_per_yield(const MixPolicy& p, double layer_us, double decode_window_us);
// the most rows per pass whose single layer fits the budget next to a decode window, at us_per_row_layer (measured)
int max_rows_for_budget(const MixPolicy& p, double us_per_row_layer, double decode_window_us);

// (chunk, sub-chunk) under a workspace budget. A pass costs a row
// max(link time per pass / chunk, t(sub)) + the first layer's unhidden stream / chunk with t(sub) = t_row_us_4096 x the measured sub-chunk factor (4096: 1,
// 2048: 1.08, 1024: 1.22 - fuller expert tiles); per sub-chunk the largest chunk (a multiple of it, <= max_rows) with
// ws_bytes(chunk, sub) <= budget, then the pair with the smallest cost (ties: the larger chunk). t_row_us_4096 is the
// card's compute time a row at sub-chunk 4096 (a previous run's PfTimes: gpu_s / rows).
struct PfSize {
  int chunk = 0, sub = 0;
  double us_per_row = 0;
  std::string note;  // every candidate: sub-chunk / chunk / cost
};
PfSize pick_chunk_sub(double budget_bytes, double link_s_per_pass, int stream_layers, double t_row_us_4096, int max_rows,
                      const std::function<double(int, int)>& ws_bytes);
// What a pass streams: every RAM-backed expert, including a dynamic VRAM resident's RAM copy. The same plan
// sizes the actual buffers and this budget estimate; the largest layer needs one stream buffer.
struct PfStream {
  double link_s = 0, layer_max_bytes = 0;
  double free_bytes = 0;  // device memory free after the load (the workspace must fit in it)
  int layers = 0;  // layers with non-resident experts
};
PfStream pf_stream(Engine& eng);

struct PfHybridGroup {
  size_t stage_begin = 0;
  size_t stage_end = 0;
  bool host_link = false;
};

// Run lockstep TP+EP, Hybrid (PP + TP+EP), or Pipeline S4 prefill across `stages` (each from MultiEngine::stage(k)).
PfTimes pf_run_tpep_stages(const std::vector<Engine*>& stages,
                           const std::vector<PfRequest>& base_reqs,
                           bool host_link,
                           int32_t* next_out = nullptr);
PfTimes pf_run_hybrid_stages(const std::vector<Engine*>& stages,
                             const std::vector<PfHybridGroup>& groups,
                             const std::vector<PfRequest>& base_reqs,
                             int32_t* next_out = nullptr);
PfTimes pf_run_pp_stages(const std::vector<Engine*>& stages,
                         const std::vector<PfRequest>& base_reqs,
                         int32_t* next_out = nullptr);

// The prefill workspace did not fit in the device memory left after placement (cudaMalloc out of memory). The engine's
// own executor (Prefill / Mixed windows, S2's HCH prefill) then retries with half the chunk (the sub-chunk follows:
// S = min(sub, chunk)) down to 512 rows, then with one stream buffer; the outputs do not depend on the chunk or the
// buffer count (chunk-size invariance). If even that does not fit, this error
// reaches the caller with nothing submitted and the CUDA error cleared: that request fails, the engine stays up, and the
// next prefill tries again from the default size.
struct PfWorkspaceOom : ResourceExhaustedError {
  explicit PfWorkspaceOom(std::string msg) : ResourceExhaustedError(-1, std::move(msg)) {}
  PfWorkspaceOom(int slot_, std::string msg) : ResourceExhaustedError(slot_, std::move(msg)) {}
};
// Test hooks (vx-prefill pf-oomtest): the engine executor's report ("" before its first prefill), and a VRAM hold that
// leaves `leave_free_gb` of the card free until released.
std::string pf_executor_report(Engine& eng);
struct PfVramHold {
  void* ptr = nullptr;
  uint64_t bytes = 0;
  int device = 0;
};
PfVramHold pf_test_hold_vram(Engine& eng, double leave_free_gb);
void pf_test_release_vram(PfVramHold& h);

class Prefiller {
 public:
  Prefiller(Engine& eng, const PfConfig& c);
  ~Prefiller();
  void close();  // explicit own-reader drain/release; Engine::close also invalidates this wrapper
  Prefiller(const Prefiller&) = delete;
  Prefiller& operator=(const Prefiller&) = delete;
  // Reads every request's tokens. Requests are packed into passes of up to `chunk` rows in order; chunk / sub <= 0
  // take the configured sizes, smaller values reuse the same workspace (chunk-size invariance tests, sweeps).
  PfTimes run(std::vector<PfRequest>& reqs, int chunk = 0, int sub = 0);
  // The same with decode rows riding on the first pass (one decode step each).
  PfTimes run_mixed(std::vector<PfRequest>& reqs, std::vector<PfDecodeRow>& dec, int chunk = 0, int sub = 0);
  // The same run in steps (run() = begin + advance(all) + finish, same kernels in the same order). begin() packs
  // the requests (`reqs` is used until finish()); advance(k) enqueues the next k layers and, with wait, returns after
  // they ran, so the GPU is free for decode windows (Engine::step) until the next call; finish() after the last layer.
  // One run at a time.
  void begin(std::vector<PfRequest>& reqs, int chunk = 0, int sub = 0);
  bool advance(int layers, bool wait = true);  // true while layers remain
  int layers_left() const;
  PfTimes finish();
  // Stop at a control-owner boundary, drain submitted work and HCH readers, then discard the active run.
  // Partial KV/GDN/PLE writes are not rolled back: the caller must close/invalidate all participating request slots.
  void cancel();
  // Kernel-level checks of the prefill kernels (GEMM against a double CPU dot for every weight format of the file,
  // token-order and tile-position invariance). Returns the number of failures, prints one line per check.
  int kernel_check(int rows_per_matrix, bool timing);
  // Diagnosis: the residual streams after every layer for `toks` read by the prefill and by the decode stages one
  // token at a time; prints the relative difference per layer and position, returns the first layer above 1e-3.
  int debug_layers(const std::vector<int32_t>& toks);
  std::string report() const;                  // workspace, stream buffers, residency
  std::vector<WarmHint> warm_hints() const;    // since construction, sorted by value
  const std::vector<uint64_t>& route_counts() const;  // [layer][expert] rows routed, since construction
  // Device status flags: bit 0 (1 = fixed-point headroom reached), bit 1 (2 = an expert had no weights),
  // bit 4 (16 = unhandled GDN fp16 chunk overflow).
  unsigned flags() const;
  uint64_t gch_fallbacks() const;              // cumulative GDN fp16 chunk overflow fallbacks since construction
  struct Impl;

 private:
  Impl& checked_impl() const;
  std::unique_ptr<Impl> impl_;
};

}  // namespace vx::gpu
