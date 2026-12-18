#pragma once
// Continuous batching request scheduler: requests join and leave between decode windows; every tick runs at most one
// prefill call and one decode window whose rows belong to active decoding requests (one RowGroup per request inside the
// engine). Long prompts arriving alongside active decodes follow MixPolicy (decode gap budget): Interleave splits the
// prompt into chunks sized from measured per-token prefill cost and decode window duration, whereas Separate completes
// prefill first. Higher-priority requests are admitted first, ties break by arrival order, and decode rows use
// round-robin fairness when the window is full. Per-request cancellation takes effect cleanly at the next window
// boundary once in-flight backend lanes have drained.
//
// Conversation state reuse: at the end of a prompt, the slot's state is snapshotted (turn boundary) together with the
// final position's logits; shared system prompts are snapshotted once and reused across requests; finished conversations
// keep their slot parked live. Incoming requests match the longest cached token prefix and prefill only the remaining
// suffix. Snapshots are managed through the backend and memory tier.
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <deque>
#include <map>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

#include "prefill/prefill.h"
#include "serve/backend.h"
#include "serve/prefix_disk_cache.h"

namespace vx::serve {

enum class Finish : uint8_t { None = 0, Stop, Length, Cancel, Error, ContextFull };
const char* finish_name(Finish f);  // OpenAI finish_reason ("stop", "length", ...)

struct Usage {
  uint64_t request_id = 0; // scheduler-assigned request id
  int prompt = 0;          // prompt tokens
  int reused = 0;          // prompt tokens taken from a snapshot / parked slot (not prefilled)
  int completion = 0;      // generated tokens (the end token included)
  int reasoning = 0;       // generated tokens inside <think>...</think>
  int windows = 0;         // decode windows this request was in
  double queue_ms = 0;     // submit -> admitted
  double ttft_ms = 0;      // submit -> first token
  double total_ms = 0;     // submit -> done
  int slot = -1;
  int error_status = 0;    // HTTP status hint on Finish::Error (0 = unspecified, 400 = client, 503 = overload/fault)
  std::string reuse_kind;  // "", "parked", "turn", "shared", "radix"
};

// The API side of one request. Called on the scheduler thread: keep it short, never block.
class Sink {
 public:
  virtual ~Sink() = default;
  virtual void on_admit(int prompt_tokens, int reused_tokens) {
    (void)prompt_tokens;
    (void)reused_tokens;
  }
  virtual void on_logprobs(const TokenLogprob* lp, size_t n) { (void)lp; (void)n; }
  virtual bool on_tokens(const int32_t* t, size_t n) = 0;  // false = finish now with Finish::Stop (stop string)
  virtual void on_done(Finish f, const Usage& u, const std::string& error) = 0;
  virtual bool cancelled() const = 0;                      // polled every tick (client gone, cancel call)
  // v0.5.0 M4: true when on_tokens() never returns false (e.g., no custom stop strings) and can run on the
  // dedicated async CPU delivery worker overlapped with the next GPU decode window.
  virtual bool supports_async_delivery() const { return false; }
};

struct GenRequest {
  std::vector<int32_t> prompt;
  std::vector<vision::VisionSpan> vision_spans;  // optional multimodal vision spans
  int max_tokens = -1;                 // -1: up to the context end
  spec::SamplerConfig sampler;         // incl. grammar
  uint64_t seed = 0;
  int draft_nodes = -1;                // speculation: -1 = scheduler default, 0 = off
  int priority = 0;                    // higher first
  int shared_prefix = 0;               // prompt tokens of a system prompt shared between requests (0 = none)
  bool reuse = true;                   // look up and leave conversation state
  int repeat_stop = -1;                // consecutive identical tokens before Finish::Length (-1 = scheduler default, 0 = off)
  int max_think_tokens = -1;           // max tokens inside <think>...</think> before forcing </think> (-1 = default, 0 = off)
  int32_t think_start_id = -1;         // token id of <think>
  int32_t think_end_id = -1;           // token id of </think>
  bool start_in_think = false;         // true if prompt ends inside an open <think> block
  bool detect_think_start = false;     // true if model may emit leading <think> without prompt prefill
  bool has_tools = false;              // true if tool calling is enabled for this request (disables Korean-only soft EN penalty)
  float ko_en_penalty_override = -1.f; // < 0: server auto/default; 0: disable; > 0: per-request soft EN penalty override
  bool ko_en_penalty_force = false;    // true when request forces soft EN penalty regardless of prompt script
  std::shared_ptr<const std::vector<uint8_t>> ws_tokens;  // optional bitmap: 1 if token text is ASCII whitespace only
  int want_top_logprobs = -1;          // < 0: disabled; 0..20: collect chosen + top-K logprobs
  std::vector<int32_t> stop_tokens;    // besides the backend's EOS
  std::shared_ptr<Sink> sink;
};

struct CostConfig {
  double prefill_pass_fixed_ms = 0.0;  // S4 layer-pass H2D/CPU fixed overhead (ms) when non-resident experts are streamed
};

struct SchedConfig {
  int max_active = 0;                  // concurrent requests; 0 = the backend's slots
  int max_queue = 0;                   // max queued requests waiting for a slot (0 = unlimited; >0 rejects with HTTP 503)
  double queue_timeout_s = 0;          // max seconds a request may wait in queue before Finish::Error (0 = unlimited)
  double ram_guard_gb = 0;             // min available host RAM in GB before trimming cache / stopping newest request (0 = off)
  int repeat_stop_tokens = 0;          // auto-stop runaway single-token repetition loops with Finish::Length (0 = off)
  int max_think_tokens = 0;            // default max tokens inside <think>...</think> (0 = unlimited)
  gpu::MixPolicy mix;                  // S4 policy: mode + decode gap budget (us)
  CostConfig cost;                     // pass-level fixed cost parameters for interleave prefill sizing
  double prefill_pass_fixed_ms = 0.0;  // S4 layer-pass H2D/CPU fixed overhead (ms) when non-resident experts are streamed
  int prefill_chunk_min = 16;          // Interleave: smallest chunk (progress even when the budget is tight)
  int prefill_chunk_max = 0;           // largest chunk per call (0 = backend prefill_rows or whole)
  bool reproducible = false;           // fixed chunk = prefill_chunk_max, no timing-driven choice
  PrefillPath prefill_path = PrefillPath::Auto;  // measured loaded-profile choice, or a fixed internal comparison arm
  int min_reuse_tokens = 16;           // shorter prefixes are not worth a restore
  int max_snapshots = 32;              // turn / shared snapshots kept (LRU beyond)
  int park_slots = 2;                  // finished conversations kept live in their slots (LRU beyond)
  double idle_sleep_s = 0;             // backend sleep after this idle time (0 = never)
  // Staggered decode windows (lossless): with >= 2 decoding requests and a backend supporting >= 2 lanes, the scheduler
  // measures tokens/s with one window versus two staggered windows per concurrency bucket (2 / 3-4 / 5-8 / 9+) and
  // selects the faster mode dynamically. `stagger` is an internal debug override for A/B testing, not a user switch:
  // -1 = automatic measurement (default), 0 = disabled, 1 = forced on.
  int stagger = -1;
  int stagger_probe_windows = 8;       // windows measured per mode in a probe
  double stagger_gain = 1.03;          // two windows must beat one by this factor (hysteresis against noise)
  int stagger_reprobe_windows = 512;   // probe again after this many windows in a bucket
  spec::TreePolicy policy = no_draft();  // default draft shape (max_nodes = 0: no speculation)
  bool draft_explicit = false;           // true when --draft was explicitly set (e.g. --draft 0 disables grammar/suffix auto-draft)
  std::shared_ptr<const spec::ProseTable> prose;
  bool radix_cache = true;               // VX_RADIX_CACHE (default 1): block-level CoW Radix Tree prefix cache
  int max_radix_nodes = 128;             // max retained L1 VRAM checkpoints in the Radix tree (LRU leaf demotion/eviction)
  int hicache_ram_mb = -1;               // v0.5.0 M3 HiCache L2 Host RAM cap in MB (-1 = auto, 0 = off)
  std::string prefix_cache_dir;          // v0.5.0 M3 HiCache L3 NVMe persistent prefix cache dir (empty = off)
  double prefix_cache_max_gb = 16.0;     // v0.5.0 M3 HiCache L3 NVMe max disk size in GB (LRU file eviction)
  bool async_overlap = true;             // v0.5.0 M4 VX_ASYNC_OVERLAP (default 1): overlap CPU detok/SSE delivery with GPU decode
  static spec::TreePolicy no_draft() {
    spec::TreePolicy p;
    p.max_nodes = 0;
    p.max_depth = 0;
    return p;
  }
};

struct SchedStats {
  uint64_t submitted = 0, finished = 0, cancelled = 0, errors = 0;
  uint64_t ticks = 0, windows = 0, decode_rows = 0, prefill_calls = 0, prefill_tokens = 0, reused_tokens = 0;
  uint64_t reuse_hits = 0, snapshots = 0, restores = 0, parked_hits = 0;
  double est_prefill_us_per_token = 0, est_window_us = 0;  // EWMA of the measured calls
  int queued = 0, active = 0, parked = 0, snapshots_held = 0;
  // Async lanes: windows per lane, probes, and the last decision per N bucket (rates in tokens/s; mode 1 = two lanes)
  uint64_t lane_windows[2] = {0, 0}, stagger_probes = 0;
  double stagger_rate[4][2] = {};
  int stagger_mode[4] = {-1, -1, -1, -1};
  uint64_t radix_hits = 0;
  uint64_t radix_l2_hits = 0, radix_l3_hits = 0, radix_demotions = 0, radix_disk_writes = 0;
  uint64_t async_deliver_batches = 0;
  int radix_nodes = 0;
  int radix_l2_nodes = 0, radix_l3_nodes = 0;
};

enum class LoraScaleStatus : uint8_t { Ok = 0, NotFound, Busy, Faulted };

class Scheduler {
 public:
  Scheduler(Backend& b, const SchedConfig& c);
  ~Scheduler();
  Scheduler(const Scheduler&) = delete;
  Scheduler& operator=(const Scheduler&) = delete;

  uint64_t submit(GenRequest r);       // request id (> 0)
  void add_replica(Backend& b);        // Multi-Replica PP: add an independent replica worker balanced by Least-Loaded + RR
  size_t n_replicas() const { return 1 + peer_replicas_.size(); }
  bool cancel(uint64_t id);            // true if it was queued or active
  void request_sleep();                // backend sleep at the next idle tick
  void request_wake();
  void stop();                         // finish the loop (queued and active requests end with Finish::Cancel)
  SchedStats stats() const;
  BackendStats aggregate_backend_stats() const;
  std::string status_json() const;
  bool backend_faulted() const;
  std::string backend_fault_message() const;
  bool all_sleeping() const;
  std::vector<LoraAdapterState> lora_adapters_state() const;
  std::string lora_json() const;
  LoraScaleStatus set_lora_scales_batch(const std::vector<std::pair<std::string, float>>& updates,
                                        std::string* bad_key_out = nullptr);
  LoraScaleStatus set_lora_scale_status(const std::string& name_or_idx, float scale);
  bool set_lora_scale(const std::string& name_or_idx, float scale);
  bool reproducible() const { return c_.reproducible; }
  uint64_t prefix_compat_hash() const;
  const Backend& backend() const { return b_; }

 private:
  struct Req;
  struct Cached;
  struct RadixNode;
  struct LoraScaleReq;
  uint64_t submit_local(GenRequest r);
  LoraScaleStatus submit_lora_op_local(const std::shared_ptr<LoraScaleReq>& req);
  LoraScaleStatus execute_lora_op_on_thread(LoraScaleReq& req);
  void latch_fault(const std::string& msg);
  bool has_active_requests() const;
  bool any_replica_faulted() const;
  void loop();
  void admit();
  bool tick();
  void finish(Req& r, Finish f, const std::string& err = {}, int err_status = 0);
  void deliver(Req& r, const std::vector<int32_t>& toks, const std::vector<TokenLogprob>* lps = nullptr);
  int take_slot();
  void lookup_reuse(Req& r);
  void after_prompt(Req& r, const std::vector<float>& logits);
  void sample_first(Req& r, const std::vector<float>& logits);
  void trim_cache();
  void drop_cached(size_t i);
  size_t pages_for_len(size_t len) const;
  int pages_for_growth(size_t cur_len, size_t add_len) const;
  int ensure_free_kv_pages(int need_pages);
  bool can_save_snapshot(size_t n_tokens, size_t n_logits) const;
  bool can_save_radix(size_t n_logits) const;
  bool radix_insert(const std::vector<int32_t>& tokens, int slot, PrefillPath path,
                    const std::vector<float>& logits = {}, bool shared = false);
  RadixNode* radix_match(const std::vector<int32_t>& prompt, PrefillPath path, size_t* matched_tokens) const;
  bool radix_has_exact(const std::vector<int32_t>& tokens, PrefillPath path) const;
  void drop_radix_prefix(PrefixId id);
  uint64_t effective_l2_ram_cap() const;
  void trim_radix_l2(uint64_t reserve_bytes = 0);
  int evict_radix_leaves(int need_pages, int max_nodes = 0);
  void trim_radix_cache();
  void clear_radix_cache();
  void radix_warm_from_disk();
  void prune_empty_radix_path(RadixNode* n);
  int radix_checkpoint_count() const;
  // Async lanes
  struct LaneRun;
  bool any_lane_busy() const;
  bool use_lanes(int n_decoding);
  void launch_lane(int lane, int n_decoding);
  void finish_lane(int lane);
  void drain_lanes();
  void drain_lanes_quietly();
  void decode_window_sync();
  void stagger_note_windows(int n, bool dual);
  DecodeItem item_for(Req& r, int need) const;
  void apply_window(LaneRun& run, double us, int lane);
  void latch_if_device_fault(const std::exception& e);
  struct DeliveryTask {
    std::shared_ptr<Sink> sink;
    std::vector<int32_t> tokens;
    std::vector<TokenLogprob> logprobs;
    bool is_done = false;
    Finish finish_reason = Finish::None;
    Usage usage{};
    std::string error;
  };
  void delivery_loop();
  void enqueue_delivery(DeliveryTask task);
  void flush_staged_deliveries();
  void stop_delivery_worker();

  Backend& b_;
  SchedConfig c_;
  mutable std::mutex mu_;
  std::condition_variable cv_;
  std::deque<std::unique_ptr<Req>> inbox_;
  std::vector<uint64_t> cancel_ids_;
  enum class LoraOp : uint8_t { QuiesceCheck = 0, ApplyBatch, PublishState };
  struct LoraScaleReq {
    LoraOp op = LoraOp::ApplyBatch;
    std::vector<std::pair<int, float>> resolved_updates;
    bool defer_publish = false;
    bool done = false;
    LoraScaleStatus status = LoraScaleStatus::NotFound;
  };
  mutable std::mutex lora_batch_mu_;
  std::atomic<bool> lora_pause_admit_{false};
  std::deque<std::shared_ptr<LoraScaleReq>> lora_reqs_;
  std::condition_variable lora_cv_;
  bool stop_ = false, want_sleep_ = false, want_wake_ = false;
  bool sleep_pending_ = false;
  bool backend_faulted_ = false;
  std::string backend_fault_msg_;
  std::thread th_;
  bool async_overlap_on_ = false;
  mutable std::mutex delivery_mu_;
  std::condition_variable delivery_cv_;
  std::deque<DeliveryTask> delivery_q_;
  std::vector<DeliveryTask> staged_deliveries_;  // scheduler-thread-only per-window batch buffer
  bool batching_window_deliveries_ = false;
  bool delivery_stop_ = false;
  std::thread delivery_th_;
  // scheduler thread only
  std::vector<std::unique_ptr<Req>> queue_, active_;
  std::vector<Cached> cache_;
  mutable std::recursive_mutex radix_mu_;
  std::unique_ptr<RadixNode> radix_root_;
  int radix_l1_count_ = 0;
  int radix_l2_count_ = 0;
  int radix_l3_count_ = 0;
  uint64_t hicache_ram_bytes_ = 0;
  PrefixDiskCache disk_cache_;
  PrefixId pinned_prefix_id_ = -1;
  bool radix_on_ = false;
  bool ws_lent_idle_ = true;
  uint64_t next_id_ = 1, clock_ = 0;
  uint64_t replica_tag_ = 0;
  uint64_t tick_prefill_id_ = 0;
  std::vector<int> decode_window_slots_;
  int short_pf_streak_ = 0;
  std::vector<uint64_t> quantum_ids_;
  int quantum_left_ = 0;
  std::vector<std::unique_ptr<LaneRun>> lanes_;
  struct Stagger {
    int bucket = -1, phase = 0, win = 0, since = 0;  // phase 1 = probe one window, 2 = probe two lanes, 3 = decided
    uint64_t tok0 = 0;
    std::chrono::steady_clock::time_point t0{};
  } sg_;
  uint64_t tokens_out_ = 0;  // tokens delivered (probe rates)
  mutable std::mutex stat_mu_;
  SchedStats st_;
  std::string status_;  // last snapshot of the per-request table (status_json)
  std::string lora_json_;  // thread-safe cached snapshot of backend lora_json()
  std::vector<LoraAdapterState> lora_adapters_;  // thread-safe typed adapter state snapshot
  std::atomic<int> inflight_{0};
  std::atomic<int> active_count_{0};
  std::atomic<int> queued_count_{0};
  std::atomic<uint64_t> rr_seq_{0};
  std::chrono::steady_clock::time_point last_ram_check_{};
  bool admit_blocked_ = false;
  bool clamp_depth_rem_ = false;
  int multi_mode_ = -1;
  int quantum_windows_ = 4;
  std::vector<std::unique_ptr<Scheduler>> peer_replicas_;
};

}  // namespace vx::serve
