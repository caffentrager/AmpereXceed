#include "serve/sched.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <format>
#include <limits>
#include <new>
#include <optional>

#include "core/error.h"
#include "core/json.h"
#include "platform/ram_probe.h"
#include "spec/adaptive_relax.h"
#include "spec/philox.h"
#include "spec/prose.h"

#include <nlohmann/json.hpp>

namespace vx::serve {

using Clock = std::chrono::steady_clock;

namespace {
double ms_between(Clock::time_point a, Clock::time_point b) { return std::chrono::duration<double, std::milli>(b - a).count(); }
double ewma(double old, double x) { return old <= 0 ? x : 0.7 * old + 0.3 * x; }
bool is_prefix(const std::vector<int32_t>& p, const std::vector<int32_t>& of) {
  return p.size() <= of.size() && std::equal(p.begin(), p.end(), of.begin());
}

bool safe_cancelled(const Sink* s) noexcept {
  if (!s) return false;
  try {
    return s->cancelled();
  } catch (...) {
    return true;
  }
}

void safe_on_done(Sink* s, Finish f, const Usage& u, const std::string& err) noexcept {
  if (!s) return;
  try {
    s->on_done(f, u, err);
  } catch (...) {
  }
}
}  // namespace

const char* finish_name(Finish f) {
  switch (f) {
    case Finish::Stop: return "stop";
    case Finish::Length: return "length";
    case Finish::ContextFull: return "length";
    case Finish::Cancel: return "cancelled";
    case Finish::Error: return "error";
    default: return "";
  }
}

struct Scheduler::Req {
  enum class State : uint8_t { Queued, Prefill, Decode, Done };
  uint64_t id = 0;
  GenRequest g;
  State state = State::Queued;
  int slot = -1;
  size_t fed = 0;                 // prompt tokens in the slot (reused + prefilled)
  int32_t root = -1;              // pending token (sampled, emitted, not fed)
  spec::SamplerState sst;         // committed sampler state (generated history, grammar)
  spec::ProseState prose;         // per-request prose / structured-output state
  spec::AdaptiveRelaxState adaptive_relax;  // per-request adaptive relaxed acceptance controller
  float last_relax_base_r = 0.f;  // domain/prose base threshold of the last launched decode window
  std::vector<int32_t> hist;      // every token in the slot (prompt + fed generated tokens), for parking
  int generated = 0;
  uint64_t last_served = 0;
  bool shared_needed = false;     // snapshot the shared prefix when the prefill reaches it
  PrefillPath prefill_path = PrefillPath::Existing;
  int lane = -1;                  // Async lanes: the lane whose window holds this request now (-1 = none)
  bool cancel_pending = false;    // cancelled while in flight: ends when its lane's window has drained
  int32_t last_tok = -1;          // degeneration guard: last emitted token id
  int repeat_cnt = 0;             // consecutive occurrences of last_tok
  bool in_think = false;          // reasoning budget guard: currently inside <think>...</think>
  bool think_open_allowed = false;  // may enter <think> when model emits think_start_id near start of reply
  bool suppress_overlap = false;  // suppress L1 window overlap near or at reasoning budget cap
  int think_tokens = 0;           // tokens generated inside <think>
  std::string vision_key;         // SHA-256 summary of vision spans (empty for text-only)
  size_t first_vision_pos = std::numeric_limits<size_t>::max();  // index of first vision token in prompt
  std::vector<float> cached_prompt_logits;  // turn logits restored from RadixPrefixCache
  bool used_async_delivery = false;         // v0.5.0 M4: on_tokens dispatched via delivery_th_
  Usage u;
  Clock::time_point t_submit, t_admit;
};

struct Scheduler::Cached {
  std::vector<int32_t> tokens;
  SnapshotId snap = -1;           // >= 0: a snapshot
  int slot = -1;                  // >= 0: a parked live slot
  bool shared = false;
  std::vector<float> logits;      // after the last token (turn snapshots), empty otherwise
  uint64_t last = 0;
  // KV precision and chunk policy belong to this scheduler/backend lifetime; preserve its producer as well.
  PrefillPath prefill_path = PrefillPath::Existing;
  std::string vision_key;         // empty for text-only entries; must match identically for multimodal reuse
};

struct Scheduler::RadixNode {
  std::map<std::vector<int32_t>, std::unique_ptr<RadixNode>> page_children;  // full page_tokens edges
  std::map<std::vector<int32_t>, std::unique_ptr<RadixNode>> tail_children;  // sub-page turn/shared leaves (1..page_tokens-1)
  RadixNode* parent = nullptr;
  size_t depth_tokens = 0;
  PrefixId prefix_id = -1;     // >= 0 when held in L1 VRAM (in_ram=false) or L2 Host RAM (in_ram=true)
  bool in_ram = false;         // true when demoted from L1 VRAM to L2 Host RAM
  std::string disk_path;       // non-empty when persisted in L3 NVMe disk cache
  uint64_t disk_token_hash = 0;
  PrefillPath prefill_path = PrefillPath::Existing;
  std::vector<float> logits;
  bool shared = false;
  uint64_t last = 0;
  bool has_entry() const { return prefix_id >= 0 || !disk_path.empty(); }
  bool is_l1() const { return prefix_id >= 0 && !in_ram; }
  bool is_l2() const { return prefix_id >= 0 && in_ram; }
  bool is_l3_only() const { return prefix_id < 0 && !disk_path.empty(); }
};

struct Scheduler::LaneRun {
  bool busy = false;
  int reserved_kv_pages = 0;
  std::vector<DecodeItem> items;
  std::vector<Req*> who;
  Clock::time_point t0{};
};

Scheduler::Scheduler(Backend& b, const SchedConfig& c) : b_(b), c_(c) {
  if (c_.max_active <= 0) c_.max_active = b_.info().max_slots;
  if (c_.prefill_pass_fixed_ms <= 0.0 && c_.cost.prefill_pass_fixed_ms > 0.0)
    c_.prefill_pass_fixed_ms = c_.cost.prefill_pass_fixed_ms;
  if (c_.prefill_pass_fixed_ms <= 0.0 && b_.info().prefill_pass_fixed_ms > 0.0) {
    c_.prefill_pass_fixed_ms = b_.info().prefill_pass_fixed_ms;
  }
  if (c_.prefill_pass_fixed_ms <= 0.0 && b_.info().offloading && b_.info().expert_residency < 0.95)
    c_.prefill_pass_fixed_ms = (1.0 - b_.info().expert_residency) * 280.0;
  c_.cost.prefill_pass_fixed_ms = c_.prefill_pass_fixed_ms;
  const char* rx_env = std::getenv("VX_RADIX_CACHE");
  const bool rx_allowed = !rx_env || !*rx_env || std::atoi(rx_env) != 0;
  radix_on_ = c_.radix_cache && b_.info().radix_cache && rx_allowed && c_.max_radix_nodes > 0;
  radix_root_ = std::make_unique<RadixNode>();
  // v0.5.0 M3 HiCache: L2 Host RAM cap and L3 NVMe persistent prefix cache
  {
    int ram_mb = c_.hicache_ram_mb;
    if (ram_mb < 0) {
      const char* e = std::getenv("VX_PREFIX_CACHE_RAM_MB");
      if (!e || !*e) e = std::getenv("VX_HICACHE_RAM_MB");
      if (e && *e) ram_mb = std::atoi(e);
    }
    if (ram_mb == 0) {
      hicache_ram_bytes_ = 0;
    } else if (ram_mb > 0) {
      hicache_ram_bytes_ = static_cast<uint64_t>(ram_mb) * 1024ULL * 1024ULL;
    } else {
      const uint64_t avail_b = platform::ram_probe().avail;
      const uint64_t auto_cap = avail_b > 0 ? std::min<uint64_t>(4ULL << 30, avail_b / 4u) : (256ULL << 20);
      hicache_ram_bytes_ = auto_cap;
    }
    std::string dir = c_.prefix_cache_dir;
    if (dir.empty()) {
      const char* de = std::getenv("VX_PREFIX_CACHE_DIR");
      if (de && *de) dir = de;
    }
    double max_gb = c_.prefix_cache_max_gb;
    if (const char* ge = std::getenv("VX_PREFIX_CACHE_MAX_GB"); ge && *ge) {
      const double v = std::atof(ge);
      if (std::isfinite(v) && v > 0.0) max_gb = v;
    }
    if (!dir.empty() && max_gb > 0.0) {
      disk_cache_ = PrefixDiskCache(dir, static_cast<uint64_t>(max_gb * 1024.0 * 1024.0 * 1024.0));
    }
  }
  if (radix_on_) {
    b_.set_kv_evict_callback([this](int need_pages) { return evict_radix_leaves(need_pages); });
    if (disk_cache_.enabled()) radix_warm_from_disk();
  }
  const char* s_clamp = std::getenv("VX_SCHED_CLAMP_DEPTH_REM");
  clamp_depth_rem_ = (s_clamp && *s_clamp && std::atoi(s_clamp) > 0);
  const char* s_mm = std::getenv("VX_SCHED_MULTI_MODE");
  multi_mode_ = (s_mm && *s_mm) ? std::atoi(s_mm) : -1;
  const char* s_qw = std::getenv("VX_SCHED_QUANTUM_WINDOWS");
  quantum_windows_ = (s_qw && *s_qw) ? std::max(1, std::atoi(s_qw)) : 4;
  for (int l = 0; l < std::min(2, b_.max_lanes()); ++l) lanes_.push_back(std::make_unique<LaneRun>());
  {
    const char* ao_env = std::getenv("VX_ASYNC_OVERLAP");
    const bool ao_allowed = !ao_env || !*ao_env || std::atoi(ao_env) != 0;
    async_overlap_on_ = c_.async_overlap && ao_allowed && !c_.reproducible;
    if (async_overlap_on_) {
      delivery_th_ = std::thread([this] { delivery_loop(); });
    }
  }
  try {
    lora_json_ = b_.lora_json();
    lora_adapters_ = b_.lora_adapters_state();
  } catch (...) {
    lora_json_ = "{\"adapters\":[]}";
    lora_adapters_.clear();
  }
  th_ = std::thread([this] { loop(); });
}

Scheduler::~Scheduler() { stop(); }

void Scheduler::delivery_loop() {
  for (;;) {
    DeliveryTask task;
    {
      std::unique_lock lk(delivery_mu_);
      delivery_cv_.wait(lk, [&] { return delivery_stop_ || !delivery_q_.empty(); });
      if (delivery_q_.empty() && delivery_stop_) break;
      task = std::move(delivery_q_.front());
      delivery_q_.pop_front();
    }
    if (!task.sink) continue;
    if (task.is_done) {
      safe_on_done(task.sink.get(), task.finish_reason, task.usage, task.error);
    } else {
      try {
        if (!task.logprobs.empty()) task.sink->on_logprobs(task.logprobs.data(), task.logprobs.size());
        if (!task.tokens.empty()) (void)task.sink->on_tokens(task.tokens.data(), task.tokens.size());
      } catch (...) {
      }
    }
  }
}

void Scheduler::enqueue_delivery(DeliveryTask task) {
  if (batching_window_deliveries_) {
    staged_deliveries_.push_back(std::move(task));
    return;
  }
  {
    std::lock_guard lk(delivery_mu_);
    delivery_q_.push_back(std::move(task));
  }
  delivery_cv_.notify_one();
}

void Scheduler::flush_staged_deliveries() {
  if (staged_deliveries_.empty()) return;
  {
    std::lock_guard lk(delivery_mu_);
    for (auto& t : staged_deliveries_) delivery_q_.push_back(std::move(t));
  }
  staged_deliveries_.clear();
  delivery_cv_.notify_one();
}

void Scheduler::stop_delivery_worker() {
  {
    std::lock_guard lk(delivery_mu_);
    delivery_stop_ = true;
  }
  delivery_cv_.notify_all();
  if (delivery_th_.joinable()) delivery_th_.join();
}

void Scheduler::add_replica(Backend& b) {
  auto rep = std::make_unique<Scheduler>(b, c_);
  rep->replica_tag_ = static_cast<uint64_t>(peer_replicas_.size() + 1) << 48;
  peer_replicas_.push_back(std::move(rep));
}

uint64_t Scheduler::submit(GenRequest g) {
  if (peer_replicas_.empty()) return submit_local(std::move(g));
  const size_t n = 1 + peer_replicas_.size();
  const uint64_t rr = rr_seq_.fetch_add(1, std::memory_order_relaxed);
  auto is_faulted = [&](size_t idx) -> bool {
    if (idx == 0) {
      std::lock_guard lk(stat_mu_);
      return backend_faulted_;
    }
    return peer_replicas_[idx - 1]->backend_faulted();
  };
  auto load_of = [&](size_t idx) -> int {
    return idx == 0 ? inflight_.load(std::memory_order_relaxed)
                    : peer_replicas_[idx - 1]->inflight_.load(std::memory_order_relaxed);
  };
  size_t best = rr % n;
  bool best_faulted = is_faulted(best);
  int best_load = load_of(best);
  for (size_t step = 1; step < n; ++step) {
    const size_t idx = (rr + step) % n;
    const bool flt = is_faulted(idx);
    const int load = load_of(idx);
    if ((best_faulted && !flt) || (flt == best_faulted && load < best_load)) {
      best = idx;
      best_faulted = flt;
      best_load = load;
    }
  }
  if (best == 0) return submit_local(std::move(g));
  const uint64_t sub_id = peer_replicas_[best - 1]->submit_local(std::move(g));
  if (sub_id == 0) return 0;
  return (static_cast<uint64_t>(best) << 48) | (sub_id & 0x0000FFFFFFFFFFFFull);
}

uint64_t Scheduler::submit_local(GenRequest g) {
  if (g.sampler.relaxed()) {
    const std::string& bmode = b_.info().mode;
    if (c_.reproducible || (!bmode.empty() && bmode != "default" && bmode != "fast" && bmode != "mock")) {
      Usage u_bad;
      u_bad.error_status = 400;
      safe_on_done(g.sink.get(), Finish::Error, u_bad,
                   "relaxed acceptance is lossy and cannot be used in exact or reproducible mode");
      std::lock_guard lk(stat_mu_);
      st_.submitted++;
      st_.finished++;
      st_.errors++;
      return 0;
    }
    if (g.sampler.grammar != nullptr || !g.sampler.greedy()) {
      Usage u_bad;
      u_bad.error_status = 400;
      safe_on_done(g.sink.get(), Finish::Error, u_bad,
                   "relaxed acceptance requires unshaped greedy sampling without grammar");
      std::lock_guard lk(stat_mu_);
      st_.submitted++;
      st_.finished++;
      st_.errors++;
      return 0;
    }
  }
  // Queue depth cap (adapted from BASALT src/server/service.py, MIT):
  // reject immediately when the waiting queue is at capacity so callers receive HTTP 503 instead of unbounded latency.
  const int prev_q = queued_count_.fetch_add(1, std::memory_order_acq_rel);
  if (c_.max_queue > 0 && prev_q >= c_.max_queue) {
    queued_count_.fetch_sub(1, std::memory_order_acq_rel);
    Usage u_full;
    u_full.error_status = 503;
    safe_on_done(g.sink.get(), Finish::Error, u_full, "queue_full: server queue is full (--max-queue)");
    std::lock_guard lk(stat_mu_);
    st_.submitted++;
    st_.finished++;
    st_.errors++;
    return 0;
  }
  auto r = std::make_unique<Req>();
  r->g = std::move(g);
  r->in_think = r->g.start_in_think;
  r->think_open_allowed = r->g.detect_think_start && !r->g.start_in_think && r->g.think_start_id >= 0;
  r->vision_key = vision::build_vision_cache_key(r->g.vision_spans);
  for (const auto& sp : r->g.vision_spans) {
    if (sp.token_offset >= 0) r->first_vision_pos = std::min(r->first_vision_pos, static_cast<size_t>(sp.token_offset));
  }
  if (!r->g.sampler.prose && c_.prose) r->g.sampler.prose = c_.prose;
  if (r->g.sampler.prose) {
    r->prose = spec::ProseState(r->g.sampler.prose);
    r->prose.sync_prompt_think(r->g.prompt, r->g.start_in_think);
  }
  r->prefill_path = c_.prefill_path;
  r->t_submit = Clock::now();
  inflight_.fetch_add(1, std::memory_order_relaxed);
  uint64_t id = 0;
  {
    std::lock_guard lk(mu_);
    if (stop_) {
      queued_count_.fetch_sub(1, std::memory_order_acq_rel);
      inflight_.fetch_sub(1, std::memory_order_relaxed);
      Usage u_stop;
      u_stop.error_status = 503;
      safe_on_done(r->g.sink.get(), Finish::Cancel, u_stop, "server shutting down");
      return 0;
    }
    id = r->id = next_id_++;
    inbox_.push_back(std::move(r));
  }
  {
    std::lock_guard lk(stat_mu_);
    st_.submitted++;
  }
  cv_.notify_all();
  return id;
}

bool Scheduler::cancel(uint64_t id) {
  const size_t rep = static_cast<size_t>(id >> 48);
  if (rep > 0 && rep <= peer_replicas_.size()) {
    return peer_replicas_[rep - 1]->cancel(id & 0x0000FFFFFFFFFFFFull);
  }
  std::lock_guard lk(mu_);
  cancel_ids_.push_back(id);
  cv_.notify_all();
  return true;
}

void Scheduler::request_sleep() {
  for (auto& p : peer_replicas_) p->request_sleep();
  std::lock_guard lk(mu_);
  want_sleep_ = true;
  want_wake_ = false;
  cv_.notify_all();
}
void Scheduler::request_wake() {
  for (auto& p : peer_replicas_) p->request_wake();
  std::lock_guard lk(mu_);
  want_wake_ = true;
  want_sleep_ = false;
  cv_.notify_all();
}

void Scheduler::stop() {
  for (auto& p : peer_replicas_) p->stop();
  {
    std::lock_guard lk(mu_);
    if (stop_ && !th_.joinable()) {
      stop_delivery_worker();
      return;
    }
    stop_ = true;
  }
  cv_.notify_all();
  if (th_.joinable()) th_.join();
  stop_delivery_worker();
}

SchedStats Scheduler::stats() const {
  SchedStats out;
  {
    std::lock_guard lk(stat_mu_);
    out = st_;
  }
  for (const auto& p : peer_replicas_) {
    const SchedStats ps = p->stats();
    out.submitted += ps.submitted;
    out.finished += ps.finished;
    out.cancelled += ps.cancelled;
    out.errors += ps.errors;
    out.ticks += ps.ticks;
    out.windows += ps.windows;
    out.decode_rows += ps.decode_rows;
    out.prefill_calls += ps.prefill_calls;
    out.prefill_tokens += ps.prefill_tokens;
    out.reused_tokens += ps.reused_tokens;
    out.reuse_hits += ps.reuse_hits;
    out.snapshots += ps.snapshots;
    out.restores += ps.restores;
    out.parked_hits += ps.parked_hits;
    out.queued += ps.queued;
    out.active += ps.active;
    out.parked += ps.parked;
    out.snapshots_held += ps.snapshots_held;
    out.lane_windows[0] += ps.lane_windows[0];
    out.lane_windows[1] += ps.lane_windows[1];
    out.stagger_probes += ps.stagger_probes;
    out.radix_hits += ps.radix_hits;
    out.radix_l2_hits += ps.radix_l2_hits;
    out.radix_l3_hits += ps.radix_l3_hits;
    out.radix_demotions += ps.radix_demotions;
    out.radix_disk_writes += ps.radix_disk_writes;
    out.async_deliver_batches += ps.async_deliver_batches;
    out.radix_nodes += ps.radix_nodes;
    out.radix_l2_nodes += ps.radix_l2_nodes;
    out.radix_l3_nodes += ps.radix_l3_nodes;
  }
  return out;
}

BackendStats Scheduler::aggregate_backend_stats() const {
  BackendStats out = b_.stats();
  for (const auto& p : peer_replicas_) {
    const BackendStats ps = p->aggregate_backend_stats();
    out.windows += ps.windows;
    out.decode_rows += ps.decode_rows;
    out.prefill_tokens += ps.prefill_tokens;
    out.decode_ms += ps.decode_ms;
    out.prefill_ms += ps.prefill_ms;
    out.snapshots += ps.snapshots;
    out.restores += ps.restores;
    out.snapshot_ms += ps.snapshot_ms;
    out.restore_ms += ps.restore_ms;
    out.misses += ps.misses;
    out.miss_bytes += ps.miss_bytes;
  }
  return out;
}

std::string Scheduler::status_json() const {
  std::string local;
  {
    std::lock_guard lk(stat_mu_);
    local = status_;
  }
  if (peer_replicas_.empty()) return local;
  try {
    nlohmann::json merged = local.empty() ? nlohmann::json::object() : nlohmann::json::parse(local);
    if (!merged.is_object()) merged = nlohmann::json::object();
    if (!merged.contains("requests") || !merged["requests"].is_array()) merged["requests"] = nlohmann::json::array();
    if (!merged.contains("cache") || !merged["cache"].is_array()) merged["cache"] = nlohmann::json::array();
    int64_t rx_total = merged.value("radix_nodes", int64_t{0});
    int64_t rx_l2_total = merged.value("radix_l2_nodes", int64_t{0});
    int64_t rx_l3_total = merged.value("radix_l3_nodes", int64_t{0});
    bool all_sleeping = merged.value("sleeping", false);
    for (const auto& p : peer_replicas_) {
      const std::string ps = p->status_json();
      if (ps.empty()) continue;
      const nlohmann::json pj = nlohmann::json::parse(ps);
      if (!pj.is_object()) continue;
      all_sleeping = all_sleeping && pj.value("sleeping", false);
      rx_total += pj.value("radix_nodes", int64_t{0});
      rx_l2_total += pj.value("radix_l2_nodes", int64_t{0});
      rx_l3_total += pj.value("radix_l3_nodes", int64_t{0});
      if (pj.contains("requests") && pj["requests"].is_array()) {
        for (const auto& item : pj["requests"]) merged["requests"].push_back(item);
      }
      if (pj.contains("cache") && pj["cache"].is_array()) {
        for (const auto& item : pj["cache"]) merged["cache"].push_back(item);
      }
    }
    merged["sleeping"] = all_sleeping;
    merged["radix_nodes"] = rx_total;
    merged["radix_l2_nodes"] = rx_l2_total;
    merged["radix_l3_nodes"] = rx_l3_total;
    return merged.dump();
  } catch (const std::exception&) {
    return local;
  }
}

bool Scheduler::backend_faulted() const {
  bool self_fault = false;
  {
    std::lock_guard lk(stat_mu_);
    self_fault = backend_faulted_;
  }
  if (peer_replicas_.empty()) return self_fault;
  if (!self_fault) return false;
  for (const auto& p : peer_replicas_)
    if (!p->backend_faulted()) return false;
  return true;
}

std::string Scheduler::backend_fault_message() const {
  std::string msg;
  {
    std::lock_guard lk(stat_mu_);
    msg = backend_fault_msg_;
  }
  if (!msg.empty()) return msg;
  for (const auto& p : peer_replicas_) {
    std::string pm = p->backend_fault_message();
    if (!pm.empty()) return pm;
  }
  return "backend faulted";
}

void Scheduler::latch_if_device_fault(const std::exception& e) {
  if (dynamic_cast<const DeviceFaultError*>(&e) == nullptr) return;
  latch_fault(e.what());
}

void Scheduler::latch_fault(const std::string& msg) {
  std::lock_guard lk(stat_mu_);
  backend_faulted_ = true;
  if (backend_fault_msg_.empty()) backend_fault_msg_ = msg;
}

void Scheduler::loop() {
  auto idle_since = Clock::now();
  auto last_status_ts = Clock::now() - std::chrono::seconds(1);
  uint64_t last_status_sig = ~uint64_t{0};
  for (;;) {
    std::vector<uint64_t> cancels;
    std::deque<std::shared_ptr<LoraScaleReq>> pending_lora;
    bool sleep_req = false, wake_req = false;
    bool admit_paused = false;
    uint64_t snap_next_id = 0;
    {
      std::lock_guard lk(mu_);
      while (!inbox_.empty()) {
        queue_.push_back(std::move(inbox_.front()));
        inbox_.pop_front();
        admit_blocked_ = false;
      }
      if (stop_) break;
      cancels.swap(cancel_ids_);
      pending_lora.swap(lora_reqs_);
      admit_paused = lora_pause_admit_.load(std::memory_order_acquire);
      std::swap(sleep_req, want_sleep_);
      if (!admit_paused) {
        std::swap(wake_req, want_wake_);
      }
      snap_next_id = next_id_;
    }
    if (!pending_lora.empty()) {
      std::vector<LoraScaleStatus> results(pending_lora.size(), LoraScaleStatus::NotFound);
      for (size_t i = 0; i < pending_lora.size(); ++i) {
        results[i] = execute_lora_op_on_thread(*pending_lora[i]);
      }
      {
        std::lock_guard lk(mu_);
        for (size_t i = 0; i < pending_lora.size(); ++i) {
          pending_lora[i]->status = results[i];
          pending_lora[i]->done = true;
        }
      }
      lora_cv_.notify_all();
    }
    if (sleep_req) sleep_pending_ = true;
    if (wake_req) sleep_pending_ = false;
    for (uint64_t id : cancels) {
      for (auto& r : queue_)
        if (r->id == id) finish(*r, Finish::Cancel);
      for (auto& r : active_)
        if (r->id == id && r->state != Req::State::Done) {
          if (r->lane >= 0 || any_lane_busy()) r->cancel_pending = true;  // Async lane in flight: end once lanes drain
          else {
            if (!backend_faulted_ && b_.has_inflight_overlap()) {
              try {
                b_.abort_inflight_overlap();
              } catch (const std::exception& e) {
                latch_if_device_fault(e);
              }
            }
            finish(*r, Finish::Cancel);
          }
        }
    }
    std::erase_if(queue_, [](const auto& r) { return r->state == Req::State::Done; });
    std::erase_if(active_, [](const auto& r) { return r->state == Req::State::Done; });
    std::string wake_err;
    const bool need_wake = wake_req || (!admit_paused && !queue_.empty()) || !active_.empty();
    bool attempted_wake = false;
    if (need_wake && !backend_faulted_ && b_.sleeping()) {
      attempted_wake = true;
      try {
        b_.wake();
      } catch (const std::exception& e) {
        latch_if_device_fault(e);
        wake_err = e.what();
      }
    }
    if (b_.sleeping() && (!queue_.empty() || !active_.empty()) && (attempted_wake || backend_faulted_)) {
      std::string fail_msg;
      {
        std::lock_guard lk(stat_mu_);
        fail_msg = backend_faulted_
                       ? (backend_fault_msg_.empty() ? "backend faulted" : "backend faulted: " + backend_fault_msg_)
                       : (wake_err.empty() ? "backend failed to wake from sleep" : wake_err);
      }
      for (auto& r : active_) {
        r->slot = -1;
        if (r->state != Req::State::Done) {
          if (safe_cancelled(r->g.sink.get())) finish(*r, Finish::Cancel);
          else finish(*r, Finish::Error, fail_msg, 503);
        }
      }
      active_.clear();
      for (auto& r : queue_) {
        r->slot = -1;
        if (r->state != Req::State::Done) {
          if (safe_cancelled(r->g.sink.get())) finish(*r, Finish::Cancel);
          else finish(*r, Finish::Error, fail_msg, 503);
        }
      }
      queue_.clear();
      idle_since = Clock::now();
      const int rx_held = radix_checkpoint_count();
      {
        std::lock_guard lk(stat_mu_);
        st_.queued = 0;
        st_.active = 0;
        st_.parked = st_.snapshots_held = 0;
        for (const auto& e : cache_) (e.slot >= 0 ? st_.parked : st_.snapshots_held)++;
        st_.radix_nodes = rx_held;
        {
          std::lock_guard rlk(radix_mu_);
          st_.radix_l2_nodes = radix_l2_count_;
          st_.radix_l3_nodes = radix_l3_count_;
        }
        st_.snapshots_held += rx_held;
        JsonWriter j;
        j.begin_object().key("sleeping").value(b_.sleeping()).key("requests").begin_array().end_array().key("cache").begin_array();
        for (const auto& e : cache_)
          j.begin_object().key("kind").value(e.slot >= 0 ? "parked" : e.shared ? "shared" : "turn").key("tokens")
              .value(static_cast<int64_t>(e.tokens.size())).end_object();
        j.end_array().key("radix_nodes").value(rx_held)
            .key("radix_l2_nodes").value(st_.radix_l2_nodes)
            .key("radix_l3_nodes").value(st_.radix_l3_nodes)
            .end_object();
        status_ = j.str();
      }
      continue;
    }
    bool worked = false;
    auto handle_tick_error = [&](bool req_scoped, int target_slot, int err_status, const std::string& what) {
      std::vector<int> win_slots;
      win_slots.swap(decode_window_slots_);
      for (const auto& lp : lanes_) {
        if (lp && lp->busy) {
          for (const Req* lr : lp->who) {
            if (lr && lr->slot >= 0 && std::find(win_slots.begin(), win_slots.end(), lr->slot) == win_slots.end())
              win_slots.push_back(lr->slot);
          }
        }
      }
      if (!req_scoped) {
        std::lock_guard lk(stat_mu_);
        backend_faulted_ = true;
        if (backend_fault_msg_.empty()) backend_fault_msg_ = what;
      }
      drain_lanes_quietly();
      if (req_scoped) {
        if (!win_slots.empty()) {
          // A mid-decode-window error leaves all slots in that window with drafted state consumed before commit:
          // close every slot in the aborted window so no sibling enters the next tick without a pending step.
          for (auto& r : active_) {
            if (r->state == Req::State::Done) continue;
            if (std::find(win_slots.begin(), win_slots.end(), r->slot) == win_slots.end()) continue;
            if (r->slot == target_slot || (target_slot < 0 && win_slots.size() == 1)) {
              finish(*r, Finish::Error, what, err_status);
            } else {
              finish(*r, Finish::Error,
                     err_status >= 500 ? what : std::string("decode window aborted due to a concurrent request error"),
                     503);
            }
          }
        } else {
          Req* victim = nullptr;
          if (target_slot >= 0) {
            for (auto& r : active_)
              if (r->slot == target_slot && r->state != Req::State::Done) {
                victim = r.get();
                break;
              }
          }
          if (!victim && tick_prefill_id_ != 0) {
            for (auto& r : active_)
              if (r->id == tick_prefill_id_ && r->state != Req::State::Done) {
                victim = r.get();
                break;
              }
          }
          if (!victim) {
            for (auto& r : active_)
              if (r->state == Req::State::Prefill) {
                victim = r.get();
                break;
              }
          }
          if (!victim) {
            for (auto& r : active_) {
              if (r->state == Req::State::Done) continue;
              if (!victim || r->id > victim->id) victim = r.get();
            }
          }
          if (victim) finish(*victim, Finish::Error, what, err_status);
        }
      } else {
        for (auto& r : active_)
          if (r->state != Req::State::Done) finish(*r, Finish::Error, what, 503);
      }
      tick_prefill_id_ = 0;
      if (backend_faulted_) {
        std::string fmsg;
        {
          std::lock_guard lk(stat_mu_);
          fmsg = backend_fault_msg_.empty() ? "backend faulted" : "backend faulted: " + backend_fault_msg_;
        }
        for (auto& r : active_)
          if (r->state != Req::State::Done) finish(*r, Finish::Error, fmsg, 503);
      }
      std::erase_if(active_, [](const auto& r) { return r->state == Req::State::Done; });
      if (backend_faulted_) {
        std::string fmsg;
        {
          std::lock_guard lk(stat_mu_);
          fmsg = backend_fault_msg_.empty() ? "backend faulted" : "backend faulted: " + backend_fault_msg_;
        }
        for (auto& r : queue_)
          if (r->state != Req::State::Done) finish(*r, Finish::Error, fmsg, 503);
        std::erase_if(queue_, [](const auto& r) { return r->state == Req::State::Done; });
      }
      worked = true;
    };
    auto fail_on_latched_fault = [&]() {
      if (!backend_faulted_) return;
      std::string fmsg;
      {
        std::lock_guard lk(stat_mu_);
        fmsg = backend_fault_msg_.empty() ? "backend faulted" : "backend faulted: " + backend_fault_msg_;
      }
      drain_lanes_quietly();
      for (auto& r : active_)
        if (r->state != Req::State::Done) finish(*r, Finish::Error, fmsg, 503);
      std::erase_if(active_, [](const auto& r) { return r->state == Req::State::Done; });
      for (auto& r : queue_)
        if (r->state != Req::State::Done) finish(*r, Finish::Error, fmsg, 503);
      std::erase_if(queue_, [](const auto& r) { return r->state == Req::State::Done; });
    };
    if (backend_faulted_) {
      fail_on_latched_fault();
    } else if (!b_.sleeping()) {
      try {
        worked = tick();
      } catch (const RequestError& re) {
        handle_tick_error(true, re.slot, re.http_status > 0 ? re.http_status : 400, re.what());
      } catch (const DeviceFaultError& de) {
        handle_tick_error(false, -1, 503, de.what());
      } catch (const std::bad_alloc& ba) {
        handle_tick_error(true, -1, 503, ba.what());
      } catch (const std::exception& e) {
        handle_tick_error(false, -1, 503, e.what());
      }
      if (backend_faulted_) {
        fail_on_latched_fault();
        worked = true;
      }
    }
    if (worked) idle_since = Clock::now();
    const bool idle = queue_.empty() && active_.empty();
    if (idle && !admit_paused && !lora_pause_admit_.load(std::memory_order_acquire) &&
        !backend_faulted_ && !b_.sleeping() &&
        (sleep_pending_ || (c_.idle_sleep_s > 0 && ms_between(idle_since, Clock::now()) > 1000.0 * c_.idle_sleep_s))) {
      sleep_pending_ = false;
      const bool drop_pp_snaps = (b_.info().kv_bytes_per_token == 0);
      for (size_t i = cache_.size(); i-- > 0 && !backend_faulted_;)  // parked slots (and PP snapshots cleared on sleep) go with device state
        if (cache_[i].slot >= 0 || drop_pp_snaps) drop_cached(i);
      if (!backend_faulted_) clear_radix_cache();
      if (!backend_faulted_) {
        try {
          b_.sleep();
        } catch (const std::exception& e) {
          latch_if_device_fault(e);
        }
      }
      if (!b_.sleeping()) idle_since = Clock::now();
    }
    const int rx_held = radix_checkpoint_count();
    const bool sleeping_now = b_.sleeping();
    uint64_t n_pf = 0;
    for (const auto& r : active_) {
      if (r->state == Req::State::Prefill) ++n_pf;
    }
    const uint64_t status_sig =
        (static_cast<uint64_t>(sleeping_now) << 63) ^
        (static_cast<uint64_t>(queue_.size() & 0xFFFFu) << 47) ^
        (static_cast<uint64_t>(active_.size() & 0xFFFFu) << 31) ^
        (static_cast<uint64_t>(n_pf & 0xFFu) << 23) ^
        (static_cast<uint64_t>(cache_.size() & 0xFFu) << 15) ^
        (static_cast<uint64_t>(static_cast<uint32_t>(rx_held) & 0x7FFFu)) ^
        (snap_next_id * 0x9E3779B97F4A7C15ull);
    const auto now_st = Clock::now();
    const bool rebuild_json = (!worked || status_sig != last_status_sig || ms_between(last_status_ts, now_st) >= 50.0);
    {
      std::lock_guard lk(stat_mu_);
      st_.queued = static_cast<int>(queue_.size());
      st_.active = static_cast<int>(active_.size());
      st_.parked = st_.snapshots_held = 0;
      for (const auto& e : cache_) (e.slot >= 0 ? st_.parked : st_.snapshots_held)++;
      st_.radix_nodes = rx_held;
      {
        std::lock_guard rlk(radix_mu_);
        st_.radix_l2_nodes = radix_l2_count_;
        st_.radix_l3_nodes = radix_l3_count_;
      }
      st_.snapshots_held += rx_held;
      if (rebuild_json) {
        last_status_ts = now_st;
        last_status_sig = status_sig;
        JsonWriter j;
        j.begin_object().key("sleeping").value(sleeping_now).key("requests").begin_array();
        auto row = [&](const Req& r, const char* where) {
          const uint64_t pub_id = replica_tag_ | (r.id & 0x0000FFFFFFFFFFFFull);
          j.begin_object().key("id").value(pub_id).key("state").value(where).key("slot").value(r.slot);
          j.key("priority").value(r.g.priority).key("prompt").value(static_cast<int64_t>(r.g.prompt.size()));
          j.key("fed").value(static_cast<int64_t>(r.fed)).key("generated").value(r.generated).end_object();
        };
        for (const auto& r : queue_) row(*r, "queued");
        for (const auto& r : active_) row(*r, r->state == Req::State::Prefill ? "prefill" : "decode");
        j.end_array().key("cache").begin_array();
        for (const auto& e : cache_)
          j.begin_object().key("kind").value(e.slot >= 0 ? "parked" : e.shared ? "shared" : "turn").key("tokens")
              .value(static_cast<int64_t>(e.tokens.size())).end_object();
        j.end_array().key("radix_nodes").value(rx_held)
            .key("radix_l2_nodes").value(st_.radix_l2_nodes)
            .key("radix_l3_nodes").value(st_.radix_l3_nodes)
            .end_object();
        status_ = j.str();
      }
    }
    if (!worked) {
      std::unique_lock lk(mu_);
      cv_.wait_for(lk, std::chrono::milliseconds(20), [&] {
        const bool paused = lora_pause_admit_.load(std::memory_order_acquire);
        return stop_ || !inbox_.empty() || (!queue_.empty() && !paused) ||
               !cancel_ids_.empty() || !lora_reqs_.empty() || want_sleep_ || (want_wake_ && !paused);
      });
    }
  }
  {
    std::lock_guard lk(mu_);
    for (auto& lr : lora_reqs_) {
      lr->status = LoraScaleStatus::Faulted;
      lr->done = true;
    }
    lora_reqs_.clear();
  }
  lora_cv_.notify_all();
  drain_lanes_quietly();
  for (auto& r : queue_) finish(*r, Finish::Cancel);
  for (auto& r : active_)
    if (r->state != Req::State::Done) finish(*r, Finish::Cancel);
  queue_.clear();
  active_.clear();
  while (!cache_.empty()) drop_cached(cache_.size() - 1);
  if (radix_on_) {
    try {
      b_.set_kv_evict_callback(nullptr);
    } catch (const std::exception&) {
    }
  }
  clear_radix_cache();
}

int Scheduler::take_slot() {
  for (;;) {
    if (backend_faulted_) return -1;
    const int s = b_.open();
    if (s >= 0) return s;
    size_t lru = cache_.size();  // close the least recently used parked slot
    for (size_t i = 0; i < cache_.size(); ++i)
      if (cache_[i].slot >= 0 && (lru == cache_.size() || cache_[i].last < cache_[lru].last)) lru = i;
    if (lru == cache_.size()) return -1;
    if (radix_on_ && cache_[lru].snap < 0 && cache_[lru].vision_key.empty() &&
        static_cast<int>(cache_[lru].tokens.size()) >= c_.min_reuse_tokens) {
      const bool inserted = radix_insert(cache_[lru].tokens, cache_[lru].slot, cache_[lru].prefill_path,
                                         cache_[lru].logits, cache_[lru].shared);
      if (backend_faulted_) return -1;
      if (inserted) {
        drop_cached(lru);
        if (backend_faulted_) return -1;
        continue;
      }
    }
    if (b_.info().snapshots && c_.max_snapshots > 0 && cache_[lru].snap < 0 &&
        static_cast<int>(cache_[lru].tokens.size()) >= c_.min_reuse_tokens &&
        can_save_snapshot(cache_[lru].tokens.size(), cache_[lru].logits.size())) {
      SnapshotId snap = -1;
      try {
        snap = b_.snapshot(cache_[lru].slot);
      } catch (const std::exception& e) {
        latch_if_device_fault(e);
        snap = -1;
      }
      if (backend_faulted_) return -1;
      if (snap >= 0) {
        const int old_slot = cache_[lru].slot;
        cache_[lru].slot = -1;
        cache_[lru].snap = snap;
        try {
          b_.close(old_slot);
        } catch (const std::exception& e) {
          latch_if_device_fault(e);
        }
        if (backend_faulted_) return -1;
        {
          std::lock_guard lk(stat_mu_);
          st_.snapshots++;
        }
        trim_cache();
        if (backend_faulted_) return -1;
        continue;
      }
    }
    drop_cached(lru);
    if (backend_faulted_) return -1;
  }
}

void Scheduler::drop_cached(size_t i) {
  Cached& e = cache_[i];
  if (e.slot >= 0 && !backend_faulted_) {
    try {
      b_.close(e.slot);
    } catch (const std::exception& ex) {
      latch_if_device_fault(ex);
    }
  }
  if (e.snap >= 0 && !backend_faulted_) {
    try {
      b_.drop(e.snap);
    } catch (const std::exception& ex) {
      latch_if_device_fault(ex);
    }
  }
  cache_.erase(cache_.begin() + static_cast<std::ptrdiff_t>(i));
}

size_t Scheduler::pages_for_len(size_t len) const {
  const size_t pt = static_cast<size_t>(std::max(1, b_.info().page_tokens));
  return (len + pt - 1) / pt;
}

int Scheduler::pages_for_growth(size_t cur_len, size_t add_len) const {
  return static_cast<int>(pages_for_len(cur_len + add_len) - pages_for_len(cur_len));
}

int Scheduler::ensure_free_kv_pages(int need_pages) {
  if (backend_faulted_) return 0;
  if (need_pages <= 0 || b_.kv_total_pages() < 0) return std::numeric_limits<int>::max();
  int free_p = b_.kv_free_pages();
  if (free_p < 0 || free_p >= need_pages) return free_p;
  if (radix_on_) {
    while (!backend_faulted_ && free_p >= 0 && free_p < need_pages && radix_checkpoint_count() > 0) {
      if (evict_radix_leaves(need_pages - free_p) <= 0) break;
      if (backend_faulted_) return 0;
      free_p = b_.kv_free_pages();
    }
  }
  while (!backend_faulted_ && free_p >= 0 && free_p < need_pages) {
    size_t lru = cache_.size();
    for (size_t i = 0; i < cache_.size(); ++i) {
      if (cache_[i].slot >= 0 && (lru == cache_.size() || cache_[i].last < cache_[lru].last)) lru = i;
    }
    if (lru == cache_.size()) break;
    drop_cached(lru);
    if (backend_faulted_) return 0;
    free_p = b_.kv_free_pages();
  }
  return backend_faulted_ ? 0 : free_p;
}

bool Scheduler::can_save_snapshot(size_t n_tokens, size_t n_logits) const {
  const uint64_t snap_bytes = b_.info().snapshot_bytes + b_.info().kv_bytes_per_token * n_tokens + n_logits * sizeof(float);
  const bool check_host_ram = (b_.info().snapshot_bytes > 0 || b_.info().kv_bytes_per_token > 0 || c_.ram_guard_gb > 0.0);
  if (!check_host_ram || snap_bytes == 0) return true;
  const uint64_t avail_b = platform::ram_probe().avail;
  if (avail_b == 0) return true;
  const uint64_t reserve_b = c_.ram_guard_gb > 0.0
                                 ? static_cast<uint64_t>(c_.ram_guard_gb * 1e9)
                                 : 1'500'000'000ULL;
  if (avail_b <= reserve_b + 2 * snap_bytes) return false;
  const uint64_t max_snapshot_bytes = (avail_b - reserve_b) / 4u;
  return snap_bytes <= max_snapshot_bytes;
}

bool Scheduler::can_save_radix(size_t n_logits) const {
  const uint64_t cp_bytes = b_.info().snapshot_bytes + n_logits * sizeof(float);
  const bool check_host_ram = (b_.info().snapshot_bytes > 0 || c_.ram_guard_gb > 0.0);
  if (!check_host_ram || cp_bytes == 0) return true;
  const uint64_t avail_b = platform::ram_probe().avail;
  if (avail_b == 0) return true;
  const uint64_t reserve_b = c_.ram_guard_gb > 0.0
                                 ? static_cast<uint64_t>(c_.ram_guard_gb * 1e9)
                                 : 1'500'000'000ULL;
  if (avail_b <= reserve_b + 2 * cp_bytes) return false;
  const uint64_t max_cp_bytes = (avail_b - reserve_b) / 4u;
  return b_.prefix_host_bytes() + cp_bytes <= max_cp_bytes;
}

int Scheduler::radix_checkpoint_count() const {
  std::lock_guard lk(radix_mu_);
  return radix_l1_count_ + radix_l2_count_ + radix_l3_count_;
}

void Scheduler::prune_empty_radix_path(RadixNode* n) {
  while (n && n != radix_root_.get() && !n->has_entry() && n->page_children.empty() && n->tail_children.empty()) {
    RadixNode* p = n->parent;
    if (!p) break;
    bool erased = false;
    for (auto it = p->tail_children.begin(); it != p->tail_children.end(); ++it) {
      if (it->second.get() == n) {
        p->tail_children.erase(it);
        erased = true;
        break;
      }
    }
    if (!erased) {
      for (auto it = p->page_children.begin(); it != p->page_children.end(); ++it) {
        if (it->second.get() == n) {
          p->page_children.erase(it);
          break;
        }
      }
    }
    n = p;
  }
}

uint64_t Scheduler::prefix_compat_hash() const {
  const uint64_t base = b_.prefix_compat_hash();
  if (base == 0) return 0;
  uint64_t h = 14695981039346656037ULL;
  auto mix_u64 = [&](uint64_t v) {
    const uint8_t* p = reinterpret_cast<const uint8_t*>(&v);
    for (size_t i = 0; i < sizeof(v); ++i) {
      h ^= static_cast<uint64_t>(p[i]);
      h *= 1099511628211ULL;
    }
  };
  mix_u64(0x5658534348434831ULL);  // "VXSCHCH1"
  mix_u64(base);
  const int eff_cap = c_.prefill_chunk_max > 0 ? c_.prefill_chunk_max : b_.info().prefill_rows;
  mix_u64(static_cast<uint64_t>(static_cast<int64_t>(eff_cap)));
  mix_u64(static_cast<uint64_t>(static_cast<int64_t>(c_.prefill_chunk_min)));
  mix_u64((c_.reproducible ? 1ULL : 0ULL) | (b_.info().exact_prompt_reuse_only ? 2ULL : 0ULL));
  return h ? h : 1ULL;
}

void Scheduler::radix_warm_from_disk() {
  if (!radix_on_ || !disk_cache_.enabled()) return;
  const uint64_t ch = prefix_compat_hash();
  if (ch == 0) return;
  auto metas = disk_cache_.scan(ch);
  if (metas.empty()) return;
  std::lock_guard lk(radix_mu_);
  if (!radix_root_) return;
  const size_t pt = static_cast<size_t>(std::max(1, b_.info().page_tokens));
  for (auto& em : metas) {
    if (static_cast<int>(em.tokens.size()) < c_.min_reuse_tokens) continue;
    if (b_.info().exact_prompt_reuse_only && em.logits.empty()) continue;
    RadixNode* cur = radix_root_.get();
    size_t off = 0;
    while (off + pt <= em.tokens.size()) {
      std::vector<int32_t> chunk(em.tokens.begin() + static_cast<std::ptrdiff_t>(off),
                                 em.tokens.begin() + static_cast<std::ptrdiff_t>(off + pt));
      auto& ch_node = cur->page_children[chunk];
      if (!ch_node) {
        ch_node = std::make_unique<RadixNode>();
        ch_node->parent = cur;
        ch_node->depth_tokens = off + pt;
      }
      cur = ch_node.get();
      off += pt;
    }
    if (off < em.tokens.size()) {
      std::vector<int32_t> tail(em.tokens.begin() + static_cast<std::ptrdiff_t>(off), em.tokens.end());
      auto& ch_node = cur->tail_children[tail];
      if (!ch_node) {
        ch_node = std::make_unique<RadixNode>();
        ch_node->parent = cur;
        ch_node->depth_tokens = em.tokens.size();
      }
      cur = ch_node.get();
    }
    if (!cur->has_entry()) {
      cur->disk_path = std::move(em.path);
      cur->disk_token_hash = em.token_hash;
      cur->prefill_path = em.prefill_path;
      cur->logits = std::move(em.logits);
      cur->shared = em.shared;
      cur->last = ++clock_;
      ++radix_l3_count_;
    }
  }
}

void Scheduler::clear_radix_cache() {
  std::vector<PrefixId> ids;
  {
    std::lock_guard lk(radix_mu_);
    if (!radix_root_) return;
    auto collect = [&](auto& self, RadixNode* n) -> void {
      if (!n) return;
      if (n->prefix_id >= 0) {
        ids.push_back(n->prefix_id);
        n->prefix_id = -1;
        n->in_ram = false;
      }
      for (auto& [k, ch] : n->page_children) self(self, ch.get());
      for (auto& [k, ch] : n->tail_children) self(self, ch.get());
    };
    collect(collect, radix_root_.get());
    radix_root_->page_children.clear();
    radix_root_->tail_children.clear();
    radix_l1_count_ = 0;
    radix_l2_count_ = 0;
    radix_l3_count_ = 0;
    pinned_prefix_id_ = -1;
  }
  for (PrefixId id : ids) {
    if (backend_faulted_) break;
    try {
      b_.drop_prefix(id);
    } catch (const std::exception& ex) {
      latch_if_device_fault(ex);
    }
  }
}

void Scheduler::drop_radix_prefix(PrefixId id) {
  if (id < 0) return;
  bool dropped_here = false;
  {
    std::lock_guard lk(radix_mu_);
    if (!radix_root_) return;
    RadixNode* found = nullptr;
    auto find_fn = [&](auto& self, RadixNode* n) -> void {
      if (!n || found) return;
      if (n->prefix_id == id) {
        found = n;
        return;
      }
      for (auto& [k, ch] : n->page_children) self(self, ch.get());
      for (auto& [k, ch] : n->tail_children) self(self, ch.get());
    };
    find_fn(find_fn, radix_root_.get());
    if (found) {
      if (found->in_ram) --radix_l2_count_;
      else --radix_l1_count_;
      found->prefix_id = -1;
      found->in_ram = false;
      if (found->disk_path.empty()) {
        found->logits.clear();
        found->shared = false;
        prune_empty_radix_path(found);
      } else {
        ++radix_l3_count_;
      }
      dropped_here = true;
    }
  }
  if (dropped_here && !backend_faulted_) {
    try {
      b_.drop_prefix(id);
    } catch (const std::exception& ex) {
      latch_if_device_fault(ex);
    }
  }
}

uint64_t Scheduler::effective_l2_ram_cap() const {
  uint64_t ram_cap = hicache_ram_bytes_;
  if (ram_cap == 0) return 0;
  const uint64_t avail_b = platform::ram_probe().avail;
  const bool check_host_ram = (b_.info().snapshot_bytes > 0 || c_.ram_guard_gb > 0.0);
  if (check_host_ram && avail_b > 0) {
    const uint64_t reserve_b = c_.ram_guard_gb > 0.0
                                   ? static_cast<uint64_t>(c_.ram_guard_gb * 1e9)
                                   : 1'500'000'000ULL;
    const uint64_t byte_cap = avail_b > reserve_b ? (avail_b - reserve_b) / 4u : 0ULL;
    ram_cap = std::min(ram_cap, byte_cap);
  }
  return ram_cap;
}

void Scheduler::trim_radix_l2(uint64_t reserve_bytes) {
  if (!radix_on_ || backend_faulted_) return;
  const uint64_t ram_cap = effective_l2_ram_cap();
  const uint64_t target_cap = (ram_cap > reserve_bytes) ? (ram_cap - reserve_bytes) : 0ULL;
  const int max_l2_nodes = std::max(64, c_.max_radix_nodes * 4);
  for (;;) {
    if (backend_faulted_) return;
    PrefixId drop_pid = -1;
    {
      std::lock_guard lk(radix_mu_);
      if (!radix_root_ || radix_l2_count_ <= 0) break;
      const bool over_ram = (target_cap == 0) || (b_.prefix_host_bytes() > target_cap);
      const bool over_cnt = (reserve_bytes == 0) && (radix_l2_count_ > max_l2_nodes);
      if (!over_ram && !over_cnt) break;
      RadixNode* best = nullptr;
      auto pick_l2 = [&](auto& self, RadixNode* n) -> void {
        if (!n) return;
        for (auto& [k, ch] : n->page_children) self(self, ch.get());
        for (auto& [k, ch] : n->tail_children) self(self, ch.get());
        if (!n->is_l2() || n->prefix_id == pinned_prefix_id_) return;
        if (!best || (n->shared != best->shared ? !n->shared : n->last < best->last)) best = n;
      };
      pick_l2(pick_l2, radix_root_.get());
      if (!best) break;
      drop_pid = best->prefix_id;
      best->prefix_id = -1;
      best->in_ram = false;
      --radix_l2_count_;
      if (best->disk_path.empty()) {
        best->logits.clear();
        best->shared = false;
        prune_empty_radix_path(best);
      } else {
        ++radix_l3_count_;
      }
    }
    if (drop_pid >= 0) {
      try {
        b_.drop_prefix(drop_pid);
      } catch (const std::exception& ex) {
        latch_if_device_fault(ex);
      }
    }
  }
}

int Scheduler::evict_radix_leaves(int need_pages, int max_nodes) {
  const uint64_t ram_cap = effective_l2_ram_cap();
  const size_t pt = static_cast<size_t>(std::max(1, b_.info().page_tokens));
  const int want = std::max(1, need_pages);
  int freed_pages = 0;
  int evicted_nodes = 0;
  while (!backend_faulted_ && (max_nodes > 0 ? evicted_nodes < max_nodes : freed_pages < want)) {
    RadixNode* best = nullptr;
    PrefixId pid = -1;
    size_t depth_tokens = 0;
    int est = 1;
    {
      std::lock_guard lk(radix_mu_);
      if (!radix_root_ || radix_l1_count_ <= 0) break;
      bool best_leaf = false;
      auto pick_fn = [&](auto& self, RadixNode* n) -> void {
        if (!n) return;
        for (auto& [k, ch] : n->page_children) self(self, ch.get());
        for (auto& [k, ch] : n->tail_children) self(self, ch.get());
        if (!n->is_l1() || n->prefix_id == pinned_prefix_id_) return;
        const bool is_leaf = n->page_children.empty() && n->tail_children.empty();
        if (!best) {
          best = n;
          best_leaf = is_leaf;
          return;
        }
        if (is_leaf != best_leaf) {
          if (is_leaf) {
            best = n;
            best_leaf = true;
          }
          return;
        }
        if (n->shared != best->shared) {
          if (!n->shared) best = n;
          return;
        }
        if (n->last < best->last) best = n;
      };
      pick_fn(pick_fn, radix_root_.get());
      if (!best) break;
      size_t anc_depth = 0;
      for (RadixNode* a = best->parent; a; a = a->parent) {
        if (a->is_l1()) {
          anc_depth = a->depth_tokens;
          break;
        }
      }
      const size_t delta_toks = best->depth_tokens > anc_depth ? (best->depth_tokens - anc_depth) : 1;
      est = std::max(1, static_cast<int>((delta_toks + pt - 1) / pt));
      pid = best->prefix_id;
      depth_tokens = best->depth_tokens;
    }

    const int before_free = b_.kv_free_pages();
    // HiCache: enforce cumulative L2 RAM cap BEFORE each individual demotion (never transiently spike over ram_cap).
    bool demoted = false;
    if (ram_cap > 0) {
      const uint64_t kv_est = pages_for_len(depth_tokens) * pt * b_.info().kv_bytes_per_token;
      const uint64_t cur_item_host = b_.prefix_host_bytes(pid);
      const uint64_t est_demoted = std::max(b_.prefix_demoted_bytes(pid),
                                            std::max(cur_item_host, b_.info().snapshot_bytes) + kv_est);
      if (est_demoted <= ram_cap) {
        const uint64_t added_host = est_demoted > cur_item_host ? (est_demoted - cur_item_host) : 0ULL;
        if (b_.prefix_host_bytes() + added_host > ram_cap) {
          // Make headroom by evicting oldest L2 entries BEFORE demoting this L1 leaf.
          trim_radix_l2(added_host);
        }
        if (!backend_faulted_ && b_.prefix_host_bytes() + added_host <= ram_cap) {
          try {
            demoted = b_.demote_prefix_to_ram(pid);
          } catch (const std::exception& ex) {
            latch_if_device_fault(ex);
            demoted = false;
          }
          if (demoted && !backend_faulted_ && b_.prefix_host_bytes(pid) > ram_cap) {
            // Single checkpoint exceeded L2 RAM cap after demotion: drop immediately.
            demoted = false;
          }
        }
      }
    }
    if (backend_faulted_) break;

    if (demoted) {
      {
        std::lock_guard lk(radix_mu_);
        best->in_ram = true;
        --radix_l1_count_;
        ++radix_l2_count_;
      }
      {
        std::lock_guard slk(stat_mu_);
        st_.radix_demotions++;
      }
      if (b_.prefix_host_bytes() > ram_cap) {
        trim_radix_l2(0);
      }
    } else {
      {
        std::lock_guard lk(radix_mu_);
        best->prefix_id = -1;
        best->in_ram = false;
        --radix_l1_count_;
        if (best->disk_path.empty()) {
          best->logits.clear();
          best->shared = false;
          prune_empty_radix_path(best);
        } else {
          ++radix_l3_count_;
        }
      }
      try {
        b_.drop_prefix(pid);
      } catch (const std::exception& ex) {
        latch_if_device_fault(ex);
      }
      if (backend_faulted_) break;
    }
    const int after_free = b_.kv_free_pages();
    if (before_free >= 0 && after_free >= 0) {
      freed_pages += std::max(0, after_free - before_free);
    } else {
      freed_pages += est;
    }
    ++evicted_nodes;
  }
  return max_nodes > 0 ? evicted_nodes : freed_pages;
}

void Scheduler::trim_radix_cache() {
  if (!radix_on_ || backend_faulted_) return;
  const uint64_t avail_b = platform::ram_probe().avail;
  const bool check_host_ram = (b_.info().snapshot_bytes > 0 || c_.ram_guard_gb > 0.0);
  const uint64_t reserve_b = c_.ram_guard_gb > 0.0
                                 ? static_cast<uint64_t>(c_.ram_guard_gb * 1e9)
                                 : (check_host_ram ? 1'500'000'000ULL : 0ULL);
  const uint64_t byte_cap = avail_b > reserve_b ? (avail_b - reserve_b) / 4u : 0ULL;
  // Step 1: Trim L1 VRAM nodes exceeding max_radix_nodes (demotes to L2 RAM when enabled).
  for (;;) {
    if (backend_faulted_) return;
    bool need_l1_evict = false;
    {
      std::lock_guard lk(radix_mu_);
      if (!radix_root_) return;
      need_l1_evict = radix_l1_count_ > c_.max_radix_nodes;
    }
    if (!need_l1_evict) break;
    if (evict_radix_leaves(1, 1) <= 0 || backend_faulted_) break;
  }
  // Step 2: Trim L2 Host RAM nodes exceeding hicache_ram_bytes_ (or host RAM guard), retaining L3 disk entries if persisted.
  trim_radix_l2();
  // Step 3: If host RAM guard is still exceeded with only L1 nodes left, evict L1 leaves directly.
  if (check_host_ram && avail_b > 0) {
    for (;;) {
      if (backend_faulted_) return;
      bool over = false;
      {
        std::lock_guard lk(radix_mu_);
        over = radix_l1_count_ > 0 && b_.prefix_host_bytes() > byte_cap;
      }
      if (!over) break;
      const uint64_t saved_cap = hicache_ram_bytes_;
      hicache_ram_bytes_ = 0;  // force real drop under acute host RAM pressure
      const int n_ev = evict_radix_leaves(1, 1);
      hicache_ram_bytes_ = saved_cap;
      if (n_ev <= 0 || backend_faulted_) break;
    }
  }
}

bool Scheduler::radix_has_exact(const std::vector<int32_t>& tokens, PrefillPath path) const {
  std::lock_guard lk(radix_mu_);
  if (!radix_on_ || !radix_root_ || tokens.empty()) return false;
  const size_t pt = static_cast<size_t>(std::max(1, b_.info().page_tokens));
  const RadixNode* cur = radix_root_.get();
  size_t off = 0;
  while (off + pt <= tokens.size()) {
    std::vector<int32_t> chunk(tokens.begin() + static_cast<std::ptrdiff_t>(off),
                               tokens.begin() + static_cast<std::ptrdiff_t>(off + pt));
    auto it = cur->page_children.find(chunk);
    if (it == cur->page_children.end()) return false;
    cur = it->second.get();
    off += pt;
  }
  if (off < tokens.size()) {
    std::vector<int32_t> tail(tokens.begin() + static_cast<std::ptrdiff_t>(off), tokens.end());
    auto it = cur->tail_children.find(tail);
    if (it == cur->tail_children.end()) return false;
    cur = it->second.get();
  }
  return cur->has_entry() && cur->prefill_path == path;
}

Scheduler::RadixNode* Scheduler::radix_match(const std::vector<int32_t>& prompt, PrefillPath path, size_t* matched_tokens) const {
  if (matched_tokens) *matched_tokens = 0;
  std::lock_guard lk(radix_mu_);
  if (!radix_on_ || !radix_root_ || static_cast<int>(prompt.size()) < c_.min_reuse_tokens) return nullptr;
  const size_t pt = static_cast<size_t>(std::max(1, b_.info().page_tokens));
  RadixNode* best = nullptr;
  size_t best_len = 0;
  auto consider = [&](RadixNode* n, size_t len) {
    if (!n || !n->has_entry() || n->prefill_path != path) return;
    if (static_cast<int>(len) < c_.min_reuse_tokens) return;
    if (b_.info().exact_prompt_reuse_only && len != prompt.size()) return;
    if (len == prompt.size() && n->logits.empty()) return;
    if (len > best_len) {
      best = n;
      best_len = len;
    }
  };
  auto check_tails = [&](RadixNode* cur, size_t off) {
    if (!cur || off >= prompt.size()) return;
    const size_t rem = prompt.size() - off;
    for (const auto& [tkey, tnode] : cur->tail_children) {
      if (tkey.empty() || tkey.size() > rem) continue;
      if (std::equal(tkey.begin(), tkey.end(), prompt.begin() + static_cast<std::ptrdiff_t>(off))) {
        consider(tnode.get(), off + tkey.size());
      }
    }
  };
  RadixNode* cur = radix_root_.get();
  size_t off = 0;
  check_tails(cur, 0);
  while (off + pt <= prompt.size()) {
    std::vector<int32_t> chunk(prompt.begin() + static_cast<std::ptrdiff_t>(off),
                               prompt.begin() + static_cast<std::ptrdiff_t>(off + pt));
    auto it = cur->page_children.find(chunk);
    if (it == cur->page_children.end()) break;
    cur = it->second.get();
    off += pt;
    consider(cur, off);
    check_tails(cur, off);
  }
  if (matched_tokens) *matched_tokens = best_len;
  return best;
}

bool Scheduler::radix_insert(const std::vector<int32_t>& tokens, int slot, PrefillPath path,
                             const std::vector<float>& logits, bool shared) {
  if (backend_faulted_) return false;
  bool added_snapshot = false;
  {
    std::lock_guard lk(radix_mu_);
    if (!radix_on_ || !radix_root_ || slot < 0 || static_cast<int>(tokens.size()) < c_.min_reuse_tokens) return false;
    if (b_.info().exact_prompt_reuse_only && logits.empty()) return false;
    const size_t pt = static_cast<size_t>(std::max(1, b_.info().page_tokens));
    RadixNode* cur = radix_root_.get();
    size_t off = 0;
    while (off + pt <= tokens.size()) {
      std::vector<int32_t> chunk(tokens.begin() + static_cast<std::ptrdiff_t>(off),
                                 tokens.begin() + static_cast<std::ptrdiff_t>(off + pt));
      auto& ch = cur->page_children[chunk];
      if (!ch) {
        ch = std::make_unique<RadixNode>();
        ch->parent = cur;
        ch->depth_tokens = off + pt;
      }
      cur = ch.get();
      off += pt;
    }
    if (off < tokens.size()) {
      std::vector<int32_t> tail(tokens.begin() + static_cast<std::ptrdiff_t>(off), tokens.end());
      auto& ch = cur->tail_children[tail];
      if (!ch) {
        ch = std::make_unique<RadixNode>();
        ch->parent = cur;
        ch->depth_tokens = tokens.size();
      }
      cur = ch.get();
    }
    if (cur->prefix_id >= 0 && cur->prefill_path == path) {
      cur->last = ++clock_;
      if (shared) cur->shared = true;
      if (!logits.empty()) cur->logits = logits;
      return true;
    }
    if (!can_save_radix(logits.size())) {
      prune_empty_radix_path(cur);
      return false;
    }
    PrefixId pid = -1;
    try {
      pid = b_.save_prefix(slot);
    } catch (const std::exception& e) {
      latch_if_device_fault(e);
      pid = -1;
    }
    if (pid < 0) {
      prune_empty_radix_path(cur);
      return false;
    }
    const bool was_l3_only = cur->is_l3_only();
    if (cur->prefix_id >= 0) {
      if (cur->in_ram) --radix_l2_count_;
      else --radix_l1_count_;
      try {
        b_.drop_prefix(cur->prefix_id);
      } catch (const std::exception& e) {
        latch_if_device_fault(e);
      }
    } else if (was_l3_only) {
      --radix_l3_count_;
    }
    cur->prefix_id = pid;
    cur->in_ram = false;
    cur->prefill_path = path;
    cur->logits = logits;
    cur->shared = shared || cur->shared;
    cur->last = ++clock_;
    ++radix_l1_count_;
    added_snapshot = true;
    // Write-through to L3 NVMe persistent disk cache when --prefix-cache-dir is configured.
    if (disk_cache_.enabled()) {
      const uint64_t ch = prefix_compat_hash();
      if (ch != 0) {
        std::vector<uint8_t> blob = b_.export_prefix_blob(pid);
        if (!blob.empty()) {
          std::string dp = disk_cache_.save(ch, tokens, path, cur->logits, cur->shared, blob);
          if (!dp.empty()) {
            cur->disk_path = std::move(dp);
            cur->disk_token_hash = PrefixDiskCache::hash_tokens(tokens, path);
            std::lock_guard slk(stat_mu_);
            st_.radix_disk_writes++;
          }
        }
      }
    }
  }
  if (added_snapshot) {
    if (!backend_faulted_) trim_radix_cache();
    std::lock_guard lk(stat_mu_);
    st_.snapshots++;
  }
  return true;
}

void Scheduler::trim_cache() {
  const uint64_t avail_b = platform::ram_probe().avail;
  const bool check_host_ram = (b_.info().snapshot_bytes > 0 || b_.info().kv_bytes_per_token > 0 || c_.ram_guard_gb > 0.0);
  const uint64_t reserve_b = c_.ram_guard_gb > 0.0
                                 ? static_cast<uint64_t>(c_.ram_guard_gb * 1e9)
                                 : (check_host_ram ? 1'500'000'000ULL : 0ULL);
  const uint64_t snap_byte_cap = avail_b > reserve_b ? (avail_b - reserve_b) / 4u : 0ULL;
  for (;;) {
    if (backend_faulted_) return;
    int parked = 0, snaps = 0;
    uint64_t snap_bytes = 0;
    for (const auto& e : cache_) {
      if (e.slot >= 0) {
        ++parked;
      } else {
        ++snaps;
        snap_bytes += b_.info().snapshot_bytes + b_.info().kv_bytes_per_token * e.tokens.size() +
                      e.logits.size() * sizeof(float);
      }
    }
    const bool too_many_parked = parked > c_.park_slots;
    const bool too_many_snaps = snaps > c_.max_snapshots || (check_host_ram && snaps > 0 && avail_b > 0 && snap_bytes > snap_byte_cap);
    if (!too_many_parked && !too_many_snaps) return;
    size_t lru = cache_.size();
    for (size_t i = 0; i < cache_.size(); ++i) {
      const Cached& e = cache_[i];
      const bool kind_ok = too_many_parked ? e.slot >= 0 : e.snap >= 0;
      if (!kind_ok) continue;
      // shared system prompts go last: an unshared entry is evicted first
      if (lru == cache_.size() || (e.shared < cache_[lru].shared) || (e.shared == cache_[lru].shared && e.last < cache_[lru].last)) lru = i;
    }
    if (lru == cache_.size()) return;
    drop_cached(lru);
    if (backend_faulted_) return;
  }
}

void Scheduler::lookup_reuse(Req& r) {
  const auto& p = r.g.prompt;
  auto find_best_cache = [&]() -> size_t {
    size_t b_idx = cache_.size();
    for (size_t i = 0; i < cache_.size(); ++i) {
      const Cached& e = cache_[i];
      if (e.prefill_path != r.prefill_path) continue;
      // Multimodal prefix-cache isolation:
      // - text-only requests never reuse a multimodal cached entry
      // - multimodal requests reuse a text-only entry only strictly before the first image token (shared system prompt),
      //   or a multimodal entry only when image digests/positions match identically (multi-turn conversation)
      if (r.vision_key.empty()) {
        if (!e.vision_key.empty()) continue;
      } else if (e.vision_key.empty()) {
        if (e.tokens.size() > r.first_vision_pos) continue;
      } else {
        if (e.vision_key != r.vision_key) continue;
      }
      if (static_cast<int>(e.tokens.size()) < c_.min_reuse_tokens || !is_prefix(e.tokens, p)) continue;
      if (b_.info().exact_prompt_reuse_only && e.tokens.size() != p.size()) continue;
      // a parked slot or a snapshot without logits must leave at least one prompt token to prefill (the logits)
      if (e.tokens.size() == p.size() && e.logits.empty()) continue;
      if (b_idx == cache_.size() || e.tokens.size() > cache_[b_idx].tokens.size() ||
          (e.tokens.size() == cache_[b_idx].tokens.size() && e.slot >= 0))  // equal: the parked slot costs no copy
        b_idx = i;
    }
    return b_idx;
  };
  if (r.g.reuse) {
    size_t best = find_best_cache();
    const size_t best_cache_len = best < cache_.size() ? cache_[best].tokens.size() : 0;
    size_t radix_len = 0;
    RadixNode* rnode = nullptr;
    if (radix_on_) {
      if (r.vision_key.empty()) {
        rnode = radix_match(p, r.prefill_path, &radix_len);
      } else if (!b_.info().exact_prompt_reuse_only &&
                 r.first_vision_pos >= static_cast<size_t>(c_.min_reuse_tokens)) {
        const size_t lim = std::min(p.size(), r.first_vision_pos);
        std::vector<int32_t> text_pre(p.begin(), p.begin() + static_cast<std::ptrdiff_t>(lim));
        rnode = radix_match(text_pre, r.prefill_path, &radix_len);
      }
    }
    const bool prefer_radix = rnode != nullptr &&
                              (best == cache_.size() || radix_len > best_cache_len ||
                               (radix_len == best_cache_len && cache_[best].slot < 0));
    if (prefer_radix) {
      PrefixId pid = -1;
      bool shared = false;
      bool hit_l2 = false;
      bool hit_l3 = false;
      std::string disk_path;
      uint64_t disk_th = 0;
      std::vector<float> logits;
      {
        std::lock_guard lk(radix_mu_);
        rnode->last = ++clock_;
        pid = rnode->prefix_id;
        hit_l2 = rnode->is_l2();
        hit_l3 = rnode->is_l3_only();
        disk_path = rnode->disk_path;
        disk_th = rnode->disk_token_hash;
        shared = rnode->shared;
        if (radix_len == p.size()) logits = rnode->logits;
        if (pid >= 0) pinned_prefix_id_ = pid;
      }
      // If hit is L3 NVMe-only, load and import into L2 Host RAM outside radix_mu_.
      bool temp_l3_pid = false;
      bool promoted_l3_to_l2 = false;
      if (hit_l3 && !disk_path.empty()) {
        std::vector<uint8_t> blob;
        if (disk_cache_.load_blob(disk_path, prefix_compat_hash(), disk_th, blob)) {
          try {
            pid = b_.import_prefix_blob(blob.data(), blob.size());
          } catch (const std::exception& e) {
            latch_if_device_fault(e);
            pid = -1;
          }
          if (pid >= 0) {
            const uint64_t host_b = b_.prefix_host_bytes(pid);
            const uint64_t cp_bytes = host_b > 0 ? host_b : static_cast<uint64_t>(blob.size());
            const uint64_t l2_cap = effective_l2_ram_cap();
            if (l2_cap > 0 && cp_bytes <= l2_cap) {
              std::lock_guard lk(radix_mu_);
              if (rnode->is_l3_only() && rnode->disk_path == disk_path) {
                rnode->prefix_id = pid;
                rnode->in_ram = true;
                --radix_l3_count_;
                ++radix_l2_count_;
                pinned_prefix_id_ = pid;
                promoted_l3_to_l2 = true;
              } else {
                temp_l3_pid = true;
              }
            } else {
              temp_l3_pid = true;
            }
          }
        }
      }
      int s = -1;
      bool restored = false;
      if (pid >= 0) {
        bool no_slot = false;
        {
          struct PinGuard {
            std::recursive_mutex& mu;
            PrefixId& pin;
            ~PinGuard() {
              std::lock_guard lk(mu);
              pin = -1;
            }
          } pin_guard{radix_mu_, pinned_prefix_id_};
          s = take_slot();
          if (s < 0) {
            if (temp_l3_pid && !backend_faulted_) {
              try { b_.drop_prefix(pid); } catch (const std::exception& e) { latch_if_device_fault(e); }
            }
            no_slot = true;
          } else {
            try {
              restored = b_.restore_prefix(pid, s);
            } catch (const std::exception& e) {
              latch_if_device_fault(e);
              restored = false;
            }
            if (temp_l3_pid && !backend_faulted_) {
              try { b_.drop_prefix(pid); } catch (const std::exception& e) { latch_if_device_fault(e); }
            }
          }
        }
        if (promoted_l3_to_l2 && !backend_faulted_) {
          trim_radix_cache();
        }
        if (no_slot) return;  // no slot: stays queued
      }
      if (!restored) {
        if (s >= 0 && !backend_faulted_) {
          try { b_.close(s); } catch (const std::exception& e) { latch_if_device_fault(e); }
        }
        if (pid >= 0 && !temp_l3_pid) {
          drop_radix_prefix(pid);
        } else if (hit_l3) {
          // Stale or corrupt disk entry: remove disk path from Radix node so we fall through to fresh prefill.
          std::lock_guard lk(radix_mu_);
          if (rnode->is_l3_only() && rnode->disk_path == disk_path) {
            rnode->disk_path.clear();
            rnode->disk_token_hash = 0;
            rnode->logits.clear();
            rnode->shared = false;
            --radix_l3_count_;
            prune_empty_radix_path(rnode);
          }
        }
        if (backend_faulted_) return;
        // take_slot() may have evicted or shifted cache_ entries; recompute before fallback lookup.
        best = find_best_cache();
      } else {
        r.slot = s;
        r.fed = radix_len;
        r.hist.assign(p.begin(), p.begin() + static_cast<std::ptrdiff_t>(radix_len));
        r.u.reuse_kind = shared ? "shared" : (radix_len == p.size() ? "turn" : "radix");
        if (!logits.empty()) r.cached_prompt_logits = std::move(logits);
        r.u.reused = static_cast<int>(r.fed);
        std::lock_guard lk(stat_mu_);
        st_.restores++;
        st_.reuse_hits++;
        st_.radix_hits++;
        if (hit_l2) st_.radix_l2_hits++;
        if (hit_l3) st_.radix_l3_hits++;
        st_.reused_tokens += r.fed;
      }
    }
    if (r.slot < 0 && best < cache_.size()) {
      Cached& e = cache_[best];
      e.last = ++clock_;
      if (e.slot >= 0) {  // take the parked slot over
        r.slot = e.slot;
        r.fed = e.tokens.size();
        r.hist = std::move(e.tokens);
        r.u.reuse_kind = "parked";
        cache_.erase(cache_.begin() + static_cast<std::ptrdiff_t>(best));
        std::lock_guard lk(stat_mu_);
        st_.parked_hits++;
      } else {
        const SnapshotId snap = e.snap;  // copy everything needed out of cache_ before take_slot() mutates cache_
        const bool shared = e.shared;
        std::vector<int32_t> toks = e.tokens;
        std::vector<float> snap_logits = (e.tokens.size() == p.size()) ? e.logits : std::vector<float>{};
        const int s = take_slot();
        if (s < 0) return;  // no slot: stays queued
        bool restored = false;
        try {
          restored = b_.restore(snap, s);
        } catch (const std::exception& e) {
          latch_if_device_fault(e);
          restored = false;
        }
        if (!restored) {
          if (!backend_faulted_) {
            try { b_.close(s); } catch (const std::exception& e) { latch_if_device_fault(e); }
          }
          for (size_t ci = 0; ci < cache_.size(); ++ci) {
            if (cache_[ci].snap == snap) {
              drop_cached(ci);
              break;
            }
          }
          if (backend_faulted_) return;
        } else {
          r.slot = s;
          r.fed = toks.size();
          r.hist = std::move(toks);
          r.u.reuse_kind = shared ? "shared" : "turn";
          if (!snap_logits.empty()) r.cached_prompt_logits = std::move(snap_logits);
          std::lock_guard lk(stat_mu_);
          st_.restores++;
        }
      }
      if (r.slot >= 0) {
        r.u.reused = static_cast<int>(r.fed);
        std::lock_guard lk(stat_mu_);
        st_.reuse_hits++;
        st_.reused_tokens += r.fed;
      }
    }
  }
  if (backend_faulted_) return;
  if (r.slot < 0) {
    r.fed = 0;
    r.hist.clear();
    r.cached_prompt_logits.clear();
    r.u.reuse_kind.clear();
    r.u.reused = 0;
    r.slot = take_slot();
  }
  if (r.g.reuse && r.g.shared_prefix <= 0 && (b_.info().snapshots || radix_on_)) {
    size_t best_lcp = 0;
    auto check_lcp = [&](const std::vector<int32_t>& other) {
      size_t n = std::min(p.size(), other.size());
      if (!r.vision_key.empty()) n = std::min(n, r.first_vision_pos);
      size_t k = 0;
      while (k < n && p[k] == other[k]) ++k;
      if (k > r.fed && k < p.size() && static_cast<int>(k) >= c_.min_reuse_tokens && k > best_lcp) best_lcp = k;
    };
    for (const auto& e : cache_)
      if (e.prefill_path == r.prefill_path) check_lcp(e.tokens);
    for (const auto& q : queue_)
      if (q.get() != &r && q->g.reuse) check_lcp(q->g.prompt);
    for (const auto& a : active_)
      if (a.get() != &r && a->g.reuse) check_lcp(a->g.prompt);
    if (radix_on_ && best_lcp > 0) {
      const size_t pt = static_cast<size_t>(std::max(1, b_.info().page_tokens));
      const size_t page_lcp = (best_lcp / pt) * pt;
      if (page_lcp > r.fed && static_cast<int>(page_lcp) >= c_.min_reuse_tokens) best_lcp = page_lcp;
    }
    if (best_lcp > 0) r.g.shared_prefix = static_cast<int>(best_lcp);
  }
  // the shared prefix is snapshotted on the way unless an entry already holds it
  if (r.g.reuse && r.slot >= 0 && ((c_.max_snapshots > 0 && b_.info().snapshots) || radix_on_) &&
      r.g.shared_prefix >= c_.min_reuse_tokens && static_cast<size_t>(r.g.shared_prefix) > r.fed &&
      static_cast<size_t>(r.g.shared_prefix) < p.size()) {
    const std::vector<int32_t> pre(p.begin(), p.begin() + r.g.shared_prefix);
    const bool in_cache = std::any_of(cache_.begin(), cache_.end(), [&](const Cached& e) {
      return e.snap >= 0 && e.prefill_path == r.prefill_path && e.tokens == pre;
    });
    const bool in_radix = radix_on_ && radix_has_exact(pre, r.prefill_path);
    r.shared_needed = !in_cache && !in_radix;
  }
}

void Scheduler::admit() {
  if (backend_faulted_) {
    for (auto& rq : queue_) {
      Req& r = *rq;
      if (safe_cancelled(r.g.sink.get())) finish(r, Finish::Cancel);
      else finish(r, Finish::Error, "backend faulted: " + backend_fault_msg_, 503);
    }
    queue_.clear();
    return;
  }
  if (lora_pause_admit_.load(std::memory_order_acquire)) return;
  const auto now = Clock::now();
  // Queue cancellation & timeout guard (timeout adapted from BASALT src/server/service.py, MIT):
  // sweep cancelled or timed-out queued requests even while PP lanes or overlap remain busy.
  if (!queue_.empty()) {
    for (auto& rq : queue_) {
      if (rq->state == Req::State::Done) continue;
      if (rq->cancel_pending || safe_cancelled(rq->g.sink.get())) {
        finish(*rq, Finish::Cancel);
      } else if (c_.queue_timeout_s > 0.0 && ms_between(rq->t_submit, now) > 1000.0 * c_.queue_timeout_s) {
        finish(*rq, Finish::Error, std::format("queue_timeout: request waited {:.1f} s in queue (limit {:.1f} s)", ms_between(rq->t_submit, now) / 1000.0, c_.queue_timeout_s), 503);
      }
    }
    std::erase_if(queue_, [](const auto& r) { return r->state == Req::State::Done; });
  }
  // Host RAM guard (adapted from BASALT src/AirLLM/memory.cpp:261-285, MIT):
  // when available host RAM drops below --ram-guard-gb, evict cached snapshots/parked slots first, and if still low,
  // abort the newest queued or active request before the OS enters swap death.
  if (c_.ram_guard_gb > 0.0 && (!queue_.empty() || !active_.empty()) &&
      (last_ram_check_.time_since_epoch().count() == 0 || ms_between(last_ram_check_, now) >= 200.0)) {
    last_ram_check_ = now;
    const uint64_t guard_bytes = static_cast<uint64_t>(c_.ram_guard_gb * 1e9);
    if (platform::ram_probe().avail < guard_bytes && !b_.has_inflight_overlap()) {
      if (any_lane_busy()) {
        drain_lanes();
        std::erase_if(active_, [](const auto& r) { return r->state == Req::State::Done; });
        if (backend_faulted_) return;
      }
      while (!cache_.empty() && !backend_faulted_) drop_cached(cache_.size() - 1);
      if (!backend_faulted_) clear_radix_cache();
      if (backend_faulted_) return;
      admit_blocked_ = false;
      const uint64_t avail_after = platform::ram_probe().avail;
      if (avail_after < guard_bytes) {
        const std::string msg = std::format("ram_guard: available host RAM ({:.2f} GB) dropped below --ram-guard-gb ({:.2f} GB); request stopped to prevent swap stall",
                                            static_cast<double>(avail_after) / 1e9, c_.ram_guard_gb);
        if (!queue_.empty()) {
          finish(*queue_.back(), Finish::Error, msg, 503);
          queue_.pop_back();
        } else if (!active_.empty() && active_.back()->lane < 0) {
          finish(*active_.back(), Finish::Error, msg, 503);
          active_.pop_back();
        }
      }
    }
  }
  if (any_lane_busy() && !b_.has_inflight_overlap() && !queue_.empty() &&
      static_cast<int>(active_.size()) < c_.max_active && !admit_blocked_) {
    drain_lanes();
    std::erase_if(active_, [](const auto& r) { return r->state == Req::State::Done; });
    if (backend_faulted_) return;
  }
  if (b_.has_inflight_overlap() || any_lane_busy()) return;  // drain in-flight L1 PW / async PP lanes before slot/snapshot ops
  admit_blocked_ = false;
  std::stable_sort(queue_.begin(), queue_.end(), [](const auto& a, const auto& b) { return a->g.priority > b->g.priority; });
  auto calc_reserved_active_pages = [&]() -> int {
    if (b_.kv_total_pages() < 0) return 0;
    int res_p = 0;
    for (const auto& a : active_) {
      if (!a || a->slot < 0) continue;
      if (a->state == Req::State::Prefill && a->fed < a->g.prompt.size()) {
        const size_t step = std::min(a->g.prompt.size() - a->fed, static_cast<size_t>(std::max(1, c_.prefill_chunk_min)));
        res_p += std::max(0, b_.kv_pages_needed(a->slot, a->fed, step));
      } else if (a->state == Req::State::Decode) {
        res_p += std::max(0, b_.kv_pages_needed(a->slot, a->hist.size(), 1));
      }
    }
    return res_p;
  };
  for (size_t qi = 0; qi < queue_.size() && static_cast<int>(active_.size()) < c_.max_active;) {
    Req& r = *queue_[qi];
    if (safe_cancelled(r.g.sink.get())) {
      finish(r, Finish::Cancel);
      queue_.erase(queue_.begin() + static_cast<std::ptrdiff_t>(qi));
      continue;
    }
    if (backend_faulted_) {
      finish(r, Finish::Error, "backend faulted: " + backend_fault_msg_, 503);
      queue_.erase(queue_.begin() + static_cast<std::ptrdiff_t>(qi));
      continue;
    }
    const int ctx = b_.info().max_context;
    if (r.g.prompt.empty() || static_cast<int>(r.g.prompt.size()) >= ctx) {
      finish(r, Finish::Error, std::format("prompt of {} tokens does not fit the context ({} positions)", r.g.prompt.size(), ctx), 400);
      queue_.erase(queue_.begin() + static_cast<std::ptrdiff_t>(qi));
      continue;
    }
    const int total_kv_pages = b_.kv_total_pages();
    if (total_kv_pages >= 0) {
      const int total_req_pages = static_cast<int>(pages_for_len(r.g.prompt.size()));
      if (total_req_pages > total_kv_pages) {
        finish(r, Finish::Error, std::format("KV page pool capacity ({} pages) cannot hold prompt of {} tokens ({} pages)",
                                             total_kv_pages, r.g.prompt.size(), total_req_pages), 503);
        queue_.erase(queue_.begin() + static_cast<std::ptrdiff_t>(qi));
        continue;
      }
      const bool has_parked_prefix = r.g.reuse && std::any_of(cache_.begin(), cache_.end(), [&](const Cached& e) {
        if (e.slot < 0) return false;
        if (r.vision_key.empty() ? !e.vision_key.empty()
                                 : (e.vision_key.empty() ? e.tokens.size() > r.first_vision_pos : e.vision_key != r.vision_key))
          return false;
        return static_cast<int>(e.tokens.size()) >= c_.min_reuse_tokens && is_prefix(e.tokens, r.g.prompt);
      });
      if (!has_parked_prefix) {
        const size_t first_slice = std::min(r.g.prompt.size(), static_cast<size_t>(std::max(1, c_.prefill_chunk_min)));
        const int need_admit_pages = std::max(1, static_cast<int>(pages_for_len(first_slice)));
        int total_need_pages = calc_reserved_active_pages() + need_admit_pages;
        const int free_pages = ensure_free_kv_pages(total_need_pages);
        if (backend_faulted_) break;
        total_need_pages = calc_reserved_active_pages() + need_admit_pages;
        if (free_pages >= 0 && free_pages < total_need_pages) {
          if (!active_.empty()) {
            admit_blocked_ = true;
            break;  // active requests hold KV pages: keep queued requests waiting
          }
          finish(r, Finish::Error, std::format("KV page pool exhausted ({} free pages, need {})", free_pages, need_admit_pages), 503);
          queue_.erase(queue_.begin() + static_cast<std::ptrdiff_t>(qi));
          continue;
        }
      }
    }
    if (r.g.draft_nodes < 0) {
      r.g.draft_nodes = c_.policy.max_nodes;
      if (r.g.draft_nodes == 0 && !c_.draft_explicit && !c_.reproducible) {
        static const bool gj_on = [] {
          const char* s = std::getenv("VX_GRAMMAR_JUMP");
          return !s || !*s || std::atoi(s) != 0;
        }();
        static const bool sfx_on = [] {
          const char* s = std::getenv("VX_SUFFIX_DRAFT");
          return !s || !*s || std::atoi(s) != 0;
        }();
        const bool allow_nodraft_spec = (r.g.sampler.grammar != nullptr) ? gj_on : sfx_on;
        if (allow_nodraft_spec) r.g.draft_nodes = std::min(15, std::max(0, b_.info().max_rows - 1));
      }
    }
    if (r.prefill_path == PrefillPath::Auto) {
      // Fix the producer once at admission, after wake and before cache lookup.
      // A measured cap is one validated configuration, not a crossover for adaptive calls or bulk inputs.
      const int cap = c_.prefill_chunk_max > 0 ? c_.prefill_chunk_max : b_.info().prefill_rows;
      r.prefill_path = c_.reproducible && cap > 0 && c_.prefill_chunk_min == cap &&
                               cap == b_.info().measured_short_prefill_cap
                           ? PrefillPath::CertainChain : PrefillPath::Existing;
    }
    lookup_reuse(r);
    if (backend_faulted_) {
      r.slot = -1;
      break;
    }
    if (r.slot < 0) {
      admit_blocked_ = true;
      break;  // every slot busy: keep the order, wait
    }
    r.t_admit = Clock::now();
    r.u.queue_ms = ms_between(r.t_submit, r.t_admit);
    r.u.prompt = static_cast<int>(r.g.prompt.size());
    r.u.slot = r.slot;
    if (r.g.sink) {
      try {
        r.g.sink->on_admit(r.u.prompt, r.u.reused);
      } catch (...) {
      }
    }
    if (r.hist.empty()) r.hist.reserve(r.g.prompt.size() + 64);
    queued_count_.fetch_sub(1, std::memory_order_relaxed);
    r.state = Req::State::Prefill;
    active_count_.fetch_add(1, std::memory_order_release);
    if (r.fed == r.g.prompt.size()) {  // a turn snapshot with its logits covers the whole prompt
      if (!r.cached_prompt_logits.empty()) {
        std::vector<float> lg = std::move(r.cached_prompt_logits);
        r.cached_prompt_logits.clear();
        sample_first(r, lg);
      } else {
        for (const auto& e : cache_)
          if (e.snap >= 0 && e.prefill_path == r.prefill_path && e.vision_key == r.vision_key &&
              e.tokens == r.g.prompt && !e.logits.empty()) {
            const auto lg = e.logits;
            sample_first(r, lg);
            break;
          }
      }
    }
    active_.push_back(std::move(queue_[qi]));
    queue_.erase(queue_.begin() + static_cast<std::ptrdiff_t>(qi));
  }
}

void Scheduler::sample_first(Req& r, const std::vector<float>& logits) {
  r.sst = spec::SamplerState{};
  int32_t t = -1;
  std::vector<TokenLogprob> first_lp;
  try {
    std::vector<float> eff_logits = logits;
    const bool has_grammar = r.g.sampler.grammar != nullptr;
    const bool lg_force = b_.apply_first_token_lang_guard(r.slot, r.g.prompt, has_grammar, eff_logits,
                                                          r.g.has_tools, r.g.ko_en_penalty_override,
                                                          r.g.ko_en_penalty_force);
    spec::SamplerConfig scfg = r.g.sampler;
    if (lg_force) scfg.strict_grammar_on_premasked = true;
    if (scfg.grammar) r.sst.grammar_state = scfg.grammar->start();
    spec::apply_mask_and_penalties(eff_logits, scfg, r.sst);
    const spec::Dist p = spec::truncate_softmax(eff_logits, scfg);
    spec::PhiloxDecider dec(r.g.seed);
    t = p.tok[static_cast<size_t>(dec.pick(p, static_cast<int32_t>(r.g.prompt.size()), 0, 0, spec::Draw::Plain))];
    if (r.g.want_top_logprobs >= 0) {
      first_lp.push_back(compute_token_logprob(eff_logits.data(), eff_logits.size(), t, r.g.want_top_logprobs));
    }
  } catch (const RequestError& re) {
    finish(r, Finish::Error, re.what(), re.http_status > 0 ? re.http_status : 400);
    return;
  } catch (const std::exception& e) {
    finish(r, Finish::Error, e.what(), 400);
    return;
  }
  r.state = Req::State::Decode;
  r.u.ttft_ms = ms_between(r.t_submit, Clock::now());
  deliver(r, {t}, first_lp.empty() ? nullptr : &first_lp);
}

void Scheduler::after_prompt(Req& r, const std::vector<float>& logits) {
  bool saved_radix = false;
  if (r.vision_key.empty() && r.g.reuse && radix_on_ && static_cast<int>(r.g.prompt.size()) >= c_.min_reuse_tokens) {
    saved_radix = radix_insert(r.g.prompt, r.slot, r.prefill_path, logits, false);
    if (backend_faulted_) return;
  }
  if (!saved_radix && r.g.reuse && c_.max_snapshots > 0 && static_cast<int>(r.g.prompt.size()) >= c_.min_reuse_tokens &&
      b_.info().snapshots && can_save_snapshot(r.g.prompt.size(), logits.size()) &&
      std::none_of(cache_.begin(), cache_.end(), [&](const Cached& e) {
        return e.snap >= 0 && e.prefill_path == r.prefill_path && e.vision_key == r.vision_key && e.tokens == r.g.prompt;
      })) {
    SnapshotId s = -1;
    try {
      s = b_.snapshot(r.slot);
    } catch (const std::exception& e) {
      latch_if_device_fault(e);
      s = -1;
    }
    if (backend_faulted_) return;
    if (s >= 0) {
      cache_.push_back(Cached{r.g.prompt, s, -1, false, logits, ++clock_, r.prefill_path, r.vision_key});
      std::lock_guard lk(stat_mu_);
      st_.snapshots++;
    }
    trim_cache();
    if (backend_faulted_) return;
  }
  sample_first(r, logits);
}

void Scheduler::deliver(Req& r, const std::vector<int32_t>& toks, const std::vector<TokenLogprob>* lps) {
  static const bool no_eos_stop = [] { const char* s = std::getenv("VX_NO_EOS_STOP"); return s && std::atoi(s) > 0; }();
  const auto& eos = b_.info().eos;
  const int rep_stop = r.g.repeat_stop >= 0 ? r.g.repeat_stop : c_.repeat_stop_tokens;
  const int think_cap = r.g.max_think_tokens >= 0 ? r.g.max_think_tokens : c_.max_think_tokens;
  std::vector<int32_t> keep;
  std::vector<TokenLogprob> keep_lps;
  keep.reserve(toks.size());
  if (lps && lps->size() == toks.size()) keep_lps.reserve(toks.size());
  Finish f = Finish::None;
  int32_t next_root = toks.empty() ? -1 : toks.back();
  for (size_t i = 0; i < toks.size(); ++i) {
    int32_t t = toks[i];
    // Reasoning budget guard (adapted from BASALT src/server/service.py:324-328, MIT):
    // track tokens generated inside <think>...</think>; when the budget is reached on the uncommitted bonus token
    // (i + 1 == toks.size()), replace it with </think> so both the output stream and the next decode window exit <think>.
    if (!r.in_think && r.think_open_allowed) {
      if (t == r.g.think_start_id) {
        r.in_think = true;
        r.think_open_allowed = false;
        if (think_cap > 0 && r.think_tokens + 8 >= think_cap) {
          r.suppress_overlap = true;
        }
      } else {
        const bool is_ws = r.g.ws_tokens && t >= 0 &&
                           static_cast<size_t>(t) < r.g.ws_tokens->size() &&
                           (*r.g.ws_tokens)[static_cast<size_t>(t)] != 0;
        if (!is_ws) {
          r.think_open_allowed = false;
        }
      }
    } else if (r.in_think) {
      if (t == r.g.think_end_id) {
        r.in_think = false;
        r.suppress_overlap = false;
      } else {
        ++r.think_tokens;
        if (think_cap > 0 && r.think_tokens + 8 >= think_cap) {
          r.suppress_overlap = true;
        }
        if (think_cap > 0 && r.think_tokens >= think_cap && r.g.think_end_id >= 0 && i + 1 == toks.size()) {
          if (!b_.has_inflight_overlap()) {
            t = r.g.think_end_id;
            next_root = t;
            r.in_think = false;
            r.suppress_overlap = false;
          } else {
            // An overlap wave is already in flight with the committed root; keep in_think and suppress_overlap set so
            // the next window drains the wave cleanly and replaces its bonus token with </think>.
            r.suppress_overlap = true;
          }
        }
      }
    }
    r.generated++;
    if ((!no_eos_stop && std::find(eos.begin(), eos.end(), t) != eos.end()) ||
        std::find(r.g.stop_tokens.begin(), r.g.stop_tokens.end(), t) != r.g.stop_tokens.end()) {
      f = Finish::Stop;
      break;
    }
    r.prose.push(t);
    keep.push_back(t);
    if (lps && lps->size() == toks.size()) {
      TokenLogprob lp = (*lps)[i];
      lp.token = t;
      keep_lps.push_back(std::move(lp));
    }
    // Degeneration guard (adapted from BASALT src/server/service.py:749-753, MIT):
    // auto-stop runaway single-token repetition loops (default 0 = off; configurable via --repeat-stop) with Finish::Length.
    if (t == r.last_tok) {
      ++r.repeat_cnt;
    } else {
      r.last_tok = t;
      r.repeat_cnt = 1;
    }
    if (rep_stop > 0 && r.repeat_cnt >= rep_stop) {
      f = Finish::Length;
      break;
    }
    if (r.g.max_tokens >= 0 && r.generated >= r.g.max_tokens) {
      f = Finish::Length;
      break;
    }
  }
  r.u.completion = r.generated;
  r.u.reasoning = r.think_tokens;
  if (!keep.empty() && r.g.sink) {
    if (async_overlap_on_ && r.g.sink->supports_async_delivery()) {
      r.used_async_delivery = true;
      DeliveryTask dt;
      dt.sink = r.g.sink;
      dt.tokens = std::move(keep);
      dt.logprobs = std::move(keep_lps);
      dt.is_done = false;
      enqueue_delivery(std::move(dt));
      std::lock_guard slk(stat_mu_);
      st_.async_deliver_batches++;
    } else {
      bool want_more = true;
      try {
        if (!keep_lps.empty()) r.g.sink->on_logprobs(keep_lps.data(), keep_lps.size());
        want_more = r.g.sink->on_tokens(keep.data(), keep.size());
      } catch (const RequestError& re) {
        finish(r, Finish::Error, re.what(), re.http_status > 0 ? re.http_status : 400);
        return;
      } catch (const std::exception& e) {
        finish(r, Finish::Error, e.what(), 500);
        return;
      } catch (...) {
        finish(r, Finish::Error, "sink on_tokens callback failed", 500);
        return;
      }
      if (!want_more && f == Finish::None) f = Finish::Stop;
    }
  }
  if (f == Finish::None && static_cast<int>(r.hist.size()) + 2 >= b_.info().max_context) f = Finish::ContextFull;
  if (f != Finish::None) finish(r, f);
  else r.root = next_root;
}

void Scheduler::finish(Req& r, Finish f, const std::string& err, int err_status) {
  if (r.state == Req::State::Done) return;
  const bool was_queued = (r.state == Req::State::Queued);
  r.state = Req::State::Done;
  if (was_queued) queued_count_.fetch_sub(1, std::memory_order_relaxed);
  else active_count_.fetch_sub(1, std::memory_order_release);
  inflight_.fetch_sub(1, std::memory_order_relaxed);
  r.u.request_id = replica_tag_ | (r.id & 0x0000FFFFFFFFFFFFull);
  r.u.total_ms = ms_between(r.t_submit, Clock::now());
  if (err_status > 0) r.u.error_status = err_status;
  if (r.used_async_delivery && r.g.sink) {
    DeliveryTask dt;
    dt.sink = r.g.sink;
    dt.is_done = true;
    dt.finish_reason = f;
    dt.usage = r.u;
    dt.error = err;
    enqueue_delivery(std::move(dt));
  } else {
    safe_on_done(r.g.sink.get(), f, r.u, err);
  }
  {
    std::lock_guard lk(stat_mu_);
    st_.finished++;
    if (f == Finish::Cancel) st_.cancelled++;
    if (f == Finish::Error) st_.errors++;
  }
  admit_blocked_ = false;
  if (r.slot < 0) return;
  if (!backend_faulted_ && b_.has_inflight_overlap()) {
    try {
      b_.abort_inflight_overlap();
    } catch (const std::exception& e) {
      latch_if_device_fault(e);
    }
  }
  int slot_pos = -1;
  if (!backend_faulted_ && !b_.has_inflight_overlap()) {
    try {
      slot_pos = b_.position(r.slot);
    } catch (const std::exception& e) {
      latch_if_device_fault(e);
    }
  }
  const bool park = !backend_faulted_ && !b_.has_inflight_overlap() && !b_.info().exact_prompt_reuse_only &&
                    (f == Finish::Stop || f == Finish::Length) && r.g.reuse && c_.park_slots > 0 &&
                    static_cast<int>(r.hist.size()) >= c_.min_reuse_tokens &&
                    static_cast<int>(r.hist.size()) == slot_pos;
  if (park) {
    cache_.push_back(Cached{std::move(r.hist), -1, r.slot, false, {}, ++clock_, r.prefill_path, r.vision_key});
    trim_cache();
  } else if (!backend_faulted_) {
    try {
      b_.close(r.slot);
    } catch (const std::exception& e) {
      latch_if_device_fault(e);
    }
  }
  r.slot = -1;
  admit_blocked_ = false;
}

bool Scheduler::tick() {
  auto finish_unlaned_cancels = [&]() {
    bool need_drain = false;
    for (auto& r : active_) {
      if (r->state == Req::State::Done) continue;
      if (!r->cancel_pending && !safe_cancelled(r->g.sink.get())) continue;
      r->cancel_pending = true;
      if (r->lane < 0 && any_lane_busy()) need_drain = true;
    }
    if (need_drain) drain_lanes();
    for (auto& r : active_) {
      if (r->state == Req::State::Done || !r->cancel_pending) continue;
      if (r->lane >= 0 || any_lane_busy()) continue;
      if (!backend_faulted_ && b_.has_inflight_overlap()) {
        try {
          b_.abort_inflight_overlap();
        } catch (const std::exception& e) {
          latch_if_device_fault(e);
        }
      }
      finish(*r, Finish::Cancel);
    }
    std::erase_if(active_, [](const auto& r) { return r->state == Req::State::Done; });
  };
  finish_unlaned_cancels();
  if (backend_faulted_) return true;
  admit();
  if (backend_faulted_) return true;
  if (active_.empty()) return false;
  {
    std::lock_guard lk(stat_mu_);
    st_.ticks++;
  }
  bool any_decoder = false;
  for (const auto& r : active_) any_decoder |= r->state == Req::State::Decode;

  static const int env_short_pf_max = [] {
    const char* e = std::getenv("VX_SHORT_PREFILL_MAX");
    return (e && *e) ? std::max(16, std::atoi(e)) : -1;
  }();
  const size_t short_first_max_tokens =
      (env_short_pf_max > 0) ? static_cast<size_t>(env_short_pf_max)
                             : (b_.info().offloading ? size_t{64} : size_t{256});
  const int max_short_pf_streak = b_.info().offloading ? 8 : std::clamp(c_.max_active, 8, 16);
  auto is_short_unfed = [short_first_max_tokens](const Req& x) -> bool {
    return x.state == Req::State::Prefill && x.fed == 0 && x.g.prompt.size() <= short_first_max_tokens;
  };
  auto pick_next_prefill = [&](bool allow_short_boost) -> Req* {
    Req* cand = nullptr;
    for (auto& r : active_) {
      if (r->state != Req::State::Prefill || r->cancel_pending) continue;
      if (!cand) {
        cand = r.get();
        continue;
      }
      if (r->g.priority != cand->g.priority) {
        if (r->g.priority > cand->g.priority) cand = r.get();
        continue;
      }
      if (allow_short_boost && is_short_unfed(*r) != is_short_unfed(*cand)) {
        if (is_short_unfed(*r)) cand = r.get();
        continue;
      }
      if (r->id < cand->id) cand = r.get();
    }
    return cand;
  };

  // ---- prefill: one request per tick, the highest priority, short unfed prompts up to a bounded streak, then oldest
  tick_prefill_id_ = 0;
  bool prefill_kv_blocked = false;
  Req* pf = pick_next_prefill(!c_.reproducible && short_pf_streak_ < max_short_pf_streak);
  if (pf && !b_.has_inflight_overlap()) {
    const uint64_t pf_id = pf->id;
    drain_lanes();  // prefill runs only with no lane in flight
    finish_unlaned_cancels();
    if (backend_faulted_) return true;
    pf = nullptr;
    for (auto& cand : active_) {
      if (cand->id == pf_id && cand->state == Req::State::Prefill && !cand->cancel_pending) {
        pf = cand.get();
        break;
      }
    }
  }
  if (pf && !b_.has_inflight_overlap()) {
    const bool was_short_unfed = is_short_unfed(*pf);
    tick_prefill_id_ = pf->id;
    if (sg_.phase == 1 || sg_.phase == 2) {  // a prefill inside a probe would bias it: start the phase again
      sg_.win = 0;
      sg_.tok0 = tokens_out_;
      sg_.t0 = Clock::now();
    }
    Req& r = *pf;
    const size_t remaining = r.g.prompt.size() - r.fed;
    size_t chunk = remaining;
    if (r.g.reuse && r.shared_needed && !b_.info().exact_prompt_reuse_only &&
        static_cast<size_t>(r.g.shared_prefix) > r.fed) chunk = std::min(chunk, static_cast<size_t>(r.g.shared_prefix) - r.fed);
    const size_t segment = chunk;
    const bool keep_vision_whole = !r.g.vision_spans.empty() && (r.fed + chunk > r.first_vision_pos);
    const int cap = c_.prefill_chunk_max > 0 ? c_.prefill_chunk_max : b_.info().prefill_rows;
    if (keep_vision_whole) {
      chunk = remaining;
    } else if (c_.reproducible) {
      if (cap > 0) chunk = std::min(chunk, static_cast<size_t>(cap));
    } else {
      const char* s_il = std::getenv("VX_PREFILL_INTERLEAVE");
      const int interleave_mode = (s_il && *s_il) ? std::atoi(s_il) : 1;
      const char* s_il_max = std::getenv("VX_PREFILL_INTERLEAVE_MAX");
      const int interleave_max_override = (s_il_max && *s_il_max) ? std::max(0, std::atoi(s_il_max)) : 0;
      const size_t short_route_cap = b_.info().measured_short_prefill_cap > 0
                                         ? static_cast<size_t>(b_.info().measured_short_prefill_cap)
                                         : 32;
      if (any_decoder && c_.mix.mode != gpu::MixPolicy::Mode::Separate && remaining > short_first_max_tokens) {
        const double cfg_F = std::max(c_.prefill_pass_fixed_ms, c_.cost.prefill_pass_fixed_ms);
        const double F = (remaining <= short_route_cap)
                             ? 0.0
                             : (cfg_F > 0.0 ? cfg_F
                                            : ((b_.info().offloading && b_.info().expert_residency < 0.95)
                                                   ? (1.0 - b_.info().expert_residency) * 280.0
                                                   : 0.0));
        const double budget_ms = std::max(0.0, (c_.mix.decode_gap_budget_us - st_.est_window_us) * 1e-3);
        const double c_ms = st_.est_prefill_us_per_token * 1e-3;
        const double dyn_cap = interleave_max_override > 0
                                   ? static_cast<double>(interleave_max_override)
                                   : (cap > 0 ? static_cast<double>(cap) : static_cast<double>(remaining));
        double n = c_.prefill_chunk_min;
        if (interleave_mode != 0 && b_.info().offloading) {
          if (F > 0.0) {
            const double seed_hi = interleave_max_override > 0 ? static_cast<double>(interleave_max_override) : 2048.0;
            if (F >= budget_ms * 0.8) {
              n = std::min(seed_hi, std::max(static_cast<double>(c_.prefill_chunk_min), 2048.0));
            } else {
              const double lo = std::min(dyn_cap, std::max(static_cast<double>(c_.prefill_chunk_min), 1024.0));
              n = c_ms > 0.0 ? std::clamp((budget_ms - F) / c_ms, lo, dyn_cap) : std::min(seed_hi, lo);
            }
          } else {
            const double eff_min = std::min(dyn_cap, std::max(1.0, static_cast<double>(c_.prefill_chunk_min)));
            const double seed_lo = std::min(dyn_cap, std::max(static_cast<double>(c_.prefill_chunk_min), 256.0));
            n = st_.est_prefill_us_per_token > 0
                    ? std::clamp((c_.mix.decode_gap_budget_us - st_.est_window_us) / st_.est_prefill_us_per_token,
                                 eff_min, dyn_cap)
                    : seed_lo;
          }
        } else if (F > 0.0) {
          if (F >= budget_ms * 0.8) {
            const int floor_4k = std::max(c_.prefill_chunk_min, 4096);
            n = cap > 0 ? std::min(cap, floor_4k) : floor_4k;
          } else {
            const int floor_1k = std::max(1024, c_.prefill_chunk_min);
            const int eff_min = cap > 0 ? std::min(cap, floor_1k) : floor_1k;
            n = eff_min;
            if (c_ms > 0.0) n = std::max(n, (budget_ms - F) / c_ms);
          }
        } else if (st_.est_prefill_us_per_token > 0) {
          n = std::max(n, (c_.mix.decode_gap_budget_us - st_.est_window_us) / st_.est_prefill_us_per_token);
          if (interleave_mode != 0) n = std::min(n, dyn_cap);
        } else if (interleave_mode != 0) {
          const double seed_hi = interleave_max_override > 0 ? static_cast<double>(interleave_max_override) : 512.0;
          n = std::max(static_cast<double>(c_.prefill_chunk_min), std::min(256.0, seed_hi));
        }
        if (std::isfinite(n)) {
          const double nf = std::floor(n);
          if (nf < static_cast<double>(chunk)) {
            chunk = static_cast<size_t>(std::max(1.0, nf));
          }
        } else if (n < 0.0) {
          chunk = std::min(chunk, size_t{1});
        }
      }
      if (cap > 0) chunk = std::min(chunk, static_cast<size_t>(cap));
      if (radix_on_ && chunk < segment) {
        const size_t pt = static_cast<size_t>(std::max(1, b_.info().page_tokens));
        const size_t aligned_end = ((r.fed + chunk) / pt) * pt;
        if (aligned_end > r.fed && aligned_end - r.fed >= static_cast<size_t>(c_.prefill_chunk_min)) {
          chunk = aligned_end - r.fed;
        }
      }
    }
    bool can_run_prefill = true;
    if (b_.kv_total_pages() >= 0) {
      int need_p = b_.kv_pages_needed(r.slot, r.fed, chunk);
      if (need_p > 0) {
        const int free_p = ensure_free_kv_pages(need_p);
        if (backend_faulted_) {
          tick_prefill_id_ = 0;
          return true;
        }
        need_p = b_.kv_pages_needed(r.slot, r.fed, chunk);
        if (free_p >= 0 && free_p < need_p) {
          const size_t pt = static_cast<size_t>(std::max(1, b_.info().page_tokens));
          size_t cand = std::min(chunk, (static_cast<size_t>(std::max(0, free_p)) + 1u) * pt);
          while (cand > 0 && b_.kv_pages_needed(r.slot, r.fed, cand) > free_p) {
            const size_t step = cand > pt ? pt : 1u;
            cand = cand > step ? (cand - step) : 0u;
          }
          if (cand >= 1 && (!keep_vision_whole || cand == remaining)) {
            chunk = cand;
          } else {
            can_run_prefill = false;
            prefill_kv_blocked = true;
            const bool any_dec = std::any_of(active_.begin(), active_.end(),
                                             [](const auto& a) { return a->state == Req::State::Decode; });
            if (active_.size() <= 1 || (!any_dec && !b_.has_inflight_overlap())) {
              Req* victim = &r;
              for (auto it = active_.rbegin(); it != active_.rend(); ++it) {
                if ((*it)->state == Req::State::Prefill && it->get() != &r) {
                  victim = it->get();
                  break;
                }
              }
              finish(*victim, Finish::Error, "KV page pool exhausted during prefill", 503);
            }
          }
        }
      }
    }
    if (can_run_prefill) {
      short_pf_streak_ = was_short_unfed ? (short_pf_streak_ + 1) : 0;
      const bool last = r.fed + chunk == r.g.prompt.size();
      std::vector<PrefillItem> items(1);
      items[0].slot = r.slot;
      items[0].tokens.assign(r.g.prompt.begin() + static_cast<std::ptrdiff_t>(r.fed), r.g.prompt.begin() + static_cast<std::ptrdiff_t>(r.fed + chunk));
      if (!r.g.vision_spans.empty()) {
        for (const auto& sp : r.g.vision_spans) {
          const size_t sp_beg = static_cast<size_t>(sp.token_offset);
          const size_t sp_end = sp_beg + static_cast<size_t>(sp.n_tokens);
          if (sp_beg >= r.fed && sp_end <= r.fed + chunk) {
            vision::VisionSpan rel = sp;
            rel.token_offset = static_cast<int32_t>(sp_beg - r.fed);
            items[0].vision_spans.push_back(std::move(rel));
          }
        }
      }
      items[0].want_logits = last;
      items[0].path = r.prefill_path;
      items[0].has_grammar = (r.g.sampler.grammar != nullptr);
      items[0].has_tools = r.g.has_tools;
      items[0].ko_en_penalty_override = r.g.ko_en_penalty_override;
      items[0].ko_en_penalty_force = r.g.ko_en_penalty_force;
      items[0].prompt_tokens = r.g.prompt.size();
      items[0].prefix_tokens = r.fed;
      items[0].remaining_tokens = remaining;
      items[0].segment_tokens = segment;
      ws_lent_idle_ = false;
      const auto t0 = Clock::now();
      b_.prefill(items);
      const double us = 1000.0 * ms_between(t0, Clock::now());
      r.hist.insert(r.hist.end(), items[0].tokens.begin(), items[0].tokens.end());
      r.fed += chunk;
      {
        std::lock_guard lk(stat_mu_);
        st_.prefill_calls++;
        st_.prefill_tokens += chunk;
        st_.est_prefill_us_per_token = ewma(st_.est_prefill_us_per_token, us / static_cast<double>(chunk));
      }
      if (r.g.reuse && r.shared_needed && !b_.info().exact_prompt_reuse_only &&
          r.fed == static_cast<size_t>(r.g.shared_prefix)) {
        r.shared_needed = false;
        const std::vector<int32_t> pre(r.g.prompt.begin(), r.g.prompt.begin() + r.g.shared_prefix);
        bool saved_rx = false;
        if (radix_on_) saved_rx = radix_insert(pre, r.slot, r.prefill_path, {}, true);
        if (backend_faulted_) {
          tick_prefill_id_ = 0;
          return true;
        }
        if (!saved_rx && c_.max_snapshots > 0 && b_.info().snapshots) {
          SnapshotId s = -1;
          if (can_save_snapshot(static_cast<size_t>(r.g.shared_prefix), 0)) {
            try {
              s = b_.snapshot(r.slot);
            } catch (const std::exception& e) {
              latch_if_device_fault(e);
              s = -1;
            }
          }
          if (backend_faulted_) {
            tick_prefill_id_ = 0;
            return true;
          }
          if (s >= 0) {
            cache_.push_back(Cached{pre, s, -1, true, {}, ++clock_, r.prefill_path, {}});
            std::lock_guard lk(stat_mu_);
            st_.snapshots++;
          }
          trim_cache();
          if (backend_faulted_) {
            tick_prefill_id_ = 0;
            return true;
          }
        }
      } else if (!last && radix_on_ && r.g.reuse && r.vision_key.empty() && !b_.info().exact_prompt_reuse_only) {
        const size_t pt = static_cast<size_t>(std::max(1, b_.info().page_tokens));
        if ((r.fed % pt) == 0 && static_cast<int>(r.fed) >= c_.min_reuse_tokens) {
          std::vector<int32_t> pre(r.g.prompt.begin(), r.g.prompt.begin() + static_cast<std::ptrdiff_t>(r.fed));
          (void)radix_insert(pre, r.slot, r.prefill_path, {}, false);
        }
      }
      if (backend_faulted_) {
        tick_prefill_id_ = 0;
        return true;
      }
      if (last) after_prompt(r, items[0].logits);
    }
    tick_prefill_id_ = 0;
  }
  std::erase_if(active_, [](const auto& r) { return r->state == Req::State::Done; });

  const bool any_pf_left = !queue_.empty() ||
                           std::any_of(active_.begin(), active_.end(),
                                       [](const auto& a) { return a->state == Req::State::Prefill; });
  if (backend_faulted_) return true;
  if (!any_pf_left && !ws_lent_idle_ && !b_.has_inflight_overlap()) {
    if (any_lane_busy()) {
      drain_lanes();
      std::erase_if(active_, [](const auto& r) { return r->state == Req::State::Done; });
      if (backend_faulted_) return true;
    }
    if (!b_.has_inflight_overlap()) {
      try {
        (void)b_.release_prefill_workspace();
      } catch (const std::exception& e) {
        latch_if_device_fault(e);
      }
      ws_lent_idle_ = true;
      if (backend_faulted_) return true;
    }
  }

  // ---- decode: one window (every decoding request up to its rows, round-robin when full), or two async lanes
  bool pending_short_pf = false;
  if (!prefill_kv_blocked && !c_.reproducible && !b_.has_inflight_overlap() && short_pf_streak_ < max_short_pf_streak) {
    const Req* next_pf = pick_next_prefill(true);
    if (next_pf != nullptr && is_short_unfed(*next_pf)) {
      const int pf_need = b_.kv_total_pages() >= 0 ? b_.kv_pages_needed(next_pf->slot, next_pf->fed, 1) : 0;
      pending_short_pf = (pf_need <= 0 || b_.kv_free_pages() >= pf_need);
    }
  }
  int n_dec = 0;
  for (const auto& r : active_) n_dec += r->state == Req::State::Decode;
  if (n_dec > 0 && !pending_short_pf) {
    if (short_pf_streak_ >= max_short_pf_streak) short_pf_streak_ = 0;
    if (use_lanes(n_dec)) {
      for (int l = 0; l < static_cast<int>(lanes_.size()); ++l) {
        finish_lane(l);
        if (backend_faulted_) break;
        launch_lane(l, n_dec);
        if (backend_faulted_) break;
      }
    } else {
      drain_lanes();
      if (!backend_faulted_) decode_window_sync();
    }
  } else if (n_dec == 0 && !any_pf_left) {
    short_pf_streak_ = 0;
  }
  std::erase_if(active_, [](const auto& r) { return r->state == Req::State::Done; });
  return true;
}

namespace {
// decoding requests not in flight: by priority, then least recently served (round-robin), then age
template <class R>
std::vector<R*> eligible_sorted(std::vector<std::unique_ptr<R>>& active) {
  std::vector<R*> dec;
  dec.reserve(active.size());
  for (auto& r : active)
    if (r->state == R::State::Decode && r->lane < 0 && !r->cancel_pending) dec.push_back(r.get());
  if (dec.size() > 1) std::sort(dec.begin(), dec.end(), [](const R* a, const R* b) {
    if (a->g.priority != b->g.priority) return a->g.priority > b->g.priority;
    if (a->last_served != b->last_served) return a->last_served < b->last_served;
    return a->id < b->id;
  });
  return dec;
}
}  // namespace

// a request's draft never makes it unschedulable: it shrinks to what is left of the window's rows (at least the root)
DecodeItem Scheduler::item_for(Req& r, int need) const {
  DecodeItem it;
  it.slot = r.slot;
  it.root = r.root;
  it.cfg = &r.g.sampler;
  it.st = &r.sst;
  it.seed = r.g.seed;
  it.policy = c_.policy;
  it.policy.allow_cross_req_suffix = r.g.reuse;
  if (r.g.sampler.prose) it.policy.prose_now = r.prose.prose();
  if (r.g.sampler.relaxed()) {
    float base_r = r.g.sampler.relax_r;
    if (r.g.sampler.relax_domain && r.g.sampler.prose) {
      const spec::RelaxDomain dom = r.in_think
                                        ? spec::RelaxDomain::Reasoning
                                        : r.prose.domain(r.g.sampler.grammar != nullptr);
      base_r = spec::domain_relax_threshold(dom, r.g.sampler.relax_r, r.g.sampler.relax_r_prose);
    } else {
      const bool pr = r.g.sampler.prose && r.prose.prose();
      base_r = pr ? (r.g.sampler.relax_r_prose >= 0.f ? r.g.sampler.relax_r_prose : r.g.sampler.relax_r)
                  : r.g.sampler.relax_r;
    }
    r.last_relax_base_r = base_r;
    const bool adapt_ok = r.g.sampler.greedy() && !r.g.sampler.grammar && !c_.reproducible;
    it.relax_r = (adapt_ok && base_r > 0.f) ? r.adaptive_relax.effective_relax_r(base_r) : base_r;
  } else {
    r.last_relax_base_r = 0.f;
  }
  it.policy.relax_r = it.relax_r >= 0.f ? it.relax_r : 0.f;
  if (it.policy.depth_rule) {
    const auto& sc = r.g.sampler;
    const bool det_unshaped = sc.greedy() && !sc.grammar && sc.repeat_penalty == 1.f &&
                              sc.presence_penalty == 0.f && sc.frequency_penalty == 0.f &&
                              sc.dry_multiplier <= 0.f && sc.logit_bias.empty();
    if (!det_unshaped) {
      it.policy.depth_rule.reset();
    } else {
      it.policy.relax_r = it.relax_r >= 0.f ? it.relax_r : 0.f;
    }
  }
  it.policy.max_nodes = need - 1;
  if (it.policy.max_nodes > 0 &&
      (it.policy.max_depth == 0 || (it.policy.branch <= 1 && r.g.draft_nodes > c_.policy.max_nodes))) {
    it.policy.max_depth = std::max(it.policy.max_depth, it.policy.max_nodes);
  }
  // the deepest draft node stays inside the context: root at hist.size(), node at depth d at hist.size() + d <= ctx - 1
  // (a fully accepted chain must not commit past the request's KV pages)
  int room = b_.info().max_context - 1 - static_cast<int>(r.hist.size());
  if (!c_.reproducible && clamp_depth_rem_ && r.g.max_tokens > 0)
    room = std::min(room, std::max(0, r.g.max_tokens - r.generated - 1));
  it.policy.max_depth = std::min(it.policy.max_depth, std::max(0, room));
  if (it.policy.max_depth == 0) it.policy.max_nodes = 0;
  if (it.policy.max_nodes == 0) it.policy.max_depth = 0;
  const int rem = r.g.max_tokens > 0 ? (r.g.max_tokens - r.generated) : room;
  const bool any_pf = !queue_.empty() || (inflight_.load(std::memory_order_relaxed) > static_cast<int>(active_.size())) ||
                      std::any_of(active_.begin(), active_.end(), [](const auto& a) { return a->state == Req::State::Prefill; });
  const int think_cap = r.g.max_think_tokens >= 0 ? r.g.max_think_tokens : c_.max_think_tokens;
  const bool near_think_cap = (think_cap > 0 && r.in_think && r.think_tokens + 8 >= think_cap);
  it.suppress_overlap = r.suppress_overlap || near_think_cap;
  const int max_emit = 1 + std::max(it.policy.max_nodes, 5);
  it.more_follows = (rem > max_emit) && (room > max_emit) && !any_pf && !r.cancel_pending && !it.suppress_overlap;
  it.max_tokens_rem = r.g.max_tokens > 0 ? std::min(r.g.max_tokens - r.generated, room) : room;
  it.stop_tokens = &r.g.stop_tokens;
  it.want_top_logprobs = r.g.want_top_logprobs;
  return it;
}

void Scheduler::decode_window_sync() {
  auto dec = eligible_sorted(active_);
  if (dec.empty()) return;
  const int rows = std::max(1, b_.info().max_rows);
  const int multi_mode = multi_mode_;
  const int q_windows = quantum_windows_;
  const bool offload = !c_.reproducible && b_.info().offloading && b_.info().expert_residency < 0.45;
  int m = std::min(static_cast<int>(dec.size()), rows);
  if (offload && multi_mode == 2 && dec.size() >= 3 && dec.size() <= 4 && rows >= 8) {
    const int q_m = 2;
    const int top_prio = dec.front()->g.priority;
    bool hold_ok = quantum_left_ > 0 && static_cast<int>(quantum_ids_.size()) == q_m;
    std::vector<Req*> held;
    if (hold_ok) {
      for (uint64_t qid : quantum_ids_) {
        auto it = std::find_if(dec.begin(), dec.end(), [&](const Req* r) { return r->id == qid && r->g.priority == top_prio; });
        if (it == dec.end()) {
          hold_ok = false;
          break;
        }
        held.push_back(*it);
      }
    }
    if (hold_ok) {
      dec = std::move(held);
      --quantum_left_;
    } else {
      quantum_ids_.clear();
      for (int i = 0; i < q_m; ++i) quantum_ids_.push_back(dec[static_cast<size_t>(i)]->id);
      quantum_left_ = q_windows - 1;
    }
    m = q_m;
  } else {
    quantum_ids_.clear();
    quantum_left_ = 0;
  }
  LaneRun run;
  int used = 0;
  const bool check_kv = b_.kv_total_pages() >= 0;
  int reserved_kv_pages = 0;
  for (int i = 0; i < m; ++i) {
    Req* r = dec[static_cast<size_t>(i)];
    if (used >= rows) break;
    int need = 1;
    if (c_.reproducible) {
      // Batch invariance: keep each request's decode/speculation mode independent of concurrent batch size m.
      // Stochastic requests (T > 0) always stay on plain 1-token decode (Draw::Plain vs Draw::Draft Philox stream),
      // while greedy requests keep a fixed draft budget clamped only by the server row cap.
      const int64_t want = r->g.sampler.greedy()
                               ? (1 + std::max<int64_t>(0, static_cast<int64_t>(r->g.draft_nodes)))
                               : 1;
      need = static_cast<int>(std::min<int64_t>(want, static_cast<int64_t>(rows)));
      if (used + need > rows) break;
    } else {
      int fair = (rows - used) / (m - i);
      if ((multi_mode == 1 || (multi_mode < 0 && b_.info().drafter)) && m >= 2) {
        const char* s_ms = std::getenv("VX_SERVE_MULTI_SPEC");
        const bool ms_explicit_off = (s_ms && *s_ms && std::atoi(s_ms) == 0);
        const bool ms_explicit_on = (s_ms && *s_ms && std::atoi(s_ms) != 0);
        const double f_res = b_.info().expert_residency;
        static const bool d2_batch_on = [] {
          const char* s = std::getenv("VX_DFLASH2_MODEL");
          return s && *s;
        }();
        if (!offload && (b_.info().tp_ep || d2_batch_on || (f_res >= 0.95 && !ms_explicit_off))) {
          static const int env_f2 = [] {
            const char* s = std::getenv("VX_TPEP_FAIR_M2");
            return (s && *s) ? std::atoi(s) : -1;
          }();
          static const int env_f4 = [] {
            const char* s = std::getenv("VX_TPEP_FAIR_M4");
            return (s && *s) ? std::atoi(s) : -1;
          }();
          static const int env_f8 = [] {
            const char* s = std::getenv("VX_TPEP_FAIR_M8");
            return (s && *s) ? std::atoi(s) : -1;
          }();
          // Single-GPU R>16 switches from fused tc2_16816+hc3 decode to pf_gemm_hilo tiles (~50 ms/win),
          // which benefits m>=5 (N=8/16) but regresses m=2/4 where R=16 already saturates E[tau].
          // Multi-GPU TP+EP keeps full R=32/64 expansion at m=2/4 to amortize inter-GPU sync.
          const bool tp_ep = b_.info().tp_ep;
          const int def_f2 = d2_batch_on ? ((tp_ep && rows >= 32) ? 16 : 8) : 4;
          const int def_f4 = d2_batch_on ? ((tp_ep && rows >= 64) ? 16 : ((tp_ep && rows >= 48) ? 12 : (tp_ep ? 8 : 4))) : 4;
          const int def_f8 = d2_batch_on ? 8 : 2;
          const int f2 = env_f2 >= 0 ? env_f2 : def_f2;
          const int f4 = env_f4 >= 0 ? env_f4 : def_f4;
          const int f8 = env_f8 >= 0 ? env_f8 : def_f8;
          const int cap = (m == 2) ? f2 : (m <= 4 ? f4 : f8);
          if (cap > 0) fair = std::min(fair, cap);
        } else if (m >= 3) {
          const bool allow_d1 = (!offload && ((ms_explicit_on ? m <= 8 : m <= 4) && rows >= 2 * m)) ||
                                (ms_explicit_on && f_res >= 0.80 && m <= 4 && rows >= 8);
          fair = allow_d1 ? std::min(fair, 2) : 1;
        }
      }
      const int64_t want = 1 + std::max<int64_t>(0, static_cast<int64_t>(r->g.draft_nodes));
      need = static_cast<int>(std::min<int64_t>({want, static_cast<int64_t>(rows - used), static_cast<int64_t>(std::max(1, fair))}));
    }
    if (need < 1) continue;
    if (check_kv) {
      int need_p = b_.kv_pages_needed(r->slot, r->hist.size(), static_cast<size_t>(need));
      if (need_p > 0) {
        int avail_p = ensure_free_kv_pages(reserved_kv_pages + need_p) - reserved_kv_pages;
        if (backend_faulted_) return;
        need_p = b_.kv_pages_needed(r->slot, r->hist.size(), static_cast<size_t>(need));
        if (c_.reproducible && need > 1 && need_p > avail_p) {
          if (used > 0) break;
        }
        while (need > 1 && need_p > avail_p) {
          --need;
          need_p = b_.kv_pages_needed(r->slot, r->hist.size(), static_cast<size_t>(need));
        }
        if (need_p > avail_p) continue;
        reserved_kv_pages += need_p;
      }
    }
    used += need;
    run.items.push_back(item_for(*r, need));
    run.who.push_back(r);
  }
  if (run.items.empty()) {
    if (check_kv) {
      Req* victim = nullptr;
      for (Req* r : dec) {
        if (!victim || r->id > victim->id) victim = r;
      }
      if (victim) finish(*victim, Finish::Error, "KV page pool exhausted during decode", 503);
    }
    return;
  }
  decode_window_slots_.clear();
  decode_window_slots_.reserve(run.who.size());
  for (const Req* r : run.who) decode_window_slots_.push_back(r->slot);
  const auto t0 = Clock::now();
  b_.decode(run.items);
  decode_window_slots_.clear();
  apply_window(run, 1000.0 * ms_between(t0, Clock::now()), -1);
  stagger_note_windows(1, false);
}

// results of one finished window: commit the history, deliver (or end a request cancelled while in flight)
void Scheduler::apply_window(LaneRun& run, double us, int lane) {
  {
    std::lock_guard lk(stat_mu_);
    st_.windows++;
    st_.decode_rows += run.items.size();
    st_.est_window_us = ewma(st_.est_window_us, us);
    if (lane >= 0 && lane < 2) st_.lane_windows[lane]++;
  }
  struct WindowDeliveryBatchGuard {
    Scheduler* self;
    WindowDeliveryBatchGuard(Scheduler* s) : self(s) { self->batching_window_deliveries_ = true; }
    ~WindowDeliveryBatchGuard() {
      self->batching_window_deliveries_ = false;
      self->flush_staged_deliveries();
    }
  } batch_guard(this);
  for (size_t k = 0; k < run.items.size(); ++k) {
    Req& r = *run.who[k];
    r.lane = -1;
    r.last_served = ++clock_;
    r.u.windows++;
    if (r.cancel_pending) {
      finish(r, Finish::Cancel);
      continue;
    }
    if (run.items[k].error_status != 0) {
      finish(r, Finish::Error, run.items[k].error_msg, run.items[k].error_status);
      continue;
    }
    if (run.items[k].out.empty()) {
      finish(r, Finish::Error, "backend returned no token");
      continue;
    }
    if (r.g.sampler.relaxed() && r.g.sampler.greedy() && !r.g.sampler.grammar && !c_.reproducible &&
        r.last_relax_base_r > 0.f && run.items[k].drafted > 0) {
      const int win_accepted = std::max(0, static_cast<int>(run.items[k].out.size()) - 1);
      r.adaptive_relax.observe(run.items[k].drafted, win_accepted, run.items[k].relaxed, run.items[k].relax_r);
    }
    r.hist.push_back(r.root);
    r.hist.insert(r.hist.end(), run.items[k].out.begin(), run.items[k].out.end() - 1);
    const int gen_before = r.generated;
    deliver(r, run.items[k].out, run.items[k].logprobs.empty() ? nullptr : &run.items[k].logprobs);
    tokens_out_ += static_cast<uint64_t>(std::max(0, r.generated - gen_before));
  }
  run.items.clear();
  run.who.clear();
  run.reserved_kv_pages = 0;
  run.busy = false;
}

// Each async lane takes about its share of the decoding requests (those not in the other lane's window).
void Scheduler::launch_lane(int lane, int n_decoding) {
  LaneRun& run = *lanes_[static_cast<size_t>(lane)];
  if (run.busy || backend_faulted_) return;
  auto dec = eligible_sorted(active_);
  if (dec.empty()) return;
  const int rows = std::max(1, b_.info().max_rows);
  const int share = (n_decoding + static_cast<int>(lanes_.size()) - 1) / static_cast<int>(lanes_.size());
  const int m = std::min({static_cast<int>(dec.size()), share, rows});
  int used = 0, taken = 0;
  const bool check_kv = b_.kv_total_pages() >= 0;
  bool any_other_busy = false;
  int other_reserved = 0;
  for (int l = 0; l < static_cast<int>(lanes_.size()); ++l) {
    if (l != lane && lanes_[static_cast<size_t>(l)]->busy) {
      any_other_busy = true;
      other_reserved += lanes_[static_cast<size_t>(l)]->reserved_kv_pages;
    }
  }
  if (check_kv && !any_other_busy) {
    // Safe point with zero lanes in flight: pre-evict enough cached KV pages for 1-token growth
    // of all eligible decoders so a lower-priority peer lane cannot starve when any_other_busy is true.
    int all_min_need = 0;
    for (Req* r : dec) all_min_need += std::max(0, b_.kv_pages_needed(r->slot, r->hist.size(), 1));
    if (all_min_need > 0) {
      (void)ensure_free_kv_pages(all_min_need);
      if (backend_faulted_) return;
    }
  } else if (check_kv && any_other_busy) {
    // Prevent steady-state starvation of the highest-priority eligible decoder when evictable cached
    // KV pages exist: pause launching lower-priority items on this lane so the peer lane drains on the
    // next step (!any_other_busy) and evicts cached pages for dec[0].
    const int avail_now = std::max(0, b_.kv_free_pages() - other_reserved);
    const int top_min_need = std::max(0, b_.kv_pages_needed(dec[0]->slot, dec[0]->hist.size(), 1));
    const bool has_evictable_cache =
        (radix_on_ && radix_checkpoint_count() > 0) ||
        std::any_of(cache_.begin(), cache_.end(), [](const Cached& e) { return e.slot >= 0; });
    if (top_min_need > avail_now && has_evictable_cache) return;
  }
  int peer_min_need = 0;
  if (check_kv && !any_other_busy) {
    for (size_t j = static_cast<size_t>(m); j < dec.size(); ++j)
      peer_min_need += std::max(0, b_.kv_pages_needed(dec[j]->slot, dec[j]->hist.size(), 1));
  }
  int reserved_kv_pages = 0;
  const bool offload = b_.info().expert_residency < 0.999;
  const int multi_mode = [] {
    const char* s = std::getenv("VX_SCHED_MULTI_MODE");
    return (s && *s) ? std::atoi(s) : -1;
  }();
  for (int i = 0; i < m; ++i) {
    Req* r = dec[static_cast<size_t>(i)];
    if (taken >= share || used >= rows) break;
    int need = 1;
    if (c_.reproducible) {
      const int64_t want = r->g.sampler.greedy()
                               ? (1 + std::max<int64_t>(0, static_cast<int64_t>(r->g.draft_nodes)))
                               : 1;
      need = static_cast<int>(std::min<int64_t>(want, static_cast<int64_t>(rows)));
      if (used + need > rows) break;
    } else {
      int fair = (rows - used) / (m - i);
      if ((multi_mode == 1 || (multi_mode < 0 && b_.info().drafter)) && m >= 2) {
        const char* s_ms = std::getenv("VX_SERVE_MULTI_SPEC");
        const bool ms_explicit_off = (s_ms && *s_ms && std::atoi(s_ms) == 0);
        const bool ms_explicit_on = (s_ms && *s_ms && std::atoi(s_ms) != 0);
        const double f_res = b_.info().expert_residency;
        static const bool d2_batch_on = [] {
          const char* s = std::getenv("VX_DFLASH2_MODEL");
          return s && *s;
        }();
        if (!offload && (b_.info().tp_ep || d2_batch_on || (f_res >= 0.95 && !ms_explicit_off))) {
          static const int env_f2 = [] {
            const char* s = std::getenv("VX_TPEP_FAIR_M2");
            return (s && *s) ? std::atoi(s) : -1;
          }();
          static const int env_f4 = [] {
            const char* s = std::getenv("VX_TPEP_FAIR_M4");
            return (s && *s) ? std::atoi(s) : -1;
          }();
          static const int env_f8 = [] {
            const char* s = std::getenv("VX_TPEP_FAIR_M8");
            return (s && *s) ? std::atoi(s) : -1;
          }();
          // Single-GPU R>16 switches from fused tc2_16816+hc3 decode to pf_gemm_hilo tiles (~50 ms/win),
          // which benefits m>=5 (N=8/16) but regresses m=2/4 where R=16 already saturates E[tau].
          // Multi-GPU TP+EP keeps full R=32/64 expansion at m=2/4 to amortize inter-GPU sync.
          const bool tp_ep = b_.info().tp_ep;
          const int def_f2 = d2_batch_on ? ((tp_ep && rows >= 32) ? 16 : 8) : 4;
          const int def_f4 = d2_batch_on ? ((tp_ep && rows >= 64) ? 16 : ((tp_ep && rows >= 48) ? 12 : (tp_ep ? 8 : 4))) : 4;
          const int def_f8 = d2_batch_on ? 8 : 2;
          const int f2 = env_f2 >= 0 ? env_f2 : def_f2;
          const int f4 = env_f4 >= 0 ? env_f4 : def_f4;
          const int f8 = env_f8 >= 0 ? env_f8 : def_f8;
          const int cap = (m == 2) ? f2 : (m <= 4 ? f4 : f8);
          if (cap > 0) fair = std::min(fair, cap);
        } else if (m >= 3) {
          const bool allow_d1 = (!offload && ((ms_explicit_on ? m <= 8 : m <= 4) && rows >= 2 * m)) ||
                                (ms_explicit_on && f_res >= 0.80 && m <= 4 && rows >= 8);
          fair = allow_d1 ? std::min(fair, 2) : 1;
        }
      }
      const int64_t want = 1 + std::max<int64_t>(0, static_cast<int64_t>(r->g.draft_nodes));
      need = static_cast<int>(std::min<int64_t>({want, static_cast<int64_t>(rows - used), static_cast<int64_t>(std::max(1, fair))}));
    }
    if (need < 1) continue;
    if (check_kv) {
      int need_p = b_.kv_pages_needed(r->slot, r->hist.size(), static_cast<size_t>(need));
      if (need_p > 0) {
        // Do not evict radix/parked KV pages while a peer PP lane is executing on GPU stages,
        // and reserve peer_min_need when !any_other_busy so speculative draft nodes cannot steal
        // pre-evicted 1-token growth pages needed by the peer lane.
        int free_p = any_other_busy ? b_.kv_free_pages()
                                    : ensure_free_kv_pages(reserved_kv_pages + need_p + peer_min_need);
        if (backend_faulted_) {
          for (Req* w : run.who) w->lane = -1;
          run.items.clear();
          run.who.clear();
          run.reserved_kv_pages = 0;
          return;
        }
        int avail_p = std::max(0, free_p - other_reserved - reserved_kv_pages);
        int avail_for_spec = std::max(0, avail_p - peer_min_need);
        need_p = b_.kv_pages_needed(r->slot, r->hist.size(), static_cast<size_t>(need));
        while (need > 1 && need_p > avail_for_spec) {
          --need;
          need_p = b_.kv_pages_needed(r->slot, r->hist.size(), static_cast<size_t>(need));
        }
        if (need_p > avail_p) {
          if (!any_other_busy) peer_min_need += std::max(0, b_.kv_pages_needed(r->slot, r->hist.size(), 1));
          continue;
        }
        reserved_kv_pages += need_p;
      }
    }
    used += need;
    ++taken;
    run.items.push_back(item_for(*r, need));
    run.who.push_back(r);
    r->lane = lane;
  }
  if (run.items.empty()) {
    if (check_kv && !any_other_busy) {
      Req* victim = nullptr;
      for (Req* r : dec) {
        if (!victim || r->id > victim->id) victim = r;
      }
      if (victim) finish(*victim, Finish::Error, "KV page pool exhausted during decode", 503);
    }
    return;
  }
  decode_window_slots_.clear();
  decode_window_slots_.reserve(run.who.size());
  for (const Req* r : run.who) decode_window_slots_.push_back(r->slot);
  run.t0 = Clock::now();
  try {
    b_.decode_launch(lane, run.items);
  } catch (...) {
    for (Req* r : run.who) r->lane = -1;
    run.items.clear();
    run.who.clear();
    run.reserved_kv_pages = 0;
    run.busy = false;
    throw;
  }
  run.reserved_kv_pages = reserved_kv_pages;
  run.busy = true;
  decode_window_slots_.clear();
}

bool Scheduler::any_lane_busy() const {
  for (const auto& lp : lanes_)
    if (lp && lp->busy) return true;
  return false;
}

void Scheduler::finish_lane(int lane) {
  LaneRun& run = *lanes_[static_cast<size_t>(lane)];
  if (!run.busy) return;
  decode_window_slots_.clear();
  decode_window_slots_.reserve(run.who.size());
  for (const Req* r : run.who) decode_window_slots_.push_back(r->slot);
  b_.decode_wait(lane);
  decode_window_slots_.clear();
  apply_window(run, 1000.0 * ms_between(run.t0, Clock::now()), lane);
  stagger_note_windows(1, true);
}

void Scheduler::drain_lanes() {
  for (int l = 0; l < static_cast<int>(lanes_.size()); ++l) finish_lane(l);
}

void Scheduler::drain_lanes_quietly() {
  for (int l = 0; l < static_cast<int>(lanes_.size()); ++l) {
    LaneRun& run = *lanes_[static_cast<size_t>(l)];
    if (!run.busy) continue;
    try {
      b_.decode_wait(l);
    } catch (const std::exception& e) {
      latch_if_device_fault(e);
    } catch (...) {
    }
    for (Req* r : run.who) r->lane = -1;
    run.items.clear();
    run.who.clear();
    run.reserved_kv_pages = 0;
    run.busy = false;
  }
}

bool Scheduler::all_sleeping() const {
  if (!b_.sleeping()) return false;
  for (const auto& p : peer_replicas_) {
    if (!p->all_sleeping()) return false;
  }
  return true;
}

std::vector<LoraAdapterState> Scheduler::lora_adapters_state() const {
  std::lock_guard lk(stat_mu_);
  return lora_adapters_;
}

std::string Scheduler::lora_json() const {
  std::lock_guard lk(stat_mu_);
  return lora_json_;
}

bool Scheduler::has_active_requests() const {
  if (active_count_.load(std::memory_order_acquire) > 0) return true;
  for (const auto& p : peer_replicas_) {
    if (p->has_active_requests()) return true;
  }
  return false;
}

bool Scheduler::any_replica_faulted() const {
  {
    std::lock_guard lk(stat_mu_);
    if (backend_faulted_) return true;
  }
  for (const auto& p : peer_replicas_) {
    if (p->any_replica_faulted()) return true;
  }
  return false;
}

LoraScaleStatus Scheduler::execute_lora_op_on_thread(LoraScaleReq& req) {
  {
    std::lock_guard lk(stat_mu_);
    if (backend_faulted_) return LoraScaleStatus::Faulted;
  }
  const bool has_active_pre = std::any_of(active_.begin(), active_.end(),
                                          [](const auto& r) { return r && r->state != Req::State::Done; });
  if (has_active_pre) return LoraScaleStatus::Busy;
  drain_lanes();
  std::erase_if(active_, [](const auto& r) { return r->state == Req::State::Done; });
  if (!backend_faulted_ && b_.has_inflight_overlap()) {
    try {
      b_.abort_inflight_overlap();
    } catch (const std::exception& e) {
      latch_if_device_fault(e);
    }
  }
  if (backend_faulted_) return LoraScaleStatus::Faulted;
  if (!active_.empty()) return LoraScaleStatus::Busy;
  if (req.op == LoraOp::QuiesceCheck) {
    return LoraScaleStatus::Ok;
  }
  if (req.op == LoraOp::PublishState) {
    try {
      const std::string refreshed_json = b_.lora_json();
      auto refreshed_ads = b_.lora_adapters_state();
      std::lock_guard slk(stat_mu_);
      lora_json_ = refreshed_json;
      lora_adapters_ = std::move(refreshed_ads);
    } catch (const std::exception& e) {
      latch_if_device_fault(e);
      return LoraScaleStatus::Faulted;
    }
    return backend_faulted_ ? LoraScaleStatus::Faulted : LoraScaleStatus::Ok;
  }
  // ApplyBatch: record original scales BEFORE each mutation attempt so even a post-mutation exception rolls back the failing item itself.
  std::vector<LoraAdapterState> before_ads;
  try {
    before_ads = b_.lora_adapters_state();
  } catch (const std::exception& e) {
    latch_if_device_fault(e);
    return LoraScaleStatus::Faulted;
  }
  const std::vector<LoraAdapterState> orig_ads = before_ads;
  std::vector<std::pair<int, float>> attempted_prev;
  attempted_prev.reserve(req.resolved_updates.size());
  bool failed = false;
  bool last_item_clean_false = false;
  LoraScaleStatus fail_st = LoraScaleStatus::NotFound;
  for (const auto& [idx, sc] : req.resolved_updates) {
    if (idx < 0 || static_cast<size_t>(idx) >= before_ads.size()) {
      failed = true;
      fail_st = LoraScaleStatus::NotFound;
      break;
    }
    const float prev_sc = before_ads[static_cast<size_t>(idx)].scale;
    // Register rollback target BEFORE mutating so partial/post-mutation throws restore this item too.
    attempted_prev.emplace_back(idx, prev_sc);
    bool ok = false;
    try {
      ok = b_.set_lora_scale(std::to_string(idx), sc);
    } catch (const std::exception& e) {
      latch_if_device_fault(e);
      failed = true;
      fail_st = LoraScaleStatus::Faulted;
      break;
    } catch (...) {
      failed = true;
      fail_st = LoraScaleStatus::Faulted;
      break;
    }
    if (!ok) {
      failed = true;
      last_item_clean_false = !backend_faulted_;
      fail_st = backend_faulted_ ? LoraScaleStatus::Faulted : LoraScaleStatus::NotFound;
      break;
    }
    before_ads[static_cast<size_t>(idx)].scale = sc;
  }

  std::string refreshed_json;
  std::vector<LoraAdapterState> refreshed_ads;
  if (!failed) {
    try {
      refreshed_json = b_.lora_json();
      refreshed_ads = b_.lora_adapters_state();
    } catch (const std::exception& e) {
      latch_if_device_fault(e);
      failed = true;
      fail_st = LoraScaleStatus::Faulted;
    } catch (...) {
      failed = true;
      fail_st = LoraScaleStatus::Faulted;
    }
  }

  if (failed) {
    // Roll back ALL attempted entries in reverse order and verify restored state.
    // If the failing last item returned false cleanly without throwing AND its backend state never mutated,
    // skip the redundant write for that untouched item while still verifying every touched index against orig_ads.
    bool rollback_verified = true;
    size_t rb_count = attempted_prev.size();
    if (last_item_clean_false && rb_count > 0) {
      try {
        const auto cur_ads = b_.lora_adapters_state();
        const size_t ui = static_cast<size_t>(attempted_prev.back().first);
        if (ui < cur_ads.size() && std::fabs(cur_ads[ui].scale - attempted_prev.back().second) <= 1e-6f) {
          --rb_count;
        }
      } catch (const std::exception& e) {
        latch_if_device_fault(e);
        rollback_verified = false;
      } catch (...) {
        rollback_verified = false;
      }
    }
    for (size_t k = rb_count; k-- > 0;) {
      bool rb_ok = false;
      try {
        rb_ok = b_.set_lora_scale(std::to_string(attempted_prev[k].first), attempted_prev[k].second);
      } catch (const std::exception& e) {
        latch_if_device_fault(e);
        rb_ok = false;
      } catch (...) {
        rb_ok = false;
      }
      if (!rb_ok) rollback_verified = false;
    }
    try {
      const std::string rb_json = b_.lora_json();
      auto rb_ads = b_.lora_adapters_state();
      if (rollback_verified) {
        for (const auto& [ridx, _] : attempted_prev) {
          const size_t ui = static_cast<size_t>(ridx);
          if (ui >= rb_ads.size() || ui >= orig_ads.size() ||
              std::fabs(rb_ads[ui].scale - orig_ads[ui].scale) > 1e-6f) {
            rollback_verified = false;
            break;
          }
        }
      }
      if (rollback_verified && !req.defer_publish) {
        std::lock_guard slk(stat_mu_);
        lora_json_ = rb_json;
        lora_adapters_ = std::move(rb_ads);
      }
    } catch (const std::exception& e) {
      latch_if_device_fault(e);
      rollback_verified = false;
    } catch (...) {
      rollback_verified = false;
    }
    if (!rollback_verified) {
      latch_fault("LoRA scale rollback failed or unverified on backend");
      fail_st = LoraScaleStatus::Faulted;
    }
    return fail_st;
  }

  if (!req.defer_publish) {
    std::lock_guard slk(stat_mu_);
    lora_json_ = std::move(refreshed_json);
    lora_adapters_ = std::move(refreshed_ads);
  }
  if (!req.resolved_updates.empty() && !backend_faulted_) {
    // Invalidate all cached KV/GDN prefixes produced under previous LoRA scales and re-scan L3 for new hash.
    while (!cache_.empty() && !backend_faulted_) drop_cached(cache_.size() - 1);
    if (!backend_faulted_) clear_radix_cache();
    if (!backend_faulted_ && radix_on_ && disk_cache_.enabled()) radix_warm_from_disk();
  }
  return backend_faulted_ ? LoraScaleStatus::Faulted : LoraScaleStatus::Ok;
}

LoraScaleStatus Scheduler::submit_lora_op_local(const std::shared_ptr<LoraScaleReq>& req) {
  if (th_.joinable()) {
    {
      std::unique_lock lk(mu_);
      if (stop_) return LoraScaleStatus::Faulted;
      lora_reqs_.push_back(req);
      cv_.notify_one();
      lora_cv_.wait(lk, [&] { return req->done || stop_; });
      if (!req->done) return LoraScaleStatus::Faulted;
    }
    return req->status;
  }
  return execute_lora_op_on_thread(*req);
}

LoraScaleStatus Scheduler::set_lora_scales_batch(const std::vector<std::pair<std::string, float>>& updates,
                                                 std::string* bad_key_out) {
  std::lock_guard batch_lk(lora_batch_mu_);
  std::vector<Scheduler*> all_reps;
  all_reps.reserve(1 + peer_replicas_.size());
  all_reps.push_back(this);
  for (auto& p : peer_replicas_) all_reps.push_back(p.get());

  // Phase 0: Pause admission across all replicas so new requests cannot race with LoRA updates or rollback.
  struct AdmitPauseGuard {
    std::vector<Scheduler*>& reps;
    explicit AdmitPauseGuard(std::vector<Scheduler*>& r) : reps(r) {
      for (Scheduler* s : reps) {
        std::lock_guard lk(s->mu_);
        s->lora_pause_admit_.store(true, std::memory_order_release);
      }
    }
    ~AdmitPauseGuard() {
      for (Scheduler* s : reps) {
        {
          std::lock_guard lk(s->mu_);
          s->lora_pause_admit_.store(false, std::memory_order_release);
        }
        s->cv_.notify_all();
      }
    }
  } pause_guard(all_reps);

  // Phase 1: Barrier-quiesce every replica and reject immediately with 0 mutations if any replica is faulted or busy.
  for (Scheduler* s : all_reps) {
    auto qreq = std::make_shared<LoraScaleReq>();
    qreq->op = LoraOp::QuiesceCheck;
    const LoraScaleStatus qst = s->submit_lora_op_local(qreq);
    if (qst != LoraScaleStatus::Ok) return qst;
  }

  // Phase 2: Validate EVERY requested adapter identifier & scale against typed adapter state across all replicas.
  std::vector<std::vector<LoraAdapterState>> ads_all;
  ads_all.reserve(all_reps.size());
  for (Scheduler* s : all_reps) ads_all.push_back(s->lora_adapters_state());
  const auto& ads0 = ads_all[0];

  auto resolve_key = [&](const std::string& key) -> int {
    if (ads0.empty()) return -1;
    char* end = nullptr;
    const long idx = std::strtol(key.c_str(), &end, 10);
    if (end && end != key.c_str() && *end == '\0' && idx >= 0 &&
        static_cast<size_t>(idx) < ads0.size()) {
      return static_cast<int>(idx);
    }
    for (size_t i = 0; i < ads0.size(); ++i) {
      if (ads0[i].name == key || (!ads0[i].path.empty() && ads0[i].path == key)) {
        return static_cast<int>(i);
      }
    }
    return -1;
  };

  std::vector<std::pair<int, float>> resolved;
  resolved.reserve(updates.size());
  for (const auto& [key, sc] : updates) {
    if (!std::isfinite(sc)) {
      if (bad_key_out) *bad_key_out = key;
      return LoraScaleStatus::NotFound;
    }
    const int idx = resolve_key(key);
    bool valid_all = (idx >= 0);
    if (valid_all) {
      for (size_t r = 1; r < ads_all.size(); ++r) {
        if (static_cast<size_t>(idx) >= ads_all[r].size() || ads_all[r][static_cast<size_t>(idx)].name != ads0[static_cast<size_t>(idx)].name) {
          valid_all = false;
          break;
        }
      }
    }
    if (!valid_all) {
      if (bad_key_out) *bad_key_out = key;
      return LoraScaleStatus::NotFound;
    }
    resolved.emplace_back(idx, sc);
  }
  if (resolved.empty()) return LoraScaleStatus::Ok;

  // Snapshot original typed scales for every touched adapter index on every replica.
  std::vector<std::vector<std::pair<int, float>>> prev_all(all_reps.size());
  for (size_t r = 0; r < all_reps.size(); ++r) {
    std::vector<uint8_t> seen(ads_all[r].size(), 0);
    for (const auto& [idx, sc] : resolved) {
      (void)sc;
      const size_t ui = static_cast<size_t>(idx);
      if (!seen[ui]) {
        seen[ui] = 1;
        prev_all[r].emplace_back(idx, ads_all[r][ui].scale);
      }
    }
  }

  // Phase 3: Apply atomically across all replicas while admission remains paused; defer primary public state
  // visibility until every replica commits, and verify full rollback on any failure.
  const bool multi_rep = all_reps.size() > 1;
  auto rollback_replicas = [&](size_t count) -> bool {
    bool all_ok = true;
    for (size_t j = 0; j < count; ++j) {
      auto rreq = std::make_shared<LoraScaleReq>();
      rreq->op = LoraOp::ApplyBatch;
      rreq->resolved_updates = prev_all[j];
      rreq->defer_publish = (multi_rep && j == 0);
      const LoraScaleStatus rst = all_reps[j]->submit_lora_op_local(rreq);
      if (rst != LoraScaleStatus::Ok) {
        all_reps[j]->latch_fault("LoRA scale rollback failed across replicas");
        all_ok = false;
      }
    }
    return all_ok;
  };
  for (size_t i = 0; i < all_reps.size(); ++i) {
    auto areq = std::make_shared<LoraScaleReq>();
    areq->op = LoraOp::ApplyBatch;
    areq->resolved_updates = resolved;
    areq->defer_publish = (multi_rep && i == 0);
    const LoraScaleStatus st = all_reps[i]->submit_lora_op_local(areq);
    if (st != LoraScaleStatus::Ok) {
      const bool rb_ok = rollback_replicas(i);
      return (!rb_ok || all_reps[i]->backend_faulted()) ? LoraScaleStatus::Faulted : st;
    }
  }
  if (multi_rep) {
    auto preq = std::make_shared<LoraScaleReq>();
    preq->op = LoraOp::PublishState;
    const LoraScaleStatus pst = all_reps[0]->submit_lora_op_local(preq);
    if (pst != LoraScaleStatus::Ok) {
      (void)rollback_replicas(all_reps.size());
      return LoraScaleStatus::Faulted;
    }
  }
  return LoraScaleStatus::Ok;
}

LoraScaleStatus Scheduler::set_lora_scale_status(const std::string& name_or_idx, float scale) {
  return set_lora_scales_batch({{name_or_idx, scale}});
}

bool Scheduler::set_lora_scale(const std::string& name_or_idx, float scale) {
  return set_lora_scale_status(name_or_idx, scale) == LoraScaleStatus::Ok;
}

// Async-lane decision per N bucket: one window for stagger_probe_windows windows, then two lanes for as many per lane; the
// faster by delivered tokens/s wins (two lanes need stagger_gain over one); probe again after stagger_reprobe_windows
bool Scheduler::use_lanes(int n) {
  if (lanes_.size() < 2 || n < 2 || c_.stagger == 0) return false;
  if (c_.stagger == 1) return true;
  const int bucket = n <= 2 ? 0 : n <= 4 ? 1 : n <= 8 ? 2 : 3;
  auto start_probe = [&] {
    sg_.phase = 1;
    sg_.win = 0;
    sg_.tok0 = tokens_out_;
    sg_.t0 = Clock::now();
    std::lock_guard lk(stat_mu_);
    st_.stagger_probes++;
  };
  if (bucket != sg_.bucket) {
    sg_.bucket = bucket;
    int decided;
    {
      std::lock_guard lk(stat_mu_);
      decided = st_.stagger_mode[bucket];
    }
    if (decided >= 0) {
      sg_.phase = 3;
      sg_.since = 0;
    } else {
      start_probe();
    }
  }
  if (sg_.phase == 3 && sg_.since > c_.stagger_reprobe_windows) start_probe();
  if (sg_.phase == 1) return false;
  if (sg_.phase == 2) return true;
  std::lock_guard lk(stat_mu_);
  return st_.stagger_mode[bucket] == 1;
}

void Scheduler::stagger_note_windows(int n, bool dual) {
  if (sg_.bucket < 0) return;
  if (sg_.phase == 3) {
    sg_.since += n;
    return;
  }
  if ((sg_.phase == 1 && dual) || (sg_.phase == 2 && !dual)) return;
  sg_.win += n;
  const int need = sg_.phase == 1 ? c_.stagger_probe_windows : 2 * c_.stagger_probe_windows;  // two lanes: both count
  if (sg_.win < need) return;
  const double sec = ms_between(sg_.t0, Clock::now()) / 1000.0;
  const double rate = sec > 0 ? static_cast<double>(tokens_out_ - sg_.tok0) / sec : 0;
  std::lock_guard lk(stat_mu_);
  st_.stagger_rate[sg_.bucket][sg_.phase - 1] = rate;
  if (sg_.phase == 1) {
    sg_.phase = 2;
    sg_.win = 0;
    sg_.tok0 = tokens_out_;
    sg_.t0 = Clock::now();
  } else {
    st_.stagger_mode[sg_.bucket] = st_.stagger_rate[sg_.bucket][1] > c_.stagger_gain * st_.stagger_rate[sg_.bucket][0] ? 1 : 0;
    sg_.phase = 3;
    sg_.since = 0;
  }
}

}  // namespace vx::serve
