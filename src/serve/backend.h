#pragma once
// Serving-layer engine backend interface. The serving layer (scheduler, sessions, HTTP API) interacts with the
// inference engine exclusively through this interface; the GPU implementation (src/serve/gpu_backend.cpp) drives
// gpu::Engine, spec::SpecEngine (with device-side tree verification), prefill execution, and per-slot state
// snapshots. The mock backend (mock_backend.cpp) provides a deterministic toy model over the real vocabulary for
// host-only tests of the serving stack.
//
// Request lifecycle across this interface:
//   prefill(prompt)     -> produces the logits after the final prompt token; the scheduler samples the first token
//                          (spec::make_dist + Philox(seed, position, node 0, draw 0, Draw::Plain)) as the initial root
//   decode(root, ...)   -> executes one decode window: the root runs as a certain row, drafted nodes run as speculative
//                          rows, the sampler walks the draft tree (on device or host) to return the accepted path plus
//                          one bonus token, and the backend commits the root and accepted path; the bonus token becomes
//                          the next window's pending root
// Sampler state: a request's committed history for presence/frequency penalties and DRY consists of generated tokens
// (vLLM penalty semantics); grammar state starts at Grammar::start() after the prompt.
// Batch invariance: in reproducible/exact modes, a request's output depends only on its own prompt, sampling parameters,
// and seed — per-row reductions are deterministic and PRNG draws use Philox(seed, position, node, draw).
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <limits>
#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "core/kv_mode.h"
#include "spec/sampler.h"
#include "spec/tree.h"
#include "vision/vision_types.h"

namespace vx::vision {
class VisionEncoder;
}

namespace vx::serve {

// Fixed producer arms for the existing prefill comparison. Existing preserves the engine's normal selection.
// The numerical route is independent of the engine-lifetime S4 workspace reservation.
enum class PrefillPath : uint8_t { Existing, CertainChain, S4, Auto };

struct BackendInfo {
  std::string name;                // "mock", "gpu s2 (device sampler)", ...
  int32_t n_vocab = 0;
  std::vector<int32_t> eos;        // tokens that end a generation
  int max_slots = 0;               // request slots (state pools sized for them)
  int max_context = 0;             // positions per slot
  int max_rows = 0;                // rows of one decode window (all requests' certain + speculative rows)
  int prefill_rows = 0;            // largest prefill call per request (tokens); 0 = any
  int measured_short_prefill_cap = 0;  // exact canonical cap validated for this loaded profile; 0 = unmeasured
  bool device_sampler = false;     // tree verification walk runs on the device
  bool drafter = false;            // MTP drafter loaded (speculative rows)
  bool snapshots = false;          // snapshot / restore of slot state supported
  uint64_t snapshot_bytes = 0;     // bytes one snapshot holds besides KV (GDN state, conv, rings)
  uint64_t kv_bytes_per_token = 0; // KV copied by a restore into another slot, per position
  std::optional<KvMode> kv_mode;   // effective resolved KV precision (after explicit flags / VramBudgetPlan)
  uint64_t dense_rq_savings_bytes = 0;  // bytes saved by automatic dense/head requantization (for startup notice)
  std::string mode;                // engine mode: default / exact / reproducible
  std::vector<std::string> lossy;  // enabled lossy approximations (default-on and opt-in), for the startup notice
  bool offloading = false;         // S3 expert offloading active (routed experts not 100% static in VRAM)
  bool tp_ep = false;              // True TP+EP multi-GPU mode (low marginal R=8/16 verify cost)
  double expert_residency = 1.0;   // fraction of routed expert bytes statically resident in VRAM [0, 1]
  double prefill_pass_fixed_ms = 0.0;  // S4 layer-major prefill fixed pass cost (ms) derived from link bandwidth & residency
  std::string drafter_path{};      // path of the loaded MTP drafter (explicit or auto-discovered)
  int auto_draft_nodes = 3;        // S3/S5 regime-selected draft depth when --draft is not explicitly given
  float auto_draft_conf = 0.5f;    // S3/S5 regime-selected confidence cutoff when --draft-conf is not explicitly given
  std::shared_ptr<const spec::DepthRule> auto_depth_rule;  // regime-selected cost-aware chain depth rule when --depth-rule is unset
  bool radix_cache = false;        // CoW VRAM KV + compact GDN checkpoint prefix cache supported
  bool exact_prompt_reuse_only = false;  // prompt-length-dependent prefill (e.g. S4 pf_far): exact full-prompt reuse only
  int page_tokens = 64;            // KV page block size (tokens per physical page)
  bool has_vision = false;         // true when an mmproj / embedded vision encoder is loaded
  int vision_device = -1;          // preferred CUDA device index for vision encoding (-1 = CPU)
  bool supports_ko_en_penalty = true;  // false on backends that do not implement soft EN prose penalty (e.g. mistral5)
};

// Per-token log-probability payload (OpenAI `logprobs` / `top_logprobs`).
struct TokenLogprob {
  int32_t token = -1;
  float logprob = 0.f;
  std::vector<std::pair<int32_t, float>> top;  // up to top_k (token_id, logprob), descending
};

inline TokenLogprob compute_token_logprob(const float* logits, size_t n, int32_t chosen, int top_k) {
  TokenLogprob out;
  out.token = chosen;
  if (!logits || n == 0) return out;
  float mx = -std::numeric_limits<float>::infinity();
  for (size_t i = 0; i < n; ++i) {
    if (std::isfinite(logits[i]) && logits[i] > mx) mx = logits[i];
  }
  double sum = 0.0;
  if (std::isfinite(mx)) {
    for (size_t i = 0; i < n; ++i) {
      if (std::isfinite(logits[i])) sum += std::exp(static_cast<double>(logits[i] - mx));
    }
  }
  const double lse = (sum > 0.0 && std::isfinite(mx)) ? (static_cast<double>(mx) + std::log(sum)) : 0.0;
  if (chosen >= 0 && static_cast<size_t>(chosen) < n && std::isfinite(logits[chosen])) {
    out.logprob = static_cast<float>(static_cast<double>(logits[chosen]) - lse);
  } else {
    out.logprob = -9999.0f;
  }
  if (top_k > 0) {
    const size_t k = std::min<size_t>(static_cast<size_t>(top_k), n);
    auto cmp_min = [](const std::pair<float, int32_t>& a, const std::pair<float, int32_t>& b) {
      return a.first > b.first || (a.first == b.first && a.second < b.second);
    };
    std::vector<std::pair<float, int32_t>> best;
    best.reserve(k + 1);
    for (size_t i = 0; i < n; ++i) {
      const float v = logits[i];
      if (!std::isfinite(v)) continue;
      if (best.size() < k) {
        best.emplace_back(v, static_cast<int32_t>(i));
        if (best.size() == k) std::make_heap(best.begin(), best.end(), cmp_min);
      } else if (v > best.front().first) {
        std::pop_heap(best.begin(), best.end(), cmp_min);
        best.back() = {v, static_cast<int32_t>(i)};
        std::push_heap(best.begin(), best.end(), cmp_min);
      }
    }
    std::sort(best.begin(), best.end(), [](const auto& a, const auto& b) {
      return a.first > b.first || (a.first == b.first && a.second < b.second);
    });
    out.top.reserve(best.size());
    for (const auto& [v, id] : best) {
      out.top.emplace_back(id, static_cast<float>(static_cast<double>(v) - lse));
    }
  }
  return out;
}

// One request's prompt part (a prefill call).
struct PrefillItem {
  int slot = -1;
  std::vector<int32_t> tokens;     // appended after the slot's committed context
  std::vector<vision::VisionSpan> vision_spans;  // optional multimodal vision spans (relative to `tokens`)
  bool want_logits = false;        // the distribution after the last token (the first sampled token)
  std::vector<float> logits;       // out
  PrefillPath path = PrefillPath::Existing;
  bool has_grammar = false;        // true when request uses structured output (grammar / JSON schema)
  bool has_tools = false;          // true when request enables tool calling
  float ko_en_penalty_override = -1.f;  // < 0: server auto/default; >= 0: per-request override
  bool ko_en_penalty_force = false;     // true when request explicitly forces soft EN penalty regardless of prompt script
  // Scheduler context before its explicit/adaptive call cap. tokens.size() is only this call's length.
  size_t prompt_tokens = 0, prefix_tokens = 0, remaining_tokens = 0, segment_tokens = 0;
};

// One request's part of a decode window.
struct DecodeItem {
  int slot = -1;
  int32_t root = -1;                    // the pending token: fed now
  const spec::SamplerConfig* cfg = nullptr;
  spec::SamplerState* st = nullptr;     // committed sampler state before the root; the backend commits root + path
  uint64_t seed = 0;                    // Philox seed of the request
  spec::TreePolicy policy;              // draft shape (max_nodes 0 = no speculation)
  float relax_r = 0.f;                  // effective relax threshold for this window
  bool more_follows = false;            // true when another decode window is guaranteed to follow immediately
  bool suppress_overlap = false;        // suppress L1 pipeline window overlap (e.g. near reasoning budget cap)
  int max_tokens_rem = -1;              // remaining generation tokens before Finish::Length (-1 = unbounded)
  const std::vector<int32_t>* stop_tokens = nullptr;  // request-specific stop tokens
  int want_top_logprobs = -1;           // < 0: disabled; >= 0: collect chosen + top-K logprobs
  // out
  std::vector<int32_t> out;             // accepted draft tokens, then the bonus token (the next root)
  int drafted = 0;                      // number of drafted speculative nodes proposed for this window
  int relaxed = 0;                      // number of accepted draft tokens rescued by relaxed acceptance
  std::vector<TokenLogprob> logprobs;   // 1:1 with `out` when want_top_logprobs >= 0
  uint32_t flags = 0;                   // exec::kVerify*
  int error_status = 0;                 // per-item post-verify error status (0 = ok)
  std::string error_msg;                // per-item post-verify error message
};

struct BackendStats {
  uint64_t windows = 0, decode_rows = 0, prefill_tokens = 0, snapshots = 0, restores = 0;
  double decode_ms = 0, prefill_ms = 0, snapshot_ms = 0, restore_ms = 0;
  uint64_t misses = 0, miss_bytes = 0;
};

struct LoraAdapterState {
  std::string name;
  std::string path;
  float scale = 1.0f;
  float alpha = 0.0f;
  int n_pairs = 0;
};

using SnapshotId = int64_t;
using PrefixId = int64_t;

class Backend {
 public:
  virtual ~Backend() = default;
  virtual const BackendInfo& info() const = 0;
  virtual bool has_inflight_overlap() const { return false; }
  virtual void abort_inflight_overlap() {}

  virtual int open() = 0;                       // a free slot with fresh state, -1 if none
  virtual void close(int slot) = 0;
  virtual int position(int slot) const = 0;     // committed positions

  // Prompt tokens as committed context. Items of different slots may run together.
  virtual void prefill(std::vector<PrefillItem>& items) = 0;

  // Optional multimodal vision encoder loaded via --mmproj / VX_MMPROJ / embedded v.* tensors.
  virtual std::shared_ptr<vision::VisionEncoder> vision_encoder() const { return nullptr; }

  // Synchronizes `slot`'s language-guard policy for the full `prompt` and `has_grammar`, and
  // applies the active language-guard mask (if enabled) in place to raw host `logits` before
  // sampling token 0. Called on both fresh prefills and exact radix/snapshot cache hits so cached
  // prompt logits remain raw (policy-neutral) across requests. Returns true if forced language
  // guard is active (grammar exhaustion must fail strictly rather than falling back).
  virtual bool apply_first_token_lang_guard(int slot, const std::vector<int32_t>& prompt,
                                            bool has_grammar, std::vector<float>& logits,
                                            bool has_tools = false,
                                            float ko_en_penalty_override = -1.f,
                                            bool ko_en_penalty_force = false) {
    (void)slot;
    (void)prompt;
    (void)has_grammar;
    (void)logits;
    (void)has_tools;
    (void)ko_en_penalty_override;
    (void)ko_en_penalty_force;
    return false;
  }
  // One decode window over the items (one per slot).
  virtual void decode(std::vector<DecodeItem>& items) = 0;

  // Staggered decode windows (lossless, enabled automatically by the scheduler when measured throughput improves): up to
  // max_lanes() decode windows in flight at once, each on its own stream with its own window buffers, so one lane's
  // expert misses overlap another lane's compute. decode_launch() returns once the window is enqueued (the items and
  // the sampler states they point to stay untouched until decode_wait() of that lane returns). Lanes hold disjoint
  // requests; prefill() runs only when no lane is in flight. The default is one lane, run synchronously.
  virtual int max_lanes() const { return 1; }
  virtual void decode_launch(int lane, std::vector<DecodeItem>& items) {
    (void)lane;
    decode(items);
  }
  virtual void decode_wait(int lane) { (void)lane; }

  // Conversation state snapshots: captures the slot's committed state at its current position (GDN state, conv history,
  // rings, and KV cache over [0, position)). restore() loads it into an open slot: restoring to the same slot reuses KV
  // pages in place (copying only recurrent/dense state), whereas restoring to another slot copies KV pages as well.
  // Positions beyond the snapshot are discarded. Tiered storage of snapshots (VRAM / RAM / SSD) is managed by the memory
  // tier; the backend retains host-RAM snapshots directly when tiered parking is inactive.
  virtual SnapshotId snapshot(int slot) { (void)slot; return -1; }
  virtual bool restore(SnapshotId id, int slot) { (void)id; (void)slot; return false; }
  virtual void drop(SnapshotId id) { (void)id; }
  virtual int snapshot_position(SnapshotId id) const { (void)id; return -1; }

  // Block-level Copy-on-Write Radix prefix checkpoints (retaining ref-counted VRAM KV pages + compact GDN state),
  // extended in v0.5.0 M3 (HiCache) with L2 Host RAM demotion and L3 NVMe binary serialization.
  virtual PrefixId save_prefix(int slot) { (void)slot; return -1; }
  virtual bool restore_prefix(PrefixId id, int slot) { (void)id; (void)slot; return false; }
  virtual void drop_prefix(PrefixId id) { (void)id; }
  virtual int prefix_position(PrefixId id) const { (void)id; return -1; }
  virtual uint64_t prefix_host_bytes(PrefixId id = -1) const { (void)id; return 0; }
  virtual uint64_t prefix_demoted_bytes(PrefixId id) const { return prefix_host_bytes(id); }
  virtual bool demote_prefix_to_ram(PrefixId id) { (void)id; return false; }
  virtual bool prefix_in_ram(PrefixId id) const { (void)id; return false; }
  virtual uint64_t prefix_compat_hash() const { return 0; }
  virtual std::vector<uint8_t> export_prefix_blob(PrefixId id) { (void)id; return {}; }
  virtual PrefixId import_prefix_blob(const uint8_t* data, size_t n) { (void)data; (void)n; return -1; }
  virtual void set_kv_evict_callback(std::function<int(int)> cb) { (void)cb; }
  virtual int kv_free_pages() const { return -1; }
  virtual int kv_total_pages() const { return -1; }
  virtual int kv_pages_needed(int slot, size_t cur_len, size_t add_len) const {
    (void)slot;
    const size_t pt = static_cast<size_t>(info().page_tokens > 0 ? info().page_tokens : 64);
    return static_cast<int>((cur_len + add_len + pt - 1) / pt - (cur_len + pt - 1) / pt);
  }

  // S4 prefill workspace lending: reclaim prefill workspace into dynamic VRAM experts during decode-only phases.
  virtual uint64_t release_prefill_workspace() { return 0; }
  virtual void acquire_prefill_workspace() {}

  // Daemon sleep: release VRAM and host RAM pools while keeping the plan, statistics, and fingerprints; wake() warms
  // the pools back up. Backends without sleep/wake support return false.
  virtual bool sleep() { return false; }
  virtual bool wake() { return false; }
  virtual bool sleeping() const { return false; }

  // v0.5.0 M6-B: Runtime LoRA adapters (live GPU scale adjustment / listing)
  virtual std::vector<LoraAdapterState> lora_adapters_state() const { return {}; }
  virtual std::string lora_json() const { return "{\"adapters\":[]}"; }
  virtual bool set_lora_scale(const std::string& name_or_idx, float scale) {
    (void)name_or_idx;
    (void)scale;
    return false;
  }

  virtual BackendStats stats() const = 0;
  virtual std::string status_json() const { return "{}"; }
};

// Deterministic toy model over a vocabulary (host tests): logits are a hash of (last tokens, position) with a few
// "words" made likely so greedy text is not degenerate; one window costs `window_ms` + `row_ms` per row (sleep) so the
// scheduler's batching shows up in time. Snapshots copy its tiny state.
struct MockConfig {
  int32_t n_vocab = 0;
  std::vector<int32_t> eos;
  int max_slots = 16, max_context = 32768, max_rows = 16;
  double window_ms = 0, row_ms = 0, prefill_ms_per_token = 0;
  int32_t eos_after = -1;  // when >= 0: EOS becomes the argmax after this many generated tokens
  uint64_t salt = 0;
  // Async-lane stand-in: lanes > 1 runs windows on threads; a window holds the "link" for miss_ms_per_row x rows^0.7 and the
  // "GPU" for window_ms + row_ms x rows, split into `layers` alternating pieces, so two lanes overlap one's misses
  // with the other's compute as the engine's streams would
  int lanes = 1;
  double miss_ms_per_row = 0;
  int layers = 8;
  int page_tokens = 64;
  int kv_pool_pages = -1;  // >= 0 enables paged KV pool simulation for admission control tests
  std::string mode;        // optional mode override ("reproducible", "exact") for scheduler/API tests
  bool drafter = false;    // simulate SpecEngine pending-root consumption per decode window (for fault-isolation tests)
  int inject_decode_err_min_batch = 0;  // > 0: throw a request error once on the first decode window with >= N items
  std::vector<LoraAdapterState> lora_adapters;  // optional synthetic LoRA adapters for host serving tests
  std::function<bool(const std::string&, float)> lora_scale_hook;  // optional test override for set_lora_scale
  bool exact_prompt_reuse_only = false;  // simulate S4 pf_far exact-full-prompt-only cache contract
};
std::unique_ptr<Backend> make_mock_backend(const MockConfig& c);

}  // namespace vx::serve
