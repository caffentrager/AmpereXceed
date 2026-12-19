#pragma once
// Ampere sm_80/sm_86 native execution engine and serving backend for Mistral 5 / NemoChonk
// (GGUF general.architecture = "mistral5" + optional sidecar "mistral5_mtp").
//
// Host-only header (no CUDA runtime includes) so both CUDA and host-only translation units
// can include it cleanly on Linux (GCC/Clang) and Windows (MSVC).
#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdint>
#include <limits>
#include <map>
#include <memory>
#include <string>
#include <string_view>
#include <vector>

#include "core/error.h"
#include "core/kv_mode.h"

namespace vx::gguf {
class ModelFiles;
}
namespace vx::model {
struct ModelBinding;
}
namespace vx::serve {
class Backend;
}

namespace vx::mistral5 {

struct Mistral5Config {
  std::vector<int> devices = {0};   // CUDA device ordinals for TP+EP (1, 2, 3, 4, 6, ...)
  int max_requests = 4;             // concurrent request slots
  int max_context = 8192;           // max tokens per slot
  int max_rows = 64;                // max rows per batched decode/verify window
  int prefill_chunk = 512;          // chunk size for chunked prefill
  bool prefill_chunk_explicit = false;  // true if --chunk was explicitly provided
  KvMode kv_mode = KvMode::F16;     // F16 (default), Int8, Q4, K16V8, K8V4, K32V16, or F32 (exact mode)
  double expert_vram_gb = -1.0;     // < 0: auto-size per GPU from free VRAM minus margin
  double vram_margin_gb = 0.35;     // VRAM safety margin left free per GPU
  std::string drafter_path;         // "" = auto-discover via mistral5.mtp.file; "none"/"off" = disable
  int draft_depth = 3;              // native mistral5_mtp draft depth (0 = disable)
  int load_threads = 0;             // 0 = auto CPU thread count for parallel loading
  bool exact_mode = false;          // FP32 KV, FP32 FITQ/Q8_0 dequant, FP32 AllReduce, sequential GDP
  bool reproducible = false;        // deterministic reductions and exact greedy/sampling replay
  bool timing = false;              // collect per-phase timing counters
  bool trace_layers = false;        // print per-layer L2 norms and s0_head4 (also via VX_M5_TRACE=1)
};

// Exact per-row Top-K (val, token_id) pairs extracted directly on GPU (descending val, lowest-id tie-break).
struct TopKRow {
  std::vector<int32_t> ids;
  std::vector<float> vals;
};

// Optional per-row GPU logit shaping (grammar bitmask + <=64 token repeat/presence/frequency penalties)
// used by zero-copy GPU argmax & Top-K paths so full-vocab [R, V] logits never cross PCIe.
struct LogitShapeRow {
  std::vector<uint32_t> mask_words;  // empty = unmasked; otherwise (V + 31) / 32 bitset words (1 = allowed)
  std::vector<int32_t> pen_ids;      // <= 64 unique token ids in penalty window
  std::vector<int32_t> pen_cnts;     // occurrence counts matching pen_ids
  float repeat_penalty = 1.0f;
  float presence_penalty = 0.0f;
  float frequency_penalty = 0.0f;
  bool has_mask() const { return !mask_words.empty(); }
  bool has_penalties() const {
    return !pen_ids.empty() &&
           (repeat_penalty != 1.0f || presence_penalty != 0.0f || frequency_penalty != 0.0f);
  }
};

// Tri-state parser for VX_M5_P2P (auto | 0 | 1).
enum class M5P2pPolicy : uint8_t { Auto = 0, ForceOff = 1, ForceOn = 2 };

inline M5P2pPolicy parse_m5_p2p_env(const char* raw) {
  if (!raw) return M5P2pPolicy::Auto;
  std::string_view sv(raw);
  while (!sv.empty() && (sv.front() == ' ' || sv.front() == '\t' || sv.front() == '\r' || sv.front() == '\n')) {
    sv.remove_prefix(1);
  }
  while (!sv.empty() && (sv.back() == ' ' || sv.back() == '\t' || sv.back() == '\r' || sv.back() == '\n')) {
    sv.remove_suffix(1);
  }
  if (sv.empty()) return M5P2pPolicy::Auto;
  std::string low;
  low.reserve(sv.size());
  for (char c : sv) low.push_back(static_cast<char>(std::tolower(static_cast<unsigned char>(c))));
  if (low == "auto") return M5P2pPolicy::Auto;
  if (low == "0" || low == "off" || low == "false" || low == "no") return M5P2pPolicy::ForceOff;
  if (low == "1" || low == "on" || low == "true" || low == "yes") return M5P2pPolicy::ForceOn;
  fail("mistral5: invalid VX_M5_P2P='{}' (expected auto, 0, or 1)", raw);
}

// Host-side bit-exact equivalent of GPU m5_apply_logit_penalties + m5_argmax + m5_logits_topk.
// Shared by decode_batch and verify_chains when a mixed batch requests full logits for some rows
// and shaped argmax / Top-K for other rows.
inline void apply_host_shape_and_topk_row(const float* raw_logits, int n_vocab,
                                          const LogitShapeRow& shape, int req_topk,
                                          int32_t& out_argmax, TopKRow* out_topk) {
  if (out_topk) {
    out_topk->vals.clear();
    out_topk->ids.clear();
  }
  out_argmax = -1;
  if (!raw_logits || n_vocab <= 0) return;

  std::vector<float> pen_buf;
  const float* src = raw_logits;
  if (shape.has_penalties()) {
    pen_buf.assign(raw_logits, raw_logits + static_cast<size_t>(n_vocab));
    const int n_pen = std::min<int>({64, static_cast<int>(shape.pen_ids.size()),
                                     static_cast<int>(shape.pen_cnts.size())});
    const float rep_p =
        (std::isfinite(shape.repeat_penalty) && shape.repeat_penalty > 0.0f) ? shape.repeat_penalty : 1.0f;
    for (int i = 0; i < n_pen; ++i) {
      const int32_t gid = shape.pen_ids[static_cast<size_t>(i)];
      if (gid < 0 || gid >= n_vocab) continue;
      float v = pen_buf[static_cast<size_t>(gid)];
      if (!std::isfinite(v)) continue;
      v = (v > 0.0f) ? (v / rep_p) : (v * rep_p);
      v -= static_cast<float>(shape.pen_cnts[static_cast<size_t>(i)]) * shape.frequency_penalty +
           shape.presence_penalty;
      pen_buf[static_cast<size_t>(gid)] = v;
    }
    src = pen_buf.data();
  }

  const bool masked = shape.has_mask();
  const size_t n_words = shape.mask_words.size();
  auto allowed = [&](int32_t tid) -> bool {
    if (!masked) return true;
    const size_t w = static_cast<size_t>(tid >> 5);
    return w < n_words && ((shape.mask_words[w] >> (tid & 31)) & 1u) != 0u;
  };

  const int eff_k = (out_topk && req_topk > 0) ? std::min(req_topk, 128) : 0;
  if (eff_k == 0) {
    float bv = -std::numeric_limits<float>::max();
    int32_t bi = -1;
    for (int32_t t = 0; t < n_vocab; ++t) {
      if (!allowed(t)) continue;
      const float v = src[static_cast<size_t>(t)];
      if (std::isfinite(v) && (bi < 0 || v > bv || (v == bv && t < bi))) {
        bv = v;
        bi = t;
      }
    }
    out_argmax = bi;
    return;
  }

  struct Cand {
    float val;
    int32_t id;
  };
  auto better = [](const Cand& a, const Cand& b) {
    return a.val > b.val || (a.val == b.val && a.id < b.id);
  };
  std::vector<Cand> heap;
  heap.reserve(static_cast<size_t>(eff_k));
  for (int32_t t = 0; t < n_vocab; ++t) {
    if (!allowed(t)) continue;
    const float v = src[static_cast<size_t>(t)];
    if (!std::isfinite(v)) continue;
    const Cand c{v, t};
    if (static_cast<int>(heap.size()) < eff_k) {
      heap.push_back(c);
      if (static_cast<int>(heap.size()) == eff_k) {
        std::make_heap(heap.begin(), heap.end(), better);
      }
    } else if (better(c, heap.front())) {
      std::pop_heap(heap.begin(), heap.end(), better);
      heap.back() = c;
      std::push_heap(heap.begin(), heap.end(), better);
    }
  }
  std::sort(heap.begin(), heap.end(), better);
  if (!heap.empty()) {
    out_argmax = heap[0].id;
    out_topk->vals.reserve(heap.size());
    out_topk->ids.reserve(heap.size());
    for (const Cand& c : heap) {
      out_topk->vals.push_back(c.val);
      out_topk->ids.push_back(c.id);
    }
  }
}

struct StepRowIn {
  int slot = -1;
  int32_t token = 0;
  bool want_logits = false;
  int top_k = 0;            // 0 = argmax only; 1..128 = return exact global top-K in StepOut::topk
  LogitShapeRow shape{};    // optional GPU grammar mask / <=64 penalty shaping (ignored if want_logits)
};

struct StepOut {
  std::vector<int32_t> argmax;
  std::vector<std::vector<float>> logits;  // populated for rows with want_logits == true
  std::vector<TopKRow> topk;               // populated for rows with !want_logits && top_k > 0
};

struct ChainVerifyIn {
  int slot = -1;
  std::vector<int32_t> tokens;        // [root, draft_1, ..., draft_d] (length >= 1)
  bool want_logits = true;            // compute and return full vocab logits for every token in chain
  int top_k = 0;                      // when !want_logits: 0 = argmax only; 1..128 = exact global top-K per token
  std::vector<LogitShapeRow> shapes;  // optional per-token GPU shaping (empty or size == tokens.size())
};

struct ChainVerifyOut {
  std::vector<int32_t> argmax;             // [chain_len]
  std::vector<std::vector<float>> logits;  // [chain_len][V] if want_logits
  std::vector<TopKRow> topk;               // [chain_len] if !want_logits && top_k > 0
};

struct ChainCommitIn {
  int slot = -1;
  std::vector<int32_t> tokens;  // exact same chain passed to verify_chains
  int n_accept_total = 1;       // committed count in [1, tokens.size()] (root + accepted drafts)
};

struct EngineInfo {
  int n_vocab = 0;
  int n_layer = 0;
  int n_embd = 0;
  int max_requests = 0;
  int max_context = 0;
  int max_rows = 0;
  int world_size = 1;
  int mtp_depth = 0;
  bool has_mtp = false;
  bool offloading = false;
  bool tp_ep = false;
  bool p2p_nvlink = false;
  double expert_residency = 1.0;
  uint64_t kv_bytes_per_token = 0;
  uint64_t snapshot_bytes = 0;
  KvMode kv_mode = KvMode::F16;
  std::string drafter_path;
  std::string load_report;
};

struct EngineStats {
  uint64_t prefill_tokens = 0;
  uint64_t decode_tokens = 0;
  uint64_t decode_windows = 0;
  uint64_t expert_cells = 0;
  uint64_t expert_misses = 0;
  uint64_t expert_miss_bytes = 0;
  uint64_t mtp_drafted = 0;
  uint64_t mtp_accepted = 0;
  uint64_t mtp_windows = 0;
  double prefill_ms = 0.0;
  double decode_ms = 0.0;
  double load_s = 0.0;
};

class Mistral5Engine {
 public:
  Mistral5Engine(const gguf::ModelFiles& mf, const model::ModelBinding& mb, const Mistral5Config& cfg);
  ~Mistral5Engine();
  Mistral5Engine(const Mistral5Engine&) = delete;
  Mistral5Engine& operator=(const Mistral5Engine&) = delete;

  const EngineInfo& info() const;
  EngineStats stats() const;
  void reset_stats();

  int open_slot();
  void close_slot(int slot);
  int position(int slot) const;

  // Chunked prefill for one slot (appending after slot's committed position).
  void prefill(int slot, const std::vector<int32_t>& tokens, bool want_last_logits,
               std::vector<float>* logits_out, int32_t* argmax_out = nullptr,
               bool want_all_logits = false, std::vector<std::vector<float>>* all_logits_out = nullptr);

  // Standard 1-token-per-slot batched decode (commits immediately).
  void decode_batch(const std::vector<StepRowIn>& rows, StepOut& out);

  // Native mistral5_mtp speculative drafting + batched target verification + exact rollback.
  bool can_draft(int slot) const;
  int max_verify_chains() const;
  void mtp_draft_batch(const std::vector<int>& slots, const std::vector<int32_t>& tokens,
                       bool use_trunk_h, bool want_logits,
                       std::vector<std::vector<float>>& logits_out,
                       std::vector<int32_t>& argmax_out);
  // Zero-copy GPU-shaped MTP draft step (masked argmax when top_k == 0, or exact global top-K when 1..128).
  void mtp_draft_batch_shaped(const std::vector<int>& slots, const std::vector<int32_t>& tokens,
                              bool use_trunk_h, int top_k,
                              const std::vector<LogitShapeRow>& shapes,
                              std::vector<TopKRow>& topk_out,
                              std::vector<int32_t>& argmax_out);
  void verify_chains(const std::vector<ChainVerifyIn>& chains, std::vector<ChainVerifyOut>& out);
  void commit_chains(const std::vector<ChainCommitIn>& commits);

  // Host-RAM slot snapshots (GDP S, conv state, KV cache, Indexer K cache, MTP KV cache, h_final).
  int64_t snapshot_slot(int slot);
  bool restore_slot(int64_t snap_id, int slot);
  void drop_snapshot(int64_t snap_id);
  int snapshot_position(int64_t snap_id) const;

  // Quick kernel self-check on loaded model weights (returns 0 on pass).
  int run_kcheck();

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

// Serving backend factory for vx serve / vx chat / vx bench.
std::unique_ptr<serve::Backend> make_gpu_backend(
    const gguf::ModelFiles& mf, const model::ModelBinding& mb,
    const std::map<std::string, std::string>& opt, std::string& notes);

// CLI dispatch helpers for vx run, vx prefill / vx-prefill, and vx gpu-kcheck.
int run_cli_run(const gguf::ModelFiles& mf, const model::ModelBinding& mb,
                const std::map<std::string, std::string>& opt);
int run_cli_prefill(const gguf::ModelFiles& mf, const model::ModelBinding& mb,
                    const std::map<std::string, std::string>& opt);
int run_cli_kcheck(const gguf::ModelFiles& mf, const model::ModelBinding& mb,
                   const std::map<std::string, std::string>& opt);

// Synthetic Ampere Mistral 5 kernel verification (called by `vx gpu-kcheck --synthetic`).
int run_synthetic_kcheck(int dev);

}  // namespace vx::mistral5
