#pragma once
// Native CUDA (sm_86+) + multi-threaded AVX2 CPU hybrid inference engine for Mistral 5 Nano (GGUF arch "nemochonk"):
//   - Auto BF16 -> planar Q8_0 (128-bit LDG + dp4a) dense trunk requantization for 8GB VRAM cards
//   - Fused static 3-stream Wide Residual kernels
//   - Fused register-resident 128x64 rectangular Gated DeltaProduct (r=3) recurrence kernel
//   - NoPE MQA + DeepSeek Sparse Attention (DSA) Lightning Indexer (dense fast-path <= top_k, exact sparse > top_k)
//   - True shortcut_moe_pos1 async GPU + AVX2 CPU overlap with dynamic LFU VRAM hot-expert cache
//   - Batched chunk prefill (grouped by expert ID so RAM experts are streamed once per chunk)
//   - Multi-slot state management and lossless slot snapshots
#include <cstdint>
#include <memory>
#include <vector>

#include "gguf/gguf.h"
#include "model/qwen4exp.h"

namespace vx::nemochonk {

struct EngineConfig {
  int device = 0;
  int max_slots = 4;
  int max_context = 4096;
  int prefill_chunk = 2048;
  int cpu_threads = 0;             // 0 = auto (physical cores)
  int trunk_q8 = -1;               // -1 = auto (BF16 if fits VRAM, else Q8_0), 0 = keep native, 1 = force Q8_0
  bool kv_fp32 = false;            // false = F16 KV/indexer cache, true = F32 KV/indexer cache
  uint64_t vram_margin_bytes = 256ull * 1024 * 1024;
  int64_t expert_vram_bytes = -1;  // -1 = auto (remaining VRAM - margin), 0 = disable VRAM expert cache
  int mtp_draft_k = -1;            // -1 = auto (residency-aware), 0 = off, 1..4 = explicit draft tokens
  float mtp_p_min = -1.0f;         // < 0 = auto (0.75 low-VRAM offload, 0.50 high-VRAM), 0 = off, (0..1] = explicit
};

struct EngineStats {
  uint64_t dense_vram_bytes = 0;
  uint64_t state_vram_bytes = 0;
  uint64_t expert_cache_vram_bytes = 0;
  uint64_t mtp_vram_bytes = 0;
  int expert_cache_slots = 0;
  bool trunk_quantized_q8 = false;
  bool output_on_host = false;
  bool mtp_active = false;
  uint64_t expert_hits = 0;
  uint64_t expert_misses = 0;
  uint64_t expert_admits = 0;
  uint64_t expert_streamed_jobs = 0;
  uint64_t expert_d2d_admits = 0;
  uint64_t mtp_drafted = 0;
  uint64_t mtp_accepted = 0;
  uint64_t mtp_steps = 0;
};

struct SpecVerifyBatch {
  std::vector<int32_t> drafts;        // k drafted tokens (may be empty if MTP inactive or context full)
  std::vector<float> draft_probs;     // [k] draft top-1 softmax probabilities
  std::vector<float> target_logits;   // [(1 + k) * n_vocab] target logits for [root, d0, ..., d_{k-1}]
};

struct SlotSnapshot {
  int pos = 0;
  std::vector<uint8_t> bytes;
};

class Engine {
 public:
  Engine(const gguf::ModelFiles& mf, const model::ModelBinding& mb, const EngineConfig& cfg = {});
  ~Engine();
  Engine(const Engine&) = delete;
  Engine& operator=(const Engine&) = delete;

  const model::HParams& hp() const;
  const EngineConfig& config() const;
  EngineStats stats() const;
  bool has_mtp() const;

  int open_slot();
  void close_slot(int slot);
  void reset_slot(int slot);
  int position(int slot) const;

  // Advances `slot` by 1 token and returns logits[n_vocab].
  std::vector<float> decode_one(int slot, int32_t token);

  // Fast greedy single-token decode (GPU argmax, avoids 1 MiB logits D2H copy).
  int32_t decode_one_argmax(int slot, int32_t token);

  // Lossless embedded-MTP greedy speculative decode: drafts up to k tokens using blk.{n_layer},
  // verifies [root, d0..d_{k-1}] in one batched target pass, rolls back GDP/KV state exactly,
  // and returns 1..(k+1) bit-identical greedy tokens.
  std::vector<int32_t> decode_spec_greedy(int slot, int32_t root_token, int max_draft = -1);

  // General speculative verify API for exact stochastic/grammar/logprob sampling:
  // 1) spec_draft_and_verify() drafts k tokens and runs one batched target pass returning [(1+k)*n_vocab] logits.
  // 2) Caller performs exact acceptance/rejection sampling and calls spec_commit(slot, accepted_drafts) with 0 <= accepted <= k.
  SpecVerifyBatch spec_draft_and_verify(int slot, int32_t root_token, int max_draft = -1);
  void spec_commit(int slot, int accepted_drafts);
  void spec_abort(int slot);

  // Advances `slot` by `tokens` in batched chunks; returns logits after final token if want_logits.
  std::vector<float> prefill(int slot, const std::vector<int32_t>& tokens, bool want_logits = true);

  SlotSnapshot save_slot(int slot) const;
  void load_slot(int slot, const SlotSnapshot& snap);

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

}  // namespace vx::nemochonk
