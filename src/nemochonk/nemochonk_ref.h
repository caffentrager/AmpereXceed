#pragma once
// Exact FP32 CPU reference implementation for Mistral 5 Nano (GGUF arch "nemochonk"):
//   - Static 3-stream Wide Residual (hc_*_read / hc_*_mix / hc_*_write / hc_head_read)
//   - Gated DeltaProduct r=3 (rectangular 128x64 state, mathematically bit-identical to
//     llama.cpp's 0-padded 128x128 state; scale = 1/sqrt(ssm_state), gate-before-RMSNorm)
//   - NoPE MQA + DeepSeek Sparse Attention (DSA) Lightning Indexer (per-token top-k)
//   - Dense FFN (clamped ReLU^2, limit = 16)
//   - Latent Shortcut MoE (shortcut captured pre-attention, sigmoid + score/logit bias router,
//     top-K unbiased normalized * scale, 2-matrix clamped ReLU^2 latent experts + shared expert)
//
// Also provides a deterministic synthetic NemoChonk GGUF v3 generator for offline unit tests.
#include <cstdint>
#include <filesystem>
#include <memory>
#include <vector>

#include "gguf/gguf.h"
#include "model/qwen4exp.h"

namespace vx::nemochonk {

struct LayerTrace {
  int layer = 0;
  float attn_in_l2 = 0.0f;
  float attn_out_l2 = 0.0f;
  float ffn_out_l2 = 0.0f;
  float streams_l2 = 0.0f;
  std::vector<int32_t> topk_ids;
  std::vector<float> topk_weights;
};

struct StepTrace {
  std::vector<LayerTrace> layers;
  float head_in_l2 = 0.0f;
  float logits_l2 = 0.0f;
};

class RefModel {
 public:
  RefModel(const gguf::ModelFiles& mf, const model::ModelBinding& mb, int n_threads = 0);
  ~RefModel();
  RefModel(const RefModel&) = delete;
  RefModel& operator=(const RefModel&) = delete;

  void reset();
  int position() const;
  const model::HParams& hp() const;

  // Advances the sequence by one token and returns logits[n_vocab].
  std::vector<float> step(int32_t token, StepTrace* trace = nullptr);

  // Advances the sequence by a sequence of tokens; returns logits after the final token if want_logits.
  std::vector<float> step_tokens(const std::vector<int32_t>& tokens, bool want_logits = true);

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

// Writes a compact, deterministic, complete NemoChonk GGUF v3 file covering every layer variant:
//   - Layer 0: GDP (r=3, 128x64) + Dense FFN
//   - Layer 1: GDP (r=3, 128x64) + Attention-only (no FFN)
//   - Layer 2: NoPE MQA + DSA Lightning Indexer (top_k = indexer_top_k) + Latent Shortcut MoE
//   - Layer 3: Embedded MTP (nextn_predict_layers = 1, ignored by trunk)
// Plus a full tekken-num3 byte-level BPE tokenizer and Mistral chat template.
void write_synthetic_nemochonk_gguf(const std::filesystem::path& path,
                                    uint64_t seed = 42,
                                    bool use_mxfp4_experts = true,
                                    int indexer_top_k = 4,
                                    const char* arch = "nemochonk");

}  // namespace vx::nemochonk
