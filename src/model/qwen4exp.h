#pragma once
// Model bindings for AmpereXceed architectures:
//   - Qwen3.8-Flash-Next / Qwen4 (GGUF arch "qwen4exp")
//   - Mistral 5 / NemoChonk (GGUF arch "mistral5")
// Hyperparameters from GGUF metadata, per-layer mixer/FFN kinds, and tensor roles feed the memory ledger
// (plan/ledger.h), planners, GPU engines, and serving stack.
#include <array>
#include <cstdint>
#include <map>
#include <string>
#include <vector>

#include "gguf/gguf.h"

namespace vx::model {

enum class ArchKind : uint8_t { Qwen4Exp = 0, Mistral5 = 1 };

enum class FfnKind : uint8_t { MoE = 0, DenseReLU2 = 1, None = 2 };

struct HParams {
  std::string arch;
  ArchKind arch_kind = ArchKind::Qwen4Exp;
  bool is_mistral5() const { return arch_kind == ArchKind::Mistral5; }
  int n_layer = 0, n_layer_all = 0, n_layer_nextn = 0;
  int n_moe_layer = 0, n_dense_ffn_layer = 0, n_mixer_only_layer = 0;
  int n_embd = 0, n_vocab = 0, active_vocab = 0, ctx_train = 0;
  int effective_vocab() const { return active_vocab > 0 ? active_vocab : n_vocab; }
  int n_head = 0, n_head_kv = 0, key_length = 0, value_length = 0;
  int n_expert = 0, n_expert_used = 0, expert_ff = 0, shared_ff = 0;
  int dense_ff = 0;              // Mistral 5 dense FFN intermediate size (e.g. 12288)
  int moe_latent_dim = 0;        // Mistral 5 latent MoE bottleneck dim (e.g. 768; 0 = n_embd)
  int ssm_conv_kernel = 0, ssm_state = 0, ssm_group = 0, ssm_dt_rank = 0, ssm_inner = 0;
  int gdp_householder = 1;       // Mistral 5 GDP Householder updates per token (3; 1 for Qwen4 GDN)
  int full_attention_interval = 0;
  std::vector<int> compress_ratios;
  std::vector<int> head_count_kv_arr;  // per-layer KV heads (Mistral 5: 0 = GDP, 1 = Sparse MQA)
  std::vector<int> ff_lengths;         // per-layer dense FFN dim (0 = none/MoE)
  std::vector<int> exp_ff_lengths;     // per-layer MoE expert FFN dim (0 = none/dense)
  int hc_count = 0, hc_low_rank = 0;
  double wide_res_max_forget = 0.0;    // Mistral 5 wide residual retention max_forget (0.1)
  double relu_sqr_clamp = 0.0;         // Mistral 5 clamped ReLU^2 tanh scale (16.0)
  double routed_scale = 1.0;           // Mistral 5 MoE routed weight scale (3.16)
  bool expert_weights_norm = false;    // Mistral 5 normalized sigmoid routing
  bool expert_bias_in_logits = false;  // false = score bias (Nano), true = logit bias (Flash)
  bool ungated_experts = false;        // true = 2-matrix (up+down) routed experts (Mistral 5)
  bool nope = false;                   // true = NoPE attention & DSA indexer (no RoPE)
  int indexer_heads = 0, indexer_key_length = 0, indexer_top_k = 0;
  std::vector<int> ple_layers;
  int ple_ngram = 0, ple_heads_per_ngram = 0, ple_dim = 0;
  int64_t ple_eos_token_id = 0, ple_image_token_id = 0;
  double rms_eps = 0, norm_eps = 1e-6, rope_base = 0;
  double ssm_decay_min = 0.0;          // < 0 when GDP decay lower_bound is active (Flash)
  int mtp_depth = 0;                   // Mistral 5 MTP depth (e.g. 3)
  std::string mtp_file;                // optional sidecar MTP GGUF filename from metadata
  std::array<int, 3> mrope_section = {11, 11, 10};
};

enum class LayerKind { GDN, QSA };

// Where a tensor's bytes go in the ledger.
enum class Category {
  RoutedExpert,  // ffn_{gate,up,down}_exps: cached in VRAM, the rest in RAM / SSD
  PleTable,      // per_layer_token_embd: rows gathered per token (RAM or SSD)
  TokenEmbd,     // token_embd: one row per token (host)
  Dense,         // everything else: read by the GPU every decode window (B_ne)
  Mtp,           // embedded MTP (nextn) tensors: blk.>=n_layer.* or *mtp*/*nextn*
  Ignored,       // non-text tensors (e.g. vision encoder v.* / mm.*) not loaded by the text engine
};

struct BoundTensor {
  const gguf::TensorInfo* info = nullptr;
  int layer = -1;      // -1 for global tensors
  std::string role;    // name without "blk.N." and ".weight", e.g. "ffn_gate_exps", "ssm_dt.bias"
  Category category = Category::Dense;
};

struct ByteSummary {
  uint64_t routed_expert = 0, ple_table = 0, token_embd = 0, dense = 0, mtp = 0, total = 0;
  std::vector<uint64_t> routed_expert_per_layer;  // [layer]
  // routed experts by role and type: "gate"/"up"/"down" -> type name -> bytes
  std::map<std::string, std::map<std::string, uint64_t>> routed_by_role_type;
  // dense bytes by group ("attention", "gdn", "shared_expert", "dense_ffn", "router", "hc", "indexer", "output", "ple_proj", "other")
  std::map<std::string, uint64_t> dense_by_group;
  double expert_bytes_avg = 0;  // one expert averaged over MoE layers
  uint64_t expert_bytes_min = 0, expert_bytes_max = 0;
};

struct ModelBinding {
  HParams hp;
  std::vector<LayerKind> kinds;           // [layer]: GDN (incl. Mistral 5 GDP) or QSA (incl. Mistral 5 Sparse MQA+DSA)
  std::vector<FfnKind> ffn_kinds;         // [layer]: MoE / DenseReLU2 / None
  std::vector<BoundTensor> tensors;
  std::vector<std::string> unknown;       // names we do not recognise (bound as Dense)
  std::vector<std::string> missing;       // expected tensors not found
  std::vector<std::string> notes;         // non-fatal remarks (e.g. metadata vs tensor disagreement)
  ByteSummary bytes;
  bool has_mtp = false;
  bool has_embedded_mtp = false;          // true when blk.{hp.n_layer}.nextn.eh_proj is embedded in the GGUF
};

ModelBinding bind_qwen4exp(const gguf::ModelFiles& mf);
ModelBinding bind_mistral5(const gguf::ModelFiles& mf);
ModelBinding bind_model(const gguf::ModelFiles& mf);

const char* layer_kind_name(LayerKind k);
const char* layer_kind_name(LayerKind k, ArchKind arch);
const char* ffn_kind_name(FfnKind k);
const char* category_name(Category c);

}  // namespace vx::model
