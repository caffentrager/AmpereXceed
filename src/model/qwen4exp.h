#pragma once
// Model binding for Qwen3.8-Flash-Next (GGUF arch "qwen4exp"): hyperparameters from the metadata,
// the kind of every layer (GDN or QSA attention) and the role of every tensor. Byte totals per
// category feed the memory ledger (plan/ledger.h).
#include <array>
#include <cstdint>
#include <map>
#include <string>
#include <vector>

#include "gguf/gguf.h"

namespace vx::model {

struct HParams {
  std::string arch;
  int n_layer = 0, n_layer_all = 0, n_layer_nextn = 0;
  int n_embd = 0, n_vocab = 0, ctx_train = 0;
  int n_head = 0, n_head_kv = 0, key_length = 0, value_length = 0;
  int n_expert = 0, n_expert_used = 0, expert_ff = 0, shared_ff = 0;
  int ssm_conv_kernel = 0, ssm_state = 0, ssm_group = 0, ssm_dt_rank = 0, ssm_inner = 0;
  int full_attention_interval = 0;
  std::vector<int> compress_ratios;
  int hc_count = 0, hc_low_rank = 0;
  int indexer_heads = 0, indexer_key_length = 0, indexer_top_k = 0;
  std::vector<int> ple_layers;
  int ple_ngram = 0, ple_heads_per_ngram = 0, ple_dim = 0;
  int64_t ple_eos_token_id = 0, ple_image_token_id = 0;
  double rms_eps = 0, rope_base = 0;
  std::array<int, 3> mrope_section = {11, 11, 10};
  // NemoChonk (Mistral 5) architecture extensions (unused by qwen4exp)
  double norm_eps = 1e-6;
  double expert_weights_scale = 1.0;
  bool expert_weights_norm = true;
  int expert_gating_func = 1;       // 1 = softmax, 2 = sigmoid
  bool router_bias_on_logits = false;
  int moe_latent_size = 0;
  int ssm_householder_count = 1;    // 3 for NemoChonk GDP
  float ssm_decay_min = 0.0f;       // < 0 enables lower clamp on g
  float relu_clamp = 0.0f;          // 16.0f for NemoChonk clamped ReLU^2
  std::vector<int> n_head_kv_arr;   // per body layer: 0 = GDP/GDN, >0 = MQA/QSA
  std::vector<int> n_ff_arr;        // per body layer dense FFN size (0 if none)
  std::vector<int> n_ff_exp_arr;    // per body layer MoE expert FFN size (0 if none)

  bool is_nemochonk() const { return arch == "nemochonk" || arch == "mistral5"; }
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
  // dense bytes by group ("attention", "gdn", "shared_expert", "router", "hc", "indexer", "output", "ple_proj", "other")
  std::map<std::string, uint64_t> dense_by_group;
  double expert_bytes_avg = 0;  // one expert (gate + up + down) averaged over layers
  uint64_t expert_bytes_min = 0, expert_bytes_max = 0;
};

struct ModelBinding {
  HParams hp;
  std::vector<LayerKind> kinds;           // [layer]
  std::vector<BoundTensor> tensors;
  std::vector<std::string> unknown;       // names we do not recognise (bound as Dense)
  std::vector<std::string> missing;       // expected tensors not found
  std::vector<std::string> notes;         // non-fatal remarks (e.g. metadata vs tensor disagreement)
  ByteSummary bytes;
  bool has_mtp = false;
  bool has_embedded_mtp = false;          // true when blk.{hp.n_layer}.nextn.eh_proj is embedded in the GGUF
};

ModelBinding bind_qwen4exp(const gguf::ModelFiles& mf);
ModelBinding bind_nemochonk(const gguf::ModelFiles& mf);
ModelBinding bind_model(const gguf::ModelFiles& mf);

const char* layer_kind_name(LayerKind k);
const char* category_name(Category c);

}  // namespace vx::model
