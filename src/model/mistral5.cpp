#include "model/qwen4exp.h"

#include <algorithm>
#include <cmath>
#include <format>
#include <fstream>
#include <limits>
#include <regex>
#include <set>

#include <nlohmann/json.hpp>

#include "core/error.h"
#include "core/ggml_types.h"
#include "fitq/fitq_file.h"

namespace vx::model {
namespace {

int require_int_range(const gguf::ModelFiles& mf, const std::string& key, int64_t lo, int64_t hi) {
  const auto* v = mf.kv(key);
  if (!v) fail("missing required model metadata key '{}'", key);
  if (!v->is_int()) fail("model metadata key '{}' must be an integer scalar", key);
  const int64_t val = v->as_int();
  if (val < lo || val > hi)
    fail("model metadata key '{}'={} is out of valid range [{}..{}]", key, val, lo, hi);
  return static_cast<int>(val);
}

int optional_int_range(const gguf::ModelFiles& mf, const std::string& key, int dflt, int64_t lo, int64_t hi) {
  const auto* v = mf.kv(key);
  if (!v) return dflt;
  if (!v->is_int()) fail("model metadata key '{}' must be an integer scalar", key);
  const int64_t val = v->as_int();
  if (val < lo || val > hi)
    fail("model metadata key '{}'={} is out of valid range [{}..{}]", key, val, lo, hi);
  return static_cast<int>(val);
}

bool optional_bool(const gguf::ModelFiles& mf, const std::string& key, bool dflt) {
  const auto* v = mf.kv(key);
  if (!v) return dflt;
  if (!v->is_int()) fail("model metadata key '{}' must be a boolean or integer scalar", key);
  return v->as_int() != 0;
}

double optional_pos_float(const gguf::ModelFiles& mf, const std::string& key, double dflt) {
  const auto* v = mf.kv(key);
  if (!v) return dflt;
  const double val = v->as_float();
  if (!std::isfinite(val) || val <= 0.0)
    fail("model metadata key '{}'={} must be finite and > 0", key, val);
  return val;
}

double optional_nonneg_float(const gguf::ModelFiles& mf, const std::string& key, double dflt) {
  const auto* v = mf.kv(key);
  if (!v) return dflt;
  const double val = v->as_float();
  if (!std::isfinite(val) || val < 0.0)
    fail("model metadata key '{}'={} must be finite and >= 0", key, val);
  return val;
}

double optional_finite_float(const gguf::ModelFiles& mf, const std::string& key, double dflt) {
  const auto* v = mf.kv(key);
  if (!v) return dflt;
  const double val = v->as_float();
  if (!std::isfinite(val))
    fail("model metadata key '{}'={} must be finite", key, val);
  return val;
}

std::vector<int> kv_ints_range(const gguf::ModelFiles& mf, const std::string& key, int64_t lo, int64_t hi) {
  const auto* v = mf.kv(key);
  if (!v) return {};
  if (v->type == gguf::ValueType::ARRAY) {
    if (v->ints.size() != v->count)
      fail("model metadata key '{}' must be an integer array", key);
    std::vector<int> out;
    out.reserve(v->ints.size());
    for (int64_t x : v->ints) {
      if (x < lo || x > hi)
        fail("model metadata key '{}' contains element {} outside valid range [{}..{}]", key, x, lo, hi);
      out.push_back(static_cast<int>(x));
    }
    return out;
  }
  if (v->is_int()) {
    const int64_t x = v->as_int();
    if (x < lo || x > hi)
      fail("model metadata key '{}'={} is out of valid range [{}..{}]", key, x, lo, hi);
    return {static_cast<int>(x)};
  }
  fail("model metadata key '{}' must be an integer array or integer scalar", key);
}

// Per-block tensor role sets for Mistral 5 / NemoChonk.
// Note: ".weight" is stripped from tensor names; ".bias" suffixes are preserved verbatim.
const std::set<std::string> kBlockCommon = {
    "attn_norm", "attn_wide_res_read", "attn_wide_res_write", "attn_wide_res_retention"};
const std::set<std::string> kGdp = {
    "attn_q", "attn_k", "attn_v", "attn_gate",
    "ssm_out", "ssm_alpha", "ssm_beta", "ssm_conv1d", "ssm_a", "ssm_dt.bias", "ssm_norm"};
const std::set<std::string> kDsa = {
    "attn_q", "attn_k", "attn_v", "attn_output",
    "indexer.attn_q_b", "indexer.attn_k", "indexer.proj"};
const std::set<std::string> kDsaNorms = {
    "indexer.q_norm", "indexer.q_norm.bias", "indexer.k_norm", "indexer.k_norm.bias"};
const std::set<std::string> kDenseFfn = {
    "ffn_norm", "ffn_wide_res_read", "ffn_wide_res_write", "ffn_wide_res_retention",
    "ffn_up", "ffn_down"};
const std::set<std::string> kMoeFfn = {
    "ffn_norm", "ffn_wide_res_read", "ffn_wide_res_write", "ffn_wide_res_retention",
    "ffn_shortcut_wide_res_read", "ffn_shortcut_norm",
    "ffn_gate_inp", "exp_probs_b.bias",
    "ffn_routed_down", "ffn_routed_norm", "ffn_routed_up",
    "ffn_up_exps", "ffn_down_exps",
    "ffn_up_shexp", "ffn_down_shexp"};
const std::set<std::string> kGlobal = {
    "token_embd", "output", "output_norm", "wide_res_readout"};

std::string mistral5_dense_group(const std::string& role, int layer, const std::vector<LayerKind>& kinds) {
  if (layer < 0) {
    if (role == "output" || role == "output_norm" || role == "wide_res_readout") return "output";
    return "other";
  }
  if (role.find("wide_res") != std::string::npos) return "hc";
  if (role.rfind("indexer.", 0) == 0) return "indexer";
  if (role.find("shexp") != std::string::npos) return "shared_expert";
  if (role == "ffn_gate_inp" || role == "exp_probs_b.bias") return "router";
  if (role == "ffn_up" || role == "ffn_down" || role == "ffn_norm" ||
      role == "ffn_shortcut_norm" || role == "ffn_routed_down" ||
      role == "ffn_routed_norm" || role == "ffn_routed_up") {
    return "dense_ffn";
  }
  const bool is_dsa = (layer < static_cast<int>(kinds.size()) && kinds[static_cast<size_t>(layer)] == LayerKind::QSA);
  if (role.rfind("ssm_", 0) == 0 || role == "attn_gate") return "gdn";
  if (role == "attn_output") return "attention";
  if (role == "attn_norm" || role == "attn_q" || role == "attn_k" || role == "attn_v") {
    return is_dsa ? "attention" : "gdn";
  }
  return "other";
}

}  // namespace

ModelBinding bind_mistral5_fitq(const gguf::ModelFiles& mf) {
  using json = nlohmann::json;
  const fitq::FitqFile* ff = mf.fitq();
  if (!ff) fail("mistral5: internal error: bind_mistral5_fitq called without FitqFile");

  ModelBinding mb;
  HParams& hp = mb.hp;
  hp.arch = "mistral5";
  hp.arch_kind = ArchKind::Mistral5;
  hp.ungated_experts = true;
  hp.nope = true;
  hp.hc_low_rank = 0;

  json root_cfg = json::object();
  {
    const auto cfg_p = ff->folder() / "config.json";
    std::error_code ec;
    if (std::filesystem::is_regular_file(cfg_p, ec)) {
      ff->verify_used_source_file("config.json");
      std::ifstream in(cfg_p, std::ios::binary);
      if (!in) fail("mistral5 fitq: cannot open config.json");
      root_cfg = json::parse(in);
    } else if (!ff->meta_model_json().empty()) {
      const json mm = json::parse(ff->meta_model_json());
      if (mm.contains("config") && mm["config"].is_object()) root_cfg = mm["config"];
      else root_cfg = mm;
    } else {
      fail("mistral5 fitq: missing config.json beside '{}' and no meta.model config",
           platform::path_to_utf8(ff->path()));
    }
  }
  const json& tc = (root_cfg.contains("text_config") && root_cfg["text_config"].is_object())
                       ? root_cfg["text_config"]
                       : root_cfg;

  auto j_int = [&](const json& obj, std::initializer_list<const char*> keys, int dflt, bool req = false) -> int {
    for (const char* k : keys) {
      if (obj.contains(k) && !obj[k].is_null()) {
        if (!obj[k].is_number_integer()) fail("mistral5 fitq: config key '{}' must be an integer", k);
        return obj[k].get<int>();
      }
      if (&obj != &root_cfg && root_cfg.contains(k) && !root_cfg[k].is_null()) {
        if (!root_cfg[k].is_number_integer()) fail("mistral5 fitq: config key '{}' must be an integer", k);
        return root_cfg[k].get<int>();
      }
    }
    if (req) fail("mistral5 fitq: missing required config key '{}'", *keys.begin());
    return dflt;
  };
  auto j_dbl = [&](const json& obj, std::initializer_list<const char*> keys, double dflt) -> double {
    for (const char* k : keys) {
      if (obj.contains(k) && !obj[k].is_null()) {
        if (!obj[k].is_number()) fail("mistral5 fitq: config key '{}' must be a number", k);
        return obj[k].get<double>();
      }
      if (&obj != &root_cfg && root_cfg.contains(k) && !root_cfg[k].is_null()) {
        if (!root_cfg[k].is_number()) fail("mistral5 fitq: config key '{}' must be a number", k);
        return root_cfg[k].get<double>();
      }
    }
    return dflt;
  };
  auto j_str = [&](const json& obj, const char* k, const char* dflt) -> std::string {
    if (obj.contains(k) && obj[k].is_string()) return obj[k].get<std::string>();
    if (&obj != &root_cfg && root_cfg.contains(k) && root_cfg[k].is_string()) return root_cfg[k].get<std::string>();
    return dflt;
  };

  hp.n_layer_all = j_int(tc, {"num_hidden_layers"}, 0, true);
  if (hp.n_layer_all < 1 || hp.n_layer_all > 256) {
    fail("mistral5 fitq: num_hidden_layers={} out of range [1..256]", hp.n_layer_all);
  }
  hp.n_layer_nextn = 0;
  hp.n_layer = hp.n_layer_all;
  hp.n_embd = j_int(tc, {"hidden_size"}, 0, true);
  if (hp.n_embd < 16 || (hp.n_embd % 16) != 0) {
    fail("mistral5 fitq: hidden_size={} must be >= 16 and divisible by 16", hp.n_embd);
  }
  hp.ctx_train = j_int(tc, {"max_position_embeddings"}, 131072);
  hp.n_head = j_int(tc, {"num_attention_heads"}, 16);
  hp.n_head_kv = j_int(tc, {"num_key_value_heads"}, 1);
  hp.key_length = j_int(tc, {"head_dim"}, 256);
  hp.value_length = hp.key_length;
  hp.rms_eps = j_dbl(tc, {"rms_norm_eps"}, 1e-5);
  hp.norm_eps = j_dbl(tc, {"dsa_norm_eps"}, 1e-6);

  hp.ssm_conv_kernel = j_int(tc, {"gdp_conv_kernel_size"}, 4);
  hp.ssm_dt_rank = j_int(tc, {"gdp_n_qk_heads"}, 24);
  hp.ssm_group = hp.ssm_dt_rank;
  hp.ssm_state = j_int(tc, {"gdp_qk_head_dim"}, 128);
  const int gdp_v_dim = j_int(tc, {"gdp_v_head_dim"}, 64);
  hp.ssm_inner = hp.ssm_dt_rank * gdp_v_dim;
  hp.gdp_householder = j_int(tc, {"gdp_num_householder"}, 3);
  hp.ssm_decay_min = j_dbl(tc, {"gdp_decay_lower_bound"}, 0.0);

  hp.hc_count = j_int(tc, {"wide_residual_num_streams"}, 3);
  hp.wide_res_max_forget = j_dbl(tc, {"wide_residual_max_forget"}, 0.1);
  hp.relu_sqr_clamp = j_dbl(tc, {"squared_relu_tanh_clamp_scale"}, 16.0);

  hp.indexer_heads = j_int(tc, {"dsa_n_heads"}, 4);
  hp.indexer_key_length = j_int(tc, {"dsa_head_dim"}, 128);
  hp.indexer_top_k = j_int(tc, {"dsa_topk"}, 2048);

  hp.dense_ff = j_int(tc, {"intermediate_size"}, 12288);
  hp.n_expert = j_int(tc, {"moe_num_experts", "n_routed_experts"}, 512);
  hp.n_expert_used = j_int(tc, {"moe_num_experts_per_tok", "num_experts_per_tok"}, 10);
  hp.expert_ff = j_int(tc, {"moe_intermediate_size", "moe_expert_hidden_dim"}, 4096);
  hp.shared_ff = hp.expert_ff;
  hp.moe_latent_dim = j_int(tc, {"moe_expert_latent_dim"}, hp.n_embd);
  hp.routed_scale = j_dbl(tc, {"moe_routed_scale"}, 3.16);
  hp.expert_weights_norm = true;
  hp.expert_bias_in_logits = (j_str(tc, "moe_router_bias_space", "score") == "logit");
  hp.mtp_depth = 0;

  // Vocab size from config + embedding/head tensor shape.
  hp.n_vocab = j_int(tc, {"vocab_size"}, 0);
  const auto* emb_rec = ff->find(ff->names().embedding);
  const auto* head_rec = ff->find(ff->names().head);
  if (hp.n_vocab <= 0 && emb_rec && emb_rec->shape.size() == 2) {
    hp.n_vocab = static_cast<int>(emb_rec->shape[0]);
  }
  if (hp.n_vocab <= 0) fail("mistral5 fitq: unable to determine vocab_size");
  int eff_v = hp.n_vocab;
  if (emb_rec && emb_rec->shape.size() == 2) eff_v = std::min(eff_v, static_cast<int>(emb_rec->shape[0]));
  if (head_rec && head_rec->shape.size() == 2) eff_v = std::min(eff_v, static_cast<int>(head_rec->shape[0]));
  hp.active_vocab = eff_v;

  // Parse hybrid_layer_pattern (e.g. "M-M-M*EMEMEM*...") into per-layer mixer & FFN kinds.
  mb.kinds.assign(static_cast<size_t>(hp.n_layer), LayerKind::GDN);
  mb.ffn_kinds.assign(static_cast<size_t>(hp.n_layer), FfnKind::None);
  const std::string pat = j_str(tc, "hybrid_layer_pattern", "");
  if (!pat.empty()) {
    int blk_idx = 0;
    for (size_t i = 0; i < pat.size(); ++i) {
      const char ch = pat[i];
      if (ch == 'M' || ch == '*') {
        if (blk_idx >= hp.n_layer) {
          fail("mistral5 fitq: hybrid_layer_pattern yields more than num_hidden_layers={}", hp.n_layer);
        }
        mb.kinds[static_cast<size_t>(blk_idx)] = (ch == '*') ? LayerKind::QSA : LayerKind::GDN;
        if (i + 1 < pat.size() && (pat[i + 1] == '-' || pat[i + 1] == 'E')) {
          mb.ffn_kinds[static_cast<size_t>(blk_idx)] = (pat[i + 1] == 'E') ? FfnKind::MoE : FfnKind::DenseReLU2;
          ++i;
        } else {
          mb.ffn_kinds[static_cast<size_t>(blk_idx)] = FfnKind::None;
        }
        ++blk_idx;
      } else {
        fail("mistral5 fitq: unexpected token '{}' at index {} in hybrid_layer_pattern", ch, i);
      }
    }
    if (blk_idx != hp.n_layer) {
      fail("mistral5 fitq: hybrid_layer_pattern defines {} blocks, expected {}", blk_idx, hp.n_layer);
    }
  } else if (tc.contains("layer_types") && tc["layer_types"].is_array() &&
             static_cast<int>(tc["layer_types"].size()) == hp.n_layer) {
    for (int l = 0; l < hp.n_layer; ++l) {
      const std::string lt = tc["layer_types"][static_cast<size_t>(l)].get<std::string>();
      mb.kinds[static_cast<size_t>(l)] = (lt == "full_attention") ? LayerKind::QSA : LayerKind::GDN;
      const std::string lp = ff->names().layers + std::to_string(l) + ".";
      if (ff->find(lp + "gate.weight")) mb.ffn_kinds[static_cast<size_t>(l)] = FfnKind::MoE;
      else if (ff->find(lp + "ffn.ffn.w1.weight")) mb.ffn_kinds[static_cast<size_t>(l)] = FfnKind::DenseReLU2;
      else mb.ffn_kinds[static_cast<size_t>(l)] = FfnKind::None;
    }
  }

  // Populate per-layer metadata arrays & cross-check required FITQ tensors per layer.
  hp.head_count_kv_arr.assign(static_cast<size_t>(hp.n_layer), 0);
  hp.compress_ratios.assign(static_cast<size_t>(hp.n_layer), 0);
  hp.ff_lengths.assign(static_cast<size_t>(hp.n_layer), 0);
  hp.exp_ff_lengths.assign(static_cast<size_t>(hp.n_layer), 0);
  hp.n_moe_layer = 0;
  hp.n_dense_ffn_layer = 0;
  hp.n_mixer_only_layer = 0;

  const std::string lpfx = ff->names().layers;
  const std::string epfx = ff->names().experts;
  auto req_rec = [&](const std::string& name) {
    if (!ff->find(name)) mb.missing.push_back(name);
  };
  req_rec(ff->names().embedding);
  req_rec(ff->names().head);
  req_rec("norm.weight");
  req_rec("wide_residual_readout.read_logit");

  for (int l = 0; l < hp.n_layer; ++l) {
    const std::string p = lpfx + std::to_string(l) + ".";
    req_rec(p + "attention_norm.weight");
    req_rec(p + "attention_connection.reader.read_logit");
    req_rec(p + "attention_connection.writer.write_logit");
    req_rec(p + "attention_connection.writer.discount.retention_logit");

    if (mb.kinds[static_cast<size_t>(l)] == LayerKind::QSA) {
      hp.head_count_kv_arr[static_cast<size_t>(l)] = hp.n_head_kv;
      hp.compress_ratios[static_cast<size_t>(l)] = 1;
      for (const char* s : {"attention.wq.weight", "attention.wk.weight", "attention.wv.weight",
                            "attention.wo.weight", "attention.indexer.wq_b.weight",
                            "attention.indexer.wk.weight", "attention.indexer.weights_proj.weight",
                            "attention.indexer.q_input_norm.weight", "attention.indexer.k_norm.weight"}) {
        req_rec(p + s);
      }
    } else {
      for (const char* s : {"attention.wq.weight", "attention.wk.weight", "attention.wv.weight",
                            "attention.wo_gate.weight", "attention.wo.weight",
                            "attention.w_decay.weight", "attention.w_beta.weight",
                            "attention.q_conv1d.weight", "attention.k_conv1d.weight", "attention.v_conv1d.weight",
                            "attention.decay.A_log", "attention.decay.dt_bias", "attention.o_norm.weight"}) {
        req_rec(p + s);
      }
    }

    const FfnKind fk = mb.ffn_kinds[static_cast<size_t>(l)];
    if (fk == FfnKind::DenseReLU2) {
      hp.ff_lengths[static_cast<size_t>(l)] = hp.dense_ff;
      ++hp.n_dense_ffn_layer;
      for (const char* s : {"ffn_norm.weight", "ffn_connection.reader.read_logit",
                            "ffn_connection.writer.write_logit", "ffn_connection.writer.discount.retention_logit",
                            "ffn.ffn.w1.weight", "ffn.ffn.w2.weight"}) {
        req_rec(p + s);
      }
    } else if (fk == FfnKind::MoE) {
      hp.exp_ff_lengths[static_cast<size_t>(l)] = hp.expert_ff;
      ++hp.n_moe_layer;
      for (const char* s : {"ffn_norm.weight", "ffn_connection.reader.read_logit",
                            "ffn_connection.writer.write_logit", "ffn_connection.writer.discount.retention_logit",
                            "shortcut_moe_pre_norm.weight", "shortcut_moe_reader.read_logit",
                            "gate.weight", "router_biases",
                            "routed_expert_down_proj.weight", "routed_expert_norm.weight",
                            "routed_expert_up_proj.weight",
                            "shared_experts.w1.weight", "shared_experts.w2.weight"}) {
        req_rec(p + s);
      }
      req_rec(p + epfx + ".0.gate_up");
      req_rec(p + epfx + ".0.down");
      if (hp.n_expert > 1) {
        req_rec(p + epfx + "." + std::to_string(hp.n_expert - 1) + ".gate_up");
        req_rec(p + epfx + "." + std::to_string(hp.n_expert - 1) + ".down");
      }
    } else {
      ++hp.n_mixer_only_layer;
    }
  }

  // Bind tensors & compute exact ByteSummary from FITQ payload part sizes.
  ByteSummary& b = mb.bytes;
  b.routed_expert_per_layer.assign(static_cast<size_t>(hp.n_layer), 0);
  const auto& records = ff->records();
  mb.tensors.reserve(records.size());
  for (size_t i = 0; i < records.size(); ++i) {
    const auto& rec = records[i];
    BoundTensor bt;
    bt.info = mf.tensor(rec.name);
    bt.layer = rec.layer;
    bt.role = rec.role;
    const uint64_t nb = rec.total_part_bytes;
    b.total += nb;

    const bool is_exp_sign =
        (rec.kind == fitq::StorageKind::Signs && rec.name.find("." + epfx + ".") != std::string::npos);

    if (rec.role == "vision") {
      bt.category = Category::Ignored;
    } else if (rec.role == "mtp") {
      bt.category = Category::Mtp;
      mb.has_mtp = true;
      b.mtp += nb;
    } else if (rec.role == "embedding") {
      bt.category = Category::TokenEmbd;
      b.token_embd += nb;
    } else if (rec.role == "experts" || is_exp_sign) {
      bt.category = Category::RoutedExpert;
      b.routed_expert += nb;
      if (rec.layer >= 0 && rec.layer < hp.n_layer) {
        b.routed_expert_per_layer[static_cast<size_t>(rec.layer)] += nb;
      }
      if (rec.role == "experts") {
        const std::string sub = (rec.name.size() >= 5 && rec.name.compare(rec.name.size() - 5, 5, ".down") == 0)
                                    ? "down"
                                    : "up";
        const auto* cs = fitq::code_spec(rec.code);
        const std::string tname = cs ? std::format("FITQ1_{}", cs->name)
                                     : std::string(fitq::storage_kind_name(rec.kind));
        b.routed_by_role_type[sub][tname] += nb;
      }
    } else {
      bt.category = Category::Dense;
      b.dense += nb;
      std::string grp = "other";
      if (rec.role == "head") grp = "output";
      else if (rec.role == "attn") grp = "attention";
      else if (rec.role == "linear_attn" || rec.role == "linear_gate") grp = "gdn";
      else if (rec.role == "indexer") grp = "indexer";
      else if (rec.role == "shared") grp = "shared_expert";
      else if (rec.role == "router") grp = "router";
      else if (rec.role == "mlp" || rec.role == "mixer") grp = "dense_ffn";
      else if (rec.role == "norms") grp = "dense_ffn";
      else if (rec.role == "exact_misc") {
        grp = (rec.name.find("connection") != std::string::npos || rec.name.find("readout") != std::string::npos ||
               rec.name.find("shortcut_moe_reader") != std::string::npos)
                  ? "hc"
                  : "gdn";
      } else if (rec.role == "signs") {
        grp = "other";
      }
      b.dense_by_group[grp] += nb;
    }
    mb.tensors.push_back(std::move(bt));
  }

  if (hp.n_expert > 0 && hp.n_moe_layer > 0) {
    b.expert_bytes_avg =
        static_cast<double>(b.routed_expert) / (static_cast<double>(hp.n_expert) * static_cast<double>(hp.n_moe_layer));
    uint64_t mn = std::numeric_limits<uint64_t>::max();
    uint64_t mx = 0;
    for (uint64_t lb : b.routed_expert_per_layer) {
      if (lb == 0) continue;
      mn = std::min(mn, lb);
      mx = std::max(mx, lb);
    }
    if (mn <= mx) {
      b.expert_bytes_min = mn / static_cast<uint64_t>(hp.n_expert);
      b.expert_bytes_max = mx / static_cast<uint64_t>(hp.n_expert);
    }
  }
  return mb;
}

ModelBinding bind_mistral5(const gguf::ModelFiles& mf) {
  if (mf.is_fitq()) return bind_mistral5_fitq(mf);
  ModelBinding mb;
  HParams& hp = mb.hp;
  const auto* arch = mf.kv("general.architecture");
  if (!arch) fail("no general.architecture in the model files");
  hp.arch = arch->as_string();
  if (hp.arch != "mistral5") fail("architecture {} is not Mistral 5 (mistral5)", hp.arch);
  hp.arch_kind = ArchKind::Mistral5;
  hp.ungated_experts = true;
  hp.nope = true;
  hp.hc_low_rank = 0;

  const std::string a = hp.arch + ".";
  hp.n_layer_all = require_int_range(mf, a + "block_count", 1, 256);
  hp.n_layer_nextn = 0;  // sidecar MTP is a separate GGUF
  hp.n_layer = hp.n_layer_all;
  hp.n_embd = require_int_range(mf, a + "embedding_length", 4, 65536);
  if ((hp.n_embd % 4) != 0) {
    fail("model metadata key '{}embedding_length'={} must be divisible by 4", a, hp.n_embd);
  }
  hp.ctx_train = optional_int_range(mf, a + "context_length", 131072, 1, 16777216);

  hp.n_head = require_int_range(mf, a + "attention.head_count", 1, 32);
  hp.head_count_kv_arr = kv_ints_range(mf, a + "attention.head_count_kv", 0, 1);
  if (static_cast<int>(hp.head_count_kv_arr.size()) != hp.n_layer) {
    fail("model metadata key '{}attention.head_count_kv' has {} entries, expected {}",
         a, hp.head_count_kv_arr.size(), hp.n_layer);
  }
  hp.n_head_kv = 0;
  hp.compress_ratios.assign(static_cast<size_t>(hp.n_layer), 0);
  for (int l = 0; l < hp.n_layer; ++l) {
    const int kvh = hp.head_count_kv_arr[static_cast<size_t>(l)];
    if (kvh > 0) {
      hp.n_head_kv = kvh;
      hp.compress_ratios[static_cast<size_t>(l)] = 1;  // explicit ix_ratio == 1 on Sparse MQA+DSA layers
    }
  }

  hp.key_length = require_int_range(mf, a + "attention.key_length", 256, 256);
  hp.value_length = optional_int_range(mf, a + "attention.value_length", hp.key_length, 256, 256);

  hp.ff_lengths = kv_ints_range(mf, a + "feed_forward_length", 0, 262144);
  if (hp.ff_lengths.empty()) {
    hp.ff_lengths.assign(static_cast<size_t>(hp.n_layer), 0);
  } else if (static_cast<int>(hp.ff_lengths.size()) != hp.n_layer) {
    fail("model metadata key '{}feed_forward_length' has {} entries, expected {}",
         a, hp.ff_lengths.size(), hp.n_layer);
  }
  hp.exp_ff_lengths = kv_ints_range(mf, a + "expert_feed_forward_length", 0, 262144);
  if (hp.exp_ff_lengths.empty()) {
    hp.exp_ff_lengths.assign(static_cast<size_t>(hp.n_layer), 0);
  } else if (static_cast<int>(hp.exp_ff_lengths.size()) != hp.n_layer) {
    fail("model metadata key '{}expert_feed_forward_length' has {} entries, expected {}",
         a, hp.exp_ff_lengths.size(), hp.n_layer);
  }

  hp.dense_ff = 0;
  hp.expert_ff = 0;
  hp.n_moe_layer = 0;
  hp.n_dense_ffn_layer = 0;
  hp.n_mixer_only_layer = 0;
  mb.ffn_kinds.resize(static_cast<size_t>(hp.n_layer), FfnKind::None);
  for (int l = 0; l < hp.n_layer; ++l) {
    const int dff = hp.ff_lengths[static_cast<size_t>(l)];
    const int eff = hp.exp_ff_lengths[static_cast<size_t>(l)];
    if (dff > 0 && eff > 0) {
      fail("layer {} cannot specify both feed_forward_length={} and expert_feed_forward_length={}", l, dff, eff);
    }
    if (eff > 0) {
      if (eff < 128 || (eff % 128) != 0) {
        fail("layer {}: '{}expert_feed_forward_length'={} must be >= 128 and divisible by 128", l, a, eff);
      }
      if (hp.expert_ff > 0 && eff != hp.expert_ff) {
        fail("layer {}: non-uniform '{}expert_feed_forward_length'={} (expected {})", l, a, eff, hp.expert_ff);
      }
      mb.ffn_kinds[static_cast<size_t>(l)] = FfnKind::MoE;
      hp.expert_ff = eff;
      ++hp.n_moe_layer;
    } else if (dff > 0) {
      if (dff < 32 || (dff % 32) != 0) {
        fail("layer {}: '{}feed_forward_length'={} must be >= 32 and divisible by 32", l, a, dff);
      }
      if (hp.dense_ff > 0 && dff != hp.dense_ff) {
        fail("layer {}: non-uniform '{}feed_forward_length'={} (expected {})", l, a, dff, hp.dense_ff);
      }
      mb.ffn_kinds[static_cast<size_t>(l)] = FfnKind::DenseReLU2;
      hp.dense_ff = dff;
      ++hp.n_dense_ffn_layer;
    } else {
      mb.ffn_kinds[static_cast<size_t>(l)] = FfnKind::None;
      ++hp.n_mixer_only_layer;
    }
  }

  hp.rms_eps = optional_pos_float(mf, a + "attention.layer_norm_rms_epsilon", 1e-5);
  hp.norm_eps = optional_pos_float(mf, a + "attention.layer_norm_epsilon", 1e-6);

  hp.ssm_conv_kernel = require_int_range(mf, a + "ssm.conv_kernel", 4, 4);
  hp.ssm_inner = require_int_range(mf, a + "ssm.inner_size", 64, 65536);
  hp.ssm_state = require_int_range(mf, a + "ssm.state_size", 128, 128);
  hp.ssm_dt_rank = require_int_range(mf, a + "ssm.time_step_rank", 1, 512);
  hp.ssm_group = require_int_range(mf, a + "ssm.group_count", 1, 512);
  if (hp.ssm_group != hp.ssm_dt_rank) {
    fail("model metadata key '{}ssm.group_count'={} must equal '{}ssm.time_step_rank'={}",
         a, hp.ssm_group, a, hp.ssm_dt_rank);
  }
  if (hp.ssm_inner != hp.ssm_dt_rank * 64) {
    fail("model metadata key '{}ssm.inner_size'={} must equal '{}ssm.time_step_rank' * 64 ({})",
         a, hp.ssm_inner, a, hp.ssm_dt_rank * 64);
  }
  hp.gdp_householder = optional_int_range(mf, a + "gdp.householder_count", 3, 3, 3);
  hp.ssm_decay_min = optional_finite_float(mf, a + "ssm.decay_min", 0.0);

  hp.hc_count = require_int_range(mf, a + "wide_residual.stream_count", 3, 3);
  hp.wide_res_max_forget = optional_nonneg_float(mf, a + "wide_residual.max_forget", 0.1);
  hp.relu_sqr_clamp = optional_nonneg_float(mf, a + "activation.relu_sqr_clamp", 16.0);

  hp.indexer_heads = require_int_range(mf, a + "attention.indexer.head_count", 1, 8);
  hp.indexer_key_length = require_int_range(mf, a + "attention.indexer.key_length", 128, 128);
  hp.indexer_top_k = require_int_range(mf, a + "attention.indexer.top_k", 1, 262144);

  if (hp.n_moe_layer > 0) {
    hp.n_expert = require_int_range(mf, a + "expert_count", 1, 512);
    hp.n_expert_used = require_int_range(mf, a + "expert_used_count", 1, 32);
    if (hp.n_expert_used > hp.n_expert) {
      fail("model metadata key '{}expert_used_count'={} exceeds '{}expert_count'={}",
           a, hp.n_expert_used, a, hp.n_expert);
    }
    hp.shared_ff = require_int_range(mf, a + "expert_shared_feed_forward_length", 32, 262144);
    if ((hp.shared_ff % 32) != 0) {
      fail("model metadata key '{}expert_shared_feed_forward_length'={} must be divisible by 32", a, hp.shared_ff);
    }
  } else {
    hp.n_expert = optional_int_range(mf, a + "expert_count", 0, 0, 512);
    hp.n_expert_used = optional_int_range(mf, a + "expert_used_count", 0, 0, 32);
    hp.shared_ff = optional_int_range(mf, a + "expert_shared_feed_forward_length", 0, 0, 262144);
    if (hp.shared_ff > 0 && (hp.shared_ff % 32) != 0) {
      fail("model metadata key '{}expert_shared_feed_forward_length'={} must be divisible by 32", a, hp.shared_ff);
    }
  }
  hp.routed_scale = optional_pos_float(mf, a + "expert_weights_scale", 1.0);
  hp.expert_weights_norm = optional_bool(mf, a + "expert_weights_norm", true);
  hp.moe_latent_dim = optional_int_range(mf, a + "expert_latent_length", 0, 0, 65536);
  if (hp.n_moe_layer > 0) {
    const int eff_lat = hp.moe_latent_dim > 0 ? hp.moe_latent_dim : hp.n_embd;
    if (eff_lat < 128 || (eff_lat % 128) != 0) {
      fail("model metadata key '{}expert_latent_length' (effective {}) must be >= 128 and divisible by 128",
           a, eff_lat);
    }
  }
  hp.expert_bias_in_logits = optional_bool(mf, a + "expert_bias_in_logits", false);

  hp.mtp_depth = optional_int_range(mf, a + "mtp.depth", 3, 0, 32);
  if (const auto* mv = mf.kv(a + "mtp.file")) {
    hp.mtp_file = mv->as_string();
  }

  if (const auto* tok = mf.kv("tokenizer.ggml.tokens")) {
    if (tok->type != gguf::ValueType::ARRAY || tok->count < 1 || tok->count > 4194304)
      fail("model metadata key 'tokenizer.ggml.tokens' count={} is out of valid range [1..4194304]", tok->count);
    hp.n_vocab = static_cast<int>(tok->count);
  } else if (mf.kv(a + "vocab_size")) {
    hp.n_vocab = require_int_range(mf, a + "vocab_size", 1, 4194304);
  } else {
    const auto* te = mf.tensor("token_embd.weight");
    if (!te) te = mf.tensor("token_embd");
    if (te && te->shape.size() >= 2 && te->shape[1] >= 1 && te->shape[1] <= 4194304) {
      hp.n_vocab = static_cast<int>(te->shape[1]);
    } else {
      fail("missing required vocabulary metadata ('tokenizer.ggml.tokens' or '{}vocab_size')", a);
    }
  }

  // Layer mixer kinds from metadata first, then cross-checked against tensors below.
  mb.kinds.resize(static_cast<size_t>(hp.n_layer), LayerKind::GDN);
  for (int l = 0; l < hp.n_layer; ++l) {
    mb.kinds[static_cast<size_t>(l)] =
        hp.head_count_kv_arr[static_cast<size_t>(l)] > 0 ? LayerKind::QSA : LayerKind::GDN;
  }

  // Bind every tensor to a role. Strip ".weight" only (preserve ".bias" suffixes).
  static const std::regex blk(R"(blk\.(\d+)\.(.+))");
  std::vector<std::set<std::string>> roles(static_cast<size_t>(hp.n_layer));
  std::set<std::pair<int, std::string>> seen_role;
  for (const auto* t : mf.tensors()) {
    BoundTensor bt;
    bt.info = t;
    std::string name = t->name;
    if (name.size() > 7 && name.compare(name.size() - 7, 7, ".weight") == 0) name.resize(name.size() - 7);
    std::smatch m;
    if (std::regex_match(name, m, blk)) {
      const std::string lstr = m[1].str();
      if (lstr.size() > 6) fail("invalid layer index in tensor name '{}'", t->name);
      bt.layer = std::stoi(lstr);
      bt.role = m[2].str();
      if (bt.layer >= hp.n_layer) {
        mb.has_mtp = true;
        bt.role = "mtp." + bt.role;
        bt.category = Category::Mtp;
      } else {
        roles[static_cast<size_t>(bt.layer)].insert(bt.role);
        if (!kBlockCommon.count(bt.role) && !kGdp.count(bt.role) && !kDsa.count(bt.role) &&
            !kDsaNorms.count(bt.role) && !kDenseFfn.count(bt.role) && !kMoeFfn.count(bt.role)) {
          mb.unknown.push_back(t->name);
        }
      }
    } else {
      bt.role = name;
      if (!kGlobal.count(name)) {
        if (name.find("mtp") != std::string::npos || name.find("nextn") != std::string::npos) {
          mb.has_mtp = true;
          bt.category = Category::Mtp;
        } else if (name.rfind("v.", 0) == 0 || name.rfind("mm.", 0) == 0 || name.rfind("vision.", 0) == 0) {
          bt.category = Category::Ignored;
        } else {
          mb.unknown.push_back(t->name);
        }
      }
    }
    if (bt.category != Category::Ignored) {
      if (!seen_role.emplace(bt.layer, bt.role).second)
        fail("model: duplicate tensor aliases for '{}' (layer {})", bt.role, bt.layer);
    }
    if (bt.category != Category::Mtp && bt.category != Category::Ignored) {
      if (bt.role == "ffn_up_exps" || bt.role == "ffn_down_exps") bt.category = Category::RoutedExpert;
      else if (bt.role == "token_embd") bt.category = Category::TokenEmbd;
    }
    mb.tensors.push_back(bt);
  }

  // Validate per-block tensors against mixer kind and FFN kind.
  for (int l = 0; l < hp.n_layer; ++l) {
    const auto& rl = roles[static_cast<size_t>(l)];
    const bool meta_dsa = (mb.kinds[static_cast<size_t>(l)] == LayerKind::QSA);
    const bool ten_dsa = rl.count("attn_output") > 0 || rl.count("indexer.proj") > 0;
    const bool ten_gdp = rl.count("ssm_out") > 0 || rl.count("ssm_a") > 0;
    if (ten_dsa != ten_gdp && ten_dsa != meta_dsa) {
      mb.notes.push_back(std::format("layer {}: metadata says {}, tensors say {}",
                                     l, meta_dsa ? "DSA" : "GDP", ten_dsa ? "DSA" : "GDP"));
      mb.kinds[static_cast<size_t>(l)] = ten_dsa ? LayerKind::QSA : LayerKind::GDN;
    }
    auto expect = [&](const std::set<std::string>& want) {
      for (const auto& r : want) {
        if (!rl.count(r)) mb.missing.push_back(std::format("blk.{}.{}", l, r));
      }
    };
    expect(kBlockCommon);
    if (mb.kinds[static_cast<size_t>(l)] == LayerKind::QSA) {
      expect(kDsa);
      if (!rl.count("indexer.q_norm") && !rl.count("indexer.k_norm")) {
        mb.missing.push_back(std::format("blk.{}.indexer.q_norm", l));
      }
    } else {
      expect(kGdp);
    }
    const FfnKind fk = mb.ffn_kinds[static_cast<size_t>(l)];
    if (fk == FfnKind::DenseReLU2) {
      expect(kDenseFfn);
    } else if (fk == FfnKind::MoE) {
      expect(kMoeFfn);
    } else if (rl.count("ffn_up_exps") || rl.count("ffn_down_exps") || rl.count("ffn_up") || rl.count("ffn_down")) {
      fail("layer {}: FFN weight tensors present but both '{}feed_forward_length' and '{}expert_feed_forward_length' are 0/missing",
           l, a, a);
    }
  }
  for (const auto& g : kGlobal) {
    if (!mf.tensor(g + ".weight") && !mf.tensor(g)) mb.missing.push_back(g);
  }

  auto check_global_2d_width = [&](const char* base) {
    const auto* t = mf.tensor(std::string(base) + ".weight");
    if (!t) t = mf.tensor(base);
    if (!t) return;
    if (t->shape.size() != 2 || t->shape[0] != static_cast<uint64_t>(hp.n_embd) || t->shape[1] == 0) {
      fail("model: {} shape [{}, {}] (rank {}) invalid (expected 2D [n_embd={}, >0])",
           t->name, t->shape.empty() ? 0ull : t->shape[0],
           t->shape.size() > 1 ? t->shape[1] : 0ull, t->shape.size(), hp.n_embd);
    }
    const auto rb = ggml_tensor_bytes(t->type, static_cast<uint64_t>(hp.n_embd));
    if (!rb || *rb == 0 || t->shape[1] > t->nbytes / *rb) {
      fail("model: {} byte size {} invalid for {} rows x width {} ({})",
           t->name, t->nbytes, t->shape[1], hp.n_embd, ggml_type_name(t->type));
    }
  };
  check_global_2d_width("token_embd");
  check_global_2d_width("output");
  {
    int eff_v = hp.n_vocab;
    auto clamp_rows = [&](const char* base) {
      const auto* t = mf.tensor(std::string(base) + ".weight");
      if (!t) t = mf.tensor(base);
      if (t && t->shape.size() == 2 && t->shape[1] > 0 &&
          t->shape[1] <= static_cast<uint64_t>(std::numeric_limits<int>::max())) {
        const int rows = static_cast<int>(t->shape[1]);
        eff_v = (eff_v > 0) ? std::min(eff_v, rows) : rows;
      }
    };
    clamp_rows("token_embd");
    clamp_rows("output");
    hp.active_vocab = eff_v;
  }

  // Byte summary.
  ByteSummary& b = mb.bytes;
  b.routed_expert_per_layer.assign(static_cast<size_t>(hp.n_layer), 0);
  for (const auto& bt : mb.tensors) {
    const uint64_t n = bt.info->nbytes;
    b.total += n;
    switch (bt.category) {
      case Category::RoutedExpert: {
        b.routed_expert += n;
        if (bt.layer >= 0 && bt.layer < hp.n_layer) b.routed_expert_per_layer[static_cast<size_t>(bt.layer)] += n;
        const std::string role = bt.role == "ffn_up_exps" ? "up" : "down";
        b.routed_by_role_type[role][std::string(ggml_type_name(bt.info->type))] += n;
        break;
      }
      case Category::PleTable: b.ple_table += n; break;
      case Category::TokenEmbd: b.token_embd += n; break;
      case Category::Mtp: b.mtp += n; break;
      case Category::Ignored: break;
      default:
        b.dense += n;
        b.dense_by_group[mistral5_dense_group(bt.role, bt.layer, mb.kinds)] += n;
        break;
    }
  }
  if (hp.n_expert > 0 && hp.n_moe_layer > 0) {
    b.expert_bytes_avg =
        static_cast<double>(b.routed_expert) / (static_cast<double>(hp.n_expert) * static_cast<double>(hp.n_moe_layer));
    uint64_t mn = std::numeric_limits<uint64_t>::max();
    uint64_t mx = 0;
    for (uint64_t lb : b.routed_expert_per_layer) {
      if (lb == 0) continue;
      mn = std::min(mn, lb);
      mx = std::max(mx, lb);
    }
    if (mn <= mx) {
      b.expert_bytes_min = mn / static_cast<uint64_t>(hp.n_expert);
      b.expert_bytes_max = mx / static_cast<uint64_t>(hp.n_expert);
    }
  }
  return mb;
}

}  // namespace vx::model
