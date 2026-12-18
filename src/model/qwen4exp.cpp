#include "model/qwen4exp.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <regex>
#include <set>

#include "core/error.h"
#include "core/ggml_types.h"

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

double optional_pos_float(const gguf::ModelFiles& mf, const std::string& key, double dflt) {
  const auto* v = mf.kv(key);
  if (!v) return dflt;
  const double val = v->as_float();
  if (!std::isfinite(val) || val <= 0.0)
    fail("model metadata key '{}'={} must be finite and > 0", key, val);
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

// Per-layer roles every layer has, and the ones only GDN or only QSA layers have.
// Supports both legacy split GGUF tensors (hc_*_down + hc_*_inject, attn_qkv + attn_gate, ssm_beta + ssm_alpha)
// and merged Qwen4 GGUF tensors (hc_*_down_inject, attn_qkv_gate, ssm_beta_alpha).
const std::set<std::string> kCommon = {
    "ffn_gate_exps", "ffn_up_exps", "ffn_down_exps", "ffn_gate_shexp", "ffn_up_shexp", "ffn_down_shexp",
    "ffn_gate_inp", "ffn_gate_inp_shexp", "hc_attn_up", "hc_attn_norm", "hc_ffn_up", "hc_ffn_norm"};
const std::set<std::string> kCommonOptional = {
    "hc_attn_down", "hc_attn_inject", "hc_attn_down_inject",
    "hc_ffn_down", "hc_ffn_inject", "hc_ffn_down_inject"};
const std::set<std::string> kGdn = {"ssm_a", "ssm_conv1d", "ssm_dt.bias", "ssm_norm", "ssm_out"};
const std::set<std::string> kGdnOptional = {
    "attn_qkv", "attn_gate", "attn_qkv_gate", "ssm_beta", "ssm_alpha", "ssm_beta_alpha"};
const std::set<std::string> kQsa = {"attn_q", "attn_k", "attn_v", "attn_q_norm", "attn_k_norm", "attn_output",
                                    "indexer.q_proj", "indexer.k_proj", "indexer.q_norm", "indexer.k_norm"};
const std::set<std::string> kPle = {"ple_conv1d", "ple_key", "ple_value", "ple_norm_conv", "ple_norm_key", "ple_norm_query"};
const std::set<std::string> kGlobal = {"token_embd", "per_layer_token_embd", "output", "output_hc_down",
                                       "output_hc_up", "output_hc_norm"};

std::string dense_group(const std::string& role, int layer) {
  if (layer < 0) return role == "output" || role.rfind("output_hc", 0) == 0 ? "output" : "other";
  if (role.find("shexp") != std::string::npos) return "shared_expert";
  if (role == "ffn_gate_inp") return "router";
  if (role.rfind("hc_", 0) == 0) return "hc";
  if (role.rfind("indexer.", 0) == 0) return "indexer";
  if (role.rfind("ple_", 0) == 0) return "ple_proj";
  if (kGdn.count(role) || kGdnOptional.count(role)) return "gdn";
  if (kQsa.count(role)) return "attention";
  return "other";
}

}  // namespace

const char* layer_kind_name(LayerKind k) { return k == LayerKind::GDN ? "GDN" : "QSA"; }

const char* category_name(Category c) {
  switch (c) {
    case Category::RoutedExpert: return "routed_expert";
    case Category::PleTable: return "ple_table";
    case Category::TokenEmbd: return "token_embd";
    case Category::Mtp: return "mtp";
    case Category::Ignored: return "ignored";
    default: return "dense";
  }
}

ModelBinding bind_nemochonk(const gguf::ModelFiles& mf) {
  ModelBinding mb;
  HParams& hp = mb.hp;
  const auto* arch = mf.kv("general.architecture");
  if (!arch) fail("no general.architecture in the model files");
  hp.arch = arch->as_string();
  if (hp.arch != "nemochonk" && hp.arch != "mistral5")
    fail("architecture {} is not NemoChonk (nemochonk/mistral5)", hp.arch);
  const std::string a = hp.arch + ".";

  hp.n_layer_all = require_int_range(mf, a + "block_count", 1, 256);
  hp.n_layer_nextn = optional_int_range(mf, a + "nextn_predict_layers", 0, 0, 16);
  if (hp.n_layer_nextn >= hp.n_layer_all)
    fail("model metadata key '{}nextn_predict_layers'={} must be < '{}block_count'={}",
         a, hp.n_layer_nextn, a, hp.n_layer_all);
  hp.n_layer = hp.n_layer_all - hp.n_layer_nextn;
  hp.n_embd = require_int_range(mf, a + "embedding_length", 1, 65536);
  hp.ctx_train = optional_int_range(mf, a + "context_length", 8192, 1, 16777216);
  hp.n_head = require_int_range(mf, a + "attention.head_count", 1, 512);
  hp.key_length = require_int_range(mf, a + "attention.key_length", 4, 4096);
  hp.value_length = require_int_range(mf, a + "attention.value_length", 1, 4096);
  if (hp.key_length != hp.value_length)
    fail("nemochonk requires key_length ({}) == value_length ({})", hp.key_length, hp.value_length);

  auto expand_arr = [&](const std::string& key, int64_t lo, int64_t hi) -> std::vector<int> {
    std::vector<int> arr = kv_ints_range(mf, key, lo, hi);
    if (arr.empty()) fail("missing required nemochonk array key '{}'", key);
    if (arr.size() == 1) arr.assign(static_cast<size_t>(hp.n_layer_all), arr[0]);
    if (static_cast<int>(arr.size()) != hp.n_layer_all && static_cast<int>(arr.size()) != hp.n_layer)
      fail("nemochonk key '{}' has {} entries, expected {} or {}", key, arr.size(), hp.n_layer, hp.n_layer_all);
    arr.resize(static_cast<size_t>(hp.n_layer));
    return arr;
  };
  hp.n_head_kv_arr = expand_arr(a + "attention.head_count_kv", 0, 512);
  hp.n_ff_arr = expand_arr(a + "feed_forward_length", 0, 262144);
  hp.n_ff_exp_arr = expand_arr(a + "expert_feed_forward_length", 0, 65536);

  hp.n_head_kv = 0;
  for (int kv : hp.n_head_kv_arr) {
    if (kv > 0) {
      if (hp.n_head_kv == 0) hp.n_head_kv = kv;
      else if (kv != hp.n_head_kv)
        fail("nemochonk requires uniform non-zero attention.head_count_kv across MQA layers ({} vs {})", hp.n_head_kv, kv);
    }
  }
  if (hp.n_head_kv == 0) hp.n_head_kv = 1;
  if (hp.n_head < hp.n_head_kv || (hp.n_head % hp.n_head_kv) != 0) {
    fail("nemochonk requires head_count ({}) to be a positive multiple of head_count_kv ({})", hp.n_head, hp.n_head_kv);
  }
  for (int l = 0; l < hp.n_layer; ++l) {
    if (hp.n_ff_arr[static_cast<size_t>(l)] > 0 && hp.n_ff_exp_arr[static_cast<size_t>(l)] > 0) {
      fail("nemochonk layer {} cannot have both dense FFN ({}) and MoE ({})",
           l, hp.n_ff_arr[static_cast<size_t>(l)], hp.n_ff_exp_arr[static_cast<size_t>(l)]);
    }
  }
  hp.expert_ff = 0;
  for (int ef : hp.n_ff_exp_arr) {
    if (ef > 0) {
      hp.expert_ff = ef;
      break;
    }
  }
  hp.shared_ff = hp.expert_ff;
  hp.n_expert = require_int_range(mf, a + "expert_count", 1, 1024);
  hp.n_expert_used = require_int_range(mf, a + "expert_used_count", 1, 32);
  if (hp.n_expert_used > hp.n_expert)
    fail("nemochonk expert_used_count={} exceeds expert_count={}", hp.n_expert_used, hp.n_expert);
  hp.moe_latent_size = require_int_range(mf, a + "moe_latent_size", 1, 16384);
  hp.expert_gating_func = optional_int_range(mf, a + "expert_gating_func", 2, 1, 8);
  if (hp.expert_gating_func != 2) {
    fail("nemochonk only supports sigmoid router gating (expert_gating_func == 2, got {})", hp.expert_gating_func);
  }
  if (const auto* v = mf.kv(a + "expert_weights_scale")) hp.expert_weights_scale = v->as_float();
  if (const auto* v = mf.kv(a + "expert_weights_norm")) hp.expert_weights_norm = (v->as_int() != 0);
  if (const auto* v = mf.kv(a + "router_bias_space")) {
    const std::string& bs = v->as_string();
    if (bs != "score" && bs != "logit") fail("unsupported nemochonk router_bias_space '{}'", bs);
    hp.router_bias_on_logits = (bs == "logit");
  }

  hp.ssm_conv_kernel = require_int_range(mf, a + "ssm.conv_kernel", 1, 64);
  hp.ssm_state = require_int_range(mf, a + "ssm.state_size", 1, 4096);
  hp.ssm_group = require_int_range(mf, a + "ssm.group_count", 1, 512);
  hp.ssm_dt_rank = require_int_range(mf, a + "ssm.time_step_rank", 1, 512);
  hp.ssm_inner = require_int_range(mf, a + "ssm.inner_size", 1, 65536);
  hp.ssm_householder_count = 3;
  hp.relu_clamp = 16.0f;
  if (const auto* v = mf.kv(a + "ssm.decay_min")) hp.ssm_decay_min = static_cast<float>(v->as_float());

  hp.hc_count = require_int_range(mf, a + "hyper_connection.count", 1, 16);
  hp.hc_low_rank = 0;
  hp.indexer_heads = require_int_range(mf, a + "attention.indexer.head_count", 1, 512);
  hp.indexer_key_length = require_int_range(mf, a + "attention.indexer.key_length", 1, 4096);
  hp.indexer_top_k = require_int_range(mf, a + "attention.indexer.top_k", 1, 262144);
  hp.rms_eps = optional_pos_float(mf, a + "attention.layer_norm_rms_epsilon", 1e-5);
  hp.norm_eps = optional_pos_float(mf, a + "attention.layer_norm_epsilon", 1e-6);
  hp.rope_base = optional_pos_float(mf, a + "rope.freq_base", 10000.0);

  if (const auto* tok = mf.kv("tokenizer.ggml.tokens")) {
    hp.n_vocab = static_cast<int>(tok->count);
  } else if (mf.kv(a + "vocab_size")) {
    hp.n_vocab = require_int_range(mf, a + "vocab_size", 1, 4194304);
  } else {
    const auto* te = mf.tensor("token_embd.weight");
    if (!te) te = mf.tensor("token_embd");
    if (te && te->shape.size() >= 2) hp.n_vocab = static_cast<int>(te->shape[1]);
    else fail("missing required vocabulary metadata for nemochonk");
  }

  static const std::set<std::string> kNcGlobal = {"token_embd", "output", "output_norm", "hc_head_read"};
  static const std::set<std::string> kNcKnown = {
      "attn_norm", "hc_attn_read", "hc_attn_write", "hc_attn_mix",
      "attn_q", "attn_k", "attn_v", "attn_output", "attn_gate",
      "ssm_conv1d", "ssm_alpha", "ssm_beta", "ssm_a", "ssm_dt.bias", "ssm_norm",
      "indexer.q_norm", "indexer.q_norm.bias", "indexer.k_norm", "indexer.k_norm.bias",
      "indexer.attn_q_b", "indexer.attn_k", "indexer.proj",
      "ffn_norm", "hc_ffn_read", "hc_ffn_write", "hc_ffn_mix",
      "ffn_up", "ffn_down",
      "hc_moe_read", "ffn_pre_exp_norm", "ffn_gate_inp", "exp_probs_b.bias",
      "ffn_latent_down", "ffn_latent_up", "ffn_routed_norm",
      "ffn_up_exps", "ffn_down_exps", "ffn_up_shexp", "ffn_down_shexp"};

  static const std::regex blk(R"(blk\.(\d+)\.(.+))");
  std::vector<std::set<std::string>> roles(static_cast<size_t>(hp.n_layer));
  for (const auto* t : mf.tensors()) {
    BoundTensor bt;
    bt.info = t;
    std::string name = t->name;
    if (name.size() > 7 && name.compare(name.size() - 7, 7, ".weight") == 0) name.resize(name.size() - 7);
    std::smatch m;
    if (std::regex_match(name, m, blk)) {
      bt.layer = std::stoi(m[1].str());
      bt.role = m[2].str();
      if (bt.layer >= hp.n_layer) {
        mb.has_mtp = true;
        if (bt.layer == hp.n_layer && bt.role == "nextn.eh_proj") mb.has_embedded_mtp = true;
        bt.role = "mtp." + bt.role;
        bt.category = Category::Mtp;
      } else {
        roles[static_cast<size_t>(bt.layer)].insert(bt.role);
        if (!kNcKnown.count(bt.role)) mb.unknown.push_back(t->name);
      }
    } else {
      bt.role = name;
      if (!kNcGlobal.count(name)) {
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
    if (bt.category != Category::Mtp && bt.category != Category::Ignored) {
      if (bt.role == "ffn_up_exps" || bt.role == "ffn_down_exps") bt.category = Category::RoutedExpert;
      else if (bt.role == "token_embd") bt.category = Category::TokenEmbd;
    }
    mb.tensors.push_back(bt);
  }

  mb.kinds.resize(static_cast<size_t>(hp.n_layer), LayerKind::GDN);
  int n_moe_layers = 0;
  for (int l = 0; l < hp.n_layer; ++l) {
    const bool is_mqa = hp.n_head_kv_arr[static_cast<size_t>(l)] > 0;
    mb.kinds[static_cast<size_t>(l)] = is_mqa ? LayerKind::QSA : LayerKind::GDN;
    auto req = [&](const char* r) {
      if (!roles[static_cast<size_t>(l)].count(r)) mb.missing.push_back(std::format("blk.{}.{}", l, r));
    };
    req("attn_norm");
    req("hc_attn_read");
    req("hc_attn_write");
    req("hc_attn_mix");
    req("attn_q");
    req("attn_k");
    req("attn_v");
    req("attn_output");
    if (is_mqa) {
      req("indexer.q_norm");
      req("indexer.q_norm.bias");
      req("indexer.k_norm");
      req("indexer.k_norm.bias");
      req("indexer.attn_q_b");
      req("indexer.attn_k");
      req("indexer.proj");
    } else {
      req("attn_gate");
      req("ssm_conv1d");
      req("ssm_alpha");
      req("ssm_beta");
      req("ssm_a");
      req("ssm_dt.bias");
      req("ssm_norm");
    }
    if (hp.n_ff_arr[static_cast<size_t>(l)] > 0) {
      req("ffn_norm");
      req("hc_ffn_read");
      req("hc_ffn_write");
      req("hc_ffn_mix");
      req("ffn_up");
      req("ffn_down");
    } else if (hp.n_ff_exp_arr[static_cast<size_t>(l)] > 0) {
      ++n_moe_layers;
      req("ffn_norm");
      req("hc_ffn_read");
      req("hc_ffn_write");
      req("hc_ffn_mix");
      req("hc_moe_read");
      req("ffn_pre_exp_norm");
      req("ffn_gate_inp");
      req("exp_probs_b.bias");
      req("ffn_latent_down");
      req("ffn_latent_up");
      req("ffn_routed_norm");
      req("ffn_up_exps");
      req("ffn_down_exps");
      req("ffn_up_shexp");
      req("ffn_down_shexp");
    }
  }
  for (const auto& g : kNcGlobal) {
    if (!mf.tensor(g + ".weight") && !mf.tensor(g)) mb.missing.push_back(g);
  }

  // Validate critical tensor shapes to prevent out-of-bounds reads/writes on malformed GGUFs
  if (mb.missing.empty()) {
    auto find_t = [&](const std::string& base) -> const gguf::TensorInfo* {
      if (const auto* t = mf.tensor(base + ".weight")) return t;
      return mf.tensor(base);
    };
    auto nelem = [](const gguf::TensorInfo* t) -> uint64_t {
      uint64_t n = 1;
      for (uint64_t d : t->shape) n *= d;
      return n;
    };
    auto expect_2d = [&](const std::string& base, int64_t d0, int64_t d1) {
      const auto* t = find_t(base);
      if (!t || t->shape.size() < 2 || static_cast<int64_t>(t->shape[0]) != d0 || static_cast<int64_t>(t->shape[1]) != d1) {
        fail("nemochonk tensor '{}' shape mismatch: expected [{}, {}]", base, d0, d1);
      }
    };
    auto expect_3d = [&](const std::string& base, int64_t d0, int64_t d1, int64_t d2) {
      const auto* t = find_t(base);
      if (!t || t->shape.size() < 3 || static_cast<int64_t>(t->shape[0]) != d0 ||
          static_cast<int64_t>(t->shape[1]) != d1 || static_cast<int64_t>(t->shape[2]) != d2) {
        fail("nemochonk tensor '{}' shape mismatch: expected [{}, {}, {}]", base, d0, d1, d2);
      }
    };
    auto expect_nelem = [&](const std::string& base, uint64_t want) {
      const auto* t = find_t(base);
      if (!t || nelem(t) != want) fail("nemochonk tensor '{}' element count mismatch: expected {}", base, want);
    };
    if (hp.ssm_inner % hp.ssm_group != 0) {
      fail("nemochonk ssm.inner_size ({}) must be divisible by ssm.group_count ({})", hp.ssm_inner, hp.ssm_group);
    }
    const int64_t H = hp.n_embd;
    const int64_t S = hp.hc_count;
    const int64_t ssm_vd = hp.ssm_inner / hp.ssm_group;
    const int64_t q_dim = static_cast<int64_t>(hp.ssm_group) * hp.ssm_state;
    const int64_t k_dim = q_dim * hp.ssm_householder_count;
    const int64_t v_dim = static_cast<int64_t>(hp.ssm_group) * ssm_vd * hp.ssm_householder_count;
    const int64_t channels = q_dim + k_dim + v_dim;

    expect_2d("token_embd", H, hp.n_vocab);
    expect_2d("output", H, hp.n_vocab);
    expect_nelem("output_norm", static_cast<uint64_t>(H));
    expect_nelem("hc_head_read", static_cast<uint64_t>(S));

    for (int l = 0; l < hp.n_layer; ++l) {
      const std::string p = "blk." + std::to_string(l) + ".";
      const bool is_mqa = hp.n_head_kv_arr[static_cast<size_t>(l)] > 0;
      expect_nelem(p + "attn_norm", static_cast<uint64_t>(H));
      expect_nelem(p + "hc_attn_read", static_cast<uint64_t>(S));
      expect_nelem(p + "hc_attn_write", static_cast<uint64_t>(S));
      expect_nelem(p + "hc_attn_mix", static_cast<uint64_t>(S * S));
      if (!is_mqa) {
        expect_2d(p + "attn_q", H, q_dim);
        expect_2d(p + "attn_k", H, k_dim);
        expect_2d(p + "attn_v", H, v_dim);
        expect_2d(p + "attn_output", hp.ssm_inner, H);
        expect_2d(p + "attn_gate", H, hp.ssm_inner);
        expect_nelem(p + "ssm_conv1d", static_cast<uint64_t>(hp.ssm_conv_kernel) * static_cast<uint64_t>(channels));
        expect_2d(p + "ssm_alpha", H, hp.ssm_group);
        expect_2d(p + "ssm_beta", H, static_cast<int64_t>(hp.ssm_group) * hp.ssm_householder_count);
        expect_nelem(p + "ssm_a", static_cast<uint64_t>(hp.ssm_group));
        expect_nelem(p + "ssm_dt.bias", static_cast<uint64_t>(hp.ssm_group));
        expect_nelem(p + "ssm_norm", static_cast<uint64_t>(hp.ssm_inner));
      } else {
        const int64_t mq_dim = static_cast<int64_t>(hp.n_head) * hp.key_length;
        const int64_t mkv_dim = static_cast<int64_t>(hp.n_head_kv) * hp.key_length;
        expect_2d(p + "attn_q", H, mq_dim);
        expect_2d(p + "attn_k", H, mkv_dim);
        expect_2d(p + "attn_v", H, mkv_dim);
        expect_2d(p + "attn_output", mq_dim, H);
        expect_nelem(p + "indexer.q_norm", static_cast<uint64_t>(H));
        expect_nelem(p + "indexer.q_norm.bias", static_cast<uint64_t>(H));
        expect_nelem(p + "indexer.k_norm", static_cast<uint64_t>(hp.indexer_key_length));
        expect_nelem(p + "indexer.k_norm.bias", static_cast<uint64_t>(hp.indexer_key_length));
        expect_2d(p + "indexer.attn_q_b", H, static_cast<int64_t>(hp.indexer_heads) * hp.indexer_key_length);
        expect_2d(p + "indexer.attn_k", H, hp.indexer_key_length);
        expect_2d(p + "indexer.proj", H, hp.indexer_heads);
      }
      if (hp.n_ff_arr[static_cast<size_t>(l)] > 0) {
        const int64_t ff = hp.n_ff_arr[static_cast<size_t>(l)];
        expect_2d(p + "ffn_up", H, ff);
        expect_2d(p + "ffn_down", ff, H);
      } else if (hp.n_ff_exp_arr[static_cast<size_t>(l)] > 0) {
        const int64_t eff = hp.n_ff_exp_arr[static_cast<size_t>(l)];
        const int64_t D = hp.moe_latent_size;
        expect_nelem(p + "hc_moe_read", static_cast<uint64_t>(S));
        expect_nelem(p + "ffn_pre_exp_norm", static_cast<uint64_t>(H));
        expect_2d(p + "ffn_gate_inp", H, hp.n_expert);
        expect_nelem(p + "exp_probs_b.bias", static_cast<uint64_t>(hp.n_expert));
        expect_2d(p + "ffn_latent_down", H, D);
        expect_2d(p + "ffn_latent_up", D, H);
        expect_nelem(p + "ffn_routed_norm", static_cast<uint64_t>(D));
        expect_3d(p + "ffn_up_exps", D, eff, hp.n_expert);
        expect_3d(p + "ffn_down_exps", eff, D, hp.n_expert);
        const auto* up_sh = find_t(p + "ffn_up_shexp");
        if (!up_sh || up_sh->shape.size() < 2 || static_cast<int64_t>(up_sh->shape[0]) != H) {
          fail("nemochonk tensor '{}ffn_up_shexp' shape mismatch", p);
        }
        expect_2d(p + "ffn_down_shexp", static_cast<int64_t>(up_sh->shape[1]), H);
      }
    }
  }

  ByteSummary& b = mb.bytes;
  b.routed_expert_per_layer.assign(static_cast<size_t>(hp.n_layer), 0);
  auto nc_dense_group = [&](const std::string& role, int layer) -> std::string {
    if (layer < 0) return (role == "output" || role == "output_norm" || role == "hc_head_read") ? "output" : "other";
    if (role.find("shexp") != std::string::npos || role == "ffn_up" || role == "ffn_down") return "shared_expert";
    if (role == "ffn_gate_inp" || role == "exp_probs_b.bias" || role.find("latent") != std::string::npos || role == "ffn_routed_norm") return "router";
    if (role.rfind("hc_", 0) == 0) return "hc";
    if (role.rfind("indexer.", 0) == 0) return "indexer";
    if (role.rfind("ssm_", 0) == 0 || role == "attn_gate") return "gdn";
    if (role.rfind("attn_", 0) == 0) return mb.kinds[static_cast<size_t>(layer)] == LayerKind::GDN ? "gdn" : "attention";
    return "other";
  };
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
      case Category::TokenEmbd: b.token_embd += n; break;
      case Category::Mtp: b.mtp += n; break;
      case Category::Ignored: break;
      default:
        b.dense += n;
        b.dense_by_group[nc_dense_group(bt.role, bt.layer)] += n;
        break;
    }
  }
  if (hp.n_expert > 0 && n_moe_layers > 0) {
    b.expert_bytes_avg = static_cast<double>(b.routed_expert) / (static_cast<double>(hp.n_expert) * n_moe_layers);
    uint64_t mn = std::numeric_limits<uint64_t>::max(), mx = 0;
    for (uint64_t x : b.routed_expert_per_layer) {
      if (x > 0) {
        mn = std::min(mn, x);
        mx = std::max(mx, x);
      }
    }
    b.expert_bytes_min = (mn == std::numeric_limits<uint64_t>::max()) ? 0 : (mn / hp.n_expert);
    b.expert_bytes_max = mx / hp.n_expert;
  }
  return mb;
}

ModelBinding bind_model(const gguf::ModelFiles& mf) {
  const auto* arch = mf.kv("general.architecture");
  if (arch && (arch->as_string() == "nemochonk" || arch->as_string() == "mistral5")) return bind_nemochonk(mf);
  return bind_qwen4exp(mf);
}

ModelBinding bind_qwen4exp(const gguf::ModelFiles& mf) {
  ModelBinding mb;
  HParams& hp = mb.hp;
  const auto* arch = mf.kv("general.architecture");
  if (!arch) fail("no general.architecture in the model files");
  hp.arch = arch->as_string();
  if (hp.arch == "nemochonk" || hp.arch == "mistral5") return bind_nemochonk(mf);
  if (hp.arch != "qwen4exp") fail("architecture {} is not Qwen3.8-Flash-Next / Qwen4 (qwen4exp) or NemoChonk (nemochonk/mistral5)", hp.arch);
  const std::string a = hp.arch + ".";
  hp.n_layer_all = require_int_range(mf, a + "block_count", 1, 256);
  hp.n_layer_nextn = optional_int_range(mf, a + "nextn_predict_layers", 0, 0, 16);
  if (hp.n_layer_nextn >= hp.n_layer_all)
    fail("model metadata key '{}nextn_predict_layers'={} must be < '{}block_count'={}",
         a, hp.n_layer_nextn, a, hp.n_layer_all);
  hp.n_layer = hp.n_layer_all - hp.n_layer_nextn;
  hp.n_embd = require_int_range(mf, a + "embedding_length", 1, 65536);
  hp.ctx_train = optional_int_range(mf, a + "context_length", 8192, 1, 16777216);
  (void)optional_int_range(mf, a + "feed_forward_length", 0, 1, 262144);
  hp.n_head = require_int_range(mf, a + "attention.head_count", 1, 512);
  hp.n_head_kv = require_int_range(mf, a + "attention.head_count_kv", 1, 512);
  if ((hp.n_head % hp.n_head_kv) != 0)
    fail("model metadata key '{}attention.head_count'={} must be divisible by '{}attention.head_count_kv'={}",
         a, hp.n_head, a, hp.n_head_kv);
  hp.key_length = require_int_range(mf, a + "attention.key_length", 4, 4096);
  if ((hp.key_length % 2) != 0)
    fail("model metadata key '{}attention.key_length'={} must be even", a, hp.key_length);
  hp.value_length = require_int_range(mf, a + "attention.value_length", 1, 4096);
  const int rope_dims = optional_int_range(mf, a + "rope.dimension_count", hp.key_length / 4, 2, hp.key_length);
  if (rope_dims < 2 || (rope_dims % 2) != 0)
    fail("resolved rotary dimension {} (from '{}rope.dimension_count' / '{}attention.key_length') must be an even integer >= 2",
         rope_dims, a, a);
  hp.n_expert = require_int_range(mf, a + "expert_count", 1, 512);
  hp.n_expert_used = require_int_range(mf, a + "expert_used_count", 1, 16);
  if (hp.n_expert_used > hp.n_expert)
    fail("model metadata key '{}expert_used_count'={} exceeds '{}expert_count'={}",
         a, hp.n_expert_used, a, hp.n_expert);
  hp.expert_ff = require_int_range(mf, a + "expert_feed_forward_length", 1, 65536);
  hp.shared_ff = require_int_range(mf, a + "expert_shared_feed_forward_length", 1, 65536);
  hp.ssm_conv_kernel = require_int_range(mf, a + "ssm.conv_kernel", 1, 64);
  hp.ssm_state = require_int_range(mf, a + "ssm.state_size", 1, 4096);
  hp.ssm_group = require_int_range(mf, a + "ssm.group_count", 1, 512);
  hp.ssm_dt_rank = require_int_range(mf, a + "ssm.time_step_rank", 1, 512);
  if ((hp.ssm_dt_rank % hp.ssm_group) != 0)
    fail("model metadata key '{}ssm.time_step_rank'={} must be divisible by '{}ssm.group_count'={}",
         a, hp.ssm_dt_rank, a, hp.ssm_group);
  hp.ssm_inner = require_int_range(mf, a + "ssm.inner_size", 1, 65536);
  if ((hp.ssm_inner % hp.ssm_dt_rank) != 0)
    fail("model metadata key '{}ssm.inner_size'={} must be divisible by '{}ssm.time_step_rank'={}",
         a, hp.ssm_inner, a, hp.ssm_dt_rank);
  hp.full_attention_interval = optional_int_range(mf, a + "full_attention_interval", 4, 1, 256);
  hp.hc_count = require_int_range(mf, a + "hyper_connection.count", 1, 16);
  hp.hc_low_rank = require_int_range(mf, a + "hyper_connection.low_rank", 1, 16384);
  hp.indexer_heads = require_int_range(mf, a + "attention.indexer.head_count", 1, 512);
  hp.indexer_key_length = require_int_range(mf, a + "attention.indexer.key_length", 1, 4096);
  hp.indexer_top_k = require_int_range(mf, a + "attention.indexer.top_k", 1, 262144);
  hp.compress_ratios = kv_ints_range(mf, a + "attention.compress_ratios", 0, 64);
  if (!hp.compress_ratios.empty() && static_cast<int>(hp.compress_ratios.size()) != hp.n_layer &&
      static_cast<int>(hp.compress_ratios.size()) != hp.n_layer_all)
    fail("model metadata key '{}attention.compress_ratios' has {} entries, expected {} or {}",
         a, hp.compress_ratios.size(), hp.n_layer, hp.n_layer_all);
  int body_ix_ratio = 0;
  const int body_cr_n = std::min(hp.n_layer, static_cast<int>(hp.compress_ratios.size()));
  for (int i = 0; i < static_cast<int>(hp.compress_ratios.size()); ++i) {
    const int r = hp.compress_ratios[static_cast<size_t>(i)];
    if (r > 0) {
      if ((64 % r) != 0 || (hp.indexer_top_k % r) != 0)
        fail("model metadata key '{}attention.compress_ratios' entry {} must divide KV page size 64 and '{}attention.indexer.top_k'={}",
             a, r, a, hp.indexer_top_k);
      if (i < body_cr_n) {
        if (body_ix_ratio > 0 && r != body_ix_ratio)
          fail("model metadata key '{}attention.compress_ratios' has mixed body ratios ({} vs {}), unsupported",
               a, body_ix_ratio, r);
        body_ix_ratio = r;
      }
    }
  }
  if (static_cast<int>(hp.compress_ratios.size()) > hp.n_layer)
    hp.compress_ratios.resize(static_cast<size_t>(hp.n_layer));
  const int eff_ix_ratio = body_ix_ratio > 0 ? body_ix_ratio : 4;
  if ((hp.indexer_top_k % eff_ix_ratio) != 0)
    fail("model metadata key '{}attention.indexer.top_k'={} must be divisible by indexer compress ratio {}",
         a, hp.indexer_top_k, eff_ix_ratio);
  hp.ple_layers = kv_ints_range(mf, a + "ple.layers", 0, hp.n_layer - 1);
  if (!hp.ple_layers.empty()) {
    hp.ple_ngram = require_int_range(mf, a + "ple.ngram_size", 2, 16);
    hp.ple_heads_per_ngram = require_int_range(mf, a + "ple.heads_per_ngram", 1, 64);
    hp.ple_dim = require_int_range(mf, a + "embedding_length_per_layer_input", 1, 16384);
    (void)optional_int_range(mf, a + "ple.conv_kernel", 4, 1, 64);
    if (const auto* v = mf.kv(a + "ple.eos_token_id")) hp.ple_eos_token_id = v->as_int();
    if (const auto* v = mf.kv(a + "ple.image_token_id")) hp.ple_image_token_id = v->as_int();
  } else {
    hp.ple_ngram = optional_int_range(mf, a + "ple.ngram_size", 0, 0, 16);
    hp.ple_heads_per_ngram = optional_int_range(mf, a + "ple.heads_per_ngram", 0, 0, 64);
    hp.ple_dim = optional_int_range(mf, a + "embedding_length_per_layer_input", 0, 0, 16384);
  }
  hp.rms_eps = optional_pos_float(mf, a + "attention.layer_norm_rms_epsilon", 1e-6);
  hp.rope_base = optional_pos_float(mf, a + "rope.freq_base", 1e7);
  {
    const int half = rope_dims / 2;
    hp.mrope_section = {half / 3 + (half % 3 > 0 ? 1 : 0),
                        half / 3 + (half % 3 > 1 ? 1 : 0),
                        half / 3};
    const auto* ms = mf.kv(a + "rope.dimension_sections");
    if (!ms) ms = mf.kv(a + "rope.mrope_section");
    if (ms && ms->ints.size() >= 3) {
      const int s0 = static_cast<int>(ms->ints[0]);
      const int s1 = static_cast<int>(ms->ints[1]);
      const int s2 = static_cast<int>(ms->ints[2]);
      if (s0 > 0 && s1 > 0 && s2 > 0 && s0 + s1 + s2 == half) {
        hp.mrope_section = {s0, s1, s2};
      }
    }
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

  // Bind every tensor to a role.
  static const std::regex blk(R"(blk\.(\d+)\.(.+))");
  std::vector<std::set<std::string>> roles(hp.n_layer);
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
        mb.has_mtp = true;  // blocks past body n_layer are the embedded MTP (nextn) head
        if (bt.layer == hp.n_layer && bt.role == "nextn.eh_proj") mb.has_embedded_mtp = true;
        bt.role = "mtp." + bt.role;
        bt.category = Category::Mtp;
      } else {
        roles[bt.layer].insert(bt.role);
        if (!kCommon.count(bt.role) && !kCommonOptional.count(bt.role) && !kGdn.count(bt.role) &&
            !kGdnOptional.count(bt.role) && !kQsa.count(bt.role) && !kPle.count(bt.role))
          mb.unknown.push_back(t->name);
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
    if (bt.category != Category::Mtp && bt.category != Category::Ignored) {
      if (bt.role == "ffn_gate_exps" || bt.role == "ffn_up_exps" || bt.role == "ffn_down_exps") bt.category = Category::RoutedExpert;
      else if (bt.role == "per_layer_token_embd") bt.category = Category::PleTable;
      else if (bt.role == "token_embd") bt.category = Category::TokenEmbd;
    }
    mb.tensors.push_back(bt);
  }

  // Layer kinds from the tensors present; cross-checked with the metadata.
  mb.kinds.resize(hp.n_layer, LayerKind::GDN);
  const std::set<int> ple(hp.ple_layers.begin(), hp.ple_layers.end());
  for (int l = 0; l < hp.n_layer; ++l) {
    const bool qsa = roles[l].count("attn_q") > 0;
    const bool gdn = roles[l].count("attn_qkv") > 0 || roles[l].count("attn_qkv_gate") > 0;
    if (qsa == gdn) mb.notes.push_back(std::format("layer {}: cannot tell GDN from QSA from its tensors", l));
    mb.kinds[l] = qsa ? LayerKind::QSA : LayerKind::GDN;
    if (l < static_cast<int>(hp.compress_ratios.size())) {
      const bool meta_qsa = hp.compress_ratios[l] != 0;
      if (meta_qsa != qsa) mb.notes.push_back(std::format("layer {}: metadata says {}, tensors say {}", l, meta_qsa ? "QSA" : "GDN", qsa ? "QSA" : "GDN"));
    }
    auto expect = [&](const std::set<std::string>& want) {
      for (const auto& r : want)
        if (!roles[l].count(r)) mb.missing.push_back(std::format("blk.{}.{}", l, r));
    };
    auto expect_merged_or_split = [&](const char* merged, const char* a_role, const char* b_role) {
      if (roles[l].count(merged)) return;
      if (!roles[l].count(a_role)) mb.missing.push_back(std::format("blk.{}.{}", l, a_role));
      if (!roles[l].count(b_role)) mb.missing.push_back(std::format("blk.{}.{}", l, b_role));
    };
    expect(kCommon);
    expect_merged_or_split("hc_attn_down_inject", "hc_attn_down", "hc_attn_inject");
    expect_merged_or_split("hc_ffn_down_inject", "hc_ffn_down", "hc_ffn_inject");
    if (qsa) {
      expect(kQsa);
    } else {
      expect(kGdn);
      expect_merged_or_split("attn_qkv_gate", "attn_qkv", "attn_gate");
      expect_merged_or_split("ssm_beta_alpha", "ssm_beta", "ssm_alpha");
    }
    if (ple.count(l)) expect(kPle);
  }
  for (const auto& g : kGlobal) {
    if (g == "per_layer_token_embd" && hp.ple_layers.empty()) continue;
    if (!mf.tensor(g + ".weight") && !mf.tensor(g)) mb.missing.push_back(g);
  }

  // Byte summary.
  ByteSummary& b = mb.bytes;
  b.routed_expert_per_layer.assign(hp.n_layer, 0);
  for (const auto& bt : mb.tensors) {
    const uint64_t n = bt.info->nbytes;
    b.total += n;
    switch (bt.category) {
      case Category::RoutedExpert: {
        b.routed_expert += n;
        if (bt.layer >= 0 && bt.layer < hp.n_layer) b.routed_expert_per_layer[bt.layer] += n;
        const std::string role = bt.role == "ffn_gate_exps" ? "gate" : bt.role == "ffn_up_exps" ? "up" : "down";
        b.routed_by_role_type[role][std::string(ggml_type_name(bt.info->type))] += n;
        break;
      }
      case Category::PleTable: b.ple_table += n; break;
      case Category::TokenEmbd: b.token_embd += n; break;
      case Category::Mtp: b.mtp += n; break;
      case Category::Ignored: break;
      default:
        b.dense += n;
        b.dense_by_group[dense_group(bt.role, bt.layer)] += n;
    }
  }
  if (hp.n_expert > 0 && hp.n_layer > 0) {
    b.expert_bytes_avg = static_cast<double>(b.routed_expert) / (static_cast<double>(hp.n_expert) * hp.n_layer);
    const auto [mn, mx] = std::minmax_element(b.routed_expert_per_layer.begin(), b.routed_expert_per_layer.end());
    b.expert_bytes_min = *mn / hp.n_expert;
    b.expert_bytes_max = *mx / hp.n_expert;
  }
  return mb;
}

}  // namespace vx::model
