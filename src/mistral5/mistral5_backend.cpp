// Serving Backend (Mistral5GpuBackend) and CLI helpers (vx run / vx prefill / vx gpu-kcheck)
// for Mistral 5 / NemoChonk on Ampere sm_80/sm_86.
#include "mistral5/mistral5_engine.h"

#include <algorithm>
#include <cctype>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <format>
#include <fstream>
#include <iterator>
#include <limits>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <sstream>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "core/error.h"
#include "core/kv_mode.h"
#include "core/parse_util.h"
#include "exec/sampling.h"
#include "gguf/gguf.h"
#include "kern/registry.h"
#include "model/qwen4exp.h"
#include "plan/ledger.h"
#include "plan/vram_budget.h"
#include "plan/vram_plan_cli.h"
#include "platform/platform.h"
#include "probe/probe.h"
#include "serve/backend.h"
#include "serve/selection_opts.h"
#include "serve/tokenizer.h"
#include "spec/philox.h"
#include "spec/sampler.h"
#include "spec/tree.h"

namespace vx::mistral5 {

// Exposed in namespace vx::mistral5 (tested directly by vx-plan-fixture under VX_HAVE_CUDA).
Mistral5Config parse_mistral5_config(const std::map<std::string, std::string>& o,
                                     int default_slots, int default_ctx, int default_draft_depth,
                                     std::string* resolved_mode_label = nullptr,
                                     bool probe_devices = true);
void validate_mistral5_prefill_opts(const std::map<std::string, std::string>& opt);

namespace {

using Opt = std::map<std::string, std::string>;

std::string get_opt(const Opt& o, const std::string& k, const std::string& d = "") {
  const auto it = o.find(k);
  return it == o.end() ? d : it->second;
}

bool has_opt(const Opt& o, const std::string& k) { return o.count(k) > 0; }

bool flag_on(const Opt& o, const std::string& k) {
  const auto it = o.find(k);
  return it != o.end() && it->second != "0";
}

std::vector<std::string> split_str(const std::string& s, char c) {
  std::vector<std::string> out;
  size_t p = 0;
  while (p <= s.size()) {
    size_t q = s.find(c, p);
    if (q == std::string::npos) q = s.size();
    if (q > p) out.push_back(s.substr(p, q - p));
    p = q + 1;
  }
  return out;
}

std::vector<int> parse_device_list(const Opt& o, bool probe_devices) {
  std::string raw;
  if (has_opt(o, "stages")) raw = get_opt(o, "stages");
  else if (has_opt(o, "devices")) raw = get_opt(o, "devices");
  else if (has_opt(o, "cards")) raw = get_opt(o, "cards");
  else if (has_opt(o, "device")) raw = get_opt(o, "device");

  if (raw.empty() || raw == "auto") {
    if (!probe_devices) return {0};
    probe::Result pr;
    probe::Options po;
    po.measure_memory = false;
    po.measure_links = false;
    probe::probe_gpus(pr, po);
    std::vector<int> usable;
    for (const auto& g : pr.gpus) {
      if (g.error.empty()) usable.push_back(g.index);
    }
    if (usable.empty()) return {0};
    if (raw == "auto") {
      // Auto-select all visible GPUs (capped at 8) for TP+EP
      if (usable.size() > 8) usable.resize(8);
      return usable;
    }
    return {usable[0]};
  }

  std::vector<int> out;
  for (const auto& tok : split_str(raw, ',')) {
    const std::string dev_tok = plan::split_stage_token(tok).dev_tok;
    const int d = cli::parse_strict_int(dev_tok, "--device/--stages");
    if (d < 0) fail("mistral5: invalid device index {}", d);
    out.push_back(d);
  }
  if (out.empty()) out.push_back(0);
  return out;
}

Mistral5Config config_from_opts(const Opt& o, int default_slots, int default_ctx, int default_draft_depth,
                                std::string* resolved_mode_label = nullptr) {
  return parse_mistral5_config(o, default_slots, default_ctx, default_draft_depth, resolved_mode_label, true);
}

bool is_unconstrained_greedy(const spec::SamplerConfig& cfg) {
  if (!cfg.greedy()) return false;
  if (cfg.grammar != nullptr) return false;
  if (!cfg.logit_bias.empty()) return false;
  if (cfg.dry_multiplier > 0.0f) return false;
  if (cfg.penalty_last_n != 0 &&
      (cfg.repeat_penalty != 1.0f || cfg.presence_penalty != 0.0f || cfg.frequency_penalty != 0.0f)) {
    return false;
  }
  return true;
}

std::vector<int32_t> read_token_file(const std::string& path) {
  std::ifstream f(platform::utf8_path(path));
  if (!f) fail("mistral5: cannot read prompt file '{}'", path);
  std::string s((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
  std::vector<int32_t> ids;
  std::string cur;
  auto flush = [&]() {
    if (cur.empty()) return;
    ids.push_back(static_cast<int32_t>(std::stoll(cur)));
    cur.clear();
  };
  for (char ch : s) {
    if ((ch >= '0' && ch <= '9') || ch == '-') cur.push_back(ch);
    else flush();
  }
  flush();
  return ids;
}

struct KlMetric {
  double kl = 0.0;
  size_t am = 0, ar = 0;
  double lse_ref = 0.0, lse = 0.0;
};

KlMetric compute_kl(const float* ref, const float* lg, size_t V) {
  if (V == 0) return {};
  auto lse = [&](const float* v, size_t& am) {
    double m = v[0];
    am = 0;
    for (size_t j = 1; j < V; ++j) {
      if (v[j] > m) { m = v[j]; am = j; }
    }
    double s = 0.0;
    for (size_t j = 0; j < V; ++j) s += std::exp(static_cast<double>(v[j]) - m);
    return m + std::log(s);
  };
  KlMetric k;
  k.lse_ref = lse(ref, k.ar);
  k.lse = lse(lg, k.am);
  for (size_t j = 0; j < V; ++j) {
    const double a = static_cast<double>(ref[j]) - k.lse_ref;
    k.kl += std::exp(a) * (a - (static_cast<double>(lg[j]) - k.lse));
  }
  return k;
}

inline double now_sec() { return static_cast<double>(platform::now_ns()) * 1e-9; }

// ---- Serving Backend wrapping Mistral5Engine ----

class Mistral5GpuBackend final : public serve::Backend {
 public:
  Mistral5GpuBackend(const gguf::ModelFiles& mf, const model::ModelBinding& mb, const Opt& o, std::string& notes) {
    std::string mode_label = "default";
    cfg_ = config_from_opts(o, 4, 8192, mb.hp.mtp_depth > 0 ? mb.hp.mtp_depth : 3, &mode_label);
    eng_ = std::make_unique<Mistral5Engine>(mf, mb, cfg_);
    const EngineInfo& ei = eng_->info();

    info_.name = std::format("mistral5 Ampere ({} GPU{})", ei.world_size, ei.world_size > 1 ? "s TP+EP" : "");
    info_.n_vocab = ei.n_vocab;
    info_.max_slots = ei.max_requests;
    info_.max_context = ei.max_context;
    info_.max_rows = ei.max_rows;
    info_.prefill_rows = cfg_.prefill_chunk;
    info_.device_sampler = false;
    info_.drafter = ei.has_mtp;
    info_.drafter_path = ei.drafter_path;
    info_.auto_draft_nodes = ei.has_mtp ? ei.mtp_depth : 0;
    info_.auto_draft_conf = 0.0f;
    info_.snapshots = true;
    info_.snapshot_bytes = ei.snapshot_bytes;
    info_.kv_bytes_per_token = ei.kv_bytes_per_token;
    info_.kv_mode = ei.kv_mode;
    info_.mode = mode_label;
    info_.offloading = ei.offloading;
    info_.tp_ep = ei.tp_ep;
    info_.expert_residency = ei.expert_residency;
    info_.supports_ko_en_penalty = false;
    if (ei.kv_mode == KvMode::F16) info_.lossy.push_back("kv_fp16");

    // Populate EOS token ids (Mistral 5 Tekken: </s> = 2) and protected control/special token mask.
    protected_tokens_.assign(static_cast<size_t>(std::max<int>(0, info_.n_vocab)), 0);
    auto mark_protected = [&](int32_t id) {
      if (id >= 0 && static_cast<size_t>(id) < protected_tokens_.size()) {
        protected_tokens_[static_cast<size_t>(id)] = 1;
      }
    };
    const int32_t ctrl_limit = std::min<int32_t>(1000, info_.n_vocab);
    for (int32_t id = 0; id < ctrl_limit; ++id) mark_protected(id);
    try {
      const serve::VocabData vd = serve::load_vocab_gguf(mf);
      if (vd.bos >= 0) mark_protected(vd.bos);
      if (vd.eos >= 0) {
        info_.eos.push_back(vd.eos);
        mark_protected(vd.eos);
      }
      if (vd.pad >= 0) mark_protected(vd.pad);
      for (size_t i = 0; i < vd.types.size(); ++i) {
        if (vd.types[i] != serve::kTokNormal) mark_protected(static_cast<int32_t>(i));
      }
      for (size_t i = 0; i < vd.tokens.size(); ++i) {
        if (vd.tokens[i] == "</s>" || vd.tokens[i] == "<|endoftext|>") {
          const int32_t id = static_cast<int32_t>(i);
          if (std::find(info_.eos.begin(), info_.eos.end(), id) == info_.eos.end()) info_.eos.push_back(id);
          mark_protected(id);
        }
      }
    } catch (const std::exception&) {
    }
    if (info_.eos.empty()) info_.eos.push_back(2);
    for (int32_t id : info_.eos) mark_protected(id);

    notes += ei.load_report;
  }

  const serve::BackendInfo& info() const override { return info_; }

  int open() override {
    std::lock_guard<std::mutex> lk(mu_);
    return eng_->open_slot();
  }

  void close(int slot) override {
    std::lock_guard<std::mutex> lk(mu_);
    eng_->close_slot(slot);
  }

  int position(int slot) const override {
    std::lock_guard<std::mutex> lk(mu_);
    return eng_->position(slot);
  }

  void prefill(std::vector<serve::PrefillItem>& items) override {
    std::lock_guard<std::mutex> lk(mu_);
    const double t0 = now_sec();
    for (auto& it : items) {
      if (!it.vision_spans.empty()) {
        fail_request(it.slot, "mistral5: multimodal vision/image inputs are not supported by the mistral5 backend");
      }
      if (it.tokens.empty()) continue;
      eng_->prefill(it.slot, it.tokens, it.want_logits, it.want_logits ? &it.logits : nullptr,
                    nullptr, false, nullptr);
      st_.prefill_tokens += it.tokens.size();
    }
    st_.prefill_ms += (now_sec() - t0) * 1e3;
  }

  void decode(std::vector<serve::DecodeItem>& items) override {
    std::lock_guard<std::mutex> lk(mu_);
    if (items.empty()) return;
    const double t0 = now_sec();

    // Partition items into speculative (MTP eligible & policy allows) vs plain 1-token decode
    std::vector<size_t> spec_idx;
    std::vector<size_t> plain_idx;
    for (size_t i = 0; i < items.size(); ++i) {
      auto& it = items[i];
      it.out.clear();
      it.logprobs.clear();
      it.drafted = 0;
      it.relaxed = 0;
      it.flags = 0;
      it.error_status = 0;
      it.error_msg.clear();

      const bool greedy = it.cfg ? it.cfg->greedy() : true;
      const bool repro_block_spec = cfg_.reproducible && !greedy;
      const int want_d = repro_block_spec ? 0 : std::min({it.policy.max_nodes, it.policy.max_depth, info_.auto_draft_nodes});
      const int rem_ctx = info_.max_context - eng_->position(it.slot);
      if (want_d > 0 && rem_ctx >= want_d + 1 && eng_->can_draft(it.slot)) {
        spec_idx.push_back(i);
      } else {
        plain_idx.push_back(i);
      }
    }

    auto check_eos_flags = [&](const serve::DecodeItem& it, const std::vector<int32_t>& toks) -> uint32_t {
      for (int32_t tok : toks) {
        if (std::find(info_.eos.begin(), info_.eos.end(), tok) != info_.eos.end()) return exec::kVerifyEos;
        if (it.stop_tokens &&
            std::find(it.stop_tokens->begin(), it.stop_tokens->end(), tok) != it.stop_tokens->end()) {
          return exec::kVerifyEos;
        }
      }
      return 0u;
    };

    auto commit_sampler_state = [&](spec::SamplerState* st, const spec::SamplerConfig& cfg,
                                    int32_t root, const std::vector<int32_t>& accepted_drafts) {
      if (!st) return;
      spec::SamplerState s = spec::advance(*st, cfg, root);
      for (int32_t tok : accepted_drafts) s = spec::advance(s, cfg, tok);
      if (s.base.use_count() > 2 || s.base->size() != s.nbase) {
        s.base = std::make_shared<std::vector<int32_t>>(s.base->begin(),
                                                        s.base->begin() + static_cast<std::ptrdiff_t>(s.nbase));
      }
      s.base->insert(s.base->end(), s.tail.begin(), s.tail.end());
      s.nbase = s.base->size();
      s.tail.clear();
      *st = std::move(s);
    };

    // 1. Plain batched decode items
    if (!plain_idx.empty()) {
      std::vector<StepRowIn> rows;
      rows.reserve(plain_idx.size());
      std::vector<uint8_t> fast_greedy(plain_idx.size(), 0);
      for (size_t k = 0; k < plain_idx.size(); ++k) {
        const auto& it = items[plain_idx[k]];
        const spec::SamplerConfig dflt{};
        const spec::SamplerConfig& cfg = it.cfg ? *it.cfg : dflt;
        const bool fg = is_unconstrained_greedy(cfg);
        const bool want_lp = (it.want_top_logprobs >= 0);
        fast_greedy[k] = fg ? 1 : 0;
        rows.push_back({it.slot, it.root, !fg || want_lp});
      }
      StepOut so;
      eng_->decode_batch(rows, so);
      for (size_t k = 0; k < plain_idx.size(); ++k) {
        auto& it = items[plain_idx[k]];
        const spec::SamplerConfig dflt{};
        const spec::SamplerConfig& cfg = it.cfg ? *it.cfg : dflt;
        try {
          int32_t next_tok = -1;
          const spec::SamplerState base_st = it.st ? *it.st : spec::SamplerState{};
          const spec::SamplerState cur_st = spec::advance(base_st, cfg, it.root);
          if (fast_greedy[k]) {
            next_tok = so.argmax[k];
          } else {
            const spec::Dist dist = spec::make_dist(so.logits[k].data(), info_.n_vocab, cfg, cur_st);
            if (cfg.greedy()) {
              next_tok = dist.argmax();
            } else {
              spec::PhiloxDecider dec(it.seed);
              const int32_t pos_next = eng_->position(it.slot);
              const int32_t idx = dec.pick(dist, pos_next, 0, 0, spec::Draw::Plain);
              next_tok = dist.tok[static_cast<size_t>(idx)];
            }
          }
          if (it.want_top_logprobs >= 0 && !so.logits[k].empty()) {
            std::vector<float> z_lp = so.logits[k];
            spec::apply_mask_and_penalties(z_lp, cfg, cur_st);
            it.logprobs.push_back(serve::compute_token_logprob(z_lp.data(), z_lp.size(), next_tok, it.want_top_logprobs));
          }
          commit_sampler_state(it.st, cfg, it.root, {});
          it.out.push_back(next_tok);
          it.flags = check_eos_flags(it, it.out);
        } catch (const RequestError& re) {
          it.error_status = re.http_status;
          it.error_msg = re.what();
        } catch (const std::exception& e) {
          it.error_status = 400;
          it.error_msg = e.what();
        }
      }
      st_.decode_rows += plain_idx.size();
    }

    // 2. Speculative MTP chain items (processed in waves of <= max_verify_chains)
    if (!spec_idx.empty()) {
      const int max_wave = std::max(1, eng_->max_verify_chains());
      for (size_t w0 = 0; w0 < spec_idx.size(); w0 += static_cast<size_t>(max_wave)) {
        const size_t wb = std::min(static_cast<size_t>(max_wave), spec_idx.size() - w0);

        // Initialize per-item DraftTree & TreeBuilder (deterministic chain for greedy, sampled chain for T > 0!)
        std::vector<spec::SamplerConfig> cfgs(wb);
        std::vector<spec::PhiloxDecider> decs;
        decs.reserve(wb);
        std::vector<std::unique_ptr<spec::TreeBuilder>> builders(wb);
        std::vector<uint8_t> fast_greedy(wb, 0);
        std::vector<int> wave_slots(wb);
        int max_d = 0;

        for (size_t k = 0; k < wb; ++k) {
          const auto& it = items[spec_idx[w0 + k]];
          cfgs[k] = it.cfg ? *it.cfg : spec::SamplerConfig{};
          fast_greedy[k] = is_unconstrained_greedy(cfgs[k]) ? 1 : 0;
          wave_slots[k] = it.slot;
          decs.emplace_back(it.seed);

          spec::TreePolicy pol = it.policy;
          const int d = std::min({pol.max_nodes, pol.max_depth, info_.auto_draft_nodes});
          pol.max_nodes = d;
          pol.max_depth = d;
          pol.branch = 1;
          pol.kind = cfgs[k].greedy() ? spec::ProposalMode::Deterministic : spec::ProposalMode::Sampled;
          max_d = std::max(max_d, d);
          builders[k] = std::make_unique<spec::TreeBuilder>(it.root, eng_->position(it.slot), pol, decs[k]);
        }

        // Run up to max_d batched MTP draft steps
        for (int step = 0; step < max_d; ++step) {
          std::vector<size_t> active_k;
          std::vector<int> d_slots;
          std::vector<int32_t> d_toks;
          bool any_want_lg = false;

          for (size_t k = 0; k < wb; ++k) {
            if (builders[k]->done()) continue;
            const auto& want = builders[k]->want();
            if (want.empty()) continue;
            const int32_t nid = want[0];
            active_k.push_back(k);
            d_slots.push_back(wave_slots[k]);
            d_toks.push_back(builders[k]->tree().nodes[static_cast<size_t>(nid)].token);
            if (!fast_greedy[k] || items[spec_idx[w0 + k]].policy.q_conf > 0.0f) any_want_lg = true;
          }
          if (active_k.empty()) break;

          std::vector<std::vector<float>> d_logits;
          std::vector<int32_t> d_argmax;
          eng_->mtp_draft_batch(d_slots, d_toks, step == 0, any_want_lg, d_logits, d_argmax);

          for (size_t ak = 0; ak < active_k.size(); ++ak) {
            const size_t k = active_k[ak];
            const auto& it = items[spec_idx[w0 + k]];
            const auto& t = builders[k]->tree();
            const int32_t nid = builders[k]->want()[0];
            spec::Dist q;
            if (fast_greedy[k] && !any_want_lg) {
              q = spec::point_mass(d_argmax[ak]);
            } else {
              std::vector<int32_t> path_toks;
              for (int32_t a = nid; a > 0; a = t.nodes[static_cast<size_t>(a)].parent) {
                path_toks.push_back(t.nodes[static_cast<size_t>(a)].token);
              }
              spec::SamplerState s = it.st ? *it.st : spec::SamplerState{};
              s = spec::advance(s, cfgs[k], t.nodes[0].token);
              for (size_t a = path_toks.size(); a-- > 0;) s = spec::advance(s, cfgs[k], path_toks[a]);
              spec::SamplerConfig dcfg = cfgs[k];
              if (dcfg.greedy() && it.policy.q_conf > 0.0f) dcfg.temperature = 1.0f;
              q = spec::make_dist(d_logits[ak].data(), info_.n_vocab, dcfg, s);
            }
            builders[k]->feed({q});
          }
        }

        // Build target verification chains (DFS order = linear chain [0, 1, ..., d])
        std::vector<spec::DraftTree> trees(wb);
        std::vector<ChainVerifyIn> vin(wb);
        for (size_t k = 0; k < wb; ++k) {
          trees[k] = builders[k]->take();
          vin[k].slot = wave_slots[k];
          const auto& it = items[spec_idx[w0 + k]];
          const bool use_relax = cfgs[k].greedy() && it.relax_r > 0.0f && !cfg_.exact_mode && !cfg_.reproducible;
          const bool want_lp = (it.want_top_logprobs >= 0);
          vin[k].want_logits = !fast_greedy[k] || use_relax || want_lp;
          vin[k].tokens.reserve(trees[k].nodes.size());
          for (const auto& nd : trees[k].nodes) vin[k].tokens.push_back(nd.token);
          st_.decode_rows += vin[k].tokens.size();
        }

        std::vector<ChainVerifyOut> vout;
        eng_->verify_chains(vin, vout);

        // Verify each tree and build commits
        std::vector<ChainCommitIn> commits(wb);
        for (size_t k = 0; k < wb; ++k) {
          auto& it = items[spec_idx[w0 + k]];
          const auto& t = trees[k];
          const auto& vo = vout[k];
          const bool use_relax = cfgs[k].greedy() && it.relax_r > 0.0f && !cfg_.exact_mode && !cfg_.reproducible;
          spec::AcceptResult ar;
          try {
            if (use_relax) {
              ar = spec::verify_relaxed(
                  t,
                  [&](int32_t v) {
                    std::vector<float> z = vo.logits[static_cast<size_t>(v)];
                    spec::SamplerState s = it.st ? *it.st : spec::SamplerState{};
                    for (int32_t i = 0; i <= v; ++i) s = spec::advance(s, cfgs[k], t.nodes[static_cast<size_t>(i)].token);
                    spec::apply_mask_and_penalties(z, cfgs[k], s);
                    return z;
                  },
                  static_cast<double>(it.relax_r),
                  std::nullopt,
                  [&](int32_t tok) { return is_protected_token(tok, it); });
              it.relaxed = ar.rejections;
            } else if (fast_greedy[k]) {
              std::vector<spec::Dist> pd(t.nodes.size());
              ar = spec::verify_tree(t, [&](int32_t v) -> const spec::Dist& {
                pd[static_cast<size_t>(v)] = spec::point_mass(vo.argmax[static_cast<size_t>(v)]);
                return pd[static_cast<size_t>(v)];
              }, decs[k]);
            } else {
              std::vector<spec::Dist> pd(t.nodes.size());
              ar = spec::verify_tree(t, [&](int32_t v) -> const spec::Dist& {
                spec::SamplerState s = it.st ? *it.st : spec::SamplerState{};
                for (int32_t i = 0; i <= v; ++i) s = spec::advance(s, cfgs[k], t.nodes[static_cast<size_t>(i)].token);
                pd[static_cast<size_t>(v)] =
                    spec::make_dist(vo.logits[static_cast<size_t>(v)].data(), info_.n_vocab, cfgs[k], s);
                return pd[static_cast<size_t>(v)];
              }, decs[k]);
            }

            if (it.want_top_logprobs >= 0) {
              it.logprobs.reserve(ar.tokens.size());
              spec::SamplerState lps = spec::advance(it.st ? *it.st : spec::SamplerState{}, cfgs[k], t.nodes[0].token);
              for (size_t idx = 0; idx < ar.tokens.size(); ++idx) {
                const int32_t src_node = (idx == 0) ? 0 : ar.path[idx - 1];
                std::vector<float> z_lp = vo.logits[static_cast<size_t>(src_node)];
                if (!z_lp.empty()) spec::apply_mask_and_penalties(z_lp, cfgs[k], lps);
                it.logprobs.push_back(
                    serve::compute_token_logprob(z_lp.data(), z_lp.size(), ar.tokens[idx], it.want_top_logprobs));
                if (idx < ar.path.size()) {
                  lps = spec::advance(lps, cfgs[k], t.nodes[static_cast<size_t>(ar.path[idx])].token);
                }
              }
            }

            std::vector<int32_t> acc_draft_toks;
            for (int32_t v : ar.path) acc_draft_toks.push_back(t.nodes[static_cast<size_t>(v)].token);
            commit_sampler_state(it.st, cfgs[k], it.root, acc_draft_toks);

            commits[k].slot = wave_slots[k];
            commits[k].tokens = vin[k].tokens;
            commits[k].n_accept_total = 1 + static_cast<int>(ar.path.size());

            it.out = std::move(ar.tokens);
            it.drafted = t.draft_nodes();
            it.flags = check_eos_flags(it, it.out);
          } catch (const RequestError& re) {
            it.error_status = re.http_status;
            it.error_msg = re.what();
            commits[k].slot = wave_slots[k];
            commits[k].tokens = vin[k].tokens;
            commits[k].n_accept_total = 1;
          } catch (const std::exception& e) {
            it.error_status = 400;
            it.error_msg = e.what();
            commits[k].slot = wave_slots[k];
            commits[k].tokens = vin[k].tokens;
            commits[k].n_accept_total = 1;
          }
        }
        eng_->commit_chains(commits);
      }
    }

    st_.windows += 1;
    st_.decode_ms += (now_sec() - t0) * 1e3;
    const EngineStats es = eng_->stats();
    st_.misses = es.expert_misses;
    st_.miss_bytes = es.expert_miss_bytes;
  }

  serve::SnapshotId snapshot(int slot) override {
    std::lock_guard<std::mutex> lk(mu_);
    const double t0 = now_sec();
    const int64_t id = eng_->snapshot_slot(slot);
    if (id >= 0) {
      st_.snapshots += 1;
      st_.snapshot_ms += (now_sec() - t0) * 1e3;
    }
    return id;
  }

  bool restore(serve::SnapshotId id, int slot) override {
    std::lock_guard<std::mutex> lk(mu_);
    const double t0 = now_sec();
    const bool ok = eng_->restore_slot(id, slot);
    if (ok) {
      st_.restores += 1;
      st_.restore_ms += (now_sec() - t0) * 1e3;
    }
    return ok;
  }

  void drop(serve::SnapshotId id) override {
    std::lock_guard<std::mutex> lk(mu_);
    eng_->drop_snapshot(id);
  }

  int snapshot_position(serve::SnapshotId id) const override {
    std::lock_guard<std::mutex> lk(mu_);
    return eng_->snapshot_position(id);
  }

  serve::BackendStats stats() const override {
    std::lock_guard<std::mutex> lk(mu_);
    return st_;
  }

  std::string status_json() const override {
    std::lock_guard<std::mutex> lk(mu_);
    const EngineStats es = eng_->stats();
    const double etau = es.mtp_windows > 0
                            ? 1.0 + static_cast<double>(es.mtp_accepted) / static_cast<double>(es.mtp_windows)
                            : 1.0;
    return std::format(
        "{{\"arch\":\"mistral5\",\"world\":{},\"p2p\":{},\"offloading\":{},\"expert_residency\":{:.4f},"
        "\"mtp\":{},\"mtp_depth\":{},\"mtp_etau\":{:.3f},\"prefill_tokens\":{},\"decode_tokens\":{}}}",
        info_.tp_ep ? eng_->info().world_size : 1,
        eng_->info().p2p_nvlink ? "true" : "false",
        info_.offloading ? "true" : "false",
        info_.expert_residency,
        info_.drafter ? "true" : "false",
        eng_->info().mtp_depth,
        etau,
        es.prefill_tokens,
        es.decode_tokens);
  }

 private:
  bool is_protected_token(int32_t tok, const serve::DecodeItem& it) const {
    if (tok < 1000) return true;
    const auto u = static_cast<size_t>(tok);
    if (u < protected_tokens_.size() && protected_tokens_[u] != 0) return true;
    if (std::find(info_.eos.begin(), info_.eos.end(), tok) != info_.eos.end()) return true;
    if (it.stop_tokens &&
        std::find(it.stop_tokens->begin(), it.stop_tokens->end(), tok) != it.stop_tokens->end()) {
      return true;
    }
    return false;
  }

  Mistral5Config cfg_;
  std::unique_ptr<Mistral5Engine> eng_;
  serve::BackendInfo info_;
  std::vector<uint8_t> protected_tokens_;
  mutable std::mutex mu_;
  serve::BackendStats st_{};
};

struct DecodeSeqResult {
  int produced = 0;
  double gen_sec = 0.0;
  bool stopped = false;
};

// Unified decode loop shared by both `vx run` generation and `--bench` (MTP + non-MTP).
// When `stop_ids` is non-null and non-empty, decoding stops immediately upon producing any stop ID
// (retaining the stop ID as the final emitted token, matching `vx_gpu_cmd.cpp` RunLimits).
DecodeSeqResult run_decode_sequence(Mistral5Engine& eng,
                                    const std::vector<int32_t>& prompt,
                                    int max_tokens,
                                    bool use_spec,
                                    bool keep_logits,
                                    const std::vector<int32_t>* stop_ids,
                                    std::vector<int32_t>* out_tokens,
                                    std::vector<std::vector<float>>* out_logits) {
  DecodeSeqResult res;
  if (out_tokens) out_tokens->clear();
  if (out_logits) out_logits->clear();

  const int sl = eng.open_slot();
  if (sl < 0) fail("mistral5: no free slot");
  struct SlotGuard {
    Mistral5Engine& e;
    int slot;
    ~SlotGuard() { e.close_slot(slot); }
  } slot_guard{eng, sl};

  int32_t next_tok = -1;
  if (keep_logits) {
    for (size_t i = 0; i < prompt.size(); ++i) {
      StepOut so;
      eng.decode_batch({{sl, prompt[i], true}}, so);
      next_tok = so.argmax[0];
      if (out_logits) out_logits->push_back(std::move(so.logits[0]));
    }
  } else {
    eng.prefill(sl, prompt, false, nullptr, &next_tok, false, nullptr);
  }

  auto is_stop = [&](int32_t tok) -> bool {
    return stop_ids && !stop_ids->empty() &&
           std::find(stop_ids->begin(), stop_ids->end(), tok) != stop_ids->end();
  };

  const int max_ctx = eng.info().max_context;
  const double tg0 = now_sec();
  while (res.produced < max_tokens) {
    if (is_stop(next_tok)) {
      if (out_tokens) out_tokens->push_back(next_tok);
      ++res.produced;
      res.stopped = true;
      break;
    }

    const int rem_gen = max_tokens - res.produced;
    const int rem_ctx = max_ctx - eng.position(sl);
    if (use_spec && !keep_logits && eng.can_draft(sl) && rem_gen > 1 && rem_ctx >= 2) {
      const int d = std::min({eng.info().mtp_depth, rem_gen - 1, rem_ctx - 1});
      std::vector<int32_t> chain{next_tok};
      chain.reserve(static_cast<size_t>(d + 1));
      int32_t cur = next_tok;
      for (int step = 0; step < d; ++step) {
        std::vector<std::vector<float>> dl;
        std::vector<int32_t> da;
        eng.mtp_draft_batch({sl}, {cur}, step == 0, false, dl, da);
        cur = da[0];
        chain.push_back(cur);
      }
      std::vector<ChainVerifyOut> vo;
      eng.verify_chains({{sl, chain, false}}, vo);
      int n_acc_drafts = 0;
      for (int step = 0; step < d; ++step) {
        if (vo[0].argmax[static_cast<size_t>(step)] == chain[static_cast<size_t>(step + 1)]) {
          ++n_acc_drafts;
        } else {
          break;
        }
      }
      int n_emit = 0;
      bool hit_stop = false;
      for (int j = 0; j <= n_acc_drafts && res.produced + n_emit < max_tokens; ++j) {
        const int32_t tok = chain[static_cast<size_t>(j)];
        if (out_tokens) out_tokens->push_back(tok);
        ++n_emit;
        if (is_stop(tok)) {
          hit_stop = true;
          break;
        }
      }
      const int n_commit = std::max(1, n_emit);
      eng.commit_chains({{sl, chain, n_commit}});
      res.produced += n_emit;
      if (hit_stop) {
        res.stopped = true;
        break;
      }
      next_tok = vo[0].argmax[static_cast<size_t>(n_acc_drafts)];
    } else {
      if (out_tokens) out_tokens->push_back(next_tok);
      ++res.produced;
      if (res.produced < max_tokens) {
        if (eng.position(sl) >= max_ctx) break;
        StepOut so;
        eng.decode_batch({{sl, next_tok, keep_logits}}, so);
        next_tok = so.argmax[0];
        if (keep_logits && out_logits) out_logits->push_back(std::move(so.logits[0]));
      }
    }
  }
  res.gen_sec = now_sec() - tg0;
  return res;
}

}  // namespace

Mistral5Config parse_mistral5_config(const std::map<std::string, std::string>& o,
                                     int default_slots, int default_ctx, int default_draft_depth,
                                     std::string* resolved_mode_label,
                                     bool probe_devices) {
  Opt norm = o;
  plan::normalize_cli_gpu_selection_opts(norm);

  // Reuse canonical --mode / --opt-in / --disable / --reproducible parser & shared Mistral 5 CLI validator.
  const kern::Selection sel = serve::build_serve_selection(norm);
  plan::validate_mistral5_cli_opts(norm, sel);

  Mistral5Config c;
  c.devices = parse_device_list(norm, probe_devices);
  c.max_requests = has_opt(norm, "max-requests") ? cli::parse_strict_int(get_opt(norm, "max-requests"), "--max-requests")
                   : (has_opt(norm, "slots") ? cli::parse_strict_int(get_opt(norm, "slots"), "--slots") : default_slots);
  if (c.max_requests < 1 || c.max_requests > 4096) {
    fail("mistral5: --max-requests {}: expected in [1, 4096]", c.max_requests);
  }
  c.max_context = has_opt(norm, "max-context") ? cli::parse_strict_int(get_opt(norm, "max-context"), "--max-context")
                  : (has_opt(norm, "ctx") ? cli::parse_strict_int(get_opt(norm, "ctx"), "--ctx") : default_ctx);
  if (c.max_context < 2) fail("mistral5: --max-context {}: expected >= 2", c.max_context);
  if (has_opt(norm, "max-rows")) {
    c.max_rows = cli::parse_strict_int(get_opt(norm, "max-rows"), "--max-rows");
    if (c.max_rows < 1 || c.max_rows > 65536) fail("mistral5: --max-rows {}: expected in [1, 65536]", c.max_rows);
  }
  if (has_opt(norm, "chunk")) {
    c.prefill_chunk = cli::parse_strict_int(get_opt(norm, "chunk"), "--chunk");
    if (c.prefill_chunk < 1) fail("mistral5: --chunk {}: expected >= 1", c.prefill_chunk);
    c.prefill_chunk_explicit = true;
  }
  if (has_opt(norm, "expert-vram-gb")) {
    c.expert_vram_gb = cli::parse_strict_double(get_opt(norm, "expert-vram-gb"), "--expert-vram-gb");
    if (c.expert_vram_gb > 1e6) fail("mistral5: --expert-vram-gb {}: expected <= 1000000", c.expert_vram_gb);
  }
  if (has_opt(norm, "vram-margin-gb")) {
    c.vram_margin_gb = cli::parse_strict_double(get_opt(norm, "vram-margin-gb"), "--vram-margin-gb");
    if (c.vram_margin_gb < 0.0 || c.vram_margin_gb > 1e6) {
      fail("mistral5: --vram-margin-gb {}: expected in [0, 1000000]", c.vram_margin_gb);
    }
  }
  if (has_opt(norm, "load-threads")) {
    c.load_threads = cli::parse_strict_int(get_opt(norm, "load-threads"), "--load-threads");
    if (c.load_threads < 0) fail("mistral5: --load-threads {}: expected >= 0", c.load_threads);
  }
  if (has_opt(norm, "drafter")) c.drafter_path = get_opt(norm, "drafter");
  else if (has_opt(norm, "mtp")) c.drafter_path = get_opt(norm, "mtp");
  else if (const auto env_dr = platform::env_utf8("VX_DRAFTER"); env_dr && !env_dr->empty()) c.drafter_path = *env_dr;

  // Reuse canonical --draft parser (supports "auto" and non-negative integer; rejects invalid tokens).
  c.draft_depth = default_draft_depth;
  if (has_opt(norm, "draft")) {
    const std::optional<int> parsed = plan::parse_cli_draft_nodes(get_opt(norm, "draft"));
    if (parsed.has_value()) c.draft_depth = std::min(*parsed, std::max(3, default_draft_depth));
  } else if (has_opt(norm, "draft-depth")) {
    const std::optional<int> parsed = plan::parse_cli_draft_nodes(get_opt(norm, "draft-depth"));
    if (parsed.has_value()) c.draft_depth = std::min(*parsed, std::max(3, default_draft_depth));
  }
  const bool no_draft = flag_on(norm, "no-spec") || flag_on(norm, "no-mtp") || flag_on(norm, "no-drafter");
  if (no_draft || c.draft_depth == 0) {
    c.draft_depth = 0;
    if (no_draft) c.drafter_path = "none";
  }

  // Resolve mode flags & labels from already-validated Selection `sel`.
  if (sel.mode == kern::Mode::Exact) {
    c.exact_mode = true;
    c.reproducible = true;
  } else if (sel.mode == kern::Mode::Reproducible || sel.require_batch_invariance) {
    c.reproducible = true;
  }
  if (resolved_mode_label) {
    if (sel.mode == kern::Mode::Exact) {
      *resolved_mode_label = sel.lossless_preset ? "lossless" : "exact";
    } else if (sel.mode == kern::Mode::Reproducible || sel.require_batch_invariance) {
      *resolved_mode_label = "reproducible";
    } else if (sel.fast_preset) {
      *resolved_mode_label = "fast";
    } else {
      *resolved_mode_label = "default";
    }
  }

  // Reuse canonical --kv policy resolver; explicitly reject KV modes unsupported by mistral5 before engine creation.
  std::optional<KvMode> cli_kv;
  bool cli_kv_was_set = false;
  if (has_opt(norm, "kv")) {
    const std::string kv_raw = get_opt(norm, "kv");
    std::string kv_low(cli::trim_ascii(kv_raw));
    for (char& ch : kv_low) ch = static_cast<char>(std::tolower(static_cast<unsigned char>(ch)));
    if (!kv_low.empty() && kv_low != "auto") {
      cli_kv = parse_kv_mode(kv_low);
      if (!cli_kv.has_value()) {
        fail("mistral5: unknown --kv mode '{}' (supported: f16, f32, auto)", kv_raw);
      }
      plan::validate_arch_kv_mode(model::ArchKind::Mistral5, *cli_kv, "mistral5");
      cli_kv_was_set = true;
    }
  }
  const plan::ResolvedCliKv rkv = plan::resolve_cli_kv_policy(sel, cli_kv, cli_kv_was_set);
  plan::validate_arch_kv_mode(model::ArchKind::Mistral5, rkv.mode, "mistral5");
  c.kv_mode = rkv.mode;

  c.timing = flag_on(norm, "timing");
  c.trace_layers = flag_on(norm, "trace");
  return c;
}

std::unique_ptr<serve::Backend> make_gpu_backend(
    const gguf::ModelFiles& mf, const model::ModelBinding& mb,
    const std::map<std::string, std::string>& opt, std::string& notes) {
  return std::make_unique<Mistral5GpuBackend>(mf, mb, opt, notes);
}

int run_cli_kcheck(const gguf::ModelFiles& mf, const model::ModelBinding& mb,
                   const std::map<std::string, std::string>& opt) {
  Mistral5Config c = config_from_opts(opt, 2, 1024, 0);
  Mistral5Engine eng(mf, mb, c);
  std::printf("%s", eng.info().load_report.c_str());
  return eng.run_kcheck();
}

int run_cli_run(const gguf::ModelFiles& mf, const model::ModelBinding& mb,
                const std::map<std::string, std::string>& opt) {
  std::vector<std::string> files = has_opt(opt, "prompts") ? split_str(get_opt(opt, "prompts"), ',') : std::vector<std::string>{};
  if (has_opt(opt, "prompts-list")) {
    std::ifstream lf(platform::utf8_path(get_opt(opt, "prompts-list")));
    if (!lf) fail("mistral5: cannot read --prompts-list '{}'", get_opt(opt, "prompts-list"));
    for (std::string line; std::getline(lf, line);) {
      while (!line.empty() && (line.back() == '\r' || line.back() == ' ')) line.pop_back();
      if (!line.empty() && line[0] != '#') files.push_back(line);
    }
  }
  if (files.empty()) fail("usage: vx run <mistral5.gguf> --prompts FILE[,FILE..] [--gen N] [--bench N] [options]");

  struct Seq {
    std::string name;
    std::vector<int32_t> prompt;
    std::vector<int32_t> gen;
    std::vector<std::vector<float>> logits;
  };
  std::vector<Seq> seqs;
  size_t longest = 0;
  for (const auto& f : files) {
    Seq s;
    s.name = f;
    s.prompt = read_token_file(f);
    if (s.prompt.empty()) fail("mistral5: prompt '{}' has no tokens", f);
    longest = std::max(longest, s.prompt.size());
    seqs.push_back(std::move(s));
  }

  if (flag_on(opt, "check-invariance")) {
    fail("mistral5: vx run --check-invariance is not yet implemented for mistral5");
  }
  if (has_opt(opt, "kl-dump")) {
    fail("mistral5: vx run --kl-dump is not yet implemented for mistral5");
  }
  if (has_opt(opt, "dump-kv")) {
    fail("mistral5: vx run --dump-kv is not yet implemented for mistral5");
  }

  std::vector<int32_t> stop_ids;
  if (has_opt(opt, "stop-ids")) {
    for (const auto& tok : split_str(get_opt(opt, "stop-ids"), ',')) {
      const int64_t sid = cli::parse_strict_i64(tok, "--stop-ids");
      if (sid < std::numeric_limits<int32_t>::min() || sid > std::numeric_limits<int32_t>::max()) {
        fail("mistral5: --stop-ids {}: out of int32 range", sid);
      }
      stop_ids.push_back(static_cast<int32_t>(sid));
    }
  }
  size_t max_active = SIZE_MAX;
  if (has_opt(opt, "max-active")) {
    const int64_t ma = cli::parse_strict_i64(get_opt(opt, "max-active"), "--max-active");
    if (ma < 1 || ma > 4096) fail("mistral5: --max-active must be in [1, 4096], got {}", ma);
    max_active = static_cast<size_t>(ma);
  }

  const int gen = has_opt(opt, "gen") ? cli::parse_strict_int(get_opt(opt, "gen"), "--gen") : 32;
  if (gen < 0) fail("mistral5: --gen must be >= 0, got {}", gen);
  const bool has_bench = has_opt(opt, "bench");
  const int bench_n = has_bench ? cli::parse_strict_int(get_opt(opt, "bench"), "--bench") : 0;
  if (bench_n < 0) fail("mistral5: --bench must be >= 0, got {}", bench_n);
  const int reps = has_opt(opt, "reps") ? cli::parse_strict_int(get_opt(opt, "reps"), "--reps") : 1;
  if (has_bench && reps < 1) fail("mistral5: --reps must be >= 1, got {}", reps);

  const bool keep = has_opt(opt, "logits-out") || has_opt(opt, "kl-ref");
  const int default_draft = keep ? 0 : (mb.hp.mtp_depth > 0 ? mb.hp.mtp_depth : 3);
  const int default_slots =
      max_active != SIZE_MAX ? static_cast<int>(max_active) : std::max<int>(2, static_cast<int>(seqs.size()));
  const int default_ctx = static_cast<int>(longest) + std::max({gen, bench_n, 256}) + 64;

  Mistral5Config c = config_from_opts(opt, default_slots, default_ctx, default_draft);
  Mistral5Engine eng(mf, mb, c);
  std::printf("%s", eng.info().load_report.c_str());

  const bool use_spec = eng.info().has_mtp && c.draft_depth > 0 && !keep;
  const double t_all0 = now_sec();
  double gen_sec = 0.0;
  size_t gen_toks = 0;

  const bool skip_gen_loop = has_bench && gen == 0 && !keep && !has_opt(opt, "tokens-out");
  if (!skip_gen_loop) {
    const std::vector<int32_t>* stops_ptr = stop_ids.empty() ? nullptr : &stop_ids;
    for (auto& sq : seqs) {
      const DecodeSeqResult dr =
          run_decode_sequence(eng, sq.prompt, gen, use_spec, keep, stops_ptr, &sq.gen, keep ? &sq.logits : nullptr);
      gen_sec += dr.gen_sec;
      gen_toks += sq.gen.size();
    }
  }

  const double total_sec = now_sec() - t_all0;
  const EngineStats es = eng.stats();
  std::printf("run: %zu prompt(s), %.2f s; generation %zu tokens in %.3f s = %.2f tok/s",
              seqs.size(), total_sec, gen_toks, gen_sec, gen_sec > 0.0 ? gen_toks / gen_sec : 0.0);
  if (es.mtp_windows > 0) {
    const double etau = 1.0 + static_cast<double>(es.mtp_accepted) / static_cast<double>(es.mtp_windows);
    std::printf(" (MTP depth=%d E[tau]=%.2f accept=%llu/%llu)",
                eng.info().mtp_depth, etau,
                static_cast<unsigned long long>(es.mtp_accepted),
                static_cast<unsigned long long>(es.mtp_drafted));
  }
  std::printf("\n");

  for (const auto& sq : seqs) {
    std::string g;
    for (int32_t id : sq.gen) g += std::format("{},", id);
    std::printf("  %s: prompt %zu, gen [%s]\n", sq.name.c_str(), sq.prompt.size(), g.c_str());
  }

  if (has_opt(opt, "tokens-out")) {
    for (size_t i = 0; i < seqs.size(); ++i) {
      const std::string p = std::format("{}.{}.tok", get_opt(opt, "tokens-out"), i);
      std::ofstream f(platform::utf8_path(p));
      if (!f) fail("mistral5: cannot write '{}'", p);
      for (size_t k = 0; k < seqs[i].prompt.size(); ++k) f << (k ? "," : "") << seqs[i].prompt[k];
      for (int32_t id : seqs[i].gen) f << "," << id;
      f << "\n";
    }
  }

  if (has_opt(opt, "logits-out")) {
    for (size_t i = 0; i < seqs.size(); ++i) {
      const std::string p = std::format("{}.{}.f32", get_opt(opt, "logits-out"), i);
      std::ofstream f(platform::utf8_path(p), std::ios::binary);
      if (!f) fail("mistral5: cannot write '{}'", p);
      for (const auto& r : seqs[i].logits) {
        f.write(reinterpret_cast<const char*>(r.data()), static_cast<std::streamsize>(r.size() * sizeof(float)));
      }
    }
  }

  int fails = 0;
  if (has_opt(opt, "kl-ref")) {
    const auto refs = split_str(get_opt(opt, "kl-ref"), ',');
    if (refs.size() != seqs.size()) fail("mistral5: --kl-ref needs one file per prompt");
    for (size_t i = 0; i < seqs.size(); ++i) {
      std::ifstream f(platform::utf8_path(refs[i]), std::ios::binary);
      if (!f) fail("mistral5: cannot read '{}'", refs[i]);
      const size_t V = seqs[i].logits.empty() ? 0 : seqs[i].logits[0].size();
      std::vector<float> rb(V);
      double sum = 0.0, mx = 0.0;
      size_t n = 0, agree = 0;
      for (size_t p = 0; p < seqs[i].logits.size(); ++p) {
        if (V == 0 || !f.read(reinterpret_cast<char*>(rb.data()), static_cast<std::streamsize>(V * sizeof(float)))) break;
        const KlMetric k = compute_kl(rb.data(), seqs[i].logits[p].data(), V);
        sum += k.kl;
        mx = std::max(mx, k.kl);
        ++n;
        if (k.am == k.ar) ++agree;
      }
      const bool ok = n > 0 && (sum / static_cast<double>(n)) <= 1e-3;
      fails += !ok;
      std::printf("%s kl-ref %s: %zu pos, KL mean %.3g max %.3g, argmax %zu/%zu\n",
                  ok ? "ok  " : "FAIL", refs[i].c_str(), n, n ? sum / static_cast<double>(n) : 0.0, mx, agree, n);
    }
  }

  if (has_bench) {
    double best_tps = 0.0;
    for (int rep = 0; rep < reps; ++rep) {
      eng.reset_stats();
      const DecodeSeqResult br =
          run_decode_sequence(eng, seqs[0].prompt, bench_n, use_spec, false, nullptr, nullptr, nullptr);
      const double tps = br.gen_sec > 0.0 ? static_cast<double>(br.produced) / br.gen_sec : 0.0;
      best_tps = std::max(best_tps, tps);
      const EngineStats bes = eng.stats();
      std::printf("bench #%d: %d tok in %.3f s = %.2f tok/s", rep, br.produced, br.gen_sec, tps);
      if (bes.mtp_windows > 0) {
        std::printf(" (E[tau]=%.2f)", 1.0 + static_cast<double>(bes.mtp_accepted) / static_cast<double>(bes.mtp_windows));
      }
      std::printf("\n");
    }
    if (reps > 1) std::printf("bench best-of-%d: %.2f tok/s\n", reps, best_tps);
  }
  return fails ? 2 : 0;
}

void validate_mistral5_prefill_opts(const std::map<std::string, std::string>& opt) {
  static constexpr const char* kUnsupportedPrefillOpts[] = {
      "check-chunks", "check-together", "check-mixed", "check-window",
      "debug-layers", "kl-dump", "auto-size", "sub", "bufs",
      "workspace-gb", "idx", "attn", "logit-rows", "sel-rows", "single", "check",
  };
  for (const char* k : kUnsupportedPrefillOpts) {
    if (has_opt(opt, k)) {
      fail("mistral5 prefill: --{} is not supported on mistral5 models (supported checks: --kl-ref, --logits-out, --decode-check N)", k);
    }
  }
  if (has_opt(opt, "prompts")) {
    const auto pf = split_str(get_opt(opt, "prompts"), ',');
    if (pf.empty()) {
      fail("mistral5 prefill: --prompts must specify at least one token file");
    }
    if (has_opt(opt, "kl-ref")) {
      const auto rf = split_str(get_opt(opt, "kl-ref"), ',');
      if (rf.size() != pf.size()) {
        fail("mistral5 prefill: --kl-ref needs one file per prompt ({} ref vs {} prompt)", rf.size(), pf.size());
      }
    }
  }
  if (has_opt(opt, "decode-check")) {
    const int tail_n = cli::parse_strict_int(get_opt(opt, "decode-check"), "--decode-check");
    if (tail_n < 1) {
      fail("mistral5 prefill: --decode-check {} must be >= 1", tail_n);
    }
  }
  const bool keep = has_opt(opt, "logits-out") || has_opt(opt, "kl-ref");
  const int reps = has_opt(opt, "bench") ? cli::parse_strict_int(get_opt(opt, "bench"), "--bench")
                   : (has_opt(opt, "reps") ? cli::parse_strict_int(get_opt(opt, "reps"), "--reps") : (keep ? 0 : 1));
  if (reps < 0) fail("mistral5: --bench/--reps must be >= 0, got {}", reps);
  if (reps == 0 && !keep && !has_opt(opt, "decode-check")) {
    fail("mistral5 prefill: nothing to execute (--bench 0 with no --kl-ref, --logits-out, or --decode-check)");
  }
}

int run_cli_prefill(const gguf::ModelFiles& mf, const model::ModelBinding& mb,
                    const std::map<std::string, std::string>& opt) {
  if (!has_opt(opt, "prompts")) {
    fail("usage: vx prefill <mistral5.gguf> --prompts FILE[,FILE..] [--bench N] [--chunk C] [options]");
  }
  validate_mistral5_prefill_opts(opt);
  const auto files = split_str(get_opt(opt, "prompts"), ',');
  if (files.empty()) {
    fail("mistral5 prefill: --prompts must specify at least one token file");
  }
  std::vector<std::vector<int32_t>> prompts;
  size_t longest = 0;
  for (const auto& f : files) {
    auto ids = read_token_file(f);
    if (ids.empty()) fail("mistral5: prompt '{}' has no tokens", f);
    longest = std::max(longest, ids.size());
    prompts.push_back(std::move(ids));
  }
  if (has_opt(opt, "decode-check")) {
    const int tail_n = cli::parse_strict_int(get_opt(opt, "decode-check"), "--decode-check");
    for (size_t i = 0; i < prompts.size(); ++i) {
      if (static_cast<size_t>(tail_n) >= prompts[i].size()) {
        fail("mistral5 prefill: --decode-check {} must be < prompt '{}' length ({})", tail_n, files[i], prompts[i].size());
      }
    }
  }

  const int default_ctx = static_cast<int>(longest) + 64;
  Mistral5Config c = config_from_opts(opt, 2, default_ctx, 0);
  if (has_opt(opt, "decode-check") && c.max_requests < 2) {
    fail("mistral5 prefill: --decode-check requires at least --slots 2 (got {})", c.max_requests);
  }
  Mistral5Engine eng(mf, mb, c);
  std::printf("%s", eng.info().load_report.c_str());

  const bool keep = has_opt(opt, "logits-out") || has_opt(opt, "kl-ref");
  int fails = 0;
  int checks_expected = 0;
  int checks_executed = 0;
  if (has_opt(opt, "kl-ref")) checks_expected += static_cast<int>(prompts.size());
  if (has_opt(opt, "decode-check")) checks_expected += static_cast<int>(prompts.size());

  if (keep) {
    std::vector<std::vector<std::vector<float>>> all_lg(prompts.size());
    for (size_t i = 0; i < prompts.size(); ++i) {
      const int sl = eng.open_slot();
      int32_t next_tok = -1;
      const double t0 = now_sec();
      eng.prefill(sl, prompts[i], false, nullptr, &next_tok, true, &all_lg[i]);
      const double dt = now_sec() - t0;
      eng.close_slot(sl);
      std::printf("prefill %s: %zu tok in %.3f s = %.1f tok/s, next=%d\n",
                  files[i].c_str(), prompts[i].size(), dt, dt > 0.0 ? prompts[i].size() / dt : 0.0, next_tok);
    }
    if (has_opt(opt, "logits-out")) {
      for (size_t i = 0; i < prompts.size(); ++i) {
        const std::string p = std::format("{}.{}.f32", get_opt(opt, "logits-out"), i);
        std::ofstream f(platform::utf8_path(p), std::ios::binary);
        for (const auto& row : all_lg[i]) {
          f.write(reinterpret_cast<const char*>(row.data()), static_cast<std::streamsize>(row.size() * sizeof(float)));
        }
      }
    }
    if (has_opt(opt, "kl-ref")) {
      const auto refs = split_str(get_opt(opt, "kl-ref"), ',');
      if (refs.size() != prompts.size()) fail("mistral5: --kl-ref needs one file per prompt");
      for (size_t i = 0; i < prompts.size(); ++i) {
        std::ifstream f(platform::utf8_path(refs[i]), std::ios::binary);
        if (!f) fail("mistral5: cannot read '{}'", refs[i]);
        const size_t V = all_lg[i].empty() ? 0 : all_lg[i][0].size();
        std::vector<float> rb(V);
        double sum = 0.0, mx = 0.0;
        size_t n = 0, agree = 0;
        for (size_t p = 0; p < all_lg[i].size(); ++p) {
          if (V == 0 || !f.read(reinterpret_cast<char*>(rb.data()), static_cast<std::streamsize>(V * sizeof(float)))) break;
          const KlMetric k = compute_kl(rb.data(), all_lg[i][p].data(), V);
          sum += k.kl;
          mx = std::max(mx, k.kl);
          ++n;
          if (k.am == k.ar) ++agree;
        }
        const bool ok = n == all_lg[i].size() && n > 0 && (sum / static_cast<double>(n)) <= 1e-3;
        fails += !ok;
        ++checks_executed;
        std::printf("%s kl-ref %s: %zu pos, KL mean %.3g max %.3g, argmax %zu/%zu\n",
                    ok ? "ok  " : "FAIL", refs[i].c_str(), n, n ? sum / static_cast<double>(n) : 0.0, mx, agree, n);
      }
    }
  }

  const int reps = has_opt(opt, "bench") ? cli::parse_strict_int(get_opt(opt, "bench"), "--bench")
                   : (has_opt(opt, "reps") ? cli::parse_strict_int(get_opt(opt, "reps"), "--reps") : (keep ? 0 : 1));
  if (reps < 0) fail("mistral5: --bench/--reps must be >= 0, got {}", reps);
  for (size_t i = 0; i < prompts.size() && reps > 0; ++i) {
    // 1 warmup when reps >= 2
    if (reps >= 2) {
      const int sl = eng.open_slot();
      int32_t dummy = -1;
      eng.prefill(sl, prompts[i], false, nullptr, &dummy, false, nullptr);
      eng.close_slot(sl);
    }
    double best_tps = 0.0;
    for (int r = 0; r < reps; ++r) {
      const int sl = eng.open_slot();
      int32_t next_tok = -1;
      const double t0 = now_sec();
      eng.prefill(sl, prompts[i], false, nullptr, &next_tok, false, nullptr);
      const double dt = now_sec() - t0;
      const double tps = dt > 0.0 ? static_cast<double>(prompts[i].size()) / dt : 0.0;
      best_tps = std::max(best_tps, tps);
      eng.close_slot(sl);
      std::printf("bench %s #%d: %zu tok in %.3f s = %.1f tok/s (next=%d)\n",
                  files[i].c_str(), r, prompts[i].size(), dt, tps, next_tok);
      std::fflush(stdout);
    }
    if (reps > 1) {
      std::printf("bench %s best-of-%d: %.1f tok/s\n", files[i].c_str(), reps, best_tps);
    }
  }

  if (has_opt(opt, "decode-check")) {
    const int tail_n = cli::parse_strict_int(get_opt(opt, "decode-check"), "--decode-check");
    for (size_t i = 0; i < prompts.size(); ++i) {
      const auto& p = prompts[i];
      const int s1 = eng.open_slot();
      const int s2 = eng.open_slot();
      std::vector<float> lg1, lg2;
      int32_t am1 = -1, am2 = -1;
      eng.prefill(s1, p, true, &lg1, &am1, false, nullptr);
      const std::vector<int32_t> head(p.begin(), p.end() - tail_n);
      eng.prefill(s2, head, false, nullptr, nullptr, false, nullptr);
      for (size_t k = p.size() - static_cast<size_t>(tail_n); k < p.size(); ++k) {
        StepOut so;
        eng.decode_batch({{s2, p[k], k + 1 == p.size()}}, so);
        am2 = so.argmax[0];
        if (k + 1 == p.size()) lg2 = std::move(so.logits[0]);
      }
      const KlMetric kl = compute_kl(lg1.data(), lg2.data(), lg1.size());
      const bool ok = (am1 == am2 && kl.kl < 1e-3);
      fails += !ok;
      ++checks_executed;
      std::printf("%s decode-check %s (tail=%d): argmax_pf=%d argmax_dec=%d KL=%.3e\n",
                  ok ? "ok  " : "FAIL", files[i].c_str(), tail_n, am1, am2, kl.kl);
      eng.close_slot(s1);
      eng.close_slot(s2);
    }
  }

  if (checks_executed != checks_expected) {
    fail("mistral5 prefill: executed {}/{} requested verification checks", checks_executed, checks_expected);
  }
  std::printf("prefill: %d failure(s)\n", fails);
  return fails ? 2 : 0;
}

}  // namespace vx::mistral5
