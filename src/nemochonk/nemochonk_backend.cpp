#include "nemochonk/nemochonk_backend.h"
#include "nemochonk/nemochonk_engine.h"

#include <algorithm>
#include <cctype>
#include <chrono>
#include <cstdio>
#include <format>
#include <map>
#include <mutex>
#include <string>
#include <vector>

#include "core/error.h"
#include "core/json.h"
#include "plan/vram_plan_cli.h"
#include "spec/philox.h"
#include "spec/sampler.h"

namespace vx::nemochonk {
namespace {

int parse_opt_int(const std::map<std::string, std::string>& opt, const std::string& k, int dflt) {
  auto it = opt.find(k);
  if (it == opt.end() || it->second.empty()) return dflt;
  try {
    return std::stoi(it->second);
  } catch (...) {
    return dflt;
  }
}

double parse_opt_double(const std::map<std::string, std::string>& opt, const std::string& k, double dflt) {
  auto it = opt.find(k);
  if (it == opt.end() || it->second.empty()) return dflt;
  try {
    return std::stod(it->second);
  } catch (...) {
    return dflt;
  }
}

double ms_since(std::chrono::steady_clock::time_point t0) {
  return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
}

class NemoChonkBackend final : public serve::Backend {
 public:
  NemoChonkBackend(const gguf::ModelFiles& mf, const model::ModelBinding& mb,
                   const std::map<std::string, std::string>& opt, std::string& notes) {
    EngineConfig cfg;
    cfg.device = parse_opt_int(opt, "device", 0);
    if (auto it = opt.find("stages"); it != opt.end() && !it->second.empty() && it->second != "auto" && it->second != "AUTO") {
      if (it->second.find(',') != std::string::npos || it->second.find(';') != std::string::npos) {
        fail("nemochonk backend currently supports single-GPU stages only (got --stages '{}')", it->second);
      }
      cfg.device = parse_opt_int(opt, "stages", cfg.device);
    }
    cfg.max_slots = std::max(1, parse_opt_int(opt, "slots", parse_opt_int(opt, "requests", parse_opt_int(opt, "max-requests", 2))));
    cfg.max_context = std::max(256, parse_opt_int(opt, "ctx", parse_opt_int(opt, "max-context", 8192)));
    cfg.prefill_chunk = std::max(1, parse_opt_int(opt, "prefill-chunk", 2048));
    cfg.cpu_threads = parse_opt_int(opt, "threads", parse_opt_int(opt, "cpus", 0));

    std::string mode_norm = "default";
    if (auto it = opt.find("mode"); it != opt.end() && !it->second.empty()) {
      mode_norm = it->second;
      for (char& ch : mode_norm) ch = static_cast<char>(std::tolower(static_cast<unsigned char>(ch)));
      if (mode_norm == "exact") {
        cfg.trunk_q8 = 0;
        cfg.kv_fp32 = true;
      } else if (mode_norm != "default") {
        fail("nemochonk backend: unsupported --mode '{}' (supported: default, exact)", it->second);
      }
    }

    const double margin_gb = parse_opt_double(opt, "vram-margin-gb", -1.0);
    if (margin_gb >= 0.0) cfg.vram_margin_bytes = static_cast<uint64_t>(margin_gb * 1024.0 * 1024.0 * 1024.0);
    const double exp_gb = parse_opt_double(opt, "expert-vram-gb", -1.0);
    if (exp_gb >= 0.0) cfg.expert_vram_bytes = static_cast<int64_t>(exp_gb * 1024.0 * 1024.0 * 1024.0);
    if (auto it = opt.find("kv"); it != opt.end() && it->second == "f32") cfg.kv_fp32 = true;
    if (opt.count("no-drafter") > 0) cfg.mtp_draft_k = 0;
    else if (auto it = opt.find("draft"); it != opt.end() && !it->second.empty()) {
      const auto parsed = plan::parse_cli_draft_nodes(std::string_view(it->second));
      cfg.mtp_draft_k = parsed.has_value() ? std::clamp(*parsed, 0, 4) : -1;
    }
    const double draft_conf = parse_opt_double(opt, "draft-conf", -1.0);
    if (draft_conf >= 0.0) cfg.mtp_p_min = static_cast<float>(std::clamp(draft_conf, 0.0, 1.0));

    eng_ = std::make_unique<Engine>(mf, mb, cfg);
    const EngineStats es = eng_->stats();
    const EngineConfig& ecfg = eng_->config();
    const int eff_k = ecfg.mtp_draft_k;
    const float eff_pmin = ecfg.mtp_p_min;

    info_.name = es.trunk_quantized_q8 ? "nemochonk-cuda-q8+cpu" : "nemochonk-cuda-native+cpu";
    info_.n_vocab = mb.hp.n_vocab;
    if (const auto* eos_kv = mf.kv("tokenizer.ggml.eos_token_id")) {
      info_.eos.push_back(static_cast<int32_t>(eos_kv->as_int()));
    }
    if (info_.eos.empty()) info_.eos.push_back(2);
    info_.max_slots = ecfg.max_slots;
    info_.max_context = ecfg.max_context;
    info_.max_rows = std::max(ecfg.max_slots, es.mtp_active ? (eff_k + 1) : 1);
    info_.prefill_rows = ecfg.prefill_chunk;
    info_.device_sampler = false;
    info_.drafter = es.mtp_active;
    info_.snapshots = true;
    info_.offloading = true;
    info_.kv_mode = ecfg.kv_fp32 ? KvMode::F32 : KvMode::F16;
    info_.mode = (!es.trunk_quantized_q8 && ecfg.kv_fp32 && mode_norm == "exact") ? "exact" : "default";
    info_.auto_draft_nodes = es.mtp_active ? eff_k : 0;
    info_.auto_draft_conf = es.mtp_active ? eff_pmin : 0.0f;

    int n_mqa = 0;
    for (int kv : mb.hp.n_head_kv_arr) {
      if (kv > 0) ++n_mqa;
    }
    const uint64_t kv_elem = ecfg.kv_fp32 ? 4ull : 2ull;
    info_.kv_bytes_per_token =
        static_cast<uint64_t>(n_mqa + (es.mtp_active ? 1 : 0)) *
        (2ull * mb.hp.n_head_kv * mb.hp.key_length + mb.hp.indexer_key_length) * kv_elem;
    const uint64_t per_slot_total = es.state_vram_bytes / static_cast<uint64_t>(std::max(1, ecfg.max_slots));
    const uint64_t per_slot_kv =
        static_cast<uint64_t>(n_mqa) * static_cast<uint64_t>(ecfg.max_context) *
        (2ull * mb.hp.n_head_kv * mb.hp.key_length + mb.hp.indexer_key_length) * kv_elem;
    const uint64_t mtp_fixed = es.mtp_active ? (static_cast<uint64_t>(mb.hp.n_embd) * sizeof(float)) : 0ull;
    info_.snapshot_bytes = ((per_slot_total > per_slot_kv) ? (per_slot_total - per_slot_kv) : 0ull) + mtp_fixed;
    if (mb.bytes.routed_expert > 0) {
      info_.expert_residency = std::min(1.0, static_cast<double>(es.expert_cache_vram_bytes) /
                                                 static_cast<double>(mb.bytes.routed_expert));
    }

    notes += std::format(
        "NemoChonk hybrid engine: trunk={} ({:.2f} GiB VRAM), state={:.2f} GiB ({} slots x {} ctx, KV {}), "
        "hot-expert cache={} slots ({:.2f} GiB VRAM), mtp={} ({:.2f} GiB VRAM), output={}\n",
        es.trunk_quantized_q8 ? "Q8_0-dp4a" : "native",
        static_cast<double>(es.dense_vram_bytes) / (1024.0 * 1024.0 * 1024.0),
        static_cast<double>(es.state_vram_bytes) / (1024.0 * 1024.0 * 1024.0),
        ecfg.max_slots, ecfg.max_context, ecfg.kv_fp32 ? "F32" : "F16",
        es.expert_cache_slots,
        static_cast<double>(es.expert_cache_vram_bytes) / (1024.0 * 1024.0 * 1024.0),
        es.mtp_active ? std::format("blk.{}(k={},p>={:.2f})", mb.hp.n_layer, eff_k, eff_pmin) : std::string("off"),
        static_cast<double>(es.mtp_vram_bytes) / (1024.0 * 1024.0 * 1024.0),
        es.output_on_host ? "host-RAM" : "VRAM");
  }

  const serve::BackendInfo& info() const override { return info_; }

  int open() override { return eng_->open_slot(); }
  void close(int slot) override { eng_->close_slot(slot); }
  int position(int slot) const override { return eng_->position(slot); }

  void prefill(std::vector<serve::PrefillItem>& items) override {
    const auto t0 = std::chrono::steady_clock::now();
    size_t n_toks = 0;
    for (auto& it : items) {
      if (it.tokens.empty()) continue;
      if (eng_->position(it.slot) + static_cast<int>(it.tokens.size()) > info_.max_context) {
        fail_request(it.slot, "nemochonk: prompt exceeds max_context ({})", info_.max_context);
      }
      auto z = eng_->prefill(it.slot, it.tokens, it.want_logits);
      if (it.want_logits) it.logits = std::move(z);
      n_toks += it.tokens.size();
    }
    const double dt = ms_since(t0);
    std::lock_guard<std::mutex> lk(stat_mu_);
    st_.prefill_tokens += n_toks;
    st_.prefill_ms += dt;
  }

  void decode(std::vector<serve::DecodeItem>& items) override {
    const auto t0 = std::chrono::steady_clock::now();
    size_t total_emitted = 0;
    for (auto& it : items) {
      it.error_status = 0;
      it.error_msg.clear();
      it.out.clear();
      it.logprobs.clear();
      it.flags = 0;
      try {
        const int pos0 = eng_->position(it.slot);
        if (pos0 + 1 > info_.max_context) {
          fail_request(it.slot, "nemochonk: context full ({})", info_.max_context);
        }
        const auto& sc = *it.cfg;
        const bool has_pen = (sc.penalty_last_n != 0) &&
                             (sc.repeat_penalty != 1.0f || sc.presence_penalty != 0.0f || sc.frequency_penalty != 0.0f);
        const bool pure_greedy = sc.greedy() && !sc.grammar && !has_pen && sc.dry_multiplier <= 0.0f &&
                                 sc.logit_bias.empty() && sc.top_nsigma <= 0.0f && sc.xtc_probability <= 0.0f &&
                                 it.want_top_logprobs < 0;

        int max_k = 0;
        if (eng_->has_mtp() && it.policy.max_nodes > 0) {
          max_k = std::min(it.policy.max_nodes, eng_->config().mtp_draft_k);
          if (it.max_tokens_rem > 0) max_k = std::min(max_k, std::max(0, it.max_tokens_rem - 1));
          max_k = std::min(max_k, std::max(0, info_.max_context - pos0 - 1));
        }

        if (pure_greedy) {
          spec::SamplerState st_cur = spec::advance(*it.st, sc, it.root);
          if (max_k > 0) {
            it.out = eng_->decode_spec_greedy(it.slot, it.root, max_k);
            // Advance sampler state for all accepted draft tokens (not the final bonus token, which becomes next root)
            for (size_t i = 0; i + 1 < it.out.size(); ++i) {
              st_cur = spec::advance(st_cur, sc, it.out[i]);
            }
          } else {
            const int32_t tok = eng_->decode_one_argmax(it.slot, it.root);
            it.out.assign(1, tok);
          }
          *it.st = st_cur.committed();
          total_emitted += it.out.size();
        } else if (max_k > 0) {
          // 100% lossless speculative sampling (exact point-mass rejection sampling for any temp/min_p/top_p/grammar!)
          spec::SamplerState st_cur = spec::advance(*it.st, sc, it.root);
          SpecVerifyBatch vb = eng_->spec_draft_and_verify(it.slot, it.root, max_k);
          struct SpecAbortGuard {
            Engine* eng = nullptr;
            int slot = -1;
            bool committed = false;
            ~SpecAbortGuard() {
              if (!committed && eng) {
                try {
                  eng->spec_abort(slot);
                } catch (...) {
                }
              }
            }
          } abort_guard{eng_.get(), it.slot, false};
          const int n_dft = static_cast<int>(vb.drafts.size());
          const int32_t V = info_.n_vocab;
          spec::PhiloxDecider dec(it.seed);
          std::vector<float> z_masked;

          auto build_dist = [&](const float* z_row, const spec::SamplerState& st) -> spec::Dist {
            if (it.want_top_logprobs >= 0) {
              z_masked.assign(z_row, z_row + V);
              spec::apply_mask_and_penalties(z_masked, sc, st);
              return spec::truncate_softmax(z_masked, sc);
            }
            return spec::make_dist(z_row, V, sc, st);
          };

          int accepted = 0;
          int32_t bonus_tok = -1;
          for (int i = 0; i < n_dft; ++i) {
            const float* z_row = vb.target_logits.data() + static_cast<size_t>(i) * V;
            const spec::Dist p = build_dist(z_row, st_cur);
            const int32_t d_tok = vb.drafts[static_cast<size_t>(i)];
            bool ok = false;
            if (sc.greedy()) {
              const int32_t tgt = p.argmax();
              if (tgt == d_tok) {
                ok = true;
              } else {
                bonus_tok = tgt;
              }
            } else {
              const double pd = p.prob(d_tok);
              const double u = spec::uniform(it.seed, pos0 + 1 + i, i, 0, spec::Draw::Accept);
              if (u < pd) {
                ok = true;
              } else {
                // Exact residual distribution: p(x) / (1 - p(d)) for x != d, 0 for x == d.
                spec::Dist res;
                res.tok.reserve(p.tok.size());
                res.p.reserve(p.p.size());
                double rsum = 0.0;
                for (size_t j = 0; j < p.tok.size(); ++j) {
                  if (p.tok[j] == d_tok) continue;
                  res.tok.push_back(p.tok[j]);
                  res.p.push_back(p.p[j]);
                  rsum += p.p[j];
                }
                if (rsum > 0.0) {
                  for (double& rp : res.p) rp /= rsum;
                  bonus_tok = res.tok[static_cast<size_t>(dec.pick(res, pos0 + 1 + i, i, 0, spec::Draw::Residual))];
                } else {
                  bonus_tok = d_tok;
                }
              }
            }
            if (ok) {
              it.out.push_back(d_tok);
              if (it.want_top_logprobs >= 0) {
                it.logprobs.push_back(
                    serve::compute_token_logprob(z_masked.data(), z_masked.size(), d_tok, it.want_top_logprobs));
              }
              st_cur = spec::advance(st_cur, sc, d_tok);
              ++accepted;
            } else {
              it.out.push_back(bonus_tok);
              if (it.want_top_logprobs >= 0) {
                it.logprobs.push_back(
                    serve::compute_token_logprob(z_masked.data(), z_masked.size(), bonus_tok, it.want_top_logprobs));
              }
              break;
            }
          }
          if (accepted == n_dft) {
            const float* z_last = vb.target_logits.data() + static_cast<size_t>(n_dft) * V;
            const spec::Dist p_last = build_dist(z_last, st_cur);
            bonus_tok = p_last.tok[static_cast<size_t>(dec.pick(p_last, pos0 + 1 + n_dft, n_dft, 0, spec::Draw::Plain))];
            it.out.push_back(bonus_tok);
            if (it.want_top_logprobs >= 0) {
              it.logprobs.push_back(
                  serve::compute_token_logprob(z_masked.data(), z_masked.size(), bonus_tok, it.want_top_logprobs));
            }
          }
          eng_->spec_commit(it.slot, accepted);
          abort_guard.committed = true;
          *it.st = st_cur.committed();
          total_emitted += it.out.size();
        } else {
          const spec::SamplerState after = spec::advance(*it.st, sc, it.root);
          std::vector<float> z = eng_->decode_one(it.slot, it.root);

          spec::Dist p;
          if (it.want_top_logprobs >= 0) {
            spec::apply_mask_and_penalties(z, sc, after);
            p = spec::truncate_softmax(z, sc);
          } else {
            p = spec::make_dist(z.data(), static_cast<int32_t>(z.size()), sc, after);
          }
          spec::PhiloxDecider dec(it.seed);
          const int32_t pos = eng_->position(it.slot);
          const int32_t tok = p.tok[static_cast<size_t>(dec.pick(p, pos, 0, 0, spec::Draw::Plain))];

          it.out.assign(1, tok);
          if (it.want_top_logprobs >= 0) {
            it.logprobs.push_back(serve::compute_token_logprob(z.data(), z.size(), tok, it.want_top_logprobs));
          }
          *it.st = after.committed();
          total_emitted += 1;
        }
      } catch (const ResourceExhaustedError& re) {
        it.error_status = re.http_status;
        it.error_msg = re.what();
        it.out.clear();
      } catch (const RequestError& re) {
        it.error_status = re.http_status;
        it.error_msg = re.what();
        it.out.clear();
      } catch (const std::exception& e) {
        it.error_status = 500;
        it.error_msg = e.what();
        it.out.clear();
      }
    }
    const double dt = ms_since(t0);
    const EngineStats es = eng_->stats();
    std::lock_guard<std::mutex> lk(stat_mu_);
    st_.windows++;
    st_.decode_rows += total_emitted;
    st_.decode_ms += dt;
    st_.misses = es.expert_misses;
  }

  serve::SnapshotId snapshot(int slot) override {
    const auto t0 = std::chrono::steady_clock::now();
    SlotSnapshot snap = eng_->save_slot(slot);
    const serve::SnapshotId id = next_snap_++;
    snaps_[id] = std::move(snap);
    {
      std::lock_guard<std::mutex> lk(stat_mu_);
      st_.snapshots++;
      st_.snapshot_ms += ms_since(t0);
    }
    return id;
  }

  bool restore(serve::SnapshotId id, int slot) override {
    auto it = snaps_.find(id);
    if (it == snaps_.end()) return false;
    const auto t0 = std::chrono::steady_clock::now();
    eng_->load_slot(slot, it->second);
    {
      std::lock_guard<std::mutex> lk(stat_mu_);
      st_.restores++;
      st_.restore_ms += ms_since(t0);
    }
    return true;
  }

  void drop(serve::SnapshotId id) override { snaps_.erase(id); }

  int snapshot_position(serve::SnapshotId id) const override {
    auto it = snaps_.find(id);
    return it == snaps_.end() ? -1 : it->second.pos;
  }

  serve::BackendStats stats() const override {
    std::lock_guard<std::mutex> lk(stat_mu_);
    return st_;
  }

  std::string status_json() const override {
    const EngineStats es = eng_->stats();
    const uint64_t total_exp = es.expert_hits + es.expert_misses;
    const double hit_rate = total_exp > 0 ? static_cast<double>(es.expert_hits) / static_cast<double>(total_exp) : 0.0;
    const double mtp_acc_rate = es.mtp_drafted > 0 ? static_cast<double>(es.mtp_accepted) / static_cast<double>(es.mtp_drafted) : 0.0;
    return std::format(
        "{{\"arch\":\"nemochonk\",\"trunk_q8\":{},\"output_on_host\":{},\"dense_vram_bytes\":{},"
        "\"state_vram_bytes\":{},\"expert_cache_slots\":{},\"expert_cache_vram_bytes\":{},"
        "\"expert_hits\":{},\"expert_misses\":{},\"expert_hit_rate\":{:.4f},"
        "\"mtp_active\":{},\"mtp_vram_bytes\":{},\"mtp_drafted\":{},\"mtp_accepted\":{},\"mtp_accept_rate\":{:.4f}}}",
        es.trunk_quantized_q8 ? "true" : "false",
        es.output_on_host ? "true" : "false",
        es.dense_vram_bytes,
        es.state_vram_bytes,
        es.expert_cache_slots,
        es.expert_cache_vram_bytes,
        es.expert_hits,
        es.expert_misses,
        hit_rate,
        es.mtp_active ? "true" : "false",
        es.mtp_vram_bytes,
        es.mtp_drafted,
        es.mtp_accepted,
        mtp_acc_rate);
  }

 private:
  std::unique_ptr<Engine> eng_;
  serve::BackendInfo info_;
  mutable std::mutex stat_mu_;
  serve::BackendStats st_;
  std::map<serve::SnapshotId, SlotSnapshot> snaps_;
  serve::SnapshotId next_snap_ = 1;
};

}  // namespace

std::unique_ptr<serve::Backend> make_nemochonk_backend(
    const gguf::ModelFiles& mf,
    const model::ModelBinding& mb,
    const std::map<std::string, std::string>& opt,
    std::string& notes) {
  return std::make_unique<NemoChonkBackend>(mf, mb, opt, notes);
}

}  // namespace vx::nemochonk
