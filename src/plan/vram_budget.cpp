#include "plan/vram_budget.h"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <mutex>
#include <string>
#include <string_view>
#include <unordered_map>

#include "core/ggml_types.h"
#include "gguf/gguf.h"
#include "gpu/engine.h"
#include "kern/registry.h"
#include "model/qwen4exp.h"
#include "plan/ledger.h"
#include "prefill/host_plan.h"

#if defined(_WIN32)
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#endif

namespace vx::plan {

uint64_t dense_rq_savings_bytes(uint64_t q8_0_bytes, DenseRqAuto target) {
  if (q8_0_bytes == 0) return 0;
  // Q8_0 = 34 B / 32 elems (272 B / 256 elems):
  //   Q6_K = 210 B / 256 elems (saves 62 / 272 = 22.79%)
  //   Q5_K = 176 B / 256 elems (saves 96 / 272 = 35.29%)
  //   Q4_K = 144 B / 256 elems (saves 128 / 272 = 47.06%)
  switch (target) {
    case DenseRqAuto::Q6_K: return (q8_0_bytes * 62ULL) / 272ULL;
    case DenseRqAuto::Q5_K: return (q8_0_bytes * 96ULL) / 272ULL;
    case DenseRqAuto::Q4_K: return (q8_0_bytes * 128ULL) / 272ULL;
    case DenseRqAuto::None: break;
  }
  return 0;
}

const char* dense_rq_env_str(DenseRqAuto target) {
  switch (target) {
    case DenseRqAuto::Q6_K: return "q6k";
    case DenseRqAuto::Q5_K: return "q5k";
    case DenseRqAuto::Q4_K: return "q4k";
    case DenseRqAuto::None: break;
  }
  return "";
}

VramBudgetPlan compute_vram_budget_plan(const VramBudgetInput& in) {
  VramBudgetPlan p{};
  p.kv_mode = in.kv_explicit ? in.explicit_kv_mode : (in.exact_mode ? KvMode::F32 : KvMode::F16);
  p.gdn_fp16 = in.gdn_fp16_explicit ? in.explicit_gdn_fp16 : false;
  p.pf_1buf = in.pf_bufs_explicit ? in.explicit_pf_1buf : false;
  p.dflash2_host_emb = in.dflash2_host_emb_explicit ? in.explicit_dflash2_host_emb : false;
  p.dflash2_host_cb = in.dflash2_host_cb_explicit ? in.explicit_dflash2_host_cb : false;
  p.dflash2_q4 = in.dflash2_q4_explicit ? ((in.cc_major > 0 && in.cc_major < 7) ? 0 : in.explicit_dflash2_q4) : 0;
  p.dflash2_prefer_128k = true;

  auto cur_kv_bytes = [&]() -> uint64_t {
    if (p.kv_mode == KvMode::Q4 && in.kv_q4_bytes > 0) return in.kv_q4_bytes;
    if (p.kv_mode == KvMode::Int8 && in.kv_int8_bytes > 0) return in.kv_int8_bytes;
    if (p.kv_mode == KvMode::K32V16) {
      return in.kv_k32_bytes > 0 ? in.kv_k32_bytes : ((in.kv_fp16_bytes * 3ULL) / 2ULL);
    }
    if (p.kv_mode == KvMode::F32) {
      return in.kv_f32_bytes > 0 ? in.kv_f32_bytes : (in.kv_fp16_bytes * 2ULL);
    }
    return in.kv_fp16_bytes;
  };
  auto cur_gdn_bytes = [&]() -> uint64_t {
    return (p.gdn_fp16 && in.gdn_state_fp16_bytes > 0) ? in.gdn_state_fp16_bytes : in.gdn_state_fp32_bytes;
  };
  auto cur_draft_bytes = [&]() -> uint64_t {
    if (in.draft_full_bytes == 0) return 0ULL;
    uint64_t d = in.draft_full_bytes;
    if (p.dflash2_host_emb) d = (d > in.draft_emb_savings) ? (d - in.draft_emb_savings) : 0ULL;
    if (p.dflash2_host_cb) d = (d > in.draft_cb_savings) ? (d - in.draft_cb_savings) : 0ULL;
    const bool split_savings = (in.draft_q4_savings > 0 || in.draft_head64k_savings > 0 ||
                                in.explicit_draft_q4_savings > 0 || in.draft_q4_head64k_savings == 0);
    if (split_savings) {
      if (p.dflash2_q4 != 0) {
        const uint64_t q4_s = in.dflash2_q4_explicit ? in.explicit_draft_q4_savings : in.draft_q4_savings;
        d = (d > q4_s) ? (d - q4_s) : 0ULL;
      }
      if (!p.dflash2_prefer_128k && !in.dflash2_vocab_explicit) {
        d = (d > in.draft_head64k_savings) ? (d - in.draft_head64k_savings) : 0ULL;
      }
    } else if (p.dflash2_q4 != 0 || !p.dflash2_prefer_128k) {
      d = (d > in.draft_q4_head64k_savings) ? (d - in.draft_q4_head64k_savings) : 0ULL;
    }
    return d;
  };
  auto cur_pf_bytes = [&]() -> uint64_t {
    if (in.pf_2buf_bytes == 0) return 0ULL;
    return (p.pf_1buf && in.pf_1buf_bytes > 0 && in.pf_1buf_bytes < in.pf_2buf_bytes) ? in.pf_1buf_bytes
                                                                                       : in.pf_2buf_bytes;
  };
  auto cur_dense_bytes = [&]() -> uint64_t {
    uint64_t d = in.dense_bytes;
    const uint64_t sd = dense_rq_savings_bytes(in.dense_rq_eligible_bytes, p.dense_rq);
    const uint64_t sh = dense_rq_savings_bytes(in.head_rq_eligible_bytes, p.head_rq);
    const uint64_t s = sd + sh;
    return (d > s) ? (d - s) : 0ULL;
  };
  auto cur_non_expert = [&]() -> uint64_t {
    return cur_dense_bytes() + cur_kv_bytes() + cur_gdn_bytes() + in.runtime_fixed_bytes + cur_draft_bytes() +
           cur_pf_bytes();
  };
  auto cur_base_avail_exp = [&]() -> uint64_t {
    const uint64_t ne = cur_non_expert();
    return (in.vram_avail_bytes > ne) ? (in.vram_avail_bytes - ne) : 0ULL;
  };
  // During decode, S4 lends its prefill workspace (`ws_lend`, minus ~128 MB persistent metadata) back to S3 expert cache.
  auto cur_decode_avail_exp = [&]() -> uint64_t {
    const uint64_t pf_b = cur_pf_bytes();
    const uint64_t lendable = (pf_b > 128'000'000ULL) ? (pf_b - 128'000'000ULL) : 0ULL;
    const uint64_t ne_dec = cur_non_expert() - lendable;
    return (in.vram_avail_bytes > ne_dec) ? (in.vram_avail_bytes - ne_dec) : 0ULL;
  };
  auto cur_cov = [&]() -> double {
    if (in.routed_expert_bytes == 0) return 1.0;
    const uint64_t ae = cur_decode_avail_exp();
    return std::min(1.0, static_cast<double>(ae) / static_cast<double>(in.routed_expert_bytes));
  };
  auto finalize = [&]() -> VramBudgetPlan {
    p.planned_non_expert_bytes = cur_non_expert();
    p.planned_expert_vram_bytes = std::min(in.routed_expert_bytes, cur_base_avail_exp());
    p.planned_expert_coverage = cur_cov();
    char buf[256];
    std::snprintf(buf, sizeof(buf),
                  "tier=%d surplus=%d kv=%s gdn_f16=%d pf_1buf=%d d2(he=%d,hcb=%d,q4=%d,128k=%d) rq=%s/%s exp_cov=%.1f%%",
                  p.max_rung_applied, p.surplus_all_resident ? 1 : 0, kv_mode_name(p.kv_mode), p.gdn_fp16 ? 1 : 0,
                  p.pf_1buf ? 1 : 0, p.dflash2_host_emb ? 1 : 0, p.dflash2_host_cb ? 1 : 0, p.dflash2_q4,
                  p.dflash2_prefer_128k ? 1 : 0,
                  p.dense_rq == DenseRqAuto::None ? "none" : dense_rq_env_str(p.dense_rq),
                  p.head_rq == DenseRqAuto::None ? "none" : dense_rq_env_str(p.head_rq),
                  p.planned_expert_coverage * 100.0);
    p.summary = buf;
    return p;
  };

  // Tier 0 (Surplus / Exact / Unmeasured): zero automatic compression or precision change.
  const uint64_t full_need = cur_non_expert() + in.routed_expert_bytes;
  if (in.vram_avail_bytes == 0 || in.exact_mode || in.vram_avail_bytes >= full_need) {
    p.surplus_all_resident = (in.vram_avail_bytes > 0 && in.vram_avail_bytes >= full_need);
    return finalize();
  }

  // Rung 1 (Bit-exact zero-loss drafter diet): keep token_embd + codebooks in zero-copy pinned RAM
  // whenever the full model+state exceeds usable VRAM.
  if (in.draft_full_bytes > 0) {
    bool changed = false;
    if (!in.dflash2_host_emb_explicit && !p.dflash2_host_emb && in.draft_emb_savings > 0) {
      p.dflash2_host_emb = true;
      changed = true;
    }
    if (!in.dflash2_host_cb_explicit && !p.dflash2_host_cb && in.draft_cb_savings > 0) {
      p.dflash2_host_cb = true;
      changed = true;
    }
    if (changed) p.max_rung_applied = std::max(p.max_rung_applied, 1);
    if (in.vram_avail_bytes >= cur_non_expert() + in.routed_expert_bytes) {
      p.surplus_all_resident = true;
      return finalize();
    }
  }

  // Rung 2 (Bit-exact S3/system efficiency when experts offload).
  if (in.routed_expert_bytes > 0 && cur_base_avail_exp() < in.routed_expert_bytes) {
    p.s3_auto_grow = true;
    p.ws_lend_async = true;
    if (!in.has_tier_ssd && cur_cov() < 0.50) {
      p.s3_staging_compact = true;
    }
    p.max_rung_applied = std::max(p.max_rung_applied, 2);
  }

  // Helper: are we overflowing non-expert VRAM (including prefill WS), or is MoE decode residency severely squeezed?
  const bool is_moe = in.routed_expert_bytes > 0;
  auto overflows_non_expert = [&]() -> bool { return cur_non_expert() > in.vram_avail_bytes; };
  auto experts_squeezed = [&](double cov_thresh) -> bool { return is_moe && cur_cov() < cov_thresh; };

  // Rung 3 (Near-zero-loss KV INT8, S4 1-buf):
  // Note: gdn_fp16 is a decode-bandwidth shadow copy alongside FP32 gdn_state (for S4 prefill sync),
  // so it adds VRAM rather than saving it; never auto-enable gdn_fp16 for VRAM reclamation.
  // Fires ONLY when non-expert overflows, KV consumes a large share of usable VRAM, or MoE decode coverage < 25%.
  if (!in.reproducible) {
    const double kv_f16_share = static_cast<double>(in.kv_fp16_bytes) / static_cast<double>(in.vram_avail_bytes);
    if (in.allow_kv_int8 && !in.kv_explicit && p.kv_mode == KvMode::F16 && in.kv_int8_bytes > 0 &&
        in.kv_int8_bytes < in.kv_fp16_bytes) {
      const bool save_material = (in.kv_fp16_bytes - in.kv_int8_bytes) >= 32'000'000ULL;
      if (overflows_non_expert() || kv_f16_share > 0.08 || (experts_squeezed(0.25) && save_material)) {
        p.kv_mode = KvMode::Int8;
        p.max_rung_applied = std::max(p.max_rung_applied, 3);
      }
    }
  }
  if (!in.pf_bufs_explicit && !p.pf_1buf && in.pf_1buf_bytes > 0 && in.pf_1buf_bytes < in.pf_2buf_bytes) {
    const uint64_t pf_delta = in.pf_2buf_bytes - in.pf_1buf_bytes;
    const double pf_share = static_cast<double>(pf_delta) / static_cast<double>(in.vram_avail_bytes);
    if (overflows_non_expert() || (experts_squeezed(0.25) && pf_share > 0.04)) {
      p.pf_1buf = true;
      p.max_rung_applied = std::max(p.max_rung_applied, 3);
    }
  }

  // Rung 4 (4-bit NVFP4 + 256-pt Hadamard KV):
  // Fires ONLY when INT8 KV still overflows VRAM (long context / multi-slot) OR eats > 12% of VRAM while squeezed.
  if (!in.reproducible && in.allow_kv_q4 && !in.kv_explicit &&
      (p.kv_mode == KvMode::Int8 || (!in.allow_kv_int8 && p.kv_mode == KvMode::F16)) &&
      in.kv_q4_bytes > 0 && in.kv_q4_bytes < cur_kv_bytes()) {
    const double kv_cur_share = static_cast<double>(cur_kv_bytes()) / static_cast<double>(in.vram_avail_bytes);
    if (overflows_non_expert() || (kv_cur_share > 0.12 && (!is_moe || experts_squeezed(0.25)))) {
      p.kv_mode = KvMode::Q4;
      p.max_rung_applied = std::max(p.max_rung_applied, 4);
    }
  }

  // Rung 5a (Drafter Q4 + 64K compact vocab — target verification remains strictly lossless).
  if (in.draft_full_bytes > 0 && (overflows_non_expert() || experts_squeezed(0.25))) {
    const bool has_q4_opt = (in.draft_q4_savings > 0 ||
                             (in.draft_head64k_savings == 0 && in.draft_q4_head64k_savings > 0));
    const bool has_64k_opt = (in.draft_head64k_savings > 0 ||
                              (in.draft_q4_savings == 0 && in.draft_q4_head64k_savings > 0));
    bool changed = false;
    if (!in.dflash2_q4_explicit && in.allow_draft_q4 && has_q4_opt && in.cc_major >= 7 && p.dflash2_q4 == 0) {
      p.dflash2_q4 = 2;
      changed = true;
    }
    if (!in.dflash2_vocab_explicit && has_64k_opt && p.dflash2_prefer_128k) {
      p.dflash2_prefer_128k = false;
      changed = true;
    }
    if (changed) p.max_rung_applied = std::max(p.max_rung_applied, 5);
  }

  // Rung 5b (Controlled Dense/Head load-time requantization ONLY when non-expert overflows
  // OR base expert cache before ws_lend is critically starved: < 1.2 GB AND decode coverage < 20%).
  if (!in.reproducible &&
      (overflows_non_expert() || (is_moe && cur_cov() < 0.20 && cur_base_avail_exp() < 1'200'000'000ULL))) {
    if (in.allow_dense_rq && !in.dense_rq_explicit && in.dense_rq_eligible_bytes > 0) {
      p.dense_rq = DenseRqAuto::Q5_K;
      p.max_rung_applied = std::max(p.max_rung_applied, 5);
    }
    if (in.allow_head_rq && !in.head_rq_explicit && in.head_rq_eligible_bytes > 0) {
      p.head_rq = DenseRqAuto::Q6_K;
      p.max_rung_applied = std::max(p.max_rung_applied, 5);
    }
    // Extreme squeeze (e.g. 6.2 GiB WDDM desktop or heavy multi-slot/long-ctx): step down one more notch.
    if (overflows_non_expert() || (is_moe && cur_base_avail_exp() < 800'000'000ULL)) {
      if (in.allow_dense_rq && !in.dense_rq_explicit && in.dense_rq_eligible_bytes > 0) p.dense_rq = DenseRqAuto::Q4_K;
      if (in.allow_head_rq && !in.head_rq_explicit && in.head_rq_eligible_bytes > 0) p.head_rq = DenseRqAuto::Q5_K;
    }
  }

  return finalize();
}

RqEligibleBytes count_rq_eligible_bytes(const gguf::ModelFiles& mf) {
  RqEligibleBytes out{};
  for (const auto* ti : mf.tensors()) {
    if (!ti || ti->type != static_cast<uint32_t>(GgmlType::Q8_0) || ti->shape.size() < 2) continue;
    const uint64_t nc = ti->shape[0], nr = ti->shape[1];
    if ((nc % 256) != 0 || nr < 256) continue;
    const std::string_view nm(ti->name);
    if (nm == "output.weight" || nm == "output") {
      out.head += ti->nbytes;
      continue;
    }
    if (nm.find("hc_") != std::string_view::npos || nm.find("ffn_gate_inp") != std::string_view::npos ||
        nm.find("indexer") != std::string_view::npos || nm.find("token_embd") != std::string_view::npos ||
        nm.find("ple_") != std::string_view::npos || nm.find("_exps") != std::string_view::npos ||
        nm.find("ffn_gate_exp") != std::string_view::npos || nm.find("ffn_up_exp") != std::string_view::npos ||
        nm.find("ffn_down_exp") != std::string_view::npos) {
      continue;
    }
    out.dense += ti->nbytes;
  }
  return out;
}

PfBufEnv resolve_pf_buf_env(double stage_layer_max, uint64_t card_vram) {
  PfBufEnv out{};
  if (const char* env_bufs = std::getenv("VX_PF_BUFS"); env_bufs && *env_bufs) {
    const int nb = std::atoi(env_bufs);
    if (nb == 1 || nb == 2) {
      out.explicit_set = true;
      out.is_1buf = (nb == 1);
      return out;
    }
  }
  if (const char* env_auto_1buf = std::getenv("VX_PF_AUTO_1BUF"); env_auto_1buf && *env_auto_1buf) {
    out.explicit_set = true;
    out.is_1buf = gpu::pf_host::pf_should_auto_1buf(stage_layer_max, card_vram);
  }
  return out;
}

ModelVramPlanResult evaluate_model_vram_plan(const gguf::ModelFiles& mf,
                                             const model::ModelBinding& mb,
                                             const std::vector<Card>& cards,
                                             int slots, int ctx,
                                             const kern::Selection& sel,
                                             std::optional<KvMode> explicit_kv,
                                             bool prefill_allowed,
                                             int cc_major,
                                             int cc_minor) {
  ModelVramPlanResult res{};
  const char* auto_vp_env = std::getenv("VX_AUTO_VRAM_PLAN");
  const bool auto_vp_on = auto_vp_env ? (std::atoi(auto_vp_env) != 0) : true;
  if (!auto_vp_on || cards.empty()) return res;

  uint64_t min_vram = 0, sum_vram = 0;
  for (const auto& card : cards) {
    if (card.vram == 0) continue;
    min_vram = (min_vram == 0) ? card.vram : std::min(min_vram, card.vram);
    sum_vram += card.vram;
  }
  if (min_vram == 0) return res;

  const size_t n_cards = cards.size();
  const bool multi = n_cards > 1;
  const double min_share =
      (multi && sum_vram > 0)
          ? std::clamp(static_cast<double>(min_vram) / static_cast<double>(sum_vram),
                       0.25 / static_cast<double>(n_cards), 1.0)
          : 1.0;

  VramBudgetInput vbi{};
  vbi.vram_avail_bytes = min_vram;
  vbi.dense_bytes = multi ? (static_cast<uint64_t>(static_cast<double>(mb.bytes.dense) * min_share) + 550'000'000ULL)
                          : mb.bytes.dense;
  vbi.routed_expert_bytes = multi ? static_cast<uint64_t>(static_cast<double>(mb.bytes.routed_expert) * min_share)
                                  : mb.bytes.routed_expert;
  res.rq_eligible = count_rq_eligible_bytes(mf);
  vbi.dense_rq_eligible_bytes =
      multi ? static_cast<uint64_t>(static_cast<double>(res.rq_eligible.dense) * min_share) : res.rq_eligible.dense;
  vbi.head_rq_eligible_bytes = multi ? 0ULL : res.rq_eligible.head;

  const int eff_slots = std::max(1, slots);
  const int eff_ctx = std::max(512, ctx);
  vbi.slots = eff_slots;
  vbi.ctx = eff_ctx;
  const uint64_t tot_toks = static_cast<uint64_t>(eff_slots) * static_cast<uint64_t>(eff_ctx);
  const auto st_shape = state_shape(mb);
  auto kv_tok_for_mode = [&](KvMode km_q) -> uint64_t {
    StateConfig kc_q;
    kc_q.set_kv(km_q);
    return state_bytes(st_shape, kc_q).kv_per_token;
  };
  vbi.kv_fp16_bytes = tot_toks * kv_tok_for_mode(KvMode::F16);
  vbi.kv_k32_bytes = tot_toks * kv_tok_for_mode(KvMode::K32V16);
  vbi.kv_f32_bytes = tot_toks * kv_tok_for_mode(KvMode::F32);
  vbi.kv_int8_bytes = tot_toks * kv_tok_for_mode(KvMode::Int8);
  vbi.kv_q4_bytes = tot_toks * kv_tok_for_mode(KvMode::Q4);
  {
    StateConfig kc_s;
    kc_s.set_kv(KvMode::F16);
    const StateBytes sb_s = state_bytes(st_shape, kc_s);
    const uint64_t per_sl_st = sb_s.gdn_per_request + sb_s.conv_per_request + sb_s.ple_per_request + sb_s.ring_per_request;
    vbi.gdn_state_fp32_bytes = static_cast<uint64_t>(eff_slots) * per_sl_st;
  }
  vbi.runtime_fixed_bytes = multi ? 900'000'000ULL : 650'000'000ULL;
  if (prefill_allowed) {
    gpu::PfConfig p2{};
    p2.hilo = (sel.mode == kern::Mode::Exact || !sel.has_opt_in("pf_hi"));
    if (const char* env_chunk = std::getenv("VX_PF_CHUNK"); env_chunk && std::atoi(env_chunk) > 0) {
      p2.chunk = std::atoi(env_chunk);
    }
    p2.bufs = 2;
    gpu::PfConfig p1 = p2;
    p1.bufs = 1;
    vbi.pf_2buf_bytes = static_cast<uint64_t>(gpu::pf_host::pf_workspace_bytes(mb, p2, eff_ctx, eff_slots));
    vbi.pf_1buf_bytes = static_cast<uint64_t>(gpu::pf_host::pf_workspace_bytes(mb, p1, eff_ctx, eff_slots));
    double layer_max = 0.0;
    for (auto b : mb.bytes.routed_expert_per_layer) layer_max = std::max(layer_max, static_cast<double>(b));
    const PfBufEnv pbe = resolve_pf_buf_env(layer_max, min_vram);
    vbi.pf_bufs_explicit = pbe.explicit_set;
    vbi.explicit_pf_1buf = pbe.is_1buf;
  }
  vbi.cc_major = cc_major > 0 ? cc_major : 8;
  vbi.cc_minor = cc_minor;
  vbi.exact_mode = (sel.mode == kern::Mode::Exact);
  vbi.reproducible = (sel.mode == kern::Mode::Reproducible || sel.require_batch_invariance || sel.verify);
  vbi.allow_kv_int8 = !sel.has_disable("kv_int8");
  vbi.allow_kv_q4 = !sel.has_disable("kv_q4");
  vbi.allow_dense_rq = !sel.has_disable("dense_rq");
  vbi.allow_head_rq = !sel.has_disable("head_rq");
  const char* kv_env_raw = std::getenv("VX_KV_DTYPE");
  const bool kv_env_explicit = kv_env_raw && *kv_env_raw && std::string_view(kv_env_raw) != "auto";
  vbi.kv_explicit = explicit_kv.has_value() || kv_env_explicit ||
                    sel.has_opt_in("kv_int8") || sel.has_opt_in("kv_q4") || sel.has_opt_in("kv_k32");
  vbi.explicit_kv_mode = gpu::resolve_kv_mode(sel, explicit_kv);
  vbi.dense_rq_explicit = (std::getenv("VX_DENSE_RQ") && *std::getenv("VX_DENSE_RQ"));
  vbi.head_rq_explicit = (std::getenv("VX_HEAD_RQ") && *std::getenv("VX_HEAD_RQ"));

  res.active = true;
  res.kv_explicit = vbi.kv_explicit;
  res.dense_rq_explicit = vbi.dense_rq_explicit;
  res.head_rq_explicit = vbi.head_rq_explicit;
  res.plan = compute_vram_budget_plan(vbi);
  if (res.plan.dense_rq != DenseRqAuto::None && !vbi.dense_rq_explicit) {
    res.dense_rq_savings += dense_rq_savings_bytes(res.rq_eligible.dense, res.plan.dense_rq);
  }
  if (res.plan.head_rq != DenseRqAuto::None && !vbi.head_rq_explicit) {
    res.dense_rq_savings += dense_rq_savings_bytes(res.rq_eligible.head, res.plan.head_rq);
  }
  return res;
}

uint64_t nvml_phys_free_bytes_for_pci(const char* pci_bus_id) {
#if defined(_WIN32)
  if (!pci_bus_id || !*pci_bus_id) return 0;
  struct NvmlState {
    using Dev = struct nvmlDevice_st*;
    struct Mem { unsigned long long total, free, used; };
    HMODULE lib = nullptr;
    int (*init_fn)() = nullptr;
    int (*shutdown_fn)() = nullptr;
    int (*by_pci_fn)(const char*, Dev*) = nullptr;
    int (*mem_fn)(Dev, Mem*) = nullptr;
    bool ready = false;
    std::mutex mu;
    std::unordered_map<std::string, Dev> devs;

    NvmlState() {
      lib = LoadLibraryA("nvml.dll");
      if (!lib) return;
      init_fn = reinterpret_cast<int (*)()>(GetProcAddress(lib, "nvmlInit_v2"));
      shutdown_fn = reinterpret_cast<int (*)()>(GetProcAddress(lib, "nvmlShutdown"));
      by_pci_fn = reinterpret_cast<int (*)(const char*, Dev*)>(GetProcAddress(lib, "nvmlDeviceGetHandleByPciBusId_v2"));
      mem_fn = reinterpret_cast<int (*)(Dev, Mem*)>(GetProcAddress(lib, "nvmlDeviceGetMemoryInfo"));
      if (init_fn && by_pci_fn && mem_fn && init_fn() == 0) ready = true;
    }
    ~NvmlState() {
      if (ready && shutdown_fn) (void)shutdown_fn();
      if (lib) FreeLibrary(lib);
    }
  };
  static NvmlState st;
  if (!st.ready) return 0;
  std::lock_guard<std::mutex> lk(st.mu);
  NvmlState::Dev h = nullptr;
  const std::string key(pci_bus_id);
  if (auto it = st.devs.find(key); it != st.devs.end()) {
    h = it->second;
  } else {
    if (st.by_pci_fn(pci_bus_id, &h) != 0 || !h) return 0;
    st.devs.emplace(key, h);
  }
  NvmlState::Mem m{};
  if (st.mem_fn(h, &m) != 0) return 0;
  return static_cast<uint64_t>(m.free);
#else
  (void)pci_bus_id;
  return 0;
#endif
}

}  // namespace vx::plan
