#include "plan/vram_budget.h"

#include <algorithm>
#include <cctype>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <mutex>
#include <string>
#include <string_view>
#include <unordered_map>

#include "core/ggml_types.h"
#include "fitq/fitq_file.h"
#include "gguf/gguf.h"
#include "gpu/engine.h"
#include "kern/registry.h"
#include "model/qwen4exp.h"
#include "plan/ledger.h"
#include "platform/platform.h"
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

DenseRqAuto parse_dense_rq_env(const char* env_val) {
  if (!env_val || !*env_val) return DenseRqAuto::None;
  std::string s(env_val);
  for (char& ch : s) {
    if (ch >= 'A' && ch <= 'Z') ch = static_cast<char>(ch - 'A' + 'a');
  }
  if (s == "q4k" || s == "q4_k" || s == "4") return DenseRqAuto::Q4_K;
  if (s == "q5k" || s == "q5_k" || s == "5") return DenseRqAuto::Q5_K;
  if (s == "q6k" || s == "q6_k" || s == "6") return DenseRqAuto::Q6_K;
  return DenseRqAuto::None;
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
  // Explicit VX_DENSE_RQ / VX_HEAD_RQ match engine_impl.cuh (allowed only in Default non-invariant mode).
  if (in.dense_rq_explicit && in.allow_dense_rq && !in.exact_mode && !in.reproducible) p.dense_rq = in.explicit_dense_rq;
  if (in.head_rq_explicit && in.allow_head_rq && !in.exact_mode && !in.reproducible) p.head_rq = in.explicit_head_rq;

  auto cur_kv_bytes = [&]() -> uint64_t {
    if (p.kv_mode == KvMode::Q4 && in.kv_q4_bytes > 0) return in.kv_q4_bytes;
    if (p.kv_mode == KvMode::K8V4) {
      if (in.kv_k8v4_bytes > 0) return in.kv_k8v4_bytes;
      if (in.kv_int8_bytes > 0 && in.kv_q4_bytes > 0) return (in.kv_int8_bytes + in.kv_q4_bytes) / 2ULL;
      return (in.kv_fp16_bytes * 2ULL) / 5ULL;
    }
    if (p.kv_mode == KvMode::Int8 && in.kv_int8_bytes > 0) return in.kv_int8_bytes;
    if (p.kv_mode == KvMode::K16V8) {
      if (in.kv_k16v8_bytes > 0) return in.kv_k16v8_bytes;
      if (in.kv_int8_bytes > 0) return (in.kv_fp16_bytes + in.kv_int8_bytes) / 2ULL;
      return (in.kv_fp16_bytes * 3ULL) / 4ULL;
    }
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
  auto cur_mtp_bytes = [&]() -> uint64_t {
    uint64_t m = in.mtp_fixed_bytes;
    if (p.dmtp_diet && in.mtp_diet_savings > 0) {
      m = (m > in.mtp_diet_savings) ? (m - in.mtp_diet_savings) : 0ULL;
    }
    return m;
  };
  auto cur_non_expert = [&]() -> uint64_t {
    return cur_dense_bytes() + cur_kv_bytes() + cur_gdn_bytes() + in.runtime_fixed_bytes + cur_draft_bytes() +
           cur_mtp_bytes() + cur_pf_bytes();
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

  // Tier 0 (Surplus / Exact / Reproducible / Verify / Unmeasured): zero automatic compression or dynamic budget mutation.
  const uint64_t full_need = cur_non_expert() + in.routed_expert_bytes;
  if (in.vram_avail_bytes == 0 || in.exact_mode || in.reproducible || in.verify_mode || in.vram_avail_bytes >= full_need) {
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
    // Rung 2b (Lossless drafter Q4=2 + DMTP Native MTP diet under MoE offload):
    // Target verification remains strictly lossless while reclaiming ~430-630 MB (DFlash2) or ~850-950 MB (DMTP)
    // VRAM for S3 dynamic experts and keeping full 128K multilingual vocab.
    const double pre_diet_cov = cur_cov();
    const double q4_cov_thr = in.is_dmtp ? 0.95 : 0.75;
    if (in.is_dmtp && !in.exact_mode && !in.reproducible && pre_diet_cov < 0.95 &&
        (in.mtp_fixed_bytes > 0 || in.mtp_diet_savings > 0)) {
      p.dmtp_diet = true;
    }
    if (in.draft_full_bytes > 0 && !in.dflash2_q4_explicit && in.allow_draft_q4 &&
        in.cc_major >= 7 && p.dflash2_q4 == 0 && pre_diet_cov < q4_cov_thr) {
      const bool has_q4_opt = (in.draft_q4_savings > 0 ||
                               (in.draft_head64k_savings == 0 && in.draft_q4_head64k_savings > 0));
      if (has_q4_opt) {
        p.dflash2_q4 = 2;
      }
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
      if (overflows_non_expert() || kv_f16_share > 0.14 || (experts_squeezed(0.25) && save_material)) {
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
  if (!in.reproducible && !in.auto_lossless_only &&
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

RqEligibleBytes count_rq_eligible_bytes(const gguf::ModelFiles& mf, int n_main_layers) {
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
    // Engine::Impl only loads/requantizes main body layers [0, n_main_layers); embedded MTP layer tensors
    // (blk.<n_layer>.* or mtp.*) are never requantized by VX_DENSE_RQ.
    if (nm.starts_with("mtp.")) continue;
    if (n_main_layers > 0 && nm.starts_with("blk.")) {
      size_t p = 4;
      int blk_idx = 0;
      bool has_digit = false;
      while (p < nm.size() && nm[p] >= '0' && nm[p] <= '9') {
        has_digit = true;
        if (blk_idx < 1'000'000) blk_idx = blk_idx * 10 + (nm[p] - '0');
        ++p;
      }
      if (has_digit && p < nm.size() && nm[p] == '.' && blk_idx >= n_main_layers) continue;
    }
    if (nm.find("hc_") != std::string_view::npos || nm.find("wide_res") != std::string_view::npos ||
        nm.find("exp_probs_b") != std::string_view::npos ||
        nm.find("ffn_gate_inp") != std::string_view::npos ||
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

bool prefill_allowed_from_flags(bool no_prefill, std::string_view track_off) {
  if (no_prefill) return false;
  if (track_off.empty() || track_off == "none") return true;
  size_t pos = 0;
  while (pos < track_off.size()) {
    const size_t comma = track_off.find(',', pos);
    std::string_view tok = (comma == std::string_view::npos)
                               ? track_off.substr(pos)
                               : track_off.substr(pos, comma - pos);
    while (!tok.empty() && (tok.front() == ' ' || tok.front() == '\t')) tok.remove_prefix(1);
    while (!tok.empty() && (tok.back() == ' ' || tok.back() == '\t')) tok.remove_suffix(1);
    if (tok == "s4") return false;
    if (comma == std::string_view::npos) break;
    pos = comma + 1;
  }
  return true;
}

ResolvedCliKv resolve_cli_kv_policy(const kern::Selection& sel,
                                    std::optional<KvMode> cli_kv,
                                    bool cli_kv_was_set) {
  std::optional<KvMode> eff_kv = cli_kv;
  bool pinned = cli_kv.has_value() || cli_kv_was_set;
  if (!eff_kv.has_value() && sel.mode != kern::Mode::Exact) {
    const bool has_kv_opt = (sel.has_opt_in("kv_q4") && !sel.has_disable("kv_q4")) ||
                            (sel.has_opt_in("kv_k8v4") && !sel.has_disable("kv_k8v4")) ||
                            (sel.has_opt_in("kv_int8") && !sel.has_disable("kv_int8")) ||
                            (sel.has_opt_in("kv_k16v8") && !sel.has_disable("kv_k16v8")) ||
                            (sel.has_opt_in("kv_k32") && !sel.has_disable("kv_k32"));
    if (!has_kv_opt && sel.has_disable("kv_fp16")) {
      eff_kv = KvMode::F32;
      pinned = true;
    }
  }
  const char* kv_env_raw = std::getenv("VX_KV_DTYPE");
  const bool kv_env_explicit = kv_env_raw && *kv_env_raw && std::string_view(kv_env_raw) != "auto";
  const bool kv_opt_explicit = sel.has_opt_in("kv_int8") || sel.has_opt_in("kv_q4") ||
                               sel.has_opt_in("kv_k16v8") || sel.has_opt_in("kv_k8v4") || sel.has_opt_in("kv_k32");
  ResolvedCliKv out{};
  out.mode = gpu::resolve_kv_mode(sel, eff_kv);
  out.is_explicit = pinned || kv_env_explicit || kv_opt_explicit;
  return out;
}

bool resolve_mistral5_mtp_active(const gguf::ModelFiles& mf,
                                 const model::ModelBinding& mb,
                                 bool draft_allowed,
                                 bool has_drafter_opt,
                                 std::string_view drafter_opt,
                                 bool allow_auto_drafter) {
  if (!mb.hp.is_mistral5() || !draft_allowed) return false;
  auto trim_sv = [](std::string_view sv) -> std::string_view {
    size_t b = 0, e = sv.size();
    while (b < e && std::isspace(static_cast<unsigned char>(sv[b]))) ++b;
    while (e > b && std::isspace(static_cast<unsigned char>(sv[e - 1]))) --e;
    return sv.substr(b, e - b);
  };
  auto is_off = [&](std::string_view sv) -> bool {
    const std::string_view t = trim_sv(sv);
    return t.empty() || spec::dflash2::iequals_ascii(t, "none") || spec::dflash2::iequals_ascii(t, "off") ||
           spec::dflash2::iequals_ascii(t, "false") || t == "0";
  };

  auto probe_mtp_gguf = [](const std::filesystem::path& p) -> bool {
    std::error_code ec;
    if (p.empty() || !std::filesystem::is_regular_file(p, ec) || ec) return false;
    try {
      const gguf::ModelFiles opened = gguf::ModelFiles::open(p);
      const auto* ma = opened.kv("general.architecture");
      return ma && ma->as_string() == "mistral5_mtp";
    } catch (const std::exception&) {
      return false;
    }
  };

  std::filesystem::path cand;
  if (has_drafter_opt) {
    const std::string_view t = trim_sv(drafter_opt);
    if (is_off(t)) return false;
    cand = platform::utf8_path(std::string(t));
    return probe_mtp_gguf(cand);
  }
  if (const auto env_dr = platform::env_utf8("VX_DRAFTER"); env_dr && !env_dr->empty()) {
    if (is_off(*env_dr)) return false;
    cand = platform::utf8_path(std::string(trim_sv(*env_dr)));
    return probe_mtp_gguf(cand);
  }
  if (!allow_auto_drafter) return false;
  if (!mb.hp.mtp_file.empty() && !mf.shards().empty()) {
    cand = mf.shards().front().path.parent_path() / platform::utf8_path(mb.hp.mtp_file);
    return probe_mtp_gguf(cand);
  }
  if (mf.is_fitq() && mf.fitq()) {
    std::vector<std::filesystem::path> cands;
    std::error_code ec;
    for (const auto& ent : std::filesystem::directory_iterator(mf.fitq()->folder(), ec)) {
      if (ec) break;
      if (!ent.is_regular_file(ec) || ec) continue;
      const auto p = ent.path();
      std::string fname = platform::path_to_utf8(p.filename());
      for (char& ch : fname) ch = static_cast<char>(std::tolower(static_cast<unsigned char>(ch)));
      if (fname.size() > 5 && fname.ends_with(".gguf") && fname.find("mtp") != std::string::npos) {
        cands.push_back(p);
      }
    }
    std::sort(cands.begin(), cands.end(), [](const std::filesystem::path& a, const std::filesystem::path& b) {
      std::string fa = platform::path_to_utf8(a.filename());
      std::string fb = platform::path_to_utf8(b.filename());
      for (char& ch : fa) ch = static_cast<char>(std::tolower(static_cast<unsigned char>(ch)));
      for (char& ch : fb) ch = static_cast<char>(std::tolower(static_cast<unsigned char>(ch)));
      const bool ae = (fa == "mtp.gguf");
      const bool be = (fb == "mtp.gguf");
      if (ae != be) return ae;
      return fa < fb;
    });
    for (const auto& p : cands) {
      if (probe_mtp_gguf(p)) return true;
    }
  }
  return false;
}

ModelVramPlanResult evaluate_model_vram_plan(const gguf::ModelFiles& mf,
                                             const model::ModelBinding& mb,
                                             const kern::Selection& sel,
                                             const ModelVramPlanOptions& opts) {
  ModelVramPlanResult res{};
  const size_t n_stages = std::max<size_t>(1, opts.n_stages);
  const bool multi = n_stages > 1;
  const double min_share = multi ? std::clamp(opts.min_stage_share, 0.01, 1.0) : 1.0;

  const RqEligibleBytes full_rq = count_rq_eligible_bytes(mf, mb.hp.n_layer);
  res.rq_eligible.dense =
      multi ? static_cast<uint64_t>(static_cast<double>(full_rq.dense) * min_share) : full_rq.dense;
  res.rq_eligible.head = multi ? 0ULL : full_rq.head;

  const uint64_t stage_dense_for_hint =
      opts.stage_dense_for_hint > 0
          ? opts.stage_dense_for_hint
          : (multi ? static_cast<uint64_t>(static_cast<double>(mb.bytes.dense) * min_share) : mb.bytes.dense);
  const uint64_t stage_exp_for_hint =
      opts.stage_exp_for_hint > 0
          ? opts.stage_exp_for_hint
          : (multi ? static_cast<uint64_t>(static_cast<double>(mb.bytes.routed_expert) * min_share)
                   : mb.bytes.routed_expert);
  res.stage_d2_hint.dense_bytes = stage_dense_for_hint;
  res.stage_d2_hint.routed_expert_bytes = stage_exp_for_hint;
  res.stage_d2_hint.total_model_vram_bytes = stage_dense_for_hint + stage_exp_for_hint;

  const char* env_dense_rq = std::getenv("VX_DENSE_RQ");
  const char* env_head_rq = std::getenv("VX_HEAD_RQ");
  res.dense_rq_explicit = (env_dense_rq && *env_dense_rq);
  res.head_rq_explicit = (env_head_rq && *env_head_rq);
  const DenseRqAuto exp_dense_rq = parse_dense_rq_env(env_dense_rq);
  const DenseRqAuto exp_head_rq = parse_dense_rq_env(env_head_rq);
  const bool is_m5 = mb.hp.is_mistral5();
  res.mistral5_mtp_active = (is_m5 && opts.mistral5_mtp_active);
  validate_arch_kv_mode(mb.hp.arch_kind, opts.explicit_kv_mode, "vram_budget");
  const bool exact_mode = (sel.mode == kern::Mode::Exact);
  // Explicit RQ shares the exact predicate with engine_impl.cuh: allowed in Default non-invariant mode when not disabled.
  // Automatic dynamic rungs (1-5) are separately disabled in Exact, Reproducible, require_batch_invariance, and --verify.
  const bool allow_dense_rq = !is_m5 && kern::explicit_dense_rq_allowed(sel);
  const bool allow_head_rq = !is_m5 && kern::explicit_head_rq_allowed(sel);
  const bool reproducible = (sel.mode == kern::Mode::Reproducible || sel.require_batch_invariance);
  auto finalize_rq_savings_and_hint = [&](DenseRqAuto dq, DenseRqAuto hq) {
    if (dq != DenseRqAuto::None) {
      res.stage_dense_rq_savings += dense_rq_savings_bytes(res.rq_eligible.dense, dq);
      res.total_dense_rq_savings += dense_rq_savings_bytes(full_rq.dense, dq);
    }
    if (hq != DenseRqAuto::None) {
      res.stage_dense_rq_savings += dense_rq_savings_bytes(res.rq_eligible.head, hq);
      res.total_dense_rq_savings += dense_rq_savings_bytes(full_rq.head, hq);
    }
    if (res.stage_dense_rq_savings > 0) {
      const uint64_t adj_d = stage_dense_for_hint > res.stage_dense_rq_savings
                                 ? (stage_dense_for_hint - res.stage_dense_rq_savings)
                                 : 0ULL;
      res.stage_d2_hint.dense_bytes = adj_d;
      res.stage_d2_hint.total_model_vram_bytes = adj_d + stage_exp_for_hint;
    }
  };

  const char* auto_vp_env = std::getenv("VX_AUTO_VRAM_PLAN");
  const bool auto_vp_lossless = auto_vp_env && spec::dflash2::iequals_ascii(auto_vp_env, "lossless");
  const bool auto_vp_on = auto_vp_env ? (auto_vp_lossless || std::atoi(auto_vp_env) != 0) : true;
  if (!auto_vp_on || opts.avail_vram_bytes == 0) {
    // Still report explicit VX_DENSE_RQ / VX_HEAD_RQ savings & adjusted stage_d2_hint for KV budget, S3 reserve, and BackendInfo.
    if (res.dense_rq_explicit && allow_dense_rq && exp_dense_rq != DenseRqAuto::None) {
      res.plan.dense_rq = exp_dense_rq;
    }
    if (res.head_rq_explicit && allow_head_rq && exp_head_rq != DenseRqAuto::None) {
      res.plan.head_rq = exp_head_rq;
    }
    finalize_rq_savings_and_hint(res.plan.dense_rq, res.plan.head_rq);
    return res;
  }

  VramBudgetInput vbi{};
  vbi.vram_avail_bytes = opts.avail_vram_bytes;
  vbi.dense_bytes =
      multi ? (static_cast<uint64_t>(static_cast<double>(mb.bytes.dense) * min_share) + 550'000'000ULL)
            : mb.bytes.dense;
  vbi.routed_expert_bytes = stage_exp_for_hint;
  vbi.dense_rq_eligible_bytes = res.rq_eligible.dense;
  vbi.head_rq_eligible_bytes = res.rq_eligible.head;

  const int eff_slots = std::max(1, opts.slots);
  const int eff_ctx = std::max(512, opts.ctx);
  vbi.slots = eff_slots;
  vbi.ctx = eff_ctx;
  const uint64_t tot_toks = static_cast<uint64_t>(eff_slots) * static_cast<uint64_t>(eff_ctx);
  const auto st_shape = state_shape(mb);
  const int m5_extra_qsa = res.mistral5_mtp_active ? 1 : 0;
  const bool tp_ep_cliff = multi && opts.tp_ep && n_stages >= 2;
  auto kv_tok_for_mode = [&](KvMode km_q) -> uint64_t {
    StateConfig kc_q;
    kc_q.set_kv(km_q);
    kc_q.extra_qsa_layers = m5_extra_qsa;
    return per_gpu_kv_bytes_per_token(st_shape, kc_q, tp_ep_cliff, n_stages);
  };
  vbi.kv_fp16_bytes = tot_toks * kv_tok_for_mode(KvMode::F16);
  vbi.kv_k16v8_bytes = tot_toks * kv_tok_for_mode(KvMode::K16V8);
  vbi.kv_k32_bytes = tot_toks * kv_tok_for_mode(KvMode::K32V16);
  vbi.kv_f32_bytes = tot_toks * kv_tok_for_mode(KvMode::F32);
  vbi.kv_int8_bytes = tot_toks * kv_tok_for_mode(KvMode::Int8);
  vbi.kv_k8v4_bytes = tot_toks * kv_tok_for_mode(KvMode::K8V4);
  vbi.kv_q4_bytes = tot_toks * kv_tok_for_mode(KvMode::Q4);
  {
    StateConfig kc_s;
    kc_s.set_kv(KvMode::F16);
    const StateBytes sb_s = state_bytes(st_shape, kc_s);
    const uint64_t K = static_cast<uint64_t>(n_stages);
    const uint64_t per_sl_st =
        tp_ep_cliff
            ? ((sb_s.gdn_per_request + K - 1) / K + (sb_s.conv_per_request + K - 1) / K +
               sb_s.ple_per_request + sb_s.ring_per_request)
            : (sb_s.gdn_per_request + sb_s.conv_per_request + sb_s.ple_per_request + sb_s.ring_per_request);
    vbi.gdn_state_fp32_bytes = static_cast<uint64_t>(eff_slots) * per_sl_st;
  }
  vbi.runtime_fixed_bytes =
      tp_ep_cliff ? std::min<uint64_t>(opts.avail_vram_bytes / 4, 1'680'000'000ULL)
                  : (multi ? 900'000'000ULL : 650'000'000ULL);
  if (is_m5) {
    const int dsa_buf_rows = opts.avail_vram_bytes <= (14ULL << 30) ? 256 : 512;
    vbi.runtime_fixed_bytes += mistral5_dsa_ws_shape(eff_ctx, dsa_buf_rows, mb.hp.indexer_top_k).total_bytes();
  }
  const bool d2_arch_ok = !is_m5;
  std::string d2_dir = d2_arch_ok ? opts.dflash2_model_dir : std::string();
  if (d2_arch_ok && opts.allow_dflash2 && d2_dir.empty()) {
    if (const auto d2_env = platform::env_utf8("VX_DFLASH2_MODEL"); d2_env && !d2_env->empty()) {
      d2_dir = *d2_env;
    }
  }
  const bool d2_topo_ok = d2_arch_ok && spec::dflash2::topology_allows_attach(multi, n_stages, opts.tp_ep);
  const auto tap_dump_env = platform::env_utf8("VX_DFLASH2_TAP_DIR");
  const bool d2_tap_dump = tap_dump_env && !tap_dump_env->empty();
  const bool d2_mode_ok = !exact_mode || sel.lossless_preset;
  const bool d2_tap_active =
      opts.allow_dflash2 && d2_topo_ok && !d2_dir.empty() && d2_mode_ok && !reproducible && !d2_tap_dump;
  if (opts.prefill_allowed && !opts.tp_ep) {
    if (opts.prefill_workspace_bytes >= 0) {
      vbi.pf_2buf_bytes = static_cast<uint64_t>(opts.prefill_workspace_bytes);
      vbi.pf_1buf_bytes = vbi.pf_2buf_bytes;
      vbi.pf_bufs_explicit = true;
      vbi.explicit_pf_1buf = false;
    } else {
      gpu::PfConfig p2{};
      const int eff_cc_maj = opts.cc_major > 0 ? opts.cc_major : 8;
      const int eff_cc_min = opts.cc_major > 0 ? opts.cc_minor : 0;
      p2.hilo = gpu::pf_resolve_hilo(sel, eff_cc_maj, eff_cc_min, /*throw_on_invalid=*/false);
      if (const char* env_chunk = std::getenv("VX_PF_CHUNK"); env_chunk && std::atoi(env_chunk) > 0) {
        p2.chunk = std::atoi(env_chunk);
      }
      p2.bufs = 2;
      gpu::PfConfig p1 = p2;
      p1.bufs = 1;
      vbi.pf_2buf_bytes = static_cast<uint64_t>(gpu::pf_host::pf_workspace_bytes(
          mb, p2, eff_ctx, eff_slots, -1, eff_cc_maj, eff_cc_min, false, gpu::pf_host::kPfCompiledCudaArchs, d2_tap_active));
      vbi.pf_1buf_bytes = static_cast<uint64_t>(gpu::pf_host::pf_workspace_bytes(
          mb, p1, eff_ctx, eff_slots, -1, eff_cc_maj, eff_cc_min, false, gpu::pf_host::kPfCompiledCudaArchs, d2_tap_active));
      double layer_max = 0.0;
      for (auto b : mb.bytes.routed_expert_per_layer) layer_max = std::max(layer_max, static_cast<double>(b));
      const PfBufEnv pbe = resolve_pf_buf_env(layer_max, opts.avail_vram_bytes);
      vbi.pf_bufs_explicit = pbe.explicit_set;
      vbi.explicit_pf_1buf = pbe.is_1buf;
    }
  }
  vbi.cc_major = opts.cc_major > 0 ? opts.cc_major : 8;
  vbi.cc_minor = opts.cc_minor;
  vbi.exact_mode = exact_mode;
  vbi.reproducible = reproducible;
  vbi.verify_mode = sel.verify;
  vbi.auto_lossless_only = auto_vp_lossless;
  vbi.has_tier_ssd = opts.has_tier_ssd;
  vbi.allow_kv_int8 = !sel.has_disable("kv_int8") && !auto_vp_lossless;
  vbi.allow_kv_q4 = !sel.has_disable("kv_q4") && !auto_vp_lossless;
  vbi.allow_dense_rq = allow_dense_rq;
  vbi.allow_head_rq = allow_head_rq;
  bool d2_use_q8 = true;
  if (const char* q8 = std::getenv("VX_DFLASH2_Q8"); q8 && *q8) d2_use_q8 = (std::atoi(q8) != 0);
  vbi.allow_draft_q4 = d2_use_q8 && (vbi.cc_major >= 7);
  vbi.kv_explicit = opts.kv_explicit;
  vbi.explicit_kv_mode = opts.explicit_kv_mode;
  vbi.dense_rq_explicit = res.dense_rq_explicit;
  vbi.explicit_dense_rq = exp_dense_rq;
  vbi.head_rq_explicit = res.head_rq_explicit;
  vbi.explicit_head_rq = exp_head_rq;

  auto env_non_auto = [](const char* k) -> bool {
    const char* v = std::getenv(k);
    return v && *v && !spec::dflash2::iequals_ascii(v, "auto");
  };
  vbi.dflash2_host_emb_explicit = env_non_auto("VX_DFLASH2_HOST_EMB");
  if (vbi.dflash2_host_emb_explicit) {
    vbi.explicit_dflash2_host_emb = spec::dflash2::env_host_emb(opts.avail_vram_bytes, res.stage_d2_hint);
  }
  vbi.dflash2_host_cb_explicit = env_non_auto("VX_DFLASH2_HOST_CB");
  if (vbi.dflash2_host_cb_explicit) {
    vbi.explicit_dflash2_host_cb = spec::dflash2::env_host_cb(opts.avail_vram_bytes, res.stage_d2_hint);
  }
  vbi.dflash2_q4_explicit = env_non_auto("VX_DFLASH2_Q4");
  if (vbi.dflash2_q4_explicit) {
    vbi.explicit_dflash2_q4 = spec::dflash2::env_q4_mode(vbi.cc_major, opts.avail_vram_bytes, d2_use_q8, res.stage_d2_hint);
  }
  vbi.dflash2_vocab_explicit = (std::getenv("VX_DFLASH2_VOCAB") && *std::getenv("VX_DFLASH2_VOCAB"));

  // Co-resident DFlash2 / DMTP footprint & exact split savings (shared identically by vx plan, notice, and gpu_backend).
  if (opts.allow_dflash2 && d2_topo_ok && !d2_dir.empty() && d2_mode_ok && !reproducible && !sel.verify) {
    std::vector<int> chk_devs = opts.planned_stage_devs;
    if (chk_devs.empty()) {
      for (size_t i = 0; i < n_stages; ++i) chk_devs.push_back(static_cast<int>(i));
    }
    const auto da_vp = spec::dflash2::resolve_env_device_assignment();
    bool co_res = false;
    const int tdev = chk_devs.back();
    for (int d : chk_devs) {
      if (da_vp.primary_on(d, tdev) || da_vp.secondary_on(d, tdev)) co_res = true;
    }
    if (co_res) {
      const auto* emb_t = mf.tensor("token_embd.weight") ? mf.tensor("token_embd.weight") : mf.tensor("token_embd");
      const int emb_type = emb_t ? static_cast<int>(emb_t->type) : 8;
      const uint64_t emb_rows = (emb_t && emb_t->shape.size() >= 2) ? emb_t->shape[1] : 0ULL;
      const auto* out_t = mf.tensor("output.weight") ? mf.tensor("output.weight")
                        : (mf.tensor("output") ? mf.tensor("output") : emb_t);
      const int out_type = out_t ? static_cast<int>(out_t->type) : emb_type;
      const uint64_t out_rows = (out_t && out_t->shape.size() >= 2) ? out_t->shape[1] : 0ULL;
      const std::filesystem::path gguf_dir =
          mf.shards().empty() ? std::filesystem::path() : mf.shards().front().path.parent_path();
      const auto d2_sh = spec::dflash2::read_checkpoint_shape(d2_dir, mb.hp.n_embd, mb.hp.n_vocab);
      const int active_v = spec::dflash2::resolve_active_vocab(d2_sh.vocab, mb.hp.n_vocab, emb_rows, out_rows);
      const int head_rows_128k = spec::dflash2::resolve_vocab_head_rows(
          d2_dir, gguf_dir, d2_sh.hidden_size, active_v, true, {}, opts.prefer_en_vocab);
      const int head_rows_64k = spec::dflash2::resolve_vocab_head_rows(
          d2_dir, gguf_dir, d2_sh.hidden_size, active_v, false, {}, opts.prefer_en_vocab);
      auto vp_full = spec::dflash2::make_env_engine_vram_params(
          d2_dir, d2_sh, gguf_dir, emb_type, mb.hp.n_vocab, eff_slots, eff_ctx,
          64ULL << 30, {}, out_type, vbi.cc_major, emb_rows, out_rows);
      vp_full.host_emb = false;
      vp_full.host_cb = false;
      vp_full.q4_mode = 0;
      vp_full.head_vocab_rows = head_rows_128k;
      auto vp_he = vp_full; vp_he.host_emb = true;
      auto vp_hcb = vp_he; vp_hcb.host_cb = true;
      auto vp_q4 = vp_hcb;
      vp_q4.q4_mode = vbi.allow_draft_q4 ? spec::dflash2::resolve_q4_mode(2, vbi.cc_major) : 0;
      auto vp_h64_ref = vp_hcb;
      vp_h64_ref.q4_mode = vbi.dflash2_q4_explicit
                               ? spec::dflash2::resolve_q4_mode(vbi.explicit_dflash2_q4, vbi.cc_major)
                               : vp_q4.q4_mode;
      auto vp_h64_cmp = vp_h64_ref;
      vp_h64_cmp.head_vocab_rows = head_rows_64k;
      const uint64_t b_full = spec::dflash2::estimate_engine_vram_bytes(d2_sh, vp_full);
      const uint64_t b_he = spec::dflash2::estimate_engine_vram_bytes(d2_sh, vp_he);
      const uint64_t b_hcb = spec::dflash2::estimate_engine_vram_bytes(d2_sh, vp_hcb);
      const uint64_t b_q4 = spec::dflash2::estimate_engine_vram_bytes(d2_sh, vp_q4);
      const uint64_t b_h64_ref = spec::dflash2::estimate_engine_vram_bytes(d2_sh, vp_h64_ref);
      const uint64_t b_h64_cmp = spec::dflash2::estimate_engine_vram_bytes(d2_sh, vp_h64_cmp);
      vbi.draft_full_bytes = b_full;
      vbi.draft_emb_savings = b_full > b_he ? (b_full - b_he) : 0ULL;
      vbi.draft_cb_savings = b_he > b_hcb ? (b_he - b_hcb) : 0ULL;
      vbi.draft_q4_savings = b_hcb > b_q4 ? (b_hcb - b_q4) : 0ULL;
      vbi.draft_head64k_savings = b_h64_ref > b_h64_cmp ? (b_h64_ref - b_h64_cmp) : 0ULL;
      if (vbi.dflash2_q4_explicit) {
        auto vp_eq4 = vp_hcb;
        vp_eq4.q4_mode = spec::dflash2::resolve_q4_mode(vbi.explicit_dflash2_q4, vbi.cc_major);
        const uint64_t b_eq4 = spec::dflash2::estimate_engine_vram_bytes(d2_sh, vp_eq4);
        vbi.explicit_draft_q4_savings = b_hcb > b_eq4 ? (b_hcb - b_eq4) : 0ULL;
      }
    }
    // Native MTP ALWAYS runs on the target rank(s), even when DFlash2 runs on a separate auxiliary GPU (VX_DFLASH2_DEVICE).
    if (spec::dflash2::checkpoint_has_dmtp_header(d2_dir)) {
      vbi.is_dmtp = true;
      spec::dflash2::MtpDrafterKind mtp_kind = opts.mtp_drafter_kind;
      if (mtp_kind == spec::dflash2::MtpDrafterKind::None) {
        if (opts.external_mtp_bytes > 0) mtp_kind = spec::dflash2::MtpDrafterKind::External;
        else if (mb.bytes.mtp > 0) mtp_kind = spec::dflash2::MtpDrafterKind::Embedded;
      }
      if (mtp_kind != spec::dflash2::MtpDrafterKind::None) {
        const char* env_dv = opts.allow_auto_vocab ? std::getenv("VX_DRAFT_VOCAB") : nullptr;
        const bool has_exp_dv = opts.has_explicit_draft_vocab || (env_dv && *env_dv);
        const std::string_view exp_dv =
            opts.has_explicit_draft_vocab ? std::string_view(opts.explicit_draft_vocab)
                                          : (env_dv ? std::string_view(env_dv) : std::string_view{});
        spec::dflash2::NativeMtpVramParams mp{};
        mp.kind = mtp_kind;
        mp.embedded_mtp_bytes = mb.bytes.mtp;
        mp.external_mtp_bytes = opts.external_mtp_bytes;
        mp.n_expert = mb.hp.n_expert;
        mp.n_expert_used = mb.hp.n_expert_used;
        mp.n_stages = n_stages;
        mp.tp_ep = opts.tp_ep;
        mp.slots = eff_slots;
        mp.explicit_mtp_rows = opts.explicit_mtp_rows;
        mp.allow_auto_vocab = opts.allow_auto_vocab;
        mp.allow_mtp_lru = !sel.has_disable("mtp_resident") && !sel.has_disable("lru");
        mp.has_explicit_main_head = opts.has_explicit_main_head;
        mp.explicit_main_head = opts.explicit_main_head;
        mp.has_explicit_draft_vocab = has_exp_dv;
        mp.explicit_draft_vocab = exp_dv;
        mp.has_explicit_mtp_resident = opts.has_explicit_mtp_resident;
        mp.explicit_mtp_resident = opts.explicit_mtp_resident;
        const auto mtp_est = spec::dflash2::estimate_native_mtp_vram(mp);
        vbi.mtp_fixed_bytes = mtp_est.base_bytes;
        vbi.mtp_diet_savings = mtp_est.diet_savings;
      }
    }
  }

  res.active = true;
  res.kv_explicit = vbi.kv_explicit;
  res.pf_bufs_explicit = vbi.pf_bufs_explicit;
  res.plan = compute_vram_budget_plan(vbi);
  res.dflash2_plan.prefer_en_vocab = opts.prefer_en_vocab;
  if (vbi.draft_full_bytes > 0 && !exact_mode && !reproducible) {
    res.dflash2_plan.active = true;
    res.dflash2_plan.host_emb = res.plan.dflash2_host_emb;
    res.dflash2_plan.host_cb = res.plan.dflash2_host_cb;
    res.dflash2_plan.q4_mode = res.plan.dflash2_q4;
    res.dflash2_plan.prefer_128k = res.plan.dflash2_prefer_128k;
  }
  finalize_rq_savings_and_hint(res.plan.dense_rq, res.plan.head_rq);
  return res;
}

ModelVramPlanResult evaluate_model_vram_plan(const gguf::ModelFiles& mf,
                                             const model::ModelBinding& mb,
                                             const std::vector<Card>& cards,
                                             int slots, int ctx,
                                             const kern::Selection& sel,
                                             std::optional<KvMode> cli_kv,
                                             bool cli_kv_was_set,
                                             bool prefill_allowed,
                                             bool allow_dflash2,
                                             int cc_major,
                                             int cc_minor,
                                             const std::vector<int>& card_devs,
                                             std::optional<bool> prefer_en_vocab) {
  const bool m5_mtp_active =
      mb.hp.is_mistral5() && resolve_mistral5_mtp_active(mf, mb, allow_dflash2, false, {}, true);
  if (cards.empty()) {
    ModelVramPlanResult empty{};
    empty.mistral5_mtp_active = m5_mtp_active;
    return empty;
  }
  uint64_t min_vram = 0, sum_vram = 0;
  for (const auto& card : cards) {
    if (card.vram == 0) continue;
    min_vram = (min_vram == 0) ? card.vram : std::min(min_vram, card.vram);
    sum_vram += card.vram;
  }
  if (min_vram == 0) {
    ModelVramPlanResult empty{};
    empty.mistral5_mtp_active = m5_mtp_active;
    return empty;
  }
  const size_t n_cards = cards.size();
  const bool multi = n_cards > 1;
  const ResolvedCliKv rkv = resolve_cli_kv_policy(sel, cli_kv, cli_kv_was_set);
  ModelVramPlanOptions opts{};
  opts.avail_vram_bytes = min_vram;
  opts.n_stages = n_cards;
  opts.min_stage_share =
      (multi && sum_vram > 0)
          ? std::clamp(static_cast<double>(min_vram) / static_cast<double>(sum_vram),
                       0.25 / static_cast<double>(n_cards), 1.0)
          : 1.0;
  opts.slots = slots;
  opts.ctx = ctx;
  opts.prefill_allowed = prefill_allowed;
  opts.cc_major = cc_major;
  opts.cc_minor = cc_minor;
  opts.explicit_kv_mode = rkv.mode;
  opts.kv_explicit = rkv.is_explicit;
  opts.allow_dflash2 =
      allow_dflash2 && (sel.mode == kern::Mode::Default || sel.lossless_preset) &&
      !sel.require_batch_invariance && !sel.verify;
  opts.mistral5_mtp_active = m5_mtp_active;
  if (opts.allow_dflash2) {
    if (const auto d2_env = platform::env_utf8("VX_DFLASH2_MODEL");
        d2_env && !d2_env->empty() && spec::dflash2::checkpoint_has_dmtp_header(*d2_env)) {
      const std::filesystem::path model_dir =
          mf.shards().empty() ? std::filesystem::path() : mf.shards().front().path.parent_path();
      const bool is_fn = (mb.hp.n_layer == 48 && mb.hp.n_expert == 512 && mb.hp.n_vocab == 248320);
      const auto dr = spec::dflash2::resolve_dmtp_drafter(model_dir, mb.has_embedded_mtp, is_fn);
      if (!dr.usable()) {
        opts.allow_dflash2 = false;
      } else {
        opts.mtp_drafter_kind = dr.kind;
        if (dr.kind == spec::dflash2::MtpDrafterKind::External) {
          opts.external_mtp_bytes = spec::dflash2::kExternalMtpBodyEstBytes;
        }
      }
    }
  }
  opts.prefer_en_vocab = prefer_en_vocab;
  opts.planned_stage_devs = card_devs;
  return evaluate_model_vram_plan(mf, mb, sel, opts);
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
      init_fn = reinterpret_cast<int (*)()>(reinterpret_cast<void*>(GetProcAddress(lib, "nvmlInit_v2")));
      shutdown_fn = reinterpret_cast<int (*)()>(reinterpret_cast<void*>(GetProcAddress(lib, "nvmlShutdown")));
      by_pci_fn = reinterpret_cast<int (*)(const char*, Dev*)>(
          reinterpret_cast<void*>(GetProcAddress(lib, "nvmlDeviceGetHandleByPciBusId_v2")));
      mem_fn = reinterpret_cast<int (*)(Dev, Mem*)>(
          reinterpret_cast<void*>(GetProcAddress(lib, "nvmlDeviceGetMemoryInfo")));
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
