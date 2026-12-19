#pragma once
// Host-side S4 streaming plan. The pinned pool is stable; the VRAM table may change between windows.
// Size buffers for every RAM-backed expert. Under S3's hold, each run may omit its current VRAM copies.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <limits>
#include <span>
#include <stdexcept>
#include <string_view>
#include <utility>
#include <vector>

#include "core/cuda_arch_compat.h"
#include "kern/registry.h"
#include "model/qwen4exp.h"
#include "prefill/prefill.h"
#include "quant/fitq.h"

namespace vx::gpu::pf_host {

// S5 subtracts this caller-owned pinned staging from the configured expert RAM cap.
inline constexpr uint64_t kTierPrefillHostBytes = 2ull * 64 * 1024 * 1024;

inline bool pf_should_auto_1buf(double stage_layer_max, uint64_t card_vram) {
  const char* env_auto_1buf = std::getenv("VX_PF_AUTO_1BUF");
  const bool auto_1buf_on = (env_auto_1buf && env_auto_1buf[0] != '\0' && env_auto_1buf[0] != '0');
  if (!auto_1buf_on || stage_layer_max <= 0.0) return false;
  return stage_layer_max >= 2.0e9 || (card_vram > 0 && stage_layer_max > 0.10 * static_cast<double>(card_vram));
}

// True on consumer/workstation Ampere+ (sm_86/87/89/120) where Track A's compact SMEM,
// 3-pass LPT FITQ IMMA, and Q8 native IMMA auto-activate.
// Strictly false on datacenter sm_80 (A100 / CMP 170HX) / sm_90 / sm_100 and pre-Ampere GPUs.
inline constexpr bool pf_use_sm86_opt_cc(int cc_major, int cc_minor) {
  const int cc = cc_major * 10 + cc_minor;
  return (cc >= 86 && cc < 90) || cc >= 120;
}

inline constexpr bool pf_arch_pack_is_ampere() {
  return kern::pf_arch_pack_is_ampere();
}

// Delegates to the single source of truth in kern/registry.h (shared with gpu::pf_resolve_hilo and L3 compat hashing).
inline bool pf_hi_auto_default(int cc_major, int cc_minor, const kern::Selection& sel) {
  return kern::pf_hi_auto_default(cc_major, cc_minor, sel);
}

#if defined(VX_COMPILED_CUDA_ARCHS)
inline constexpr const char* kPfCompiledCudaArchs = VX_COMPILED_CUDA_ARCHS;
#else
inline constexpr const char* kPfCompiledCudaArchs = nullptr;
#endif

// Returns true iff compiled CUDA target list provides an sm_80+ SASS or PTX image runnable on (cc_major, cc_minor).
// When csv == nullptr (host-only build without VX_CUDA), assumes sm_80+ support whenever CX_ARCH_PACK_AMPERE is active.
inline bool pf_compiled_arch_supports_sm80(int cc_major, int cc_minor,
                                           const char* csv = kPfCompiledCudaArchs) {
  if (cc_major * 10 + cc_minor < 80) return false;
  if (csv == nullptr) return pf_arch_pack_is_ampere();
  return core::cuda_arch_list_supports(cc_major, cc_minor, 80, csv, /*empty_means_supported=*/false);
}

// Single source of truth for Ampere+ prefill workspace & external-scratch policy shared by
// host VRAM planning (pf_workspace_bytes) and runtime allocation (Prefiller::Impl::alloc_workspace).
struct PfArchWsPolicy {
  bool sm80_compiled = false;
  bool sm86_opt = false;
  bool fitq_imma_ws = false;  // unified FITQ IMMA S4 scratch (omits PB/PG/gbuf/ubuf/yfx; binds ext_fitq_ws)
  bool gdn_amp_ws = false;    // budgeted S4 scratch slice for 2-stage Ampere GDN recurrence (binds ext_gdn_ws)
  bool q8_imma_ws = false;    // budgeted S4 workspace for Q8 native IMMA input quant (binds ext_q8_ws)
};

inline PfArchWsPolicy pf_arch_ws_policy(int cc_major, int cc_minor, bool hilo, bool shared_device,
                                        bool fitq_model_ok, bool gdn_shape_ok,
                                        const char* compiled_archs_csv = kPfCompiledCudaArchs,
                                        bool ampere_pack = pf_arch_pack_is_ampere()) {
  PfArchWsPolicy out{};
  out.sm86_opt = pf_use_sm86_opt_cc(cc_major, cc_minor);
  out.sm80_compiled = ampere_pack && pf_compiled_arch_supports_sm80(cc_major, cc_minor, compiled_archs_csv);
  if (!out.sm80_compiled || shared_device || cc_major < 8) return out;

  const char* env_fitq = std::getenv("VX_PF_FITQ_IMMA");
  const bool fitq_env_on = (!env_fitq || !*env_fitq) ? true : (std::atoi(env_fitq) != 0);
  out.fitq_imma_ws = !hilo && fitq_env_on && fitq_model_ok;

  const char* env_gdn = std::getenv("VX_PF_AMPERE_GDN");
  const bool gdn_env_on = (!env_gdn || !*env_gdn) ? true : (std::atoi(env_gdn) != 0);
  out.gdn_amp_ws = gdn_env_on && gdn_shape_ok;

  const char* env_q8 = std::getenv("VX_PF_Q8_IMMA");
  const int q8_mode = (!env_q8 || !*env_q8) ? -1 : (std::atoi(env_q8) != 0 ? 1 : 0);
  // Budget Q8/HC INT8 IMMA & FP16 X workspace across ALL sm_80+ GPUs (A100/CMP 170HX 624 TOPS IMMA + sm_86+).
  out.q8_imma_ws = !hilo && (q8_mode != 0);
  return out;
}

// Prefill workspace upper bound (bytes) for the engine's VRAM plan: the engine leaves it free next to its margin, the
// rest becomes expert cache (static market). Mirrors Prefiller's allocation: chunk residual, pass input buffer,
// sub-chunk buffers, the stream buffers (a whole layer's experts, the bound), the indexer score block and the head rows.
// layer_max_bytes > 0: the largest layer stream measured on the loaded engine (else every routed expert of the largest
// layer).
inline double pf_workspace_bytes(const model::ModelBinding& mb, const gpu::PfConfig& p, int max_context, int max_requests,
                          double layer_max_bytes = -1, int cc_major = 0, int cc_minor = 0,
                          bool shared_device = false,
                          const char* compiled_archs_csv = kPfCompiledCudaArchs,
                          bool dflash2_tap = false) {
  const auto& h = mb.hp;
  const double H = h.n_embd, HCH = static_cast<double>(h.n_embd) * h.hc_count, ff = h.expert_ff, used = h.n_expert_used;
  const int C = std::min(p.chunk, max_context), S = std::min(p.sub, C);
  const double Sd = static_cast<double>(S);
  const double qq = static_cast<double>(h.n_head) * h.key_length;
  const int gdp_p = h.is_mistral5() ? std::max(1, h.gdp_householder) : 1;
  const double conv = h.is_mistral5()
                          ? (static_cast<double>(1 + gdp_p) * h.ssm_group * h.ssm_state + static_cast<double>(gdp_p) * h.ssm_inner)
                          : (2.0 * h.ssm_group * h.ssm_state + h.ssm_inner);
  const double moe_d = (h.is_mistral5() && h.moe_latent_dim > 0) ? static_cast<double>(h.moe_latent_dim) : H;
  const double fs = std::max<double>(h.shared_ff > 0 ? h.shared_ff : ff, h.dense_ff);
  const double kmax = std::max({HCH, qq, static_cast<double>(h.ssm_inner), H, static_cast<double>(h.dense_ff)});
  const double limb_b = p.hilo ? 4.0 : 2.0;  // PA/PB/PG allocate .l only when hilo=true

  // Unified Ampere+ workspace policy shared 1:1 with Prefiller::Impl::alloc_workspace().
  bool all_routed_fitq = false;
  bool seen_routed = false;
  for (const auto& bt : mb.tensors) {
    if (!bt.info || bt.category != model::Category::RoutedExpert) continue;
    seen_routed = true;
    if (!quant::fitq::is_fitq(static_cast<int>(bt.info->type))) {
      all_routed_fitq = false;
      break;
    }
    all_routed_fitq = true;
  }
  const bool fitq_model_ok = !h.is_mistral5() && seen_routed && all_routed_fitq &&
                             ((h.n_embd & 127) == 0) && ((h.expert_ff & 127) == 0) &&
                             h.n_expert > 0 && h.n_expert <= 512 && S <= 32767;
  const bool gdn_shape_ok = !h.is_mistral5() && h.ssm_state == 128 && h.ssm_group > 0 && h.ssm_dt_rank > 0 &&
                            (h.ssm_dt_rank % h.ssm_group) == 0;
  const PfArchWsPolicy ws_pol = pf_arch_ws_policy(
      cc_major, cc_minor, p.hilo, shared_device, fitq_model_ok, gdn_shape_ok, compiled_archs_csv);
  const bool fitq_imma = ws_pol.fitq_imma_ws;

  // Unified scratch union: hc_ple (normed + mw + sigb), gdn (with Ampere GDN ws & ob2 alias), qsa, moe (with FITQ IMMA ws).
  const double hc_ple_b = Sd * 4.0 * (2.0 * HCH + h.hc_count);
  const double nch = std::ceil(Sd / 32.0);
  const double gdn_amp_ws_b =
      ws_pol.gdn_amp_ws
          ? (nch * (static_cast<double>(h.ssm_dt_rank) * (2.0 * 8192.0 + 2048.0 + 272.0) +
                    static_cast<double>(h.ssm_group) * (2.0 * 8192.0)) + 4096.0)
          : 0.0;
  const double gdn_b = Sd * 4.0 * (static_cast<double>(h.ssm_inner) + 2.0 * gdp_p * h.ssm_dt_rank + conv) +
                       std::max(Sd * 4.0 * conv, gdn_amp_ws_b + Sd * 4.0 * h.ssm_inner);
  const double qsa_b = Sd * 4.0 * (3.0 * qq + 2.0 * h.n_head_kv * h.key_length +
                                   2.0 * h.indexer_heads * h.indexer_key_length + h.indexer_key_length);
  const double cells = Sd * used;
  const double cpos = cells + 8.0 * h.n_expert;
  const double norm_end_b = Sd * 4.0 * HCH;
  double moe_b = 0.0;
  if (fitq_imma) {
    const double imma_tmp = Sd * (H / 128.0) * 144.0 + cpos * (ff / 128.0) * 144.0 + 4096.0;
    const double sh_tmp = Sd * 4.0 * (3.0 * ff);
    const double persist_off = std::max({norm_end_b, imma_tmp, sh_tmp});
    moe_b = persist_off + cpos * H * 2.0 + Sd * H * 4.0 + cells * 4.0 +
            (std::ceil(cpos / 64.0) + h.n_expert + 32.0) * 16.0 + 4096.0;
  } else {
    const double moe_tmp = h.is_mistral5()
                               ? 4.0 * ((h.ungated_experts ? 1.0 : 2.0) * cpos * ff + Sd * (2.0 * fs + 2.0 * moe_d))
                               : 4.0 * (2.0 * cpos * ff + Sd * 3.0 * ff);
    moe_b = std::max(norm_end_b, moe_tmp) + Sd * 4.0 * H + 4096.0;
  }
  const double scratch_b = std::max({hc_ple_b, gdn_b, qsa_b, moe_b});

  // Persistent sub-chunk buffers (normed & mw now live inside scratch_b).
  const double fixed_sub = Sd * (4.0 * (h.hc_low_rank + h.hc_count + 2.0 * H + h.n_expert + 2.0) +
                                 (limb_b * kmax + 4.0 * kmax / 32.0 + 4.0) + used * 8.0);
  const double q8_imma_b = ws_pol.q8_imma_ws
                               ? (Sd * (kmax + 4.0 * kmax / 32.0) + 4096.0)
                               : 0.0;
  double moe_prep_b = 0.0;
  if (fitq_imma) {
    // Unified FITQ IMMA omits PB/PG/yfx entirely (MTP batch fc_h slices through PA when PG.h == nullptr).
    moe_prep_b = cpos * 4.0 + (std::ceil(cells / 32.0) + h.n_expert) * 16.0;
  } else {
    moe_prep_b = cpos * (limb_b * ff + 4.0 * ff / 32.0 + 4.0 + limb_b * moe_d + 4.0 * moe_d / 32.0 + 4.0 + 4.0) +
                 Sd * 8.0 * H + (std::ceil(cells / 32.0) + h.n_expert) * 16.0;
  }

  double layer_max = layer_max_bytes;
  if (layer_max < 0) {
    layer_max = 0.0;
    for (auto b : mb.bytes.routed_expert_per_layer) layer_max = std::max(layer_max, static_cast<double>(b));
  }
  int ix_ratio = h.is_mistral5() ? 1 : 4;
  for (int r : h.compress_ratios) {
    if (r > 0) {
      ix_ratio = r;
      break;
    }
  }
  const double ix_ratio_d = static_cast<double>(std::max(1, ix_ratio));
  const double top_k_d = static_cast<double>(std::max(2048, h.indexer_top_k));
  const double sel = static_cast<double>(p.sel_rows) * (static_cast<double>(max_context) / ix_ratio_d) * 4 +
                     p.sel_rows * (top_k_d + 4.0) * 4;
  const int eff_logit_rows = std::min(p.logit_rows, S);
  const double head = static_cast<double>(eff_logit_rows) * (h.n_vocab * 4.0 + HCH * 4);
  int n_qsa = 0;
  for (auto k : mb.kinds) n_qsa += (k == model::LayerKind::QSA);
  if (n_qsa == 0) {
    for (int r : h.compress_ratios) n_qsa += r != 0;
  }
  const double idx = p.idx_tc ? static_cast<double>(max_requests) * n_qsa * (static_cast<double>(max_context) / ix_ratio_d) * 260 +
                                    p.sel_rows * (1024.0 + 16 + (max_context / 64.0 + 32) * 4 + top_k_d * 16)
                              : 0;
  double embd_row_b = 0.0, ple_row_b = 0.0;
  for (const auto& bt : mb.tensors) {
    if (!bt.info || bt.info->shape.size() < 2 || bt.info->shape[1] == 0) continue;
    if (bt.category == model::Category::TokenEmbd && embd_row_b <= 0.0)
      embd_row_b = static_cast<double>(bt.info->nbytes) / static_cast<double>(bt.info->shape[1]);
    else if (bt.category == model::Category::PleTable && ple_row_b <= 0.0)
      ple_row_b = static_cast<double>(bt.info->nbytes) / static_cast<double>(bt.info->shape[1]);
  }
  if (embd_row_b <= 0.0)
    embd_row_b = (h.n_vocab > 0 && mb.bytes.token_embd > 0)
                     ? static_cast<double>(mb.bytes.token_embd) / static_cast<double>(h.n_vocab)
                     : H * 2.0;
  if (ple_row_b <= 0.0 && !h.ple_layers.empty() && h.ple_dim > 0)
    ple_row_b = h.ple_dim * 2.0;
  const int ple_rows = !h.ple_layers.empty() ? std::max(0, h.ple_ngram - 1) * std::max(0, h.ple_heads_per_ngram) : 0;
  const double embd_stride = std::ceil((embd_row_b + 16.0) / 16.0) * 16.0;
  const double ple_stride = ple_rows > 0 ? std::ceil((ple_rows * ple_row_b + 16.0) / 16.0) * 16.0 : 16.0;
  const int nsub_max = std::max(1, (C + std::max(1, S) - 1) / std::max(1, S));
  const double pass_in = static_cast<double>(C) * (embd_stride + ple_stride + 32.0) + nsub_max * 4096.0 + 65536.0;
  const double gdn_bak = static_cast<double>(std::max(1, max_requests)) * h.ssm_inner * h.ssm_state * 4.0;
  // Prefiller::Impl::alloc_workspace allocates d2_pf_tap [C, kNumTapLayers(=5), H] fp16 when DFlash2 live tapping is active.
  const double d2_tap_b = dflash2_tap ? (static_cast<double>(C) * 5.0 * H * 2.0 + 4096.0) : 0.0;
  return static_cast<double>(C) * HCH * 4 + d2_tap_b + pass_in + fixed_sub + q8_imma_b + moe_prep_b + scratch_b +
         p.bufs * layer_max + sel + head + idx + gdn_bak + 64e6;
}


struct StreamCopy {
  int64_t source = 0, destination = 0, bytes = 0;
};
struct StreamLayer {
  int64_t source = 0, bytes = 0;
  std::vector<int64_t> offsets;  // packed destination offsets; -1 for experts served from held VRAM
  std::vector<StreamCopy> copies;
};

// Tier sources need no borrowed resident pointers. Capacity covers every expert; a held run packs only misses.
inline StreamLayer tier_stream_layer(std::span<const uint64_t> vram, uint64_t blob, bool omit_held_vram = false) {
  StreamLayer plan;
  plan.offsets.assign(vram.size(), -1);
  if (blob == 0) return plan;  // non-MoE layer (e.g. Mistral 5 DenseReLU2 or mixer-only block)
  const auto limit = static_cast<uint64_t>(std::numeric_limits<int64_t>::max());
  const uint64_t aligned_blob = (blob + 15ULL) & ~15ULL;
  if (aligned_blob < blob || aligned_blob > limit || vram.size() > limit / aligned_blob)
    throw std::invalid_argument("prefill: invalid tier expert count or blob size");
  for (size_t e = 0; e < vram.size(); ++e) {
    if (omit_held_vram && vram[e]) continue;
    plan.bytes = (plan.bytes + 15) & ~int64_t{15};
    plan.offsets[e] = plan.bytes;
    plan.bytes += static_cast<int64_t>(blob);
  }
  return plan;
}

inline StreamLayer chunked_stream_layer(std::span<const uint64_t> vram,
                                        std::span<const uint8_t* const> host_blobs,
                                        uint64_t blob, bool omit_held_vram = false) {
  const auto limit = static_cast<uint64_t>(std::numeric_limits<int64_t>::max());
  if (vram.size() != host_blobs.size() || blob > limit)
    throw std::invalid_argument("prefill: invalid chunked expert table shape or blob size");
  StreamLayer plan;
  plan.offsets.assign(host_blobs.size(), -1);
  if (blob == 0) return plan;  // non-MoE layer
  for (size_t e = 0; e < host_blobs.size(); ++e) {
    if (!host_blobs[e]) {
      if (!vram[e]) throw std::invalid_argument("prefill: expert has neither VRAM nor a pinned RAM copy");
      continue;
    }
    if (omit_held_vram && vram[e]) continue;
    plan.bytes = (plan.bytes + 15) & ~int64_t{15};
    const int64_t src_addr = static_cast<int64_t>(reinterpret_cast<uintptr_t>(host_blobs[e]));
    const int64_t bytes = static_cast<int64_t>(blob);
    if (!plan.copies.empty() && plan.copies.back().source + plan.copies.back().bytes == src_addr &&
        plan.copies.back().destination + plan.copies.back().bytes == plan.bytes) {
      plan.copies.back().bytes += bytes;
    } else {
      plan.copies.push_back({src_addr, plan.bytes, bytes});
    }
    plan.offsets[e] = plan.bytes;
    plan.bytes += bytes;
  }
  if (!plan.copies.empty()) plan.source = plan.copies.front().source;
  return plan;
}

inline StreamLayer stream_layer(std::span<const uint64_t> vram, std::span<const uint64_t> host,
                               uint64_t base, uint64_t blob, bool omit_held_vram = false) {
  if (vram.size() != host.size())
    throw std::invalid_argument("prefill: invalid expert table shape or blob size");
  StreamLayer plan;
  plan.offsets.assign(host.size(), -1);
  if (blob == 0) return plan;  // non-MoE layer
  std::vector<std::pair<uint64_t, size_t>> addresses;
  const auto limit = static_cast<uint64_t>(std::numeric_limits<int64_t>::max());
  for (size_t e = 0; e < host.size(); ++e) {
    if (!host[e]) {
      if (!vram[e]) throw std::invalid_argument("prefill: expert has neither VRAM nor a pinned RAM copy");
      continue;
    }
    if (!base || host[e] < base || blob > limit || host[e] - base > limit - blob)
      throw std::invalid_argument("prefill: expert outside the pinned RAM address range");
    addresses.emplace_back(host[e] - base, e);
  }
  if (addresses.empty()) return plan;
  std::sort(addresses.begin(), addresses.end());
  // Allow non-overlapping 16-byte blob rounding and 4096-byte page-alignment gaps inserted at 256 MiB
  // cudaHostRegister span boundaries (<= 8192 B), while rejecting overlaps or stray cross-layer pointers.
  uint64_t min_next = addresses.front().first;
  for (const auto& [address, expert] : addresses) {
    if (address < min_next || address - min_next > 8192ULL)
      throw std::invalid_argument("prefill: RAM-backed experts are not a contiguous, non-overlapping layer range");
    min_next = address + blob;  // every address + blob was checked above
    if (omit_held_vram && vram[expert]) continue;
    plan.bytes = (plan.bytes + 15) & ~int64_t{15};
    const int64_t src = static_cast<int64_t>(address), bytes = static_cast<int64_t>(blob);
    if (!plan.copies.empty() && plan.copies.back().source + plan.copies.back().bytes == src &&
        plan.copies.back().destination + plan.copies.back().bytes == plan.bytes)
      plan.copies.back().bytes += bytes;
    else
      plan.copies.push_back({src, plan.bytes, bytes});
    plan.offsets[expert] = plan.bytes;
    plan.bytes += bytes;
  }
  if (!plan.copies.empty()) plan.source = plan.copies.front().source;
  return plan;
}

}  // namespace vx::gpu::pf_host
