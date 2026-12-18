#pragma once
// Pure host-side DFlash2 / DMTP tap configuration and discrete bucket-aware cutoff policy.
// Compiled into vxspec (host library) so both the CUDA runtime (`src/spec/dflash2_cuda.cu`)
// and host-only CI / ASan unit tests exercise the exact same policy math.
#include <algorithm>
#include <array>
#include <cerrno>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <limits>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

#include "platform/platform.h"

namespace vx::spec::dflash2 {

inline constexpr int kNumTapLayers = 5;
inline constexpr int kMaxBatchReqs = 16;
inline constexpr uint64_t kMaxKvCacheBudgetBytes = 4ULL << 30;  // 4 GiB KV budget cap matching dflash2_engine.cuh
inline constexpr uint64_t kPrefer128kVramBytes = 10ULL << 30;   // < 10 GiB (6/8 GiB GPUs) uses 64K vocab + auto Q4=2
inline constexpr uint64_t kAutoQ4MaxVramBytes = kPrefer128kVramBytes;
inline constexpr uint64_t kAutoHostEmbMaxVramBytes = 13'500'000'000ULL;  // <= 13.5 GB (6/8/10/12 GiB) keeps token_embd in mapped RAM
inline constexpr int kHeadInitChunkRows = 4096;  // streaming chunk size (multiple of 16) for output head dequant+pack

// Shared topology eligibility check for standalone DFlash2 / DMTP attachment
// (all tap layers must reside on one rank: single-card or single-clique TP+EP).
inline bool topology_allows_attach(bool has_multi_stages, size_t n_planned_stages, bool planned_tp_ep) {
  return !has_multi_stages || planned_tp_ep || (n_planned_stages <= 1);
}

// Host-side checkpoint geometry (CUDA-free, shared by planner, serving, and dflash2_engine.cuh).
struct CheckpointShape {
  int layers = 5;
  int hidden_size = 2560;
  int intermediate_size = 7680;
  int q_heads = 32;
  int kv_heads = 8;
  int head_dim = 128;
  int conv_group_size = 16;
  int sel_rank = 256;
  int vocab = 248320;
  int block_size = 8;
  int sliding_window = 2048;
  bool has_block_size = false;
  bool loaded_from_file = false;
};

// Dynamic model-footprint context for model-aware VRAM tiering (zero hardcoded GPU-size walls).
// When `total_model_vram_bytes > 0`, drafter memory policies (host_emb, host_cb, q4, 128k vs 64k)
// derive purely from available VRAM vs actual loaded model footprint + overhead:
//   - Surplus (avail >= total_model + overhead + draft_full): keeps everything in GPU HBM/VRAM.
//   - Offloading/Tight (avail < total_full): moves zero-loss tables (emb + codebooks) to mapped RAM.
//   - Critically squeezed (avail for experts < 25% of routed experts, or non-expert overflows):
//     enables Q4 drafter + 64K compact head (target verification stays strictly lossless).
struct ModelFootprintHint {
  uint64_t total_model_vram_bytes = 0;   // dense + routed_expert on this rank/stage (0 = unknown/standalone)
  uint64_t dense_bytes = 0;              // fixed dense + head weights on this rank/stage
  uint64_t routed_expert_bytes = 0;      // routed MoE experts on this rank/stage (0 for dense models)
  uint64_t non_draft_overhead_bytes = 0; // KV + recurrent state + prefill WS + runtime (0 = default estimate)
};

// Resolved drafter memory policy propagated from VramBudgetPlan -> reserve / ExtraKvCurve -> DFlash2Engine::init
// so planner, S3 reservation, and actual CUDA loader never drift. Explicit non-"auto" env vars still override.
struct DraftPlanOverride {
  bool active = false;
  bool host_emb = false;
  bool host_cb = false;
  int q4_mode = 0;
  bool prefer_128k = true;
  std::optional<bool> prefer_en_vocab{};
};

// Sliding-window ring-buffer capacity for DFlash2/DMTP KV cache:
// When `sliding_window > 0`, caps physical KV storage to the smallest power-of-2 >= sliding_window + 512
// (e.g. 4096 for window=2048, giving 2048 tokens of rollback cushion while saving 63-315 MB/slot at 16K-64K).
inline int kv_ring_capacity(int max_ctx, int sliding_window = 2048) {
  const int eff_ctx = std::max(1, max_ctx);
  if (sliding_window <= 0) return eff_ctx;
  const int need = sliding_window + 512;
  int ring = 1;
  while (ring < need && ring < (1 << 20)) ring <<= 1;
  return (eff_ctx > ring) ? ring : eff_ctx;
}

// Exact per-slot fp16 KV cache footprint of a DFlash2 / DMTP draft engine.
// Shared directly between split_plan.cpp and dflash2_engine.cuh so planner and allocator never drift.
// Pass `sliding_window > 0` (e.g. `shape.sliding_window`) to apply ring-buffer clamping; 0 = full `max_ctx`.
inline uint64_t kv_bytes_per_slot(int layers, int kv_heads, int head_dim, int max_ctx, int sliding_window = 0) {
  const uint64_t l = static_cast<uint64_t>(std::max(1, layers));
  const uint64_t kv_dim = static_cast<uint64_t>(std::max(1, kv_heads)) *
                          static_cast<uint64_t>(std::max(1, head_dim));
  const uint64_t ctx = static_cast<uint64_t>(kv_ring_capacity(max_ctx, sliding_window));
  return l * 2ull * ctx * kv_dim * 2ull;  // layers * (K + V) * ring_cap * kv_dim * sizeof(fp16)
}

// Shared effective KV slot count under the loader's 4 GiB KV cache cap and optional measured live free VRAM.
// Pass `std::nullopt` when live free VRAM is not yet measured (planner side -> 4 GiB cap);
// pass a measured value (including `0`, e.g. exhausted VRAM or simulated cap reached) to enforce live headroom.
inline int effective_kv_slots(int requested_slots, uint64_t per_slot_kv,
                              std::optional<uint64_t> free_vram_b) {
  if (requested_slots <= 1) return 1;
  uint64_t budget_b = kMaxKvCacheBudgetBytes;
  if (free_vram_b.has_value()) {
    const uint64_t fv = *free_vram_b;
    const uint64_t safe_free = (fv > (1024ULL << 20))
                                   ? (fv - (1024ULL << 20))
                                   : ((fv > (768ULL << 20)) ? (fv / 3) : 0ULL);
    const uint64_t third_free = (fv > (1ULL << 30)) ? (fv / 3) : 0ULL;
    budget_b = std::min<uint64_t>(kMaxKvCacheBudgetBytes, std::max<uint64_t>(third_free, safe_free));
  }
  const int by_mem = (per_slot_kv > 0) ? static_cast<int>(budget_b / per_slot_kv) : 1;
  return std::clamp(requested_slots, 1, std::min(kMaxBatchReqs, std::max(1, by_mem)));
}

// Planner convenience overload (0 = unmeasured -> 4 GiB cap; positive = measured live free VRAM).
inline int effective_kv_slots(int requested_slots, uint64_t per_slot_kv, uint64_t free_vram_b = 0) {
  return effective_kv_slots(requested_slots, per_slot_kv,
                            free_vram_b > 0 ? std::optional<uint64_t>(free_vram_b) : std::nullopt);
}

// Shared ASCII case-insensitive equality helper for env parsing.
inline bool iequals_ascii(std::string_view a, std::string_view b) {
  if (a.size() != b.size()) return false;
  for (size_t i = 0; i < a.size(); ++i) {
    const unsigned char ca = static_cast<unsigned char>(a[i]);
    const unsigned char cb = static_cast<unsigned char>(b[i]);
    const unsigned char la = (ca >= 'A' && ca <= 'Z') ? static_cast<unsigned char>(ca + ('a' - 'A')) : ca;
    const unsigned char lb = (cb >= 'A' && cb <= 'Z') ? static_cast<unsigned char>(cb + ('a' - 'A')) : cb;
    if (la != lb) return false;
  }
  return true;
}

// Effective draft-device VRAM honoring VX_SIM_STAGE_VRAM_GB / VX_SIM_VRAM_GB identically to gpu::sim_vram_bytes_for_device().
inline uint64_t effective_draft_vram_bytes(int dev_idx, uint64_t phys_vram_b) {
  const char* sv = std::getenv("VX_SIM_STAGE_VRAM_GB");
  if (!sv || !*sv) sv = std::getenv("VX_SIM_VRAM_GB");
  if (!sv || !*sv) return phys_vram_b;
  std::vector<double> vals;
  const char* p = sv;
  while (*p) {
    char* end = nullptr;
    const double v = std::strtod(p, &end);
    if (end == p) { ++p; continue; }
    vals.push_back(v);
    p = end;
    while (*p == ',' || *p == ';' || *p == '/' || *p == ' ') ++p;
  }
  if (vals.empty()) return phys_vram_b;
  const size_t idx = (dev_idx >= 0 && static_cast<size_t>(dev_idx) < vals.size())
                         ? static_cast<size_t>(dev_idx)
                         : vals.size() - 1;
  if (!std::isfinite(vals[idx]) || vals[idx] <= 0.0) return phys_vram_b;
  const double scaled = std::min(vals[idx] * 1073741824.0, static_cast<double>(1ULL << 52));
  const uint64_t sim_b = static_cast<uint64_t>(scaled);
  return phys_vram_b > 0 ? std::min(phys_vram_b, sim_b) : sim_b;
}

// Shared Q4 activation gate between host planner and CUDA loader (`dflash2_engine.cuh`):
// Q4 requires Volta+ (`cc_major >= 7`); Pascal `sm_61` (`cc_major < 7`) falls back to Q8/FP16.
inline int resolve_q4_mode(int req_q4_mode, int cc_major) {
  return (cc_major > 0 && cc_major < 7) ? 0 : req_q4_mode;
}

// Dynamic model-aware VRAM pressure predicates (replacing static GB cutoffs whenever model footprint is known).
inline bool auto_offload_draft_tables(uint64_t draft_vram_bytes, const ModelFootprintHint& hint = {}) {
  if (draft_vram_bytes == 0) return false;
  if (hint.total_model_vram_bytes > 0) {
    const uint64_t overhead = hint.non_draft_overhead_bytes > 0 ? hint.non_draft_overhead_bytes : 2'200'000'000ULL;
    const uint64_t draft_full_est = 1'600'000'000ULL;
    const uint64_t full_need = hint.total_model_vram_bytes + overhead + draft_full_est;
    return draft_vram_bytes < full_need;
  }
  return draft_vram_bytes <= kAutoHostEmbMaxVramBytes;
}

inline bool auto_compact_draft_weights(uint64_t draft_vram_bytes, const ModelFootprintHint& hint = {}) {
  if (draft_vram_bytes == 0) return false;
  if (hint.total_model_vram_bytes > 0) {
    const uint64_t overhead = hint.non_draft_overhead_bytes > 0 ? hint.non_draft_overhead_bytes : 2'200'000'000ULL;
    const uint64_t draft_after_host_tables = 600'000'000ULL;
    const uint64_t non_expert = hint.dense_bytes + overhead + draft_after_host_tables;
    if (draft_vram_bytes <= non_expert) return true;
    if (hint.routed_expert_bytes == 0) return false;  // dense model fits with headroom
    const uint64_t exp_avail = draft_vram_bytes - non_expert;
    return static_cast<double>(exp_avail) < 0.25 * static_cast<double>(hint.routed_expert_bytes);
  }
  return draft_vram_bytes < kAutoQ4MaxVramBytes;
}

inline bool auto_prefer_128k_vocab(uint64_t draft_vram_bytes, const ModelFootprintHint& hint = {}) {
  return !auto_compact_draft_weights(draft_vram_bytes, hint);
}

// Runtime Q4 mode (`VX_DFLASH2_Q4`): explicit integer always overrides; when unset or "auto",
// honors an active DraftPlanOverride if supplied, else auto-selects Q4=2 on Volta+ when VRAM is squeezed.
inline int env_q4_mode(int cc_major = 8, uint64_t draft_vram_bytes = 0, bool allow_auto_q4 = true,
                       const ModelFootprintHint& hint = {}, const DraftPlanOverride& plan_ov = {}) {
  int q4_mode = 0;
  const int auto_q4_val = allow_auto_q4
                              ? (plan_ov.active ? plan_ov.q4_mode
                                                : (auto_compact_draft_weights(draft_vram_bytes, hint) ? 2 : 0))
                              : 0;
  if (const char* q4 = std::getenv("VX_DFLASH2_Q4"); q4 && *q4) {
    if (iequals_ascii(q4, "auto")) {
      q4_mode = auto_q4_val;
    } else {
      q4_mode = std::atoi(q4);
    }
  } else {
    q4_mode = auto_q4_val;
  }
  return resolve_q4_mode(q4_mode, cc_major);
}

// Zero-copy pinned-host input embedding table (`VX_DFLASH2_HOST_EMB`):
// Each draft round reads only 2-3 rows (~4-6 KB) from token_embd; keeping the 540-675 MB table in mapped
// pinned RAM frees VRAM whenever the loaded model exceeds available VRAM, while surplus GPUs keep it in HBM.
inline bool env_host_emb(uint64_t draft_vram_bytes = 0, const ModelFootprintHint& hint = {},
                         const DraftPlanOverride& plan_ov = {}) {
  const bool auto_val = plan_ov.active ? plan_ov.host_emb : auto_offload_draft_tables(draft_vram_bytes, hint);
  if (const char* he = std::getenv("VX_DFLASH2_HOST_EMB"); he && *he) {
    if (iequals_ascii(he, "auto")) return auto_val;
    if (iequals_ascii(he, "0") || iequals_ascii(he, "off") || iequals_ascii(he, "false") || iequals_ascii(he, "no")) {
      return false;
    }
    if (iequals_ascii(he, "1") || iequals_ascii(he, "on") || iequals_ascii(he, "true") || iequals_ascii(he, "yes")) {
      return true;
    }
    return std::atoi(he) != 0;
  }
  return auto_val;
}

// Zero-copy pinned-host candidate selector codebooks (`VX_DFLASH2_HOST_CB`):
// pred_cb + succ_cb (254 MB) read at most ~131 KB per B=16 round; keeping them in mapped pinned RAM
// frees 254 MB bit-identically whenever the loaded model exceeds available VRAM, while surplus GPUs keep them in HBM.
inline bool env_host_cb(uint64_t draft_vram_bytes = 0, const ModelFootprintHint& hint = {},
                        const DraftPlanOverride& plan_ov = {}) {
  const bool auto_val = plan_ov.active ? plan_ov.host_cb : auto_offload_draft_tables(draft_vram_bytes, hint);
  if (const char* hc = std::getenv("VX_DFLASH2_HOST_CB"); hc && *hc) {
    if (iequals_ascii(hc, "auto")) return auto_val;
    if (iequals_ascii(hc, "0") || iequals_ascii(hc, "off") || iequals_ascii(hc, "false") || iequals_ascii(hc, "no")) {
      return false;
    }
    if (iequals_ascii(hc, "1") || iequals_ascii(hc, "on") || iequals_ascii(hc, "true") || iequals_ascii(hc, "yes")) {
      return true;
    }
    return std::atoi(hc) != 0;
  }
  return auto_val;
}

struct EngineVramParams {
  int max_req_slots = 1;
  int max_ctx = 4096;
  bool use_q8 = true;       // matches dflash2_cuda.cu:376 (default true; overridden by VX_DFLASH2_Q8)
  int q4_mode = 0;          // VX_DFLASH2_Q4 (auto=2 when tight Volta+, 0=off, 1=head, 2=all, 3=head+mlp, 4=mlp, 5=mlp+attn+fc)
  int emb_ggml_type = 8;    // 23=IQ4_XS (136 B / 256 elems), else Q8_0 (34 B / 32 elems) per dflash2_engine.cuh:5070
  int out_ggml_type = -1;   // target output.weight ggml type (8=Q8_0, 14=Q6_K; <0 falls back to emb_ggml_type)
  int target_vocab = 0;     // target GGUF tokenizer vocab (0 = shape.vocab)
  uint64_t emb_rows = 0;    // target token_embd physical rows (0 = unspecified)
  uint64_t out_rows = 0;    // target output physical rows (0 = unspecified)
  int head_vocab_rows = 0;  // resolved output head vocab rows (0 = full active vocab)
  bool is_dmtp = false;     // true when checkpoint has mtp_prefix_conditioner
  int cc_major = 8;         // execution GPU compute capability major (< 7 disables Q4 matching CUDA loader)
  bool host_emb = false;    // true when token_embd lives in zero-copy pinned host RAM (0 VRAM bytes)
  bool host_cb = false;     // true when pred_cb/succ_cb live in zero-copy pinned host RAM (0 VRAM bytes)
};

// Single source of truth for effective active vocabulary shared by host planner and CUDA loader:
// min(drafter_vocab, target_vocab, emb_rows, out_rows) over all positive bounds.
inline int resolve_active_vocab(int ckpt_vocab, int target_vocab,
                                uint64_t emb_rows = 0, uint64_t out_rows = 0) {
  uint64_t eff = static_cast<uint64_t>(std::max(1, ckpt_vocab));
  if (target_vocab > 0) eff = std::min<uint64_t>(eff, static_cast<uint64_t>(target_vocab));
  if (emb_rows > 0) eff = std::min<uint64_t>(eff, emb_rows);
  if (out_rows > 0) eff = std::min<uint64_t>(eff, out_rows);
  const uint64_t imax = static_cast<uint64_t>(std::numeric_limits<int>::max());
  return static_cast<int>(std::max<uint64_t>(1, std::min<uint64_t>(eff, imax)));
}

inline uint64_t mat_vram_bytes(int N, int K, bool use_q8, bool allow_q8, bool allow_q4) {
  const uint64_t elems = static_cast<uint64_t>(std::max(0, N)) * static_cast<uint64_t>(std::max(0, K));
  const bool aligned = (N > 0 && K > 0 && (N % 16) == 0 && (K % 128) == 0);
  if (allow_q4 && aligned) {
    return (elems / 2ull) + (elems / 32ull) * 4ull;  // d_q4 (4-bit) + d_q4sm (__half2 per 32)
  }
  if (allow_q8 && use_q8 && aligned) {
    return elems + (elems / 32ull) * 2ull;  // d_q8 (int8) + d_q8s (__half per 32)
  }
  return elems * 2ull;  // d_f16
}

// Exact tensor-by-tensor resident & init-peak VRAM estimate matching dflash2_engine.cuh:init.
// Returns max(steady_state_bytes, head_quantization_init_peak_bytes) so neither load-time head packing nor steady KV OOMs.
inline uint64_t estimate_engine_vram_bytes(const CheckpointShape& shape, const EngineVramParams& p,
                                           uint64_t* out_kv_bytes = nullptr,
                                           uint64_t* out_init_peak_bytes = nullptr,
                                           uint64_t* out_steady_fixed_bytes = nullptr) {
  const int H = std::max(16, shape.hidden_size);
  const int I = std::max(16, shape.intermediate_size);
  const int L = std::max(1, shape.layers);
  const int hd = std::max(16, shape.head_dim);
  const int Q = std::max(1, shape.q_heads) * hd;
  const int KV = std::max(1, shape.kv_heads) * hd;
  const int conv_proj = 4 * std::max(1, H / std::max(1, shape.conv_group_size));
  const int sel_rank = std::max(16, shape.sel_rank);
  const int ckpt_vocab = std::max(1, shape.vocab);
  const int active_vocab = resolve_active_vocab(ckpt_vocab, p.target_vocab, p.emb_rows, p.out_rows);
  const int head_vocab = (p.head_vocab_rows > 0) ? std::min(active_vocab, p.head_vocab_rows) : active_vocab;

  const int eff_q4_mode = resolve_q4_mode(p.q4_mode, p.cc_major);
  const bool q4_head = (eff_q4_mode == 1 || eff_q4_mode == 2 || eff_q4_mode == 3);
  const bool q4_mlp  = (eff_q4_mode == 2 || eff_q4_mode == 3 || eff_q4_mode == 4 || eff_q4_mode == 5);
  const bool q4_all  = (eff_q4_mode == 2 || eff_q4_mode == 5);

  uint64_t weights_b = 0;
  weights_b += mat_vram_bytes(H, 5 * H, p.use_q8, true, q4_all);  // fc.weight
  if (p.is_dmtp) {
    weights_b += mat_vram_bytes(H, 2 * H, p.use_q8, true, false);  // mtp_prefix_conditioner.linear_fc.weight
  }
  uint64_t per_layer_b = 0;
  per_layer_b += mat_vram_bytes(conv_proj, H, p.use_q8, true, false);      // attn_kproj
  per_layer_b += mat_vram_bytes(conv_proj, H, p.use_q8, true, false);      // mlp_kproj
  per_layer_b += mat_vram_bytes(Q + 2 * KV, H, p.use_q8, true, q4_all);    // qkv_proj
  per_layer_b += mat_vram_bytes(H, Q, p.use_q8, true, q4_all);             // o_proj
  per_layer_b += mat_vram_bytes(2 * I, H, p.use_q8, true, q4_mlp);         // gate_up_proj
  per_layer_b += mat_vram_bytes(H, I, p.use_q8, true, q4_mlp);             // down_proj
  per_layer_b += static_cast<uint64_t>(10 * H + 2 * hd) * 4ull;            // fp32 norms + conv base kernels
  weights_b += static_cast<uint64_t>(L) * per_layer_b;

  // Candidate selector: hidden projection (FP16 when cuBLAS loaded) + pred/succ codebooks (2 * kVocab * sel_rank fp16).
  // When `p.host_cb` is active, pred_cb/succ_cb live in zero-copy pinned host RAM (0 GPU VRAM bytes).
  weights_b += mat_vram_bytes(sel_rank, H, p.use_q8, false, false);
  if (!p.host_cb) {
    weights_b += 2ull * static_cast<uint64_t>(ckpt_vocab) * static_cast<uint64_t>(sel_rank) * 2ull;
  }

  // Target GGUF input embedding (`d_emb_raw`: IQ4_XS kept native, all other types stored as Q8_0).
  // When `p.host_emb` is active, `d_emb_raw` maps pinned host RAM via cudaHostAllocMapped (0 GPU VRAM bytes).
  if (!p.host_emb) {
    const int emb_vocab = (p.emb_rows > 0) ? resolve_active_vocab(ckpt_vocab, 0, p.emb_rows, 0) : active_vocab;
    const uint64_t emb_row_b = (p.emb_ggml_type == 23)
                                   ? (static_cast<uint64_t>(H / 256) * 136ull)
                                   : (static_cast<uint64_t>(H / 32) * 34ull);
    weights_b += static_cast<uint64_t>(emb_vocab) * emb_row_b;
  }

  // Output head (`head_f16`: Q4 / Q8 / FP16 over `head_vocab` rows).
  const bool head_aligned = (head_vocab > 0 && (head_vocab % 16) == 0 && (H % 128) == 0);
  const bool quantizes_head = head_aligned && (q4_head || p.use_q8);
  const uint64_t head_final_b = mat_vram_bytes(head_vocab, H, p.use_q8, true, q4_head);
  const int eff_out_type = (p.out_ggml_type >= 0) ? p.out_ggml_type : p.emb_ggml_type;
  weights_b += head_final_b;

  // Peak VRAM during streamed output head loading (`dflash2_engine.cuh:init`, kHeadInitChunkRows = 4096 rows):
  // Destination `head_f16` (`head_final_b`) is pre-allocated once; only a single 4096-row FP16 staging chunk
  // (when quantizing) and a 4096-row raw Q8_0/Q6_K chunk (`d_tmp_q`) live concurrently in GPU VRAM.
  const int chunk_rows = std::min(head_vocab, kHeadInitChunkRows);
  const uint64_t chunk_fp16_b = quantizes_head
      ? (static_cast<uint64_t>(chunk_rows) * static_cast<uint64_t>(H) * 2ull)
      : 0ull;
  uint64_t chunk_raw_q_b = 0ull;
  if (eff_out_type == 8) {
    chunk_raw_q_b = static_cast<uint64_t>(chunk_rows) * (static_cast<uint64_t>(H) / 32ull) * 34ull;
  } else if (eff_out_type == 14) {
    chunk_raw_q_b = static_cast<uint64_t>(chunk_rows) * (static_cast<uint64_t>(H) / 256ull) * 210ull;
  }
  const uint64_t init_peak_b = weights_b + chunk_fp16_b + chunk_raw_q_b + 64'000'000ull;

  // KV cache: exact loader ring-buffer formula capped at 4 GiB via shared effective_kv_slots().
  const int eff_ctx = std::max(4096, p.max_ctx);
  const uint64_t per_slot_kv = kv_bytes_per_slot(L, shape.kv_heads, hd, eff_ctx, shape.sliding_window);
  const int kv_slots = effective_kv_slots(p.max_req_slots, per_slot_kv, std::nullopt);
  const uint64_t kv_b = static_cast<uint64_t>(kv_slots) * per_slot_kv;

  // Scratch + activations + logits + split-K workspace (`dflash2_engine.cuh`):
  // Keep compact low-VRAM workspace when host table offload is active on a single slot, else size for 4-candidate batched lookahead.
  const bool compact_ws = (p.host_emb || p.host_cb) && (kv_slots <= 1);
  const int max_blk = std::clamp(shape.block_size, 8, 16);
  const int max_batch_rows = compact_ws
      ? max_blk
      : std::max({max_blk, 64, (kv_slots > 1) ? std::min(128, kv_slots * 8) : 64});
  const int alloc_rows = compact_ws ? ((max_batch_rows + 7) & ~7) : (max_batch_rows + 16);
  const uint64_t logits_b = static_cast<uint64_t>(alloc_rows) * static_cast<uint64_t>(head_vocab) * 2ull;
  uint64_t sk_need = compact_ws ? 1'500'000ull : (4ull * 665'600ull);
  const uint64_t sk_rows = compact_ws
      ? static_cast<uint64_t>(std::min(max_blk, 16))
      : static_cast<uint64_t>(std::max(max_blk, 64));
  sk_need = std::max<uint64_t>(sk_need, sk_rows * static_cast<uint64_t>(Q + 2 * KV) * 2ull);
  sk_need = std::max<uint64_t>(sk_need, sk_rows * static_cast<uint64_t>(2 * KV) * 4ull);
  sk_need = std::max<uint64_t>(sk_need, sk_rows * static_cast<uint64_t>(conv_proj) * 8ull);
  sk_need = std::max<uint64_t>(sk_need, sk_rows * static_cast<uint64_t>(H) * 8ull);
  const uint64_t splitk_b = std::min<uint64_t>(sk_need, 32ull << 20) * 4ull;
  const uint64_t ctx_ws_b = (p.host_emb || p.host_cb) ? 32'000'000ull : 64'000'000ull;
  const uint64_t act_ws_b = ctx_ws_b + logits_b + splitk_b + (kv_slots > 1 ? 64'000'000ull : 24'000'000ull);
  const uint64_t steady_fixed_b = weights_b + act_ws_b;
  const uint64_t steady_b = steady_fixed_b + kv_b;

  if (out_kv_bytes) *out_kv_bytes = kv_b;
  if (out_init_peak_bytes) *out_init_peak_bytes = init_peak_b;
  if (out_steady_fixed_bytes) *out_steady_fixed_bytes = steady_fixed_b;
  return std::max(steady_b, init_peak_b);
}

inline uint64_t estimate_engine_vram_bytes(const CheckpointShape& shape, int max_req_slots,
                                           int max_ctx, bool q4_on) {
  EngineVramParams p;
  p.max_req_slots = max_req_slots;
  p.max_ctx = max_ctx;
  p.q4_mode = q4_on ? 2 : 0;
  return estimate_engine_vram_bytes(shape, p);
}

struct DeviceAssignment {
  int dev1 = -1;  // >= 0 explicit VX_DFLASH2_DEVICE (first entry when comma-separated), else -1 (= target_dev)
  int dev2 = -1;  // >= 0 explicit VX_DFLASH2_DEVICE2 when worker && async && !tap_dir, else -1
  std::vector<int> dev1_list;     // active primary drafter device(s) for this query (single pinned GPU inside replica scope)
  std::vector<int> pool_devices;  // full comma-separated VX_DFLASH2_DEVICE pool so dev2 never overlaps another replica's primary GPU

  int resolved_dev1(int target_dev) const { return (dev1 >= 0) ? dev1 : target_dev; }
  bool primary_on(int dev, int target_dev) const {
    if (!dev1_list.empty()) {
      return std::find(dev1_list.begin(), dev1_list.end(), dev) != dev1_list.end();
    }
    return dev == resolved_dev1(target_dev);
  }
  int resolved_dev2(int target_dev) const {
    const int d1 = resolved_dev1(target_dev);
    const bool in_pool = std::find(pool_devices.begin(), pool_devices.end(), dev2) != pool_devices.end();
    return (dev2 >= 0 && dev2 != d1 && dev2 != target_dev && !in_pool && !primary_on(dev2, target_dev)) ? dev2 : -1;
  }
  bool secondary_on(int dev, int target_dev) const {
    const int d2 = resolved_dev2(target_dev);
    return d2 >= 0 && dev == d2;
  }
};

// Thread-local pinned drafter GPU ID active during a replica's GpuBackend constructor and wake() so VRAM planners
// (gpu_backend, split_plan, spec_env_config) and dflash2_cuda::create_session all agree on the exact replica GPU.
inline int& tls_pinned_draft_device() noexcept {
  thread_local int dev = -1;
  return dev;
}

inline bool parse_device_id_list(const char* s, std::vector<int>& out_list, int max_exclusive = 1024) {
  out_list.clear();
  if (!s || !*s) return false;
  const char* p = s;
  while (true) {
    while (*p == ' ' || *p == '\t') ++p;
    errno = 0;
    char* end = nullptr;
    const long v = std::strtol(p, &end, 10);
    if (end == p || errno == ERANGE || v < 0 || v >= static_cast<long>(max_exclusive)) {
      out_list.clear();
      return false;
    }
    while (*end == ' ' || *end == '\t') ++end;
    if (*end != '\0' && *end != ',') {
      out_list.clear();
      return false;
    }
    out_list.push_back(static_cast<int>(v));
    if (*end == '\0') break;
    p = end + 1;
  }
  return !out_list.empty();
}

inline DeviceAssignment parse_device_assignment_strs(const char* dev1_str, const char* dev2_str, bool allow_dev2 = true) {
  DeviceAssignment out;
  std::vector<int> list1;
  if (parse_device_id_list(dev1_str, list1)) {
    out.pool_devices = list1;
    out.dev1_list = std::move(list1);
    out.dev1 = out.dev1_list.front();
  }
  if (allow_dev2 && dev2_str && *dev2_str) {
    std::vector<int> list2;
    if (parse_device_id_list(dev2_str, list2) && list2.size() == 1 &&
        std::find(out.pool_devices.begin(), out.pool_devices.end(), list2[0]) == out.pool_devices.end()) {
      out.dev2 = list2[0];
    }
  }
  return out;
}

// Shared device placement resolver matching dflash2_cuda.cu (single ID, comma-separated pool, or replica-pinned GPU).
inline DeviceAssignment resolve_env_device_assignment() {
  const auto tap_dir = vx::platform::env_utf8("VX_DFLASH2_TAP_DIR");
  const char* wk_env = std::getenv("VX_DFLASH2_WORKER");
  const char* ap_env = std::getenv("VX_DFLASH2_ASYNC");
  const bool worker_on = (!wk_env || !*wk_env) ? true : (std::atoi(wk_env) != 0);
  const bool async_on = (!ap_env || !*ap_env) ? true : (std::atoi(ap_env) != 0);
  const bool tap_off = (!tap_dir || tap_dir->empty());
  auto out = parse_device_assignment_strs(std::getenv("VX_DFLASH2_DEVICE"),
                                          std::getenv("VX_DFLASH2_DEVICE2"),
                                          worker_on && async_on && tap_off);
  const int pinned = tls_pinned_draft_device();
  if (pinned >= 0) {
    out.dev1 = pinned;
    out.dev1_list = {pinned};
  }
  return out;
}

inline int count_vocab_file_rows(const std::filesystem::path& p, int max_rows) {
  std::error_code ec;
  if (p.empty() || !std::filesystem::exists(p, ec) || !std::filesystem::is_regular_file(p, ec)) return 0;
  const std::string u8 = vx::platform::path_to_utf8(p);
  if (u8.size() >= 4 && u8.compare(u8.size() - 4, 4, ".bin") == 0) {
    const uint64_t sz = std::filesystem::file_size(p, ec);
    if (ec || sz == 0 || (sz % 4ull) != 0) return 0;
    const uint64_t cnt = sz / 4ull;
    return static_cast<int>(std::min<uint64_t>(cnt, static_cast<uint64_t>(std::max(1, max_rows))));
  }
  std::ifstream vf(p, std::ios::binary);
  if (!vf) return 0;
  std::string text((std::istreambuf_iterator<char>(vf)), std::istreambuf_iterator<char>());
  int count = 0;
  bool in_tok = false;
  for (char ch : text) {
    const bool ws = (ch == ' ' || ch == '\t' || ch == '\r' || ch == '\n' || ch == '\v' || ch == '\f');
    if (ws) {
      in_tok = false;
    } else if (!in_tok) {
      in_tok = true;
      ++count;
      if (count >= max_rows) return max_rows;
    }
  }
  return count;
}

// Single source of truth for compact output-vocab discovery shared by dflash2_cuda.cu, split_plan.cpp, and gpu_backend.cpp.
// Returns UTF-8 path of the selected compact vocab file, or "" when full vocabulary is used.
inline std::string resolve_vocab_file_path(const std::string& model_dir, const std::filesystem::path& gguf_dir,
                                           int hidden_size, int active_vocab, bool prefer_128k,
                                           const std::filesystem::path& exe_dir_in = {},
                                           std::optional<bool> prefer_en_override = std::nullopt) {
  if (const auto vf = vx::platform::env_utf8("VX_DFLASH2_VOCAB"); vf && !vf->empty()) {
    const std::string_view sv(*vf);
    if (sv == "none" || sv == "full" || sv == "off" || sv == "0") return "";
    return *vf;
  }
  if (active_vocab < 248320) return "";
  std::error_code ec;
  std::filesystem::path mdir = vx::platform::utf8_path(model_dir);
  if (std::filesystem::is_regular_file(mdir, ec)) mdir = mdir.parent_path();
  std::vector<std::filesystem::path> dirs;
  if (!mdir.empty()) dirs.push_back(mdir);
  if (!gguf_dir.empty()) {
    dirs.push_back(gguf_dir);
    dirs.push_back(gguf_dir / "vx_assets");
  }
  if (const auto ad = vx::platform::env_utf8("VX_ASSETS_DIR"); ad && !ad->empty()) {
    dirs.push_back(vx::platform::utf8_path(*ad));
  }
  if (const auto cdir = vx::platform::cache_dir(); !cdir.empty()) {
    dirs.push_back(cdir);
    dirs.push_back(cdir / "assets");
  }
  const std::filesystem::path edir = !exe_dir_in.empty() ? exe_dir_in : vx::platform::executable_dir();
  if (!edir.empty()) {
    dirs.push_back(edir / "assets");
    if (edir.has_parent_path()) {
      dirs.push_back(edir.parent_path() / "assets");
      dirs.push_back(edir.parent_path() / "share" / "amperexceed" / "assets");
      dirs.push_back(edir.parent_path() / "share" / "cudaxceed" / "assets");
      dirs.push_back(edir.parent_path() / "share" / "voltaxceed" / "assets");
      dirs.push_back(edir.parent_path() / "share" / "blackwellxceed" / "assets");
    }
  }
  dirs.push_back(std::filesystem::path("assets"));
  const bool is_fn = (hidden_size == 2560);
  const bool want_en_vocab = prefer_en_override.has_value() ? *prefer_en_override : [&]() {
    if (const char* lp = std::getenv("VX_LANG_PROFILE"); lp && *lp) {
      std::string s_lp(lp);
      for (char& ch : s_lp) ch = static_cast<char>(std::tolower(static_cast<unsigned char>(ch)));
      if (s_lp == "en" || s_lp == "en-only" || s_lp == "english" || s_lp == "latin" || s_lp == "global") return true;
    }
    if (const char* lg = std::getenv("VX_LANG_GUARD"); lg && *lg) {
      std::string s_lg(lg);
      for (char& ch : s_lg) ch = static_cast<char>(std::tolower(static_cast<unsigned char>(ch)));
      if (s_lg == "auto-en" || s_lg == "force-en" || s_lg == "auto-latin" || s_lg == "force-latin") return true;
    }
    return false;
  }();
  std::vector<std::filesystem::path> cands;
  // Explicit vocab64k_en.txt co-located in an EN-distilled drafter directory takes highest priority.
  if (!mdir.empty()) {
    cands.push_back(mdir / "vocab64k_en.txt");
  }
  if (want_en_vocab) {
    for (const auto& d : dirs) {
      if (d.empty()) continue;
      cands.push_back(d / "vocab64k_en.txt");
      if (is_fn) cands.push_back(d / "qwen38fn_en_vocab64k_ids.txt");
      cands.push_back(d / "qwen4_en_vocab64k_ids.txt");
    }
  }
  if (prefer_128k && !want_en_vocab) {
    for (const auto& d : dirs) {
      if (d.empty()) continue;
      if (is_fn) cands.push_back(d / "qwen38fn_enko_vocab128k_ids.txt");
      cands.push_back(d / "qwen4_enko_vocab128k_ids.txt");
    }
  }
  for (const auto& d : dirs) {
    if (d.empty()) continue;
    if (is_fn) {
      cands.push_back(d / "vocab64k_ko_en.txt");
      cands.push_back(d / "qwen38fn_vocab64k_ids.txt");
    }
    cands.push_back(d / "qwen4_ko_vocab64k_ids.txt");
    cands.push_back(d / "vocab64k_ids.txt");
  }
  for (const auto& vp : cands) {
    if (!vp.empty() && std::filesystem::exists(vp, ec) && std::filesystem::is_regular_file(vp, ec)) {
      return vx::platform::path_to_utf8(vp);
    }
  }
  return "";
}

// Resolves output head vocabulary row count using the exact same file selection as dflash2_cuda.cu.
inline int resolve_vocab_head_rows(const std::string& model_dir, const std::filesystem::path& gguf_dir,
                                   int hidden_size, int active_vocab, bool prefer_128k,
                                   const std::filesystem::path& exe_dir = {},
                                   std::optional<bool> prefer_en_override = std::nullopt) {
  const int full_v = std::max(1, active_vocab);
  const std::string vp =
      resolve_vocab_file_path(model_dir, gguf_dir, hidden_size, full_v, prefer_128k, exe_dir, prefer_en_override);
  if (vp.empty()) return full_v;
  const int n = count_vocab_file_rows(vx::platform::utf8_path(vp), full_v);
  return (n > 0) ? n : full_v;
}

// Fast CUDA-free safetensors header probe for DMTP prefix conditioner weights.
inline bool checkpoint_has_dmtp_header(const std::string& model_dir) {
  if (model_dir.empty()) return false;
  std::error_code ec;
  std::filesystem::path p = vx::platform::utf8_path(model_dir);
  if (!std::filesystem::is_regular_file(p, ec)) {
    const auto p1 = p / "model.safetensors";
    const auto p2 = p / "model-00001-of-00001.safetensors";
    if (std::filesystem::is_regular_file(p1, ec)) p = p1;
    else if (std::filesystem::is_regular_file(p2, ec)) p = p2;
    else return false;
  }
  std::ifstream f(p, std::ios::binary);
  if (!f) return false;
  uint64_t hdr_len = 0;
  if (!f.read(reinterpret_cast<char*>(&hdr_len), sizeof(hdr_len))) return false;
  if (hdr_len == 0 || hdr_len > (16ULL << 20)) return false;
  std::string hdr(static_cast<size_t>(hdr_len), '\0');
  if (!f.read(hdr.data(), static_cast<std::streamsize>(hdr_len))) return false;
  return hdr.find("\"mtp_prefix_conditioner.linear_fc.weight\"") != std::string::npos;
}

// Shared native-MTP drafter file validation, kind resolution, and DMTP attachment eligibility across serve,
// bench, and plan so initial VRAM/KV budgeting and runtime loading always agree.
enum class MtpDrafterKind { None, Embedded, External };

struct MtpDrafterResolution {
  MtpDrafterKind kind = MtpDrafterKind::None;
  std::string path{};
  bool usable() const { return kind != MtpDrafterKind::None; }
};

// External native MTP body & head estimates shared across planner (vram_budget) and runtime (gpu_backend):
//   - body: 1.062 GB (with ~96 MB non-expert dense weights + ~966 MB routed experts)
//   - compact 64K head: 148 MB (body + compact head = 1.210 GB)
//   - full 248K external draft_head: 638 MB (body + full head = 1.700 GB)
inline constexpr uint64_t kExternalMtpBodyEstBytes = 1'062'000'000ULL;
inline constexpr uint64_t kMtpCompactHeadEstBytes = 148'000'000ULL;
inline constexpr uint64_t kExternalMtpFullHeadEstBytes = 638'000'000ULL;
inline constexpr uint64_t kMtpDenseFixedEstBytes = 96'000'000ULL;

inline bool is_full_draft_vocab_spec(std::string_view sv) {
  return iequals_ascii(sv, "full") || iequals_ascii(sv, "none") ||
         iequals_ascii(sv, "off") || sv == "0";
}

inline int align_mtp_row_bucket(int r) {
  return r <= 8 ? std::max(1, r) : ((r + 7) & ~7);
}

inline int dmtp_diet_default_mtp_rows(int slots) {
  return align_mtp_row_bucket(std::max(4, std::min(std::max(1, slots), 16)));
}

inline int compute_dmtp_diet_mtp_resident(int n_expert, int n_expert_used, int mtp_rows) {
  if (n_expert < 128 || n_expert_used <= 0) return 0;
  const int most_diet = std::max(1, mtp_rows) * n_expert_used;
  const int diet_res = std::min(n_expert, std::max(most_diet + 32, (n_expert * 3) / 8));
  return (diet_res > 0 && diet_res < n_expert) ? diet_res : 0;
}

struct NativeMtpVramParams {
  MtpDrafterKind kind = MtpDrafterKind::None;
  uint64_t embedded_mtp_bytes = 0;  // mb.bytes.mtp when kind == Embedded
  uint64_t external_mtp_bytes = 0;  // body bytes override when kind == External (0 -> kExternalMtpBodyEstBytes)
  int n_expert = 0;
  int n_expert_used = 8;
  size_t n_stages = 1;
  bool tp_ep = false;
  int slots = 1;
  int explicit_mtp_rows = -1;       // >0 when --mtp-rows / --rows explicitly set
  bool allow_auto_vocab = true;     // false under --arm where auto draft-vocab discovery is disabled
  bool allow_mtp_lru = true;        // false when --disable mtp_resident / lru / all
  bool has_explicit_main_head = false;
  bool explicit_main_head = false;
  bool has_explicit_draft_vocab = false;
  std::string_view explicit_draft_vocab{};
  // Optional runtime override once auto-vocab lookup ran (nullopt = planner assumes compact vocab available).
  std::optional<bool> resolved_compact_vocab{};
  bool has_explicit_mtp_resident = false;
  int explicit_mtp_resident = -1;
};

struct NativeMtpVramEstimate {
  uint64_t base_bytes = 0;
  uint64_t diet_savings = 0;
  uint64_t diet_bytes = 0;
  bool diet_can_share_head = false;
  bool diet_can_shrink_exp = false;
  int diet_resident_experts = 0;
};

// Single source of truth for Native MTP VRAM footprint and lossless DMTP diet savings across
// vram_budget.cpp, gpu_backend.cpp (main + single-GPU fallback), vx plan, and vx plan --notice.
inline NativeMtpVramEstimate estimate_native_mtp_vram(const NativeMtpVramParams& p) {
  NativeMtpVramEstimate out{};
  if (p.kind == MtpDrafterKind::None) return out;
  const uint64_t raw_body =
      (p.kind == MtpDrafterKind::External)
          ? (p.external_mtp_bytes > 0 ? p.external_mtp_bytes : kExternalMtpBodyEstBytes)
          : p.embedded_mtp_bytes;
  if (raw_body == 0) return out;

  const size_t n_stg = std::max<size_t>(1, p.n_stages);
  const bool single_stage = (n_stg <= 1);
  const bool tp_ep_multi = (!single_stage && p.tp_ep);
  const uint64_t sharded_body = tp_ep_multi ? (raw_body / static_cast<uint64_t>(n_stg)) : raw_body;

  auto body_for_resident_count = [&](uint64_t full_body, int resident_k) -> uint64_t {
    if (resident_k <= 0 || p.n_expert <= 0 || resident_k >= p.n_expert) return full_body;
    const uint64_t dense_part = std::min<uint64_t>(full_body / 8ULL, kMtpDenseFixedEstBytes);
    const uint64_t exp_part = full_body - dense_part;
    return dense_part + (exp_part * static_cast<uint64_t>(resident_k)) / static_cast<uint64_t>(p.n_expert);
  };

  // Explicit --mtp-resident K (0 < K < n_expert) shrinks baseline body before diet; 0 or >= n_expert keeps all resident.
  uint64_t base_body = sharded_body;
  if (!tp_ep_multi && p.has_explicit_mtp_resident && p.explicit_mtp_resident > 0 &&
      p.n_expert > 0 && p.explicit_mtp_resident < p.n_expert) {
    base_body = body_for_resident_count(sharded_body, p.explicit_mtp_resident);
  }

  // Draft head bytes: main-head=1 shares target lm_head (0 B); otherwise honor runtime-resolved
  // vocab availability first (e.g. --mode exact skipping VX_DRAFT_VOCAB or missing file fallback),
  // then explicit CLI/env draft-vocab specs, then auto-vocab eligibility.
  uint64_t base_head = 0ULL;
  if (!(p.has_explicit_main_head && p.explicit_main_head)) {
    bool want_full_vocab = false;
    if (p.resolved_compact_vocab.has_value()) {
      want_full_vocab = !(*p.resolved_compact_vocab);
    } else if (p.has_explicit_draft_vocab) {
      want_full_vocab = p.explicit_draft_vocab.empty() || is_full_draft_vocab_spec(p.explicit_draft_vocab);
    } else if (!p.allow_auto_vocab) {
      want_full_vocab = true;
    }
    if (p.kind == MtpDrafterKind::External) {
      base_head = want_full_vocab ? kExternalMtpFullHeadEstBytes : kMtpCompactHeadEstBytes;
    } else {
      base_head = want_full_vocab ? 0ULL : kMtpCompactHeadEstBytes;
    }
    if (tp_ep_multi) base_head /= static_cast<uint64_t>(n_stg);
  }

  out.base_bytes = base_body + base_head;

  // Lossless DMTP diet applies only on single-stage deployments and never overrides explicit user flags.
  uint64_t head_save = 0ULL;
  if (single_stage && !p.has_explicit_main_head && !p.has_explicit_draft_vocab && base_head > 0) {
    out.diet_can_share_head = true;
    head_save = base_head;
  }

  uint64_t exp_save = 0ULL;
  if (single_stage && !p.tp_ep && p.allow_mtp_lru && !p.has_explicit_mtp_resident && p.n_expert >= 128) {
    const int eff_mtp_rows =
        (p.explicit_mtp_rows > 0) ? align_mtp_row_bucket(p.explicit_mtp_rows) : dmtp_diet_default_mtp_rows(p.slots);
    const int diet_k = compute_dmtp_diet_mtp_resident(p.n_expert, p.n_expert_used, eff_mtp_rows);
    if (diet_k > 0 && diet_k < p.n_expert) {
      const uint64_t diet_body = body_for_resident_count(base_body, diet_k);
      if (base_body > diet_body) {
        out.diet_can_shrink_exp = true;
        out.diet_resident_experts = diet_k;
        exp_save = base_body - diet_body;
      }
    }
  }

  out.diet_savings = head_save + exp_save;
  out.diet_bytes = (out.base_bytes > out.diet_savings) ? (out.base_bytes - out.diet_savings) : 0ULL;
  return out;
}

inline bool is_valid_mtp_drafter_file(const std::filesystem::path& p, bool require_min_size_and_magic = true) {
  std::error_code ec;
  if (p.empty() || !std::filesystem::exists(p, ec) || !std::filesystem::is_regular_file(p, ec)) return false;
  if (!require_min_size_and_magic) return true;
  const uint64_t fsz = std::filesystem::file_size(p, ec);
  if (ec || fsz < (64ULL << 20)) return false;
  std::ifstream in(p, std::ios::binary);
  char magic[4] = {0, 0, 0, 0};
  if (!in.read(magic, 4)) return false;
  return (magic[0] == 'V' && magic[1] == 'X') ||
         (magic[0] == 'G' && magic[1] == 'G' && magic[2] == 'U' && magic[3] == 'F');
}

inline std::string resolve_auto_mtp_drafter_path(const std::filesystem::path& model_dir,
                                                 bool has_embedded_mtp,
                                                 bool is_flash_next,
                                                 bool require_min_size_and_magic = true) {
  if (has_embedded_mtp) return "@embedded";
  if (model_dir.empty()) return "";
  std::vector<std::filesystem::path> cands = {model_dir / "mtp.vxd"};
  if (is_flash_next) {
    cands.push_back(model_dir / "qwen38fn_mtp.vxd");
    cands.push_back(model_dir / "qwen38fn-mtp-q8dense-iq4nl-q4khead.vxd");
  }
  for (const auto& p : cands) {
    if (is_valid_mtp_drafter_file(p, require_min_size_and_magic)) {
      return vx::platform::path_to_utf8(p);
    }
  }
  return "";
}

inline MtpDrafterResolution resolve_dmtp_drafter(const std::filesystem::path& model_dir,
                                                 bool has_embedded_mtp,
                                                 bool is_flash_next,
                                                 bool has_explicit_drafter_flag = false,
                                                 std::string_view explicit_drafter_val = {},
                                                 bool allow_auto_drafter = true,
                                                 bool require_min_size_and_magic = true) {
  auto resolve_spec = [&](std::string_view spec) -> MtpDrafterResolution {
    if (spec.empty()) return {};
    if (spec == "@embedded" || spec == "embedded") {
      return has_embedded_mtp ? MtpDrafterResolution{MtpDrafterKind::Embedded, "@embedded"} : MtpDrafterResolution{};
    }
    const auto fp = vx::platform::utf8_path(spec);
    if (is_valid_mtp_drafter_file(fp, require_min_size_and_magic)) {
      return MtpDrafterResolution{MtpDrafterKind::External, vx::platform::path_to_utf8(fp)};
    }
    return {};
  };
  if (has_explicit_drafter_flag) return resolve_spec(explicit_drafter_val);
  if (!allow_auto_drafter) return {};
  if (const auto ed = vx::platform::env_utf8("VX_DRAFTER"); ed && !ed->empty()) {
    return resolve_spec(*ed);
  }
  // Explicit VX_DFLASH2_HYBRID_MTP=0 disables automatic hybrid MTP attachment (standalone mode),
  // leaving sc.drafter empty so a DMTP checkpoint cannot attach without an explicit drafter.
  if (const char* hm = std::getenv("VX_DFLASH2_HYBRID_MTP"); hm && *hm && std::atoi(hm) <= 0) {
    return {};
  }
  const std::string auto_p =
      resolve_auto_mtp_drafter_path(model_dir, has_embedded_mtp, is_flash_next, require_min_size_and_magic);
  if (auto_p.empty()) return {};
  return (auto_p == "@embedded") ? MtpDrafterResolution{MtpDrafterKind::Embedded, auto_p}
                                 : MtpDrafterResolution{MtpDrafterKind::External, auto_p};
}

inline bool dmtp_has_usable_drafter(const std::filesystem::path& model_dir,
                                    bool has_embedded_mtp,
                                    bool is_flash_next,
                                    bool has_explicit_drafter_flag = false,
                                    std::string_view explicit_drafter_val = {},
                                    bool allow_auto_drafter = true,
                                    bool require_min_size_and_magic = true) {
  return resolve_dmtp_drafter(model_dir, has_embedded_mtp, is_flash_next,
                              has_explicit_drafter_flag, explicit_drafter_val,
                              allow_auto_drafter, require_min_size_and_magic)
      .usable();
}

// Parses and validates a compact output-vocab file (.txt or .bin) against [0, active_vocab).
// Shared by CUDA loader (`dflash2_engine.cuh`) and host regression tests.
inline std::vector<int32_t> load_compact_vocab_ids(const std::string& vocab_file, int active_vocab,
                                                   int max_topk_vocab) {
  if (active_vocab <= 0 || max_topk_vocab <= 0) {
    throw std::runtime_error("dflash2: invalid active_vocab/max_topk_vocab for VX_DFLASH2_VOCAB");
  }
  const auto vocab_path = vx::platform::utf8_path(vocab_file);
  std::vector<int32_t> keep_ids;
  std::vector<uint8_t> seen_id(static_cast<size_t>(active_vocab), 0u);
  const bool is_bin = (vocab_file.size() >= 4 &&
                       vocab_file.compare(vocab_file.size() - 4, 4, ".bin") == 0);
  if (is_bin) {
    std::ifstream vf(vocab_path, std::ios::binary | std::ios::ate);
    if (!vf) throw std::runtime_error("dflash2: cannot open binary VX_DFLASH2_VOCAB file: " + vocab_file);
    const std::streamoff sz = vf.tellg();
    if (sz <= 0 || (sz % 4) != 0) throw std::runtime_error("dflash2: invalid binary vocab size: " + vocab_file);
    const uint64_t raw_cnt = static_cast<uint64_t>(sz) / 4ULL;
    if (raw_cnt > static_cast<uint64_t>(max_topk_vocab)) {
      throw std::runtime_error("dflash2: binary VX_DFLASH2_VOCAB entry count " + std::to_string(raw_cnt) +
                               " exceeds top-k kernel limit " + std::to_string(max_topk_vocab));
    }
    vf.seekg(0, std::ios::beg);
    std::vector<int32_t> raw_ids(static_cast<size_t>(raw_cnt));
    vf.read(reinterpret_cast<char*>(raw_ids.data()), sz);
    if (!vf) throw std::runtime_error("dflash2: short read on binary vocab file: " + vocab_file);
    keep_ids.reserve(raw_ids.size());
    for (int32_t id : raw_ids) {
      if (id < 0 || id >= active_vocab) {
        throw std::runtime_error("dflash2: token ID " + std::to_string(id) +
                                 " outside active vocabulary [0, " + std::to_string(active_vocab) +
                                 ") in binary VX_DFLASH2_VOCAB file: " + vocab_file);
      }
      if (seen_id[static_cast<size_t>(id)]) {
        throw std::runtime_error("dflash2: duplicate token ID " + std::to_string(id) +
                                 " in binary VX_DFLASH2_VOCAB file: " + vocab_file);
      }
      seen_id[static_cast<size_t>(id)] = 1u;
      keep_ids.push_back(id);
    }
  } else {
    std::ifstream vf(vocab_path, std::ios::binary | std::ios::ate);
    if (!vf) throw std::runtime_error("dflash2: cannot open VX_DFLASH2_VOCAB file: " + vocab_file);
    const std::streamoff sz = vf.tellg();
    constexpr std::streamoff kMaxTextVocabBytes = static_cast<std::streamoff>(16LL << 20);  // 16 MiB cap
    if (sz <= 0 || sz > kMaxTextVocabBytes) {
      throw std::runtime_error("dflash2: invalid/oversized VX_DFLASH2_VOCAB text file: " + vocab_file);
    }
    vf.seekg(0, std::ios::beg);
    std::string text(static_cast<size_t>(sz), '\0');
    vf.read(text.data(), sz);
    if (!vf) throw std::runtime_error("dflash2: short read on VX_DFLASH2_VOCAB file: " + vocab_file);
    const char* p = text.c_str();
    const char* end_all = p + text.size();
    auto is_ws = [](char ch) {
      return ch == ' ' || ch == '\t' || ch == '\r' || ch == '\n' || ch == '\v' || ch == '\f';
    };
    while (p < end_all) {
      while (p < end_all && is_ws(*p)) ++p;
      if (p >= end_all) break;
      errno = 0;
      char* end_tok = nullptr;
      const long long raw_id = std::strtoll(p, &end_tok, 10);
      if (end_tok == p || errno == ERANGE || (end_tok < end_all && !is_ws(*end_tok))) {
        throw std::runtime_error("dflash2: malformed token ID in VX_DFLASH2_VOCAB file: " + vocab_file);
      }
      if (raw_id < 0 || raw_id >= static_cast<long long>(active_vocab)) {
        throw std::runtime_error("dflash2: token ID " + std::to_string(raw_id) +
                                 " outside active vocabulary [0, " + std::to_string(active_vocab) +
                                 ") in VX_DFLASH2_VOCAB file: " + vocab_file);
      }
      const int32_t id = static_cast<int32_t>(raw_id);
      if (seen_id[static_cast<size_t>(id)]) {
        throw std::runtime_error("dflash2: duplicate token ID " + std::to_string(id) +
                                 " in VX_DFLASH2_VOCAB file: " + vocab_file);
      }
      if (keep_ids.size() >= static_cast<size_t>(max_topk_vocab)) {
        throw std::runtime_error("dflash2: VX_DFLASH2_VOCAB exceeds top-k kernel limit " +
                                 std::to_string(max_topk_vocab) + ": " + vocab_file);
      }
      seen_id[static_cast<size_t>(id)] = 1u;
      keep_ids.push_back(id);
      p = end_tok;
    }
  }
  if (keep_ids.empty()) throw std::runtime_error("dflash2: empty/invalid VX_DFLASH2_VOCAB file: " + vocab_file);
  return keep_ids;
}

inline EngineVramParams make_env_engine_vram_params(const std::string& model_dir,
                                                    const CheckpointShape& shape,
                                                    const std::filesystem::path& gguf_dir,
                                                    int emb_ggml_type,
                                                    int target_vocab,
                                                    int max_req_slots,
                                                    int max_ctx,
                                                    uint64_t draft_vram_bytes = 0,
                                                    const std::filesystem::path& exe_dir = {},
                                                    int out_ggml_type = -1,
                                                    int cc_major = 8,
                                                    uint64_t emb_rows = 0,
                                                    uint64_t out_rows = 0,
                                                    uint64_t exec_vram_bytes = 0,
                                                    const ModelFootprintHint& hint = {},
                                                    const DraftPlanOverride& plan_ov = {}) {
  EngineVramParams p;
  p.max_req_slots = max_req_slots;
  p.max_ctx = max_ctx;
  p.use_q8 = true;
  if (const char* q8 = std::getenv("VX_DFLASH2_Q8"); q8 && *q8) p.use_q8 = (std::atoi(q8) != 0);
  p.cc_major = cc_major > 0 ? cc_major : 8;
  const uint64_t eff_exec_vram = (exec_vram_bytes > 0) ? exec_vram_bytes : draft_vram_bytes;
  p.q4_mode = env_q4_mode(p.cc_major, eff_exec_vram, p.use_q8, hint, plan_ov);
  p.host_emb = env_host_emb(eff_exec_vram, hint, plan_ov);
  p.host_cb = env_host_cb(eff_exec_vram, hint, plan_ov);
  p.emb_ggml_type = emb_ggml_type;
  p.out_ggml_type = (out_ggml_type >= 0) ? out_ggml_type : emb_ggml_type;
  p.target_vocab = target_vocab > 0 ? target_vocab : shape.vocab;
  p.emb_rows = emb_rows;
  p.out_rows = out_rows;
  const int active_v = resolve_active_vocab(shape.vocab, p.target_vocab, emb_rows, out_rows);
  const bool prefer_128k = plan_ov.active ? plan_ov.prefer_128k : auto_prefer_128k_vocab(draft_vram_bytes, hint);
  p.head_vocab_rows = resolve_vocab_head_rows(
      model_dir, gguf_dir, shape.hidden_size, active_v, prefer_128k, exe_dir, plan_ov.prefer_en_vocab);
  p.is_dmtp = checkpoint_has_dmtp_header(model_dir);
  return p;
}

// Exact decimal-integer check on raw JSON number tokens (shared by host planner and CUDA loader).
// Rejects float rounding like 10.0000000000000001 and underflow like 1e-400 while accepting 2.0, 2e0, 1.6e1.
inline bool is_exact_decimal_int_token(std::string_view raw) {
  size_t i = 0;
  const size_t n = raw.size();
  if (i < n && (raw[i] == '-' || raw[i] == '+')) ++i;
  int64_t int_trail_zero = 0;
  bool any_nonzero = false;
  bool any_digit = false;
  while (i < n && raw[i] >= '0' && raw[i] <= '9') {
    any_digit = true;
    if (raw[i] != '0') {
      any_nonzero = true;
      int_trail_zero = 0;
    } else if (any_nonzero) {
      ++int_trail_zero;
    }
    ++i;
  }
  int64_t frac_nz_len = 0;
  int64_t frac_cur = 0;
  if (i < n && raw[i] == '.') {
    ++i;
    while (i < n && raw[i] >= '0' && raw[i] <= '9') {
      any_digit = true;
      ++frac_cur;
      if (raw[i] != '0') {
        any_nonzero = true;
        frac_nz_len = frac_cur;
      }
      ++i;
    }
  }
  if (!any_digit) return false;
  int64_t exp_val = 0;
  if (i < n && (raw[i] == 'e' || raw[i] == 'E')) {
    ++i;
    int sign = 1;
    if (i < n && (raw[i] == '-' || raw[i] == '+')) {
      if (raw[i] == '-') sign = -1;
      ++i;
    }
    if (i >= n || raw[i] < '0' || raw[i] > '9') return false;
    while (i < n && raw[i] >= '0' && raw[i] <= '9') {
      if (exp_val < 1'000'000) exp_val = exp_val * 10 + (raw[i] - '0');
      ++i;
    }
    exp_val *= sign;
  }
  if (i != n) return false;
  if (!any_nonzero) return true;
  if (frac_nz_len > 0) return exp_val >= frac_nz_len;
  return exp_val + int_trail_zero >= 0;
}

// Parses a strict RFC 8259 JSON number token that represents an exact integer in [lo, hi]
// (accepts decimal/exponent forms like 2.0, 2e0, 1.6e1 without float rounding error).
inline bool parse_exact_json_int(std::string_view tok, int lo, int hi, int& val) {
  const size_t n = tok.size();
  if (n == 0) return false;
  size_t i = 0;
  bool neg = false;
  if (tok[i] == '-') {
    neg = true;
    ++i;
    if (i >= n) return false;
  }
  const size_t int_start = i;
  if (tok[i] == '0') {
    ++i;
    if (i < n && tok[i] >= '0' && tok[i] <= '9') return false;  // RFC 8259 forbids leading zeros
  } else if (tok[i] >= '1' && tok[i] <= '9') {
    while (i < n && tok[i] >= '0' && tok[i] <= '9') ++i;
  } else {
    return false;
  }
  const std::string_view int_part = tok.substr(int_start, i - int_start);
  std::string_view frac_part;
  if (i < n && tok[i] == '.') {
    ++i;
    const size_t frac_start = i;
    while (i < n && tok[i] >= '0' && tok[i] <= '9') ++i;
    if (i == frac_start) return false;  // RFC 8259 requires >= 1 digit after '.'
    frac_part = tok.substr(frac_start, i - frac_start);
  }
  int64_t exp_val = 0;
  if (i < n && (tok[i] == 'e' || tok[i] == 'E')) {
    ++i;
    int esign = 1;
    if (i < n && (tok[i] == '-' || tok[i] == '+')) {
      if (tok[i] == '-') esign = -1;
      ++i;
    }
    if (i >= n || tok[i] < '0' || tok[i] > '9') return false;
    while (i < n && tok[i] >= '0' && tok[i] <= '9') {
      if (exp_val < 1'000'000) exp_val = exp_val * 10 + (tok[i] - '0');
      ++i;
    }
    exp_val *= esign;
  }
  if (i != n) return false;
  if (!is_exact_decimal_int_token(tok)) return false;

  std::string digits;
  digits.reserve(int_part.size() + frac_part.size());
  digits.append(int_part);
  digits.append(frac_part);
  size_t first_nz = 0;
  while (first_nz < digits.size() && digits[first_nz] == '0') ++first_nz;
  if (first_nz == digits.size()) {
    if (0 < lo || 0 > hi) return false;
    val = 0;
    return true;
  }
  digits.erase(0, first_nz);
  int64_t shift = exp_val - static_cast<int64_t>(frac_part.size());
  if (shift < 0) {
    const size_t trim = static_cast<size_t>(-shift);
    if (trim >= digits.size()) return false;
    for (size_t k = digits.size() - trim; k < digits.size(); ++k) {
      if (digits[k] != '0') return false;
    }
    digits.resize(digits.size() - trim);
    shift = 0;
  }
  const uint64_t max_mag = neg ? (lo < 0 ? static_cast<uint64_t>(-static_cast<int64_t>(lo)) : 0ull)
                               : (hi > 0 ? static_cast<uint64_t>(hi) : 0ull);
  uint64_t acc = 0;
  for (char ch : digits) {
    acc = acc * 10ull + static_cast<uint64_t>(ch - '0');
    if (acc > max_mag) return false;
  }
  for (int64_t k = 0; k < shift; ++k) {
    if (acc > max_mag / 10ull) return false;
    acc *= 10ull;
  }
  const int64_t signed_v = neg ? -static_cast<int64_t>(acc) : static_cast<int64_t>(acc);
  if (signed_v < static_cast<int64_t>(lo) || signed_v > static_cast<int64_t>(hi)) return false;
  val = static_cast<int>(signed_v);
  return true;
}

inline bool parse_checkpoint_shape_json(std::string_view text, CheckpointShape& out) {
  if (text.size() >= 3 && text.substr(0, 3) == std::string_view("\xEF\xBB\xBF", 3)) {
    text.remove_prefix(3);
  }
  const size_t n = text.size();
  size_t i = 0;
  auto skip_ws = [&]() {
    while (i < n && (text[i] == ' ' || text[i] == '\t' || text[i] == '\r' || text[i] == '\n')) ++i;
  };
  auto read_string = [&](std::string& dst) -> bool {
    dst.clear();
    if (i >= n || text[i] != '"') return false;
    ++i;
    while (i < n) {
      const char ch = text[i++];
      if (ch == '"') return true;
      if (ch == '\\') {
        if (i >= n) return false;
        const char esc = text[i++];
        if (esc == 'u') {
          if (i + 4 > n) return false;
          i += 4;
          dst.push_back('?');
        } else {
          dst.push_back(esc);
        }
      } else {
        dst.push_back(ch);
      }
    }
    return false;
  };
  auto parse_pos_int = [](std::string_view tok, int lo, int hi, int& val) -> bool {
    return parse_exact_json_int(tok, lo, hi, val);
  };

  skip_ws();
  if (i >= n || text[i] != '{') return false;

  CheckpointShape tmp = out;
  int best_prio[11] = {99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99};
  bool best_invalid[11] = {};
  auto record_field = [&](std::string_view key, std::string_view tok, int prio, bool is_str = false) {
    int idx = -1, lo = 1, hi = 1;
    if (key == "num_hidden_layers") { idx = 0; lo = 1; hi = 64; }
    else if (key == "hidden_size") { idx = 1; lo = 16; hi = 65536; }
    else if (key == "intermediate_size") { idx = 2; lo = 16; hi = 262144; }
    else if (key == "num_attention_heads") { idx = 3; lo = 1; hi = 512; }
    else if (key == "num_key_value_heads") { idx = 4; lo = 1; hi = 512; }
    else if (key == "head_dim") { idx = 5; lo = 16; hi = 1024; }
    else if (key == "block_size") { idx = 6; lo = 2; hi = 16; }
    else if (key == "conv_group_size") { idx = 7; lo = 1; hi = 256; }
    else if (key == "selector_rank") { idx = 8; lo = 16; hi = 1024; }
    else if (key == "vocab_size") { idx = 9; lo = 1; hi = 262144; }
    else if (key == "sliding_window") { idx = 10; lo = 64; hi = 131072; }
    else return;
    if (!is_str && tok == "null") return;
    if (prio >= best_prio[idx]) return;
    best_prio[idx] = prio;
    int v = 0;
    if (is_str || !parse_pos_int(tok, lo, hi, v)) {
      best_invalid[idx] = true;
      return;
    }
    best_invalid[idx] = false;
    switch (idx) {
      case 0: tmp.layers = v; break;
      case 1: tmp.hidden_size = v; break;
      case 2: tmp.intermediate_size = v; break;
      case 3: tmp.q_heads = v; break;
      case 4: tmp.kv_heads = v; break;
      case 5: tmp.head_dim = v; break;
      case 6: tmp.block_size = v; tmp.has_block_size = true; break;
      case 7: tmp.conv_group_size = v; break;
      case 8: tmp.sel_rank = v; break;
      case 9: tmp.vocab = v; break;
      case 10: tmp.sliding_window = v; break;
      default: break;
    }
  };

  struct Frame {
    bool is_obj = true;
    bool expect_key = true;
    bool after_colon = false;
  };
  std::vector<Frame> stk;
  int obj_depth = 0;
  int arr_depth = 0;
  int cfg_obj_depth = -1;
  std::string cur_key;
  std::string tmp_str;

  auto finish_value = [&]() {
    if (!stk.empty() && stk.back().is_obj) {
      stk.back().after_colon = false;
      stk.back().expect_key = true;
    }
    cur_key.clear();
  };

  while (i < n) {
    skip_ws();
    if (i >= n) break;
    const char ch = text[i];
    if (ch == '{') {
      const bool enter_cfg = (obj_depth == 1 && arr_depth == 0 && !stk.empty() &&
                              stk.back().is_obj && stk.back().after_colon &&
                              (cur_key == "dflash_config" || cur_key == "draft_config"));
      if (arr_depth == 0 && !stk.empty() && stk.back().is_obj && stk.back().after_colon) {
        const int prio = (obj_depth == 1) ? 0 : ((obj_depth == 2 && cfg_obj_depth == 2) ? 1 : 2);
        record_field(cur_key, "", prio, true);
      }
      if (!stk.empty() && stk.back().is_obj && stk.back().after_colon) {
        stk.back().after_colon = false;
        stk.back().expect_key = true;
      }
      cur_key.clear();
      ++i;
      ++obj_depth;
      if (enter_cfg) cfg_obj_depth = obj_depth;
      stk.push_back(Frame{true, true, false});
    } else if (ch == '}') {
      ++i;
      if (stk.empty() || !stk.back().is_obj) return false;
      if (obj_depth == cfg_obj_depth) cfg_obj_depth = -1;
      --obj_depth;
      stk.pop_back();
      if (stk.empty()) break;
    } else if (ch == '[') {
      if (arr_depth == 0 && !stk.empty() && stk.back().is_obj && stk.back().after_colon) {
        const int prio = (obj_depth == 1) ? 0 : ((obj_depth == 2 && cfg_obj_depth == 2) ? 1 : 2);
        record_field(cur_key, "", prio, true);
      }
      if (!stk.empty() && stk.back().is_obj && stk.back().after_colon) {
        stk.back().after_colon = false;
        stk.back().expect_key = true;
      }
      cur_key.clear();
      ++i;
      ++arr_depth;
      stk.push_back(Frame{false, false, false});
    } else if (ch == ']') {
      ++i;
      if (stk.empty() || stk.back().is_obj) return false;
      --arr_depth;
      stk.pop_back();
    } else if (ch == ',') {
      ++i;
      if (!stk.empty() && stk.back().is_obj) {
        stk.back().expect_key = true;
        stk.back().after_colon = false;
      }
      cur_key.clear();
    } else if (ch == ':') {
      ++i;
      if (!stk.empty() && stk.back().is_obj) {
        stk.back().expect_key = false;
        stk.back().after_colon = true;
      }
    } else if (ch == '"') {
      if (!stk.empty() && stk.back().is_obj && stk.back().expect_key) {
        if (!read_string(cur_key)) return false;
        stk.back().expect_key = false;
      } else {
        if (!read_string(tmp_str)) return false;
        if (arr_depth == 0 && !stk.empty() && stk.back().is_obj && stk.back().after_colon) {
          const int prio = (obj_depth == 1) ? 0 : ((obj_depth == 2 && cfg_obj_depth == 2) ? 1 : 2);
          record_field(cur_key, tmp_str, prio, true);
        }
        finish_value();
      }
    } else {
      const size_t start = i;
      while (i < n && text[i] != ',' && text[i] != '}' && text[i] != ']' &&
             text[i] != ' ' && text[i] != '\t' && text[i] != '\r' && text[i] != '\n') {
        ++i;
      }
      const std::string_view tok = text.substr(start, i - start);
      if (arr_depth == 0 && !stk.empty() && stk.back().is_obj && stk.back().after_colon) {
        const int prio = (obj_depth == 1) ? 0 : ((obj_depth == 2 && cfg_obj_depth == 2) ? 1 : 2);
        record_field(cur_key, tok, prio, false);
      }
      finish_value();
    }
  }
  skip_ws();
  if (!stk.empty() || i != n) return false;
  for (bool inv : best_invalid) {
    if (inv) return false;
  }
  tmp.loaded_from_file = true;
  out = tmp;
  return true;
}

inline CheckpointShape read_checkpoint_shape(const std::string& model_dir, int fallback_hidden = 0,
                                             int fallback_vocab = 0) {
  CheckpointShape out;
  if (fallback_hidden > 0) {
    out.hidden_size = fallback_hidden;
    if (fallback_hidden <= 2048) out.intermediate_size = 6144;
  }
  if (fallback_vocab > 0) out.vocab = fallback_vocab;
  if (model_dir.empty()) return out;
  std::error_code ec;
  std::filesystem::path p = vx::platform::utf8_path(model_dir);
  if (std::filesystem::is_regular_file(p, ec)) {
    p = p.parent_path() / "config.json";
  } else {
    const auto sl = model_dir.size();
    constexpr std::string_view kSuf = ".safetensors";
    if (sl >= kSuf.size() && model_dir.compare(sl - kSuf.size(), kSuf.size(), kSuf) == 0) {
      p = p.parent_path() / "config.json";
    } else {
      p = p / "config.json";
    }
  }
  std::ifstream f(p, std::ios::binary);
  if (!f) return out;
  std::string text((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
  if (text.empty()) return out;
  CheckpointShape parsed = out;
  if (parse_checkpoint_shape_json(text, parsed)) return parsed;
  return out;
}

struct TapConfig {
  std::array<int, kNumTapLayers> layers = {5, 15, 25, 35, 45};
  bool attn_mix = false;

  int slot_for_layer(int layer) const {
    for (int i = 0; i < kNumTapLayers; ++i)
      if (layers[static_cast<size_t>(i)] == layer) return i;
    return -1;
  }
  bool is_tap_layer(int layer) const { return slot_for_layer(layer) >= 0; }
  bool is_last_tap_layer(int layer) const { return layers[kNumTapLayers - 1] == layer; }
};

struct TapConfigInputs {
  int hidden_size = 0;
  int target_body_layers = 0;
  std::string env_tap_mode;
  std::string env_tap_layers;
  bool have_model_cfg = false;
  bool cfg_has_tap_attn_mix = false;
  bool cfg_tap_attn_mix = false;
  std::array<int, kNumTapLayers> cfg_tap_layers = {5, 15, 25, 35, 45};
};

// Resolves tap mode (attn_mix vs hc4_mean) and the 5 tap layer indices from env overrides,
// checkpoint config.json metadata, and model-architecture defaults; throws std::runtime_error
// on malformed env values, out-of-range layer indices, or non-strictly-ascending layers.
TapConfig resolve_tap_config_from_inputs(const TapConfigInputs& in);

struct DmtpBucketCostParams {
  bool dmtp_full = false;
  int cutoff_mode = 2;  // 2 = discrete bucket expected-tok/ms optimizer, else cumulative cutoff
  bool dmtp_bucket_cost = true;
  bool legacy_cost = false;
  bool b12_on = true;
  bool offload_mode = false;  // true under S3 PCIe offload (exp_cov < 0.85): piecewise-linear per live row
  float r2_ms = 12.1f;
  float r3_ms = 0.0f;   // 0 = fall back to r4_ms (legacy callers without R=3 bucket)
  float r4_ms = 14.3f;
  float r8_ms = 17.6f;
  float r12_ms = 0.0f;  // 0 = fall back to r16_ms (legacy callers without R=12 bucket)
  float r16_ms = 23.8f;
  float t0_ms = 9.0f;
  float trow_ms = 0.85f;
  float gamma = 1.0f;
  float cutoff = 0.05f;
  double draft_wait_ms = 1.0;
};

// Online EWMA tracker for target verify bucket latencies {R<=2, R=3, R=4, R<=8, R<=12, R>12}.
// Respects explicit env overrides (env_locked[i]), rejects 1-shot graph-capture spikes via 2-sample
// anchor, scales unobserved buckets proportionally to prevent flat-clamp inversions, and supports
// offload-aware piecewise-linear per-row cost interpolation when S3 expert offload is active.
struct DmtpBucketEwma {
  static constexpr int kNumBuckets = 6;  // 0: R<=2, 1: R=3, 2: R=4, 3: R<=8, 4: R<=12, 5: R>12
  float r_ms[kNumBuckets] = {6.40f, 6.75f, 7.10f, 9.30f, 11.40f, 13.50f};
  float prior_ms[kNumBuckets] = {6.40f, 6.75f, 7.10f, 9.30f, 11.40f, 13.50f};
  float first_obs[kNumBuckets] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
  uint32_t count[kNumBuckets] = {0, 0, 0, 0, 0, 0};
  bool env_locked[kNumBuckets] = {false, false, false, false, false, false};
  bool offload_mode = false;
  double offload_cov = 1.0;
  float alpha = 0.08f;

  static int bucket_index(int r_rows) {
    if (r_rows <= 2) return 0;
    if (r_rows == 3) return 1;
    if (r_rows <= 4) return 2;
    if (r_rows <= 8) return 3;
    if (r_rows <= 12) return 4;
    return 5;
  }

  static int bucket_index_offload(int live_rows) {
    if (live_rows <= 2) return 0;
    if (live_rows == 3) return 1;
    if (live_rows <= 5) return 2;
    if (live_rows <= 9) return 3;
    if (live_rows <= 13) return 4;
    return 5;
  }

  void init(float r2, float r3, float r4, float r8, float r16,
            bool lock2 = false, bool lock3 = false, bool lock4 = false,
            bool lock8 = false, bool lock16 = false,
            float r12 = 0.0f, bool lock12 = false);
  void configure_offload(double exp_cov, bool force_enable = false, bool force_disable = false);
  void observe(int r_bucket, double verify_ms, int live_rows = 0);
  void fill_params(DmtpBucketCostParams& p) const;
  double estimate_rows_ms(int rows) const;
};

double eval_bucket_cost_ms(const DmtpBucketCostParams& p, int rows);

// Computes the optimal number of DMTP continuation tokens (0..lim) to append after MTP T1.
// `raw_toks` and `raw_probs` must each have at least `lim` elements.
int choose_dmtp_ext_len(const DmtpBucketCostParams& p,
                        float t1_prob,
                        const int32_t* raw_toks,
                        const float* raw_probs,
                        int lim,
                        int32_t eos_token);

// A zero-extra-latency sibling branch placed in an unused slot of the already-chosen verify bucket.
// `chain_ext_idx` in [0, n_ext): attaches `token` as a rank-2 sibling of `ext[chain_ext_idx]`
// (i.e. child of chain node `1 + chain_ext_idx`, where node 0=root, node 1=T1, node 2=ext[0], ...).
struct DmtpFreeSlotBranch {
  int chain_ext_idx = 0;
  int32_t token = -1;
  float path_q = 0.0f;
  float ev = 0.0f;
};

// Selects up to `min(free_slots, max_branches)` highest-EV rank-2 sibling branches that fit
// inside the chosen verify bucket `verify_bucket_rows` without crossing to a larger bucket.
std::vector<DmtpFreeSlotBranch> choose_dmtp_free_slot_branches(
    float t1_prob,
    const int32_t* ext_toks,
    const float* ext_probs,
    const int32_t* alt_toks,
    const float* alt_probs,
    int n_ext,
    int verify_bucket_rows,
    int max_branches,
    float gamma,
    float min_branch_ev,
    int32_t eos_token);

struct DmtpBatchItemPolicy {
  float t1_prob = 0.0f;
  const int32_t* raw_toks = nullptr;
  const float* raw_probs = nullptr;
  int lim = 0;
  int32_t eos_token = -1;
  float gamma = 1.0f;
};

// Jointly optimizes per-request continuation lengths across N concurrent requests sharing ONE
// target verify bucket R in {2..max_total_rows} (exact globally optimal greedy knapsack per bucket).
std::vector<int> choose_dmtp_batch_ext_lens(
    const std::vector<DmtpBatchItemPolicy>& items,
    const DmtpBucketEwma& batch_ewma,
    int max_total_rows,
    double draft_exec_ms,
    bool dmtp_full,
    int cutoff_mode,
    float cutoff);

}  // namespace vx::spec::dflash2
