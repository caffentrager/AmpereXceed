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
#include <utility>
#include <vector>

#include "model/qwen4exp.h"
#include "prefill/prefill.h"

namespace vx::gpu::pf_host {

// S5 subtracts this caller-owned pinned staging from the configured expert RAM cap.
inline constexpr uint64_t kTierPrefillHostBytes = 2ull * 64 * 1024 * 1024;

inline bool pf_should_auto_1buf(double stage_layer_max, uint64_t card_vram) {
  const char* env_auto_1buf = std::getenv("VX_PF_AUTO_1BUF");
  const bool auto_1buf_on = (env_auto_1buf && env_auto_1buf[0] != '\0' && env_auto_1buf[0] != '0');
  if (!auto_1buf_on || stage_layer_max <= 0.0) return false;
  return stage_layer_max >= 2.0e9 || (card_vram > 0 && stage_layer_max > 0.10 * static_cast<double>(card_vram));
}

// Prefill workspace upper bound (bytes) for the engine's VRAM plan: the engine leaves it free next to its margin, the
// rest becomes expert cache (static market). Mirrors Prefiller's allocation: chunk residual, pass input buffer,
// sub-chunk buffers, the stream buffers (a whole layer's experts, the bound), the indexer score block and the head rows.
// layer_max_bytes > 0: the largest layer stream measured on the loaded engine (else every routed expert of the largest
// layer).
inline double pf_workspace_bytes(const model::ModelBinding& mb, const gpu::PfConfig& p, int max_context, int max_requests,
                          double layer_max_bytes = -1) {
  const auto& h = mb.hp;
  const double H = h.n_embd, HCH = static_cast<double>(h.n_embd) * h.hc_count, ff = h.expert_ff, used = h.n_expert_used;
  const int C = std::min(p.chunk, max_context), S = std::min(p.sub, C);
  const double qq = static_cast<double>(h.n_head) * h.key_length, conv = 2.0 * h.ssm_group * h.ssm_state + h.ssm_inner;
  const double kmax = std::max({HCH, qq, static_cast<double>(h.ssm_inner), H});
  const double gdn = 4 * (2 * conv + 3.0 * h.ssm_inner + 2.0 * h.ssm_dt_rank);
  const double qsa = 4 * (3 * qq + 2.0 * h.n_head_kv * h.key_length + 2.0 * h.indexer_heads * h.indexer_key_length + h.indexer_key_length);
  const double moe = 4 * (3 * used * ff + 3 * ff + H + h.hc_count);
  const double limb_b = p.hilo ? 4.0 : 2.0;  // PA/PB/PG allocate .l only when hilo=true
  const double per_row = 4 * (2 * HCH + h.hc_low_rank + h.hc_count + 2 * H + h.n_expert + 2) +
                         (limb_b * kmax + 4 * kmax / 32 + 4) +
                         used * (limb_b * ff + 4 * ff / 32 + 4) + used * (limb_b * H + 4 * H / 32 + 4) /* PG: x in expert order */ +
                         std::max({gdn, qsa, moe}) + 8 * H + used * 12;
  double layer_max = layer_max_bytes;
  if (layer_max < 0)
    for (auto b : mb.bytes.routed_expert_per_layer) layer_max = std::max(layer_max, static_cast<double>(b));
  const double sel = static_cast<double>(p.sel_rows) * (max_context / 4.0) * 4 + p.sel_rows * 2052.0 * 4;
  const int eff_logit_rows = std::min(p.logit_rows, S);
  const double head = static_cast<double>(eff_logit_rows) * (h.n_vocab * 4.0 + HCH * 4);
  int n_qsa = 0;
  for (int r : h.compress_ratios) n_qsa += r != 0;
  const double idx = p.idx_tc ? static_cast<double>(max_requests) * n_qsa * (max_context / 4.0) * 260 +
                                    p.sel_rows * (1024.0 + 16 + (max_context / 64.0 + 32) * 4 + 2048.0 * 16)
                              : 0;
  // expert runs padded to 8 positions: up to 8 x n_expert more position rows (gate / up / h, PB, PG, order)
  const double pads = 8.0 * h.n_expert * ((12.0 + limb_b) * ff + 4 * ff / 32 + limb_b * H + 4 * H / 32 + 12);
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
  return static_cast<double>(C) * HCH * 4 + pass_in + S * per_row + p.bufs * layer_max + sel + head + idx + pads + gdn_bak + 96e6;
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
  const auto limit = static_cast<uint64_t>(std::numeric_limits<int64_t>::max());
  const uint64_t aligned_blob = (blob + 15ULL) & ~15ULL;
  if (!blob || aligned_blob < blob || aligned_blob > limit || vram.size() > limit / aligned_blob)
    throw std::invalid_argument("prefill: invalid tier expert count or blob size");
  StreamLayer plan;
  plan.offsets.assign(vram.size(), -1);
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
  if (vram.size() != host_blobs.size() || blob == 0 || blob > limit)
    throw std::invalid_argument("prefill: invalid chunked expert table shape or blob size");
  StreamLayer plan;
  plan.offsets.assign(host_blobs.size(), -1);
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
  if (vram.size() != host.size() || blob == 0)
    throw std::invalid_argument("prefill: invalid expert table shape or blob size");
  StreamLayer plan;
  plan.offsets.assign(host.size(), -1);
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
