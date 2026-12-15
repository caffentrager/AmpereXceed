#pragma once
// Dynamic Model-Footprint x Available-VRAM Pareto Budget Planner.
// Selects memory-saving rungs purely from actual model footprint, requested context/slots,
// drafter/prefill requirements, and usable VRAM headroom — never hardcoded GPU names or
// static GB walls. High-VRAM / surplus configurations (e.g. A100 40/80 GB, 2x CMP 170HX,
// or small models on 8 GB GPUs) remain at Tier 0 (zero compression, zero precision change).

#include <cstdint>
#include <optional>
#include <string>
#include <vector>

#include "core/kv_mode.h"

namespace vx::gguf { class ModelFiles; }
namespace vx::model { struct ModelBinding; }
namespace vx::kern { struct Selection; }

namespace vx::plan {

struct Card;

enum class DenseRqAuto : uint8_t {
  None = 0,
  Q6_K = 1,
  Q5_K = 2,
  Q4_K = 3,
};

struct VramBudgetInput {
  uint64_t vram_avail_bytes = 0;         // usable VRAM on this rank/stage (after WDDM/driver cap & margin)
  uint64_t dense_bytes = 0;              // fixed dense + head weights (with hc_q8 if active)
  uint64_t dense_rq_eligible_bytes = 0;  // Q8_0 GDN/QSA/shared-expert bytes eligible for VX_DENSE_RQ
  uint64_t head_rq_eligible_bytes = 0;   // Q8_0 lm_head bytes eligible for VX_HEAD_RQ
  uint64_t routed_expert_bytes = 0;      // total routed MoE expert bytes for this rank/stage (0 for dense)
  uint64_t kv_fp16_bytes = 0;            // total KV + indexer bytes for (slots x ctx) at FP16
  uint64_t kv_k32_bytes = 0;             // total KV + indexer bytes for (slots x ctx) at K32V16 (0 = fallback estimate)
  uint64_t kv_f32_bytes = 0;             // total KV + indexer bytes for (slots x ctx) at F32 (0 = 2x FP16)
  uint64_t kv_int8_bytes = 0;            // total KV + indexer bytes for (slots x ctx) at INT8
  uint64_t kv_q4_bytes = 0;              // total KV + indexer bytes for (slots x ctx) at Q4 (NVFP4+Hadamard)
  uint64_t gdn_state_fp32_bytes = 0;     // total GDN recurrent state for slots at FP32
  uint64_t gdn_state_fp16_bytes = 0;     // total GDN recurrent state for slots at FP16
  uint64_t runtime_fixed_bytes = 0;      // activations, logits, staging baseline, graph reserve
  // Optional DFlash2/DMTP co-resident drafter footprint breakdown (all 0 if no co-resident drafter)
  uint64_t draft_full_bytes = 0;          // full VRAM (emb + cb + layers + head128k + kv + ws)
  uint64_t draft_emb_savings = 0;         // bytes saved by host_emb=1 (bit-exact)
  uint64_t draft_cb_savings = 0;          // bytes saved by host_cb=1 (bit-exact)
  uint64_t draft_q4_savings = 0;          // bytes saved by q4=2 (0 when VX_DFLASH2_Q8=0 or cc<7 or explicit q4=0)
  uint64_t draft_head64k_savings = 0;     // bytes saved by 64K vs 128K vocab head (0 when vocab fixed/unavailable)
  uint64_t draft_q4_head64k_savings = 0;  // legacy combined savings (used only if draft_q4_savings==0 && draft_head64k_savings==0)
  // Optional S4 prefill workspace breakdown (all 0 if prefill disabled)
  uint64_t pf_2buf_bytes = 0;
  uint64_t pf_1buf_bytes = 0;
  // Hardware & policy flags
  int cc_major = 8;
  int cc_minor = 0;
  int slots = 1;
  int ctx = 4096;
  bool exact_mode = false;
  bool reproducible = false;
  bool has_tier_ssd = false;  // S5 SSD tier needs full MR*NU staging for async_gate
  bool allow_kv_int8 = true;  // false when --disable kv_int8 / --disable all
  bool allow_kv_q4 = true;    // false when --disable kv_q4 / --disable all
  bool allow_dense_rq = true; // false when --disable dense_rq / --disable all
  bool allow_head_rq = true;  // false when --disable head_rq / --disable all
  bool allow_draft_q4 = true; // false when VX_DFLASH2_Q8=0 or cc<7
  // Explicit user overrides (never overridden by auto planner)
  bool kv_explicit = false;
  KvMode explicit_kv_mode = KvMode::F16;
  bool gdn_fp16_explicit = false;
  bool explicit_gdn_fp16 = false;
  bool dense_rq_explicit = false;
  bool head_rq_explicit = false;
  bool dflash2_host_emb_explicit = false;
  bool explicit_dflash2_host_emb = false;
  bool dflash2_host_cb_explicit = false;
  bool explicit_dflash2_host_cb = false;
  bool dflash2_q4_explicit = false;
  int explicit_dflash2_q4 = 0;
  uint64_t explicit_draft_q4_savings = 0;  // exact savings of explicit_dflash2_q4 (e.g. partial q4=1)
  bool dflash2_vocab_explicit = false;
  bool pf_bufs_explicit = false;
  bool explicit_pf_1buf = false;
};

struct VramBudgetPlan {
  int max_rung_applied = 0;          // 0 = Tier 0 (Surplus, untouched), 1..5 = highest active rung
  bool surplus_all_resident = false; // true when 100% of model + full KV/draft/pf fits in vram_avail
  // Rung 1 (zero-loss drafter diet)
  bool dflash2_host_emb = false;
  bool dflash2_host_cb = false;
  // Rung 2 (zero-loss S3/system efficiency)
  bool s3_staging_compact = false;  // cap D.n_stage <= 48 when offloading & !tier
  bool s3_auto_grow = false;        // enable dynamic s3:grow when offloading
  bool ws_lend_async = false;       // async ws_lend refill when offloading
  // Rung 3/4 (near-zero-loss KV INT8 / GDN FP16 / 1-buf S4 / 4-bit Hadamard KV)
  KvMode kv_mode = KvMode::F16;
  bool gdn_fp16 = false;
  bool pf_1buf = false;
  // Rung 5 (tight-VRAM expert rescue)
  int dflash2_q4 = 0;               // 0 or 2 (Volta+ only)
  bool dflash2_prefer_128k = true;  // false -> 64K compact vocab
  DenseRqAuto dense_rq = DenseRqAuto::None;
  DenseRqAuto head_rq = DenseRqAuto::None;
  // Accounting summary (bytes)
  uint64_t planned_non_expert_bytes = 0;
  uint64_t planned_expert_vram_bytes = 0;
  double planned_expert_coverage = 1.0;  // planned_expert_vram / routed_expert_bytes (1.0 for dense)
  std::string summary;
};

// Bytes saved when requantizing Q8_0 (34 B / 32 elems = 8.5 bpw) to target K-quant format.
uint64_t dense_rq_savings_bytes(uint64_t q8_0_bytes, DenseRqAuto target);
const char* dense_rq_env_str(DenseRqAuto target);
VramBudgetPlan compute_vram_budget_plan(const VramBudgetInput& in);

// Shared Q8_0 requantization-eligible tensor counter (shared by gpu_backend, vx plan, and vx plan --notice).
struct RqEligibleBytes {
  uint64_t dense = 0;
  uint64_t head = 0;
};
RqEligibleBytes count_rq_eligible_bytes(const gguf::ModelFiles& mf);

// Shared prefill buffer env resolver matching pf_engine.cuh / engine_impl.cuh (VX_PF_BUFS & VX_PF_AUTO_1BUF).
struct PfBufEnv {
  bool explicit_set = false;
  bool is_1buf = false;
};
PfBufEnv resolve_pf_buf_env(double stage_layer_max, uint64_t card_vram);

// Shared model-level automatic VRAM budget evaluation for `vx plan` and `vx plan --notice`
// so CLI planning, startup notice, and live GPU execution select the exact same KV & dense-RQ policy.
struct ModelVramPlanResult {
  VramBudgetPlan plan{};
  RqEligibleBytes rq_eligible{};
  uint64_t dense_rq_savings = 0;
  bool active = false;
  bool kv_explicit = false;
  bool dense_rq_explicit = false;
  bool head_rq_explicit = false;
};
ModelVramPlanResult evaluate_model_vram_plan(const gguf::ModelFiles& mf,
                                             const model::ModelBinding& mb,
                                             const std::vector<Card>& cards,
                                             int slots, int ctx,
                                             const kern::Selection& sel,
                                             std::optional<KvMode> explicit_kv,
                                             bool prefill_allowed = true,
                                             int cc_major = 8,
                                             int cc_minor = 0);

// Query real physical GPU free VRAM (bytes) via dynamic NVML by CUDA PCI bus ID (e.g. "0000:01:00.0").
// Used on Windows WDDM to bound `cudaMemGetInfo` against desktop/browser physical VRAM occupancy.
// Returns 0 when NVML is unavailable or on failure (callers treat 0 as "no extra clamp").
uint64_t nvml_phys_free_bytes_for_pci(const char* pci_bus_id);

}  // namespace vx::plan
