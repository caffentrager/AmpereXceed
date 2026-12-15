#include "plan/vram_budget.h"

#include <algorithm>
#include <cstdio>
#include <mutex>
#include <string>
#include <unordered_map>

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
  p.dflash2_host_emb = in.dflash2_host_emb_explicit ? in.explicit_dflash2_host_emb : false;
  p.dflash2_host_cb = in.dflash2_host_cb_explicit ? in.explicit_dflash2_host_cb : false;
  p.dflash2_q4 = in.dflash2_q4_explicit ? ((in.cc_major > 0 && in.cc_major < 7) ? 0 : in.explicit_dflash2_q4) : 0;
  p.dflash2_prefer_128k = true;

  auto cur_kv_bytes = [&]() -> uint64_t {
    if (p.kv_mode == KvMode::Q4 && in.kv_q4_bytes > 0) return in.kv_q4_bytes;
    if (p.kv_mode == KvMode::Int8 && in.kv_int8_bytes > 0) return in.kv_int8_bytes;
    if (p.kv_mode == KvMode::F32) return in.kv_fp16_bytes * 2ULL;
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
    if (p.dflash2_q4 != 0 || !p.dflash2_prefer_128k) {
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
    bool changed = false;
    if (!in.dflash2_q4_explicit && in.cc_major >= 7 && p.dflash2_q4 == 0) {
      p.dflash2_q4 = 2;
      changed = true;
    }
    if (!in.dflash2_vocab_explicit && p.dflash2_prefer_128k) {
      p.dflash2_prefer_128k = false;
      changed = true;
    }
    if (changed) p.max_rung_applied = std::max(p.max_rung_applied, 5);
  }

  // Rung 5b (Controlled Dense/Head load-time requantization ONLY when non-expert overflows
  // OR base expert cache before ws_lend is critically starved: < 1.2 GB AND decode coverage < 20%).
  if (!in.reproducible &&
      (overflows_non_expert() || (is_moe && cur_cov() < 0.20 && cur_base_avail_exp() < 1'200'000'000ULL))) {
    if (!in.dense_rq_explicit && in.dense_rq_eligible_bytes > 0) {
      p.dense_rq = DenseRqAuto::Q5_K;
      p.max_rung_applied = std::max(p.max_rung_applied, 5);
    }
    if (!in.head_rq_explicit && in.head_rq_eligible_bytes > 0) {
      p.head_rq = DenseRqAuto::Q6_K;
      p.max_rung_applied = std::max(p.max_rung_applied, 5);
    }
    // Extreme squeeze (e.g. 6.2 GiB WDDM desktop or heavy multi-slot/long-ctx): step down one more notch.
    if (overflows_non_expert() || (is_moe && cur_base_avail_exp() < 800'000'000ULL)) {
      if (!in.dense_rq_explicit && in.dense_rq_eligible_bytes > 0) p.dense_rq = DenseRqAuto::Q4_K;
      if (!in.head_rq_explicit && in.head_rq_eligible_bytes > 0) p.head_rq = DenseRqAuto::Q5_K;
    }
  }

  return finalize();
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
