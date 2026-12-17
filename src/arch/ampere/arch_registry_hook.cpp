#include "arch/arch_hooks.h"
#include "kern/dense_register.h"
#include "kern/expert_lane_layout.h"
#include "kern/registry.h"

namespace vx::arch {

const char* pack_name() { return "ampere"; }

void register_arch_pack_entries(vx::kern::Registry& reg) {
  using namespace vx::kern;
  // M4/M4.5: Promote verified single-limb pf_hi prefill to Lossy::DefaultOn for ALL Ampere+ (sm_80+ GPUs:
  // A100, CMP 170HX, RTX 30xx/40xx/50xx, A40/A6000, H100, B200), unlocking 624 TOPS FITQ/Q8 INT8 IMMA,
  // 2-3.4x faster out-of-the-box TTFT, and ~250-465 MB smaller prefill workspace.
  // Strictly scoped to CardMatch{cc_major=-1, min_cc=80} + Mode::Default (!reproducible):
  // Mode::Exact, Mode::Reproducible, sm_70 (V100), and --disable pf_hi remain untouched on 2-limb hilo.
  constexpr int kPfRmax = 1 << 24;
  CardMatch sm80_plus{};
  sm80_plus.cc_major = -1;
  sm80_plus.cc_minor = 0;
  sm80_plus.min_cc = 80;

  const Origin hi_origin{
      "AmpereXceed sm_80+ pf_hi (1-limb FP16 HMMA + INT8 IMMA Q8/FITQ)",
      "src/arch/ampere/pf_imma_sm86.cu, pf_fitq_imma_ampere.cuh, src/kern/pf_gemm.cuh",
      "",
      "MIT (AmpereXceed)",
      "original"};
  const Verdict hi_verdict{
      Precision::Lossy, 1, kPfRmax, 0.0639, 3.73, false,
      "RTX 3060 sm_86 Qwen4-35B-A3B 4.2bpw audit (512-tok KL=0.0639, 4K/16K decode-check 0 fail, exact 512/4K/16K next-token match, 3.36x TTFT)",
      "ctx_512/4k/16k prefill parity + decode-check 16", 1.14, 0.0};

  auto add_hi = [&](uint32_t fmt) {
    Entry e;
    e.op = "pf_gemm_hi";
    e.impl = "s4_sm80";
    e.format = fmt;
    e.r_min = 1;
    e.r_max = kPfRmax;
    e.card = sm80_plus;
    e.batch_invariant = false;
    e.default_mode_only = true;
    e.lossy = Lossy::DefaultOn;
    e.feature = "pf_hi";
    e.kcheck_compat = true;
    e.model = Cost{4.0, 0.0, 0.0, false, "model: sm_80+ pf_hi default-on"};
    e.origin = hi_origin;
    e.verdicts.push_back(hi_verdict);
    reg.add(std::move(e));
  };

  const int fmts[] = {
      T_F32, T_F16, T_BF16, T_Q8_0, T_IQ4_NL, T_Q2_0, T_IQ4_XS, T_Q4_K, T_Q5_K, T_Q6_K,
      T_IQ2_XXS, T_IQ2_XS, T_IQ2_S, T_IQ3_XXS, T_IQ3_S, T_MXFP4, T_NVFP4, T_NVFP3,
      T_Q4_0, T_Q4_1, T_Q5_0, T_Q5_1, T_Q8_1, T_GGML_NVFP4, T_Q1_0, T_Q2_K, T_Q3_K,
      T_Q8_K, T_IQ1_S, T_IQ1_M, T_TQ1_0, T_TQ2_0,
      T_FITQ_T2, T_FITQ_T2P5, T_FITQ_T3, T_FITQ_T3P5, T_FITQ_T4, T_FITQ_T5,
      static_cast<int>(lane::kIQ3_XXS_L4), static_cast<int>(lane::kIQ3_S_L4), static_cast<int>(lane::kIQ2_S_L4),
      static_cast<int>(lane::kNL3_32), static_cast<int>(lane::kNL3_16), static_cast<int>(lane::kNL3_8),
      static_cast<int>(lane::kNL4_32), static_cast<int>(lane::kNL4_16)};
  for (int t : fmts) {
    add_hi(static_cast<uint32_t>(t));
  }
}

}  // namespace vx::arch
