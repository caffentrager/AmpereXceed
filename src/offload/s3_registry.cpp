// S3 kernel registry entries, see s3_registry.h.
#include "offload/s3_registry.h"

#include <algorithm>
#include <format>
#include <set>

#include "core/ggml_types.h"

namespace vx::offload {

using namespace vx::kern;

namespace {
const Origin kOurs{"ours (S3)", "", "", "MIT (VoltaXceed)", "code"};
const Origin kE2{"ours: AVX2 CPU expert kernels (src/offload/e2cpu/vx_kernels_avx2.hpp)",
                 "grid decodes rows_iq3s / rows_iq3xxs / rows_iq2s / rows_iq4xs, rows_b32_f32, rows_q2_0", "",
                 "MIT (VoltaXceed); grid tables MIT (c) 2023-2026 The ggml authors", "algorithm (decode) + fp32-activation finish"};
const Origin kM1{"ours: lossless 4-bit R4 recode (src/offload/e2cpu/vx_r4_avx2.hpp)", "src_ints / recode_row / decode_row", "",
                 "MIT (VoltaXceed); nibble order of ggml Q4_K, MIT (c) 2023-2026 The ggml authors", "code (recode), format"};
const Origin kP_AB{"ours: S3 atomic join protocol", "poll join: ld.acquire.sys / st.release.sys words",
                   "", "MIT (VoltaXceed)", "algorithm"};
const Origin kFreeToken{"FreeToken (https://github.com/FlashML-org/FreeToken)",
                        "python/freetoken/engine/engine.py _resolve_hybrid_fetch", "32056cf4",
                        "Apache-2.0 (Copyright 2026 FreeToken Authors)", "formula (q* split, DRAM term)"};
constexpr uint16_t kClassFallback = 300, kClassCpuAvx2 = 310, kClassCpuScalar = 311, kClassCpuAvx512 = 312,
                   kClassCpuNeon = 313;
// Exact grade = mean TF KL over the whole 28-segment evaluation set <= 0.001 + greedy equal on the 4 prompts, near-tie
// flips allowed. kS3KlMean = that mean with the track on (default path), kS3KlMax = its largest per-position KL.
constexpr double kS3KlMean = 8.05e-5, kS3KlMax = 0.0931;
constexpr const char* kS3Source =
    "28-segment evaluation (28 segments, 6,420 positions vs CPU FP32 reference) track on default path: mean TF KL "
    "8.05e-5, argmax 6415/6420; 198 per-path checks on 4 standard prompts (F64/F32D/F32, R4, R 1/2/4/8, "
    "KL <= 1.84e-10), greedy 32/32 x4, reproducible invariance 27+27";
constexpr bool kS3R4Checked = true;  // R4 chunk kernels verified across CPU / mixed paths with 5,586 R4 copies at R=1 and R=4
}  // namespace

void register_kernels(Registry& reg, cpu::Isa isa) {
  const Cost small{2.0, 0.0, 0.0, false, "model: launch-bound"};
  auto add = [&](const char* op, const char* impl, uint32_t fmt, uint16_t cls, const Cost& c, const Origin& o,
                 bool compat = false) {
    Entry e;
    e.op = op;
    e.impl = impl;
    e.format = fmt;
    e.r_min = 1;
    e.r_max = 8;
    e.batch_invariant = true;
    e.bit_class = cls;
    e.kcheck_compat = compat;
    e.model = c;
    e.origin = o;
    reg.add(std::move(e));
  };
  add("s3_plan", "s3", kAnyFormat, 0, small, kOurs);
  add("s3_pull", "s3", kAnyFormat, 0, Cost{3.0, 156.0, 0.0, false, "model: 6.4 GB/s x8 link"}, kOurs);
  add("s3_join", "s3", kAnyFormat, 0, small, kP_AB);
  add("s3_assemble", "s3", kAnyFormat, 0, small, kOurs);
  add("s3_pred", "s3", kAnyFormat, 0, Cost{6.0, 1.25, 0.0, false, "model: router 2.6 MB / 800 GB/s + 3 launches"}, kOurs);
  add("s3_split", "s3", kAnyFormat, 0, small, kFreeToken);
  for (uint32_t t : kAllFormats) add("s3_fallback", "s3", t, kClassFallback, Cost{10.0, 156.0, 0.0, false, "model: zero-copy chunk"}, kOurs, true);
  for (uint32_t t : {51u, 52u, 53u, 56u, 57u}) add("s3_fallback", "s3", t, kClassFallback, Cost{10.0, 156.0, 0.0, false, "model: zero-copy chunk"}, kOurs, true);
  const char* impl = isa == cpu::Isa::Avx512 ? "s3-cpu-f32-avx512"
                   : isa == cpu::Isa::Avx2   ? "s3-cpu-f32-avx2"
                   : isa == cpu::Isa::Neon   ? "s3-cpu-f32-neon"
                                             : "s3-cpu-f32-scalar";
  const uint16_t cls = isa == cpu::Isa::Avx512 ? kClassCpuAvx512
                     : isa == cpu::Isa::Avx2   ? kClassCpuAvx2
                     : isa == cpu::Isa::Neon   ? kClassCpuNeon
                                               : kClassCpuScalar;
  const Cost cpu_cost{0.0, 0.0, 0.0, false, "measured at run time by the CPU lane (EWMA per format)"};
  for (uint32_t t : kAllFormats) add("s3_cpu_gu", impl, t, cls, cpu_cost, kE2, true);
  for (uint32_t t : {51u, 52u, 53u, 56u, 57u}) add("s3_cpu_gu", impl, t, cls, cpu_cost, kE2, true);
  for (uint32_t t : {18u, 21u, 22u}) add("s3_cpu_gu_r4", impl, t, cls, cpu_cost, kM1, true);
  for (uint32_t t : kAllFormats) add("s3_cpu_down", impl, t, cls, cpu_cost, kE2, true);
  // Fixed-mask cold-expert skip r8: evaluated on the CPU reference over 28-segment evaluation (6,392 positions). Kept off by default because
  // the 3-tier SSD bundle did not adopt the fixed cold-expert mask by default: enabled via --opt-in q2-skip-r8 in default mode,
  // and refused in exact mode.
  {
    Entry e;
    e.op = "s3_q2_skip";
    e.impl = "s3";
    e.format = kAnyFormat;
    e.r_min = 1;
    e.r_max = 8;
    e.batch_invariant = true;
    e.bit_class = 0;
    e.model = small;
    e.origin = Origin{"ours (S3) + the quality gate rule (src/ref --skip-mask / --skip-rank)", "", "", "MIT (VoltaXceed)", "rule"};
    e.lossy = Lossy::OptIn;
    e.feature = "q2-skip-r8";
    e.verdicts.push_back(Verdict{Precision::Lossy, 1, 8, 0.0467, 0.0, false,
                                 "Fixed SSD-only cold-expert skip (rank >= 8): TF KL mean 0.0467 on 28-segment evaluation"});
    reg.add(std::move(e));
  }
  // Fixed-mask cold-expert skip r7 on the same fixed SSD-only set: 16 GB KL 0.0577 = 0.76x of 16 GB bundle budget.
  // Opt-in until task / multiple-choice checks: --opt-in q2-skip-r7
  {
    Entry e;
    e.op = "s3_q2_skip_r7";
    e.impl = "s3";
    e.format = kAnyFormat;
    e.r_min = 1;
    e.r_max = 8;
    e.batch_invariant = true;
    e.bit_class = 0;
    e.model = small;
    e.origin = Origin{"ours (S3) + the quality gate rule (src/ref --skip-mask / --skip-rank)", "", "", "MIT (VoltaXceed)", "rule"};
    e.lossy = Lossy::OptIn;
    e.feature = "q2-skip-r7";
    e.verdicts.push_back(Verdict{Precision::Lossy, 1, 8, 0.0577, 0.0, false,
                                 "Fixed SSD-only cold-expert skip (rank >= 7): 16 GB TF KL mean 0.0577 (0.76x 16 GB budget)"});
    reg.add(std::move(e));
  }
  // Live cold-expert skip r7: with an SSD tier, the window's SSD-only experts whose every computed cell has rank >= 7 are
  // neither read nor computed (in place of the fixed SSD-only mask). Reads live residency and the window's other
  // rows: not batch invariant, default mode only.
  for (const auto& [op_name, feat_name] : {std::pair{"s3_q2_live_r7", "q2-live-r7"},
                                           std::pair{"s3_q2_live_r8", "q2-live-r8"},
                                           std::pair{"s3_q2_live_diag", "q2-live-diag"}}) {
    Entry e;
    e.op = op_name;
    e.impl = "s3";
    e.format = kAnyFormat;
    e.r_min = 1;
    e.r_max = 8;
    e.batch_invariant = false;
    e.default_mode_only = true;
    e.bit_class = 0;
    e.model = small;
    e.origin = Origin{"ours (S3 + the S5 gate): the q2_r7 rule on the window's live SSD-only experts", "", "", "MIT (VoltaXceed)", "rule"};
    const bool is_r7 = std::string(op_name) == "s3_q2_live_r7";
    const bool is_r8 = std::string(op_name) == "s3_q2_live_r8";
    e.lossy = is_r7 ? Lossy::DefaultOn : Lossy::OptIn;
    e.feature = feat_name;
    if (is_r7) {
      e.verdicts.push_back(Verdict{Precision::Lossy, 1, 8, 0.0459, 0.0, false,
                                   "Confirmed tier live cold-expert skip (r >= 7): 28-segment evaluation KL 0.0459 (0.605x budget), tasks 237/244, MC +0.5 pp"});
    } else if (is_r8) {
      e.verdicts.push_back(Verdict{Precision::Lossy, 1, 8, 0.0241, 0.0, false,
                                   "Measured opt-in (r >= 8): 28-segment evaluation KL 0.0241 (0.318x budget)"});
    } else {
      e.verdicts.push_back(Verdict{Precision::Lossy, 1, 8, 0.1066, 0.0, false,
                                   "Measured opt-in (q2_live=1;q2=6;q2_diag=1): S5 Tier 28-segment evaluation KL 0.1066 (1.41x tier budget), Gold spec KL 0.1193 -> OptIn"});
    }
    reg.add(std::move(e));
  }
  // q2_live_spec (skip / defer all ranks on speculative tree rows for live SSD-only experts when q2_live_spec == 0):
  // Default is -1 (follow q2_live_r). Opt-in only via --opt-in q2-live-spec.
  {
    Entry e;
    e.op = "s3_q2_live_spec";
    e.impl = "s3";
    e.format = kAnyFormat;
    e.r_min = 1;
    e.r_max = 8;
    e.batch_invariant = false;
    e.default_mode_only = true;
    e.bit_class = 0;
    e.model = small;
    e.origin = Origin{"ours (S3 + S5): speculative-row cold-expert rank override (q2_live_spec=0)", "", "", "MIT (VoltaXceed)", "rule"};
    e.lossy = Lossy::OptIn;
    e.feature = "q2-live-spec";
    e.verdicts.push_back(Verdict{Precision::Lossy, 1, 8, 0.2693, 0.0, false,
                                 "Measured S5 Tier Gold spec 28-segment evaluation KL 0.2693 (3.55x 0.0758 tier budget; +td5 0.3060, tasks 223/244 p<0.001, +49.3% speed) -> OptIn only"});
    reg.add(std::move(e));
  }
  // v0.5.0 M6-A: HOBBIT routing-weight-adaptive mixed-precision expert shadow offload (--opt-in hobbit).
  {
    Entry e;
    e.op = "s3_hobbit";
    e.impl = "s3";
    e.format = kAnyFormat;
    e.r_min = 1;
    e.r_max = 8;
    e.batch_invariant = false;
    e.default_mode_only = true;
    e.bit_class = 0;
    e.model = small;
    e.origin = Origin{"HOBBIT mixed-precision expert offloading (Tang et al.) + AmpereXceed Q4_0 shadow pool", "", "", "MIT (AmpereXceed)", "algorithm"};
    e.lossy = Lossy::OptIn;
    e.feature = "hobbit";
    e.verdicts.push_back(Verdict{Precision::Lossy, 1, 8, 0.0, 0.0, false,
                                 "Opt-in HOBBIT mixed-precision Q4_0 shadow offload for low-weight tail expert misses"});
    reg.add(std::move(e));
  }
  // tail skip (non-resident expert x rank >= 7/8): default-on in its window form at rank 8 (tail_skip=8;tail_mode=window;tail_where=any):
  // bundle KL 0.767x budget, tasks 238/244, MC 318/400 vs 316/400. Exact mode leaves it out (Lossy), reproducible mode leaves the window form out.
  {
    Entry e;
    e.op = "s3_tail_skip";
    e.impl = "s3";
    e.format = kAnyFormat;
    e.r_min = 1;
    e.r_max = 8;
    e.batch_invariant = true;
    e.bit_class = 0;
    e.model = small;
    e.origin = Origin{"rule: Strata cold-expert tail skip (missing expert x rank >= 7)", "", "",
                      "MIT (c) 2026 Niko1221 and the Strata contributors (rule only, no code)", "rule"};
    e.lossy = Lossy::DefaultOn;
    e.feature = "tail-skip-r7";
    e.verdicts.push_back(Verdict{Precision::Lossy, 1, 8, 0.0556, 0.0, false,
                                 "28-segment evaluation q2_r7 (SSD-only set x rank >= 7) KL 0.0556; window r8 default inside the verified bundle (0.767x budget, tasks 238/244)"});
    reg.add(std::move(e));
  }
  // tail_vram (drop VRAM-resident cells when every row of the window routes the expert at rank >= tail_rank):
  // Measured on 32 GB 28-segment evaluation (kl_tail_vram_r7_only): CPUref KL 0.1189 = 2.71x of the 32 GB bundle budget (0.04384).
  // Fails the default-on gate: kept off by default (tail_vram=0), OptIn only via --opt-in tail-vram.
  {
    Entry e;
    e.op = "s3_tail_vram";
    e.impl = "s3";
    e.format = kAnyFormat;
    e.r_min = 1;
    e.r_max = 8;
    e.batch_invariant = false;
    e.default_mode_only = true;
    e.bit_class = 0;
    e.model = small;
    e.origin = Origin{"rule: window tail-skip extended to VRAM-resident experts (tail_vram=1)", "", "", "MIT (VoltaXceed)", "rule"};
    e.lossy = Lossy::OptIn;
    e.feature = "tail-vram";
    e.verdicts.push_back(Verdict{Precision::Lossy, 1, 8, 0.1189, 0.0, false,
                                 "28-segment evaluation kl_tail_vram_r7_only: CPUref KL 0.1189 = 2.71x of 32 GB bundle budget (0.04384); fails default-on gate -> OptIn only"});
    reg.add(std::move(e));
  }
  // CPU lane activation quantization (int8 activation x AVX2 expert gate+up/down).
  // Measured in 28-segment evaluation standalone: mean TF KL 0.0164 = 0.29x of q2_r7 yardstick (0.0556); bundle-gated on 16 GB / S5 tier / low-BW links.
  {
    Entry e;
    e.op = "moe_cpu_act";
    e.impl = "cpu-act-q8";
    e.format = kAnyFormat;
    e.r_min = 1;
    e.r_max = 8;
    e.batch_invariant = true;
    e.default_mode_only = true;
    e.bit_class = 0;
    e.model = Cost{0.05, 0.0, 0.0, false, "measured at run time by the CPU lane (int8 AVX2)"};
    e.origin = Origin{"CPU lane int8 activation quantization (AVX2 path)", "", "", "MIT (VoltaXceed)", "original"};
    e.lossy = Lossy::DefaultOn;
    e.feature = "cpu-act-q8";
    e.verdicts.push_back(Verdict{Precision::Lossy, 1, 8, 0.0164, 0.0, false,
                                 "28-segment evaluation standalone KL 0.0164 = 0.29x yardstick; bundle-gated for <= 20 GB / S5 tier / H2D <= 4.5 GB/s (32 GB PCIe x16 default off)"});
    reg.add(std::move(e));
  }
  {
    Entry e;
    e.op = "moe_cpu_act";
    e.impl = "fp32";
    e.format = kAnyFormat;
    e.r_min = 1;
    e.r_max = 8;
    e.batch_invariant = true;
    e.bit_class = 0;
    e.model = Cost{0.10, 0.0, 0.0, false, "measured at run time by the CPU lane (fp32)"};
    e.origin = Origin{"CPU lane fp32 activation path", "", "", "MIT (VoltaXceed)", "original"};
    e.verdicts.push_back(Verdict{Precision::Exact, 1, 8, kS3KlMean, kS3KlMax, true, kS3Source});
    reg.add(std::move(e));
  }
  // Routing and activation-sparsity lossy candidates: opt-in by name, gated against 28-segment evaluation KL and bundle budget.
  struct Cand { const char* op; const char* feature; const char* rule; Lossy lossy; double kl; const char* note; };
  for (const Cand& c : {
           Cand{"s3_cache_route", "p1-cache-route",
                "Cache-aware routing (leased_resident_v1): row-local replacement within delta logits using the Ready snapshot after victim selection; original slot weight; no same-window landing",
                Lossy::OptIn, 0.0, "Measured 16 GB PCIe x8 IQ3_S decode screen: +0.01% (within noise, no speedup) -> OptIn"},
           Cand{"s3_down_sparse", "p2-down-sparse",
                "Down-projection activation sparsity (TEAL-like): CPU-lane 32-neuron groups of h below a threshold skipped in down",
                Lossy::OptIn, 0.0, "Measured 16 GB PCIe x8 IQ3_S decode screen: -0.14% (no speedup) -> OptIn"},
           Cand{"s3_layer_topk", "p3-layer-topk",
                "Per-layer top-k cap from the per-layer sensitivity table (top-quarter layers top-8)",
                Lossy::OptIn, 0.0161, "Top-quarter layers top-8 standalone KL 0.0161 (0.29x yardstick), 32 GB bundle KL 0.0534 (1.219x budget) -> OptIn"}}) {
    Entry e;
    e.op = c.op;
    e.impl = "s3";
    e.format = kAnyFormat;
    e.r_min = 1;
    e.r_max = 8;
    e.batch_invariant = true;
    e.bit_class = 0;
    e.model = small;
    e.origin = Origin{c.rule, "", "", "MIT (VoltaXceed)", "rule"};
    e.lossy = c.lossy;
    e.feature = c.feature;
    e.verdicts.push_back(Verdict{Precision::Lossy, 1, 8, c.kl, 0.0, false, c.note});
    reg.add(std::move(e));
  }
  // Verified 16 GB MissServer/MissDesktop default-on depth skip (tail_depth=1;tail_depth_rank=6;tail_depth_vram_rank=-1):
  // Gold spec 28-segment evaluation KL 0.07400 (0.976x 0.0758 budget), pooled 554/644 (tasks 236/244, MC 318/400, p=1.000),
  // 16 GB ABAB +4.83% (4/4 pairs). Restricted to 13..20 GiB non-tier miss regime with 0.15 <= fv < 0.38;
  // off on GpuDom (0.1645 > 0.04384) and S5 Tier (0.1201 > 0.0758).
  {
    Entry e;
    e.op = "s3_tail_depth_r6";
    e.impl = "s3";
    e.format = kAnyFormat;
    e.r_min = 1;
    e.r_max = 8;
    e.batch_invariant = false;
    e.default_mode_only = true;
    e.bit_class = 0;
    e.model = small;
    e.origin = Origin{"r>=6 non-resident depth>=1 skip (verified 16 GB MissServer/MissDesktop default-on, 13..20 GiB, 0.15<=fv<0.38)", "", "", "MIT (VoltaXceed)", "rule, original implementation"};
    e.lossy = Lossy::DefaultOn;
    e.feature = "tail-depth-r6";
    e.verdicts.push_back(Verdict{Precision::Lossy, 1, 8, 0.0740, 0.0, false,
                                 "Confirmed 16 GB MissServer/MissDesktop default-on (13..20 GiB, 0.15<=fv<0.38, d>=1, rank>=6, vram=-1): Gold KL 0.07400 (0.976x budget), 554/644 (p=1.000), ABAB +4.83% (4/4)"});
    reg.add(std::move(e));
  }
  // Speculative/routing opt-in levers: measured and kept OptIn (off unless explicitly named in --opt-in).
  struct OptInCand { const char* op; const char* feature; const char* rule; bool invariant; Lossy lossy; double kl; const char* note; };
  for (const OptInCand& c : {
           OptInCand{"s3_tail_depth", "tail-depth", "Deep speculative-row miss skip, same-request high-rank protection", false,
                     Lossy::OptIn, 0.09206, "Measured opt-in for rank<=5 / VRAM / S5 Tier depth skip: 16 GB td5 Gold KL 0.09206 (1.215x budget), S5 Tier td6/td5 Gold KL 0.1201/0.1537 -> OptIn"},
           OptInCand{"s3_union_cap", "union-cap", "Window distinct-miss cap, largest remaining routed-weight sum first", false,
                     Lossy::OptIn, 0.0, "Measured 16 GB PCIe x8 IQ3_S decode screen (union_cap=96): -11.2% throughput regression -> OptIn"},
           OptInCand{"s3_mass_k", "mass-k", "Per-row original-rank prefix reaching routed mass p, no renormalisation", true,
                     Lossy::OptIn, 0.0, "Measured 16 GB PCIe x8 IQ3_S decode screen (mass_k=0.92): -1.34% throughput regression -> OptIn"},
           OptInCand{"s3_route_tau", "route-tau", "Per-row routing gate weight threshold w_k < tau * sum(w) (top-1 preserved, no renormalisation)", true,
                     Lossy::OptIn, 0.0, "Dynamic routing gate threshold (--route-tau / VX_ROUTE_TAU) -> OptIn only (--opt-in route-tau)"},
           OptInCand{"s3_late_join", "late-join", "Deadline-bounded CPU-lane late join elision (s3:late=1)", false,
                     Lossy::OptIn, 0.0, "Deadline-bounded CPU-lane late join -> OptIn only (--opt-in late-join)"},
           OptInCand{"s3_tail_defer", "tail-defer", "Cross-layer deferred injection of tail-skipped experts (s3:tail_defer=1)", false,
                     Lossy::OptIn, 0.0, "Deferred tail expert injection -> OptIn only (--opt-in tail-defer)"},
           OptInCand{"s3_tier_window_tail", "tier-window-tail", "SSD-tier dynamic window tail elision (VX_S5_WINDOW_TAIL=1,7,8)", false,
                     Lossy::OptIn, 0.0, "SSD-tier dynamic window tail elision -> OptIn only (--opt-in tier-window-tail)"},
           OptInCand{"s3_tail_skip_aggr", "tail-skip-aggr", "Aggressive tail-rank elision below rank 7 (s3:tail_skip=1..6 / VX_S5_WINDOW_TAIL=2..6)", false,
                     Lossy::OptIn, 0.0, "Aggressive tail-rank < 7 elision -> OptIn only (--opt-in tail-skip-aggr)"}}) {
    Entry e;
    e.op = c.op; e.impl = "s3"; e.format = kAnyFormat;
    e.r_min = 1; e.r_max = 8; e.batch_invariant = c.invariant; e.bit_class = 0; e.model = small;
    e.default_mode_only = true;
    e.origin = Origin{c.rule, "", "", "MIT (VoltaXceed)", "rule, original implementation"};
    e.lossy = c.lossy; e.feature = c.feature;
    e.verdicts.push_back(Verdict{Precision::Lossy, 1, 8, c.kl, 0.0, false, c.note});
    reg.add(std::move(e));
  }
}

void apply_verdicts(Registry& reg, cpu::Isa isa) {
  // Reference checks: fp32-KV build, four standard check prompts teacher-forced against src/ref across CPU lane,
  // mixed, GPU pull, GPU fallback, in-place reads, and default scheduler at R buckets 1 / 2 / 4 / 8; greedy 32 x 4
  // equal with the track on and in reproducible mode; reproducible mode bitwise invariant over the R buckets.
  // Default mode is not bitwise invariant across R by design (the CPU / GPU path of a cell depends on timing and cache state).
  const Verdict v{Precision::Exact, 1, 8, kS3KlMean, kS3KlMax, true, kS3Source};
  const Verdict nl3_s3_v{
      Precision::Exact, 1, 8, 2.534e-4, 0.2426, true,
      "28-segment evaluation (28 segments, 6,392 positions vs Pure-S1 fp32-KV exact reference) S3 force=cpu FP32 AVX2 path: "
      "mean TF KL 2.534e-4, p99 3.939e-3, max 0.2426, argmax 6,390/6,392, flips 0.469/1k; "
      "4 standard prompts vs src/ref on s3_cpu_gu (KL <= 1.68e-12) and s3_fallback (KL <= 1.62e-12), greedy 32/32 x4",
      "28-segment evaluation (6,392 positions vs fp32-KV exact reference) + 4-prompt greedy 32 vs src/ref",
      3.939e-3, 0.469};
  const Verdict q8_s3_v{
      Precision::Exact, 1, 8, 5.045e-12, 2.113e-9, true,
      "28-segment evaluation (28 segments, 6,392 positions vs Pure-S1 fp32-KV exact reference) S3 force=cpu FP32 AVX2 path: "
      "mean TF KL 5.045e-12, p99 4.504e-11, max 2.113e-9, argmax 6,392/6,392, flips 0.000/1k; "
      "4 standard prompts greedy 32/32 x4 equal on s3_cpu_gu and s3_fallback",
      "28-segment evaluation (6,392 positions vs fp32-KV exact reference) + 4-prompt greedy 32",
      4.504e-11, 0.0};
  for (const char* op : {"s3_plan", "s3_pull", "s3_join", "s3_assemble", "s3_pred", "s3_split"}) reg.set_verdict(op, kAnyFormat, v);
  for (uint32_t t : {16u, 17u, 18u, 21u, 22u, 23u}) reg.set_verdict("s3_fallback", t, v);
  for (uint32_t t : {51u, 53u}) reg.set_verdict("s3_fallback", t, nl3_s3_v);
  reg.set_verdict("s3_fallback", 8u, q8_s3_v);
  const bool simd_verified = (isa == cpu::Isa::Avx2);
  if (!simd_verified) return;  // scalar, AVX-512, and NEON CPU paths stay Unverified until end-to-end 28-segment evaluation verification
  for (uint32_t t : {16u, 17u, 18u, 21u, 22u, 23u}) reg.set_verdict("s3_cpu_gu", t, v);
  for (uint32_t t : {51u, 53u}) reg.set_verdict("s3_cpu_gu", t, nl3_s3_v);
  reg.set_verdict("s3_cpu_gu", 8u, q8_s3_v);
  for (uint32_t t : {8u, 20u, 42u}) reg.set_verdict("s3_cpu_down", t, v);
  if (kS3R4Checked)
    for (uint32_t t : {18u, 21u, 22u}) reg.set_verdict("s3_cpu_gu_r4", t, v);
}

std::string check_selection(const Registry& reg, const CardKey& card, const Selection& sel, int max_rows, const std::vector<uint32_t>& gu,
                            const std::vector<uint32_t>& down, bool cpu_lane, bool r4) {
  if (max_rows > 64) return std::format("max_rows={} exceeds S3 kMaxRows=64", max_rows);
  // Mirror Engine::Impl::sel_rows() / reg.validate(..., min(rows_cap, kGemvRows)):
  // R > 8 windows up to S3 kMaxRows=64 dispatch via the R=8 registry bucket, and CPU items are capped at kItemRows=8.
  const int check_rows = std::min(max_rows, 8);
  std::string bad;
  std::set<uint32_t> gus(gu.begin(), gu.end()), dns(down.begin(), down.end());
  auto need = [&](const char* op, uint32_t fmt) {
    for (int r = 1; r <= check_rows; r *= 2)
      if (!reg.find(op, fmt, r, card, sel)) {
        bad += std::format("{}{} {} R={}", bad.empty() ? "" : ", ", op, fmt == kAnyFormat ? std::string("-") : std::string(ggml_type_name(fmt)), r);
        return;
      }
  };
  for (const char* op : {"s3_plan", "s3_pull", "s3_join", "s3_assemble", "s3_pred"}) need(op, kAnyFormat);
  if (cpu_lane) {
    for (uint32_t t : gus) {
      need("s3_cpu_gu", t);
      need("s3_fallback", t);
      if (r4 && cpu::r4_supported(t)) need("s3_cpu_gu_r4", t);
    }
    for (uint32_t t : dns) need("s3_cpu_down", t);
  }
  return bad;
}

}  // namespace vx::offload
