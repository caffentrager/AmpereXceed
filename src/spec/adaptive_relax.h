#pragma once
// Adaptive Variable Relaxed Acceptance (VX_ADAPTIVE_RELAX=1):
// Dynamically adapts the per-window relaxed acceptance threshold `eff_relax_r` for unshaped greedy speculative
// decoding based on each request's observed strict-exact acceptance fraction (`exact_ratio_ema`) and true
// post-relax downstream collapse rate (`post_relax_collapse_ema`).
//
// Invariants:
//   - Only active when `base_r > 0.f` AND `VX_ADAPTIVE_RELAX != 0` (default "1"). Never called/active under
//     --no-relax, --mode exact/lossless/reproducible, temperature > 0, or active grammar.
//   - `effective_relax_r(base_r)` ALWAYS returns either `0.0f` (strict exact bypass: 0 us l3 walk overhead and
//     zero DepthRule over-inflation) or a value in `[base_r, max(base_r, 0.70f)]` — NEVER looser than `base_r`.
#include <algorithm>
#include <cstdlib>

namespace vx::spec {

inline bool env_adaptive_relax_enabled() noexcept {
  static const bool on = [] {
    const char* s = std::getenv("VX_ADAPTIVE_RELAX");
    return !s || !*s || std::atoi(s) != 0;
  }();
  return on;
}

struct AdaptiveRelaxState {
  static constexpr int kWarmupWindows = 2;
  static constexpr int kProbePeriod = 8;
  static constexpr float kHighExactBypass = 0.76f;
  static constexpr float kModExactLo = 0.68f;
  static constexpr int kMinCollapseSamples = 4;
  static constexpr float kCollapseTighten = 0.68f;
  static constexpr float kCollapseBypass = 0.85f;
  static constexpr float kMaxEffectiveR = 0.70f;

  int windows = 0;
  int bypass_streak = 0;
  int post_relax_samples = 0;
  bool prev_window_had_relax = false;
  float exact_ratio_ema = 0.50f;
  float post_relax_collapse_ema = 0.0f;

  void reset() noexcept { *this = AdaptiveRelaxState{}; }

  float effective_relax_r(float base_r, bool enabled = env_adaptive_relax_enabled()) const noexcept {
    if (!(base_r > 0.0f)) return 0.0f;
    if (!enabled) return base_r;
    const float lo = base_r;
    const float cap = std::max(lo, kMaxEffectiveR);

    // Warmup: keep user's base threshold for the first 2 windows so EMA has signal.
    if (windows < kWarmupWindows) return lo;

    // Periodic probe: after 8 consecutive bypass windows, probe 1 window at base_r so domain shifts
    // (e.g., structured/code -> prose/JSON) re-engage immediately.
    if (bypass_streak >= kProbePeriod) return lo;

    // High exact-hit bypass: drafter already matches exact argmax on >= 76% of drafted tokens.
    if (exact_ratio_ema >= kHighExactBypass) return 0.0f;

    // Downstream drift backoff: only triggers when windows immediately following relaxed acceptances
    // repeatedly collapse to 0 accepted draft tokens (true off-policy trajectory drift), without
    // penalizing healthy prose rescues where relaxed acceptance lifts E[tau] on short chains.
    float drift_r = lo;
    if (post_relax_samples >= kMinCollapseSamples && post_relax_collapse_ema >= kCollapseTighten) {
      if (post_relax_collapse_ema >= kCollapseBypass) return 0.0f;
      const float d_frac = std::clamp(
          (post_relax_collapse_ema - kCollapseTighten) / (kCollapseBypass - kCollapseTighten), 0.0f, 1.0f);
      const float d_hi = std::clamp(std::max(lo, std::min(0.65f, lo * 1.6f)), lo, cap);
      drift_r = std::clamp(lo + d_frac * (d_hi - lo), lo, cap);
    }

    // Moderate exact-hit tightening: linearly tighten base_r toward min(0.60, base_r + 0.25) over [0.68, 0.76).
    float mod_r = lo;
    if (exact_ratio_ema >= kModExactLo) {
      const float m_frac =
          std::clamp((exact_ratio_ema - kModExactLo) / (kHighExactBypass - kModExactLo), 0.0f, 1.0f);
      const float m_hi = std::clamp(std::max(lo, std::min(0.60f, lo + 0.25f)), lo, cap);
      mod_r = std::clamp(lo + m_frac * (m_hi - lo), lo, cap);
    }

    // Low exact-hit with healthy downstream acceptance retains full base_r; never looser than lo or above cap.
    return std::clamp(std::max(drift_r, mod_r), lo, cap);
  }

  void observe(int drafted, int accepted, int relaxed, float eff_relax_r) noexcept {
    if (drafted <= 0) return;
    const int acc = std::clamp(accepted, 0, drafted);
    const int rel = std::clamp(relaxed, 0, acc);
    const int exact_matches = std::max(0, acc - rel);
    const float exact_ratio = static_cast<float>(exact_matches) / static_cast<float>(drafted);

    if (prev_window_had_relax) {
      const float collapsed = (acc == 0) ? 1.0f : 0.0f;
      if (post_relax_samples == 0) {
        post_relax_collapse_ema = collapsed;
      } else {
        post_relax_collapse_ema = 0.65f * post_relax_collapse_ema + 0.35f * collapsed;
      }
      ++post_relax_samples;
    }

    if (windows == 0) {
      exact_ratio_ema = exact_ratio;
    } else {
      exact_ratio_ema = 0.70f * exact_ratio_ema + 0.30f * exact_ratio;
    }

    if (!(eff_relax_r > 0.0f)) {
      ++bypass_streak;
    } else {
      bypass_streak = 0;
    }

    prev_window_had_relax = (eff_relax_r > 0.0f && rel > 0);
    ++windows;
  }
};

}  // namespace vx::spec
