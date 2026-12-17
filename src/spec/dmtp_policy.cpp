#include "spec/dmtp_policy.h"

#include <algorithm>
#include <cerrno>
#include <cmath>
#include <cstdlib>
#include <limits>
#include <stdexcept>
#include <vector>

namespace vx::spec::dflash2 {

TapConfig resolve_tap_config_from_inputs(const TapConfigInputs& in) {
  TapConfig out;
  bool attn_mix = false;
  bool attn_mix_explicit = false;
  if (!in.env_tap_mode.empty()) {
    if (in.env_tap_mode == "attn_mix" || in.env_tap_mode == "mixed" || in.env_tap_mode == "1") {
      attn_mix = true;
      attn_mix_explicit = true;
    } else if (in.env_tap_mode == "hc4_mean" || in.env_tap_mode == "hc4" || in.env_tap_mode == "0") {
      attn_mix = false;
      attn_mix_explicit = true;
    } else {
      throw std::runtime_error("dflash2: unsupported VX_DFLASH2_TAP_MODE='" + in.env_tap_mode + "'");
    }
  }

  if (in.have_model_cfg && !attn_mix_explicit && in.cfg_has_tap_attn_mix) {
    attn_mix = in.cfg_tap_attn_mix;
    attn_mix_explicit = true;
  }
  if (!attn_mix_explicit && in.hidden_size == 2048) {
    attn_mix = true;
  }

  std::array<int, kNumTapLayers> layers = {5, 15, 25, 35, 45};
  if (!in.env_tap_layers.empty()) {
    std::vector<int> parsed;
    const char* p = in.env_tap_layers.c_str();
    while (*p) {
      while (*p == ' ' || *p == ',' || *p == ';') ++p;
      if (!*p) break;
      errno = 0;
      char* end = nullptr;
      const long long lv = std::strtoll(p, &end, 10);
      if (end == p || errno == ERANGE || lv < 0 || lv > std::numeric_limits<int>::max() ||
          (*end != '\0' && *end != ',' && *end != ' ' && *end != ';')) {
        throw std::runtime_error("dflash2: malformed or out-of-range VX_DFLASH2_TAP_LAYERS='" + in.env_tap_layers + "'");
      }
      parsed.push_back(static_cast<int>(lv));
      p = end;
    }
    if (parsed.size() != kNumTapLayers) {
      throw std::runtime_error("dflash2: VX_DFLASH2_TAP_LAYERS must contain exactly 5 layer indices");
    }
    for (int i = 0; i < kNumTapLayers; ++i) layers[static_cast<size_t>(i)] = parsed[static_cast<size_t>(i)];
  } else if (in.have_model_cfg) {
    layers = in.cfg_tap_layers;
    if (attn_mix) {
      for (int i = 0; i < kNumTapLayers; ++i) {
        if (layers[static_cast<size_t>(i)] < 0 ||
            layers[static_cast<size_t>(i)] >= std::numeric_limits<int>::max()) {
          throw std::runtime_error("dflash2: tap layer index overflow when applying attn_mix offset");
        }
        layers[static_cast<size_t>(i)] += 1;
      }
    }
  } else if (in.hidden_size == 2048) {
    layers = attn_mix ? std::array<int, kNumTapLayers>{20, 24, 28, 32, 36}
                      : std::array<int, kNumTapLayers>{19, 23, 27, 31, 35};
  }

  if (in.target_body_layers > 0) {
    for (int i = 0; i < kNumTapLayers; ++i) {
      const int l = layers[static_cast<size_t>(i)];
      if (l < 0 || l >= in.target_body_layers) {
        throw std::runtime_error("dflash2: tap layer " + std::to_string(l) +
                                 " out of range [0, " + std::to_string(in.target_body_layers) +
                                 ") for target model body layers (tap_mode=" + (attn_mix ? "attn_mix" : "hc4_mean") + ")");
      }
      if (i > 0 && l <= layers[static_cast<size_t>(i - 1)]) {
        throw std::runtime_error("dflash2: tap layers must be unique and strictly ascending (got " +
                                 std::to_string(layers[static_cast<size_t>(i - 1)]) + " then " +
                                 std::to_string(l) + ")");
      }
    }
  }

  out.layers = layers;
  out.attn_mix = attn_mix;
  return out;
}

namespace {
inline float clamp_prob(float p) {
  return std::isfinite(p) ? std::clamp(p, 1e-6f, 1.0f) : 1e-6f;
}
inline float clamp_ms(float v, float fallback) {
  return std::isfinite(v) ? std::clamp(v, 0.25f, 1e4f) : fallback;
}
inline float clamp_gamma(float g) {
  return std::isfinite(g) ? std::clamp(g, 0.05f, 10.0f) : 1.0f;
}
inline double interp_knots_ms(double r2, double r3, double r4, double r8, double r12, double r16, bool b12_on, int rows) {
  const int r = std::max(1, rows);
  const double y2 = r2;
  const double y1 = std::max(0.25, 0.65 * y2);
  const double y3 = (r3 > 0.0) ? r3 : (0.5 * (y2 + r4));
  const double y4 = r4;
  const double y8 = r8;
  const double y12 = (b12_on && r12 > 0.0) ? r12 : (0.5 * (y8 + r16));
  const double y16 = r16;
  if (r <= 1) return y1;
  if (r == 2) return y2;
  if (r == 3) return y3;
  if (r == 4) return y4;
  if (r <= 8) return y4 + (y8 - y4) * static_cast<double>(r - 4) / 4.0;
  if (r <= 12) return y8 + (y12 - y8) * static_cast<double>(r - 8) / 4.0;
  if (r <= 16) return y12 + (y16 - y12) * static_cast<double>(r - 12) / 4.0;
  const double slope = std::max(0.05, (y16 - y12) / 4.0);
  return y16 + slope * static_cast<double>(r - 16);
}

inline double bucket_rows_ms(const DmtpBucketCostParams& p, int rows) {
  const int r = std::max(0, rows);
  if (p.offload_mode) {
    return interp_knots_ms(static_cast<double>(p.r2_ms), static_cast<double>(p.r3_ms),
                           static_cast<double>(p.r4_ms), static_cast<double>(p.r8_ms),
                           static_cast<double>(p.r12_ms), static_cast<double>(p.r16_ms),
                           p.b12_on, r);
  }
  const double base =
      (r <= 2) ? static_cast<double>(p.r2_ms)
               : ((r == 3 && p.r3_ms > 0.0f)
                      ? static_cast<double>(p.r3_ms)
                      : ((r <= 4) ? static_cast<double>(p.r4_ms)
                                  : ((r <= 8) ? static_cast<double>(p.r8_ms)
                                              : ((p.b12_on && r <= 12 && p.r12_ms > 0.0f)
                                                     ? static_cast<double>(p.r12_ms)
                                                     : static_cast<double>(p.r16_ms)))));
  return base + 0.04 * static_cast<double>(r);
}
}  // namespace

double eval_bucket_cost_ms(const DmtpBucketCostParams& p, int rows) {
  return bucket_rows_ms(p, rows);
}

void DmtpBucketEwma::init(float r2, float r3, float r4, float r8, float r16,
                          bool lock2, bool lock3, bool lock4, bool lock8, bool lock16,
                          float r12, bool lock12) {
  r_ms[0] = clamp_ms(r2, 6.40f);
  r_ms[1] = clamp_ms(r3, 6.75f);
  r_ms[2] = clamp_ms(r4, 7.10f);
  r_ms[3] = clamp_ms(r8, 9.30f);
  const float r16_c = clamp_ms(r16, 13.50f);
  const float r12_def = 0.5f * (r_ms[3] + r16_c);
  r_ms[4] = (r12 > 0.0f && std::isfinite(r12)) ? clamp_ms(r12, r12_def) : r12_def;
  r_ms[5] = r16_c;
  for (int i = 0; i < kNumBuckets; ++i) {
    prior_ms[i] = r_ms[i];
    first_obs[i] = 0.0f;
    count[i] = 0;
  }
  env_locked[0] = lock2;
  env_locked[1] = lock3;
  env_locked[2] = lock4;
  env_locked[3] = lock8;
  env_locked[4] = lock12;
  env_locked[5] = lock16;
  offload_mode = false;
  offload_cov = 1.0;
}

void DmtpBucketEwma::configure_offload(double exp_cov, bool force_enable, bool force_disable) {
  const double cov = std::isfinite(exp_cov) ? std::clamp(exp_cov, 0.0, 1.0) : 1.0;
  offload_cov = cov;
  const bool enable = !force_disable && (force_enable || cov < 0.85);
  offload_mode = enable;
  if (!enable) return;
  // Blend all-VRAM flat bucket prior toward calibrated S3 PCIe+CPU-lane MoE offload curve.
  // With hybrid CPU AVX2 lane + tail_skip absorbing a large share of misses, real R=16/R=4 ratio
  // is ~2.3-2.5x (not 4-5x), so overly steep priors would prematurely truncate structured chains.
  const double f_miss = std::clamp(1.0 - cov, 0.15, 1.0);
  const float off_ref[kNumBuckets] = {16.0f, 18.5f, 21.0f, 31.0f, 41.0f, 50.0f};
  for (int i = 0; i < kNumBuckets; ++i) {
    if (env_locked[i]) continue;
    const float blended = static_cast<float>((1.0 - f_miss) * static_cast<double>(prior_ms[i]) +
                                             f_miss * static_cast<double>(off_ref[i]));
    prior_ms[i] = std::max(prior_ms[i], blended);
    if (count[i] == 0) {
      r_ms[i] = prior_ms[i];
    }
  }
}

void DmtpBucketEwma::observe(int r_bucket, double verify_ms, int live_rows) {
  if (r_bucket < 2 || !std::isfinite(verify_ms) || verify_ms < 0.25 || verify_ms > 2000.0) return;
  int idx = bucket_index(r_bucket);
  float x = static_cast<float>(verify_ms);
  if (offload_mode && live_rows >= 2) {
    idx = bucket_index_offload(live_rows);
    // Normalize partial-bucket live rows (e.g., live_rows=5 mapped to R=4 knot) onto the knot's canonical row count.
    const double p_live = interp_knots_ms(prior_ms[0], prior_ms[1], prior_ms[2], prior_ms[3], prior_ms[4], prior_ms[5], true, live_rows);
    if (p_live > 0.25) {
      x = static_cast<float>(verify_ms * (static_cast<double>(prior_ms[idx]) / p_live));
    }
  }
  if (env_locked[idx]) return;
  const uint32_t n = count[idx];
  if (!offload_mode) {
    // All-VRAM / high-residency fast GPU path (exact v0.3.2 smooth spike-winsorized EWMA):
    // avoids 2-sample hard snapping and unobserved-bucket rescaling so cold warmup/capture spikes
    // or a single R=4/R=8 sample cannot distort the R=4..16 bucket cost ratios on RTX 3090 / A100.
    float x_eff = x;
    float a = (n == 0) ? 0.20f : ((n < 4) ? 0.15f : alpha);
    if (n < 2 && x > 1.75f * r_ms[idx]) {
      x_eff = 1.35f * r_ms[idx];
      a = alpha;
    } else if (n >= 2 && x > 2.5f * r_ms[idx]) {
      x_eff = 2.0f * r_ms[idx];
      a = alpha;
    }
    r_ms[idx] = (1.0f - a) * r_ms[idx] + a * x_eff;
    count[idx] = n + 1;
    if (idx != 4 && count[4] == 0 && !env_locked[4] && (idx == 3 || idx == 5)) {
      r_ms[4] = 0.5f * (r_ms[3] + r_ms[5]);
    }
    return;
  }

  if (n == 0) {
    first_obs[idx] = x;
    float x_eff = x;
    float a = 0.20f;
    if (x > 1.75f * r_ms[idx]) {
      x_eff = 1.35f * r_ms[idx];
      a = alpha;
    }
    r_ms[idx] = (1.0f - a) * r_ms[idx] + a * x_eff;
    count[idx] = 1;
  } else if (n == 1) {
    // Two-sample confirmation for S3 offload: min(first_obs, x) rejects 1-shot capture spikes while
    // snapping immediately to genuine offload latencies (30-200 ms) in 2 rounds instead of 30+ rounds.
    const float anchor = std::min(first_obs[idx], x);
    r_ms[idx] = 0.25f * r_ms[idx] + 0.75f * anchor;
    count[idx] = 2;
  } else {
    float x_eff = x;
    float a = (n < 6) ? 0.22f : 0.14f;
    if (x > 3.0f * r_ms[idx]) {
      x_eff = 2.0f * r_ms[idx];
      a = alpha;
    }
    r_ms[idx] = (1.0f - a) * r_ms[idx] + a * x_eff;
    count[idx] = n + 1;
  }

  // Proportionally rescale unobserved buckets from confirmed buckets under S3 offload so fill_params() never
  // flat-clamps an unobserved R=8/R=16 down to an observed R=4 (which tricks the optimizer into always picking R=16).
  double ratio_sum = 0.0;
  int ratio_cnt = 0;
  for (int i = 0; i < kNumBuckets; ++i) {
    if (count[i] >= 2 && prior_ms[i] > 0.25f) {
      ratio_sum += static_cast<double>(r_ms[i]) / static_cast<double>(prior_ms[i]);
      ++ratio_cnt;
    }
  }
  if (ratio_cnt > 0) {
    const double scale = std::clamp(ratio_sum / static_cast<double>(ratio_cnt), 0.25, 25.0);
    for (int j = 0; j < kNumBuckets; ++j) {
      if (count[j] == 0 && !env_locked[j]) {
        r_ms[j] = static_cast<float>(std::clamp(static_cast<double>(prior_ms[j]) * scale, 0.25, 2000.0));
      }
    }
  } else if (idx != 4 && count[4] == 0 && !env_locked[4] && (idx == 3 || idx == 5)) {
    r_ms[4] = 0.5f * (r_ms[3] + r_ms[5]);
  }
}

void DmtpBucketEwma::fill_params(DmtpBucketCostParams& p) const {
  float m[kNumBuckets];
  for (int i = 0; i < kNumBuckets; ++i) m[i] = r_ms[i];
  // Enforce gentle monotonicity so unobserved/noisy buckets never invert the optimizer.
  for (int i = 1; i < kNumBuckets; ++i) {
    if (m[i] < m[i - 1]) m[i] = m[i - 1];
  }
  p.offload_mode = offload_mode;
  p.r2_ms = m[0];
  p.r3_ms = m[1];
  p.r4_ms = m[2];
  p.r8_ms = m[3];
  p.r12_ms = m[4];
  p.r16_ms = m[5];
}

double DmtpBucketEwma::estimate_rows_ms(int rows) const {
  DmtpBucketCostParams p;
  fill_params(p);
  return bucket_rows_ms(p, rows);
}

int choose_dmtp_ext_len(const DmtpBucketCostParams& p,
                        float t1_prob,
                        const int32_t* raw_toks,
                        const float* raw_probs,
                        int lim,
                        int32_t eos_token) {
  if (lim <= 0 || !raw_toks || !raw_probs) return 0;
  if (p.dmtp_full) {
    int n_ext = 0;
    for (int k = 0; k < lim; ++k) {
      ++n_ext;
      if (eos_token >= 0 && raw_toks[k] == eos_token) break;
    }
    return n_ext;
  }
  if (p.cutoff_mode == 2) {
    auto target_ms_est = [&](int rows) -> double {
      if (p.dmtp_bucket_cost) return bucket_rows_ms(p, rows);
      if (p.legacy_cost) {
        if (rows <= 4) return 8.20 + 0.90 * rows;
        if (rows <= 8) return 12.20 + 0.52 * rows;
        return 16.50 + 0.42 * rows;
      }
      return static_cast<double>(p.t0_ms) + static_cast<double>(p.trow_ms) * static_cast<double>(rows);
    };
    const double dms_est = std::max(0.0, p.draft_wait_ms);
    const double g = static_cast<double>(clamp_gamma(p.gamma));
    double pq = static_cast<double>(clamp_prob(t1_prob));
    double e_tau = 1.0 + std::pow(pq, g);
    double best_score = e_tau / (target_ms_est(2) + dms_est + 0.30);
    int best_k = 0;
    for (int k = 1; k <= lim; ++k) {
      pq *= static_cast<double>(clamp_prob(raw_probs[k - 1]));
      e_tau += std::pow(pq, g);
      const double score = e_tau / (target_ms_est(k + 2) + dms_est + 0.30);
      if (score > best_score) {
        best_score = score;
        best_k = k;
      }
      if (eos_token >= 0 && raw_toks[k - 1] == eos_token) break;
    }
    return best_k;
  }
  int n_ext = 0;
  float pq = clamp_prob(t1_prob);
  for (int k = 0; k < lim; ++k) {
    pq *= clamp_prob(raw_probs[k]);
    if (pq < p.cutoff) break;
    ++n_ext;
    if (eos_token >= 0 && raw_toks[k] == eos_token) break;
  }
  return n_ext;
}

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
    int32_t eos_token) {
  std::vector<DmtpFreeSlotBranch> out;
  if (!ext_toks || !ext_probs || !alt_toks || !alt_probs || n_ext <= 0 || max_branches <= 0) return out;
  const int used_rows = 2 + n_ext;  // root + T1 + n_ext chain nodes
  const int free_slots = std::min(verify_bucket_rows - used_rows, max_branches);
  if (free_slots <= 0) return out;

  const double g = static_cast<double>(clamp_gamma(gamma));
  std::vector<DmtpFreeSlotBranch> cands;
  cands.reserve(static_cast<size_t>(n_ext));
  double reach_p = static_cast<double>(clamp_prob(t1_prob));
  for (int k = 0; k < n_ext; ++k) {
    const int32_t alt_t = alt_toks[k];
    const float alt_p = alt_probs[k];
    if (alt_t >= 0 && alt_t != ext_toks[k] && alt_p > 0.0f && std::isfinite(alt_p)) {
      const double pq = reach_p * static_cast<double>(clamp_prob(alt_p));
      const double ev = std::pow(pq, g);
      if (ev >= static_cast<double>(min_branch_ev)) {
        DmtpFreeSlotBranch br;
        br.chain_ext_idx = k;
        br.token = alt_t;
        br.path_q = static_cast<float>(pq);
        br.ev = static_cast<float>(ev);
        cands.push_back(br);
      }
    }
    if (eos_token >= 0 && ext_toks[k] == eos_token) break;
    reach_p *= static_cast<double>(clamp_prob(ext_probs[k]));
  }
  if (cands.empty()) return out;
  std::stable_sort(cands.begin(), cands.end(), [](const DmtpFreeSlotBranch& a, const DmtpFreeSlotBranch& b) {
    return a.ev > b.ev;
  });
  const int take = std::min(free_slots, static_cast<int>(cands.size()));
  out.assign(cands.begin(), cands.begin() + take);
  // Sort by ascending chain_ext_idx for deterministic DFS tree layout.
  std::sort(out.begin(), out.end(), [](const DmtpFreeSlotBranch& a, const DmtpFreeSlotBranch& b) {
    return a.chain_ext_idx < b.chain_ext_idx;
  });
  return out;
}

std::vector<int> choose_dmtp_batch_ext_lens(
    const std::vector<DmtpBatchItemPolicy>& items,
    const DmtpBucketEwma& batch_ewma,
    int max_total_rows,
    double draft_exec_ms,
    bool dmtp_full,
    int cutoff_mode,
    float cutoff) {
  const size_t n = items.size();
  std::vector<int> chosen(n, 0);
  if (n == 0) return chosen;
  const int base_rows = static_cast<int>(2 * n);  // root + T1 per request
  const int total_ext_cap = std::max(0, max_total_rows - base_rows);

  if (dmtp_full) {
    int rem = total_ext_cap;
    for (size_t b = 0; b < n && rem > 0; ++b) {
      const auto& it = items[b];
      if (!it.raw_toks || it.lim <= 0) continue;
      int take = 0;
      for (int k = 0; k < it.lim && rem > 0; ++k) {
        ++take;
        --rem;
        if (it.eos_token >= 0 && it.raw_toks[k] == it.eos_token) break;
      }
      chosen[b] = take;
    }
    return chosen;
  }

  if (cutoff_mode != 2) {
    int rem = total_ext_cap;
    for (size_t b = 0; b < n && rem > 0; ++b) {
      const auto& it = items[b];
      if (!it.raw_toks || !it.raw_probs || it.lim <= 0) continue;
      int take = 0;
      float pq = clamp_prob(it.t1_prob);
      for (int k = 0; k < it.lim && rem > 0; ++k) {
        pq *= clamp_prob(it.raw_probs[k]);
        if (pq < cutoff) break;
        ++take;
        --rem;
        if (it.eos_token >= 0 && it.raw_toks[k] == it.eos_token) break;
      }
      chosen[b] = take;
    }
    return chosen;
  }

  // Precompute per-request strictly non-increasing marginal EV gains for each extension step k = 1..lim.
  std::vector<std::vector<double>> gains(n);
  double base_e_tau = 0.0;
  int max_possible_ext = 0;
  for (size_t b = 0; b < n; ++b) {
    const auto& it = items[b];
    const double g = static_cast<double>(clamp_gamma(it.gamma));
    double pq = static_cast<double>(clamp_prob(it.t1_prob));
    base_e_tau += 1.0 + std::pow(pq, g);
    if (!it.raw_toks || !it.raw_probs || it.lim <= 0) continue;
    gains[b].reserve(static_cast<size_t>(it.lim));
    for (int k = 0; k < it.lim; ++k) {
      pq *= static_cast<double>(clamp_prob(it.raw_probs[k]));
      gains[b].push_back(std::pow(pq, g));
      if (it.eos_token >= 0 && it.raw_toks[k] == it.eos_token) break;
    }
    max_possible_ext += static_cast<int>(gains[b].size());
  }

  const int max_ext = std::min(total_ext_cap, max_possible_ext);
  // Build the unique globally optimal greedy allocation path for total_ext = 0 .. max_ext.
  // Because gains[b][k] is non-increasing in k, picking the highest remaining gain at every step
  // yields the exact maximum total expected tokens for every total row count R = base_rows + e!
  std::vector<int> cur_len(n, 0);
  double cur_e_tau = base_e_tau;
  const double dms = std::max(0.0, draft_exec_ms);
  double best_score = cur_e_tau / (batch_ewma.estimate_rows_ms(base_rows) + dms + 0.15);
  std::vector<int> best_len = cur_len;

  for (int e = 1; e <= max_ext; ++e) {
    int best_b = -1;
    double best_gain = -1.0;
    for (size_t b = 0; b < n; ++b) {
      const int k = cur_len[b];
      if (k < static_cast<int>(gains[b].size())) {
        const double gn = gains[b][static_cast<size_t>(k)];
        if (gn > best_gain) {
          best_gain = gn;
          best_b = static_cast<int>(b);
        }
      }
    }
    if (best_b < 0) break;
    cur_len[static_cast<size_t>(best_b)] += 1;
    cur_e_tau += best_gain;
    const int tot_rows = base_rows + e;
    const double score = cur_e_tau / (batch_ewma.estimate_rows_ms(tot_rows) + dms + 0.15);
    if (score > best_score) {
      best_score = score;
      best_len = cur_len;
    }
  }
  return best_len;
}

}  // namespace vx::spec::dflash2
