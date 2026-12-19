#include "spec/sampler.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <format>
#include <limits>
#include <numeric>

#include "core/error.h"

namespace vx::spec {

std::string SamplerConfig::describe() const {
  std::string s = greedy() ? std::string("greedy") : std::format("T={:g}", temperature);
  if (!greedy() && top_k > 0) s += std::format(" top_k={}", top_k);  // truncation does not change a greedy pick
  if (!greedy() && top_p < 1.f) s += std::format(" top_p={:g}", top_p);
  if (!greedy() && min_p > 0.f) s += std::format(" min_p={:g}", min_p);
  if (!greedy() && top_nsigma > 0.f) s += std::format(" top_nsigma={:g}", top_nsigma);
  if (!greedy() && xtc_probability > 0.f) s += std::format(" xtc(p={:g},t={:g})", xtc_probability, xtc_threshold);
  if (repeat_penalty != 1.f || presence_penalty != 0.f || frequency_penalty != 0.f)
    s += std::format(" pen(r={:g},p={:g},f={:g},n={})", repeat_penalty, presence_penalty, frequency_penalty, penalty_last_n);
  if (dry_multiplier > 0.f) s += std::format(" dry(m={:g},b={:g},len={})", dry_multiplier, dry_base, dry_allowed_length);
  if (!logit_bias.empty()) s += std::format(" logit_bias({})", logit_bias.size());
  if (grammar) s += " grammar";
  if (relaxed()) {
    const float eff_prose = (relax_r_prose >= 0.f) ? relax_r_prose : relax_r;
    if (relax_domain && prose) {
      s += std::format(" relax(domain:prose={:g},struct={:g},code={:g},json/think=0)",
                       eff_prose,
                       relax_r > 0.f ? std::min(relax_r, 0.25f) : 0.f,
                       relax_r > 0.f ? std::max(relax_r, 0.45f) : 0.f);
    } else {
      s += prose ? std::format(" relax(R={:g},prose R={:g})", relax_r, eff_prose) : std::format(" relax(R={:g})", relax_r);
    }
  }
  s += std::format(" seed={}", seed);
  return s;
}

double Dist::prob(int32_t t) const {
  const auto it = std::lower_bound(tok.begin(), tok.end(), t);
  return (it != tok.end() && *it == t) ? p[static_cast<size_t>(it - tok.begin())] : 0.0;
}

int32_t Dist::argmax() const {
  int32_t best = -1;
  double bp = -1.0;
  for (size_t i = 0; i < tok.size(); ++i)
    if (p[i] > bp) bp = p[i], best = tok[i];  // ascending ids: the first maximum is the lower id
  return best;
}

SamplerState SamplerState::committed() const {
  SamplerState s;
  if (base->size() == nbase) {  // nobody committed past us: append in place
    s.base = base;
  } else {
    s.base = std::make_shared<std::vector<int32_t>>(base->begin(), base->begin() + static_cast<std::ptrdiff_t>(nbase));
  }
  s.base->insert(s.base->end(), tail.begin(), tail.end());
  s.nbase = s.base->size();
  s.grammar_state = grammar_state;
  return s;
}

namespace {

// DRY: for each candidate token t, the longest n such that the last n history tokens also occur earlier followed by t
// (appending t would repeat a sequence of n + 1). Z-function on the reversed window; breaker tokens never match, so a
// repeat cannot span one. Penalty multiplier * base^(n - allowed) for n >= allowed (llama.cpp semantics, single-token
// breakers).
void apply_dry(std::vector<float>& z, const SamplerConfig& cfg, const SamplerState& st) {
  const int64_t L = static_cast<int64_t>(st.size());
  const int64_t W = cfg.dry_last_n < 0 ? L : std::min<int64_t>(L, cfg.dry_last_n);
  if (W < 2) return;
  std::vector<int64_t> r(static_cast<size_t>(W));  // reversed window, breakers as unique negative symbols
  for (int64_t i = 0; i < W; ++i) {
    const int32_t t = st.at(static_cast<size_t>(L - 1 - i));
    const bool brk = std::find(cfg.dry_breakers.begin(), cfg.dry_breakers.end(), t) != cfg.dry_breakers.end();
    r[static_cast<size_t>(i)] = brk ? -1 - i : t;
  }
  std::vector<int64_t> zf(static_cast<size_t>(W), 0);
  for (int64_t i = 1, l = 0, rr = 0; i < W; ++i) {
    int64_t k = 0;
    if (i < rr) k = std::min(rr - i, zf[static_cast<size_t>(i - l)]);
    while (i + k < W && r[static_cast<size_t>(k)] == r[static_cast<size_t>(i + k)] && r[static_cast<size_t>(k)] >= 0) ++k;
    zf[static_cast<size_t>(i)] = k;
    if (i + k > rr) l = i, rr = i + k;
  }
  // a match of length m at shift k: history ending at L-1-k equals the suffix; the token after it is h[L-k]
  std::vector<std::pair<int32_t, int64_t>> best;  // (token, longest n)
  for (int64_t k = 1; k < W; ++k) {
    const int64_t m = zf[static_cast<size_t>(k)];
    if (m < cfg.dry_allowed_length) continue;
    const int32_t t = st.at(static_cast<size_t>(L - k));
    auto it = std::find_if(best.begin(), best.end(), [&](const auto& e) { return e.first == t; });
    if (it == best.end()) best.push_back({t, m});
    else it->second = std::max(it->second, m);
  }
  for (const auto& [t, n] : best) {
    if (t >= 0 && t < static_cast<int32_t>(z.size()) && std::isfinite(z[static_cast<size_t>(t)])) {
      const float exp_arg = static_cast<float>(std::min<int64_t>(n - cfg.dry_allowed_length, 64));
      const float p = cfg.dry_multiplier * std::pow(cfg.dry_base, exp_arg);
      if (std::isfinite(p)) z[static_cast<size_t>(t)] -= p;
      else z[static_cast<size_t>(t)] = -1e30f;
    }
  }
}

// XTC (Exclude Top Choices): exact closed-form marginal distribution
// P_final = (1 - p_xtc) * P + p_xtc * P_excluded, preserving 100% lossless speculative rejection sampling.
void apply_xtc(Dist& d, const SamplerConfig& cfg) {
  if (cfg.xtc_probability <= 0.f || d.tok.size() < 2) return;
  std::vector<size_t> above;
  above.reserve(d.tok.size());
  for (size_t i = 0; i < d.tok.size(); ++i) {
    if (d.p[i] >= static_cast<double>(cfg.xtc_threshold)) above.push_back(i);
  }
  if (above.size() < 2) return;
  size_t keep_idx = above[0];
  for (size_t k = 1; k < above.size(); ++k) {
    const size_t idx = above[k];
    if (d.p[idx] < d.p[keep_idx] || (d.p[idx] == d.p[keep_idx] && d.tok[idx] > d.tok[keep_idx])) {
      keep_idx = idx;
    }
  }
  std::vector<uint8_t> excl(d.tok.size(), 0);
  for (size_t idx : above) {
    if (idx != keep_idx) excl[idx] = 1;
  }
  double rem_sum = 0.0;
  for (size_t i = 0; i < d.tok.size(); ++i) {
    if (!excl[i]) rem_sum += d.p[i];
  }
  if (!(rem_sum > 0.0)) return;
  const double px = static_cast<double>(cfg.xtc_probability);
  Dist mixed;
  mixed.tok.reserve(d.tok.size());
  mixed.p.reserve(d.tok.size());
  double total = 0.0;
  for (size_t i = 0; i < d.tok.size(); ++i) {
    const double p_ex = excl[i] ? 0.0 : (d.p[i] / rem_sum);
    const double pm = (1.0 - px) * d.p[i] + px * p_ex;
    if (pm > 0.0) {
      mixed.tok.push_back(d.tok[i]);
      mixed.p.push_back(pm);
      total += pm;
    }
  }
  if (total > 0.0) {
    for (double& pv : mixed.p) pv /= total;
    d = std::move(mixed);
  }
}

}  // namespace

void apply_mask_and_penalties(std::vector<float>& z, const SamplerConfig& cfg, const SamplerState& st) {
  const int32_t n = static_cast<int32_t>(z.size());
  constexpr float kNeg = -std::numeric_limits<float>::infinity();
  if (cfg.grammar) {
    std::vector<uint8_t> ok;
    cfg.grammar->allowed(st.grammar_state, ok);
    const int32_t m_sz = static_cast<int32_t>(ok.size());
    bool padded_tail_masked = (m_sz > 0 && m_sz < n);
    if (padded_tail_masked) {
      for (int32_t t = m_sz; t < n; ++t) {
        if (std::isfinite(z[static_cast<size_t>(t)])) {
          padded_tail_masked = false;
          break;
        }
      }
    }
    if (m_sz != n && !padded_tail_masked)
      fail_request(-1, "sampler: grammar mask has {} entries, vocabulary {}", ok.size(), n);
    // Grammar mask exhaustion guard (adapted from BASALT src/AirLLM/guard.cpp & GeulPUv2 commit 9680de93, MIT):
    // if the grammar masks out every finite token in `z`, fall back to the unmasked logits for this step instead of
    // crashing the server replica (when VX_STRICT_GRAMMAR_MASK=0; strict=1 by default).
    bool any_before = false, any_after = false;
    for (int32_t t = 0; t < m_sz; ++t) {
      if (std::isfinite(z[static_cast<size_t>(t)])) {
        any_before = true;
        if (ok[static_cast<size_t>(t)]) any_after = true;
      }
    }
    static const bool strict_grammar = [] {
      const char* s = std::getenv("VX_STRICT_GRAMMAR_MASK");
      return !s || !*s || std::atoi(s) != 0;
    }();
    if (!any_before || any_after || strict_grammar || cfg.strict_grammar_on_premasked) {
      for (int32_t t = 0; t < m_sz; ++t)
        if (!ok[static_cast<size_t>(t)]) z[static_cast<size_t>(t)] = kNeg;
      for (int32_t t = m_sz; t < n; ++t) z[static_cast<size_t>(t)] = kNeg;
    } else {
      std::fprintf(stderr, "vx: warning: grammar mask rejected all finite tokens at history len %zu; falling back to unmasked logits for this step\n",
                   st.size());
    }
  }
  const bool pen = cfg.penalty_last_n != 0 &&
                   (cfg.repeat_penalty != 1.f || cfg.presence_penalty != 0.f || cfg.frequency_penalty != 0.f);
  if (pen) {
    const size_t L = st.size();
    const size_t W = cfg.penalty_last_n < 0 ? L : std::min<size_t>(L, static_cast<size_t>(cfg.penalty_last_n));
    std::vector<std::pair<int32_t, int32_t>> cnt;  // (token, count), in first-seen order
    for (size_t i = L - W; i < L; ++i) {
      const int32_t t = st.at(i);
      auto it = std::find_if(cnt.begin(), cnt.end(), [&](const auto& e) { return e.first == t; });
      if (it == cnt.end()) cnt.push_back({t, 1});
      else ++it->second;
    }
    const float rep_p = (std::isfinite(cfg.repeat_penalty) && cfg.repeat_penalty > 0.f) ? cfg.repeat_penalty : 1.f;
    for (const auto& [t, c] : cnt) {
      if (t < 0 || t >= n) continue;
      float& v = z[static_cast<size_t>(t)];
      if (!std::isfinite(v)) continue;
      v = v > 0.f ? v / rep_p : v * rep_p;
      v -= static_cast<float>(c) * cfg.frequency_penalty + cfg.presence_penalty;
    }
  }
  if (cfg.dry_multiplier > 0.f) apply_dry(z, cfg, st);
  for (const auto& [t, b] : cfg.logit_bias) {
    if (t >= 0 && t < n && std::isfinite(z[static_cast<size_t>(t)])) {
      if (std::isnan(b)) continue;
      if (std::isinf(b)) z[static_cast<size_t>(t)] = (b > 0.f) ? 1e30f : kNeg;
      else z[static_cast<size_t>(t)] += b;
    }
  }
}

Dist truncate_softmax(const std::vector<float>& z, const SamplerConfig& cfg) {
  const int32_t n = static_cast<int32_t>(z.size());
  Dist d;
  if (!std::isfinite(cfg.temperature))
    fail_request(-1, "sampler: temperature {} must be finite", cfg.temperature);
  if (cfg.greedy()) {
    int32_t best = -1;
    for (int32_t t = 0; t < n; ++t)
      if (std::isfinite(z[static_cast<size_t>(t)]) && (best < 0 || z[static_cast<size_t>(t)] > z[static_cast<size_t>(best)])) best = t;
    if (best < 0) fail_request(-1, "sampler: every token is masked");
    return point_mass(best);
  }
  if (!std::isfinite(cfg.top_p) || cfg.top_p < 0.f || cfg.top_p > 1.f)
    fail_request(-1, "sampler: top_p {} out of range [0, 1]", cfg.top_p);
  if (!std::isfinite(cfg.min_p) || cfg.min_p < 0.f || cfg.min_p > 1.f)
    fail_request(-1, "sampler: min_p {} out of range [0, 1]", cfg.min_p);
  if (!std::isfinite(cfg.top_nsigma) || cfg.top_nsigma < 0.f)
    fail_request(-1, "sampler: top_nsigma {} must be finite and >= 0", cfg.top_nsigma);
  if (!std::isfinite(cfg.xtc_probability) || cfg.xtc_probability < 0.f || cfg.xtc_probability > 1.f)
    fail_request(-1, "sampler: xtc_probability {} out of range [0, 1]", cfg.xtc_probability);
  if (cfg.xtc_probability > 0.f && (!std::isfinite(cfg.xtc_threshold) || cfg.xtc_threshold <= 0.f || cfg.xtc_threshold > 0.5f))
    fail_request(-1, "sampler: xtc_threshold {} out of range (0, 0.5]", cfg.xtc_threshold);
  // Fast path: no top_nsigma, no top_k, no top_p, no min_p, no xtc (pure temperature softmax over finite tokens).
  // Preserves 100% bit-exact token-id summation order while eliminating redundant sort & vector reallocations!
  if (cfg.top_nsigma <= 0.f && cfg.top_k <= 0 && cfg.top_p >= 1.f && cfg.min_p <= 0.f && cfg.xtc_probability <= 0.f) {
    const float inv_t = 1.f / cfg.temperature;
    float mx = -std::numeric_limits<float>::infinity();
    size_t n_fin = 0;
    if (std::isfinite(inv_t)) {
      for (int32_t t = 0; t < n; ++t) {
        const float zt = z[static_cast<size_t>(t)];
        if (std::isfinite(zt)) {
          ++n_fin;
          const float v = zt * inv_t;
          if (v > mx) mx = v;
        }
      }
    } else {
      for (int32_t t = 0; t < n; ++t)
        if (std::isfinite(z[static_cast<size_t>(t)])) ++n_fin;
    }
    if (n_fin == 0) fail_request(-1, "sampler: every token is masked");
    const bool scaled_inf = !std::isfinite(inv_t) || !std::isfinite(mx);
    float raw_mx = -std::numeric_limits<float>::infinity();
    if (scaled_inf) {
      for (int32_t t = 0; t < n; ++t) {
        const float zt = z[static_cast<size_t>(t)];
        if (std::isfinite(zt) && zt > raw_mx) raw_mx = zt;
      }
    }
    d.tok.reserve(n_fin);
    d.p.reserve(n_fin);
    double s = 0.0;
    for (int32_t t = 0; t < n; ++t) {
      const float zt = z[static_cast<size_t>(t)];
      if (!std::isfinite(zt)) continue;
      float delta;
      if (scaled_inf) {
        const float diff = zt - raw_mx;
        delta = (diff == 0.f) ? 0.f : diff * inv_t;
        if (std::isnan(delta)) delta = -std::numeric_limits<float>::infinity();
      } else {
        delta = zt * inv_t - mx;
        if (std::isnan(delta)) delta = -std::numeric_limits<float>::infinity();
      }
      if (delta == 0.f) delta = 0.f;
      const double ev = (delta < -745.2f) ? 0.0 : std::exp(static_cast<double>(delta));
      d.tok.push_back(t);
      d.p.push_back(ev);
      s += ev;
    }
    if (!(s > 0.0)) {
      const size_t best_i = static_cast<size_t>(std::max_element(d.p.begin(), d.p.end()) - d.p.begin());
      const int32_t bt = d.tok[best_i];
      d.tok.assign(1, bt);
      d.p.assign(1, 1.0);
      return d;
    }
    for (double& pv : d.p) pv /= s;
    return d;
  }

  // Fast path for top_k > 0 (without top_nsigma): single sequential scan over z[0..n-1] with a K-element min-heap.
  // Eliminates O(V) cand allocation & random-access nth_element while remaining 100% bit-exact (same dv rank & ties).
  if (cfg.top_nsigma <= 0.f && cfg.top_k > 0 && cfg.top_k <= 1024) {
    const float inv_t = 1.f / cfg.temperature;
    float mx = -std::numeric_limits<float>::infinity();
    size_t n_fin = 0;
    if (std::isfinite(inv_t)) {
      for (int32_t t = 0; t < n; ++t) {
        const float zt = z[static_cast<size_t>(t)];
        if (std::isfinite(zt)) {
          ++n_fin;
          const float v = zt * inv_t;
          if (v > mx) mx = v;
        }
      }
    } else {
      for (int32_t t = 0; t < n; ++t)
        if (std::isfinite(z[static_cast<size_t>(t)])) ++n_fin;
    }
    if (n_fin == 0) fail_request(-1, "sampler: every token is masked");
    const bool scaled_inf = !std::isfinite(inv_t) || !std::isfinite(mx);
    float raw_mx = -std::numeric_limits<float>::infinity();
    if (scaled_inf) {
      for (int32_t t = 0; t < n; ++t) {
        const float zt = z[static_cast<size_t>(t)];
        if (std::isfinite(zt) && zt > raw_mx) raw_mx = zt;
      }
    }
    auto calc_del = [&](float zt) -> float {
      float delta;
      if (scaled_inf) {
        const float diff = zt - raw_mx;
        delta = (diff == 0.f) ? 0.f : diff * inv_t;
        if (std::isnan(delta)) delta = -std::numeric_limits<float>::infinity();
      } else {
        delta = zt * inv_t - mx;
        if (std::isnan(delta)) delta = -std::numeric_limits<float>::infinity();
      }
      return delta == 0.f ? 0.f : delta;
    };
    struct TopCand {
      float del;
      int32_t tok;
    };
    // is_worse(a, b): true iff a ranks strictly worse than b (lower delta, or equal delta and higher tok id).
    auto is_worse = [](const TopCand& a, const TopCand& b) {
      return a.del < b.del || (a.del == b.del && a.tok > b.tok);
    };
    const size_t K = std::min(static_cast<size_t>(cfg.top_k), n_fin);
    std::vector<TopCand> top;
    top.reserve(K);
    auto sift_down = [&](size_t i) {
      const size_t sz = top.size();
      while (true) {
        size_t l = 2 * i + 1;
        if (l >= sz) break;
        size_t w = l;
        if (l + 1 < sz && is_worse(top[l + 1], top[l])) w = l + 1;
        if (!is_worse(top[w], top[i])) break;
        std::swap(top[i], top[w]);
        i = w;
      }
    };
    if (n_fin <= K) {
      for (int32_t t = 0; t < n; ++t) {
        const float zt = z[static_cast<size_t>(t)];
        if (std::isfinite(zt)) top.push_back({calc_del(zt), t});
      }
    } else {
      bool heap_built = false;
      for (int32_t t = 0; t < n; ++t) {
        const float zt = z[static_cast<size_t>(t)];
        if (!std::isfinite(zt)) continue;
        const float del = calc_del(zt);
        if (!heap_built) {
          top.push_back({del, t});
          if (top.size() == K) {
            for (size_t i = K / 2; i-- > 0;) sift_down(i);
            heap_built = true;
          }
        } else if (del > top[0].del || (del == top[0].del && t < top[0].tok)) {
          top[0] = {del, t};
          sift_down(0);
        }
      }
      // Ascending token id: the summation order of every normalisation below.
      std::sort(top.begin(), top.end(), [](const TopCand& a, const TopCand& b) { return a.tok < b.tok; });
    }
    const size_t M = top.size();
    std::vector<double> e(M);
    double s = 0.0;
    for (size_t i = 0; i < M; ++i) {
      s += (e[i] = (top[i].del < -745.2f) ? 0.0 : std::exp(static_cast<double>(top[i].del)));
    }
    std::vector<uint8_t> keep(M, 1);
    if (cfg.top_p < 1.f) {
      std::vector<size_t> ord(M);
      std::iota(ord.begin(), ord.end(), 0);
      std::sort(ord.begin(), ord.end(), [&](size_t a, size_t b) {
        return top[a].del > top[b].del || (top[a].del == top[b].del && top[a].tok < top[b].tok);
      });
      std::fill(keep.begin(), keep.end(), uint8_t{0});
      const double thr = static_cast<double>(cfg.top_p) * s;
      double cum = 0.0;
      for (size_t j = 0; j < M; ++j) {
        keep[ord[j]] = 1;
        cum += e[ord[j]];
        if (cum >= thr) break;
      }
    }
    if (cfg.min_p > 0.f) {
      double emax = 0.0;
      for (size_t i = 0; i < M; ++i)
        if (keep[i]) emax = std::max(emax, e[i]);
      const double thr = static_cast<double>(cfg.min_p) * emax;
      for (size_t i = 0; i < M; ++i)
        if (keep[i] && e[i] < thr) keep[i] = 0;
    }
    double ks = 0.0;
    for (size_t i = 0; i < M; ++i)
      if (keep[i]) ks += e[i];
    if (!(ks > 0.0)) {
      const size_t best_i = static_cast<size_t>(std::max_element(e.begin(), e.end()) - e.begin());
      d.tok.push_back(top[best_i].tok);
      d.p.push_back(1.0);
      return d;
    }
    d.tok.reserve(M);
    d.p.reserve(M);
    for (size_t i = 0; i < M; ++i)
      if (keep[i]) {
        d.tok.push_back(top[i].tok);
        d.p.push_back(e[i] / ks);
      }
    apply_xtc(d, cfg);
    return d;
  }
  // temperature, then the finite candidates. One rank order for top-k and top-p: d(t) = fl(fl(z(t) * fl(1 / T)) - mx)
  // descending, ties to the lower id; e(t) = exp(double(d(t))) unnormalised (the largest is exp(0) = 1). The device
  // sampler (dsampler.h) computes the same float values.
  std::vector<int32_t> cand;
  cand.reserve(static_cast<size_t>(n));
  for (int32_t t = 0; t < n; ++t)
    if (std::isfinite(z[static_cast<size_t>(t)])) cand.push_back(t);
  if (cand.empty()) fail_request(-1, "sampler: every token is masked");
  // Top-N-Sigma (pre-temperature statistical logit tail cutoff: keep logits >= max_z - top_nsigma * sigma).
  if (cfg.top_nsigma > 0.f && cand.size() >= 2) {
    double sum = 0.0;
    double zmax = -std::numeric_limits<double>::infinity();
    for (int32_t t : cand) {
      const double v = static_cast<double>(z[static_cast<size_t>(t)]);
      sum += v;
      if (v > zmax) zmax = v;
    }
    const double mean = sum / static_cast<double>(cand.size());
    double var_sum = 0.0;
    for (int32_t t : cand) {
      const double diff = static_cast<double>(z[static_cast<size_t>(t)]) - mean;
      var_sum += diff * diff;
    }
    const double sigma = std::sqrt(var_sum / static_cast<double>(cand.size()));
    if (sigma > 0.0) {
      const double cut = zmax - static_cast<double>(cfg.top_nsigma) * sigma;
      std::vector<int32_t> filtered;
      filtered.reserve(cand.size());
      for (int32_t t : cand) {
        const double v = static_cast<double>(z[static_cast<size_t>(t)]);
        if (v >= cut || v == zmax) filtered.push_back(t);
      }
      if (!filtered.empty()) cand = std::move(filtered);
    }
  }
  const float inv_t = 1.f / cfg.temperature;
  float mx = -std::numeric_limits<float>::infinity();
  if (std::isfinite(inv_t)) {
    for (int32_t t : cand) mx = std::max(mx, z[static_cast<size_t>(t)] * inv_t);
  }
  const bool scaled_inf = !std::isfinite(inv_t) || !std::isfinite(mx);
  float raw_mx = -std::numeric_limits<float>::infinity();
  if (scaled_inf) {
    for (int32_t t : cand) raw_mx = std::max(raw_mx, z[static_cast<size_t>(t)]);
  }
  auto dv = [&](int32_t t) {
    float delta;
    if (scaled_inf) {
      const float diff = z[static_cast<size_t>(t)] - raw_mx;
      delta = (diff == 0.f) ? 0.f : diff * inv_t;
      if (std::isnan(delta)) delta = -std::numeric_limits<float>::infinity();
    } else {
      const float zt = z[static_cast<size_t>(t)] * inv_t;
      delta = zt - mx;
      if (std::isnan(delta)) delta = -std::numeric_limits<float>::infinity();
    }
    return delta == 0.f ? 0.f : delta;  // -0 ranks as +0
  };
  auto by_rank = [&](int32_t a, int32_t b) { return dv(a) > dv(b) || (dv(a) == dv(b) && a < b); };
  if (cfg.top_k > 0 && static_cast<size_t>(cfg.top_k) < cand.size()) {
    std::nth_element(cand.begin(), cand.begin() + cfg.top_k, cand.end(), by_rank);
    cand.resize(static_cast<size_t>(cfg.top_k));
    std::sort(cand.begin(), cand.end());  // ascending id: the summation order of every normalisation below
  }
  std::vector<double> e(cand.size());
  double s = 0;
  for (size_t i = 0; i < cand.size(); ++i) {
    const float del = dv(cand[i]);
    s += (e[i] = (del < -745.2f) ? 0.0 : std::exp(static_cast<double>(del)));
  }
  std::vector<uint8_t> keep(cand.size(), 1);
  if (cfg.top_p < 1.f) {  // the shortest rank-order prefix with mass >= top_p
    std::vector<size_t> ord(cand.size());
    std::iota(ord.begin(), ord.end(), 0);
    std::sort(ord.begin(), ord.end(), [&](size_t a, size_t b) { return by_rank(cand[a], cand[b]); });
    std::fill(keep.begin(), keep.end(), uint8_t{0});
    const double thr = static_cast<double>(cfg.top_p) * s;
    double cum = 0;
    for (size_t j = 0; j < ord.size(); ++j) {
      keep[ord[j]] = 1;
      cum += e[ord[j]];
      if (cum >= thr) break;
    }
  }
  if (cfg.min_p > 0.f) {  // relative to the largest kept e (= 1)
    double emax = 0;
    for (size_t i = 0; i < cand.size(); ++i)
      if (keep[i]) emax = std::max(emax, e[i]);
    const double thr = static_cast<double>(cfg.min_p) * emax;
    for (size_t i = 0; i < cand.size(); ++i)
      if (keep[i] && e[i] < thr) keep[i] = 0;
  }
  double ks = 0;
  for (size_t i = 0; i < cand.size(); ++i)
    if (keep[i]) ks += e[i];
  if (!(ks > 0.0)) {
    const size_t best_i = static_cast<size_t>(std::max_element(e.begin(), e.end()) - e.begin());
    d.tok.push_back(cand[best_i]);
    d.p.push_back(1.0);
    return d;
  }
  d.tok.reserve(cand.size());
  d.p.reserve(cand.size());
  for (size_t i = 0; i < cand.size(); ++i)
    if (keep[i]) {
      d.tok.push_back(cand[i]);
      d.p.push_back(e[i] / ks);
    }
  apply_xtc(d, cfg);
  return d;
}

Dist make_dist(const float* logits, int32_t n, const SamplerConfig& cfg, const SamplerState& st) {
  std::vector<float> z(logits, logits + n);
  apply_mask_and_penalties(z, cfg, st);
  return truncate_softmax(z, cfg);
}

int32_t sample_index(const Dist& d, double u) {
  if (d.empty()) fail_request(-1, "sampler: sampling from an empty distribution");
  double cum = 0;
  for (size_t i = 0; i < d.size(); ++i) {
    cum += d.p[i];
    if (u < cum) return static_cast<int32_t>(i);
  }
  for (size_t i = d.size(); i-- > 0;)  // u beyond the rounded total: the last token with mass
    if (d.p[i] > 0) return static_cast<int32_t>(i);
  return static_cast<int32_t>(d.size()) - 1;
}

Dist residual(const Dist& p, const Dist& q) {
  // Both p.tok and q.tok are strictly ascending: O(|p| + |q|) two-pointer merge (bit-exact vs lower_bound!).
  Dist r;
  r.tok.reserve(p.size());
  r.p.reserve(p.size());
  double s = 0;
  size_t j = 0;
  const size_t qn = q.size();
  for (size_t i = 0; i < p.size(); ++i) {
    const int32_t pt = p.tok[i];
    while (j < qn && q.tok[j] < pt) ++j;
    const double qp = (j < qn && q.tok[j] == pt) ? q.p[j] : 0.0;
    const double v = p.p[i] - qp;
    if (v > 0) {
      r.tok.push_back(pt);
      r.p.push_back(v);
      s += v;
    }
  }
  for (auto& v : r.p) v /= s;
  return r;
}

Dist remove_token(const Dist& p, int32_t t) {
  Dist r;
  double s = 0;
  for (size_t i = 0; i < p.size(); ++i)
    if (p.tok[i] != t && p.p[i] > 0) {
      r.tok.push_back(p.tok[i]);
      r.p.push_back(p.p[i]);
      s += p.p[i];
    }
  for (auto& v : r.p) v /= s;
  return r;
}

Dist restrict_to(const Dist& q, const std::vector<uint8_t>& keep) {
  Dist r;
  double s = 0;
  for (size_t i = 0; i < q.size(); ++i)
    if (keep[static_cast<size_t>(q.tok[i])]) {
      r.tok.push_back(q.tok[i]);
      r.p.push_back(q.p[i]);
      s += q.p[i];
    }
  for (auto& v : r.p) v /= s;
  return r;
}

Dist point_mass(int32_t t) {
  Dist d;
  d.tok.push_back(t);
  d.p.push_back(1.0);
  return d;
}

SamplerState advance(const SamplerState& st, const SamplerConfig& cfg, int32_t token) {
  SamplerState s;
  s.base = st.base;
  s.nbase = st.nbase;
  s.tail = st.tail;
  s.tail.push_back(token);
  s.grammar_state = cfg.grammar ? cfg.grammar->advance(st.grammar_state, token) : st.grammar_state;
  return s;
}

}  // namespace vx::spec
