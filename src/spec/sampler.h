#pragma once
// S2 sampler: one transformation order for the target and the drafter,
// target and proposal distributions as exact sparse lists, and the per-request state the commit keeps.
//   order (rule 4): grammar mask -> repetition / presence / frequency / DRY penalties -> temperature -> top-k -> top-p
//                   -> min-p
// Probabilities are doubles summed in token-id order, so the same logits and state give the same bits on every run.
// Temperature 0 is greedy: the distribution is a point mass on the argmax of the masked, penalised logits (ties: the
// lower token id, as the GPU argmax).
#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <utility>
#include <vector>

namespace vx::spec {

struct ProseTable;  // spec/prose.h (prose rule)

// Grammar / schema constraint (the engine itself is S6: GBNF or xgrammar). A state is a copyable id; tree nodes advance
// private copies and the commit keeps the accepted path's (rule 7).
class Grammar {
 public:
  virtual ~Grammar() = default;
  virtual uint64_t start() const = 0;
  // allowed[t] = 1 if token t may follow in `state` (size = vocabulary)
  virtual void allowed(uint64_t state, std::vector<uint8_t>& allowed) const = 0;
  virtual uint64_t advance(uint64_t state, int32_t token) const = 0;
  // Single-token membership query; implementations may avoid full-vocabulary trie walks.
  virtual bool is_allowed(uint64_t state, int32_t token) const {
    if (token < 0) return false;
    std::vector<uint8_t> ok;
    allowed(state, ok);
    return static_cast<size_t>(token) < ok.size() && ok[static_cast<size_t>(token)] != 0;
  }
  // Copies the packed uint32_t bitmask for [0, n_vocab) directly into `out` (length >= (n_vocab + 31) / 32).
  // Returns false to fall back to `allowed()`.
  virtual bool copy_allowed_u32(uint64_t state, uint32_t* out, int32_t n_vocab) const {
    (void)state;
    (void)out;
    (void)n_vocab;
    return false;
  }
  // If exactly one token in [0, vocab) is allowed from `state`, returns its id; otherwise returns -1.
  virtual int32_t unique_allowed_token(uint64_t state) const {
    std::vector<uint8_t> ok;
    allowed(state, ok);
    int32_t single = -1;
    int cnt = 0;
    for (size_t tid = 0; tid < ok.size(); ++tid) {
      if (ok[tid] != 0) {
        single = static_cast<int32_t>(tid);
        if (++cnt > 1) return -1;
      }
    }
    return cnt == 1 ? single : -1;
  }
  // Returns up to `max_tokens` deterministic jump-forward tokens for a mandatory literal byte span
  // starting at `state` (empty when the grammar branches immediately). Used purely as lossless
  // speculative draft proposals verified by the exact target model.
  virtual std::vector<int32_t> forced_tokens(uint64_t state, int max_tokens) const {
    if (max_tokens <= 0) return {};
    std::vector<int32_t> out;
    uint64_t cur = state;
    for (int i = 0; i < max_tokens; ++i) {
      const int32_t t = unique_allowed_token(cur);
      if (t < 0) break;
      out.push_back(t);
      cur = advance(cur, t);
    }
    return out;
  }
};

struct SamplerConfig {
  uint64_t seed = 0;
  float temperature = 0.f;  // 0 = greedy
  int32_t top_k = 0;        // 0 = off
  float top_p = 1.f;        // >= 1 = off
  float min_p = 0.f;        // 0 = off
  float top_nsigma = 0.f;       // <= 0 = off; pre-temperature logit cutoff: max_z - top_nsigma * sigma
  float xtc_probability = 0.f;  // 0 = off, (0, 1] = exact mixture probability of excluding top choices >= xtc_threshold
  float xtc_threshold = 0.1f;   // (0, 0.5], minimum probability to count as a top choice for XTC
  // penalties over the last `penalty_last_n` tokens of the history (llama.cpp semantics)
  float repeat_penalty = 1.f;  // logit > 0: / r, else * r
  float presence_penalty = 0.f;
  float frequency_penalty = 0.f;
  int32_t penalty_last_n = 64;  // 0 = off, -1 = whole history
  // DRY (llama.cpp's "don't repeat yourself"), single-token sequence breakers
  float dry_multiplier = 0.f;  // 0 = off
  float dry_base = 1.75f;
  int32_t dry_allowed_length = 2;
  int32_t dry_last_n = -1;  // -1 = whole history
  std::vector<int32_t> dry_breakers;
  std::vector<std::pair<int32_t, float>> logit_bias;
  std::shared_ptr<const Grammar> grammar;  // null = none
  // When true (e.g. --lang-guard force is active), grammar mask exhaustion must fail even if
  // VX_STRICT_GRAMMAR_MASK=0, so the host fallback cannot bypass a forced language-guard mask.
  bool strict_grammar_on_premasked = false;
  // relaxed acceptance: lossy DefaultOn (R=0.30, prose=0.10) for Default non-reproducible greedy decoding only
  // (Exact, Reproducible, and sampled temperature > 0 keep relax_r = 0 so target-distribution preservation stays intact). A drafted token is also accepted when it is in its row's top 20 with p(t) >= R x p_max
  // (T = 1 after the mask and penalties); the token after the accepted run is still the argmax. R = relax_r, or
  // relax_r_prose on the windows the prose rule calls prose (`prose` set; spec/prose.h, the request's ProseState).
  float relax_r = 0.f;        // 0 = exact; threshold 0.30
  float relax_r_prose = -1.f; // < 0 = inherit relax_r; 0 = lossless prose; > 0 = prose threshold (default 0.10 with `prose`)
  bool relax_domain = false;  // 5-domain adaptive profile (--mode fast / --relax auto: Prose 0.10, Struct 0.25, Code 0.45, JSON/Think 0.0)
  std::shared_ptr<const ProseTable> prose;

  bool greedy() const { return temperature <= 0.f; }
  bool relaxed() const { return relax_r > 0.f || relax_r_prose > 0.f; }
  std::string describe() const;
};

// Maximum penalty window (`penalty_last_n`) covered by the GPU device sampler; full-history (-1) or windows > 64,
// DRY, and logit_bias run on the host sampler (`make_dist`) instead.
inline constexpr int32_t kDeviceSamplerPenaltyWindowMax = 64;
inline bool device_sampler_supports(const SamplerConfig& c) {
  if (c.dry_multiplier > 0.f || !c.logit_bias.empty() || c.top_nsigma > 0.f || c.xtc_probability > 0.f) return false;
  const bool pen = c.penalty_last_n != 0 &&
                   (c.repeat_penalty != 1.f || c.presence_penalty != 0.f || c.frequency_penalty != 0.f);
  return !pen || (c.penalty_last_n > 0 && c.penalty_last_n <= kDeviceSamplerPenaltyWindowMax);
}

// A probability distribution over token ids: the support in ascending id order, probabilities summing to 1.
struct Dist {
  std::vector<int32_t> tok;
  std::vector<double> p;
  double prob(int32_t t) const;   // 0 outside the support
  int32_t argmax() const;         // highest p, ties: lower id
  bool empty() const { return tok.empty(); }
  size_t size() const { return tok.size(); }
};

// Per-request sampler state at one tree node (committed state = the root's; tree nodes extend private copies).
// The history is the committed tokens (an append-only vector shared by every node of the request, of which this state
// sees the first `nbase`) plus this node's private path tail, so a node costs its path, not the context.
struct SamplerState {
  std::shared_ptr<std::vector<int32_t>> base = std::make_shared<std::vector<int32_t>>();
  size_t nbase = 0;
  std::vector<int32_t> tail;
  uint64_t grammar_state = 0;

  size_t size() const { return nbase + tail.size(); }
  int32_t at(size_t i) const { return i < nbase ? (*base)[i] : tail[i - nbase]; }
  // the commit: this state's tokens become the committed history (appends in place when nothing newer shares it)
  SamplerState committed() const;
};

// The full pipeline on raw logits (n = vocabulary): mask -> penalties -> temperature -> top-k -> top-p -> min-p.
// Throws if no token survives the mask.
Dist make_dist(const float* logits, int32_t n, const SamplerConfig& cfg, const SamplerState& st);

// Steps of the pipeline, exposed for tests and for the GPU sampler cross-check.
void apply_mask_and_penalties(std::vector<float>& z, const SamplerConfig& cfg, const SamplerState& st);
Dist truncate_softmax(const std::vector<float>& z, const SamplerConfig& cfg);

// Inverse CDF in support order (ascending id): the smallest index whose cumulative probability exceeds u.
int32_t sample_index(const Dist& d, double u);

// The residual of rejection sampling: norm(max(0, p - q)). Empty if p <= q everywhere (cannot happen after a rejection
// with positive probability, checked by the caller).
Dist residual(const Dist& p, const Dist& q);
// p without token t, renormalised (deterministic candidate rejected, rule 3).
Dist remove_token(const Dist& p, int32_t t);
// q restricted to the tokens keep() allows, renormalised: the proposal q' after a q-only pruning rule (rule 2b).
Dist restrict_to(const Dist& q, const std::vector<uint8_t>& keep);
Dist point_mass(int32_t t);

// Advance a sampler state by one token (history + grammar).
SamplerState advance(const SamplerState& st, const SamplerConfig& cfg, int32_t token);

}  // namespace vx::spec
