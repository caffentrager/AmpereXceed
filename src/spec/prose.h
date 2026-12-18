#pragma once
// relaxed acceptance (lossy opt-in, greedy / deterministic mode only): the domain classifier that
// picks R per window - prose, structured markdown, code fence, JSON/grammar, or <think>/math reasoning.
// The token class table is built from the model's byte-level BPE vocabulary at start-up.
#include <algorithm>
#include <cstdint>
#include <memory>
#include <vector>

#include "gguf/gguf.h"

namespace vx::spec {

enum class RelaxDomain : uint8_t {
  Prose = 0,       // Natural EN/KO prose outside fences/braces/think (R = prose_r, default 0.10)
  Structured = 1,  // Markdown tables, bulleted lists, headings (R = min(base_r, 0.25))
  Code = 2,        // Inside ```...``` code fence (conservative R = max(base_r, 0.45))
  Json = 3,        // Inside {...}/[...] JSON or grammar-constrained (strictly lossless 0.0)
  Reasoning = 4,   // Inside <think>...</think> or digit-dense math (strictly lossless 0.0)
};

// Domain-adaptive greedy relaxed threshold for `--mode fast` / `--relax auto`:
// `p(t) >= R * p_max` (higher R = stricter; 0.0 = strictly lossless exact argmax).
inline float domain_relax_threshold(RelaxDomain d, float base_r, float prose_r) {
  if (base_r <= 0.f && prose_r <= 0.f) return 0.f;
  const float eff_prose = (prose_r >= 0.f) ? prose_r : base_r;
  switch (d) {
    case RelaxDomain::Prose: return eff_prose;
    case RelaxDomain::Structured: return (base_r > 0.f) ? std::min(base_r, 0.25f) : 0.f;
    case RelaxDomain::Code: return (base_r > 0.f) ? std::max(base_r, 0.45f) : 0.f;
    case RelaxDomain::Json: return 0.f;
    case RelaxDomain::Reasoning: return 0.f;
  }
  return base_r;
}

// Per token: character-class counts of its bytes (letters, non-space, code symbols + quotes, pipes, digits),
// backtick shape for code-fence state, net brace depth, and <think>/</think> tag classification.
struct ProseTable {
  int n = 64, min_ans = 16, let = 50, sym = 8, pipe = 1;  // window N, answer tokens before the test, 100 x LET, 100 x SYM, PIPE
  std::vector<int16_t> v;                                 // [V][5] letters, nonspace, symq, pipe, digits
  std::vector<uint8_t> f;                                 // [V][4] lead_bt, trail_bt, all_bt, inner_fence
  std::vector<int8_t> br;                                 // [V] net {/[ minus }/] count
  std::vector<uint8_t> think_tag;                         // [V] 0=none, 1=<think> open, 2=</think> close
  static std::shared_ptr<const ProseTable> from_model(const gguf::ModelFiles& mf);
};

// One request's answer so far (the prompt is not read): class sums over the last N committed tokens (code-fence
// contents stay out), fence state, brace depth, and <think> reasoning state.
struct ProseState {
  std::shared_ptr<const ProseTable> tab;
  int run = 0, in_fence = 0, brace_depth = 0, in_think = 0, n_ans = 0, head = 0, sum[5] = {0, 0, 0, 0, 0};
  std::vector<int16_t> ring;  // [N][5]
  explicit ProseState(std::shared_ptr<const ProseTable> t = nullptr);
  void sync_prompt_think(const std::vector<int32_t>& prompt_tokens, bool start_in_think = false);
  void push(int32_t token);
  bool prose() const;
  RelaxDomain domain(bool has_grammar = false) const;
};

}  // namespace vx::spec
