#pragma once
// S2 draft trees: building (chain / deterministic best-first tree / sampled multi-draft tree), the window row order,
// and verification by rejection sampling that keeps the target distribution.
//
// Two kinds of proposal at a position (the children of a node):
//  - Deterministic candidates (rule 3): a fixed ordered list c1, c2, ... chosen by any rule on the drafter output
//    (top-k of q, best-first by path probability, SpecFit subtree choice, miss-aware pruning by routing). Candidate ci
//    is accepted with probability p_i(ci); on rejection p_{i+1} = p_i without ci, renormalised. With a greedy target
//    this is token comparison with the argmax.
//  - Sampled drafts (SpecInfer family, rule 5): k draws x1..xk i.i.d. from the proposal q' actually used (after the
//    transforms and any q-only pruning). xi is accepted with probability min(1, p_i(xi) / q'(xi)); on rejection
//    p_{i+1} = norm(max(0, p_i - q')). k and whether a node is expanded may depend only on what was known before the
//    draws (depth, the parent's cumulative q, budget): never on the drawn tokens' identity (rule 2).
// When nothing is accepted the token is drawn from the last p_i (the residual); a node with no proposals left (all
// pruned) draws from its own p. Uniforms are Philox(seed, position, node id, draw) (rule 6).
#include <algorithm>
#include <cstdint>
#include <functional>
#include <memory>
#include <optional>
#include <string>
#include <vector>

#include "exec/sampling.h"
#include "spec/philox.h"
#include "spec/sampler.h"

namespace vx::spec {

enum class ProposalMode : uint8_t { Deterministic = 0, Sampled = 1 };

struct DraftNode {
  int32_t token = -1;
  int32_t parent = -1;  // node index, -1 for the root
  int32_t depth = 0;    // root 0; the node's token sits at position root_pos + depth
  int32_t id = 0;       // RNG node id: creation order (a fixed rule in the reproducible mode, G8)
  double path_q = 1.0;  // product of the drafter's q'(token) along the path (cumulative q)
  std::vector<int32_t> children;  // node indices
  // proposals made at this node for the next position
  ProposalMode kind = ProposalMode::Deterministic;
  std::vector<int32_t> order;     // deterministic: candidates in test order; sampled: draw sequence (repeats allowed)
  exec::ProposalRef qref{};       // sampled: q' in the tree's arena (Stored); deterministic: q_token = 1
  bool pruned = false;            // removed after drafting (deterministic only): not tested, no row results needed
  bool expanded = false;          // the drafter ran on this node
};

// Stored proposals (ProposalKind::Stored): support token ids + probabilities, exact as drawn from.
struct ProposalArena {
  std::vector<int32_t> tok;
  std::vector<double> p;
  exec::ProposalRef store(const Dist& d, uint32_t xform);
  Dist load(const exec::ProposalRef& r) const;
};

struct DraftTree {
  int32_t root_pos = 0;           // position of the root token (= committed length before the window)
  std::vector<DraftNode> nodes;   // nodes[0] = root (its token = the request's next input token)
  ProposalArena arena;
  std::vector<int32_t> inclusion; // draft nodes in the order the builder added them (best-first for deterministic)

  int32_t draft_nodes() const { return static_cast<int32_t>(nodes.size()) - 1; }
  int32_t max_depth() const;
  // nodes in DFS preorder (topological, children in creation order): the window's row order
  std::vector<int32_t> dfs_order() const;
  // prune node i and its subtree (deterministic proposals only; throws for sampled)
  void prune(int32_t i);
  std::string describe() const;
};

// Cost-aware chain depth: a draft at depth d with cumulative q `path_q`
// enters the chain only if P(drafts 1..d all accepted) x one token's value >= one row's cost (+ one drafter pass from
// depth 2 on); the chain stops at the first draft that does not. P comes from a fixed calibration table by path_q bin,
// one per prose flag (ProseState). The table and the costs are fixed per build / card - never a
// measured time at run time - so the depth depends only on the request's own tokens and q.
// Deterministic chains only: drafts change, the verified tokens do not (lossless).
struct DepthRule {
  std::vector<double> edges;  // lower edges of the path_q bins, ascending, edges[0] = 0
  std::vector<double> p[2];   // P(all drafts through this depth accepted) per bin: [0] not prose, [1] prose
  double row_ms = 0, pass_ms = 0, tok_ms = 0;
  // optional, measured on the BIN and card under test: window ms by row count R = 1, 2, ... A draft at depth d then
  // costs win_ms[d] - win_ms[d - 1] (bucket padding included); deeper than the table falls back to row_ms
  std::vector<double> win_ms;
  bool keep(bool prose, int32_t depth, double path_q, double relax_r = 0.0, double row_scale = 1.0) const;
  std::string describe() const;
  // text file: "row_ms X", "pass_ms X", "tok_ms X", "edges e0 e1 ...", "p0 v0 v1 ...", "p1 v0 v1 ...", ["win_ms w1 w2 ..."]
  static std::shared_ptr<const DepthRule> load(const std::string& path);
  static std::shared_ptr<const DepthRule> default_16g();
};

// Tree shape and drafting rules. All fixed numbers here are the per-request depth interface: S3's window planner
// will set them per window; S2 takes them as given.
struct TreePolicy {
  ProposalMode kind = ProposalMode::Deterministic;
  int32_t max_depth = 3;   // deepest draft node
  int32_t max_nodes = 3;   // draft nodes (root excluded)
  int32_t branch = 1;      // deterministic: candidates per expanded node (top of q'); sampled: draws per node
  int32_t per_pass = 0;    // nodes added per drafter pass (0 = budget-limited only)
  float q_min_p = 0.f;     // q-only pruning (rule 2b): drafted tokens need q'(t) >= q_min_p * max q'
  float q_conf = 0.f;      // deterministic drafts: absolute confidence cut, a candidate needs q'(t) >= q_conf (e.g.
                           // --spec-min-p / llama.cpp p_min); a chain stops at its first draft below it
  double expand_min_path_q = 0.0;  // pre-draw rule (2a): expand a node only if its cumulative q reaches this
  std::shared_ptr<const DepthRule> depth_rule;  // cost-aware depth (deterministic chains; null = off)
  bool prose_now = false;                       // this window's prose flag for depth_rule (the caller's ProseState)
  bool allow_cross_req_suffix = true;           // privacy gate: false on --no-reuse requests (SharedSuffixPool isolation)
  float relax_r = 0.f;                          // relaxation parameter for closed-loop acceptance gain
  double row_scale = 1.0;                       // MTP-2: regime-aware marginal row cost scale for DepthRule
  int32_t burst_max_nodes = 0;                  // E-1: adaptive R=4 -> R=8 burst cap for deterministic chains when path_q >= burst_path_q
  double burst_path_q = 1.0;                    // E-1: cumulative confidence threshold at max_depth to unlock burst_max_nodes
  float burst_q_conf = 0.f;                     // E-1: per-step confidence floor for burst nodes past max_depth
  double d2_qconf = -1.0;                       // depth-1 per-step confidence floor override (< 0 = off)
  double d3_qconf = -1.0;                       // depth-2 per-step confidence floor override (< 0 = off)
  double d3_path_q = -1.0;                      // depth-2 cumulative confidence floor override (< 0 = off)
  float l1_g_conf = -99.f;                      // per-policy L1 root confidence override (<= -50 = unset)
  float l1_z_conf = -99.f;                      // per-policy L1 wave-2 confidence override (<= -50 = unset)
  int l1_z_full_only = -1;                      // per-policy L1 full-window gate override (< 0 = unset)
  float l1_w3_conf = -99.f;                     // per-policy L1 wave-3 confidence override (<= -50 = unset)
  double l1_relax_g_scale = -1.0;               // per-policy L1 relaxed root scale override (< 0 = unset)
  int l1_relax_g_rank = -1;                     // per-policy L1 relaxed root rank override (< 0 = unset)
  bool chain() const { return kind == ProposalMode::Deterministic && branch == 1; }
  std::string describe() const;
};

// Drafter candidates per node an engine reads back (SpecConfig::draft_topk) for the policies it will serve: a chain uses
// only the best candidate and its q, a deterministic tree its `branch` best, a sampled tree keeps `cap`; no drafting
// policy keeps `cap`. The top-k kernel scans the vocabulary k + 2 times per row (~871 us at k = 10 on V100), and fewer
// candidates than a policy reads only narrow its tree - a verified token never changes (rule 3).
inline int draft_topk_for(const std::vector<TreePolicy>& pols, int cap) {
  int k = 0;
  for (const TreePolicy& p : pols)
    if (p.max_nodes > 0) k = std::max(k, p.kind == ProposalMode::Deterministic ? std::min<int>(p.branch, cap) : cap);
  return k > 0 ? k : cap;
}

// The drafter's view of a node: q = make_dist(drafter logits at that node) with the request's sampler config and the
// node's sampler state (same transforms as the target, rule 4). The builder applies q-only pruning itself.
// The tree is passed as it is being built (parents, tokens and depths of the asked nodes are final).
using DrafterFn = std::function<void(const DraftTree& t, const std::vector<int32_t>& nodes, std::vector<Dist>& q)>;

class Decider;

// Level-batched builder as a state machine, so the drafter passes of several requests can run as one batch: want()
// lists the nodes whose q the next drafter pass must give (their parents, tokens and depths are final), feed() takes
// them in that order and grows the tree by the policy. Sampled drafts draw from `dec` (Draw::Draft).
class TreeBuilder {
 public:
  TreeBuilder(int32_t root_token, int32_t root_pos, const TreePolicy& pol, Decider& dec);
  bool done() const { return want_.empty(); }
  const std::vector<int32_t>& want() const { return want_; }
  void feed(const std::vector<Dist>& q);
  // Sampled drafts drawn elsewhere (the device sampler): draws[j] drafts for want[j], fed as (token, q'(token))
  // in draw order. q' stays where it was drawn: the node's qref is Recompute with off = the node index.
  const std::vector<int32_t>& draws() const { return ks_; }
  void feed_drawn(const std::vector<std::vector<std::pair<int32_t, double>>>& drawn);
  const DraftTree& tree() const { return t_; }
  DraftTree take() { return std::move(t_); }

 private:
  struct Pending {
    double pq;
    int32_t parent, token, seq;
    int32_t node = -1;  // created when expanded
    std::vector<std::pair<int32_t, double>> kids;
  };
  bool may_expand(const Pending& c) const;
  void feed_deterministic(const std::vector<int32_t>& asked, const std::vector<Dist>& qs);
  void feed_sampled(const std::vector<int32_t>& asked, const std::vector<Dist>& qs);
  void add_draw(int32_t v, int32_t token, double q);
  void next_sampled_pass();
  TreePolicy pol_;
  Decider& dec_;
  DraftTree t_;
  std::vector<int32_t> want_;
  std::vector<Pending> pend_;           // deterministic candidates
  int32_t seq_ = 0, included_ = 0;
  std::vector<int32_t> frontier_, ks_;  // sampled: nodes to expand later; draws per asked node
  int32_t reserved_ = 0;
};

// The builder driven by a synchronous drafter callback (tests; one request at a time).
DraftTree build_tree(int32_t root_token, int32_t root_pos, const TreePolicy& pol, const DrafterFn& drafter, Decider& dec);

// SpecFit-style choice among deterministic trees: keep the best-first prefix of `n` draft nodes that maximises
// expected tokens / cost, expected tokens = 1 + sum of path q, cost(n) supplied by the caller (rows, misses).
// Returns the kept count; the rest is pruned (removed from `inclusion` and the node lists). Deterministic only.
int32_t specfit_select(DraftTree& t, const std::function<double(int32_t nodes)>& cost);

// Source of randomness: the real one is Philox; the exact-enumeration tests branch on every choice instead.
class Decider {
 public:
  virtual ~Decider() = default;
  virtual bool coin(double a, int32_t pos, int32_t node, int32_t draw) = 0;                   // true w.p. a
  virtual int32_t pick(const Dist& d, int32_t pos, int32_t node, int32_t draw, Draw use) = 0;  // index into d
  // the Philox seed when the decider is Philox(seed,...) - the device sampler then draws the same numbers
  virtual bool philox_seed(uint64_t*) const { return false; }
};
class PhiloxDecider final : public Decider {
 public:
  explicit PhiloxDecider(uint64_t seed) : seed_(seed) {}
  bool coin(double a, int32_t pos, int32_t node, int32_t draw) override;
  int32_t pick(const Dist& d, int32_t pos, int32_t node, int32_t draw, Draw use) override;
  bool philox_seed(uint64_t* s) const override {
    *s = seed_;
    return true;
  }

 private:
  uint64_t seed_;
};

struct AcceptResult {
  std::vector<int32_t> path;    // accepted draft nodes (root excluded), in order
  std::vector<int32_t> tokens;  // tokens produced: the accepted drafts' tokens + one final token
  bool final_from_residual = false;  // the final token came after a rejection (else: no proposals / leaf)
  int32_t rejections = 0;
};

// Target distribution p at a node (from the verify row's logits and the node's sampler state).
using TargetFn = std::function<const Dist&(int32_t node)>;

// Walk the tree from the root: at each node test its proposals against p, move to the accepted child, and finish
// with one token from the residual / p. Pruned children are skipped.
AcceptResult verify_tree(const DraftTree& t, const TargetFn& target, Decider& dec);

// relaxed acceptance (lossy opt-in, greedy targets only): at each node the
// drafted child equal to the row's argmax is accepted, else the first drafted child (node order) that is in the row's
// top 20 with exp(z'(t) - z'max) >= R; with no such child the argmax is the final token. zrow(v) = node v's row logits
// after the request's mask and penalties (T = 1). AcceptResult::rejections counts the relaxed acceptances (drafts that
// were not the argmax) here. If `is_protected` is provided, tokens for which it returns true are never accepted via
// relaxed matching over a different argmax AND never overridden when they are the true argmax.
AcceptResult verify_relaxed(const DraftTree& t, const std::function<std::vector<float>(int32_t node)>& zrow, double R,
                            std::optional<bool> mtp3_runner_up_override = std::nullopt,
                            const std::function<bool(int32_t)>& is_protected = {});

// q-only pruning (rule 2b): keep tokens with q(t) >= ratio * max q, renormalised.
Dist prune_min_p(const Dist& q, float ratio);

}  // namespace vx::spec
