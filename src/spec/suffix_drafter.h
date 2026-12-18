#pragma once
// suffix_drafter.h - 0-ms Online Longest-Suffix + MTP Hybrid Speculative Drafter (Patch 10b-v2).
//
// 100% lossless: every proposed token is verified by the exact target model in verify().
// Automatically disabled in Exact / Reproducible / Sampled / Shaped / PP-L1-PW modes.

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdlib>
#include <vector>

#include "spec/tree.h"

namespace vx::spec {

inline int env_suffix_draft_mode() {
  static const int v = [] {
    const char* s = std::getenv("VX_SUFFIX_DRAFT");
    return (s && *s) ? std::atoi(s) : 1;
  }();
  return v;
}

inline int env_suffix_take_m() {
  static const int v = [] {
    const char* s = std::getenv("VX_SUFFIX_TAKE_M");
    return (s && *s) ? std::max(2, std::atoi(s)) : 999;
  }();
  return v;
}

inline int env_suffix_agree_m() {
  static const int v = [] {
    const char* s = std::getenv("VX_SUFFIX_AGREE_M");
    return (s && *s) ? std::max(2, std::atoi(s)) : 999;
  }();
  return v;
}

inline int env_suffix_pad_m() {
  static const int v = [] {
    const char* s = std::getenv("VX_SUFFIX_PAD_M");
    return (s && *s) ? std::max(2, std::atoi(s)) : 2;
  }();
  return v;
}

inline int env_suffix_burst16() {
  static const int v = [] {
    const char* s = std::getenv("VX_SUFFIX_BURST16");
    return (s && *s) ? std::atoi(s) : 0;
  }();
  return v;
}

inline int env_suffix_min_burst() {
  static const int v = [] {
    const char* s = std::getenv("VX_SUFFIX_MIN_BURST");
    return (s && *s) ? std::max(8, std::atoi(s)) : 10;
  }();
  return v;
}

struct SuffixMatch {
  int m = 0;       // exact matched suffix length
  int hits = 0;    // occurrences matching at length == m
  int len = 0;     // continuation length emitted (<= 24)
  std::array<int32_t, 24> toks{};
};

inline SuffixMatch find_longest_suffix(const std::vector<int32_t>& hist, const int32_t* chain, int chain_len,
                                       int max_ext, int vocab, int32_t eos_tok, int min_m = 2) {
  SuffixMatch res;
  if (max_ext <= 0 || chain_len <= 0) return res;
  const int capped_ext = std::min(max_ext, static_cast<int>(res.toks.size()));
  constexpr int kMaxWin = 4096;
  const int h_total = static_cast<int>(hist.size());
  const int h_keep = std::min(h_total, std::max(0, kMaxWin - chain_len));
  const int h_off = h_total - h_keep;
  const int L = h_keep + chain_len;
  if (L < min_m + 1) return res;

  thread_local std::vector<int32_t> buf;
  buf.resize(static_cast<size_t>(L));
  if (h_keep > 0) std::copy(hist.begin() + h_off, hist.end(), buf.begin());
  for (int j = 0; j < chain_len; ++j) buf[static_cast<size_t>(h_keep + j)] = chain[j];

  const int32_t* s = buf.data();
  const int end = L - 1;
  const int32_t t0 = s[end];
  const int32_t t1 = s[end - 1];

  int best_m = min_m - 1;
  int best_p = -1;
  int best_hits = 0;

  for (int p = end - 1; p >= 1; --p) {
    if (s[p] != t0 || s[p - 1] != t1) continue;
    int m = 2;
    const int lim = std::min(32, p + 1);
    while (m < lim && s[p - m] == s[end - m]) ++m;
    if (m > best_m) {
      best_m = m;
      best_p = p;
      best_hits = 1;
    } else if (m == best_m) {
      ++best_hits;
    }
  }

  if (best_p < 0 || best_m < min_m) return res;

  res.m = best_m;
  res.hits = best_hits;
  const int period = end - best_p;
  int out_len = 0;
  for (int j = 0; j < capped_ext; ++j) {
    const int idx = (best_p + 1 + j <= end) ? (best_p + 1 + j) : (best_p + 1 + (j % period));
    const int32_t tk = s[idx];
    if (tk < 0 || tk >= vocab) break;
    res.toks[static_cast<size_t>(out_len++)] = tk;
    if (eos_tok >= 0 && tk == eos_tok) break;
  }
  res.len = out_len;
  return res;
}

// Finalize any pending pruned leaf on a linear chain DraftTree copied mid-build from TreeBuilder,
// then append `n_toks` deterministic chain nodes with exact TreeBuilder invariants:
//   - parent.children.push_back(idx)
//   - parent.order.push_back(idx)   (CHILD NODE INDEX, NOT token id!)
//   - node.id = idx, node.pruned = false, node.kind = Deterministic
//   - t.inclusion.push_back(idx)
inline int append_chain_suffix(DraftTree& t, const int32_t* toks, int n_toks, double step_q = 0.99) {
  if (t.nodes.empty()) return 0;
  // Walk the linear chain from root (0), unpruning any single pending TreeBuilder leaf along the chain.
  int32_t cur = 0;
  while (true) {
    int32_t next = -1;
    for (int32_t c : t.nodes[static_cast<size_t>(cur)].children) {
      if (c > 0 && static_cast<size_t>(c) < t.nodes.size()) {
        next = c;
        break;
      }
    }
    if (next < 0) break;
    auto& cn = t.nodes[static_cast<size_t>(next)];
    if (cn.pruned) {
      cn.pruned = false;
      cn.kind = ProposalMode::Deterministic;
      auto& par = t.nodes[static_cast<size_t>(cur)];
      par.kind = ProposalMode::Deterministic;
      if (std::find(par.order.begin(), par.order.end(), next) == par.order.end()) par.order.push_back(next);
      if (std::find(t.inclusion.begin(), t.inclusion.end(), next) == t.inclusion.end()) t.inclusion.push_back(next);
    }
    cur = next;
  }
  if (n_toks <= 0) return 0;

  int added = 0;
  for (int j = 0; j < n_toks; ++j) {
    const int32_t tk = toks[j];
    const int32_t idx = static_cast<int32_t>(t.nodes.size());
    const int32_t par_depth = t.nodes[static_cast<size_t>(cur)].depth;
    const double par_pq = t.nodes[static_cast<size_t>(cur)].path_q;
    t.nodes[static_cast<size_t>(cur)].expanded = true;
    t.nodes[static_cast<size_t>(cur)].kind = ProposalMode::Deterministic;
    t.nodes[static_cast<size_t>(cur)].children.push_back(idx);
    t.nodes[static_cast<size_t>(cur)].order.push_back(idx);  // child node index!

    DraftNode nd;
    nd.token = tk;
    nd.parent = cur;
    nd.depth = par_depth + 1;
    nd.id = idx;
    nd.path_q = par_pq * step_q;
    nd.kind = ProposalMode::Deterministic;
    nd.pruned = false;
    nd.expanded = false;
    t.nodes.push_back(std::move(nd));
    t.inclusion.push_back(idx);
    cur = idx;
    ++added;
  }
  return added;
}

// Extract the linear chain tokens from root (0) walking children[0] (including pending leaf if present).
inline int extract_chain_tokens(const DraftTree& t, std::array<int32_t, 48>& out_chain, bool include_pruned = true) {
  if (t.nodes.empty()) return 0;
  int n = 0;
  int32_t cur = 0;
  while (cur >= 0 && static_cast<size_t>(cur) < t.nodes.size() && n < static_cast<int>(out_chain.size())) {
    if (cur > 0 && !include_pruned && t.nodes[static_cast<size_t>(cur)].pruned) break;
    out_chain[static_cast<size_t>(n++)] = t.nodes[static_cast<size_t>(cur)].token;
    int32_t next = -1;
    for (int32_t c : t.nodes[static_cast<size_t>(cur)].children) {
      if (c > 0 && static_cast<size_t>(c) < t.nodes.size() && (include_pruned || !t.nodes[static_cast<size_t>(c)].pruned)) {
        next = c;
        break;
      }
    }
    cur = next;
  }
  return n;
}

// Build a standalone linear DraftTree from a SuffixMatch with full TreeBuilder invariants
// (parent.children, parent.order, nd.pruned=false, and t.inclusion populated for every drafted node).
inline DraftTree build_suffix_draft_tree(int32_t root_token, int32_t root_pos, const SuffixMatch& sm,
                                         double step_q = 0.96) {
  DraftTree t;
  t.root_pos = root_pos;
  DraftNode root;
  root.token = root_token;
  root.parent = -1;
  root.depth = 0;
  root.id = 0;
  root.path_q = 1.0;
  root.kind = ProposalMode::Deterministic;
  root.expanded = (sm.len > 0);
  t.nodes.push_back(std::move(root));
  double pq = 1.0;
  for (int c = 0; c < sm.len; ++c) {
    const int32_t parent_idx = c;
    const int32_t node_idx = c + 1;
    pq *= step_q;
    t.nodes[static_cast<size_t>(parent_idx)].children.push_back(node_idx);
    t.nodes[static_cast<size_t>(parent_idx)].order.push_back(node_idx);
    t.nodes[static_cast<size_t>(parent_idx)].expanded = true;
    DraftNode nd;
    nd.token = sm.toks[static_cast<size_t>(c)];
    nd.parent = parent_idx;
    nd.depth = node_idx;
    nd.id = node_idx;
    nd.path_q = pq;
    nd.kind = ProposalMode::Deterministic;
    nd.pruned = false;
    nd.expanded = false;
    t.nodes.push_back(std::move(nd));
    t.inclusion.push_back(node_idx);
  }
  return t;
}

inline int target_bucket_of_rows(int rows) {
  if (rows <= 1) return 1;
  if (rows <= 2) return 2;
  if (rows <= 3) return 3;
  if (rows <= 4) return 4;
  if (rows <= 8) return 8;
  return ((rows + 7) / 8) * 8;
}

inline bool env_suffix_cross_req() {
  static const bool v = [] {
    const char* s = std::getenv("VX_SUFFIX_CROSS_REQ");
    return !s || !*s || std::atoi(s) != 0;
  }();
  return v;
}

// Suffix Decoding 2.0 (Arctic Inference-style O(1) Hashed 256K Suffix Pool):
// - Indexes up to 262,144 tokens across active 64K prompts AND cross-request history (~3.25 MB RAM, lazy-allocated).
// - O(1) 3-gram hash lookup (<= 32 hops, < 2 us per step regardless of prompt length).
// - Strict owner tagging (slot + generation) prevents continuation bleed across request boundaries or reused slots.
// - Adaptive Arctic continuation length: L = min(max_ext, clamp(2 * match_len, 3, 15)).
// - 100% lossless: every proposed token is verified by the exact target model (works at T=0 and T>0, with or without drafter).
class SharedSuffixPool {
 public:
  static constexpr uint32_t kRingSize = 1u << 18;      // 262,144 tokens
  static constexpr uint32_t kRingMask = kRingSize - 1u;
  static constexpr uint32_t kHashSize = 1u << 16;      // 65,536 3-gram buckets
  static constexpr uint32_t kHashMask = kHashSize - 1u;
  static constexpr int kMaxWalk = 32;
  static constexpr int kMaxMatchLen = 32;

  void clear() {
    write_pos_ = 0;
    if (!head_.empty()) std::fill(head_.begin(), head_.end(), 0);
    if (!owner_.empty()) std::fill(owner_.begin(), owner_.end(), 0u);
    slot_synced_gen_.clear();
    slot_synced_len_.clear();
    slot_synced_shareable_.clear();
  }

  static uint32_t pack_owner(int slot, uint64_t gen, bool shareable = true) noexcept {
    const uint32_t g22 = static_cast<uint32_t>(gen & 0x3FFFFFull);
    const uint32_t s8 = static_cast<uint32_t>(slot & 0xFF);
    return (g22 << 10) | (s8 << 2) | (shareable ? 2u : 0u) | 1u;
  }

  static uint32_t hash3(int32_t a, int32_t b, int32_t c) noexcept {
    uint64_t h = (static_cast<uint64_t>(static_cast<uint32_t>(a)) * 0x9E3779B97F4A7C15ull) ^
                 (static_cast<uint64_t>(static_cast<uint32_t>(b)) * 0xBF58476D1CE4E5B9ull) ^
                 (static_cast<uint64_t>(static_cast<uint32_t>(c)) * 0x94D049BB133111EBull);
    h ^= h >> 30;
    h *= 0xBF58476D1CE4E5B9ull;
    h ^= h >> 27;
    return static_cast<uint32_t>(h) & kHashMask;
  }

  void ensure_alloc() {
    if (!ring_.empty()) return;
    ring_.assign(kRingSize, -1);
    prev_.assign(kRingSize, 0);
    owner_.assign(kRingSize, 0u);
    head_.assign(kHashSize, 0);
  }

  void ingest(int slot, uint64_t gen, const int32_t* toks, size_t n, bool shareable = true) {
    if (!toks || n == 0) return;
    ensure_alloc();
    if (write_pos_ > 0x70000000) clear();
    const uint32_t own = pack_owner(slot, gen, shareable);
    for (size_t i = 0; i < n; ++i) {
      const int32_t tk = toks[i];
      if (tk < 0) continue;
      const int32_t pos = ++write_pos_;
      const uint32_t idx = static_cast<uint32_t>(pos) & kRingMask;
      ring_[idx] = tk;
      owner_[idx] = own;
      prev_[idx] = 0;
      if (pos >= 3) {
        const uint32_t i1 = static_cast<uint32_t>(pos - 1) & kRingMask;
        const uint32_t i2 = static_cast<uint32_t>(pos - 2) & kRingMask;
        if (owner_[i1] == own && owner_[i2] == own) {
          const uint32_t h = hash3(ring_[i2], ring_[i1], tk);
          prev_[idx] = head_[h];
          head_[h] = pos;
        }
      }
    }
  }

  // Ensures `hist` for `(slot, gen)` has been ingested into the pool (handles Radix/snapshot restores transparently).
  void sync_slot_history(int slot, uint64_t gen, const std::vector<int32_t>& hist, bool shareable = true) {
    if (slot < 0 || hist.empty()) return;
    const size_t sidx = static_cast<size_t>(slot);
    if (sidx >= slot_synced_gen_.size()) {
      slot_synced_gen_.resize(sidx + 1, 0ull);
      slot_synced_len_.resize(sidx + 1, 0u);
      slot_synced_shareable_.resize(sidx + 1, 1u);
    }
    const uint8_t sh_u8 = shareable ? 1u : 0u;
    if (slot_synced_gen_[sidx] != gen || slot_synced_shareable_[sidx] != sh_u8 || hist.size() < slot_synced_len_[sidx]) {
      slot_synced_gen_[sidx] = gen;
      slot_synced_len_[sidx] = 0;
      slot_synced_shareable_[sidx] = sh_u8;
    }
    const size_t have = slot_synced_len_[sidx];
    if (hist.size() > have) {
      // Cap initial single-shot ingest to last 65,536 tokens so ultra-long prompts stay bounded in <0.6 ms.
      const size_t start = (have == 0 && hist.size() > 65536u) ? (hist.size() - 65536u) : have;
      ingest(slot, gen, hist.data() + start, hist.size() - start, shareable);
      slot_synced_len_[sidx] = hist.size();
    }
  }

  SuffixMatch query(int slot, uint64_t gen, const std::vector<int32_t>& hist,
                    const int32_t* chain, int chain_len, int max_ext, int vocab, int32_t eos_tok,
                    int min_m = 3, bool allow_cross_req = true, bool adaptive_len = true,
                    bool my_shareable = true) const {
    SuffixMatch res;
    if (max_ext <= 0 || ring_.empty() || write_pos_ < 4) return res;
    const int capped_ext = std::min(max_ext, static_cast<int>(res.toks.size()));
    const int req_min_m = std::max(3, min_m);

    // Assemble trailing <= 32 query tokens from `hist` + `chain[0..chain_len-1]`.
    std::array<int32_t, kMaxMatchLen> q{};
    int qlen = 0;
    const int c_take = std::min(std::max(0, chain_len), kMaxMatchLen);
    const int h_need = kMaxMatchLen - c_take;
    const int h_sz = static_cast<int>(hist.size());
    const int h_take = std::min(h_sz, h_need);
    const int h_off = h_sz - h_take;
    for (int i = 0; i < h_take; ++i) q[static_cast<size_t>(qlen++)] = hist[static_cast<size_t>(h_off + i)];
    for (int i = 0; i < c_take; ++i) q[static_cast<size_t>(qlen++)] = chain[chain_len - c_take + i];
    if (qlen < req_min_m) return res;

    const uint32_t my_own = pack_owner(slot, gen, my_shareable);
    const int32_t min_valid = std::max<int32_t>(1, write_pos_ - static_cast<int32_t>(kRingSize) + kMaxMatchLen + 4);
    const uint32_t h = hash3(q[static_cast<size_t>(qlen - 3)], q[static_cast<size_t>(qlen - 2)], q[static_cast<size_t>(qlen - 1)]);

    int best_m = req_min_m - 1;
    int best_score = -1;
    int32_t best_p = -1;
    uint32_t best_own = 0;
    int best_hits = 0;

    int32_t p = head_[h];
    for (int walk = 0; walk < kMaxWalk && p >= min_valid; ++walk) {
      const uint32_t pidx = static_cast<uint32_t>(p) & kRingMask;
      const int32_t next_p = prev_[pidx];
      const uint32_t own = owner_[pidx];
      if (own != 0u && (own == my_own || (allow_cross_req && (own & 2u) != 0u)) && p + 1 <= write_pos_) {
        const uint32_t nidx = static_cast<uint32_t>(p + 1) & kRingMask;
        if (owner_[nidx] == own && ring_[pidx] == q[static_cast<size_t>(qlen - 1)]) {
          const uint32_t p1 = static_cast<uint32_t>(p - 1) & kRingMask;
          const uint32_t p2 = static_cast<uint32_t>(p - 2) & kRingMask;
          if (p - 2 >= min_valid && owner_[p1] == own && owner_[p2] == own &&
              ring_[p1] == q[static_cast<size_t>(qlen - 2)] &&
              ring_[p2] == q[static_cast<size_t>(qlen - 3)]) {
            int m = 3;
            while (m < qlen && (p - m) >= min_valid) {
              const uint32_t pm = static_cast<uint32_t>(p - m) & kRingMask;
              if (owner_[pm] != own || ring_[pm] != q[static_cast<size_t>(qlen - 1 - m)]) break;
              ++m;
            }
            if (m >= req_min_m) {
              const int sc = m * 2 + (own == my_own ? 1 : 0);
              if (sc > best_score) {
                best_score = sc;
                best_m = m;
                best_p = p;
                best_own = own;
                best_hits = 1;
              } else if (m == best_m) {
                ++best_hits;
              }
            }
          }
        }
      }
      if (next_p >= p) break;
      p = next_p;
    }

    if (best_p < 0 || best_m < req_min_m) return res;

    res.m = best_m;
    res.hits = best_hits;
    const int emit_cap = adaptive_len ? std::min(capped_ext, std::max(3, std::min(15, best_m * 2))) : capped_ext;
    int out_len = 0;
    for (int j = 0; j < emit_cap; ++j) {
      const int32_t cp = best_p + 1 + j;
      if (cp > write_pos_) break;
      const uint32_t cidx = static_cast<uint32_t>(cp) & kRingMask;
      if (owner_[cidx] != best_own) break;
      const int32_t tk = ring_[cidx];
      if (tk < 0 || tk >= vocab) break;
      res.toks[static_cast<size_t>(out_len++)] = tk;
      if (eos_tok >= 0 && tk == eos_tok) break;
    }
    res.len = out_len;
    return res;
  }

 private:
  int32_t write_pos_ = 0;
  std::vector<int32_t> ring_;
  std::vector<int32_t> prev_;
  std::vector<uint32_t> owner_;
  std::vector<int32_t> head_;
  std::vector<uint64_t> slot_synced_gen_;
  std::vector<size_t> slot_synced_len_;
  std::vector<uint8_t> slot_synced_shareable_;
};

}  // namespace vx::spec
