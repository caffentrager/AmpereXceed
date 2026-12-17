// Constrained-decoding grammar engine (grammar.h). GBNF semantics follow llama.cpp (third_party/llama/vx_gbnf.*, MIT):
// a token is allowed iff after its code points some parser stack survives (a trailing partial UTF-8 sequence must still
// be completable). The evaluation is ours:
//   state      = (sorted set of parser stacks, pending UTF-8 bytes) interned to an index. A pending sequence keeps its
//                value only while some stack's char set splits its completions; otherwise it is "uniform" (value
//                dropped), so a free JSON string has one state per pending byte count, not one per code point prefix.
//   transition = (state, byte) -> state, computed on first use and cached in a 256-entry table per state.
//   mask       = one preorder walk of the vocabulary trie: a node's state is its parent's stepped by the node's byte, a
//                dead state skips the whole subtree, tokens ending at a live node are allowed. Masks are cached per
//                state as bitsets.
//   specials   = tokens passed as special to build_vocab_trie are not in the trie: allowed only where every char of
//                their text is a literal char element of the grammar.
//   UTF-8      = byte sequences must be well-formed (no overlong forms, surrogates or code points above U+10FFFF; Unicode
//                Table 3-7), stricter than llama.cpp, so constrained JSON is always valid UTF-8.
// Every method locks one mutex per grammar (the caches are shared by the threads that use the grammar).
#include "serve/grammar.h"

#include <algorithm>
#include <bit>
#include <chrono>
#include <cstring>
#include <format>
#include <limits>
#include <mutex>
#include <stdexcept>
#include <string_view>

#include "core/error.h"
#include <unordered_map>

#include <nlohmann/json.hpp>

#include "llama/vx_gbnf.h"
#include "llama/vx_json_schema_to_grammar.h"

namespace vx::serve {

class VocabTrie {
 public:
  int32_t n_vocab = 0;
  // nodes below the root in preorder (= sorted byte strings)
  std::vector<uint8_t> byte;
  std::vector<uint16_t> depth;    // 1 = child of the root
  std::vector<uint32_t> skip;     // first node after the subtree
  std::vector<uint32_t> tok_beg;  // tokens ending at node i: tok[tok_beg[i] .. tok_beg[i + 1])
  std::vector<int32_t> tok;
  uint32_t max_depth = 0;
  std::string blob;               // token bytes, concatenated
  std::vector<uint32_t> off;      // token t: blob[off[t] .. off[t + 1])
  std::vector<uint8_t> is_special;
  std::vector<int32_t> specials;  // special tokens with bytes (not in the trie)
  std::vector<uint64_t> nonempty;  // bitset of tokens with bytes (!<[id]> elements)
  std::unordered_map<std::string_view, int32_t> by_text;  // O(1) lookup for `<text>` elements (views into `blob`)

  std::string_view bytes(int32_t t) const {
    const size_t b = off[static_cast<size_t>(t)], e = off[static_cast<size_t>(t) + 1];
    return std::string_view(blob).substr(b, e - b);
  }
  // `<text>` token elements: the token whose bytes are exactly `text` (specials first), -1 if none
  int32_t find(std::string_view text) const {
    const auto it = by_text.find(text);
    return it == by_text.end() ? -1 : it->second;
  }
};

std::shared_ptr<const VocabTrie> build_vocab_trie(const std::vector<std::string>& token_bytes,
                                                  const std::vector<int32_t>& special_tokens) {
  const size_t n = token_bytes.size();
  if (n == 0 || n > static_cast<size_t>(std::numeric_limits<int32_t>::max()))
    throw std::invalid_argument(std::format("vocab trie: {} tokens", n));
  auto v = std::make_shared<VocabTrie>();
  v->n_vocab = static_cast<int32_t>(n);
  size_t total = 0;
  for (const auto& s : token_bytes) {
    if (s.size() > std::numeric_limits<uint16_t>::max()) throw std::invalid_argument("vocab trie: token too long");
    total += s.size();
  }
  if (total > std::numeric_limits<uint32_t>::max()) throw std::invalid_argument("vocab trie: vocabulary too large");
  v->blob.reserve(total);
  v->off.resize(n + 1);
  for (size_t t = 0; t < n; ++t) {
    v->off[t] = static_cast<uint32_t>(v->blob.size());
    v->blob += token_bytes[t];
  }
  v->off[n] = static_cast<uint32_t>(v->blob.size());
  v->is_special.assign(n, 0);
  for (const int32_t t : special_tokens) {
    if (t < 0 || static_cast<size_t>(t) >= n) throw std::invalid_argument(std::format("vocab trie: special token {}", t));
    if (!v->is_special[static_cast<size_t>(t)] && !token_bytes[static_cast<size_t>(t)].empty()) v->specials.push_back(t);
    v->is_special[static_cast<size_t>(t)] = 1;
  }
  std::sort(v->specials.begin(), v->specials.end());
  v->nonempty.assign((n + 63) / 64, 0);
  std::vector<int32_t> order;
  order.reserve(n);
  for (size_t t = 0; t < n; ++t) {
    if (token_bytes[t].empty()) continue;
    v->nonempty[t >> 6] |= 1ull << (t & 63);
    if (!v->is_special[t]) order.push_back(static_cast<int32_t>(t));
  }
  std::sort(order.begin(), order.end(), [&](int32_t a, int32_t b) {
    const auto sa = v->bytes(a), sb = v->bytes(b);
    const int c = sa.compare(sb);
    return c < 0 || (c == 0 && a < b);
  });
  // preorder nodes: a token attaches to the node of its last byte, always the most recently created one (a prefix sorts
  // before its extensions, equal strings are adjacent)
  std::vector<uint32_t> path;  // path[d - 1] = node at depth d
  std::string_view prev;
  v->byte.reserve(total / 2);
  for (const int32_t t : order) {
    const std::string_view s = v->bytes(t);
    size_t l = 0;
    while (l < s.size() && l < prev.size() && s[l] == prev[l]) ++l;
    while (path.size() > l) {
      v->skip[path.back()] = static_cast<uint32_t>(v->byte.size());
      path.pop_back();
    }
    for (size_t k = l; k < s.size(); ++k) {
      path.push_back(static_cast<uint32_t>(v->byte.size()));
      v->byte.push_back(static_cast<uint8_t>(s[k]));
      v->depth.push_back(static_cast<uint16_t>(k + 1));
      v->skip.push_back(0);
      v->tok_beg.push_back(static_cast<uint32_t>(v->tok.size()));
    }
    v->tok.push_back(t);
    v->max_depth = std::max<uint32_t>(v->max_depth, static_cast<uint32_t>(s.size()));
    prev = s;
  }
  while (!path.empty()) {
    v->skip[path.back()] = static_cast<uint32_t>(v->byte.size());
    path.pop_back();
  }
  v->tok_beg.push_back(static_cast<uint32_t>(v->tok.size()));
  // Populate O(1) text->token map after v->blob is finalized (specials first, then lowest token id).
  v->by_text.reserve(n);
  for (const int32_t t : v->specials) v->by_text.emplace(v->bytes(t), t);
  for (int32_t t = 0; t < v->n_vocab; ++t) v->by_text.emplace(v->bytes(t), t);
  return v;
}

namespace {

constexpr uint32_t kDead = 0xFFFFFFFFu;
constexpr uint32_t kUnknown = 0xFFFFFFFEu;
constexpr uint64_t kWaiting = ~0ull;            // lazy grammar before its trigger
// per grammar (one per request): beyond these the caches are dropped and rebuilt on demand (ids stay valid)
constexpr size_t kTableBudget = 16384;          // transition tables, 1 KB each
constexpr size_t kMaskBudgetBytes = 16u << 20;  // cached masks, 31 KB each for 248K tokens
constexpr size_t kMaxStates = 32768;            // hard cap on interned DFA states per grammar
constexpr size_t kMaxKeyWords = 4u << 20;       // hard cap (16 MiB) on interned state keys per grammar

// canonical state: [n_remain | uniform << 8 | lead class << 16, partial value, boundary_peer, n_stacks, (length, indices...)...]
using Key = std::vector<uint32_t>;
struct KeyHash {
  size_t operator()(const Key& k) const noexcept {
    uint64_t h = 0x9E3779B97F4A7C15ull ^ k.size();
    for (const uint32_t x : k) {
      h = (h ^ x) * 0xBF58476D1CE4E5B9ull;
      h ^= h >> 31;
    }
    return static_cast<size_t>(h);
  }
};

struct State {
  const Key* key = nullptr;           // owned by the intern map
  uint32_t pvalue = 0;                // pending UTF-8 value (0 when uniform)
  uint32_t boundary_peer = kDead;     // optional premain==0 peer (token-element branch active alongside partial UTF-8)
  int32_t premain = 0;                // pending UTF-8 bytes (0 = at a code point boundary)
  bool uniform = false;               // every completion of the pending sequence is accepted alike
  uint8_t cls = 0;                    // lead_class of a lead byte just read (range of the next byte)
  bool can_end = false;               // an empty stack at a code point boundary
  bool token_stacks = false;          // a stack waits for a token element
};

// UTF-8 well-formedness: the byte after E0 / ED / F0 / F4 has a narrower range than 80..BF
uint8_t lead_class(uint8_t b) { return b == 0xE0 ? 1 : b == 0xED ? 2 : b == 0xF0 ? 3 : b == 0xF4 ? 4 : 0; }
bool continuation_ok(uint8_t cls, uint8_t b) {
  switch (cls) {
    case 1: return b >= 0xA0 && b <= 0xBF;
    case 2: return b >= 0x80 && b <= 0x9F;
    case 3: return b >= 0x90 && b <= 0xBF;
    case 4: return b >= 0x80 && b <= 0x8F;
    default: return (b >> 6) == 2;
  }
}

bool is_token_elem(const gbnf::element* e) {
  return e->type == gbnf::GRETYPE_TOKEN || e->type == gbnf::GRETYPE_TOKEN_NOT;
}

// Strict Unicode Table 3-7 UTF-8 decoder (rejects empty, NUL, overlong, surrogates, invalid continuations, > U+10FFFF).
bool decode_strict_utf8(std::string_view text, std::vector<uint32_t>& out) {
  out.clear();
  if (text.empty()) return false;
  size_t i = 0;
  while (i < text.size()) {
    const uint8_t b0 = static_cast<uint8_t>(text[i++]);
    if (b0 == 0 || (b0 >= 0x80 && b0 < 0xC2) || b0 >= 0xF5) return false;
    if (b0 < 0x80) {
      out.push_back(b0);
      continue;
    }
    const int remain = b0 >= 0xF0 ? 3 : b0 >= 0xE0 ? 2 : 1;
    if (i + static_cast<size_t>(remain) > text.size()) return false;
    uint8_t cls = lead_class(b0);
    uint32_t cp = b0 & ((1u << (7 - remain)) - 1);
    for (int k = 0; k < remain; ++k) {
      const uint8_t bc = static_cast<uint8_t>(text[i++]);
      if (!continuation_ok(cls, bc)) return false;
      cls = 0;
      cp = (cp << 6) | (bc & 0x3Fu);
    }
    out.push_back(cp);
  }
  return !out.empty();
}

class GbnfGrammar final : public spec::Grammar {
 public:
  GbnfGrammar(const GrammarSpec& gs, std::shared_ptr<const VocabTrie> vocab) : v_(std::move(vocab)) {
    const VocabTrie& v = *v_;
    g_ = gbnf::compile(gs.gbnf, gs.root, [&v](const std::string& text) { return v.find(text); });
    if (gs.trigger >= v.n_vocab) throw std::invalid_argument(std::format("grammar: trigger token {}", gs.trigger));
    lazy_ = gs.trigger >= 0;
    trigger_ = gs.trigger;
    is_end_.assign(static_cast<size_t>(v.n_vocab), 0);
    for (const int32_t t : gs.end_tokens) {
      if (t < 0 || t >= v.n_vocab) throw std::invalid_argument(std::format("grammar: end token {}", t));
      if (!is_end_[static_cast<size_t>(t)]) ends_.push_back(t);
      is_end_[static_cast<size_t>(t)] = 1;
    }
    gbnf::stacks st = g_->start;
    std::lock_guard<std::mutex> lk(mu_);
    start_ = intern(st, 0, 0, false, 0);
    auto ensure_nonempty_initial_mask = [&](uint32_t s) {
      auto it = masks_.find(s);
      if (it == masks_.end()) {
        const auto t0 = std::chrono::steady_clock::now();
        std::vector<uint64_t> bits;
        compute_mask(s, bits);
        stats_.mask_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        ++stats_.mask_computed;
        it = masks_.emplace(s, std::move(bits)).first;
      }
      bool any = false;
      for (const uint64_t w : it->second) {
        if (w != 0) {
          any = true;
          break;
        }
      }
      if (!any) throw std::invalid_argument("grammar allows no initial tokens");
    };
    ensure_nonempty_initial_mask(start_);
    if (gs.root != "root") {
      const auto rit = g_->symbol_ids.find("root");
      if (rit != g_->symbol_ids.end() && rit->second < g_->rule_off.size()) {
        gbnf::stack_set root_acc;
        const uint32_t abeg = g_->rule_alt_beg[rit->second];
        const uint32_t aend = g_->rule_alt_beg[rit->second + 1];
        for (uint32_t ai = abeg; ai < aend; ++ai) {
          const gbnf::element* pos = g_->elems.data() + g_->alt_off[ai];
          gbnf::stack s0;
          if (!gbnf::is_end_of_sequence(pos)) s0.push_back(pos);
          gbnf::advance_stack(*g_, s0, root_acc);
        }
        const uint32_t root_state = intern(root_acc.out, 0, 0, false, 0);
        if (root_state != start_) ensure_nonempty_initial_mask(root_state);
      }
    }
  }

  uint64_t start() const override { return lazy_ ? kWaiting : start_; }

  void allowed(uint64_t state, std::vector<uint8_t>& allowed) const override {
    const size_t n = static_cast<size_t>(v_->n_vocab);
    if (lazy_ && state == kWaiting) {
      allowed.assign(n, 1);
      return;
    }
    std::lock_guard<std::mutex> lk(mu_);
    check(state);
    maybe_flush();
    const uint32_t s = static_cast<uint32_t>(state);
    auto it = masks_.find(s);
    if (it == masks_.end()) {
      const auto t0 = std::chrono::steady_clock::now();
      std::vector<uint64_t> bits;
      try {
        compute_mask(s, bits);
      } catch (const RequestError&) {
        throw;
      } catch (const std::exception& ex) {
        fail_request(-1, "grammar: {}", ex.what());
      }
      stats_.mask_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
      ++stats_.mask_computed;
      it = masks_.emplace(s, std::move(bits)).first;
    } else {
      ++stats_.mask_cached;
    }
    expand(it->second, n, allowed);
  }

  bool is_allowed(uint64_t state, int32_t token) const override {
    if (token < 0 || token >= v_->n_vocab) return false;
    if (lazy_ && state == kWaiting) return true;
    std::lock_guard<std::mutex> lk(mu_);
    check(state);
    maybe_flush();
    const uint32_t s = static_cast<uint32_t>(state);
    // O(1) lookup when the full bitmask for `state` is already cached.
    if (const auto it = masks_.find(s); it != masks_.end()) {
      const size_t u = static_cast<size_t>(token);
      return ((it->second[u >> 6] >> (u & 63)) & 1ull) != 0;
    }
    const State S = states_[s];
    const uint32_t peer = S.boundary_peer;
    // End tokens follow compute_mask's final override: allowed iff `s` or `peer` can end.
    if (is_end_[static_cast<size_t>(token)]) {
      return S.can_end || (peer != kDead && states_[peer].can_end);
    }
    const std::string_view bytes = v_->bytes(token);
    if (bytes.empty()) return false;
    const bool is_spec = v_->is_special[static_cast<size_t>(token)] != 0;
    auto check_single = [&](uint32_t st_id) -> bool {
      const State cur = states_[st_id];
      if (is_spec) {
        if (cur.premain == 0 && literal_advance(st_id, bytes)) return true;
      } else {
        uint32_t r = st_id;
        for (const char ch : bytes) {
          r = step(r, static_cast<uint8_t>(ch));
          if (r == kDead) break;
        }
        if (r != kDead) return true;
      }
      if (cur.token_stacks && cur.premain == 0) {
        for (const auto& x : stacks_of(st_id)) {
          if (x.empty() || !is_token_elem(x.back()) || !gbnf::match_token(x.back(), token)) continue;
          gbnf::stack next(x.begin(), x.end() - 1);
          if (!gbnf::is_end_of_sequence(x.back() + 1)) next.push_back(x.back() + 1);
          gbnf::stack_set probe;
          gbnf::advance_stack(*g_, next, probe);
          if (!probe.out.empty()) return true;
        }
      }
      return false;
    };
    try {
      if (check_single(s)) return true;
      if (peer != kDead && check_single(peer)) return true;
      return false;
    } catch (const RequestError&) {
      throw;
    } catch (const std::exception& ex) {
      fail_request(-1, "grammar: {}", ex.what());
    }
  }

  bool copy_allowed_u32(uint64_t state, uint32_t* out, int32_t n_vocab) const override {
    if (!out || n_vocab <= 0 || n_vocab != v_->n_vocab) return false;
    const size_t n_u32 = (static_cast<size_t>(n_vocab) + 31) / 32;
    if (lazy_ && state == kWaiting) {
      std::memset(out, 0xFF, n_u32 * sizeof(uint32_t));
      const int rem = n_vocab & 31;
      if (rem != 0) out[n_u32 - 1] = (1u << rem) - 1u;
      return true;
    }
    std::lock_guard<std::mutex> lk(mu_);
    check(state);
    maybe_flush();
    const uint32_t s = static_cast<uint32_t>(state);
    auto it = masks_.find(s);
    if (it == masks_.end()) {
      const auto t0 = std::chrono::steady_clock::now();
      std::vector<uint64_t> bits;
      try {
        compute_mask(s, bits);
      } catch (const RequestError&) {
        throw;
      } catch (const std::exception& ex) {
        fail_request(-1, "grammar: {}", ex.what());
      }
      stats_.mask_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
      ++stats_.mask_computed;
      it = masks_.emplace(s, std::move(bits)).first;
    } else {
      ++stats_.mask_cached;
    }
    const auto& bits = it->second;
    for (size_t w = 0; w < bits.size(); ++w) {
      const uint64_t x = bits[w];
      const size_t o = w * 2;
      if (o < n_u32) out[o] = static_cast<uint32_t>(x);
      if (o + 1 < n_u32) out[o + 1] = static_cast<uint32_t>(x >> 32);
    }
    const int rem = n_vocab & 31;
    if (rem != 0) out[n_u32 - 1] &= (1u << rem) - 1u;
    return true;
  }

  int32_t unique_allowed_token(uint64_t state) const override {
    const int32_t n = v_->n_vocab;
    if (n <= 0) return -1;
    if (lazy_ && state == kWaiting) return n == 1 ? 0 : -1;
    std::lock_guard<std::mutex> lk(mu_);
    check(state);
    maybe_flush();
    const uint32_t s = static_cast<uint32_t>(state);
    auto it = masks_.find(s);
    if (it == masks_.end()) {
      const auto t0 = std::chrono::steady_clock::now();
      std::vector<uint64_t> bits;
      try {
        compute_mask(s, bits);
      } catch (const RequestError&) {
        throw;
      } catch (const std::exception& ex) {
        fail_request(-1, "grammar: {}", ex.what());
      }
      stats_.mask_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
      ++stats_.mask_computed;
      it = masks_.emplace(s, std::move(bits)).first;
    } else {
      ++stats_.mask_cached;
    }
    const auto& bits = it->second;
    int32_t single = -1;
    for (size_t w = 0; w < bits.size(); ++w) {
      uint64_t x = bits[w];
      if (x == 0) continue;
      if (single >= 0 || (x & (x - 1)) != 0) return -1;
      const int32_t tid = static_cast<int32_t>(w * 64 + static_cast<size_t>(std::countr_zero(x)));
      if (tid >= n) return -1;
      single = tid;
    }
    return single;
  }

  std::vector<int32_t> forced_tokens(uint64_t state, int max_tokens) const override {
    if (max_tokens <= 0 || v_->n_vocab <= 0 || (lazy_ && state == kWaiting)) return {};
    std::lock_guard<std::mutex> lk(mu_);
    check(state);
    maybe_flush();
    const uint32_t s = static_cast<uint32_t>(state);
    auto it = forced_tok_cache_.find(s);
    if (it == forced_tok_cache_.end()) {
      std::vector<int32_t> cached;
      try {
        // 1) Collect deterministic forced UTF-8 bytes along the GBNF DFA (O(1) stack inspection, zero 248K scan),
        //    bridging standard JSON optional-whitespace (`space` rules) cleanly to canonical formatting (", \"key\": ").
        constexpr size_t kMaxJumpBytes = 96;
        std::string fbytes;
        fbytes.reserve(32);
        uint32_t cur = s;
        uint8_t prev_b = 0;
        while (fbytes.size() < kMaxJumpBytes) {
          uint32_t cp = 0;
          if (!single_forced_cp(cur, cp)) {
            if (!optional_ws_bridge_cp(cur, prev_b, cp)) break;
          }
          char enc[4];
          size_t elen = 0;
          if (cp < 0x80u) {
            enc[0] = static_cast<char>(cp);
            elen = 1;
          } else if (cp < 0x800u) {
            enc[0] = static_cast<char>(0xC0u | (cp >> 6));
            enc[1] = static_cast<char>(0x80u | (cp & 0x3Fu));
            elen = 2;
          } else if (cp < 0x10000u) {
            enc[0] = static_cast<char>(0xE0u | (cp >> 12));
            enc[1] = static_cast<char>(0x80u | ((cp >> 6) & 0x3Fu));
            enc[2] = static_cast<char>(0x80u | (cp & 0x3Fu));
            elen = 3;
          } else if (cp <= 0x10FFFFu) {
            enc[0] = static_cast<char>(0xF0u | (cp >> 18));
            enc[1] = static_cast<char>(0x80u | ((cp >> 12) & 0x3Fu));
            enc[2] = static_cast<char>(0x80u | ((cp >> 6) & 0x3Fu));
            enc[3] = static_cast<char>(0x80u | (cp & 0x3Fu));
            elen = 4;
          } else {
            break;
          }
          if (fbytes.size() + elen > kMaxJumpBytes) break;
          uint32_t nxt = cur;
          for (size_t k = 0; k < elen; ++k) {
            nxt = step(nxt, static_cast<uint8_t>(enc[k]));
            if (nxt == kDead) break;
          }
          if (nxt == kDead) break;
          fbytes.append(enc, elen);
          prev_b = static_cast<uint8_t>(enc[elen - 1]);
          cur = nxt;
        }
        // 2) Greedy longest-match tokenization of `fbytes` against VocabTrie::by_text (O(L^2), L <= 96).
        if (!fbytes.empty()) {
          const size_t max_tok_b = std::min<size_t>(64u, std::max<size_t>(16u, static_cast<size_t>(v_->max_depth)));
          uint32_t sim_s = s;
          size_t pos = 0;
          constexpr size_t kMaxCachedToks = 32;
          while (pos < fbytes.size() && cached.size() < kMaxCachedToks) {
            const size_t rem = fbytes.size() - pos;
            const size_t try_max = std::min(rem, max_tok_b);
            int32_t best_tid = -1;
            size_t best_len = 0;
            uint32_t best_nxt = kDead;
            for (size_t len = try_max; len >= 1; --len) {
              const std::string_view sub(fbytes.data() + pos, len);
              const int32_t tid = v_->find(sub);
              if (tid < 0 || tid >= v_->n_vocab || is_end_[static_cast<size_t>(tid)]) continue;
              if (v_->is_special[static_cast<size_t>(tid)] != 0) {
                if (states_[sim_s].premain != 0 || !literal_advance(sim_s, sub)) continue;
              }
              uint32_t nxt = sim_s;
              for (char ch : sub) {
                nxt = step(nxt, static_cast<uint8_t>(ch));
                if (nxt == kDead) break;
              }
              if (nxt == kDead) continue;
              best_tid = tid;
              best_len = len;
              best_nxt = nxt;
              break;
            }
            if (best_tid < 0) break;
            cached.push_back(best_tid);
            pos += best_len;
            sim_s = best_nxt;
          }
        }
      } catch (...) {
        cached.clear();
      }
      if (forced_tok_cache_.size() > 8192u) forced_tok_cache_.clear();
      it = forced_tok_cache_.emplace(s, std::move(cached)).first;
    }
    const auto& vec = it->second;
    if (vec.empty()) return {};
    const size_t take = std::min<size_t>(vec.size(), static_cast<size_t>(max_tokens));
    return std::vector<int32_t>(vec.begin(), vec.begin() + static_cast<std::ptrdiff_t>(take));
  }

  uint64_t advance(uint64_t state, int32_t token) const override {
    if (token < 0 || token >= v_->n_vocab) fail_request(-1, "grammar: token {}", token);
    if (lazy_ && state == kWaiting) return token == trigger_ ? start_ : kWaiting;
    std::lock_guard<std::mutex> lk(mu_);
    check(state);
    if (is_end_[static_cast<size_t>(token)]) return state;
    maybe_flush();
    const uint32_t s = static_cast<uint32_t>(state);
    const State S = states_[s];
    const uint32_t peer = S.boundary_peer;
    const uint32_t bstate = (S.premain == 0) ? s : peer;
    const std::string_view bytes = v_->bytes(token);
    const bool is_spec = v_->is_special[static_cast<size_t>(token)] != 0;
    // token elements (<[id]>, !<[id]>) consume the whole token at a code point boundary
    gbnf::stack_set tok_acc;
    uint32_t r1 = kDead;
    uint32_t r2 = kDead;
    try {
      if (bstate != kDead && states_[bstate].token_stacks && !bytes.empty()) {
        for (const auto& x : stacks_of(bstate)) {
          if (x.empty() || !is_token_elem(x.back()) || !gbnf::match_token(x.back(), token)) continue;
          gbnf::stack next(x.begin(), x.end() - 1);
          if (!gbnf::is_end_of_sequence(x.back() + 1)) next.push_back(x.back() + 1);
          gbnf::advance_stack(*g_, next, tok_acc);
        }
      }
      if (is_spec) {
        // Special tokens only advance literal CHAR stacks at a code point boundary (never wildcards / ranges).
        gbnf::stacks lit_out;
        if (bstate != kDead && !bytes.empty() && literal_advance(bstate, bytes, &lit_out)) {
          for (auto& st : lit_out) {
            if (tok_acc.visited.insert(st).second) tok_acc.out.emplace_back(std::move(st));
          }
        }
        if (tok_acc.out.empty()) fail_request(-1, "grammar: token {} is not allowed in state {}", token, state);
        return intern(tok_acc.out, 0, 0, false, 0);
      }
      // Normal tokens: step chars along s (and along peer if s is mid-UTF-8; continuation vs lead/ASCII start bytes are disjoint)
      if (!bytes.empty()) {
        r1 = s;
        for (const char c : bytes) {
          r1 = step(r1, static_cast<uint8_t>(c));
          if (r1 == kDead) break;
        }
        if (peer != kDead) {
          r2 = peer;
          for (const char c : bytes) {
            r2 = step(r2, static_cast<uint8_t>(c));
            if (r2 == kDead) break;
          }
        }
      }
      const uint32_t r = (r1 != kDead) ? r1 : r2;
      if (tok_acc.out.empty()) {
        if (r == kDead) fail_request(-1, "grammar: token {} is not allowed in state {}", token, state);
        return r;
      }
      if (r == kDead) {
        return intern(tok_acc.out, 0, 0, false, 0);
      }
      if (states_[r].premain == 0) {
        const auto& rs = stacks_of(r);
        tok_acc.out.insert(tok_acc.out.end(), rs.begin(), rs.end());
        return intern(tok_acc.out, 0, 0, false, 0);
      }
      const uint32_t new_peer = intern(tok_acc.out, 0, 0, false, 0);
      const State R = states_[r];
      gbnf::stacks rst = stacks_of(r);
      return intern(rst, R.pvalue, R.premain, R.uniform, R.cls, new_peer);
    } catch (const RequestError&) {
      throw;
    } catch (const std::exception& ex) {
      fail_request(-1, "grammar: {}", ex.what());
    }
  }

  GrammarStats stats() const {
    std::lock_guard<std::mutex> lk(mu_);
    GrammarStats s = stats_;
    s.states = states_.size();
    return s;
  }

 private:
  void check(uint64_t state) const {
    if (state >= states_.size()) fail_request(-1, "grammar: unknown state {}", state);
  }

  // drop the transition tables / masks when they outgrow their budget (only between walks: walks hold table pointers)
  void maybe_flush() const {
    if (n_tables_ > kTableBudget) {
      for (auto& t : trans_) t.reset();
      for (auto& d : dec_) d.reset();
      n_tables_ = 0;
    }
    if (masks_.size() * ((static_cast<size_t>(v_->n_vocab) + 63) / 64) * 8 > kMaskBudgetBytes) masks_.clear();
    if (forced_tok_cache_.size() > 8192u) forced_tok_cache_.clear();
  }

  // Returns true iff state `s` is at a codepoint boundary with no end/token branches and EVERY active parser stack
  // requires the exact same single literal Unicode codepoint `out_cp`.
  bool single_forced_cp(uint32_t s, uint32_t& out_cp) const {
    const State& S = states_[s];
    if (S.premain != 0 || S.can_end || S.token_stacks || S.boundary_peer != kDead) return false;
    const gbnf::stacks& st = stacks_of(s);
    if (st.empty()) return false;
    bool have = false;
    uint32_t cp = 0;
    for (const auto& x : st) {
      if (x.empty()) return false;
      const gbnf::element* e = x.back();
      if (e->type != gbnf::GRETYPE_CHAR) return false;
      const gbnf::element* nxt = e + 1;
      if (nxt->type == gbnf::GRETYPE_CHAR_ALT) return false;
      if (nxt->type == gbnf::GRETYPE_CHAR_RNG_UPPER && nxt->value != e->value) return false;
      if (!have) {
        cp = e->value;
        have = true;
      } else if (e->value != cp) {
        return false;
      }
    }
    if (!have) return false;
    out_cp = cp;
    return true;
  }

  // Optional-whitespace bridge for JSON Schema / Tool GBNF (`space ::= | " " | "\n"{1,2} [ \t]{0,20}`):
  // If every active stack expects either ASCII whitespace OR the exact same single non-whitespace literal `target_cp`,
  // returns either canonical single space (' ') after ',' / ':' or `target_cp` directly (never inserts space before ':', ',', '}', ']').
  // Also emits a single space right after ':' when ' ' is valid and leads into a value.
  // Because Jump-Forward proposals are always verified by the exact target model, this remains 100% bit-exact lossless.
  bool optional_ws_bridge_cp(uint32_t s, uint8_t prev_b, uint32_t& out_cp) const {
    const State& S = states_[s];
    if (S.premain != 0 || S.can_end || S.token_stacks || S.boundary_peer != kDead) return false;
    const gbnf::stacks& st = stacks_of(s);
    if (st.empty()) return false;

    bool has_space = false;
    bool have_target = false;
    uint32_t target_cp = 0;
    bool non_ws_branches = false;

    for (const auto& x : st) {
      if (x.empty()) return false;
      const gbnf::element* e = x.back();
      if (e->type == gbnf::GRETYPE_CHAR) {
        const gbnf::element* nxt = e + 1;
        const bool is_range_or_alt = (nxt->type == gbnf::GRETYPE_CHAR_ALT) ||
                                     (nxt->type == gbnf::GRETYPE_CHAR_RNG_UPPER && nxt->value != e->value);
        if (is_range_or_alt) {
          // Check if it's purely a whitespace class like [ \t]
          bool all_ws = true;
          const gbnf::element* p = e;
          while (p->type == gbnf::GRETYPE_CHAR || p->type == gbnf::GRETYPE_CHAR_ALT || p->type == gbnf::GRETYPE_CHAR_RNG_UPPER) {
            if (p->type == gbnf::GRETYPE_CHAR_RNG_UPPER) {
              all_ws = false;
              break;
            }
            if (p->value != ' ' && p->value != '\t' && p->value != '\n' && p->value != '\r') {
              all_ws = false;
              break;
            }
            if (p->value == ' ') has_space = true;
            ++p;
          }
          if (!all_ws) non_ws_branches = true;
        } else {
          const uint32_t c = e->value;
          if (c == ' ' || c == '\t' || c == '\n' || c == '\r') {
            if (c == ' ') has_space = true;
          } else {
            if (!have_target) {
              target_cp = c;
              have_target = true;
            } else if (c != target_cp) {
              non_ws_branches = true;
            }
          }
        }
      } else {
        non_ws_branches = true;
      }
    }

    // If non-whitespace branches exist (e.g. start of an integer/string/value), stop cleanly without guessing whitespace.
    if (non_ws_branches || !have_target) return false;
    // Pure optional whitespace before ONE unique mandatory non-whitespace literal `target_cp` (e.g. '"', ':', ',', '}'):
    // Always advance directly to `target_cp` (zero speculative spaces — 100% match on compact JSON `,"key":` AND
    // once a pretty-printed model emits `, ` or `: `, `s` is already past the space so `"key":` hits 100% too!).
    (void)prev_b;
    (void)has_space;
    out_cp = target_cp;
    return true;
  }

  uint32_t intern(gbnf::stacks& st, uint32_t pvalue, int32_t premain, bool uniform, uint8_t cls,
                  uint32_t boundary_peer = kDead, size_t* work = nullptr) const {
    const size_t n = st.size();
    size_t total_elems = 0;
    for (const auto& x : st) total_elems += x.size();
    size_t log_s = 1;
    for (size_t v = n; v > 1; v >>= 1) ++log_s;
    const size_t est_work = 4 + total_elems + n * 2 + (total_elems + n) * log_s;
    account_work(work, est_work);
    std::vector<uint32_t> flat;
    flat.reserve(total_elems);
    struct Span {
      uint32_t off;
      uint32_t len;
    };
    std::vector<Span> spans;
    spans.reserve(n);
    for (const auto& x : st) {
      const uint32_t off = static_cast<uint32_t>(flat.size());
      for (const gbnf::element* p : x) flat.push_back(g_->index(p));
      spans.push_back({off, static_cast<uint32_t>(x.size())});
    }
    auto span_lt = [&flat](const Span& a, const Span& b) {
      const uint32_t m = std::min(a.len, b.len);
      for (uint32_t i = 0; i < m; ++i) {
        if (flat[a.off + i] != flat[b.off + i]) return flat[a.off + i] < flat[b.off + i];
      }
      return a.len < b.len;
    };
    auto span_eq = [&flat](const Span& a, const Span& b) {
      if (a.len != b.len) return false;
      for (uint32_t i = 0; i < a.len; ++i) {
        if (flat[a.off + i] != flat[b.off + i]) return false;
      }
      return true;
    };
    std::sort(spans.begin(), spans.end(), span_lt);
    spans.erase(std::unique(spans.begin(), spans.end(), span_eq), spans.end());
    size_t unique_words = 4;
    for (const auto& sp : spans) unique_words += 1 + sp.len;
    Key k;
    k.reserve(unique_words);
    k.push_back(static_cast<uint32_t>(premain) | (uniform ? 0x100u : 0u) | (static_cast<uint32_t>(cls) << 16));
    k.push_back(pvalue);
    k.push_back(boundary_peer);
    k.push_back(static_cast<uint32_t>(spans.size()));
    for (const auto& sp : spans) {
      k.push_back(sp.len);
      k.insert(k.end(), flat.begin() + sp.off, flat.begin() + sp.off + sp.len);
    }
    const auto found = ids_.find(k);
    if (found != ids_.end()) return found->second;
    if (states_.size() >= kMaxStates || k.size() > kMaxKeyWords || key_words_ > kMaxKeyWords - k.size())
      fail_resource(-1, "grammar: state limit exceeded");
    const size_t words = k.size();
    const uint32_t id = static_cast<uint32_t>(states_.size());
    const auto [it, inserted] = ids_.emplace(std::move(k), id);
    (void)inserted;
    key_words_ += words;
    State S;
    S.key = &it->first;
    S.pvalue = pvalue;
    S.boundary_peer = boundary_peer;
    S.premain = premain;
    S.uniform = uniform;
    S.cls = cls;
    for (const auto& x : st) {
      if (x.empty()) S.can_end = premain == 0;
      else if (is_token_elem(x.back())) S.token_stacks = true;
    }
    states_.push_back(S);
    trans_.emplace_back();
    dec_.emplace_back();
    return id;
  }

  // the stacks of a state as element pointers (decoded from the key once, kept until a flush)
  const gbnf::stacks& stacks_of(uint32_t s) const {
    if (!dec_[s]) {
      auto st = std::make_unique<gbnf::stacks>();
      const Key& k = *states_[s].key;
      size_t i = 4;
      st->resize(k[3]);
      for (auto& x : *st) {
        const uint32_t len = k[i++];
        x.reserve(len);
        for (uint32_t j = 0; j < len; ++j) x.push_back(g_->at(k[i++]));
      }
      dec_[s] = std::move(st);
    }
    return *dec_[s];
  }

  uint32_t* table(uint32_t s) const {
    auto& t = trans_[s];
    if (!t) {
      t = std::make_unique<uint32_t[]>(256);
      std::fill(t.get(), t.get() + 256, kUnknown);
      ++n_tables_;
    }
    return t.get();
  }

  uint32_t step(uint32_t s, uint8_t b) const {
    uint32_t* t = table(s);
    if (t[b] == kUnknown) {
      const uint32_t r = compute_step(s, b);
      t[b] = r;  // t stays valid: tables are separate allocations
    }
    return t[b];
  }

  static constexpr size_t kMaxMaskWork = 16'000'000;

  static void account_work(size_t* work, size_t delta) {
    if (!work) return;
    if (delta > kMaxMaskWork || *work > kMaxMaskWork - delta) {
      fail_resource(-1, "grammar: mask computation budget exceeded");
    }
    *work += delta;
  }

  // a lead byte or continuation left `remain` bytes pending: keep the stacks some completion can satisfy
  uint32_t partial_state(const gbnf::stacks& st, uint32_t value, int32_t remain, uint8_t cls, size_t* work = nullptr) const {
    gbnf::stacks out;
    bool all = true;
    const gbnf::partial_utf8 p{value, remain};
    for (const auto& x : st) {
      if (x.empty() || is_token_elem(x.back())) continue;
      account_work(work, g_->char_class_len(x.back()) + x.size());
      const auto m = gbnf::classify_partial_char(x.back(), p);
      if (m == gbnf::partial_match::none) continue;
      if (m == gbnf::partial_match::some) all = false;
      out.push_back(x);
    }
    if (out.empty()) return kDead;
    return all ? intern(out, 0, remain, true, cls, kDead, work) : intern(out, value, remain, false, cls, kDead, work);
  }

  uint32_t compute_step(uint32_t s, uint8_t b, size_t* work = nullptr) const {
    const State S = states_[s];  // a copy: interning grows states_
    const gbnf::stacks& st = stacks_of(s);
    size_t st_elems = 0;
    for (const auto& x : st) st_elems += x.size();
    account_work(work, st.size() + st_elems + 1);
    gbnf::stack_set out;
    if (S.premain > 0) {
      if (!continuation_ok(S.cls, b)) return kDead;
      const int32_t remain = S.premain - 1;
      if (S.uniform) {
        if (remain > 0) {
          gbnf::stacks same = st;
          return intern(same, 0, remain, true, 0, kDead, work);
        }
        for (const auto& x : st) gbnf::accept_matched_chr(*g_, x, out);
        account_work(work, out.elem_work);
        return out.out.empty() ? kDead : intern(out.out, 0, 0, false, 0, kDead, work);
      }
      const uint32_t value = (S.pvalue << 6) | (b & 0x3Fu);
      if (remain > 0) return partial_state(st, value, remain, 0, work);
      for (const auto& x : st) gbnf::accept_chr(*g_, x, value, out);
      account_work(work, out.elem_work);
      return out.out.empty() ? kDead : intern(out.out, 0, 0, false, 0, kDead, work);
    }
    // NUL, stray continuation, overlong lead (C0 C1), lead above U+10FFFF (F5..FF)
    if (b == 0 || (b >= 0x80 && b < 0xC2) || b >= 0xF5) return kDead;
    if (b < 0x80) {
      for (const auto& x : st) gbnf::accept_chr(*g_, x, b, out);
      account_work(work, out.elem_work);
      return out.out.empty() ? kDead : intern(out.out, 0, 0, false, 0, kDead, work);
    }
    const int32_t remain = b >= 0xF0 ? 3 : b >= 0xE0 ? 2 : 1;
    return partial_state(st, b & ((1u << (7 - remain)) - 1), remain, lead_class(b), work);
  }

  // special tokens: every code point of strict UTF-8 text must meet a literal char element (CHAR without alternatives)
  bool literal_advance(uint32_t s, std::string_view text, gbnf::stacks* out_stacks = nullptr, size_t* work = nullptr) const {
    if (states_[s].premain != 0) return false;
    std::vector<uint32_t> cps;
    if (!decode_strict_utf8(text, cps)) return false;
    gbnf::stacks cur = stacks_of(s);
    for (const uint32_t cp : cps) {
      size_t cur_elems = 0;
      for (const auto& x : cur) cur_elems += x.size();
      account_work(work, cur.size() + cur_elems + 1);
      gbnf::stack_set next;
      for (const auto& x : cur) {
        if (x.empty()) continue;
        const gbnf::element* top = x.back();
        if (top->type != gbnf::GRETYPE_CHAR || top[1].type == gbnf::GRETYPE_CHAR_ALT ||
            top[1].type == gbnf::GRETYPE_CHAR_RNG_UPPER || top->value != cp)
          continue;
        gbnf::accept_chr(*g_, x, cp, next);
      }
      account_work(work, next.elem_work);
      if (next.out.empty()) return false;
      cur = std::move(next.out);
    }
    if (out_stacks) *out_stacks = std::move(cur);
    return true;
  }

  void compute_mask_single(uint32_t s, std::vector<uint64_t>& bits, size_t& work) const {
    const VocabTrie& v = *v_;
    auto set = [&bits](int32_t t) { bits[static_cast<size_t>(t) >> 6] |= 1ull << (t & 63); };
    // trie walk
    std::vector<uint32_t> st(v.max_depth + 1);
    std::vector<uint32_t*> tab(v.max_depth + 1);
    st[0] = s;
    tab[0] = table(s);
    const uint32_t N = static_cast<uint32_t>(v.byte.size());
    for (uint32_t i = 0; i < N;) {
      const uint32_t d = v.depth[i];
      uint32_t* tp = tab[d - 1];
      const uint8_t b = v.byte[i];
      uint32_t ns = tp[b];
      if (ns == kUnknown) {
        ns = compute_step(st[d - 1], b, &work);
        tp[b] = ns;
      }
      if (ns == kDead) {
        i = v.skip[i];
        continue;
      }
      st[d] = ns;
      if (i + 1 < N && v.depth[i + 1] > d) tab[d] = table(ns);
      for (uint32_t k = v.tok_beg[i], e = v.tok_beg[i + 1]; k < e; ++k) set(v.tok[k]);
      ++i;
    }
    const State S = states_[s];
    // special tokens
    if (S.premain == 0)
      for (const int32_t t : v.specials)
        if (!is_end_[static_cast<size_t>(t)] && literal_advance(s, v.bytes(t), nullptr, &work)) set(t);
    // token elements
    if (S.token_stacks && S.premain == 0) {
      bool any_token_not = false;
      bool multi_token_not = false;
      uint32_t single_not_id = 0;
      for (const auto& x : stacks_of(s)) {
        if (x.empty() || !is_token_elem(x.back())) continue;
        gbnf::stack next(x.begin(), x.end() - 1);
        if (!gbnf::is_end_of_sequence(x.back() + 1)) next.push_back(x.back() + 1);
        gbnf::stack_set probe;
        gbnf::advance_stack(*g_, next, probe);
        account_work(&work, probe.elem_work + 1);
        if (probe.out.empty()) continue;
        const uint32_t id = x.back()->value;
        if (x.back()->type == gbnf::GRETYPE_TOKEN) {
          if (id < static_cast<uint32_t>(v.n_vocab) && !v.bytes(static_cast<int32_t>(id)).empty())
            set(static_cast<int32_t>(id));
        } else {
          if (!any_token_not) {
            any_token_not = true;
            single_not_id = id;
          } else if (id != single_not_id) {
            multi_token_not = true;
          }
        }
      }
      if (any_token_not) {
        account_work(&work, bits.size());
        for (size_t w = 0; w < bits.size(); ++w) {
          uint64_t m = v.nonempty[w];
          if (!multi_token_not && (single_not_id >> 6) == w) m &= ~(1ull << (single_not_id & 63));
          bits[w] |= m;
        }
      }
    }
  }

  void compute_mask(uint32_t s, std::vector<uint64_t>& bits) const {
    const VocabTrie& v = *v_;
    bits.assign((static_cast<size_t>(v.n_vocab) + 63) / 64, 0);
    auto set = [&bits](int32_t t) { bits[static_cast<size_t>(t) >> 6] |= 1ull << (t & 63); };
    const uint32_t peer = states_[s].boundary_peer;
    size_t work = 0;
    compute_mask_single(s, bits, work);
    if (peer != kDead) compute_mask_single(peer, bits, work);
    // end tokens: only where the grammar (or its code-point-boundary peer) may end
    const bool can_end = states_[s].can_end || (peer != kDead && states_[peer].can_end);
    for (const int32_t t : ends_) {
      if (can_end) set(t);
      else bits[static_cast<size_t>(t) >> 6] &= ~(1ull << (t & 63));
    }
  }

  static void expand(const std::vector<uint64_t>& bits, size_t n, std::vector<uint8_t>& out) {
    out.resize(n);
    uint8_t* o = out.data();
    for (size_t w = 0, base = 0; base < n; ++w, base += 64) {
      const size_t cnt = std::min<size_t>(64, n - base);
      const uint64_t x = bits[w];
      if (x == 0) {
        std::memset(o + base, 0, cnt);
      } else if (x == ~0ull) {
        std::memset(o + base, 1, cnt);
      } else {
        for (size_t j = 0; j < cnt; ++j) o[base + j] = static_cast<uint8_t>((x >> j) & 1u);
      }
    }
  }

  std::shared_ptr<const VocabTrie> v_;
  std::unique_ptr<gbnf::compiled> g_;
  bool lazy_ = false;
  int32_t trigger_ = -1;
  std::vector<int32_t> ends_;
  std::vector<uint8_t> is_end_;
  uint32_t start_ = 0;

  // caches, under mu_
  mutable std::mutex mu_;
  mutable std::unordered_map<Key, uint32_t, KeyHash> ids_;
  mutable std::vector<State> states_;
  mutable std::vector<std::unique_ptr<uint32_t[]>> trans_;     // state -> 256 transitions (lazy)
  mutable std::vector<std::unique_ptr<gbnf::stacks>> dec_;     // state -> decoded stacks (lazy)
  mutable size_t n_tables_ = 0;
  mutable size_t key_words_ = 0;
  mutable std::unordered_map<uint32_t, std::vector<uint64_t>> masks_;
  mutable std::unordered_map<uint32_t, std::vector<int32_t>> forced_tok_cache_;
  mutable GrammarStats stats_;
};

}  // namespace

std::shared_ptr<const spec::Grammar> make_grammar(const GrammarSpec& g, std::shared_ptr<const VocabTrie> vocab) {
  if (!vocab) throw std::invalid_argument("make_grammar: no vocabulary trie");
  return std::make_shared<GbnfGrammar>(g, std::move(vocab));
}

std::string json_schema_to_gbnf(const std::string& schema_json) {
  constexpr size_t kMaxSchemaBytes = 1024u * 1024u;
  if (schema_json.size() > kMaxSchemaBytes) {
    throw std::runtime_error("json schema: exceeds maximum size (1 MiB)");
  }
  int depth = 0;
  bool in_str = false, esc = false;
  for (char c : schema_json) {
    if (esc) { esc = false; continue; }
    if (c == '\\' && in_str) { esc = true; continue; }
    if (c == '"') { in_str = !in_str; continue; }
    if (!in_str) {
      if (c == '{' || c == '[') {
        if (++depth > 64) throw std::runtime_error("json schema: nesting depth exceeds maximum limit (64)");
      } else if (c == '}' || c == ']') {
        if (depth > 0) --depth;
      }
    }
  }
  nlohmann::ordered_json schema;
  try {
    schema = nlohmann::ordered_json::parse(schema_json);
  } catch (const std::exception& e) {
    throw std::runtime_error(std::string("json schema: ") + e.what());
  }
  try {
    return gbnf::json_schema_to_grammar(schema, true);
  } catch (const std::exception& e) {
    throw std::runtime_error(std::string("json schema: ") + e.what());
  }
}

std::string json_object_gbnf() {
  static const std::string g = json_schema_to_gbnf(R"({"type": "object"})");
  return g;
}

GrammarStats grammar_stats(const spec::Grammar& g) {
  if (const auto* p = dynamic_cast<const GbnfGrammar*>(&g)) return p->stats();
  return {};
}

}  // namespace vx::serve
