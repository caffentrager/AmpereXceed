// Serving tokenizer (tokenizer.h): byte-level BPE with the qwen35 pre-tokenizer. Borrowed parts (MIT, THIRD_PARTY_NOTICES.md):
//   pre-tokenizer   : the qwen35 state machine follows llama.cpp src/unicode.cpp unicode_regex_split_custom_qwen35
//                     (Copyright (c) 2023-2026 The ggml authors), rewritten over a 4-class code point table and checked
//                     alternative by alternative against Strata's QWEN35_PATTERN under Python `regex` findall semantics
//   BPE, specials   : Strata tools/strata_tokenizer.py (Copyright (c) 2026 Niko1221 and the Strata contributors):
//                     Tokenizer._bpe / _bpe_heap (lowest rank first, leftmost of equal ranks; here over token ids),
//                     the special-token rules of __init__ / _encode_matching, token_bytes, bytes_to_unicode
//   Unicode classes : llama.cpp unicode-data.cpp (third_party/llama, Unicode 15) plus the letters, marks, and numbers
//                     assigned in Unicode 16-17, matching Python `regex` category semantics across every code point
//                     verified by test_tokenizer
#include "serve/tokenizer.h"

#include <algorithm>
#include <array>
#include <climits>
#include <cstddef>
#include <cstring>
#include <fstream>

#include <nlohmann/json.hpp>

#include "core/error.h"
#include "gguf/gguf.h"
#include "llama/unicode-data.h"

namespace vx::serve {
namespace {

namespace fs = std::filesystem;

// ---------------------------------------------------------------- code point classes
// Code point classes: qwen35 treats Letter and Mark identically (kLetter | kMark), whereas tekken / tekken-num3
// distinguishes \p{L} from \p{M} on optional-lead and punctuation boundaries.
enum : uint8_t { kOther = 0, kLetter = 1, kMark = 2, kNum = 3, kSpace = 4 };
constexpr bool is_lm(uint8_t k) { return k == kLetter || k == kMark; }
constexpr uint8_t kLM = kLetter;  // alias for Unicode 16-17 letter/mark additions below

constexpr uint16_t kFlagNumber = 0x0002, kFlagLetter = 0x0004, kFlagMark = 0x0010;  // llama.cpp unicode_cpt_flags

struct CpRange {
  uint32_t first, last;
  uint8_t cls;
};
// Letters, marks, and numbers assigned in Unicode 16 and 17 (unassigned in unicode-data.cpp, Unicode 15), matching
// Python `regex` category tables. Whitespace (\s) is identical in both.
constexpr CpRange kUnicode16_17[] = {
    {0x0088F, 0x0088F, kLM}, {0x00897, 0x00897, kLM}, {0x00C5C, 0x00C5C, kLM}, {0x00CDC, 0x00CDC, kLM}, {0x01ACF, 0x01ADD, kLM},
    {0x01AE0, 0x01AEB, kLM}, {0x01C89, 0x01C8A, kLM}, {0x0A7CB, 0x0A7CF, kLM}, {0x0A7D2, 0x0A7D2, kLM}, {0x0A7D4, 0x0A7D4, kLM},
    {0x0A7DA, 0x0A7DC, kLM}, {0x0A7F1, 0x0A7F1, kLM}, {0x105C0, 0x105F3, kLM}, {0x10940, 0x10959, kLM}, {0x10D40, 0x10D49, kNum},
    {0x10D4A, 0x10D65, kLM}, {0x10D69, 0x10D6D, kLM}, {0x10D6F, 0x10D85, kLM}, {0x10EC2, 0x10EC7, kLM}, {0x10EFA, 0x10EFC, kLM},
    {0x11380, 0x11389, kLM}, {0x1138B, 0x1138B, kLM}, {0x1138E, 0x1138E, kLM}, {0x11390, 0x113B5, kLM}, {0x113B7, 0x113C0, kLM},
    {0x113C2, 0x113C2, kLM}, {0x113C5, 0x113C5, kLM}, {0x113C7, 0x113CA, kLM}, {0x113CC, 0x113D3, kLM}, {0x113E1, 0x113E2, kLM},
    {0x116D0, 0x116E3, kNum}, {0x11B60, 0x11B67, kLM}, {0x11BC0, 0x11BE0, kLM}, {0x11BF0, 0x11BF9, kNum}, {0x11DB0, 0x11DDB, kLM},
    {0x11DE0, 0x11DE9, kNum}, {0x11F5A, 0x11F5A, kLM}, {0x13460, 0x143FA, kLM}, {0x16100, 0x1612F, kLM}, {0x16130, 0x16139, kNum},
    {0x16D40, 0x16D6C, kLM}, {0x16D70, 0x16D79, kNum}, {0x16EA0, 0x16EB8, kLM}, {0x16EBB, 0x16ED3, kLM}, {0x16FF2, 0x16FF3, kLM},
    {0x16FF4, 0x16FF6, kNum}, {0x187F8, 0x187FF, kLM}, {0x18CFF, 0x18CFF, kLM}, {0x18D09, 0x18D1E, kLM}, {0x18D80, 0x18DF2, kLM},
    {0x1CCF0, 0x1CCF9, kNum}, {0x1E5D0, 0x1E5F0, kLM}, {0x1E5F1, 0x1E5FA, kNum}, {0x1E6C0, 0x1E6DE, kLM}, {0x1E6E0, 0x1E6F5, kLM},
    {0x1E6FE, 0x1E6FF, kLM}, {0x2B73A, 0x2B73F, kLM}, {0x2CEA2, 0x2CEAD, kLM}, {0x323B0, 0x33479, kLM},
};

// One byte per code point (1.1 MB), built once (llama.cpp unicode_cpt_flags_array, reduced to the four classes).
const uint8_t* class_table() {
  static const std::vector<uint8_t> table = [] {
    std::vector<uint8_t> t(MAX_CODEPOINTS, kOther);
    const auto* r = unicode_ranges_flags.begin();
    for (size_t i = 0; i + 1 < unicode_ranges_flags.size(); ++i) {
      const uint16_t f = r[i].second;
      const uint8_t k = (f & kFlagLetter) ? kLetter : (f & kFlagMark) ? kMark : (f & kFlagNumber) ? kNum : kOther;
      const uint32_t end = std::min<uint32_t>(r[i + 1].first, MAX_CODEPOINTS);
      if (k != kOther && r[i].first < end) std::fill(t.begin() + r[i].first, t.begin() + end, k);
    }
    for (const CpRange& a : kUnicode16_17) std::fill(t.begin() + a.first, t.begin() + a.last + 1, a.cls);
    for (const uint32_t cp : unicode_set_whitespace) t[cp] = kSpace;
    return t;
  }();
  return table.data();
}

// ---------------------------------------------------------------- UTF-8
// The well-formed sequence at s[0, avail) (avail > 0): returns its length and sets cp. Ill-formed: returns 0, `sub` = the
// maximal subpart (the bytes that are a valid prefix, at least 1), `cut` = that prefix runs to the end of the input.
size_t utf8_next(const unsigned char* s, size_t avail, uint32_t& cp, size_t& sub, bool& cut) {
  const uint32_t b = s[0];
  if (b < 0x80) {
    cp = b;
    return 1;
  }
  size_t need = 0;
  uint32_t lo = 0x80, hi = 0xBF;
  if (b >= 0xC2 && b <= 0xDF) {
    need = 2;
    cp = b & 0x1F;
  } else if (b >= 0xE0 && b <= 0xEF) {
    need = 3;
    cp = b & 0x0F;
    if (b == 0xE0) lo = 0xA0;  // overlong
    if (b == 0xED) hi = 0x9F;  // surrogates
  } else if (b >= 0xF0 && b <= 0xF4) {
    need = 4;
    cp = b & 0x07;
    if (b == 0xF0) lo = 0x90;  // overlong
    if (b == 0xF4) hi = 0x8F;  // above U+10FFFF
  } else {
    sub = 1;
    cut = false;
    return 0;
  }
  for (size_t k = 1; k < need; ++k) {
    if (k == avail) {
      sub = k;
      cut = true;
      return 0;
    }
    const uint32_t c = s[k];
    if (c < lo || c > hi) {
      sub = k;
      cut = false;
      return 0;
    }
    cp = (cp << 6) | (c & 0x3F);
    lo = 0x80;
    hi = 0xBF;
  }
  return need;
}

void append_utf8(std::string& out, uint32_t cp) {
  if (cp < 0x80) {
    out += static_cast<char>(cp);
  } else if (cp < 0x800) {
    out += static_cast<char>(0xC0 | (cp >> 6));
    out += static_cast<char>(0x80 | (cp & 0x3F));
  } else if (cp < 0x10000) {
    out += static_cast<char>(0xE0 | (cp >> 12));
    out += static_cast<char>(0x80 | ((cp >> 6) & 0x3F));
    out += static_cast<char>(0x80 | (cp & 0x3F));
  } else {
    out += static_cast<char>(0xF0 | (cp >> 18));
    out += static_cast<char>(0x80 | ((cp >> 12) & 0x3F));
    out += static_cast<char>(0x80 | ((cp >> 6) & 0x3F));
    out += static_cast<char>(0x80 | (cp & 0x3F));
  }
}

// GPT-2 byte -> code point of the byte-level alphabet (strata_tokenizer.py bytes_to_unicode): printable Latin-1 bytes map
// to themselves, the other 68 to 256 + n in byte order.
std::array<uint32_t, 256> byte_alphabet() {
  std::array<uint32_t, 256> a{};
  uint32_t n = 0;
  for (uint32_t b = 0; b < 256; ++b) {
    const bool printable = (b >= 0x21 && b <= 0x7E) || (b >= 0xA1 && b <= 0xAC) || (b >= 0xAE);
    a[b] = printable ? b : 256 + n++;
  }
  return a;
}

// ---------------------------------------------------------------- merges
// (left id, right id) -> (rank, merged id), open addressing: the BPE inner loop's only lookup.
class MergeMap {
 public:
  struct Merge {
    int32_t rank, id;
  };
  void reserve(size_t n) {
    size_t cap = 16;
    int bits = 4;
    while (cap < 2 * n) {
      cap <<= 1;
      ++bits;
    }
    slots_.assign(cap, Slot{kEmpty, {0, 0}});
    mask_ = cap - 1;
    shift_ = 64 - bits;
  }
  void set(int32_t l, int32_t r, Merge m) {  // a pair listed twice keeps the later rank (Strata's dict)
    const uint64_t k = key(l, r);
    size_t i = slot(k);
    while (slots_[i].key != kEmpty && slots_[i].key != k) i = (i + 1) & mask_;
    slots_[i] = Slot{k, m};
  }
  const Merge* get(int32_t l, int32_t r) const {
    const uint64_t k = key(l, r);
    for (size_t i = slot(k);; i = (i + 1) & mask_) {
      const Slot& s = slots_[i];
      if (s.key == k) return &s.m;
      if (s.key == kEmpty) return nullptr;
    }
  }

 private:
  struct Slot {
    uint64_t key;
    Merge m;
  };
  static constexpr uint64_t kEmpty = ~0ull;
  static uint64_t key(int32_t l, int32_t r) { return (uint64_t{static_cast<uint32_t>(l)} << 32) | static_cast<uint32_t>(r); }
  size_t slot(uint64_t k) const { return static_cast<size_t>((k * 0x9E3779B97F4A7C15ull) >> shift_); }
  std::vector<Slot> slots_;
  size_t mask_ = 0;
  int shift_ = 60;
};

struct Special {
  std::string text;
  int32_t id;
  bool control;  // CONTROL (type 3): only with parse_special; USER_DEFINED (type 4): always
};

struct Cand {  // a BPE pair in the heap: (rank, position) orders it, left / right detect a stale entry
  int32_t rank, pos, left, right, merged;
};
struct CandAfter {
  bool operator()(const Cand& a, const Cand& b) const { return a.rank != b.rank ? a.rank > b.rank : a.pos > b.pos; }
};

// Per-call buffers (encode is const and may run on several threads at once).
struct Scratch {
  std::vector<uint32_t> cp;
  std::vector<size_t> off;
  std::vector<int32_t> sym, rank, merged, prev, next;
  std::vector<Cand> heap;
  std::string word_bpe;
};

uint32_t lower_ascii(uint32_t c) { return (c >= 'A' && c <= 'Z') ? c + 32 : c; }

// The qwen35 pre-tokenizer over code points cp[0, n) (QWEN35_PATTERN, = llama.cpp LLAMA_VOCAB_PRE_TYPE_QWEN35):
//   A (?:'[sS]|'[tT]|'[rR][eE]|'[vV][eE]|'[mM]|'[lL][lL]|'[dD])   B [^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+   C \p{N}
//   D  ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*   E \s*[\r\n]+   F \s+(?!\S)   G \s+
// with findall semantics: at each position the first alternative that matches (after its own backtracking) wins and
// the next search starts at its end. Every code point starts a match of B, C, D or G, so no text is skipped.
// piece(a, b) gets each piece as code point indices.
template <class F>
void split_qwen35(const uint32_t* cp, size_t n, const uint8_t* cls, F&& piece) {
  size_t i = 0;
  while (i < n) {
    const uint32_t c = cp[i];
    const uint8_t k = cls[c];
    size_t e = 0;
    if (c == '\'' && i + 1 < n) {  // A: ASCII case only (the pattern spells the classes out, no (?i))
      const uint32_t c1 = lower_ascii(cp[i + 1]);
      if (c1 == 's' || c1 == 't' || c1 == 'm' || c1 == 'd') {
        e = i + 2;
      } else if (i + 2 < n) {
        const uint32_t c2 = lower_ascii(cp[i + 2]);
        if ((c1 == 'r' && c2 == 'e') || (c1 == 'v' && c2 == 'e') || (c1 == 'l' && c2 == 'l')) e = i + 3;
      }
    }
    if (!e && c != '\r' && c != '\n' && k != kNum) {  // B: the optional lead is anything but \r \n L N (a mark too)
      size_t j = i;
      if (!is_lm(k) && i + 1 < n && is_lm(cls[cp[i + 1]])) j = i + 1;
      if (is_lm(cls[cp[j]])) {
        for (++j; j < n && is_lm(cls[cp[j]]);) ++j;
        e = j;
      }
    }
    if (!e && k == kNum) e = i + 1;  // C
    if (!e) {                        // D: the optional lead is U+0020 only
      size_t j = i;
      if (c == ' ' && i + 1 < n && cls[cp[i + 1]] == kOther) j = i + 1;
      if (cls[cp[j]] == kOther) {
        while (j < n && cls[cp[j]] == kOther) ++j;
        while (j < n && (cp[j] == '\r' || cp[j] == '\n')) ++j;
        e = j;
      }
    }
    if (!e) {  // here cp[i] is whitespace
      size_t j = i, nl = 0;
      for (; j < n && cls[cp[j]] == kSpace; ++j)
        if (cp[j] == '\r' || cp[j] == '\n') nl = j + 1;
      if (nl)
        e = nl;  // E: up to the run's last \r or \n
      else if (j - i >= 2 && j < n)
        e = j - 1;  // F: the run but its last character, which goes with the text after it
      else
        e = j;  // F at the end of the text, or G
    }
    piece(i, e);
    i = e;
  }
}

// The tekken / tekken-num3 pre-tokenizer over code points cp[0, n) (llama.cpp LLAMA_VOCAB_PRE_TYPE_TEKKEN / TEKKEN_NUM3):
//   A [^\r\n\p{L}\p{N}]?((?=[\p{L}\p{M}])([^a-z]))*((?=[\p{L}\p{M}])([^A-Z]))+
//   B [^\r\n\p{L}\p{N}]?((?=[\p{L}\p{M}])([^a-z]))+((?=[\p{L}\p{M}])([^A-Z]))*
//   C \p{N}{1,3}(?=(?:\p{N}{3})*(?!\p{N}))|\p{N}{1,2}  (num3)  or  \p{N}  (tekken)
//   D  ?[^\s\p{L}\p{N}]+[\r\n/]*
//   E \s*[\r\n]+   F \s+(?!\S)   G \s+
template <class F>
void split_tekken(const uint32_t* cp, size_t n, const uint8_t* cls, bool num3, F&& piece) {
  auto is_not_lower = [&](uint32_t c) { return is_lm(cls[c]) && !(c >= 'a' && c <= 'z'); };
  auto is_not_upper = [&](uint32_t c) { return is_lm(cls[c]) && !(c >= 'A' && c <= 'Z'); };
  auto is_punct_or_mark = [&](uint8_t cl) { return cl == kOther || cl == kMark; };
  size_t i = 0;
  while (i < n) {
    const uint32_t c = cp[i];
    const uint8_t k = cls[c];
    size_t e = 0;
    if (c != '\r' && c != '\n' && k != kNum) {
      size_t j = i;
      if (k != kLetter && i + 1 < n && is_lm(cls[cp[i + 1]])) j = i + 1;
      if (is_lm(cls[cp[j]])) {
        // Branch A: not_lower* not_upper+
        size_t p = j;
        while (p < n && is_not_lower(cp[p])) ++p;
        if (p < n && is_not_upper(cp[p])) {
          while (p < n && is_not_upper(cp[p])) ++p;
          e = p;
        } else {
          // Backtrack not_lower* if a char is BOTH not_lower and not_upper (e.g. non-ASCII letter / CJK / Hangul)
          size_t bt = p;
          while (bt > j && !is_not_upper(cp[bt - 1])) --bt;
          if (bt > j) e = bt;
        }
        // Branch B: not_lower+ not_upper*
        if (!e && is_not_lower(cp[j])) {
          size_t q = j;
          while (q < n && is_not_lower(cp[q])) ++q;
          while (q < n && is_not_upper(cp[q])) ++q;
          e = q;
        }
      }
    }
    if (!e && k == kNum) {  // C: numbers (scan each digit run once in O(len) time)
      if (num3) {
        size_t j = i;
        while (j < n && cls[cp[j]] == kNum) ++j;
        const size_t rem = j - i;
        size_t cur = i;
        const size_t first = (rem % 3 == 0) ? 3 : (rem % 3);
        piece(cur, cur + first);
        cur += first;
        while (cur < j) {
          piece(cur, cur + 3);
          cur += 3;
        }
        i = j;
        continue;
      }
      e = i + 1;
    }
    if (!e) {  // D: optional U+0020 + [^\s\p{L}\p{N}]+ [\r\n/]*
      size_t j = i;
      if (c == ' ' && i + 1 < n && is_punct_or_mark(cls[cp[i + 1]])) j = i + 1;
      if (is_punct_or_mark(cls[cp[j]])) {
        while (j < n && is_punct_or_mark(cls[cp[j]])) ++j;
        while (j < n && (cp[j] == '\r' || cp[j] == '\n' || cp[j] == '/')) ++j;
        e = j;
      }
    }
    if (!e) {  // E / F / G: whitespace
      size_t j = i, nl = 0;
      for (; j < n && cls[cp[j]] == kSpace; ++j)
        if (cp[j] == '\r' || cp[j] == '\n') nl = j + 1;
      if (nl)
        e = nl;
      else if (j - i >= 2 && j < n)
        e = j - 1;
      else
        e = j;
    }
    piece(i, e);
    i = e;
  }
}

enum class PreKind : uint8_t { Qwen35, Tekken, TekkenNum3 };

// Decodes text for the pre-tokenizer into s.cp / s.off (byte offset of each code point, plus the end). An invalid byte
// becomes U+DC80 + (byte - 0x80), one byte at a time - Python's surrogateescape - so it is "other" (D) as the reference
// would see it, and keeps its own byte for BPE.
template <class F>
void split_text(std::string_view text, const uint8_t* cls, PreKind pre, Scratch& s, F&& piece) {
  const auto* p = reinterpret_cast<const unsigned char*>(text.data());
  const size_t n = text.size();
  s.cp.clear();
  s.off.clear();
  for (size_t i = 0; i < n;) {
    uint32_t c = 0;
    size_t sub = 1;
    bool cut = false;
    size_t len = utf8_next(p + i, n - i, c, sub, cut);
    if (len == 0) {
      c = 0xDC00 + p[i];
      len = 1;
    }
    s.cp.push_back(c);
    s.off.push_back(i);
    i += len;
  }
  s.off.push_back(n);
  if (pre == PreKind::Qwen35) {
    split_qwen35(s.cp.data(), s.cp.size(), cls, [&](size_t a, size_t b) { piece(s.off[a], s.off[b]); });
  } else {
    split_tekken(s.cp.data(), s.cp.size(), cls, pre == PreKind::TekkenNum3,
                 [&](size_t a, size_t b) { piece(s.off[a], s.off[b]); });
  }
}

std::string read_file(const fs::path& p) {
  std::ifstream f(p, std::ios::binary);
  if (!f) fail("tokenizer: cannot open {}", p.string());
  f.seekg(0, std::ios::end);
  const auto end_pos = f.tellg();
  if (end_pos < 0) fail("tokenizer: cannot size {}", p.string());
  const auto size = static_cast<size_t>(end_pos);
  f.seekg(0);
  std::string s(size, '\0');
  if (size && !f.read(s.data(), static_cast<std::streamsize>(size))) fail("tokenizer: cannot read {}", p.string());
  return s;
}

}  // namespace

// ---------------------------------------------------------------- the tokenizer
struct Tokenizer::Impl {
  VocabData v;
  std::unordered_map<std::string_view, int32_t> ids;  // token text -> id (views into v.tokens)
  std::vector<std::string> bytes;                      // token_bytes per id
  std::array<int32_t, 256> byte_id{};                  // the one-byte token of each byte
  std::array<std::string, 256> byte_bpe{};             // UTF-8 byte-alphabet encoding per raw byte
  MergeMap merges;
  std::vector<Special> specials;                       // longest first
  std::array<std::vector<uint32_t>, 256> by_first;     // specials by their first byte, longest first
  size_t n_user_defined = 0;
  bool ignore_merges = false;                          // pre == "qwen4"/"tekken"/"tekken-num3": whole normal token lookup before BPE
  PreKind pre_kind = PreKind::Qwen35;
  const uint8_t* cls = class_table();

  static constexpr size_t kScanMax = 64;  // words up to this many bytes use the scan, longer ones the heap (Strata HEAP_MIN)

  int32_t find(std::string_view s) const {
    const auto it = ids.find(s);
    return it == ids.end() ? -1 : it->second;
  }

  // BPE of one pre-tokenizer piece (raw bytes): merges by lowest rank, the leftmost of equal ranks first.
  void bpe(const unsigned char* p, size_t n, std::vector<int32_t>& out, Scratch& s) const {
    if (n == 1) {
      out.push_back(byte_id[p[0]]);
      return;
    }
    if (ignore_merges) {
      s.word_bpe.clear();
      s.word_bpe.reserve(n * 2);
      for (size_t i = 0; i < n; ++i) s.word_bpe += byte_bpe[p[i]];
      const int32_t whole = find(s.word_bpe);
      if (whole >= 0 && v.types[static_cast<size_t>(whole)] == kTokNormal) {
        out.push_back(whole);
        return;
      }
    }
    if (n <= kScanMax) {
      bpe_scan(p, n, out, s);
    } else {
      bpe_heap(p, n, out, s);
    }
  }

  // Strata _bpe: rescan the pairs after each merge (their ranks kept in s.rank, two recomputed per merge).
  void bpe_scan(const unsigned char* p, size_t n, std::vector<int32_t>& out, Scratch& s) const {
    auto& sym = s.sym;
    auto& rk = s.rank;
    auto& mg = s.merged;
    sym.resize(n);
    rk.resize(n);
    mg.resize(n);
    for (size_t i = 0; i < n; ++i) sym[i] = byte_id[p[i]];
    auto pair = [&](size_t i) {
      const MergeMap::Merge* m = merges.get(sym[i], sym[i + 1]);
      rk[i] = m ? m->rank : INT32_MAX;
      mg[i] = m ? m->id : -1;
    };
    size_t m = n;
    for (size_t i = 0; i + 1 < m; ++i) pair(i);
    while (m > 1) {
      size_t best = 0;
      int32_t br = rk[0];
      for (size_t i = 1; i + 1 < m; ++i)
        if (rk[i] < br) {
          br = rk[i];
          best = i;
        }
      if (br == INT32_MAX) break;
      sym[best] = mg[best];
      // symbol best+1 and pair best go; the pair after them now joins best to its new right neighbour
      std::copy(sym.begin() + static_cast<std::ptrdiff_t>(best + 2), sym.begin() + static_cast<std::ptrdiff_t>(m),
                sym.begin() + static_cast<std::ptrdiff_t>(best + 1));
      std::copy(rk.begin() + static_cast<std::ptrdiff_t>(best + 1), rk.begin() + static_cast<std::ptrdiff_t>(m - 1),
                rk.begin() + static_cast<std::ptrdiff_t>(best));
      std::copy(mg.begin() + static_cast<std::ptrdiff_t>(best + 1), mg.begin() + static_cast<std::ptrdiff_t>(m - 1),
                mg.begin() + static_cast<std::ptrdiff_t>(best));
      --m;
      if (best + 1 < m) pair(best);
      if (best > 0) pair(best - 1);
    }
    out.insert(out.end(), sym.begin(), sym.begin() + static_cast<std::ptrdiff_t>(m));
  }

  // Strata _bpe_heap: the same merges in the same order in O(n log n). Symbols are a linked list; every adjacent pair with
  // a rank is in a heap keyed (rank, position); a symbol keeps the position of its first byte, which only a merge with
  // its left neighbour removes, so a popped pair whose symbols are no longer the pushed ones is stale and skipped.
  void bpe_heap(const unsigned char* p, size_t n, std::vector<int32_t>& out, Scratch& s) const {
    auto& sym = s.sym;
    auto& prv = s.prev;
    auto& nxt = s.next;
    auto& heap = s.heap;
    sym.resize(n);
    prv.resize(n);
    nxt.resize(n);
    heap.clear();
    const auto last = static_cast<int32_t>(n) - 1;
    for (int32_t i = 0; i <= last; ++i) {
      sym[i] = byte_id[p[i]];
      prv[i] = i - 1;
      nxt[i] = i < last ? i + 1 : -1;
    }
    auto push = [&](int32_t i, int32_t j) {
      if (const MergeMap::Merge* m = merges.get(sym[i], sym[j])) heap.push_back(Cand{m->rank, i, sym[i], sym[j], m->id});
    };
    for (int32_t i = 0; i < last; ++i) push(i, i + 1);
    std::make_heap(heap.begin(), heap.end(), CandAfter{});
    while (!heap.empty()) {
      std::pop_heap(heap.begin(), heap.end(), CandAfter{});
      const Cand c = heap.back();
      heap.pop_back();
      const int32_t i = c.pos, j = nxt[i];
      if (sym[i] != c.left || j < 0 || sym[j] != c.right) continue;  // stale
      sym[i] = c.merged;
      sym[j] = -1;
      const int32_t k = nxt[j];
      nxt[i] = k;
      if (k >= 0) {
        prv[k] = i;
        const size_t before = heap.size();
        push(i, k);
        if (heap.size() != before) std::push_heap(heap.begin(), heap.end(), CandAfter{});
      }
      if (prv[i] >= 0) {
        const size_t before = heap.size();
        push(prv[i], i);
        if (heap.size() != before) std::push_heap(heap.begin(), heap.end(), CandAfter{});
      }
    }
    for (int32_t i = 0; i >= 0; i = nxt[i]) out.push_back(sym[i]);
  }

  void encode_plain(std::string_view text, std::vector<int32_t>& out, Scratch& s) const {
    if (text.empty()) return;
    const auto* p = reinterpret_cast<const unsigned char*>(text.data());
    split_text(text, cls, pre_kind, s, [&](size_t a, size_t b) { bpe(p + a, b - a, out, s); });
  }
};

Tokenizer::Tokenizer(VocabData v) : impl_(std::make_unique<Impl>()) {
  Impl& m = *impl_;
  m.v = std::move(v);
  VocabData& d = m.v;
  if (d.model != "gpt2") fail("tokenizer: model '{}' is not byte-level BPE (gpt2)", d.model);
  if (d.pre == "qwen35" || d.pre == "qwen4") {
    m.pre_kind = PreKind::Qwen35;
    m.ignore_merges = (d.pre == "qwen4");
  } else if (d.pre == "tekken") {
    m.pre_kind = PreKind::Tekken;
    m.ignore_merges = true;
  } else if (d.pre == "tekken-num3") {
    m.pre_kind = PreKind::TekkenNum3;
    m.ignore_merges = true;
  } else {
    fail("tokenizer: pre-tokenizer '{}' is not implemented (qwen35/qwen4/tekken/tekken-num3 only)", d.pre);
  }
  const size_t n = d.tokens.size();
  if (n == 0 || n >= static_cast<size_t>(INT32_MAX)) fail("tokenizer: vocabulary size {}", n);
  if (d.types.size() > n) fail("tokenizer: {} token types for {} tokens", d.types.size(), n);
  d.types.resize(n, kTokNormal);  // no token_type: no specials (Strata)

  m.ids.reserve(n);
  for (size_t i = 0; i < n; ++i)
    if (!m.ids.emplace(d.tokens[i], static_cast<int32_t>(i)).second) fail("tokenizer: duplicate token {} '{}'", i, d.tokens[i]);

  const auto alphabet = byte_alphabet();
  std::array<int16_t, 512> to_byte;  // alphabet code point (< 0x144) -> byte
  to_byte.fill(-1);
  for (uint32_t b = 0; b < 256; ++b) {
    to_byte[alphabet[b]] = static_cast<int16_t>(b);
    std::string ch;
    append_utf8(ch, alphabet[b]);
    m.byte_bpe[b] = ch;
    m.byte_id[b] = m.find(ch);
    if (m.byte_id[b] < 0) fail("tokenizer: the vocabulary has no token for byte 0x{:02X}", b);
  }

  if (d.merges.size() >= static_cast<size_t>(INT32_MAX)) fail("tokenizer: {} merges", d.merges.size());
  m.merges.reserve(d.merges.size());
  std::string joined;
  for (size_t r = 0; r < d.merges.size(); ++r) {
    const std::string_view line = d.merges[r];
    const size_t sp = line.find(' ');
    if (sp == std::string_view::npos || line.find(' ', sp + 1) != std::string_view::npos)
      fail("tokenizer: merge {} is not a pair: '{}'", r, d.merges[r]);
    const int32_t l = m.find(line.substr(0, sp)), rt = m.find(line.substr(sp + 1));
    if (l < 0 || rt < 0) fail("tokenizer: merge {} names a token outside the vocabulary: '{}'", r, d.merges[r]);
    joined.assign(line.substr(0, sp)).append(line.substr(sp + 1));
    const int32_t id = m.find(joined);
    if (id < 0) fail("tokenizer: merge {} makes a token outside the vocabulary: '{}'", r, d.merges[r]);
    m.merges.set(l, rt, {static_cast<int32_t>(r), id});
  }

  // token bytes: specials are their literal text; others undo the byte alphabet (a character outside it is kept as text)
  m.bytes.resize(n);
  for (size_t i = 0; i < n; ++i) {
    const std::string& t = d.tokens[i];
    if (d.types[i] == kTokControl || d.types[i] == kTokUserDefined) {
      m.bytes[i] = t;
      continue;
    }
    std::string& b = m.bytes[i];
    const auto* p = reinterpret_cast<const unsigned char*>(t.data());
    for (size_t k = 0; k < t.size();) {
      uint32_t cp = 0;
      size_t sub = 1;
      bool cut = false;
      const size_t len = utf8_next(p + k, t.size() - k, cp, sub, cut);
      if (len && cp < to_byte.size() && to_byte[cp] >= 0) {
        b += static_cast<char>(to_byte[cp]);
      } else {
        b.append(t, k, len ? len : 1);
      }
      k += len ? len : 1;
    }
  }

  for (size_t i = 0; i < n; ++i) {
    const int32_t ty = d.types[i];
    if ((ty == kTokControl || ty == kTokUserDefined) && !d.tokens[i].empty()) {
      m.specials.push_back(Special{d.tokens[i], static_cast<int32_t>(i), ty == kTokControl});
      if (ty == kTokUserDefined) ++m.n_user_defined;
    }
  }
  std::stable_sort(m.specials.begin(), m.specials.end(),
                   [](const Special& a, const Special& b) { return a.text.size() > b.text.size(); });
  for (size_t k = 0; k < m.specials.size(); ++k)
    m.by_first[static_cast<unsigned char>(m.specials[k].text[0])].push_back(static_cast<uint32_t>(k));
}

Tokenizer::~Tokenizer() = default;

std::vector<int32_t> Tokenizer::encode(std::string_view text, bool parse_special) const {
  const Impl& m = *impl_;
  std::vector<int32_t> out;
  out.reserve(text.size() / 3 + 4);
  Scratch s;
  size_t seg = 0;  // start of the text not yet encoded
  if (parse_special ? !m.specials.empty() : m.n_user_defined > 0) {
    // Strata _encode_matching: scan left to right, at each position the longest special that matches (CONTROL only
    // with parse_special); the text between matches goes through the pre-tokenizer and BPE on its own.
    const auto* p = reinterpret_cast<const unsigned char*>(text.data());
    for (size_t i = 0; i < text.size();) {
      const Special* hit = nullptr;
      for (const uint32_t k : m.by_first[p[i]]) {
        const Special& sp = m.specials[k];
        if ((parse_special || !sp.control) && sp.text.size() <= text.size() - i &&
            std::memcmp(p + i, sp.text.data(), sp.text.size()) == 0) {
          hit = &sp;
          break;
        }
      }
      if (!hit) {
        ++i;
        continue;
      }
      m.encode_plain(text.substr(seg, i - seg), out, s);
      out.push_back(hit->id);
      i += hit->text.size();
      seg = i;
    }
  }
  m.encode_plain(text.substr(seg), out, s);
  return out;
}

std::vector<int32_t> Tokenizer::encode_literal(std::string_view text) const {
  std::vector<int32_t> out;
  out.reserve(text.size() / 3 + 4);
  Scratch s;
  impl_->encode_plain(text, out, s);
  return out;
}

std::vector<std::pair<size_t, size_t>> Tokenizer::find_special_spans(std::string_view text) const {
  const Impl& m = *impl_;
  std::vector<std::pair<size_t, size_t>> spans;
  if (m.specials.empty() || text.empty()) return spans;
  const size_t max_sp = m.specials.front().text.size();  // specials sorted longest-first
  const size_t tail_guard_from = text.size() > max_sp ? text.size() - max_sp : 0;
  const auto* p = reinterpret_cast<const unsigned char*>(text.data());
  for (size_t i = 0; i < text.size();) {
    const Special* hit = nullptr;
    for (const uint32_t k : m.by_first[p[i]]) {
      const Special& sp = m.specials[k];
      if (sp.text.size() <= text.size() - i && std::memcmp(p + i, sp.text.data(), sp.text.size()) == 0) {
        hit = &sp;
        break;
      }
    }
    if (hit) {
      spans.emplace_back(i, i + hit->text.size());
      i += hit->text.size();
      continue;
    }
    if (i >= tail_guard_from && !m.by_first[p[i]].empty()) {
      spans.emplace_back(i, i + 1);
    }
    ++i;
  }
  return spans;
}

std::vector<int32_t> Tokenizer::encode_with_literal_spans(
    std::string_view text, bool parse_special,
    const std::vector<std::pair<size_t, size_t>>& literal_spans) const {
  if (literal_spans.empty()) return encode(text, parse_special);
  const Impl& m = *impl_;
  std::vector<int32_t> out;
  out.reserve(text.size() / 3 + 4);
  Scratch s;
  size_t seg = 0;
  size_t span_idx = 0;
  if (parse_special ? !m.specials.empty() : m.n_user_defined > 0) {
    const auto* p = reinterpret_cast<const unsigned char*>(text.data());
    for (size_t i = 0; i < text.size();) {
      while (span_idx < literal_spans.size() && literal_spans[span_idx].second <= i) ++span_idx;
      const Special* hit = nullptr;
      for (const uint32_t k : m.by_first[p[i]]) {
        const Special& sp = m.specials[k];
        if (!(parse_special || !sp.control) || sp.text.size() > text.size() - i) continue;
        if (std::memcmp(p + i, sp.text.data(), sp.text.size()) != 0) continue;
        const size_t match_end = i + sp.text.size();
        bool overlaps = false;
        for (size_t si = span_idx; si < literal_spans.size() && literal_spans[si].first < match_end; ++si) {
          if (literal_spans[si].second > i) {
            overlaps = true;
            break;
          }
        }
        if (!overlaps) {
          hit = &sp;
          break;
        }
      }
      if (!hit) {
        ++i;
        continue;
      }
      m.encode_plain(text.substr(seg, i - seg), out, s);
      out.push_back(hit->id);
      i += hit->text.size();
      seg = i;
    }
  }
  m.encode_plain(text.substr(seg), out, s);
  return out;
}

std::string Tokenizer::decode(const std::vector<int32_t>& ids) const {
  size_t n = 0;
  for (const int32_t id : ids) n += token_bytes(id).size();
  std::string out;
  out.reserve(n);
  for (const int32_t id : ids) out += impl_->bytes[static_cast<size_t>(id)];
  return out;
}

const std::string& Tokenizer::token_bytes(int32_t id) const {
  if (id < 0 || static_cast<size_t>(id) >= impl_->bytes.size())
    fail("tokenizer: token id {} is outside the vocabulary ({})", id, impl_->bytes.size());
  return impl_->bytes[static_cast<size_t>(id)];
}

int32_t Tokenizer::n_vocab() const { return static_cast<int32_t>(impl_->v.tokens.size()); }

int32_t Tokenizer::find(std::string_view token_text) const { return impl_->find(token_text); }

int32_t Tokenizer::type(int32_t id) const {
  const auto& t = impl_->v.types;
  return (id >= 0 && static_cast<size_t>(id) < t.size()) ? t[static_cast<size_t>(id)] : kTokUndefined;
}

bool Tokenizer::is_special(int32_t id) const {
  const int32_t t = type(id);
  return t == kTokControl || t == kTokUserDefined;
}

const VocabData& Tokenizer::data() const { return impl_->v; }

std::vector<std::string> Tokenizer::pre_split(std::string_view text) const {
  std::vector<std::string> out;
  Scratch s;
  split_text(text, impl_->cls, impl_->pre_kind, s, [&](size_t a, size_t b) { out.emplace_back(text.substr(a, b - a)); });
  return out;
}

// ---------------------------------------------------------------- streaming
size_t utf8_complete_prefix(std::string_view s) {
  const auto* p = reinterpret_cast<const unsigned char*>(s.data());
  const size_t n = s.size();
  // a cut sequence is a lead byte and at most two continuation bytes: look back over the last three bytes for its lead
  for (size_t back = 1; back <= 3 && back <= n; ++back) {
    if ((p[n - back] & 0xC0) == 0x80) continue;
    uint32_t cp = 0;
    size_t sub = 1;
    bool cut = false;
    return (utf8_next(p + n - back, back, cp, sub, cut) == 0 && cut) ? n - back : n;
  }
  return n;
}

std::string StreamDecoder::push(int32_t id) {
  pending_ += t_.token_bytes(id);
  const size_t k = utf8_complete_prefix(pending_);
  std::string out = pending_.substr(0, k);
  pending_.erase(0, k);
  return out;
}

std::string StreamDecoder::flush() {
  std::string out;
  const auto* p = reinterpret_cast<const unsigned char*>(pending_.data());
  for (size_t i = 0; i < pending_.size();) {
    uint32_t cp = 0;
    size_t sub = 1;
    bool cut = false;
    const size_t len = utf8_next(p + i, pending_.size() - i, cp, sub, cut);
    if (len) {
      out.append(pending_, i, len);
      i += len;
    } else {
      out += "\xEF\xBF\xBD";  // U+FFFD per maximal subpart (Python errors="replace")
      i += sub;
    }
  }
  pending_.clear();
  return out;
}

// ---------------------------------------------------------------- loading
VocabData load_vocab_dir(const fs::path& dir) {
  using nlohmann::json;
  VocabData v;
  {
    const json vocab = json::parse(read_file(dir / "vocab.json"));
    if (!vocab.is_object()) fail("tokenizer: {} is not an object", (dir / "vocab.json").string());
    v.tokens.resize(vocab.size());
    std::vector<char> seen(vocab.size(), 0);
    for (auto it = vocab.begin(); it != vocab.end(); ++it) {
      const int64_t id = it.value().get<int64_t>();
      if (id < 0 || static_cast<size_t>(id) >= seen.size() || seen[static_cast<size_t>(id)])
        fail("tokenizer: vocab.json id {} of '{}' is out of range or repeated (ids must be 0..{})", id, it.key(), seen.size() - 1);
      seen[static_cast<size_t>(id)] = 1;
      v.tokens[static_cast<size_t>(id)] = it.key();
    }
  }
  {
    const std::string text = read_file(dir / "merges.txt");
    size_t a = 0;
    while (a < text.size()) {
      size_t b = text.find('\n', a);
      if (b == std::string::npos) b = text.size();
      std::string_view line(text.data() + a, b - a);
      if (!line.empty() && line.back() == '\r') line.remove_suffix(1);  // the byte alphabet has no raw \r
      if (!line.empty() && !(v.merges.empty() && line.starts_with("#version"))) v.merges.emplace_back(line);
      a = b + 1;
    }
  }
  if (fs::exists(dir / "token_type.json")) {
    const json types = json::parse(read_file(dir / "token_type.json"));
    v.types.reserve(types.size());
    for (const auto& t : types) v.types.push_back(t.get<int32_t>());
  }
  if (fs::exists(dir / "tokenizer.json")) {
    const json cfg = json::parse(read_file(dir / "tokenizer.json"));
    v.model = cfg.value("model", v.model);
    v.pre = cfg.value("pre", v.pre);
    v.add_bos = cfg.value("add_bos_token", v.add_bos);
    if (cfg.contains("special_ids") && cfg["special_ids"].is_object()) {
      const json& sp = cfg["special_ids"];
      v.bos = sp.value("tokenizer.ggml.bos_token_id", v.bos);
      v.eos = sp.value("tokenizer.ggml.eos_token_id", v.eos);
      v.pad = sp.value("tokenizer.ggml.padding_token_id", v.pad);
    }
  }
  if (fs::exists(dir / "chat_template.jinja")) v.chat_template = read_file(dir / "chat_template.jinja");
  return v;
}

VocabData load_vocab_gguf(const gguf::ModelFiles& mf) {
  using gguf::ValueType;
  VocabData v;
  auto str = [&](const char* key, std::string& dst) {
    if (const gguf::Value* x = mf.kv(key)) dst = x->as_string();
  };
  auto id = [&](const char* key, int32_t& dst) {
    if (const gguf::Value* x = mf.kv(key)) dst = static_cast<int32_t>(x->as_int());
  };
  auto strings = [&](const char* key, bool required) -> const gguf::Value* {
    const gguf::Value* x = mf.kv(key);
    if (x && (x->type != ValueType::ARRAY || x->elem != ValueType::STRING)) fail("tokenizer: GGUF {} is not a string array", key);
    if (!x && required) fail("tokenizer: GGUF has no {}; it does not carry a tokenizer", key);
    return x;
  };
  str("tokenizer.ggml.model", v.model);
  str("tokenizer.ggml.pre", v.pre);
  v.tokens = strings("tokenizer.ggml.tokens", true)->strings;
  v.merges = strings("tokenizer.ggml.merges", true)->strings;
  if (const gguf::Value* t = mf.kv("tokenizer.ggml.token_type")) {
    if (t->type != ValueType::ARRAY || t->ints.size() != t->count) fail("tokenizer: GGUF tokenizer.ggml.token_type is not an integer array");
    v.types.reserve(t->ints.size());
    for (const int64_t x : t->ints) v.types.push_back(static_cast<int32_t>(x));
  }
  id("tokenizer.ggml.bos_token_id", v.bos);
  id("tokenizer.ggml.eos_token_id", v.eos);
  id("tokenizer.ggml.padding_token_id", v.pad);
  if (const gguf::Value* x = mf.kv("tokenizer.ggml.add_bos_token")) v.add_bos = x->as_int() != 0;
  str("tokenizer.chat_template", v.chat_template);
  return v;
}

}  // namespace vx::serve
