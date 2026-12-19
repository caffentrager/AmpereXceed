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
#include "fitq/fitq_file.h"
#include "gguf/gguf.h"
#include "llama/unicode-data.h"

namespace vx::serve {
namespace {

namespace fs = std::filesystem;

// ---------------------------------------------------------------- code point classes
// 7-class code point table serving both qwen35 (only \p{L}|\p{M}, \p{N}, \s) and Mistral Tekken v15
// (which distinguishes Lu|Lt, Ll, Lm|Lo, M, N, \s, Other).
enum : uint8_t {
  kOther = 0,
  kNum = 1,
  kSpace = 2,
  kMark = 3,
  kLetterOther = 4,  // Lm | Lo
  kLetterUpper = 5,  // Lu | Lt
  kLetterLower = 6,  // Ll
};

enum class PreKind : uint8_t { Qwen35, Tekken, TekkenNum3 };

constexpr uint16_t kFlagNumber = 0x0002, kFlagLetter = 0x0004, kFlagMark = 0x0010;  // llama.cpp unicode_cpt_flags

struct CpRange {
  uint32_t first, last;
  uint8_t cls;
};
struct CpSpan {
  uint32_t first, last;
};

// Lu|Lt letters in Unicode 15.0 without an entry in unicode_map_lowercase (e.g., math bold/italic capitals).
constexpr CpSpan kExtraUpper[] = {
    {0x003D2, 0x003D4}, {0x02102, 0x02102}, {0x02107, 0x02107}, {0x0210B, 0x0210D}, {0x02110, 0x02112},
    {0x02115, 0x02115}, {0x02119, 0x0211D}, {0x02124, 0x02124}, {0x02128, 0x02128}, {0x0212C, 0x0212D},
    {0x02130, 0x02131}, {0x02133, 0x02133}, {0x0213E, 0x0213F}, {0x02145, 0x02145}, {0x1D400, 0x1D419},
    {0x1D434, 0x1D44D}, {0x1D468, 0x1D481}, {0x1D49C, 0x1D49C}, {0x1D49E, 0x1D49F}, {0x1D4A2, 0x1D4A2},
    {0x1D4A5, 0x1D4A6}, {0x1D4A9, 0x1D4AC}, {0x1D4AE, 0x1D4B5}, {0x1D4D0, 0x1D4E9}, {0x1D504, 0x1D505},
    {0x1D507, 0x1D50A}, {0x1D50D, 0x1D514}, {0x1D516, 0x1D51C}, {0x1D538, 0x1D539}, {0x1D53B, 0x1D53E},
    {0x1D540, 0x1D544}, {0x1D546, 0x1D546}, {0x1D54A, 0x1D550}, {0x1D56C, 0x1D585}, {0x1D5A0, 0x1D5B9},
    {0x1D5D4, 0x1D5ED}, {0x1D608, 0x1D621}, {0x1D63C, 0x1D655}, {0x1D670, 0x1D689}, {0x1D6A8, 0x1D6C0},
    {0x1D6E2, 0x1D6FA}, {0x1D71C, 0x1D734}, {0x1D756, 0x1D76E}, {0x1D790, 0x1D7A8}, {0x1D7CA, 0x1D7CA},
};

// Ll letters in Unicode 15.0 without an entry in unicode_map_uppercase (e.g., ß, ligatures, IPA, math lowercase).
constexpr CpSpan kExtraLower[] = {
    {0x000DF, 0x000DF}, {0x00138, 0x00138}, {0x00149, 0x00149}, {0x0018D, 0x0018D}, {0x0019B, 0x0019B},
    {0x001AA, 0x001AB}, {0x001BA, 0x001BA}, {0x001BE, 0x001BE}, {0x001F0, 0x001F0}, {0x00221, 0x00221},
    {0x00234, 0x00239}, {0x00255, 0x00255}, {0x00258, 0x00258}, {0x0025A, 0x0025A}, {0x0025D, 0x0025F},
    {0x00262, 0x00262}, {0x00264, 0x00264}, {0x00267, 0x00267}, {0x0026D, 0x0026E}, {0x00270, 0x00270},
    {0x00273, 0x00274}, {0x00276, 0x0027C}, {0x0027E, 0x0027F}, {0x00281, 0x00281}, {0x00284, 0x00286},
    {0x0028D, 0x00291}, {0x00293, 0x00293}, {0x00295, 0x0029C}, {0x0029F, 0x002AF}, {0x00390, 0x00390},
    {0x003B0, 0x003B0}, {0x003FC, 0x003FC}, {0x00560, 0x00560}, {0x00587, 0x00588}, {0x01D00, 0x01D2B},
    {0x01D6B, 0x01D77}, {0x01D7A, 0x01D7C}, {0x01D7E, 0x01D8D}, {0x01D8F, 0x01D9A}, {0x01E96, 0x01E9A},
    {0x01E9C, 0x01E9D}, {0x01E9F, 0x01E9F}, {0x01F50, 0x01F50}, {0x01F52, 0x01F52}, {0x01F54, 0x01F54},
    {0x01F56, 0x01F56}, {0x01FB2, 0x01FB2}, {0x01FB4, 0x01FB4}, {0x01FB6, 0x01FB7}, {0x01FC2, 0x01FC2},
    {0x01FC4, 0x01FC4}, {0x01FC6, 0x01FC7}, {0x01FD2, 0x01FD3}, {0x01FD6, 0x01FD7}, {0x01FE2, 0x01FE4},
    {0x01FE6, 0x01FE7}, {0x01FF2, 0x01FF2}, {0x01FF4, 0x01FF4}, {0x01FF6, 0x01FF7}, {0x0210A, 0x0210A},
    {0x0210E, 0x0210F}, {0x02113, 0x02113}, {0x0212F, 0x0212F}, {0x02134, 0x02134}, {0x02139, 0x02139},
    {0x0213C, 0x0213D}, {0x02146, 0x02149}, {0x02C71, 0x02C71}, {0x02C74, 0x02C74}, {0x02C77, 0x02C7B},
    {0x02CE4, 0x02CE4}, {0x0A730, 0x0A731}, {0x0A771, 0x0A778}, {0x0A78E, 0x0A78E}, {0x0A795, 0x0A795},
    {0x0A7AF, 0x0A7AF}, {0x0A7D3, 0x0A7D3}, {0x0A7D5, 0x0A7D5}, {0x0A7FA, 0x0A7FA}, {0x0AB30, 0x0AB52},
    {0x0AB54, 0x0AB5A}, {0x0AB60, 0x0AB68}, {0x0FB00, 0x0FB06}, {0x0FB13, 0x0FB17}, {0x1D41A, 0x1D433},
    {0x1D44E, 0x1D454}, {0x1D456, 0x1D467}, {0x1D482, 0x1D49B}, {0x1D4B6, 0x1D4B9}, {0x1D4BB, 0x1D4BB},
    {0x1D4BD, 0x1D4C3}, {0x1D4C5, 0x1D4CF}, {0x1D4EA, 0x1D503}, {0x1D51E, 0x1D537}, {0x1D552, 0x1D56B},
    {0x1D586, 0x1D59F}, {0x1D5BA, 0x1D5D3}, {0x1D5EE, 0x1D607}, {0x1D622, 0x1D63B}, {0x1D656, 0x1D66F},
    {0x1D68A, 0x1D6A5}, {0x1D6C2, 0x1D6DA}, {0x1D6DC, 0x1D6E1}, {0x1D6FC, 0x1D714}, {0x1D716, 0x1D71B},
    {0x1D736, 0x1D74E}, {0x1D750, 0x1D755}, {0x1D770, 0x1D788}, {0x1D78A, 0x1D78F}, {0x1D7AA, 0x1D7C2},
    {0x1D7C4, 0x1D7C9}, {0x1D7CB, 0x1D7CB}, {0x1DF00, 0x1DF09}, {0x1DF0B, 0x1DF1E}, {0x1DF25, 0x1DF2A},
};

// Letters, marks, and numbers assigned in Unicode 16 and 17 (unassigned in unicode-data.cpp, Unicode 15), matching
// Python `regex` category tables. Whitespace (\s) is identical in both.
constexpr CpRange kUnicode16_17[] = {
    {0x0088F, 0x0088F, kLetterOther}, {0x00897, 0x00897, kMark},        {0x00C5C, 0x00C5C, kLetterOther},
    {0x00CDC, 0x00CDC, kLetterOther}, {0x01ACF, 0x01ADD, kMark},        {0x01AE0, 0x01AEB, kMark},
    {0x01C89, 0x01C89, kLetterUpper}, {0x01C8A, 0x01C8A, kLetterLower}, {0x0A7CB, 0x0A7CD, kLetterUpper},
    {0x0A7CE, 0x0A7CF, kLetterLower}, {0x0A7D2, 0x0A7D2, kLetterUpper}, {0x0A7D4, 0x0A7D4, kLetterUpper},
    {0x0A7DA, 0x0A7DA, kLetterUpper}, {0x0A7DB, 0x0A7DB, kLetterLower}, {0x0A7DC, 0x0A7DC, kLetterUpper},
    {0x0A7F1, 0x0A7F1, kLetterOther}, {0x105C0, 0x105F3, kLetterOther}, {0x10940, 0x10959, kLetterOther},
    {0x10D40, 0x10D49, kNum},         {0x10D4A, 0x10D65, kLetterOther}, {0x10D69, 0x10D6D, kMark},
    {0x10D6F, 0x10D85, kLetterOther}, {0x10EC2, 0x10EC7, kLetterOther}, {0x10EFA, 0x10EFC, kMark},
    {0x11380, 0x11389, kLetterOther}, {0x1138B, 0x1138B, kLetterOther}, {0x1138E, 0x1138E, kLetterOther},
    {0x11390, 0x113B5, kLetterOther}, {0x113B7, 0x113C0, kLetterOther}, {0x113C2, 0x113C2, kMark},
    {0x113C5, 0x113C5, kMark},        {0x113C7, 0x113CA, kMark},        {0x113CC, 0x113D3, kMark},
    {0x113E1, 0x113E2, kMark},        {0x116D0, 0x116E3, kNum},         {0x11B60, 0x11B67, kMark},
    {0x11BC0, 0x11BE0, kLetterOther}, {0x11BF0, 0x11BF9, kNum},         {0x11DB0, 0x11DDB, kLetterOther},
    {0x11DE0, 0x11DE9, kNum},         {0x11F5A, 0x11F5A, kMark},        {0x13460, 0x143FA, kLetterOther},
    {0x16100, 0x1612F, kLetterOther}, {0x16130, 0x16139, kNum},         {0x16D40, 0x16D6C, kLetterOther},
    {0x16D70, 0x16D79, kNum},         {0x16EA0, 0x16EB8, kLetterUpper}, {0x16EBB, 0x16ED3, kLetterLower},
    {0x16FF2, 0x16FF3, kLetterOther}, {0x16FF4, 0x16FF6, kNum},         {0x187F8, 0x187FF, kLetterOther},
    {0x18CFF, 0x18CFF, kLetterOther}, {0x18D09, 0x18D1E, kLetterOther}, {0x18D80, 0x18DF2, kLetterOther},
    {0x1CCF0, 0x1CCF9, kNum},         {0x1E5D0, 0x1E5F0, kLetterOther}, {0x1E5F1, 0x1E5FA, kNum},
    {0x1E6C0, 0x1E6DE, kLetterOther}, {0x1E6E0, 0x1E6F5, kLetterOther}, {0x1E6FE, 0x1E6FF, kLetterOther},
    {0x2B73A, 0x2B73F, kLetterOther}, {0x2CEA2, 0x2CEAD, kLetterOther}, {0x323B0, 0x33479, kLetterOther},
};

// One byte per code point (1.1 MB), built once from llama.cpp unicode-data.cpp plus case-class deltas.
const uint8_t* class_table() {
  static const std::vector<uint8_t> table = [] {
    std::vector<uint8_t> t(MAX_CODEPOINTS, kOther);
    const auto* r = unicode_ranges_flags.begin();
    for (size_t i = 0; i + 1 < unicode_ranges_flags.size(); ++i) {
      const uint16_t f = r[i].second;
      const uint8_t k = (f & kFlagLetter)   ? kLetterOther
                        : (f & kFlagMark)   ? kMark
                        : (f & kFlagNumber) ? kNum
                                            : kOther;
      const uint32_t end = std::min<uint32_t>(r[i + 1].first, MAX_CODEPOINTS);
      if (k != kOther && r[i].first < end) std::fill(t.begin() + r[i].first, t.begin() + end, k);
    }
    for (const auto& p : unicode_map_uppercase) {
      if (p.first < MAX_CODEPOINTS && t[p.first] == kLetterOther) t[p.first] = kLetterLower;
    }
    for (const auto& p : unicode_map_lowercase) {
      // Applied second so titlecase (Lt, present in both maps) maps to kLetterUpper.
      if (p.first < MAX_CODEPOINTS && (t[p.first] == kLetterOther || t[p.first] == kLetterLower)) t[p.first] = kLetterUpper;
    }
    for (const CpSpan& s : kExtraUpper) std::fill(t.begin() + s.first, t.begin() + s.last + 1, kLetterUpper);
    for (const CpSpan& s : kExtraLower) std::fill(t.begin() + s.first, t.begin() + s.last + 1, kLetterLower);
    for (const CpRange& a : kUnicode16_17) std::fill(t.begin() + a.first, t.begin() + a.last + 1, a.cls);
    for (const uint32_t cp : unicode_set_whitespace) t[cp] = kSpace;
    return t;
  }();
  return table.data();
}

inline bool is_lm(uint8_t k) { return k >= kMark; }
inline bool is_tekken_lead(uint32_t c, uint8_t k) { return c != '\r' && c != '\n' && k != kNum && k < kLetterOther; }
inline bool is_tekken_upper(uint8_t k) { return k == kLetterUpper || k == kLetterOther || k == kMark; }
inline bool is_tekken_lower(uint8_t k) { return k == kLetterLower || k == kLetterOther || k == kMark; }
inline bool is_tekken_punct(uint8_t k) { return k == kOther || k == kMark; }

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
  std::vector<size_t> bpe_off;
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

// The Mistral Tekken v15 pre-tokenizer over code points cp[0, n):
//   1 [^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+
//   2 [^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*
//   3 \p{N}{1,3}(?=(?:\p{N}{3})*(?!\p{N}))|\p{N}{1,2}  (when num3 == true; single \p{N} when num3 == false)
//   4  ?[^\s\p{L}\p{N}]+[\r\n/]*
//   5 \s*[\r\n]+   6 \s+(?!\S)   7 \s+
// Exact regex backtracking semantics: U* consumes greedily, then if the next code point is not L, backtracks to the
// rightmost code point in the U-run that is also in L (handles Lm/Lo/M followed by Lu/Lt, e.g., "서A" -> ["서", "A"]).
template <class F>
void split_tekken(const uint32_t* cp, size_t n, const uint8_t* cls, bool num3, F&& piece) {
  auto match_alt1_body = [&](size_t j0) -> size_t {
    if (j0 >= n) return 0;
    size_t j = j0;
    while (j < n && is_tekken_upper(cls[cp[j]])) ++j;
    if (j < n && is_tekken_lower(cls[cp[j]])) {
      while (j < n && is_tekken_lower(cls[cp[j]])) ++j;
      return j;
    }
    while (j > j0) {
      --j;
      if (is_tekken_lower(cls[cp[j]])) return j + 1;
    }
    return 0;
  };
  auto match_alt2_body = [&](size_t j0) -> size_t {
    if (j0 >= n || !is_tekken_upper(cls[cp[j0]])) return 0;
    size_t j = j0 + 1;
    while (j < n && is_tekken_upper(cls[cp[j]])) ++j;
    while (j < n && is_tekken_lower(cls[cp[j]])) ++j;
    return j;
  };

  size_t i = 0;
  while (i < n) {
    const uint32_t c = cp[i];
    const uint8_t k = cls[c];
    const bool lead = is_tekken_lead(c, k);
    size_t e = 0;
    // Alt 1: Lead? U* L+
    if (lead) e = match_alt1_body(i + 1);
    if (!e) e = match_alt1_body(i);
    // Alt 2: Lead? U+ L*
    if (!e && lead) e = match_alt2_body(i + 1);
    if (!e) e = match_alt2_body(i);
    // Alt 3/4: numbers (right-aligned 1..3 digit chunks when num3, else single digit)
    if (!e && k == kNum) {
      if (num3) {
        size_t j = i + 1;
        while (j < n && cls[cp[j]] == kNum) ++j;
        const size_t run = j - i;
        e = i + ((run - 1) % 3) + 1;
      } else {
        e = i + 1;
      }
    }
    // Alt 5:  ?[^\s\p{L}\p{N}]+[\r\n/]*
    if (!e) {
      size_t j = i;
      if (c == ' ' && i + 1 < n && is_tekken_punct(cls[cp[i + 1]])) j = i + 1;
      if (is_tekken_punct(cls[cp[j]])) {
        while (j < n && is_tekken_punct(cls[cp[j]])) ++j;
        while (j < n && (cp[j] == '\r' || cp[j] == '\n' || cp[j] == '/')) ++j;
        e = j;
      }
    }
    // Alt 6/7/8: \s*[\r\n]+ | \s+(?!\S) | \s+
    if (!e) {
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
  auto emit = [&](size_t a, size_t b) { piece(s.off[a], s.off[b]); };
  switch (pre) {
    case PreKind::Qwen35:
      split_qwen35(s.cp.data(), s.cp.size(), cls, emit);
      break;
    case PreKind::Tekken:
      split_tekken(s.cp.data(), s.cp.size(), cls, false, emit);
      break;
    case PreKind::TekkenNum3:
      split_tekken(s.cp.data(), s.cp.size(), cls, true, emit);
      break;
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
  PreKind pre = PreKind::Qwen35;
  bool ignore_merges = false;  // qwen4 / tekken / tekken-num3: whole normal token lookup before BPE
  bool rank_bpe = false;       // tekken / tekken-num3 without tokenizer.ggml.merges: normal token ID is BPE rank
  const uint8_t* cls = class_table();

  static constexpr size_t kScanMax = 64;  // words up to this many bytes use the scan, longer ones the heap (Strata HEAP_MIN)

  int32_t find(std::string_view s) const {
    const auto it = ids.find(s);
    return it == ids.end() ? -1 : it->second;
  }

  int32_t find_normal(std::string_view s) const {
    const int32_t id = find(s);
    return (id >= 0 && v.types[static_cast<size_t>(id)] == kTokNormal) ? id : -1;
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
      if (rank_bpe) {
        s.bpe_off.clear();
        s.bpe_off.reserve(n + 1);
        for (size_t i = 0; i < n; ++i) {
          s.bpe_off.push_back(s.word_bpe.size());
          s.word_bpe += byte_bpe[p[i]];
        }
        s.bpe_off.push_back(s.word_bpe.size());
      } else {
        for (size_t i = 0; i < n; ++i) s.word_bpe += byte_bpe[p[i]];
      }
      const int32_t whole = find_normal(s.word_bpe);
      if (whole >= 0) {
        out.push_back(whole);
        return;
      }
      if (rank_bpe) {
        if (n <= kScanMax) {
          bpe_rank_scan(p, n, out, s);
        } else {
          bpe_rank_heap(p, n, out, s);
        }
        return;
      }
    }
    if (n <= kScanMax) {
      bpe_scan(p, n, out, s);
    } else {
      bpe_heap(p, n, out, s);
    }
  }

  // Tiktoken/Tekken rank-based BPE (when tokenizer.ggml.merges is absent): iteratively merge the adjacent pair whose
  // concatenated byte-alphabet string exists as a NORMAL vocab token with the lowest token ID (ties: leftmost).
  void bpe_rank_scan(const unsigned char* p, size_t n, std::vector<int32_t>& out, Scratch& s) const {
    auto& sym = s.sym;
    auto& rk = s.rank;
    auto& seg_off = s.bpe_off;
    sym.resize(n);
    rk.resize(n);
    for (size_t i = 0; i < n; ++i) sym[i] = byte_id[p[i]];
    const std::string_view wb(s.word_bpe);
    auto pair = [&](size_t i) {
      const int32_t id = find_normal(wb.substr(seg_off[i], seg_off[i + 2] - seg_off[i]));
      rk[i] = id >= 0 ? id : INT32_MAX;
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
      sym[best] = br;
      std::copy(sym.begin() + static_cast<std::ptrdiff_t>(best + 2), sym.begin() + static_cast<std::ptrdiff_t>(m),
                sym.begin() + static_cast<std::ptrdiff_t>(best + 1));
      std::copy(seg_off.begin() + static_cast<std::ptrdiff_t>(best + 2), seg_off.begin() + static_cast<std::ptrdiff_t>(m + 1),
                seg_off.begin() + static_cast<std::ptrdiff_t>(best + 1));
      std::copy(rk.begin() + static_cast<std::ptrdiff_t>(best + 1), rk.begin() + static_cast<std::ptrdiff_t>(m - 1),
                rk.begin() + static_cast<std::ptrdiff_t>(best));
      --m;
      if (best + 1 < m) pair(best);
      if (best > 0) pair(best - 1);
    }
    out.insert(out.end(), sym.begin(), sym.begin() + static_cast<std::ptrdiff_t>(m));
  }

  // O(n log n) heap variant of bpe_rank_scan for pieces longer than kScanMax bytes.
  void bpe_rank_heap(const unsigned char* p, size_t n, std::vector<int32_t>& out, Scratch& s) const {
    auto& sym = s.sym;
    auto& prv = s.prev;
    auto& nxt = s.next;
    auto& heap = s.heap;
    const auto& bpe_off = s.bpe_off;
    sym.resize(n);
    prv.resize(n);
    nxt.resize(n);
    heap.clear();
    const auto last = static_cast<int32_t>(n) - 1;
    for (int32_t i = 0; i <= last; ++i) {
      sym[static_cast<size_t>(i)] = byte_id[p[i]];
      prv[static_cast<size_t>(i)] = i - 1;
      nxt[static_cast<size_t>(i)] = i < last ? i + 1 : -1;
    }
    const std::string_view wb(s.word_bpe);
    const size_t total_end = bpe_off[n];
    auto push = [&](int32_t i, int32_t j) {
      const int32_t k = nxt[static_cast<size_t>(j)];
      const size_t start = bpe_off[static_cast<size_t>(i)];
      const size_t end = k >= 0 ? bpe_off[static_cast<size_t>(k)] : total_end;
      const int32_t id = find_normal(wb.substr(start, end - start));
      if (id >= 0) heap.push_back(Cand{id, i, sym[static_cast<size_t>(i)], sym[static_cast<size_t>(j)], id});
    };
    for (int32_t i = 0; i < last; ++i) push(i, i + 1);
    std::make_heap(heap.begin(), heap.end(), CandAfter{});
    while (!heap.empty()) {
      std::pop_heap(heap.begin(), heap.end(), CandAfter{});
      const Cand c = heap.back();
      heap.pop_back();
      const int32_t i = c.pos;
      const int32_t j = nxt[static_cast<size_t>(i)];
      if (sym[static_cast<size_t>(i)] != c.left || j < 0 || sym[static_cast<size_t>(j)] != c.right) continue;  // stale
      sym[static_cast<size_t>(i)] = c.merged;
      sym[static_cast<size_t>(j)] = -1;
      const int32_t k = nxt[static_cast<size_t>(j)];
      nxt[static_cast<size_t>(i)] = k;
      if (k >= 0) {
        prv[static_cast<size_t>(k)] = i;
        const size_t before = heap.size();
        push(i, k);
        if (heap.size() != before) std::push_heap(heap.begin(), heap.end(), CandAfter{});
      }
      const int32_t prev_i = prv[static_cast<size_t>(i)];
      if (prev_i >= 0) {
        const size_t before = heap.size();
        push(prev_i, i);
        if (heap.size() != before) std::push_heap(heap.begin(), heap.end(), CandAfter{});
      }
    }
    for (int32_t i = 0; i >= 0; i = nxt[static_cast<size_t>(i)]) out.push_back(sym[static_cast<size_t>(i)]);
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
    split_text(text, cls, pre, s, [&](size_t a, size_t b) { bpe(p + a, b - a, out, s); });
  }
};

Tokenizer::Tokenizer(VocabData v) : impl_(std::make_unique<Impl>()) {
  Impl& m = *impl_;
  m.v = std::move(v);
  VocabData& d = m.v;
  if (d.model != "gpt2") fail("tokenizer: model '{}' is not byte-level BPE (gpt2)", d.model);
  if (d.pre == "qwen35" || d.pre == "qwen4") {
    m.pre = PreKind::Qwen35;
  } else if (d.pre == "tekken") {
    m.pre = PreKind::Tekken;
  } else if (d.pre == "tekken-num3") {
    m.pre = PreKind::TekkenNum3;
  } else {
    fail("tokenizer: pre-tokenizer '{}' is not implemented (qwen35/qwen4/tekken/tekken-num3 only)", d.pre);
  }
  m.ignore_merges = d.ignore_merges || d.pre == "qwen4" || d.pre == "tekken" || d.pre == "tekken-num3";
  m.rank_bpe = (m.pre == PreKind::Tekken || m.pre == PreKind::TekkenNum3) && d.merges.empty();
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
  split_text(text, impl_->cls, impl_->pre, s, [&](size_t a, size_t b) { out.emplace_back(text.substr(a, b - a)); });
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
namespace {

VocabData load_vocab_dir_impl(const fs::path& dir, const fitq::FitqFile* fitq_verify) {
  using nlohmann::json;
  auto verify_if_fitq = [&](std::string_view fname) {
    if (fitq_verify) fitq_verify->verify_used_source_file(fname);
  };
  VocabData v;
  {
    verify_if_fitq("vocab.json");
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
    verify_if_fitq("merges.txt");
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
    verify_if_fitq("token_type.json");
    const json types = json::parse(read_file(dir / "token_type.json"));
    v.types.reserve(types.size());
    for (const auto& t : types) v.types.push_back(t.get<int32_t>());
  }
  if (fs::exists(dir / "tokenizer.json")) {
    verify_if_fitq("tokenizer.json");
    const json cfg = json::parse(read_file(dir / "tokenizer.json"));
    v.model = cfg.value("model", v.model);
    v.pre = cfg.value("pre", v.pre);
    v.add_bos = cfg.value("add_bos_token", v.add_bos);
    v.ignore_merges = cfg.value("ignore_merges", v.ignore_merges);
    if (cfg.contains("special_ids") && cfg["special_ids"].is_object()) {
      const json& sp = cfg["special_ids"];
      v.bos = sp.value("tokenizer.ggml.bos_token_id", v.bos);
      v.eos = sp.value("tokenizer.ggml.eos_token_id", v.eos);
      v.pad = sp.value("tokenizer.ggml.padding_token_id", v.pad);
    }
  }
  if (fs::exists(dir / "chat_template.jinja")) {
    verify_if_fitq("chat_template.jinja");
    v.chat_template = read_file(dir / "chat_template.jinja");
  }
  return v;
}

}  // namespace

VocabData load_vocab_dir(const fs::path& dir) {
  return load_vocab_dir_impl(dir, nullptr);
}

namespace {

std::string decode_base64(std::string_view in) {
  static constexpr std::array<int8_t, 256> kDec = [] {
    std::array<int8_t, 256> t{};
    t.fill(-1);
    for (int i = 0; i < 26; ++i) t[static_cast<size_t>('A' + i)] = static_cast<int8_t>(i);
    for (int i = 0; i < 26; ++i) t[static_cast<size_t>('a' + i)] = static_cast<int8_t>(26 + i);
    for (int i = 0; i < 10; ++i) t[static_cast<size_t>('0' + i)] = static_cast<int8_t>(52 + i);
    t[static_cast<size_t>('+')] = 62;
    t[static_cast<size_t>('/')] = 63;
    return t;
  }();
  std::string out;
  out.reserve((in.size() * 3) / 4);
  uint32_t acc = 0;
  int bits = 0;
  for (unsigned char c : in) {
    if (c == '=') break;
    if (c == ' ' || c == '\r' || c == '\n' || c == '\t') continue;
    const int8_t v = kDec[c];
    if (v < 0) fail("tokenizer: invalid base64 byte 0x{:02X} in tekken.json", c);
    acc = (acc << 6) | static_cast<uint32_t>(v);
    bits += 6;
    if (bits >= 8) {
      bits -= 8;
      out.push_back(static_cast<char>((acc >> bits) & 0xFFu));
    }
  }
  return out;
}

}  // namespace

namespace {

VocabData load_vocab_tekken_json_impl(const fs::path& tekken_path, const fs::path& folder_dir,
                                      const fitq::FitqFile* fitq_verify) {
  using nlohmann::json;
  const json root = json::parse(read_file(tekken_path));
  if (!root.is_object() || !root.contains("vocab") || !root["vocab"].is_array()) {
    fail("tokenizer: {} is not a valid tekken.json file", tekken_path.string());
  }
  const json& cfg = root.contains("config") && root["config"].is_object() ? root["config"] : json::object();
  const int64_t n_special_i64 = cfg.value("default_num_special_tokens", int64_t{1000});
  if (n_special_i64 < 0) {
    fail("tokenizer: tekken.json negative default_num_special_tokens {}", n_special_i64);
  }
  const size_t n_special = static_cast<size_t>(n_special_i64);
  const json& jvocab = root["vocab"];
  const int64_t raw_total_i64 = static_cast<int64_t>(n_special + jvocab.size());
  const int64_t vocab_default_i64 = cfg.contains("default_vocab_size")
                                        ? cfg["default_vocab_size"].get<int64_t>()
                                        : cfg.value("num_vocab_tokens", raw_total_i64);
  if (vocab_default_i64 < n_special_i64) {
    fail("tokenizer: tekken.json default_vocab_size {} < default_num_special_tokens {}",
         vocab_default_i64, n_special_i64);
  }
  // Active Tekken vocabulary size is default_vocab_size; extra tail ranks >= total are inactive.
  const size_t total = static_cast<size_t>(vocab_default_i64);

  VocabData v;
  v.model = "gpt2";
  const std::string pat = cfg.value("pattern", std::string{});
  v.pre = (pat.find("{1,3}") != std::string::npos) ? "tekken-num3" : "tekken";
  v.add_bos = true;
  v.ignore_merges = true;
  v.tokens.resize(total);
  v.types.assign(total, kTokUnused);

  // Fill reserved special slots [0..n_special) first so gaps get unique unused labels.
  for (size_t i = 0; i < n_special && i < total; ++i) {
    v.tokens[i] = "<SPECIAL_" + std::to_string(i) + ">";
    v.types[i] = kTokUnused;
  }
  if (root.contains("special_tokens") && root["special_tokens"].is_array()) {
    for (const auto& sp : root["special_tokens"]) {
      if (!sp.is_object() || !sp.contains("rank") || !sp.contains("token_str")) continue;
      const int64_t rk = sp["rank"].get<int64_t>();
      if (rk < 0 || static_cast<size_t>(rk) >= total) {
        fail("tokenizer: tekken.json special token rank {} out of range [0..{})", rk, total);
      }
      const std::string s = sp["token_str"].get<std::string>();
      const bool is_ctrl = sp.value("is_control", true);
      const size_t id = static_cast<size_t>(rk);
      v.tokens[id] = s;
      // Reserved placeholder tokens (<SPECIAL_N>) stay kTokUnused so grammar tries skip them cleanly.
      const bool is_placeholder = (s.rfind("<SPECIAL_", 0) == 0 && !s.empty() && s.back() == '>');
      v.types[id] = is_placeholder ? kTokUnused : (is_ctrl ? kTokControl : kTokUserDefined);
      if (s == "<s>") v.bos = static_cast<int32_t>(id);
      else if (s == "</s>") v.eos = static_cast<int32_t>(id);
      else if (s == "<pad>") v.pad = static_cast<int32_t>(id);
    }
  }

  // Convert raw token_bytes (base64) into GPT-2 byte-level alphabet UTF-8 strings.
  const auto alphabet = byte_alphabet();
  std::array<std::string, 256> b2u;
  for (uint32_t b = 0; b < 256; ++b) append_utf8(b2u[b], alphabet[b]);

  for (const auto& ent : jvocab) {
    if (!ent.is_object() || !ent.contains("rank") || !ent.contains("token_bytes")) continue;
    const int64_t rk = ent["rank"].get<int64_t>();
    if (rk < 0) {
      fail("tokenizer: tekken.json negative vocab rank {}", rk);
    }
    const size_t id = n_special + static_cast<size_t>(rk);
    if (id >= total) continue;  // Clamp to active default_vocab_size per Tekken spec
    const std::string raw = decode_base64(ent["token_bytes"].get<std::string>());
    std::string bpe_str;
    bpe_str.reserve(raw.size() * 2);
    for (unsigned char b : raw) bpe_str += b2u[b];
    v.tokens[id] = std::move(bpe_str);
    v.types[id] = kTokNormal;
  }

  const fs::path base_dir = folder_dir.empty() ? tekken_path.parent_path() : folder_dir;
  if (fs::exists(base_dir / "chat_template.jinja")) {
    if (fitq_verify) fitq_verify->verify_used_source_file("chat_template.jinja");
    v.chat_template = read_file(base_dir / "chat_template.jinja");
  } else if (fs::exists(base_dir / "tokenizer_config.json")) {
    if (fitq_verify) fitq_verify->verify_used_source_file("tokenizer_config.json");
    try {
      const json tc = json::parse(read_file(base_dir / "tokenizer_config.json"));
      if (tc.contains("chat_template") && tc["chat_template"].is_string()) {
        v.chat_template = tc["chat_template"].get<std::string>();
      }
    } catch (...) {
    }
  }
  if (v.chat_template.empty()) {
    auto has_tok = [&](std::string_view tok) -> bool {
      for (size_t i = 0; i < n_special && i < v.tokens.size(); ++i) {
        if (v.tokens[i] == tok) return true;
      }
      return false;
    };
    if (has_tok("[INST]") && has_tok("[/INST]")) {
      const bool has_sys = has_tok("[SYSTEM_PROMPT]") && has_tok("[/SYSTEM_PROMPT]");
      const bool has_ms = has_tok("[MODEL_SETTINGS]") && has_tok("[/MODEL_SETTINGS]");
      const bool has_think = has_tok("[THINK]") && has_tok("[/THINK]");
      const bool has_tools = has_tok("[AVAILABLE_TOOLS]") && has_tok("[/AVAILABLE_TOOLS]") && has_tok("[TOOL_CALLS]");
      const bool has_call_id = has_tok("[CALL_ID]");
      const bool has_args = has_tok("[ARGS]");
      const bool has_tool_res = has_tok("[TOOL_RESULTS]") && has_tok("[/TOOL_RESULTS]");
      const bool has_tool_content = has_tok("[TOOL_CONTENT]");
      std::string tmpl = "{{- bos_token }}";
      if (has_sys) {
        tmpl += "{%- if messages and messages[0]['role'] == 'system' %}[SYSTEM_PROMPT]"
                "{%- if messages[0]['content'] is string %}{{ messages[0]['content'] }}{%- endif %}"
                "[/SYSTEM_PROMPT]{%- endif %}";
      }
      if (has_tools) {
        tmpl += "{%- if tools is defined and tools %}[AVAILABLE_TOOLS]{{ tools | tojson }}[/AVAILABLE_TOOLS]{%- endif %}";
      }
      if (has_ms) {
        tmpl += "{%- if reasoning_effort is defined and reasoning_effort is not none %}"
                "[MODEL_SETTINGS]{\"reasoning_effort\": {{ reasoning_effort | tojson }}}[/MODEL_SETTINGS]"
                "{%- endif %}";
      }
      tmpl += "{%- for message in messages %}";
      if (has_sys) {
        tmpl += "{%- if message['role'] == 'system' %}{%- if not loop.first %}[SYSTEM_PROMPT]"
                "{%- if message['content'] is string %}{{ message['content'] }}{%- endif %}"
                "[/SYSTEM_PROMPT]{%- endif %}";
      } else {
        tmpl += "{%- if message['role'] == 'system' %}[INST]"
                "{%- if message['content'] is string %}{{ message['content'] }}{%- endif %}"
                "[/INST]";
      }
      tmpl += "{%- elif message['role'] == 'user' %}[INST]"
              "{%- if message['content'] is string %}{{ message['content'] }}"
              "{%- elif message['content'] is iterable %}"
              "{%- for part in message['content'] %}{%- if part['type'] == 'text' %}{{ part['text'] }}{%- endif %}{%- endfor %}"
              "{%- endif %}[/INST]"
              "{%- elif message['role'] == 'assistant' %}";
      if (has_think) {
        tmpl += "{%- if message['reasoning_content'] is defined and message['reasoning_content'] %}"
                "[THINK]{{ message['reasoning_content'] }}[/THINK]{%- endif %}";
      }
      tmpl += "{%- if message['content'] is defined and message['content'] is string %}{{ message['content'] }}{%- endif %}";
      if (has_tools) {
        tmpl += "{%- if message['tool_calls'] is defined and message['tool_calls'] %}"
                "{%- for tc in message['tool_calls'] %}[TOOL_CALLS]{{ tc['function']['name'] }}";
        if (has_call_id) {
          tmpl += "{%- if tc['id'] is defined and tc['id'] %}[CALL_ID]{{ tc['id'] }}{%- endif %}";
        }
        if (has_args) {
          tmpl += "[ARGS]{%- if tc['function']['arguments'] is string %}{{ tc['function']['arguments'] }}"
                  "{%- else %}{{ tc['function']['arguments'] | tojson }}{%- endif %}";
        }
        tmpl += "{%- endfor %}{%- endif %}";
      }
      tmpl += "{{- eos_token }}";
      if (has_tool_res) {
        tmpl += "{%- elif message['role'] == 'tool' %}[TOOL_RESULTS]";
        if (has_call_id) {
          tmpl += "{%- if message['tool_call_id'] is defined and message['tool_call_id'] %}[CALL_ID]{{ message['tool_call_id'] }}{%- endif %}";
        }
        if (has_tool_content) tmpl += "[TOOL_CONTENT]";
        tmpl += "{%- if message['content'] is string %}{{ message['content'] }}{%- else %}{{ message['content'] | tojson }}{%- endif %}"
                "[/TOOL_RESULTS]";
      }
      tmpl += "{%- endif %}{%- endfor %}";
      if (has_think) {
        tmpl += "{%- if add_generation_prompt and enable_thinking is defined and not enable_thinking %}"
                "[THINK][/THINK]{%- endif %}";
      }
      v.chat_template = std::move(tmpl);
    }
  }
  return v;
}

}  // namespace

VocabData load_vocab_tekken_json(const fs::path& tekken_path, const fs::path& folder_dir) {
  return load_vocab_tekken_json_impl(tekken_path, folder_dir, nullptr);
}

VocabData load_vocab_gguf(const gguf::ModelFiles& mf) {
  if (mf.is_fitq()) {
    const auto* ff = mf.fitq();
    VocabData v;
    const fs::path tk_p = ff->folder() / "tekken.json";
    std::error_code ec;
    if (fs::is_regular_file(tk_p, ec)) {
      ff->verify_used_source_file("tekken.json");
      v = load_vocab_tekken_json_impl(tk_p, ff->folder(), ff);
    } else if (fs::is_regular_file(ff->folder() / "vocab.json", ec)) {
      v = load_vocab_dir_impl(ff->folder(), ff);
    } else {
      fail("tokenizer: FITQ model folder '{}' has no tekken.json or vocab.json", ff->folder().string());
    }
    // Validate tokenizer vocab fits within model effective_vocab() (config.json vocab_size & embedding/head rows).
    size_t model_eff_vocab = 0;
    auto clamp_min_pos = [&](int64_t n) {
      if (n > 0) {
        const size_t sn = static_cast<size_t>(n);
        model_eff_vocab = (model_eff_vocab > 0) ? std::min(model_eff_vocab, sn) : sn;
      }
    };
    const fs::path cfg_p = ff->folder() / "config.json";
    if (fs::is_regular_file(cfg_p, ec)) {
      ff->verify_used_source_file("config.json");
      try {
        const auto cj = nlohmann::json::parse(read_file(cfg_p));
        if (cj.is_object()) {
          const auto& tc = (cj.contains("text_config") && cj["text_config"].is_object()) ? cj["text_config"] : cj;
          if (tc.contains("vocab_size") && tc["vocab_size"].is_number_integer()) {
            clamp_min_pos(tc["vocab_size"].get<int64_t>());
          }
        }
      } catch (...) {
      }
    }
    if (const auto* er = ff->find(ff->names().embedding); er && er->shape.size() == 2) clamp_min_pos(er->shape[0]);
    if (const auto* hr = ff->find(ff->names().head); hr && hr->shape.size() == 2) clamp_min_pos(hr->shape[0]);
    if (model_eff_vocab > 0 && v.tokens.size() > model_eff_vocab) {
      fail("tokenizer: active vocab size {} exceeds FITQ model effective_vocab {}", v.tokens.size(), model_eff_vocab);
    }
    return v;
  }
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
  const bool merges_required = !(v.pre == "tekken" || v.pre == "tekken-num3");
  if (const gguf::Value* merges_kv = strings("tokenizer.ggml.merges", merges_required)) {
    v.merges = merges_kv->strings;
  }
  if (const gguf::Value* t = mf.kv("tokenizer.ggml.token_type")) {
    if (t->type != ValueType::ARRAY || t->ints.size() != t->count) fail("tokenizer: GGUF tokenizer.ggml.token_type is not an integer array");
    v.types.reserve(t->ints.size());
    for (const int64_t x : t->ints) v.types.push_back(static_cast<int32_t>(x));
  }
  id("tokenizer.ggml.bos_token_id", v.bos);
  id("tokenizer.ggml.eos_token_id", v.eos);
  id("tokenizer.ggml.padding_token_id", v.pad);
  if (const gguf::Value* x = mf.kv("tokenizer.ggml.add_bos_token")) v.add_bos = x->as_int() != 0;
  if (const gguf::Value* x = mf.kv("tokenizer.ggml.ignore_merges")) v.ignore_merges = x->as_int() != 0;
  str("tokenizer.chat_template", v.chat_template);
  return v;
}

}  // namespace vx::serve
