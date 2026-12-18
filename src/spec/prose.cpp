#include "spec/prose.h"

#include <algorithm>
#include <cstdlib>
#include <string>

namespace vx::spec {
namespace {
bool prose_v2_on() {
  const char* s = std::getenv("VX_PROSE_V2");
  return !s || !*s || std::atoi(s) != 0;
}

// the token's bytes: GPT-2 byte-level BPE (each byte shown as one code point, ref::detokenize's table); control tokens
// (token_type 3) have none
std::string token_bytes(const std::string& s, const std::vector<int>& byte_of) {
  std::string out;
  for (size_t i = 0; i < s.size();) {
    const unsigned char c = static_cast<unsigned char>(s[i]);
    int cp = -1, len = 1;
    if (c < 0x80) cp = c;
    else if ((c >> 5) == 6 && i + 1 < s.size()) cp = ((c & 0x1F) << 6) | (s[i + 1] & 0x3F), len = 2;
    if (cp >= 0 && cp < 512 && byte_of[static_cast<size_t>(cp)] >= 0) out += static_cast<char>(byte_of[static_cast<size_t>(cp)]);
    else out += s.substr(i, static_cast<size_t>(len));
    i += static_cast<size_t>(len);
  }
  return out;
}

bool latin_letter(uint32_t cp) {  // Latin-1 / Latin Extended letters below U+0250 (tok_class.py: cp < 0x250 and isalpha)
  return cp == 0xAA || cp == 0xB5 || cp == 0xBA || (cp >= 0xC0 && cp <= 0x24F && cp != 0xD7 && cp != 0xF7);
}

// tok_class.py classify(): counts 0 hangul, 1 latin, 2 digit, 5 punct, 6 sym, 7 quote, 8 pipe, 9 md, 10 other; backticks
void classify(const std::string& b, int (&c)[11], int& lead, int& trail, int& all, int& inner, int& br_delta) {
  std::fill(std::begin(c), std::end(c), 0);
  br_delta = 0;
  const std::string sym = "{}[]<>=_/\\|&^%$@~+`:", pun = ".,!?;'-()";
  const size_t n = b.size();
  for (size_t i = 0; i < n;) {
    const unsigned char x = static_cast<unsigned char>(b[i]);
    if (x < 0x80) {
      const char ch = static_cast<char>(x);
      if (ch == '{' || ch == '[') ++br_delta;
      else if (ch == '}' || ch == ']') --br_delta;
      if ((ch >= 'a' && ch <= 'z') || (ch >= 'A' && ch <= 'Z')) ++c[1];
      else if (ch >= '0' && ch <= '9') ++c[2];
      else if (ch == '\n') ++c[6];
      else if (ch == ' ' || ch == '\t') {
      } else if (ch == '"') ++c[7];
      else if (ch == '|') ++c[8], ++c[6];
      else if (ch == '*' || ch == '#') ++c[9];
      else if (sym.find(ch) != std::string::npos) ++c[6];
      else if (pun.find(ch) != std::string::npos) ++c[5];
      else ++c[10];
      ++i;
      continue;
    }
    if (x < 0xC0) {  // continuation byte of a character started in an earlier token
      ++i;
      continue;
    }
    const size_t ln = x < 0xE0 ? 2 : x < 0xF0 ? 3 : 4;
    bool whole = i + ln <= n;
    uint32_t cp = x & (ln == 2 ? 0x1F : ln == 3 ? 0x0F : 0x07);
    for (size_t k = 1; whole && k < ln; ++k) {
      const unsigned char y = static_cast<unsigned char>(b[i + k]);
      if ((y & 0xC0) != 0x80) whole = false;
      else cp = (cp << 6) | (y & 0x3F);
    }
    if (!whole) {  // split character: by the lead byte's range
      if (ln == 3 && x >= 0xEA && x <= 0xED) ++c[0];
      else if (ln == 2) ++c[1];
      else ++c[10];
    } else if ((cp >= 0xAC00 && cp <= 0xD7A3) || (cp >= 0x1100 && cp <= 0x11FF) || (cp >= 0x3130 && cp <= 0x318F)) {
      ++c[0];
    } else if (latin_letter(cp)) {
      ++c[1];
    } else if ((cp >= 0x2000 && cp <= 0x206F) || (cp >= 0x3000 && cp <= 0x303F) || (cp >= 0xFF01 && cp <= 0xFF65)) {
      ++c[5];
    } else {
      ++c[10];
    }
    i += ln;
  }
  all = n > 0 && std::all_of(b.begin(), b.end(), [](char ch) { return ch == '`'; }) ? 1 : 0;
  lead = 0;
  while (static_cast<size_t>(lead) < n && b[static_cast<size_t>(lead)] == '`') ++lead;
  trail = 0;
  inner = 0;
  if (all) return;
  while (static_cast<size_t>(trail) < n && b[n - 1 - static_cast<size_t>(trail)] == '`') ++trail;
  int k = 0;  // runs (not occurrences) of >= 3 backticks strictly inside
  for (size_t i = static_cast<size_t>(lead); i < n - static_cast<size_t>(trail); ++i) {
    if (b[i] == '`') ++k;
    else inner += k >= 3 ? 1 : 0, k = 0;
  }
  inner += k >= 3 ? 1 : 0;
}

}  // namespace

std::shared_ptr<const ProseTable> ProseTable::from_model(const gguf::ModelFiles& mf) {
  const auto* tok = mf.kv("tokenizer.ggml.tokens");
  if (!tok) return nullptr;
  const auto* tt = mf.kv("tokenizer.ggml.token_type");
  std::vector<int> cp_of(256), byte_of(512, -1);
  int m = 0;
  for (int b = 0; b < 256; ++b) {
    const bool keep = (b >= 33 && b <= 126) || (b >= 161 && b <= 172) || (b >= 174 && b <= 255);
    cp_of[static_cast<size_t>(b)] = keep ? b : 256 + m++;
  }
  for (int b = 0; b < 256; ++b) byte_of[static_cast<size_t>(cp_of[static_cast<size_t>(b)])] = b;
  auto t = std::make_shared<ProseTable>();
  const size_t V = tok->strings.size();
  t->v.assign(5 * V, 0);
  t->f.assign(4 * V, 0);
  t->br.assign(V, 0);
  t->think_tag.assign(V, 0);
  for (size_t i = 0; i < V; ++i) {
    const std::string& raw = tok->strings[i];
    if (raw == "<think>" || raw == "<|thought|>" || raw == "<thought>") {
      t->think_tag[i] = 1;
    } else if (raw == "</think>" || raw == "<|/thought|>" || raw == "</thought>") {
      t->think_tag[i] = 2;
    }
    if (tt && i < tt->ints.size() && tt->ints[i] == 3) continue;  // control token: no bytes
    const std::string b = token_bytes(raw, byte_of);
    int c[11], lead, trail, all, inner, br_delta = 0;
    classify(b, c, lead, trail, all, inner, br_delta);
    t->br[i] = static_cast<int8_t>(std::clamp(br_delta, -64, 64));
    auto cap = [](int x) { return std::min(255, x); };
    for (int& x : c) x = cap(x);
    t->v[5 * i + 0] = static_cast<int16_t>(c[0] + c[1]);                                       // letters
    t->v[5 * i + 1] = static_cast<int16_t>(c[0] + c[1] + c[2] + c[5] + c[6] + c[7] + c[9] + c[10]);  // nonspace
    t->v[5 * i + 2] = static_cast<int16_t>(c[6] + c[7]);                                       // symq
    t->v[5 * i + 3] = static_cast<int16_t>(c[8]);                                              // pipe
    t->v[5 * i + 4] = static_cast<int16_t>(c[2]);                                              // digits
    t->f[4 * i + 0] = static_cast<uint8_t>(cap(lead));
    t->f[4 * i + 1] = static_cast<uint8_t>(cap(trail));
    t->f[4 * i + 2] = static_cast<uint8_t>(all);
    t->f[4 * i + 3] = static_cast<uint8_t>(cap(inner));
  }
  return t;
}

ProseState::ProseState(std::shared_ptr<const ProseTable> t) : tab(std::move(t)) {
  if (tab) ring.assign(static_cast<size_t>(5 * tab->n), 0);
}

void ProseState::sync_prompt_think(const std::vector<int32_t>& prompt_tokens, bool start_in_think) {
  int th = 0;
  if (tab && !tab->think_tag.empty()) {
    for (int32_t tk : prompt_tokens) {
      if (tk >= 0 && static_cast<size_t>(tk) < tab->think_tag.size()) {
        const uint8_t tg = tab->think_tag[static_cast<size_t>(tk)];
        if (tg == 1) th = 1;
        else if (tg == 2) th = 0;
      }
    }
  }
  in_think = (start_in_think || th != 0) ? 1 : 0;
}

void ProseState::push(int32_t x) {
  if (!tab) return;
  if (x < 0 || static_cast<size_t>(x) * 5 >= tab->v.size()) x = -1;  // outside the table: a 0 row, no backticks
  if (x >= 0 && static_cast<size_t>(x) < tab->think_tag.size()) {
    const uint8_t tg = tab->think_tag[static_cast<size_t>(x)];
    if (tg == 1) {
      in_think = 1;
      return;
    }
    if (tg == 2) {
      in_think = 0;
      in_fence = 0;
      run = 0;
      brace_depth = 0;
      return;
    }
  }
  if (in_think > 0) return;  // reasoning tokens stay out of the post-</think> answer classifier
  const uint8_t* b = x >= 0 ? &tab->f[static_cast<size_t>(4 * x)] : nullptr;
  const int lead = b ? b[0] : 0, trail = b ? b[1] : 0, all = b ? b[2] : 0, inner = b ? b[3] : 0;
  // Resolve pending/leading triple-backtick fence transition BEFORE updating ring & brace_depth so a token
  // like "\n{" right after an all-backtick "```" token is already inside the fence and cannot leak brace_depth.
  run += lead;
  if (!all && run >= 3) {
    in_fence ^= 1;
    run = 0;
  }
  int16_t* r = &ring[static_cast<size_t>(5 * head)];
  for (int k = 0; k < 5; ++k) {  // code-block contents stay out of the prose ring
    sum[k] -= r[k];
    r[k] = (x >= 0 && !in_fence) ? tab->v[static_cast<size_t>(5 * x + k)] : int16_t{0};
    sum[k] += r[k];
  }
  if (prose_v2_on() && x >= 0 && !in_fence) {
    brace_depth = std::max(0, brace_depth + static_cast<int>(tab->br[static_cast<size_t>(x)]));
  }
  head = (head + 1) % tab->n;
  ++n_ans;
  if (!all) {  // backticks only: the run goes on across consecutive backtick tokens
    if (inner & 1) in_fence ^= 1;
    run = trail;
  }
}

bool ProseState::prose() const {
  if (!tab) return false;
  const bool v2 = prose_v2_on();
  if (in_fence || in_think > 0 || (v2 && brace_depth > 0) || sum[3] > tab->pipe) return false;
  if (v2 && sum[1] >= 8 && 100 * sum[2] > tab->sym * sum[1]) return false;
  if (n_ans < tab->min_ans) return true;
  return 100 * sum[0] >= tab->let * sum[1] && 100 * sum[2] <= tab->sym * sum[1] && sum[3] <= tab->pipe && sum[1] > 0;
}

RelaxDomain ProseState::domain(bool has_grammar) const {
  if (has_grammar) return RelaxDomain::Json;
  if (!tab) return RelaxDomain::Structured;
  if (in_think > 0) return RelaxDomain::Reasoning;
  if (brace_depth > 0) return RelaxDomain::Json;
  if (in_fence != 0) return RelaxDomain::Code;
  if (sum[1] >= 8 && 100 * sum[4] >= 25 * sum[1]) return RelaxDomain::Reasoning;
  if (prose()) return RelaxDomain::Prose;
  return RelaxDomain::Structured;
}

}  // namespace vx::spec
