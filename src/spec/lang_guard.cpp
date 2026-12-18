#include "spec/lang_guard.h"

#include <algorithm>
#include <array>
#include <cctype>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <limits>
#include <unordered_map>
#include <unordered_set>

#include "core/error.h"
#include "gguf/gguf.h"
#include "platform/platform.h"

namespace vx::spec {
namespace {

// Exact GPT-2 byte-level BPE unicode->byte inverse map (matches HF tokenizers & Qwen4 tiktoken/BPE).
const std::unordered_map<uint32_t, uint8_t>& gpt2_unicode_to_byte() {
  static const std::unordered_map<uint32_t, uint8_t> map = [] {
    std::unordered_map<uint32_t, uint8_t> m;
    std::array<bool, 256> direct{};
    for (int b = 33; b <= 126; ++b) direct[static_cast<size_t>(b)] = true;
    for (int b = 161; b <= 172; ++b) direct[static_cast<size_t>(b)] = true;
    for (int b = 174; b <= 255; ++b) direct[static_cast<size_t>(b)] = true;
    uint32_t next_cp = 256;
    for (int b = 0; b < 256; ++b) {
      if (direct[static_cast<size_t>(b)]) {
        m[static_cast<uint32_t>(b)] = static_cast<uint8_t>(b);
      } else {
        m[next_cp++] = static_cast<uint8_t>(b);
      }
    }
    return m;
  }();
  return map;
}

// Decode one UTF-8 codepoint from s[pos..s.size()); returns false on invalid/truncated sequence (advances pos by 1).
bool next_utf8_cp(const uint8_t* data, size_t len, size_t& pos, uint32_t& cp) {
  const uint8_t b0 = data[pos];
  if (b0 < 0x80u) {
    cp = b0;
    pos += 1;
    return true;
  }
  if ((b0 & 0xE0u) == 0xC0u) {
    if (pos + 1 >= len) { pos += 1; cp = 0xFFFDu; return false; }
    const uint8_t b1 = data[pos + 1];
    if ((b1 & 0xC0u) != 0x80u) { pos += 1; cp = 0xFFFDu; return false; }
    const uint32_t v = ((static_cast<uint32_t>(b0 & 0x1Fu)) << 6) | static_cast<uint32_t>(b1 & 0x3Fu);
    if (v < 0x80u) { pos += 1; cp = 0xFFFDu; return false; }
    cp = v;
    pos += 2;
    return true;
  }
  if ((b0 & 0xF0u) == 0xE0u) {
    if (pos + 2 >= len) { pos += 1; cp = 0xFFFDu; return false; }
    const uint8_t b1 = data[pos + 1], b2 = data[pos + 2];
    if ((b1 & 0xC0u) != 0x80u || (b2 & 0xC0u) != 0x80u) { pos += 1; cp = 0xFFFDu; return false; }
    const uint32_t v = ((static_cast<uint32_t>(b0 & 0x0Fu)) << 12) |
                       ((static_cast<uint32_t>(b1 & 0x3Fu)) << 6) |
                       static_cast<uint32_t>(b2 & 0x3Fu);
    if (v < 0x800u || (v >= 0xD800u && v <= 0xDFFFu)) { pos += 1; cp = 0xFFFDu; return false; }
    cp = v;
    pos += 3;
    return true;
  }
  if ((b0 & 0xF8u) == 0xF0u) {
    if (pos + 3 >= len) { pos += 1; cp = 0xFFFDu; return false; }
    const uint8_t b1 = data[pos + 1], b2 = data[pos + 2], b3 = data[pos + 3];
    if ((b1 & 0xC0u) != 0x80u || (b2 & 0xC0u) != 0x80u || (b3 & 0xC0u) != 0x80u) {
      pos += 1; cp = 0xFFFDu; return false;
    }
    const uint32_t v = ((static_cast<uint32_t>(b0 & 0x07u)) << 18) |
                       ((static_cast<uint32_t>(b1 & 0x3Fu)) << 12) |
                       ((static_cast<uint32_t>(b2 & 0x3Fu)) << 6) |
                       static_cast<uint32_t>(b3 & 0x3Fu);
    if (v < 0x10000u || v > 0x10FFFFu) { pos += 1; cp = 0xFFFDu; return false; }
    cp = v;
    pos += 4;
    return true;
  }
  pos += 1;
  cp = 0xFFFDu;
  return false;
}

// Recover raw UTF-8 token bytes from a GPT-2 byte-level BPE token string.
// Returns true iff every unicode codepoint in `tok_str` maps through GPT-2's byte-BPE alphabet.
bool recover_gpt2_raw_bytes(const std::string& tok_str, std::vector<uint8_t>& out) {
  out.clear();
  const auto& u2b = gpt2_unicode_to_byte();
  const auto* p = reinterpret_cast<const uint8_t*>(tok_str.data());
  const size_t n = tok_str.size();
  size_t pos = 0;
  while (pos < n) {
    uint32_t cp = 0;
    if (!next_utf8_cp(p, n, pos, cp)) return false;
    const auto it = u2b.find(cp);
    if (it == u2b.end()) return false;
    out.push_back(it->second);
  }
  return true;
}

bool is_banned_foreign_punct_cp(uint32_t cp) {
  switch (cp) {
    case 0x3001u: case 0x3002u: case 0x300Au: case 0x300Bu:
    case 0x3010u: case 0x3011u: case 0xFF0Cu: case 0xFF1Au: case 0xFF1Bu:
      return true;  // Chinese-only fullwidth punctuation (banned in output, does NOT disarm --lang-guard auto)
    default:
      return false;
  }
}

bool is_banned_script_cp(uint32_t cp) {
  if (cp >= 0x2E80u && cp <= 0x2FFFu) return true;  // CJK Radicals / Kangxi
  if (cp >= 0x3040u && cp <= 0x30FFu) return true;  // Hiragana / Katakana
  if (cp >= 0x3100u && cp <= 0x312Fu) return true;  // Bopomofo
  if (cp >= 0x31A0u && cp <= 0x31EFu) return true;  // Bopomofo Extended / CJK Strokes
  if (cp >= 0x3200u && cp <= 0x33FFu) return true;  // Enclosed CJK / CJK Compatibility
  if (cp >= 0x3400u && cp <= 0x4DBFu) return true;  // CJK Unified Ideographs Extension A
  if (cp >= 0x4E00u && cp <= 0x9FFFu) return true;  // CJK Unified Ideographs
  if (cp >= 0xF900u && cp <= 0xFAFFu) return true;  // CJK Compatibility Ideographs
  if (cp >= 0x0400u && cp <= 0x04FFu) return true;  // Cyrillic
  if (cp >= 0x0600u && cp <= 0x06FFu) return true;  // Arabic
  if (cp >= 0x0750u && cp <= 0x077Fu) return true;  // Arabic Supplement
  if (cp >= 0x0E00u && cp <= 0x0E7Fu) return true;  // Thai
  if (cp >= 0x0900u && cp <= 0x097Fu) return true;  // Devanagari
  if (cp >= 0x0980u && cp <= 0x09FFu) return true;  // Bengali
  if (cp >= 0x0A00u && cp <= 0x0D7Fu) return true;  // Other Indic scripts
  if (cp >= 0x0590u && cp <= 0x05FFu) return true;  // Hebrew
  if (cp >= 0x1E00u && cp <= 0x1EFFu) return true;  // Vietnamese Latin Extended Additional
  if (cp >= 0x0300u && cp <= 0x036Fu) return true;  // Combining Diacritical Marks
  return false;
}

bool is_hangul_cp(uint32_t cp) {
  return (cp >= 0xAC00u && cp <= 0xD7AFu) ||
         (cp >= 0x1100u && cp <= 0x11FFu) ||
         (cp >= 0x3130u && cp <= 0x318Fu);
}

bool is_ascii_letter_cp(uint32_t cp) {
  return (cp >= 'A' && cp <= 'Z') || (cp >= 'a' && cp <= 'z');
}

bool is_extended_latin_letter_cp(uint32_t cp) {
  // European accented/extended Latin letters (keep math operators × U+00D7 and ÷ U+00F7).
  return (cp >= 0x00C0u && cp <= 0x024Fu && cp != 0x00D7u && cp != 0x00F7u);
}

bool is_chat_role_header_bytes(const uint8_t* bytes, size_t len) {
  size_t b = 0, e = len;
  while (b < e && (bytes[b] == ' ' || bytes[b] == '\t' || bytes[b] == '\n' || bytes[b] == '\r')) ++b;
  while (e > b && (bytes[e - 1] == ' ' || bytes[e - 1] == '\t' || bytes[e - 1] == '\n' || bytes[e - 1] == '\r')) --e;
  if (e <= b || (e - b) > 16) return false;
  std::string s;
  s.reserve(e - b);
  for (size_t i = b; i < e; ++i) s.push_back(static_cast<char>(std::tolower(bytes[i])));
  return s == "system" || s == "user" || s == "assistant" || s == "tool" || s == "developer";
}

bool looks_like_special_token(const std::string& s) {
  return s.size() >= 4 && s.front() == '<' && s.back() == '>' &&
         (s[1] == '|' || s.rfind("<|", 0) == 0);
}

bool is_exempt_unit_lower(std::string_view lower) {
  static const std::unordered_set<std::string_view> kUnits = {
      "cm", "mm", "km", "um", "nm", "pm", "kg", "mg", "ug", "ml", "dl", "ms", "us", "ns", "ps",
      "px", "pt", "em", "rem", "bps", "kbps", "fps", "rpm", "ppm", "ppb", "kcal", "cal", "mol",
      "atm", "bar", "deg", "rad", "vs", "etc", "am", "hz", "kw", "mw", "gw", "wh", "ah",
      "gb", "mb", "kb", "tb", "pb", "ok"};
  return kUnits.find(lower) != kUnits.end();
}

// Returns true iff raw UTF-8 token bytes represent a generic Latin prose word token eligible for soft penalty
// during pure Korean conversations.
// Preserves: single letters (a/x/y/A/B), ALL-CAPS acronyms (AI/GPU/API/TV/KTX/JSON), camelCase brands/units
// (iPhone/OpenAI/GitHub/mL/kWh/pH/dB), SI units (cm/kg/ml/ms/fps), digits, code symbols, punctuation, Hangul.
bool is_en_soft_prose_token(const uint8_t* bytes, size_t blen) {
  if (!bytes || blen < 2) return false;
  size_t off = 0;
  if (bytes[0] == ' ') off = 1;  // GPT-2 BPE word-initial space
  if (blen - off < 2) return false;

  bool pure_ascii = true;
  for (size_t i = off; i < blen; ++i) {
    if (bytes[i] >= 0x80u) { pure_ascii = false; break; }
  }
  if (pure_ascii) {
    int n_alpha = 0;
    int n_lower = 0;
    bool first_alpha = true;
    std::string lower;
    lower.reserve(blen - off);
    for (size_t i = off; i < blen; ++i) {
      const char ch = static_cast<char>(bytes[i]);
      if (ch >= 'a' && ch <= 'z') {
        ++n_alpha;
        ++n_lower;
        first_alpha = false;
        lower.push_back(ch);
      } else if (ch >= 'A' && ch <= 'Z') {
        if (!first_alpha) return false;  // ALL-CAPS acronym or camelCase brand/unit (AI, GPU, iPhone, mL, kWh)
        ++n_alpha;
        first_alpha = false;
        lower.push_back(static_cast<char>(ch - 'A' + 'a'));
      } else if (ch == '\'' && i > off && i + 1 < blen) {
        lower.push_back(ch);
      } else {
        return false;  // digits, underscores, slashes, punctuation, code symbols
      }
    }
    if (n_alpha < 2 || n_lower < 1) return false;
    if (is_exempt_unit_lower(lower)) return false;
    return true;
  }

  // Non-ASCII European Latin prose words (e.g. café, über, señor): penalize softly if pure Latin letters.
  int n_alpha = 0;
  bool has_latin_ext = false;
  size_t pos = off;
  while (pos < blen) {
    uint32_t cp = 0;
    if (!next_utf8_cp(bytes, blen, pos, cp)) return false;
    if ((cp >= 'a' && cp <= 'z') || (cp >= 'A' && cp <= 'Z')) {
      ++n_alpha;
    } else if (is_extended_latin_letter_cp(cp)) {
      ++n_alpha;
      has_latin_ext = true;
    } else {
      return false;
    }
  }
  return has_latin_ext && n_alpha >= 2;
}

bool is_ascii_word_char(unsigned char c) {
  return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || (c >= '0' && c <= '9') || c == '_';
}

std::string to_ascii_lower(std::string_view s) {
  std::string out;
  out.reserve(s.size());
  for (unsigned char c : s) {
    out.push_back((c >= 'A' && c <= 'Z') ? static_cast<char>(c - 'A' + 'a') : static_cast<char>(c));
  }
  return out;
}

bool contains_ascii_word_ci(std::string_view lower_haystack, std::string_view lower_word) {
  if (lower_word.empty() || lower_haystack.size() < lower_word.size()) return false;
  size_t pos = 0;
  while ((pos = lower_haystack.find(lower_word, pos)) != std::string_view::npos) {
    const bool left_ok = (pos == 0) || !is_ascii_word_char(static_cast<unsigned char>(lower_haystack[pos - 1]));
    const size_t end = pos + lower_word.size();
    const bool right_ok = (end == lower_haystack.size()) || !is_ascii_word_char(static_cast<unsigned char>(lower_haystack[end]));
    if (left_ok && right_ok) return true;
    pos += 1;
  }
  return false;
}

std::string decode_tokens_slice(const LangGuardMask& mask, const std::vector<int32_t>& toks,
                                size_t beg, size_t end) {
  std::string out;
  if (beg >= end || end > toks.size() || mask.tok_utf8_off.empty()) return out;
  out.reserve((end - beg) * 4u);
  for (size_t i = beg; i < end; ++i) {
    const std::string_view sv = mask.token_utf8(toks[i]);
    if (!sv.empty()) out.append(sv.data(), sv.size());
  }
  return out;
}

struct ScriptStats {
  int n_hangul = 0;
  int n_latin = 0;
  int n_latin_words = 0;
  int n_foreign = 0;
};

ScriptStats analyze_script_stats(std::string_view text) {
  ScriptStats st;
  const auto* p = reinterpret_cast<const uint8_t*>(text.data());
  const size_t n = text.size();
  size_t pos = 0;
  std::string cur_word;
  auto flush_word = [&]() {
    if (cur_word.size() >= 2) {
      bool all_upper = true;
      std::string lw;
      lw.reserve(cur_word.size());
      for (char ch : cur_word) {
        if (ch >= 'a' && ch <= 'z') { all_upper = false; lw.push_back(ch); }
        else lw.push_back(static_cast<char>(ch - 'A' + 'a'));
      }
      const bool short_acronym = all_upper && cur_word.size() <= 5;
      if (!short_acronym && !is_exempt_unit_lower(lw)) {
        ++st.n_latin_words;
      }
    }
    cur_word.clear();
  };
  while (pos < n) {
    uint32_t cp = 0;
    if (!next_utf8_cp(p, n, pos, cp)) {
      flush_word();
      continue;
    }
    if ((cp >= 'a' && cp <= 'z') || (cp >= 'A' && cp <= 'Z')) {
      ++st.n_latin;
      cur_word.push_back(static_cast<char>(cp));
    } else {
      flush_word();
      if (is_hangul_cp(cp)) ++st.n_hangul;
      else if (is_banned_script_cp(cp)) ++st.n_foreign;
    }
  }
  flush_word();
  return st;
}

bool system_requests_english(std::string_view sys_text) {
  if (sys_text.empty()) return false;
  const std::string low = to_ascii_lower(sys_text);
  static constexpr std::string_view kSysEnPhrases[] = {
      "respond in english", "reply in english", "answer in english", "write in english",
      "speak in english", "only in english", "only english", "english only",
      "translate to english", "translate into english",
      "영어로 답", "영어로만", "영문으로"};
  for (std::string_view pat : kSysEnPhrases) {
    if (low.find(pat) != std::string::npos) return true;
  }
  return false;
}

bool text_has_non_ko_chat_intent(std::string_view focus_text) {
  const std::string low = to_ascii_lower(focus_text);

  // 1) Explicit English / foreign-language / translation requests in Korean
  static constexpr std::string_view kKoLangIntent[] = {
      "영어", "영문", "영작", "번역", "통역", "알파벳", "로마자", "스펠링",
      "일본어", "중국어", "한자", "한문", "러시아어", "프랑스어", "독일어",
      "스페인어", "이탈리아어", "베트남어", "태국어", "아랍어"};
  for (std::string_view pat : kKoLangIntent) {
    if (focus_text.find(pat) != std::string_view::npos) return true;
  }

  // 2) Explicit Korean coding / structured-format / CLI requests
  static constexpr std::string_view kKoCodeIntent[] = {
      "소스 코드", "소스코드", "코드만", "코드 작성", "코드 짜", "코드를 짜",
      "코드를 작성", "코드로", "코딩", "프로그래밍", "파이썬", "자바스크립트",
      "타입스크립트", "씨언어", "씨뿔뿔", "러스트", "스크립트", "함수 작성",
      "함수를 작성", "함수 짜", "쿼리", "정규식", "정규표현식", "명령어",
      "터미널", "배시", "도커", "쿠버네티스"};
  for (std::string_view pat : kKoCodeIntent) {
    if (focus_text.find(pat) != std::string_view::npos) return true;
  }

  // 3) Code syntax markers / C++ / C#
  static constexpr std::string_view kCodeSyntax[] = {
      "```", "def ", "class ", "function ", "import ", "#include", "select ",
      "create table", "->", "::", "==", "!=", "<div", "<html", "<script",
      "#!/bin/", "c++", "c#"};
  for (std::string_view pat : kCodeSyntax) {
    if (low.find(pat) != std::string::npos) return true;
  }

  // 4) ASCII word-bounded English/translation/coding/structured-format terms
  static constexpr std::string_view kAsciiIntentWords[] = {
      "english", "translate", "translation", "translator",
      "json", "yaml", "xml", "html", "css", "sql", "python", "javascript",
      "typescript", "java", "rust", "golang", "react", "fastapi", "regex",
      "dockerfile", "makefile", "bash", "shell"};
  for (std::string_view w : kAsciiIntentWords) {
    if (contains_ascii_word_ci(low, w)) return true;
  }
  return false;
}

// Extract all user turns from chat-formatted text (`<|im_start|>user\n...` or `<|start_header_id|>user<|end_header_id|>`).
std::vector<std::string_view> extract_user_turns(std::string_view text) {
  std::vector<std::string_view> turns;
  auto scan_marker = [&](std::string_view start_mk, std::string_view end_mk) {
    size_t pos = 0;
    while ((pos = text.find(start_mk, pos)) != std::string_view::npos) {
      size_t body = pos + start_mk.size();
      while (body < text.size() && (text[body] == '\r' || text[body] == '\n')) ++body;
      size_t stop = text.find(end_mk, body);
      if (stop == std::string_view::npos) stop = text.size();
      turns.push_back(text.substr(body, stop - body));
      pos = stop;
    }
  };
  scan_marker("<|im_start|>user\n", "<|im_end|>");
  if (turns.empty()) scan_marker("<|im_start|>user\r\n", "<|im_end|>");
  if (turns.empty()) scan_marker("<|start_header_id|>user<|end_header_id|>", "<|eot_id|>");
  return turns;
}

std::string_view extract_system_turn(std::string_view text) {
  auto find_one = [&](std::string_view start_mk, std::string_view end_mk) -> std::string_view {
    const size_t pos = text.find(start_mk);
    if (pos == std::string_view::npos) return {};
    size_t body = pos + start_mk.size();
    while (body < text.size() && (text[body] == '\r' || text[body] == '\n')) ++body;
    size_t stop = text.find(end_mk, body);
    if (stop == std::string_view::npos) stop = text.size();
    return text.substr(body, stop - body);
  };
  std::string_view s = find_one("<|im_start|>system\n", "<|im_end|>");
  if (s.empty()) s = find_one("<|im_start|>system\r\n", "<|im_end|>");
  if (s.empty()) s = find_one("<|start_header_id|>system<|end_header_id|>", "<|eot_id|>");
  return s;
}

std::string_view strip_trailing_assistant_prompt(std::string_view text) {
  if (const size_t p = text.rfind("<|im_start|>assistant"); p != std::string_view::npos) {
    text = text.substr(0, p);
  } else if (const size_t p2 = text.rfind("<|start_header_id|>assistant"); p2 != std::string_view::npos) {
    text = text.substr(0, p2);
  }
  while (text.size() >= 10 && text.substr(text.size() - 10) == "<|im_end|>") {
    text.remove_suffix(10);
  }
  return text;
}

float parse_strict_penalty_float(std::string_view num_sv, std::string_view full_opt) {
  if (num_sv.empty()) fail("--ko-en-penalty: invalid value '{}' (expected off|auto|force|<0..10>)", full_opt);
  std::string buf(num_sv);
  char* endp = nullptr;
  const float v = std::strtof(buf.c_str(), &endp);
  if (!endp || *endp != '\0' || !std::isfinite(v) || v < 0.0f || v > 10.0f) {
    fail("--ko-en-penalty: invalid value '{}' (expected off|auto|force|<0..10>)", full_opt);
  }
  return v;
}

}  // namespace

LangGuardMode parse_lang_guard_mode(std::string_view s) {
  LangGuardMode m = LangGuardMode::Off;
  LangGuardProfile p = LangGuardProfile::KoEn;
  parse_lang_guard_spec(s, "", m, p);
  return m;
}

const char* lang_guard_mode_name(LangGuardMode m) {
  switch (m) {
    case LangGuardMode::Off: return "off";
    case LangGuardMode::Auto: return "auto";
    case LangGuardMode::Force: return "force";
  }
  return "off";
}

LangGuardProfile parse_lang_guard_profile(std::string_view s) {
  std::string lv;
  lv.reserve(s.size());
  for (char ch : s) lv.push_back(static_cast<char>(std::tolower(static_cast<unsigned char>(ch))));
  if (lv.empty() || lv == "ko-en" || lv == "ko_en" || lv == "default") return LangGuardProfile::KoEn;
  if (lv == "ko" || lv == "ko-only" || lv == "ko_only" || lv == "korean") return LangGuardProfile::KoOnly;
  if (lv == "en" || lv == "en-only" || lv == "en_only" || lv == "english") return LangGuardProfile::En;
  if (lv == "latin" || lv == "western" || lv == "global") return LangGuardProfile::Latin;
  fail("--lang-profile: invalid profile '{}' (expected ko-en|ko|en|latin)", s);
}

const char* lang_guard_profile_name(LangGuardProfile p) {
  switch (p) {
    case LangGuardProfile::KoEn: return "ko-en";
    case LangGuardProfile::En: return "en";
    case LangGuardProfile::Latin: return "latin";
    case LangGuardProfile::KoOnly: return "ko";
  }
  return "ko-en";
}

void parse_lang_guard_spec(std::string_view mode_str, std::string_view profile_str,
                           LangGuardMode& out_mode, LangGuardProfile& out_profile) {
  std::string lv;
  lv.reserve(mode_str.size());
  for (char ch : mode_str) lv.push_back(static_cast<char>(std::tolower(static_cast<unsigned char>(ch))));
  LangGuardProfile inferred = LangGuardProfile::KoEn;
  if (lv.empty() || lv == "off" || lv == "0" || lv == "false" || lv == "none") {
    out_mode = LangGuardMode::Off;
  } else if (lv == "auto" || lv == "1" || lv == "true" || lv == "on" || lv == "auto-ko-en") {
    out_mode = LangGuardMode::Auto;
  } else if (lv == "force" || lv == "always" || lv == "force-ko-en") {
    out_mode = LangGuardMode::Force;
  } else if (lv == "auto-ko" || lv == "auto-ko-only" || lv == "auto_ko_only") {
    out_mode = LangGuardMode::Auto;
    inferred = LangGuardProfile::KoOnly;
  } else if (lv == "force-ko" || lv == "force-ko-only" || lv == "force_ko_only") {
    out_mode = LangGuardMode::Force;
    inferred = LangGuardProfile::KoOnly;
  } else if (lv == "auto-en" || lv == "auto_en") {
    out_mode = LangGuardMode::Auto;
    inferred = LangGuardProfile::En;
  } else if (lv == "force-en" || lv == "force_en") {
    out_mode = LangGuardMode::Force;
    inferred = LangGuardProfile::En;
  } else if (lv == "auto-latin" || lv == "auto_latin" || lv == "auto-global") {
    out_mode = LangGuardMode::Auto;
    inferred = LangGuardProfile::Latin;
  } else if (lv == "force-latin" || lv == "force_latin" || lv == "force-global") {
    out_mode = LangGuardMode::Force;
    inferred = LangGuardProfile::Latin;
  } else {
    fail("--lang-guard: invalid mode '{}' (expected off|auto|force|auto-ko-only|force-ko-only|auto-en|force-en|auto-latin|force-latin)",
         mode_str);
  }
  out_profile = profile_str.empty() ? inferred : parse_lang_guard_profile(profile_str);
}

KoEnPenaltyConfig parse_ko_en_penalty_opt(std::string_view s, bool auto_default_on) {
  std::string lv = to_ascii_lower(s);
  if (lv.empty()) {
    return auto_default_on ? KoEnPenaltyConfig{true, false, kDefaultKoEnPenalty}
                           : KoEnPenaltyConfig{false, false, 0.0f};
  }
  if (lv == "off" || lv == "false" || lv == "none") return KoEnPenaltyConfig{false, false, 0.0f};
  if (lv == "auto" || lv == "on" || lv == "true") return KoEnPenaltyConfig{true, false, kDefaultKoEnPenalty};
  if (lv == "force" || lv == "always") return KoEnPenaltyConfig{true, true, kDefaultKoEnPenalty};
  if (lv.rfind("force:", 0) == 0) {
    const float v = parse_strict_penalty_float(std::string_view(lv).substr(6), s);
    return KoEnPenaltyConfig{v > 0.0f, v > 0.0f, v};
  }
  const float v = parse_strict_penalty_float(lv, s);
  return KoEnPenaltyConfig{v > 0.0f, false, v};
}

LangGuardMask build_lang_guard_mask_from_tokens(const std::vector<std::string>& tokens,
                                                const std::vector<int32_t>& token_types,
                                                int32_t special_floor,
                                                LangGuardProfile profile) {
  LangGuardMask out;
  out.vocab = static_cast<int32_t>(tokens.size());
  out.profile = profile;
  if (out.vocab <= 0) return out;
  const size_t n_words = static_cast<size_t>((out.vocab + 31) / 32);
  out.ban_bits.assign(n_words, 0u);
  out.trigger_ban_bits.assign(n_words, 0u);
  out.control_bits.assign(n_words, 0u);
  out.role_bits.assign(n_words, 0u);
  out.hangul_bits.assign(n_words, 0u);
  out.en_soft_bits.assign(n_words, 0u);
  out.tok_utf8_off.resize(static_cast<size_t>(out.vocab) + 1u, 0u);
  out.tok_utf8_pool.reserve(static_cast<size_t>(out.vocab) * 8u);
  if (special_floor < 0 && out.vocab >= 248320) special_floor = 248000;
  const bool ban_hangul = (profile == LangGuardProfile::En || profile == LangGuardProfile::Latin);
  const bool ban_ext_latin = (profile == LangGuardProfile::En || profile == LangGuardProfile::KoOnly);
  const bool ban_ascii_latin = (profile == LangGuardProfile::KoOnly);

  std::vector<uint8_t> raw;
  raw.reserve(64);
  for (int32_t tid = 0; tid < out.vocab; ++tid) {
    out.tok_utf8_off[static_cast<size_t>(tid)] = static_cast<uint32_t>(out.tok_utf8_pool.size());
    const std::string& tok_s = tokens[static_cast<size_t>(tid)];
    const bool is_ctrl = (special_floor >= 0 && tid >= special_floor) ||
                         (static_cast<size_t>(tid) < token_types.size() && token_types[static_cast<size_t>(tid)] == 3) ||
                         looks_like_special_token(tok_s);
    if (tok_s.empty()) {
      if (is_ctrl) out.control_bits[static_cast<size_t>(tid >> 5)] |= (1u << (tid & 31));
      continue;
    }
    if (is_ctrl) {
      out.control_bits[static_cast<size_t>(tid >> 5)] |= (1u << (tid & 31));
      out.tok_utf8_pool.append(tok_s);
      continue;
    }

    const bool is_gpt2_raw = recover_gpt2_raw_bytes(tok_s, raw);
    const uint8_t* bytes = is_gpt2_raw ? raw.data() : reinterpret_cast<const uint8_t*>(tok_s.data());
    const size_t blen = is_gpt2_raw ? raw.size() : tok_s.size();
    out.tok_utf8_pool.append(reinterpret_cast<const char*>(bytes), blen);
    if (is_chat_role_header_bytes(bytes, blen)) {
      out.role_bits[static_cast<size_t>(tid >> 5)] |= (1u << (tid & 31));
    }

    bool ban_script = false;
    bool ban_punct = false;
    bool has_invalid_utf8 = false;
    bool has_hangul = false;
    size_t pos = 0;
    while (pos < blen) {
      uint32_t cp = 0;
      if (!next_utf8_cp(bytes, blen, pos, cp)) {
        has_invalid_utf8 = true;
        continue;
      }
      if (cp == 0xFFFDu) has_invalid_utf8 = true;
      if (is_banned_script_cp(cp)) {
        ban_script = true;
      } else if (is_hangul_cp(cp)) {
        has_hangul = true;
        if (ban_hangul) ban_script = true;
      } else if (ban_ascii_latin && is_ascii_letter_cp(cp)) {
        ban_script = true;
      } else if (ban_ext_latin && is_extended_latin_letter_cp(cp)) {
        ban_script = true;
      } else if (is_banned_foreign_punct_cp(cp)) {
        ban_punct = true;
      }
    }
    if (has_hangul) {
      out.hangul_bits[static_cast<size_t>(tid >> 5)] |= (1u << (tid & 31));
      ++out.n_hangul;
    }
    // Populate English soft-penalty mask independently of profile hard-bans (e.g., so auto-ko-only
    // disarmed by a technical acronym still honors --ko-en-penalty; hard ban always takes precedence when active).
    if (!has_hangul && !has_invalid_utf8 && is_en_soft_prose_token(bytes, blen)) {
      out.en_soft_bits[static_cast<size_t>(tid >> 5)] |= (1u << (tid & 31));
      ++out.n_en_soft;
    }
    if (ban_script) {
      out.ban_bits[static_cast<size_t>(tid >> 5)] |= (1u << (tid & 31));
      out.trigger_ban_bits[static_cast<size_t>(tid >> 5)] |= (1u << (tid & 31));
      ++out.n_banned;
      ++out.n_banned_script;
      continue;
    }
    if (ban_punct) {
      out.ban_bits[static_cast<size_t>(tid >> 5)] |= (1u << (tid & 31));
      ++out.n_banned;
      ++out.n_banned_punct;
      continue;
    }
    if (has_invalid_utf8 && is_gpt2_raw) {
      // UTF-8 3-byte lead bytes: CJK Hanzi = 0xE4..0xE9, Korean Hangul = 0xEA..0xED (100% disjoint).
      bool has_cjk_lead = false;
      bool has_hangul_lead = false;
      for (uint8_t b : raw) {
        if (b >= 0xE4u && b <= 0xE9u) has_cjk_lead = true;
        if (b >= 0xEAu && b <= 0xEDu) has_hangul_lead = true;
      }
      if ((has_cjk_lead && (!has_hangul_lead || ban_hangul)) || (ban_hangul && has_hangul_lead)) {
        out.ban_bits[static_cast<size_t>(tid >> 5)] |= (1u << (tid & 31));
        out.trigger_ban_bits[static_cast<size_t>(tid >> 5)] |= (1u << (tid & 31));
        ++out.n_banned;
        ++out.n_banned_cjk_byte;
        continue;
      }
    }
  }
  out.tok_utf8_off[static_cast<size_t>(out.vocab)] = static_cast<uint32_t>(out.tok_utf8_pool.size());
  if (out.vocab > 0 && out.n_banned >= out.vocab) {
    fail("lang-guard: ban mask bans every token in vocabulary ({}/{})", out.n_banned, out.vocab);
  }
  return out;
}

LangGuardMask build_lang_guard_mask_from_gguf(const gguf::ModelFiles& mf, int32_t vocab_size,
                                              LangGuardProfile profile) {
  const auto* tv = mf.kv("tokenizer.ggml.tokens");
  if (!tv || tv->type != gguf::ValueType::ARRAY || tv->elem != gguf::ValueType::STRING || tv->strings.empty()) {
    fail("lang-guard: GGUF missing tokenizer.ggml.tokens string array (pass --ban-mask <file.bin> instead)");
  }
  const auto& toks = tv->strings;
  std::vector<int32_t> ttypes;
  if (const auto* ttv = mf.kv("tokenizer.ggml.token_type");
      ttv && ttv->type == gguf::ValueType::ARRAY && !ttv->ints.empty()) {
    ttypes.reserve(ttv->ints.size());
    for (int64_t v : ttv->ints) ttypes.push_back(static_cast<int32_t>(v));
  }
  LangGuardMask m = build_lang_guard_mask_from_tokens(toks, ttypes, -1, profile);
  if (vocab_size > 0 && m.vocab != vocab_size) {
    m.vocab = vocab_size;
    m.ban_bits.resize(static_cast<size_t>((vocab_size + 31) / 32), 0u);
    auto resize_aux = [&](std::vector<uint32_t>& bv) {
      if (!bv.empty()) bv.resize(m.ban_bits.size(), 0u);
    };
    resize_aux(m.trigger_ban_bits);
    resize_aux(m.control_bits);
    resize_aux(m.role_bits);
    resize_aux(m.hangul_bits);
    resize_aux(m.en_soft_bits);
    const int rem = vocab_size & 31;
    if (rem != 0 && !m.ban_bits.empty()) {
      const uint32_t tail_mask = (1u << rem) - 1u;
      m.ban_bits.back() &= tail_mask;
      if (!m.trigger_ban_bits.empty()) m.trigger_ban_bits.back() &= tail_mask;
      if (!m.control_bits.empty()) m.control_bits.back() &= tail_mask;
      if (!m.role_bits.empty()) m.role_bits.back() &= tail_mask;
      if (!m.hangul_bits.empty()) m.hangul_bits.back() &= tail_mask;
      if (!m.en_soft_bits.empty()) m.en_soft_bits.back() &= tail_mask;
    }
    int32_t cnt = 0, soft_cnt = 0;
    for (int32_t t = 0; t < vocab_size; ++t) {
      if (m.is_banned(t)) ++cnt;
      if (m.is_en_soft(t)) ++soft_cnt;
    }
    m.n_banned = cnt;
    m.n_en_soft = soft_cnt;
    if (m.n_banned >= vocab_size) {
      fail("lang-guard: ban mask bans every token in vocabulary ({}/{})", m.n_banned, vocab_size);
    }
  }
  return m;
}

void populate_en_soft_from_gguf(LangGuardMask& mask, const gguf::ModelFiles& mf, int32_t vocab_size) {
  const auto* tv = mf.kv("tokenizer.ggml.tokens");
  if (!tv || tv->type != gguf::ValueType::ARRAY || tv->elem != gguf::ValueType::STRING || tv->strings.empty()) {
    return;
  }
  LangGuardMask tmp = build_lang_guard_mask_from_gguf(mf, vocab_size > 0 ? vocab_size : mask.vocab, LangGuardProfile::KoEn);
  mask.en_soft_bits = std::move(tmp.en_soft_bits);
  mask.n_en_soft = tmp.n_en_soft;
  mask.tok_utf8_pool = std::move(tmp.tok_utf8_pool);
  mask.tok_utf8_off = std::move(tmp.tok_utf8_off);
  if (mask.vocab <= 0) mask.vocab = tmp.vocab;
}

namespace {
void apply_aux_mask_preserving_ban_bits(LangGuardMask& mask, LangGuardMask&& tmp, LangGuardProfile profile) {
  mask.profile = profile;
  mask.control_bits = std::move(tmp.control_bits);
  mask.role_bits = std::move(tmp.role_bits);
  mask.hangul_bits = std::move(tmp.hangul_bits);
  mask.n_hangul = tmp.n_hangul;
  mask.en_soft_bits = std::move(tmp.en_soft_bits);
  mask.n_en_soft = tmp.n_en_soft;
  mask.tok_utf8_pool = std::move(tmp.tok_utf8_pool);
  mask.tok_utf8_off = std::move(tmp.tok_utf8_off);
  if (mask.vocab <= 0) mask.vocab = tmp.vocab;
  if (!mask.ban_bits.empty() && tmp.ban_bits.size() == mask.ban_bits.size() &&
      tmp.trigger_ban_bits.size() == mask.ban_bits.size()) {
    mask.trigger_ban_bits.resize(mask.ban_bits.size(), 0u);
    for (size_t w = 0; w < mask.ban_bits.size(); ++w) {
      // Preserve every custom ban bit as an auto-mode trigger EXCEPT fullwidth punctuation tokens
      // (which stay banned in output without disarming auto mode when pasted in user prompts).
      const uint32_t non_trigger_punct = tmp.ban_bits[w] & ~tmp.trigger_ban_bits[w];
      mask.trigger_ban_bits[w] = mask.ban_bits[w] & ~non_trigger_punct;
    }
  }
}
}  // namespace

void populate_lang_guard_aux_from_tokens(LangGuardMask& mask, const std::vector<std::string>& tokens,
                                         const std::vector<int32_t>& token_types, int32_t special_floor,
                                         LangGuardProfile profile) {
  LangGuardMask tmp = build_lang_guard_mask_from_tokens(tokens, token_types, special_floor, profile);
  apply_aux_mask_preserving_ban_bits(mask, std::move(tmp), profile);
}

bool populate_lang_guard_aux_from_gguf(LangGuardMask& mask, const gguf::ModelFiles& mf, int32_t vocab_size,
                                       LangGuardProfile profile) {
  mask.profile = profile;
  const auto* tv = mf.kv("tokenizer.ggml.tokens");
  if (!tv || tv->type != gguf::ValueType::ARRAY || tv->elem != gguf::ValueType::STRING || tv->strings.empty()) {
    return false;
  }
  const int32_t eff_vocab = vocab_size > 0 ? vocab_size : mask.vocab;
  LangGuardMask tmp = build_lang_guard_mask_from_gguf(mf, eff_vocab, profile);
  apply_aux_mask_preserving_ban_bits(mask, std::move(tmp), profile);
  return true;
}

LangGuardMask load_lang_guard_mask_file(const std::filesystem::path& path, int32_t vocab_size,
                                        LangGuardProfile profile) {
  if (vocab_size <= 0) fail("lang-guard: invalid vocab size {}", vocab_size);
  const std::string path_u8 = platform::path_to_utf8(path);
  std::ifstream f(path, std::ios::binary | std::ios::ate);
  if (!f) fail("lang-guard: cannot open --ban-mask file {}", path_u8);
  const std::streamoff sz = f.tellg();
  if (sz <= 0 || (sz % 4) != 0) fail("lang-guard: invalid --ban-mask byte size {} in {}", static_cast<long long>(sz), path_u8);
  const size_t n_words = static_cast<size_t>(sz / 4);
  const size_t need_words = static_cast<size_t>((vocab_size + 31) / 32);
  if (n_words < need_words) {
    fail("lang-guard: --ban-mask has {} words, need >= {} for vocab {}", n_words, need_words, vocab_size);
  }
  f.seekg(0, std::ios::beg);
  LangGuardMask out;
  out.vocab = vocab_size;
  out.profile = profile;
  out.ban_bits.resize(need_words, 0u);
  f.read(reinterpret_cast<char*>(out.ban_bits.data()), static_cast<std::streamsize>(need_words * sizeof(uint32_t)));
  if (!f) fail("lang-guard: short read from --ban-mask {}", path_u8);
  // Clear any trailing bits beyond vocab_size.
  const int rem = vocab_size & 31;
  if (rem != 0) {
    out.ban_bits.back() &= (1u << rem) - 1u;
  }
  int32_t cnt = 0;
  for (int32_t t = 0; t < vocab_size; ++t) {
    if (out.is_banned(t)) ++cnt;
  }
  if (cnt >= vocab_size) {
    fail("lang-guard: --ban-mask {} bans every token in vocabulary ({}/{})", path_u8, cnt, vocab_size);
  }
  out.n_banned = cnt;
  return out;
}

bool should_enable_lang_guard(LangGuardMode mode, const LangGuardMask& mask,
                              const std::vector<int32_t>& prompt_tokens) {
  if (mode == LangGuardMode::Off || mask.empty()) return false;
  if (mode == LangGuardMode::Force) return true;
  // Auto mode: enable iff prompt contains ZERO foreign-script trigger tokens
  // (pasted fullwidth CJK punctuation such as 【 】 ， 。 stays banned in output without disarming auto mode).
  // For opt-in pure-Korean (`KoOnly`), ignore chat-template role header tokens (`user`/`assistant`/`system`)
  // immediately following a control token (`<|im_start|>`), and require at least one Hangul token in the prompt.
  bool seen_hangul = false;
  for (size_t i = 0; i < prompt_tokens.size(); ++i) {
    const int32_t tok = prompt_tokens[i];
    if (mask.profile == LangGuardProfile::KoOnly) {
      if (mask.is_hangul(tok)) seen_hangul = true;
      if (i > 0 && mask.is_control(prompt_tokens[i - 1]) && mask.is_role(tok)) continue;
    }
    if (mask.is_trigger_banned(tok)) return false;
  }
  if (mask.profile == LangGuardProfile::KoOnly && !mask.hangul_bits.empty() && !seen_hangul) return false;
  return true;
}

bool should_enable_ko_en_soft_penalty(const LangGuardMask& mask,
                                      const std::vector<int32_t>& prompt_tokens,
                                      bool has_grammar,
                                      bool has_tools) {
  if (has_grammar || has_tools || prompt_tokens.empty() || !mask.has_en_soft() || mask.tok_utf8_off.empty()) {
    return false;
  }
  const size_t total = prompt_tokens.size();
  // Check leading system prompt (first <= 512 tokens) for explicit English-only output directives.
  const size_t head_n = std::min<size_t>(total, 512u);
  const std::string head_str = decode_tokens_slice(mask, prompt_tokens, 0u, head_n);
  if (system_requests_english(extract_system_turn(head_str))) return false;

  // Inspect the tail of the prompt (last <= 2048 tokens) to isolate the latest user turn cleanly.
  const size_t tail_beg = (total > 2048u) ? (total - 2048u) : 0u;
  const std::string tail_str = (tail_beg == 0u && head_n == total)
                                   ? head_str
                                   : decode_tokens_slice(mask, prompt_tokens, tail_beg, total);

  std::string_view focus;
  const auto user_turns = extract_user_turns(tail_str);
  if (!user_turns.empty()) {
    focus = user_turns.back();
    // For ultra-short numeric/symbol follow-ups (e.g. "1", "2", "?") in multi-turn chat, inherit prior user turn.
    const ScriptStats last_st = analyze_script_stats(focus);
    if (last_st.n_hangul == 0 && last_st.n_latin == 0 && last_st.n_foreign == 0 && user_turns.size() >= 2) {
      focus = user_turns[user_turns.size() - 2];
    }
  } else {
    focus = strip_trailing_assistant_prompt(tail_str);
  }

  const ScriptStats st = analyze_script_stats(focus);
  // 1) Must be Korean (never activates on English, Chinese, Japanese, Russian, or symbol-only prompts).
  const bool has_korean = (st.n_hangul >= 2) || (st.n_hangul == 1 && st.n_latin == 0 && st.n_foreign == 0);
  if (!has_korean) return false;
  // 2) Disable if user turn contains any foreign script (CJK Hanzi/Kana/Cyrillic/Arabic/etc.).
  if (st.n_foreign > 0) return false;
  // 3) Disable if user turn contains heavy English prose/identifiers/quotes.
  if (st.n_latin_words >= 4) return false;
  if (st.n_latin >= 8 && st.n_latin > st.n_hangul * 2) return false;
  // 4) Disable if user turn explicitly asks for English/translation/foreign language, coding, or JSON/markup.
  if (text_has_non_ko_chat_intent(focus)) return false;
  return true;
}

void apply_lang_guard_logits(float* logits, size_t n,
                             const std::vector<uint32_t>& ban_bits,
                             const std::vector<uint32_t>& en_soft_bits,
                             int32_t slot_code) {
  if (!logits || n == 0 || slot_code == 0) return;
  const bool do_ban = decode_lang_guard_hard(slot_code) && !ban_bits.empty();
  const float spen = decode_lang_guard_en_soft(slot_code);
  const bool do_soft = (spen > 0.0f) && !en_soft_bits.empty();
  if (!do_ban && !do_soft) return;
  const size_t ban_lim = do_ban ? std::min(n, ban_bits.size() * 32u) : 0u;
  const size_t soft_lim = do_soft ? std::min(n, en_soft_bits.size() * 32u) : 0u;
  const size_t lim = std::max(ban_lim, soft_lim);
  const float neg_inf = -std::numeric_limits<float>::infinity();
  for (size_t t = 0; t < lim; ++t) {
    const size_t w = t >> 5;
    const uint32_t bit = 1u << (t & 31);
    if (do_ban && t < ban_lim && (ban_bits[w] & bit) != 0u) {
      logits[t] = neg_inf;
    } else if (do_soft && t < soft_lim && (en_soft_bits[w] & bit) != 0u) {
      if (std::isfinite(logits[t])) logits[t] -= spen;
    }
  }
}

void apply_lang_guard_logits(std::vector<float>& logits, const LangGuardMask& mask, int32_t slot_code) {
  if (slot_code == 0) return;
  const size_t n = std::min<size_t>(logits.size(), static_cast<size_t>(std::max<int32_t>(0, mask.vocab)));
  apply_lang_guard_logits(logits.data(), n, mask.ban_bits, mask.en_soft_bits, slot_code);
}

}  // namespace vx::spec
