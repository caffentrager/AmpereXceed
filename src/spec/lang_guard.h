#pragma once
// Zero-overhead foreign-script language guard (`--lang-guard off|auto|force`) and Korean-conversation-only
// soft English logit penalty (`--ko-en-penalty auto|off|<float>`) for Korean/English/Code/Math decoding.
// Builds compact 1-bit vocabulary masks directly from GGUF tokenizer metadata (or loads a precomputed `.bin`
// bitmask):
//   1) `ban_bits`: hard-bans (`-inf`) foreign-script tokens (CJK Hanzi, Kana, Bopomofo, Cyrillic, Arabic, Thai,
//      Indic, Hebrew, Vietnamese extended Latin, combining marks, CJK-only fullwidth punctuation, and incomplete
//      CJK UTF-8 lead-byte fragments 0xE4..0xE9) while preserving 100% of Hangul, ASCII, code, math, Greek,
//      emoji, and all special/control tokens.
//   2) `en_soft_bits`: soft-penalizes (`logit -= penalty`) generic lowercase/Title-case Latin prose word tokens
//      strictly during detected pure Korean conversations (automatically disabled for English/non-Korean prompts,
//      coding/JSON/markup prompts, explicit translation/English requests, tool calls, and grammar requests;
//      ALL-CAPS acronyms like AI/GPU/API/TV/KTX, camelCase brands like iPhone/OpenAI, and SI units like cm/kg/ml
//      are always exempt).

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <string>
#include <string_view>
#include <vector>

namespace vx::gguf {
class ModelFiles;
}

namespace vx::spec {

enum class LangGuardMode : uint8_t {
  Off = 0,
  Auto = 1,
  Force = 2,
};

inline constexpr float kDefaultKoEnPenalty = 1.5f;

struct KoEnPenaltyConfig {
  bool enabled = false;  // auto-detect Korean conversations
  bool force = false;    // force on all requests (only via explicit `force` / `force:<val>`)
  float penalty = 0.0f;  // soft logit subtraction magnitude (> 0 when active)
};

LangGuardMode parse_lang_guard_mode(std::string_view s);
const char* lang_guard_mode_name(LangGuardMode m);
KoEnPenaltyConfig parse_ko_en_penalty_opt(std::string_view s, bool auto_default_on = false);

// Bit-packed per-slot guard code shared across Host, SpecEngine (target + MTP), SideDrafter, and DFlash2/DMTP:
//   bit 0       : hard foreign-script ban (`-INFINITY` on `ban_bits`)
//   bits 1..15  : soft English penalty in 0.01 logit units (0 = off, 180 = 1.80)
inline int32_t encode_lang_guard_slot(bool hard_ban, float en_soft_penalty) {
  const int32_t hb = hard_ban ? 1 : 0;
  if (!(en_soft_penalty > 0.0f)) return hb;
  int32_t centi = static_cast<int32_t>(en_soft_penalty * 100.0f + 0.5f);
  if (centi < 1) centi = 1;
  if (centi > 10000) centi = 10000;
  return hb | (centi << 1);
}
inline bool decode_lang_guard_hard(int32_t code) { return (code & 1) != 0; }
inline float decode_lang_guard_en_soft(int32_t code) {
  return (code >= 2) ? (static_cast<float>(code >> 1) * 0.01f) : 0.0f;
}

struct LangGuardMask {
  int32_t vocab = 0;
  std::vector<uint32_t> ban_bits;      // (vocab + 31) / 32 words; bit = 1 => hard-banned (-inf)
  std::vector<uint32_t> en_soft_bits;  // (vocab + 31) / 32 words; bit = 1 => soft English prose penalty
  int32_t n_banned = 0;
  int32_t n_banned_script = 0;
  int32_t n_banned_cjk_byte = 0;
  int32_t n_hangul = 0;
  int32_t n_en_soft = 0;
  // Compact decoded UTF-8 token byte table for prompt language / Korean conversation detection.
  std::string tok_utf8_pool;
  std::vector<uint32_t> tok_utf8_off;  // size == vocab + 1 when populated

  bool empty() const { return ban_bits.empty() || n_banned <= 0; }
  bool has_en_soft() const { return !en_soft_bits.empty() && n_en_soft > 0; }
  bool is_banned(int32_t tid) const {
    if (tid < 0 || tid >= vocab) return false;
    const size_t w = static_cast<size_t>(tid >> 5);
    if (w >= ban_bits.size()) return false;
    return ((ban_bits[w] >> (tid & 31)) & 1u) != 0u;
  }
  bool is_en_soft(int32_t tid) const {
    if (tid < 0 || tid >= vocab) return false;
    const size_t w = static_cast<size_t>(tid >> 5);
    if (w >= en_soft_bits.size()) return false;
    return ((en_soft_bits[w] >> (tid & 31)) & 1u) != 0u;
  }
  std::string_view token_utf8(int32_t tid) const {
    if (tid < 0 || static_cast<size_t>(tid + 1) >= tok_utf8_off.size()) return {};
    const uint32_t lo = tok_utf8_off[static_cast<size_t>(tid)];
    const uint32_t hi = tok_utf8_off[static_cast<size_t>(tid + 1)];
    if (hi < lo || hi > tok_utf8_pool.size()) return {};
    return std::string_view(tok_utf8_pool.data() + lo, hi - lo);
  }
};

// Build both hard-ban and soft-English-prose bitmasks (+ UTF-8 token table) from GPT-2 byte-level BPE token
// strings and optional GGUF token types (`token_type == 3` marks control/special tokens).
LangGuardMask build_lang_guard_mask_from_tokens(const std::vector<std::string>& tokens,
                                                const std::vector<int32_t>& token_types = {},
                                                int32_t special_floor = -1);

// Build directly from an open GGUF model (`tokenizer.ggml.tokens` + optional `tokenizer.ggml.token_type`).
LangGuardMask build_lang_guard_mask_from_gguf(const gguf::ModelFiles& mf, int32_t vocab_size);

// Populate `en_soft_bits` and UTF-8 token table on an existing mask (e.g. loaded via `--ban-mask`) from GGUF metadata.
void populate_en_soft_from_gguf(LangGuardMask& mask, const gguf::ModelFiles& mf, int32_t vocab_size);

// Load a precomputed raw little-endian uint32_t[(vocab+31)/32] bitmask file (e.g. ban_mask_248k.bin).
LangGuardMask load_lang_guard_mask_file(const std::filesystem::path& path, int32_t vocab_size);

// Decide whether a request with `prompt_tokens` should activate the hard foreign-script guard under `mode`.
bool should_enable_lang_guard(LangGuardMode mode, const LangGuardMask& mask,
                              const std::vector<int32_t>& prompt_tokens);

// Decide whether a request with `prompt_tokens` is a pure Korean conversation eligible for soft English penalty.
// Always returns false for English/non-Korean prompts, coding/JSON/markup requests, explicit English/translation
// requests, grammar-constrained requests, and tool-calling requests.
bool should_enable_ko_en_soft_penalty(const LangGuardMask& mask,
                                      const std::vector<int32_t>& prompt_tokens,
                                      bool has_grammar = false,
                                      bool has_tools = false);

// Apply hard ban and/or soft English penalty to a host logits buffer using bit-packed `slot_code` (default 1 = hard ban only).
void apply_lang_guard_logits(float* logits, size_t n,
                             const std::vector<uint32_t>& ban_bits,
                             const std::vector<uint32_t>& en_soft_bits = {},
                             int32_t slot_code = 1);
void apply_lang_guard_logits(std::vector<float>& logits, const LangGuardMask& mask,
                             int32_t slot_code = 1);

}  // namespace vx::spec
