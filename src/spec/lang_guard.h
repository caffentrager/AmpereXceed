#pragma once
// Zero-overhead foreign-script language guard (`--lang-guard off|auto|force|auto-ko-only|force-ko-only|auto-en|force-en|auto-latin|force-latin`)
// and Korean-conversation-only soft English logit penalty (`--ko-en-penalty off|on|<0..10>|force[:<val>]`).
// Builds compact 1-bit vocabulary masks directly from GGUF tokenizer metadata (or loads a precomputed `.bin` bitmask):
//   1) `ban_bits`: hard-bans (`-inf`) disallowed script tokens per `LangGuardProfile` (`ko-en`, `en`, `latin`, `ko`).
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

enum class LangGuardProfile : uint8_t {
  KoEn = 0,    // Korean + English + Latin + code/math/Greek/emoji (default; bans CJK/Kana/Cyrillic/Arabic/etc.)
  En = 1,      // Strict English + ASCII + code/math/Greek/emoji (also bans Hangul & accented Latin letters)
  Latin = 2,   // Global Western/European Latin + English + code/math/Greek/emoji (bans Hangul/CJK/Kana/Cyrillic/etc.)
  KoOnly = 3,  // Opt-in pure Korean chat (Hangul + digits + punct + emoji; also bans English/Latin alphabet letters)
};

inline constexpr float kDefaultKoEnPenalty = 1.5f;

struct KoEnPenaltyConfig {
  bool enabled = false;  // auto-detect Korean conversations
  bool force = false;    // force on all requests (only via explicit `force` / `force:<val>`)
  float penalty = 0.0f;  // soft logit subtraction magnitude (> 0 when active)
};

LangGuardMode parse_lang_guard_mode(std::string_view s);
const char* lang_guard_mode_name(LangGuardMode m);
LangGuardProfile parse_lang_guard_profile(std::string_view s);
const char* lang_guard_profile_name(LangGuardProfile p);
// Parse `--lang-guard` string supporting both plain modes (`off|auto|force`) and profile shorthand
// (`auto-en|force-en|auto-latin|force-latin|auto-ko-only|force-ko-only`). Explicit `--lang-profile` overrides shorthand.
void parse_lang_guard_spec(std::string_view mode_str, std::string_view profile_str,
                           LangGuardMode& out_mode, LangGuardProfile& out_profile);
KoEnPenaltyConfig parse_ko_en_penalty_opt(std::string_view s, bool auto_default_on = false);

// Bit-packed per-slot guard code shared across Host, Engine (S1), SpecEngine (target + MTP), SideDrafter, and DFlash2/DMTP:
//   bit 0       : hard foreign-script ban (`-INFINITY` on `ban_bits`)
//   bits 1..15  : soft English penalty in 0.01 logit units (0 = off, 150 = 1.50)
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
  LangGuardProfile profile = LangGuardProfile::KoEn;
  std::vector<uint32_t> ban_bits;          // (vocab + 31) / 32 words; bit = 1 => banned in output
  std::vector<uint32_t> trigger_ban_bits;  // subset of ban_bits (true foreign scripts, excl. fullwidth punct) used by Auto mode
  std::vector<uint32_t> control_bits;      // bit = 1 => control/special token (skipped as chat template marker)
  std::vector<uint32_t> role_bits;         // bit = 1 => chat role header token (system/user/assistant/tool/developer)
  std::vector<uint32_t> hangul_bits;       // bit = 1 => token contains Hangul syllable/Jamo
  std::vector<uint32_t> en_soft_bits;      // (vocab + 31) / 32 words; bit = 1 => soft English prose penalty
  int32_t n_banned = 0;
  int32_t n_banned_script = 0;
  int32_t n_banned_punct = 0;
  int32_t n_banned_cjk_byte = 0;
  int32_t n_hangul = 0;
  int32_t n_en_soft = 0;
  // Compact decoded UTF-8 token byte table for prompt language / Korean conversation detection.
  std::string tok_utf8_pool;
  std::vector<uint32_t> tok_utf8_off;      // size == vocab + 1 when populated

  bool empty() const { return ban_bits.empty() || n_banned <= 0; }
  bool has_en_soft() const { return !en_soft_bits.empty() && n_en_soft > 0; }
  static bool test_bit(const std::vector<uint32_t>& bits, int32_t vocab_lim, int32_t tid) {
    if (tid < 0 || tid >= vocab_lim) return false;
    const size_t w = static_cast<size_t>(tid >> 5);
    if (w >= bits.size()) return false;
    return ((bits[w] >> (tid & 31)) & 1u) != 0u;
  }
  bool is_banned(int32_t tid) const { return test_bit(ban_bits, vocab, tid); }
  bool is_trigger_banned(int32_t tid) const {
    return trigger_ban_bits.empty() ? is_banned(tid) : test_bit(trigger_ban_bits, vocab, tid);
  }
  bool is_control(int32_t tid) const { return test_bit(control_bits, vocab, tid); }
  bool is_role(int32_t tid) const { return test_bit(role_bits, vocab, tid); }
  bool is_hangul(int32_t tid) const { return test_bit(hangul_bits, vocab, tid); }
  bool is_en_soft(int32_t tid) const { return test_bit(en_soft_bits, vocab, tid); }
  std::string_view token_utf8(int32_t tid) const {
    if (tid < 0 || static_cast<size_t>(tid + 1) >= tok_utf8_off.size()) return {};
    const uint32_t lo = tok_utf8_off[static_cast<size_t>(tid)];
    const uint32_t hi = tok_utf8_off[static_cast<size_t>(tid + 1)];
    if (hi < lo || hi > tok_utf8_pool.size()) return {};
    return std::string_view(tok_utf8_pool.data() + lo, hi - lo);
  }
};

// Build the language-guard bitmask from GPT-2 byte-level BPE token strings and optional GGUF token types
// (`token_type == 3` marks control/special tokens). Never bans control tokens or IDs >= special_floor.
LangGuardMask build_lang_guard_mask_from_tokens(const std::vector<std::string>& tokens,
                                                const std::vector<int32_t>& token_types = {},
                                                int32_t special_floor = -1,
                                                LangGuardProfile profile = LangGuardProfile::KoEn);

// Build directly from an open GGUF model (`tokenizer.ggml.tokens` + optional `tokenizer.ggml.token_type`).
LangGuardMask build_lang_guard_mask_from_gguf(const gguf::ModelFiles& mf, int32_t vocab_size,
                                              LangGuardProfile profile = LangGuardProfile::KoEn);

// Populate `en_soft_bits` and UTF-8 token table on an existing mask (e.g. loaded via `--ban-mask`) from GGUF metadata.
void populate_en_soft_from_gguf(LangGuardMask& mask, const gguf::ModelFiles& mf, int32_t vocab_size);

// Populate profile + auxiliary auto-trigger/control/role/hangul/en-soft metadata from token metadata while
// preserving the user-supplied output `ban_bits`.
void populate_lang_guard_aux_from_tokens(LangGuardMask& mask, const std::vector<std::string>& tokens,
                                         const std::vector<int32_t>& token_types, int32_t special_floor,
                                         LangGuardProfile profile);

// Populate profile + auxiliary auto-trigger/control/role/hangul/en-soft metadata from GGUF tokenizer while
// preserving the user-supplied output `ban_bits` (returns true when GGUF tokenizer metadata was present).
bool populate_lang_guard_aux_from_gguf(LangGuardMask& mask, const gguf::ModelFiles& mf, int32_t vocab_size,
                                       LangGuardProfile profile);

// Load a precomputed raw little-endian uint32_t[(vocab+31)/32] bitmask file (e.g. ban_mask_248k.bin).
LangGuardMask load_lang_guard_mask_file(const std::filesystem::path& path, int32_t vocab_size,
                                        LangGuardProfile profile = LangGuardProfile::KoEn);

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
