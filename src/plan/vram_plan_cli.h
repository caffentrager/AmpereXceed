#pragma once
// Host-only CLI/backend normalization helpers for VramBudgetPlan.
// Kept separate from plan/vram_budget.h so CUDA engine translation units do not depend on CLI helpers.

#include <algorithm>
#include <cctype>
#include <cstdint>
#include <limits>
#include <map>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

#include "core/error.h"
#include "core/kv_mode.h"
#include "gpu/engine.h"
#include "kern/registry.h"
#include "plan/ledger.h"
#include "plan/vram_budget.h"
#include "platform/platform.h"
#include "probe/probe.h"
#include "spec/dmtp_policy.h"
#include "spec/lang_guard.h"

namespace vx::plan {

// Single source of truth for per-card usable VRAM budget across vx plan, vx plan --notice, and gpu_backend:
// applies VX_SIM_VRAM_GB, subtracts kPreCtxMargin (250 MB) from vram_free, and applies Windows WDDM process cap.
inline uint64_t effective_card_vram_budget(uint64_t phys_vram, uint64_t vram_free,
                                           std::string_view driver_model, int dev_idx,
                                           bool* sim_applied_out = nullptr) {
  const uint64_t sim_b = gpu::sim_vram_bytes_for_device(dev_idx, phys_vram);
  const bool sim_applied = (sim_b > 0 && sim_b != phys_vram);
  if (sim_applied_out) *sim_applied_out = sim_applied;
  if (sim_applied) return sim_b;
  constexpr uint64_t kPreCtxMargin = 250'000'000ULL;
  uint64_t budget = phys_vram;
  if (vram_free > 0) {
    const uint64_t after_ctx = vram_free > kPreCtxMargin ? (vram_free - kPreCtxMargin) : vram_free;
    budget = std::min(budget, after_ctx);
  }
#if defined(_WIN32)
  if (driver_model != "TCC") {
    const uint64_t wddm_cap = static_cast<uint64_t>(gpu::wddm_proc_cap_bytes(static_cast<size_t>(phys_vram), false));
    budget = std::min(budget, wddm_cap);
  }
#else
  (void)driver_model;
#endif
  return budget;
}

inline int64_t parse_strict_i64_cli(std::string_view raw, const char* label) {
  size_t b = 0, e = raw.size();
  while (b < e && std::isspace(static_cast<unsigned char>(raw[b]))) ++b;
  while (e > b && std::isspace(static_cast<unsigned char>(raw[e - 1]))) --e;
  const std::string s(raw.substr(b, e - b));
  if (s.empty()) fail("{}: expected integer, got '{}'", label, std::string(raw));
  size_t end_pos = 0;
  long long v = 0;
  try {
    v = std::stoll(s, &end_pos);
  } catch (const std::exception&) {
    fail("{}: expected integer, got '{}'", label, std::string(raw));
  }
  if (end_pos != s.size()) fail("{}: expected integer, got '{}'", label, std::string(raw));
  return static_cast<int64_t>(v);
}

// Strict validation matching gpu_backend.cpp (--prefill-ws-mb).
inline int64_t parse_cli_prefill_ws_mb_bytes(std::string_view raw) {
  const int64_t ws_mb = parse_strict_i64_cli(raw, "--prefill-ws-mb");
  constexpr int64_t kMaxWsMb = std::numeric_limits<int64_t>::max() >> 20;
  if (ws_mb < 0 || ws_mb > kMaxWsMb) fail("--prefill-ws-mb {}: expected in [0, {}]", ws_mb, kMaxWsMb);
  return static_cast<int64_t>(static_cast<uint64_t>(ws_mb) << 20);
}

// Canonical --draft parser shared across vx plan, vx plan --notice, scheduler, and gpu_backend:
// returns std::nullopt for omitted or "auto"; validates non-negative integer otherwise.
inline std::optional<int> parse_cli_draft_nodes(std::optional<std::string_view> draft_opt) {
  if (!draft_opt.has_value()) return std::nullopt;
  size_t b = 0, e = draft_opt->size();
  while (b < e && std::isspace(static_cast<unsigned char>((*draft_opt)[b]))) ++b;
  while (e > b && std::isspace(static_cast<unsigned char>((*draft_opt)[e - 1]))) --e;
  const std::string_view trimmed = draft_opt->substr(b, e - b);
  std::string lower(trimmed);
  for (char& ch : lower) ch = static_cast<char>(std::tolower(static_cast<unsigned char>(ch)));
  if (lower == "auto") return std::nullopt;
  const int64_t v = parse_strict_i64_cli(trimmed, "--draft");
  if (v < 0 || v > static_cast<int64_t>(std::numeric_limits<int>::max())) {
    fail("--draft {}: expected >= 0", std::string(trimmed));
  }
  return static_cast<int>(v);
}

inline bool parse_cli_draft_allowed(bool no_drafter_flag, std::optional<std::string_view> draft_opt) {
  const std::optional<int> d = parse_cli_draft_nodes(draft_opt);
  return !no_drafter_flag && (!d.has_value() || *d != 0);
}

// Normalize --parallel option to determine whether explicit TP+EP sharding applies for multi-card plans.
inline bool resolve_cli_parallel_is_tp_ep(std::string_view parallel_opt, size_t n_cards) {
  if (n_cards < 2 || parallel_opt.empty()) return false;
  std::string s;
  s.reserve(parallel_opt.size());
  for (char c : parallel_opt) {
    if (c >= 'A' && c <= 'Z') s.push_back(static_cast<char>(c - 'A' + 'a'));
    else if (c == '-') s.push_back('_');
    else if (!std::isspace(static_cast<unsigned char>(c))) s.push_back(c);
  }
  return (s == "tp_ep" || s == "tpep" || s == "tp+ep");
}

struct StageTokenSplit {
  std::string dev_tok;
  std::string layer_suffix;  // e.g. ":20" (empty when no :layers suffix is present)
};

// Canonical normalization of --device / --stages options right after CLI arg parsing (and inside GpuBackend):
// - erases "device" when empty or case-insensitive "auto" so replica/stage auto-selection treats it as unpinned;
// - normalizes case-insensitive "auto" in "stages" to lowercase "auto";
// - preserves explicit GPU indices/UUIDs/PCI bus IDs and :layers suffixes verbatim.
inline void normalize_cli_gpu_selection_opts(std::map<std::string, std::string>& opt) {
  auto trim_s = [](std::string s) {
    while (!s.empty() && (s.front() == ' ' || s.front() == '\t')) s.erase(s.begin());
    while (!s.empty() && (s.back() == ' ' || s.back() == '\t')) s.pop_back();
    return s;
  };
  auto is_auto_ci = [](const std::string& s) {
    if (s.size() != 4) return false;
    return (s[0] == 'a' || s[0] == 'A') && (s[1] == 'u' || s[1] == 'U') &&
           (s[2] == 't' || s[2] == 'T') && (s[3] == 'o' || s[3] == 'O');
  };
  if (auto it = opt.find("device"); it != opt.end()) {
    std::string dv = trim_s(it->second);
    if (dv.empty() || is_auto_ci(dv)) {
      opt.erase(it);
    } else {
      it->second = std::move(dv);
    }
  }
  if (auto it = opt.find("stages"); it != opt.end()) {
    std::string st = trim_s(it->second);
    if (is_auto_ci(st)) {
      it->second = "auto";
    } else {
      it->second = std::move(st);
    }
  }
}

// Split a single --stages token into (device_spec, optional :layers suffix), preserving PCI bus IDs (e.g. 0000:01:00.0).
inline StageTokenSplit split_stage_token(std::string_view raw) {
  size_t b = 0, e = raw.size();
  while (b < e && (raw[b] == ' ' || raw[b] == '\t')) ++b;
  while (e > b && (raw[e - 1] == ' ' || raw[e - 1] == '\t')) --e;
  const std::string tok(raw.substr(b, e - b));
  const size_t c1 = tok.find(':');
  if (c1 != std::string::npos && tok.find(':', c1 + 1) == std::string::npos &&
      tok.find('.', c1 + 1) == std::string::npos) {
    return {tok.substr(0, c1), tok.substr(c1)};
  }
  return {tok, ""};
}

// Strict single-GPU token resolver shared by vx plan, vx plan --notice, and gpu_backend.
// Throws if any explicitly requested GPU index/UUID/PCI-bus-ID is unknown or unavailable.
inline int resolve_gpu_token_strict(std::string_view raw, const std::vector<probe::GpuInfo>& gpus,
                                    const char* flag = "--device/--stages") {
  size_t b = 0, e = raw.size();
  while (b < e && (raw[b] == ' ' || raw[b] == '\t')) ++b;
  while (e > b && (raw[e - 1] == ' ' || raw[e - 1] == '\t')) --e;
  const std::string tok(raw.substr(b, e - b));
  if (tok.empty()) fail("{}: empty GPU specifier", flag);
  bool all_digits = true;
  for (char ch : tok) {
    if (ch < '0' || ch > '9') {
      all_digits = false;
      break;
    }
  }
  if (all_digits) {
    const int64_t id64 = parse_strict_i64_cli(tok, flag);
    if (id64 < 0 || id64 > static_cast<int64_t>(std::numeric_limits<int>::max())) {
      fail("{}: invalid GPU index '{}'", flag, tok);
    }
    const int id = static_cast<int>(id64);
    for (const auto& g : gpus) {
      if (g.index == id && g.error.empty()) return id;
    }
    fail("{}: GPU index {} not found among {} usable CUDA device(s)", flag, id, gpus.size());
  }
  auto to_lower = [](std::string s) {
    for (char& ch : s)
      if (ch >= 'A' && ch <= 'Z') ch = static_cast<char>(ch - 'A' + 'a');
    return s;
  };
  const std::string tl = to_lower(tok);
  for (const auto& g : gpus) {
    if (!g.error.empty()) continue;
    if (!g.uuid.empty()) {
      const std::string ul = to_lower(g.uuid);
      if (ul == tl || (tl.size() >= 6 && ul.rfind(tl, 0) == 0)) return g.index;
    }
    if (!g.pci_bus_id.empty()) {
      const std::string bl = to_lower(g.pci_bus_id);
      if (bl == tl || (tl.size() >= 2 && bl.find(tl) != std::string::npos)) return g.index;
    }
  }
  fail("{}: unknown or unavailable GPU '{}'", flag, tok);
}

// Shared --stages / --device GPU selector across vx plan and vx plan --notice.
// Returns empty vector ONLY when neither --stages nor --device pins specific GPUs (or set to "auto").
// Rejects any invalid/missing GPU token instead of silently dropping it or falling back to all GPUs.
inline std::vector<int> resolve_cli_selected_gpu_indices(std::optional<std::string_view> stages_opt,
                                                         std::optional<std::string_view> device_opt,
                                                         const std::vector<probe::GpuInfo>& gpus) {
  auto trim_ws = [](std::string_view sv) -> std::string {
    size_t b = 0, e = sv.size();
    while (b < e && (sv[b] == ' ' || sv[b] == '\t')) ++b;
    while (e > b && (sv[e - 1] == ' ' || sv[e - 1] == '\t')) --e;
    return std::string(sv.substr(b, e - b));
  };
  std::vector<std::string> toks;
  const char* flag = "--device";
  std::optional<int> validated_dev;
  if (device_opt.has_value()) {
    const std::string dv = trim_ws(*device_opt);
    std::string dv_low = dv;
    for (char& ch : dv_low) ch = static_cast<char>(std::tolower(static_cast<unsigned char>(ch)));
    if (!dv.empty() && dv_low != "auto") {
      validated_dev = resolve_gpu_token_strict(dv, gpus, "--device");
    }
  }
  if (stages_opt.has_value()) {
    flag = "--stages";
    const std::string st = trim_ws(*stages_opt);
    std::string st_low = st;
    for (char& ch : st_low) ch = static_cast<char>(std::tolower(static_cast<unsigned char>(ch)));
    if (st.empty() || st_low == "auto") return {};
    size_t p = 0;
    while (p < st.size()) {
      size_t q = st.find_first_of(",;", p);
      if (q == std::string::npos) q = st.size();
      const StageTokenSplit sp = split_stage_token(std::string_view(st).substr(p, q - p));
      if (sp.dev_tok.empty()) fail("--stages: empty GPU entry in '{}'", st);
      if (!sp.layer_suffix.empty()) {
        const int64_t nl = parse_strict_i64_cli(std::string_view(sp.layer_suffix).substr(1), "--stages");
        if (nl < 1) fail("--stages: layer count must be >= 1 in '{}'", st);
      }
      toks.push_back(sp.dev_tok);
      p = q + 1;
    }
  } else if (validated_dev.has_value()) {
    return {*validated_dev};
  } else {
    return {};
  }
  std::vector<int> out;
  for (const auto& t : toks) {
    const int id = resolve_gpu_token_strict(t, gpus, flag);
    if (std::find(out.begin(), out.end(), id) == out.end()) out.push_back(id);
  }
  return out;
}

struct CliVramPlanInputs {
  int slots = 1;
  int ctx = 4096;
  std::optional<KvMode> cli_kv{};
  bool cli_kv_was_set = false;
  bool no_prefill = false;
  std::string_view track_off = "none";
  std::optional<std::string_view> prefill_ws_mb_opt{};
  bool no_drafter = false;
  std::optional<std::string_view> draft_opt{};
  bool has_drafter_opt = false;
  std::string_view drafter_opt{};
  bool allow_auto_drafter = true;
  bool has_main_head_opt = false;
  bool main_head_opt = false;
  bool has_draft_vocab_opt = false;
  std::string_view draft_vocab_opt{};
  std::optional<std::string_view> mtp_resident_opt{};
  std::optional<std::string_view> mtp_rows_opt{};
  std::string_view parallel_opt{};
  int cc_major = 8;
  int cc_minor = 0;
  std::vector<int> card_devs{};
  std::optional<bool> prefer_en_vocab{};
};

// Shared CLI + env language-profile resolution for `vx plan`, `vx plan --notice`, and `vx serve`
// so EN-64K vs 128K DFlash2 vocab selection matches identically across all entry points.
inline bool resolve_cli_prefer_en_vocab(std::optional<std::string_view> lang_guard_opt,
                                        std::optional<std::string_view> lang_profile_opt) {
  std::string lg_s;
  if (lang_guard_opt.has_value()) lg_s.assign(*lang_guard_opt);
  else if (const char* elg = std::getenv("VX_LANG_GUARD"); elg && *elg) lg_s = elg;
  else lg_s = "off";
  std::string lp_s;
  if (lang_profile_opt.has_value()) lp_s.assign(*lang_profile_opt);
  else if (const char* elp = std::getenv("VX_LANG_PROFILE"); elp && *elp) lp_s = elp;
  spec::LangGuardMode lg_m = spec::LangGuardMode::Off;
  spec::LangGuardProfile lg_p = spec::LangGuardProfile::KoEn;
  spec::parse_lang_guard_spec(lg_s, lp_s, lg_m, lg_p);
  return (lg_p == spec::LangGuardProfile::En || lg_p == spec::LangGuardProfile::Latin);
}

// Unified CLI entry point shared by both `vx plan` and `vx plan --notice`.
// Validates --prefill-ws-mb and --draft identically to gpu_backend, forwards --parallel tp_ep,
// prefill workspace overrides, and co-resident DFlash2 topology gating into evaluate_model_vram_plan().
inline ModelVramPlanResult evaluate_cli_vram_plan(const gguf::ModelFiles& mf,
                                                  const model::ModelBinding& mb,
                                                  const std::vector<Card>& cards,
                                                  const kern::Selection& sel,
                                                  const CliVramPlanInputs& cli_in) {
  const int64_t pf_ws_bytes =
      cli_in.prefill_ws_mb_opt.has_value() ? parse_cli_prefill_ws_mb_bytes(*cli_in.prefill_ws_mb_opt) : -1;
  const bool draft_allowed = parse_cli_draft_allowed(cli_in.no_drafter, cli_in.draft_opt);
  const bool m5_mtp_active =
      mb.hp.is_mistral5() &&
      resolve_mistral5_mtp_active(mf, mb, draft_allowed, cli_in.has_drafter_opt, cli_in.drafter_opt,
                                  cli_in.allow_auto_drafter);
  if (cards.empty()) {
    ModelVramPlanResult empty{};
    empty.mistral5_mtp_active = m5_mtp_active;
    return empty;
  }
  uint64_t min_vram = 0, sum_vram = 0;
  for (const auto& card : cards) {
    if (card.vram == 0) continue;
    min_vram = (min_vram == 0) ? card.vram : std::min(min_vram, card.vram);
    sum_vram += card.vram;
  }
  if (min_vram == 0) {
    ModelVramPlanResult empty{};
    empty.mistral5_mtp_active = m5_mtp_active;
    return empty;
  }
  const size_t n_cards = cards.size();
  const bool multi = n_cards > 1;
  const bool is_tp_ep = resolve_cli_parallel_is_tp_ep(cli_in.parallel_opt, n_cards) || (mb.hp.is_mistral5() && multi);
  const ResolvedCliKv rkv = resolve_cli_kv_policy(sel, cli_in.cli_kv, cli_in.cli_kv_was_set);
  ModelVramPlanOptions opts{};
  opts.avail_vram_bytes = min_vram;
  opts.n_stages = n_cards;
  opts.min_stage_share =
      (multi && !is_tp_ep && sum_vram > 0)
          ? std::clamp(static_cast<double>(min_vram) / static_cast<double>(sum_vram),
                       0.25 / static_cast<double>(n_cards), 1.0)
          : (1.0 / static_cast<double>(n_cards));
  opts.tp_ep = is_tp_ep;
  opts.slots = cli_in.slots;
  opts.ctx = cli_in.ctx;
  opts.prefill_allowed = prefill_allowed_from_flags(cli_in.no_prefill, cli_in.track_off);
  opts.prefill_workspace_bytes = pf_ws_bytes;
  opts.cc_major = cli_in.cc_major;
  opts.cc_minor = cli_in.cc_minor;
  opts.explicit_kv_mode = rkv.mode;
  opts.kv_explicit = rkv.is_explicit;
  opts.allow_dflash2 = draft_allowed && (sel.mode == kern::Mode::Default || sel.lossless_preset) &&
                       !sel.require_batch_invariance && !sel.verify;
  opts.mistral5_mtp_active = m5_mtp_active;
  if (opts.allow_dflash2) {
    if (const auto d2_env = platform::env_utf8("VX_DFLASH2_MODEL");
        d2_env && !d2_env->empty() && spec::dflash2::checkpoint_has_dmtp_header(*d2_env)) {
      const std::filesystem::path model_dir =
          mf.shards().empty() ? std::filesystem::path() : mf.shards().front().path.parent_path();
      const bool is_fn = (mb.hp.n_layer == 48 && mb.hp.n_expert == 512 && mb.hp.n_vocab == 248320);
      const auto dr = spec::dflash2::resolve_dmtp_drafter(
          model_dir, mb.has_embedded_mtp, is_fn,
          cli_in.has_drafter_opt, cli_in.drafter_opt, cli_in.allow_auto_drafter);
      if (!dr.usable()) {
        opts.allow_dflash2 = false;
      } else {
        opts.mtp_drafter_kind = dr.kind;
        if (dr.kind == spec::dflash2::MtpDrafterKind::External) {
          opts.external_mtp_bytes = spec::dflash2::kExternalMtpBodyEstBytes;
        }
      }
    }
  }
  opts.allow_auto_vocab = cli_in.allow_auto_drafter;
  opts.has_explicit_main_head = cli_in.has_main_head_opt;
  opts.explicit_main_head = cli_in.main_head_opt;
  opts.has_explicit_draft_vocab = cli_in.has_draft_vocab_opt;
  if (cli_in.has_draft_vocab_opt) opts.explicit_draft_vocab.assign(cli_in.draft_vocab_opt);
  if (cli_in.mtp_resident_opt.has_value()) {
    const int64_t r64 = parse_strict_i64_cli(*cli_in.mtp_resident_opt, "--mtp-resident");
    if (r64 < static_cast<int64_t>(std::numeric_limits<int>::min()) ||
        r64 > static_cast<int64_t>(std::numeric_limits<int>::max())) {
      fail("--mtp-resident {}: out of range", std::string(*cli_in.mtp_resident_opt));
    }
    opts.has_explicit_mtp_resident = true;
    opts.explicit_mtp_resident = static_cast<int>(r64);
  }
  if (cli_in.mtp_rows_opt.has_value()) {
    const int64_t mr64 = parse_strict_i64_cli(*cli_in.mtp_rows_opt, "--mtp-rows");
    if (mr64 < 1 || mr64 > 65536) {
      fail("--mtp-rows {}: expected in [1, 65536]", std::string(*cli_in.mtp_rows_opt));
    }
    opts.explicit_mtp_rows = static_cast<int>(mr64);
  }
  opts.prefer_en_vocab = cli_in.prefer_en_vocab;
  opts.planned_stage_devs = cli_in.card_devs;
  return evaluate_model_vram_plan(mf, mb, sel, opts);
}

// Host-only, CUDA-independent Mistral 5 CLI/env option validator shared across `parse_mistral5_config`,
// `vx serve` startup, and `/v1/models/swap` Phase 2 pre-validation (returning HTTP 400 before tearing down
// an active runtime when inherited or requested options are unsupported on Mistral 5).
inline void validate_mistral5_cli_opts(const std::map<std::string, std::string>& opts,
                                       const kern::Selection& sel) {
  auto trim_sv = [](std::string_view raw) -> std::string_view {
    size_t b = 0, e = raw.size();
    while (b < e && std::isspace(static_cast<unsigned char>(raw[b]))) ++b;
    while (e > b && std::isspace(static_cast<unsigned char>(raw[e - 1]))) --e;
    return raw.substr(b, e - b);
  };
  auto to_lower_trim = [&](std::string_view raw) -> std::string {
    std::string s(trim_sv(raw));
    for (char& ch : s) ch = static_cast<char>(std::tolower(static_cast<unsigned char>(ch)));
    return s;
  };
  auto is_disabled_tok = [&](std::string_view raw) -> bool {
    const std::string l = to_lower_trim(raw);
    return l.empty() || l == "0" || l == "off" || l == "none" || l == "false";
  };
  auto find_opt = [&](const char* k) -> const std::string* {
    auto it = opts.find(k);
    return it == opts.end() ? nullptr : &it->second;
  };

  if (const auto* mm = find_opt("mmproj")) {
    if (!is_disabled_tok(*mm)) {
      fail("mistral5: --mmproj '{}' is not supported on mistral5 models (text-only architecture)", *mm);
    }
  } else if (const auto env_mm = platform::env_utf8("VX_MMPROJ"); env_mm && !is_disabled_tok(*env_mm)) {
    fail("mistral5: VX_MMPROJ='{}' is not supported on mistral5 models (text-only architecture)", *env_mm);
  }
  if (const auto* lr = find_opt("lora")) {
    if (!is_disabled_tok(*lr)) {
      fail("mistral5: --lora '{}' is not yet supported by the mistral5 backend", *lr);
    }
  }
  if (const auto* lg = find_opt("lang-guard")) {
    spec::LangGuardMode m = spec::LangGuardMode::Off;
    spec::LangGuardProfile p = spec::LangGuardProfile::KoEn;
    spec::parse_lang_guard_spec(trim_sv(*lg), {}, m, p);
    if (m != spec::LangGuardMode::Off) {
      fail("mistral5: --lang-guard '{}' is not yet supported by the mistral5 backend", *lg);
    }
  } else if (const auto env_lg = platform::env_utf8("VX_LANG_GUARD"); env_lg && !trim_sv(*env_lg).empty()) {
    spec::LangGuardMode m = spec::LangGuardMode::Off;
    spec::LangGuardProfile p = spec::LangGuardProfile::KoEn;
    spec::parse_lang_guard_spec(trim_sv(*env_lg), {}, m, p);
    if (m != spec::LangGuardMode::Off) {
      fail("mistral5: VX_LANG_GUARD='{}' is not yet supported by the mistral5 backend", *env_lg);
    }
  }
  if (const auto* lp = find_opt("lang-profile")) {
    if (!is_disabled_tok(*lp)) {
      fail("mistral5: --lang-profile '{}' is not yet supported by the mistral5 backend", *lp);
    }
  } else if (const auto env_lp = platform::env_utf8("VX_LANG_PROFILE"); env_lp && !is_disabled_tok(*env_lp)) {
    fail("mistral5: VX_LANG_PROFILE='{}' is not yet supported by the mistral5 backend", *env_lp);
  }
  if (const auto* bm = find_opt("ban-mask")) {
    if (!is_disabled_tok(*bm)) {
      fail("mistral5: --ban-mask '{}' is not yet supported by the mistral5 backend", *bm);
    }
  } else if (const auto env_bm = platform::env_utf8("VX_BAN_MASK"); env_bm && !is_disabled_tok(*env_bm)) {
    fail("mistral5: VX_BAN_MASK='{}' is not yet supported by the mistral5 backend", *env_bm);
  }
  if (const auto* kp = find_opt("ko-en-penalty")) {
    const spec::KoEnPenaltyConfig parsed = spec::parse_ko_en_penalty_opt(trim_sv(*kp), /*auto_default_on=*/false);
    if (parsed.enabled) {
      fail("mistral5: --ko-en-penalty '{}' is not yet supported by the mistral5 backend", *kp);
    }
  } else if (const auto env_kp = platform::env_utf8("VX_KO_EN_PENALTY"); env_kp && !trim_sv(*env_kp).empty()) {
    const spec::KoEnPenaltyConfig parsed = spec::parse_ko_en_penalty_opt(trim_sv(*env_kp), /*auto_default_on=*/false);
    if (parsed.enabled) {
      fail("mistral5: VX_KO_EN_PENALTY='{}' is not yet supported by the mistral5 backend", *env_kp);
    }
  }

  // Validate --draft / --draft-depth and --kv precision policy consistently with Mistral5Engine.
  if (const auto* dr = find_opt("draft")) (void)parse_cli_draft_nodes(*dr);
  else if (const auto* drd = find_opt("draft-depth")) (void)parse_cli_draft_nodes(*drd);

  std::optional<KvMode> cli_kv;
  bool cli_kv_was_set = false;
  if (const auto* kv = find_opt("kv")) {
    const std::string kv_low = to_lower_trim(*kv);
    if (!kv_low.empty() && kv_low != "auto") {
      cli_kv = parse_kv_mode(kv_low);
      if (!cli_kv.has_value()) {
        fail("mistral5: unknown --kv mode '{}' (supported: f16, k32, f32, k16v8, i8, k8v4, q4, auto)", *kv);
      }
      validate_arch_kv_mode(model::ArchKind::Mistral5, *cli_kv, "mistral5");
      cli_kv_was_set = true;
    }
  }
  const ResolvedCliKv rkv = resolve_cli_kv_policy(sel, cli_kv, cli_kv_was_set);
  validate_arch_kv_mode(model::ArchKind::Mistral5, rkv.mode, "mistral5");
}

}  // namespace vx::plan
