// vx-spec GPU commands (S2): drafter conversion, the S2 checks against the S1 path, acceptance / window measurements and
// the statistical distribution test on the real model. Built with CUDA only.
//   vx-spec convert --mtp DIR --model M.gguf --out F.vxd [--experts iq4_nl|q8_0] [--dense q8_0|bf16] [--head q4_k|none]
//   vx-spec check M.gguf --prompts F1,F2.. [--drafter F.vxd] [--gen N] [--p4-n2-only|--sampling-state-only] [engine options]
//                   --prefill-greedy-only --greedy-refs R1,R2..: S4 prefix + actual S1 greedy generation against reference tokens
//   vx-spec bench M.gguf --prompts F1,F2.. --drafter F.vxd [--policies chain3,tree16,tree16@8,...] [--gen N] [--batch] [--prune L]
//                   (policy@L = miss-aware pruning at lambda L MB per expected token; --dsampler 0|1|both, --grammar synthetic)
//                   natural EOS, serial greedy: --stop-ids ID,ID --no-s1 --prefill-route certain --no-prefill
//                   --tokens-out PREFIX writes prompt + generated IDs to PREFIX.<ordinal>.tok, including the first EOS.
//   vx-spec stat    M.gguf --prompt F --drafter F.vxd [--samples N] [--temp T] [--top-k K] [--policies P1,P2..]
//   vx-spec dsampler [--vocab V] [--rows N] [--walks N] [--reps N]   device sampler vs host code, kernel times
//   vx-spec dchi    M.gguf --prompt F --drafter F.vxd [--samples N]   chi-square distribution check through the device sampler
//   vx-spec tfkl M.gguf --prompts F1,F2.. teacher-forced KL of S2 chains against the T = 1 decode
//   vx-spec tfkl M.gguf --verify-gold --prompts F1,F2.. --kl-ref R1,R2.. --kl-dump F --gold-map F
//                   gold prefixes in actual verify windows, no off-path/task certification
// Prompt files hold token ids (as vx run). Engine options as vx run: --device, --max-requests, --max-context,
// --expert-vram-gb, --expert-ram-gb, --popularity, --load-cpus, --mode; S2: --max-rows, --max-save, --staging-slots,
// --mtp-norm joint|stream, --main-head (draft with the exact head), --draft-vocab FILE (65536 sorted global IDs).
#include <algorithm>
#include <cctype>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <format>
#include <functional>
#include <fstream>
#include <iterator>
#include <limits>
#include <map>
#include <numeric>
#include <string>
#include <vector>

#include "core/error.h"
#include "core/kv_mode.h"
#include "gguf/gguf.h"
#include "gpu/engine.h"
#include "kern/registry.h"
#include "model/qwen4exp.h"
#include "platform/platform.h"
#include "probe/probe.h"
#include "serve/selection_opts.h"
#include "spec/dflash2_bridge.h"
#include "spec/drafter_file.h"
#include "spec/dsampler_gpu.h"
#include "spec/lang_guard.h"
#include "spec/enumerate.h"
#include "spec/prose.h"
#include "spec/sampler.h"
#include "spec/spec_engine.h"
#include "spec/pipeline_caller.h"
#include "spec/prefill_bridge.h"
#include "multi/multi_engine.h"
#include "multi/split_plan.h"
#include "offload/ssd_regime.h"
#include "quant/nvfp4.h"
#include "spec/adaptive_relax.h"
#include "spec/tree.h"
#include "spec/gold_verify_input.h"

#include <ctime>
#include <filesystem>
#include <sstream>
#if defined(_WIN32)
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#elif defined(__linux__)
#include <pthread.h>
#include <sched.h>
#endif

namespace vx::offload {
void reset_process_state();  // offload/moe_stage.h (that header carries CUDA-side macros): S3's state between engines
}

namespace vx::spec {
void apply_spec_flag_token(const std::vector<std::string>& args, size_t& i,
                           std::map<std::string, std::string>& opt, const std::string& ctx_prefix);
namespace {

using Opt = std::map<std::string, std::string>;
std::string get(const Opt& o, const std::string& k, const std::string& d = "") {
  const auto it = o.find(k);
  return it == o.end() ? d : it->second;
}
bool has(const Opt& o, const std::string& k) { return o.count(k) > 0; }
bool is_no_relax(const Opt& o) {
  if (has(o, "no-relax=0")) return false;
  if (has(o, "no-relax=1")) return true;
  return get(o, "no-relax", "0") != "0";
}
std::filesystem::path executable_dir() {
#if defined(_WIN32)
  std::wstring buf(MAX_PATH, L'\0');
  for (;;) {
    const DWORD n = GetModuleFileNameW(nullptr, buf.data(), static_cast<DWORD>(buf.size()));
    if (n == 0) return {};
    if (n < buf.size() - 1) {
      buf.resize(n);
      return std::filesystem::path(buf).parent_path();
    }
    buf.resize(buf.size() * 2);
  }
#elif defined(__linux__)
  std::error_code ec;
  const std::filesystem::path p = std::filesystem::read_symlink("/proc/self/exe", ec);
  return ec ? std::filesystem::path{} : p.parent_path();
#else
  return {};
#endif
}
std::vector<std::string> split(const std::string& s, char c) {
  std::vector<std::string> out;
  size_t p = 0;
  while (p <= s.size()) {
    size_t q = s.find(c, p);
    if (q == std::string::npos) q = s.size();
    if (q > p) out.push_back(s.substr(p, q - p));
    p = q + 1;
  }
  return out;
}
int parse_strict_int(const std::string& s, const char* name) {
  if (s.empty()) fail("{}: expected integer, got empty value", name);
  size_t pos = 0;
  int v = 0;
  try {
    v = std::stoi(s, &pos);
  } catch (const std::exception&) {
    fail("{}: invalid integer '{}'", name, s);
  }
  if (pos != s.size()) fail("{}: invalid integer '{}'", name, s);
  return v;
}
int64_t parse_strict_i64(const std::string& s, const char* name) {
  if (s.empty()) fail("{}: expected integer, got empty value", name);
  size_t pos = 0;
  long long v = 0;
  try {
    v = std::stoll(s, &pos);
  } catch (const std::exception&) {
    fail("{}: invalid integer '{}'", name, s);
  }
  if (pos != s.size()) fail("{}: invalid integer '{}'", name, s);
  return static_cast<int64_t>(v);
}
uint64_t parse_strict_u64(const std::string& s, const char* name) {
  size_t b = 0, e = s.size();
  while (b < e && std::isspace(static_cast<unsigned char>(s[b]))) ++b;
  while (e > b && std::isspace(static_cast<unsigned char>(s[e - 1]))) --e;
  const std::string t = s.substr(b, e - b);
  if (t.empty() || t[0] == '-') fail("{}: invalid unsigned integer '{}'", name, s);
  size_t pos = 0;
  unsigned long long v = 0;
  try {
    v = std::stoull(t, &pos);
  } catch (const std::exception&) {
    fail("{}: invalid unsigned integer '{}'", name, s);
  }
  if (pos != t.size()) fail("{}: invalid unsigned integer '{}'", name, s);
  return static_cast<uint64_t>(v);
}
double parse_strict_double(const std::string& s, const char* name) {
  if (s.empty()) fail("{}: expected number, got empty value", name);
  size_t pos = 0;
  double v = 0.0;
  try {
    v = std::stod(s, &pos);
  } catch (const std::exception&) {
    fail("{}: invalid number '{}'", name, s);
  }
  if (pos != s.size() || !std::isfinite(v)) fail("{}: invalid or non-finite number '{}'", name, s);
  return v;
}
float parse_strict_float(const std::string& s, const char* name) {
  const double v = parse_strict_double(s, name);
  if (std::fabs(v) > static_cast<double>(std::numeric_limits<float>::max()))
    fail("{}: value '{}' overflows float", name, s);
  return static_cast<float>(v);
}
int checked_ctx_default(size_t longest, int gen) {
  if (gen < 0) fail("--gen {}: expected >= 0", gen);
  const uint64_t need = static_cast<uint64_t>(longest) + static_cast<uint64_t>(gen) + 96ull;
  if (need > static_cast<uint64_t>(std::numeric_limits<int>::max()))
    fail("context length overflow (prompt {} + gen {} + 96)", longest, gen);
  return static_cast<int>(need);
}
void parse_validated_sampler_opts(const Opt& o, SamplerConfig& scfg,
                                  const char* dflt_temp, const char* dflt_topk,
                                  const char* rep_key, bool with_presence) {
  scfg.temperature = parse_strict_float(get(o, "temp", dflt_temp), "--temp");
  if (scfg.temperature < 0.f || scfg.temperature > 100.f)
    fail("--temp {}: expected value in [0, 100]", scfg.temperature);
  scfg.top_k = parse_strict_int(get(o, "top-k", dflt_topk), "--top-k");
  if (scfg.top_k < 0) fail("--top-k {}: expected >= 0", scfg.top_k);
  scfg.top_p = parse_strict_float(get(o, "top-p", "1"), "--top-p");
  if (scfg.top_p <= 0.f || scfg.top_p > 1.f) fail("--top-p {}: expected value in (0, 1]", scfg.top_p);
  scfg.min_p = parse_strict_float(get(o, "min-p", "0"), "--min-p");
  if (scfg.min_p < 0.f || scfg.min_p > 1.f) fail("--min-p {}: expected value in [0, 1]", scfg.min_p);
  scfg.repeat_penalty = parse_strict_float(get(o, rep_key, "1"), rep_key);
  if (scfg.repeat_penalty <= 0.f || scfg.repeat_penalty > 100.f)
    fail("--{} {}: expected value in (0, 100]", rep_key, scfg.repeat_penalty);
  if (with_presence) {
    scfg.presence_penalty = parse_strict_float(get(o, "presence-penalty", "0"), "--presence-penalty");
    if (scfg.presence_penalty < -10.f || scfg.presence_penalty > 10.f)
      fail("--presence-penalty {}: expected value in [-10, 10]", scfg.presence_penalty);
  }
}
std::vector<int32_t> read_ids(const std::string& path) {
  std::ifstream f(path);
  if (!f) fail("cannot read {}", path);
  std::string s((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
  if (f.bad()) fail("failed reading {}", path);
  std::vector<int32_t> ids;
  std::string cur;
  auto push_cur = [&] {
    if (cur.empty()) return;
    if (cur == "-") fail("invalid token id '-' in {}", path);
    ids.push_back(parse_strict_int(cur, path.c_str()));
    cur.clear();
  };
  for (char ch : s) {
    if ((ch >= '0' && ch <= '9') || (ch == '-' && cur.empty())) cur += ch;
    else push_cur();
  }
  push_cur();
  return ids;
}
std::string base_name(const std::string& p) {
  const size_t s = p.find_last_of("/\\");
  std::string b = s == std::string::npos ? p : p.substr(s + 1);
  const size_t d = b.find('.');
  return d == std::string::npos ? b : b.substr(0, d);
}
double now() { return static_cast<double>(platform::now_ns()) * 1e-9; }
int32_t argmax_of(const std::vector<float>& z) {
  if (z.empty()) fail("spec: argmax_of called on empty logits");
  int32_t b = -1;
  for (size_t i = 0; i < z.size(); ++i)
    if (std::isfinite(z[i]) && (b < 0 || z[i] > z[static_cast<size_t>(b)])) b = static_cast<int32_t>(i);
  if (b < 0) fail_request(-1, "sampler: every token is masked");
  return b;
}

struct Setup {
  gpu::Config cfg;
  SpecConfig sc;
  LangGuardMode lg_mode = LangGuardMode::Off;
  LangGuardProfile lg_profile = LangGuardProfile::KoEn;
  LangGuardMask lg_mask;
};

void init_lang_guard(const gguf::ModelFiles& mf, int vocab_size, const Opt& o, Setup& s) {
  std::string lg_str = has(o, "lang-guard") ? get(o, "lang-guard") : "";
  if (lg_str.empty()) {
    if (const char* elg = std::getenv("VX_LANG_GUARD"); elg && *elg) lg_str = elg;
    else lg_str = "off";
  }
  std::string lp_str = has(o, "lang-profile") ? get(o, "lang-profile") : "";
  if (lp_str.empty()) {
    if (const char* elp = std::getenv("VX_LANG_PROFILE"); elp && *elp) lp_str = elp;
  }
  parse_lang_guard_spec(lg_str, lp_str, s.lg_mode, s.lg_profile);
  s.sc.dflash2_plan.prefer_en_vocab =
      (s.lg_profile == LangGuardProfile::En || s.lg_profile == LangGuardProfile::Latin);
  if (s.lg_mode == LangGuardMode::Off) return;
  std::string bm_path = has(o, "ban-mask") ? get(o, "ban-mask") : "";
  if (bm_path.empty()) {
    if (const auto ebm = platform::env_utf8("VX_BAN_MASK"); ebm && !ebm->empty()) bm_path = *ebm;
  }
  if (!bm_path.empty()) {
    s.lg_mask = load_lang_guard_mask_file(platform::utf8_path(bm_path), vocab_size, s.lg_profile);
    if (!populate_lang_guard_aux_from_gguf(s.lg_mask, mf, vocab_size, s.lg_profile)) {
      std::fprintf(stderr,
                   "vx-spec: note: GGUF lacks tokenizer.ggml.tokens; --ban-mask auto mode uses raw ban bits without role/punct/hangul heuristics\n");
    }
  } else {
    s.lg_mask = build_lang_guard_mask_from_gguf(mf, vocab_size, s.lg_profile);
  }
  s.sc.lang_guard_ban_bits = s.lg_mask.ban_bits;
  std::printf("lang-guard: %s profile=%s (%d/%d banned tokens, source=%s)\n",
              lang_guard_mode_name(s.lg_mode), lang_guard_profile_name(s.lg_profile),
              s.lg_mask.n_banned, s.lg_mask.vocab,
              bm_path.empty() ? "gguf-tokenizer" : bm_path.c_str());
}

// A stand-in grammar for timing the masked sampler path (the grammar engine is S6): in state s (the last token + 1)
// it forbids about one token in eight by a hash of (s, token), so every state has its own mask.
class SyntheticGrammar final : public Grammar {
 public:
  explicit SyntheticGrammar(int32_t v) : v_(v) {}
  uint64_t start() const override { return 0; }
  void allowed(uint64_t state, std::vector<uint8_t>& ok) const override {
    ok.assign(static_cast<size_t>(v_), 1);
    for (int32_t t = 0; t < v_; ++t) {
      uint64_t h = (state * 0x9E3779B97F4A7C15ull) ^ (static_cast<uint64_t>(t) * 0xBF58476D1CE4E5B9ull);
      h ^= h >> 29;
      if ((h & 7u) == 0) ok[static_cast<size_t>(t)] = 0;
    }
  }
  uint64_t advance(uint64_t, int32_t token) const override { return static_cast<uint64_t>(token) + 1; }

 private:
  int32_t v_;
};
// VX_L3_GPU_RELAX=1|2 puts the relax runs
// on the device sampler with the argv unchanged (--stop-ids keeps --dsampler 0): 1 = the walk (default),
// 2 = the full device-sampler walk; 0 = host walk
static int l3_relax_mode() {
  static const int m = [] { const char* s = std::getenv("VX_L3_GPU_RELAX"); return (s && *s) ? std::atoi(s) : 1; }();
  return m;
}
TreePolicy parse_policy(const std::string& s);

struct SpecRelaxResolved {
  float relax_r = 0.f;
  float relax_r_prose = -1.f;
  bool explicit_relax = false;
  bool explicit_relax_prose = false;
  bool relax_domain = false;
};
SpecRelaxResolved resolve_spec_relax_opts(const Opt& o, bool exact_or_repro, bool no_relax,
                                          bool dis_relax_raw, bool opt_in_relax,
                                          bool env_dr_off, bool dflt_relax_on, const char* ctx) {
  SpecRelaxResolved out;
  const bool relax_is_auto = has(o, "relax") && get(o, "relax") == "auto";
  double raw_rr = 0.0;
  double raw_rp = -1.0;
  if (has(o, "relax")) {
    raw_rr = relax_is_auto ? 0.30 : parse_strict_double(get(o, "relax"), "--relax");
    if (raw_rr < 0.0 || raw_rr > 1.0) fail("{}--relax {}: expected value in [0, 1]", ctx, raw_rr);
  }
  if (has(o, "relax-prose")) {
    raw_rp = parse_strict_double(get(o, "relax-prose"), "--relax-prose");
    if (raw_rp < -1.0 || raw_rp > 1.0) fail("{}--relax-prose {}: expected value in [-1, 1]", ctx, raw_rp);
  }
  out.explicit_relax = has(o, "relax") && (relax_is_auto || raw_rr > 0.0);
  out.explicit_relax_prose = has(o, "relax-prose") && raw_rp > 0.0;
  if (no_relax && (out.explicit_relax || out.explicit_relax_prose || opt_in_relax)) {
    fail("{}--no-relax cannot be combined with --relax / --relax-prose / --opt-in relax", ctx);
  }
  if (dis_relax_raw && (out.explicit_relax || out.explicit_relax_prose)) {
    fail("{}--disable relax cannot be combined with --relax / --relax-prose", ctx);
  }
  if (out.explicit_relax || out.explicit_relax_prose || opt_in_relax) {
    if (exact_or_repro) {
      fail("{}relaxed acceptance (--relax / --opt-in relax) is lossy and cannot be used in exact or reproducible mode", ctx);
    }
  }
  if (has(o, "relax") && !relax_is_auto && !opt_in_relax && raw_rr > 0.0 && static_cast<float>(raw_rr) < 0.30f) {
    fail("{}--relax below 0.30 requires --opt-in relax", ctx);
  }
  if (has(o, "relax-prose") && !opt_in_relax && raw_rp > 0.0 && static_cast<float>(raw_rp) < 0.10f) {
    fail("{}--relax-prose below 0.10 requires --opt-in relax", ctx);
  }
  const double rr = no_relax ? 0.0 : (has(o, "relax") ? raw_rr : (dflt_relax_on ? 0.30 : 0.0));
  const double rp = no_relax ? -1.0 : (has(o, "relax-prose") ? raw_rp : ((rr > 0.0 && !env_dr_off) ? 0.10 : -1.0));
  out.relax_r = static_cast<float>(rr);
  out.relax_r_prose = static_cast<float>(rp);
  out.relax_domain = !no_relax && (rr > 0.0 || rp > 0.0) && (relax_is_auto || (!has(o, "relax") && dflt_relax_on));
  return out;
}

Setup setup(const Opt& o, size_t longest, int gen, int n_prompts) {
  Setup s;
  gpu::Config& c = s.cfg;
  c.device = parse_strict_int(get(o, "device", "0"), "--device");
  if (c.device < 0 || c.device > 1024) fail("--device {}: expected value in [0, 1024]", c.device);
  const std::string m_init = kern::resolve_mode_string(
      has(o, "mode") ? std::optional<std::string>(get(o, "mode")) : std::nullopt, "default");
  const kern::ModePreset mp_init = kern::parse_mode_preset(m_init, "--mode");
  const bool fast_no_s1 = has(o, "no-s1") && mp_init.mode == kern::Mode::Default && get(o, "verify", "0") == "0" && !has(o, "batch");
  bool fast_single_chain = fast_no_s1;
  if (fast_single_chain) {
    for (const auto& pn : split(get(o, "policies", "auto"), ',')) {
      const size_t at = pn.find('@');
      const std::string base = pn.substr(0, at);
      if (base == "auto") continue;
      const TreePolicy tp = parse_policy(base);
      if (!tp.chain() || tp.max_nodes > 3 || tp.max_depth > 3) {
        fast_single_chain = false;
        break;
      }
    }
  }
  c.max_requests = parse_strict_int(
      get(o, "max-requests", std::to_string(has(o, "batch") ? std::max(4, 2 * n_prompts + 2) : (fast_single_chain ? 1 : 4))),
      "--max-requests");
  if (c.max_requests < 1 || c.max_requests > 4096) fail("--max-requests {}: expected value in [1, 4096]", c.max_requests);
  const int dflt_ctx = checked_ctx_default(longest, gen);
  c.max_context = parse_strict_int(get(o, "max-context", std::to_string(dflt_ctx)), "--max-context");
  if (c.max_context < 2) fail("--max-context {}: expected >= 2", c.max_context);
  // the engine's largest window (S1 R1: 1, 2, 4, 8, then multiples of 8 up to 40); with S3's stage on it is also S2's
  // window limit (the stage's cell tables), so tree policies above 7 nodes need --engine-rows 16 / 24 / 32 / 40
  c.max_rows = parse_strict_int(get(o, "engine-rows", fast_single_chain ? "4" : "8"), "--engine-rows");
  if (c.max_rows < 1 || c.max_rows > 4096) fail("--engine-rows {}: expected value in [1, 4096]", c.max_rows);
  const std::string dflt_pf_route = (fast_no_s1 && longest <= 128 && !has(o, "prefill") && !has(o, "prefill-ws-mb")) ? "certain" : "existing";
  c.prefill_allowed = !has(o, "no-prefill") && (get(o, "prefill-route", dflt_pf_route) != "certain" || has(o, "prefill") || has(o, "prefill-ws-mb"));
  c.expert_vram_gb = parse_strict_double(get(o, "expert-vram-gb", "-1"), "--expert-vram-gb");
  if (c.expert_vram_gb != -1.0 && (c.expert_vram_gb < 0.0 || c.expert_vram_gb > 1e6))
    fail("--expert-vram-gb {}: expected -1 or value in [0, 1e6]", c.expert_vram_gb);
  c.expert_ram_gb = parse_strict_double(get(o, "expert-ram-gb", "-1"), "--expert-ram-gb");
  if (c.expert_ram_gb != -1.0 && (c.expert_ram_gb < 0.0 || c.expert_ram_gb > 1e6))
    fail("--expert-ram-gb {}: expected -1 or value in [0, 1e6]", c.expert_ram_gb);
  c.vram_margin_gb = parse_strict_double(get(o, "vram-margin-gb", "0.5"), "--vram-margin-gb");
  if (c.vram_margin_gb < 0.0 || c.vram_margin_gb > 1e6)
    fail("--vram-margin-gb {}: expected value in [0, 1e6]", c.vram_margin_gb);
  if (has(o, "ple-map")) { c.ple_direct = false; c.ple_direct_mode = 0; }
  else if (has(o, "ple-direct")) {
    c.ple_direct_mode = get(o, "ple-direct", "1") != "0" ? 1 : 0;
    c.ple_direct = c.ple_direct_mode != 0;
  }
  c.ple_cache_explicit = has(o, "ple-cache-gb");
  c.ple_cache_gb = parse_strict_double(get(o, "ple-cache-gb", "0.5"), "--ple-cache-gb");
  if (c.ple_cache_gb < 0.0 || c.ple_cache_gb > 1e6)
    fail("--ple-cache-gb {}: expected value in [0, 1e6]", c.ple_cache_gb);
  c.ple_io_threads = parse_strict_int(get(o, "ple-qd", "16"), "--ple-qd");  // PLE SSD queue depth (PleTier takes at least 16)
  if (c.ple_io_threads < 1 || c.ple_io_threads > 4096) fail("--ple-qd {}: expected value in [1, 4096]", c.ple_io_threads);
  c.allow_hdd = has(o, "allow-hdd") && get(o, "allow-hdd", "1") != "0";
  c.popularity = get(o, "popularity");
  c.pull_ctas = parse_strict_int(get(o, "pull-ctas", "0"), "--pull-ctas");
  if (c.pull_ctas < 0 || c.pull_ctas > 4096) fail("--pull-ctas {}: expected value in [0, 4096]", c.pull_ctas);
  c.load_threads_explicit = has(o, "load-threads");
  c.load_threads = parse_strict_int(get(o, "load-threads", "16"), "--load-threads");
  if (c.load_threads < 1 || c.load_threads > 1024) fail("--load-threads {}: expected value in [1, 1024]", c.load_threads);
  if (has(o, "load-cpus")) {
    constexpr int kMaxCpuId = 65535;
    constexpr size_t kMaxCpuCount = 4096;
    auto parse_cpu_id = [](const std::string& tok) {
      size_t pos = 0;
      int v = 0;
      try {
        v = std::stoi(tok, &pos);
      } catch (const std::exception&) {
        fail("--load-cpus: invalid integer '{}'", tok);
      }
      if (pos != tok.size() || v < 0 || v > kMaxCpuId) fail("--load-cpus: invalid cpu id '{}'", tok);
      return v;
    };
    for (const auto& part : split(get(o, "load-cpus"), ',')) {
      if (part.empty()) continue;
      const size_t d = part.find('-');
      if (d == std::string::npos) {
        if (c.load_cpus.size() >= kMaxCpuCount) fail("--load-cpus: exceeds maximum count ({})", kMaxCpuCount);
        c.load_cpus.push_back(parse_cpu_id(part));
      } else {
        if (part.find('-', d + 1) != std::string::npos) fail("--load-cpus: invalid cpu range '{}'", part);
        const int lo = parse_cpu_id(part.substr(0, d));
        const int hi = parse_cpu_id(part.substr(d + 1));
        if (hi < lo) fail("--load-cpus: invalid cpu range '{}'", part);
        const size_t span = static_cast<size_t>(hi - lo) + 1u;
        if (span > kMaxCpuCount || c.load_cpus.size() > kMaxCpuCount - span)
          fail("--load-cpus: exceeds maximum count ({})", kMaxCpuCount);
        for (int i = lo; i <= hi; ++i) c.load_cpus.push_back(i);
      }
    }
  }
  const std::string m = m_init;
  const kern::ModePreset mp = mp_init;
  kern::validate_selection_csv(get(o, "opt-in", ""), has(o, "opt-in"), get(o, "disable", ""), has(o, "disable"));
  c.sel.mode = mp.mode;
  c.sel.fast_preset = mp.fast_preset;
  c.sel.lossless_preset = mp.lossless_alias;
  // reference-check selection by default when S1 check runs (Unverified and Pending entries may run);
  // in Default-mode pure benchmark runs (--no-s1), default to --verify 0 so verified default kernels, fast_dflt,
  // and S3 auto_policy=1 match vx serve / vx bench unless --verify 1 is explicitly passed.
  c.sel.verify = get(o, "verify",
                     (has(o, "no-s1") && (c.sel.mode == kern::Mode::Default || c.sel.lossless_preset)) ? "0" : "1") != "0";
  if (has(o, "opt-in")) c.sel.opt_in = kern::split_selection_csv(get(o, "opt-in"), "--opt-in");  // lossy features asked for by name (e.g. kv_int8)
  if (has(o, "kv")) {
    const std::string kv = get(o, "kv");
    const auto km = parse_kv_mode(kv);
    if (!km && kv != "auto") fail("unknown --kv mode '{}': expected f16, k32, f32, or i8", kv);
    c.kv_mode = km;
  }
  // the S2 tree kernels reproduce the S1 kernels' bits, so the S1 families are the baseline: other families of the
  // same (op, format) are left out (one bit class per mode)
  // hc3 2-limb is enabled by default in Default mode and needs the dense2 gate_up entries, so
  // Default mode leaves nothing out by default ("none"); reproducible / exact keep the S1 families
  c.sel.disable = kern::split_selection_csv(
      get(o, "disable", (c.sel.mode == kern::Mode::Default || c.sel.lossless_preset) ? "none" : "*/dense2"),
      "--disable");
  // S3's stage off by default when S1 check runs; in pure --no-s1 Default-mode runs, enable all tracks ("none") by default
  const std::string dflt_track_off = (has(o, "no-s1") && c.sel.mode == kern::Mode::Default && !c.sel.verify) ? "none" : "s3";
  if (get(o, "track-off", dflt_track_off) != "none") c.tracks_off = split(get(o, "track-off", dflt_track_off), ',');
  // --track-opt NAME:k=v;k=v (as vx run): e.g. s3:cpus=2-7 keeps S3's CPU lane on the cores this run was given
  if (has(o, "track-opt")) {
    const std::string t = get(o, "track-opt");
    const size_t q = t.find(':');
    if (q == std::string::npos) fail("--track-opt NAME:key=value;...");
    c.track_opts[t.substr(0, q)] = t.substr(q + 1);
  }
  {
    probe::Result inv_pr;
    probe::Options inv_po;
    inv_po.measure_memory = false;
    inv_po.measure_links = false;
    probe::probe_gpus(inv_pr, inv_po);
    std::string card_uuid, card_pci_bus_id;
    for (const auto& g : inv_pr.gpus)
      if (g.index == c.device) {
        c.card.name = g.name;
        c.card.vram = g.vram_total;
        c.card.cc_major = g.cc_major;
        c.card.cc_minor = g.cc_minor;
        c.card.set_pcie_link(g.pcie_gen, g.pcie_width, g.pcie_gen_max, g.pcie_width_max, false);
        c.card.app_clock_mhz = g.sm_clock_cur_mhz > 0 ? g.sm_clock_cur_mhz : g.sm_clock_max_mhz;
        c.card_integrated = g.integrated;
        card_uuid = g.uuid;
        card_pci_bus_id = g.pci_bus_id;
      }
    probe::Options po;
    po.measure_memory = true;
    po.measure_links = true;
    po.devices = {c.device};
    const probe::Result pr = probe::load_or_run_cached(po, &probe::probe_gpus);
    for (const auto& mbw : pr.membw) {
      if (mbw.node < 0 && mbw.read_gbs > c.cached_cpu_bw_gbs) c.cached_cpu_bw_gbs = mbw.read_gbs;
    }
    if (c.cached_cpu_bw_gbs <= 0.0) {
      for (const auto& mbw : pr.membw) c.cached_cpu_bw_gbs = std::max(c.cached_cpu_bw_gbs, mbw.read_gbs);
    }
    int matched_gpu_idx = -1;
    for (const auto& g : pr.gpus) {
      if ((!card_uuid.empty() && g.uuid == card_uuid) ||
          (card_uuid.empty() && !card_pci_bus_id.empty() && g.pci_bus_id == card_pci_bus_id) ||
          (card_uuid.empty() && card_pci_bus_id.empty() && g.index == c.device)) {
        matched_gpu_idx = g.index;
        if (c.card.name.empty()) c.card.name = g.name;
        if (c.card.vram == 0) c.card.vram = g.vram_total;
        if (c.card.cc_major == 0) { c.card.cc_major = g.cc_major; c.card.cc_minor = g.cc_minor; }
        const bool link_meas = std::any_of(pr.links.begin(), pr.links.end(),
                                           [&](const probe::LinkMeasure& l) { return l.gpu == g.index && l.h2d_gbs > 0.0; });
        c.card.set_pcie_link(g.pcie_gen, g.pcie_width, g.pcie_gen_max, g.pcie_width_max, link_meas);
        if (c.card.app_clock_mhz <= 0)
          c.card.app_clock_mhz = g.sm_clock_cur_mhz > 0 ? g.sm_clock_cur_mhz : g.sm_clock_max_mhz;
        if (!c.card_integrated && g.integrated) c.card_integrated = true;
        break;
      }
    }
    if (matched_gpu_idx >= 0) {
      for (const auto& l : pr.links) {
        if (l.gpu == matched_gpu_idx) {
          if (l.h2d_gbs > 0.0) c.cached_h2d_gbs = l.h2d_gbs;
          if (l.d2h_gbs > 0.0) c.cached_d2h_gbs = l.d2h_gbs;
          if (l.hbm_gbs > 0.0) {
            c.cached_hbm_gbs = l.hbm_gbs;
            c.card.hbm_gbs = l.hbm_gbs;
          }
          break;
        }
      }
    }
    const uint64_t sim_b = gpu::sim_vram_bytes_for_device(c.device, c.card.vram);
    if (sim_b > 0 && sim_b != c.card.vram) {
      c.card.vram = sim_b;
      c.sim_vram_applied = true;
    }
  }
  const bool low_vram_card = !has(o, "stages") && c.card.vram > 0 && c.card.vram <= 13'500'000'000ull;
  if (low_vram_card && !has(o, "batch") && c.max_context <= 4096) c.max_requests = 1;
  if (low_vram_card && !has(o, "prefill") && !has(o, "prefill-ws-mb") && c.max_context <= 2048 && !has(o, "batch"))
    c.prefill_allowed = false;
  SpecConfig& sc = s.sc;
  sc.auto_max_rows = !has(o, "rows") && !has(o, "max-rows");
  sc.max_rows = parse_strict_int(get(o, "max-rows", fast_single_chain ? "4" : (low_vram_card ? "8" : "40")), "--max-rows");
  if (sc.max_rows < 1 || sc.max_rows > 4096) fail("--max-rows {}: expected value in [1, 4096]", sc.max_rows);
  sc.max_req = parse_strict_int(
      get(o, "max-req", std::to_string(has(o, "batch") ? std::max(2, n_prompts) : ((fast_single_chain || low_vram_card) ? 1 : 2))),
      "--max-req");
  if (sc.max_req < 1 || sc.max_req > 4096) fail("--max-req {}: expected value in [1, 4096]", sc.max_req);
  sc.max_save = parse_strict_int(get(o, "max-save", fast_single_chain ? "1" : "24"), "--max-save");
  if (sc.max_save < 0 || sc.max_save > 4096) fail("--max-save {}: expected value in [0, 4096]", sc.max_save);
  const int req_staging = has(o, "s3-staging") ? parse_strict_int(get(o, "s3-staging"), "--s3-staging")
                        : has(o, "staging-slots") ? parse_strict_int(get(o, "staging-slots"), "--staging-slots") : 0;
  if (req_staging < 0 || req_staging > 4096) fail("--staging-slots {}: expected value in [0, 4096]", req_staging);
  sc.staging_slots = req_staging > 0 ? req_staging : (fast_single_chain ? 1 : std::max(96, std::min(512, c.max_rows * 10)));
  if (has(o, "batch-adapt")) {
    sc.batch_adapt = parse_strict_int(get(o, "batch-adapt"), "--batch-adapt");
    if (sc.batch_adapt < 0 || sc.batch_adapt > 1024) fail("--batch-adapt {}: expected value in [0, 1024]", sc.batch_adapt);
  }
  if (has(o, "fuse-chain")) {
    const std::string fcs = get(o, "fuse-chain");
    const int v = (fcs == "all") ? 15 : parse_strict_int(fcs, "--fuse-chain");
    if (v < 0 || v > 255) fail("--fuse-chain {}: expected 'all' or value in [0, 255]", fcs);
    sc.fuse_chain = v | 0x100;
  } else if (const char* env_fc = std::getenv("VX_FUSE_CHAIN"); env_fc && *env_fc) {
    const int v = (std::string(env_fc) == "all") ? 15 : std::atoi(env_fc);
    sc.fuse_chain = std::max(0, std::min(255, v)) | 0x100;
  }
  sc.drafter = get(o, "drafter");
  sc.draft_vocab = get(o, "draft-vocab");
  sc.mtp_joint_norm = get(o, "mtp-norm", "joint") != "stream";
  sc.draft_with_main_head = has(o, "main-head");
  sc.mtp_max_rows = parse_strict_int(get(o, "mtp-rows", fast_single_chain ? "4" : (low_vram_card ? "8" : "32")), "--mtp-rows");
  if (sc.mtp_max_rows < 1 || sc.mtp_max_rows > 4096) fail("--mtp-rows {}: expected value in [1, 4096]", sc.mtp_max_rows);
  sc.draft_topk = parse_strict_int(get(o, "draft-topk", "10"), "--draft-topk");
  if (sc.draft_topk < 1 || sc.draft_topk > 4096) fail("--draft-topk {}: expected value in [1, 4096]", sc.draft_topk);
  sc.prune_lambda_mb = parse_strict_double(get(o, "prune", "8"), "--prune");
  if (sc.prune_lambda_mb < 0.0 || sc.prune_lambda_mb > 1e9) fail("--prune {}: expected value in [0, 1e9]", sc.prune_lambda_mb);
  const bool fast_dflt = c.sel.mode == kern::Mode::Default && !c.sel.verify;
  const bool s3_repro_opt = c.track_opts.count("s3") && c.track_opts.at("s3").find("repro=1") != std::string::npos;
  const bool repro_flag = has(o, "reproducible") && get(o, "reproducible", "1") != "0";
  if (s3_repro_opt || repro_flag) c.sel.require_batch_invariance = true;
  const bool exact_or_repro = c.sel.mode != kern::Mode::Default || c.sel.require_batch_invariance;
  const bool d2_mode_ok = (c.sel.mode == kern::Mode::Default || c.sel.lossless_preset) && !c.sel.require_batch_invariance;
  sc.allow_dflash2 = dflash2::enabled() && !has(o, "no-drafter") && get(o, "policies", "") != "none" &&
                     d2_mode_ok && !c.sel.verify;
  const bool no_relax = is_no_relax(o);
  if (no_relax && std::find(c.sel.disable.begin(), c.sel.disable.end(), "relax") == c.sel.disable.end()) {
    if (c.sel.disable.size() == 1 && c.sel.disable[0] == "none") c.sel.disable[0] = "relax";
    else c.sel.disable.push_back("relax");
  }
  serve::apply_cli_selection_overrides(o, c.sel);
  kern::apply_mode_preset(c.sel, mp);
  const bool dis_relax_raw = c.sel.has_disable("relax");
  const bool opt_in_relax = c.sel.has_opt_in("relax") && !dis_relax_raw;
  const char* env_dr0 = std::getenv("VX_DEFAULT_RELAX");
  const bool env_dr0_set = (env_dr0 != nullptr && *env_dr0 != '\0');
  const bool env_dr0_on = env_dr0_set && std::strtod(env_dr0, nullptr) > 0.0;
  const bool env_dr0_off = env_dr0_set && std::strtod(env_dr0, nullptr) <= 0.0;
  SamplerConfig probe_scfg;
  parse_validated_sampler_opts(o, probe_scfg, "0", "0", "rep", false);
  const bool dis_relax = dis_relax_raw || no_relax;
  const bool dflt_relax_on = !exact_or_repro && !dis_relax && !no_relax && !env_dr0_off &&
                             (c.sel.fast_preset || env_dr0_on) &&
                             probe_scfg.temperature == 0.f && probe_scfg.top_k == 0 &&
                             probe_scfg.top_p >= 1.f && probe_scfg.min_p <= 0.f &&
                             probe_scfg.repeat_penalty == 1.f && !has(o, "grammar") &&
                             get(o, "policies", "auto").find("sampled") == std::string::npos;
  const SpecRelaxResolved rx =
      resolve_spec_relax_opts(o, exact_or_repro, no_relax, dis_relax_raw, opt_in_relax, env_dr0_off, dflt_relax_on, "");
  kern::validate_selection_options(c.sel);
  {
    kern::Selection gate_sel = c.sel;
    if (exact_or_repro && gate_sel.mode == kern::Mode::Default) gate_sel.require_batch_invariance = true;
    const bool s4_pf_allowed = c.prefill_allowed &&
                               std::find(c.tracks_off.begin(), c.tracks_off.end(), "s4") == c.tracks_off.end();
    kern::validate_lossy_env_gates(gate_sel, s4_pf_allowed);
  }
  sc.device_sampler = get(o, "dsampler", "1") != "0" ||  // Async lanes: a relax run's device sampler (tables in mapped host memory)
                      (l3_relax_mode() > 0 && !no_relax && (rx.relax_r > 0.f || rx.explicit_relax_prose));
  sc.tree_attn_serial = get(o, "tree-attn", "auto") == "serial";
  sc.gdn_fork = parse_strict_int(get(o, "gdn-fork", "15"), "--gdn-fork");  // R-bucket mask; 0 = the serial GDN inputs
  if (sc.gdn_fork < 0 || sc.gdn_fork > 255) fail("--gdn-fork {}: expected value in [0, 255]", sc.gdn_fork);
  sc.qsa_fork = parse_strict_int(get(o, "qsa-fork", "15"), "--qsa-fork");  // R-bucket mask; 0 = the serial QSA inputs
  if (sc.qsa_fork < 0 || sc.qsa_fork > 255) fail("--qsa-fork {}: expected value in [0, 255]", sc.qsa_fork);
  sc.shared_fork = parse_strict_int(get(o, "shared-fork", "15"), "--shared-fork");  // R-bucket mask; 0 = the shared down on the main stream
  if (sc.shared_fork < 0 || sc.shared_fork > 255) fail("--shared-fork {}: expected value in [0, 255]", sc.shared_fork);
  sc.qsa_short = get(o, "qsa-short", fast_dflt ? "1" : "0") != "0";  // short-context graph variant
  sc.qsa_long = get(o, "qsa-long", fast_dflt ? "1" : "0") != "0";  // long-context graph variant
  sc.topk_mapped = get(o, "topk-mapped", fast_dflt ? "1" : "0") != "0";  // mapped draft top-k
  sc.draft_pph = get(o, "draft-pph", "");  // PPH draft head
  sc.qsa_fold = parse_strict_int(get(o, "qsa-fold", fast_dflt ? "2" : "0"), "--qsa-fold");  // QSA steps (same bits): 1 select fold in S graphs, 2 + 2 CTAs/SM part elsewhere
  if (sc.qsa_fold < 0 || sc.qsa_fold > 15) fail("--qsa-fold {}: expected value in [0, 15]", sc.qsa_fold);
  sc.mtp_attn_c16 = get(o, "mtp-attn-c16", fast_dflt ? "1" : "0") != "0";  // MTP attention in 16-token chunks
  sc.mtp_in_fuse = get(o, "mtp-in-fuse", fast_dflt ? "1" : "0") != "0";  // fused MTP input kernels (same bits)
  sc.mtp_miss_skip = get(o, "mtp-miss-skip", "0") != "0";  // skip the MTP pass's LRU misses, pull them beside it
  sc.mtp_route_log = get(o, "mtp-route-log", "");  // diagnosis: MTP passes' routed expert ids
  sc.mtp_resident = parse_strict_int(get(o, "mtp-resident", "-1"), "--mtp-resident");  // MTP experts in VRAM (LRU slots); 512 = all resident, -1 = registry
  if (sc.mtp_resident < -1 || sc.mtp_resident > 4096) fail("--mtp-resident {}: expected -1 or value in [0, 4096]", sc.mtp_resident);
  sc.stage_ts = get(o, "stage-ts", "0") == "1";  // stage decomposition: main window stage stamps, printed with the gap report
  sc.gap_ts = get(o, "gap-ts", "0") == "1";  // gap timing: the decode cycle's host phases per window (diagnosis)
  sc.topk_parts = parse_strict_int(get(o, "topk-parts", "0"), "--topk-parts");  // gap work: drafter top-k over vocabulary slices + merge (0 = off)
  if (sc.topk_parts < 0 || sc.topk_parts > 4096) fail("--topk-parts {}: expected value in [0, 4096]", sc.topk_parts);
  sc.after_late = get(o, "after-late", fast_dflt ? "1" : "0") == "1";  // the verify window's S3 after_sync after pass 0 is issued
  sc.commit_sync = get(o, "commit-sync", fast_dflt ? "0" : "1") != "0";  // 0 = no host wait for the commit kernels when a window follows
  sc.s3_prune = get(o, "s3-prune", "1") != "0";  // Tree windows: miss-aware pruning through S3's plan (0 = old: not connected)
  sc.ple_ahead = parse_strict_int(get(o, "ple-ahead", fast_dflt ? "2" : "0"), "--ple-ahead");
  if (sc.ple_ahead < 0 || sc.ple_ahead > 2) fail("--ple-ahead takes 0, 1 or 2");
  sc.commit_pass0 = get(o, "commit-pass0", "1") != "0";  // commit-time pass 0 is built in; 0 = diagnosis / A-B
  return s;
}

TreePolicy parse_policy(const std::string& s) {
  // chainD[cC] | treeN[dD][bB][wW][cC] | sampledN[dD][bB]; cC = absolute draft confidence cut (TreePolicy::q_conf)
  TreePolicy p;
  auto parse_tag_int = [&](const std::string& sub, const char* tag) -> int {
    if (sub.empty() || !((sub[0] >= '0' && sub[0] <= '9') || sub[0] == '-' || sub[0] == '+'))
      fail("policy {}: invalid {} parameter", s, tag);
    size_t pos = 0;
    int v = 0;
    try {
      v = std::stoi(sub, &pos);
    } catch (const std::exception&) {
      fail("policy {}: invalid {} parameter", s, tag);
    }
    if (pos == 0) fail("policy {}: invalid {} parameter", s, tag);
    return v;
  };
  auto parse_tag_double = [&](const std::string& sub, const char* tag) -> double {
    if (sub.empty() || !((sub[0] >= '0' && sub[0] <= '9') || sub[0] == '.' || sub[0] == '-' || sub[0] == '+'))
      fail("policy {}: invalid {} parameter", s, tag);
    size_t pos = 0;
    double v = 0.0;
    try {
      v = std::stod(sub, &pos);
    } catch (const std::exception&) {
      fail("policy {}: invalid {} parameter", s, tag);
    }
    if (pos == 0 || !std::isfinite(v)) fail("policy {}: invalid or non-finite {} parameter", s, tag);
    return v;
  };
  const size_t first_digit = s.find_first_of("0123456789");
  auto num_after = [&](char c, int dflt, const char* tag) {
    if (first_digit == std::string::npos) return dflt;
    const size_t i = s.find(c, first_digit);
    if (i == std::string::npos) return dflt;
    return parse_tag_int(s.substr(i + 1), tag);
  };
  if (s.rfind("chain", 0) == 0) {
    p.kind = ProposalMode::Deterministic;
    p.max_depth = p.max_nodes = parse_tag_int(s.substr(5), "chain depth");
    p.branch = 1;
  } else if (s.rfind("tree", 0) == 0 || s.rfind("sampled", 0) == 0) {
    const bool smp = s.rfind("sampled", 0) == 0;
    p.kind = smp ? ProposalMode::Sampled : ProposalMode::Deterministic;
    p.max_nodes = parse_tag_int(s.substr(smp ? 7 : 4), "max_nodes");
    p.max_depth = num_after('d', 6, "d");
    p.branch = num_after('b', smp ? 2 : 10, "b");
    p.per_pass = num_after('w', 8, "w");
    if (p.per_pass < 1 || p.per_pass > 4096) fail("policy {}: per_pass must be in [1, 4096] (got {})", s, p.per_pass);
  } else if (s == "none") {
    p.max_nodes = p.max_depth = 0;
  } else {
    fail("policy {}: chainD[cC], treeN[dD][bB][wW][cC], sampledN[dD][bB] or none", s);
  }
  if (p.max_nodes < 0 || p.max_nodes > 4096) fail("policy {}: max_nodes must be in [0, 4096] (got {})", s, p.max_nodes);
  if (p.max_depth < 0 || p.max_depth > 4096) fail("policy {}: max_depth must be in [0, 4096] (got {})", s, p.max_depth);
  if (p.branch < 1 || p.branch > 4096) fail("policy {}: branch must be in [1, 4096] (got {})", s, p.branch);
  if (first_digit != std::string::npos) {
    if (const size_t c = s.find('c', first_digit); c != std::string::npos) {
      if (p.kind != ProposalMode::Deterministic) fail("policy {}: the confidence cut cC is for deterministic drafts", s);
      const double qv = parse_tag_double(s.substr(c + 1), "c");
      if (qv < 0.0 || qv > 1.0) fail("policy {}: c must be in [0, 1] (got {})", s, qv);
      p.q_conf = static_cast<float>(qv);
    }
  }
  if (s != "none" && first_digit != std::string::npos && !std::getenv("VX_L1_G_CONF_LOCK")) {
    const size_t d0 = first_digit;
    if (const size_t g = s.find('g', d0); g != std::string::npos) {
      const double gv = parse_tag_double(s.substr(g + 1), "g");
      if (gv < -1.0 || gv > 1.0) fail("policy {}: g must be in [-1, 1] (got {})", s, gv);
      p.l1_g_conf = static_cast<float>(gv);
    }
    if (const size_t z = s.find('z', d0); z != std::string::npos) {
      const double zv = parse_tag_double(s.substr(z + 1), "z");
      if (zv < 0.0 || zv > 1e6)
        fail("policy {}: invalid z parameter in '{}'", s, s.substr(z + 1));
      if (zv >= 1.0) p.l1_z_full_only = static_cast<int>(zv);
      else p.l1_z_conf = static_cast<float>(zv);
    }
    if (const size_t f = s.find('f', d0); f != std::string::npos) {
      const int fv = parse_tag_int(s.substr(f + 1), "f");
      if (fv < 0 || fv > 1000000) fail("policy {}: f must be in [0, 1000000] (got {})", s, fv);
      p.l1_z_full_only = fv;
    }
    if (const size_t t = s.find('t', d0); t != std::string::npos) {
      const double tv = parse_tag_double(s.substr(t + 1), "t");
      if (tv < 0.0 || tv > 1.0) fail("policy {}: t must be in [0, 1] (got {})", s, tv);
      p.d3_qconf = tv;
    }
    if (const size_t p_pos = s.find('p', d0); p_pos != std::string::npos && s.rfind("sampled", 0) != 0) {
      const double pv = parse_tag_double(s.substr(p_pos + 1), "p");
      if (pv < 0.0 || pv > 1.0) fail("policy {}: p must be in [0, 1] (got {})", s, pv);
      p.d3_path_q = pv;
    }
    if (s.rfind("chain", 0) == 0) {
      if (const size_t w = s.find('w', d0); w != std::string::npos) {
        const double wv = parse_tag_double(s.substr(w + 1), "w");
        if (wv < -1.0 || wv > 1.0) fail("policy {}: w must be in [-1, 1] (got {})", s, wv);
        p.l1_w3_conf = static_cast<float>(wv);
      }
    }
    if (const size_t r = s.find('r', d0); r != std::string::npos) {
      const double rv = parse_tag_double(s.substr(r + 1), "r");
      if (rv < 0.0 || rv > 1e6) fail("policy {}: r must be in [0, 1e6] (got {})", s, rv);
      p.l1_relax_g_scale = rv;
    }
    if (const size_t k = s.find('k', d0); k != std::string::npos) {
      const int kv = parse_tag_int(s.substr(k + 1), "k");
      if (kv < 0 || kv > 1000000) fail("policy {}: k must be in [0, 1000000] (got {})", s, kv);
      p.l1_relax_g_rank = kv;
    }
  }
  return p;
}

// ---- greedy generation with speculation -----------------------------------------------------------------------------
struct GenOut {
  std::vector<int32_t> tokens;  // generated (first token = argmax after the prompt)
  int windows = 0, accepted = 0, rows = 0;
  double win_ms = 0;
  uint64_t miss_bytes = 0, misses = 0, overflow = 0, pruned = 0;
  int32_t next_root = -1;  // the final token of the last window (the request's next input, not committed yet)
  // the window boundary after the Head step: verify's host time after the graph, the device sampler kernels, the
  // host sampling (make_dist + verify_tree, or reading the device walk), bytes read back - per request's share
  double post_ms = 0, sampler_gpu_ms = 0, host_ms = 0;
  uint64_t d2h_bytes = 0;
  int relaxed = 0, prose_windows = 0;  // accepted drafts that were not the argmax; windows the prose rule called prose
  bool eos = false;  // optional natural-EOS bench only; the terminal output remains the uncommitted next root
};

// ---- natural-EOS host boundary (the completed verify rows still count in full) ----
bool is_stop_token(int32_t token, const std::vector<int32_t>& stops) {
  return std::find(stops.begin(), stops.end(), token) != stops.end();
}
bool limit_accepted_output(AcceptResult& ar, size_t remaining, const std::vector<int32_t>& stops) {
  // tokens = accepted path + next root. On an early finish, promote the final retained token to that next root.
  if (!remaining || ar.tokens.empty() || ar.tokens.size() != ar.path.size() + 1)
    fail("spec: invalid natural-EOS output boundary");
  size_t keep = std::min(remaining, ar.tokens.size());
  bool eos = false;
  for (size_t i = 0; i < keep; ++i)
    if (is_stop_token(ar.tokens[i], stops)) {
      keep = i + 1;
      eos = true;
      break;
    }
  ar.tokens.resize(keep);
  ar.path.resize(keep - 1);  // neither the terminal output nor any later accepted token is committed
  return eos;
}
// ---- end natural-EOS host boundary ----
// N requests together; every request runs the same policy and sampler. Greedy without transforms: acceptance compares
// with the row argmax; otherwise the target distribution p of every walked node comes from its logits through the
// request's transforms and sampler state, and the sampler state commits with the accepted path.
std::vector<GenOut> gen_spec(SpecEngine& se, const std::vector<std::vector<int32_t>>& prompts, int gen, const TreePolicy& pol, bool prune,
                             std::vector<int>* reqs_out = nullptr, double* draft_ms = nullptr, double* wall = nullptr,
                             const SamplerConfig* scfg = nullptr, const std::function<double(int32_t)>* fit = nullptr, bool dsampler = false,
                             const std::function<std::vector<float>(size_t, int&)>* start = nullptr,
                             std::vector<std::vector<uint8_t>>* prose_trace = nullptr,
                              const std::vector<int32_t>* stop_ids = nullptr, WindowStats* draft_work = nullptr,
                              std::optional<bool> mtp3_ru_override = std::nullopt,
                              LangGuardMode lg_mode = LangGuardMode::Off, const LangGuardMask* lg_mask = nullptr) {
  const size_t N = prompts.size();
  if (gen <= 0) fail("spec: --gen must be > 0 (got {})", gen);
  for (size_t i = 0; i < N; ++i)
    if (prompts[i].empty()) fail("spec: prompt {} is empty", i);
  static int wl_calls = 0;  // VX_SPEC_WINLOG: which gen_spec call (the bench runs one request per call)
  const int wl_call = wl_calls++;
  std::vector<int> rs(N, -1);
  struct SlotGuard {
    SpecEngine& se;
    std::vector<int>& rs;
    bool keep = false;
    ~SlotGuard() {
      if (keep) return;
      for (int r : rs) {
        if (r >= 0) {
          try { se.close_request(r); } catch (...) {}
        }
      }
    }
  } slot_guard{se, rs, false};
  std::vector<int32_t> roots(N);
  std::vector<GenOut> out(N);
  if (prose_trace) prose_trace->assign(N, {});  // check-only: each request's prose decision before every verify
  const SamplerConfig greedy_cfg;
  const SamplerConfig& cfg = scfg ? *scfg : greedy_cfg;
  const bool base_greedy = cfg.greedy() && !cfg.grammar && cfg.repeat_penalty == 1.f && cfg.presence_penalty == 0.f &&
                           cfg.frequency_penalty == 0.f && cfg.dry_multiplier <= 0.f && cfg.logit_bias.empty();
  const bool plain_greedy = base_greedy && (!cfg.relaxed() || pol.max_nodes <= 0);
  // the same greedy rule on host/device; unsupported device penalties keep the existing host path.
  if (cfg.relaxed() && !cfg.greedy()) fail("spec: relaxed acceptance is for greedy mode only; this sampler is {}", cfg.describe());
  if (!device_sampler_supports(cfg)) dsampler = false;
  std::vector<SamplerState> states(N);
  std::vector<ProseState> prose(N, ProseState(cfg.prose));  // prose/domain rule over each request's answer
  for (size_t i = 0; i < N; ++i) prose[i].sync_prompt_think(prompts[i]);
  std::vector<AdaptiveRelaxState> adaptive_relax(N);
  const bool adapt_relax_on = cfg.relaxed() && base_greedy && !cfg.grammar;
  auto eff_relax_for = [&](size_t idx) -> float {
    if (!cfg.relaxed()) return 0.f;
    if (cfg.relax_domain && cfg.prose) {
      return domain_relax_threshold(prose[idx].domain(cfg.grammar != nullptr), cfg.relax_r, cfg.relax_r_prose);
    }
    return (cfg.prose && prose[idx].prose())
               ? (cfg.relax_r_prose >= 0.f ? cfg.relax_r_prose : cfg.relax_r)
               : cfg.relax_r;
  };
  se.set_device_sampler(dsampler);
  std::vector<PhiloxDecider> decs;
  for (size_t i = 0; i < N; ++i) decs.emplace_back(cfg.seed + 0x9E3779B97F4A7C15ull * i);
  for (size_t i = 0; i < N; ++i) {
    // `start` (snapshot checks): opens the request and brings it to prompts[i] its own way, giving the last logits
    std::vector<float> z;
    if (start) z = (*start)(i, rs[i]);
    else {
      rs[i] = se.open_request();
      if (rs[i] < 0) fail("spec: no free request slot");
      if (lg_mode != LangGuardMode::Off && lg_mask) {
        const bool lg_on = (lg_mode == LangGuardMode::Auto && cfg.grammar)
                               ? false
                               : should_enable_lang_guard(lg_mode, *lg_mask, prompts[i]);
        se.set_slot_lang_guard(rs[i], lg_on);
      }
      z = se.prefill(rs[i], prompts[i]);
    }
    states[i].base = std::make_shared<std::vector<int32_t>>(prompts[i]);
    states[i].nbase = prompts[i].size();
    if (cfg.grammar) {
      states[i].grammar_state = cfg.grammar->start();
      for (int32_t t : prompts[i]) states[i].grammar_state = cfg.grammar->advance(states[i].grammar_state, t);
    }
    if (base_greedy) roots[i] = argmax_of(z);
    else {
      const Dist p0 = make_dist(z.data(), static_cast<int32_t>(z.size()), cfg, states[i]);
      roots[i] = p0.tok[static_cast<size_t>(decs[i].pick(p0, static_cast<int32_t>(prompts[i].size()), 0, 0, Draw::Plain))];
    }
    out[i].tokens.push_back(roots[i]);
    out[i].eos = stop_ids && is_stop_token(roots[i], *stop_ids);
    prose[i].push(roots[i]);
  }
  const double t0 = now();
  const double d0 = se.draft_ms();
  const auto work0 = se.stats();
  std::vector<size_t> live;
  for (;;) {
    live.clear();
    for (size_t i = 0; i < N; ++i)
      if (!out[i].eos && static_cast<int>(out[i].tokens.size()) < gen) live.push_back(i);
    if (live.empty()) break;
    std::vector<int> lr;
    std::vector<int32_t> lroots;
    std::vector<TreePolicy> lp;
    std::vector<const SamplerConfig*> lc;
    std::vector<const SamplerState*> ls;
    std::vector<Decider*> ld;
    std::vector<float> domain_base_r(live.size(), 0.f);
    std::vector<float> eff_r(live.size(), 0.f);
    std::vector<uint8_t> item_plain_greedy(live.size(), 0);
    for (size_t k = 0; k < live.size(); ++k) {
      const size_t i = live[k];
      lr.push_back(rs[i]);
      lroots.push_back(roots[i]);
      lp.push_back(pol);
      lp.back().prose_now = cfg.prose && prose[i].prose();  // this window's prose flag
      domain_base_r[k] = eff_relax_for(i);
      eff_r[k] = (adapt_relax_on && domain_base_r[k] > 0.f)
                     ? adaptive_relax[i].effective_relax_r(domain_base_r[k])
                     : domain_base_r[k];
      lp.back().relax_r = eff_r[k];
      item_plain_greedy[k] = (plain_greedy || (base_greedy && !(eff_r[k] > 0.f))) ? 1 : 0;
      lc.push_back(&cfg);
      ls.push_back(&states[i]);
      ld.push_back(&decs[i]);
    }
    // cost table diagnostic: VX_SPEC_WINLOG=path writes one line per window and request -
    // "W call root_index rows accepted window_ms draft_ms passes wall_ms" (draft ms and passes since the last window,
    // pass 0 of the commit included) for tools that fit the window cost per row count on the BIN under test
    struct WlogHolder {
      std::FILE* f = nullptr;
      WlogHolder() { const char* p = std::getenv("VX_SPEC_WINLOG"); if (p && *p) f = std::fopen(p, "a"); }
      ~WlogHolder() { if (f) std::fclose(f); }
    };
    static WlogHolder wlog_holder;
    std::FILE* wlog = wlog_holder.f;
    const double wl_t0 = now(), wl_d0 = se.draft_ms();
    const auto wl_p0 = se.stats().mtp_head_passes;
    struct WlRow { size_t root, rows, acc; };
    std::vector<WlRow> wl_rows;
    auto trees = se.draft(lr, lroots, lp, lc, ls, ld);
    if (fit && pol.kind == ProposalMode::Deterministic)  // SpecFit-style prefix choice (deterministic candidates only)
      for (auto& t : trees) specfit_select(t, *fit);
    std::vector<VerifyItem> items;
    for (size_t k = 0; k < live.size(); ++k) {
      if (prose_trace) (*prose_trace)[live[k]].push_back(cfg.prose && prose[live[k]].prose() ? 1 : 0);
      const bool pg = item_plain_greedy[k] != 0;
      const bool use_ds = dsampler && !pg && device_sampler_supports(cfg);
      items.push_back({lr[k], &trees[k], !pg && !use_ds, prune && pol.kind == ProposalMode::Deterministic});
      if (use_ds) {  // walk on the device with this request's sampler and Philox seed
        items.back().cfg = &cfg;
        items.back().st = &states[live[k]];
        decs[live[k]].philox_seed(&items.back().seed);
        if (cfg.relaxed()) items.back().relax_r = eff_r[k];
      }
    }
    const VerifyOut vo = se.verify(items);
    const double th0 = now();
    std::vector<std::vector<int32_t>> paths;
    std::vector<int32_t> finals;
    for (size_t k = 0; k < live.size(); ++k) {
      const bool pg = item_plain_greedy[k] != 0;
      DraftTree& t = trees[k];
      for (size_t v = 1; v < t.nodes.size(); ++v)
        if (!t.nodes[v].pruned && vo.nodes[k][v].pruned) t.prune(static_cast<int32_t>(v));
      std::vector<Dist> pd(t.nodes.size());
      const SamplerState& base_st = states[live[k]];
      const TargetFn tgt = [&](int32_t v) -> const Dist& {
        const RowOut& ro = vo.nodes[k][static_cast<size_t>(v)];
        if (pg) {
          if (ro.argmax < 0) fail_request(-1, "sampler: every token is masked");
          pd[static_cast<size_t>(v)] = point_mass(ro.argmax);
        } else {  // node state = committed + root + the path to v
          std::vector<int32_t> path;
          for (int32_t a = v; a > 0; a = t.nodes[static_cast<size_t>(a)].parent) path.push_back(t.nodes[static_cast<size_t>(a)].token);
          SamplerState st = advance(base_st, cfg, t.nodes[0].token);
          for (size_t a = path.size(); a-- > 0;) st = advance(st, cfg, path[a]);
          pd[static_cast<size_t>(v)] = make_dist(ro.logits.data(), static_cast<int32_t>(ro.logits.size()), cfg, st);
        }
        return pd[static_cast<size_t>(v)];
      };
      AcceptResult ar;
      int win_relaxed = 0;
      const bool dev_walk_done = items[k].cfg && vo.walk[k].done;
      const bool dev_walk_host_fb = items[k].cfg && !vo.walk[k].done && (vo.walk[k].flags & exec::kVerifyHost) != 0 &&
                                    !vo.nodes[k].empty() && !vo.nodes[k][0].logits.empty();
      if (!pg && eff_r[k] > 0.f && (!items[k].cfg || dev_walk_host_fb)) {  // host reference: mask and penalties at T = 1
        const double R = static_cast<double>(eff_r[k]);
        ar = verify_relaxed(t, [&](int32_t v) {
          const RowOut& ro = vo.nodes[k][static_cast<size_t>(v)];
          if (ro.logits.empty()) fail("spec: verify_relaxed requires logits (row {} of item {})", v, k);
          std::vector<float> z = ro.logits;
          std::vector<int32_t> path;
          for (int32_t a = v; a > 0; a = t.nodes[static_cast<size_t>(a)].parent) path.push_back(t.nodes[static_cast<size_t>(a)].token);
          SamplerState st = advance(base_st, cfg, t.nodes[0].token);
          for (size_t a = path.size(); a-- > 0;) st = advance(st, cfg, path[a]);
          apply_mask_and_penalties(z, cfg, st);
          return z;
        }, R, mtp3_ru_override);
        win_relaxed = ar.rejections;
        out[live[k]].relaxed += ar.rejections;
      } else if (dev_walk_done) {
        const WalkResult& w = vo.walk[k];
        ar.path = w.path;
        for (int32_t v : w.path) ar.tokens.push_back(t.nodes[static_cast<size_t>(v)].token);
        ar.tokens.push_back(w.bonus);
        win_relaxed = w.relaxed;
        out[live[k]].relaxed += w.relaxed;
      } else if (items[k].cfg && !dev_walk_host_fb) {
        const WalkResult& w = vo.walk[k];
        if ((w.flags & exec::kVerifyGrammarEnd) != 0)
          fail_request(lr[k], "sampler: every token is masked");
        fail("spec: the device walk left request {} to the host (flags {})", lr[k], w.flags);
      } else {
        ar = verify_tree(t, tgt, *ld[k]);
      }
      const int win_drafted = std::max(0, static_cast<int>(t.nodes.size()) - 1);
      const int win_accepted = static_cast<int>(ar.path.size());
      if (adapt_relax_on && domain_base_r[k] > 0.f && win_drafted > 0) {
        adaptive_relax[live[k]].observe(win_drafted, win_accepted, win_relaxed, eff_r[k]);
      }
      if (stop_ids)
        out[live[k]].eos = limit_accepted_output(ar, static_cast<size_t>(gen) - out[live[k]].tokens.size(), *stop_ids);
      if (cfg.prose) {
        if (cfg.relaxed()) out[live[k]].prose_windows += prose[live[k]].prose() ? 1 : 0;
        for (int32_t tk : ar.tokens) prose[live[k]].push(tk);
      }
      paths.push_back(ar.path);
      finals.push_back(ar.tokens.back());
      {  // sampler state: the root and the accepted path are committed (rule 7); the final token is the next root
        SamplerState st = advance(states[live[k]], cfg, t.nodes[0].token);
        for (int32_t v : ar.path) st = advance(st, cfg, t.nodes[static_cast<size_t>(v)].token);
        states[live[k]] = st.committed();
      }
      GenOut& g = out[live[k]];
      if (wlog) wl_rows.push_back({g.tokens.size() - 1, t.dfs_order().size(), ar.path.size()});
      for (int32_t tk : ar.tokens) g.tokens.push_back(tk);
      g.windows++;
      g.accepted += static_cast<int>(ar.path.size());
      g.rows += static_cast<int>(t.dfs_order().size());
    }
    const double host_ms = 1000.0 * (now() - th0);
    bool more = false;  // another window follows (S3 pre_launch may prepare it during the drafter passes)
    for (size_t i = 0; i < N; ++i) more |= !out[i].eos && static_cast<int>(out[i].tokens.size()) < gen;
    se.commit(items, paths, finals, more);
    for (size_t k = 0; k < live.size(); ++k) {
      roots[live[k]] = finals[k];
      GenOut& g = out[live[k]];
      g.win_ms += vo.ms / static_cast<double>(live.size());
      g.post_ms += vo.post_ms / static_cast<double>(live.size());
      g.sampler_gpu_ms += vo.sampler_gpu_ms / static_cast<double>(live.size());
      g.host_ms += host_ms / static_cast<double>(live.size());
      g.d2h_bytes += vo.d2h_bytes / live.size();
      g.miss_bytes += vo.miss_bytes / live.size();
      g.misses += vo.misses / live.size();
      g.overflow += vo.overflow / live.size();
      g.pruned += vo.pruned_rows;
    }
    if (wlog) {
      const double wl_ms = 1000.0 * (now() - wl_t0), wl_d = se.draft_ms() - wl_d0;
      const auto wl_p = se.stats().mtp_head_passes - wl_p0;
      for (const WlRow& w : wl_rows)
        std::fprintf(wlog, "W %d %zu %zu %zu %.4f %.4f %llu %.4f\n", wl_call, w.root, w.rows, w.acc, vo.ms, wl_d,
                     static_cast<unsigned long long>(wl_p), wl_ms);
      std::fflush(wlog);
    }
  }
  for (size_t i = 0; i < N; ++i) out[i].next_root = roots[i];
  for (auto& g : out)
    if (static_cast<int>(g.tokens.size()) > gen) g.tokens.resize(static_cast<size_t>(gen));
  if (reqs_out) {
    *reqs_out = rs;
    slot_guard.keep = true;
  } else {
    slot_guard.keep = true;
    for (int r : rs) se.close_request(r);
  }
  // Closing a measured request drains its final, possibly unused, commit-time pass 0. Include that real work;
  // prompts and the first token remain outside this decode measurement, and no TTFT is inferred from it.
  if (wall) *wall = now() - t0;
  if (draft_ms) *draft_ms = se.draft_ms() - d0;
  if (draft_work) {
    draft_work->mtp_head_passes = se.stats().mtp_head_passes - work0.mtp_head_passes;
    draft_work->mtp_head_rows = se.stats().mtp_head_rows - work0.mtp_head_rows;
    draft_work->mtp_head_bucket_rows = se.stats().mtp_head_bucket_rows - work0.mtp_head_bucket_rows;
  }
  return out;
}

// S1 greedy reference: T=1 generation, with either T=1 prompt rows or a caller-owned prefix producer.
template<class EngineType>
std::vector<int32_t> gen_s1(EngineType& eng, const std::vector<int32_t>& prompt, int gen, int* req_out = nullptr,
                            std::vector<std::vector<float>>* logits = nullptr,
                            const std::function<std::vector<float>(int&)>* start = nullptr,
                            LangGuardMode lg_mode = LangGuardMode::Off, const LangGuardMask* lg_mask = nullptr) {
  if (gen <= 0) fail("s1: --gen must be > 0 (got {})", gen);
  if (!start && prompt.empty()) fail("s1: prompt is empty");
  const bool lg_on = (lg_mode != LangGuardMode::Off && lg_mask &&
                      should_enable_lang_guard(lg_mode, *lg_mask, prompt));
  int r = -1;
  struct S1SlotGuard {
    EngineType& eng;
    int& r;
    bool keep = false;
    ~S1SlotGuard() {
      if (!keep && r >= 0) {
        try { eng.close_request(r); } catch (...) {}
      }
    }
  } s1_guard{eng, r, false};
  std::vector<int32_t> out;
  std::vector<int32_t> next;
  std::vector<std::vector<float>> lg;
  if (start) {
    // The producer owns this slot's auxiliary state and must close it through its own API.
    if (!req_out) fail("s1: a custom prefix producer requires a caller-owned request");
    auto z = (*start)(r);
    if (r < 0 || z.empty()) fail("s1: prefix producer returned no request or logits");
    if (lg_on) apply_lang_guard_logits(z, *lg_mask);
    next.push_back(argmax_of(z));
    if (logits) logits->push_back(std::move(z));
  } else {
    r = eng.open_request();
    if (r < 0) fail("s1: no free request slot");
    for (size_t i = 0; i < prompt.size(); ++i) {
      const bool need_z = (logits != nullptr || lg_on) && i + 1 == prompt.size();
      eng.step({{r, prompt[i], need_z}}, next, need_z ? &lg : nullptr);
      if (need_z) {
        if (lg_on) {
          apply_lang_guard_logits(lg[0], *lg_mask);
          next[0] = argmax_of(lg[0]);
        }
        if (logits) logits->push_back(lg[0]);
      }
    }
  }
  out.push_back(next[0]);
  while (static_cast<int>(out.size()) < gen) {
    const bool need_z = (logits != nullptr || lg_on);
    eng.step({{r, out.back(), need_z}}, next, need_z ? &lg : nullptr);
    if (need_z) {
      if (lg_on) {
        apply_lang_guard_logits(lg[0], *lg_mask);
        next[0] = argmax_of(lg[0]);
      }
      if (logits) logits->push_back(lg[0]);
    }
    out.push_back(next[0]);
  }
  if (req_out) {
    *req_out = r;
    s1_guard.keep = true;
  } else {
    s1_guard.keep = true;
    eng.close_request(r);
  }
  return out;
}

// Two HCH callback sites only: no new sampler, threshold or measurement path.
void print_hch_work(const char* name, const WindowStats& stats) {
  const auto print = [&](const char* kind, const WindowStats::MtpHchWork& work) {
    std::printf("  %s S4 MTP HCH %s (completed callbacks' graphs, S/M/L graphs:known_rows:bucket_rows)", name, kind);
    for (int c = 0; c < 3; ++c)
      std::printf(" %llu:%llu:%llu", static_cast<unsigned long long>(work.graphs[c]),
                  static_cast<unsigned long long>(work.rows[c]), static_cast<unsigned long long>(work.bucket_rows[c]));
    std::printf(" graph_ms=%.3f (included in draft time; since load or last reset)\n", work.ms);
  };
  print("Full", stats.mtp_hch_full);
  print("PrefixCacheOnly", stats.mtp_hch_prefix);
}

// Existing end-of-run summaries only; no GPU atomics or per-token output.
void print_h6_work(const char* name, const WindowStats& stats) {
  std::printf("  %s H6 combine-U T1/2/3/4 graphs:producer-consumer-pairs", name);
  for (int b = 0; b < 4; ++b)
    std::printf(" %llu:%llu", static_cast<unsigned long long>(stats.h6_u_graphs[b]),
                static_cast<unsigned long long>(stats.h6_u_pairs[b]));
  std::printf(" (completed standalone main graph nodes; not live rows; since load/reset; explicit env + per-R registry admission)\n");
  std::printf("  %s H8 M6 T1/2/3/4 graphs:nodes", name);
  for (int b = 0; b < 4; ++b)
    std::printf(" %llu:%llu", static_cast<unsigned long long>(stats.h8_m6_graphs[b]),
                static_cast<unsigned long long>(stats.h8_m6_nodes[b]));
  std::printf(" (completed standalone main graph nodes; not live rows; scale-contract-fallback %llu)\n",
              static_cast<unsigned long long>(stats.h8_t4_contract_fallback));
  std::printf("  %s H8 M6 T4 graphs:nodes:scale-contract-fallback %llu:%llu:%llu (completed main graph nodes; not live rows)\n", name,
              static_cast<unsigned long long>(stats.h8_t4_graphs), static_cast<unsigned long long>(stats.h8_t4_nodes),
              static_cast<unsigned long long>(stats.h8_t4_contract_fallback));
}

// ---- check ---------------------------------------------------------------------------------------------------------
int cmd_check(const std::vector<std::string>& pos, const Opt& o) {
  const std::string mode_opt = get(o, "mode", "default");
  (void)mode_opt;
  const char* def_short = "0";
#if defined(_WIN32)
  if (!std::getenv("VX_PF_SHORT_MAX")) _putenv_s("VX_PF_SHORT_MAX", def_short);
#else
  setenv("VX_PF_SHORT_MAX", def_short, 0);
#endif
  if (pos.empty() || !has(o, "prompts")) fail("usage: vx-spec check M.gguf --prompts F1,F2.. [--drafter F] [--gen N]");
  const auto mf = gguf::ModelFiles::open(pos[0]);
  const auto mb = model::bind_qwen4exp(mf);
  std::vector<std::vector<int32_t>> prompts;
  std::vector<std::string> names;
  size_t longest = 0;
  for (const auto& f : split(get(o, "prompts"), ',')) {
    auto ids = read_ids(f);
    if (ids.empty()) fail("check: prompt {} is empty", f);
    prompts.push_back(std::move(ids));
    names.push_back(base_name(f));
    longest = std::max(longest, prompts.back().size());
  }
  if (prompts.empty()) fail("check: no prompt files specified");
  const int gen = parse_strict_int(get(o, "gen", "48"), "--gen");
  if (gen < 1) fail("check: --gen must be >= 1 (got {})", gen);
  const bool p4_n2_only = has(o, "p4-n2-only");  // 4b only; pass two prompts with different prose/code answers
  const bool prefill_greedy_only = has(o, "prefill-greedy-only");
  std::vector<std::vector<int32_t>> greedy_refs;
  if (prefill_greedy_only) {
    if (gen < 1 || !has(o, "greedy-refs") || has(o, "spec-only") || has(o, "ds-only") || has(o, "mtp-inv") ||
        p4_n2_only || has(o, "sampling-state-only") || has(o, "hch-consumer-check"))
      fail("check --prefill-greedy-only requires --greedy-refs, gen >= 1, and no other check selector");
    for (const auto& f : split(get(o, "greedy-refs"), ',')) greedy_refs.push_back(read_ids(f));
    if (greedy_refs.size() != prompts.size()) fail("prefill greedy: one reference file per prompt is required");
    for (size_t pi = 0; pi < prompts.size(); ++pi)
      if (prompts[pi].empty() || greedy_refs[pi].size() != static_cast<size_t>(gen))
        fail("prefill greedy: nonempty prompts and exactly gen reference tokens are required");
  }
  const bool sampling_state_only = has(o, "sampling-state-only");  // existing 3b only; sampled/deterministic rejection state
  if (sampling_state_only && (has(o, "spec-only") || has(o, "ds-only") || has(o, "mtp-inv") || p4_n2_only || has(o, "hch-consumer-check")))
    fail("check --sampling-state-only selects 3b alone; do not combine with other check selectors");
  if (p4_n2_only && (prompts.size() != 2 || gen < 2 || has(o, "mtp-inv") || has(o, "spec-only")))
    fail("check --p4-n2-only needs exactly two prompts, gen >= 2, and no --mtp-inv/--spec-only");
  Setup s = setup(o, longest, gen, static_cast<int>(prompts.size()));
  init_lang_guard(mf, mb.hp.n_vocab, o, s);
  if (!has(o, "batch-adapt") && !has(o, "batch")) s.sc.batch_adapt = 0;
  if (prefill_greedy_only && (!s.cfg.prefill_allowed ||
      std::find(s.cfg.tracks_off.begin(), s.cfg.tracks_off.end(), "s4") != s.cfg.tracks_off.end()))
    fail("prefill greedy: the S4 producer must be enabled");
  s.sc.check_draft_vocab = !s.sc.draft_vocab.empty();
  auto owner = internal::make_pipeline_spec(mf, mb, s.cfg, s.sc, o);
  SpecEngine& se = *owner;
  if (prefill_greedy_only)
    if (auto* pipeline = internal::pipeline_of(se); pipeline && pipeline->n_stages() != 1)
      fail("prefill greedy: this comparison requires one whole target engine");
  std::printf("%s", se.report().c_str());
  const auto run = [&](auto& eng) -> int {
  // The standalone CertainChain producer owns S2's host ledger. Before S1
  // consumes that same GPU prefix, restore its existing snapshot to publish
  // both host cursors through the existing slot handoff (no numerical work).
  const auto handoff_s1_reference = [&](int req) {
    const int source_pos = se.position(req), base_before = eng.position(req);
    if (base_before == source_pos) return;
    const auto before = se.dump_state(req);
    const auto snapshot = se.save_slot(req);
    se.load_slot(req, snapshot);
    const auto after = se.dump_state(req);
    std::printf("diag same-prefix S1 handoff req=%d: S2 pos=%d, Engine pos=%d -> %d, GPU state %s\n",
                req, source_pos, base_before, eng.position(req), before == after ? "identical" : "DIFFERS");
    std::fflush(stdout);
    if (se.position(req) != source_pos || eng.position(req) != source_pos || before != after)
      fail("check: same-prefix S1 handoff changed its source prefix");
  };
  int fails = 0;
  int cross_producer_checks = 0, cross_producer_bit_differences = 0;
  const bool mtp_only = has(o, "mtp-inv");                 // only 3d (the drafter's batch invariance)
  const bool spec_only = has(o, "spec-only");              // only 1-3 (with --spec-policies: e.g. tree32 under staging overflow)
  const auto spec_pols = split(get(o, "spec-policies", "chain3,tree8d4b3,tree16d6b4"), ',');
  if (spec_pols.empty()) fail("check: --spec-policies must not be empty");
  // 3c / 4 policies (windows of at most 8 rows per request when S3's stage runs the MoE: e.g. sampled3d3b1,chain3)
  const auto ds_pols = split(get(o, "ds-policies", "sampled8d3b2,tree8d4b3"), ',');
  const std::string n2_pol = get(o, "n2-policy", "tree8d4b3");
  const bool ds_only = has(o, "ds-only") || mtp_only || p4_n2_only || sampling_state_only;
  auto line = [&](bool ok, const std::string& m) {
    fails += ok ? 0 : 1;
    std::printf("%s %s\n", ok ? "ok  " : "FAIL", m.c_str());
    std::fflush(stdout);
  };
  auto fp16_to_f32 = [](uint16_t h) -> float {
    const uint32_t sgn = static_cast<uint32_t>(h >> 15) << 31;
    const uint32_t exp = (h >> 10) & 0x1fu;
    const uint32_t mant = h & 0x3ffu;
    uint32_t f = 0;
    if (exp == 0) {
      if (mant == 0) f = sgn;
      else {
        int e = -14;
        uint32_t m = mant;
        while ((m & 0x400u) == 0) { m <<= 1; --e; }
        m &= 0x3ffu;
        f = sgn | (static_cast<uint32_t>(e + 127) << 23) | (m << 13);
      }
    } else if (exp == 31) {
      f = sgn | 0x7f800000u | (mant << 13);
    } else {
      f = sgn | ((exp + 112u) << 23) | (mant << 13);
    }
    float out = 0.f;
    std::memcpy(&out, &f, 4);
    return out;
  };
  auto mtp_kv_max_abs = [&](const std::vector<uint8_t>& x, const std::vector<uint8_t>& y, int exact_n_tok) -> double {
    const int n_shards = se.mtp_shard_count();
    const int kvh = se.mtp_shard_kv_heads();
    if (n_shards <= 0 || kvh <= 0 || exact_n_tok < 0 || x.empty() || x.size() != y.size() ||
        (x.size() % static_cast<size_t>(n_shards)) != 0)
      return 1e30;
    const size_t shard_bytes = x.size() / static_cast<size_t>(n_shards);
    const size_t ix_dim = static_cast<size_t>(std::max(1, mb.hp.indexer_key_length));
    const int ix_ratio = [&]() {
      for (int r : mb.hp.compress_ratios) if (r > 0) return r;
      return 4;
    }();
    const size_t rk_bytes = 4u * ix_dim * sizeof(float);
    const KvMode kv_mode = gpu::resolve_kv_mode(s.cfg);
    const bool has_qjl = se.mtp_has_k_qjl();
    const size_t hd = static_cast<size_t>(std::max(1, mb.hp.key_length));
    const size_t row = static_cast<size_t>(kvh) * hd;
    if ((kv_mode == KvMode::Int8 || kv_mode == KvMode::K16V8 || kv_mode == KvMode::K8V4) && (row % 64u) != 0)
      return 1e30;
    if ((kv_mode == KvMode::Q4 || kv_mode == KvMode::K8V4) && (row % 16u) != 0)
      return 1e30;
    if (kv_mode == KvMode::Q4 && has_qjl && (row % 256u) != 0)
      return 1e30;
    const KvSliceBytes sl = kv_slice_bytes(kv_mode, 0ULL, static_cast<uint64_t>(row));
    const size_t qjl_bytes = has_qjl ? static_cast<size_t>(kv_qjl_span_bytes(kv_mode, static_cast<uint64_t>(row))) : 0u;
    const size_t kv_tok_bytes = static_cast<size_t>(kv_token_dump_bytes(kv_mode, static_cast<uint64_t>(row), has_qjl));
    const int n_tok = exact_n_tok;
    const size_t pooled_tot = static_cast<size_t>(n_tok / ix_ratio) * ix_dim * sizeof(float);
    const size_t expected_shard_bytes = rk_bytes + static_cast<size_t>(n_tok) * kv_tok_bytes + pooled_tot;
    if (shard_bytes != expected_shard_bytes) return 1e30;
    double mx = 0.0;
    constexpr float kE2M1Lut[8] = {0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f};
    for (int sh = 0; sh < n_shards; ++sh) {
      const uint8_t* sx = x.data() + static_cast<size_t>(sh) * shard_bytes;
      const uint8_t* sy = y.data() + static_cast<size_t>(sh) * shard_bytes;
      auto cmp_f32 = [&](size_t off, size_t n_floats) -> bool {
        if (off + n_floats * 4u > shard_bytes) return false;
        for (size_t i = 0; i < n_floats; ++i) {
          float fa = 0.f, fb = 0.f;
          std::memcpy(&fa, sx + off + i * 4u, 4);
          std::memcpy(&fb, sy + off + i * 4u, 4);
          if (!std::isfinite(fa) || !std::isfinite(fb)) return false;
          mx = std::max(mx, std::fabs(static_cast<double>(fa) - static_cast<double>(fb)));
        }
        return true;
      };
      auto cmp_f16 = [&](size_t off, size_t n_halves) -> bool {
        if (off + n_halves * 2u > shard_bytes) return false;
        for (size_t i = 0; i < n_halves; ++i) {
          uint16_t ha = 0, hb = 0;
          std::memcpy(&ha, sx + off + i * 2u, 2);
          std::memcpy(&hb, sy + off + i * 2u, 2);
          const float fa = fp16_to_f32(ha), fb = fp16_to_f32(hb);
          if (!std::isfinite(fa) || !std::isfinite(fb)) return false;
          mx = std::max(mx, std::fabs(static_cast<double>(fa) - static_cast<double>(fb)));
        }
        return true;
      };
      auto cmp_q8 = [&](size_t q_off, size_t s_off, size_t elems) -> bool {
        if ((elems % 64u) != 0) return false;
        const size_t sc_cnt = elems / 64u;
        if (q_off + elems > shard_bytes || s_off + sc_cnt * 2u > shard_bytes) return false;
        for (size_t g = 0; g < sc_cnt; ++g) {
          uint16_t ha = 0, hb = 0;
          std::memcpy(&ha, sx + s_off + g * 2u, 2);
          std::memcpy(&hb, sy + s_off + g * 2u, 2);
          const float sa = fp16_to_f32(ha), sb = fp16_to_f32(hb);
          if (!std::isfinite(sa) || !std::isfinite(sb)) return false;
          for (size_t j = 0; j < 64u; ++j) {
            const float fa = static_cast<float>(static_cast<int8_t>(sx[q_off + g * 64u + j])) * sa;
            const float fb = static_cast<float>(static_cast<int8_t>(sy[q_off + g * 64u + j])) * sb;
            mx = std::max(mx, std::fabs(static_cast<double>(fa) - static_cast<double>(fb)));
          }
        }
        return true;
      };
      auto cmp_q4 = [&](size_t q_off, size_t s_off, size_t elems) -> bool {
        if ((elems % 16u) != 0) return false;
        const size_t q_bytes = elems / 2u;
        const size_t sc_cnt = elems / 16u;
        if (q_off + q_bytes > shard_bytes || s_off + sc_cnt > shard_bytes) return false;
        for (size_t g = 0; g < sc_cnt; ++g) {
          const uint8_t sba = sx[s_off + g], sbb = sy[s_off + g];
          const float sa = (sba == 0u) ? 0.0f : quant::nvfp::e4m3_to_f32(sba);
          const float sb = (sbb == 0u) ? 0.0f : quant::nvfp::e4m3_to_f32(sbb);
          if (!std::isfinite(sa) || !std::isfinite(sb)) return false;
          for (size_t j = 0; j < 16u; ++j) {
            const size_t eidx = g * 16u + j;
            const uint8_t ba = sx[q_off + (eidx >> 1)];
            const uint8_t bb = sy[q_off + (eidx >> 1)];
            const uint32_t na = (j & 1u) ? ((ba >> 4) & 0xfu) : (ba & 0xfu);
            const uint32_t nb = (j & 1u) ? ((bb >> 4) & 0xfu) : (bb & 0xfu);
            const float va = ((na & 8u) ? -kE2M1Lut[na & 7u] : kE2M1Lut[na & 7u]) * sa;
            const float vb = ((nb & 8u) ? -kE2M1Lut[nb & 7u] : kE2M1Lut[nb & 7u]) * sb;
            mx = std::max(mx, std::fabs(static_cast<double>(va) - static_cast<double>(vb)));
          }
        }
        return true;
      };
      auto cmp_qjl = [&](size_t qjl_off, size_t n_bytes) -> bool {
        if (n_bytes == 0u) return true;
        if ((n_bytes % static_cast<size_t>(kKvQjlBytesPerHead)) != 0 || qjl_off + n_bytes > shard_bytes) return false;
        const size_t n_heads = n_bytes / static_cast<size_t>(kKvQjlBytesPerHead);
        for (size_t h = 0; h < n_heads; ++h) {
          const size_t base = qjl_off + h * static_cast<size_t>(kKvQjlBytesPerHead);
          uint32_t hamming = 0u;
          for (size_t w = 0; w < 8u; ++w) {
            uint32_t wa = 0u, wb = 0u;
            std::memcpy(&wa, sx + base + w * 4u, 4);
            std::memcpy(&wb, sy + base + w * 4u, 4);
            uint32_t xr = wa ^ wb;
            while (xr) { xr &= (xr - 1u); ++hamming; }
          }
          float sa = 0.f, sb = 0.f;
          std::memcpy(&sa, sx + base + 8u * 4u, 4);
          std::memcpy(&sb, sy + base + 8u * 4u, 4);
          if (!std::isfinite(sa) || !std::isfinite(sb)) return false;
          mx = std::max(mx, std::fabs(static_cast<double>(sa) - static_cast<double>(sb)));
          if (hamming > 0u) {
            const double max_s = std::max(std::fabs(static_cast<double>(sa)), std::fabs(static_cast<double>(sb)));
            const double sign_err = std::max(
                (static_cast<double>(hamming) / 256.0) * max_s,
                1e-6 * static_cast<double>(hamming));
            mx = std::max(mx, sign_err);
          }
        }
        return true;
      };
      if (!cmp_f32(0, 4u * ix_dim)) return 1e30;
      size_t off = rk_bytes;
      for (int t = 0; t < n_tok; ++t) {
        const size_t k_off = off;
        const size_t v_off = k_off + static_cast<size_t>(sl.k_bytes);
        const size_t ks_off = v_off + static_cast<size_t>(sl.v_bytes);
        const size_t vs_off = ks_off + static_cast<size_t>(sl.k_scale_bytes);
        const size_t qjl_off = vs_off + static_cast<size_t>(sl.v_scale_bytes);
        bool tok_ok = false;
        switch (kv_mode) {
          case KvMode::F32:
            tok_ok = cmp_f32(k_off, row) && cmp_f32(v_off, row);
            break;
          case KvMode::F16:
            tok_ok = cmp_f16(k_off, row) && cmp_f16(v_off, row);
            break;
          case KvMode::K32V16:
            tok_ok = cmp_f32(k_off, row) && cmp_f16(v_off, row);
            break;
          case KvMode::K16V8:
            tok_ok = cmp_f16(k_off, row) && cmp_q8(v_off, vs_off, row);
            break;
          case KvMode::Int8:
            tok_ok = cmp_q8(k_off, ks_off, row) && cmp_q8(v_off, vs_off, row);
            break;
          case KvMode::K8V4:
            tok_ok = cmp_q8(k_off, ks_off, row) && cmp_q4(v_off, vs_off, row);
            break;
          case KvMode::Q4:
            tok_ok = cmp_q4(k_off, ks_off, row) && cmp_q4(v_off, vs_off, row) &&
                     cmp_qjl(qjl_off, qjl_bytes);
            break;
        }
        if (!tok_ok) return 1e30;
        off += kv_tok_bytes;
        if (t % ix_ratio == ix_ratio - 1) {
          if (!cmp_f32(off, ix_dim)) return 1e30;
          off += ix_dim * sizeof(float);
        }
      }
      if (off != shard_bytes) return 1e30;
    }
    return mx;
  };
  if (prefill_greedy_only) {
    for (size_t pi = 0; pi < prompts.size(); ++pi) {
      const auto& pr = prompts[pi];
      const auto s1 = gen_s1(eng, pr, gen);
      int r = -1;
      const std::function<std::vector<float>(int&)> start = [&](int& req) {
        req = se.open_request();
        if (req < 0) fail("prefill greedy: no free request slot");
        return se.prefill(req, pr);
      };
      const auto s4 = gen_s1(eng, pr, gen, &r, nullptr, &start);
      se.close_request(r);
      line(s4 == s1, std::format("{}: S4 prefix + S1 greedy vs all-S1 greedy: {} generated tokens {}",
                                names[pi], gen, s4 == s1 ? "identical" : "DIFFER"));
      line(s4 == greedy_refs[pi], std::format("{}: S4 prefix + S1 greedy vs supplied reference: {} generated tokens {}",
                                            names[pi], gen, s4 == greedy_refs[pi] ? "identical" : "DIFFER"));
      std::printf("tokens %s s1:", names[pi].c_str());
      for (int32_t token : s1) std::printf(" %d", token);
      std::printf("\ntokens %s s4:", names[pi].c_str());
      for (int32_t token : s4) std::printf(" %d", token);
      std::printf("\n");
      std::fflush(stdout);
    }
    print_h6_work("greedy", se.stats());
    std::printf("S4 prefix greedy check: %s (%d failures); actual free generation; full 28-segment evaluation numerical gate is separate\n",
                fails ? "FAILED" : "all passed", fails);
    return fails ? 2 : 0;
  }
  if (has(o, "hch-consumer-check")) {
    for (size_t pi = 0; pi < prompts.size(); ++pi) {
      const auto result = internal::check_hch_consumer(se, prompts[pi]);
      line(result.target_logits, names[pi] + ": HCH on/off same S4 producer last logits bit-identical");
      line(result.target_state, names[pi] + ": HCH on/off same S4 producer target state bit-identical");
      line(result.mtp_state, names[pi] + ": bounded HCH MTP vs recorded same HCH scalar replay KV bit-identical");
      line(result.pending, std::format("{}: same HCH replay position/history/{} true steps/{} pending HCH rows identical",
                                      names[pi], result.true_steps, result.pending_rows));
    }
    print_hch_work("check", se.stats());
    std::printf("S2 HCH consumer check: %s (%d failures); S1/S4 numerical quality is a separate unresolved comparison\n",
                fails ? "FAILED" : "all passed", fails);
    return fails ? 2 : 0;
  }
  for (size_t pi = 0; !ds_only && pi < prompts.size(); ++pi) {
    const auto& pr = prompts[pi];
    // 1. certain rows through the S2 tree kernels = the S1 T = 1 path (logits and state, bit for bit)
    {
      int r1 = -1;
      std::vector<std::vector<float>> l1;
      const auto g1 = gen_s1(eng, pr, 8, &r1, &l1);
      const int r2 = se.open_request();
      std::vector<std::vector<float>> l2;
      for (size_t i = 0; i < pr.size(); ++i) {
        auto z = se.step_certain(r2, pr[i]);
        if (i + 1 == pr.size()) l2.push_back(z);
      }
      for (size_t k = 0; k + 1 < g1.size(); ++k) l2.push_back(se.step_certain(r2, g1[k]));
      size_t diff = 0;
      for (size_t k = 0; k < std::min(l1.size(), l2.size()); ++k) diff += std::memcmp(l1[k].data(), l2[k].data(), l1[k].size() * 4) != 0;
      const auto a = se.dump_base_state(r1, eng.position(r1));
      const auto b = se.dump_state(r2);
      line(diff == 0 && l1.size() == l2.size() && a == b,
           std::format("{}: T=1 rows through the tree kernels vs S1: {} positions, {} logits rows differ, state {} ({} B)", names[pi], l1.size(), diff,
                       a == b ? "identical" : "DIFFERS", a.size()));
      eng.close_request(r1);
      se.close_request(r2);
    }
    // 2. Different prefix producers may use different arithmetic. Preserve the bit comparison as a diagnostic;
    // it is not an MTP correctness assertion or the numerical/greedy quality verdict of the 28-segment evaluation gate.
    {
      int r1 = -1;
      std::vector<std::vector<float>> l1;
      gen_s1(eng, pr, 1, &r1, &l1);
      const int r2 = se.open_request();
      const auto z = se.prefill(r2, pr);
      const auto a = se.dump_base_state(r1, eng.position(r1));
      const auto b = se.dump_state(r2);
      const bool same = std::memcmp(l1[0].data(), z.data(), z.size() * 4) == 0;
      ++cross_producer_checks;
      cross_producer_bit_differences += same && a == b ? 0 : 1;
      std::printf("diag %s [bit observation only; numerical quality requires the separate 28-segment evaluation gate]\n",
                  std::format("{}: cross-producer prefill ({} tokens) vs S1 T=1: last logits {}, state {}", names[pi], pr.size(),
                              same ? "identical" : "DIFFER", a == b ? "identical" : "DIFFERS").c_str());
      std::fflush(stdout);
      eng.close_request(r1);
      se.close_request(r2);
    }
    // 3. Speculative windows vs S1 T=1 generation, both starting from the same selected prefill producer.
    for (const std::string& pn : spec_pols) {
      const char* pname = pn.c_str();
      const TreePolicy pol = parse_policy(pn);
      std::vector<int> rs;
      const auto spec = gen_spec(se, {pr}, gen, pol, false, &rs, nullptr, nullptr, nullptr, nullptr, false,
                                 nullptr, nullptr, nullptr, nullptr, std::nullopt, s.lg_mode, &s.lg_mask);
      int r1 = -1;
      const bool lg_active = (s.lg_mode != LangGuardMode::Off && should_enable_lang_guard(s.lg_mode, s.lg_mask, pr));
      const std::function<std::vector<float>(int&)> start = [&](int& r) {
        r = se.open_request();
        if (r < 0) fail("spec: no free request slot for the same-prefix S1 reference");
        if (s.lg_mode != LangGuardMode::Off) se.set_slot_lang_guard(r, lg_active);
        auto z = se.prefill(r, pr);
        handoff_s1_reference(r);
        return z;
      };
      const auto ref = gen_s1(eng, pr, gen, &r1, nullptr, &start, s.lg_mode, &s.lg_mask);
      size_t first = SIZE_MAX;
      for (size_t k = 0; k < std::min(spec[0].tokens.size(), ref.size()); ++k)
        if (spec[0].tokens[k] != ref[k]) {
          first = k;
          break;
        }
      size_t banned_emitted = 0;
      if (lg_active) {
        for (int32_t tk : spec[0].tokens)
          if (s.lg_mask.is_banned(tk)) ++banned_emitted;
      }
      // the spec request may have committed past `gen` (a window's last accepted tokens): bring the S1 request to
      // the same position on the spec request's own history, then compare the committed state
      const auto hist = se.history(rs[0]);
      std::vector<int32_t> next;
      while (eng.position(r1) < se.position(rs[0])) eng.step({{r1, hist[static_cast<size_t>(eng.position(r1))], false}}, next, nullptr);
      const auto a = se.dump_base_state(r1, eng.position(r1));
      const auto b = se.dump_state(rs[0]);
      se.close_request(r1);
      r1 = -1;
      const double tpw = spec[0].windows ? static_cast<double>(spec[0].accepted + spec[0].windows) / spec[0].windows : 0;
      line(first == SIZE_MAX && a == b && banned_emitted == 0,
           std::format("{} {}: same-prefix spec greedy vs S1 T=1 greedy{} {} tokens {}; committed state after {} windows (mean {:.2f} tokens/window, {:.1f} rows) {}{}",
                       names[pi], pname, lg_active ? " [lang-guard]" : "", gen,
                       first == SIZE_MAX ? "identical" : std::format("DIFFER at {}", first), spec[0].windows, tpw,
                       spec[0].windows ? static_cast<double>(spec[0].rows) / spec[0].windows : 0.0,
                       a == b ? "identical" : "DIFFERS",
                       lg_active ? std::format(" (banned emitted {})", banned_emitted) : ""));
      if (se.has_native_mtp()) {  // Same prefill boundary, then the committed generation history as certain T=1 rows.
        // flush the spec request's waiting true steps (a draft pass 0 with its next root), then both have run the
        // steps of positions [0, n) with n = committed length
        {
          SamplerConfig gc;
          SamplerState gs;
          PhiloxDecider pd(0);
          std::vector<Decider*> dd{&pd};
          se.draft({rs[0]}, {spec[0].next_root}, {parse_policy("none")}, {&gc}, {&gs}, dd);
        }
        const auto ma = se.dump_mtp_state(rs[0]);
        const int n_mtp_a = se.mtp_committed_tokens(rs[0]);
        se.close_request(rs[0]);
        rs[0] = -1;
        const int r3 = se.open_request();
        if (r3 < 0) fail("spec: no free request slot for the same-prefix MTP reference");
        if (s.lg_mode != LangGuardMode::Off) se.set_slot_lang_guard(r3, lg_active);
        se.prefill(r3, pr);
        for (size_t k = pr.size(); k < hist.size(); ++k) se.step_certain(r3, hist[k]);
        {
          SamplerConfig gc;
          SamplerState gs;
          PhiloxDecider pd(0);
          std::vector<Decider*> dd{&pd};
          se.draft({r3}, {spec[0].next_root}, {parse_policy("none")}, {&gc}, {&gs}, dd);
        }
        const auto mb2 = se.dump_mtp_state(r3);
        const int n_mtp_b = se.mtp_committed_tokens(r3);
        se.close_request(r3);
        const bool batch_inv = s.cfg.sel.mode != kern::Mode::Default || s.cfg.sel.require_batch_invariance;
        const double diff_t1 = (n_mtp_a == n_mtp_b && n_mtp_a == static_cast<int>(hist.size()))
                                   ? mtp_kv_max_abs(ma, mb2, n_mtp_a)
                                   : 1e30;
        if (batch_inv) {
          line(ma == mb2 && diff_t1 == 0.0,
               std::format("{} {}: MTP KV of the spec run vs same-prefix certain T=1 replay: {} ({} B, {} shard(s))",
                           names[pi], pname, (ma == mb2 && diff_t1 == 0.0) ? "identical" : "DIFFERS/NON-FINITE",
                           ma.size(), se.mtp_shard_count()));
        } else {
          std::vector<int> rs_rep;
          const auto spec_rep = gen_spec(se, {pr}, gen, pol, false, &rs_rep, nullptr, nullptr, nullptr, nullptr, false,
                                         nullptr, nullptr, nullptr, nullptr, std::nullopt, s.lg_mode, &s.lg_mask);
          {
            SamplerConfig gc;
            SamplerState gs;
            PhiloxDecider pd(0);
            std::vector<Decider*> dd{&pd};
            se.draft({rs_rep[0]}, {spec_rep[0].next_root}, {parse_policy("none")}, {&gc}, {&gs}, dd);
          }
          const auto ma_rep = se.dump_mtp_state(rs_rep[0]);
          const int n_mtp_rep = se.mtp_committed_tokens(rs_rep[0]);
          se.close_request(rs_rep[0]);
          const double diff_rep = (n_mtp_a == n_mtp_rep) ? mtp_kv_max_abs(ma, ma_rep, n_mtp_a) : 1e30;
          constexpr double kDefaultMtpTol = 5e-3;
          const bool ok_def = !ma.empty() && ma.size() == mb2.size() && ma.size() == ma_rep.size() &&
                              spec[0].tokens == spec_rep[0].tokens &&
                              diff_t1 <= kDefaultMtpTol && diff_rep <= kDefaultMtpTol;
          line(ok_def,
               std::format("{} {}: MTP KV default-mode check (vs T=1 max_abs {:.2e}, same-shape replay max_abs {:.2e}, {} B, {} shard(s))",
                           names[pi], pname, diff_t1, diff_rep, ma.size(), se.mtp_shard_count()));
        }
      }
      if (r1 >= 0) se.close_request(r1);
      if (rs[0] >= 0) se.close_request(rs[0]);
    }
  }
  // 1c. request-slot snapshot (S6 conversation reuse): prompt P -> save_slot -> load_slot into another slot ->
  // continue_slot + prefill X -> spec greedy; against P + X in one go: tokens, committed state and MTP KV bit for bit
  for (size_t pi = 0; !ds_only && pi < prompts.size(); ++pi) {
    const TreePolicy pol = parse_policy(spec_pols.front());
    const auto& P = prompts[pi];
    const std::vector<int32_t> X(P.begin(), P.begin() + static_cast<std::ptrdiff_t>(std::min<size_t>(12, P.size())));  // a known turn
    std::vector<int32_t> PX = P;
    PX.insert(PX.end(), X.begin(), X.end());
    std::vector<int> ra, rb;
    const bool lg_px = (s.lg_mode != LangGuardMode::Off && should_enable_lang_guard(s.lg_mode, s.lg_mask, PX));
    const auto ref = gen_spec(se, {PX}, gen, pol, false, &ra, nullptr, nullptr, nullptr, nullptr, false,
                              nullptr, nullptr, nullptr, nullptr, std::nullopt, s.lg_mode, &s.lg_mask);
    const auto sref = se.dump_state(ra[0]), mref = se.dump_mtp_state(ra[0]);
    const int n_mtp_ref = se.mtp_committed_tokens(ra[0]);
    se.close_request(ra[0]);
    const int a = se.open_request();
    if (s.lg_mode != LangGuardMode::Off) se.set_slot_lang_guard(a, lg_px);
    se.prefill(a, P);
    const auto snap = se.save_slot(a);
    const int hold = se.open_request();  // keeps another slot busy: the restore lands in a different slot than the save
    se.close_request(a);
    const int filler = se.open_request();  // takes a's slot back
    const std::function<std::vector<float>(size_t, int&)> start = [&](size_t, int& r) {
      r = se.open_request();
      if (r < 0) fail("spec: no free request slot for the snapshot check (needs --max-requests >= 3)");
      se.load_slot(r, snap);
      if (s.lg_mode != LangGuardMode::Off) se.set_slot_lang_guard(r, lg_px);
      se.continue_slot(r, X.front());
      return se.prefill(r, X);
    };
    const auto got = gen_spec(se, {PX}, gen, pol, false, &rb, nullptr, nullptr, nullptr, nullptr, false, &start,
                              nullptr, nullptr, nullptr, std::nullopt, s.lg_mode, &s.lg_mask);
    const bool tok_ok = got[0].tokens == ref[0].tokens;
    const bool st_ok = se.dump_state(rb[0]) == sref;
    const auto mgot = se.dump_mtp_state(rb[0]);
    const int n_mtp_got = se.mtp_committed_tokens(rb[0]);
    const bool m_exact = (mgot == mref);
    const bool batch_inv = s.cfg.sel.mode != kern::Mode::Default || s.cfg.sel.require_batch_invariance;
    constexpr double kDefaultMtpTol = 5e-3;
    const bool has_mtp = se.has_native_mtp();
    const double m_diff = has_mtp ? ((n_mtp_ref == n_mtp_got) ? mtp_kv_max_abs(mref, mgot, n_mtp_ref) : 1e30) : 0.0;
    const bool m_ok = !has_mtp
                          ? (mref.empty() && mgot.empty())
                          : (batch_inv ? (m_exact && m_diff == 0.0)
                                       : (!mref.empty() && mref.size() == mgot.size() && m_diff <= kDefaultMtpTol));
    line(tok_ok && st_ok && m_ok,
         std::format("{} {}: snapshot after {} tokens ({} B, slot {} -> {}) + {}-token turn + {} spec tokens vs one go: tokens {}, state {}, MTP KV {}",
                     names[pi], spec_pols.front(), P.size(), snap.bytes.size(), a, rb[0], X.size(), gen, tok_ok ? "identical" : "DIFFER",
                     st_ok ? "identical" : "DIFFERS",
                     !has_mtp ? std::string("none")
                              : ((m_exact && m_diff == 0.0)
                                     ? std::string("identical")
                                     : (batch_inv ? std::string("DIFFERS/NON-FINITE")
                                                  : std::format("max_abs {:.2e} ({})", m_diff, m_ok ? "within tol" : "EXCEEDS TOL")))));
    se.close_request(rb[0]);
    se.close_request(hold);
    se.close_request(filler);
  }
  // 3b. sampling (T = 1, top-k 8): sampled multi-draft trees and deterministic trees with rejections, residual draws
  // and sampler-state commits; start from the same selected prefill producer, then replay only the generated history with S1 T=1
  for (size_t pi = 0; ((!ds_only && !spec_only) || sampling_state_only) && pi < prompts.size(); ++pi) {
    SamplerConfig c;
    c.temperature = 1.f;
    c.top_k = 8;
    c.seed = 11 + pi;
    for (const char* pname : {"sampled8d3b2", "tree8d4b3"}) {
      std::vector<int> rs;
      const auto spec = gen_spec(se, {prompts[pi]}, gen, parse_policy(pname), false, &rs, nullptr, nullptr, &c);
      const auto& hist = se.history(rs[0]);
      const int r1 = se.open_request();
      if (r1 < 0) fail("spec: no free request slot for the same-prefix sampled-state reference");
      se.prefill(r1, prompts[pi]);  // same prompt producer; isolate commit/rejection state from S4-vs-T1 prefix numerics
      handoff_s1_reference(r1);
      std::vector<int32_t> next;
      for (size_t k = prompts[pi].size(); k < hist.size(); ++k) eng.step({{r1, hist[k], false}}, next, nullptr);
      const auto a = se.dump_base_state(r1, eng.position(r1));
      const auto b = se.dump_state(rs[0]);
      const double tpw = spec[0].windows ? static_cast<double>(spec[0].accepted + spec[0].windows) / spec[0].windows : 0;
      line(a == b, std::format("{} {} T=1 top-k 8: {} windows, {:.2f} tokens/window; committed state vs same-prefix S1 replay at {} committed tokens: {}",
                               names[pi], pname, spec[0].windows, tpw, hist.size(), a == b ? "identical" : "DIFFERS"));
      se.close_request(r1);
      se.close_request(rs[0]);
    }
  }
  // 3c. GPU device sampler: the same sampled generations with the walk (and sampled drafts) on the device must give the
  // host sampler's tokens exactly (same Philox numbers, same decisions), reading VerifyOut instead of logits rows
  for (size_t pi = 0; !mtp_only && !spec_only && !p4_n2_only && !sampling_state_only && pi < prompts.size(); ++pi) {
    SamplerConfig c1;
    c1.temperature = 1.f;
    c1.top_k = 8;
    c1.seed = 21 + pi;
    SamplerConfig c2;  // top-p / min-p / penalties, no top-k
    c2.temperature = 0.7f;
    c2.top_p = 0.9f;
    c2.min_p = 0.05f;
    c2.repeat_penalty = 1.1f;
    c2.presence_penalty = 0.1f;
    c2.seed = 31 + pi;
    SamplerConfig c3;  // greedy with penalties (not plain greedy: the sampler path)
    c3.repeat_penalty = 1.3f;
    c3.frequency_penalty = 0.2f;
    SamplerConfig c4;  // a grammar mask per node state (synthetic stand-in for S6), sampled
    c4.temperature = 0.8f;
    c4.top_k = 20;
    c4.seed = 51 + pi;
    c4.grammar = std::make_shared<SyntheticGrammar>(mb.hp.n_vocab);
    SamplerConfig c5 = c3;  // same greedy host rule, now through the device walk
    c5.relax_r = 0.3f;
    SamplerConfig c6 = c5;
    c6.relax_r_prose = 0.1f;
    c6.prose = ProseTable::from_model(mf);
    const bool allow_relax = s.cfg.sel.mode == kern::Mode::Default && !s.cfg.sel.require_batch_invariance;
    for (const SamplerConfig* c : {&c1, &c2, &c3, &c4, &c5, &c6}) {
      if (c->relaxed() && !allow_relax) {
        std::printf("skip %s %s: relaxed acceptance is lossy (disabled in exact/reproducible mode)\n",
                    names[pi].c_str(), c->describe().c_str());
        std::fflush(stdout);
        continue;
      }
      for (const std::string& pn : ds_pols) {
        const char* pname = pn.c_str();
        if (c->greedy() && parse_policy(pn).kind == ProposalMode::Sampled) continue;  // sampled drafts need T > 0
        const auto host = gen_spec(se, {prompts[pi]}, gen, parse_policy(pname), false, nullptr, nullptr, nullptr, c, nullptr, false);
        const auto dev = gen_spec(se, {prompts[pi]}, gen, parse_policy(pname), false, nullptr, nullptr, nullptr, c, nullptr, true);
        size_t first = SIZE_MAX;
        for (size_t k = 0; k < std::min(host[0].tokens.size(), dev[0].tokens.size()); ++k)
          if (host[0].tokens[k] != dev[0].tokens[k]) {
            first = k;
            break;
          }
        const bool ok = first == SIZE_MAX && host[0].tokens.size() == dev[0].tokens.size() &&
                        host[0].relaxed == dev[0].relaxed && host[0].prose_windows == dev[0].prose_windows;
        const double hw = host[0].windows ? 1.0 / host[0].windows : 0, dw = dev[0].windows ? 1.0 / dev[0].windows : 0;
        line(ok, std::format("{} {} {}: device sampler vs host sampler {} tokens {} ({} / {} windows); per window read-back {:.1f} KB vs {:.0f} KB, "
                             "after-graph host {:.2f} vs {:.2f} ms, sampler kernels {:.3f} ms",
                             names[pi], pname, c->describe(), gen, ok ? "identical" : std::format("DIFFER at {}", first), dev[0].windows, host[0].windows,
                             static_cast<double>(dev[0].d2h_bytes) * dw / 1e3, static_cast<double>(host[0].d2h_bytes) * hw / 1e3,
                             (dev[0].post_ms + dev[0].host_ms) * dw, (host[0].post_ms + host[0].host_ms) * hw, dev[0].sampler_gpu_ms * dw));
      }
    }
  }
  // 3d. the drafter's rows do not depend on how many rows its pass holds: the root's 8 best children drafted in
  // one pass of 8 rows, then on a fresh request in 8 passes of one row - every logits row bit for bit
  if (se.has_native_mtp() && (mtp_only || !ds_only) && !spec_only && !p4_n2_only && !sampling_state_only) {
    if (s.cfg.sel.mode == kern::Mode::Default && !s.cfg.sel.require_batch_invariance) {
      std::printf("skip MTP drafter rows 8-vs-1 bit-identity check (default mode allows non-batch-invariant fast paths)\n");
      std::fflush(stdout);
    } else {
    const auto rows_of = [&](bool one_pass) {
      const int r = se.open_request();
      const auto z = se.prefill(r, prompts[0]);
      DraftTree t;
      t.root_pos = static_cast<int32_t>(prompts[0].size());
      t.nodes.push_back(DraftNode{});
      t.nodes[0].token = argmax_of(z);
      const auto q0 = se.drafter_logits(r, t, {0})[0];
      std::vector<std::pair<float, int32_t>> best;
      for (int32_t k = 0; k < static_cast<int32_t>(q0.size()); ++k) best.push_back({q0[static_cast<size_t>(k)], k});
      std::partial_sort(best.begin(), best.begin() + 8, best.end(), [](const auto& a, const auto& b) { return a.first > b.first; });
      std::vector<int32_t> kids;
      for (int k = 0; k < 8; ++k) {
        DraftNode n;
        n.token = best[static_cast<size_t>(k)].second;
        n.parent = 0;
        n.depth = 1;
        n.id = k + 1;
        t.nodes.push_back(n);
        t.nodes[0].children.push_back(k + 1);
        kids.push_back(k + 1);
      }
      std::vector<std::vector<float>> out;
      if (one_pass) {
        out = se.drafter_logits(r, t, kids);
      } else {
        for (int32_t v : kids) out.push_back(se.drafter_logits(r, t, {v})[0]);
      }
      se.close_request(r);
      return out;
    };
    const auto a = rows_of(true), b = rows_of(false);
    size_t diff_rows = 0;
    for (size_t k = 0; k < a.size(); ++k) diff_rows += a[k] == b[k] ? 0 : 1;
    line(diff_rows == 0, std::format("MTP drafter rows: 8 children in one pass vs 8 passes of one row: {} of 8 rows differ", diff_rows));
    }
  }
  // 4. N = 2: two prompts in the same windows = each alone (tokens)
  if (prompts.size() >= 2 && !mtp_only && !spec_only && !p4_n2_only && !sampling_state_only) {
    const bool batch_invariant = s.cfg.sel.mode != kern::Mode::Default || s.cfg.sel.require_batch_invariance;
    if (!ds_only) {
      const TreePolicy pol = parse_policy(n2_pol);
      const auto both = gen_spec(se, {prompts[0], prompts[1]}, gen, pol, false);
      const auto a0 = gen_spec(se, {prompts[0]}, gen, pol, false);
      const auto a1 = gen_spec(se, {prompts[1]}, gen, pol, false);
      const auto s1_same_prefix = [&](const std::vector<int32_t>& pr) {
        int r = -1;
        const std::function<std::vector<float>(int&)> start = [&](int& req) {
          req = se.open_request();
          if (req < 0) fail("spec: no free request slot for the N=2 same-prefix S1 reference");
          auto z = se.prefill(req, pr);
          handoff_s1_reference(req);
          return z;
        };
        const auto out = gen_s1(eng, pr, gen, &r, nullptr, &start);
        se.close_request(r);
        return out;
      };
      const auto s0 = s1_same_prefix(prompts[0]), s1 = s1_same_prefix(prompts[1]);
      line(both[0].tokens == a0[0].tokens && both[1].tokens == a1[0].tokens && a0[0].tokens == s0 && a1[0].tokens == s1,
           std::format("N=2 {}: {} + {} together = each alone = same-prefix S1 greedy ({} tokens)", n2_pol, names[0], names[1], gen));
    }
    // GPU device sampler with two requests in one window: device = host sampler for both, and the first request's tokens are
    // those it gets alone (its Philox seed is the same; the second request's seed depends on its place in the batch)
    SamplerConfig c;
    c.temperature = 0.8f;
    c.top_k = 20;
    c.top_p = 0.95f;
    c.seed = 41;
    for (const std::string& pn : ds_pols) {
      const char* pname = pn.c_str();
      const TreePolicy pp = parse_policy(pn);
      const auto dev2 = gen_spec(se, {prompts[0], prompts[1]}, gen, pp, false, nullptr, nullptr, nullptr, &c, nullptr, true);
      const auto host2 = gen_spec(se, {prompts[0], prompts[1]}, gen, pp, false, nullptr, nullptr, nullptr, &c, nullptr, false);
      const auto dev1 = gen_spec(se, {prompts[0]}, gen, pp, false, nullptr, nullptr, nullptr, &c, nullptr, true);
      const bool same = dev2[0].tokens == host2[0].tokens && dev2[1].tokens == host2[1].tokens;
      const bool inv = dev2[0].tokens == dev1[0].tokens;
      line(same && (!batch_invariant || inv),
           std::format("N=2 {} {}: device sampler = host sampler for both requests {}, first request together = alone {}{}", pname,
                       c.describe(), same ? "yes" : "NO", inv ? "yes" : "NO",
                       batch_invariant ? "" : " (informational in default mode)"));
    }
  }
  // 4b. is deterministic: both requests must match their host walk and their own standalone generation,
  // including the per-window prose decisions. Select separately so the frozen N=1 device-sampler checks need not be repeated.
  if (p4_n2_only) {
    const TreePolicy pol = parse_policy(n2_pol);
    if (!se.has_drafter() || pol.kind != ProposalMode::Deterministic)
      fail("check --p4-n2-only needs the MTP drafter and a deterministic --n2-policy");
    const auto prose_table = ProseTable::from_model(mf);
    if (!prose_table) fail("check --p4-n2-only needs the model vocabulary for the prose rule");
    struct P4Run {
      std::vector<GenOut> out;
      std::vector<std::vector<uint8_t>> prose;
    };
    const auto equal = [](const P4Run& a, size_t ai, const P4Run& b, size_t bi) {
      const auto& x = a.out[ai];
      const auto& y = b.out[bi];
      return x.tokens == y.tokens && x.relaxed == y.relaxed && x.prose_windows == y.prose_windows &&
             x.windows == y.windows && a.prose[ai] == b.prose[bi];
    };
    for (int mode = 0; mode < 2; ++mode) {
      SamplerConfig c;
      c.repeat_penalty = 1.3f;
      c.frequency_penalty = 0.2f;
      c.relax_r = 0.3f;
      if (mode) {
        c.relax_r_prose = 0.1f;
        c.prose = prose_table;
      }
      const auto run = [&](const std::vector<std::vector<int32_t>>& pr, bool device) {
        P4Run r;
        r.out = gen_spec(se, pr, gen, pol, false, nullptr, nullptr, nullptr, &c, nullptr, device, nullptr, &r.prose);
        return r;
      };
      const auto host2 = run(prompts, false), dev2 = run(prompts, true);
      for (size_t i = 0; i < 2; ++i) {
        const auto host1 = run({prompts[i]}, false), dev1 = run({prompts[i]}, true);
        const bool same = equal(host2, i, dev2, i), hi = equal(host2, i, host1, 0), di = equal(dev2, i, dev1, 0);
        line(same && hi && di,
             std::format("P4 N=2 {} {} request {} ({}): host=device {}, host together=alone {}, device together=alone {}; "
                         "{} tokens; relaxed H2/D2/H1/D1 {}/{}/{}/{}; prose windows {}/{}/{}/{}; per-window prose trace included",
                         n2_pol, c.describe(), i, names[i], same ? "yes" : "NO", hi ? "yes" : "NO", di ? "yes" : "NO", gen,
                         host2.out[i].relaxed, dev2.out[i].relaxed, host1.out[0].relaxed, dev1.out[0].relaxed,
                         host2.out[i].prose_windows, dev2.out[i].prose_windows, host1.out[0].prose_windows, dev1.out[0].prose_windows));
      }
      if (mode) {
        const size_t together = std::min(dev2.prose[0].size(), dev2.prose[1].size());
        size_t different = 0;
        for (size_t w = 0; w < together; ++w) different += dev2.prose[0][w] != dev2.prose[1][w] ? 1 : 0;
        line(different > 0, std::format("P4 N=2 prose isolation coverage: requests chose different R in {} of {} shared windows "
                                       "(must be nonzero; use a prose/code prompt pair)", different, together));
      }
    }
  }
  print_h6_work("check", se.stats());
  std::printf("S2 check: %s (%d failure%s); algorithm/commit/reuse checks only\n",
              fails ? "FAILED" : "all passed", fails, fails == 1 ? "" : "s");
  if (cross_producer_checks)
    std::printf("Cross-producer bit diagnostic: %d/%d differ; numerical quality NOT ASSESSED here (full TF KL <= 0.001 + greedy gate required).\n",
                cross_producer_bit_differences, cross_producer_checks);
  return fails ? 2 : 0;
  };
  if (auto* pipeline = internal::pipeline_of(se)) return run(*pipeline);
  return run(se.base());
}

// ---- diag: first difference between the S1 T = 1 path and S2 certain rows ----------------------------------------------
float elem(const SpecEngine::StatePart& p, size_t i) {
  if (p.elem_bytes == 1) return static_cast<float>(static_cast<int8_t>(p.bytes[i]));  // int8 KV codes (VX_KV_INT8)
  if (p.elem_bytes == 2) {
    uint16_t h;
    std::memcpy(&h, p.bytes.data() + 2 * i, 2);
    const uint32_t s = (h & 0x8000u) << 16, e = (h >> 10) & 0x1f, m = h & 0x3ff;
    uint32_t bits;
    if (e == 0) bits = s;  // (subnormals as 0: diagnosis only)
    else if (e == 31) bits = s | 0x7f800000u | (m << 13);
    else bits = s | ((e + 112) << 23) | (m << 13);
    float f;
    std::memcpy(&f, &bits, 4);
    return f;
  }
  float f;
  std::memcpy(&f, p.bytes.data() + 4 * i, 4);
  return f;
}
int cmd_diag(const std::vector<std::string>& pos, const Opt& o) {
  if (pos.empty() || !has(o, "prompts")) fail("usage: vx-spec diag M.gguf --prompts F [--tokens N]");
  const auto mf = gguf::ModelFiles::open(pos[0]);
  const auto mb = model::bind_qwen4exp(mf);
  const auto pfiles_d = split(get(o, "prompts"), ',');
  if (pfiles_d.empty()) fail("diag: no prompt files specified");
  const auto pr = read_ids(pfiles_d[0]);
  if (pr.empty()) fail("diag: prompt {} is empty", pfiles_d[0]);
  const int req_tokens = parse_strict_int(get(o, "tokens", "4"), "--tokens");
  if (req_tokens < 0) fail("diag: --tokens must be >= 0 (got {})", req_tokens);
  const int ntok = std::min<int>(req_tokens, static_cast<int>(pr.size()));
  const int show_lim = parse_strict_int(get(o, "show", "12"), "--show");
  if (show_lim < 0) fail("diag: --show must be >= 0 (got {})", show_lim);
  Setup s = setup(o, pr.size(), 8, 1);
  s.sc.drafter.clear();  // main path only
  s.sc.draft_vocab.clear();
  s.sc.allow_dflash2 = false;
  s.sc.diag_s1 = parse_strict_int(get(o, "s1-mask", "0"), "--s1-mask");
  if (s.sc.diag_s1 < 0) fail("diag: --s1-mask must be >= 0 (got {})", s.sc.diag_s1);
  std::printf("diag: S1 kernels in place of S2's: mask %d (1 gdn conv, 2 gdn step, 4 qsa, 8 ple, 16 moe plan)\n", s.sc.diag_s1);
  std::printf("gdn fork: a/b + z beside qkv + conv for R buckets mask %d (1 / 2 / 4 / 8)\n", s.sc.gdn_fork);
  std::printf("qsa fork: k, v, indexer beside q + ring after the prep, mask %d; shared fork: shared down / MTP shared on its stream, mask %d\n",
              s.sc.qsa_fork, s.sc.shared_fork);
  SpecEngine se(mf, mb, s.cfg, s.sc);
  std::printf("%s", se.report().c_str());
  gpu::Engine& eng = se.base();
  const int r1 = eng.open_request();
  const int r2 = se.open_request();
  for (int t = 0; t < ntok; ++t) {
    std::vector<int32_t> next;
    std::vector<std::vector<float>> lg;
    eng.step({{r1, pr[static_cast<size_t>(t)], true}}, next, &lg);
    const auto z2 = se.step_certain(r2, pr[static_cast<size_t>(t)]);
    size_t nd = 0;
    double md = 0;
    for (size_t i = 0; i < z2.size(); ++i)
      if (std::memcmp(&lg[0][i], &z2[i], 4) != 0) ++nd, md = std::max(md, std::fabs(static_cast<double>(lg[0][i]) - z2[i]));
    std::printf("token %d (pos %d): logits %zu / %zu differ, max |diff| %.3g\n", pr[static_cast<size_t>(t)], t, nd, z2.size(), md);
    const auto a = se.state_parts(r1, t + 1), b = se.state_parts(r2, t + 1);
    int shown = 0;
    for (size_t k = 0; k < a.size(); ++k) {
      if (a[k].bytes == b[k].bytes) continue;
      const size_t n = a[k].bytes.size() / static_cast<size_t>(a[k].elem_bytes);
      size_t diff = 0, first = SIZE_MAX;
      double mx = 0;
      for (size_t i = 0; i < n; ++i) {
        const float x = elem(a[k], i), y = elem(b[k], i);
        if (std::memcmp(a[k].bytes.data() + i * a[k].elem_bytes, b[k].bytes.data() + i * b[k].elem_bytes, static_cast<size_t>(a[k].elem_bytes))) {
          ++diff;
          if (first == SIZE_MAX) first = i;
          mx = std::max(mx, std::fabs(static_cast<double>(x) - y));
        }
      }
      std::printf("  %-22s %zu / %zu elements differ (first %zu: s1 %.9g s2 %.9g), max |diff| %.3g\n", a[k].name.c_str(), diff, n, first,
                  first == SIZE_MAX ? 0.0 : elem(a[k], first), first == SIZE_MAX ? 0.0 : elem(b[k], first), mx);
      if (++shown >= show_lim) break;
    }
    if (!shown) std::printf("  state: every part identical\n");
    std::fflush(stdout);
  }
  return 0;
}

// ---- bench ---------------------------------------------------------------------------------------------------------
// local time with the offset as +HH:MM (the harness parses it with Python's fromisoformat)
std::string iso_now() {
  const std::time_t t = std::time(nullptr);
  std::tm tm{};
#if defined(_WIN32)
  localtime_s(&tm, &t);
#else
  localtime_r(&t, &tm);
#endif
  char b[40];
  std::strftime(b, sizeof b, "%Y-%m-%dT%H:%M:%S%z", &tm);
  std::string s = b;
  if (s.size() >= 5) s.insert(s.size() - 2, ":");
  return s;
}

static double g_last_bench_tps = 0.0;
static double g_last_bench_ms_win = 0.0;
static double g_last_bench_tok_win = 0.0;
static std::vector<std::string> g_last_bench_lossy;

static std::string norm_lossy_name(std::string s) {
  for (char& c : s) {
    if (c == '-') c = '_';
    else if (c >= 'A' && c <= 'Z') c = static_cast<char>(c - 'A' + 'a');
  }
  return s;
}

static bool is_allow_lossy_search(const Opt& o) {
  if (has(o, "allow-lossy-search")) {
    const std::string v = get(o, "allow-lossy-search", "1");
    return v != "0" && v != "false" && v != "off";
  }
  if (const char* ev = std::getenv("VX_ALLOW_LOSSY_SEARCH"); ev && *ev) {
    return std::atoi(ev) > 0;
  }
  return false;
}

struct CachedProfile {
  std::string winner_name;
  std::string winner_s3_add;
  double winner_tps = 0.0;
  double winner_ms_win = 0.0;
  double winner_tok_win = 0.0;
};

static std::string strip_auto_policy_tokens(const std::string& s3) {
  std::string out;
  size_t pos = 0;
  while (pos <= s3.size()) {
    const size_t semi = s3.find(';', pos);
    const std::string tok = (semi == std::string::npos) ? s3.substr(pos) : s3.substr(pos, semi - pos);
    if (!tok.empty() && tok.rfind("auto_policy=", 0) != 0) {
      if (!out.empty()) out += ";";
      out += tok;
    }
    if (semi == std::string::npos) break;
    pos = semi + 1;
  }
  return out;
}

static std::filesystem::path profile_cache_path(const std::string& model_path, const Opt& o, const std::string& base_s3, std::string* out_sig = nullptr) {
  if (has(o, "profile-cache")) return std::filesystem::path(get(o, "profile-cache"));
  if (const char* ec = std::getenv("VX_PROFILE_CACHE"); ec && *ec) return std::filesystem::path(ec);

  probe::Options po;
  po.measure_memory = false;
  po.measure_links = false;
  auto pr = probe::probe_host(po);
  probe::probe_gpus(pr, po);

  int dev_idx = 0;
  if (has(o, "device")) {
    dev_idx = parse_strict_int(get(o, "device"), "--device");
    if (dev_idx < 0 || dev_idx > 1024) fail("--device {}: expected value in [0, 1024]", dev_idx);
  }
  std::string gpu_name = "gpu";
  uint64_t vram_gb = 0;
  int pcie_w = 0;
  if (dev_idx >= 0 && static_cast<size_t>(dev_idx) < pr.gpus.size()) {
    gpu_name = pr.gpus[dev_idx].name;
    vram_gb = (pr.gpus[dev_idx].vram_total + (1ULL << 29)) >> 30;
    pcie_w = pr.gpus[dev_idx].pcie_width;
  }
  std::string gpu_san;
  for (char c : gpu_name) {
    if ((c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || (c >= '0' && c <= '9')) gpu_san += c;
    else if (!gpu_san.empty() && gpu_san.back() != '_') gpu_san += '_';
  }
  while (!gpu_san.empty() && gpu_san.back() == '_') gpu_san.pop_back();
  if (gpu_san.empty()) gpu_san = "gpu";

  const std::string model_base = std::filesystem::path(model_path).filename().string();
  const std::string clean_s3 = strip_auto_policy_tokens(base_s3);
  const std::string stages_str = get(o, "stages");
  const size_t n_stages = stages_str.empty() ? 1 : split(stages_str, ',').size();
  const int n_sys_pkgs = std::max(1, pr.cpu.packages);
  const size_t n_sys_nodes = std::max<size_t>(1, pr.mem.nodes.size());
  const std::string sig = std::format(
      "{}|{}|{}|{}g|x{}|{}s_{}n|stages={}|split={}|scpus={}|svram={}|sram={}|vram={}|ram={}|mode={}|kv={}|optin={}|lossy_search={}|verify={}|relax={}|gen={}|drafter={}|pol={}|s3={}|rows={}|ctx={}|dis={}|nr={}",
      platform::build_id(), model_base, gpu_san, vram_gb, pcie_w, n_sys_pkgs, n_sys_nodes,
      stages_str, get(o, "split"), get(o, "stage-cpus"),
      get(o, "stage-expert-vram-gb"), get(o, "stage-expert-ram-gb"),
      get(o, "expert-vram-gb"), get(o, "expert-ram-gb"),
      get(o, "mode"), get(o, "kv"), get(o, "opt-in"), is_allow_lossy_search(o) ? "1" : "0",
      get(o, "verify", "1") != "0" ? "1" : "0", get(o, "relax"), get(o, "gen"), get(o, "drafter"),
      get(o, "policies"), clean_s3, get(o, "rows"), get(o, "max-context"),
      get(o, "disable", ""), is_no_relax(o) ? "1" : "0");
  if (out_sig) *out_sig = sig;

  uint64_t h = 0xcbf29ce484222325ULL;
  for (unsigned char c : sig) {
    h ^= static_cast<uint64_t>(c);
    h *= 0x100000001b3ULL;
  }
  const std::string pp_tag = n_stages > 1 ? std::format("_pp{}", n_stages) : std::string();
  const std::string fname = std::format("profile_{}_{}g{}_{:012x}.cfg", gpu_san, vram_gb, pp_tag, h & 0xffffffffffffULL);
  std::filesystem::path dir;
  if (const char* cd = std::getenv("VX_PROBE_CACHE_DIR"); cd && *cd) {
    dir = std::filesystem::path(cd);
  } else if (const char* xdg = std::getenv("XDG_CACHE_HOME"); xdg && *xdg) {
    dir = std::filesystem::path(xdg) / "voltaxceed";
  } else if (const char* home = std::getenv("HOME"); home && *home) {
    dir = std::filesystem::path(home) / ".cache" / "voltaxceed";
  } else if (const char* la = std::getenv("LOCALAPPDATA"); la && *la) {
    dir = std::filesystem::path(la) / "voltaxceed";
  } else if (const char* up = std::getenv("USERPROFILE"); up && *up) {
    dir = std::filesystem::path(up) / ".cache" / "voltaxceed";
  } else {
    return {};
  }
  return dir / fname;
}

static bool load_profile_cache(const std::filesystem::path& p, const std::string& want_sig, CachedProfile& cp) {
  if (p.empty()) return false;
  std::ifstream in(p);
  if (!in.is_open()) return false;
  std::string line;
  std::string found_sig;
  while (std::getline(in, line)) {
    const size_t eq = line.find('=');
    if (eq == std::string::npos) continue;
    const std::string k = line.substr(0, eq);
    const std::string v = line.substr(eq + 1);
    if (k == "winner_name") cp.winner_name = v;
    else if (k == "winner_s3_add") cp.winner_s3_add = v;
    else if (k == "winner_tps") cp.winner_tps = std::atof(v.c_str());
    else if (k == "winner_ms_win") cp.winner_ms_win = std::atof(v.c_str());
    else if (k == "winner_tok_win") cp.winner_tok_win = std::atof(v.c_str());
    else if (k == "sig") found_sig = v;
  }
  return !cp.winner_name.empty() && !cp.winner_s3_add.empty() && (want_sig.empty() || found_sig == want_sig);
}

int bench_one(const std::vector<std::string>& pos, const Opt& o, const gguf::ModelFiles& mf, const model::ModelBinding& mb) {
  if (pos.empty() || !has(o, "prompts")) fail("usage: vx-spec bench M.gguf --prompts F1,F2.. --drafter F [--policies ...] [--gen N]");
  std::vector<std::vector<int32_t>> prompts;
  std::vector<std::string> names;
  size_t longest = 0;
  const auto prompt_files = split(get(o, "prompts"), ',');
  for (const auto& f : prompt_files) {
    auto ids = read_ids(f);
    if (ids.empty()) fail("bench: prompt {} is empty", f);
    prompts.push_back(std::move(ids));
    names.push_back(base_name(f));
    longest = std::max(longest, prompts.back().size());
  }
  if (prompts.empty()) fail("bench: no prompt files specified");
  const int gen = parse_strict_int(get(o, "gen", "128"), "--gen");
  if (gen < 1) fail("bench: --gen must be >= 1 (got {})", gen);
  const bool natural_eos = has(o, "stop-ids");
  static const bool no_eos_stop = [] { const char* s = std::getenv("VX_NO_EOS_STOP"); return s && std::atoi(s) > 0; }();
  const bool stop_none = no_eos_stop || get(o, "stop-ids") == "none";
  std::vector<int32_t> stop_ids;
  if (!stop_none) {
    for (const auto& id : split(get(o, "stop-ids"), ',')) {
      const int32_t token = parse_strict_int(id, "--stop-ids");
      if (token < 0 || token >= mb.hp.n_vocab) fail("bench: stop token {} outside the vocabulary", token);
      stop_ids.push_back(token);
    }
  }
  const std::string tokens_prefix = get(o, "tokens-out");
  const bool fast_no_s1_bench = has(o, "no-s1") && get(o, "mode", "default") == "default" && get(o, "verify", "0") == "0" && !has(o, "batch");
  const std::string dflt_pf_route = (fast_no_s1_bench && longest <= 128 && !has(o, "prefill") && !has(o, "prefill-ws-mb")) ? "certain" : "existing";
  const std::string route_name = get(o, "prefill-route", dflt_pf_route);
  if (route_name != "existing" && route_name != "certain" && route_name != "s4") fail("bench --prefill-route must be existing, certain, or s4");
  const PrefillRoute prefill_route = route_name == "certain" ? PrefillRoute::CertainChain : (route_name == "s4" ? PrefillRoute::S4 : PrefillRoute::Existing);
  if (has(o, "tokens-out") && (!natural_eos || tokens_prefix.empty()))
    fail("bench --tokens-out requires --stop-ids and a nonempty prefix");
  if (natural_eos && (gen < 1 || (stop_ids.empty() && !stop_none) || prompts.empty() ||
      std::any_of(prompts.begin(), prompts.end(), [](const auto& p) { return p.empty(); }) ||
      prefill_route != PrefillRoute::CertainChain || !has(o, "no-s1") ||
      has(o, "batch") || has(o, "warm") || has(o, "s1-after") ||
      (has(o, "tokens-out") && split(get(o, "policies", "none,chain1,chain2,chain3,chain4,tree4,tree8,tree16,tree32"), ',').size() != 1) ||
      get(o, "dsampler", "0") != "0"))
    fail("bench --stop-ids requires nonempty prompts/stops, gen >= 1, one policy, serial host sampling, --no-s1 and --prefill-route certain; no warm/S1-after");
  if (has(o, "no-prefill") && prefill_route != PrefillRoute::CertainChain)
    fail("bench --no-prefill requires --prefill-route certain (registered S4 hooks remain active)");
  Setup s = setup(o, longest, gen, static_cast<int>(prompts.size()));
  init_lang_guard(mf, mb.hp.n_vocab, o, s);
  if ((s.cfg.sel.mode == kern::Mode::Default || s.cfg.sel.lossless_preset) && !s.cfg.sel.verify) {
    namespace fs = std::filesystem;
    const fs::path mp(pos[0]);
    const fs::path model_dir = mp.parent_path();
    auto pick_existing = [](const std::vector<std::string>& cands) -> std::string {
      std::error_code ec;
      for (const auto& p : cands) {
        if (!p.empty() && fs::exists(p, ec) && fs::is_regular_file(p, ec)) return p;
      }
      return "";
    };
    const fs::path cdir = platform::cache_dir();
    const fs::path edir = executable_dir();
    auto add_asset_cands = [&](std::vector<std::string>& out, const fs::path& d_dir,
                               std::initializer_list<const char*> fnames) {
      std::vector<fs::path> dirs;
      if (const char* ad = std::getenv("VX_ASSETS_DIR"); ad && *ad) dirs.push_back(fs::path(ad));
      if (!d_dir.empty()) dirs.push_back(d_dir);
      if (!model_dir.empty()) {
        dirs.push_back(model_dir);
        dirs.push_back(model_dir / "vx_assets");
      }
      if (!cdir.empty()) {
        dirs.push_back(cdir);
        dirs.push_back(cdir / "assets");
      }
      if (!edir.empty()) {
        dirs.push_back(edir / "assets");
        if (edir.has_parent_path()) {
          dirs.push_back(edir.parent_path() / "assets");
#ifndef CX_BRAND_SLUG
#define CX_BRAND_SLUG "cudaxceed"
#endif
          dirs.push_back(edir.parent_path() / "share" / CX_BRAND_SLUG / "assets");
          dirs.push_back(edir.parent_path() / "share" / "voltaxceed" / "assets");
        }
      }
      dirs.push_back(fs::path("assets"));
      dirs.push_back(fs::path("vx_assets"));
      for (const auto& dir : dirs) {
        for (const char* fname : fnames) out.push_back((dir / fname).string());
      }
    };
    const bool is_flash_next = (mb.hp.n_layer == 48 && mb.hp.n_expert == 512 && mb.hp.n_vocab == 248320);
    const bool is_qwen4_35b = (mb.hp.n_layer == 40 && mb.hp.n_expert == 256 && mb.hp.n_vocab == 248320);
    if (!dflash2::enabled() || has(o, "no-drafter") || get(o, "policies", "") == "none" ||
        (s.cfg.sel.mode != kern::Mode::Default && !s.cfg.sel.lossless_preset) ||
        s.cfg.sel.require_batch_invariance || s.cfg.sel.verify) {
      s.sc.allow_dflash2 = false;
    }
    auto resolve_auto_drafter_spec = [&]() -> std::string {
      if (mb.has_embedded_mtp) return "@embedded";
      std::vector<std::string> d_cands;
      if (!model_dir.empty()) {
        d_cands.push_back((model_dir / "mtp.vxd").string());
        if (is_flash_next) {
          d_cands.push_back((model_dir / "qwen38fn_mtp.vxd").string());
          d_cands.push_back((model_dir / "qwen38fn-mtp-q8dense-iq4nl-q4khead.vxd").string());
        }
      }
      return pick_existing(d_cands);
    };
    const auto d2_env_spec = platform::env_utf8("VX_DFLASH2_MODEL");
    bool d2_on_spec = s.sc.allow_dflash2 && dflash2::live_enabled() && d2_env_spec && !d2_env_spec->empty();
    const bool d2_is_dmtp_spec = d2_on_spec && dflash2::checkpoint_is_dmtp(*d2_env_spec);
    if (d2_is_dmtp_spec) {
      const bool allow_auto_dr = !has(o, "no-drafter") && !has(o, "main-head") && get(o, "policies", "") != "none";
      if (!dflash2::dmtp_has_usable_drafter(
              model_dir, mb.has_embedded_mtp, is_flash_next,
              has(o, "drafter"), s.sc.drafter, allow_auto_dr, /*require_min_size_and_magic=*/false)) {
        s.sc.allow_dflash2 = false;
        d2_on_spec = false;
      }
    }
    const bool d2_hybrid_spec = [&] {
      const char* e = std::getenv("VX_DFLASH2_HYBRID_MTP");
      if (e && *e) return std::atoi(e) > 0;
      return d2_is_dmtp_spec;
    }();
    bool d2_can_attach_spec = !has(o, "stages");
    if (!d2_can_attach_spec && d2_on_spec) {
      std::map<std::string, std::string> pre_o = o;
      pre_o["vx_quiet_preselect"] = "1";
      spec::SpecConfig pre_sc = s.sc;
      if (pre_sc.drafter.empty()) {
        pre_sc.draft_vocab.clear();
        pre_sc.draft_pph.clear();
      }
      try {
        const auto pre_pc = multi::pipeline_from_options(pre_o, s.cfg, mf, mb, &pre_sc);
        d2_can_attach_spec = dflash2::topology_allows_attach(
            true, pre_pc.stages.size(), pre_pc.mode == multi::ParallelMode::TpEp);
      } catch (...) {
        multi::ParallelMode pm = multi::ParallelMode::Auto;
        if (has(o, "parallel")) (void)multi::try_parse_parallel_mode(get(o, "parallel"), pm);
        else if (const char* ep = std::getenv("VX_PARALLEL_MODE"); ep && *ep) (void)multi::try_parse_parallel_mode(ep, pm);
        d2_can_attach_spec = (pm == multi::ParallelMode::TpEp);
      }
    }
    const bool d2_standalone_spec = d2_on_spec && !d2_hybrid_spec && d2_can_attach_spec;
    if (s.sc.drafter.empty() && !has(o, "drafter") && !has(o, "no-drafter") && !has(o, "main-head") && get(o, "policies", "") != "none") {
      const char* ed = std::getenv("VX_DRAFTER");
      if (ed && *ed) {
        const std::string_view ev(ed);
        if (ev == "@embedded" || ev == "embedded") {
          if (!mb.has_embedded_mtp) {
            fail("VX_DRAFTER=@embedded requested, but model has no embedded MTP layer");
          }
          s.sc.drafter = "@embedded";
        } else {
          s.sc.drafter = pick_existing({ed});
          if (s.sc.drafter.empty()) {
            fail("VX_DRAFTER='{}' does not point to an existing file", ed);
          }
        }
      } else if (d2_standalone_spec) {
        s.sc.pp_fallback_drafter = resolve_auto_drafter_spec();
        if (!s.sc.pp_fallback_drafter.empty() && !s.sc.draft_vocab.empty()) {
          s.sc.pp_fallback_draft_vocab = std::move(s.sc.draft_vocab);
          s.sc.draft_vocab.clear();
        }
        std::printf("auto-drafter: skipped embedded/external MTP (standalone VX_DFLASH2_MODEL active)\n");
      } else {
        s.sc.drafter = resolve_auto_drafter_spec();
      }
      if (!s.sc.drafter.empty()) {
        std::printf("auto-resolved drafter: %s\n", s.sc.drafter.c_str());
      } else if (!d2_standalone_spec) {
        std::fprintf(stderr, "vx-spec: note: no drafter found in VX_DRAFTER, embedded GGUF MTP, or model directory (%s); pass --drafter <file.vxd|file.gguf|@embedded> to enable MTP speculation\n",
                     model_dir.empty() ? "." : model_dir.string().c_str());
      }
    }
    if (d2_is_dmtp_spec && s.sc.drafter.empty()) {
      s.sc.allow_dflash2 = false;
    }
    if (s.cfg.popularity.empty() && !has(o, "popularity")) {
      const fs::path d_dir = (s.sc.drafter.empty() || s.sc.drafter == "@embedded" || s.sc.drafter == "embedded")
                                 ? model_dir
                                 : fs::path(s.sc.drafter).parent_path();
      std::vector<std::string> pop_cands;
      if (const char* ep = std::getenv("VX_POPULARITY"); ep && *ep) pop_cands.push_back(ep);
      if (is_flash_next) add_asset_cands(pop_cands, d_dir, {"qwen38fn_popularity.txt", "popularity.txt"});
      else if (is_qwen4_35b) add_asset_cands(pop_cands, d_dir, {"qwen4_popularity.txt", "popularity.txt"});
      else add_asset_cands(pop_cands, d_dir, {"popularity.txt"});
      s.cfg.popularity = pick_existing(pop_cands);
      if (!s.cfg.popularity.empty()) std::printf("auto-resolved popularity: %s\n", s.cfg.popularity.c_str());
    }
    auto resolve_auto_vocab_spec = [&](const std::string& drafter_ref) -> std::string {
      const fs::path d_dir = (drafter_ref == "@embedded" || drafter_ref == "embedded")
                                 ? model_dir
                                 : fs::path(drafter_ref).parent_path();
      std::vector<std::string> v_cands;
      if (const auto ev = platform::env_utf8("VX_DRAFT_VOCAB"); ev && !ev->empty()) v_cands.push_back(*ev);
      const bool prefer_en_vocab =
          (s.lg_profile == LangGuardProfile::En || s.lg_profile == LangGuardProfile::Latin);
      if (prefer_en_vocab) {
        if (is_flash_next) add_asset_cands(v_cands, d_dir, {"vocab64k_en.txt", "qwen38fn_en_vocab64k_ids.txt"});
        else if (is_qwen4_35b) add_asset_cands(v_cands, d_dir, {"vocab64k_en.txt", "qwen4_en_vocab64k_ids.txt"});
      }
      if (!d_dir.empty()) v_cands.push_back((d_dir / "vocab64k_en.txt").string());
      if (is_flash_next) add_asset_cands(v_cands, d_dir, {"qwen38fn_vocab64k_ids.txt", "vocab64k_ids.txt"});
      else if (is_qwen4_35b) {
        if (!d_dir.empty()) v_cands.push_back((d_dir / "qwen4_ko_vocab64k_ids.txt").string());
        if (!model_dir.empty()) {
          v_cands.push_back((model_dir / "qwen4_ko_vocab64k_ids.txt").string());
          v_cands.push_back((model_dir / "vx_assets" / "qwen4_ko_vocab64k_ids.txt").string());
        }
        if (s.lg_mode != LangGuardMode::Off) add_asset_cands(v_cands, d_dir, {"qwen4_ko_vocab64k_ids.txt", "vocab64k_ids.txt"});
        else add_asset_cands(v_cands, d_dir, {"vocab64k_ids.txt"});
      } else add_asset_cands(v_cands, d_dir, {"vocab64k_ids.txt"});
      return pick_existing(v_cands);
    };
    if (s.sc.draft_vocab.empty() && !has(o, "draft-vocab")) {
      if (!s.sc.drafter.empty()) {
        s.sc.draft_vocab = resolve_auto_vocab_spec(s.sc.drafter);
        if (!s.sc.draft_vocab.empty()) std::printf("auto-resolved draft-vocab: %s\n", s.sc.draft_vocab.c_str());
      } else if (!s.sc.pp_fallback_drafter.empty() && s.sc.pp_fallback_draft_vocab.empty()) {
        s.sc.pp_fallback_draft_vocab = resolve_auto_vocab_spec(s.sc.pp_fallback_drafter);
      }
    }
    if (!s.sc.drafter.empty() && !s.sc.draft_vocab.empty() && s.sc.draft_pph.empty() && !has(o, "draft-pph")) {
      if (const char* epph = std::getenv("VX_DRAFT_PPH");
          epph && *epph && std::string_view(epph) != "0" && std::string_view(epph) != "off" && std::string_view(epph) != "none") {
        s.sc.draft_pph = pick_existing({epph});
        if (!s.sc.draft_pph.empty()) std::printf("auto-resolved draft-pph: %s\n", s.sc.draft_pph.c_str());
      }
    }
  }
  if (!has(o, "batch-adapt") && !has(o, "batch")) s.sc.batch_adapt = 0;
  const std::string dflt_bench_pols =
      (has(o, "no-s1") && s.cfg.sel.mode == kern::Mode::Default && !s.cfg.sel.verify)
          ? "auto"
          : "none,chain1,chain2,chain3,chain4,tree4,tree8,tree16,tree32";
  if (!has(o, "draft-topk")) {  // built in: read back only the candidates this run's policies use (a chain: 1)
    std::vector<TreePolicy> run_pols;
    for (const auto& pn : split(get(o, "policies", dflt_bench_pols), ',')) {
      const std::string base = pn.substr(0, pn.find('@'));
      run_pols.push_back(parse_policy(base == "auto" ? std::string("chain3") : base));  // auto resolves to a chain after placement
    }
    s.sc.draft_topk = draft_topk_for(run_pols, s.sc.draft_topk);
  }
  std::printf("drafter candidates read back per node: %d%s\n", s.sc.draft_topk, has(o, "draft-topk") ? " (--draft-topk)" : " (from the policies)");
  auto owner = internal::make_pipeline_spec(mf, mb, s.cfg, s.sc, o);
  SpecEngine& se = *owner;
  std::printf("%s", se.report().c_str());
  if (has(o, "arm")) std::printf("ARM %s FIRST %s\n", get(o, "arm").c_str(), iso_now().c_str());  // loaded: the prompts start
  std::fflush(stdout);
  const auto run = [&](auto& eng) -> int {
  const bool prune = has(o, "prune");
  if (prune) std::printf("miss-aware pruning on (lambda %.1f MB per expected token)\n", s.sc.prune_lambda_mb);
  auto pols = split(get(o, "policies", dflt_bench_pols), ',');
  // auto: the draft depth for this machine's SSD regime, from S3's placement (offload/ssd_regime.h); without an
  // SSD tier it is today's chain3c0.5
  for (auto& pn : pols) {
    const size_t at = pn.find('@');
    const std::string base = pn.substr(0, at);
    if (base == "auto") {
      const std::string suffix = (at != std::string::npos) ? pn.substr(at) : std::string();
      std::string why;
      double x2 = -1, x1 = -1;  // --draft-auto X2,X1: the chain2 / chain1 thresholds of x (offload/ssd_regime.h)
      if (has(o, "draft-auto")) {
        const auto xs = split(get(o, "draft-auto"), ',');
        if (xs.size() != 2) fail("bench --draft-auto X2,X1: two thresholds");
        x2 = parse_strict_double(xs[0], "--draft-auto");
        x1 = parse_strict_double(xs[1], "--draft-auto");
        if (x2 < 0.0 || x1 < 0.0) fail("bench --draft-auto: thresholds must be >= 0");
      }
      pn = offload::auto_draft_policy(offload::ssd_regime(), &why, x2, x1) + suffix;
      std::printf("draft policy auto%s -> %s (%s)\n", suffix.c_str(), pn.c_str(), why.c_str());
    }
  }
  SamplerConfig scfg;
  parse_validated_sampler_opts(o, scfg, "0", "0", "rep", false);
  scfg.seed = parse_strict_u64(get(o, "seed", "1"), "--seed");
  if (get(o, "grammar") == "synthetic") scfg.grammar = std::make_shared<SyntheticGrammar>(mb.hp.n_vocab);
  const bool s3_repro_b = s.cfg.track_opts.count("s3") && s.cfg.track_opts.at("s3").find("repro=1") != std::string::npos;
  const bool exact_or_repro_b =
      s.cfg.sel.mode != kern::Mode::Default || s.cfg.sel.require_batch_invariance || s3_repro_b ||
      (has(o, "reproducible") && get(o, "reproducible", "1") != "0");
  const bool no_relax_b = is_no_relax(o);
  if (no_relax_b && std::find(s.cfg.sel.disable.begin(), s.cfg.sel.disable.end(), "relax") == s.cfg.sel.disable.end()) {
    if (s.cfg.sel.disable.size() == 1 && s.cfg.sel.disable[0] == "none") s.cfg.sel.disable[0] = "relax";
    else s.cfg.sel.disable.push_back("relax");
  }
  kern::Selection raw_sel_b;
  if (has(o, "disable")) raw_sel_b.disable = kern::split_selection_csv(get(o, "disable", ""), "--disable");
  const bool raw_dis_relax_b = raw_sel_b.has_disable("relax");
  const bool raw_opt_in_relax_b = s.cfg.sel.has_opt_in("relax") && !raw_dis_relax_b;
  const bool dis_relax_b = no_relax_b || s.cfg.sel.has_disable("relax");
  const char* env_dr_b = std::getenv("VX_DEFAULT_RELAX");
  const bool env_dr_b_set = (env_dr_b != nullptr && *env_dr_b != '\0');
  const bool env_dr_b_on = env_dr_b_set && std::strtod(env_dr_b, nullptr) > 0.0;
  const bool env_dr_b_off = env_dr_b_set && std::strtod(env_dr_b, nullptr) <= 0.0;
  const bool pure_arm_or_verify = has(o, "arms") || has(o, "arm") || s.cfg.sel.verify;
  const bool dflt_relax_on = !exact_or_repro_b && !pure_arm_or_verify && !dis_relax_b && !no_relax_b && !env_dr_b_off &&
                             (s.cfg.sel.fast_preset || env_dr_b_on) &&
                             scfg.greedy() && !scfg.grammar && scfg.repeat_penalty == 1.f &&
                             get(o, "policies", "auto").find("sampled") == std::string::npos;
  const SpecRelaxResolved rx_b = resolve_spec_relax_opts(
      o, exact_or_repro_b, no_relax_b, raw_dis_relax_b, raw_opt_in_relax_b, env_dr_b_off, dflt_relax_on, "bench: ");
  scfg.relax_r = rx_b.relax_r;
  if (rx_b.relax_r_prose >= 0.f) {  // with the prose rule: threshold 0.10 on prose windows
    scfg.relax_r_prose = rx_b.relax_r_prose;
    scfg.prose = ProseTable::from_model(mf);
    if (!scfg.prose && has(o, "relax-prose")) fail("bench: --relax-prose needs the model's tokenizer.ggml.tokens");
  }
  const bool mtp3_ru_opted_b =
      !exact_or_repro_b &&
      !s.cfg.sel.has_disable("mtp3-runner-up") &&
      s.cfg.sel.has_opt_in("mtp3-runner-up");
  const char* env_mtp3_b = std::getenv("VX_MTP3_RUNNER_UP");
  const bool mtp3_ru_b = mtp3_ru_opted_b && !(env_mtp3_b && *env_mtp3_b && std::atoi(env_mtp3_b) == 0);
  // Cost-aware chain depth: fixed calibration + cost table per prose flag (shapes draft tree only; target verify stays lossless)
  if (!scfg.prose) scfg.prose = ProseTable::from_model(mf);
  scfg.relax_domain = rx_b.relax_domain && (scfg.prose != nullptr);
  std::shared_ptr<const DepthRule> depth_rule = has(o, "depth-rule") ? DepthRule::load(get(o, "depth-rule")) : nullptr;
  const auto sr_dr = offload::ssd_regime();
  const bool tier_chain3_ok = !sr_dr.tier || (sr_dr.live_skip && sr_dr.ssd_only <= 0.55 && sr_dr.ssd_gbs >= 1.0);
  const bool auto_depth_ok = !exact_or_repro_b && !s.cfg.sel.verify && !has(o, "arms") && !has(o, "arm") && tier_chain3_ok;
  if (!depth_rule && !has(o, "depth-rule") && auto_depth_ok) {
    auto* pp_dr = internal::pipeline_of(se);
    const bool is_pipe = pp_dr && pp_dr->n_stages() > 1;
    const uint64_t res_exp = is_pipe ? pp_dr->resident_expert_bytes() : se.base().resident_expert_bytes();
    const double fv_dr = mb.bytes.routed_expert > 0 ? static_cast<double>(res_exp) / static_cast<double>(mb.bytes.routed_expert) : 1.0;
    const char* env_pa = std::getenv("VX_PIPE_ALLVRAM_CHAIN3");
    const bool pipe_allvram_c3 = !(env_pa && *env_pa && std::atoi(env_pa) == 0);
    if (fv_dr < 0.45 || (is_pipe && (!pipe_allvram_c3 || fv_dr < 0.85))) depth_rule = DepthRule::default_16g();
  }
  if (depth_rule) {
    if (!scfg.prose) scfg.prose = ProseTable::from_model(mf);
    if (!scfg.prose) fail("bench: --depth-rule needs the model's tokenizer.ggml.tokens (P4's prose flag)");
    std::printf("chain policies: %s\n", depth_rule->describe().c_str());
  }
  if (natural_eos && (!scfg.greedy() || scfg.grammar || scfg.repeat_penalty != 1.f))
    fail("bench --stop-ids uses greedy sampling without grammar or repeat penalty (P4 remains greedy-only)");
  std::printf("sampler: %s (relax_r=%.2f)\n", scfg.describe().c_str(), scfg.relax_r);
  // SpecFit cost model: window cost(n draft nodes) = a + b n (ms; S3's prices replace it)
  double fit_a = 60, fit_b = 3;
  if (has(o, "specfit")) {
    const auto ab = split(get(o, "specfit"), ',');
    if (ab.size() != 2) fail("bench --specfit A,B: expected two numbers");
    fit_a = parse_strict_double(ab[0], "--specfit");
    fit_b = parse_strict_double(ab[1], "--specfit");
    if (fit_a < 0.0 || fit_b < 0.0) fail("bench --specfit: parameters must be >= 0");
    std::printf("SpecFit prefix choice: cost(n) = %.1f + %.2f n\n", fit_a, fit_b);
  }
  const std::function<double(int32_t)> fit = [&](int32_t n) { return fit_a + fit_b * n; };
  const bool batch = has(o, "batch");
  // Device sampler for sampled runs (--temp etc.): 0 = host, 1 = device, both = each policy twice
  const std::string ds_mode = get(o, "dsampler", "0");
  if (ds_mode != "0" && ds_mode != "1" && ds_mode != "both")
    fail("bench: --dsampler must be 0, 1, or both (got '{}')", ds_mode);
  const bool l3_dev = l3_relax_mode() > 0 && scfg.relaxed();  // relax windows on the device, argv unchanged
  const std::vector<bool> ds_runs = l3_dev ? std::vector<bool>{true}
                                           : ds_mode == "both" ? std::vector<bool>{false, true} : std::vector<bool>{ds_mode == "1"};
  if (ds_mode != "0") std::printf("sampler on the device: %s\n", ds_mode.c_str());
  if (l3_dev)
    std::printf("L3 relax on the device: VX_L3_GPU_RELAX=%d (%s walk; sampler tables in mapped host memory)\n", l3_relax_mode(),
                l3_relax_mode() == 2 ? "device-sampler" : l3_relax_mode() == 3 ? "L3 pair + verify_relaxed check" : "L3 pair");
  // S1 greedy baseline speed (T = 1 decode, generation part): A before the policies and, with --s1-after, A' after
  // them - the pair gives the run's noise floor
  const auto s1_baseline = [&](const char* tag) {
    double t = 0;
    size_t n = 0;
    if (s.lg_mode != LangGuardMode::Off) {
      // Run T=1 baseline through SpecEngine with policy "none" so GPU lang-guard masking matches the spec path from token 0.
      const TreePolicy none_pol = parse_policy("none");
      if (batch) {
        double wall = 0;
        (void)gen_spec(se, prompts, gen, none_pol, false, nullptr, nullptr, &wall, nullptr, nullptr, false,
                       nullptr, nullptr, nullptr, nullptr, std::nullopt, s.lg_mode, &s.lg_mask);
        t = wall;
        n = static_cast<size_t>(gen - 1) * prompts.size();
        std::printf("S1 T=1 greedy [lang-guard]%s, %zu requests together: %zu tokens in %.2f s = %.2f tok/s (total tokens / total time)\n",
                    tag, prompts.size(), n, t, n / t);
        std::fflush(stdout);
        return;
      }
      for (const auto& pr : prompts) {
        double wall = 0;
        (void)gen_spec(se, {pr}, gen, none_pol, false, nullptr, nullptr, &wall, nullptr, nullptr, false,
                       nullptr, nullptr, nullptr, nullptr, std::nullopt, s.lg_mode, &s.lg_mask);
        t += wall;
        n += static_cast<size_t>(gen - 1);
      }
      std::printf("S1 T=1 greedy [lang-guard]%s: %zu tokens in %.2f s = %.2f tok/s (total tokens / total time)\n",
                  tag, n, t, n / t);
      std::fflush(stdout);
      return;
    }
    if (batch) {  // N = all prompts in the same T = 1 windows (one row per request), as the policies with --batch
      std::vector<int> rs;
      std::vector<int32_t> cur;
      for (const auto& pr : prompts) {
        rs.push_back(eng.open_request());
        std::vector<int32_t> next;
        for (int32_t tk : pr) eng.step({{rs.back(), tk, false}}, next, nullptr);
        cur.push_back(next[0]);
      }
      const double t0 = now();
      for (int k = 1; k < gen; ++k) {
        std::vector<gpu::StepRow> rows;
        for (size_t i = 0; i < rs.size(); ++i) rows.push_back({rs[i], cur[i], false});
        std::vector<int32_t> next;
        eng.step(rows, next, nullptr);
        cur = next;
      }
      t = now() - t0;
      n = static_cast<size_t>(gen - 1) * rs.size();
      for (int r : rs) eng.close_request(r);
      std::printf("S1 T=1 greedy%s, %zu requests together: %zu tokens in %.2f s = %.2f tok/s (total tokens / total time)\n", tag, rs.size(), n, t,
                  n / t);
      std::fflush(stdout);
      return;
    }
    for (const auto& pr : prompts) {
      const int r = eng.open_request();
      std::vector<int32_t> next;
      for (int32_t tk : pr) eng.step({{r, tk, false}}, next, nullptr);
      int32_t cur = next[0];
      const double t0 = now();
      for (int k = 1; k < gen; ++k) {
        eng.step({{r, cur, false}}, next, nullptr);
        cur = next[0];
      }
      t += now() - t0;
      n += static_cast<size_t>(gen - 1);
      eng.close_request(r);
    }
    std::printf("S1 T=1 greedy%s: %zu tokens in %.2f s = %.2f tok/s (total tokens / total time)\n", tag, n, t, n / t);
    std::fflush(stdout);
  };
  // S3's moving market learns the routing over the first windows: --warm runs the baseline once before anything is
  // timed (printed as a warm-up line, not the A of the A / B / A' pair)
  if (has(o, "warm") && !has(o, "no-s1")) s1_baseline(" (warm-up, not a measurement)");
  if (!has(o, "no-s1")) s1_baseline("");
  std::printf("| policy | prompt | windows | tokens/window | rows/window | window ms | draft ms/window | miss MB/window | overflow/window | pruned rows/window | tok/s |\n");
  std::printf("|---|---|---|---|---|---|---|---|---|---|---|\n");
  for (const auto& pn : pols)
  for (const bool dsampler : ds_runs) {
    // "policy@L": this policy with miss-aware pruning at lambda L MB per expected token
    const size_t at = pn.find('@');
    TreePolicy pol = parse_policy(pn.substr(0, at));
    if (depth_rule && pol.chain()) pol.depth_rule = depth_rule;  // --depth-rule: chains only
    const bool prune_this = prune || at != std::string::npos;
    double prune_lam = s.sc.prune_lambda_mb;
    if (at != std::string::npos) {
      prune_lam = parse_strict_double(pn.substr(at + 1), "policy@lambda");
      if (prune_lam < 0.0 || prune_lam > 1e9) fail("bench: policy lambda {} must be in [0, 1e9]", prune_lam);
    }
    se.set_prune_lambda(prune_lam);
    const std::string pl = ds_runs.size() > 1 ? pn + (dsampler ? "/dev" : "/host") : pn;  // table name (both samplers)
    std::vector<std::vector<std::vector<int32_t>>> groups;
    if (batch) groups.push_back(prompts);
    else
      for (const auto& p : prompts) groups.push_back({p});
    const int bench_warmup = parse_strict_int(get(o, "bench-warmup", "0"), "--bench-warmup");
    if (bench_warmup < 0 || bench_warmup > 1000) fail("bench: --bench-warmup must be in [0, 1000] (got {})", bench_warmup);
    const int bench_passes = parse_strict_int(get(o, "bench-passes", "1"), "--bench-passes");
    if (bench_passes < 1 || bench_passes > 1000) fail("bench: --bench-passes must be in [1, 1000] (got {})", bench_passes);
    const int warm_iters = (has(o, "warm") && has(o, "no-s1")) ? std::max(1, bench_warmup) : bench_warmup;
    for (int wi = 0; wi < warm_iters; ++wi) {
      for (const auto& g : groups) {
        double dms_w = 0, wall_w = 0;
        WindowStats dw_w;
        const std::function<std::vector<float>(size_t, int&)> start_w = [&](size_t i, int& req) {
          req = se.open_request();
          if (req < 0) fail("bench: no free request slot for the selected prefill route");
          if (s.lg_mode != LangGuardMode::Off) {
            se.set_slot_lang_guard(req, should_enable_lang_guard(s.lg_mode, s.lg_mask, g[i]));
          }
          return se.prefill(req, g[i], prefill_route);
        };
        (void)gen_spec(se, g, std::min(gen, 64), pol, prune_this, nullptr, &dms_w, &wall_w, &scfg,
                       has(o, "specfit") ? &fit : nullptr, dsampler,
                       prefill_route == PrefillRoute::Existing ? nullptr : &start_w, nullptr,
                       (!stop_ids.empty() ? &stop_ids : nullptr), &dw_w, mtp3_ru_b, s.lg_mode, &s.lg_mask);
      }
    }
    se.reset_stats();
    double all_tok = 0, all_wall = 0, all_win = 0, all_wms = 0, all_dms = 0, all_mb = 0, all_rows = 0, all_ovf = 0, all_pr = 0;
    double all_post = 0, all_sgpu = 0, all_host = 0, all_d2h = 0, all_relaxed = 0, all_prosew = 0;
    uint64_t all_head_passes = 0, all_head_rows = 0, all_head_bucket_rows = 0;
    size_t all_generated = 0, eos_requests = 0;
    double full_wall = 0;
    for (int pass = 0; pass < bench_passes; ++pass) {
      size_t gi = 0;
      for (const auto& g : groups) {
        double dms = 0, wall = 0;
        WindowStats draft_work;
        const std::function<std::vector<float>(size_t, int&)> start = [&](size_t i, int& req) {
          req = se.open_request();
          if (req < 0) fail("bench: no free request slot for the selected prefill route");
          if (s.lg_mode != LangGuardMode::Off) {
            se.set_slot_lang_guard(req, should_enable_lang_guard(s.lg_mode, s.lg_mask, g[i]));
          }
          return se.prefill(req, g[i], prefill_route);
        };
        const double full_start = now();
        const auto outs = gen_spec(se, g, gen, pol, prune_this, nullptr, &dms, &wall, &scfg, has(o, "specfit") ? &fit : nullptr, dsampler,
                                   prefill_route == PrefillRoute::Existing ? nullptr : &start, nullptr, (!stop_ids.empty() ? &stop_ids : nullptr), &draft_work, mtp3_ru_b, s.lg_mode, &s.lg_mask);
        full_wall += now() - full_start;
        static const bool gen_hash = [] { const char* s = std::getenv("VX_BENCH_GEN_HASH"); return s && std::atoi(s) > 0; }();
        if (gen_hash)  // the generated tokens of each prompt (decode after an S4 prefill: no --tokens-out there)
          for (size_t i = 0; i < outs.size(); ++i) {
            uint64_t h = 1469598103934665603ull;
            for (const int32_t t : outs[i].tokens) h = (h ^ static_cast<uint32_t>(t)) * 1099511628211ull;
            std::printf("gen tokens: group %zu prompt %zu, %zu tokens, fnv1a %016llx [", gi, i, outs[i].tokens.size(),
                        static_cast<unsigned long long>(h));
            for (size_t k = 0; k < outs[i].tokens.size(); ++k) std::printf("%s%d", k ? "," : "", outs[i].tokens[k]);
            std::printf("]\n");
          }
        all_head_passes += draft_work.mtp_head_passes;
        all_head_rows += draft_work.mtp_head_rows;
        all_head_bucket_rows += draft_work.mtp_head_bucket_rows;
        if (natural_eos) {
          const auto& go = outs[0];  // this entry is deliberately the original N1 serial grade
          all_generated += go.tokens.size();
          eos_requests += go.eos ? 1 : 0;
          std::printf("  %s: prompt %zu, gen [", prompt_files[gi].c_str(), g[0].size());
          for (size_t k = 0; k < go.tokens.size(); ++k) std::printf("%s%d", k ? "," : "", go.tokens[k]);
          std::printf("]\nmtp: prompt %zu finish %s total generated %zu timed %zu windows %d accepted %d rows %d draft %.3f ms generation %.6f s\n",
                      gi, go.eos ? "eos" : "length", go.tokens.size(), go.tokens.size() - 1, go.windows, go.accepted, go.rows, dms, wall);
          if (!tokens_prefix.empty() && pass + 1 == bench_passes) {
            const std::string path = std::format("{}.{}.tok", tokens_prefix, gi);
            std::ofstream f(path);
            if (!f) fail("cannot write {}", path);
            bool first = true;
            for (const auto& ids : {std::cref(g[0]), std::cref(go.tokens)})
              for (int32_t token : ids.get()) { f << (first ? "" : ",") << token; first = false; }
            f << '\n';
            f.flush();
            if (!f) fail("cannot finish writing {}", path);
          }
        }
        for (const auto& go : outs) {
          all_post += go.post_ms, all_sgpu += go.sampler_gpu_ms, all_host += go.host_ms, all_d2h += static_cast<double>(go.d2h_bytes);
          all_relaxed += go.relaxed, all_prosew += go.prose_windows;
        }
        double tok = 0, win = 0, acc = 0, wms = 0, mb2 = 0, rows = 0, ovf = 0, prn = 0;
        for (const auto& go : outs) {
          tok += static_cast<double>(go.tokens.size() - 1);
          win += go.windows;
          acc += go.accepted + go.windows;
          wms += go.win_ms;
          mb2 += static_cast<double>(go.miss_bytes) / 1e6;
          rows += go.rows;
          ovf += static_cast<double>(go.overflow);
          prn += static_cast<double>(go.pruned);
        }
        const double win_den = std::max(1.0, win);  // an initial-root EOS has no verify window
        const std::string nm = batch ? std::format("all {} together", g.size()) : names[gi];
        std::printf("| %s | %s | %.0f | %.3f | %.2f | %.2f | %.2f | %.0f | %.2f | %.2f | %.2f |\n", pl.c_str(), nm.c_str(), win, acc / win_den, rows / win_den,
                    wms / win_den * (batch ? static_cast<double>(g.size()) : 1.0), dms / win_den * (batch ? static_cast<double>(g.size()) : 1.0), mb2 / win_den,
                    ovf / win_den, prn / win_den, wall > 0 ? tok / wall : 0.0);
        all_tok += tok, all_wall += wall, all_win += win, all_wms += wms, all_dms += dms, all_mb += mb2, all_rows += rows, all_ovf += ovf, all_pr += prn;
        std::printf("  C2 %s %s: head passes=%llu live rows=%llu bucket rows=%llu draft GPU=%.3f ms decode tokens=%.0f wall=%.6f s\n",
                    pl.c_str(), nm.c_str(), static_cast<unsigned long long>(draft_work.mtp_head_passes),
                    static_cast<unsigned long long>(draft_work.mtp_head_rows), static_cast<unsigned long long>(draft_work.mtp_head_bucket_rows),
                    dms, tok, wall);
        (void)acc;
        ++gi;
      }
    }
    const double all_win_den = std::max(1.0, all_win);
    const size_t total_prompt_runs = prompts.size() * static_cast<size_t>(bench_passes);
    if (natural_eos) {
      std::printf("run: %zu prompt(s) one by one, %.2f s; generation part %.0f tokens in %.3f s = %.2f tok/s (all rows)\n",
                  total_prompt_runs, full_wall, all_tok, all_wall, all_wall > 0 ? all_tok / all_wall : 0.0);
      std::printf("mtp: policy %s drafter %s total generated %zu first outputs %zu eos %zu length %zu windows %.0f rows %.0f draft %.3f ms\n",
                  pn.c_str(), se.has_drafter() ? "present" : "absent", all_generated, total_prompt_runs, eos_requests,
                  total_prompt_runs - eos_requests, all_win, all_rows, all_dms);
    }
    std::printf("| %s | **all** | %.0f | %.3f | %.2f | %.2f | %.2f | %.0f | %.2f | %.2f | **%.2f** |\n", pl.c_str(), all_win,
                (all_tok + 0.0) / all_win_den + 0.0, all_rows / all_win_den, all_wms / all_win_den, all_dms / all_win_den, all_mb / all_win_den, all_ovf / all_win_den,
                all_pr / all_win_den, all_wall > 0 ? all_tok / all_wall : 0.0);
    g_last_bench_tps = all_wall > 0 ? all_tok / all_wall : 0.0;
    g_last_bench_ms_win = all_wms / all_win_den;
    g_last_bench_tok_win = all_tok / all_win_den;
    // the window boundary after the Head step: verify's host time after the graph + host sampling, sampler
    std::printf("  C2 %s total: head passes=%llu live rows=%llu bucket rows=%llu draft GPU=%.3f ms decode tokens=%.0f wall=%.6f s; TTFT unmeasured\n",
                pl.c_str(), static_cast<unsigned long long>(all_head_passes), static_cast<unsigned long long>(all_head_rows),
                static_cast<unsigned long long>(all_head_bucket_rows), all_dms, all_tok, all_wall);
    // kernels, bytes read back - per window
    std::printf("  %s boundary (%s sampler): after-graph host %.3f ms + host sampling %.3f ms per window, sampler kernels %.3f ms, read-back %.1f KB per window\n",
                pn.c_str(), dsampler ? "device" : "host", all_post / all_win_den, all_host / all_win_den, all_sgpu / all_win_den, all_d2h / all_win_den / 1e3);
    if (const std::string g = se.gap_report(); !g.empty()) std::printf("  %s %s\n", pn.c_str(), g.c_str());
    if (se.has_drafter())  // windows whose pass 0 the commit had already run
      std::printf("  %s commit-time pass 0: %llu of %.0f windows (cumulative)\n", pn.c_str(), static_cast<unsigned long long>(se.stats().pass0_taken), all_win);
    std::printf("  %s qsa long graphs: %llu main windows, %llu MTP passes\n", pn.c_str(),  // long-context variant use
                static_cast<unsigned long long>(se.stats().qsa_long_main), static_cast<unsigned long long>(se.stats().qsa_long_mtp));
    std::printf("  %s qsa fold use (completed standalone main graphs, cumulative S/M/L; pipeline not counted): total %llu/%llu/%llu, F1 %llu/%llu/%llu, F4 %llu/%llu/%llu\n",
                pn.c_str(), static_cast<unsigned long long>(se.stats().qsa_main_graphs[0]),
                static_cast<unsigned long long>(se.stats().qsa_main_graphs[1]), static_cast<unsigned long long>(se.stats().qsa_main_graphs[2]),
                static_cast<unsigned long long>(se.stats().qsa_f1_graphs[0]), static_cast<unsigned long long>(se.stats().qsa_f1_graphs[1]),
                static_cast<unsigned long long>(se.stats().qsa_f1_graphs[2]), static_cast<unsigned long long>(se.stats().qsa_f4_graphs[0]),
                static_cast<unsigned long long>(se.stats().qsa_f4_graphs[1]), static_cast<unsigned long long>(se.stats().qsa_f4_graphs[2]));
      std::printf("  %s H7 Q6 KV S/M/L total-main:merged-graphs:pairs", pn.c_str());
      for (int b = 0; b < 3; ++b)
        std::printf(" %llu:%llu:%llu", static_cast<unsigned long long>(se.stats().qsa_main_graphs[b]),
                    static_cast<unsigned long long>(se.stats().h7_kv_graphs[b]),
                    static_cast<unsigned long long>(se.stats().h7_kv_pairs[b]));
      std::printf(" (completed standalone main graphs; since load/reset_stats; pipeline/MTP/eager not counted)\n");
    // These are completed graph/node executions, cumulative since load or last reset_stats(), not capture counts or effective row work.
    std::printf("  %s floor use (completed standalone main graphs; pipeline/eager/MTP not counted): G5 mask classes 1/2/4/8", pn.c_str());
    for (int b = 0; b < 4; ++b)
      std::printf(" %llu:%llu:%llu", static_cast<unsigned long long>(se.stats().floor_main_graphs[b]),
                  static_cast<unsigned long long>(se.stats().g5_late_graphs[b]), static_cast<unsigned long long>(se.stats().g5_late_layers[b]));
    std::printf(" (total graphs:late graphs:late layers)\n");
    std::printf("  %s H5 norm2s use (same completed main graphs): kernel T1/2/3/4/8", pn.c_str());
    for (int b = 0; b < 5; ++b)
      std::printf(" %llu:%llu", static_cast<unsigned long long>(se.stats().h5_norm2s_graphs[b]),
                  static_cast<unsigned long long>(se.stats().h5_norm2s_nodes[b]));
    std::printf(" (graphs:kernel nodes; not live rows)\n");
    print_hch_work(pn.c_str(), se.stats());
    print_h6_work(pn.c_str(), se.stats());
    if (const std::string io = eng.io_report(); !io.empty())  // PLE reads (--ple-ahead): wait per window, read-ahead hits
      std::printf("  %s ple-ahead %d, cumulative since load: %s\n", pn.c_str(), s.sc.ple_ahead, io.c_str());
    if (auto* pipeline = internal::pipeline_of(se))
      std::printf("%s", pipeline->stage_report(true).c_str());
    if (scfg.relaxed())  // drafts accepted that were not the argmax (the output leaves greedy there)
      std::printf("  %s relax: %.0f relaxed acceptances (%.3f per window, %.1f per 1k tokens), prose windows %.1f %%\n", pn.c_str(), all_relaxed,
                  all_relaxed / all_win_den, all_tok > 0 ? 1000.0 * all_relaxed / all_tok : 0.0, 100.0 * all_prosew / all_win_den);
    std::fflush(stdout);
  }
  g_last_bench_lossy.clear();
  auto add_lossy = [&](const std::vector<std::string>& lvs) {
    for (const auto& lv : lvs) {
      if (!lv.empty() && std::find(g_last_bench_lossy.begin(), g_last_bench_lossy.end(), lv) == g_last_bench_lossy.end())
        g_last_bench_lossy.push_back(lv);
    }
  };
  if constexpr (requires { eng.active_lossy_levers(); }) {
    add_lossy(eng.active_lossy_levers());
  } else if constexpr (requires { eng.n_stages(); eng.stage(size_t{0}); }) {
    for (size_t si = 0; si < eng.n_stages(); ++si) add_lossy(eng.stage(si).active_lossy_levers());
  } else {
    add_lossy(se.base().active_lossy_levers());
  }
  std::sort(g_last_bench_lossy.begin(), g_last_bench_lossy.end());
  if (has(o, "s1-after")) s1_baseline(" (A', after the policies)");
  return 0;
  };
  if (auto* pipeline = internal::pipeline_of(se)) return run(*pipeline);
  return run(se.base());
}

// bench --arms FILE ("one load, many arms"): several bench runs in one process, one
// after the other. A line is "NAME<TAB>--key value ..." - overrides of this command line's options, same syntax; '#'
// lines are comments. Every arm builds its own engine (SpecEngine: base engine, S3 stage, S2, graphs) and destroys it
// before the next, so it starts from a fresh engine. Shared: the process (its card lease and load gate, held by the
// runner around it) and the model files' mapping. Process state between engines goes back to the first arm's: the main
// thread's CPU mask (S3 pins the window thread, and the next stage reads that mask for its CPU lane) and S3's notes and
// CPU kernel globals. Output per arm: "ARM NAME START <time>", "ARM NAME FIRST <time>" (loaded), "ARM NAME END <time>
// rc=N". An arm that fails ends the bundle (the harness reruns the remaining arms one per process).
int cmd_bench(const std::vector<std::string>& pos, const Opt& o) {
  if (pos.empty()) fail("usage: vx-spec bench M.gguf --prompts F1,F2.. --drafter F [--policies ...] [--gen N] [--arms FILE]");
  const auto mf = gguf::ModelFiles::open(pos[0]);
  const auto mb = model::bind_qwen4exp(mf);
  const std::string base_s3 = [&]() -> std::string {
    if (has(o, "track-opt")) {
      const std::string t = get(o, "track-opt");
      if (t.rfind("s3:", 0) == 0) return t.substr(3);
    }
    const char* e = std::getenv("VX_S3");
    return e ? std::string(e) : std::string();
  }();
  const auto merge_s3_track_opt = [&](const std::string& s3_opts) -> std::string {
    return "s3:" + s3_opts;
  };
  const bool find_prof = has(o, "find-profile") || (std::getenv("VX_FIND_PROFILE") && std::atoi(std::getenv("VX_FIND_PROFILE")) > 0);
  const bool force_refind = has(o, "re-find-profile") || (std::getenv("VX_RE_FIND_PROFILE") && std::atoi(std::getenv("VX_RE_FIND_PROFILE")) > 0);
  const bool no_prof_cache = has(o, "no-profile-cache") || (std::getenv("VX_NO_PROFILE_CACHE") && std::atoi(std::getenv("VX_NO_PROFILE_CACHE")) > 0);
  const bool allow_lossy_search = is_allow_lossy_search(o);
  if (!has(o, "arms") && find_prof) {
    if (!has(o, "prompts")) fail("usage: vx-spec bench M.gguf --prompts F1,F2.. --drafter F [--policies ...] [--gen N]");
    const auto pfiles_check = split(get(o, "prompts"), ',');
    if (pfiles_check.empty()) fail("bench: no prompt files specified");
    std::string sig;
    const auto cache_path = profile_cache_path(pos[0], o, base_s3, &sig);
    CachedProfile cp;
    if (!force_refind && !no_prof_cache && !cache_path.empty() && load_profile_cache(cache_path, sig, cp)) {
      std::printf("\n=== [FIND-PROFILE CACHE HIT: %s -> %s (%s, %.2f tok/s, %.2f ms/win, %.3f tok/win)] ===\n",
                  cache_path.string().c_str(), cp.winner_name.c_str(), cp.winner_s3_add.c_str(),
                  cp.winner_tps, cp.winner_ms_win, cp.winner_tok_win);
      std::fflush(stdout);
      if (has(o, "find-only")) return 0;
      Opt final_o = o;
      final_o.erase("find-profile");
      const std::string clean_s3 = strip_auto_policy_tokens(base_s3);
      final_o["track-opt"] = merge_s3_track_opt(clean_s3.empty() ? cp.winner_s3_add : (clean_s3 + ";" + cp.winner_s3_add));
      std::printf("\n=== [FIND-PROFILE RUNNING FULL BENCHMARK WITH %s (%s)] ===\n", cp.winner_name.c_str(), final_o["track-opt"].c_str());
      std::fflush(stdout);
      return bench_one(pos, final_o, mf, mb);
    }
#if defined(__linux__)
    cpu_set_t mask0;
    CPU_ZERO(&mask0);
    const bool have_mask = pthread_getaffinity_np(pthread_self(), sizeof mask0, &mask0) == 0;
#endif
    const auto pfiles = split(get(o, "prompts"), ',');
    std::string trial_prompts = pfiles.empty() ? std::string() : pfiles[0];
    if (pfiles.size() >= 2) trial_prompts += "," + pfiles[1];
    const std::string clean_s3 = strip_auto_policy_tokens(base_s3);
    struct Cand {
      const char* name;
      std::string s3_add;
      double tps = 0.0, ms_win = 0.0, tok_win = 0.0;
      std::vector<std::string> lossy;
      std::vector<std::string> extra_lossy;
      bool rejected_lossy = false;
    };
    std::vector<Cand> cands = {
      {"base", "auto_policy=0", 0.0, 0.0, 0.0, {}, {}, false},
      {"auto_std", "auto_policy=1", 0.0, 0.0, 0.0, {}, {}, false},
      {"auto_fast", "auto_policy=2", 0.0, 0.0, 0.0, {}, {}, false},
    };
    constexpr int ref_idx = 1;  // auto_std (auto_policy=1): reference default quality tier
    struct WcGuard {
      bool enabled = false;
      ~WcGuard() { if (enabled) try { gpu::set_weight_cache(false); } catch (...) {} }
    } wc_guard;
    if (!has(o, "stages")) { gpu::set_weight_cache(true); wc_guard.enabled = true; }
    for (size_t ci = 0; ci < cands.size(); ++ci) {
#if defined(__linux__)
      if (have_mask && pthread_setaffinity_np(pthread_self(), sizeof mask0, &mask0) != 0)
        fail("bench --find-profile: cannot restore the CPU mask");
#endif
      offload::reset_process_state();
      Opt trial_o = o;
      trial_o.erase("find-profile");
      trial_o.erase("tokens-out");
      trial_o["prompts"] = trial_prompts;
      trial_o["gen"] = get(o, "find-gen", "64");
      trial_o["no-s1"] = "1";
      trial_o.erase("warm");
      trial_o.erase("s1-after");
      trial_o["bench-warmup"] = get(o, "find-warmup", "1");
      trial_o["bench-passes"] = get(o, "find-passes", "2");
      trial_o["track-opt"] = merge_s3_track_opt(clean_s3.empty() ? cands[ci].s3_add : (clean_s3 + ";" + cands[ci].s3_add));
      std::printf("\n=== [FIND-PROFILE TRIAL %zu/%zu: %s (%s)] ===\n", ci + 1, cands.size(), cands[ci].name, trial_o["track-opt"].c_str());
      std::fflush(stdout);
      g_last_bench_tps = 0.0;
      g_last_bench_ms_win = 0.0;
      g_last_bench_tok_win = 0.0;
      g_last_bench_lossy.clear();
      bench_one(pos, trial_o, mf, mb);
      cands[ci].tps = g_last_bench_tps;
      cands[ci].ms_win = g_last_bench_ms_win;
      cands[ci].tok_win = g_last_bench_tok_win;
      cands[ci].lossy = g_last_bench_lossy;
    }
    std::vector<std::string> allowed_lossy;
    auto allow_lever = [&](const std::string& lv) {
      const std::string nl = norm_lossy_name(lv);
      if (!nl.empty() && std::find(allowed_lossy.begin(), allowed_lossy.end(), nl) == allowed_lossy.end())
        allowed_lossy.push_back(nl);
    };
    for (const auto& lv : cands[ref_idx].lossy) allow_lever(lv);
    if (has(o, "opt-in")) {
      for (const auto& lv : split(get(o, "opt-in"), ',')) allow_lever(lv);
    }
    if (!allow_lossy_search) {
      for (size_t ci = 0; ci < cands.size(); ++ci) {
        if (static_cast<int>(ci) == ref_idx) continue;
        for (const auto& lv : cands[ci].lossy) {
          const std::string nl = norm_lossy_name(lv);
          if (std::find(allowed_lossy.begin(), allowed_lossy.end(), nl) == allowed_lossy.end()) {
            cands[ci].extra_lossy.push_back(lv);
            cands[ci].rejected_lossy = true;
          }
        }
      }
    }
    constexpr double kWinnerMargin = 1.02;
    int best_idx = ref_idx;
    for (size_t ci = 0; ci < cands.size(); ++ci) {
      if (static_cast<int>(ci) == ref_idx || cands[ci].rejected_lossy) continue;
      const double min_tps = (best_idx == ref_idx) ? (cands[ref_idx].tps * kWinnerMargin) : cands[best_idx].tps;
      if (cands[ci].tps > min_tps && cands[ci].tps > cands[ref_idx].tps * kWinnerMargin) {
        best_idx = static_cast<int>(ci);
      }
    }
    auto join_list = [](const std::vector<std::string>& v) {
      if (v.empty()) return std::string("none");
      std::string s;
      for (size_t i = 0; i < v.size(); ++i) {
        if (i) s += ",";
        s += v[i];
      }
      return s;
    };
    std::printf("\n=== [FIND-PROFILE SUMMARY] ===\n");
    std::printf("  iso-quality guard: %s, winner's curse margin: +2.0%%\n",
                allow_lossy_search ? "off (--allow-lossy-search)" : "on");
    for (size_t ci = 0; ci < cands.size(); ++ci) {
      std::string tag;
      if (cands[ci].rejected_lossy) {
        tag = std::format("  [rejected: quality tier mismatch vs iso-quality guard] (+{})", join_list(cands[ci].extra_lossy));
      } else if (static_cast<int>(ci) == best_idx) {
        tag = "  <-- SELECTED OPTIMAL PROFILE";
      } else if (cands[ci].tps > cands[ref_idx].tps) {
        tag = "  [within 2.0% winner's curse margin of auto_std]";
      }
      std::printf("  [%s] %-10s : %7.2f tok/s  (%6.2f ms/win, %.3f tok/win)  [lossy: %s]%s\n",
                  static_cast<int>(ci) == best_idx ? "*" : " ", cands[ci].name, cands[ci].tps, cands[ci].ms_win, cands[ci].tok_win,
                  join_list(cands[ci].lossy).c_str(), tag.c_str());
    }
    if (!no_prof_cache && !cache_path.empty()) {
      std::error_code ec;
      std::filesystem::create_directories(cache_path.parent_path(), ec);
      const auto tick = static_cast<unsigned long long>(
          std::chrono::steady_clock::now().time_since_epoch().count());
      const std::filesystem::path tmp_path =
          std::filesystem::path(cache_path.string() + std::format(".tmp.{:x}", tick));
      std::ofstream out(tmp_path, std::ios::binary | std::ios::trunc);
      if (out.is_open()) {
        out << "winner_name=" << cands[best_idx].name << "\n"
            << "winner_s3_add=" << cands[best_idx].s3_add << "\n"
            << std::format("winner_tps={:.2f}\nwinner_ms_win={:.2f}\nwinner_tok_win={:.3f}\n",
                           cands[best_idx].tps, cands[best_idx].ms_win, cands[best_idx].tok_win);
        for (const auto& c : cands) {
          out << std::format("{}_tps={:.2f}\n", c.name, c.tps);
        }
        out << "sig=" << sig << "\n";
        out.close();
        if (out) {
          std::filesystem::rename(tmp_path, cache_path, ec);
          if (!ec) {
            std::printf("=== [FIND-PROFILE SAVED TO CACHE: %s -> %s (%s)] ===\n",
                        cache_path.string().c_str(), cands[best_idx].name, cands[best_idx].s3_add.c_str());
          } else {
            std::filesystem::remove(tmp_path, ec);
          }
        } else {
          std::filesystem::remove(tmp_path, ec);
        }
      }
    }
    std::fflush(stdout);
    if (has(o, "find-only")) {
      gpu::set_weight_cache(false);
      return 0;
    }
#if defined(__linux__)
    if (have_mask && pthread_setaffinity_np(pthread_self(), sizeof mask0, &mask0) != 0)
      fail("bench --find-profile: cannot restore the CPU mask");
#endif
    offload::reset_process_state();
    Opt final_o = o;
    final_o.erase("find-profile");
    final_o["track-opt"] = merge_s3_track_opt(clean_s3.empty() ? cands[best_idx].s3_add : (clean_s3 + ";" + cands[best_idx].s3_add));
    std::printf("\n=== [FIND-PROFILE RUNNING FULL BENCHMARK WITH %s (%s)] ===\n", cands[best_idx].name, final_o["track-opt"].c_str());
    std::fflush(stdout);
    const int rc = bench_one(pos, final_o, mf, mb);
    gpu::set_weight_cache(false);
    return rc;
  }
  if (!has(o, "arms")) {
    const bool use_prof_cache = has(o, "use-profile-cache") ||
                                (std::getenv("VX_USE_PROFILE_CACHE") && std::atoi(std::getenv("VX_USE_PROFILE_CACHE")) > 0);
    const bool explicit_ap = (base_s3.find("auto_policy=") != std::string::npos) ||
                             (std::getenv("VX_AUTO_POLICY") && *std::getenv("VX_AUTO_POLICY"));
    if (use_prof_cache && !explicit_ap) {
      Opt run_o = o;
      CachedProfile cp;
      std::string sig;
      const auto cache_path = profile_cache_path(pos[0], o, base_s3, &sig);
      if (!no_prof_cache && !cache_path.empty() && load_profile_cache(cache_path, sig, cp)) {
        std::printf("=== [PROFILE CACHE LOADED: %s -> %s (%s, cached %.2f tok/s)] ===\n",
                    cache_path.string().c_str(), cp.winner_name.c_str(), cp.winner_s3_add.c_str(), cp.winner_tps);
        std::fflush(stdout);
        run_o["track-opt"] = merge_s3_track_opt(base_s3.empty() ? cp.winner_s3_add : (base_s3 + ";" + cp.winner_s3_add));
        return bench_one(pos, run_o, mf, mb);
      }
    }
    return bench_one(pos, o, mf, mb);
  }
  std::ifstream f(get(o, "arms"));
  if (!f) fail("bench --arms {}: cannot read", get(o, "arms"));
  std::vector<std::pair<std::string, Opt>> arms;
  for (std::string line; std::getline(f, line);) {
    if (!line.empty() && line.back() == '\r') line.pop_back();
    if (line.empty() || line[0] == '#') continue;
    const size_t tab = line.find('\t');
    const std::string name = line.substr(0, tab);
    if (name.empty() || name.find_first_of(" \t") != std::string::npos) fail("bench --arms: bad arm name in '{}'", line);
    Opt a = o;
    a.erase("arms");
    a["arm"] = name;
    std::vector<std::string> tok;
    std::stringstream ss(tab == std::string::npos ? std::string() : line.substr(tab + 1));
    for (std::string t; ss >> t;) tok.push_back(t);
    for (size_t i = 0; i < tok.size(); ++i) {
      if (tok[i].rfind("--", 0) != 0) fail("bench --arms {}: '{}' is not an option", name, tok[i]);
      const std::string rest = tok[i].substr(2);
      const size_t eq = rest.find('=');
      const std::string k = eq != std::string::npos ? rest.substr(0, eq) : rest;
      // --env: the switches are process-wide (read once into statics): one value for the whole bundle (the harness groups by it)
      if (k == "arms" || k == "arm" || k == "env") fail("bench --arms {}: --{} cannot be set per arm", name, k);
      apply_spec_flag_token(tok, i, a, "bench --arms " + name + ": ");
    }
    {
      const std::string am = kern::resolve_mode_string(
          has(a, "mode") ? std::optional<std::string>(get(a, "mode")) : std::nullopt, "default");
      const kern::ModePreset amp = kern::parse_mode_preset(am, "bench --arms " + name + ": --mode");
      kern::validate_selection_csv(get(a, "opt-in", ""), has(a, "opt-in"), get(a, "disable", ""), has(a, "disable"));
      kern::Selection asel;
      asel.mode = amp.mode;
      asel.fast_preset = amp.fast_preset;
      asel.lossless_preset = amp.lossless_alias;
      asel.verify = get(a, "verify",
                        (has(a, "no-s1") && (asel.mode == kern::Mode::Default || asel.lossless_preset)) ? "0" : "1") != "0";
      if (has(a, "opt-in")) asel.opt_in = kern::split_selection_csv(get(a, "opt-in"), "--opt-in");
      asel.disable = kern::split_selection_csv(
          get(a, "disable", (asel.mode == kern::Mode::Default || asel.lossless_preset) ? "none" : "*/dense2"),
          "--disable");
      if (is_no_relax(a) && std::find(asel.disable.begin(), asel.disable.end(), "relax") == asel.disable.end()) {
        if (asel.disable.size() == 1 && asel.disable[0] == "none") asel.disable[0] = "relax";
        else asel.disable.push_back("relax");
      }
      if (has(a, "reproducible") && get(a, "reproducible", "1") != "0") asel.require_batch_invariance = true;
      if (has(a, "track-opt")) {
        const std::string topt = get(a, "track-opt");
        if (topt.rfind("s3:", 0) == 0 && topt.find("repro=1") != std::string::npos) asel.require_batch_invariance = true;
      }
      serve::apply_cli_selection_overrides(a, asel);
      kern::apply_mode_preset(asel, amp);
      kern::validate_selection_options(asel);
      kern::validate_lossy_env_gates(asel, false);
    }
    arms.emplace_back(name, std::move(a));
  }
  if (arms.empty()) fail("bench --arms {}: no arm", get(o, "arms"));
#if defined(__linux__)
  cpu_set_t mask0;
  CPU_ZERO(&mask0);
  const bool have_mask = pthread_getaffinity_np(pthread_self(), sizeof mask0, &mask0) == 0;
#endif
  int rc = 0;
  size_t ran = 0;
  // the weights (dense arena, drafter tensors and experts, head) stay on the card between arms: the next engine takes
  // them over (gpu/weight_cache.h); only S3's re-placement moves weights
  struct ArmsWcGuard {
    ~ArmsWcGuard() { try { gpu::set_weight_cache(false); } catch (...) {} }
  } arms_wc_guard;
  gpu::set_weight_cache(true);
  for (const auto& [name, a] : arms) {
#if defined(__linux__)
    if (have_mask && pthread_setaffinity_np(pthread_self(), sizeof mask0, &mask0) != 0) fail("bench --arms: cannot restore the CPU mask");
#endif
    offload::reset_process_state();
    std::printf("ARM %s START %s\n", name.c_str(), iso_now().c_str());
    std::fflush(stdout);
    int r = 0;
    ++ran;
    try {
      r = bench_one(pos, a, mf, mb);
    } catch (const std::exception& e) {
      std::fprintf(stderr, "vx-spec: arm %s: %s\n", name.c_str(), e.what());
      r = 1;
    }
    std::printf("ARM %s END %s rc=%d\n", name.c_str(), iso_now().c_str(), r);
    std::fflush(stdout);
    if (r != 0) {
      rc = r;
      break;
    }
  }
  const size_t taken = gpu::set_weight_cache(false);
  std::printf("bench --arms: %zu of %zu arms run, rc %d; weight blocks taken over from an earlier engine: %zu\n", ran, arms.size(), rc,
              taken);
  return rc;
}

// ---- stat: the target distribution on the real model ---------------------------------------------------------------
// A small tree of contexts (every path of length <= depth over the top-k tokens of each target / drafter step) is
// computed once on the GPU (target logits through prefill-chain windows, drafter q through the MTP); then the S2
// sampler runs `samples` speculative windows from Philox seeds and `samples` plain samples of the same length, and the
// joint distribution of the first depth+1 tokens is compared: chi-square against the exact target probabilities, and
// the exact speculative distribution by enumeration on the same logits (max |diff|).
// upper regularized incomplete gamma Q(a, x) (series / Lentz continued fraction): chi-square p = Q(df / 2, x / 2)
double gammq(double a, double x) {
  if (x <= 0) return 1.0;
  const double gln = std::lgamma(a);
  if (x < a + 1) {
    double ap = a, sum = 1.0 / a, del = sum;
    for (int n = 0; n < 10000; ++n) {
      ap += 1;
      del *= x / ap;
      sum += del;
      if (std::fabs(del) < std::fabs(sum) * 1e-16) break;
    }
    return 1.0 - sum * std::exp(-x + a * std::log(x) - gln);
  }
  double b = x + 1 - a, c = 1e300, d = 1.0 / b, h = d;
  for (int i = 1; i < 10000; ++i) {
    const double an = -i * (i - a);
    b += 2;
    d = an * d + b;
    if (std::fabs(d) < 1e-300) d = 1e-300;
    c = b + an / c;
    if (std::fabs(c) < 1e-300) c = 1e-300;
    d = 1.0 / d;
    const double del = d * c;
    h *= del;
    if (std::fabs(del - 1.0) < 1e-16) break;
  }
  return std::exp(-x + a * std::log(x) - gln) * h;
}

struct Chi {
  double chi2 = 0, p = 1;
  int bins = 0;
};
// observed counts against expected probabilities; bins with expected < 5 are pooled into one
Chi chi_square(const std::map<std::vector<int32_t>, int64_t>& obs, const std::map<std::vector<int32_t>, double>& exp_p, int64_t n) {
  Chi c;
  double pool_o = 0, pool_e = 0;
  for (const auto& [k, pe] : exp_p) {
    const double e = pe * static_cast<double>(n);
    const auto it = obs.find(k);
    const double o = it == obs.end() ? 0.0 : static_cast<double>(it->second);
    if (e < 5) {
      pool_o += o, pool_e += e;
      continue;
    }
    c.chi2 += (o - e) * (o - e) / e;
    ++c.bins;
  }
  for (const auto& [k, o] : obs)
    if (!exp_p.count(k)) pool_o += static_cast<double>(o);  // outside the target support: must be 0
  if (pool_e > 0 || pool_o > 0) {
    c.chi2 += pool_e > 0 ? (pool_o - pool_e) * (pool_o - pool_e) / pool_e : 1e30;
    ++c.bins;
  }
  c.p = c.bins > 1 ? gammq(0.5 * (c.bins - 1), 0.5 * c.chi2) : 1.0;
  return c;
}

int cmd_stat(const std::vector<std::string>& pos, const Opt& o) {
  if (pos.empty() || !has(o, "prompt") || !has(o, "drafter")) fail("usage: vx-spec stat M.gguf --prompt F --drafter F.vxd [--samples N] [...]");
  const auto mf = gguf::ModelFiles::open(pos[0]);
  const auto mb = model::bind_qwen4exp(mf);
  const auto prompt = read_ids(get(o, "prompt"));
  if (prompt.empty()) fail("stat: prompt {} is empty", get(o, "prompt"));
  SamplerConfig cfg;
  parse_validated_sampler_opts(o, cfg, "1", "4", "repeat-penalty", true);
  const int64_t S = parse_strict_i64(get(o, "samples", "100000"), "--samples");
  if (S <= 0 || S > 100'000'000) fail("stat: --samples must be in [1, 100000000] (got {})", S);
  const auto pols = split(get(o, "policies", "sampled4d2b2,tree4d2b2"), ',');
  int D = 0;
  for (const auto& pn : pols) D = std::max(D, parse_policy(pn).max_depth);
  const int L = D + 1;  // tokens compared: a window decides at most D + 1
  Setup s = setup(o, prompt.size(), 8, 1);
  s.sc.max_req = 1;
  SpecEngine se(mf, mb, s.cfg, s.sc);
  std::printf("%s", se.report().c_str());
  if (!se.has_drafter()) fail("stat needs the drafter");
  const int Rm = s.sc.max_rows;
  // the root: argmax after the prompt
  int32_t root = -1;
  {
    const int r = se.open_request();
    root = argmax_of(se.prefill(r, prompt));
    se.close_request(r);
  }
  // universe of contexts, breadth first: node 0 = root
  struct UNode {
    int32_t token, parent, depth;
    std::vector<int32_t> path;  // tokens after the root
  };
  std::vector<UNode> U{{root, -1, 0, {}}};
  std::map<std::vector<int32_t>, int32_t> by_path{{{}, 0}};
  std::vector<Dist> P, Q;
  SamplerState st0;
  st0.base = std::make_shared<std::vector<int32_t>>(prompt);
  st0.nbase = prompt.size();
  const SamplerState root_st = advance(st0, cfg, root);
  const auto state_of = [&](int32_t u) {
    SamplerState x = root_st;
    for (int32_t t : U[static_cast<size_t>(u)].path) x = advance(x, cfg, t);
    return x;
  };
  DraftTree utree;  // the universe as a DraftTree (stable indices for the drafter's scratch slots)
  utree.root_pos = static_cast<int32_t>(prompt.size());
  utree.nodes.push_back(DraftNode{});
  utree.nodes[0].token = root;
  const auto add_child = [&](int32_t par, int32_t tok) {
    std::vector<int32_t> pth = U[static_cast<size_t>(par)].path;
    pth.push_back(tok);
    if (by_path.count(pth)) return;
    const int32_t id = static_cast<int32_t>(U.size());
    U.push_back({tok, par, U[static_cast<size_t>(par)].depth + 1, pth});
    by_path[pth] = id;
    DraftNode n;
    n.token = tok;
    n.parent = par;
    n.depth = U.back().depth;
    n.id = id;
    utree.nodes.push_back(n);
    utree.nodes[static_cast<size_t>(par)].children.push_back(id);
  };
  int windows = 0;
  for (int d = 0; d < L; ++d) {
    std::vector<int32_t> level;
    for (int32_t u = 0; u < static_cast<int32_t>(U.size()); ++u)
      if (U[static_cast<size_t>(u)].depth == d) level.push_back(u);
    P.resize(U.size());
    Q.resize(U.size());
    // target logits: windows of (root + the ancestors + a chunk of this level), each on a fresh request
    size_t i = 0;
    bool drafted = false;
    while (i < level.size()) {
      std::vector<int32_t> anc_set;
      for (int32_t u = 1; u < static_cast<int32_t>(U.size()); ++u)
        if (U[static_cast<size_t>(u)].depth < d) anc_set.push_back(u);
      const size_t room = static_cast<size_t>(Rm) - 1 - anc_set.size();
      if (room == 0 || static_cast<int>(anc_set.size()) + 2 > Rm) fail("stat: the universe does not fit a window of {} rows", Rm);
      std::vector<int32_t> chunk(level.begin() + static_cast<std::ptrdiff_t>(i),
                                 level.begin() + static_cast<std::ptrdiff_t>(std::min(level.size(), i + (d == 0 ? 1 : room))));
      i += chunk.size();
      DraftTree t;
      t.root_pos = utree.root_pos;
      std::map<int32_t, int32_t> to_t{{0, 0}};
      t.nodes.push_back(utree.nodes[0]);
      t.nodes[0].children.clear();
      std::vector<int32_t> members = anc_set;
      for (int32_t u : chunk)
        if (u != 0) members.push_back(u);
      for (int32_t u : members) {
        DraftNode n = utree.nodes[static_cast<size_t>(u)];
        n.children.clear();
        n.parent = to_t.at(U[static_cast<size_t>(u)].parent);
        n.id = static_cast<int32_t>(t.nodes.size());
        to_t[u] = n.id;
        t.nodes.push_back(n);
        t.nodes[static_cast<size_t>(n.parent)].children.push_back(n.id);
      }
      const int r = se.open_request();
      se.prefill(r, prompt);
      const VerifyOut vo = se.verify({{r, &t, true, false}});
      ++windows;
      for (int32_t u : chunk) P[static_cast<size_t>(u)] = make_dist(vo.nodes[0][static_cast<size_t>(to_t.at(u))].logits.data(),
                                                                    static_cast<int32_t>(vo.nodes[0][0].logits.size()), cfg, state_of(u));
      if (d < D && !drafted) {  // drafter logits of the whole level on this request (its root step is still waiting)
        const auto zs = se.drafter_logits(r, utree, level);
        for (size_t k = 0; k < level.size(); ++k)
          Q[static_cast<size_t>(level[k])] = make_dist(zs[k].data(), static_cast<int32_t>(zs[k].size()), cfg, state_of(level[k]));
        drafted = true;
      }
      se.close_request(r);
    }
    if (d + 1 < L)
      for (int32_t u : level) {
        for (int32_t t : P[static_cast<size_t>(u)].tok) add_child(u, t);
        if (d < D)
          for (int32_t t : Q[static_cast<size_t>(u)].tok) add_child(u, t);
      }
  }
  std::printf("stat: prompt %zu tokens, root %d, %s, %d tokens per sample, universe %zu contexts, %d verify windows\n", prompt.size(), root,
              cfg.describe().c_str(), L, U.size(), windows);
  // exact target joint distribution of L tokens
  std::map<std::vector<int32_t>, double> exact;
  {
    std::function<void(int32_t, double)> rec = [&](int32_t u, double pr) {
      if (static_cast<int>(U[static_cast<size_t>(u)].depth) == L) return;
      for (size_t k = 0; k < P[static_cast<size_t>(u)].size(); ++k) {
        std::vector<int32_t> pth = U[static_cast<size_t>(u)].path;
        pth.push_back(P[static_cast<size_t>(u)].tok[k]);
        const double q = pr * P[static_cast<size_t>(u)].p[k];
        if (static_cast<int>(pth.size()) == L) exact[pth] += q;
        else rec(by_path.at(pth), q);
      }
    };
    rec(0, 1.0);
  }
  const int pos0 = static_cast<int32_t>(prompt.size()) + 1;
  const auto continue_plain = [&](std::vector<int32_t>& out, Decider& dec) {
    while (static_cast<int>(out.size()) < L) {
      const int32_t u = by_path.at(out);
      const int32_t ix = dec.pick(P[static_cast<size_t>(u)], pos0 + static_cast<int32_t>(out.size()), 0, 0, Draw::Plain);
      out.push_back(P[static_cast<size_t>(u)].tok[static_cast<size_t>(ix)]);
    }
  };
  int fails = 0;
  // plain sampling (control)
  {
    std::map<std::vector<int32_t>, int64_t> cnt;
    for (int64_t k = 0; k < S; ++k) {
      PhiloxDecider dec(0x5EED0000ull + static_cast<uint64_t>(k));
      std::vector<int32_t> out;
      continue_plain(out, dec);
      ++cnt[out];
    }
    const Chi c = chi_square(cnt, exact, S);
    std::printf("plain sampling: %lld samples, chi2 %.1f over %d bins, p = %.4f\n", static_cast<long long>(S), c.chi2, c.bins, c.p);
  }
  for (const auto& pn : pols) {
    const TreePolicy pol = parse_policy(pn);
    const auto map_node = [&](const DraftTree& t, int32_t v) {
      std::vector<int32_t> pth;
      for (int32_t k = v; k > 0; k = t.nodes[static_cast<size_t>(k)].parent) pth.push_back(t.nodes[static_cast<size_t>(k)].token);
      std::reverse(pth.begin(), pth.end());
      return by_path.at(pth);
    };
    std::vector<int32_t> last;
    double last_tokens = 0;
    const auto window = [&](Decider& dec) {
      const DrafterFn drafter = [&](const DraftTree& t, const std::vector<int32_t>& nodes, std::vector<Dist>& qs) {
        qs.clear();
        for (int32_t v : nodes) qs.push_back(Q.at(static_cast<size_t>(map_node(t, v))));
      };
      DraftTree t = build_tree(root, utree.root_pos, pol, drafter, dec);
      const TargetFn tgt = [&](int32_t v) -> const Dist& { return P.at(static_cast<size_t>(map_node(t, v))); };
      const AcceptResult ar = verify_tree(t, tgt, dec);
      std::vector<int32_t> out = ar.tokens;
      if (static_cast<int>(out.size()) > L) out.resize(static_cast<size_t>(L));
      last_tokens = static_cast<double>(ar.tokens.size());
      continue_plain(out, dec);
      last = out;
    };
    std::map<std::vector<int32_t>, int64_t> cnt;
    double tok_sum = 0;
    for (int64_t k = 0; k < S; ++k) {
      PhiloxDecider dec(0xC0FFEE00000ull + static_cast<uint64_t>(k));
      window(dec);
      ++cnt[last];
      tok_sum += last_tokens;
    }
    const Chi c = chi_square(cnt, exact, S);
    // exact speculative distribution on the same logits
    std::map<std::vector<int32_t>, double> spec_exact;
    std::vector<int32_t> script;
    int64_t leaves = 0;
    double e_tokens = 0;
    enumerate(
        window,
        [&](double pr) {
          spec_exact[last] += pr;
          e_tokens += pr * last_tokens;
        },
        script, leaves);
    double md = 0;
    for (const auto& [k, pe] : exact) md = std::max(md, std::fabs(pe - (spec_exact.count(k) ? spec_exact.at(k) : 0.0)));
    for (const auto& [k, ps] : spec_exact)
      if (!exact.count(k)) md = std::max(md, ps);
    const bool ok = c.p >= 0.01 && md <= 1e-12;
    fails += ok ? 0 : 1;
    std::printf("%s %s: %lld windows from Philox seeds, chi2 %.1f over %d bins, p = %.4f; exact enumeration on the same logits: %lld leaves, "
                "max |P_spec - P_target| = %.3g; tokens/window sampled %.4f, exact %.4f\n",
                ok ? "ok  " : "FAIL", pn.c_str(), static_cast<long long>(S), c.chi2, c.bins, c.p, static_cast<long long>(leaves), md, tok_sum / S,
                e_tokens);
    std::fflush(stdout);
  }
  return fails ? 2 : 0;
}

// ---- tfkl: teacher-forced logits of S2's certain chains against the engine's T = 1 decode -----------------------------
// Same process, same placement (S3's stage when its track is on): per prompt, position by position, the S1 decode
// (Engine::step, one row per window) and S2's prefill chains (windows of up to Rw certain rows through the tree
// kernels) give the logits after each prefix; KL(S1 || S2) over the vocabulary in double, argmax agreement: mean
// over every position <= 0.001 and greedy identical (checked by check); also p99 / max and argmax flips per 1,000.
double kl_of(const std::vector<float>& a, const std::vector<float>& b) {
  double ma = -1e300, mb = -1e300;
  for (size_t i = 0; i < a.size(); ++i) ma = std::max(ma, static_cast<double>(a[i])), mb = std::max(mb, static_cast<double>(b[i]));
  double za = 0, zb = 0;
  for (size_t i = 0; i < a.size(); ++i) za += std::exp(static_cast<double>(a[i]) - ma), zb += std::exp(static_cast<double>(b[i]) - mb);
  const double la = std::log(za), lb = std::log(zb);
  double kl = 0;
  for (size_t i = 0; i < a.size(); ++i) {
    const double lpa = static_cast<double>(a[i]) - ma - la, lpb = static_cast<double>(b[i]) - mb - lb;
    kl += std::exp(lpa) * (lpa - lpb);
  }
  return std::max(kl, 0.0);
}

// Original regular-vx KL(ref || arm) and NLL arithmetic, names changed only.
struct GoldKl {
  double kl = 0;
  size_t am = 0, ar = 0;
  double lse_ref = 0, lse = 0;  // log-sum-exp of the reference and of the GPU logits (NLL = lse - logit[token])
};
GoldKl gold_kl_ref(const float* ref, const float* lg, size_t V) {
  auto lse = [&](const float* v, size_t& am) {
    double m = v[0];
    am = 0;
    for (size_t j = 1; j < V; ++j)
      if (v[j] > m) m = v[j], am = j;
    double s = 0;
    for (size_t j = 0; j < V; ++j) s += std::exp(static_cast<double>(v[j]) - m);
    return m + std::log(s);
  };
  GoldKl k;
  const double lr = lse(ref, k.ar), lt = lse(lg, k.am);
  k.lse_ref = lr;
  k.lse = lt;
  for (size_t j = 0; j < V; ++j) {
    const double a = static_cast<double>(ref[j]) - lr;
    k.kl += std::exp(a) * (a - (static_cast<double>(lg[j]) - lt));
  }
  return k;
}

// Raw logits use the existing regular-vx KL/NLL formula below. No exactness threshold is applied to this lossy quality-gate diagnostic.
struct GoldTfMeta {
  size_t pos = 0;
  uint64_t window = 0;
  int node = 0, parent = -1, depth = 0, certain = 0, executed = 0, pruned = -1;
};

int cmd_tfkl_verify_gold(const std::vector<std::string>& pos, const Opt& o) {
  if (pos.empty() || !has(o, "prompts") || !has(o, "kl-ref") || !has(o, "kl-dump") || !has(o, "gold-map"))
    fail("usage: vx-spec tfkl M.gguf --verify-gold --prompts F1,F2.. --kl-ref R1,R2.. --kl-dump F --gold-map F [--logits-out PREFIX] [--kl-off-ref R1,R2.. --kl-off-dump F]");
  if (has(o, "kl-off-ref") != has(o, "kl-off-dump")) fail("gold verify: --kl-off-ref and --kl-off-dump belong together");
  const auto prompt_files = split(get(o, "prompts"), ',');
  const auto refs = split(get(o, "kl-ref"), ',');
  const auto off_refs = has(o, "kl-off-ref") ? split(get(o, "kl-off-ref"), ',') : std::vector<std::string>{};
  if (refs.size() != prompt_files.size() || (!off_refs.empty() && off_refs.size() != prompt_files.size()))
    fail("gold verify: each reference set needs exactly one file per original segment");
  const auto mf = gguf::ModelFiles::open(pos[0]);
  const auto mb = model::bind_qwen4exp(mf);
  const size_t V = static_cast<size_t>(mb.hp.n_vocab);
  if (!V) fail("gold verify: empty vocabulary");
  std::vector<std::vector<int32_t>> prompts;
  size_t longest = 0, expected_raw = 0, expected_scored = 0;
  for (const auto& f : prompt_files) {
    auto ids = read_ids(f);
    if (ids.empty()) fail("gold verify: empty original segment {}", f);
    for (int32_t token : ids) if (token < 0 || static_cast<size_t>(token) >= V) fail("gold verify: token outside vocabulary in {}", f);
    longest = std::max(longest, ids.size());
    expected_raw += ids.size(); expected_scored += ids.size() - 1;
    prompts.push_back(std::move(ids));
  }
  const auto policy_names = split(get(o, "policies", "chain3c0.5"), ',');
  if (policy_names.size() != 1 || policy_names[0].rfind("chain", 0) != 0)
    fail("gold verify: fixed gold path uses one existing chain policy, not an off-path proposal builder");
  const auto policy = parse_policy(policy_names[0]);
  Setup s = setup(o, longest, 0, 1);
  const int rows_per_window = std::min({1 + policy.max_nodes, 1 + policy.max_depth, s.sc.max_rows, s.cfg.max_rows});
  if (!policy.chain() || rows_per_window <= 0) fail("gold verify: invalid original chain/window setting");
  const auto check_ref_size = [&](const std::string& path, size_t rows) {
    std::ifstream file(path, std::ios::binary | std::ios::ate);
    if (!file || file.tellg() != static_cast<std::streamoff>(rows * V * sizeof(float)))
      fail("gold verify: reference {} does not contain exactly {} raw rows x {} logits", path, rows, V);
  };
  for (size_t i = 0; i < prompts.size(); ++i) {
    check_ref_size(refs[i], prompts[i].size());
    if (!off_refs.empty()) check_ref_size(off_refs[i], prompts[i].size());
  }

  // Keep the existing TF collection-then-score order. Reference I/O / KL / optional OFF-file output do not run between GPU windows.
  std::vector<std::vector<std::vector<float>>> logits(prompts.size());
  std::vector<std::vector<GoldTfMeta>> metadata(prompts.size());
  size_t raw_rows = 0, scored_rows = 0, deep_noncommit_rows = 0;
  uint64_t windows = 0;
  const auto write_map = [&](const char* status) {
    std::ofstream f(get(o, "gold-map"));
    if (!f) fail("gold verify: cannot write node map");
    f << "seg\tpos\twindow\tnode\tparent\tdepth\tcertain\texecuted\tpruned\ttoken\tnext_token\tprefix_len\tscored\n";
    for (size_t seg = 0; seg < prompts.size(); ++seg)
      for (const auto& m : metadata[seg]) {
        const auto& ids = prompts[seg];
        f << seg << '\t' << m.pos << '\t' << m.window << '\t' << m.node << '\t' << m.parent << '\t' << m.depth << '\t'
          << m.certain << '\t' << m.executed << '\t' << m.pruned << '\t' << ids[m.pos] << '\t'
          << (m.pos + 1 < ids.size() ? ids[m.pos + 1] : -1) << '\t' << m.pos + 1 << '\t' << (m.pos + 1 < ids.size() ? 1 : 0) << '\n';
      }
    f.flush(); if (!f) fail("gold verify: node map write failed");
    std::ofstream state(get(o, "gold-map") + ".status.json");
    state << std::format("{{\"status\":\"{}\",\"segments\":{},\"expected_raw\":{},\"expected_scored\":{},\"raw_rows\":{},\"scored_rows\":{},\"windows\":{},\"deep_noncommit_rows\":{},\"actual_requests_per_window\":1,\"rows_per_window\":{},\"off_path_or_task_certified\":false}}\n",
                         status, prompts.size(), expected_raw, expected_scored, raw_rows, scored_rows, windows, deep_noncommit_rows, rows_per_window);
    state.flush(); if (!state) fail("gold verify: completeness record write failed");
  };
  write_map("COLLECTING");
  try {
    SpecEngine se(mf, mb, s.cfg, s.sc);
    std::printf("gold-verify TF: fixed original gold path, policy %s, actual 1 request, rows/window <=%d; configured maxreq %d engineRows %d maxRows %d; expected %zu raw / %zu next-token rows; raw collector %llu bytes\n",
                policy_names[0].c_str(), rows_per_window, s.sc.max_req, s.cfg.max_rows, s.sc.max_rows, expected_raw, expected_scored,
                static_cast<unsigned long long>(expected_raw * V * sizeof(float)));
    std::printf("%s", se.report().c_str()); std::fflush(stdout);
    for (size_t seg = 0; seg < prompts.size(); ++seg) {
      const auto& ids = prompts[seg];
      logits[seg].reserve(ids.size()); metadata[seg].reserve(ids.size());
      const int req = se.open_request();
      for (size_t first = 0; first < ids.size();) {
        const size_t count = std::min(static_cast<size_t>(rows_per_window), ids.size() - first);
        if (se.position(req) != static_cast<int>(first) || se.history(req).size() != first ||
            !std::equal(se.history(req).begin(), se.history(req).end(), ids.begin()))
          fail("gold verify: actual committed prefix differs at segment {} position {}", seg, first);
        auto tree = gold_tf::make_chain(ids, first, count);
        if (se.has_drafter() && first) {
          // Existing caller-given-tree API flushes the pending true steps. No proposal sampling chooses the input.
          std::vector<int32_t> nodes(count); std::iota(nodes.begin(), nodes.end(), 0);
          (void)se.drafter_logits(req, tree, nodes);
        }
        const std::vector<VerifyItem> items{{req, &tree, true, false}};
        auto out = se.verify(items);
        bool complete = out.rows == static_cast<int>(count) && out.nodes.size() == 1 && out.nodes[0].size() == count;
        if (logits[seg].size() != first || metadata[seg].size() != first) fail("gold verify: duplicate or missing prefix rows");
        for (size_t j = 0; j < count; ++j) {
          RowOut* row = out.nodes.size() == 1 && j < out.nodes[0].size() ? &out.nodes[0][j] : nullptr;
          const bool valid = row && !row->pruned && row->logits.size() == V;
          const auto& node = tree.nodes[j];
          metadata[seg].push_back({first + j, windows, static_cast<int>(j), node.parent, node.depth, j == 0 ? 1 : 0,
                                   valid ? 1 : 0, row ? (row->pruned ? 1 : 0) : -1});
          if (valid) {
            logits[seg].push_back(std::move(row->logits)); ++raw_rows;
            if (j && node.depth >= 2) ++deep_noncommit_rows;
          } else { logits[seg].emplace_back(); complete = false; }
        }
        ++windows;
        if (!complete) fail("gold verify INCOMPLETE: missing/pruned/unexecuted rows at segment {} position {}; denominator is not reduced", seg, first);
        if (first + count < ids.size()) {
          std::vector<int32_t> path;
          for (size_t j = 1; j < count; ++j) path.push_back(static_cast<int32_t>(j));
          se.commit(items, {path}, {ids[first + count]});  // known original gold next root, never a fabricated leaf target
        }
        first += count;
      }
      // As in the existing stat caller: final verify may close/drop its scratch without inventing a bonus token.
      se.close_request(req);
      std::printf("gold-verify collected seg %zu/%zu %s: %zu raw rows\n", seg + 1, prompts.size(), base_name(prompt_files[seg]).c_str(), logits[seg].size());
      std::fflush(stdout);
    }
    if (raw_rows != expected_raw) fail("gold verify INCOMPLETE: {} raw rows, expected {}", raw_rows, expected_raw);
    std::printf("%s", se.report().c_str());
    print_h6_work("gold-verify", se.stats());
    se.close();
    write_map("RAW_COMPLETE_SCORING_PENDING");
    std::printf("gold-verify raw phase complete; CPU reference scoring follows; no engine-throughput or quality verdict\n"); std::fflush(stdout);

    std::ofstream dump(get(o, "kl-dump"));
    if (!dump) fail("gold verify: cannot write original-format KL dump");
    constexpr const char* columns = "seg\tpos\tnll\targmax\tkl\tref_argmax\tref_nll\n";
    dump << columns;
    std::ofstream off_dump;
    if (!off_refs.empty()) { off_dump.open(get(o, "kl-off-dump")); if (!off_dump) fail("gold verify: cannot write OFF-relative KL dump"); off_dump << columns; }
    std::vector<float> ref(V), off_ref(V);
    double cpu_kl_sum = 0, off_kl_sum = 0;
    for (size_t seg = 0; seg < prompts.size(); ++seg) {
      std::ifstream input(refs[seg], std::ios::binary);
      std::ifstream off_input;
      if (!off_refs.empty()) off_input.open(off_refs[seg], std::ios::binary);
      std::ofstream raw_output;
      if (has(o, "logits-out")) {
        raw_output.open(std::format("{}.{}.f32", get(o, "logits-out"), seg), std::ios::binary);
        if (!raw_output) fail("gold verify: cannot preserve raw reference segment {}", seg);
      }
      for (size_t p = 0; p < prompts[seg].size(); ++p) {
        if (!input.read(reinterpret_cast<char*>(ref.data()), static_cast<std::streamsize>(V * sizeof(float))))
          fail("gold verify INCOMPLETE: CPU reference ended at segment {} position {}", seg, p);
        if (!off_refs.empty() && !off_input.read(reinterpret_cast<char*>(off_ref.data()), static_cast<std::streamsize>(V * sizeof(float))))
          fail("gold verify INCOMPLETE: OFF reference ended at segment {} position {}", seg, p);
        const auto& z = logits[seg][p];
        if (has(o, "logits-out")) raw_output.write(reinterpret_cast<const char*>(z.data()), static_cast<std::streamsize>(V * sizeof(float)));
        if (p + 1 == prompts[seg].size()) continue;  // raw row retained; no invented final next-token target
        const size_t next = static_cast<size_t>(prompts[seg][p + 1]);
        const GoldKl k = gold_kl_ref(ref.data(), z.data(), V);
        if (!std::isfinite(k.kl) || !std::isfinite(k.lse) || !std::isfinite(k.lse_ref)) fail("gold verify INCOMPLETE: non-finite CPU score");
        dump << std::format("{}\t{}\t{:.9g}\t{}\t{:.9g}\t{}\t{:.9g}\n", seg, p, k.lse - z[next], k.am, k.kl, k.ar, k.lse_ref - ref[next]);
        cpu_kl_sum += k.kl;
        if (!off_refs.empty()) {
          const GoldKl b = gold_kl_ref(off_ref.data(), z.data(), V);
          if (!std::isfinite(b.kl) || !std::isfinite(b.lse) || !std::isfinite(b.lse_ref)) fail("gold verify INCOMPLETE: non-finite OFF score");
          off_dump << std::format("{}\t{}\t{:.9g}\t{}\t{:.9g}\t{}\t{:.9g}\n", seg, p, b.lse - z[next], b.am, b.kl, b.ar, b.lse_ref - off_ref[next]);
          off_kl_sum += b.kl;
        }
        ++scored_rows;
      }
      if (raw_output.is_open()) { raw_output.flush(); if (!raw_output) fail("gold verify: raw reference write failed"); }
    }
    dump.flush(); if (!dump) fail("gold verify: KL dump write failed");
    if (off_dump.is_open()) { off_dump.flush(); if (!off_dump) fail("gold verify: OFF-relative dump write failed"); }
    if (scored_rows != expected_scored) fail("gold verify INCOMPLETE: {} scored positions, expected {}", scored_rows, expected_scored);
    write_map("COMPLETE");
    std::printf("gold-verify COMPLETE: segments %zu raw %zu/%zu scored %zu/%zu windows %llu deep-noncommit %zu CPUref KL mean %.9g",
                prompts.size(), raw_rows, expected_raw, scored_rows, expected_scored, static_cast<unsigned long long>(windows), deep_noncommit_rows,
                scored_rows ? cpu_kl_sum / static_cast<double>(scored_rows) : 0.0);
    if (!off_refs.empty()) std::printf(" OFFref KL mean %.9g", scored_rows ? off_kl_sum / static_cast<double>(scored_rows) : 0.0);
    std::printf("; measurement complete only, lossy quality gate judgment is separate from the 0.001 exactness bar\n");
    return 0;
  } catch (...) {
    write_map("INCOMPLETE");
    std::fprintf(stderr, "gold-verify INCOMPLETE: raw %zu/%zu scored %zu/%zu; required rows are not dropped from the denominator\n", raw_rows, expected_raw, scored_rows, expected_scored);
    throw;
  }
}

int cmd_tfkl(const std::vector<std::string>& pos, const Opt& o) {
  if (has(o, "verify-gold")) return cmd_tfkl_verify_gold(pos, o);
  if (pos.empty() || !has(o, "prompts")) fail("usage: vx-spec tfkl M.gguf --prompts F1,F2.. [engine options]");
  const auto mf = gguf::ModelFiles::open(pos[0]);
  const auto mb = model::bind_qwen4exp(mf);
  std::vector<std::vector<int32_t>> prompts;
  std::vector<std::string> names;
  size_t longest = 0;
  for (const auto& f : split(get(o, "prompts"), ',')) {
    auto ids = read_ids(f);
    if (ids.empty()) fail("tfkl: prompt {} is empty", f);
    prompts.push_back(std::move(ids));
    names.push_back(base_name(f));
    longest = std::max(longest, prompts.back().size());
  }
  if (prompts.empty()) fail("tfkl: no prompt files specified");
  Setup s = setup(o, longest, 4, 1);
  s.sc.max_req = 1;
  s.sc.allow_dflash2 = false;
  SpecEngine se(mf, mb, s.cfg, s.sc);
  std::printf("%s", se.report().c_str());
  gpu::Engine& eng = se.base();
  std::vector<double> all;
  int64_t flips = 0, n_all = 0;
  std::printf("| prompt | positions | KL mean | p99 | max | argmax agree | first > 1e-6 |\n|---|---|---|---|---|---|---|\n");
  for (size_t pi = 0; pi < prompts.size(); ++pi) {
    const auto& pr = prompts[pi];
    std::vector<std::vector<float>> a;  // S1 decode, one row per window
    {
      const int r = eng.open_request();
      std::vector<int32_t> next;
      for (int32_t tk : pr) {
        std::vector<std::vector<float>> lg;
        eng.step({{r, tk, true}}, next, &lg);
        a.push_back(std::move(lg[0]));
      }
      eng.close_request(r);
    }
    std::vector<std::vector<float>> b;  // S2 certain chains
    {
      const int r = se.open_request();
      b = se.prefill_logits(r, pr);
      se.close_request(r);
    }
    if (a.size() != b.size()) fail("tfkl: {} positions from the decode, {} from the chains", a.size(), b.size());
    std::vector<double> kl;
    int agree = 0, first = -1;
    for (size_t k = 0; k < a.size(); ++k) {
      kl.push_back(kl_of(a[k], b[k]));
      if (first < 0 && kl.back() > 1e-6) first = static_cast<int>(k);
      agree += argmax_of(a[k]) == argmax_of(b[k]) ? 1 : 0;
    }
    std::vector<double> sorted = kl;
    std::sort(sorted.begin(), sorted.end());
    const double mean = std::accumulate(kl.begin(), kl.end(), 0.0) / static_cast<double>(kl.size());
    std::printf("| %s | %zu | %.3g | %.3g | %.3g | %d/%zu | %s |\n", names[pi].c_str(), kl.size(), mean, sorted[sorted.size() * 99 / 100],
                sorted.back(), agree, kl.size(), first < 0 ? "-" : std::to_string(first).c_str());
    std::fflush(stdout);
    all.insert(all.end(), kl.begin(), kl.end());
    flips += static_cast<int64_t>(kl.size()) - agree;
    n_all += static_cast<int64_t>(kl.size());
  }
  std::vector<double> sorted = all;
  std::sort(sorted.begin(), sorted.end());
  const double mean = std::accumulate(all.begin(), all.end(), 0.0) / static_cast<double>(all.size());
  const bool ok = mean <= 0.001;
  std::printf("tfkl: %lld positions, KL(S1 decode || S2 chains) mean %.3g (<= 0.001 %s), p99 %.3g, max %.3g, argmax flips %lld (%.2f per 1,000)\n",
              static_cast<long long>(n_all), mean, ok ? "pass" : "FAIL", sorted[sorted.size() * 99 / 100], sorted.back(),
              static_cast<long long>(flips), 1000.0 * static_cast<double>(flips) / static_cast<double>(n_all));
  print_h6_work("tfkl", se.stats());
  return ok ? 0 : 2;
}


// ---- dchi: distribution check through the device sampler ---------------------------------------------------------------
// One real position: the target row p and the drafter row q at the root (the argmax after the prompt). For each sampler
// and proposal the device draws the drafts from q' (or tests fixed candidates), walks and outputs the first token, once
// per seed (S seeds); the histogram must match the exact p of the oracle (make_dist) by chi-square, p >= 0.01.
int cmd_dchi(const std::vector<std::string>& pos, const Opt& o) {
  if (pos.empty() || !has(o, "prompt") || !has(o, "drafter")) fail("usage: vx-spec dchi M.gguf --prompt F --drafter F.vxd [--samples N]");
  const auto mf = gguf::ModelFiles::open(pos[0]);
  const auto mb = model::bind_qwen4exp(mf);
  const auto prompt = read_ids(get(o, "prompt"));
  if (prompt.empty()) fail("dchi: prompt {} is empty", get(o, "prompt"));
  const int64_t S = parse_strict_i64(get(o, "samples", "100000"), "--samples");
  if (S <= 0 || S > 100'000'000) fail("dchi: --samples must be in [1, 100000000] (got {})", S);
  Setup s = setup(o, prompt.size(), 8, 1);
  s.sc.max_req = 1;
  SpecEngine se(mf, mb, s.cfg, s.sc);
  std::printf("%s", se.report().c_str());
  if (!se.has_drafter()) fail("dchi needs the drafter");
  const int r = se.open_request();
  const auto z0 = se.prefill(r, prompt);
  const int32_t root = argmax_of(z0);
  DraftTree t;
  t.root_pos = static_cast<int32_t>(prompt.size());
  t.nodes.push_back(DraftNode{});
  t.nodes[0].token = root;
  const std::vector<float> qz = se.drafter_logits(r, t, {0})[0];
  const VerifyOut vo = se.verify({{r, &t, true, false}});
  const std::vector<float> pz = vo.nodes[0][0].logits;
  se.close_request(r);
  const int32_t V = static_cast<int32_t>(pz.size());
  SamplerState st0;
  st0.base = std::make_shared<std::vector<int32_t>>(prompt);
  st0.nbase = prompt.size();
  struct Case {
    std::string name;
    SamplerConfig c;
  };
  std::vector<Case> cases;
  {
    SamplerConfig c;
    c.temperature = 1.f;
    cases.push_back({"T=1, no truncation (wide rows)", c});
    c.temperature = 0.7f, c.top_k = 20, c.top_p = 0.95f;
    cases.push_back({"T=0.7, top-k 20, top-p 0.95", c});
    SamplerConfig d;
    d.temperature = 1.2f, d.top_p = 0.9f, d.min_p = 0.05f, d.repeat_penalty = 1.2f, d.presence_penalty = 0.1f;
    cases.push_back({"T=1.2, top-p 0.9, min-p 0.05, penalties", d});
    // flatter rows: many bins, the test has power
    SamplerConfig h;
    h.temperature = 1.5f;
    cases.push_back({"T=1.5, no truncation (wide rows)", h});
    h.temperature = 2.f, h.top_k = 50;
    cases.push_back({"T=2, top-k 50", h});
    SamplerConfig g;
    g.temperature = 1.5f, g.top_p = 0.98f, g.min_p = 0.01f, g.repeat_penalty = 1.2f, g.frequency_penalty = 0.1f;
    cases.push_back({"T=1.5, top-p 0.98, min-p 0.01, penalties", g});
  }
  std::printf("Distribution check through the device sampler: root after the prompt (token %d at position %d), %lld seeds per line\n", root, t.root_pos,
              static_cast<long long>(S));
  std::printf("| sampler | proposal | chi2 | bins | p | result |\n|---|---|---|---|---|---|\n");
  int fails = 0;
  uint64_t seed = 1000;
  for (const auto& cs : cases) {
    const SamplerConfig& c = cs.c;
    const SamplerState st = advance(st0, c, root);
    const Dist p = make_dist(pz.data(), V, c, st);
    const Dist q = make_dist(qz.data(), V, c, st);
    std::map<std::vector<int32_t>, double> exact;
    for (size_t i = 0; i < p.size(); ++i) exact[{p.tok[i]}] = p.p[i];
    // penalty list of the root's state (as apply_mask_and_penalties counts it)
    std::vector<int32_t> pt, pc;
    if (c.penalty_last_n != 0 && (c.repeat_penalty != 1.f || c.presence_penalty != 0.f || c.frequency_penalty != 0.f)) {
      const size_t L = st.size(), W = std::min<size_t>(L, static_cast<size_t>(c.penalty_last_n));
      for (size_t i = L - W; i < L; ++i) {
        const int32_t tk = st.at(i);
        size_t k = 0;
        while (k < pt.size() && pt[k] != tk) ++k;
        if (k == pt.size()) pt.push_back(tk), pc.push_back(0);
        ++pc[k];
      }
    }
    std::vector<std::pair<int32_t, double>> top;  // q's top tokens: the deterministic candidates
    for (size_t i = 0; i < q.size(); ++i) top.push_back({q.tok[i], q.p[i]});
    std::sort(top.begin(), top.end(), [](const auto& a, const auto& b) { return a.second > b.second || (a.second == b.second && a.first < b.first); });
    struct Prop {
      std::string name;
      int draws;
      float qmin;
      std::vector<int32_t> det;
    };
    std::vector<Prop> props{{"1 sampled draft", 1, 0.f, {}}, {"2 sampled drafts", 2, 0.f, {}}, {"3 sampled drafts", 3, 0.f, {}},
                            {"2 sampled drafts, q-only pruning 0.1", 2, 0.1f, {}}};
    {
      Prop d{"deterministic: q's top 3", 0, 0.f, {}};
      for (size_t i = 0; i < top.size() && i < 3; ++i) d.det.push_back(top[i].first);
      props.push_back(d);
    }
    for (const auto& pr : props) {
      DsChiArgs a;
      a.target = pz;
      a.drafter = qz;
      a.temperature = c.temperature, a.top_k = c.top_k, a.top_p = c.top_p, a.min_p = c.min_p, a.q_min_p = pr.qmin;
      a.rep = c.repeat_penalty, a.pres = c.presence_penalty, a.freq = c.frequency_penalty;
      a.pen_tok = pt, a.pen_cnt = pc;
      a.draws = pr.draws;
      a.det = pr.det;
      a.samples = S;
      a.seed = seed;
      seed += static_cast<uint64_t>(S);
      a.root_pos = t.root_pos;
      const auto toks = dsampler_chi_tokens(a);
      std::map<std::vector<int32_t>, int64_t> obs;
      int64_t bad = 0;
      for (int32_t tk : toks) {
        if (tk < 0) {
          ++bad;
          continue;
        }
        ++obs[{tk}];
      }
      const Chi ch = chi_square(obs, exact, S - bad);
      const bool ok = bad == 0 && ch.p >= 0.01;
      fails += ok ? 0 : 1;
      std::printf("| %s | %s | %.1f | %d | %.4f | %s |\n", cs.name.c_str(), pr.name.c_str(), ch.chi2, ch.bins, ch.p, ok ? "ok" : "FAIL");
      std::fflush(stdout);
    }
  }
  std::printf("dchi: %s (%d failing line%s)\n", fails ? "FAILED" : "all passed", fails, fails == 1 ? "" : "s");
  return fails ? 2 : 0;
}

}  // namespace

int run_gpu_command(const std::string& cmd, const std::vector<std::string>& pos, const std::map<std::string, std::string>& o) {
  if (cmd == "check") return cmd_check(pos, o);
  if (cmd == "bench") return cmd_bench(pos, o);
  if (cmd == "stat") return cmd_stat(pos, o);
  if (cmd == "diag") return cmd_diag(pos, o);
  if (cmd == "dchi") return cmd_dchi(pos, o);
  if (cmd == "tfkl") return cmd_tfkl(pos, o);
  if (cmd == "dsampler") {  // device sampler kernels against the host code, kernel times (no model needed)
    DsCheckArgs a;
    a.vocab = parse_strict_int(get(o, "vocab", "248320"), "--vocab");
    a.rows = parse_strict_int(get(o, "rows", "600"), "--rows");
    a.walks = parse_strict_int(get(o, "walks", "400"), "--walks");
    a.reps = parse_strict_int(get(o, "reps", "30"), "--reps");
    a.seed = parse_strict_u64(get(o, "seed", "1"), "--seed");
    if (a.vocab < 1 || a.vocab > 1048576) fail("dsampler: --vocab must be in [1, 1048576] (got {})", a.vocab);
    if (a.rows < 1 || a.rows > 65536) fail("dsampler: --rows must be in [1, 65536] (got {})", a.rows);
    if (a.walks < 1 || a.walks > 100000) fail("dsampler: --walks must be in [1, 100000] (got {})", a.walks);
    if (a.reps < 1 || a.reps > 10000) fail("dsampler: --reps must be in [1, 10000] (got {})", a.reps);
    return dsampler_gpu_check(a) ? 2 : 0;
  }
  return -1;
}

}  // namespace vx::spec
