#include "serve/cli.h"

#include <algorithm>
#include <atomic>
#include <cctype>
#include <chrono>
#include <cmath>
#include <csignal>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <format>
#include <fstream>
#include <functional>
#include <iostream>
#include <iterator>
#include <map>
#include <optional>
#include <set>
#include <sstream>
#include <thread>

#include <httplib/httplib.h>
#include <nlohmann/json.hpp>

#if defined(_WIN32)
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#else
#include <cerrno>
#include <cstring>
#include <spawn.h>
#include <sys/wait.h>
#include <unistd.h>
#if defined(__APPLE__)
#include <crt_externs.h>
#else
extern char** environ;
#endif
#endif

#include "core/error.h"
#include "core/parse_util.h"
#include "gguf/gguf.h"
#include "gpu/engine.h"
#include "kern/registry.h"
#include "lora/lora.h"
#include "core/kv_mode.h"
#include "model/qwen4exp.h"
#include "platform/platform.h"
#include "platform/ram_probe.h"
#include "plan/hw_profile.h"
#include "plan/ledger.h"
#include "plan/vram_budget.h"
#include "plan/vram_plan_cli.h"
#include "spec/drafter_file.h"
#include "probe/probe.h"
#include "serve/chat_template.h"
#include "serve/grammar.h"
#include "serve/http_server.h"
#include "serve/notice.h"
#include "serve/openai.h"
#include "serve/sched.h"
#include "serve/selection_opts.h"
#include "serve/sha256.h"
#include "serve/tokenizer.h"
#include "spec/lang_guard.h"
#include "spec/prose.h"
#include "vision/image.h"
#include "vision/vision_model.h"

namespace vx::serve {

using json = nlohmann::ordered_json;
namespace fs = std::filesystem;

namespace {

fs::path utf8_path(std::string_view s) {
  return fs::path(std::u8string_view(reinterpret_cast<const char8_t*>(s.data()), s.size()));
}

std::string path_to_utf8(const fs::path& p) {
  const auto u8 = p.u8string();
  return std::string(reinterpret_cast<const char*>(u8.data()), u8.size());
}

fs::path executable_dir() {
#if defined(_WIN32)
  std::wstring buf(MAX_PATH, L'\0');
  for (;;) {
    const DWORD n = GetModuleFileNameW(nullptr, buf.data(), static_cast<DWORD>(buf.size()));
    if (n == 0) return {};
    if (n < buf.size() - 1) {
      buf.resize(n);
      return fs::path(buf).parent_path();
    }
    buf.resize(buf.size() * 2);
  }
#elif defined(__linux__)
  std::error_code ec;
  const fs::path p = fs::read_symlink("/proc/self/exe", ec);
  return ec ? fs::path{} : p.parent_path();
#else
  return {};
#endif
}

struct Args {
  std::vector<std::string> pos;
  std::map<std::string, std::string> opt;
  bool has(const std::string& k) const { return opt.count(k) > 0; }
  std::string get(const std::string& k, const std::string& d = "") const {
    auto it = opt.find(k);
    return it == opt.end() ? d : it->second;
  }
  int geti(const std::string& k, int d) const {
    if (!has(k)) return d;
    return vx::cli::parse_strict_int(get(k), "--" + k);
  }
  int64_t geti64(const std::string& k, int64_t d) const {
    if (!has(k)) return d;
    return vx::cli::parse_strict_i64(get(k), "--" + k);
  }
  double getd(const std::string& k, double d) const {
    if (!has(k)) return d;
    return vx::cli::parse_strict_double(get(k), "--" + k);
  }
};

int parse_strict_int(const std::string& raw, const char* label) {
  return vx::cli::parse_strict_int(raw, label);
}

void parse_cpu_list(const std::string& cs, const char* flag, std::vector<int>& out) {
  constexpr int kMaxCpuId = 65535;
  constexpr size_t kMaxExpandedCpus = 4096;
  size_t p = 0;
  while (p < cs.size()) {
    size_t q = cs.find(',', p);
    if (q == std::string::npos) q = cs.size();
    const std::string part = cs.substr(p, q - p);
    if (!part.empty()) {
      const size_t d = part.find('-');
      if (d == std::string::npos) {
        const int id = parse_strict_int(part, flag);
        if (id < 0 || id > kMaxCpuId) fail("{} {}: CPU index out of range [0, {}]", flag, id, kMaxCpuId);
        if (out.size() >= kMaxExpandedCpus) fail("{}: exceeds maximum of {} CPU entries", flag, kMaxExpandedCpus);
        out.push_back(id);
      } else {
        if (part.find('-', d + 1) != std::string::npos) fail("{}: invalid CPU range '{}'", flag, part);
        const int lo = parse_strict_int(part.substr(0, d), flag);
        const int hi = parse_strict_int(part.substr(d + 1), flag);
        if (lo < 0 || hi < lo || hi > kMaxCpuId) {
          fail("{}: invalid CPU range '{}' (expected 0 <= lo <= hi <= {})", flag, part, kMaxCpuId);
        }
        const size_t span = static_cast<size_t>(hi - lo) + 1;
        if (span > kMaxExpandedCpus || out.size() + span > kMaxExpandedCpus) {
          fail("{}: CPU range '{}' exceeds maximum of {} CPU entries", flag, part, kMaxExpandedCpus);
        }
        for (int i = lo; i <= hi; ++i) out.push_back(i);
      }
    }
    p = q + 1;
  }
}

const std::set<std::string> kFlags = {
    "remeasure", "no-reuse", "no-async-overlap", "no-think", "yes", "check", "check-invariance", "no-gpu",
    "show-reasoning", "no-share", "json", "probe", "no-probe", "stream", "verbose", "no-mem", "no-link",
    "ignore-driver", "notice", "raw", "think", "each-item", "list", "all", "help"};

const std::set<std::string> kBooleanOr01Flags = {
    "verify", "reproducible", "no-prefill", "no-drafter", "allow-hdd", "snapshots-off", "ple-map", "ple-direct",
    "main-head", "mtp-attn-c16", "mtp-in-fuse", "mtp-miss-skip", "topk-mapped", "qsa-short",
    "qsa-long", "after-late", "commit-sync", "s3-prune", "commit-pass0", "dsampler", "no-relax",
    "no-hf-token", "allow-custom-manifest-hashes", "pf-lastdead"};

const std::set<std::string> kValueOpts = {
    "model", "mmproj", "image", "tok-dir", "template", "backend", "slots", "requests", "ctx", "max-context", "rows", "engine-rows",
    "max-rows", "mtp-rows", "max-save", "s3-staging", "staging-slots", "mock-window-ms", "mock-row-ms",
    "mock-prefill-ms", "mock-eos-after", "mock-lanes", "mock-miss-ms", "mock-kv-pages", "stages", "device",
    "replicas", "parallel", "n", "concurrency", "max-active", "max-queue", "queue-timeout-s", "ram-guard-gb",
    "repeat-stop", "max-think-tokens", "mix", "decode-gap-ms", "chunk-min", "chunk-max", "debug-prefill-path",
    "min-reuse", "snapshots", "park", "idle-sleep", "prefix-cache-dir", "prefix-cache-ram", "prefix-cache-max-gb",
    "lora", "draft", "draft-conf", "depth-rule", "debug-stagger",
    "model-id", "default-max-tokens", "temperature", "top-p", "top-k", "min-p", "top-nsigma", "xtc-probability", "xtc-threshold", "repeat-penalty", "dry-multiplier", "kv", "mode", "disable",
    "opt-in", "track-off", "track-opt", "prefill-ws-mb", "expert-vram-gb", "expert-ram-gb", "vram-margin-gb",
    "ple-cache-gb", "ple-qd", "popularity", "pull-ctas", "load-threads", "load-cpus", "cpus", "link-bw-gbs",
    "host-bw-gbs", "hbm-bw-gbs", "stage-load-gap", "stage-stop-gap", "stage-link", "stage-cpus",
    "stage-load-cpus", "stage-expert-vram-gb", "stage-expert-ram-gb", "split", "drafter", "draft-vocab",
    "draft-pph", "mtp-norm", "draft-topk", "prune", "gdn-fork", "qsa-fork", "shared-fork", "qsa-fold",
    "mtp-resident", "ple-ahead", "batch-adapt", "fuse-chain", "lang-guard", "lang-profile", "ban-mask", "ko-en-penalty", "arm", "host", "port", "api-key",
    "cors-allow-origin", "threads", "access-log", "port-file", "url", "system", "max-tokens", "set", "relax",
    "relax-prose", "route-tau", "pf-far-topk", "pf-far-near", "seed", "item-idx", "reps", "cancel-after", "turns", "turns-items", "out", "python",
    "conns", "tool", "dir", "rev", "ram", "mtp-gb", "bw-cpu", "cards", "what-if", "storage", "plan-margin-gb",
    "plan-hit-threshold", "vision-max-tokens"};

Args parse(int argc, char** argv, int from) {
  Args a;
  for (int k = from; k < argc; ++k) {
    std::string s = argv[k];
    if (s == "-h" || s == "--help") {
      a.opt["help"] = "1";
      continue;
    }
    if (s.rfind("--", 0) == 0) {
      std::string key = s.substr(2);
      std::optional<std::string> eq_val;
      if (const size_t eq = key.find('='); eq != std::string::npos) {
        eq_val = key.substr(eq + 1);
        key = key.substr(0, eq);
      }
      if (kFlags.count(key)) {
        if (!eq_val.has_value()) {
          a.opt[key] = "1";
        } else {
          std::string lv = *eq_val;
          for (char& ch : lv) ch = static_cast<char>(std::tolower(static_cast<unsigned char>(ch)));
          if (lv == "1" || lv == "true" || lv == "on") a.opt[key] = "1";
          else if (lv == "0" || lv == "false" || lv == "off") a.opt.erase(key);
          else fail("--{}: invalid boolean value '{}' (expected 1|0|true|false|on|off)", key, *eq_val);
        }
      } else if (kBooleanOr01Flags.count(key)) {
        auto set_bool01 = [&](const std::string& v) {
          if (key == "no-drafter" && v == "0") a.opt.erase(key);
          else a.opt[key] = v;
        };
        if (eq_val.has_value()) {
          if (auto nb = vx::cli::norm_bool01(*eq_val)) set_bool01(*nb);
          else fail("--{}: invalid boolean value '{}' (expected 1|0|true|false|on|off)", key, *eq_val);
        } else if (k + 1 < argc) {
          if (auto nb = vx::cli::norm_bool01(argv[k + 1])) {
            set_bool01(*nb);
            ++k;
          } else {
            set_bool01("1");
          }
        } else {
          set_bool01("1");
        }
      } else if (kValueOpts.count(key)) {
        std::string val;
        if (eq_val.has_value()) {
          val = *eq_val;
        } else if (k + 1 < argc && std::string_view(argv[k + 1]).rfind("--", 0) != 0) {
          val = argv[++k];
        } else {
          fail("--{} needs a value", key);
        }
        if (key == "lora" && a.opt.count(key) && !a.opt[key].empty()) {
          a.opt[key] += "," + val;
        } else {
          a.opt[key] = std::move(val);
        }
      } else {
        fail("unknown option --{}", key);
      }
    } else {
      a.pos.push_back(s);
    }
  }
  plan::normalize_cli_gpu_selection_opts(a.opt);
  return a;
}

kern::Selection parse_selection(const Args& a) {
  return build_serve_selection(a.opt);
}

bool cli_prefill_allowed(const Args& a) {
  return plan::prefill_allowed_from_flags(a.get("no-prefill", "0") != "0", a.get("track-off", "none"));
}

plan::ResolvedCliKv resolve_cli_kv(const Args& a, std::string_view mode_str) {
  std::optional<KvMode> explicit_kv;
  if (a.has("kv")) {
    const std::string kv_str = a.get("kv");
    if (!kv_str.empty() && kv_str != "auto") {
      explicit_kv = parse_kv_mode(kv_str);
      if (!explicit_kv.has_value()) {
        fail("--kv {}: expected f16, k32, f32, k16v8, i8, k8v4, q4, or auto", kv_str);
      }
    }
  }
  kern::Selection sel;
  const kern::ModePreset mp = kern::parse_mode_preset(mode_str, "--mode");
  sel.mode = mp.mode;
  sel.fast_preset = mp.fast_preset;
  sel.lossless_preset = mp.lossless_alias;
  if (a.has("opt-in")) sel.opt_in = kern::split_selection_csv(a.get("opt-in"), "--opt-in");
  if (a.has("disable")) {
    const std::string dis = a.get("disable");
    if (dis != "none") sel.disable = kern::split_selection_csv(dis, "--disable");
  }
  kern::apply_mode_preset(sel, mp);
  return plan::resolve_cli_kv_policy(sel, explicit_kv, explicit_kv.has_value());
}

KvMode resolve_cli_kv_mode(const Args& a, std::string_view mode_str) {
  return resolve_cli_kv(a, mode_str).mode;
}

int resolve_gpu_index(const std::string& raw, const std::vector<probe::GpuInfo>& gpus) {
  std::string tok = raw;
  while (!tok.empty() && (tok.front() == ' ' || tok.front() == '\t')) tok.erase(tok.begin());
  while (!tok.empty() && (tok.back() == ' ' || tok.back() == '\t')) tok.pop_back();
  if (tok.empty()) return -1;
  bool all_digits = true;
  for (char ch : tok) {
    if (ch < '0' || ch > '9') {
      all_digits = false;
      break;
    }
  }
  if (all_digits) {
    try {
      const int id = std::stoi(tok);
      if (gpus.empty()) return id;
      for (const auto& g : gpus)
        if (g.index == id) return id;
    } catch (...) {}
    return -1;
  }
  auto to_lower = [](std::string s) {
    for (char& ch : s)
      if (ch >= 'A' && ch <= 'Z') ch = static_cast<char>(ch - 'A' + 'a');
    return s;
  };
  const std::string tl = to_lower(tok);
  for (const auto& g : gpus) {
    if (!g.uuid.empty()) {
      const std::string ul = to_lower(g.uuid);
      if (ul == tl || (tl.size() >= 6 && ul.rfind(tl, 0) == 0)) return g.index;
    }
    if (!g.pci_bus_id.empty()) {
      const std::string bl = to_lower(g.pci_bus_id);
      if (bl == tl || (tl.size() >= 2 && bl.find(tl) != std::string::npos)) return g.index;
    }
  }
  return -1;
}

std::string strip_stage_layers_suffix(std::string tok) {
  return plan::split_stage_token(tok).dev_tok;
}

std::vector<int> resolve_cli_probe_devices(const Args& a, const GpuHooks* gpu) {
  if (a.has("no-gpu")) return {};
  if (!a.has("stages") && !a.has("device")) return {};
  if (!gpu || !gpu->probe_gpus) return {};
  const std::string st_s = a.get("stages", "");
  const std::string dv_s = a.get("device", "");
  const auto trim_low = [](std::string s) {
    while (!s.empty() && (s.front() == ' ' || s.front() == '\t')) s.erase(s.begin());
    while (!s.empty() && (s.back() == ' ' || s.back() == '\t')) s.pop_back();
    for (char& ch : s) ch = static_cast<char>(std::tolower(static_cast<unsigned char>(ch)));
    return s;
  };
  const bool stages_active = a.has("stages") && !trim_low(st_s).empty() && trim_low(st_s) != "auto";
  const bool device_active = a.has("device") && !trim_low(dv_s).empty() && trim_low(dv_s) != "auto";
  if (!stages_active && !device_active) return {};
  probe::Result inv;
  probe::Options inv_o;
  inv_o.measure_memory = false;
  inv_o.measure_links = false;
  gpu->probe_gpus(inv, inv_o);
  std::vector<int> out = plan::resolve_cli_selected_gpu_indices(
      a.has("stages") ? std::optional<std::string_view>(st_s) : std::nullopt,
      a.has("device") ? std::optional<std::string_view>(dv_s) : std::nullopt,
      inv.gpus);
  std::sort(out.begin(), out.end());
  return out;
}

// ---- probe with shared disk fingerprint cache (first start <= 10 s, later <= 1 s; --remeasure) ------------------------
probe::Result probe_cached(const Args& a, const GpuHooks* gpu, bool* from_cache, const std::vector<int>& devs = {}) {
  const bool want_mem = !a.has("no-mem");
  const bool want_gpu = !a.has("no-gpu") && gpu && gpu->probe_gpus;
  const bool want_links = !a.has("no-link") && want_gpu;
  std::vector<int> req_devs = devs;
  std::sort(req_devs.begin(), req_devs.end());
  req_devs.erase(std::unique(req_devs.begin(), req_devs.end()), req_devs.end());
  probe::Options full_o;
  full_o.measure_memory = want_mem;
  full_o.measure_links = want_links;
  full_o.devices = req_devs;
  if (!a.pos.empty()) full_o.model_path = a.pos[0];
  else if (a.has("model")) full_o.model_path = a.get("model");
  if (!a.has("remeasure") && !a.has("cpus") && !a.has("no-gpu") && want_mem &&
      (!gpu || !gpu->probe_gpus || want_links)) {
    probe::Result r = probe::load_or_run_cached(full_o, want_gpu ? gpu->probe_gpus : nullptr, from_cache);
    if (!gpu || !gpu->probe_gpus) r.gpu_error = "host-only build (no GPU probe)";
    return r;
  }

  probe::Options inv;
  inv.measure_memory = false;
  inv.measure_links = false;
  inv.model_path = full_o.model_path;
  const uint64_t t0 = platform::now_ns();
  probe::Result r = probe::probe_host(inv);
  if (want_gpu) gpu->probe_gpus(r, inv);
  r.fingerprint = probe::fingerprint(r);
  int n_usable_gpus = 0;
  for (const auto& g : r.gpus)
    if (g.error.empty()) ++n_usable_gpus;
  std::string dev_sfx;
  for (int d : req_devs) dev_sfx += "_d" + std::to_string(d);
  const fs::path f_base = probe::default_cache_path(r.fingerprint);
  const fs::path f_dev = dev_sfx.empty() ? f_base : probe::default_cache_path(r.fingerprint + dev_sfx);
  probe::Result prev_cached;
  bool cache_parsed = false;
  for (const auto& cand_f : {f_base, f_dev}) {
    if (!fs::exists(cand_f)) continue;
    std::ifstream in(cand_f);
    if (in) {
      const std::string raw((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
      if (probe::from_json(raw, prev_cached)) {
        cache_parsed = true;
        break;
      }
    }
  }
  auto links_cover_req = [&](const std::vector<probe::LinkMeasure>& ls) {
    if (ls.empty()) return false;
    if (req_devs.empty()) return true;
    for (int d : req_devs) {
      bool usable = false;
      for (const auto& g : r.gpus)
        if (g.index == d && g.error.empty()) usable = true;
      if (!usable) continue;
      bool found = false;
      for (const auto& l : ls)
        if (l.gpu == d && l.h2d_gbs > 0.0) found = true;
      if (!found) return false;
    }
    return true;
  };
  *from_cache = false;
  if (!a.has("remeasure") && !a.has("cpus") && cache_parsed &&
      (!want_mem || !prev_cached.membw.empty()) &&
      (!want_links || n_usable_gpus <= 0 || links_cover_req(prev_cached.links))) {
    r.membw = prev_cached.membw;
    r.worker_bw_curve = prev_cached.worker_bw_curve;
    r.links = prev_cached.links;
    *from_cache = true;
  }
  if (!*from_cache) {
    probe::Options o = full_o;
    if (a.has("cpus")) {
      parse_cpu_list(a.get("cpus"), "--cpus", o.cpus);
    }
    r = probe::probe_host(o);
    if (want_gpu) gpu->probe_gpus(r, o);
    if (r.membw.empty() && !prev_cached.membw.empty()) r.membw = prev_cached.membw;
    if (r.worker_bw_curve.empty() && !prev_cached.worker_bw_curve.empty()) r.worker_bw_curve = prev_cached.worker_bw_curve;
    if (r.links.empty() && !prev_cached.links.empty()) r.links = prev_cached.links;
    r.fingerprint = probe::fingerprint(r);
    int n_usable_after = 0;
    for (const auto& g : r.gpus) {
      if (!g.error.empty()) continue;
      if (!req_devs.empty() && std::find(req_devs.begin(), req_devs.end(), g.index) == req_devs.end()) continue;
      ++n_usable_after;
    }
    if (!r.membw.empty() && (n_usable_after <= 0 || !r.links.empty()) && !a.has("no-gpu") && (!a.has("cpus") || !req_devs.empty())) {
      std::string out_sfx = dev_sfx;
      if (a.has("cpus")) out_sfx += "_cpus";
      if (!a.has("cpus") || !out_sfx.empty()) {
        const fs::path cf = probe::default_cache_path(r.fingerprint + out_sfx);
        std::error_code ec;
        fs::create_directories(cf.parent_path(), ec);
        std::ofstream out(cf);
        if (out) out << probe::to_json(r);
      }
    }
  }
  r.seconds = static_cast<double>(platform::now_ns() - t0) * 1e-9;
  if (!gpu || !gpu->probe_gpus) r.gpu_error = "host-only build (no GPU probe)";
  return r;
}

// ---- model, vocabulary, template --------------------------------------------------------------------------------------
struct ModelCtx {
  std::optional<gguf::ModelFiles> mf;
  std::optional<model::ModelBinding> mb;
  std::unique_ptr<Tokenizer> tok;
  std::unique_ptr<ChatTemplate> tmpl;
  std::shared_ptr<const VocabTrie> trie;
};

VocabData make_builtin_mock_vocab() {
  VocabData vd;
  vd.model = "gpt2";
  vd.pre = "qwen35";
  uint32_t extra = 0;
  for (uint32_t b = 0; b < 256; ++b) {
    const bool printable = (b >= 0x21 && b <= 0x7E) || (b >= 0xA1 && b <= 0xAC) || (b >= 0xAE);
    const uint32_t cp = printable ? b : (256 + extra++);
    std::string u8;
    if (cp < 0x80) {
      u8.push_back(static_cast<char>(cp));
    } else {
      u8.push_back(static_cast<char>(0xC0 | (cp >> 6)));
      u8.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
    }
    vd.tokens.push_back(std::move(u8));
    vd.types.push_back(kTokNormal);
  }
  auto add_special = [&](const char* txt, TokenType tp) -> int32_t {
    const int32_t id = static_cast<int32_t>(vd.tokens.size());
    vd.tokens.emplace_back(txt);
    vd.types.push_back(tp);
    return id;
  };
  (void)add_special("<|endoftext|>", kTokControl);
  (void)add_special("<|im_start|>", kTokControl);
  const int32_t id_im_end = add_special("<|im_end|>", kTokControl);
  (void)add_special("<think>", kTokUserDefined);
  (void)add_special("</think>", kTokUserDefined);
  (void)add_special("<tool_call>", kTokUserDefined);
  (void)add_special("</tool_call>", kTokUserDefined);
  vd.eos = id_im_end;
  vd.chat_template =
      "{% for message in messages %}<|im_start|>{{ message['role'] }}\n{{ message['content'] }}<|im_end|>\n{% endfor %}"
      "{% if add_generation_prompt %}<|im_start|>assistant\n"
      "{% if enable_thinking is defined and not enable_thinking %}<think>\n\n</think>\n\n{% endif %}"
      "{% endif %}";
  return vd;
}

void load_model(const Args& a, ModelCtx& m, bool need_model) {
  VocabData v;
  if (!a.pos.empty() || a.has("model")) {
    const std::string mpath = !a.pos.empty() ? a.pos[0] : a.get("model");
    m.mf.emplace(gguf::ModelFiles::open(utf8_path(mpath)));
    m.mb.emplace(model::bind_model(*m.mf));
    v = load_vocab_gguf(*m.mf);
  } else if (a.has("tok-dir")) {
    if (need_model) fail("this backend needs the model file (give the .gguf path)");
    v = load_vocab_dir(utf8_path(a.get("tok-dir")));
  } else if (!need_model && a.get("backend", "") == "mock") {
    v = make_builtin_mock_vocab();
  } else {
    fail("give the model (.gguf, first shard) or --tok-dir DIR (mock backend)");
  }
  if (a.has("template")) {
    const std::string tp = a.get("template");
    std::ifstream f(utf8_path(tp));
    if (!f) fail("serve: cannot open chat template '{}'", tp);
    std::stringstream ss;
    ss << f.rdbuf();
    v.chat_template = ss.str();
  }
  m.tok = std::make_unique<Tokenizer>(std::move(v));
  const auto& d = m.tok->data();
  if (!d.chat_template.empty()) {
    const std::string bos = d.bos >= 0 ? m.tok->token_bytes(d.bos) : "";
    const std::string eos = d.eos >= 0 ? m.tok->token_bytes(d.eos) : "";
    m.tmpl = std::make_unique<ChatTemplate>(d.chat_template, bos, eos);
  }
  std::vector<std::string> bytes(static_cast<size_t>(m.tok->n_vocab()));
  std::vector<int32_t> specials;  // matched only where a grammar spells their text (grammar.h)
  for (int32_t i = 0; i < m.tok->n_vocab(); ++i) {
    bytes[static_cast<size_t>(i)] = m.tok->token_bytes(i);
    if (m.tok->is_special(i) || m.tok->type(i) == kTokUnused) specials.push_back(i);
  }
  m.trie = build_vocab_trie(bytes, specials);
}

std::vector<int32_t> end_tokens(const Tokenizer& t) {
  std::vector<int32_t> e;
  for (const char* s : {"<|im_end|>", "<|endoftext|>", "</s>"})
    if (int32_t id = t.find(s); id >= 0) e.push_back(id);
  if (t.data().eos >= 0 && std::find(e.begin(), e.end(), t.data().eos) == e.end()) e.push_back(t.data().eos);
  return e;
}

std::unique_ptr<Backend> make_backend(const Args& a, ModelCtx& m, const GpuHooks* gpu, std::string& notes) {
  const std::string kind = a.get("backend", gpu && gpu->make_backend ? "gpu" : "mock");
  if (kind == "gpu") {
    if (!gpu || !gpu->make_backend) fail("this build has no GPU backend (use --backend mock)");
    if (!m.mf) fail("the GPU backend needs the model file");
    return gpu->make_backend(*m.mf, *m.mb, a.opt, notes);
  }
  if (kind != "mock") fail("--backend {}: gpu or mock", kind);
  MockConfig mc;
  mc.n_vocab = m.tok->n_vocab();
  mc.eos = end_tokens(*m.tok);
  mc.max_slots = a.geti("slots", 16);
  mc.max_context = a.geti("ctx", 32768);
  mc.max_rows = a.geti("rows", 16);
  if (mc.max_slots < 1 || mc.max_slots > 4096) fail("--slots {}: expected in [1, 4096]", mc.max_slots);
  if (mc.max_context < 2) fail("--ctx {}: expected >= 2", mc.max_context);
  if (mc.max_rows < 1 || mc.max_rows > 65536) fail("--rows {}: expected in [1, 65536]", mc.max_rows);
  mc.window_ms = a.getd("mock-window-ms", 0);
  mc.row_ms = a.getd("mock-row-ms", 0);
  mc.prefill_ms_per_token = a.getd("mock-prefill-ms", 0);
  mc.eos_after = a.geti("mock-eos-after", -1);
  mc.lanes = a.geti("mock-lanes", 1);
  mc.miss_ms_per_row = a.getd("mock-miss-ms", 0);
  mc.kv_pool_pages = a.geti("mock-kv-pages", -1);
  if (mc.kv_pool_pages < -1 || mc.kv_pool_pages > 1048576)
    fail("--mock-kv-pages {}: expected -1 or in [0, 1048576]", mc.kv_pool_pages);
  if (mc.window_ms < 0.0 || mc.window_ms > 3.6e6) fail("--mock-window-ms {}: expected in [0, 3600000]", mc.window_ms);
  if (mc.row_ms < 0.0 || mc.row_ms > 3.6e6) fail("--mock-row-ms {}: expected in [0, 3600000]", mc.row_ms);
  if (mc.prefill_ms_per_token < 0.0 || mc.prefill_ms_per_token > 3.6e6)
    fail("--mock-prefill-ms {}: expected in [0, 3600000]", mc.prefill_ms_per_token);
  if (mc.miss_ms_per_row < 0.0 || mc.miss_ms_per_row > 3.6e6)
    fail("--mock-miss-ms {}: expected in [0, 3600000]", mc.miss_ms_per_row);
  if (mc.lanes < 1) fail("--mock-lanes {}: expected >= 1", mc.lanes);
  notes = "mock backend: deterministic toy model over the real vocabulary (host tests, no GPU)\n";
  return make_mock_backend(mc);
}

struct ReplicaPlan {
  std::string stages_opt;
  bool stages_was_auto = false;
  std::vector<std::string> all_devs;
  uint64_t total_vram = 0;
  uint64_t min_card_vram = 0;
  bool ram_ok = true;
  int n_rep = 1;
};

uint64_t tier_card_vram_for_plan(const probe::GpuInfo& g, int sim_idx) {
  const uint64_t sim_v = gpu::sim_vram_bytes_for_device(sim_idx, g.vram_total);
  return (sim_v > 0 && sim_v != g.vram_total) ? sim_v : g.vram_total;
}

uint64_t effective_card_vram_for_plan(const probe::GpuInfo& g, int sim_idx) {
  return plan::effective_card_vram_budget(g.vram_total, g.vram_free, g.driver_model, sim_idx);
}

ReplicaPlan resolve_replica_plan(const Args& a, const ModelCtx& m, const GpuHooks* gpu, int par_override = -1) {
  auto split_ch = [](const std::string& s, char ch) {
    std::vector<std::string> out;
    std::stringstream ss(s);
    std::string t;
    while (std::getline(ss, t, ch))
      if (!t.empty()) out.push_back(t);
    return out;
  };
  ReplicaPlan p;
  p.stages_opt = a.get("stages", "");
  p.stages_was_auto = (p.stages_opt == "auto");
  probe::Result pr;
  bool have_pr = false;
  if (gpu && gpu->probe_gpus && !a.has("no-gpu")) {
    probe::Options po;
    po.measure_memory = false;
    po.measure_links = false;
    gpu->probe_gpus(pr, po);
    have_pr = true;
  }
  if (p.stages_opt.empty() && !a.has("device") && !a.has("stages") && have_pr) {
    int n_usable = 0;
    for (const auto& g : pr.gpus)
      if (g.error.empty()) ++n_usable;
    if (n_usable >= 2) {
      p.stages_opt = "auto";
      p.stages_was_auto = true;
    }
  }
  std::vector<std::string> auto_devs;
  if (p.stages_opt == "auto" && have_pr) {
    int n_wide = 0;
    for (const auto& g : pr.gpus) {
      if (!g.error.empty()) continue;
      kern::CardKey ck;
      ck.set_pcie_link(g.pcie_gen, g.pcie_width, g.pcie_gen_max, g.pcie_width_max);
      const int eff_gen = ck.pcie_gen;
      const int eff_width = ck.pcie_width;
      const double lane_gbs = (eff_gen >= 4) ? 1.8 : 0.8;
      const double est_h2d = eff_width > 0 ? static_cast<double>(eff_width) * lane_gbs : 0.0;
      if (!plan::is_narrow_pcie_link(est_h2d) && !(est_h2d <= 0.0 && eff_gen <= 3 && eff_width > 0 && eff_width <= 4)) {
        ++n_wide;
      }
    }
    for (const auto& g : pr.gpus) {
      if (!g.error.empty()) continue;
      kern::CardKey ck;
      ck.set_pcie_link(g.pcie_gen, g.pcie_width, g.pcie_gen_max, g.pcie_width_max);
      const int eff_gen = ck.pcie_gen;
      const int eff_width = ck.pcie_width;
      const double lane_gbs = (eff_gen >= 4) ? 1.8 : 0.8;
      const double est_h2d = eff_width > 0 ? static_cast<double>(eff_width) * lane_gbs : 0.0;
      const bool narrow_link = plan::is_narrow_pcie_link(est_h2d) ||
                               (est_h2d <= 0.0 && eff_gen <= 3 && eff_width > 0 && eff_width <= 4);
      if (n_wide >= 2 && narrow_link) continue;
      auto_devs.push_back(std::to_string(g.index));
    }
  }
  if (p.stages_opt.find(';') != std::string::npos) {
    const auto groups = split_ch(p.stages_opt, ';');
    p.n_rep = std::max(1, static_cast<int>(groups.size()));
    for (const auto& grp : groups) {
      for (const auto& dv : split_ch(grp, ',')) p.all_devs.push_back(dv);
    }
    return p;
  }
  p.all_devs = p.stages_was_auto ? auto_devs : split_ch(p.stages_opt, ',');
  std::vector<uint64_t> card_vrams;
  double est_link_gbs = 0.0;
  double est_hbm_gbs = 0.0;
  if (have_pr && !p.all_devs.empty()) {
    for (size_t idx = 0; idx < p.all_devs.size(); ++idx) {
      const std::string bare_tok = strip_stage_layers_suffix(p.all_devs[idx]);
      const std::string layer_sfx =
          p.all_devs[idx].size() > bare_tok.size() && p.all_devs[idx].find(':') != std::string::npos
              ? p.all_devs[idx].substr(p.all_devs[idx].find(':'))
              : std::string{};
      const int dev_id = resolve_gpu_index(bare_tok, pr.gpus);
      if (dev_id < 0) continue;
      p.all_devs[idx] = std::to_string(dev_id) + layer_sfx;
      for (const auto& g : pr.gpus) {
        if (g.index == dev_id && g.error.empty()) {
          const uint64_t v = effective_card_vram_for_plan(g, dev_id);
          card_vrams.push_back(v);
          p.total_vram += v;
          p.min_card_vram = (p.min_card_vram == 0) ? v : std::min(p.min_card_vram, v);
          kern::CardKey ck;
          ck.set_pcie_link(g.pcie_gen, g.pcie_width, g.pcie_gen_max, g.pcie_width_max);
          const int eff_gen = ck.pcie_gen;
          const int eff_width = ck.pcie_width;
          const double lane = eff_gen >= 4 ? 1.97 : eff_gen == 3 ? 0.985 : 0.5;
          const double nom_link = eff_width > 0 ? (0.81 * lane * static_cast<double>(eff_width)) : 12.4;
          est_link_gbs = (est_link_gbs <= 0.0) ? nom_link : std::min(est_link_gbs, nom_link);
          const double card_hbm = plan::estimate_unprobed_hbm_gbs(
              g.cc_major, g.cc_minor, v, g.mem_clock_max_mhz, g.integrated);
          est_hbm_gbs = (est_hbm_gbs <= 0.0) ? card_hbm : std::min(est_hbm_gbs, card_hbm);
          break;
        }
      }
    }
    if (!p.stages_was_auto && !p.all_devs.empty()) {
      std::string norm;
      for (size_t i = 0; i < p.all_devs.size(); ++i) {
        if (i > 0) norm.push_back(',');
        norm += p.all_devs[i];
      }
      p.stages_opt = norm;
    }
  }
  const int n_cards = static_cast<int>(p.all_devs.size());
  const int max_stages = m.mb ? std::max(1, m.mb->hp.n_layer) : 48;
  const std::string rep_str = a.get("replicas", "1");
  const char* auto_dp_env = std::getenv("VX_AUTO_DP_SERVE");
  const bool auto_dp_serve = auto_dp_env && std::atoi(auto_dp_env) > 0;
  const int req_slots = std::max(1, a.geti("slots", a.geti("requests", 8)));
  auto is_parallel_mode_str = [](std::string_view raw) {
    std::string s;
    s.reserve(raw.size());
    for (char c : raw) {
      if (c == ' ' || c == '\t') continue;
      if (c >= 'A' && c <= 'Z') s.push_back(static_cast<char>(c - 'A' + 'a'));
      else if (c == '-') s.push_back('_');
      else s.push_back(c);
    }
    return s == "auto" || s == "pp" || s == "pipeline" || s == "tp_ep" || s == "tpep" || s == "tp+ep" ||
           s == "hybrid" || s == "pp_tpep" || s == "hybrid_tpep";
  };
  const bool has_num_parallel = a.has("parallel") && !is_parallel_mode_str(a.get("parallel"));
  int num_parallel = a.geti("max-active", 1);
  if (has_num_parallel) {
    const std::string pv = a.get("parallel");
    const int parsed = parse_strict_int(pv, "--parallel");
    if (parsed < 1) fail("--parallel {}: expected auto, pp, tp_ep, hybrid, or integer >= 1", pv);
    num_parallel = parsed;
  }
  int eff_conc = par_override > 0 ? par_override : std::max(1, num_parallel);
  if (par_override <= 0) {
    const std::string n_opt = a.get("n", a.get("concurrency", ""));
    if (!n_opt.empty()) {
      for (const auto& s : split_ch(n_opt, ',')) {
        if (!s.empty()) {
          const int nv = parse_strict_int(s, "--n");
          if (nv < 1) fail("--n {}: expected integer >= 1", s);
          eff_conc = std::max(eff_conc, nv);
        }
      }
    } else if (rep_str == "auto" && !has_num_parallel && !a.has("max-active")) {
      eff_conc = std::max(2, n_cards);
    } else if (auto_dp_serve && !has_num_parallel && !a.has("max-active") && req_slots >= 2) {
      eff_conc = req_slots;
    }
  }
  const bool excess_cards_need_dp = (!a.has("replicas") && n_cards > max_stages);
  const bool evaluate_auto_rep =
      (rep_str == "auto") || excess_cards_need_dp ||
      (p.stages_was_auto && !a.has("replicas") && eff_conc >= 2 && n_cards >= 2);
  if (evaluate_auto_rep) {
    p.n_rep = 1;
    p.ram_ok = false;
    const int dp_conc = excess_cards_need_dp
                            ? std::max(eff_conc, (n_cards + max_stages - 1) / max_stages)
                            : eff_conc;
    if (n_cards >= 2 && dp_conc >= 2) {
      const auto rp = platform::ram_probe();
      const auto mem = platform::memory_info();
      const uint64_t avail_ram = rp.avail > 0 ? rp.avail : (mem.available > 0 ? mem.available : (128ULL << 30));
      const uint64_t dense_b = m.mb ? m.mb->bytes.dense : 4'176'000'000ULL;
      const uint64_t routed_b = m.mb ? m.mb->bytes.routed_expert : 50'292'326'400ULL;
      const double link_gbs = a.getd("link-bw-gbs", est_link_gbs > 0.0 ? est_link_gbs : 12.4);
      const double host_bw_gbs = a.getd("host-bw-gbs", 120.0);
      const double hbm_gbs = a.getd("hbm-bw-gbs", est_hbm_gbs > 0.0 ? est_hbm_gbs : 825.0);
      if (link_gbs <= 0.0) fail("--link-bw-gbs {}: expected > 0", link_gbs);
      if (host_bw_gbs <= 0.0) fail("--host-bw-gbs {}: expected > 0", host_bw_gbs);
      if (hbm_gbs <= 0.0) fail("--hbm-bw-gbs {}: expected > 0", hbm_gbs);
      const int phys_cores = std::max(1, platform::cpu_info().physical_cores);
      const auto choice = plan::select_optimal_dp_replicas(
          n_cards, dp_conc, p.total_vram, p.min_card_vram, avail_ram,
          dense_b, routed_b, link_gbs, host_bw_gbs, phys_cores, hbm_gbs, req_slots, max_stages,
          card_vrams.size() == static_cast<size_t>(n_cards) ? card_vrams.data() : nullptr,
          card_vrams.size());
      p.n_rep = choice.n_rep;
      p.ram_ok = choice.ram_ok;
    }
  } else {
    const int rep_v = parse_strict_int(rep_str, "--replicas");
    if (rep_v < 1 || rep_v > 64) fail("--replicas {}: expected 'auto' or integer in [1, 64]", rep_str);
    p.n_rep = rep_v;
  }
  return p;
}

std::vector<std::unique_ptr<Backend>> make_backends(const Args& a, ModelCtx& m, const GpuHooks* gpu, std::string& notes, int par_override = -1, int* out_n_cards = nullptr) {
  notes.clear();
  auto split_ch = [](const std::string& s, char ch) {
    std::vector<std::string> out;
    std::stringstream ss(s);
    std::string t;
    while (std::getline(ss, t, ch)) out.push_back(t);
    return out;
  };
  auto join_ch = [](const std::vector<std::string>& v, size_t b, size_t e, char ch) {
    std::string out;
    for (size_t i = b; i < e && i < v.size(); ++i) {
      if (i > b) out.push_back(ch);
      out += v[i];
    }
    return out;
  };
  Args a_eff = a;
  if ((!a_eff.has("host-bw-gbs") || !a_eff.has("link-bw-gbs") || !a_eff.has("hbm-bw-gbs")) &&
      !a_eff.has("no-probe") &&
      a_eff.get("backend", gpu && gpu->make_backend ? "gpu" : "mock") == "gpu") {
    const char* auto_kv_env = std::getenv("VX_AUTO_KV_BUDGET");
    const bool auto_kv_on = auto_kv_env ? (std::atoi(auto_kv_env) != 0) : true;
    if (auto_kv_on) {
      bool dummy_cached = false;
      const std::vector<int> probe_devs = resolve_cli_probe_devices(a_eff, gpu);
      const probe::Result pr_bw = probe_cached(a_eff, gpu, &dummy_cached, probe_devs);
      if (!a_eff.has("host-bw-gbs")) {
        double host_bw = 0.0;
        for (const auto& mbw : pr_bw.membw)
          if (mbw.node < 0) host_bw = std::max(host_bw, mbw.read_gbs);
        if (host_bw <= 0.0)
          for (const auto& mbw : pr_bw.membw) host_bw = std::max(host_bw, mbw.read_gbs);
        if (host_bw > 0.0) a_eff.opt["host-bw-gbs"] = std::to_string(host_bw);
      }
      if (!pr_bw.links.empty()) {
        const std::set<int> dev_set(probe_devs.begin(), probe_devs.end());
        double min_h2d = 0.0, min_hbm = 0.0;
        for (const auto& l : pr_bw.links) {
          if (!dev_set.empty() && !dev_set.count(l.gpu)) continue;
          if (l.h2d_gbs > 0.0) min_h2d = (min_h2d <= 0.0) ? l.h2d_gbs : std::min(min_h2d, l.h2d_gbs);
          if (l.hbm_gbs > 0.0) min_hbm = (min_hbm <= 0.0) ? l.hbm_gbs : std::min(min_hbm, l.hbm_gbs);
        }
        if (min_h2d > 0.0 && !a_eff.has("link-bw-gbs")) a_eff.opt["link-bw-gbs"] = std::to_string(min_h2d);
        if (min_hbm > 0.0 && !a_eff.has("hbm-bw-gbs")) a_eff.opt["hbm-bw-gbs"] = std::to_string(min_hbm);
      }
    }
  }
  const ReplicaPlan rp = resolve_replica_plan(a_eff, m, gpu, par_override);
  const std::string& stages_opt = rp.stages_opt;
  const bool stages_was_auto = rp.stages_was_auto;
  const auto& all_devs = rp.all_devs;
  const int n_cards = static_cast<int>(all_devs.size());
  if (out_n_cards) *out_n_cards = n_cards;
  int n_rep = rp.n_rep;
  std::vector<std::string> stage_groups;
  if (stages_opt.find(';') != std::string::npos) {
    stage_groups = split_ch(stages_opt, ';');
    n_rep = static_cast<int>(stage_groups.size());
  } else if (n_rep > 1 && !all_devs.empty()) {
    const auto& devs = all_devs;
    if (devs.size() % static_cast<size_t>(n_rep) != 0)
      fail("--replicas {}: {} stages in --stages '{}' cannot be divided evenly", n_rep, devs.size(), stages_opt);
    const size_t per = devs.size() / static_cast<size_t>(n_rep);
    bool grouped_by_topo = false;
    if (per >= 2 && gpu && gpu->probe_multi_topology && !a_eff.has("no-probe")) {
      std::vector<int> dev_ints;
      bool all_int = true;
      for (const auto& s : devs) {
        if (s.empty() || !std::all_of(s.begin(), s.end(), [](unsigned char ch) { return ch >= '0' && ch <= '9'; })) {
          all_int = false;
          break;
        }
        try {
          dev_ints.push_back(std::stoi(s));
        } catch (const std::exception&) {
          all_int = false;
          break;
        }
      }
      if (all_int && dev_ints.size() == devs.size()) {
        bool dummy_c = false;
        const probe::Result pr_dp = probe_cached(a_eff, gpu, &dummy_c, dev_ints);
        std::vector<double> solo_h2d(dev_ints.size(), 0.0);
        for (size_t i = 0; i < dev_ints.size(); ++i) {
          for (const auto& lm : pr_dp.links) {
            if (lm.gpu == dev_ints[i]) { solo_h2d[i] = lm.h2d_gbs; break; }
          }
        }
        const auto mtopo = gpu->probe_multi_topology(dev_ints, pr_dp.gpus, solo_h2d);
        if (!mtopo.pairs.empty()) {
          const auto bins = group_dp_replicas_by_topology(dev_ints, n_rep, mtopo.pairs);
          if (static_cast<int>(bins.size()) == n_rep) {
            for (const auto& bin : bins) {
              std::vector<std::string> bs;
              bs.reserve(bin.size());
              for (int d : bin) bs.push_back(std::to_string(d));
              stage_groups.push_back(join_ch(bs, 0, bs.size(), ','));
            }
            grouped_by_topo = true;
          }
        }
      }
    }
    if (!grouped_by_topo) {
      for (int r = 0; r < n_rep; ++r)
        stage_groups.push_back(join_ch(devs, static_cast<size_t>(r) * per, static_cast<size_t>(r + 1) * per, ','));
    }
  }
  if (n_rep <= 1) {
    Args a1 = a_eff;
    if (stages_was_auto) {
      a1.opt["stages"] = "auto";
      a1.opt["stages_auto"] = "1";
    } else if (!stages_opt.empty()) {
      a1.opt["stages"] = stages_opt;
    }
    std::vector<std::unique_ptr<Backend>> out;
    out.push_back(make_backend(a1, m, gpu, notes));
    return out;
  }
  std::vector<size_t> group_sizes(static_cast<size_t>(n_rep), 1);
  size_t total_stages = 0;
  for (int r = 0; r < n_rep; ++r) {
    if (r < static_cast<int>(stage_groups.size())) group_sizes[static_cast<size_t>(r)] = split_ch(stage_groups[static_cast<size_t>(r)], ',').size();
    total_stages += group_sizes[static_cast<size_t>(r)];
  }
  auto slice_per_stage = [&](const std::string& raw, int r, size_t off, size_t cnt) -> std::string {
    if (raw.empty()) return "";
    if (raw.find(';') != std::string::npos) {
      const auto grp = split_ch(raw, ';');
      return r < static_cast<int>(grp.size()) ? grp[static_cast<size_t>(r)] : grp.back();
    }
    const auto parts = split_ch(raw, '/');
    if (parts.size() == total_stages) return join_ch(parts, off, off + cnt, '/');
    return raw;
  };
  const double gap_s = a_eff.getd("stage-load-gap", 0.0);
  if (!std::isfinite(gap_s) || gap_s < 0.0 || gap_s > 86400.0) {
    fail("--stage-load-gap {}: expected in [0, 86400]", gap_s);
  }
  std::vector<std::unique_ptr<Backend>> out;
  size_t stage_off = 0;
  for (int r = 0; r < n_rep; ++r) {
    if (r > 0 && gap_s > 0.0) {
      std::printf("s7 replica %d/%d: %.0f s pause before loading next pipeline replica\n", r + 1, n_rep, gap_s);
      std::fflush(stdout);
      std::this_thread::sleep_for(std::chrono::milliseconds(static_cast<int64_t>(gap_s * 1000.0)));
    }
    Args ar = a_eff;
    const size_t cnt = group_sizes[static_cast<size_t>(r)];
    if (r < static_cast<int>(stage_groups.size())) ar.opt["stages"] = stage_groups[static_cast<size_t>(r)];
    for (const char* k : {"stage-cpus", "stage-load-cpus", "stage-expert-vram-gb", "stage-expert-ram-gb"}) {
      if (a_eff.has(k)) ar.opt[k] = slice_per_stage(a_eff.get(k), r, stage_off, cnt);
    }
    if (a_eff.has("split") && a_eff.get("split").find(';') != std::string::npos) {
      const auto sp = split_ch(a_eff.get("split"), ';');
      ar.opt["split"] = r < static_cast<int>(sp.size()) ? sp[static_cast<size_t>(r)] : sp.back();
    }
    std::string r_notes;
    out.push_back(make_backend(ar, m, gpu, r_notes));
    notes += (r > 0 ? "\n" : "") + std::format("[replica {}/{} (stages {})]\n{}", r + 1, n_rep,
                                               ar.get("stages", std::to_string(r)), r_notes);
    stage_off += cnt;
  }
  return out;
}

SchedConfig sched_config(const Args& a, const Backend& b, const ModelCtx* m = nullptr) {
  SchedConfig c;
  if (m && m->mf) c.prose = spec::ProseTable::from_model(*m->mf);
  c.max_active = a.geti("max-active", 0);
  c.max_queue = a.geti("max-queue", 0);
  c.queue_timeout_s = a.getd("queue-timeout-s", 0.0);
  c.ram_guard_gb = a.getd("ram-guard-gb", 0.0);
  if (c.max_active < 0) fail("--max-active {}: expected >= 0", c.max_active);
  if (c.max_queue < 0) fail("--max-queue {}: expected >= 0", c.max_queue);
  if (c.queue_timeout_s < 0.0) fail("--queue-timeout-s {}: expected >= 0", c.queue_timeout_s);
  if (c.ram_guard_gb < 0.0 || c.ram_guard_gb > 1e6) fail("--ram-guard-gb {}: expected in [0, 1000000]", c.ram_guard_gb);
  c.repeat_stop_tokens = a.geti("repeat-stop", 0);
  c.max_think_tokens = a.geti("max-think-tokens", 0);
  if (c.repeat_stop_tokens < 0) fail("--repeat-stop {}: expected >= 0", c.repeat_stop_tokens);
  if (c.max_think_tokens < 0) fail("--max-think-tokens {}: expected >= 0", c.max_think_tokens);
  const std::string mix = a.get("mix", "interleave");
  c.mix.mode = mix == "separate" ? gpu::MixPolicy::Mode::Separate : mix == "ride" ? gpu::MixPolicy::Mode::Ride : gpu::MixPolicy::Mode::Interleave;
  const double decode_gap_ms = a.getd("decode-gap-ms", 200);
  if (!std::isfinite(decode_gap_ms) || decode_gap_ms < 0.0 || decode_gap_ms > 86400000.0)
    fail("--decode-gap-ms {}: expected in [0, 86400000]", decode_gap_ms);
  c.mix.decode_gap_budget_us = 1000.0 * decode_gap_ms;
  const auto& bi = b.info();
  if (bi.offloading) {
    c.prefill_pass_fixed_ms = bi.prefill_pass_fixed_ms > 0.0
                                  ? bi.prefill_pass_fixed_ms
                                  : ((bi.expert_residency < 0.95) ? (1.0 - bi.expert_residency) * 280.0 : 0.0);
    c.cost.prefill_pass_fixed_ms = c.prefill_pass_fixed_ms;
  }
  c.prefill_chunk_min = a.geti("chunk-min", 16);
  c.prefill_chunk_max = a.geti("chunk-max", 0);
  if (c.prefill_chunk_min < 1) fail("--chunk-min {}: expected >= 1", c.prefill_chunk_min);
  if (c.prefill_chunk_max < 0) fail("--chunk-max {}: expected >= 0", c.prefill_chunk_max);
  if (c.prefill_chunk_max > 0 && c.prefill_chunk_max < c.prefill_chunk_min) {
    if (a.has("chunk-min") && a.has("chunk-max")) {
      throw std::runtime_error("--chunk-max must be >= --chunk-min (or 0 for backend default)");
    }
    c.prefill_chunk_min = c.prefill_chunk_max;
  }
  c.reproducible = parse_selection(a).require_batch_invariance || b.info().mode == "reproducible";
  // The loaded profile advertises only a validated cap. Fixed arms preserve the original comparison.
  const std::string pf_path = a.get("debug-prefill-path", "auto");
  if (pf_path == "auto") c.prefill_path = PrefillPath::Auto;
  else if (pf_path == "existing") c.prefill_path = PrefillPath::Existing;
  else if (pf_path == "certain") c.prefill_path = PrefillPath::CertainChain;
  else if (pf_path == "s4") c.prefill_path = PrefillPath::S4;
  else fail("--debug-prefill-path must be auto, existing, certain, or s4");
  c.min_reuse_tokens = a.geti("min-reuse", 16);
  c.max_snapshots = a.geti("snapshots", 32);
  c.park_slots = a.geti("park", 2);
  c.idle_sleep_s = a.getd("idle-sleep", 0);
  if (a.has("prefix-cache-dir")) c.prefix_cache_dir = a.get("prefix-cache-dir");
  if (a.has("prefix-cache-ram")) {
    c.hicache_ram_mb = a.geti("prefix-cache-ram", -1);
    if (c.hicache_ram_mb < 0 || c.hicache_ram_mb > 1048576)
      fail("--prefix-cache-ram {}: expected in [0, 1048576] MB", c.hicache_ram_mb);
  }
  c.prefix_cache_max_gb = 16.0;
  if (a.has("prefix-cache-max-gb")) {
    c.prefix_cache_max_gb = a.getd("prefix-cache-max-gb", 16.0);
    if (!std::isfinite(c.prefix_cache_max_gb) || c.prefix_cache_max_gb < 0.0 || c.prefix_cache_max_gb > 1e6)
      fail("--prefix-cache-max-gb {}: expected in [0, 1000000] GB", c.prefix_cache_max_gb);
  }
  if (a.has("no-async-overlap")) c.async_overlap = false;
  if (c.min_reuse_tokens < 0) fail("--min-reuse {}: expected >= 0", c.min_reuse_tokens);
  if (c.max_snapshots < 0) fail("--snapshots {}: expected >= 0", c.max_snapshots);
  if (c.park_slots < 0) fail("--park {}: expected >= 0", c.park_slots);
  if (c.idle_sleep_s < 0.0) fail("--idle-sleep {}: expected >= 0", c.idle_sleep_s);
  const int dflt_draft = (!c.reproducible && b.info().drafter) ? b.info().auto_draft_nodes : 0;
  const double dflt_conf = (!c.reproducible && b.info().drafter) ? static_cast<double>(b.info().auto_draft_conf) : 0.0;
  const std::string draft_raw = a.get("draft", "");
  const std::optional<int> parsed_draft =
      a.has("draft") ? plan::parse_cli_draft_nodes(std::string_view(draft_raw)) : std::nullopt;
  c.draft_explicit = parsed_draft.has_value();
  c.policy.max_nodes = parsed_draft.value_or(dflt_draft);
  c.policy.max_depth = std::max(c.policy.max_nodes, 1);
  const double draft_conf = a.getd("draft-conf", dflt_conf);
  if (draft_conf < 0.0 || draft_conf > 1.0) fail("--draft-conf {}: expected in [0, 1]", draft_conf);
  c.policy.q_conf = static_cast<float>(draft_conf);
  if (a.has("depth-rule")) {
    const std::string dr = a.get("depth-rule");
    if (dr != "none" && dr != "0" && dr != "off" && !dr.empty()) {
      c.policy.depth_rule = (dr == "default" || dr == "auto")
                                ? spec::DepthRule::default_16g()
                                : spec::DepthRule::load(path_to_utf8(utf8_path(dr)));
    }
  } else if (!c.reproducible && b.info().drafter && b.info().auto_depth_rule) {
    c.policy.depth_rule = b.info().auto_depth_rule;
  }
  // Staggered decode execution is built in and chosen by measurement; --debug-stagger off|on is not a user option
  const std::string st = a.get("debug-stagger", "auto");
  c.stagger = st == "off" ? 0 : st == "on" ? 1 : -1;
  return c;
}

bool has_cli_opt_in(const Args& a, std::string_view feat, const char* = nullptr) {
  kern::Selection sel;
  if (a.has("opt-in") && !a.get("opt-in").empty()) sel.opt_in = kern::split_selection_csv(a.get("opt-in"));
  if (a.has("disable") && !a.get("disable").empty() && a.get("disable") != "none")
    sel.disable = kern::split_selection_csv(a.get("disable"));
  return sel.has_opt_in(feat) && !sel.has_disable(feat);
}

bool has_cli_disable(const Args& a, std::string_view feat, const char* = nullptr) {
  kern::Selection sel;
  if (a.has("disable") && !a.get("disable").empty() && a.get("disable") != "none")
    sel.disable = kern::split_selection_csv(a.get("disable"));
  return sel.has_disable(feat);
}

void resolve_cli_relax_defaults(const Args& a, float& out_relax_r, float& out_relax_prose, bool* out_relax_domain = nullptr) {
  resolve_serve_relax_defaults(a.opt, parse_selection(a), out_relax_r, out_relax_prose, out_relax_domain);
}

ApiConfig api_config(const Args& a, const ModelCtx* m = nullptr, const Backend* b = nullptr) {
  ApiConfig c;
  std::string def_model_id = c.model_id;
  if (m && m->mb) {
    const auto& hp = m->mb->hp;
    if (hp.is_mistral5()) {
      def_model_id = (hp.n_embd == 3072 && hp.n_layer == 40) ? "mistral5-nano-95b" : "mistral5";
      if (hp.n_embd == 3072 && hp.n_layer == 40) c.model_meta.parameter_size = "95B";
      if (m->mf) {
        if (const auto* gname = m->mf->kv("general.name");
            gname && gname->type == gguf::ValueType::STRING && !gname->s.empty()) {
          def_model_id = gname->s;
        }
      }
    } else if (hp.n_embd == 2048 && hp.n_layer == 40) {
      def_model_id = "qwen4-35b-a3b";
      c.model_meta.parameter_size = "35B";
    } else if (hp.n_embd == 2560 && hp.n_layer == 48) {
      c.model_meta.parameter_size = "80B";
    }
    c.model_meta.size_bytes = m->mb->bytes.total;
    c.model_meta.n_layer = hp.n_layer;
    c.model_meta.n_embd = hp.n_embd;
    c.model_meta.n_vocab = hp.n_vocab;
    if (!hp.arch.empty()) c.model_meta.family = hp.arch;
    uint64_t best_bytes = 0;
    std::string best_q;
    for (const auto& [_, by_type] : m->mb->bytes.routed_by_role_type) {
      for (const auto& [tname, nbytes] : by_type) {
        if (nbytes > best_bytes) {
          best_bytes = nbytes;
          best_q = tname;
        }
      }
    }
    if (!best_q.empty()) c.model_meta.quantization_level = best_q;
  }
  if (b) {
    c.model_meta.context_length = b->info().max_context;
    c.model_meta.has_vision = b->info().has_vision;
  }
  c.model_id = a.get("model-id", def_model_id);
  c.thinking_default = !a.has("no-think");
  c.default_max_tokens = a.geti("default-max-tokens", -1);
  if (c.default_max_tokens != -1 && c.default_max_tokens < 1) {
    fail("--default-max-tokens {}: expected -1 or >= 1", c.default_max_tokens);
  }
  c.max_think_tokens = a.geti("max-think-tokens", 0);
  if (c.max_think_tokens < 0) fail("--max-think-tokens {}: expected >= 0", c.max_think_tokens);
  // Quality-safe default sampling for `vx serve` / `vx chat` when requests omit sampling parameters:
  // unfiltered T=1.0 / top_p=1.0 / top_k=0 / min_p=0.0 samples low-probability multilingual tail tokens
  // (CJK/Cyrillic leaks & gibberish words). All 4 fields remain 100% overridable via CLI or per-request JSON.
  const double temp_d = a.getd("temperature", 0.7);
  const double top_p_d = a.getd("top-p", 0.95);
  const int top_k_i = a.geti("top-k", 20);
  const double min_p_d = a.getd("min-p", 0.05);
  const double top_nsigma_d = a.getd("top-nsigma", 0.0);
  const double xtc_prob_d = a.getd("xtc-probability", 0.0);
  const double xtc_thr_d = a.getd("xtc-threshold", 0.1);
  const double rep_pen_d = a.getd("repeat-penalty", 1.0);
  const double dry_mult_d = a.getd("dry-multiplier", 0.0);
  if (temp_d < 0.0 || temp_d > 1e6) fail("--temperature {}: expected in [0, 1e6]", temp_d);
  if (top_p_d < 0.0 || top_p_d > 1.0) fail("--top-p {}: expected in [0, 1]", top_p_d);
  if (top_k_i < -1) fail("--top-k {}: expected >= -1", top_k_i);
  if (min_p_d < 0.0 || min_p_d > 1.0) fail("--min-p {}: expected in [0, 1]", min_p_d);
  if (top_nsigma_d < 0.0 || top_nsigma_d > 100.0) fail("--top-nsigma {}: expected in [0, 100]", top_nsigma_d);
  if (xtc_prob_d < 0.0 || xtc_prob_d > 1.0) fail("--xtc-probability {}: expected in [0, 1]", xtc_prob_d);
  if (xtc_thr_d <= 0.0 || xtc_thr_d > 0.5) fail("--xtc-threshold {}: expected in (0, 0.5]", xtc_thr_d);
  if (rep_pen_d <= 0.0 || rep_pen_d > 100.0) fail("--repeat-penalty {}: expected in (0, 100]", rep_pen_d);
  if (dry_mult_d < 0.0 || dry_mult_d > 100.0) fail("--dry-multiplier {}: expected in [0, 100]", dry_mult_d);
  c.temperature = static_cast<float>(temp_d);
  c.top_p = static_cast<float>(top_p_d);
  c.top_k = top_k_i;
  c.min_p = static_cast<float>(min_p_d);
  c.top_nsigma = static_cast<float>(top_nsigma_d);
  c.xtc_probability = static_cast<float>(xtc_prob_d);
  c.xtc_threshold = static_cast<float>(xtc_thr_d);
  c.repeat_penalty = static_cast<float>(rep_pen_d);
  c.dry_multiplier = static_cast<float>(dry_mult_d);
  resolve_cli_relax_defaults(a, c.relax_r, c.relax_r_prose, &c.relax_domain);
  const char* env_dr = std::getenv("VX_DEFAULT_RELAX");
  const bool env_dr_off = env_dr && *env_dr && std::strtod(env_dr, nullptr) <= 0.0;
  const bool has_pos_relax_prose = a.has("relax-prose") && a.getd("relax-prose", -1.0) > 0.0;
  const bool relax_is_auto = a.has("relax") && a.get("relax") == "auto";
  const bool explicit_zero_relax = a.has("relax") && !relax_is_auto && a.getd("relax", 0.0) <= 0.0 && !has_pos_relax_prose;
  c.relax_disabled = has_cli_disable(a, "relax", "spec_relax") || a.get("no-relax", "0") != "0" ||
                     (env_dr_off && !(c.relax_r > 0.f || c.relax_r_prose > 0.f)) || explicit_zero_relax;
  const kern::Selection api_sel = parse_selection(a);
  c.relax_min_r = (api_sel.has_opt_in("relax") && !api_sel.has_disable("relax")) ? 0.f : 0.30f;
  c.reuse = !a.has("no-reuse");
  c.share_system_prompt = !a.has("no-share");
  return c;
}

plan::StateBytes notice_state_bytes(const model::ModelBinding& mb, KvMode km, int ctx,
                                    bool m5_mtp_active, bool tp_ep, size_t n_cards) {
  plan::StateConfig sc;
  sc.ctx = ctx;
  sc.set_kv(km);
  sc.extra_qsa_layers = (mb.hp.is_mistral5() && m5_mtp_active) ? 1 : 0;
  const auto st_sh = plan::state_shape(mb);
  plan::StateBytes sb = plan::state_bytes(st_sh, sc);
  if (tp_ep && n_cards > 1) {
    const uint64_t kv_tok =
        static_cast<uint64_t>(n_cards) * plan::per_gpu_kv_bytes_per_token(st_sh, sc, true, n_cards);
    const uint64_t kv_pg = static_cast<uint64_t>(std::max(sc.kv_page, 1));
    const uint64_t pages = (static_cast<uint64_t>(std::max(sc.ctx, 0)) + kv_pg - 1) / kv_pg;
    const uint64_t kv_req = kv_tok * pages * kv_pg;
    sb.per_request = (sb.per_request - sb.kv_per_request) + kv_req;
    sb.kv_per_request = kv_req;
    sb.kv_per_token = kv_tok;
  }
  return sb;
}

plan::Inputs plan_inputs(const ModelCtx& m, const probe::Result* p, const Args& a, const BackendInfo* bi) {
  plan::Inputs in;
  const std::string fallback_mode = (bi && !bi->mode.empty() && bi->mode != "mock") ? bi->mode : "default";
  const std::string mode_str =
      kern::resolve_mode_string(a.has("mode") ? std::optional<std::string>(a.get("mode")) : std::nullopt,
                                fallback_mode);
  const KvMode km = (bi && bi->kv_mode.has_value()) ? *bi->kv_mode : resolve_cli_kv_mode(a, mode_str);
  bool m5_mtp = false;
  if (m.mb) {
    in = plan::inputs_from_model(*m.mb, km);
    if (m.mb->hp.is_mistral5()) {
      if (bi) {
        m5_mtp = bi->drafter;
      } else if (m.mf) {
        const bool no_dr = a.has("no-drafter");
        const std::string ds = a.get("draft", "");
        const bool has_dr = a.has("drafter");
        const std::string drs = a.get("drafter", "");
        m5_mtp = plan::resolve_mistral5_mtp_active(
            *m.mf, *m.mb,
            plan::parse_cli_draft_allowed(no_dr, a.has("draft") ? std::optional<std::string_view>(ds) : std::nullopt),
            has_dr, drs, !a.has("arm"));
      }
    }
    plan::set_ledger_kv_policy(in, *m.mb, km, m5_mtp, bi ? bi->tp_ep : false);
    if (bi && bi->dense_rq_savings_bytes > 0) {
      in.dense = (in.dense > bi->dense_rq_savings_bytes) ? (in.dense - bi->dense_rq_savings_bytes) : 0ULL;
    }
  }
  in.ctx = a.geti("ctx", bi ? bi->max_context : 32768);
  in.requests = std::max(1, bi ? bi->max_slots : 1);
  if (p) {
    double est_hbm = 0.0;
    for (const auto& g : p->gpus) {
      if (g.error.empty()) {
        in.cards.push_back({g.vram_total, "GPU " + std::to_string(g.index) + " " + g.name, g.integrated});
        est_hbm = std::max(est_hbm, plan::estimate_unprobed_hbm_gbs(
                                        g.cc_major, g.cc_minor, g.vram_total, g.mem_clock_max_mhz, g.integrated));
      }
    }
    if (m.mb) {
      const bool eff_tp_ep =
          (bi && bi->tp_ep) || plan::resolve_cli_parallel_is_tp_ep(a.get("parallel", ""), in.cards.size()) ||
          (m.mb->hp.is_mistral5() && in.cards.size() > 1);
      plan::set_ledger_kv_policy(in, *m.mb, km, m5_mtp, eff_tp_ep);
    }
    const auto rp = platform::ram_probe();
    in.ram_total = rp.cg_limit > 0 && rp.cg_limit < p->mem.total ? rp.cg_limit : p->mem.total;
    in.ram_available = rp.avail > 0 ? std::min(p->mem.available, rp.avail) : p->mem.available;
    for (const auto& mbw : p->membw)
      if (mbw.node < 0) in.bw_cpu = mbw.read_gbs * 0.55;  // conservative engine share of streaming host bandwidth
    double h2d = 0;
    double probed_hbm = 0;
    for (const auto& l : p->links) {
      h2d = std::max(h2d, l.h2d_gbs);
      if (l.hbm_gbs > 0.0) probed_hbm = std::max(probed_hbm, l.hbm_gbs);
    }
    in.bw_link = h2d;
    if (probed_hbm > 0.0) in.bw_hbm = probed_hbm;
    else if (est_hbm > 0.0) in.bw_hbm = est_hbm;
  }
  return in;
}

std::atomic<bool> g_stop{false};
extern "C" void on_signal(int) { g_stop = true; }

// ---- vx serve ---------------------------------------------------------------------------------------------------------
int cmd_serve(const Args& a, const GpuHooks* gpu) {
  const kern::Selection sel = parse_selection(a);
  kern::validate_lossy_env_gates(sel, cli_prefill_allowed(a));
  struct ServeRuntime {
    ModelCtx m;
    std::vector<std::unique_ptr<Backend>> backends;
    std::unique_ptr<Scheduler> sched;
    std::unique_ptr<Api> api;
  };
  const bool want_gpu = a.get("backend", gpu && gpu->make_backend ? "gpu" : "mock") == "gpu";
  // Allocate ServeRuntime on the heap BEFORE load_model/make_backends so GpuBackend::mf_/mb_
  // always hold permanently address-stable pointers into rt->m (never a moved-from stack ModelCtx).
  auto init_rt = std::make_unique<ServeRuntime>();
  load_model(a, init_rt->m, want_gpu);
  if (init_rt->m.mb && init_rt->m.mb->hp.is_mistral5()) {
    plan::validate_mistral5_cli_opts(a.opt, sel);
  }
  bool cached = false;
  std::optional<probe::Result> pr;
  const std::vector<int> serve_devs = want_gpu ? resolve_cli_probe_devices(a, gpu) : std::vector<int>{};
  if (!a.has("no-probe")) pr = probe_cached(a, gpu, &cached, serve_devs);
  std::optional<probe::Result> active_pr = pr;
  if (active_pr && !active_pr->gpus.empty()) {
    std::set<int> sel_gpus(serve_devs.begin(), serve_devs.end());
    if (sel_gpus.empty()) {
      const std::string dev_spec = a.has("device") ? a.get("device") : a.get("stages", "");
      if (!dev_spec.empty() && dev_spec != "auto") {
        std::stringstream gs(dev_spec);
        std::string grp;
        while (std::getline(gs, grp, ';')) {
          std::stringstream ds(grp);
          std::string tok;
          while (std::getline(ds, tok, ',')) {
            tok = strip_stage_layers_suffix(tok);
            if (tok.empty()) continue;
            const int id = resolve_gpu_index(tok, active_pr->gpus);
            if (id >= 0) sel_gpus.insert(id);
          }
        }
      }
    }
    if (!sel_gpus.empty()) {
      std::vector<probe::GpuInfo> fg;
      for (const auto& g : active_pr->gpus) {
        if (sel_gpus.count(g.index)) fg.push_back(g);
      }
      std::vector<probe::LinkMeasure> fl;
      for (const auto& l : active_pr->links) {
        if (sel_gpus.count(l.gpu)) fl.push_back(l);
      }
      active_pr->gpus = std::move(fg);
      active_pr->links = std::move(fl);
    }
  }
  if (want_gpu && !a.has("ignore-driver")) {
    const DriverVerdict dv = detect_driver(active_pr ? &*active_pr : nullptr);
    if (dv.level == DriverVerdict::Level::Refuse || dv.level == DriverVerdict::Level::Unsupported) {
      fail("driver check failed: {}", dv.message);
    }
  }
  if (want_gpu && active_pr && active_pr->model_storage.kind == platform::StorageKind::Hdd && init_rt->m.mb) {
    const plan::Inputs pin = plan_inputs(init_rt->m, &*active_pr, a, nullptr);
    const plan::Result pres = plan::compute(pin);
    if ((pres.expert_ssd > 0 || pres.ple_ssd > 0) && a.get("allow-hdd", "0") == "0") {
      fail("storage check failed: model is on HDD ({}) and RAM cannot hold all offloaded weights (expert SSD {:.2f} GB, PLE SSD {:.2f} GB); "
           "move the model to an SSD or pass --allow-hdd to force",
           active_pr->model_storage.device, static_cast<double>(pres.expert_ssd) / 1e9, static_cast<double>(pres.ple_ssd) / 1e9);
    } else if (pres.expert_ssd == 0 && pres.ple_ssd == 0) {
      std::fprintf(stderr, "warning: model is on HDD (%s); initial load will be slow, but all offloaded weights fit in RAM\n",
                   active_pr->model_storage.device.c_str());
    }
  }
  Args a_serve = a;
  if (active_pr) {
    if (!a_serve.has("host-bw-gbs")) {
      double host_bw = 0.0;
      for (const auto& mbw : active_pr->membw)
        if (mbw.node < 0) host_bw = std::max(host_bw, mbw.read_gbs);
      if (host_bw <= 0.0)
        for (const auto& mbw : active_pr->membw) host_bw = std::max(host_bw, mbw.read_gbs);
      if (host_bw > 0.0) a_serve.opt["host-bw-gbs"] = std::to_string(host_bw);
    }
    if (!a_serve.has("link-bw-gbs") && !active_pr->links.empty()) {
      double min_h2d = 0.0, min_hbm = 0.0;
      for (const auto& l : active_pr->links) {
        if (l.h2d_gbs > 0.0) min_h2d = (min_h2d <= 0.0) ? l.h2d_gbs : std::min(min_h2d, l.h2d_gbs);
        if (l.hbm_gbs > 0.0) min_hbm = (min_hbm <= 0.0) ? l.hbm_gbs : std::min(min_hbm, l.hbm_gbs);
      }
      if (min_h2d > 0.0) a_serve.opt["link-bw-gbs"] = std::to_string(min_h2d);
      if (min_hbm > 0.0 && !a_serve.has("hbm-bw-gbs")) a_serve.opt["hbm-bw-gbs"] = std::to_string(min_hbm);
    }
  }
  // Unified ServeRuntime builder used by initial startup, live hot-swap, and swap failure rollback.
  auto build_runtime = [&](const Args& runtime_args,
                           std::unique_ptr<ServeRuntime> target,
                           bool model_loaded,
                           const std::function<void(ServeRuntime&, const std::string&)>& after_backends = {},
                           ApiConfig* out_ac = nullptr) -> std::unique_ptr<ServeRuntime> {
    if (!target) target = std::make_unique<ServeRuntime>();
    if (!model_loaded) {
      load_model(runtime_args, target->m, want_gpu);
    }
    std::string notes;
    target->backends = make_backends(runtime_args, target->m, gpu, notes);
    if (after_backends) after_backends(*target, notes);
    target->sched = std::make_unique<Scheduler>(
        *target->backends[0], sched_config(runtime_args, *target->backends[0], &target->m));
    for (size_t r = 1; r < target->backends.size(); ++r) {
      target->sched->add_replica(*target->backends[r]);
    }
    const ApiConfig ac = api_config(runtime_args, &target->m, target->backends[0].get());
    if (out_ac) *out_ac = ac;
    target->api = std::make_unique<Api>(
        *target->sched, *target->m.tok, target->m.tmpl.get(), target->m.trie, ac);
    return target;
  };

  ApiConfig serve_ac;
  auto rt = build_runtime(
      a_serve, std::move(init_rt), /*model_loaded=*/true,
      [&](ServeRuntime& cur_rt, const std::string& notes) {
        auto& backend = cur_rt.backends[0];
        NoticeInput ni;
        ni.probe = active_pr ? &*active_pr : nullptr;
        ni.plan_in = plan_inputs(cur_rt.m, ni.probe, a, &backend->info());
        ni.backend = &backend->info();
        ni.backend_notes = notes;
        ni.mtp_found = backend->info().drafter;
        ni.mtp_path = a.get("drafter", backend->info().drafter_path);
        ni.mode = backend->info().mode;
        if (cur_rt.m.mb) {
          const KvMode km = backend->info().kv_mode.has_value() ? *backend->info().kv_mode : resolve_cli_kv_mode(a, ni.mode);
          const plan::StateBytes sb = notice_state_bytes(
              *cur_rt.m.mb, km, ni.plan_in.ctx, backend->info().drafter, ni.plan_in.tp_ep, ni.plan_in.cards.size());
          uint64_t vram = 0;
          for (const auto& c : ni.plan_in.cards) vram += c.vram;
          const uint64_t eff_dense = ni.plan_in.dense;
          if (vram > eff_dense) ni.max_requests = sb.max_requests((vram - eff_dense) / 2);  // half of the VRAM remaining after dense weights
        }
        const Notice n = startup_notice(ni);
        std::printf("%s", n.text.c_str());
        if (pr) std::printf("  probe     %s (%.2f s, fingerprint %s)\n", cached ? "from cache" : "measured", pr->seconds, pr->fingerprint.c_str());
        if (n.refuse && want_gpu && !a.has("ignore-driver")) fail("driver check failed: {}", n.driver.message);
      },
      &serve_ac);
  HttpConfig hc;
  hc.host = a.get("host", "127.0.0.1");
  hc.port = a.geti("port", 8080);
  if (hc.port < 0 || hc.port > 65535) fail("--port {}: expected integer in [0, 65535]", hc.port);
  hc.api_key = a.get("api-key", std::getenv("VX_API_KEY") ? std::getenv("VX_API_KEY") : "");
  hc.cors_allow_origin = a.get("cors-allow-origin", "");
  hc.threads = a.geti("threads", 32);
  if (hc.threads < 1 || hc.threads > 1024) fail("--threads {}: expected integer in [1, 1024]", hc.threads);
  hc.access_log = a.get("access-log", "");
  HttpServer http(*rt->api, hc);
  // Live Model Hot-Swap (`POST /v1/models/swap`): pre-validate JSON + model load before tearing down `rt`,
  // and roll back to `cur_args` if backend/scheduler/API construction fails after teardown.
  Args cur_args = a_serve;
  http.set_swap_handler([&](const std::string& body, std::function<void(Api*)> publish) -> HttpReply {
    const auto t0 = std::chrono::steady_clock::now();
    auto swap_err = [](int status, const std::string& msg, const char* type) -> HttpReply {
      return HttpReply{status, "application/json",
                       json{{"error", {{"message", msg}, {"type", type}}}}.dump(-1, ' ', false, json::error_handler_t::replace)};
    };
    // Phase 1: Parse and pre-validate request JSON before touching the running server.
    json j;
    try {
      check_json_nesting_depth(body);
      j = json::parse(body);
    } catch (const std::exception& e) {
      return swap_err(400, std::format("invalid JSON body: {}", e.what()), "invalid_request_error");
    }
    if (!j.is_object() || !j.contains("model") || !j["model"].is_string() || j["model"].get<std::string>().empty()) {
      return swap_err(400, "swap requires non-empty string 'model'", "invalid_request_error");
    }
    const std::string new_model = j["model"].get<std::string>();
    if (want_gpu && !fs::exists(utf8_path(new_model))) {
      return swap_err(400, std::format("model file not found: {}", new_model), "invalid_request_error");
    }
    Args next_a = cur_args;
    next_a.opt.erase("model");
    if (next_a.pos.empty()) next_a.pos.push_back(new_model);
    else next_a.pos[0] = new_model;
    next_a.opt.erase("model-id");
    if (j.contains("model_id") && !j["model_id"].is_null()) {
      if (!j["model_id"].is_string() || j["model_id"].get<std::string>().empty()) {
        return swap_err(400, "'model_id' must be a non-empty string", "invalid_request_error");
      }
      next_a.opt["model-id"] = j["model_id"].get<std::string>();
    }
    if (j.contains("kv") && !j["kv"].is_null()) {
      if (!j["kv"].is_string()) {
        return swap_err(400, "'kv' must be a string", "invalid_request_error");
      }
      const std::string kv_str = j["kv"].get<std::string>();
      if (kv_str.empty()) {
        next_a.opt.erase("kv");
      } else {
        if (kv_str != "auto" && !parse_kv_mode(kv_str).has_value()) {
          return swap_err(400, std::format("invalid 'kv' '{}': expected f16, k32, f32, k16v8, i8, k8v4, q4, or auto", kv_str),
                          "invalid_request_error");
        }
        next_a.opt["kv"] = kv_str;
      }
    }
    if (j.contains("drafter") && !j["drafter"].is_null()) {
      if (!j["drafter"].is_string()) {
        return swap_err(400, "'drafter' must be a string", "invalid_request_error");
      }
      const std::string d = j["drafter"].get<std::string>();
      if (d.empty() || d == "none" || d == "off") {
        next_a.opt.erase("drafter");
        next_a.opt["no-drafter"] = "1";
      } else {
        if (want_gpu && !spec::is_embedded_drafter_spec(d) && !fs::exists(utf8_path(d))) {
          return swap_err(400, std::format("drafter file not found: {}", d), "invalid_request_error");
        }
        next_a.opt.erase("no-drafter");
        next_a.opt["drafter"] = d;
      }
    }
    if (j.contains("lora") && !j["lora"].is_null()) {
      std::vector<std::string> raw_specs;
      auto push_csv = [&](const std::string& raw) {
        std::stringstream ss(raw);
        std::string item;
        while (std::getline(ss, item, ',')) {
          if (!item.empty()) raw_specs.push_back(item);
        }
      };
      if (j["lora"].is_string()) {
        push_csv(j["lora"].get<std::string>());
      } else if (j["lora"].is_array()) {
        for (const auto& it : j["lora"]) {
          if (!it.is_string()) {
            return swap_err(400, "'lora' array elements must be strings", "invalid_request_error");
          }
          push_csv(it.get<std::string>());
        }
      } else {
        return swap_err(400, "'lora' must be a string or array of strings", "invalid_request_error");
      }
      std::string joined;
      for (const auto& sp_raw : raw_specs) {
        lora::LoraSpec sp;
        try {
          sp = lora::parse_lora_spec(sp_raw);
        } catch (const std::exception& e) {
          return swap_err(400, std::format("invalid 'lora' spec '{}': {}", sp_raw, e.what()), "invalid_request_error");
        }
        if (sp.path.empty()) {
          return swap_err(400, std::format("invalid 'lora' spec '{}': empty path", sp_raw), "invalid_request_error");
        }
        if (want_gpu && !fs::exists(utf8_path(sp.path))) {
          return swap_err(400, std::format("lora file not found: {}", sp.path), "invalid_request_error");
        }
        if (!joined.empty()) joined += ",";
        joined += sp_raw;
      }
      if (joined.empty()) next_a.opt.erase("lora");
      else next_a.opt["lora"] = joined;
    }
    auto parse_swap_int = [](const json& v, const char* key, int64_t lo, int64_t hi, int64_t& out, std::string& err) -> bool {
      if (!v.is_number_integer()) {
        err = std::format("'{}' must be an integer", key);
        return false;
      }
      if (v.is_number_unsigned()) {
        const uint64_t u = v.get<uint64_t>();
        if (u < static_cast<uint64_t>(std::max<int64_t>(0, lo)) || u > static_cast<uint64_t>(hi)) {
          err = std::format("'{}' {}: expected in [{}, {}]", key, u, lo, hi);
          return false;
        }
        out = static_cast<int64_t>(u);
        return true;
      }
      const int64_t iv = v.get<int64_t>();
      if (iv < lo || iv > hi) {
        err = std::format("'{}' {}: expected in [{}, {}]", key, iv, lo, hi);
        return false;
      }
      out = iv;
      return true;
    };
    if (j.contains("slots") && !j["slots"].is_null()) {
      int64_t sv = 0;
      std::string err;
      if (!parse_swap_int(j["slots"], "slots", 1, 4096, sv, err)) {
        return swap_err(400, err, "invalid_request_error");
      }
      next_a.opt["slots"] = std::to_string(sv);
      next_a.opt.erase("requests");
    }
    if (j.contains("ctx") && !j["ctx"].is_null()) {
      int64_t cv = 0;
      std::string err;
      if (!parse_swap_int(j["ctx"], "ctx", 2, std::numeric_limits<int>::max(), cv, err)) {
        return swap_err(400, err, "invalid_request_error");
      }
      next_a.opt["ctx"] = std::to_string(cv);
      next_a.opt.erase("max-context");
    }

    // Phase 2: Pre-load candidate model metadata/tokenizer & validate api_config/arch options/embedded drafter BEFORE tearing down `rt`.
    auto next_rt = std::make_unique<ServeRuntime>();
    try {
      load_model(next_a, next_rt->m, want_gpu);
      if (next_rt->m.mb && next_rt->m.mb->hp.is_mistral5()) {
        const kern::Selection next_sel = parse_selection(next_a);
        plan::validate_mistral5_cli_opts(next_a.opt, next_sel);
      }
      (void)api_config(next_a, &next_rt->m, nullptr);
      if (want_gpu && next_a.has("drafter") && spec::is_embedded_drafter_spec(next_a.get("drafter"))) {
        if (!next_rt->m.mf || !next_rt->m.mb) {
          fail("drafter '{}' requested, but candidate model metadata was not loaded", next_a.get("drafter"));
        }
        const auto& hp = next_rt->m.mb->hp;
        if (spec::find_gguf_mtp_layer(*next_rt->m.mf, hp.n_layer) < 0) {
          fail("drafter '{}' requested, but candidate model has no usable embedded MTP block", next_a.get("drafter"));
        }
      }
    } catch (const std::exception& e) {
      return swap_err(400, std::format("invalid swap target: {}", e.what()), "invalid_request_error");
    }

    // Phase 3: Snapshot dynamic LoRA scales, drain and tear down old runtime to free 100% of VRAM & RAM, then swap with rollback.
    const std::vector<LoraAdapterState> prev_lora =
        (rt && rt->sched) ? rt->sched->lora_adapters_state() : std::vector<LoraAdapterState>{};
    publish(nullptr);
    if (rt) {
      if (rt->sched) rt->sched->stop();
      rt.reset();
    }
    try {
      rt = build_runtime(next_a, std::move(next_rt), /*model_loaded=*/true);
      cur_args = std::move(next_a);
      publish(rt->api.get());
    } catch (const std::exception& swap_ex) {
      next_rt.reset();
      std::string rollback_note;
      try {
        rt = build_runtime(cur_args, nullptr, /*model_loaded=*/false);
        if (!prev_lora.empty()) {
          std::vector<std::pair<std::string, float>> restore_updates;
          restore_updates.reserve(prev_lora.size());
          for (size_t i = 0; i < prev_lora.size(); ++i) {
            restore_updates.emplace_back(std::to_string(i), prev_lora[i].scale);
          }
          const LoraScaleStatus rst = rt->sched->set_lora_scales_batch(restore_updates);
          if (rst != LoraScaleStatus::Ok) {
            fail("failed to restore previous LoRA scales across replicas during swap rollback");
          }
        }
        publish(rt->api.get());
        rollback_note = " (previous model restored)";
      } catch (const std::exception& rb_ex) {
        rt.reset();
        publish(nullptr);
        rollback_note = std::format(" (rollback failed: {})", rb_ex.what());
      }
      return swap_err(500, std::format("model swap failed: {}{}", swap_ex.what(), rollback_note), "server_error");
    }
    const double swap_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    json out = {{"status", "swapped"}, {"model", rt->api->model_id()}, {"swap_ms", swap_ms}};
    return HttpReply{200, "application/json", out.dump(-1, ' ', false, json::error_handler_t::replace)};
  });
  http.start();
  std::printf("listening on http://%s:%d/v1 (%s)\n", hc.host.c_str(), http.port(), hc.api_key.empty() ? "no API key, localhost only" : "API key required");
  if (want_gpu && !rt->backends[0]->info().drafter && !a.has("no-drafter") &&
      a.get("reproducible", "0") == "0" && a.get("mode", "default") != "reproducible") {
    std::printf("tip: running without MTP speculative drafter — run `vx fetch-mtp ./mtp`, then `vx-spec convert --mtp ./mtp --model <model.gguf> --out mtp.vxd`, and pass `--drafter mtp.vxd` for 2-3x faster decode\n");
  }
  {
    const char* env_lg = std::getenv("VX_LANG_GUARD");
    const bool lg_off = !a.has("lang-guard") && (!env_lg || !*env_lg || std::string_view(env_lg) == "off" || std::string_view(env_lg) == "0");
    const bool unshaped_full_vocab =
        serve_ac.temperature >= 0.99f && serve_ac.top_p >= 0.99f && serve_ac.top_k == 0 && serve_ac.min_p <= 0.0f;
    if (want_gpu && (lg_off || unshaped_full_vocab)) {
      std::printf(
          "tip: for cleaner KO/EN quality (less foreign-script mixing / coined words), consider `--lang-guard auto "
          "--temperature 0.6 --top-p 0.90 --top-k 30 --min-p 0.05` (see docs/QUALITY_GUIDE.ko.md)\n");
    }
  }
  if (a.has("port-file")) {
    std::ofstream pf(utf8_path(a.get("port-file")));
    if (!pf) fail("vx serve: cannot write --port-file '{}'", a.get("port-file"));
    pf << http.port() << "\n";
    if (!pf) fail("vx serve: write failed for --port-file '{}'", a.get("port-file"));
  }
  std::fflush(stdout);
  g_stop.store(false, std::memory_order_relaxed);
  std::signal(SIGINT, on_signal);
  std::signal(SIGTERM, on_signal);
  while (!g_stop) std::this_thread::sleep_for(std::chrono::milliseconds(200));
  std::printf("stopping\n");
  if (rt && rt->sched) rt->sched->stop();  // cancel in-flight non-streaming requests first so HTTP workers unwind promptly
  http.stop();
  return 0;
}

// ---- vx chat (direct model loop or client of the daemon) ----------------------------------------------------------------
bool read_chat_line(std::string& line) {
#if defined(_WIN32)
  HANDLE h = GetStdHandle(STD_INPUT_HANDLE);
  DWORD mode = 0;
  if (h != nullptr && h != INVALID_HANDLE_VALUE && GetConsoleMode(h, &mode)) {
    std::wstring wbuf;
    wchar_t chunk[1024];
    for (;;) {
      DWORD nread = 0;
      if (!ReadConsoleW(h, chunk, static_cast<DWORD>(std::size(chunk)), &nread, nullptr)) return false;
      if (nread == 0) return !wbuf.empty();
      bool got_eol = false;
      for (DWORD i = 0; i < nread; ++i) {
        if (chunk[i] == L'\x1a' && wbuf.empty() && i == 0) return false;
        if (chunk[i] == L'\n') {
          got_eol = true;
          break;
        }
        if (chunk[i] != L'\r') wbuf.push_back(chunk[i]);
      }
      if (got_eol) break;
    }
    if (wbuf.empty()) {
      line.clear();
      return true;
    }
    const int nb = WideCharToMultiByte(CP_UTF8, 0, wbuf.data(), static_cast<int>(wbuf.size()), nullptr, 0, nullptr, nullptr);
    line.assign(nb > 0 ? static_cast<size_t>(nb) : 0, '\0');
    if (nb > 0) WideCharToMultiByte(CP_UTF8, 0, wbuf.data(), static_cast<int>(wbuf.size()), line.data(), nb, nullptr, nullptr);
    return true;
  }
#endif
  if (!std::getline(std::cin, line)) return false;
  if (!line.empty() && line.back() == '\r') line.pop_back();
  return true;
}

std::pair<std::string, int> split_url(const std::string& url, std::string& base) {
  std::string u = url;
  int def_port = 80;
  if (u.rfind("http://", 0) == 0) {
    u = u.substr(7);
  } else if (u.rfind("https://", 0) == 0) {
    fail("vx: https:// URLs are not supported by the built-in client (use http:// or a local TLS proxy): {}", url);
  } else if (u.find("://") != std::string::npos) {
    fail("vx: unsupported URL scheme (only http:// is supported): {}", url);
  }
  const size_t slash = u.find('/');
  base = slash == std::string::npos ? "" : u.substr(slash);
  while (!base.empty() && base.back() == '/') base.pop_back();
  const std::string hp = u.substr(0, slash);
  if (hp.empty()) fail("vx: invalid URL '{}'", url);
  auto parse_port = [&](const std::string& ps) -> int {
    if (ps.empty() || !std::all_of(ps.begin(), ps.end(), [](unsigned char ch) { return ch >= '0' && ch <= '9'; }))
      fail("vx: invalid port '{}' in URL '{}'", ps, url);
    int port = 0;
    try {
      port = std::stoi(ps);
    } catch (const std::exception&) {
      fail("vx: invalid port '{}' in URL '{}'", ps, url);
    }
    if (port < 1 || port > 65535) fail("vx: port {} out of range [1, 65535] in URL '{}'", port, url);
    return port;
  };
  if (hp.front() == '[') {
    const size_t rb = hp.find(']');
    if (rb == std::string::npos) fail("vx: invalid IPv6 URL '{}'", url);
    const std::string host = hp.substr(1, rb - 1);
    if (host.empty()) fail("vx: invalid IPv6 URL '{}'", url);
    int port = def_port;
    if (rb + 1 < hp.size()) {
      if (hp[rb + 1] != ':') fail("vx: invalid IPv6 URL '{}'", url);
      port = parse_port(hp.substr(rb + 2));
    }
    return {host, port};
  }
  const size_t c = hp.rfind(':');
  if (c != std::string::npos && hp.find(':') == c) {
    const std::string host = hp.substr(0, c);
    if (host.empty()) fail("vx: invalid URL '{}'", url);
    return {host, parse_port(hp.substr(c + 1))};
  }
  return {hp, def_port};
}

int cmd_chat_direct(const Args& a, const GpuHooks* gpu) {
  const kern::Selection sel = parse_selection(a);
  kern::validate_lossy_env_gates(sel, cli_prefill_allowed(a));
  const int max_tokens = a.geti("max-tokens", 512);
  if (max_tokens < 1) fail("--max-tokens {}: expected >= 1", max_tokens);
  const std::optional<int64_t> chat_seed = a.has("seed") ? std::optional<int64_t>(a.geti64("seed", -1)) : std::nullopt;
  Args a_chat = a;
  if (!a_chat.has("slots") && !a_chat.has("requests")) a_chat.opt["slots"] = "1";
  ModelCtx m;
  const bool want_gpu = a_chat.get("backend", gpu && gpu->make_backend ? "gpu" : "mock") == "gpu";
  load_model(a_chat, m, want_gpu);
  std::string notes;
  auto backends = make_backends(a_chat, m, gpu, notes);
  auto& backend = backends[0];
  Scheduler sched(*backend, sched_config(a_chat, *backend, &m));
  for (size_t r = 1; r < backends.size(); ++r) sched.add_replica(*backends[r]);
  std::unique_ptr<ChatTemplate> fallback_tmpl;
  const ChatTemplate* tmpl_ptr = m.tmpl.get();
  if (!tmpl_ptr) {
    const auto& d = m.tok->data();
    const std::string bos = d.bos >= 0 ? m.tok->token_bytes(d.bos) : "";
    const std::string eos = d.eos >= 0 ? m.tok->token_bytes(d.eos) : "";
    const bool is_mistral = (m.mb && m.mb->hp.is_mistral5()) ||
                            (m.tok->find("[INST]") >= 0 && m.tok->find("<|im_start|>") < 0);
    static constexpr const char* kFallbackChatMl =
        "{% for message in messages %}<|im_start|>{{ message['role'] }}\n{{ message['content'] }}<|im_end|>\n{% endfor %}"
        "{% if add_generation_prompt %}<|im_start|>assistant\n"
        "{% if enable_thinking is defined and not enable_thinking %}<think>\n\n</think>\n\n{% endif %}"
        "{% endif %}";
    static constexpr const char* kFallbackMistral =
        "{{- bos_token }}"
        "{% for message in messages %}"
        "{% if message['role'] == 'system' %}[SYSTEM_PROMPT]{{ message['content'] }}[/SYSTEM_PROMPT]"
        "{% elif message['role'] == 'user' %}[INST]{{ message['content'] }}[/INST]"
        "{% elif message['role'] == 'assistant' %}{{ message['content'] }}{{ eos_token }}"
        "{% endif %}"
        "{% endfor %}";
    fallback_tmpl = std::make_unique<ChatTemplate>(is_mistral ? kFallbackMistral : kFallbackChatMl, bos, eos);
    tmpl_ptr = fallback_tmpl.get();
  }
  ApiConfig ac = api_config(a_chat, &m, backend.get());
  if (!a_chat.has("temperature")) ac.temperature = 0.7f;
  if (!a_chat.has("top-p")) ac.top_p = 0.95f;
  Api api(sched, *m.tok, tmpl_ptr, m.trie, ac);
  g_stop.store(false, std::memory_order_relaxed);
  std::signal(SIGINT, on_signal);
  std::signal(SIGTERM, on_signal);

  std::string system_prompt = a_chat.get("system", "You are a helpful assistant.");
  json messages = json::array();
  if (!system_prompt.empty()) messages.push_back({{"role", "system"}, {"content", system_prompt}});
  const bool show_reasoning = a_chat.has("show-reasoning");

  {
    std::vector<std::string> lossy_list = backend->info().lossy;
    if (ac.temperature <= 0.f && !ac.relax_disabled && (ac.relax_r > 0.f || ac.relax_r_prose > 0.f)) {
      if (std::find(lossy_list.begin(), lossy_list.end(), "relax") == lossy_list.end()) lossy_list.push_back("relax");
    } else {
      lossy_list.erase(std::remove(lossy_list.begin(), lossy_list.end(), "relax"), lossy_list.end());
    }
    if (!lossy_list.empty()) {
      std::string joined;
      for (size_t i = 0; i < lossy_list.size(); ++i) {
        if (i) joined += ", ";
        joined += lossy_list[i];
      }
      std::printf("lossy levers active: %s (--mode exact or --disable all for exact)\n", joined.c_str());
    }
  }
  std::string pending_image_path = a_chat.get("image", "");
  auto make_image_data_uri = [](const std::string& img_path) -> std::string {
    const auto [raw, _img] = vision::load_image_file(img_path);
    static constexpr char kB64[] = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    std::string b64;
    b64.reserve(((raw.size() + 2) / 3) * 4);
    for (size_t i = 0; i < raw.size(); i += 3) {
      const uint32_t v = (uint32_t(raw[i]) << 16) |
                         (i + 1 < raw.size() ? uint32_t(raw[i + 1]) << 8 : 0u) |
                         (i + 2 < raw.size() ? uint32_t(raw[i + 2]) : 0u);
      b64.push_back(kB64[(v >> 18) & 63]);
      b64.push_back(kB64[(v >> 12) & 63]);
      b64.push_back(i + 1 < raw.size() ? kB64[(v >> 6) & 63] : '=');
      b64.push_back(i + 2 < raw.size() ? kB64[v & 63] : '=');
    }
    return "data:image/octet-stream;base64," + b64;
  };
  std::printf("vx chat (%s%s): commands: /reset, /system <prompt>, /image <path>, /quit or /exit\n",
              backend->info().name.c_str(), backend->info().has_vision ? ", vision" : "");
  if (!pending_image_path.empty()) {
    std::printf("[attached image for next message: %s]\n", pending_image_path.c_str());
  }
  std::string line;
  while (!g_stop.load(std::memory_order_relaxed)) {
    std::printf("\n> ");
    std::fflush(stdout);
    if (!read_chat_line(line)) break;
    if (line == "/quit" || line == "/exit") break;
    if (line.empty()) continue;
    if (line == "/reset") {
      messages = json::array();
      if (!system_prompt.empty()) messages.push_back({{"role", "system"}, {"content", system_prompt}});
      pending_image_path.clear();
      std::printf("[conversation reset]\n");
      continue;
    }
    if (line.rfind("/image ", 0) == 0) {
      pending_image_path = line.substr(7);
      std::printf("[attached image for next message: %s]\n", pending_image_path.c_str());
      continue;
    }
    if (line == "/system" || line.rfind("/system ", 0) == 0) {
      system_prompt = line.size() > 8 ? line.substr(8) : "";
      messages = json::array();
      if (!system_prompt.empty()) messages.push_back({{"role", "system"}, {"content", system_prompt}});
      std::printf("[system prompt set; conversation reset]\n");
      continue;
    }
    if (!pending_image_path.empty()) {
      try {
        const std::string uri = make_image_data_uri(pending_image_path);
        json parts = json::array({
            json{{"type", "image_url"}, {"image_url", {{"url", uri}}}},
            json{{"type", "text"}, {"text", line}},
        });
        messages.push_back({{"role", "user"}, {"content", std::move(parts)}});
        pending_image_path.clear();
      } catch (const std::exception& e) {
        std::printf("\n[image error: %s]\n", e.what());
        pending_image_path.clear();
        continue;
      }
    } else {
      messages.push_back({{"role", "user"}, {"content", line}});
    }
    json body = {{"model", ac.model_id}, {"messages", messages}, {"stream", true}, {"stream_options", {{"include_usage", true}}}, {"max_tokens", max_tokens}};
    if (a_chat.has("no-think")) body["chat_template_kwargs"] = {{"enable_thinking", false}};
    if (chat_seed.has_value()) body["seed"] = *chat_seed;

    auto res = api.chat(body.dump(), [&]() { return g_stop.load(std::memory_order_relaxed); });
    if (!res.stream) {
      std::string err_msg = res.reply.body;
      try {
        const json ej = json::parse(res.reply.body);
        if (ej.contains("error") && ej["error"].is_object()) err_msg = ej["error"].value("message", err_msg);
      } catch (const std::exception&) {}
      std::printf("\n[error: %s]\n", err_msg.c_str());
      messages.erase(messages.end() - 1);
      continue;
    }

    std::string content, stream_err;
    json usage;
    bool in_reasoning = false;
    for (;;) {
      if (g_stop.load(std::memory_order_relaxed)) res.stream->client_gone();
      std::string ev;
      bool timed_out = false;
      if (res.stream->pop(ev, 100, timed_out)) {
        if (ev == "[DONE]") break;
        try {
          const json c = json::parse(ev);
          if (c.contains("error") && c["error"].is_object()) {
            stream_err = c["error"].value("message", "generation error");
            continue;
          }
          if (c.contains("usage") && !c["usage"].is_null()) usage = c["usage"];
          if (!c.contains("choices") || c["choices"].empty()) continue;
          const json& dl = c["choices"][0]["delta"];
          if (dl.contains("reasoning_content") && dl["reasoning_content"].is_string()) {
            const std::string s = dl["reasoning_content"].get<std::string>();
            if (show_reasoning) {
              if (!in_reasoning) std::printf("\x1b[2m");
              in_reasoning = true;
              std::printf("%s", s.c_str());
            }
          }
          if (dl.contains("content") && dl["content"].is_string()) {
            if (in_reasoning) std::printf("\x1b[0m\n");
            in_reasoning = false;
            const std::string s = dl["content"].get<std::string>();
            content += s;
            std::printf("%s", s.c_str());
          }
          std::fflush(stdout);
        } catch (const std::exception&) {
        }
        continue;
      }
      if (!timed_out) break;
    }
    if (in_reasoning) std::printf("\x1b[0m");
    if (!stream_err.empty()) {
      std::printf("\n[error: %s]\n", stream_err.c_str());
      messages.erase(messages.end() - 1);
      continue;
    }
    messages.push_back({{"role", "assistant"}, {"content", content}});
    if (usage.is_object() && usage.contains("vx") && usage["vx"].is_object()) {
      const int cached = (usage.contains("prompt_tokens_details") && usage["prompt_tokens_details"].is_object())
                             ? usage["prompt_tokens_details"].value("cached_tokens", 0)
                             : 0;
      std::printf("\n[%d prompt (%d reused) + %d tokens, TTFT %.0f ms, %.1f tok/s]\n",
                  usage.value("prompt_tokens", 0), cached, usage.value("completion_tokens", 0),
                  usage["vx"].value("ttft_ms", 0.0), usage["vx"].value("decode_tok_s", 0.0));
    }
  }
  sched.stop();
  return 0;
}

int cmd_chat(const Args& a, const GpuHooks* gpu) {
  if (!a.has("url") && (!a.pos.empty() || a.has("model") || a.has("tok-dir"))) {
    return cmd_chat_direct(a, gpu);
  }
  (void)parse_selection(a);
  const std::optional<double> opt_temp = a.has("temperature") ? std::optional<double>(a.getd("temperature", 1.0)) : std::nullopt;
  const std::optional<double> opt_top_p = a.has("top-p") ? std::optional<double>(a.getd("top-p", 1.0)) : std::nullopt;
  const std::optional<int> opt_top_k = a.has("top-k") ? std::optional<int>(a.geti("top-k", 0)) : std::nullopt;
  const std::optional<double> opt_min_p = a.has("min-p") ? std::optional<double>(a.getd("min-p", 0.0)) : std::nullopt;
  const std::optional<double> opt_top_nsigma = a.has("top-nsigma") ? std::optional<double>(a.getd("top-nsigma", 0.0)) : std::nullopt;
  const std::optional<double> opt_xtc_prob = a.has("xtc-probability") ? std::optional<double>(a.getd("xtc-probability", 0.0)) : std::nullopt;
  const std::optional<double> opt_xtc_thr = a.has("xtc-threshold") ? std::optional<double>(a.getd("xtc-threshold", 0.1)) : std::nullopt;
  const std::optional<double> opt_rep_pen = a.has("repeat-penalty") ? std::optional<double>(a.getd("repeat-penalty", 1.0)) : std::nullopt;
  const std::optional<double> opt_dry_mult = a.has("dry-multiplier") ? std::optional<double>(a.getd("dry-multiplier", 0.0)) : std::nullopt;
  std::optional<spec::KoEnPenaltyConfig> opt_ko_en_penalty;
  if (a.has("ko-en-penalty")) {
    const std::string raw = a.get("ko-en-penalty");
    if (raw.empty()) fail("--ko-en-penalty: value must not be empty");
    opt_ko_en_penalty = spec::parse_ko_en_penalty_opt(raw, /*auto_default_on=*/false);
  }
  const bool chat_no_reuse = a.has("no-reuse");
  const std::optional<int64_t> opt_seed = a.has("seed") ? std::optional<int64_t>(a.geti64("seed", -1)) : std::nullopt;
  const std::optional<int> opt_max_tokens = a.has("max-tokens") ? std::optional<int>(a.geti("max-tokens", 512)) : std::nullopt;
  const bool chat_relax_auto = a.has("relax") && a.get("relax") == "auto";
  const std::optional<double> opt_relax = (a.has("relax") && !chat_relax_auto) ? std::optional<double>(a.getd("relax", 0.0)) : std::nullopt;
  const std::optional<double> opt_relax_prose = a.has("relax-prose") ? std::optional<double>(a.getd("relax-prose", -1.0)) : std::nullopt;
  if (opt_temp && (*opt_temp < 0.0 || *opt_temp > 1e6)) fail("--temperature {}: expected in [0, 1e6]", *opt_temp);
  if (opt_top_p && (*opt_top_p < 0.0 || *opt_top_p > 1.0)) fail("--top-p {}: expected in [0, 1]", *opt_top_p);
  if (opt_top_k && *opt_top_k < -1) fail("--top-k {}: expected >= -1", *opt_top_k);
  if (opt_min_p && (*opt_min_p < 0.0 || *opt_min_p > 1.0)) fail("--min-p {}: expected in [0, 1]", *opt_min_p);
  if (opt_top_nsigma && (*opt_top_nsigma < 0.0 || *opt_top_nsigma > 100.0)) fail("--top-nsigma {}: expected in [0, 100]", *opt_top_nsigma);
  if (opt_xtc_prob && (*opt_xtc_prob < 0.0 || *opt_xtc_prob > 1.0)) fail("--xtc-probability {}: expected in [0, 1]", *opt_xtc_prob);
  if (opt_xtc_thr && (*opt_xtc_thr <= 0.0 || *opt_xtc_thr > 0.5)) fail("--xtc-threshold {}: expected in (0, 0.5]", *opt_xtc_thr);
  if (opt_rep_pen && (*opt_rep_pen <= 0.0 || *opt_rep_pen > 100.0)) fail("--repeat-penalty {}: expected in (0, 100]", *opt_rep_pen);
  if (opt_dry_mult && (*opt_dry_mult < 0.0 || *opt_dry_mult > 100.0)) fail("--dry-multiplier {}: expected in [0, 100]", *opt_dry_mult);
  if (opt_max_tokens && *opt_max_tokens < 1) fail("--max-tokens {}: expected >= 1", *opt_max_tokens);
  if (opt_relax && (*opt_relax < 0.0 || *opt_relax > 1.0)) fail("--relax {}: expected in [0, 1]", *opt_relax);
  if (opt_relax_prose && (*opt_relax_prose < -1.0 || *opt_relax_prose > 1.0)) fail("--relax-prose {}: expected in [-1, 1]", *opt_relax_prose);
  const bool chat_no_relax = a.get("no-relax", "0") != "0" || has_cli_disable(a, "relax", "spec_relax");
  if (chat_no_relax && (chat_relax_auto || (opt_relax.has_value() && *opt_relax > 0.0) || (opt_relax_prose.has_value() && *opt_relax_prose > 0.0))) {
    fail("--no-relax / --disable relax cannot be combined with positive --relax / --relax-prose");
  }
  std::string base;
  const auto [host, port] = split_url(a.get("url", "http://127.0.0.1:8080/v1"), base);
  if (base.empty()) base = "/v1";
  httplib::Client cli(host, port);
  cli.set_read_timeout(3600);
  httplib::Headers hd;
  const std::string key = a.get("api-key", std::getenv("VX_API_KEY") ? std::getenv("VX_API_KEY") : "");
  if (!key.empty()) hd.emplace("Authorization", "Bearer " + key);
  std::string remote_model = a.get("model-id", "");
  if (remote_model.empty()) {
    if (auto mres = cli.Get(base + "/models", hd); mres && mres->status == 200) {
      try {
        const json mj = json::parse(mres->body);
        if (mj.contains("data") && mj["data"].is_array() && !mj["data"].empty() &&
            mj["data"][0].is_object() && mj["data"][0].contains("id") && mj["data"][0]["id"].is_string()) {
          remote_model = mj["data"][0]["id"].get<std::string>();
        }
      } catch (const std::exception&) {
      }
    }
    if (remote_model.empty()) remote_model = "vx";
  }
  std::string disp_model;
  disp_model.reserve(remote_model.size());
  for (unsigned char ch : remote_model) {
    if (ch >= 0x20 && ch != 0x7f) disp_model.push_back(static_cast<char>(ch));
  }
  std::string system_prompt = a.get("system", "");
  json messages = json::array();
  if (!system_prompt.empty()) messages.push_back({{"role", "system"}, {"content", system_prompt}});
  const bool show_reasoning = a.has("show-reasoning");
  std::string pending_image_path = a.get("image", "");
  auto make_image_data_uri = [](const std::string& img_path) -> std::string {
    const auto [raw, _img] = vision::load_image_file(img_path);
    static constexpr char kB64[] = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    std::string b64;
    b64.reserve(((raw.size() + 2) / 3) * 4);
    for (size_t i = 0; i < raw.size(); i += 3) {
      const uint32_t v = (uint32_t(raw[i]) << 16) |
                         (i + 1 < raw.size() ? uint32_t(raw[i + 1]) << 8 : 0u) |
                         (i + 2 < raw.size() ? uint32_t(raw[i + 2]) : 0u);
      b64.push_back(kB64[(v >> 18) & 63]);
      b64.push_back(kB64[(v >> 12) & 63]);
      b64.push_back(i + 1 < raw.size() ? kB64[(v >> 6) & 63] : '=');
      b64.push_back(i + 2 < raw.size() ? kB64[v & 63] : '=');
    }
    return "data:image/octet-stream;base64," + b64;
  };
  std::printf("vx chat: %s:%d%s (model %s) - /quit or /exit to leave, /reset to clear, /system <prompt>, /image <path>\n",
              host.c_str(), port, base.c_str(), disp_model.c_str());
  if (!pending_image_path.empty()) {
    std::printf("[attached image for next message: %s]\n", pending_image_path.c_str());
  }
  std::string line;
  for (;;) {
    std::printf("\n> ");
    std::fflush(stdout);
    if (!read_chat_line(line) || line == "/quit" || line == "/exit") break;
    if (line.empty()) continue;
    if (line == "/reset") {
      messages = json::array();
      if (!system_prompt.empty()) messages.push_back({{"role", "system"}, {"content", system_prompt}});
      pending_image_path.clear();
      continue;
    }
    if (line.rfind("/image ", 0) == 0) {
      pending_image_path = line.substr(7);
      std::printf("[attached image for next message: %s]\n", pending_image_path.c_str());
      continue;
    }
    if (line == "/system" || line.rfind("/system ", 0) == 0) {
      system_prompt = line.size() > 8 ? line.substr(8) : "";
      messages = json::array();
      if (!system_prompt.empty()) messages.push_back({{"role", "system"}, {"content", system_prompt}});
      continue;
    }
    if (!pending_image_path.empty()) {
      try {
        const std::string uri = make_image_data_uri(pending_image_path);
        json parts = json::array({
            json{{"type", "image_url"}, {"image_url", {{"url", uri}}}},
            json{{"type", "text"}, {"text", line}},
        });
        messages.push_back({{"role", "user"}, {"content", std::move(parts)}});
        pending_image_path.clear();
      } catch (const std::exception& e) {
        std::printf("\n[image error: %s]\n", e.what());
        pending_image_path.clear();
        continue;
      }
    } else {
      messages.push_back({{"role", "user"}, {"content", line}});
    }
    json body = {{"model", remote_model}, {"messages", messages}, {"stream", true}, {"stream_options", {{"include_usage", true}}}};
    if (a.has("no-think")) body["chat_template_kwargs"] = {{"enable_thinking", false}};
    if (opt_temp.has_value()) body["temperature"] = *opt_temp;
    if (opt_top_p.has_value()) body["top_p"] = *opt_top_p;
    if (opt_top_k.has_value()) body["top_k"] = *opt_top_k;
    if (opt_min_p.has_value()) body["min_p"] = *opt_min_p;
    if (opt_top_nsigma.has_value()) body["top_nsigma"] = *opt_top_nsigma;
    if (opt_xtc_prob.has_value()) body["xtc_probability"] = *opt_xtc_prob;
    if (opt_xtc_thr.has_value()) body["xtc_threshold"] = *opt_xtc_thr;
    if (opt_rep_pen.has_value()) body["repetition_penalty"] = *opt_rep_pen;
    if (opt_dry_mult.has_value()) body["dry_multiplier"] = *opt_dry_mult;
    if (opt_ko_en_penalty.has_value()) {
      if (!opt_ko_en_penalty->enabled) {
        body["vx_ko_en_penalty"] = 0.0;
      } else {
        body["vx_ko_en_penalty"] = static_cast<double>(opt_ko_en_penalty->penalty);
        if (opt_ko_en_penalty->force) body["vx_ko_en_penalty_force"] = true;
      }
    }
    if (chat_no_reuse) body["vx_reuse"] = false;
    if (opt_seed.has_value()) body["seed"] = *opt_seed;
    if (opt_max_tokens.has_value()) body["max_tokens"] = *opt_max_tokens;
    if (chat_no_relax) {
      body["vx_relax"] = 0.0;
    } else {
      if (chat_relax_auto) body["vx_relax"] = "auto";
      else if (opt_relax.has_value()) body["vx_relax"] = *opt_relax;
      if (opt_relax_prose.has_value()) body["vx_relax_prose"] = *opt_relax_prose;
    }
    std::string buf, content, reasoning, stream_err;
    json usage;
    bool in_reasoning = false;
    auto res = cli.Post(base + "/chat/completions", hd, body.dump(), "application/json", [&](const char* d, size_t n) {
      buf.append(d, n);
      size_t p;
      while ((p = buf.find("\n\n")) != std::string::npos) {
        const std::string ev = buf.substr(0, p);
        buf.erase(0, p + 2);
        if (ev.rfind("data: ", 0) != 0) continue;
        const std::string data = ev.substr(6);
        if (data == "[DONE]") return true;
        try {
          const json c = json::parse(data);
          if (c.contains("error")) {
            if (c["error"].is_object()) stream_err = c["error"].value("message", c["error"].dump());
            else if (c["error"].is_string()) stream_err = c["error"].get<std::string>();
            else stream_err = c["error"].dump();
            continue;
          }
          if (c.contains("usage") && !c["usage"].is_null()) usage = c["usage"];
          if (!c.contains("choices") || c["choices"].empty()) continue;
          const json& dl = c["choices"][0]["delta"];
          if (dl.contains("reasoning_content") && dl["reasoning_content"].is_string()) {
            const std::string s = dl["reasoning_content"].get<std::string>();
            reasoning += s;
            if (show_reasoning) {
              if (!in_reasoning) std::printf("\x1b[2m");
              in_reasoning = true;
              std::printf("%s", s.c_str());
            }
          }
          if (dl.contains("content") && dl["content"].is_string()) {
            if (in_reasoning) std::printf("\x1b[0m\n");
            in_reasoning = false;
            const std::string s = dl["content"].get<std::string>();
            content += s;
            std::printf("%s", s.c_str());
          }
          std::fflush(stdout);
        } catch (const std::exception&) {
        }
      }
      return true;
    });
    if (!res) {
      std::printf("[error: %s]\n", httplib::to_string(res.error()).c_str());
      messages.erase(messages.end() - 1);
      continue;
    }
    if (res->status != 200) {
      if (in_reasoning) std::printf("\x1b[0m");
      const std::string& raw_err = !res->body.empty() ? res->body : buf;
      std::string err_msg = raw_err;
      try {
        const json ej = json::parse(raw_err);
        if (ej.contains("error")) {
          if (ej["error"].is_object()) err_msg = ej["error"].value("message", raw_err);
          else if (ej["error"].is_string()) err_msg = ej["error"].get<std::string>();
        }
      } catch (const std::exception&) {
      }
      while (!err_msg.empty() && (err_msg.back() == '\n' || err_msg.back() == '\r')) err_msg.pop_back();
      std::fprintf(stderr, "[HTTP %d] %s\n", res->status, err_msg.empty() ? "request failed" : err_msg.c_str());
      messages.erase(messages.end() - 1);
      continue;
    }
    if (in_reasoning) std::printf("\x1b[0m");
    if (!stream_err.empty()) {
      std::fprintf(stderr, "\n[stream error] %s\n", stream_err.c_str());
      messages.erase(messages.end() - 1);
      continue;
    }
    messages.push_back({{"role", "assistant"}, {"content", content}});
    if (usage.is_object() && usage.contains("vx") && usage["vx"].is_object()) {
      const int cached = (usage.contains("prompt_tokens_details") && usage["prompt_tokens_details"].is_object())
                             ? usage["prompt_tokens_details"].value("cached_tokens", 0)
                             : 0;
      std::printf("\n[%d prompt (%d reused) + %d tokens, TTFT %.0f ms, %.1f tok/s]\n", usage.value("prompt_tokens", 0),
                  cached, usage.value("completion_tokens", 0), usage["vx"].value("ttft_ms", 0.0),
                  usage["vx"].value("decode_tok_s", 0.0));
    }
  }
  return 0;
}

// ---- vx ctl -------------------------------------------------------------------------------------------------------------
int cmd_ctl(const Args& a) {
  if (a.pos.empty()) fail("usage: vx ctl status|sleep|wake|cancel ID [--url http://127.0.0.1:8080/v1] [--api-key K]");
  std::string base;
  const auto [host, port] = split_url(a.get("url", "http://127.0.0.1:8080/v1"), base);
  if (base.empty()) base = "/v1";
  httplib::Client cli(host, port);
  httplib::Headers hd;
  const std::string key = a.get("api-key", std::getenv("VX_API_KEY") ? std::getenv("VX_API_KEY") : "");
  if (!key.empty()) hd.emplace("Authorization", "Bearer " + key);
  const std::string what = a.pos[0];
  httplib::Result res;
  if (what == "status") res = cli.Get(base + "/status", hd);
  else if (what == "sleep" || what == "wake") res = cli.Post(base + "/" + what, hd, "{}", "application/json");
  else if (what == "cancel") {
    if (a.pos.size() < 2) fail("usage: vx ctl cancel <request_id> [--url http://127.0.0.1:8080/v1] [--api-key K]");
    const std::string& raw_id = a.pos[1];
    if (raw_id.empty() || !std::all_of(raw_id.begin(), raw_id.end(), [](unsigned char ch) { return ch >= '0' && ch <= '9'; }))
      fail("vx ctl cancel: request id must be a non-negative integer, got '{}'", raw_id);
    const uint64_t rid = std::stoull(raw_id);
    res = cli.Post(base + "/cancel", hd, json{{"request", rid}}.dump(), "application/json");
  } else if (what == "swap") {
    if (a.pos.size() < 2) fail("usage: vx ctl swap <model.gguf> [--kv MODE] [--drafter PATH] [--lora PATH[:SCALE]] [--model-id ID] [--slots N] [--ctx N] [--url ...]");
    cli.set_read_timeout(600, 0);
    json body = {{"model", a.pos[1]}};
    if (a.has("kv")) body["kv"] = a.get("kv");
    if (a.has("drafter")) body["drafter"] = a.get("drafter");
    if (a.has("lora")) body["lora"] = a.get("lora");
    if (a.has("model-id")) body["model_id"] = a.get("model-id");
    if (a.has("slots")) body["slots"] = a.geti("slots", 8);
    if (a.has("ctx")) body["ctx"] = a.geti("ctx", 8192);
    res = cli.Post(base + "/models/swap", hd, body.dump(), "application/json");
  } else if (what == "lora") {
    if (a.pos.size() == 1) {
      res = cli.Get(base + "/lora", hd);
    } else if (a.pos.size() >= 3) {
      const double sc = std::stod(a.pos[2]);
      res = cli.Post(base + "/lora", hd, json{{"name", a.pos[1]}, {"scale", sc}}.dump(), "application/json");
    } else {
      fail("usage: vx ctl lora [<adapter_name_or_index> <scale>] [--url http://127.0.0.1:8080/v1]");
    }
  }
  else fail("vx ctl: unknown action {}", what);
  if (!res) fail("vx ctl: {}", httplib::to_string(res.error()));
  if (what == "status") {
    try {
      std::printf("%s\n", json::parse(res->body).dump(1).c_str());
    } catch (const std::exception&) {
      std::printf("%s\n", res->body.c_str());
    }
  } else {
    std::printf("%s\n", res->body.c_str());
  }
  return res->status == 200 ? 0 : 1;
}

// ---- vx plan / vx probe -------------------------------------------------------------------------------------------------
int cmd_plan(const Args& a, const GpuHooks* gpu) {
  const kern::Selection sel = parse_selection(a);
  ModelCtx m;
  if (a.pos.empty()) fail("usage: vx plan <model.gguf> [--ctx N] [--slots N] [--kv f16|k32|f32|i8|q4] [--remeasure]");
  m.mf.emplace(gguf::ModelFiles::open(utf8_path(a.pos[0])));
  m.mb.emplace(model::bind_model(*m.mf));
  bool cached = false;
  const probe::Result pr = probe_cached(a, gpu, &cached, resolve_cli_probe_devices(a, gpu));
  NoticeInput ni;
  ni.probe = &pr;
  BackendInfo bi;
  bi.name = "(not loaded: vx plan)";
  uint64_t eff_vram = 0;
  uint64_t tier_vram = 0;
  int n_plan_cards = 0;
  int min_cc_major = 8, min_cc_minor = 0;
  bool have_cc = false;
  std::vector<plan::Card> plan_cards;
  std::vector<int> plan_devs;
  for (const auto& g : pr.gpus) {
    if (g.error.empty()) {
      const uint64_t ev = effective_card_vram_for_plan(g, g.index);
      eff_vram += ev;
      tier_vram += tier_card_vram_for_plan(g, g.index);
      plan_cards.push_back({ev, "GPU " + std::to_string(g.index) + " " + g.name, g.integrated});
      plan_devs.push_back(g.index);
      if (g.cc_major > 0 && (!have_cc || g.cc_major < min_cc_major || (g.cc_major == min_cc_major && g.cc_minor < min_cc_minor))) {
        min_cc_major = g.cc_major;
        min_cc_minor = g.cc_minor;
        have_cc = true;
      }
      ++n_plan_cards;
    }
  }
  int dflt_slots = tier_vram > 0 ? plan::recommended_serve_slots(tier_vram) : 8;
  int dflt_ctx = tier_vram > 0 ? plan::recommended_serve_context(tier_vram) : 8192;
  bi.mode = kern::resolve_mode_string(a.has("mode") ? std::optional<std::string>(a.get("mode")) : std::nullopt, "default");
  std::optional<KvMode> explicit_kv;
  if (a.has("kv")) {
    const std::string kv_str = a.get("kv");
    if (!kv_str.empty() && kv_str != "auto") {
      explicit_kv = parse_kv_mode(kv_str);
      if (!explicit_kv.has_value()) fail("--kv {}: expected f16, k32, f32, k16v8, i8, k8v4, q4, or auto", kv_str);
    }
  }
  const plan::ResolvedCliKv rkv = plan::resolve_cli_kv_policy(sel, explicit_kv, explicit_kv.has_value());
  KvMode km = rkv.mode;
  plan::validate_arch_kv_mode(m.mb->hp.arch_kind, km, "vx plan");
  const int req_slots_hint = a.has("slots") ? a.geti("slots", dflt_slots) : a.geti("requests", dflt_slots);
  const int req_ctx_hint = a.has("ctx") ? a.geti("ctx", dflt_ctx) : a.geti("max-context", dflt_ctx);
  const std::string track_off_s = a.get("track-off", "none");
  const std::string pf_ws_s = a.get("prefill-ws-mb", "");
  const std::string draft_s = a.get("draft", "");
  const std::string drafter_s = a.get("drafter", "");
  const std::string draft_vocab_s = a.get("draft-vocab", "");
  const std::string mtp_res_s = a.get("mtp-resident", "");
  const std::string mtp_rows_s = a.has("mtp-rows") ? a.get("mtp-rows", "") : a.get("rows", "");
  const std::string par_s = a.get("parallel", "");
  const std::string lg_s = a.get("lang-guard", "");
  const std::string lp_s = a.get("lang-profile", "");
  plan::CliVramPlanInputs cli_vp{};
  cli_vp.slots = req_slots_hint;
  cli_vp.ctx = req_ctx_hint;
  cli_vp.cli_kv = explicit_kv;
  cli_vp.cli_kv_was_set = explicit_kv.has_value();
  cli_vp.no_prefill = a.get("no-prefill", "0") != "0";
  cli_vp.track_off = track_off_s;
  if (a.has("prefill-ws-mb")) cli_vp.prefill_ws_mb_opt = pf_ws_s;
  cli_vp.no_drafter = a.has("no-drafter");
  if (a.has("draft")) cli_vp.draft_opt = draft_s;
  cli_vp.has_drafter_opt = a.has("drafter");
  cli_vp.drafter_opt = drafter_s;
  cli_vp.allow_auto_drafter = !a.has("arm");
  cli_vp.has_main_head_opt = a.has("main-head");
  cli_vp.main_head_opt = a.get("main-head", "0") != "0";
  cli_vp.has_draft_vocab_opt = a.has("draft-vocab");
  cli_vp.draft_vocab_opt = draft_vocab_s;
  if (a.has("mtp-resident")) cli_vp.mtp_resident_opt = mtp_res_s;
  if (a.has("mtp-rows") || a.has("rows")) cli_vp.mtp_rows_opt = mtp_rows_s;
  cli_vp.parallel_opt = par_s;
  cli_vp.cc_major = min_cc_major;
  cli_vp.cc_minor = min_cc_minor;
  cli_vp.card_devs = plan_devs;
  cli_vp.prefer_en_vocab = plan::resolve_cli_prefer_en_vocab(
      a.has("lang-guard") ? std::optional<std::string_view>(lg_s) : std::nullopt,
      a.has("lang-profile") ? std::optional<std::string_view>(lp_s) : std::nullopt);
  const auto mvp = plan::evaluate_cli_vram_plan(*m.mf, *m.mb, plan_cards, sel, cli_vp);
  bi.tp_ep =
      plan::resolve_cli_parallel_is_tp_ep(par_s, plan_cards.size()) || (m.mb->hp.is_mistral5() && plan_cards.size() > 1);
  if (m.mb->hp.is_mistral5()) {
    bi.drafter = mvp.mistral5_mtp_active;
    ni.mtp_found = mvp.mistral5_mtp_active;
  }
  bi.dense_rq_savings_bytes = mvp.total_dense_rq_savings;
  if (mvp.active && mvp.plan.max_rung_applied > 0) {
    if (!mvp.kv_explicit && mvp.plan.kv_mode != km) km = mvp.plan.kv_mode;
    ni.backend_notes += "[VRAM-PLAN] " + mvp.plan.summary + "\n";
  }
  bi.kv_mode = km;
  if (km == KvMode::F16) bi.lossy.push_back("kv-fp16");
  else if (km == KvMode::K32V16) bi.lossy.push_back("kv-k32");
  else if (km == KvMode::Int8) bi.lossy.push_back("kv-int8");
  else if (km == KvMode::Q4) bi.lossy.push_back("kv-q4");
  else if (km == KvMode::K16V8) bi.lossy.push_back("kv-k16v8");
  else if (km == KvMode::K8V4) bi.lossy.push_back("kv-k8v4");
  if (mvp.plan.dense_rq != plan::DenseRqAuto::None) {
    bi.lossy.push_back(std::string("dense_rq:") + plan::dense_rq_env_str(mvp.plan.dense_rq));
  }
  if (mvp.plan.head_rq != plan::DenseRqAuto::None) {
    bi.lossy.push_back(std::string("head_rq:") + plan::dense_rq_env_str(mvp.plan.head_rq));
  }
  {
    float notice_rr = 0.f, notice_rp = -1.f;
    resolve_cli_relax_defaults(a, notice_rr, notice_rp);
    if (notice_rr > 0.f || notice_rp > 0.f) bi.lossy.push_back("relax");
    if (sel.mode == kern::Mode::Default && !sel.require_batch_invariance) {
      if (sel.has_opt_in("pf_hi") && !sel.has_disable("pf_hi")) bi.lossy.push_back("pf-hi (opt-in)");
      if (sel.has_opt_in("pf_far") && !sel.has_disable("pf_far") && sel.pf_far_topk != 0)
        bi.lossy.push_back("pf-far (opt-in)");
      if (sel.route_tau > 0.f && !sel.has_disable("route-tau")) bi.lossy.push_back("route-tau (opt-in)");
    }
    const auto env_gdn_fp16_off = []() -> bool {
      if (const char* s = std::getenv("VX_GDN_STATE_FP16"); s && *s) {
        const std::string_view v(s);
        if (v == "0" || v == "off" || v == "false") return true;
      }
      return false;
    }();
    if (sel.mode == kern::Mode::Default && !sel.require_batch_invariance && !env_gdn_fp16_off &&
        has_cli_opt_in(a, "gdn-fp16", "gdn_fp16")) {
      bi.lossy.push_back("gdn-fp16 (opt-in)");
    }
  }
  if (n_plan_cards == 1 && eff_vram > 0 && !a.has("slots") && !a.has("requests") && !a.has("ctx") && !a.has("max-context")) {
    plan::StateConfig kc_pre;
    kc_pre.set_kv(km);
    kc_pre.extra_qsa_layers = (m.mb->hp.is_mistral5() && mvp.mistral5_mtp_active) ? 1 : 0;
    const plan::StateBytes sb_pre = plan::state_bytes(plan::state_shape(*m.mb), kc_pre);
    const uint64_t state_slot_b =
        sb_pre.gdn_per_request + sb_pre.conv_per_request + sb_pre.ple_per_request + sb_pre.ring_per_request;
    const bool no_prefill = !cli_prefill_allowed(a);
    const uint64_t s4_min_b = no_prefill ? 0ULL
                                         : (a.has("prefill-ws-mb")
                                                ? static_cast<uint64_t>(plan::parse_cli_prefill_ws_mb_bytes(pf_ws_s))
                                                : ((mvp.active && mvp.plan.pf_1buf) ? 1'100'000'000ULL : 1'570'000'000ULL));
    const uint64_t rt_fixed_b = plan::is_small_vram_card(tier_vram > 0 ? tier_vram : eff_vram) ? 500'000'000ULL : 1'100'000'000ULL;
    const uint64_t eff_dense_pre =
        m.mb->bytes.dense > bi.dense_rq_savings_bytes ? (m.mb->bytes.dense - bi.dense_rq_savings_bytes) : 0ULL;
    const auto fit = plan::resolve_kv_budget(eff_vram, eff_dense_pre, s4_min_b, rt_fixed_b, 0ULL,
                                             sb_pre.kv_per_token, state_slot_b, dflt_slots, dflt_ctx,
                                             false, false, no_prefill);
    dflt_slots = fit.slots;
    dflt_ctx = fit.ctx;
  }
  bi.max_slots = a.has("slots") ? a.geti("slots", dflt_slots) : a.geti("requests", dflt_slots);
  bi.max_context = a.has("ctx") ? a.geti("ctx", dflt_ctx) : a.geti("max-context", dflt_ctx);
  if (bi.max_slots < 1 || bi.max_slots > 4096) fail("--slots {}: expected in [1, 4096]", bi.max_slots);
  if (bi.max_context < 2) fail("--ctx {}: expected >= 2", bi.max_context);
  ni.plan_in = plan_inputs(m, &pr, a, &bi);
  ni.backend = &bi;
  const plan::StateBytes sb = notice_state_bytes(
      *m.mb, km, ni.plan_in.ctx, mvp.mistral5_mtp_active, ni.plan_in.tp_ep, ni.plan_in.cards.size());
  uint64_t vram = 0;
  for (const auto& c : ni.plan_in.cards) vram += c.vram;
  if (vram > ni.plan_in.dense) ni.max_requests = sb.max_requests((vram - ni.plan_in.dense) / 2);
  const Notice n = startup_notice(ni);
  std::printf("%s  probe     %s (%.2f s, fingerprint %s)\n", n.text.c_str(), cached ? "from cache" : "measured", pr.seconds, pr.fingerprint.c_str());
  return n.refuse ? 2 : 0;
}

int cmd_probe(const Args& a, const GpuHooks* gpu) {
  bool cached = false;
  const probe::Result r = probe_cached(a, gpu, &cached, resolve_cli_probe_devices(a, gpu));
  probe::print(r);
  std::printf("probe %s in %.2f s (fingerprint %s, cache %s)\n", cached ? "loaded from cache" : "measured", r.seconds, r.fingerprint.c_str(),
              probe::default_cache_path(r.fingerprint).string().c_str());
  const DriverVerdict d = detect_driver(&r);
  std::printf("%s\n", d.message.c_str());
  return 0;
}

// ---- vx bench (in process, through the scheduler) ------------------------------------------------------------------------
struct BenchSink final : Sink {
  std::mutex mu;
  std::condition_variable cv;
  std::vector<int32_t> toks;
  std::vector<double> t_tok;  // ms since submit, per delivered token batch
  std::chrono::steady_clock::time_point t0 = std::chrono::steady_clock::now();
  bool done = false;
  Finish fin = Finish::None;
  Usage u;
  std::string err;
  int cancel_after = -1;
  std::atomic<bool> cancel{false};
  bool on_tokens(const int32_t* t, size_t n) override {
    std::lock_guard lk(mu);
    toks.insert(toks.end(), t, t + n);
    t_tok.push_back(std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count());
    if (cancel_after >= 0 && static_cast<int>(toks.size()) >= cancel_after) cancel = true;
    return true;
  }
  void on_done(Finish f, const Usage& us, const std::string& e) override {
    std::lock_guard lk(mu);
    fin = f;
    u = us;
    err = e;
    done = true;
    cv.notify_all();
  }
  bool cancelled() const override { return cancel; }
  bool supports_async_delivery() const override { return cancel_after < 0; }
  void wait() {
    std::unique_lock lk(mu);
    cv.wait(lk, [&] { return done; });
  }
};

struct BenchItem {
  std::string id, kind;
  std::vector<int32_t> prompt;
  std::shared_ptr<const spec::Grammar> grammar;
  double temp = -1.0;
};

std::vector<BenchItem> load_set(const Args& a, const ModelCtx& m) {
  std::vector<BenchItem> out;
  const fs::path f = utf8_path(a.get("set"));
  json j;
  if (f.empty()) {
    if (a.get("backend", "") == "mock") {
      j = json::array({
          {{"id", "p1"}, {"kind", "en"}, {"p", "Explain three-tier offloading in one sentence."}},
          {{"id", "p2"}, {"kind", "code"}, {"p", "Write a binary search function in C++."}},
      });
    } else {
      fail("vx bench needs --set FILE (JSON manifest with token \"file\" entries, or a JSON list of {{id, kind, p}})");
    }
  } else {
    std::ifstream in(f);
    if (!in) fail("{}: cannot open benchmark set", path_to_utf8(f));
    j = json::parse(in);
  }
  const json& items = j.is_object() && j.contains("items") ? j["items"] : j;
  for (const auto& it : items) {
    BenchItem b;
    b.id = it.value("id", std::to_string(out.size()));
    b.kind = it.value("kind", "");
    if (it.contains("temperature") && it["temperature"].is_number()) b.temp = it["temperature"].get<double>();
    if (it.contains("file")) {
      const fs::path tf_path = f.parent_path() / utf8_path(it["file"].get<std::string>());
      std::ifstream tf(tf_path);
      if (!tf) fail("vx bench: cannot open prompt file '{}'", path_to_utf8(tf_path));
      std::string s((std::istreambuf_iterator<char>(tf)), std::istreambuf_iterator<char>());
      for (size_t p = 0; p < s.size();) {
        while (p < s.size() && (s[p] == ',' || s[p] == ' ' || s[p] == '\n' || s[p] == '\r')) ++p;
        if (p >= s.size()) break;
        size_t q = p;
        while (q < s.size() && s[q] != ',' && s[q] != ' ' && s[q] != '\n' && s[q] != '\r') ++q;
        const std::string tok = s.substr(p, q - p);
        size_t end_pos = 0;
        long long tv = 0;
        try {
          tv = std::stoll(tok, &end_pos);
        } catch (const std::exception&) {
          fail("vx bench: invalid token id '{}' in '{}'", tok, path_to_utf8(tf_path));
        }
        if (end_pos != tok.size() || tv < std::numeric_limits<int32_t>::min() || tv > std::numeric_limits<int32_t>::max()) {
          fail("vx bench: token id '{}' out of int32 range in '{}'", tok, path_to_utf8(tf_path));
        }
        b.prompt.push_back(static_cast<int32_t>(tv));
        p = q;
      }
    } else {
      const std::string p = (it.contains("p") && it["p"].is_string()) ? it["p"].get<std::string>() : it.value("prompt", "");
      if (m.tmpl && !a.has("raw")) {
        json kw = json::object();
        if (!a.has("think")) kw["enable_thinking"] = false;
        const std::string text = m.tmpl->render(json::array({json{{"role", "user"}, {"content", p}}}), json(nullptr), true, kw);
        b.prompt = m.tok->encode(text, true);
      } else {
        b.prompt = m.tok->encode(p, true);
      }
      const auto& vd = m.tok->data();
      const int32_t max_v = (m.mb && m.mb->hp.effective_vocab() > 0)
                                ? std::min<int32_t>(m.tok->n_vocab(), m.mb->hp.effective_vocab())
                                : m.tok->n_vocab();
      if (vd.add_bos && vd.bos >= 0 && vd.bos < max_v && !b.prompt.empty() && b.prompt.front() != vd.bos) {
        b.prompt.insert(b.prompt.begin(), vd.bos);
      }
    }
    if (m.trie && (it.contains("json_schema") || it.contains("grammar") || it.value("json_object", false))) {
      GrammarSpec gs;
      if (it.contains("json_schema")) {
        gs.gbnf = json_schema_to_gbnf(it["json_schema"].is_string() ? it["json_schema"].get<std::string>() : it["json_schema"].dump());
      } else if (it.contains("grammar") && it["grammar"].is_string()) {
        gs.gbnf = it["grammar"].get<std::string>();
      } else {
        gs.gbnf = json_object_gbnf();
      }
      gs.end_tokens = end_tokens(*m.tok);
      b.grammar = make_grammar(gs, m.trie);
    }
    out.push_back(std::move(b));
  }
  if (out.empty()) fail("{}: no items", path_to_utf8(f));
  return out;
}

struct RunOut {
  std::vector<std::vector<int32_t>> toks;
  std::vector<Usage> usage;
  std::vector<Finish> fin;
  double wall_ms = 0;
};

RunOut run_batch(Scheduler& s, const std::vector<BenchItem>& items, const std::vector<size_t>& pick, const Args& a, int cancel_idx = -1,
                 int cancel_after = -1, bool reuse = false, std::shared_ptr<const spec::ProseTable> prose_tab = nullptr) {
  RunOut o;
  std::vector<std::shared_ptr<BenchSink>> sinks;
  const auto t0 = std::chrono::steady_clock::now();
  for (size_t k = 0; k < pick.size(); ++k) {
    GenRequest g;
    g.prompt = items[pick[k]].prompt;
    g.sampler.grammar = items[pick[k]].grammar;
    g.max_tokens = a.geti("max-tokens", 128);
    g.sampler.temperature = static_cast<float>(items[pick[k]].temp >= 0.0 ? items[pick[k]].temp : a.getd("temperature", 0.0));
    g.sampler.top_p = static_cast<float>(a.getd("top-p", 1.0));
    g.sampler.top_k = a.geti("top-k", 0);
    float cli_rr = 0.f, cli_rp = -1.f;
    bool cli_rd = false;
    resolve_cli_relax_defaults(a, cli_rr, cli_rp, &cli_rd);
    if (g.sampler.greedy() && !g.sampler.grammar && g.sampler.repeat_penalty == 1.f && (cli_rr > 0.f || cli_rp > 0.f)) {
      g.sampler.relax_r = cli_rr;
      if (cli_rp >= 0.f && prose_tab) {
        g.sampler.relax_r_prose = cli_rp;
        g.sampler.prose = prose_tab;
        g.sampler.relax_domain = cli_rd;
      } else {
        g.sampler.relax_r_prose = cli_rr;
        if (prose_tab) {
          g.sampler.prose = prose_tab;
          g.sampler.relax_domain = cli_rd;
        }
      }
    }
    g.seed = static_cast<uint64_t>(a.geti64("seed", 1)) + 1000003ull * pick[k];  // the item's seed: the same alone and together
    g.sampler.seed = g.seed;
    g.reuse = reuse;
    auto sk = std::make_shared<BenchSink>();
    if (static_cast<int>(k) == cancel_idx) sk->cancel_after = cancel_after;
    g.sink = sk;
    sinks.push_back(sk);
    s.submit(std::move(g));
  }
  for (auto& sk : sinks) sk->wait();
  o.wall_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
  for (size_t k = 0; k < sinks.size(); ++k) {
    const auto& sk = sinks[k];
    if (sk->fin == Finish::Error) fail("bench item {} failed: {}", items[pick[k]].id, sk->err);
    o.toks.push_back(sk->toks);
    o.usage.push_back(sk->u);
    o.fin.push_back(sk->fin);
  }
  return o;
}

int cmd_bench(const Args& a, const GpuHooks* gpu) {
  const kern::Selection sel = parse_selection(a);
  kern::validate_lossy_env_gates(sel, cli_prefill_allowed(a));
  float cli_rep_rr = 0.f, cli_rep_rp = -1.f;
  bool cli_rep_rd = false;
  resolve_cli_relax_defaults(a, cli_rep_rr, cli_rep_rp, &cli_rep_rd);
  std::vector<int> parsed_ns;
  {
    const std::string raw_ns = a.get("n", a.get("concurrency", "1,2,4,8"));
    std::stringstream ss(raw_ns);
    std::string x;
    while (std::getline(ss, x, ',')) {
      size_t b = 0, e = x.size();
      while (b < e && std::isspace(static_cast<unsigned char>(x[b]))) ++b;
      while (e > b && std::isspace(static_cast<unsigned char>(x[e - 1]))) --e;
      const std::string xt = x.substr(b, e - b);
      size_t end_pos = 0;
      int n_val = 0;
      try {
        n_val = std::stoi(xt, &end_pos);
      } catch (const std::exception&) {
        fail("vx bench: invalid --n value '{}'", xt);
      }
      if (end_pos != xt.size() || n_val < 1) fail("vx bench: --n values must be integers >= 1, got '{}'", xt);
      parsed_ns.push_back(n_val);
    }
    if (parsed_ns.empty()) fail("vx bench: --n must contain at least one integer >= 1, got '{}'", raw_ns);
  }
  const int n_reps = a.geti("reps", 1);
  if (n_reps < 1) fail("vx bench: --reps must be >= 1, got {}", n_reps);
  const int turns_items = a.geti("turns-items", 4);
  if (turns_items < 1) fail("vx bench: --turns-items must be >= 1, got {}", turns_items);
  const int bench_max_tokens = a.geti("max-tokens", 128);
  if (bench_max_tokens < 1) fail("vx bench: --max-tokens must be >= 1, got {}", bench_max_tokens);
  (void)a.geti("item-idx", -1);
  (void)a.geti64("seed", 1);
  const double bench_temp = a.getd("temperature", 0.0);
  const double bench_top_p = a.getd("top-p", 1.0);
  const int bench_top_k = a.geti("top-k", 0);
  if (bench_temp < 0.0 || bench_temp > 1e6) fail("vx bench: --temperature must be in [0, 1e6], got {}", bench_temp);
  if (bench_top_p < 0.0 || bench_top_p > 1.0) fail("vx bench: --top-p must be in [0, 1], got {}", bench_top_p);
  if (bench_top_k < -1) fail("vx bench: --top-k must be >= -1, got {}", bench_top_k);
  if (a.has("cancel-after")) {
    const int ca = a.geti("cancel-after", 8);
    if (ca < 0) fail("vx bench: --cancel-after must be >= 0, got {}", ca);
  }
  if (a.has("turns")) {
    const int tr = a.geti("turns", 2);
    if (tr < 0) fail("vx bench: --turns must be >= 0, got {}", tr);
  }
  if (a.has("each-item") && a.has("check-invariance")) {
    fail("vx bench: --check-invariance cannot be combined with --each-item");
  }
  ModelCtx m;
  const bool want_gpu = a.get("backend", gpu && gpu->make_backend ? "gpu" : "mock") == "gpu";
  load_model(a, m, want_gpu);
  const int init_par = parsed_ns.front();
  std::string notes;
  int total_cards = 0;
  auto backends = make_backends(a, m, gpu, notes, init_par, &total_cards);
  std::shared_ptr<const spec::ProseTable> prose_tab;
  if (m.mf && (a.has("relax-prose") || cli_rep_rr > 0.f || cli_rep_rp > 0.f)) prose_tab = spec::ProseTable::from_model(*m.mf);
  const double rep_relax_r = (a.getd("temperature", 0.0) <= 0.0) ? static_cast<double>(cli_rep_rr) : 0.0;
  const double rep_relax_rp =
      (a.getd("temperature", 0.0) <= 0.0 && (cli_rep_rr > 0.f || cli_rep_rp > 0.f) && prose_tab && cli_rep_rp >= 0.f)
          ? static_cast<double>(cli_rep_rp)
          : -1.0;
  const bool rep_relax_domain = (a.getd("temperature", 0.0) <= 0.0) && cli_rep_rd && prose_tab && (cli_rep_rr > 0.f || cli_rep_rp > 0.f);
  if (!notes.empty() && notes.back() != '\n') notes.push_back('\n');
  std::printf("backend: %s%s (%s)\n%ssampler: temperature=%.2f relax_r=%.2f%s%s\n",
              backends[0]->info().name.c_str(),
              backends.size() > 1 ? std::format(" [x{} replicas]", backends.size()).c_str() : "",
              backends[0]->info().mode.c_str(), notes.c_str(), a.getd("temperature", 0.0), rep_relax_r,
              rep_relax_rp >= 0.0 ? std::format(" relax_r_prose={:.2f}", rep_relax_rp).c_str() : "",
              rep_relax_domain ? " relax_domain=auto" : "");
  if (backends[0]->info().drafter && a.get("reproducible", "0") == "0") {
    const char* s_mm = std::getenv("VX_SCHED_MULTI_MODE");
    const int mm = (s_mm && *s_mm) ? std::atoi(s_mm) : -1;
    const char* s_ms = std::getenv("VX_SERVE_MULTI_SPEC");
    const bool ms = (s_ms && *s_ms && std::atoi(s_ms) != 0);
    if (mm != 0) {
      const bool ms_off = (s_ms && *s_ms && std::atoi(s_ms) == 0);
      const bool full_vram = backends[0]->info().tp_ep || (backends[0]->info().expert_residency >= 0.95 && !ms_off);
      if (full_vram) {
        std::printf("spec policy: full-VRAM batch-MTP (m=2..4 -> fair<=4, m>=5 -> fair<=2; VX_SCHED_MULTI_MODE=0 disables)\n");
      } else {
        std::printf("spec policy: active decoders >=3 cap draft depth (3..4 -> <=1, >=5 or residency<0.45 -> %s; VX_SCHED_MULTI_MODE=0 disables)\n",
                    ms ? "<=1 up to 8" : "0");
      }
    }
  }
  auto sched = std::make_unique<Scheduler>(*backends[0], sched_config(a, *backends[0], &m));
  for (size_t r = 1; r < backends.size(); ++r) sched->add_replica(*backends[r]);
  auto split_by = [](const std::string& s, char d) {
    std::vector<std::string> r;
    size_t p = 0;
    while (p <= s.size()) {
      const size_t q = s.find(d, p);
      if (q == std::string::npos) { r.push_back(s.substr(p)); break; }
      r.push_back(s.substr(p, q - p));
      p = q + 1;
    }
    return r;
  };
  std::vector<std::string> set_specs = a.has("set") ? split_by(a.get("set"), ';') : std::vector<std::string>{""};
  std::vector<std::string> out_specs = a.has("out") ? split_by(a.get("out"), ';') : std::vector<std::string>{};
  if (!out_specs.empty() && out_specs.size() != set_specs.size())
    fail("vx bench: --out has {} entries but --set has {} entries", out_specs.size(), set_specs.size());
  if (!out_specs.empty()) {
    auto norm_p = [](const std::string& raw) -> std::string {
      if (raw.empty()) return {};
      std::error_code ec;
      fs::path ap = fs::absolute(utf8_path(raw), ec);
      if (ec) ap = utf8_path(raw);
      ec.clear();
      const fs::path wp = fs::weakly_canonical(ap, ec);
      return path_to_utf8(ec ? ap.lexically_normal() : wp);
    };
    std::set<std::string> seen_outs;
    std::set<std::string> seen_sets;
    for (const auto& sp_raw : set_specs) {
      std::string sp = sp_raw;
      std::error_code ec;
      if (!sp.empty() && !fs::exists(utf8_path(sp), ec)) {
        const size_t at_pos = sp.rfind('@');
        if (at_pos != std::string::npos) {
          const std::string n_part = sp.substr(at_pos + 1);
          if (!n_part.empty() &&
              std::all_of(n_part.begin(), n_part.end(), [](unsigned char c) { return (c >= '0' && c <= '9') || c == ','; })) {
            sp = sp.substr(0, at_pos);
          }
        }
      }
      if (!sp.empty()) seen_sets.insert(norm_p(sp));
    }
    for (const auto& op_raw : out_specs) {
      if (op_raw.empty()) fail("vx bench: empty --out path segment");
      const std::string np = norm_p(op_raw);
      if (!seen_outs.insert(np).second) fail("vx bench: duplicate --out path '{}'", op_raw);
      if (seen_sets.count(np)) fail("vx bench: --out path '{}' collides with --set input file", op_raw);
    }
  }
  int total_mismatches = 0;
  for (size_t set_idx = 0; set_idx < set_specs.size(); ++set_idx) {
  SchedStats st_base = sched->stats();
  SchedStats st_acc{};
  auto accum_sched_delta = [](SchedStats& dst, const SchedStats& cur, const SchedStats& base) {
    auto sub = [](uint64_t c, uint64_t b) -> uint64_t { return c >= b ? (c - b) : 0ULL; };
    dst.windows += sub(cur.windows, base.windows);
    dst.decode_rows += sub(cur.decode_rows, base.decode_rows);
    dst.prefill_tokens += sub(cur.prefill_tokens, base.prefill_tokens);
    dst.reuse_hits += sub(cur.reuse_hits, base.reuse_hits);
    dst.est_window_us = cur.est_window_us;
    dst.est_prefill_us_per_token = cur.est_prefill_us_per_token;
    dst.lane_windows[0] += sub(cur.lane_windows[0], base.lane_windows[0]);
    dst.lane_windows[1] += sub(cur.lane_windows[1], base.lane_windows[1]);
    for (int sm = 0; sm < 4; ++sm) {
      if (cur.stagger_mode[sm] >= 0) dst.stagger_mode[sm] = cur.stagger_mode[sm];
    }
  };
  Args a_set = a;
  std::vector<int> cur_parsed_ns = parsed_ns;
  bool cur_has_n = a.has("n") || a.has("concurrency");
  {
    std::string sp = set_specs[set_idx];
    std::error_code fs_ec;
    const bool path_exists_as_is = !sp.empty() && std::filesystem::exists(utf8_path(sp), fs_ec);
    const size_t at_pos = path_exists_as_is ? std::string::npos : sp.rfind('@');
    if (at_pos != std::string::npos) {
      const std::string n_part = sp.substr(at_pos + 1);
      const bool looks_like_n_list =
          !n_part.empty() &&
          std::all_of(n_part.begin(), n_part.end(), [](unsigned char c) { return (c >= '0' && c <= '9') || c == ','; });
      if (looks_like_n_list) {
        sp = sp.substr(0, at_pos);
        cur_parsed_ns.clear();
        for (const auto& ns_s : split_by(n_part, ',')) {
          if (!ns_s.empty()) {
            const int nv = parse_strict_int(ns_s, "--set@n");
            if (nv < 1) fail("vx bench: --set@n values must be >= 1, got {}", nv);
            cur_parsed_ns.push_back(nv);
          }
        }
        if (cur_parsed_ns.empty()) fail("vx bench: --set@n must specify at least one integer >= 1");
        cur_has_n = true;
      }
    }
    a_set.opt["set"] = sp;
    if (set_specs.size() > 1) std::printf("\n=== [Set %zu/%zu] %s ===\n", set_idx + 1, set_specs.size(), sp.c_str());
  }
  const auto items = load_set(a_set, m);
  std::vector<int> ns;
  for (int n_val : cur_parsed_ns) {
    if (!cur_has_n && backends[0]->info().max_slots > 0 && n_val > backends[0]->info().max_slots) continue;
    ns.push_back(n_val);
  }
  if (ns.empty()) ns.push_back(std::max(1, backends[0]->info().max_slots));
  json report = {{"backend", backends[0]->info().name}, {"mode", backends[0]->info().mode}, {"set", a_set.get("set", "")}, {"max_tokens", a.geti("max-tokens", 128)},
                 {"temperature", a.getd("temperature", 0.0)}, {"relax_r", rep_relax_r}, {"relax_r_prose", rep_relax_rp},
                 {"relax_domain", rep_relax_domain}, {"runs", json::array()}};
  // alone: every item by itself (the invariance reference)
  std::map<size_t, std::vector<int32_t>> alone;
  const int maxn = *std::max_element(ns.begin(), ns.end());
  const int alone_n = a.has("cancel-after") ? std::max(2, maxn) : maxn;
  const bool inv = a.has("check-invariance");
  const int item_idx = a.geti("item-idx", -1);
  if (inv) {
    for (size_t i = 0; i < static_cast<size_t>(alone_n); ++i) {
      const size_t it = (item_idx >= 0 ? static_cast<size_t>(item_idx) : i) % items.size();
      const RunOut r = run_batch(*sched, items, {it}, a, -1, -1, false, prose_tab);
      alone[i] = r.toks[0];
    }
  }
  int mismatches = 0;
  uint64_t inv_comparisons = 0;
  if (a.has("each-item")) {
    report["items_summary"] = json::array();
    for (size_t it_i = 0; it_i < items.size(); ++it_i) {
      std::vector<double> rep_steady, rep_ttft;
      uint64_t meas_tok = 0, meas_win = 0;
      const double eff_t = items[it_i].temp >= 0.0 ? items[it_i].temp : a.getd("temperature", 0.0);
      for (int rep = 0; rep < n_reps; ++rep) {
        const uint64_t w0 = sched->stats().windows;
        const RunOut r = run_batch(*sched, items, {it_i}, a, -1, -1, false, prose_tab);
        const uint64_t w1 = sched->stats().windows;
        const uint64_t dw = (w1 > w0) ? (w1 - w0) : 0;
        const Usage& u = r.usage[0];
        const double gen_s = (u.total_ms - u.ttft_ms) / 1000.0;
        const double tps = u.completion > 1 && gen_s > 0 ? (u.completion - 1) / gen_s : 0;
        if (n_reps == 1 || rep > 0) {
          rep_steady.push_back(tps);
          rep_ttft.push_back(u.ttft_ms);
          meas_tok += u.completion > 1 ? static_cast<uint64_t>(u.completion - 1) : 0;
          meas_win += dw;
        }
        json run_j = {{"item", items[it_i].id}, {"kind", items[it_i].kind}, {"temperature", eff_t},
                      {"n", 1}, {"rep", rep}, {"tokens", u.completion}, {"windows", dw},
                      {"wall_s", r.wall_ms / 1000.0}, {"steady_sum_tok_s", tps}, {"ttft_ms_mean", u.ttft_ms}};
        if (rep == n_reps - 1) {
          run_j["sample_token_ids"] = r.toks[0];
          if (m.tok) run_j["sample_text"] = m.tok->decode(r.toks[0]);
        }
        if (const char* save = std::getenv("VX_BENCH_TOKEN_IDS"); save && *save == '1') {
          run_j["token_ids"] = r.toks.at(0);
        }
        report["runs"].push_back(std::move(run_j));
      }
      auto svals = rep_steady;
      std::sort(svals.begin(), svals.end());
      const double pk_st = svals.empty() ? 0.0 : svals.back();
      const double md_st = svals.empty() ? 0.0 : svals[svals.size() / 2];
      const double min_ttft = rep_ttft.empty() ? 0.0 : *std::min_element(rep_ttft.begin(), rep_ttft.end());
      const double etau = meas_win > 0 ? static_cast<double>(meas_tok) / static_cast<double>(meas_win) : 0.0;
      std::printf("ITEM [%s] T=%.1f GOLD (best-of-%zu, excl. warmup): peak %.2f tok/s (med %.2f), E[tau]=%.2f (%llu/%llu), min TTFT %.0f ms\n",
                  items[it_i].id.c_str(), eff_t, rep_steady.size(), pk_st, md_st, etau,
                  static_cast<unsigned long long>(meas_tok), static_cast<unsigned long long>(meas_win), min_ttft);
      std::fflush(stdout);
      report["items_summary"].push_back({{"item", items[it_i].id}, {"kind", items[it_i].kind}, {"temperature", eff_t},
                                         {"measured_reps", rep_steady.size()}, {"peak_steady_tok_s", pk_st},
                                         {"median_steady_tok_s", md_st}, {"mean_accept_len", etau},
                                         {"measured_tokens", meas_tok}, {"measured_windows", meas_win},
                                         {"min_ttft_ms", min_ttft}});
    }
  } else for (int n : ns) {
    if (a.get("replicas", "1") == "auto" && total_cards >= 2) {
      const int want_rep = resolve_replica_plan(a, m, gpu, n).n_rep;
      if (want_rep != static_cast<int>(backends.size())) {
        accum_sched_delta(st_acc, sched->stats(), st_base);
        sched->stop();
        sched.reset();
        backends.clear();
        backends = make_backends(a, m, gpu, notes, n, &total_cards);
        std::printf("replicas=auto (N=%d): switching to %zu replica(s) — backend: %s%s (%s)\n%s\n",
                    n, backends.size(), backends[0]->info().name.c_str(),
                    backends.size() > 1 ? std::format(" [x{} replicas]", backends.size()).c_str() : "",
                    backends[0]->info().mode.c_str(), notes.c_str());
        sched = std::make_unique<Scheduler>(*backends[0], sched_config(a, *backends[0], &m));
        for (size_t r = 1; r < backends.size(); ++r) sched->add_replica(*backends[r]);
        st_base = sched->stats();
      }
    }
    std::vector<double> rep_steady, rep_overlap, rep_ttft;
    uint64_t meas_tok = 0, meas_win = 0;
    for (int rep = 0; rep < n_reps; ++rep) {
      std::vector<size_t> pick;
      for (int i = 0; i < n; ++i)
        pick.push_back((item_idx >= 0 ? static_cast<size_t>(item_idx) : static_cast<size_t>(i)) % items.size());
      const uint64_t w0 = sched->stats().windows;
      const RunOut r = run_batch(*sched, items, pick, a, -1, -1, false, prose_tab);
      const uint64_t w1 = sched->stats().windows;
      const uint64_t dw = (w1 > w0) ? (w1 - w0) : 0;
      uint64_t total = 0, dec_tokens = 0;
      double ttft = 0, max_ttft = 0, max_total = 0, dec = 0;
      std::vector<double> dec_rates;
      json reqs = json::array();
      for (size_t k = 0; k < pick.size(); ++k) {
        const Usage& u = r.usage[k];
        total += static_cast<uint64_t>(u.completion);
        if (u.completion > 1) dec_tokens += static_cast<uint64_t>(u.completion - 1);
        ttft += u.ttft_ms;
        max_ttft = std::max(max_ttft, u.ttft_ms);
        max_total = std::max(max_total, u.total_ms);
        const double gen_s = (u.total_ms - u.ttft_ms) / 1000.0;
        const double tps = u.completion > 1 && gen_s > 0 ? (u.completion - 1) / gen_s : 0;
        dec += tps;
        dec_rates.push_back(tps);
        bool same = true;
        if (inv) {
          ++inv_comparisons;
          same = r.toks[k] == alone[k];
          if (!same) ++mismatches;
        }
        json rq = {{"item", items[pick[k]].id}, {"kind", items[pick[k]].kind}, {"prompt", u.prompt}, {"completion", u.completion},
                   {"ttft_ms", u.ttft_ms}, {"decode_tok_s", tps}, {"finish", finish_name(r.fin[k])},
                   {"same_as_alone", inv ? json(same) : json(nullptr)}};
        if (rep == n_reps - 1 && k < 2) {
          rq["sample_token_ids"] = r.toks[k];
          if (m.tok) rq["sample_text"] = m.tok->decode(r.toks[k]);
        }
        reqs.push_back(std::move(rq));
      }
      // All N short requests start decoding together only after the last prefill finishes at max_ttft (sched.cpp:626 pending_short_pf).
      const double overlap_dec_s = (max_total - max_ttft) / 1000.0;
      const double overlap_dec_tok_s = (dec_tokens > 0 && overlap_dec_s > 0) ? static_cast<double>(dec_tokens) / overlap_dec_s : 0.0;
      const double agg = total / (r.wall_ms / 1000.0);
      if (n_reps == 1 || rep > 0) {
        rep_steady.push_back(dec);
        rep_overlap.push_back(overlap_dec_tok_s);
        rep_ttft.push_back(ttft / n);
        meas_tok += dec_tokens;
        meas_win += dw;
      }
      std::printf("N=%d rep %d: steady-sum %.2f tok/s (per-req %.2f), overlap-dec %.2f tok/s (over %.2f s), total(incl.TTFT) %.2f tok/s, win %llu, TTFT mean %.0f ms%s\n",
                  n, rep, dec, dec / n, overlap_dec_tok_s, overlap_dec_s, agg, static_cast<unsigned long long>(dw), ttft / n,
                  inv ? std::format(", same as alone {}/{}", n - static_cast<int>(std::count_if(reqs.begin(), reqs.end(), [](const json& q) { return !q["same_as_alone"].get<bool>(); })), n).c_str() : "");
      report["runs"].push_back({{"n", n}, {"rep", rep}, {"tokens", total}, {"windows", dw}, {"wall_s", r.wall_ms / 1000.0},
                                {"steady_sum_tok_s", dec}, {"steady_per_request_tok_s", dec / n},
                                {"concurrent_decode_tok_s", overlap_dec_tok_s}, {"concurrent_decode_s", overlap_dec_s},
                                {"concurrent_per_request_tok_s", overlap_dec_tok_s / n},
                                {"total_tok_s", agg}, {"per_request_tok_s", dec / n}, {"total_per_request_tok_s", agg / n},
                                {"ttft_ms_mean", ttft / n}, {"requests", reqs}});
    }
    if (n_reps >= 2 && !rep_steady.empty()) {
      auto med = [](std::vector<double> v) {
        std::sort(v.begin(), v.end());
        return v[v.size() / 2];
      };
      const double pk_st = *std::max_element(rep_steady.begin(), rep_steady.end());
      const double md_st = med(rep_steady);
      const double pk_ov = *std::max_element(rep_overlap.begin(), rep_overlap.end());
      const double md_ov = med(rep_overlap);
      const double min_ttft = *std::min_element(rep_ttft.begin(), rep_ttft.end());
      const double tok_per_win = meas_win > 0 ? static_cast<double>(meas_tok) / static_cast<double>(meas_win) : 0.0;
      std::printf("N=%d GOLD (best-of-%zu, excl. warmup): peak steady %.2f tok/s (med %.2f, per-req %.2f), peak overlap-dec %.2f tok/s (med %.2f), tok/win=%.2f (%llu/%llu), min TTFT %.0f ms\n",
                  n, rep_steady.size(), pk_st, md_st, pk_st / n, pk_ov, md_ov, tok_per_win,
                  static_cast<unsigned long long>(meas_tok), static_cast<unsigned long long>(meas_win), min_ttft);
      report["summary"].push_back({{"n", n}, {"measured_reps", rep_steady.size()},
                                   {"peak_steady_tok_s", pk_st}, {"median_steady_tok_s", md_st},
                                   {"peak_overlap_dec_tok_s", pk_ov}, {"median_overlap_dec_tok_s", md_ov},
                                   {"tok_per_window", tok_per_win}, {"measured_tokens", meas_tok},
                                   {"measured_windows", meas_win}, {"min_ttft_ms", min_ttft}});
    }
  }
  if (a.has("cancel-after")) {  // cancel the first of N requests after K tokens: the others must match their alone runs
    const int n = std::max(2, maxn);
    std::vector<size_t> pick;
    for (int i = 0; i < n; ++i)
      pick.push_back((item_idx >= 0 ? static_cast<size_t>(item_idx) : static_cast<size_t>(i)) % items.size());
    const RunOut r = run_batch(*sched, items, pick, a, 0, a.geti("cancel-after", 8), false, prose_tab);
    int same = 0;
    for (size_t k = 1; k < pick.size(); ++k) {
      if (inv) ++inv_comparisons;
      same += !inv || r.toks[k] == alone[k];
    }
    if (inv) mismatches += (n - 1) - same;
    const SchedStats st = sched->stats();
    std::printf("cancel: request 0 stopped after %zu tokens (%s), others same as alone %d/%d, scheduler active %d, cancelled %llu\n",
                r.toks[0].size(), finish_name(r.fin[0]), same, n - 1, st.active, static_cast<unsigned long long>(st.cancelled));
    report["cancel"] = {{"tokens_before_cancel", r.toks[0].size()}, {"finish", finish_name(r.fin[0])}, {"others_same", same}, {"others", n - 1}};
  }
  const int n_turns = a.has("turns") ? a.geti("turns", 2) : 0;
  if (n_turns >= 2) {  // conversation reuse: turn t = previous prompt + reply + follow-up, with and without reuse
    const bool is_mistral = (m.mb && m.mb->hp.is_mistral5()) ||
                            (m.tok->find("[INST]") >= 0 && m.tok->find("<|im_start|>") < 0);
    const auto fu = m.tok->encode(
        is_mistral ? "</s>[INST]Go on, in two more sentences.[/INST]"
                   : "<|im_end|>\n<|im_start|>user\nGo on, in two more sentences.<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n",
        true);
    json turns = json::array();
    for (size_t i = 0; i < std::min<size_t>(items.size(), static_cast<size_t>(turns_items)); ++i) {
      BenchItem conv = items[i];
      RunOut prev = run_batch(*sched, items, {i}, a, -1, -1, true, prose_tab);  // leaves a turn snapshot and a parked slot
      for (int turn = 2; turn <= n_turns; ++turn) {
        const std::vector<int32_t>& reply = prev.toks[0];
        conv.prompt.insert(conv.prompt.end(), reply.begin(), reply.end());
        conv.prompt.insert(conv.prompt.end(), fu.begin(), fu.end());
        const std::vector<BenchItem> one{conv};
        const RunOut cold = run_batch(*sched, one, {0}, a, -1, -1, false, prose_tab);
        const RunOut warm = run_batch(*sched, one, {0}, a, -1, -1, true, prose_tab);
        const bool same = cold.toks[0] == warm.toks[0];
        ++inv_comparisons;
        std::printf("turn %d of %s: prompt %zu tokens, TTFT without reuse %.0f ms, with reuse %.0f ms (%s, %d reused), tokens %s\n", turn, items[i].id.c_str(),
                    conv.prompt.size(), cold.usage[0].ttft_ms, warm.usage[0].ttft_ms, warm.usage[0].reuse_kind.c_str(), warm.usage[0].reused,
                    same ? "same" : "DIFFERENT");
        turns.push_back({{"turn", turn}, {"item", items[i].id}, {"prompt", conv.prompt.size()}, {"ttft_cold_ms", cold.usage[0].ttft_ms}, {"ttft_reuse_ms", warm.usage[0].ttft_ms},
                         {"reuse", warm.usage[0].reuse_kind}, {"reused", warm.usage[0].reused}, {"same_tokens", same}});
        if (!same) ++mismatches;
        prev = warm;
      }
    }
    report["turns"] = turns;
  }
  accum_sched_delta(st_acc, sched->stats(), st_base);
  report["scheduler"] = {{"windows", st_acc.windows},
                         {"decode_rows", st_acc.decode_rows},
                         {"prefill_tokens", st_acc.prefill_tokens},
                         {"reuse_hits", st_acc.reuse_hits},
                         {"est_window_us", st_acc.est_window_us},
                         {"est_prefill_us_per_token", st_acc.est_prefill_us_per_token},
                         {"lane_windows", {st_acc.lane_windows[0], st_acc.lane_windows[1]}},
                         {"stagger_mode", {st_acc.stagger_mode[0], st_acc.stagger_mode[1],
                                           st_acc.stagger_mode[2], st_acc.stagger_mode[3]}}};
  const bool did_inv_check = inv_comparisons > 0;
  report["invariance_checked"] = did_inv_check;
  report["invariance_comparisons"] = inv_comparisons;
  report["invariance_mismatches"] = did_inv_check ? json(mismatches) : json(nullptr);
  total_mismatches += mismatches;
  if (!out_specs.empty()) {
    const std::string& out_p = out_specs[set_idx];
    std::ofstream o(utf8_path(out_p));
    if (!o) fail("vx bench: cannot write --out '{}'", out_p);
    o << report.dump(1, ' ', false, json::error_handler_t::replace);
    if (!o) fail("vx bench: write failed for --out '{}'", out_p);
    std::printf("wrote %s\n", out_p.c_str());
  }
  if (did_inv_check) std::printf("invariance: %d mismatch(es)\n", mismatches);
  }
  sched->stop();
  return total_mismatches ? 3 : 0;
}

// ---- vx fetch-mtp -------------------------------------------------------------------------------------------------------
bool is_loopback_http_url(std::string_view u) {
  constexpr std::string_view kHttp = "http://";
  if (u.rfind(kHttp, 0) != 0) return false;
  std::string_view rest = u.substr(kHttp.size());
  const size_t slash = rest.find_first_of("/?#");
  std::string_view authority = (slash == std::string_view::npos) ? rest : rest.substr(0, slash);
  if (authority.empty() || authority.find('@') != std::string_view::npos) return false;
  std::string_view host = authority;
  std::string_view port;
  if (authority.front() == '[') {
    const size_t rb = authority.find(']');
    if (rb == std::string_view::npos) return false;
    host = authority.substr(1, rb - 1);
    if (rb + 1 < authority.size()) {
      if (authority[rb + 1] != ':') return false;
      port = authority.substr(rb + 2);
    }
  } else {
    const size_t col = authority.find(':');
    if (col != std::string_view::npos) {
      host = authority.substr(0, col);
      port = authority.substr(col + 1);
    }
  }
  if (!port.empty()) {
    for (char ch : port)
      if (ch < '0' || ch > '9') return false;
    try {
      const unsigned long pv = std::stoul(std::string(port));
      if (pv == 0 || pv > 65535) return false;
    } catch (...) {
      return false;
    }
  }
  std::string lhost(host);
  for (char& ch : lhost) ch = static_cast<char>(std::tolower(static_cast<unsigned char>(ch)));
  return lhost == "127.0.0.1" || lhost == "localhost" || lhost == "::1";
}

bool is_official_hf_https_url(std::string_view u) {
  constexpr std::string_view kHttps = "https://";
  if (u.rfind(kHttps, 0) != 0) return false;
  std::string_view rest = u.substr(kHttps.size());
  const size_t slash = rest.find_first_of("/?#");
  std::string_view authority = (slash == std::string_view::npos) ? rest : rest.substr(0, slash);
  if (authority.empty() || authority.find('@') != std::string_view::npos) return false;
  std::string_view host = authority;
  std::string_view port;
  const size_t col = authority.find(':');
  if (col != std::string_view::npos) {
    host = authority.substr(0, col);
    port = authority.substr(col + 1);
  }
  if (!port.empty() && port != "443") return false;
  std::string lhost(host);
  for (char& ch : lhost) ch = static_cast<char>(std::tolower(static_cast<unsigned char>(ch)));
  return lhost == "huggingface.co";
}

int check_mtp_dir(const fs::path& dir, bool allow_custom_hashes = false) {
  // manifest.json, or the per-part manifests of a split fetch (manifest_part0of2.json, ...)
  std::vector<fs::path> mans;
  if (fs::is_directory(dir))
    for (const auto& de : fs::directory_iterator(dir)) {
      const std::string n = path_to_utf8(de.path().filename());
      if (n.rfind("manifest", 0) == 0 && de.path().extension() == ".json") mans.push_back(de.path());
    }
  if (mans.empty()) fail("{}: no manifest*.json", path_to_utf8(dir));
  std::sort(mans.begin(), mans.end());
  int bad = 0;
  json ts = json::array();
  std::vector<json> parsed_mans;
  parsed_mans.reserve(mans.size());
  for (const auto& mp : mans) {
    std::ifstream in(mp);
    const json man = json::parse(in, nullptr, false);
    if (man.is_discarded()) {
      ++bad;
      std::printf("  %s: invalid JSON in manifest\n", path_to_utf8(mp.filename()).c_str());
      parsed_mans.push_back(json());
      continue;
    }
    parsed_mans.push_back(man);
    if (man.is_array()) {
      for (const auto& t : man) ts.push_back(t);
    } else if (man.is_object()) {
      if (!man.contains("tensors")) {
        const bool looks_like_envelope =
            man.contains("repo") || man.contains("rev") || man.contains("custom_hashes") || man.contains("base_url");
        if (looks_like_envelope) {
          ++bad;
          std::printf("  %s: missing 'tensors' field in manifest\n", path_to_utf8(mp.filename()).c_str());
          continue;
        }
        for (auto it = man.begin(); it != man.end(); ++it) {
          if (!it.value().is_object()) {
            ++bad;
            std::printf("  %s: malformed tensor entry '%s' in manifest\n",
                        path_to_utf8(mp.filename()).c_str(), it.key().c_str());
            continue;
          }
          json t = it.value();
          t["name"] = it.key();
          ts.push_back(std::move(t));
        }
      } else {
        const json& part = man["tensors"];
        if (part.is_array()) {
          for (const auto& t : part) ts.push_back(t);
        } else if (part.is_object()) {
          for (auto it = part.begin(); it != part.end(); ++it) {
            if (!it.value().is_object()) {
              ++bad;
              std::printf("  %s: malformed tensor entry '%s' in manifest\n",
                          path_to_utf8(mp.filename()).c_str(), it.key().c_str());
              continue;
            }
            json t = it.value();
            t["name"] = it.key();
            ts.push_back(std::move(t));
          }
        } else {
          ++bad;
          std::printf("  %s: malformed 'tensors' field in manifest\n", path_to_utf8(mp.filename()).c_str());
        }
      }
    } else {
      ++bad;
      std::printf("  %s: malformed manifest root\n", path_to_utf8(mp.filename()).c_str());
    }
  }
  // Provenance of kPinnedDe4b8e4dSha256:
  //   Upstream: https://huggingface.co/Qwen/Qwen3.8-Flash-Next (revision de4b8e4d, model.safetensors.index.json)
  //   Payload : 31 BF16 `mtp.*` tensors across model-00037-of-00131.safetensors..model-00124-of-00131.safetensors;
  //             each entry is the SHA-256 hex digest over the raw tensor payload slice
  //             [8 + header_len + data_offsets[0], 8 + header_len + data_offsets[1]).
  static const std::map<std::string, std::string> kPinnedDe4b8e4dSha256 = {
      {"mtp.fc_embedding.weight", "241d6e87ded317a61b1aeb3ca4e28c53f1caba09ad5be66092e91fe5e3e14751"},
      {"mtp.fc_hidden.weight", "97c8e427ad0177e2c713ed24a397d815b523eda15ef453f1ae6463f6c70a8f96"},
      {"mtp.hyper_connection_mixer.hc_norm.weight", "ce948a398e15aeaa403c424cda34e6eed296ab2570d591bb5ff3da642b255d64"},
      {"mtp.hyper_connection_mixer.input_mix_weight_down.weight", "c633d2841fda463e82045e0b93fb8cb8d511ec0c9eda616020f01aca18d71947"},
      {"mtp.hyper_connection_mixer.input_mix_weight_up.weight", "6565285f0ba2923703252763cfc11d8a9bda40ab42e7548e12464b04dbdbec13"},
      {"mtp.layers.0.attn_hyper_connection.block_inject_weight.weight", "c8afff64e7f54412d02120097c4255033c55245e1c1eed84cc630d428ccb864c"},
      {"mtp.layers.0.attn_hyper_connection.hc_norm.weight", "1fb619aeaaf637ccd70f46f1f8f8116e6a46448cb43026b246de8ee8286ed809"},
      {"mtp.layers.0.attn_hyper_connection.input_mix_weight_down.weight", "e80ac8bf3e270e9d5a949ec7c913329dc8de017d69851334820fae7b8c86a7f5"},
      {"mtp.layers.0.attn_hyper_connection.input_mix_weight_up.weight", "f80f1fd44e1183e7764ea496b11ff89ead9dd758f861d4e79a770bf54956b1a5"},
      {"mtp.layers.0.mlp.experts.down_proj", "539c46234f73bac70450f731f40e715f77ac32faf77def0f3f800e58aaabbbc0"},
      {"mtp.layers.0.mlp.experts.gate_up_proj", "839e98f9642ebc884b178abd2090b6dc8b0bcd81ed92d7f7a08314c6a68f96d5"},
      {"mtp.layers.0.mlp.gate.weight", "f0d35fa41b360a08bc0c5b1e5766aa42df960291716ee189208b5d2599462c20"},
      {"mtp.layers.0.mlp.shared_expert.down_proj.weight", "d2ced8c81367cc494599d1a8cdc279c3dd6579b628ded05acd7495e99cee01d8"},
      {"mtp.layers.0.mlp.shared_expert.gate_proj.weight", "f4a81109165853b3b64f36d809f98094b599763364070f5fa079200e1c386d4c"},
      {"mtp.layers.0.mlp.shared_expert.up_proj.weight", "172586861eea53efbff10afc43ded5b6e49c83879e9efc01e089c652bbb0a156"},
      {"mtp.layers.0.mlp.shared_expert_gate.weight", "acdd306d9996d356e4667a16ff63af6fef086fc7f570f1bc00bbe882a2a93f6e"},
      {"mtp.layers.0.mlp_hyper_connection.block_inject_weight.weight", "c5782dd92b479a1f8ef43d683fe9c917fd9e8fba81f23c1aae8817bfe4b476a6"},
      {"mtp.layers.0.mlp_hyper_connection.hc_norm.weight", "21a504876b5e7b788301557c68dfb757999430eba36c66ec8ab96a63604dbfd1"},
      {"mtp.layers.0.mlp_hyper_connection.input_mix_weight_down.weight", "b71240036dea954e034d5ae04e097bcd7ac51cb28a44e4c93d198af3447278a1"},
      {"mtp.layers.0.mlp_hyper_connection.input_mix_weight_up.weight", "40756866bf2a5e82c28e407f717b6fa07614d593f78e79c7ceb2cd4ffe6dda94"},
      {"mtp.layers.0.self_attn.indexer.index_qk_proj.weight", "2befafae6e944c1fc651fd73d4d527eb6f138a6c1679065b003128ee3150e859"},
      {"mtp.layers.0.self_attn.indexer.k_layernorm.weight", "2db621f6a08b4085756fc69d60a4a1bd1d7fbf5d406456d2477075842efaae54"},
      {"mtp.layers.0.self_attn.indexer.q_layernorm.weight", "afaf59f68e251939970ffdeacad0667dffc657a522bea62cdc44a52816fc49d6"},
      {"mtp.layers.0.self_attn.k_norm.weight", "8f924b0357cf936e14fc34518205d000e1423aa60626827df81b0804fae8cdfd"},
      {"mtp.layers.0.self_attn.k_proj.weight", "1a295dc2d6e633e808aeb19e00c97856a1817bbfcc83f5b610e2bfcacfcb8c38"},
      {"mtp.layers.0.self_attn.o_proj.weight", "9d2fcf0ac6ac19de87f638f710cfd1af6ad14141e75b7d3d5d29fbd06f374219"},
      {"mtp.layers.0.self_attn.q_norm.weight", "57957aa1e7c5a3ac628bff0ec5522ad55a39b8c0b8bd2d324ae640e3771617ef"},
      {"mtp.layers.0.self_attn.q_proj.weight", "5220aef3d288f40759f7356af9ef453e5ac0256a38749a9bb803a4e9db58150d"},
      {"mtp.layers.0.self_attn.v_proj.weight", "39cb12f5424e965fa71fb81db0ee230c701b7b1e0b72c36641fde7e0e41bff41"},
      {"mtp.pre_fc_norm_embedding.weight", "04c4a570850e06f2d8913da8220d54d4c7f87db6eb6d45480b938e8ba41d6a86"},
      {"mtp.pre_fc_norm_hidden.weight", "b933b44559879449b1baf2af8385c5c237347307e3fd452394870cb53e6eab6d"},
  };
  auto to_lower_ascii = [](std::string s) {
    for (char& ch : s) ch = static_cast<char>(std::tolower(static_cast<unsigned char>(ch)));
    return s;
  };
  const char* env_base_url = std::getenv("VX_MTP_BASE_URL");
  const bool loopback_env = env_base_url && is_loopback_http_url(env_base_url);
  size_t custom_loopback_count = 0;
  size_t non_custom_count = 0;
  for (size_t mi = 0; mi < mans.size(); ++mi) {
    const auto& mp = mans[mi];
    const json& man = parsed_mans[mi];
    if (man.is_object()) {
      const bool has_custom = man.contains("custom_hashes") && man["custom_hashes"].is_boolean() &&
                              man["custom_hashes"].get<bool>();
      const std::string base_url =
          (man.contains("base_url") && man["base_url"].is_string()) ? man["base_url"].get<std::string>() : "";
      const bool custom_loopback = allow_custom_hashes && loopback_env && has_custom && is_loopback_http_url(base_url);
      if (custom_loopback) {
        ++custom_loopback_count;
      } else {
        ++non_custom_count;
        const bool repo_valid = !man.contains("repo") || man["repo"].is_string();
        const bool rev_valid = !man.contains("rev") || man["rev"].is_string();
        const std::string repo =
            (man.contains("repo") && man["repo"].is_string()) ? to_lower_ascii(man["repo"].get<std::string>())
                                                              : "qwen/qwen3.8-flash-next";
        const std::string rev =
            (man.contains("rev") && man["rev"].is_string()) ? to_lower_ascii(man["rev"].get<std::string>())
                                                            : "de4b8e4d";
        if (!repo_valid || !rev_valid || repo != "qwen/qwen3.8-flash-next" || rev.rfind("de4b8e4d", 0) != 0) {
          ++bad;
          std::printf("  %s: unexpected manifest repo/rev ('%s' @ '%s') for pinned de4b8e4d verification\n",
                      path_to_utf8(mp.filename()).c_str(), repo.c_str(), rev.c_str());
        }
      }
    } else if (man.is_array()) {
      ++non_custom_count;
    }
  }
  if (custom_loopback_count > 0 && non_custom_count > 0) {
    ++bad;
    std::printf("  mixed custom-loopback and pinned manifests in directory\n");
  }
  const bool use_pinned_de4b8e4d = !(custom_loopback_count > 0 && non_custom_count == 0 && custom_loopback_count == mans.size());
  int ok = 0;
  uint64_t bytes = 0;
  std::error_code dir_ec;
  const fs::path canon_dir = fs::weakly_canonical(dir, dir_ec);
  auto is_confined = [&](const fs::path& candidate) -> bool {
    if (dir_ec) return false;
    std::error_code ec;
    const fs::path cf = fs::weakly_canonical(candidate, ec);
    if (ec) return false;
    auto dit = canon_dir.begin(), cit = cf.begin();
    for (; dit != canon_dir.end(); ++dit, ++cit) {
      if (cit == cf.end() || *cit != *dit) return false;
    }
    return cit != cf.end();
  };
  auto check = [&](const std::string& name, const json& t) {
    if (name.empty()) {
      ++bad;
      std::printf("  (empty): missing tensor name in manifest\n");
      return;
    }
    if (t.contains("file") && !t["file"].is_string()) {
      ++bad;
      std::printf("  %s: invalid non-string 'file' field in manifest\n", name.c_str());
      return;
    }
    const std::string rel_file = t.contains("file") ? t["file"].get<std::string>() : (name + ".bin");
    const fs::path rel_path = utf8_path(rel_file);
    bool unsafe_rel = rel_file.empty() || rel_path.is_absolute() || rel_path.has_root_name() || rel_path.has_root_directory();
    if (!unsafe_rel) {
      for (const auto& part : rel_path) {
        if (part == "..") {
          unsafe_rel = true;
          break;
        }
      }
    }
    const fs::path f = dir / rel_path;
    if (unsafe_rel || !is_confined(f)) {
      ++bad;
      std::printf("  %s: invalid or unconfined manifest file path '%s'\n", name.c_str(), rel_file.c_str());
      return;
    }
    auto pit = kPinnedDe4b8e4dSha256.find(name);
    if (use_pinned_de4b8e4d && pit == kPinnedDe4b8e4dSha256.end()) {
      ++bad;
      std::printf("  %s: unexpected tensor in pinned de4b8e4d manifest\n", name.c_str());
      return;
    }
    std::string want;
    if (use_pinned_de4b8e4d && pit != kPinnedDe4b8e4dSha256.end()) {
      want = pit->second;
    } else {
      if (!t.contains("sha256") || !t["sha256"].is_string()) {
        ++bad;
        std::printf("  %s: missing or non-string sha256 in manifest\n", name.c_str());
        return;
      }
      want = t["sha256"].get<std::string>();
    }
    for (char& ch : want) ch = static_cast<char>(std::tolower(static_cast<unsigned char>(ch)));
    std::error_code fec;
    if (!fs::is_regular_file(f, fec) || fec) {
      ++bad;
      std::printf("  %s: missing or not a regular file\n", name.c_str());
      return;
    }
    const bool has_off = t.contains("offset") && t["offset"].is_number_unsigned();
    const bool has_nb = t.contains("nbytes") && t["nbytes"].is_number_unsigned();
    if ((t.contains("offset") && !has_off) || (t.contains("nbytes") && !has_nb)) {
      ++bad;
      std::printf("  %s: invalid offset/nbytes in manifest\n", name.c_str());
      return;
    }
    std::string got;
    uint64_t entry_bytes = 0;
    if (has_off || has_nb) {
      const uint64_t fsz = fs::file_size(f, fec);
      if (fec) {
        ++bad;
        std::printf("  %s: cannot stat file\n", name.c_str());
        return;
      }
      const uint64_t off = has_off ? t["offset"].get<uint64_t>() : 0ull;
      const uint64_t nb = has_nb ? t["nbytes"].get<uint64_t>() : (off <= fsz ? fsz - off : 0ull);
      if (!has_off && has_nb && fsz != nb) {
        ++bad;
        std::printf("  %s: file size mismatch (got %llu, expected %llu)\n", name.c_str(),
                    static_cast<unsigned long long>(fsz), static_cast<unsigned long long>(nb));
        return;
      }
      got = sha256_file_range(f, off, nb);
      entry_bytes = nb;
    } else {
      got = sha256_file(f);
      entry_bytes = fs::file_size(f, fec);
      if (fec) got.clear();
    }
    if (!want.empty() && !got.empty() && got == want) {
      ++ok;
      bytes += entry_bytes;
    } else {
      ++bad;
      std::printf("  %s: %s\n", name.c_str(), got.empty() ? "read/range error" : "sha256 mismatch");
    }
  };
  std::set<std::string> seen_names;
  for (const auto& t : ts) {
    if (!t.is_object()) {
      ++bad;
      std::printf("  (invalid): tensor entry is not a JSON object\n");
      continue;
    }
    if (!t.contains("name") || !t["name"].is_string()) {
      ++bad;
      std::printf("  (invalid): missing or non-string tensor name in manifest\n");
      continue;
    }
    const std::string nm = t["name"].get<std::string>();
    if (!nm.empty() && !seen_names.insert(nm).second) {
      ++bad;
      std::printf("  %s: duplicate tensor entry in manifest\n", nm.c_str());
      continue;
    }
    check(nm, t);
  }
  if (use_pinned_de4b8e4d) {
    for (const auto& [pname, _] : kPinnedDe4b8e4dSha256) {
      if (!seen_names.count(pname)) {
        ++bad;
        std::printf("  %s: missing from manifest\n", pname.c_str());
      }
    }
  }
  if (ts.empty()) {
    ++bad;
    std::printf("  manifest lists 0 tensors\n");
  }
  const std::string dir_u8 = path_to_utf8(dir);
  std::printf("MTP tensors in %s (%zu manifest file(s)): %d ok, %d bad, %.2f GB\n", dir_u8.c_str(), mans.size(), ok, bad, static_cast<double>(bytes) / 1e9);
  return bad ? 1 : 0;
}

int cmd_fetch_mtp(const Args& a) {
  if (a.pos.empty())
    fail("usage: vx fetch-mtp OUT_DIR [--yes] [--check] [--no-hf-token] [--python PATH] [--conns 8] [--tool scripts/vx_mtp_fetch.py]");
  const fs::path out = utf8_path(a.pos[0]);
  const std::string out_u8 = path_to_utf8(out);
  const char* env_base_raw = std::getenv("VX_MTP_BASE_URL");
  std::string base_url = (env_base_raw && *env_base_raw) ? std::string(env_base_raw) : std::string("https://huggingface.co");
  while (!base_url.empty() && base_url.back() == '/') base_url.pop_back();
  const bool loopback_base = is_loopback_http_url(base_url);
  const bool official_hf = is_official_hf_https_url(base_url);
  const bool allow_custom_hashes =
      a.has("allow-custom-manifest-hashes") && a.get("allow-custom-manifest-hashes", "0") != "0";
  if (allow_custom_hashes && !loopback_base)
    fail("fetch-mtp: --allow-custom-manifest-hashes is only permitted with a loopback VX_MTP_BASE_URL (http://127.0.0.1:...)");
  if (a.has("check")) return check_mtp_dir(out, allow_custom_hashes);
  const bool opt_no_hf_token = a.has("no-hf-token") && a.get("no-hf-token", "0") != "0";
  const bool env_no_hf_token = std::getenv("VX_NO_HF_TOKEN") && std::string_view(std::getenv("VX_NO_HF_TOKEN")) == "1";
  const bool no_hf_token = opt_no_hf_token || env_no_hf_token;
  const char* env_hf = std::getenv("HF_TOKEN");
  const char* env_hfh = std::getenv("HUGGING_FACE_HUB_TOKEN");
  const char* env_mirror_tok = std::getenv("VX_MTP_MIRROR_TOKEN");
  const bool has_hf_token = !no_hf_token && official_hf && ((env_hf && *env_hf) || (env_hfh && *env_hfh));
  const bool has_mirror_token = !no_hf_token && !official_hf && (env_mirror_tok && *env_mirror_tok);
  const char* auth_note = has_hf_token
                              ? ", and Authorization from HF_TOKEN / HUGGING_FACE_HUB_TOKEN; pass --no-hf-token to omit"
                              : (has_mirror_token
                                     ? ", and Authorization from VX_MTP_MIRROR_TOKEN; pass --no-hf-token to omit"
                                     : (official_hf
                                            ? " (no auth token set)"
                                            : " (custom mirror: HF_TOKEN suppressed; set VX_MTP_MIRROR_TOKEN if auth is required)"));
  std::printf("The GGUF files carry no MTP head. This downloads only the MTP tensors of Qwen3.8-Flash-Next\n"
              "  from %s/Qwen/Qwen3.8-Flash-Next (revision de4b8e4d, BF16 safetensors, range requests)\n"
              "  31 tensors, about 5.2 GB, into %s (resumable, sha256 recorded in manifest.json).\n"
              "  Headers: User-Agent, Range%s.\n"
              "  Proxy: https_proxy / HTTPS_PROXY environment variables.\n",
              base_url.c_str(), out_u8.c_str(), auth_note);
  if (!a.has("yes")) {
    std::printf("Download now? [y/N] ");
    std::fflush(stdout);
    std::string ans;
    if (!std::getline(std::cin, ans) || (ans != "y" && ans != "Y" && ans != "yes")) {
      std::printf("not downloaded: the engine runs without MTP (no speculation)\n");
      return 1;
    }
  }
#if defined(_WIN32)
  const std::string py = a.get("python", "python");
#else
  const std::string py = a.get("python", "python3");
#endif
  std::string tool = a.get("tool", "");
  if (tool.empty()) {
    std::vector<fs::path> tool_cands;
    if (const fs::path edir = executable_dir(); !edir.empty()) {
      tool_cands.push_back(edir / "scripts" / "vx_mtp_fetch.py");
      if (edir.has_parent_path()) {
        tool_cands.push_back(edir.parent_path() / "scripts" / "vx_mtp_fetch.py");
#ifndef CX_BRAND_SLUG
#define CX_BRAND_SLUG "cudaxceed"
#endif
        tool_cands.push_back(edir.parent_path() / "share" / CX_BRAND_SLUG / "scripts" / "vx_mtp_fetch.py");
        tool_cands.push_back(edir.parent_path() / "share" / "voltaxceed" / "scripts" / "vx_mtp_fetch.py");
      }
    }
    tool_cands.push_back(fs::path("scripts") / "vx_mtp_fetch.py");
    tool_cands.push_back(fs::path("tools") / "vx_mtp_fetch.py");
    std::error_code ec;
    for (const auto& cand : tool_cands) {
      if (fs::exists(cand, ec) && fs::is_regular_file(cand, ec)) {
        tool = path_to_utf8(cand);
        break;
      }
    }
    if (tool.empty()) tool = "scripts/vx_mtp_fetch.py";
  }
  const auto check_spawn_arg = [](const std::string& s, const char* name, bool allow_empty = false) {
    if (!allow_empty && s.empty()) fail("fetch-mtp: empty {}", name);
    if (s.find('\0') != std::string::npos) fail("fetch-mtp: embedded NUL byte in {}", name);
  };
  check_spawn_arg(py, "--python");
  check_spawn_arg(tool, "--tool");
  check_spawn_arg(out_u8, "OUT_DIR");
  const int conns = a.geti("conns", 8);
  if (conns < 1) fail("fetch-mtp: --conns must be >= 1");
  std::vector<std::string> spawn_args = {
      py, "-I", tool, "--out", out_u8, "--rev", "de4b8e4d", "--conns", std::to_string(conns), "--yes"};
  if (opt_no_hf_token) spawn_args.emplace_back("--no-hf-token");
  if (allow_custom_hashes) spawn_args.emplace_back("--allow-custom-manifest-hashes");
  std::string disp_cmd;
  for (size_t i = 0; i < spawn_args.size(); ++i) {
    if (i > 0) disp_cmd.push_back(' ');
    const bool quote = spawn_args[i].empty() || spawn_args[i].find_first_of(" \t\"") != std::string::npos;
    if (quote) disp_cmd.push_back('"');
    disp_cmd += spawn_args[i];
    if (quote) disp_cmd.push_back('"');
  }
  std::printf("running: %s\n", disp_cmd.c_str());
  int rc = 0;
#if defined(_WIN32)
  auto utf8_to_wide = [](const std::string& s) -> std::wstring {
    if (s.empty()) return {};
    const int wn = ::MultiByteToWideChar(CP_UTF8, 0, s.data(), static_cast<int>(s.size()), nullptr, 0);
    if (wn <= 0) fail("fetch-mtp: invalid UTF-8 argument");
    std::wstring ws(static_cast<size_t>(wn), L'\0');
    ::MultiByteToWideChar(CP_UTF8, 0, s.data(), static_cast<int>(s.size()), ws.data(), wn);
    return ws;
  };
  auto append_win32_arg = [](std::wstring& cmd, const std::wstring& arg) {
    if (!arg.empty() && arg.find_first_of(L" \t\n\v\"") == std::wstring::npos) {
      cmd += arg;
      return;
    }
    cmd.push_back(L'"');
    for (size_t i = 0;;) {
      size_t n_bs = 0;
      while (i < arg.size() && arg[i] == L'\\') {
        ++i;
        ++n_bs;
      }
      if (i == arg.size()) {
        cmd.append(n_bs * 2, L'\\');
        break;
      } else if (arg[i] == L'"') {
        cmd.append(n_bs * 2 + 1, L'\\');
        cmd.push_back(L'"');
      } else {
        cmd.append(n_bs, L'\\');
        cmd.push_back(arg[i]);
      }
      ++i;
    }
    cmd.push_back(L'"');
  };
  std::wstring wcmd;
  for (size_t i = 0; i < spawn_args.size(); ++i) {
    if (i > 0) wcmd.push_back(L' ');
    append_win32_arg(wcmd, utf8_to_wide(spawn_args[i]));
  }
  STARTUPINFOW si{};
  si.cb = sizeof(si);
  PROCESS_INFORMATION pi{};
  if (!::CreateProcessW(nullptr, wcmd.data(), nullptr, nullptr, FALSE, 0, nullptr, nullptr, &si, &pi)) {
    const DWORD err = ::GetLastError();
    std::printf("download failed (CreateProcessW error %lu): the engine runs without MTP; run the command again to resume\n",
                static_cast<unsigned long>(err));
    return 1;
  }
  ::WaitForSingleObject(pi.hProcess, INFINITE);
  DWORD exit_code = 1;
  if (!::GetExitCodeProcess(pi.hProcess, &exit_code)) exit_code = 1;
  ::CloseHandle(pi.hThread);
  ::CloseHandle(pi.hProcess);
  rc = static_cast<int>(exit_code);
#else
  std::vector<char*> argv_ptrs;
  argv_ptrs.reserve(spawn_args.size() + 1);
  for (auto& s : spawn_args) argv_ptrs.push_back(s.data());
  argv_ptrs.push_back(nullptr);
#if defined(__APPLE__)
  char** envp = *_NSGetEnviron();
#else
  char** envp = environ;
#endif
  pid_t pid = -1;
  const int sp_err = ::posix_spawnp(&pid, py.c_str(), nullptr, nullptr, argv_ptrs.data(), envp);
  if (sp_err != 0) {
    std::printf("download failed (posix_spawnp %s: %s): the engine runs without MTP; run the command again to resume\n",
                py.c_str(), std::strerror(sp_err));
    return 1;
  }
  int wstatus = 0;
  while (::waitpid(pid, &wstatus, 0) < 0) {
    if (errno != EINTR) {
      rc = 1;
      break;
    }
  }
  if (rc == 0) {
    if (WIFEXITED(wstatus)) rc = WEXITSTATUS(wstatus);
    else if (WIFSIGNALED(wstatus)) rc = 128 + WTERMSIG(wstatus);
    else rc = 1;
  }
#endif
  if (rc != 0) {
    std::printf("download failed (exit %d): the engine runs without MTP; run the command again to resume\n", rc);
    return 1;
  }
  std::printf("done. Build the drafter file once (local, no download): vx-spec convert --mtp %s --model <model.gguf> --out <out.vxd>\n", out_u8.c_str());
  return check_mtp_dir(out, allow_custom_hashes);
}

std::string find_bundled_script(const std::string& explicit_path, const char* script_name) {
  if (!explicit_path.empty()) return explicit_path;
  std::vector<fs::path> cands;
  if (const fs::path edir = executable_dir(); !edir.empty()) {
    cands.push_back(edir / "scripts" / script_name);
    if (edir.has_parent_path()) {
      cands.push_back(edir.parent_path() / "scripts" / script_name);
      cands.push_back(edir.parent_path() / "share" / CX_BRAND_SLUG / "scripts" / script_name);
      cands.push_back(edir.parent_path() / "share" / "cudaxceed" / "scripts" / script_name);
    }
  }
  cands.push_back(fs::path("scripts") / script_name);
  std::error_code ec;
  for (const auto& cand : cands) {
    if (fs::exists(cand, ec) && fs::is_regular_file(cand, ec)) return path_to_utf8(cand);
  }
  return (fs::path("scripts") / script_name).string();
}

int spawn_python_args(const std::vector<std::string>& spawn_args, const char* cmd_label) {
  for (const auto& s : spawn_args) {
    if (s.find('\0') != std::string::npos) fail("{}: embedded NUL byte in argument", cmd_label);
  }
  if (spawn_args.empty() || spawn_args[0].empty()) fail("{}: empty python executable", cmd_label);
#if defined(_WIN32)
  auto utf8_to_wide = [cmd_label](const std::string& s) -> std::wstring {
    if (s.empty()) return {};
    const int wn = ::MultiByteToWideChar(CP_UTF8, 0, s.data(), static_cast<int>(s.size()), nullptr, 0);
    if (wn <= 0) fail("{}: invalid UTF-8 argument", cmd_label);
    std::wstring ws(static_cast<size_t>(wn), L'\0');
    ::MultiByteToWideChar(CP_UTF8, 0, s.data(), static_cast<int>(s.size()), ws.data(), wn);
    return ws;
  };
  auto append_win32_arg = [](std::wstring& cmd, const std::wstring& arg) {
    if (!arg.empty() && arg.find_first_of(L" \t\n\v\"") == std::wstring::npos) {
      cmd += arg;
      return;
    }
    cmd.push_back(L'"');
    for (size_t i = 0;;) {
      size_t n_bs = 0;
      while (i < arg.size() && arg[i] == L'\\') { ++i; ++n_bs; }
      if (i == arg.size()) { cmd.append(n_bs * 2, L'\\'); break; }
      else if (arg[i] == L'"') { cmd.append(n_bs * 2 + 1, L'\\'); cmd.push_back(L'"'); }
      else { cmd.append(n_bs, L'\\'); cmd.push_back(arg[i]); }
      ++i;
    }
    cmd.push_back(L'"');
  };
  std::wstring wcmd;
  for (size_t i = 0; i < spawn_args.size(); ++i) {
    if (i > 0) wcmd.push_back(L' ');
    append_win32_arg(wcmd, utf8_to_wide(spawn_args[i]));
  }
  STARTUPINFOW si{};
  si.cb = sizeof(si);
  PROCESS_INFORMATION pi{};
  if (!::CreateProcessW(nullptr, wcmd.data(), nullptr, nullptr, FALSE, 0, nullptr, nullptr, &si, &pi)) {
    const DWORD err = ::GetLastError();
    std::fprintf(stderr, "%s: failed to spawn %s (CreateProcessW error %lu)\n",
                 cmd_label, spawn_args[0].c_str(), static_cast<unsigned long>(err));
    return 1;
  }
  ::WaitForSingleObject(pi.hProcess, INFINITE);
  DWORD exit_code = 1;
  if (!::GetExitCodeProcess(pi.hProcess, &exit_code)) exit_code = 1;
  ::CloseHandle(pi.hThread);
  ::CloseHandle(pi.hProcess);
  return static_cast<int>(exit_code);
#else
  std::vector<std::string> owned = spawn_args;
  std::vector<char*> argv_ptrs;
  argv_ptrs.reserve(owned.size() + 1);
  for (auto& s : owned) argv_ptrs.push_back(s.data());
  argv_ptrs.push_back(nullptr);
#if defined(__APPLE__)
  char** envp = *_NSGetEnviron();
#else
  char** envp = environ;
#endif
  pid_t pid = -1;
  const int sp_err = ::posix_spawnp(&pid, owned[0].c_str(), nullptr, nullptr, argv_ptrs.data(), envp);
  if (sp_err != 0) {
    std::fprintf(stderr, "%s: failed to spawn %s (%s)\n", cmd_label, owned[0].c_str(), std::strerror(sp_err));
    return 1;
  }
  int wstatus = 0;
  while (::waitpid(pid, &wstatus, 0) < 0) {
    if (errno != EINTR) return 1;
  }
  if (WIFEXITED(wstatus)) return WEXITSTATUS(wstatus);
  if (WIFSIGNALED(wstatus)) return 128 + WTERMSIG(wstatus);
  return 1;
#endif
}

int cmd_pull(const Args& a) {
#if defined(_WIN32)
  const std::string py = a.get("python", "python");
#else
  const std::string py = a.get("python", "python3");
#endif
  const std::string tool = find_bundled_script(a.get("tool", ""), "vx_pull.py");
  std::vector<std::string> spawn_args = {py, "-I", tool};
  if (a.has("list")) spawn_args.emplace_back("--list");
  if (a.has("check")) spawn_args.emplace_back("--check");
  if (a.has("yes")) spawn_args.emplace_back("--yes");
  if (a.has("all")) spawn_args.emplace_back("--all");
  if (a.has("no-hf-token") && a.get("no-hf-token", "0") != "0") spawn_args.emplace_back("--no-hf-token");
  if (a.has("dir")) {
    spawn_args.emplace_back("--dir");
    spawn_args.push_back(a.get("dir"));
  }
  if (a.has("rev")) {
    spawn_args.emplace_back("--rev");
    spawn_args.push_back(a.get("rev"));
  }
  if (a.has("conns")) {
    const int conns = a.geti("conns", 4);
    if (conns < 1) fail("pull: --conns must be >= 1");
    spawn_args.emplace_back("--conns");
    spawn_args.push_back(std::to_string(conns));
  }
  if (a.pos.size() > 1) fail("pull: expected at most one positional argument (<preset|owner/repo>); use --dir DIR for output path");
  if (!a.pos.empty()) {
    spawn_args.emplace_back("--");
    spawn_args.push_back(a.pos[0]);
  }
  return spawn_python_args(spawn_args, "vx pull");
}

// ---- vx export-tokenizer (host tests) -----------------------------------------------------------------------------------
int cmd_export_tokenizer(const Args& a) {
  if (a.pos.size() < 2) fail("usage: vx export-tokenizer <model.gguf> OUT_DIR");
  const auto mf = gguf::ModelFiles::open(utf8_path(a.pos[0]));
  const VocabData v = load_vocab_gguf(mf);
  const fs::path d = utf8_path(a.pos[1]);
  fs::create_directories(d);
  json vocab = json::object();
  for (size_t i = 0; i < v.tokens.size(); ++i) vocab[v.tokens[i]] = i;
  auto write_all = [&](const fs::path& p, const std::string& data, bool binary = false) {
    std::ofstream out(p, binary ? (std::ios::out | std::ios::binary) : std::ios::out);
    if (!out) fail("vx export-tokenizer: cannot write {}", path_to_utf8(p));
    out.write(data.data(), static_cast<std::streamsize>(data.size()));
    if (!out) fail("vx export-tokenizer: write failed for {}", path_to_utf8(p));
  };
  write_all(d / "vocab.json", vocab.dump());
  write_all(d / "token_type.json", json(v.types).dump());
  {
    std::ofstream mg(d / "merges.txt", std::ios::binary);
    if (!mg) fail("vx export-tokenizer: cannot write {}", path_to_utf8(d / "merges.txt"));
    for (const auto& s : v.merges) mg << s << "\n";
    if (!mg) fail("vx export-tokenizer: write failed for {}", path_to_utf8(d / "merges.txt"));
  }
  write_all(d / "chat_template.jinja", v.chat_template, true);
  json tj = {{"model", v.model}, {"pre", v.pre}, {"vocab_size", v.tokens.size()}, {"n_merges", v.merges.size()},
             {"special_ids", {{"tokenizer.ggml.eos_token_id", v.eos}, {"tokenizer.ggml.padding_token_id", v.pad}, {"tokenizer.ggml.bos_token_id", v.bos}}},
             {"add_bos_token", v.add_bos}, {"ignore_merges", v.ignore_merges}};
  write_all(d / "tokenizer.json", tj.dump(1));
  std::printf("wrote %s (%zu tokens, %zu merges, template %zu bytes)\n", path_to_utf8(d).c_str(), v.tokens.size(), v.merges.size(), v.chat_template.size());
  return 0;
}

}  // namespace

#ifndef CX_BRAND_NAME
#define CX_BRAND_NAME "CUDAXceed"
#endif
void usage() {
  std::printf(
      CX_BRAND_NAME " serving\n"
      "  vx serve <model.gguf> [--mmproj <mmproj.gguf>] [--vision-max-tokens N] [--host 127.0.0.1] [--port 8080] [--api-key K] [--cors-allow-origin O] [--max-active N]\n"
      "           [--max-queue N] [--queue-timeout-s S] [--ram-guard-gb GB] [--repeat-stop 0] [--max-think-tokens N]\n"
      "           [--mix interleave|separate] [--decode-gap-ms 200] [--no-reuse] [--park N] [--snapshots N] [--idle-sleep S]\n"
      "           [--prefix-cache-dir DIR] [--prefix-cache-ram MB] [--prefix-cache-max-gb GB] [--lora FILE[:SCALE]]\n"
      "           [--draft N] [--no-think] [--temperature T] [--top-p P] [--top-k K] [--min-p P] [--repeat-penalty R] [--dry-multiplier M]\n"
      "           [--lang-guard off|auto|force|auto-en|force-en|auto-latin|force-latin|auto-ko-only|force-ko-only] [--lang-profile ko-en|en|latin|ko]\n"
      "           [--mode default|exact|lossless|reproducible|fast] [--no-relax] [--no-async-overlap] [--disable LIST] [--opt-in LIST]\n"
      "           [--parallel auto|pp|tp_ep|hybrid] [--kv f16|k32|f32|k16v8|i8|k8v4|q4] [--remeasure] [--backend gpu|mock]\n"
      "  vx chat <model.gguf> [--mmproj <mmproj.gguf>] [--vision-max-tokens N] [--image <img.png>] [--drafter <vxd>] [--kv f16|k32|f32|i8] [--system TEXT] [--max-tokens N] [--no-think] [--show-reasoning]\n"
      "  vx chat [--url http://127.0.0.1:8080/v1] [--image <img.png>] [--system TEXT] [--no-think] [--show-reasoning]\n"
      "  vx ctl status|sleep|wake|cancel ID|swap MODEL|lora [NAME SCALE] [--url ...]\n"
      "  vx plan <model.gguf> [--notice] [--ctx N] [--slots N] [--kv f16|k32|f32|i8] [--remeasure]\n"
      "  vx probe [--remeasure]\n"
      "  vx bench <model.gguf> --set FILE [--n 1,2,4,8] [--parallel auto|pp|tp_ep|hybrid] [--kv f16|k32|f32|i8] [--max-tokens 128] [--temperature 0] [--check-invariance] [--cancel-after K] [--turns 2] [--out F]\n"
      "  vx pull [<preset|owner/repo>] [--list] [--dir DIR] [--check] [--yes] [--conns N]\n"
      "  vx fetch-mtp OUT_DIR [--yes] [--check] [--no-hf-token]\n"
      "  vx export-tokenizer <model.gguf> OUT_DIR\n"
      "  (host tests: --backend mock --tok-dir DIR instead of the model)\n");
}

std::vector<std::vector<int>> group_dp_replicas_by_topology(
    const std::vector<int>& devs, int n_rep, const std::vector<probe::PairTopologyInfo>& pairs) {
  std::vector<std::vector<int>> bins;
  if (n_rep <= 0 || devs.empty() || devs.size() % static_cast<size_t>(n_rep) != 0) return bins;
  const size_t per = devs.size() / static_cast<size_t>(n_rep);
  bins.resize(static_cast<size_t>(n_rep));
  if (per < 2 || pairs.empty()) {
    for (int r = 0; r < n_rep; ++r) {
      bins[static_cast<size_t>(r)].assign(
          devs.begin() + static_cast<std::ptrdiff_t>(static_cast<size_t>(r) * per),
          devs.begin() + static_cast<std::ptrdiff_t>(static_cast<size_t>(r + 1) * per));
    }
    return bins;
  }
  auto is_nvlink_edge = [&](int da, int db) -> bool {
    if (da == db) return false;
    for (const auto& p : pairs) {
      if ((p.dev_a == da && p.dev_b == db) || (p.dev_a == db && p.dev_b == da)) {
        return (p.p2p_bi_gbs >= 50.0) || (p.nvlink_active && p.p2p_bi_gbs >= 35.0);
      }
    }
    return false;
  };
  const size_t n = devs.size();
  std::vector<uint8_t> vis(n, 0);
  std::vector<std::vector<int>> islands;
  std::vector<int> singles;
  for (size_t i = 0; i < n; ++i) {
    if (vis[i]) continue;
    std::vector<size_t> q{i};
    vis[i] = 1;
    std::vector<int> comp;
    for (size_t qi = 0; qi < q.size(); ++qi) {
      const size_t u = q[qi];
      comp.push_back(devs[u]);
      for (size_t v = 0; v < n; ++v) {
        if (!vis[v] && is_nvlink_edge(devs[u], devs[v])) {
          vis[v] = 1;
          q.push_back(v);
        }
      }
    }
    if (comp.size() >= 2) islands.push_back(std::move(comp));
    else singles.push_back(comp.front());
  }
  std::stable_sort(islands.begin(), islands.end(), [](const auto& a, const auto& b) {
    return a.size() > b.size();
  });
  std::vector<int> overflow;
  // Pass 1: place complete islands that exactly match or divide into whole bins without splitting.
  for (const auto& isl : islands) {
    if (isl.size() == per) {
      bool placed = false;
      for (auto& bin : bins) {
        if (bin.empty()) {
          bin = isl;
          placed = true;
          break;
        }
      }
      if (!placed) overflow.insert(overflow.end(), isl.begin(), isl.end());
    } else if (isl.size() > per && isl.size() % per == 0) {
      const size_t need_bins = isl.size() / per;
      size_t empty_cnt = 0;
      for (const auto& bin : bins)
        if (bin.empty()) ++empty_cnt;
      if (empty_cnt >= need_bins) {
        size_t off = 0;
        for (auto& bin : bins) {
          if (bin.empty() && off < isl.size()) {
            bin.assign(isl.begin() + static_cast<std::ptrdiff_t>(off),
                       isl.begin() + static_cast<std::ptrdiff_t>(off + per));
            off += per;
          }
        }
      } else {
        overflow.insert(overflow.end(), isl.begin(), isl.end());
      }
    } else if (isl.size() < per) {
      bool placed = false;
      for (auto& bin : bins) {
        if (bin.size() + isl.size() <= per) {
          bin.insert(bin.end(), isl.begin(), isl.end());
          placed = true;
          break;
        }
      }
      if (!placed) overflow.insert(overflow.end(), isl.begin(), isl.end());
    } else {
      overflow.insert(overflow.end(), isl.begin(), isl.end());
    }
  }
  overflow.insert(overflow.end(), singles.begin(), singles.end());
  size_t oi = 0;
  for (auto& bin : bins) {
    while (bin.size() < per && oi < overflow.size()) {
      bin.push_back(overflow[oi++]);
    }
  }
  return bins;
}

int command(const std::string& cmd, int argc, char** argv, const GpuHooks* gpu) {
  static const std::set<std::string> mine = {"serve", "chat", "ctl", "plan", "probe", "bench", "pull", "fetch-mtp", "export-tokenizer"};
  if (!mine.count(cmd)) return -1;
  try {
    const Args a = parse(argc, argv, 2);
    if (a.has("help")) {
      usage();
      return 0;
    }
    if (a.has("mode")) {
      (void)kern::parse_mode_preset(a.get("mode"), "--mode");
    }
    if (a.has("kv")) {
      const std::string kv_str = a.get("kv");
      if (!kv_str.empty() && kv_str != "auto" && !parse_kv_mode(kv_str).has_value()) {
        fail("--kv {}: expected f16, k32, f32, k16v8, i8, k8v4, q4, or auto", kv_str);
      }
    }
    if (cmd == "serve") return cmd_serve(a, gpu);
    if (cmd == "chat") return cmd_chat(a, gpu);
    if (cmd == "ctl") return cmd_ctl(a);
    if (cmd == "plan") return cmd_plan(a, gpu);
    if (cmd == "probe") return cmd_probe(a, gpu);
    if (cmd == "bench") return cmd_bench(a, gpu);
    if (cmd == "pull") return cmd_pull(a);
    if (cmd == "fetch-mtp") return cmd_fetch_mtp(a);
    if (cmd == "export-tokenizer") return cmd_export_tokenizer(a);
  } catch (const std::exception& e) {
    std::fprintf(stderr, "vx %s: %s\n", cmd.c_str(), e.what());
    return 1;
  }
  return -1;
}

}  // namespace vx::serve
