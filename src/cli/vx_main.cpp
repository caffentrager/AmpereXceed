// vx: CUDAXceed / fork command line. First slice: inspect (model files), probe (this machine), plan (ledger).
#ifndef CX_BRAND_NAME
#define CX_BRAND_NAME "CUDAXceed"
#endif
#ifndef VX_VERSION_STR
#define VX_VERSION_STR "0.6.0"
#endif
#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <format>
#include <fstream>
#include <iterator>
#include <limits>
#include <map>
#include <optional>
#include <set>
#include <string>
#include <string_view>
#include <vector>

#if defined(_WIN32)
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include <shellapi.h>
#endif

#include "core/env_registry.h"
#include "core/error.h"
#include "core/ggml_types.h"
#include "core/json.h"
#include "core/parse_util.h"
#include "gguf/gguf.h"
#include "gpu/engine.h"
#include "kern/registry.h"
#include "core/kv_mode.h"
#include "model/qwen4exp.h"
#include "vision/vision_model.h"
#include "plan/hw_profile.h"
#include "plan/ledger.h"
#include "plan/vram_budget.h"
#include "plan/vram_plan_cli.h"
#include "platform/platform.h"
#include "platform/ram_probe.h"
#include "probe/probe.h"
#include "quant/dequant.h"
#include "ref/ref_model.h"
#include "serve/cli.h"

#include "multi/split_plan.h"
#if defined(VX_HAVE_CUDA)
namespace vx::serve { const GpuHooks* gpu_hooks(); }
#endif

#if defined(VX_HAVE_CUDA)
namespace vx {
// S1 GPU path (src/cli/vx_gpu_cmd.cpp): vx run, vx gpu-kcheck. -1 = not a GPU command.
int gpu_command(const std::string& cmd, const std::vector<std::string>& pos, const std::map<std::string, std::string>& opt);
}  // namespace vx
#endif

namespace {

using namespace vx;

std::filesystem::path utf8_path(std::string_view s) {
  return std::filesystem::path(std::u8string_view(reinterpret_cast<const char8_t*>(s.data()), s.size()));
}

std::FILE* fopen_utf8(std::string_view path, const char* mode) {
#if defined(_WIN32)
  const std::wstring wpath = utf8_path(path).wstring();
  std::wstring wmode;
  for (const char* p = mode; p && *p; ++p) wmode.push_back(static_cast<wchar_t>(*p));
  return _wfopen(wpath.c_str(), wmode.c_str());
#else
  return std::fopen(std::string(path).c_str(), mode);
#endif
}

double gb(uint64_t b) { return static_cast<double>(b) / 1e9; }

struct Args {
  std::vector<std::string> pos;
  std::map<std::string, std::string> opt;  // --key value  (flags get "1")
  bool has(const std::string& k) const { return opt.count(k) > 0; }
  std::string get(const std::string& k, const std::string& d = "") const {
    auto it = opt.find(k);
    return it == opt.end() ? d : it->second;
  }
};

const std::set<std::string> kMainBooleanOr01Flags = {
    "verify", "reproducible", "no-prefill", "no-drafter", "main-head", "ple-map", "ple-direct", "allow-hdd", "no-relax", "pf-lastdead"};

const std::set<std::string> kMainValueOpts = {
    "json", "cpus", "model", "kv", "mode", "ctx", "max-context", "requests", "slots", "max-requests",
    "max-rows", "rows", "mtp-rows", "mtp-gb", "cards", "what-if", "ram", "bw-cpu", "storage", "plan-margin-gb",
    "plan-hit-threshold", "tokens", "tokens-file", "threads", "gen", "top", "hc-from", "skip-mask",
    "skip-w", "skip-rank", "defer-n", "defer-mask", "perturb-eps", "perturb-seed", "stage2-masks",
    "causal-out", "causal-every", "causal-layers", "tf-chunk", "logits-out", "dump-routing", "nll-out",
    "kl-ref", "opt-in", "disable", "track-off", "track-opt", "keep", "prompts", "prompts-list", "bench",
    "stage-cpus", "stage-load-cpus", "stage-expert-vram-gb", "stage-expert-ram-gb", "stage-load-gap",
    "stage-stop-gap", "stage-link", "choice-out", "device", "expert-vram-gb", "expert-ram-gb",
    "vram-margin-gb", "popularity", "pull-ctas", "load-threads", "load-cpus", "ple-cache-gb",
    "ple-io-threads", "stop-ids", "max-active", "registry-json", "kl-dump", "tokens-out", "dump-kv",
    "stages", "split", "parallel", "draft", "drafter", "draft-vocab", "mtp-resident", "arm", "reps", "prefill-ws-mb", "route-tau", "pf-far-topk", "pf-far-near",
    "lang-guard", "lang-profile"};

Args parse(int argc, char** argv, int from, const std::set<std::string>& flags) {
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
      if (kMainBooleanOr01Flags.count(key)) {
        auto norm_bool01 = [](std::string_view sv) -> std::optional<std::string> {
          std::string lv(sv);
          for (char& ch : lv) ch = static_cast<char>(std::tolower(static_cast<unsigned char>(ch)));
          if (lv == "1" || lv == "true" || lv == "on") return std::string("1");
          if (lv == "0" || lv == "false" || lv == "off") return std::string("0");
          return std::nullopt;
        };
        auto set_bool01 = [&](const std::string& v) {
          if (key == "no-drafter" && v == "0") a.opt.erase(key);
          else a.opt[key] = v;
        };
        if (eq_val.has_value()) {
          if (auto nb = norm_bool01(*eq_val)) set_bool01(*nb);
          else fail("--{}: invalid boolean value '{}' (expected 1|0|true|false|on|off)", key, *eq_val);
        } else if (k + 1 < argc) {
          if (auto nb = norm_bool01(argv[k + 1])) {
            set_bool01(*nb);
            ++k;
          } else {
            set_bool01("1");
          }
        } else {
          set_bool01("1");
        }
      } else if (flags.count(key)) {
        if (!eq_val.has_value()) {
          a.opt[key] = "1";
        } else {
          std::string lv = *eq_val;
          for (char& ch : lv) ch = static_cast<char>(std::tolower(static_cast<unsigned char>(ch)));
          if (lv == "1" || lv == "true" || lv == "on") a.opt[key] = "1";
          else if (lv == "0" || lv == "false" || lv == "off") a.opt.erase(key);
          else fail("--{}: invalid boolean value '{}' (expected 1|0|true|false|on|off)", key, *eq_val);
        }
      } else if (kMainValueOpts.count(key)) {
        if (eq_val.has_value()) {
          a.opt[key] = *eq_val;
        } else if (k + 1 < argc && std::string_view(argv[k + 1]).rfind("--", 0) != 0) {
          a.opt[key] = argv[++k];
        } else {
          fail("--{} needs a value", key);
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

int parse_strict_int(const std::string& raw, const char* label) {
  size_t b = 0, e = raw.size();
  while (b < e && std::isspace(static_cast<unsigned char>(raw[b]))) ++b;
  while (e > b && std::isspace(static_cast<unsigned char>(raw[e - 1]))) --e;
  const std::string s = raw.substr(b, e - b);
  if (s.empty()) fail("{}: expected integer, got '{}'", label, raw);
  size_t end_pos = 0;
  int v = 0;
  try {
    v = std::stoi(s, &end_pos);
  } catch (const std::exception&) {
    fail("{}: expected integer, got '{}'", label, raw);
  }
  if (end_pos != s.size()) fail("{}: trailing characters in integer '{}'", label, raw);
  return v;
}

int64_t parse_strict_i64(const std::string& raw, const char* label) {
  size_t b = 0, e = raw.size();
  while (b < e && std::isspace(static_cast<unsigned char>(raw[b]))) ++b;
  while (e > b && std::isspace(static_cast<unsigned char>(raw[e - 1]))) --e;
  const std::string s = raw.substr(b, e - b);
  if (s.empty()) fail("{}: expected 64-bit integer, got '{}'", label, raw);
  size_t end_pos = 0;
  long long v = 0;
  try {
    v = std::stoll(s, &end_pos);
  } catch (const std::exception&) {
    fail("{}: expected 64-bit integer, got '{}'", label, raw);
  }
  if (end_pos != s.size()) fail("{}: trailing characters in integer '{}'", label, raw);
  return static_cast<int64_t>(v);
}

uint64_t parse_strict_u64(const std::string& raw, const char* label) {
  size_t b = 0, e = raw.size();
  while (b < e && std::isspace(static_cast<unsigned char>(raw[b]))) ++b;
  while (e > b && std::isspace(static_cast<unsigned char>(raw[e - 1]))) --e;
  const std::string s = raw.substr(b, e - b);
  if (s.empty() || s[0] == '-') fail("{}: expected non-negative 64-bit integer, got '{}'", label, raw);
  size_t end_pos = 0;
  unsigned long long v = 0;
  try {
    v = std::stoull(s, &end_pos);
  } catch (const std::exception&) {
    fail("{}: expected non-negative 64-bit integer, got '{}'", label, raw);
  }
  if (end_pos != s.size()) fail("{}: trailing characters in integer '{}'", label, raw);
  return static_cast<uint64_t>(v);
}

double parse_strict_double(const std::string& raw, const char* label) {
  size_t b = 0, e = raw.size();
  while (b < e && std::isspace(static_cast<unsigned char>(raw[b]))) ++b;
  while (e > b && std::isspace(static_cast<unsigned char>(raw[e - 1]))) --e;
  const std::string s = raw.substr(b, e - b);
  if (s.empty()) fail("{}: expected finite number, got '{}'", label, raw);
  size_t end_pos = 0;
  double v = 0.0;
  try {
    v = std::stod(s, &end_pos);
  } catch (const std::exception&) {
    fail("{}: expected finite number, got '{}'", label, raw);
  }
  if (end_pos != s.size() || !std::isfinite(v)) fail("{}: expected finite number, got '{}'", label, raw);
  return v;
}

std::vector<int> parse_cpu_list(const std::string& s) {
  constexpr int kMaxCpuId = 65535;
  constexpr size_t kMaxExpandedCpus = 4096;
  std::vector<int> out;
  size_t p = 0;
  while (p < s.size()) {
    size_t q = s.find(',', p);
    if (q == std::string::npos) q = s.size();
    const std::string part = s.substr(p, q - p);
    if (!part.empty()) {
      const size_t d = part.find('-');
      if (d == std::string::npos) {
        const int id = parse_strict_int(part, "--cpus");
        if (id < 0 || id > kMaxCpuId) fail("--cpus {}: CPU index out of range [0, {}]", id, kMaxCpuId);
        if (out.size() >= kMaxExpandedCpus) fail("--cpus: exceeds maximum of {} CPU entries", kMaxExpandedCpus);
        out.push_back(id);
      } else {
        if (part.find('-', d + 1) != std::string::npos) fail("--cpus: invalid CPU range '{}'", part);
        const int lo = parse_strict_int(part.substr(0, d), "--cpus");
        const int hi = parse_strict_int(part.substr(d + 1), "--cpus");
        if (lo < 0 || hi < lo || hi > kMaxCpuId) {
          fail("--cpus: invalid CPU range '{}' (expected 0 <= lo <= hi <= {})", part, kMaxCpuId);
        }
        const size_t span = static_cast<size_t>(hi - lo) + 1;
        if (span > kMaxExpandedCpus || out.size() + span > kMaxExpandedCpus) {
          fail("--cpus: CPU range '{}' exceeds maximum of {} CPU entries", part, kMaxExpandedCpus);
        }
        for (int i = lo; i <= hi; ++i) out.push_back(i);
      }
    }
    p = q + 1;
  }
  return out;
}

void write_file(const std::string& path, const std::string& text) {
  std::ofstream f(utf8_path(path), std::ios::binary);
  if (!f) fail("cannot write {}", path);
  f << text;
}

// ---- inspect ------------------------------------------------------------------------------------
int cmd_inspect(const Args& a) {
  if (a.pos.empty()) fail("usage: vx inspect <model.gguf> [--json FILE]");
  const auto mf = gguf::ModelFiles::open(utf8_path(a.pos[0]));
  std::printf("Model files\n");
  uint64_t all = 0;
  for (const auto& sh : mf.shards()) {
    uint64_t sum = 0;
    for (const auto& t : sh.tensors) sum += t.nbytes;
    all += sum;
    std::printf("  %s  %llu bytes, %s v%u, %zu tensors, %zu keys, data at %llu, tensor bytes %llu\n",
                sh.path.filename().string().c_str(), static_cast<unsigned long long>(sh.file_size),
                mf.is_fitq() ? "FITQ" : "GGUF", sh.version,
                sh.tensors.size(), sh.kv.size(), static_cast<unsigned long long>(sh.data_start),
                static_cast<unsigned long long>(sum));
  }
  const auto problems = mf.validate();
  std::printf("  layout check: %s\n", problems.empty() ? "OK (every tensor fits its slot, shard sizes add up)" : "PROBLEMS");
  for (const auto& p : problems) std::printf("    %s\n", p.c_str());

  // Standalone multimodal vision projector (mmproj-*.gguf): print ViT architecture & tensor breakdown cleanly.
  if (const auto* arch_kv = mf.kv("general.architecture");
      arch_kv && arch_kv->as_string() == "clip" && vision::has_vision_tensors(mf)) {
    const auto vcfg = vision::parse_vision_config(mf);
    std::printf("%s\n", vision::format_vision_summary(vcfg).c_str());
    std::printf("  tensors %d, vision bytes %.3f GB (%llu)\n",
                vcfg.n_tensors, gb(vcfg.total_weight_bytes), static_cast<unsigned long long>(vcfg.total_weight_bytes));
    return problems.empty() ? 0 : 2;
  }

  const auto mb = model::bind_model(mf);
  const auto& hp = mb.hp;
  if (hp.is_mistral5()) {
    std::printf("Model  %s: %d layers (%d MoE, %d dense FFN, %d mixer-only), hidden %d, vocab %d, context %d\n",
                hp.arch.c_str(), hp.n_layer, hp.n_moe_layer, hp.n_dense_ffn_layer, hp.n_mixer_only_layer,
                hp.n_embd, hp.n_vocab, hp.ctx_train);
    std::printf("  Latent MoE D=%d: experts %d (top-%d), expert ffn %d, shared ffn %d, dense ffn %d, scale %.4g, ungated\n",
                hp.moe_latent_dim, hp.n_expert, hp.n_expert_used, hp.expert_ff, hp.shared_ff, hp.dense_ff, hp.routed_scale);
    std::printf("  NoPE DSA: %d q heads, %d kv heads, head dim %d/%d, indexer %d x %d top-%d\n",
                hp.n_head, hp.n_head_kv, hp.key_length, hp.value_length,
                hp.indexer_heads, hp.indexer_key_length, hp.indexer_top_k);
    std::printf("  GDP P=%d: inner %d, state %d, groups %d, dt rank %d, conv %d, decay_min %.4g;  WideRes S=%d (max_forget %.4g)\n",
                hp.gdp_householder, hp.ssm_inner, hp.ssm_state, hp.ssm_group, hp.ssm_dt_rank,
                hp.ssm_conv_kernel, hp.ssm_decay_min, hp.hc_count, hp.wide_res_max_forget);
    std::string pattern;
    for (int l = 0; l < hp.n_layer; ++l) {
      if (l) pattern += ' ';
      pattern += model::layer_kind_name(mb.kinds[static_cast<size_t>(l)], hp.arch_kind);
      pattern += '/';
      pattern += model::ffn_kind_name(mb.ffn_kinds[static_cast<size_t>(l)]);
    }
    std::printf("  blocks: %s\n", pattern.c_str());
    std::printf("  MTP depth=%d%s%s\n", hp.mtp_depth,
                hp.mtp_file.empty() ? "" : ", file=", hp.mtp_file.c_str());
  } else {
    std::printf("Model  %s: %d layers, hidden %d, vocab %d, context %d\n", hp.arch.c_str(), hp.n_layer, hp.n_embd, hp.n_vocab, hp.ctx_train);
    std::printf("  experts %d (top-%d), expert ffn %d, shared ffn %d\n", hp.n_expert, hp.n_expert_used, hp.expert_ff, hp.shared_ff);
    std::printf("  QSA: %d q heads, %d kv heads, head dim %d/%d, indexer %d x %d top-%d\n", hp.n_head, hp.n_head_kv, hp.key_length,
                hp.value_length, hp.indexer_heads, hp.indexer_key_length, hp.indexer_top_k);
    std::printf("  GDN: inner %d, state %d, groups %d, dt rank %d, conv %d;  HC %d streams, rank %d\n", hp.ssm_inner, hp.ssm_state,
                hp.ssm_group, hp.ssm_dt_rank, hp.ssm_conv_kernel, hp.hc_count, hp.hc_low_rank);
    std::string pattern;
    for (auto k : mb.kinds) pattern += k == model::LayerKind::QSA ? 'Q' : 'G';
    std::printf("  layers: %s  (G = GDN, Q = QSA)\n", pattern.c_str());
    std::printf("  PLE layers:");
    for (int l : hp.ple_layers) std::printf(" %d", l);
    std::printf(", n-gram %d, %d heads per n-gram, row dim %d;  MTP in these files: %s\n", hp.ple_ngram, hp.ple_heads_per_ngram,
                hp.ple_dim, mb.has_mtp ? "yes" : "no");
  }
  std::printf("  binding: %zu tensors, %zu unknown, %zu missing\n", mb.tensors.size(), mb.unknown.size(), mb.missing.size());
  for (const auto& u : mb.unknown) std::printf("    unknown: %s\n", u.c_str());
  for (const auto& m : mb.missing) std::printf("    missing: %s\n", m.c_str());
  for (const auto& n : mb.notes) std::printf("    note: %s\n", n.c_str());

  const auto& b = mb.bytes;
  std::printf("Bytes  total %.3f GB (%llu)\n", gb(b.total), static_cast<unsigned long long>(b.total));
  std::printf("  routed experts %.3f GB (%llu); one expert %.3f MB avg (%.3f..%.3f by layer)\n", gb(b.routed_expert),
              static_cast<unsigned long long>(b.routed_expert), b.expert_bytes_avg / 1e6, b.expert_bytes_min / 1e6,
              b.expert_bytes_max / 1e6);
  for (const auto& [role, types] : b.routed_by_role_type) {
    std::printf("    %-4s", role.c_str());
    for (const auto& [t, n] : types) std::printf("  %s %.3f GB", t.c_str(), gb(n));
    std::printf("\n");
  }
  std::printf("  dense (B_ne, read by the GPU every window) %.3f GB (%llu)\n", gb(b.dense), static_cast<unsigned long long>(b.dense));
  for (const auto& [g, n] : b.dense_by_group) std::printf("    %-14s %.3f GB\n", g.c_str(), gb(n));
  std::printf("  PLE table %.3f GB, token_embd %.3f GB\n", gb(b.ple_table), gb(b.token_embd));
  if (all != b.total) std::printf("  WARNING: shard sums %llu != binding total %llu\n", static_cast<unsigned long long>(all),
                                  static_cast<unsigned long long>(b.total));

  if (a.has("json")) {
    JsonWriter j;
    j.begin_object().key("tensors").begin_array();
    for (const auto& bt : mb.tensors) {
      const auto* t = bt.info;
      j.begin_object().key("name").value(t->name).key("type").value(std::string(ggml_type_name(t->type)));
      j.key("type_id").value(static_cast<int64_t>(t->type)).key("shard").value(t->shard);
      j.key("offset").value(t->abs_offset).key("nbytes").value(t->nbytes).key("from_gap").value(t->size_from_gap);
      j.key("layer").value(bt.layer).key("role").value(bt.role).key("category").value(model::category_name(bt.category));
      j.key("shape").begin_array();
      for (auto d : t->shape) j.value(d);
      j.end_array().end_object();
    }
    j.end_array();
    j.key("bytes").begin_object().key("routed_expert").value(b.routed_expert).key("dense").value(b.dense);
    j.key("ple_table").value(b.ple_table).key("token_embd").value(b.token_embd).key("total").value(b.total).end_object();
    j.end_object();
    write_file(a.get("json"), j.str());
    std::printf("wrote %s\n", a.get("json").c_str());
  }
  return problems.empty() && mb.missing.empty() ? 0 : 2;
}

// ---- probe --------------------------------------------------------------------------------------
probe::Result run_probe(const Args& a) {
  probe::Options o;
  o.measure_memory = !a.has("no-mem");
  o.measure_links = !a.has("no-link");
  if (a.has("cpus")) o.cpus = parse_cpu_list(a.get("cpus"));
  if (a.has("model")) o.model_path = a.get("model");
#if defined(VX_HAVE_CUDA)
  const probe::GpuProbeFn gpu_fn = &probe::probe_gpus;
#else
  const probe::GpuProbeFn gpu_fn = &probe::probe_gpus_driver_fallback;
#endif
  if (!a.has("remeasure") && !a.has("cpus") && !a.has("no-gpu") && o.measure_memory && o.measure_links) {
    return probe::load_or_run_cached(o, gpu_fn);
  }
  const uint64_t t0 = platform::now_ns();
  auto r = probe::probe_host(o);
  if (!a.has("no-gpu")) gpu_fn(r, o);
  r.seconds = static_cast<double>(platform::now_ns() - t0) * 1e-9;
  r.fingerprint = probe::fingerprint(r);
  if (a.has("remeasure") && !a.has("cpus") && !a.has("no-gpu") && o.measure_memory && o.measure_links) {
    int n_usable_gpus = 0;
    for (const auto& g : r.gpus)
      if (g.error.empty()) ++n_usable_gpus;
    if (!r.membw.empty() && (n_usable_gpus <= 0 || !r.links.empty())) {
      const auto cf = probe::default_cache_path(r.fingerprint);
      std::error_code ec;
      std::filesystem::create_directories(cf.parent_path(), ec);
      std::ofstream out(cf);
      if (out) out << probe::to_json(r);
    }
  }
  return r;
}

int cmd_probe(const Args& a) {
  const auto r = run_probe(a);
  probe::print(r);
  if (a.has("json")) {
    const std::string out_path = a.get("json");
    const bool partial = a.has("no-mem") || a.has("no-link") || a.has("no-gpu") || a.has("cpus");
    bool keep_existing = false;
    if (partial && std::filesystem::exists(utf8_path(out_path))) {
      std::ifstream in(utf8_path(out_path), std::ios::binary);
      const std::string prev((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
      const bool prev_has_mem = prev.find("\"read_gbs\"") != std::string::npos;
      const bool prev_has_links = prev.find("\"h2d_gbs\"") != std::string::npos;
      int n_usable_gpus = 0;
      for (const auto& g : r.gpus)
        if (g.error.empty()) ++n_usable_gpus;
      if (prev_has_mem && (n_usable_gpus <= 0 || prev_has_links)) keep_existing = true;
    }
    if (keep_existing) {
      std::printf("kept complete cached %s (partial probe --no-mem/--no-link did not overwrite it)\n", out_path.c_str());
    } else {
      write_file(out_path, probe::to_json(r));
      std::printf("wrote %s\n", out_path.c_str());
    }
  }
  return 0;
}

// ---- plan ---------------------------------------------------------------------------------------
int cmd_plan(const Args& a) {
  if (a.pos.empty())
    fail("usage: vx plan <model.gguf> [--cards 32,16 | 2x16] [--ram GB] [--ctx N] [--kv f16|k32|f32|i8|q4] [--mtp-gb X] [--bw-cpu GB/s] [--probe] [--notice]");
  const auto mf = gguf::ModelFiles::open(utf8_path(a.pos[0]));
  const auto mb = model::bind_model(mf);
  std::optional<vx::KvMode> explicit_kv;
  if (a.has("kv")) {
    const std::string kv_str = a.get("kv");
    if (!kv_str.empty() && kv_str != "auto") {
      explicit_kv = vx::parse_kv_mode(kv_str);
      if (!explicit_kv.has_value()) {
        fail("--kv {}: expected f16, k32, f32, i8, q4, or auto", kv_str);
      }
    }
  }
  kern::Selection sel;
  const std::string mode_str = kern::resolve_mode_string(
      a.has("mode") ? std::optional<std::string>(a.get("mode")) : std::nullopt, "default");
  const kern::ModePreset mp = kern::parse_mode_preset(mode_str, "--mode");
  sel.mode = mp.mode;
  sel.fast_preset = mp.fast_preset;
  sel.lossless_preset = mp.lossless_alias;
  sel.verify = a.has("verify") && a.get("verify", "0") != "0";
  sel.require_batch_invariance = a.has("reproducible") && a.get("reproducible", "0") != "0";
  kern::validate_selection_csv(a.get("opt-in"), a.has("opt-in"), a.get("disable"), a.has("disable"));
  if (a.has("opt-in")) {
    sel.opt_in = kern::split_selection_csv(a.get("opt-in"), "--opt-in");
  }
  if (a.has("disable")) {
    const std::string dis = a.get("disable");
    if (dis != "none") {
      sel.disable = kern::split_selection_csv(dis, "--disable");
    }
  }
  kern::apply_mode_preset(sel, mp);
  kern::validate_selection_options(sel);
  const bool kv_cli_set = explicit_kv.has_value();
  const plan::ResolvedCliKv rkv = plan::resolve_cli_kv_policy(sel, explicit_kv, kv_cli_set);
  vx::KvMode km = rkv.mode;
  plan::validate_arch_kv_mode(mb.hp.arch_kind, km, "vx plan");
  const bool plan_no_drafter = a.has("no-drafter");
  const std::string plan_draft_s = a.get("draft", "");
  const bool plan_has_drafter = a.has("drafter");
  const std::string plan_drafter_s = a.get("drafter", "");
  const bool m5_mtp_active =
      mb.hp.is_mistral5() &&
      plan::resolve_mistral5_mtp_active(
          mf, mb,
          plan::parse_cli_draft_allowed(plan_no_drafter,
                                        a.has("draft") ? std::optional<std::string_view>(plan_draft_s) : std::nullopt),
          plan_has_drafter, plan_drafter_s, !a.has("arm"));
  auto in = plan::inputs_from_model(mb, km);
  plan::set_ledger_kv_policy(in, mb, km, m5_mtp_active, /*tp_ep=*/false);
  if (a.has("ctx") && a.has("max-context")) {
    const int c1 = parse_strict_int(a.get("ctx"), "--ctx");
    const int c2 = parse_strict_int(a.get("max-context"), "--max-context");
    if (c1 != c2) fail("conflicting --ctx {} and --max-context {}", c1, c2);
    in.ctx = c1;
  } else if (a.has("max-context")) {
    in.ctx = parse_strict_int(a.get("max-context"), "--max-context");
  } else {
    in.ctx = parse_strict_int(a.get("ctx", "32768"), "--ctx");
  }
  in.requests = parse_strict_int(a.get("requests", a.get("slots", "1")), "--requests");
  if (in.ctx < 0) fail("--ctx must be >= 0, got {}", in.ctx);
  if (in.requests < 1 || in.requests > 4096) fail("--requests must be in [1, 4096], got {}", in.requests);
  constexpr double kMaxMemGb = 1e6;
  const double mtp_gb = parse_strict_double(a.get("mtp-gb", "0"), "--mtp-gb");
  if (!std::isfinite(mtp_gb) || mtp_gb < 0.0 || mtp_gb > kMaxMemGb)
    fail("--mtp-gb must be in [0, 1000000]");
  in.mtp_bytes = static_cast<uint64_t>(mtp_gb * 1e9);
  if (a.has("cards")) {  // what-if: "32,16" or "2x16" in GiB of card memory
    const std::string s = a.get("cards");
    auto add = [&](int n, double gib) {
      if (n <= 0 || n > 1024 || !std::isfinite(gib) || gib <= 0.0 || gib > kMaxMemGb)
        fail("--cards: invalid card spec '{}'", s);
      const std::string lbl = std::format("{:.6g} GB", gib);
      for (int k = 0; k < n; ++k) in.cards.push_back({static_cast<uint64_t>(gib * (1ull << 30)), lbl});
    };
    size_t p = 0;
    while (p < s.size()) {
      size_t q = s.find(',', p);
      if (q == std::string::npos) q = s.size();
      const std::string part = s.substr(p, q - p);
      const size_t x = part.find('x');
      if (x == std::string::npos) add(1, parse_strict_double(part, "--cards"));
      else add(parse_strict_int(part.substr(0, x), "--cards"), parse_strict_double(part.substr(x + 1), "--cards"));
      p = q + 1;
    }
    const double ram_gib = parse_strict_double(a.get("ram", "64"), "--ram");
    if (!std::isfinite(ram_gib) || ram_gib < 0.0 || ram_gib > kMaxMemGb)
      fail("--ram must be in [0, 1000000]");
    in.ram_total = static_cast<uint64_t>(ram_gib * (1ull << 30));
    if (!in.cards.empty()) {
      double est_hbm = 0.0;
      for (const auto& c : in.cards) est_hbm = std::max(est_hbm, plan::estimate_unprobed_hbm_gbs(7, 0, c.vram));
      if (est_hbm > 0.0) in.bw_hbm = est_hbm;
    }
  }
  int min_cc_major = 8, min_cc_minor = 0;
  std::vector<int> probed_card_devs;
  if (a.has("probe") || !a.has("cards")) {
    const auto r = run_probe(a);
    std::vector<int> sel_devs;
    if (!a.has("cards")) {
      const std::string st_s = a.get("stages", "");
      const std::string dv_s = a.get("device", "");
      sel_devs = plan::resolve_cli_selected_gpu_indices(
          a.has("stages") ? std::optional<std::string_view>(st_s) : std::nullopt,
          a.has("device") ? std::optional<std::string_view>(dv_s) : std::nullopt,
          r.gpus);
    }
    auto dev_selected = [&](int dev_idx) -> bool {
      return sel_devs.empty() || std::find(sel_devs.begin(), sel_devs.end(), dev_idx) != sel_devs.end();
    };
    double est_hbm = 0.0;
    bool have_cc = false;
    for (const auto& g : r.gpus) {
      if (g.error.empty() && dev_selected(g.index)) {
        est_hbm = std::max(est_hbm, plan::estimate_unprobed_hbm_gbs(
                                        g.cc_major, g.cc_minor, g.vram_total, g.mem_clock_max_mhz, g.integrated));
        if (g.cc_major > 0 && (!have_cc || g.cc_major < min_cc_major || (g.cc_major == min_cc_major && g.cc_minor < min_cc_minor))) {
          min_cc_major = g.cc_major;
          min_cc_minor = g.cc_minor;
          have_cc = true;
        }
      }
    }
    if (!a.has("cards")) {
      for (const auto& g : r.gpus)
        if (g.error.empty() && dev_selected(g.index)) {
          const uint64_t eff_vram =
              plan::effective_card_vram_budget(g.vram_total, g.vram_free, g.driver_model, g.index);
          in.cards.push_back({eff_vram, "GPU " + std::to_string(g.index) + " " + g.name, g.integrated});
          probed_card_devs.push_back(g.index);
        }
      in.per_card_fixed = 1100000000ull;  // vram_free already excludes the context; keep workspace [assumption]
      const auto rp = platform::ram_probe();
      in.ram_total = rp.cg_limit > 0 ? std::min(r.mem.total, rp.cg_limit) : r.mem.total;
      in.ram_available = rp.avail > 0 ? rp.avail : r.mem.available;
    }
    for (const auto& m : r.membw)
      if (m.node < 0) in.bw_cpu = m.read_gbs * 0.55;  // estimated engine-side share of streaming bandwidth
    double h2d = 0.0, probed_hbm = 0.0;
    for (const auto& l : r.links) {
      if (!dev_selected(l.gpu)) continue;
      h2d = std::max(h2d, l.h2d_gbs);
      if (l.hbm_gbs > 0.0) probed_hbm = std::max(probed_hbm, l.hbm_gbs);
    }
    if (h2d > 0.0) in.bw_link = h2d;
    if (probed_hbm > 0.0) in.bw_hbm = probed_hbm;
    else if (est_hbm > 0.0) in.bw_hbm = est_hbm;
  }
  if (a.has("bw-cpu")) {
    in.bw_cpu = parse_strict_double(a.get("bw-cpu"), "--bw-cpu");
    if (in.bw_cpu <= 0.0) fail("--bw-cpu must be > 0, got {}", in.bw_cpu);
  }
  if (in.cards.empty()) fail("no cards: give --cards (what-if) or --probe on a machine with CUDA GPUs");
  {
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
    cli_vp.slots = in.requests;
    cli_vp.ctx = in.ctx;
    cli_vp.cli_kv = explicit_kv;
    cli_vp.cli_kv_was_set = kv_cli_set;
    cli_vp.no_prefill = a.has("no-prefill") && a.get("no-prefill", "0") != "0";
    cli_vp.track_off = track_off_s;
    if (a.has("prefill-ws-mb")) cli_vp.prefill_ws_mb_opt = pf_ws_s;
    cli_vp.no_drafter = plan_no_drafter;
    if (a.has("draft")) cli_vp.draft_opt = draft_s;
    cli_vp.has_drafter_opt = plan_has_drafter;
    cli_vp.drafter_opt = plan_drafter_s;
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
    cli_vp.card_devs = probed_card_devs;
    cli_vp.prefer_en_vocab = plan::resolve_cli_prefer_en_vocab(
        a.has("lang-guard") ? std::optional<std::string_view>(lg_s) : std::nullopt,
        a.has("lang-profile") ? std::optional<std::string_view>(lp_s) : std::nullopt);
    const auto mvp = plan::evaluate_cli_vram_plan(mf, mb, in.cards, sel, cli_vp);
    const bool plan_tp_ep =
        plan::resolve_cli_parallel_is_tp_ep(par_s, in.cards.size()) || (mb.hp.is_mistral5() && in.cards.size() > 1);
    if (mvp.total_dense_rq_savings > 0) {
      in.dense = (in.dense > mvp.total_dense_rq_savings) ? (in.dense - mvp.total_dense_rq_savings) : 0ULL;
    }
    if (mvp.active && mvp.plan.max_rung_applied > 0) {
      if (!mvp.kv_explicit && mvp.plan.kv_mode != km) {
        km = mvp.plan.kv_mode;
      }
      std::printf("plan: [VRAM-PLAN] %s\n", mvp.plan.summary.c_str());
    }
    plan::set_ledger_kv_policy(in, mb, km, mvp.mistral5_mtp_active, plan_tp_ep);
  }
  const auto r = plan::compute(in);
  plan::print(in, r);
  plan::BranchInputs policy;
  const std::string storage = a.get("storage", "");
  if (storage == "ssd") policy.storage = plan::Storage::Ssd;
  else if (storage == "hdd") policy.storage = plan::Storage::HddOnly;
  else if (storage == "unknown") policy.storage = plan::Storage::Unknown;
  else if (storage.empty()) {
    if (!a.has("cards")) {
      const auto st = platform::storage_for(a.pos[0]);
      if (st.kind == platform::StorageKind::NVMe || st.kind == platform::StorageKind::SataSsd)
        policy.storage = plan::Storage::Ssd;
      else if (st.kind == platform::StorageKind::Hdd)
        policy.storage = (a.get("allow-hdd", "0") != "0") ? plan::Storage::Ssd : plan::Storage::HddOnly;
    }
  } else fail("--storage: ssd, hdd or unknown");
  const double margin = parse_strict_double(a.get("plan-margin-gb", "0.5"), "--plan-margin-gb");
  if (!std::isfinite(margin) || margin < 0.0 || margin > kMaxMemGb)
    fail("--plan-margin-gb: finite GB in [0, 1000000]");
  policy.margin = static_cast<uint64_t>(margin * 1e9);
  policy.hit_threshold = parse_strict_double(a.get("plan-hit-threshold", "0.8"), "--plan-hit-threshold");
  if (policy.hit_threshold < 0.0 || policy.hit_threshold > 1.0)
    fail("--plan-hit-threshold must be in [0, 1], got {}", policy.hit_threshold);
  const auto cs = plan::startup_candidates(in, policy);
  plan::print_startup(cs, policy);
  return std::any_of(cs.begin(), cs.end(), [](const auto& c) { return c.feasible; }) ? 0 : 2;
}

// ---- ref (CPU reference forward) ---------------------------------------------------------------
std::vector<int32_t> parse_ids(const std::string& s) {
  std::vector<int32_t> out;
  size_t p = 0;
  while (p < s.size()) {
    while (p < s.size() && (s[p] == ',' || s[p] == ' ' || s[p] == '\n' || s[p] == '\r')) ++p;
    if (p >= s.size()) break;
    size_t q = p;
    while (q < s.size() && s[q] != ',' && s[q] != ' ' && s[q] != '\n' && s[q] != '\r') ++q;
    const int64_t v = parse_strict_i64(s.substr(p, q - p), "token id");
    if (v < std::numeric_limits<int32_t>::min() || v > std::numeric_limits<int32_t>::max()) {
      fail("token id {} out of int32 range", v);
    }
    out.push_back(static_cast<int32_t>(v));
    p = q;
  }
  return out;
}

// --skip-mask FILE: lines "layer expert" (non-resident expert mask); '#' starts a comment.
std::vector<uint8_t> read_skip_mask(const std::string& path, int n_layer, int n_expert) {
  std::ifstream f(utf8_path(path));
  if (!f) fail("cannot read {}", path);
  std::vector<uint8_t> m(static_cast<size_t>(n_layer) * n_expert, 0);
  std::string line;
  while (std::getline(f, line)) {
    if (line.empty() || line[0] == '#') continue;
    int l = -1, e = -1;
    if (std::sscanf(line.c_str(), "%d %d", &l, &e) != 2 || l < 0 || l >= n_layer || e < 0 || e >= n_expert)
      fail("{}: bad line '{}'", path, line);
    m[static_cast<size_t>(l) * n_expert + e] = 1;
  }
  return m;
}

int cmd_ref(const Args& a) {
  if (a.pos.empty())
    fail("usage: vx ref <model.gguf> (--tokens 1,2,3 | --tokens-file F) [--gen N] [--threads T] [--top K] [--logits-out F] "
         "[--lookahead] [--dump-routing F] [--tf-chunk N] [--nll-out F] [--kl-ref LOGITS.f32] [--hc-from GGUF] "
         "[--skip-mask F (--skip-w W) (--skip-rank R) [--skip-renorm]] [--defer-n D [--defer-mask F]] "
         "[--perturb-eps E [--perturb-seed S]] [--stage2 [--stage2-masks F,F]] "
         "[--causal-out F [--causal-every N] [--causal-layers L,L]]");
  const auto mf = gguf::ModelFiles::open(utf8_path(a.pos[0]));
  const auto mb = model::bind_model(mf);
  if (mb.hp.is_mistral5()) {
    fail("vx ref is the CPU reference for qwen4exp; for mistral5 use `vx run <model.gguf> --mode exact`");
  }
  std::vector<int32_t> prompt;
  if (a.has("tokens")) prompt = parse_ids(a.get("tokens"));
  if (a.has("tokens-file")) {
    std::ifstream f(utf8_path(a.get("tokens-file")));
    if (!f) fail("cannot read --tokens-file '{}'", a.get("tokens-file"));
    std::string s((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
    prompt = parse_ids(s);
  }
  if (prompt.empty()) fail("no prompt tokens");
  for (size_t i = 0; i < prompt.size(); ++i)
    if (prompt[i] < 0 || prompt[i] >= mb.hp.n_vocab) fail("prompt token {} = {} is outside the vocabulary (0..{})", i, prompt[i], mb.hp.n_vocab - 1);
  ref::Options o;
  o.threads = parse_strict_int(a.get("threads", "0"), "--threads");
  if (o.threads < 0) fail("--threads must be >= 0, got {}", o.threads);
  o.lookahead_probe = a.has("lookahead");
  const int gen = parse_strict_int(a.get("gen", "16"), "--gen");
  const int top = parse_strict_int(a.get("top", "5"), "--top");
  if (gen < 0) fail("--gen must be >= 0, got {}", gen);
  if (top < 1) fail("--top must be >= 1, got {}", top);
  const uint64_t need_ctx = static_cast<uint64_t>(prompt.size()) + static_cast<uint64_t>(gen) + 8ULL;
  if (need_ctx > static_cast<uint64_t>(std::numeric_limits<int>::max())) {
    fail("prompt length + --gen exceeds max int context");
  }
  o.max_context = static_cast<int>(need_ctx);
  // lossy quality-evaluation variants
  std::optional<gguf::ModelFiles> hcf;
  if (a.has("hc-from")) {
    hcf.emplace(gguf::ModelFiles::open(utf8_path(a.get("hc-from"))));
    o.hc_from = &*hcf;
    std::printf("variant hc-from: HC projections from %s\n", a.get("hc-from").c_str());
  }
  if (a.has("skip-mask")) {
    o.skip_mask = read_skip_mask(a.get("skip-mask"), mb.hp.n_layer, mb.hp.n_expert);
    const double sw = parse_strict_double(a.get("skip-w", "0"), "--skip-w");
    if (std::fabs(sw) > static_cast<double>(std::numeric_limits<float>::max())) fail("--skip-w overflows float");
    o.skip_w = static_cast<float>(sw);
    o.skip_rank = parse_strict_int(a.get("skip-rank", "-1"), "--skip-rank");
    o.skip_renorm = a.has("skip-renorm");
    size_t nm = 0;
    for (auto v : o.skip_mask) nm += v;
    std::printf("variant skip-mask: skip mask %s (%zu experts), weight < %g, rank >= %d, renorm %d\n", a.get("skip-mask").c_str(), nm,
                o.skip_w, o.skip_rank, o.skip_renorm ? 1 : 0);
  }
  if (a.has("defer-n")) {
    o.defer_n = parse_strict_int(a.get("defer-n"), "--defer-n");
    if (o.defer_n < 0) fail("--defer-n must be >= 0, got {}", o.defer_n);
    if (a.has("defer-mask")) o.defer_mask = read_skip_mask(a.get("defer-mask"), mb.hp.n_layer, mb.hp.n_expert);
    size_t nm = 0;
    for (auto v : o.defer_mask) nm += v;
    std::printf("variant defer: defer the %d lowest-ranked routed experts to the next layer, mask %s (%zu experts)\n", o.defer_n,
                a.has("defer-mask") ? a.get("defer-mask").c_str() : "(all)", nm);
  }
  if (a.has("perturb-eps")) {
    const double pe = parse_strict_double(a.get("perturb-eps"), "--perturb-eps");
    if (std::fabs(pe) > static_cast<double>(std::numeric_limits<float>::max())) fail("--perturb-eps overflows float");
    o.perturb_eps = static_cast<float>(pe);
    o.perturb_seed = parse_strict_u64(a.get("perturb-seed", "1"), "--perturb-seed");
    std::printf("control: residual noise %g (relative), seed %llu\n", o.perturb_eps, static_cast<unsigned long long>(o.perturb_seed));
  }
  // routing foresight and causal perturbation probes; masks use the --skip-mask format
  if (a.has("stage2")) {
    o.stage2_probe = true;
    const std::string s = a.get("stage2-masks", "");
    for (size_t p = 0; p < s.size();) {
      size_t q = s.find(',', p);
      if (q == std::string::npos) q = s.size();
      o.stage2_masks.push_back(read_skip_mask(s.substr(p, q - p), mb.hp.n_layer, mb.hp.n_expert));
      p = q + 1;
    }
    std::printf("probe: stage-2 foresight, %zu masks\n", o.stage2_masks.size());
  }
  if (a.has("causal-out")) {
    const int every = parse_strict_int(a.get("causal-every", "16"), "--causal-every");
    if (every <= 0) fail("--causal-every must be > 0, got {}", every);
    for (int64_t g = 0; g < static_cast<int64_t>(gen); g += static_cast<int64_t>(every))
      o.causal_pos.push_back(static_cast<int>(static_cast<int64_t>(prompt.size()) + g));
    for (int32_t l : parse_ids(a.get("causal-layers", "2,10,18,26,34,42"))) o.causal_layers.push_back(l);
    std::printf("probe: causal check at %zu generated positions x %zu layers\n", o.causal_pos.size(), o.causal_layers.size());
  }
  const int chunk = parse_strict_int(a.get("tf-chunk", "0"), "--tf-chunk");
  if (chunk < 0) fail("--tf-chunk must be >= 0, got {}", chunk);
  if (chunk > 0 && (o.lookahead_probe || a.has("dump-routing"))) fail("--tf-chunk does not take --lookahead / --dump-routing");
  ref::RefModel rm(mf, mb, o);
  std::printf("prompt %zu tokens: %s\n", prompt.size(), ref::detokenize(mf, prompt).c_str());
  std::ofstream lout;
  if (a.has("logits-out")) {
    lout.open(utf8_path(a.get("logits-out")), std::ios::binary);
    if (!lout) fail("cannot write --logits-out '{}'", a.get("logits-out"));
  }
  // --dump-routing FILE (binary routing trace), little-endian int32 / float32:
  //   header  "VXRD", version 1, n_layer, n_expert_used K, predictors P (3, + stage-2 slots with --stage2), top 32
  //   record  pos, token, phase (0 prompt, 1 generated); per layer: ids[K], weights[K] (descending),
  //           pred[P][32] (-1 where the predictor has no input or --lookahead is off); 3.. = stage-2 slots
  std::ofstream rout;
  constexpr int kPredTop = 32;
  const int n_pred = ref::LookaheadStats::kPredictors + rm.stage2_slots();
  if (a.has("dump-routing")) {
    rout.open(utf8_path(a.get("dump-routing")), std::ios::binary);
    if (!rout) fail("cannot write {}", a.get("dump-routing"));
    const int32_t h[5] = {1, mb.hp.n_layer, mb.hp.n_expert_used, n_pred, kPredTop};
    rout.write("VXRD", 4).write(reinterpret_cast<const char*>(h), sizeof h);
  }
  // --causal-out FILE: header "VXCF", version 1, K, kinds; per record: pos, layer, kind, swapped_in (int32), rel_dy
  // (float), ids1[K], w1[K], ids2[K], w2[K] (routing at layer+1, layer+2; ref::CausalRecord)
  std::ofstream cout_;
  if (a.has("causal-out")) {
    cout_.open(utf8_path(a.get("causal-out")), std::ios::binary);
    if (!cout_) fail("cannot write {}", a.get("causal-out"));
    const int32_t h[3] = {1, mb.hp.n_expert_used, ref::CausalRecord::kKinds};
    cout_.write("VXCF", 4).write(reinterpret_cast<const char*>(h), sizeof h);
  }
  auto dump_causal = [&]() {
    if (!cout_) return;
    for (const auto& r : rm.causal()) {
      const int32_t hd[4] = {r.pos, r.layer, r.kind, r.swapped_in};
      cout_.write(reinterpret_cast<const char*>(hd), sizeof hd).write(reinterpret_cast<const char*>(&r.rel_dy), 4);
      for (const auto* v : {&r.ids1, &r.ids2}) {
        const auto& w = v == &r.ids1 ? r.w1 : r.w2;
        std::vector<int32_t> ids(v->begin(), v->end());
        cout_.write(reinterpret_cast<const char*>(ids.data()), static_cast<std::streamsize>(ids.size() * 4));
        cout_.write(reinterpret_cast<const char*>(w.data()), static_cast<std::streamsize>(w.size() * 4));
      }
    }
  };
  auto dump_routing = [&](int32_t token, int32_t phase) {
    if (!rout) return;
    const int32_t r[3] = {rm.position() - 1, token, phase};
    rout.write(reinterpret_cast<const char*>(r), sizeof r);
    const int K = mb.hp.n_expert_used;
    for (int l = 0; l < mb.hp.n_layer; ++l) {
      std::vector<int32_t> ids(K, -1), pred(static_cast<size_t>(n_pred) * kPredTop, -1);
      std::vector<float> w(K, 0.f);
      const auto& ex = rm.layer_experts()[l];
      const auto& wt = rm.layer_weights()[l];
      for (int k = 0; k < K && k < static_cast<int>(ex.size()); ++k) ids[k] = ex[k], w[k] = wt[k];
      if (o.lookahead_probe)
        for (int p = 0; p < ref::LookaheadStats::kPredictors; ++p) {
          const auto& pr = rm.lookahead_pred(p)[l];
          for (int k = 0; k < kPredTop && k < static_cast<int>(pr.size()); ++k) pred[p * kPredTop + k] = pr[k];
        }
      for (int s = 0; s < rm.stage2_slots(); ++s) {
        const auto& pr = rm.stage2_pred(s)[l];
        const int p = ref::LookaheadStats::kPredictors + s;
        for (int k = 0; k < kPredTop && k < static_cast<int>(pr.size()); ++k) pred[p * kPredTop + k] = pr[k];
      }
      rout.write(reinterpret_cast<const char*>(ids.data()), K * 4).write(reinterpret_cast<const char*>(w.data()), K * 4);
      rout.write(reinterpret_cast<const char*>(pred.data()), static_cast<std::streamsize>(pred.size() * 4));
    }
  };
  auto show_top = [&](const std::vector<float>& lg, int32_t* best) {
    if (lg.empty()) fail("ref: empty logits vector");
    const size_t k_top = std::min<size_t>(static_cast<size_t>(top), lg.size());
    std::vector<int32_t> idx(lg.size());
    for (size_t i = 0; i < idx.size(); ++i) idx[i] = static_cast<int32_t>(i);
    std::partial_sort(idx.begin(), idx.begin() + static_cast<std::ptrdiff_t>(k_top), idx.end(),
                      [&](int32_t x, int32_t y) { return lg[x] > lg[y]; });
    *best = idx[0];
    std::string s;
    for (size_t k = 0; k < k_top; ++k)
      s += std::format(" {}:{:.3f}({})", idx[k], lg[idx[k]], ref::detokenize(mf, {idx[k]}));
    return s;
  };
  // --nll-out FILE (teacher forcing over the prompt): a header line, then one line per position p < n-1 (target =
  // prompt[p+1]): pos, token, target, nll(target), argmax, logp(argmax) and, with --kl-ref (the reference run's
  // --logits-out, same prompt), KL(reference || this) and the reference's argmax. Natural log, softmax over the whole
  // vocabulary in double.
  struct FileGuard {
    std::FILE* f = nullptr;
    ~FileGuard() { if (f) std::fclose(f); }
    void close() { if (f) { std::fclose(f); f = nullptr; } }
  } nout_guard;
  if (a.has("nll-out")) {
    nout_guard.f = fopen_utf8(a.get("nll-out"), "w");
    if (!nout_guard.f) fail("cannot write {}", a.get("nll-out"));
    std::fprintf(nout_guard.f, "pos\ttoken\ttarget\tnll\targmax\tlogp_argmax%s\n", a.has("kl-ref") ? "\tkl_ref\tref_argmax" : "");
  }
  std::FILE* const nout = nout_guard.f;
  std::ifstream kref;
  if (a.has("kl-ref")) {
    if (!nout) fail("--kl-ref needs --nll-out");
    kref.open(utf8_path(a.get("kl-ref")), std::ios::binary);
    if (!kref) fail("cannot read {}", a.get("kl-ref"));
  }
  std::vector<float> rbuf;
  double sum_nll = 0, sum_kl = 0;
  size_t n_scored = 0, n_agree = 0;
  auto score = [&](size_t p, const float* lg, size_t V) {
    if (!nout || p + 1 >= prompt.size()) return;
    double m = lg[0];
    size_t am = 0;
    for (size_t j = 1; j < V; ++j)
      if (lg[j] > m) m = lg[j], am = j;
    double se = 0;
    for (size_t j = 0; j < V; ++j) se += std::exp(static_cast<double>(lg[j]) - m);
    const double lse = m + std::log(se);
    const int32_t tgt = prompt[p + 1];
    const double nll = lse - static_cast<double>(lg[tgt]);
    std::fprintf(nout, "%zu\t%d\t%d\t%.9f\t%zu\t%.9f", p, prompt[p], tgt, nll, am, static_cast<double>(lg[am]) - lse);
    sum_nll += nll;
    ++n_scored;
    if (kref.is_open()) {
      rbuf.resize(V);
      kref.seekg(static_cast<std::streamoff>(p) * static_cast<std::streamoff>(V) * 4);
      if (!kref.read(reinterpret_cast<char*>(rbuf.data()), static_cast<std::streamsize>(V * 4))) fail("--kl-ref: no row {}", p);
      double mr = rbuf[0];
      size_t ar = 0;
      for (size_t j = 1; j < V; ++j)
        if (rbuf[j] > mr) mr = rbuf[j], ar = j;
      double ser = 0;
      for (size_t j = 0; j < V; ++j) ser += std::exp(static_cast<double>(rbuf[j]) - mr);
      const double lser = mr + std::log(ser);
      double kl = 0;
      for (size_t j = 0; j < V; ++j) {
        const double lr = static_cast<double>(rbuf[j]) - lser;
        kl += std::exp(lr) * (lr - (static_cast<double>(lg[j]) - lse));
      }
      std::fprintf(nout, "\t%.9g\t%zu", kl, ar);
      sum_kl += kl;
      n_agree += ar == am;
    }
    std::fprintf(nout, "\n");
  };
  std::vector<int32_t> out;
  int32_t next = -1;
  const uint64_t t0 = platform::now_ns();
  if (chunk > 0) {  // teacher forcing in chunks: same logits as the loop below, bit for bit
    std::vector<float> one;
    for (size_t c0 = 0; c0 < prompt.size(); c0 += static_cast<size_t>(chunk)) {
      const int n = static_cast<int>(std::min(prompt.size() - c0, static_cast<size_t>(chunk)));
      const uint64_t ts = platform::now_ns();
      const auto& lgs = rm.step_chunk(prompt.data() + c0, n);
      const size_t V = lgs.size() / static_cast<size_t>(n);
      if (lout) lout.write(reinterpret_cast<const char*>(lgs.data()), static_cast<std::streamsize>(lgs.size() * 4));
      const double sec = static_cast<double>(platform::now_ns() - ts) * 1e-9;
      for (int t = 0; t < n; ++t) {
        one.assign(lgs.begin() + static_cast<std::ptrdiff_t>(t * V), lgs.begin() + static_cast<std::ptrdiff_t>((t + 1) * V));
        score(c0 + t, one.data(), V);
        const std::string s = show_top(one, &next);
        std::printf("pos %3zu tok %6d  chunk  top%s\n", c0 + t, prompt[c0 + t], s.c_str());
      }
      std::printf("chunk %zu..%zu  %.2f s  %.3f s/pos\n", c0, c0 + n - 1, sec, sec / n);
      std::fflush(stdout);
      if (nout) std::fflush(nout);
    }
  } else
    for (size_t i = 0; i < prompt.size(); ++i) {
      const uint64_t ts = platform::now_ns();
      const auto& lg = rm.step(prompt[i]);
      if (lout) lout.write(reinterpret_cast<const char*>(lg.data()), static_cast<std::streamsize>(lg.size() * 4));
      dump_routing(prompt[i], 0);
      dump_causal();
      score(i, lg.data(), lg.size());
      const std::string s = show_top(lg, &next);
      std::printf("pos %3zu tok %6d  %.2f s  top%s\n", i, prompt[i], static_cast<double>(platform::now_ns() - ts) * 1e-9, s.c_str());
      std::fflush(stdout);
    }
  if (nout) {
    nout_guard.close();
    std::printf("teacher forcing: %zu positions, mean nll %.6f", n_scored, n_scored ? sum_nll / n_scored : 0.0);
    if (kref.is_open()) std::printf(", mean KL(ref||this) %.6g, argmax agreement %zu/%zu", n_scored ? sum_kl / n_scored : 0.0, n_agree, n_scored);
    std::printf("  (prompt part, %.1f s)\n", static_cast<double>(platform::now_ns() - t0) * 1e-9);
  }
  for (int g = 0; g < gen; ++g) {
    out.push_back(next);
    const uint64_t ts = platform::now_ns();
    const auto& lg = rm.step(next);
    if (lout) lout.write(reinterpret_cast<const char*>(lg.data()), static_cast<std::streamsize>(lg.size() * 4));
    dump_routing(next, 1);
    dump_causal();
    const std::string s = show_top(lg, &next);
    std::printf("gen %3d tok %6d  %.2f s  top%s\n", g, out.back(), static_cast<double>(platform::now_ns() - ts) * 1e-9, s.c_str());
    std::fflush(stdout);
  }
  std::printf("generated: %s\n", ref::detokenize(mf, out).c_str());
  std::printf("total %.1f s for %zu positions\n", static_cast<double>(platform::now_ns() - t0) * 1e-9, prompt.size() + gen);
  if (o.defer_n > 0) {
    const auto& st = rm.skip_stats();
    const double cells = static_cast<double>(rm.position()) * mb.hp.n_layer * mb.hp.n_expert_used;
    std::printf("defer: %.0f of %.0f routed cells deferred (%.4f), deferred weight %.6f per token-layer\n", st.deferred, cells,
                cells > 0 ? st.deferred / cells : 0.0, cells > 0 ? st.deferred_mass * mb.hp.n_expert_used / cells : 0.0);
  }
  if (!o.skip_mask.empty()) {
    const auto& st = rm.skip_stats();
    std::printf("skip: %.0f routed cells, %.0f in the mask (%.4f), %.0f skipped (%.4f of all, %.4f of masked), dropped weight "
                "%.6f per token-layer\n", st.cells, st.masked, st.cells > 0 ? st.masked / st.cells : 0.0, st.skipped,
                st.cells > 0 ? st.skipped / st.cells : 0.0, st.masked > 0 ? st.skipped / st.masked : 0.0,
                st.cells > 0 ? st.mass * mb.hp.n_expert_used / st.cells : 0.0);
  }
  if (o.lookahead_probe) {
    const auto& st = rm.lookahead();
    const char* names[] = {"router_l on layer l attention input (same layer, early)", "router_l+1 on layer l FFN input (1 ahead)",
                           "router_l+2 on layer l FFN input (2 ahead)"};
    std::printf("lookahead routing recall of the true top-%d (share found in predicted top-K):\n", mb.hp.n_expert_used);
    for (int p = 0; p < ref::LookaheadStats::kPredictors; ++p) {
      std::printf("  %-58s", names[p]);
      for (int k = 0; k < 4; ++k)
        std::printf("  @%d %.3f", ref::LookaheadStats::kK[k], st.total[p] > 0 ? st.hit[p][k] / st.total[p] : 0.0);
      std::printf("   (%.0f layer-steps)\n", st.total[p]);
    }
  }
  return 0;
}

// ---- sim (multi-variable hardware & policy optimality simulator) --------------------------------
struct SimRig {
  const char* name;
  std::vector<multi::CardIn> cards;
  uint64_t ram_gib;
  uint64_t avail_ram_gib;
  double bw_cpu_raw;
  int sockets;
  bool ssd;
  int ctx;
};

multi::PlanIn make_sim_plan_in(const std::vector<multi::CardIn>& cards, int ctx, int reqs, bool ud_iq4 = false,
                               int sockets = 1) {
  multi::PlanIn in;
  in.cards = cards;
  for (auto& c : in.cards) {
    if (c.socket_id < 0 && c.numa_node >= 0) {
      c.socket_id = sockets > 1 ? (c.numa_node % sockets) : 0;
    }
  }
  in.host_physical_cores = sockets > 1 ? 64 : 16;
  in.context = ctx;
  in.requests = reqs;
  in.kv_bytes_per_elem = 2;
  const uint64_t total_exp = ud_iq4 ? 59'520'000'000ull : 50'292'326'400ull;
  const uint64_t exp_per_lay = total_exp / 48;
  const uint64_t blob_b = exp_per_lay / 512;
  for (int l = 0; l < 48; ++l) {
    const bool is_qsa = (l % 4 == 3);
    in.layers.push_back({87'000'000ull, exp_per_lay, blob_b, is_qsa, 0});
  }
  in.head_bytes = 700'000'000ull;
  in.mtp_last_bytes = 1'900'000'000ull;
  in.ple_layer = 0;
  in.per_card_fixed = 2'300'000'000ull;
  plan::StateShape shape;
  shape.n_qsa = 12; shape.n_gdn = 36;
  shape.kv_heads = 4; shape.key_len = shape.value_len = shape.ix_dim = 128;
  shape.v_heads = 48; shape.kd = shape.vd = 128;
  shape.conv_dim = shape.hch = 10240;
  plan::StateConfig sc;
  sc.ctx = ctx; sc.requests = reqs; sc.kv_k_bytes = sc.kv_v_bytes = 2;
  const auto sb = plan::state_bytes(shape, sc);
  in.kv_per_qsa_layer = sb.kv_per_request * static_cast<uint64_t>(reqs) / 12ull;
  in.indexer_ring_per_qsa_layer = sb.ring_per_request * static_cast<uint64_t>(reqs) / 12ull;
  in.ple_history_bytes = sb.ple_per_request * static_cast<uint64_t>(reqs);
  in.state_per_gdn_layer = (sb.gdn_per_request + sb.conv_per_request) * static_cast<uint64_t>(reqs) / 36ull;
  in.n_used = 10;
  in.hit = {{0.0, 0.0}, {0.05, 0.45}, {0.212, 0.783}, {0.52, 0.873}, {0.8, 0.95}, {1.0, 1.0}};
  return in;
}

struct SimStageEval {
  bool fits = false;
  bool full_res = false;
  double dense_ms = 0.0;
  double miss_ms = 0.0;
};

// Independent analytical stage evaluator (does not call multi::plan_split or include DP heuristic penalties)
SimStageEval eval_stage_analytic(const multi::PlanIn& in, int c, int a, int b, bool last, int K) {
  SimStageEval res;
  const auto& cd = in.cards[static_cast<size_t>(c)];
  uint64_t dense = last ? in.head_bytes : 0, experts = 0, state = 0;
  uint64_t tree = in.tree_stage_bytes + (a == 0 ? in.tree_first_bytes : 0) + (last ? in.tree_last_bytes : 0);
  uint64_t mtp = last ? in.mtp_last_bytes : 0;
  double dense_ms = 0.0;
  const double eff_speed = std::max(0.1, cd.speed);
  for (int l = a; l < b; ++l) {
    const auto& L = in.layers[static_cast<size_t>(l)];
    dense += L.dense;
    experts += L.experts;
    state += L.qsa ? in.kv_per_qsa_layer + in.indexer_ring_per_qsa_layer : in.state_per_gdn_layer;
    tree += L.tree_scratch;
    dense_ms += (static_cast<double>(L.dense) / (in.dense_gbs * eff_speed * 1e6) + in.layer_us * 1e-3);
  }
  if (!in.spec_stage_bytes.empty()) {
    const auto it = in.spec_stage_bytes.find({cd.device, a, b});
    if (it == in.spec_stage_bytes.end()) return res;
    tree = it->second.tree;
    mtp = it->second.mtp;
  }
  if (last) {
    dense_ms += static_cast<double>(in.head_bytes) / (in.dense_gbs * eff_speed * 1e6) + 2.0 * in.layer_us * 1e-3;
    if (mtp > 0) dense_ms += static_cast<double>(mtp) * 0.15 / (in.dense_gbs * eff_speed * 1e6);
  }
  if (a <= in.ple_layer && in.ple_layer < b) state += in.ple_history_bytes;
  const uint64_t base_fixed = (!in.spec_stage_bytes.empty())
                                  ? static_cast<uint64_t>(std::llround(static_cast<double>(in.per_card_fixed) *
                                                                       (last ? (1000.0 / 2300.0) : (850.0 / 2300.0))))
                                  : in.per_card_fixed;
  const uint64_t card_fixed = (cd.vram > 0)
                                  ? std::min<uint64_t>(base_fixed,
                                                       std::max<uint64_t>(std::min<uint64_t>(384000000ull, cd.vram / 3), cd.vram / 4))
                                  : base_fixed;
  const uint64_t held = card_fixed + dense + state + tree + mtp + in.per_card_workspace;
  if (static_cast<double>(cd.vram) < static_cast<double>(held)) return res;
  res.fits = true;
  const double expert_left = static_cast<double>(cd.vram) - static_cast<double>(held);
  const uint64_t expert_vram = static_cast<uint64_t>(std::min(expert_left, static_cast<double>(experts)));
  res.full_res = (expert_vram >= experts);
  const double resident = experts ? std::min(1.0, expert_left / static_cast<double>(experts)) : 1.0;
  auto interp_hit = [&](double f) {
    if (in.hit.empty()) return f;
    if (f <= in.hit.front().first) return in.hit.front().second;
    for (size_t i = 1; i < in.hit.size(); ++i) {
      if (f <= in.hit[i].first) {
        const auto& [x0, y0] = in.hit[i - 1];
        const auto& [x1, y1] = in.hit[i];
        if (x1 == x0) return y1;
        return y0 + (y1 - y0) * (f - x0) / (x1 - x0);
      }
    }
    return in.hit.back().second;
  };
  const double hit = res.full_res ? 1.0 : interp_hit(resident);
  double hit_bytes = 0.0, miss_bytes = 0.0;
  for (int l = a; l < b; ++l) {
    const double active_b = static_cast<double>(in.n_used) * static_cast<double>(in.layers[static_cast<size_t>(l)].blob);
    hit_bytes += hit * active_b;
    miss_bytes += (1.0 - hit) * active_b;
  }
  res.dense_ms = dense_ms + hit_bytes / (in.dense_gbs * eff_speed * 1e6);
  const double solo_link_gbs = (cd.upstream_group >= 0 && cd.upstream_cap_gbs > 0.0)
                                   ? std::min(cd.link_gbs, cd.upstream_cap_gbs)
                                   : cd.link_gbs;
  const int eff_k = std::max(1, K);
  const int n_phys = in.host_physical_cores > 0 ? in.host_physical_cores : 32;
  const double cpu_lane_gbs = plan::estimate_stage_cpu_lane_gbs(in.host_cpu_bw_gbs, n_phys, eff_k);
  if (res.full_res || miss_bytes <= 0.0) {
    res.miss_ms = 0.0;
  } else if (in.layers.size() < 16) {
    const double eff_miss_bw = std::max(0.1, solo_link_gbs);
    const double full_miss_ms = miss_bytes / (eff_miss_bw * 1e6);
    const double raw_miss_ms = full_miss_ms * in.miss_exposure;
    const double unhidden_miss_ms = std::max(raw_miss_ms, full_miss_ms - 0.85 * res.dense_ms);
    res.miss_ms = unhidden_miss_ms + 0.018 * unhidden_miss_ms * unhidden_miss_ms;
  } else {
    const double eff_miss_bw = (solo_link_gbs > 0.0)
                                   ? std::max(0.1, 0.80 * (cpu_lane_gbs + solo_link_gbs))
                                   : std::max(0.1, solo_link_gbs);
    const double full_miss_ms = (miss_bytes * 3.4) / (eff_miss_bw * 1e6);
    const double eff_exposure = (in.miss_exposure >= 0.999) ? 0.35 : in.miss_exposure;
    const double raw_miss_ms = full_miss_ms * eff_exposure;
    const double overlap_budget_ms = 0.85 * res.dense_ms;
    const double unhidden_miss_ms = std::max(raw_miss_ms, full_miss_ms - overlap_budget_ms);
    const double stall_excess_ms = std::max(0.0, full_miss_ms - overlap_budget_ms);
    const double wave_sync_ms = (eff_k >= 2) ? std::min(1.5, 0.25 * stall_excess_ms) : 0.0;
    res.miss_ms = unhidden_miss_ms + wave_sync_ms + 0.015 * unhidden_miss_ms * unhidden_miss_ms;
  }
  return res;
}

// Evaluate an explicit K-stage cut vector [0, s1, ..., NL] on `order` using the independent physical stage model
double eval_cuts_analytic_ms(const multi::PlanIn& in, const std::vector<int>& order, const std::vector<int>& cuts,
                             bool* out_all_full = nullptr) {
  const int K = static_cast<int>(order.size());
  const int NL = static_cast<int>(in.layers.size());
  if (K <= 0 || static_cast<int>(cuts.size()) != K + 1) return std::numeric_limits<double>::infinity();
  if (K == 1) {
    const auto st = eval_stage_analytic(in, order[0], cuts[0], cuts[1], true, 1);
    if (!st.fits) return std::numeric_limits<double>::infinity();
    if (out_all_full) *out_all_full = st.full_res;
    return st.dense_ms + st.miss_ms;
  }
  double dense_sum = 0.0;
  bool all_full = true;
  std::map<int, std::pair<double, double>> grp_miss;
  double solo_miss_sum = 0.0;
  std::vector<SimStageEval> st_evals(static_cast<size_t>(K));
  for (int k = 0; k < K; ++k) {
    const int c = order[static_cast<size_t>(k)];
    const int a = cuts[static_cast<size_t>(k)], b = cuts[static_cast<size_t>(k + 1)];
    const auto st = eval_stage_analytic(in, c, a, b, b == NL, K);
    if (!st.fits) return std::numeric_limits<double>::infinity();
    st_evals[static_cast<size_t>(k)] = st;
    const auto& cd = in.cards[static_cast<size_t>(c)];
    if (!st.full_res) all_full = false;
    dense_sum += st.dense_ms;
    if (cd.upstream_group >= 0 && cd.upstream_cap_gbs > 0.0 && !st.full_res) {
      auto& g = grp_miss[cd.upstream_group];
      g.first += std::min(cd.link_gbs, cd.upstream_cap_gbs);
      g.second += st.miss_ms;
    } else {
      solo_miss_sum += st.miss_ms;
    }
  }
  double grp_sum = 0.0;
  std::map<int, double> grp_scales;
  for (const auto& [grp, gm] : grp_miss) {
    double cap = 0.0;
    int cnt = 0;
    for (int c : order) {
      const auto& cd = in.cards[static_cast<size_t>(c)];
      if (cd.upstream_group == grp && cd.upstream_cap_gbs > 0.0) { cap = cd.upstream_cap_gbs; ++cnt; }
    }
    const double scale = (cnt >= 2 && cap > 0.0 && gm.first > cap) ? (gm.first / cap) : 1.0;
    grp_scales[grp] = scale;
    grp_sum += gm.second * scale;
  }
  double max_st_ms = 0.0;
  for (int k = 0; k < K; ++k) {
    const int c = order[static_cast<size_t>(k)];
    const auto& st = st_evals[static_cast<size_t>(k)];
    const auto& cd = in.cards[static_cast<size_t>(c)];
    double m_sc = 1.0;
    if (cd.upstream_group >= 0 && cd.upstream_cap_gbs > 0.0 && !st.full_res) {
      auto it = grp_scales.find(cd.upstream_group);
      if (it != grp_scales.end()) m_sc = it->second;
    }
    max_st_ms = std::max(max_st_ms, st.dense_ms + st.miss_ms * m_sc);
  }
  double hop_sum = 0.0;
  for (int k = 1; k < K; ++k) {
    const auto& ca = in.cards[static_cast<size_t>(order[static_cast<size_t>(k - 1)])];
    const auto& cb = in.cards[static_cast<size_t>(order[static_cast<size_t>(k)])];
    const double pair_bw = (ca.nvlink && cb.nvlink) ? 50.0 : std::min({in.hop_gbs, std::max(0.5, ca.link_gbs), std::max(0.5, cb.link_gbs)});
    double h = in.hop_us * 1e-3 + in.rows * 40960.0 / (pair_bw * 1e6);
    const int p0 = ca.socket_id, p1 = cb.socket_id;
    const int n0 = ca.numa_node, n1 = cb.numa_node;
    if (p0 >= 0 && p1 >= 0) {
      if (p0 != p1) h += 0.08;
      else if (n0 >= 0 && n1 >= 0 && n0 != n1) h += 0.02;
    } else if (n0 >= 0 && n1 >= 0 && n0 != n1) {
      h += 0.02;
    }
    hop_sum += h;
  }
  if (out_all_full) *out_all_full = all_full;
  (void)max_st_ms;
  return dense_sum + solo_miss_sum + grp_sum + hop_sum;
}

// Brute-force oracle over all valid 1-, 2-, and 3-stage cuts for a given card order using the independent stage evaluator
double oracle_best_2_or_3_stage(const multi::PlanIn& in, const std::vector<int>& order, bool* out_any_full_res) {
  const int K = static_cast<int>(order.size());
  const int NL = static_cast<int>(in.layers.size());
  *out_any_full_res = false;
  if (K == 1) {
    return eval_cuts_analytic_ms(in, order, {0, NL}, out_any_full_res);
  }
  double best_full_ms = std::numeric_limits<double>::infinity();
  double best_any_ms = std::numeric_limits<double>::infinity();
  auto eval_cuts = [&](const std::vector<int>& cuts) {
    bool all_full = false;
    const double tot = eval_cuts_analytic_ms(in, order, cuts, &all_full);
    if (!std::isfinite(tot)) return;
    best_any_ms = std::min(best_any_ms, tot);
    if (all_full) {
      *out_any_full_res = true;
      best_full_ms = std::min(best_full_ms, tot);
    }
  };
  if (K == 2) {
    for (int s1 = 1; s1 < NL; ++s1) eval_cuts({0, s1, NL});
  } else if (K == 3) {
    for (int s1 = 1; s1 < NL - 1; ++s1)
      for (int s2 = s1 + 1; s2 < NL; ++s2) eval_cuts({0, s1, s2, NL});
  }
  return *out_any_full_res ? best_full_ms : best_any_ms;
}

int cmd_sim(const Args& a) {
  std::printf("=== %s Planner & Budget Sweep [exploratory model — analytic planner calculation, not GPU execution] ===\n", CX_BRAND_NAME);
  const SimRig rigs[] = {
    {"01. Desktop 1x12G(3060) 32G-DDR4 x16 1S", {{0, "3060-12G", 12ull<<30, 12.4, 0.35, 0, -1, 0, 86, 360.0, false, "", 0}}, 32, 24, 34.0, 1, true, 4096},
    {"02. Desktop 1x16G(V100) 32G-DDR4 x16 1S", {{0, "V100-16G", 16ull<<30, 12.4, 0.85, 0, -1, 0, 70, 780.0, false, "", 0}}, 32, 24, 38.0, 1, true, 4096},
    {"03. Desktop 1x16G(V100) 64G-DDR4 x16 1S", {{0, "V100-16G", 16ull<<30, 12.4, 1.00, 0, -1, 0, 70, 825.0, false, "", 0}}, 64, 54, 45.0, 1, true, 32768},
    {"04. Server  1x16G(SXM2) 128G-8ch x16 2S", {{0, "V100-16G", 16ull<<30, 12.4, 1.00, 0, -1, 0, 70, 825.0, false, "", 0}}, 128, 110, 140.0, 2, true, 32768},
    {"05. Bottleneck 1x16G@PCIe-x4 64G 1S",     {{0, "V100-16G-x4", 16ull<<30, 3.1, 1.00, 0, -1, 0, 70, 825.0, false, "", 0}}, 64, 54, 90.0, 1, true, 4096},
    {"06. Server  1x32G(PCIe) 32G-RAM  x16 1S", {{0, "V100-32G", 32ull<<30, 12.4, 0.88, 0, -1, 0, 70, 780.0, false, "", 0}}, 32, 24, 95.0, 1, true, 4096},
    {"07. Server  1x32G(PCIe) 128G-RAM x16 2S", {{0, "V100-32G", 32ull<<30, 12.4, 0.88, 0, -1, 0, 70, 780.0, false, "", 0}}, 128, 110, 140.0, 2, true, 32768},
    {"08. Single  1x48G(A40)  64G-RAM  Gen4x16",{{0, "A40-48G",  48ull<<30, 24.5, 1.10, 0, -1, 0, 86, 696.0, false, "", 0}}, 64, 54, 95.0, 1, true, 32768},
    {"09. Single  1x64G(CMP170HX) 32G-RAM x4",  {{0, "CMP170HX-64G", 64ull<<30, 3.2, 1.45, 0, -1, 0, 80, 1490.0, false, "", 0}}, 32, 24, 38.0, 1, true, 32768},
    {"10. Single  1x80G(A100) 128G-RAM Gen4x16",{{0, "A100-80G", 80ull<<30, 24.5, 1.80, 0, -1, 0, 80, 1935.0, false, "", 0}}, 128, 110, 190.0, 1, true, 65536},
    {"11. Dual    2x16G(SXM2) 64G-RAM  x16 1S", {{0, "16G-0", 16ull<<30, 12.4, 1.00, 0, -1, 0, 70, 825.0, false, "", 0},
                                                 {1, "16G-1", 16ull<<30, 12.4, 1.00, 0, -1, 0, 70, 825.0, false, "", 0}}, 64, 52, 95.0, 1, true, 4096},
    {"12. Dual    2x16G(SXM2) 512G-RAM x16 2S", {{0, "16G-0", 16ull<<30, 12.4, 1.00, 0, -1, 0, 70, 825.0, false, "", 0},
                                                 {1, "16G-1", 16ull<<30, 12.4, 1.00, 1, -1, 0, 70, 825.0, false, "", 0}}, 512, 460, 160.0, 2, true, 32768},
    {"13. Dual-PLX 2x16G(shared 6.3GB/s PLX)",  {{0, "16G-p0", 16ull<<30, 6.3, 1.00, 0, 0, 6.3, 70, 825.0, false, "", 0},
                                                 {1, "16G-p1", 16ull<<30, 6.3, 1.00, 0, 0, 6.3, 70, 825.0, false, "", 0}}, 128, 110, 120.0, 1, true, 4096},
    {"14. Asym-VRAM 16G(SXM2)+32G(PCIe) x16",   {{0, "16G-fast", 16ull<<30, 12.4, 1.00, 0, -1, 0, 70, 825.0, false, "", 0},
                                                 {1, "32G-slow", 32ull<<30, 12.4, 0.85, 1, -1, 0, 70, 750.0, false, "", 0}}, 128, 110, 140.0, 2, true, 32768},
    {"15. Asym-Link 16G@x4(3.1)+32G@Gen4(24.5)",{{0, "16G-x4",   16ull<<30, 3.1,  0.90, 0, -1, 0, 70, 780.0, false, "", 0},
                                                 {1, "32G-g4",   32ull<<30, 24.5, 1.00, 0, -1, 0, 70, 825.0, false, "", 0}}, 128, 110, 140.0, 1, true, 4096},
    {"16. Asym-Arch 12G(3060)+24G(3090) Gen4",  {{0, "3060-12G", 12ull<<30, 12.4, 0.35, 0, -1, 0, 86, 360.0, false, "", 0},
                                                 {1, "3090-24G", 24ull<<30, 24.5, 0.95, 0, -1, 0, 86, 936.0, false, "", 0}}, 64, 52, 65.0, 1, true, 4096},
    {"17. Dual-Full 2x32G(V100) 128G NVLink",   {{0, "32G-0", 32ull<<30, 12.4, 1.00, 0, -1, 0, 70, 880.0, true, "", 50.0},
                                                 {1, "32G-1", 32ull<<30, 12.4, 1.00, 0, -1, 0, 70, 880.0, true, "", 50.0}}, 128, 110, 140.0, 1, true, 32768},
    {"18. Tri-PLX  2x16G(PLX0)+1x16G(ded x16)", {{0, "16G-plx0", 16ull<<30, 6.3,  1.00, 0, 0, 6.3, 70, 825.0, false, "", 0},
                                                 {1, "16G-plx1", 16ull<<30, 6.3,  1.00, 0, 0, 6.3, 70, 825.0, false, "", 0},
                                                 {2, "16G-ded",  16ull<<30, 12.4, 1.00, 1, -1, 0,  70, 825.0, false, "", 0}}, 128, 110, 140.0, 2, true, 4096},
    {"19. Tri-Mix  16G+16G+32G(64G total) x16", {{0, "16G-0", 16ull<<30, 12.4, 1.00, 0, -1, 0, 70, 825.0, false, "", 0},
                                                 {1, "16G-1", 16ull<<30, 12.4, 1.00, 0, -1, 0, 70, 825.0, false, "", 0},
                                                 {2, "32G-2", 32ull<<30, 12.4, 0.88, 1, -1, 0, 70, 780.0, false, "", 0}}, 128, 110, 140.0, 2, true, 32768},
    {"20. Quad     4x16G(64G Full-VRAM) x16 2S",{{0, "16G-0", 16ull<<30, 12.4, 1.00, 0, -1, 0, 70, 825.0, false, "", 0},
                                                 {1, "16G-1", 16ull<<30, 12.4, 1.00, 0, -1, 0, 70, 825.0, false, "", 0},
                                                 {2, "16G-2", 16ull<<30, 12.4, 1.00, 1, -1, 0, 70, 825.0, false, "", 0},
                                                 {3, "16G-3", 16ull<<30, 12.4, 1.00, 1, -1, 0, 70, 825.0, false, "", 0}}, 256, 220, 160.0, 2, true, 32768},
    {"21. Octa-Mix 7x16G+1x32G(8-GPU Hetero)",  {{0, "16G-0", 16ull<<30, 12.4, 1.00, 0, -1, 0, 70, 825.0, false, "", 0},
                                                 {1, "16G-1", 16ull<<30, 12.4, 1.00, 1, -1, 0, 70, 825.0, false, "", 0},
                                                 {2, "16G-2", 16ull<<30, 12.4, 1.00, 2, -1, 0, 70, 825.0, false, "", 0},
                                                 {3, "16G-3", 16ull<<30, 12.4, 1.00, 3, -1, 0, 70, 825.0, false, "", 0},
                                                 {4, "16G-4", 16ull<<30, 12.4, 1.00, 4, -1, 0, 70, 825.0, false, "", 0},
                                                 {5, "16G-5", 16ull<<30, 12.4, 1.00, 5, -1, 0, 70, 825.0, false, "", 0},
                                                 {6, "16G-6", 16ull<<30, 12.4, 1.00, 6, -1, 0, 70, 825.0, false, "", 0},
                                                 {7, "32G-7", 32ull<<30, 12.4, 0.88, 0, -1, 0, 70, 780.0, false, "", 0}}, 512, 460, 160.0, 2, true, 32768},
    {"22. Single  1x40G(A100-40G) 64G-RAM G4",  {{0, "A100-40G", 40ull<<30, 24.5, 1.55, 0, -1, 0, 80, 1555.0, false, "", 0}}, 64, 54, 120.0, 1, true, 32768},
    {"23. Single  1x64G(CMP170HX-Mod) 64G G4",  {{0, "CMP170HX-64G-x16", 64ull<<30, 22.0, 1.55, 0, -1, 0, 80, 1493.0, false, "", 0}}, 64, 54, 95.0, 1, true, 32768},
    {"24. Single  1x80G(CMP170HX-VFI) 64G G4",  {{0, "CMP170HX-80G-VFI", 80ull<<30, 22.0, 1.85, 0, -1, 0, 80, 1900.0, false, "", 0}}, 64, 54, 95.0, 1, true, 65536},
    {"25. Dual    2x64G(CMP170HX) 128G PCIe",   {{0, "CMP170HX-0", 64ull<<30, 22.0, 1.55, 0, -1, 0, 80, 1493.0, false, "", 0},
                                                 {1, "CMP170HX-1", 64ull<<30, 22.0, 1.55, 0, -1, 0, 80, 1493.0, false, "", 0}}, 128, 110, 140.0, 1, true, 65536},
    {"26. Dual    2x80G(A100-SXM4) 256G NV3",   {{0, "A100-80G-0", 80ull<<30, 24.5, 1.90, 0, -1, 0, 80, 2039.0, true, "", 300.0},
                                                 {1, "A100-80G-1", 80ull<<30, 24.5, 1.90, 0, -1, 0, 80, 2039.0, true, "", 300.0}}, 256, 220, 190.0, 2, true, 65536},
  };

  std::printf("\n[1] %zu Representative Real-World PC & Server Topologies (Engine Planner vs Brute-Force Oracle):\n", std::size(rigs));
  std::printf("%-41s | %-18s | %-15s | %-10s | %-16s | %-12s | %s\n",
              "Hardware Configuration", "Selected Split", "Memory Regime", "PLE / Lane", "N=1 / N=8 Policy", "Model ms/tok", "Oracle / Bottleneck");
  std::printf("------------------------------------------+--------------------+-----------------+------------+------------------+--------------+--------------------\n");

  int rig_failures = 0;
  for (const auto& rig : rigs) {
    auto in = make_sim_plan_in(rig.cards, rig.ctx, 1, false, rig.sockets);
    in.host_cpu_bw_gbs = rig.bw_cpu_raw * (rig.sockets > 1 ? 0.78 : 1.0);
    std::vector<int> order(rig.cards.size());
    for (size_t i = 0; i < rig.cards.size(); ++i) order[i] = static_cast<int>(i);
    const auto out = multi::plan_split(in, order);
    if (!out.fits) {
      std::printf("%-41s | DOES NOT FIT: %s\n", rig.name, out.why.c_str());
      ++rig_failures;
      continue;
    }
    // Check Brute-Force Oracle for 1, 2, 3 cards
    bool oracle_ok = true;
    if (rig.cards.size() <= 3) {
      bool any_full = false;
      const double oracle_ms = oracle_best_2_or_3_stage(in, order, &any_full);
      bool out_full = true;
      for (const auto& st : out.stages) if (st.expert_vram < st.expert_total) out_full = false;
      if (any_full && !out_full) oracle_ok = false;
      if (out.token_ms > oracle_ms + 0.35) oracle_ok = false;
    }
    if (!oracle_ok) ++rig_failures;

    std::string split_str_desc = std::format("PP-{} ", out.stages.size());
    double min_res = 1.0, sum_miss_ms = 0.0, sum_dense_ms = 0.0;
    for (size_t si = 0; si < out.stages.size(); ++si) {
      const auto& st = out.stages[si];
      min_res = std::min(min_res, st.resident);
      sum_miss_ms += st.miss_ms;
      sum_dense_ms += st.dense_ms;
      if (si < 2) split_str_desc += std::format("[{},{})", st.layer_begin, st.layer_end);
      else if (si == 2) split_str_desc += "..";
    }
    const double eta_sock = rig.sockets > 1 ? 0.78 : 1.00;
    const double bw_cpu = std::min(160.0, std::max(8.0, 0.72 * rig.bw_cpu_raw * eta_sock));
    const double avail_ram_gb = static_cast<double>(rig.avail_ram_gib) * 1.073741824;
    const double margin_gb = platform::ram_margin_gb(avail_ram_gb);
    const double non_res_exp_gb = (1.0 - min_res) * 50.2923264;
    const bool s3_tier_ssd = (min_res < plan::kFullResidencyThreshold) && (avail_ram_gb - margin_gb < non_res_exp_gb);
    const bool ple_ram = (!s3_tier_ssd && avail_ram_gb >= margin_gb + 28.80);
    const bool lane_on = (min_res < plan::kFullResidencyThreshold);
    const double hv_s3 = plan::s3_window_hit_rate(min_res);
    const double bw_hbm = std::max(200.0, rig.cards[0].vram_bw_gbs);
    const double bw_link = std::max(1.0, rig.cards[0].link_gbs);
    const double rho_gpu_miss = (1.0 - hv_s3) > 1e-4 ? (hv_s3 / bw_hbm) / ((1.0 - hv_s3) / (bw_cpu + bw_link)) : 999.0;
    const bool miss_reg = min_res < 0.38 || (min_res < 0.45 && rho_gpu_miss < 0.35);
    const char* regime = (min_res >= plan::kFullResidencyThreshold) ? "V-ALL-VRAM"
                       : s3_tier_ssd                                ? "VRS-SSD-FAST"
                       : (miss_reg && bw_cpu <= 32.0 && rig.sockets <= 1) ? "VR-MISS-DESKTOP"
                       : miss_reg                                   ? "VR-MISS-SERVER"
                                                                    : "VR-GPU-DOM";
    const bool multi_stage = out.stages.size() > 1;
    bool earlier_offload = false;
    bool all_deep_alloc = multi_stage;
    for (size_t si = 0; si < out.stages.size(); ++si) {
      if (si + 1 < out.stages.size() && out.stages[si].expert_vram < out.stages[si].expert_total) earlier_offload = true;
      if ((out.stages[si].layer_end - out.stages[si].layer_begin) > 26) all_deep_alloc = false;
    }
    const int pw_wave = !multi_stage ? 0
                      : (out.stages.size() >= 3 && !earlier_offload && all_deep_alloc) ? 3 : 2;
    const int tail_vram = 0;  // s3_tail_vram is OptIn (default 0 across all regimes, offload/engine_track.cuh)
    bool act_q8 = false;
    for (const auto& st : out.stages) {
      const auto& cd = in.cards[static_cast<size_t>(st.card)];
      if (st.resident < 0.95 &&
          (s3_tier_ssd || (cd.vram > 0 && cd.vram <= (20ULL << 30)) || (cd.link_gbs > 0.0 && cd.link_gbs <= 4.5))) {
        act_q8 = true;
      }
    }
    const int n8_rows = (multi_stage || plan::is_high_vram_card(rig.cards[0].vram)) ? 32 : 8;
    const char* bottleneck = (min_res >= plan::kFullResidencyThreshold) ? (rig.cards[0].speed < 0.5 ? "GPU Compute/GDDR" : "GPU HBM BW")
                           : s3_tier_ssd        ? "NVMe SSD + PCIe"
                           : (rig.cards[0].link_gbs <= 3.5 && out.stages[0].miss_ms > 0.1) ? "PCIe x4 Link"
                           : (rig.cards[0].upstream_group >= 0 && out.stages[0].miss_ms > 0.1 && out.stages.back().miss_ms > 0.1) ? "PLX Shared Cap"
                           : (bw_cpu < 50.0)    ? "Host DDR4 BW"
                                                : "PCIe H2D + S3 CPU";
    std::printf("%-41s | %-18s | %-15s | %-10s | pw=%d tv=%d q8=%d R%2d | %6.2f ms    | %s (%s)\n",
                rig.name, split_str_desc.c_str(), regime,
                std::format("{}/{}", ple_ram ? "RAM" : "mmap", lane_on ? "Lane" : "Off").c_str(),
                pw_wave, tail_vram, act_q8 ? 1 : 0, n8_rows, out.token_ms,
                oracle_ok ? "OPTIMAL" : "SUBOPT!", bottleneck);
  }

  // [2] Exhaustive Multi-Dimensional Sweep (Non-Redundant Ledger/APU/Candidate Cells + SplitPlan Stage & S2 spec_stage_bytes Cells + Multi-Card Oracle Topologies)
  int oracle_topologies = 0, oracle_violations = 0;
  int spec_oracle_topologies = 0, spec_oracle_violations = 0;
  const uint64_t vram_opts[] = {12ull<<30, 16ull<<30, 24ull<<30, 32ull<<30, 48ull<<30};
  const double link_opts[] = {3.1, 6.3, 12.4, 24.5};
  const double speed_opts[] = {0.35, 0.85, 1.00};
  auto populate_spec_stage_bytes = [](multi::PlanIn& pin) {
    const int nl = static_cast<int>(pin.layers.size());
    for (const auto& c : pin.cards) {
      for (int a_l = 0; a_l < nl; ++a_l) {
        uint64_t t_scr = 0;
        for (int b_l = a_l + 1; b_l <= nl; ++b_l) {
          t_scr += pin.layers[static_cast<size_t>(b_l - 1)].tree_scratch;
          const uint64_t tree_b = 298'000'000ULL + t_scr;
          const uint64_t mtp_b = (b_l == nl) ? 1'750'000'000ULL : 0ULL;
          pin.spec_stage_bytes[{c.device, a_l, b_l}] = {tree_b, mtp_b};
        }
      }
    }
  };
  for (size_t v0 = 0; v0 < 5; ++v0) {
    for (size_t v1 = 0; v1 < 5; ++v1) {
      for (double l0 : link_opts) {
        for (double l1 : link_opts) {
          for (double s0 : speed_opts) {
            multi::PlanIn in = make_sim_plan_in({
              {0, "c0", vram_opts[v0], l0, s0, 0, (l0 == 6.3 && l1 == 6.3) ? 0 : -1, (l0 == 6.3 && l1 == 6.3) ? 6.3 : 0.0, 70, 825.0, false, "", 0},
              {1, "c1", vram_opts[v1], l1, 1.0, 1, (l0 == 6.3 && l1 == 6.3) ? 0 : -1, (l0 == 6.3 && l1 == 6.3) ? 6.3 : 0.0, 70, 825.0, false, "", 0},
            }, 4096, 1, false, 2);
            const auto out = multi::plan_split(in, {0, 1});
            bool any_full = false;
            const double oms = oracle_best_2_or_3_stage(in, {0, 1}, &any_full);
            ++oracle_topologies;
            if (std::isfinite(oms)) {
              if (!out.fits) ++oracle_violations;
              else {
                const bool out_full = (out.stages[0].expert_vram >= out.stages[0].expert_total &&
                                       out.stages[1].expert_vram >= out.stages[1].expert_total);
                if (any_full && !out_full) ++oracle_violations;
                else if (out.token_ms > oms + 0.35) ++oracle_violations;
              }
            }
          }
        }
      }
    }
  }
  // Exercise S2 spec_stage_bytes paths (S3 worker saturation cap, equal-VRAM latency-variance balance, and K=3 dp_l1_blend)
  for (size_t v0 = 0; v0 < 5; ++v0) {
    for (size_t v1 = 0; v1 < 5; ++v1) {
      for (double l0 : {6.3, 12.4, 24.5}) {
        // 2-stage S2 spec_stage_bytes
        {
          multi::PlanIn sp2 = make_sim_plan_in({
            {0, "s0", vram_opts[v0], l0, 1.0, 0, -1, 0.0, 70, 825.0, false, "", 0},
            {1, "s1", vram_opts[v1], l0, 1.0, 1, -1, 0.0, 70, 825.0, false, "", 0},
          }, 4096, 1, false, 2);
          sp2.host_cpu_bw_gbs = 95.0;
          populate_spec_stage_bytes(sp2);
          const auto out2 = multi::plan_split(sp2, {0, 1});
          bool any_f2 = false;
          const double oms2 = oracle_best_2_or_3_stage(sp2, {0, 1}, &any_f2);
          ++spec_oracle_topologies;
          if (std::isfinite(oms2)) {
            if (!out2.fits) {
              ++spec_oracle_violations;
            } else {
              const bool out_f2 = (out2.stages[0].expert_vram >= out2.stages[0].expert_total &&
                                   out2.stages[1].expert_vram >= out2.stages[1].expert_total);
              if (any_f2 && !out_f2) ++spec_oracle_violations;
              // On symmetric 2x16 GiB spilling with S2 MTP on Stage 1, Stage 0 must take 24..26 layers (not >26 saturation)
              if (vram_opts[v0] == (16ull << 30) && vram_opts[v1] == (16ull << 30)) {
                const int n0 = out2.stages[0].layer_end - out2.stages[0].layer_begin;
                if (n0 < 24 || n0 > 26) ++spec_oracle_violations;
              }
            }
          }
        }
        // 3-stage S2 spec_stage_bytes (exercises dp_l1_blend = true)
        {
          multi::PlanIn sp3 = make_sim_plan_in({
            {0, "s0", vram_opts[v0], l0, 1.0, 0, -1, 0.0, 70, 825.0, false, "", 0},
            {1, "s1", vram_opts[v1], l0, 1.0, 0, -1, 0.0, 70, 825.0, false, "", 0},
            {2, "s2", vram_opts[v1], l0, 1.0, 1, -1, 0.0, 70, 825.0, false, "", 0},
          }, 4096, 1, false, 2);
          sp3.host_cpu_bw_gbs = 120.0;
          populate_spec_stage_bytes(sp3);
          const auto out3 = multi::plan_split(sp3, {0, 1, 2});
          bool any_f3 = false;
          const double oms3 = oracle_best_2_or_3_stage(sp3, {0, 1, 2}, &any_f3);
          ++spec_oracle_topologies;
          if (std::isfinite(oms3)) {
            if (!out3.fits) {
              ++spec_oracle_violations;
            } else {
              const bool out_f3 = (out3.stages[0].expert_vram >= out3.stages[0].expert_total &&
                                   out3.stages[1].expert_vram >= out3.stages[1].expert_total &&
                                   out3.stages[2].expert_vram >= out3.stages[2].expert_total);
              if (any_f3 && !out_f3) ++spec_oracle_violations;
              for (const auto& st : out3.stages) {
                const auto& cd = sp3.cards[static_cast<size_t>(st.card)];
                const SimStageEval se = eval_stage_analytic(sp3, st.card, st.layer_begin, st.layer_end, st.layer_end == 48, 3);
                if (!se.fits || st.expert_vram > cd.vram || st.expert_vram > st.expert_total) ++spec_oracle_violations;
              }
            }
          }
        }
      }
    }
  }

  auto populate_qwen_model_bytes = [](plan::Inputs& p) {
    p.dense = 4'176'000'000ULL;
    p.routed_expert = 50'292'326'400ULL;
    p.ple_table = 28'800'000'000ULL;
    p.token_embd = 700'000'000ULL;
    p.mtp_bytes = 1'900'000'000ULL;
    p.kv_bytes_per_token = 26112ULL;
    p.state_bytes = 123'000'000ULL;
    p.hit_curve = plan::default_hit_curve();
  };
  auto check_ledger_invariants = [](const plan::Inputs& pin, const plan::Result& pres, uint64_t vram_have,
                                    uint64_t ram_have, bool* out_feasible = nullptr) -> bool {
    uint64_t fixed_sum = 0;
    for (const auto& c : pin.cards) {
      const uint64_t cap = std::max<uint64_t>(std::min<uint64_t>(384000000ull, c.vram / 3), c.vram / 4);
      fixed_sum += (c.vram > 0) ? std::min<uint64_t>(pin.per_card_fixed, cap) : pin.per_card_fixed;
    }
    const bool pres_feasible = pres.notes.empty() ||
                               pres.notes.front().find("do not fit in VRAM") == std::string::npos;
    if (out_feasible) *out_feasible = pres_feasible;
    if (vram_have < fixed_sum + pres.one_time) {
      // Infeasible VRAM cell: compute() must flag the note and allocate 0 expert_vram.
      if (pres_feasible || pres.expert_vram != 0) return false;
    } else {
      if (!pres_feasible) return false;
      if (fixed_sum + pres.one_time + pres.expert_vram > vram_have) return false;
    }
    uint64_t igpu_used = 0;
    for (size_t i = 0; i < pin.cards.size(); ++i) {
      if (!pin.cards[i].integrated) continue;
      const uint64_t cap = std::max<uint64_t>(std::min<uint64_t>(384000000ull, pin.cards[i].vram / 3), pin.cards[i].vram / 4);
      const uint64_t cf = (pin.cards[i].vram > 0) ? std::min<uint64_t>(pin.per_card_fixed, cap) : pin.per_card_fixed;
      const uint64_t ev = i < pres.expert_vram_per_card.size() ? pres.expert_vram_per_card[i] : 0ULL;
      if (pres_feasible) {
        const uint64_t non_exp = (pin.cards.size() == 1) ? (cf + pres.one_time) : cf;
        igpu_used += std::min<uint64_t>(pin.cards[i].vram, non_exp + ev);
      }
    }
    const uint64_t usable_ram =
        (pin.ram_available > 0 && pin.ram_available < pin.ram_total)
            ? pin.ram_available
            : (pin.ram_total > pin.ram_reserved ? pin.ram_total - pin.ram_reserved : 0ULL);
    const uint64_t host_cap = usable_ram > igpu_used ? (usable_ram - igpu_used) : 0ULL;
    if (pres.expert_ram + pres.ple_ram > host_cap && pres.expert_ram + pres.ple_ram > ram_have) return false;
    if (pres.expert_vram + pres.expert_ram + pres.expert_ssd != pin.routed_expert) return false;
    if (pres.ple_ram + pres.ple_ssd != pin.ple_table) return false;
    return true;
  };

  // Fault-Injection Self-Test: inject a synthetic over-allocation and an infeasible cell and verify the invariant detector trips.
  bool fault_detector_verified = false;
  {
    plan::Inputs fi_in;
    populate_qwen_model_bytes(fi_in);
    fi_in.ctx = 4096;
    fi_in.requests = 1;
    const uint64_t fi_vram_have = 16ULL << 30;
    const uint64_t fi_ram_have = 64ULL << 30;
    fi_in.cards.push_back({fi_vram_have, "fi"});
    fi_in.ram_total = fi_ram_have;
    fi_in.ram_available = fi_ram_have;
    plan::Result bad_res = plan::compute(fi_in);
    // Trip fixed_sum + one_time + expert_vram <= vram_have (even while expert_vram < vram_have)
    bad_res.expert_vram = fi_vram_have - bad_res.one_time;
    const bool trip_over = !check_ledger_invariants(fi_in, bad_res, fi_vram_have, fi_ram_have);
    // Verify infeasible cell (8 GiB card at 16 requests x 32k ctx) is flagged as !feasible with expert_vram == 0
    plan::Inputs inf_in = fi_in;
    inf_in.cards[0].vram = 8ULL << 30;
    inf_in.ctx = 32768;
    inf_in.requests = 16;
    const plan::Result inf_res = plan::compute(inf_in);
    bool inf_feasible = true;
    const bool inf_ok = check_ledger_invariants(inf_in, inf_res, 8ULL << 30, fi_ram_have, &inf_feasible) && !inf_feasible;
    fault_detector_verified = trip_over && inf_ok;
    std::printf("\nFault-injection self-test: %s\n",
                fault_detector_verified ? "PASS (fixed+one_time+expert_vram detector & infeasible rejection armed)"
                                        : "FAIL (detector did not trip!)");
  }

  const double sweep_vram[] = {8.0, 12.0, 16.0, 20.0, 24.0, 32.0, 48.0, 64.0, 96.0, 144.0};
  const int sweep_stages[] = {1, 2, 4, 8};
  const uint64_t sweep_ram[] = {24, 32, 64, 128, 256};
  const double sweep_avail_frac[] = {0.25, 0.60, 0.90};
  const double sweep_pcie[] = {3.1, 6.3, 12.4, 24.5};
  const bool sweep_ssd[] = {true, false};
  const int sweep_n[] = {1, 2, 4, 8, 16};
  const int sweep_ctx[] = {4096, 16384};
  int total_matrix = 0, feasible_cells = 0, infeasible_cells = 0, matrix_violations = fault_detector_verified ? 0 : 1;
  int split_cells = 0, split_infeasible_cells = 0;
  int apu_asym_cells = 0;

  auto run_ledger_cell = [&](const std::vector<plan::Card>& cards_vec, uint64_t ram_total_b, uint64_t ram_avail_b,
                             int ctx_val, int n_act, bool is_ssd) {
    ++total_matrix;
    uint64_t vram_have = 0;
    for (const auto& c : cards_vec) vram_have += c.vram;
    const uint64_t ram_have = std::min(ram_total_b, ram_avail_b);
    plan::Inputs pin;
    populate_qwen_model_bytes(pin);
    pin.ctx = ctx_val;
    pin.requests = n_act;
    pin.cards = cards_vec;
    pin.ram_total = ram_total_b;
    pin.ram_available = ram_avail_b;
    const plan::Result pres = plan::compute(pin);

    bool cell_feasible = false;
    if (!check_ledger_invariants(pin, pres, vram_have, ram_have, &cell_feasible)) ++matrix_violations;
    if (pres.expert_vram_per_card.size() != pin.cards.size()) ++matrix_violations;
    uint64_t per_card_exp_sum = 0;
    for (size_t ci = 0; ci < pres.expert_vram_per_card.size() && ci < pin.cards.size(); ++ci) {
      per_card_exp_sum += pres.expert_vram_per_card[ci];
      if (pres.expert_vram_per_card[ci] > pin.cards[ci].vram) ++matrix_violations;
    }
    if (per_card_exp_sum != pres.expert_vram) ++matrix_violations;
    if (!cell_feasible) {
      // Also check that "MTP off" candidate never fabricates > vram_have when MTP off makes VRAM feasible
      for (const auto& cand_alt : plan::candidates(pin)) {
        const auto ev_alt = plan::evaluate(pin, cand_alt);
        if (ev_alt.fits && (ev_alt.vram_need > ev_alt.vram_have || ev_alt.ram_need > ev_alt.ram_have)) {
          ++matrix_violations;
        }
      }
      ++infeasible_cells;
      return;
    }
    plan::Candidate cand_v0;
    cand_v0.name = "experts first";
    cand_v0.expert_vram = pres.expert_vram;
    cand_v0.expert_vram_per_card = pres.expert_vram_per_card;
    cand_v0.expert_ram = pres.expert_ram;
    cand_v0.ple_ram = pres.ple_ram;
    cand_v0.ple_row_cache = (pres.ple_ssd > 0);
    plan::BranchInputs pol;
    pol.storage = is_ssd ? plan::Storage::Ssd : plan::Storage::HddOnly;
    const plan::StartupCandidate sc_eval = plan::classify(pin, cand_v0, pol);
    if (!is_ssd && (pres.expert_ssd > 0 || pres.ple_ssd > 0) && sc_eval.feasible) {
      ++matrix_violations;
    }
    // On SSD, if compute() was VRAM-feasible and usable RAM covers integrated non-expert + host_fixed, classify() must not fail RAM budget
    if (is_ssd && !sc_eval.feasible && sc_eval.budget.ram_need > sc_eval.budget.ram_have) {
      std::vector<uint64_t> c_space(pin.cards.size(), 0), c_non_exp(pin.cards.size(), 0);
      int64_t sp_tot = 0, def_tot = 0;
      uint64_t card_fixed_sum = 0;
      bool all_igpu = !pin.cards.empty();
      for (size_t ci = 0; ci < pin.cards.size(); ++ci) {
        const auto& c = pin.cards[ci];
        if (!c.integrated) all_igpu = false;
        const uint64_t cap = std::max<uint64_t>(std::min<uint64_t>(384000000ull, c.vram / 3), c.vram / 4);
        const uint64_t cf = (c.vram > 0) ? std::min<uint64_t>(pin.per_card_fixed, cap) : pin.per_card_fixed;
        card_fixed_sum += cf;
        const double sh = vram_have ? static_cast<double>(c.vram) / static_cast<double>(vram_have) : 0.0;
        const uint64_t co = static_cast<uint64_t>(std::llround(sh * static_cast<double>(pres.one_time)));
        const int64_t sp = static_cast<int64_t>(c.vram) - static_cast<int64_t>(cf) - static_cast<int64_t>(co);
        if (sp < 0) {
          def_tot += -sp;
          c_non_exp[ci] = c.vram;
        } else {
          c_non_exp[ci] = cf + co;
          c_space[ci] = static_cast<uint64_t>(sp);
          sp_tot += sp;
        }
      }
      while (def_tot > 0 && sp_tot > 0) {
        const int64_t prev_sp = sp_tot;
        int64_t abs_b = 0;
        for (size_t ci = 0; ci < pin.cards.size(); ++ci) {
          if (c_space[ci] == 0) continue;
          const int64_t cut = std::min<int64_t>(
              static_cast<int64_t>(c_space[ci]),
              std::max<int64_t>(1, static_cast<int64_t>(std::llround(
                  static_cast<double>(def_tot) * static_cast<double>(c_space[ci]) / static_cast<double>(prev_sp)))));
          const int64_t tk = std::min<int64_t>(cut, def_tot - abs_b);
          c_space[ci] -= static_cast<uint64_t>(tk);
          c_non_exp[ci] += static_cast<uint64_t>(tk);
          abs_b += tk;
          sp_tot -= tk;
          if (abs_b >= def_tot) break;
        }
        def_tot -= abs_b;
        if (abs_b == 0) break;
      }
      uint64_t igpu_non_exp = 0;
      if (all_igpu) {
        igpu_non_exp = card_fixed_sum + pres.one_time;
      } else {
        for (size_t ci = 0; ci < pin.cards.size(); ++ci)
          if (pin.cards[ci].integrated) igpu_non_exp += std::min<uint64_t>(pin.cards[ci].vram, c_non_exp[ci]);
      }
      const uint64_t ram_res_cap = std::max<uint64_t>(std::min<uint64_t>(512000000ull, ram_total_b / 2), (ram_total_b / 30) * 7);
      const uint64_t eff_res = (ram_total_b > 0) ? std::min<uint64_t>(pin.ram_reserved, ram_res_cap) : pin.ram_reserved;
      uint64_t eff_usable = ram_total_b > 0 ? (ram_total_b > eff_res ? ram_total_b - eff_res : 0ULL) : ram_avail_b;
      if (ram_avail_b > 0 && ram_avail_b < eff_usable) eff_usable = ram_avail_b;
      bool noted_igpu_ram = false;
      for (const auto& n_str : pres.notes)
        if (n_str.find("below the integrated GPU's") != std::string::npos) noted_igpu_ram = true;
      if (eff_usable >= igpu_non_exp + pin.host_fixed || !noted_igpu_ram) ++matrix_violations;
    }
    if (!sc_eval.feasible) {
      ++infeasible_cells;
      return;
    }
    if (sc_eval.budget.vram_need > sc_eval.budget.vram_have ||
        sc_eval.budget.ram_need > sc_eval.budget.ram_have) {
      ++matrix_violations;
    }
    ++feasible_cells;
  };

  for (double vram_gb : sweep_vram)
    for (int stg : sweep_stages) {
      if (vram_gb / stg < 8.0) continue;
      const uint64_t card_vram_b = static_cast<uint64_t>((vram_gb / static_cast<double>(stg)) * (1ull << 30));
      const uint64_t vram_have = card_vram_b * static_cast<uint64_t>(stg);
      // Direct SplitPlan budget check on every (vram_gb, stg, bw_link, n_act) stage configuration
      for (double bw_link_sp : sweep_pcie) {
        for (int n_act_sp : sweep_n) {
          ++split_cells;
          std::vector<multi::CardIn> sp_cards;
          std::vector<int> sp_ord;
          for (int s_idx = 0; s_idx < stg; ++s_idx) {
            sp_cards.push_back({s_idx, "sim", card_vram_b, bw_link_sp, 1.0, s_idx % 2, -1, 0.0, 70, 825.0, false, "", 0.0});
            sp_ord.push_back(s_idx);
          }
          multi::PlanIn sp_in = make_sim_plan_in(sp_cards, 4096, n_act_sp, false, stg > 1 ? 2 : 1);
          sp_in.host_cpu_bw_gbs = 65.0;
          const auto sp_out = multi::plan_split(sp_in, sp_ord);
          if (!sp_out.fits) {
            ++split_infeasible_cells;
            continue;
          }
          if (static_cast<int>(sp_out.stages.size()) != stg) ++matrix_violations;
          for (size_t k = 0; k < sp_out.stages.size(); ++k) {
            const auto& st = sp_out.stages[k];
            const auto& cd = sp_in.cards[static_cast<size_t>(st.card)];
            uint64_t dense = (st.layer_end == 48) ? sp_in.head_bytes : 0, state = 0;
            uint64_t tree = sp_in.tree_stage_bytes + (st.layer_begin == 0 ? sp_in.tree_first_bytes : 0) +
                            (st.layer_end == 48 ? sp_in.tree_last_bytes : 0);
            const uint64_t mtp = (st.layer_end == 48) ? sp_in.mtp_last_bytes : 0;
            for (int l = st.layer_begin; l < st.layer_end; ++l) {
              const auto& L = sp_in.layers[static_cast<size_t>(l)];
              dense += L.dense;
              state += L.qsa ? (sp_in.kv_per_qsa_layer + sp_in.indexer_ring_per_qsa_layer) : sp_in.state_per_gdn_layer;
              tree += L.tree_scratch;
            }
            if (st.layer_begin <= sp_in.ple_layer && sp_in.ple_layer < st.layer_end) state += sp_in.ple_history_bytes;
            const uint64_t card_fixed =
                std::min<uint64_t>(sp_in.per_card_fixed,
                                   std::max<uint64_t>(std::min<uint64_t>(384000000ull, cd.vram / 3), cd.vram / 4));
            const uint64_t held = card_fixed + dense + state + tree + mtp + sp_in.per_card_workspace;
            if (held + st.expert_vram > cd.vram || st.expert_vram > st.expert_total) ++matrix_violations;
          }
        }
      }
      std::vector<plan::Card> sym_cards;
      for (int s_idx = 0; s_idx < stg; ++s_idx) sym_cards.push_back({card_vram_b, "sim", false});
      for (uint64_t ram_gb : sweep_ram) {
        uint64_t prev_ram_used = 0;
        bool first_afrac = true;
        for (double afrac : sweep_avail_frac) {
          const uint64_t ram_total_b = ram_gb << 30;
          const uint64_t ram_avail_b = static_cast<uint64_t>(static_cast<double>(ram_total_b) * afrac);
          const uint64_t ram_have = std::min(ram_total_b, ram_avail_b);
          // Verify monotonicity across available RAM fraction at N=1 via real product function vx::plan::compute
          {
            plan::Inputs mono_in;
            populate_qwen_model_bytes(mono_in);
            mono_in.ctx = 4096;
            mono_in.requests = 1;
            mono_in.cards = sym_cards;
            mono_in.ram_total = ram_total_b;
            mono_in.ram_available = ram_avail_b;
            const plan::Result mono_res = plan::compute(mono_in);
            const uint64_t ram_used = mono_res.expert_ram + mono_res.ple_ram;
            if (!check_ledger_invariants(mono_in, mono_res, vram_have, ram_have)) ++matrix_violations;
            if (!first_afrac && ram_used < prev_ram_used) ++matrix_violations;
            prev_ram_used = ram_used;
            first_afrac = false;
          }
          for (int ctx_val : sweep_ctx)
            for (bool is_ssd : sweep_ssd)
              for (int n_act : sweep_n)
                run_ledger_cell(sym_cards, ram_total_b, ram_avail_b, ctx_val, n_act, is_ssd);
        }
      }
    }

  // APU (integrated=true), mixed iGPU+dGPU, and asymmetric multi-dGPU ledger/classify sweep
  const std::vector<std::vector<plan::Card>> special_topos = {
      {{16ULL << 30, "apu-16G", true}},
      {{24ULL << 30, "apu-24G", true}},
      {{48ULL << 30, "apu-48G", true}},
      {{96ULL << 30, "apu-96G", true}},
      {{8ULL << 30, "igpu-8G", true}, {16ULL << 30, "dgpu-16G", false}},
      {{16ULL << 30, "igpu-16G", true}, {24ULL << 30, "dgpu-24G", false}},
      {{12ULL << 30, "dgpu-12G", false}, {24ULL << 30, "dgpu-24G", false}},
      {{16ULL << 30, "dgpu-16G", false}, {32ULL << 30, "dgpu-32G", false}},
      {{16ULL << 30, "dgpu-16G-0", false}, {16ULL << 30, "dgpu-16G-1", false}, {32ULL << 30, "dgpu-32G", false}},
  };
  for (const auto& sp_topo : special_topos) {
    for (uint64_t ram_gb : sweep_ram) {
      for (double afrac : sweep_avail_frac) {
        const uint64_t ram_total_b = ram_gb << 30;
        const uint64_t ram_avail_b = static_cast<uint64_t>(static_cast<double>(ram_total_b) * afrac);
        for (int ctx_val : sweep_ctx)
          for (bool is_ssd : sweep_ssd)
            for (int n_act : sweep_n) {
              ++apu_asym_cells;
              run_ledger_cell(sp_topo, ram_total_b, ram_avail_b, ctx_val, n_act, is_ssd);
            }
      }
    }
  }

  std::printf("\n[2] Planner & Budget Sweep Summary [calculated]:\n");
  std::printf("  - Representative real-world rigs tested : %zu (failures: %d)\n", std::size(rigs), rig_failures);
  std::printf("  - Asymmetric 2-card DP vs Brute-Force   : %d topologies (violations: %d)\n", oracle_topologies, oracle_violations);
  std::printf("  - S2 spec_stage_bytes 2/3-card sweep    : %d topologies (violations: %d)\n", spec_oracle_topologies, spec_oracle_violations);
  std::printf("  - SplitPlan stage VRAM budget sweep     : %d cells (infeasible: %d)\n", split_cells, split_infeasible_cells);
  std::printf("  - Non-redundant Ledger/APU/Asym sweep   : %d cells (incl. %d APU/mixed/asym; feasible: %d, infeasible: %d, violations: %d)\n",
              total_matrix, apu_asym_cells, feasible_cells, infeasible_cells, matrix_violations);

  // [3] Analytic Cost-Model Regret & +-30% Parameter Perturbation Table across all 21 rigs (1 to 8 cards)
  std::printf("\n[3] Analytic Cost-Model Regret & +-30%% Parameter Perturbation Table (DP Planner vs Unconstrained Cut Enumeration [calculated]):\n");
  std::printf("%-41s | %-10s | %-10s | %-12s | %-15s\n",
              "Hardware Configuration", "Planner ms", "Oracle ms", "Nom Regret %", "Worst +-30% Regret");
  std::printf("------------------------------------------+------------+------------+--------------+-----------------\n");

  double sum_nom_regret = 0.0, max_nom_regret = 0.0, global_worst_pert_regret = 0.0;
  int n_regret_rigs = 0;
  const double mults[3] = {0.70, 1.00, 1.30};

  auto eval_subset_oracle = [&](const multi::PlanIn& pin_eval, const std::vector<int>& fallback_ord, bool* out_full) -> double {
    bool any_full = false;
    double best_full = std::numeric_limits<double>::infinity();
    double best_any = std::numeric_limits<double>::infinity();
    const int n_cards = static_cast<int>(pin_eval.cards.size());
    auto try_ord = [&](const std::vector<int>& ord) {
      bool bf_full = false;
      const double bf_ms = oracle_best_2_or_3_stage(pin_eval, ord, &bf_full);
      if (std::isfinite(bf_ms)) {
        best_any = std::min(best_any, bf_ms);
        if (bf_full) {
          any_full = true;
          best_full = std::min(best_full, bf_ms);
        }
      }
    };
    for (int i = 0; i < n_cards; ++i) try_ord({i});
    for (int i = 0; i < n_cards; ++i)
      for (int j = 0; j < n_cards; ++j)
        if (i != j) try_ord({i, j});
    if (n_cards <= 4) {
      for (int i = 0; i < n_cards; ++i)
        for (int j = 0; j < n_cards; ++j)
          for (int k = 0; k < n_cards; ++k)
            if (i != j && j != k && i != k) try_ord({i, j, k});
    }
    if (n_cards >= 4 && fallback_ord.size() >= 2) {
      std::vector<std::vector<int>> cand_ords = {fallback_ord};
      std::vector<int> ord_asc = fallback_ord, ord_desc = fallback_ord;
      std::stable_sort(ord_asc.begin(), ord_asc.end(), [&](int a_i, int b_i) {
        return pin_eval.cards[static_cast<size_t>(a_i)].vram < pin_eval.cards[static_cast<size_t>(b_i)].vram;
      });
      std::stable_sort(ord_desc.begin(), ord_desc.end(), [&](int a_i, int b_i) {
        return pin_eval.cards[static_cast<size_t>(a_i)].vram > pin_eval.cards[static_cast<size_t>(b_i)].vram;
      });
      if (ord_asc != fallback_ord) cand_ords.push_back(ord_asc);
      if (ord_desc != fallback_ord && ord_desc != ord_asc) cand_ords.push_back(ord_desc);

      const int NL = static_cast<int>(pin_eval.layers.size());
      for (const auto& eval_ord : cand_ords) {
        const int K = static_cast<int>(eval_ord.size());
        auto record_cuts = [&](const std::vector<int>& cuts) {
          bool all_f = false;
          const double tot = eval_cuts_analytic_ms(pin_eval, eval_ord, cuts, &all_f);
          if (!std::isfinite(tot)) return;
          best_any = std::min(best_any, tot);
          if (all_f) {
            any_full = true;
            best_full = std::min(best_full, tot);
          }
        };
        if (K == 4) {
          for (int s1 = 8; s1 <= 16; ++s1)
            for (int s2 = s1 + 7; s2 <= 31; ++s2)
              for (int s3 = s2 + 7; s3 < NL; ++s3)
                record_cuts({0, s1, s2, s3, NL});
        } else if (K >= 2) {
          double v_front_sum = 0.0;
          for (int k = 0; k + 1 < K; ++k)
            v_front_sum += static_cast<double>(pin_eval.cards[static_cast<size_t>(eval_ord[static_cast<size_t>(k)])].vram);
          for (int tail_len = 2; tail_len <= std::min(16, NL - (K - 1)); ++tail_len) {
            const int front_nl = NL - tail_len;
            std::vector<int> cuts(static_cast<size_t>(K + 1), 0);
            double acc = 0.0;
            for (int k = 0; k + 1 < K; ++k) {
              cuts[static_cast<size_t>(k)] =
                  std::clamp(static_cast<int>(std::llround(acc / std::max(1.0, v_front_sum) * front_nl)), k, front_nl - (K - 1 - k));
              acc += static_cast<double>(pin_eval.cards[static_cast<size_t>(eval_ord[static_cast<size_t>(k)])].vram);
            }
            cuts[static_cast<size_t>(K - 1)] = front_nl;
            cuts[static_cast<size_t>(K)] = NL;
            record_cuts(cuts);
          }
        }
      }
    }
    if (out_full) *out_full = any_full;
    return any_full ? best_full : best_any;
  };

  for (const auto& rig : rigs) {
    multi::PlanIn base_in = make_sim_plan_in(rig.cards, rig.ctx, 1, false, rig.sockets);
    base_in.host_cpu_bw_gbs = rig.bw_cpu_raw * (rig.sockets > 1 ? 0.78 : 1.0);
    std::vector<int> full_ord(rig.cards.size());
    for (size_t i = 0; i < rig.cards.size(); ++i) full_ord[i] = static_cast<int>(i);

    std::vector<int> auto_ord = multi::select_auto_stages(base_in);
    if (auto_ord.empty()) auto_ord = full_ord;
    const auto chosen_plan = multi::plan_split(base_in, auto_ord);
    if (!chosen_plan.fits) continue;

    bool nom_any_full = false;
    const double oracle_ms = eval_subset_oracle(base_in, auto_ord, &nom_any_full);

    const double nom_regret_pct =
        (std::isfinite(oracle_ms) && oracle_ms > 0.0)
            ? std::max(0.0, (chosen_plan.token_ms - oracle_ms) / oracle_ms * 100.0)
            : 0.0;
    sum_nom_regret += nom_regret_pct;
    max_nom_regret = std::max(max_nom_regret, nom_regret_pct);
    ++n_regret_rigs;

    double worst_pert_regret_pct = nom_regret_pct;
    for (double m_cpu : mults) {
      for (double m_link : mults) {
        for (double m_hit : mults) {
          multi::PlanIn pert_in = base_in;
          pert_in.host_cpu_bw_gbs = base_in.host_cpu_bw_gbs * m_cpu;
          for (auto& c : pert_in.cards) {
            c.link_gbs *= m_link;
            if (c.upstream_cap_gbs > 0.0) c.upstream_cap_gbs *= m_link;
          }
          for (auto& pt : pert_in.hit) {
            if (pt.first > 0.0 && pt.first < 1.0) {
              pt.second = std::clamp(1.0 - (1.0 - pt.second) * m_hit, 0.0, 1.0);
            }
          }
          // Evaluate the fixed nominal stage cuts (chosen_plan) on the perturbed hardware (pert_in)
          // versus the re-optimized subset & stage cuts under pert_in.
          std::vector<int> pert_ord = multi::select_auto_stages(pert_in);
          if (pert_ord.empty()) pert_ord = auto_ord;
          const auto pert_reopt = multi::plan_split(pert_in, pert_ord);
          if (!pert_reopt.fits) continue;
          std::vector<int> nom_ord, nom_cuts;
          nom_cuts.push_back(0);
          for (const auto& st_nom : chosen_plan.stages) {
            nom_ord.push_back(st_nom.card);
            nom_cuts.push_back(st_nom.layer_end);
          }
          const double nom_cuts_on_pert_ms = eval_cuts_analytic_ms(pert_in, nom_ord, nom_cuts);
          if (!std::isfinite(nom_cuts_on_pert_ms)) continue;
          std::vector<int> reopt_ord, reopt_cuts;
          reopt_cuts.push_back(0);
          for (const auto& st_ro : pert_reopt.stages) {
            reopt_ord.push_back(st_ro.card);
            reopt_cuts.push_back(st_ro.layer_end);
          }
          const double reopt_analytic_ms = eval_cuts_analytic_ms(pert_in, reopt_ord, reopt_cuts);
          bool pert_any_full = false;
          const double pert_oracle_ms = eval_subset_oracle(pert_in, pert_ord, &pert_any_full);
          const double pert_best_ms = std::min(reopt_analytic_ms, pert_oracle_ms);
          if (!std::isfinite(pert_best_ms) || pert_best_ms <= 0.0) continue;
          const double reg_pct = std::max(0.0, (nom_cuts_on_pert_ms - pert_best_ms) / pert_best_ms * 100.0);
          worst_pert_regret_pct = std::max(worst_pert_regret_pct, reg_pct);
        }
      }
    }
    global_worst_pert_regret = std::max(global_worst_pert_regret, worst_pert_regret_pct);
    std::printf("%-41s | %7.2f ms | %7.2f ms | %10.2f %% | %13.2f %%\n",
                rig.name, chosen_plan.token_ms, oracle_ms, nom_regret_pct, worst_pert_regret_pct);
  }
  const double mean_nom_regret = n_regret_rigs > 0 ? (sum_nom_regret / static_cast<double>(n_regret_rigs)) : 0.0;
  std::printf("------------------------------------------+------------+------------+--------------+-----------------\n");
  std::printf("  Summary (%d rigs, 1..8 cards)           : mean regret %.2f %%, max regret %.2f %%, worst +-30%% regret %.2f %%\n",
              n_regret_rigs, mean_nom_regret, max_nom_regret, global_worst_pert_regret);

  (void)a;
  return (rig_failures == 0 && oracle_violations == 0 && spec_oracle_violations == 0 && matrix_violations == 0) ? 0 : 1;
}

// ---- dequant (test hook) ------------------------------------------------------------------------
// Writes rows [row0, row0 + nrows) of a tensor as raw fp32 (row = ne0 elements) for cross-checks.
int cmd_dequant(const Args& a) {
  if (a.pos.size() < 5) fail("usage: vx dequant <model.gguf> <tensor> <row0> <nrows> <out.f32>");
  const auto mf = gguf::ModelFiles::open(utf8_path(a.pos[0]));
  if (mf.is_fitq()) fail("dequant: FITQ 1.0 containers are not supported by raw GGUF row dequant");
  const auto* t = mf.tensor(a.pos[1]);
  if (!t) fail("no tensor {}", a.pos[1]);
  const int64_t row0 = parse_strict_i64(a.pos[2], "row0");
  const int64_t nrows = parse_strict_i64(a.pos[3], "nrows");
  if (t->shape.empty() || t->shape[0] == 0) fail("tensor {} has empty or zero-width shape", t->name);
  const int64_t ne0 = static_cast<int64_t>(t->shape[0]);
  const int64_t total_rows = static_cast<int64_t>(t->n_elems / t->shape[0]);
  if (row0 < 0 || nrows <= 0 || row0 > total_rows || nrows > total_rows - row0)
    fail("rows {}..{} outside 0..{}", row0, row0 + nrows, total_rows);
  if (static_cast<uint64_t>(ne0) > std::numeric_limits<size_t>::max() / sizeof(float) / static_cast<uint64_t>(nrows))
    fail("dequant output size overflows memory for {} x {}", nrows, ne0);
  std::vector<float> buf(static_cast<size_t>(ne0) * static_cast<size_t>(nrows));
  if (quant::dequant_l4_supported(t->type)) {
    const uint8_t* mat = mf.tensor_data(*t);
    for (int64_t r = 0; r < nrows; ++r)
      quant::dequant_row_l4(t->type, mat, row0 + r, buf.data() + r * ne0, ne0);
  } else {
    const auto row_bytes = ggml_tensor_bytes(t->type, static_cast<uint64_t>(ne0));
    if (!row_bytes) fail("{}: rows of {} elements are not whole blocks of {}", t->name, ne0, ggml_type_name(t->type));
    const uint8_t* base = mf.tensor_data(*t) + static_cast<uint64_t>(row0) * *row_bytes;
    for (int64_t r = 0; r < nrows; ++r)
      quant::dequant_row(t->type, base + static_cast<uint64_t>(r) * *row_bytes, buf.data() + r * ne0, ne0);
  }
  std::ofstream f(utf8_path(a.pos[4]), std::ios::binary);
  if (!f) fail("cannot write {}", a.pos[4]);
  f.write(reinterpret_cast<const char*>(buf.data()), static_cast<std::streamsize>(buf.size() * sizeof(float)));
  if (!f) fail("write failed for {}", a.pos[4]);
  std::printf("%s %s: rows %lld..%lld of %lld x %lld -> %s\n", t->name.c_str(), std::string(ggml_type_name(t->type)).c_str(),
              static_cast<long long>(row0), static_cast<long long>(row0 + nrows), static_cast<long long>(total_rows),
              static_cast<long long>(ne0), a.pos[4].c_str());
  return 0;
}

void usage() {
  std::printf(
      "vx — " CX_BRAND_NAME "\n"
      "  vx inspect <model.gguf> [--json FILE]          model files: tensors, roles, bytes\n"
      "  vx probe [--no-mem] [--no-link] [--no-gpu] [--cpus LIST] [--model PATH] [--json FILE] [--remeasure]\n"
      "  vx plan <model.gguf> [--cards 32,16|2x16 --ram GB] [--probe] [--notice] [--ctx N] [--kv f16|k32|f32|i8|q4] [--mtp-gb X] [--bw-cpu GB/s]\n"
      "  vx stage-plan <model.gguf> --cards D0,D1,.. | --what-if 16x8,32x8,.. [--max-context N] [--max-requests N] [--keep K]\n"
      "  vx stage-trial <model.gguf> --cards D0,D1,.. --prompts FILE[,..] [--bench N] [--keep K] [--choice-out FILE]\n"
      "  vx split <model.gguf> [--stages auto|0,1] [--split auto] [--parallel auto|pp|tp_ep|hybrid] [--kv f16|k32|f32|i8|q4]\n"
      "  vx run <model.gguf> --prompts FILE[,..] [--gen N] [--batch] [--bench N] [--stages 0,1] [--kv f16|k32|f32|i8|q4]\n"
      "  vx gpu-kcheck <model.gguf> [--device D] [--rows N]\n"
      "  vx serve <model.gguf> [--host 127.0.0.1] [--port 8080] [--drafter <vxd>] [--kv f16|k32|f32|i8|q4] [--max-active N]\n"
      "  vx chat <model.gguf> [--drafter <vxd>] [--kv f16|k32|f32|i8|q4] [--system <text>] [--max-tokens <N>]\n"
      "  vx bench [<model.gguf> | --backend mock] [--n 1,2,4,8] [--max-tokens N] [--mode default|exact|reproducible]\n"
      "  vx ctl <status|sleep|wake|cancel ID> [--url http://127.0.0.1:8080/v1] [--api-key K]\n"
      "  vx fetch-mtp <out-dir> [--yes] [--check] [--no-hf-token] [--conns N] [--python PATH] [--tool PATH]\n"
      "  vx export-tokenizer <model.gguf> <out-dir>\n"
      "  vx ref <model.gguf> --tokens ID,... | --tokens-file FILE [--gen N] [--logits-out FILE]\n"
      "  vx sim                                         full-system hardware & policy optimality simulator\n"
      "  vx pull [<preset|owner/repo>] [--list] [--dir DIR] [--check] [--yes]\n"
      "  vx env [--json FILE|-]                         list supported public VX_* environment variables\n"
      "  vx version | --version | -V\n");
}

int cmd_env(const Args& a) {
  if (!a.pos.empty()) fail("vx env: unexpected positional argument '{}'", a.pos.front());
  for (const auto& [k, _] : a.opt) {
    if (k != "json") fail("vx env: unsupported option '--{}'", k);
  }
  if (a.has("json")) {
    const std::string out_path = a.get("json");
    if (out_path.empty()) fail("vx env --json: output path must not be empty");
    JsonWriter j;
    j.begin_object().key("version").value(std::string(VX_VERSION_STR)).key("env_vars").begin_array();
    for (const auto& ev : vx::kPublicEnvVars) {
      const std::string name_str(ev.name);
      const auto cur = vx::platform::env_utf8(name_str.c_str());
      const bool is_set = cur.has_value() && !cur->empty();
      j.begin_object()
          .key("name").value(name_str)
          .key("default").value(std::string(ev.default_val))
          .key("category").value(std::string(ev.category))
          .key("summary").value(std::string(ev.summary))
          .key("set").value(is_set);
      if (is_set) {
        j.key("value").value(ev.secret ? std::string("<redacted>") : *cur);
      }
      j.end_object();
    }
    j.end_array().end_object();
    if (out_path == "-") {
      std::printf("%s\n", j.str().c_str());
    } else {
      write_file(out_path, j.str());
      std::printf("wrote %s\n", out_path.c_str());
    }
    return 0;
  }
  std::printf("%-26s %-10s %-18s %-14s %s\n", "VARIABLE", "CATEGORY", "DEFAULT", "CURRENT", "DESCRIPTION");
  for (const auto& ev : vx::kPublicEnvVars) {
    const std::string name_str(ev.name);
    const auto cur = vx::platform::env_utf8(name_str.c_str());
    const bool is_set = cur.has_value() && !cur->empty();
    const std::string cur_s = !is_set ? "(unset)" : (ev.secret ? "<redacted>" : *cur);
    const std::string def_s = ev.default_val.empty() ? "(unset)" : std::string(ev.default_val);
    std::printf("%-26s %-10s %-18s %-14s %.*s\n",
                name_str.c_str(),
                std::string(ev.category).c_str(),
                def_s.c_str(),
                cur_s.c_str(),
                static_cast<int>(ev.summary.size()), ev.summary.data());
  }
  return 0;
}

}  // namespace

int main(int argc, char** argv) {
#if defined(_WIN32)
  SetConsoleCP(CP_UTF8);
  SetConsoleOutputCP(CP_UTF8);
  std::vector<std::string> u8_args;
  std::vector<char*> u8_argv;
  int wargc = 0;
  if (LPWSTR* wargv = CommandLineToArgvW(GetCommandLineW(), &wargc)) {
    u8_args.reserve(static_cast<size_t>(wargc));
    u8_argv.reserve(static_cast<size_t>(wargc) + 1);
    for (int i = 0; i < wargc; ++i) {
      const int n = WideCharToMultiByte(CP_UTF8, 0, wargv[i], -1, nullptr, 0, nullptr, nullptr);
      std::string s(n > 0 ? static_cast<size_t>(n - 1) : 0, '\0');
      if (n > 1) WideCharToMultiByte(CP_UTF8, 0, wargv[i], -1, s.data(), n, nullptr, nullptr);
      u8_args.push_back(std::move(s));
    }
    LocalFree(wargv);
    for (auto& s : u8_args) u8_argv.push_back(s.data());
    u8_argv.push_back(nullptr);
    argc = static_cast<int>(u8_args.size());
    argv = u8_argv.data();
  }
#endif
  vx::platform::ensure_cuda_runtime_env();
  if (argc < 2) {
    usage();
    return 1;
  }
  const std::string cmd = argv[1];
  if (cmd == "-h" || cmd == "--help" || cmd == "help") {
    usage();
    return 0;
  }
  if (cmd == "--version" || cmd == "-V") {
    std::printf("%s %s (%s)\n", CX_BRAND_NAME, VX_VERSION_STR, vx::platform::build_id());
    return 0;
  }
  {
    bool s6 = cmd == "serve" || cmd == "chat" || cmd == "ctl" || cmd == "bench" || cmd == "pull" || cmd == "fetch-mtp" || cmd == "export-tokenizer";
    bool plan_notice_on = false;
    bool plan_notice_invalid = false;
    bool probe_has_json_file = false;
    bool probe_has_partial = false;
    bool probe_has_remeasure = false;
    for (int k = 2; k < argc; ++k) {
      const std::string ak(argv[k]);
      if (cmd == "plan") {
        if (ak == "--notice") {
          plan_notice_on = true;
        } else if (ak.rfind("--notice=", 0) == 0) {
          std::string lv = ak.substr(9);
          for (char& ch : lv) ch = static_cast<char>(std::tolower(static_cast<unsigned char>(ch)));
          if (lv == "1" || lv == "true" || lv == "on") plan_notice_on = true;
          else if (lv == "0" || lv == "false" || lv == "off") plan_notice_on = false;
          else plan_notice_invalid = true;  // route invalid value to uniform flag validator
        }
      }
      if (cmd == "probe") {
        if (ak == "--remeasure") probe_has_remeasure = true;
        if (ak == "--json" || ak.rfind("--json=", 0) == 0) probe_has_json_file = true;
        if (ak == "--no-mem" || ak == "--no-link" || ak == "--no-gpu" || ak == "--cpus" || ak.rfind("--cpus=", 0) == 0) probe_has_partial = true;
      }
    }
    if (cmd == "plan" && (plan_notice_on || plan_notice_invalid)) s6 = true;
    if (cmd == "probe" && !probe_has_json_file && (probe_has_remeasure || !probe_has_partial)) s6 = true;
#if defined(VX_HAVE_CUDA)
    if (s6) return vx::serve::command(cmd, argc, argv, vx::serve::gpu_hooks());
#else
    if (s6) return vx::serve::command(cmd, argc, argv, nullptr);
#endif
  }
  try {
    static const std::set<std::string> known_cmds = {
        "inspect", "probe", "plan", "dequant", "ref", "sim", "env", "version"
#if defined(VX_HAVE_CUDA)
        , "split", "run", "gpu-kcheck", "stage-plan", "stage-trial"
#endif
    };
    if (!known_cmds.count(cmd)) {
      std::fprintf(stderr, "vx: unknown subcommand '%s'\n", cmd.c_str());
      usage();
      return 1;
    }
    const std::set<std::string> flags = {"no-mem", "no-link", "no-gpu", "no-prefill", "probe", "remeasure", "tensors", "lookahead", "skip-renorm", "batch", "check-invariance", "timing", "synthetic", "registry", "stage2", "ple-map", "drop-file-cache", "allow-hdd", "notice", "help"};
    const Args a = parse(argc, argv, 2, flags);
    if (a.has("help")) {
      usage();
      return 0;
    }
    if (a.has("mode")) {
      (void)vx::kern::parse_mode_preset(a.get("mode"), "--mode");
    }
    if (a.has("kv")) {
      const std::string kv_str = a.get("kv");
      if (!kv_str.empty() && kv_str != "auto" && !vx::parse_kv_mode(kv_str).has_value()) {
        fail("--kv {}: expected f16, k32, f32, i8, q4, or auto", kv_str);
      }
    }
    if (a.has("opt-in") || a.has("disable")) {
      vx::kern::validate_selection_csv(a.get("opt-in"), a.has("opt-in"), a.get("disable"), a.has("disable"));
    }
    if (cmd == "inspect") return cmd_inspect(a);
    if (cmd == "probe") return cmd_probe(a);
    if (cmd == "plan") return cmd_plan(a);
    if (cmd == "dequant") return cmd_dequant(a);
    if (cmd == "ref") return cmd_ref(a);
    if (cmd == "sim") return cmd_sim(a);
    if (cmd == "env") return cmd_env(a);
#if defined(VX_HAVE_CUDA)
    if (cmd == "split") {
      const int rc = vx::gpu_command("split", a.pos, a.opt);
      return rc >= 0 ? rc : vx::gpu_command("stage-plan", a.pos, a.opt);
    }
    if (cmd == "run" || cmd == "gpu-kcheck" || cmd == "stage-plan" || cmd == "stage-trial") return vx::gpu_command(cmd, a.pos, a.opt);
#endif
    if (cmd == "version") {
      std::printf("%s %s (%s)\n", CX_BRAND_NAME, VX_VERSION_STR, vx::platform::build_id());
      return 0;
    }
    usage();
    return 1;
  } catch (const std::exception& e) {
    std::fprintf(stderr, "vx: %s\n", e.what());
    return 1;
  }
}
