// Serving GPU backend (CUDA builds): implements the Backend interface (backend.h) over spec::SpecEngine (speculative
// verify windows, optional MTP drafter, and device-side tree sampler) on gpu::Engine, plus per-slot state snapshot
// helpers (engine_hooks.h). One decode window executes: draft -> verify (device walk, or host reference sampler when
// DRY is active) -> sampler-state commit -> SpecEngine::commit.
#include <cuda_runtime.h>
#include <algorithm>
#include <atomic>
#include <cctype>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <format>
#include <fstream>
#include <limits>
#include <map>
#include <mutex>
#include <new>
#include <set>
#include <sstream>
#include <string_view>
#include <type_traits>

#if defined(_WIN32)
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#elif defined(__linux__)
#include <unistd.h>
#endif

#include "core/error.h"
#include "core/ggml_types.h"
#include "core/kv_mode.h"
#include "gguf/gguf.h"
#include "kern/registry.h"
#include "mistral5/mistral5_engine.h"
#include "model/qwen4exp.h"
#include "offload/ssd_regime.h"
#include "plan/hw_profile.h"
#include "plan/ledger.h"
#include "plan/vram_budget.h"
#include "plan/vram_plan_cli.h"
#include "platform/platform.h"
#include "platform/ram_probe.h"
#include "prefill/host_plan.h"
#include "probe/probe.h"
#include "serve/backend.h"
#include "serve/cli.h"
#include "serve/engine_hooks.h"
#include "serve/selection_opts.h"
#include "serve/sha256.h"
#include "multi/multi_engine.h"
#include "multi/split_plan.h"
#include "spec/dflash2_bridge.h"
#include "spec/dflash2_pin.h"
#include "spec/lang_guard.h"
#include "spec/pipeline_caller.h"
#include "spec/spec_engine.h"
#include "vision/vision_model.h"
#include "tier/slot_state_store.h"

namespace vx::serve {
namespace {

using Opt = std::map<std::string, std::string>;
std::string get(const Opt& o, const std::string& k, const std::string& d) {
  auto it = o.find(k);
  return it == o.end() ? d : it->second;
}
std::vector<std::string> split(const std::string& s, char c) {
  std::vector<std::string> out;
  std::stringstream ss(s);
  std::string x;
  while (std::getline(ss, x, c))
    if (!x.empty()) out.push_back(x);
  return out;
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

void parse_cpu_list(const std::string& cs, const char* flag, std::vector<int>& out) {
  constexpr int kMaxCpuId = 65535;
  constexpr size_t kMaxExpandedCpus = 4096;
  for (const auto& part : split(cs, ',')) {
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
}
double ms_since(std::chrono::steady_clock::time_point t0) {
  return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
}

int resolve_gpu_token(const std::string& raw, const std::vector<probe::GpuInfo>& gpus) {
  return plan::resolve_gpu_token_strict(raw, gpus, "--device/--stages");
}

std::filesystem::path utf8_path(std::string_view s) {
  return std::filesystem::path(std::u8string_view(reinterpret_cast<const char8_t*>(s.data()), s.size()));
}

std::string path_to_utf8(const std::filesystem::path& p) {
  const auto u8 = p.u8string();
  return std::string(reinterpret_cast<const char*>(u8.data()), u8.size());
}

std::filesystem::path executable_dir() {
#if defined(_WIN32)
  std::wstring buf(MAX_PATH, L'\0');
  for (;;) {
    const DWORD n = ::GetModuleFileNameW(nullptr, buf.data(), static_cast<DWORD>(buf.size()));
    if (n == 0) return {};
    if (n < buf.size() - 1) {
      buf.resize(n);
      return std::filesystem::path(buf).parent_path();
    }
    if (buf.size() >= 32768) return {};
    buf.resize(buf.size() * 2);
  }
#elif defined(__linux__)
  char buf[4096];
  const ssize_t n = ::readlink("/proc/self/exe", buf, sizeof(buf) - 1);
  if (n > 0) {
    buf[n] = '\0';
    return utf8_path(std::string_view(buf, static_cast<size_t>(n))).parent_path();
  }
  return {};
#else
  return {};
#endif
}

template <typename SE>
int query_spec_kv_free_pages(const SE& se) {
  if constexpr (requires { se.kv_free_pages(); }) {
    return se.kv_free_pages();
  } else {
    (void)se;
    return -1;
  }
}

template <typename SE>
int query_spec_kv_total_pages(const SE& se) {
  if constexpr (requires { se.kv_total_pages(); }) {
    return se.kv_total_pages();
  } else {
    (void)se;
    return -1;
  }
}

template <typename SE>
int query_spec_kv_pages_needed(const SE& se, int slot, size_t cur_len, size_t add_len, int page_tokens) {
  if constexpr (requires { se.kv_pages_needed(slot, cur_len, add_len); }) {
    return se.kv_pages_needed(slot, cur_len, add_len);
  } else {
    (void)se;
    (void)slot;
    const size_t pt = static_cast<size_t>(std::max(1, page_tokens));
    return static_cast<int>((cur_len + add_len + pt - 1) / pt - (cur_len + pt - 1) / pt);
  }
}

template <typename VI>
void set_verify_suppress_overlap(VI& vi, bool suppress) {
  if constexpr (requires { vi.suppress_overlap = suppress; }) {
    vi.suppress_overlap = suppress;
  } else {
    (void)vi;
    (void)suppress;
  }
}

uint64_t effective_vram_budget(uint64_t phys_vram, uint64_t vram_free, const std::string& driver_model, int dev_idx,
                               bool* sim_applied_out = nullptr) {
  return plan::effective_card_vram_budget(phys_vram, vram_free, driver_model, dev_idx, sim_applied_out);
}

uint64_t tier_vram_for_device(uint64_t phys_vram, int dev_idx) {
  const uint64_t sim_b = gpu::sim_vram_bytes_for_device(dev_idx, phys_vram);
  return (sim_b > 0 && sim_b != phys_vram) ? sim_b : phys_vram;
}

probe::Result load_cached_hw_probe(std::vector<int> req_devs = {}) {
  static std::mutex mu;
  static std::map<std::vector<int>, probe::Result> cached_by_devs;
  std::sort(req_devs.begin(), req_devs.end());
  req_devs.erase(std::unique(req_devs.begin(), req_devs.end()), req_devs.end());
  const char* no_cache_a = std::getenv("VX_NO_PROBE_CACHE");
  const char* no_cache_b = std::getenv("VX_PROBE_NOCACHE");
  const bool nocache = (no_cache_a && std::string_view(no_cache_a) == "1") ||
                       (no_cache_b && std::string_view(no_cache_b) == "1");
  std::lock_guard<std::mutex> lk(mu);
  if (!nocache) {
    if (auto it_all = cached_by_devs.find({}); it_all != cached_by_devs.end()) return it_all->second;
    if (auto it = cached_by_devs.find(req_devs); it != cached_by_devs.end()) return it->second;
  }
  probe::Options po;
  po.measure_memory = true;
  po.measure_links = true;
  po.devices = req_devs;
  probe::Result res;
  if (nocache) {
    res = probe::probe_host(po);
    probe::probe_gpus(res, po);
    res.fingerprint = probe::fingerprint(res);
  } else {
    res = probe::load_or_run_cached(po, &probe::probe_gpus);
    cached_by_devs[req_devs] = res;
  }
  return res;
}

int resolve_short_prefill_cap(spec::SpecEngine& se) {
  const char* s = std::getenv("VX_PF_SHORT_MAX");
  if (s && *s) return std::max(0, std::atoi(s));
  return se.recommended_short_prefill_cap();
}

class GpuBackend final : public Backend {
 public:
  GpuBackend(const gguf::ModelFiles& mf, const model::ModelBinding& mb, const Opt& o, std::string& notes) {
    Opt eff_opts = o;
    plan::normalize_cli_gpu_selection_opts(eff_opts);
    gpu::Config c;
    const bool pin_slots = eff_opts.count("slots") > 0 || eff_opts.count("requests") > 0;
    const bool pin_ctx = eff_opts.count("ctx") > 0 || eff_opts.count("max-context") > 0;
    const bool pin_device = eff_opts.count("device") > 0;
    const bool pin_prefill = eff_opts.count("no-prefill") > 0 || eff_opts.count("prefill-ws-mb") > 0;
    constexpr int kMaxSlots = 4096;
    constexpr int kMaxRows = 65536;
    int slots = parse_strict_int(get(eff_opts, "slots", get(eff_opts, "requests", "8")), "--slots");
    if (slots < 1 || slots > kMaxSlots) fail("--slots {}: expected in [1, {}]", slots, kMaxSlots);
    const int initial_slots_req = slots;
    c.device = 0;
    c.max_requests = slots;
    c.max_context = parse_strict_int(get(eff_opts, "ctx", get(eff_opts, "max-context", "8192")), "--ctx");
    if (c.max_context < 2) fail("--ctx {}: expected >= 2", c.max_context);
    const int initial_ctx_req = c.max_context;
    const bool explicit_rows = eff_opts.count("engine-rows") > 0 || eff_opts.count("rows") > 0;
    int parsed_engine_rows = 8;
    if (explicit_rows) {
      parsed_engine_rows = parse_strict_int(get(eff_opts, "engine-rows", get(eff_opts, "rows", "8")), "--rows");
      if (parsed_engine_rows < 1 || parsed_engine_rows > kMaxRows) {
        fail("--rows {}: expected in [1, {}]", parsed_engine_rows, kMaxRows);
      }
    }
    std::string stages_str = get(eff_opts, "stages", "");
    const bool orig_auto_multi = !stages_str.empty() && (stages_str == "auto" || get(eff_opts, "stages_auto", "0") == "1");
    const auto align_bucket = [](int r) { return r <= 8 ? std::max(1, r) : ((r + 7) & ~7); };
    c.prefill_allowed = get(eff_opts, "no-prefill", "0") == "0";
    if (eff_opts.count("prefill-ws-mb")) {
      c.prefill_workspace_bytes = plan::parse_cli_prefill_ws_mb_bytes(eff_opts.at("prefill-ws-mb"));
    }
    const std::optional<int> explicit_draft_opt =
        eff_opts.count("draft") ? plan::parse_cli_draft_nodes(eff_opts.at("draft")) : std::nullopt;
    c.expert_vram_gb = parse_strict_double(get(eff_opts, "expert-vram-gb", "-1"), "--expert-vram-gb");
    if (c.expert_vram_gb > 1e6) fail("--expert-vram-gb {}: expected <= 1000000", c.expert_vram_gb);
    c.expert_ram_gb = parse_strict_double(get(eff_opts, "expert-ram-gb", "-1"), "--expert-ram-gb");
    if (c.expert_ram_gb > 1e6) fail("--expert-ram-gb {}: expected <= 1000000", c.expert_ram_gb);
    c.vram_margin_gb = parse_strict_double(get(eff_opts, "vram-margin-gb", "0.5"), "--vram-margin-gb");
    if (c.vram_margin_gb < 0.0 || c.vram_margin_gb > 1e6)
      fail("--vram-margin-gb {}: expected in [0, 1000000]", c.vram_margin_gb);
    c.ple_cache_gb = parse_strict_double(get(eff_opts, "ple-cache-gb", "0.5"), "--ple-cache-gb");
    if (c.ple_cache_gb < 0.0 || c.ple_cache_gb > 1e6)
      fail("--ple-cache-gb {}: expected in [0, 1000000]", c.ple_cache_gb);
    c.ple_cache_explicit = eff_opts.count("ple-cache-gb") > 0;
    if (eff_opts.count("ple-map") && get(eff_opts, "ple-map", "0") != "0") {
      c.ple_direct = false;
      c.ple_direct_mode = 0;
    }
    if (eff_opts.count("ple-direct")) {
      const bool on = get(eff_opts, "ple-direct", "1") != "0";
      c.ple_direct = on;
      c.ple_direct_mode = on ? 1 : 0;
    }
    c.ple_io_threads = parse_strict_int(get(eff_opts, "ple-qd", "16"), "--ple-qd");
    if (c.ple_io_threads < 1) fail("--ple-qd {}: expected >= 1", c.ple_io_threads);
    c.allow_hdd = get(eff_opts, "allow-hdd", "0") != "0";
    c.popularity = get(eff_opts, "popularity", "");
    c.pull_ctas = eff_opts.count("pull-ctas") ? parse_strict_int(eff_opts.at("pull-ctas"), "--pull-ctas") : 0;
    if (c.pull_ctas < 0) fail("--pull-ctas {}: expected >= 0", c.pull_ctas);
    c.load_threads_explicit = eff_opts.count("load-threads") > 0;
    c.load_threads = parse_strict_int(get(eff_opts, "load-threads", "16"), "--load-threads");
    if (c.load_threads < 1) fail("--load-threads {}: expected >= 1", c.load_threads);
    parse_cpu_list(get(eff_opts, "load-cpus", ""), "--load-cpus", c.load_cpus);
    const std::optional<std::string> cli_mode =
        eff_opts.count("mode") ? std::optional<std::string>(eff_opts.at("mode")) : std::nullopt;
    const std::string mode = kern::resolve_mode_string(cli_mode, "default");
    c.sel = build_serve_selection(eff_opts);
    {
      float dummy_rr = 0.0f, dummy_rp = -1.0f;
      resolve_serve_relax_defaults(eff_opts, c.sel, dummy_rr, dummy_rp);
      const bool exact_or_repro = c.sel.mode != kern::Mode::Default || c.sel.require_batch_invariance;
      const bool dis_gdn_fp16 = c.sel.has_disable("gdn-fp16");
      const bool opt_in_gdn_fp16 = c.sel.has_opt_in("gdn-fp16") && !dis_gdn_fp16;
      if (opt_in_gdn_fp16 && exact_or_repro) {
        fail("GDN fp16 recurrent state (--opt-in gdn-fp16) is lossy and cannot be used in {} mode",
             (mode != "default" && mode != "fast") ? mode : "reproducible");
      }
    }
    if (eff_opts.count("kv")) {
      const std::string kv_opt = get(eff_opts, "kv", "");
      if (!kv_opt.empty() && kv_opt != "auto") {
        c.kv_mode = parse_kv_mode(kv_opt);
        if (!c.kv_mode.has_value()) {
          fail("--kv {}: expected f16, k32, f32, i8, q4, or auto", kv_opt);
        }
      }
    }
    if (!c.kv_mode.has_value() && c.sel.mode != kern::Mode::Exact) {
      const bool has_kv_opt = (c.sel.has_opt_in("kv_q4") && !c.sel.has_disable("kv_q4")) ||
                              (c.sel.has_opt_in("kv_k8v4") && !c.sel.has_disable("kv_k8v4")) ||
                              (c.sel.has_opt_in("kv_int8") && !c.sel.has_disable("kv_int8")) ||
                              (c.sel.has_opt_in("kv_k16v8") && !c.sel.has_disable("kv_k16v8")) ||
                              (c.sel.has_opt_in("kv_k32") && !c.sel.has_disable("kv_k32"));
      const bool dis_fp16 = c.sel.has_disable("kv_fp16");
      if (!has_kv_opt && dis_fp16) c.kv_mode = KvMode::F32;
    }
    const std::string track_off = get(eff_opts, "track-off", "none");
    if (track_off != "none" && !track_off.empty()) c.tracks_off = split(track_off, ',');
    if (eff_opts.count("lora")) {
      const std::string lora_raw = get(eff_opts, "lora", "");
      if (!lora_raw.empty()) {
        for (const auto& item : split(lora_raw, ',')) {
          if (!item.empty()) c.lora_specs.push_back(item);
        }
      }
    }
    kern::validate_selection_options(c.sel);
    kern::validate_lossy_env_gates(
        c.sel, c.prefill_allowed && std::find(c.tracks_off.begin(), c.tracks_off.end(), "s4") == c.tracks_off.end());
    if (eff_opts.count("track-opt")) {
      const std::string t = get(eff_opts, "track-opt", "");
      const size_t q = t.find(':');
      if (q == std::string::npos) fail("--track-opt NAME:key=value;...");
      std::string name = t.substr(0, q), body = t.substr(q + 1);
      c.track_opts[name] = body;
    }
    double card_h2d_gbs = 0.0;
    double card_d2h_gbs = 0.0;
    double card_hbm_gbs = 0.0;
    double host_dram_bw_gbs = 0.0;
    bool has_multi_stages = false;
    uint64_t eff_vram = 0;
    uint64_t card_tier_vram = 0;
    uint64_t min_stage_eff_vram = 0;
    uint64_t sum_stage_eff_vram = 0;
    uint64_t min_stage_tier_vram = 0;
    size_t n_planned_stages = 1;
    bool planned_tp_ep = false;
    std::vector<int> planned_stage_devs;
    std::map<int, uint64_t> stage_eff_vram_by_dev;
    std::map<int, uint64_t> phys_vram_by_dev;
    std::map<int, int> cc_major_by_dev;
    const auto dflash2_block_size_hint = [&mb]() -> int {
      if (const char* bse = std::getenv("VX_DFLASH2_BLOCK"); bse && *bse) {
        return std::clamp(std::atoi(bse), 2, 16);
      }
      const auto d2m = platform::env_utf8("VX_DFLASH2_MODEL");
      if (d2m && !d2m->empty()) {
        return std::clamp(spec::dflash2::read_checkpoint_shape(*d2m, mb.hp.n_embd, mb.hp.n_vocab).block_size, 2, 16);
      }
      return 8;
    };
    const int d2_block_hint = dflash2_block_size_hint();
    const auto default_engine_max_rows = [d2_block_hint](bool multi_stages, uint64_t vram_b, int req_slots,
                                                         bool allow_128 = false, bool high_res_single = false) -> int {
      const int cap = allow_128 ? gpu::kMaxWindowRows : std::min(gpu::kMaxWindowRows, 64);
      const auto d2m = platform::env_utf8("VX_DFLASH2_MODEL");
      if (spec::dflash2::live_enabled() && d2m && !d2m->empty()) {
        if (req_slots >= 2 && (multi_stages || high_res_single || vram_b >= 45'000'000'000ULL)) {
          return std::min(cap, std::max(32, req_slots * 8));
        }
        if (d2_block_hint > 8 && (multi_stages || vram_b >= 11'500'000'000ULL)) {
          return std::min(cap, std::max(d2_block_hint, plan::recommended_engine_max_rows(multi_stages, vram_b, req_slots)));
        }
      }
      if (req_slots >= 2 && high_res_single) {
        return std::min(cap, std::max(32, req_slots * 4));
      }
      if (allow_128 && req_slots >= 8 && multi_stages) {
        return std::min(cap, std::max(64, req_slots * 8));
      }
      return std::min(cap, plan::recommended_engine_max_rows(multi_stages, vram_b, req_slots));
    };
    uint64_t kv_b_per_tok = 26112ULL;
    uint64_t state_b_per_slot = 118'100'000ULL;
    {
      const KvMode km = gpu::resolve_kv_mode(c);
      plan::StateConfig kc;
      kc.set_kv(km);
      const plan::StateBytes sb = plan::state_bytes(plan::state_shape(mb), kc);
      if (sb.kv_per_token > 0) kv_b_per_tok = sb.kv_per_token;
      state_b_per_slot = sb.gdn_per_request + sb.conv_per_request + sb.ple_per_request + sb.ring_per_request;
    }
    const std::string lg_opt_early = [&]() -> std::string {
      if (o.count("lang-guard")) return o.at("lang-guard");
      if (const char* elg = std::getenv("VX_LANG_GUARD"); elg && *elg) return elg;
      return "off";
    }();
    const std::string lp_opt_early = [&]() -> std::string {
      if (o.count("lang-profile")) return o.at("lang-profile");
      if (const char* elp = std::getenv("VX_LANG_PROFILE"); elp && *elp) return elp;
      return "";
    }();
    spec::LangGuardMode lg_mode_early = spec::LangGuardMode::Off;
    spec::LangGuardProfile lg_profile_early = spec::LangGuardProfile::KoEn;
    spec::parse_lang_guard_spec(lg_opt_early, lp_opt_early, lg_mode_early, lg_profile_early);
    const bool prefer_en_vocab_early =
        (lg_profile_early == spec::LangGuardProfile::En || lg_profile_early == spec::LangGuardProfile::Latin);
    const auto d2_env = platform::env_utf8("VX_DFLASH2_MODEL");
    const std::filesystem::path gguf_dir_d2 =
        mf.shards().empty() ? std::filesystem::path() : mf.shards().front().path.parent_path();
    const bool is_flash_next_early = (mb.hp.n_layer == 48 && mb.hp.n_expert == 512 && mb.hp.n_vocab == 248320);
    const bool d2_build_session = spec::dflash2::enabled();
    const bool d2_build_live = spec::dflash2::live_enabled();
    const bool draft_enabled_opt = !o.count("no-drafter") && (!explicit_draft_opt.has_value() || *explicit_draft_opt != 0);
    const bool d2_mode_ok =
        (c.sel.mode == kern::Mode::Default || c.sel.lossless_preset) &&
        !c.sel.require_batch_invariance && !c.sel.verify;
    bool d2_policy_ok = draft_enabled_opt && d2_mode_ok;
    const bool allow_auto_vocab_early = !o.count("arm");
    const bool allow_mtp_lru_early = !c.sel.has_disable("mtp_resident") && !c.sel.has_disable("lru");
    const bool has_explicit_main_head_early = o.count("main-head") > 0;
    const bool explicit_main_head_early = get(o, "main-head", "0") != "0";
    const char* env_dv_early = allow_auto_vocab_early ? std::getenv("VX_DRAFT_VOCAB") : nullptr;
    const bool has_explicit_draft_vocab_cli_early = o.count("draft-vocab") > 0;
    const bool has_explicit_draft_vocab_early = has_explicit_draft_vocab_cli_early || (env_dv_early && *env_dv_early);
    const std::string explicit_draft_vocab_early =
        has_explicit_draft_vocab_cli_early ? get(o, "draft-vocab", "")
                                           : (env_dv_early ? std::string(env_dv_early) : std::string());
    const bool has_explicit_mtp_resident_early = o.count("mtp-resident") > 0;
    const int explicit_mtp_resident_early =
        has_explicit_mtp_resident_early ? parse_strict_int(o.at("mtp-resident"), "--mtp-resident") : -1;
    const bool has_explicit_mtp_rows_early = (o.count("mtp-rows") > 0 || o.count("rows") > 0);
    int explicit_mtp_rows_early = -1;
    if (has_explicit_mtp_rows_early) {
      const int raw_mr_early = parse_strict_int(get(o, "mtp-rows", get(o, "rows", "1")), "--mtp-rows");
      if (raw_mr_early < 1 || raw_mr_early > kMaxRows) {
        fail("--mtp-rows {}: expected in [1, {}]", raw_mr_early, kMaxRows);
      }
      explicit_mtp_rows_early = raw_mr_early;
    }
    spec::dflash2::MtpDrafterKind d2_mtp_kind_early = spec::dflash2::MtpDrafterKind::None;
    uint64_t d2_ext_mtp_bytes_early = 0ULL;
    if (d2_policy_ok && d2_build_live && d2_env && !d2_env->empty() && spec::dflash2::checkpoint_is_dmtp(*d2_env)) {
      const auto dr = spec::dflash2::resolve_dmtp_drafter(
          gguf_dir_d2, mb.has_embedded_mtp, is_flash_next_early,
          o.count("drafter") > 0, get(o, "drafter", ""), allow_auto_vocab_early);
      if (!dr.usable()) {
        d2_policy_ok = false;
      } else {
        d2_mtp_kind_early = dr.kind;
        if (dr.kind == spec::dflash2::MtpDrafterKind::External) {
          d2_ext_mtp_bytes_early = spec::dflash2::kExternalMtpBodyEstBytes;
        }
      }
    }
    const bool allow_d2_session = d2_build_session && d2_policy_ok;
    const bool allow_d2_env = d2_build_live && d2_policy_ok;
    if (allow_d2_env) {
      dflash2_pin_.dev = spec::dflash2::acquire_replica_draft_device();
    }
    spec::dflash2::ScopedPinnedDraftDevice d2_pin_scope(dflash2_pin_.dev);
    const auto* emb_t_d2 = mf.tensor("token_embd.weight") ? mf.tensor("token_embd.weight") : mf.tensor("token_embd");
    const int emb_type_d2 = emb_t_d2 ? static_cast<int>(emb_t_d2->type) : 8;
    const uint64_t emb_rows_d2 = (emb_t_d2 && emb_t_d2->shape.size() >= 2) ? emb_t_d2->shape[1] : 0ULL;
    const auto* out_t_d2 = mf.tensor("output.weight") ? mf.tensor("output.weight")
                         : (mf.tensor("output") ? mf.tensor("output") : emb_t_d2);
    const int out_type_d2 = out_t_d2 ? static_cast<int>(out_t_d2->type) : emb_type_d2;
    const uint64_t out_rows_d2 = (out_t_d2 && out_t_d2->shape.size() >= 2) ? out_t_d2->shape[1] : 0ULL;
    auto cc_major_for_dev = [&](int dev_idx, int fallback = 8) -> int {
      const auto itc = cc_major_by_dev.find(dev_idx);
      if (itc != cc_major_by_dev.end() && itc->second > 0) return itc->second;
      return fallback > 0 ? fallback : 8;
    };
    auto make_d2_hint = [](uint64_t dense_b, uint64_t exp_b) -> spec::dflash2::ModelFootprintHint {
      spec::dflash2::ModelFootprintHint h{};
      h.dense_bytes = dense_b;
      h.routed_expert_bytes = exp_b;
      h.total_model_vram_bytes = dense_b + exp_b;
      return h;
    };
    auto make_dflash2_kv_curve_for_devs = [&](const std::vector<int>& stage_devs, uint64_t bottleneck_vram,
                                              int cur_slots, int cur_ctx,
                                              bool requires_auto_mtp = false,
                                              const spec::dflash2::ModelFootprintHint& model_hint = {},
                                              const spec::dflash2::DraftPlanOverride& plan_ov = {}) -> plan::ExtraKvCurve {
      plan::ExtraKvCurve curve{};
      if (!allow_d2_env || !d2_env || d2_env->empty() || stage_devs.empty()) return curve;
      const auto da = spec::dflash2::resolve_env_device_assignment();
      const int target_dev = stage_devs.back();
      int primary_dev = -1;
      int secondary_dev = -1;
      for (int d : stage_devs) {
        if (da.primary_on(d, target_dev)) primary_dev = d;
        if (da.secondary_on(d, target_dev)) secondary_dev = d;
      }
      if (primary_dev < 0 && secondary_dev < 0) return curve;
      const auto d2_shape_bgt = spec::dflash2::read_checkpoint_shape(*d2_env, mb.hp.n_embd, mb.hp.n_vocab);
      const int d1_phys_dev = (primary_dev >= 0) ? primary_dev : da.resolved_dev1(target_dev);
      const auto itp = phys_vram_by_dev.find(d1_phys_dev);
      const uint64_t d1_phys_vram = spec::dflash2::effective_draft_vram_bytes(
          d1_phys_dev, (itp != phys_vram_by_dev.end()) ? itp->second : 0ULL);
      const int cc1 = cc_major_for_dev(primary_dev >= 0 ? primary_dev : d1_phys_dev, c.card.cc_major);
      spec::dflash2::DraftPlanOverride ov1 = (primary_dev >= 0) ? plan_ov : spec::dflash2::DraftPlanOverride{};
      ov1.prefer_en_vocab = plan_ov.prefer_en_vocab;
      const auto vp1 = spec::dflash2::make_env_engine_vram_params(
          *d2_env, d2_shape_bgt, gguf_dir_d2, emb_type_d2, mb.hp.n_vocab, cur_slots, cur_ctx,
          d1_phys_vram, {}, out_type_d2, cc1, emb_rows_d2, out_rows_d2, 0ULL, model_hint, ov1);
      const uint64_t kv_1tok = spec::dflash2::kv_bytes_per_slot(
          d2_shape_bgt.layers, d2_shape_bgt.kv_heads, d2_shape_bgt.head_dim, 1);
      const int ring_cap = d2_shape_bgt.sliding_window > 0
                               ? spec::dflash2::kv_ring_capacity(1 << 20, d2_shape_bgt.sliding_window)
                               : 0;
      auto make_curve_for_rank = [&](int dev_idx, const spec::dflash2::EngineVramParams& vp,
                                     int fixed_sl) -> plan::ExtraKvCurve {
        plan::ExtraKvCurve cv{};
        uint64_t kv_b = 0, init_peak_b = 0, steady_fixed_b = 0;
        (void)spec::dflash2::estimate_engine_vram_bytes(
            d2_shape_bgt, vp, &kv_b, &init_peak_b, &steady_fixed_b);
        const auto itv = stage_eff_vram_by_dev.find(dev_idx);
        const uint64_t dev_vram = (itv != stage_eff_vram_by_dev.end() && itv->second > 0) ? itv->second : bottleneck_vram;
        cv.kv_per_tok = kv_1tok;
        cv.min_ctx = 4096;
        cv.max_ctx_ring = ring_cap;
        cv.max_slots = spec::dflash2::kMaxBatchReqs;
        cv.cap_bytes = spec::dflash2::kMaxKvCacheBudgetBytes;
        cv.fixed_b = steady_fixed_b;
        cv.min_total_b = init_peak_b;
        cv.surplus_b = (dev_vram > bottleneck_vram) ? (dev_vram - bottleneck_vram) : 0ULL;
        cv.fixed_slots = fixed_sl;
        cv.requires_auto_mtp = requires_auto_mtp;
        return cv;
      };
      if (primary_dev >= 0 && secondary_dev < 0) {
        return make_curve_for_rank(primary_dev, vp1, 0);
      }
      auto make_vp2 = [&]() {
        auto vp2 = vp1;
        vp2.max_req_slots = 1;
        vp2.cc_major = cc_major_for_dev(secondary_dev, cc1);
        const auto itp2 = phys_vram_by_dev.find(secondary_dev);
        const uint64_t d2_eff_vram = spec::dflash2::effective_draft_vram_bytes(
            secondary_dev, (itp2 != phys_vram_by_dev.end()) ? itp2->second : d1_phys_vram);
        spec::dflash2::DraftPlanOverride ov2 = (secondary_dev >= 0) ? plan_ov : spec::dflash2::DraftPlanOverride{};
        ov2.prefer_en_vocab = plan_ov.prefer_en_vocab;
        vp2.q4_mode = spec::dflash2::env_q4_mode(vp2.cc_major, d2_eff_vram, vp2.use_q8, model_hint, ov2);
        vp2.host_emb = spec::dflash2::env_host_emb(d2_eff_vram, model_hint, ov2);
        vp2.host_cb = spec::dflash2::env_host_cb(d2_eff_vram, model_hint, ov2);
        return vp2;
      };
      if (secondary_dev >= 0 && primary_dev < 0) {
        return make_curve_for_rank(secondary_dev, make_vp2(), 1);
      }
      const auto vp2 = make_vp2();
      const auto c1 = make_curve_for_rank(primary_dev, vp1, 0);
      const auto c2 = make_curve_for_rank(secondary_dev, vp2, 1);
      const uint64_t req1 = spec::dflash2::estimate_engine_vram_bytes(d2_shape_bgt, vp1);
      const uint64_t net1 = req1 > c1.surplus_b ? (req1 - c1.surplus_b) : 0ULL;
      const uint64_t req2 = spec::dflash2::estimate_engine_vram_bytes(d2_shape_bgt, vp2);
      const uint64_t net2 = req2 > c2.surplus_b ? (req2 - c2.surplus_b) : 0ULL;
      curve = (net2 > net1) ? c2 : c1;
      if (net2 <= net1 && net2 > 0) {
        curve.min_total_b = std::max(curve.min_total_b, c1.surplus_b + net2);
      }
      return curve;
    };
    uint64_t vram_plan_dense_savings = 0ULL;
    uint64_t vram_plan_total_dense_savings = 0ULL;
    plan::VramBudgetPlan vram_plan{};
    spec::dflash2::DraftPlanOverride vram_d2_plan{};
    vram_d2_plan.prefer_en_vocab = prefer_en_vocab_early;
    spec::dflash2::ModelFootprintHint stage_d2_hint = make_d2_hint(mb.bytes.dense, mb.bytes.routed_expert);
    const std::optional<KvMode> initial_kv_mode = c.kv_mode;
    const uint64_t initial_kv_b_per_tok = kv_b_per_tok;
    uint64_t bgt_vram_outer = 0ULL;
    uint64_t bgt_tier_vram_outer = 0ULL;
    bool auto_kv_on_outer = true;
    bool tp_ep_all_resident_est_outer = false;
    std::map<int, probe::GpuInfo> probed_gpu_by_dev;
    auto run_vram_budget_eval = [&](bool is_tp_ep_now, bool log_summary) {
      if (bgt_vram_outer == 0) return;
      const double stage_share_now =
          (has_multi_stages && !is_tp_ep_now && sum_stage_eff_vram > 0)
              ? std::clamp(static_cast<double>(min_stage_eff_vram) / static_cast<double>(sum_stage_eff_vram),
                           0.25 / static_cast<double>(std::max<size_t>(1, n_planned_stages)), 1.0)
              : (1.0 / static_cast<double>(std::max<size_t>(1, n_planned_stages)));
      const uint64_t stg_dense_hint_now =
          has_multi_stages ? static_cast<uint64_t>(static_cast<double>(mb.bytes.dense) * stage_share_now)
                           : mb.bytes.dense;
      const uint64_t stg_exp_now =
          has_multi_stages ? static_cast<uint64_t>(static_cast<double>(mb.bytes.routed_expert) * stage_share_now)
                           : mb.bytes.routed_expert;
      const bool s4_dis_now =
          !c.prefill_allowed || std::find(c.tracks_off.begin(), c.tracks_off.end(), "s4") != c.tracks_off.end();
      const uint64_t tier_v = bgt_tier_vram_outer > 0 ? bgt_tier_vram_outer : bgt_vram_outer;
      const int plan_slots =
          pin_slots ? slots : (auto_kv_on_outer ? std::min(slots, plan::recommended_serve_slots(tier_v)) : slots);
      const int plan_ctx =
          pin_ctx ? c.max_context : (auto_kv_on_outer ? std::min(c.max_context, plan::recommended_serve_context(tier_v)) : c.max_context);
      const bool kv_cli_explicit = eff_opts.count("kv") > 0 && get(eff_opts, "kv", "") != "auto";
      const plan::ResolvedCliKv rkv = plan::resolve_cli_kv_policy(c.sel, initial_kv_mode, kv_cli_explicit);
      plan::ModelVramPlanOptions vp_opts{};
      vp_opts.avail_vram_bytes = bgt_vram_outer;
      vp_opts.n_stages = std::max<size_t>(1, n_planned_stages);
      vp_opts.min_stage_share = stage_share_now;
      vp_opts.tp_ep = is_tp_ep_now;
      vp_opts.slots = plan_slots;
      vp_opts.ctx = plan_ctx;
      vp_opts.prefill_allowed = !s4_dis_now;
      vp_opts.prefill_workspace_bytes = c.prefill_workspace_bytes;
      vp_opts.has_tier_ssd = (c.track_opts.count("s3") > 0 && c.track_opts["s3"].find("tier=") != std::string::npos);
      vp_opts.cc_major = c.card.cc_major > 0 ? c.card.cc_major : 8;
      vp_opts.cc_minor = c.card.cc_minor;
      vp_opts.explicit_kv_mode = rkv.mode;
      vp_opts.kv_explicit = rkv.is_explicit;
      vp_opts.allow_dflash2 = allow_d2_env && d2_env && !d2_env->empty();
      vp_opts.prefer_en_vocab = prefer_en_vocab_early;
      vp_opts.mtp_drafter_kind = d2_mtp_kind_early;
      vp_opts.external_mtp_bytes = d2_ext_mtp_bytes_early;
      vp_opts.allow_auto_vocab = allow_auto_vocab_early;
      vp_opts.has_explicit_main_head = has_explicit_main_head_early;
      vp_opts.explicit_main_head = explicit_main_head_early;
      vp_opts.has_explicit_draft_vocab = has_explicit_draft_vocab_cli_early;
      if (has_explicit_draft_vocab_cli_early) vp_opts.explicit_draft_vocab = get(o, "draft-vocab", "");
      vp_opts.has_explicit_mtp_resident = has_explicit_mtp_resident_early;
      vp_opts.explicit_mtp_resident = explicit_mtp_resident_early;
      vp_opts.explicit_mtp_rows = explicit_mtp_rows_early;
      if (vp_opts.allow_dflash2) vp_opts.dflash2_model_dir = *d2_env;
      vp_opts.planned_stage_devs = has_multi_stages ? planned_stage_devs : std::vector<int>{c.device};
      vp_opts.stage_dense_for_hint = stg_dense_hint_now;
      vp_opts.stage_exp_for_hint = stg_exp_now;

      c.kv_mode = initial_kv_mode;
      c.kv_auto_selected = false;
      kv_b_per_tok = initial_kv_b_per_tok;
      c.auto_prefill_bufs = 0;
      c.auto_dense_rq.clear();
      c.auto_head_rq.clear();
      vram_plan = {};
      vram_d2_plan = {};
      vram_d2_plan.prefer_en_vocab = prefer_en_vocab_early;
      stage_d2_hint = make_d2_hint(stg_dense_hint_now, stg_exp_now);

      const plan::ModelVramPlanResult mvp = plan::evaluate_model_vram_plan(mf, mb, c.sel, vp_opts);
      vram_plan_dense_savings = mvp.stage_dense_rq_savings;
      vram_plan_total_dense_savings = mvp.total_dense_rq_savings;
      if (mvp.stage_d2_hint.total_model_vram_bytes > 0) stage_d2_hint = mvp.stage_d2_hint;
      if (mvp.active) {
        vram_plan = mvp.plan;
        vram_d2_plan = mvp.dflash2_plan;
        vram_d2_plan.prefer_en_vocab = prefer_en_vocab_early;
        if (vram_plan.max_rung_applied > 0) {
          if (!mvp.kv_explicit && vram_plan.kv_mode != gpu::resolve_kv_mode(c)) {
            c.kv_mode = vram_plan.kv_mode;
            c.kv_auto_selected = true;
            plan::StateConfig kc_new;
            kc_new.set_kv(vram_plan.kv_mode);
            const plan::StateBytes sb_new = plan::state_bytes(plan::state_shape(mb), kc_new);
            if (sb_new.kv_per_token > 0) kv_b_per_tok = sb_new.kv_per_token;
          }
          if (vram_plan.pf_1buf && !mvp.pf_bufs_explicit) {
            c.auto_prefill_bufs = 1;
          }
          if (vram_plan.dense_rq != plan::DenseRqAuto::None && !mvp.dense_rq_explicit) {
            c.auto_dense_rq = plan::dense_rq_env_str(vram_plan.dense_rq);
          }
          if (vram_plan.head_rq != plan::DenseRqAuto::None && !mvp.head_rq_explicit) {
            c.auto_head_rq = plan::dense_rq_env_str(vram_plan.head_rq);
          }
          if (log_summary) {
            std::printf("serve: [VRAM-PLAN] %s (avail=%.2f GB non_exp=%.2f GB exp_vram=%.2f GB)\n",
                        vram_plan.summary.c_str(),
                        static_cast<double>(bgt_vram_outer) / 1e9,
                        static_cast<double>(vram_plan.planned_non_expert_bytes) / 1e9,
                        static_cast<double>(vram_plan.planned_expert_vram_bytes) / 1e9);
          }
        }
      }
    };
    bool single_high_res_est_outer = false;
    auto apply_vram_and_kv_budget = [&](bool log_summary) {
      tp_ep_all_resident_est_outer = false;
      single_high_res_est_outer = false;
      if (bgt_vram_outer == 0) return;
      // Restore unpinned user slots/context before evaluating VRAM & KV budget for the active topology.
      if (!pin_slots) {
        slots = initial_slots_req;
        c.max_requests = slots;
      }
      if (!pin_ctx) {
        c.max_context = initial_ctx_req;
      }
      // When VX_AUTO_KV_BUDGET=0, apply small-VRAM card defaults BEFORE run_vram_budget_eval() so
      // VramBudgetPlan sizes KV/RQ for the exact final serving slots x context rather than 8 x 8192.
      if (!auto_kv_on_outer && bgt_tier_vram_outer > 0 && plan::is_small_vram_card(bgt_tier_vram_outer)) {
        if (!pin_slots) {
          slots = plan::recommended_serve_slots(bgt_tier_vram_outer);
          c.max_requests = slots;
        }
        if (!pin_ctx) {
          c.max_context = plan::recommended_serve_context(bgt_tier_vram_outer);
        }
      }
      run_vram_budget_eval(planned_tp_ep, log_summary);
      const double min_stage_share =
          (has_multi_stages && !planned_tp_ep && sum_stage_eff_vram > 0)
              ? std::clamp(static_cast<double>(min_stage_eff_vram) / static_cast<double>(sum_stage_eff_vram),
                           0.25 / static_cast<double>(std::max<size_t>(1, n_planned_stages)), 1.0)
              : (1.0 / static_cast<double>(std::max<size_t>(1, n_planned_stages)));
      const uint64_t raw_stg_dense =
          has_multi_stages ? (static_cast<uint64_t>(static_cast<double>(mb.bytes.dense) * min_stage_share) + 550'000'000ULL)
                           : mb.bytes.dense;
      const uint64_t stg_exp =
          has_multi_stages ? static_cast<uint64_t>(static_cast<double>(mb.bytes.routed_expert) * min_stage_share)
                           : mb.bytes.routed_expert;
      const bool tp_ep_cliff = has_multi_stages && planned_tp_ep && n_planned_stages >= 2;
      const auto st_shape = plan::state_shape(mb);
      auto kv_tok_for_mode = [&](KvMode km_q) -> uint64_t {
        plan::StateConfig kc_q;
        kc_q.set_kv(km_q);
        const plan::StateBytes sb_q = plan::state_bytes(st_shape, kc_q);
        if (!tp_ep_cliff) return sb_q.kv_per_token;
        const uint64_t K = static_cast<uint64_t>(n_planned_stages);
        const uint64_t kv_div = std::min<uint64_t>(K, static_cast<uint64_t>(std::max(1, st_shape.kv_heads)));
        const uint64_t q = static_cast<uint64_t>(st_shape.n_qsa);
        const uint64_t ix_tok =
            kc_q.indexer == plan::IndexerStore::PooledF32
                ? (q * static_cast<uint64_t>(st_shape.ix_dim) * 4 / static_cast<uint64_t>(std::max(1, st_shape.ix_ratio)))
                : (q * static_cast<uint64_t>(st_shape.ix_dim) * 2);
        const uint64_t kv_only_tok = sb_q.kv_per_token > ix_tok ? (sb_q.kv_per_token - ix_tok) : 0ULL;
        return (kv_only_tok + kv_div - 1) / kv_div + ix_tok;
      };
      if (auto_kv_on_outer) {
        const auto ci_host = platform::cpu_info();
        const int n_phys = ci_host.physical_cores > 0 ? ci_host.physical_cores : 8;
        const double cpu_lane_gbs =
            plan::estimate_stage_cpu_lane_gbs(host_dram_bw_gbs, n_phys, static_cast<int>(n_planned_stages));
        const uint64_t stg_dense = raw_stg_dense > vram_plan_dense_savings
                                       ? (raw_stg_dense - vram_plan_dense_savings)
                                       : 0ULL;
        uint64_t bgt_kv_tok = kv_b_per_tok;
        uint64_t bgt_state_slot = state_b_per_slot;
        uint64_t bgt_extra_fixed = 0;
        plan::ExtraKvCurve d2_kv_curve{};
        if (tp_ep_cliff) {
          const KvMode km = gpu::resolve_kv_mode(c);
          plan::StateConfig kc;
          kc.set_kv(km);
          const plan::StateBytes sb = plan::state_bytes(st_shape, kc);
          const uint64_t K = static_cast<uint64_t>(n_planned_stages);
          bgt_kv_tok = kv_tok_for_mode(km);
          bgt_state_slot = (sb.gdn_per_request + K - 1) / K + (sb.conv_per_request + K - 1) / K +
                           sb.ple_per_request + sb.ring_per_request;
          bgt_extra_fixed = std::min<uint64_t>(bgt_vram_outer / 4, 1'680'000'000ULL);
          d2_kv_curve = make_dflash2_kv_curve_for_devs(planned_stage_devs, bgt_vram_outer, slots, c.max_context, false,
                                                       stage_d2_hint, vram_d2_plan);
        } else if (!has_multi_stages) {
          stage_eff_vram_by_dev[c.device] = eff_vram;
          d2_kv_curve = make_dflash2_kv_curve_for_devs({c.device}, bgt_vram_outer, slots, c.max_context, false,
                                                       stage_d2_hint, vram_d2_plan);
        }
        const int prev_slots = slots;
        const int prev_ctx = c.max_context;
        const auto kv_bgt =
            plan::optimal_serve_kv_budget(bgt_vram_outer, stg_dense, stg_exp, bgt_kv_tok,
                                          bgt_state_slot, card_h2d_gbs, cpu_lane_gbs,
                                          pin_slots ? slots : 0, pin_ctx ? c.max_context : 0,
                                          card_hbm_gbs, pin_slots, pin_ctx, bgt_extra_fixed, bgt_tier_vram_outer,
                                          tp_ep_cliff, d2_kv_curve);
        tp_ep_all_resident_est_outer = planned_tp_ep && (kv_bgt.fv_with_budget >= 0.9999);
        single_high_res_est_outer = !has_multi_stages &&
                                    (kv_bgt.fv_with_budget >= 0.85 || kv_bgt.delta_miss_ms <= 0.1);
        if (!pin_slots) {
          slots = kv_bgt.slots;
          c.max_requests = slots;
        }
        if (!pin_ctx && kv_bgt.ctx < c.max_context) {
          c.max_context = kv_bgt.ctx;
        }
        if (log_summary) {
          std::printf("serve: [KV-BUDGET] slots=%d ctx=%d kv_total=%.2f GB fv=%.3f delta_miss=%.2f ms (scaled=%d)\n",
                      c.max_requests, c.max_context, static_cast<double>(kv_bgt.kv_total_bytes) / 1e9,
                      kv_bgt.fv_with_budget, kv_bgt.delta_miss_ms, kv_bgt.scaled_back ? 1 : 0);
        }
        if (tp_ep_cliff && kv_bgt.scaled_back && (c.max_requests != prev_slots || c.max_context != prev_ctx)) {
          std::fprintf(stderr,
                       "[vx serve] note: auto-sized TP+EP KV budget %dx%d -> %dx%d to keep 100%% VRAM expert residency (0 misses); pass --kv i8 --opt-in kv_int8 or explicit --ctx to override\n",
                       prev_slots, prev_ctx, c.max_requests, c.max_context);
        }
      }
    };
    auto refresh_stage_budget_from_devs = [&](const std::vector<int>& stage_devs, bool is_tp_ep_now, bool log_summary,
                                              uint64_t single_eff_override = 0ULL,
                                              uint64_t single_tier_override = 0ULL) {
      if (stage_devs.empty()) return;
      has_multi_stages = (stage_devs.size() > 1);
      n_planned_stages = stage_devs.size();
      planned_tp_ep = has_multi_stages && is_tp_ep_now;
      planned_stage_devs = stage_devs;
      if (!has_multi_stages) {
        c.device = stage_devs[0];
        stages_str.clear();
        eff_opts.erase("stages");
        eff_opts.erase("stages_auto");
        eff_opts["device"] = std::to_string(c.device);
      }
      stage_eff_vram_by_dev.clear();
      uint64_t min_sv = 0ULL, sum_sv = 0ULL, min_tv = 0ULL;
      int single_mem_clk_mhz = 0;
      for (int sdev : stage_devs) {
        const auto itg = probed_gpu_by_dev.find(sdev);
        if (itg == probed_gpu_by_dev.end()) continue;
        const auto& g = itg->second;
        bool sim_ap = false;
        const uint64_t sv = (!has_multi_stages && single_eff_override > 0)
                                ? single_eff_override
                                : effective_vram_budget(g.vram_total, g.vram_free, g.driver_model, g.index, &sim_ap);
        const uint64_t tv = (!has_multi_stages && single_tier_override > 0)
                                ? single_tier_override
                                : tier_vram_for_device(g.vram_total, g.index);
        if (!has_multi_stages) {
          c.card.name = g.name;
          c.card.vram = sim_ap ? sv : g.vram_total;
          c.sim_vram_applied = sim_ap || (single_eff_override > 0 && single_eff_override < g.vram_total &&
                                          gpu::sim_vram_bytes_for_device(g.index, g.vram_total) != g.vram_total);
          if (c.sim_vram_applied) c.card.vram = sv;
          c.card.cc_major = g.cc_major;
          c.card.cc_minor = g.cc_minor;
          c.card.set_pcie_link(g.pcie_gen, g.pcie_width, g.pcie_gen_max, g.pcie_width_max);
          c.card.app_clock_mhz = g.sm_clock_cur_mhz > 0 ? g.sm_clock_cur_mhz : g.sm_clock_max_mhz;
          c.card_integrated = g.integrated;
          single_mem_clk_mhz = g.mem_clock_max_mhz;
        }
        stage_eff_vram_by_dev[sdev] = sv;
        min_sv = (min_sv == 0) ? sv : std::min(min_sv, sv);
        sum_sv += sv;
        min_tv = (min_tv == 0) ? tv : std::min(min_tv, tv);
      }
      if (min_sv == 0 && !has_multi_stages && single_eff_override > 0) {
        min_sv = single_eff_override;
        sum_sv = single_eff_override;
        min_tv = single_tier_override > 0 ? single_tier_override : single_eff_override;
        stage_eff_vram_by_dev[stage_devs[0]] = min_sv;
      }
      if (!has_multi_stages) {
        double new_h2d = 0.0, new_d2h = 0.0, new_hbm = 0.0;
        const probe::Result hw_s = load_cached_hw_probe({c.device});
        for (const auto& l : hw_s.links) {
          if (l.gpu == c.device && l.h2d_gbs > 0.0) {
            new_h2d = l.h2d_gbs;
            new_d2h = l.d2h_gbs > 0.0 ? l.d2h_gbs : l.h2d_gbs;
            if (l.hbm_gbs > 0.0) new_hbm = l.hbm_gbs;
            break;
          }
        }
        if (new_h2d <= 0.0 && eff_opts.count("link-bw-gbs")) {
          new_h2d = std::max(0.0, parse_strict_double(eff_opts.at("link-bw-gbs"), "--link-bw-gbs"));
        }
        if (new_hbm <= 0.0 && eff_opts.count("hbm-bw-gbs")) {
          new_hbm = std::max(0.0, parse_strict_double(eff_opts.at("hbm-bw-gbs"), "--hbm-bw-gbs"));
        }
        if (const char* sl = std::getenv("VX_SIM_LINK_GBS"); sl && *sl) {
          new_h2d = std::max(0.0, std::atof(sl));
          new_d2h = new_h2d;
        }
        if (new_h2d <= 0.0 && c.card.pcie_width > 0) {
          const double lane_gbs = (c.card.pcie_gen >= 4) ? 1.8 : 0.8;
          new_h2d = std::max(1.5, static_cast<double>(c.card.pcie_width) * lane_gbs);
        }
        if (new_hbm <= 0.0 && c.card.vram > 0) {
          new_hbm = plan::estimate_unprobed_hbm_gbs(c.card.cc_major, c.card.cc_minor, c.card.vram,
                                                    single_mem_clk_mhz, c.card_integrated);
        }
        if (new_h2d > 0.0) {
          card_h2d_gbs = new_h2d;
          card_d2h_gbs = new_d2h > 0.0 ? new_d2h : new_h2d;
          c.cached_h2d_gbs = card_h2d_gbs;
          c.cached_d2h_gbs = card_d2h_gbs;
        }
        if (new_hbm > 0.0) {
          card_hbm_gbs = new_hbm;
          c.cached_hbm_gbs = card_hbm_gbs;
          c.card.hbm_gbs = card_hbm_gbs;
        }
      }
      if (min_sv > 0) {
        if (has_multi_stages) {
          min_stage_eff_vram = min_sv;
          sum_stage_eff_vram = sum_sv;
          min_stage_tier_vram = min_tv;
        } else {
          eff_vram = min_sv;
          card_tier_vram = min_tv;
        }
        bgt_vram_outer = min_sv;
        bgt_tier_vram_outer = min_tv;
      }
      apply_vram_and_kv_budget(log_summary);
    };
    {
      probe::Result pr;
      probe::Options po;
      po.measure_memory = false;
      po.measure_links = false;
      probe::probe_gpus(pr, po);
      for (const auto& g : pr.gpus) {
        if (g.error.empty()) {
          phys_vram_by_dev[g.index] = g.vram_total;
          cc_major_by_dev[g.index] = g.cc_major;
          probed_gpu_by_dev[g.index] = g;
        }
      }
      if (pin_device) {
        c.device = resolve_gpu_token(eff_opts.at("device"), pr.gpus);
        eff_opts["device"] = std::to_string(c.device);
      }
      bool pinned_dev_ok = false;
      if (pin_device) {
        for (const auto& g : pr.gpus)
          if (g.index == c.device && g.error.empty()) pinned_dev_ok = true;
      }
      // Resolve select_auto_stages BEFORE deciding multi_pp, max_rows, and single-card KV budget.
      if (stages_str == "auto") {
        int best_dev = c.device;
        uint64_t best_vram = 0;
        uint64_t best_tier_vram = 0;
        int best_link_score = -1;
        int n_wide = 0;
        for (const auto& g : pr.gpus) {
          if (!g.error.empty()) continue;
          kern::CardKey ck;
          ck.set_pcie_link(g.pcie_gen, g.pcie_width, g.pcie_gen_max, g.pcie_width_max);
          const int eff_gen = ck.pcie_gen;
          const int eff_width = ck.pcie_width;
          const int link_score = std::max(1, eff_gen) * std::max(1, eff_width);
          const uint64_t g_eff = effective_vram_budget(g.vram_total, g.vram_free, g.driver_model, g.index);
          if (g_eff > best_vram || (g_eff == best_vram && link_score > best_link_score)) {
            best_vram = g_eff;
            best_tier_vram = tier_vram_for_device(g.vram_total, g.index);
            best_link_score = link_score;
            best_dev = g.index;
          }
          const double lane_gbs = (eff_gen >= 4) ? 1.8 : 0.8;
          const double est_h2d = eff_width > 0 ? static_cast<double>(eff_width) * lane_gbs : 0.0;
          if (!plan::is_narrow_pcie_link(est_h2d) && !(est_h2d <= 0.0 && eff_gen <= 3 && eff_width > 0 && eff_width <= 4)) {
            ++n_wide;
          }
        }
        std::vector<int> cand_devs;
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
          cand_devs.push_back(g.index);
        }
        if (cand_devs.size() <= 1) {
          c.device = (pin_device && pinned_dev_ok) ? c.device : (cand_devs.size() == 1 ? cand_devs[0] : best_dev);
          stages_str.clear();
          eff_opts.erase("stages");
          eff_opts.erase("stages_auto");
          eff_opts["device"] = std::to_string(c.device);
        } else {
          gpu::Config c_pre = c;
          int pre_slots = slots;
          const uint64_t pre_tier_vram = best_tier_vram > 0 ? best_tier_vram : best_vram;
          if (pre_tier_vram > 0 && plan::is_small_vram_card(pre_tier_vram)) {
            if (!pin_slots) {
              pre_slots = plan::recommended_serve_slots(pre_tier_vram);
              c_pre.max_requests = pre_slots;
            }
            if (!pin_ctx) c_pre.max_context = plan::recommended_serve_context(pre_tier_vram);
          }
          c_pre.max_rows = align_bucket(explicit_rows ? parsed_engine_rows
                                                      : default_engine_max_rows(true, pre_tier_vram, pre_slots));
          Opt pre_opts = eff_opts;
          pre_opts["vx_quiet_preselect"] = "1";
          spec::SpecConfig sc_pre;
          sc_pre.allow_dflash2 = allow_d2_env;
          sc_pre.dflash2_plan.prefer_en_vocab = prefer_en_vocab_early;
          sc_pre.max_rows = std::max(40, c_pre.max_rows);
          sc_pre.max_req = pre_slots;
          sc_pre.max_save = parse_strict_int(get(o, "max-save", "24"), "--max-save");
          sc_pre.device_sampler = get(o, "dsampler", "1") != "0";
          try {
            const auto pre_pc = multi::pipeline_from_options(pre_opts, c_pre, mf, mb, &sc_pre);
            if (pre_pc.stages.size() == 1) {
              c.device = (pin_device && pinned_dev_ok) ? c.device : pre_pc.stages[0].device;
              stages_str.clear();
              eff_opts.erase("stages");
              eff_opts.erase("stages_auto");
              eff_opts["device"] = std::to_string(c.device);
            } else if (!pre_pc.stages.empty()) {
              n_planned_stages = pre_pc.stages.size();
              planned_tp_ep = (pre_pc.mode == multi::ParallelMode::TpEp);
              planned_stage_devs.clear();
              stage_eff_vram_by_dev.clear();
              for (const auto& stg : pre_pc.stages) {
                planned_stage_devs.push_back(stg.device);
                for (const auto& g : pr.gpus) {
                  if (g.index == stg.device && g.error.empty()) {
                    const uint64_t sv = effective_vram_budget(g.vram_total, g.vram_free, g.driver_model, g.index);
                    const uint64_t tv = tier_vram_for_device(g.vram_total, g.index);
                    stage_eff_vram_by_dev[stg.device] = sv;
                    min_stage_eff_vram = (min_stage_eff_vram == 0) ? sv : std::min(min_stage_eff_vram, sv);
                    sum_stage_eff_vram += sv;
                    min_stage_tier_vram = (min_stage_tier_vram == 0) ? tv : std::min(min_stage_tier_vram, tv);
                  }
                }
              }
            }
          } catch (const std::exception& ex) {
            if (!orig_auto_multi) throw;
            c.device = (pin_device && pinned_dev_ok) ? c.device : best_dev;
            stages_str.clear();
            eff_opts.erase("stages");
            eff_opts.erase("stages_auto");
            eff_opts["device"] = std::to_string(c.device);
            c.track_opts.erase("s7");
            std::fprintf(stderr,
                         "[vx serve] warning: multi-card auto-stage planning failed (%s); falling back to single card %d\n",
                         ex.what(), c.device);
          }
        }
      }
      has_multi_stages = !stages_str.empty() && (stages_str == "auto" || stages_str.find(',') != std::string::npos);
      if (!stages_str.empty() && !has_multi_stages) {
        const plan::StageTokenSplit sp = plan::split_stage_token(stages_str);
        if (!sp.layer_suffix.empty()) {
          const int64_t nl = plan::parse_strict_i64_cli(std::string_view(sp.layer_suffix).substr(1), "--stages");
          if (nl < 1) fail("--stages: layer count must be >= 1 in '{}'", stages_str);
        }
        c.device = resolve_gpu_token(sp.dev_tok, pr.gpus);
        eff_opts["device"] = std::to_string(c.device);
        eff_opts.erase("stages");
        eff_opts.erase("stages_auto");
        stages_str.clear();
      } else if (has_multi_stages && stages_str != "auto") {
        const auto raw_toks = split(stages_str, ',');
        std::string norm_stages;
        n_planned_stages = std::max<size_t>(1, raw_toks.size());
        min_stage_eff_vram = 0;
        sum_stage_eff_vram = 0;
        min_stage_tier_vram = 0;
        planned_stage_devs.clear();
        stage_eff_vram_by_dev.clear();
        for (size_t si = 0; si < raw_toks.size(); ++si) {
          const plan::StageTokenSplit sp = plan::split_stage_token(raw_toks[si]);
          if (!sp.layer_suffix.empty()) {
            const int64_t nl = plan::parse_strict_i64_cli(std::string_view(sp.layer_suffix).substr(1), "--stages");
            if (nl < 1) fail("--stages: layer count must be >= 1 in '{}'", raw_toks[si]);
          }
          const int sdev = resolve_gpu_token(sp.dev_tok, pr.gpus);
          if (si > 0) norm_stages.push_back(',');
          norm_stages += std::to_string(sdev) + sp.layer_suffix;
          planned_stage_devs.push_back(sdev);
          for (const auto& g : pr.gpus) {
            if (g.index == sdev && g.error.empty()) {
              const uint64_t sv = effective_vram_budget(g.vram_total, g.vram_free, g.driver_model, g.index);
              const uint64_t tv = tier_vram_for_device(g.vram_total, g.index);
              stage_eff_vram_by_dev[sdev] = sv;
              min_stage_eff_vram = (min_stage_eff_vram == 0) ? sv : std::min(min_stage_eff_vram, sv);
              sum_stage_eff_vram += sv;
              min_stage_tier_vram = (min_stage_tier_vram == 0) ? tv : std::min(min_stage_tier_vram, tv);
            }
          }
        }
        stages_str = norm_stages;
        eff_opts["stages"] = norm_stages;
        if (n_planned_stages >= 2) {
          try {
            Opt pre_opts = eff_opts;
            pre_opts["vx_quiet_preselect"] = "1";
            gpu::Config c_pre_exp = c;
            c_pre_exp.max_rows = align_bucket(explicit_rows ? parsed_engine_rows
                                                            : default_engine_max_rows(true, min_stage_tier_vram, slots));
            spec::SpecConfig sc_pre_exp;
            sc_pre_exp.allow_dflash2 = allow_d2_env;
            sc_pre_exp.dflash2_plan.prefer_en_vocab = prefer_en_vocab_early;
            sc_pre_exp.max_rows = std::max(40, c_pre_exp.max_rows);
            sc_pre_exp.max_req = slots;
            sc_pre_exp.max_save = parse_strict_int(get(o, "max-save", "24"), "--max-save");
            sc_pre_exp.device_sampler = get(o, "dsampler", "1") != "0";
            const auto pre_pc = multi::pipeline_from_options(pre_opts, c_pre_exp, mf, mb, &sc_pre_exp);
            planned_tp_ep = (pre_pc.mode == multi::ParallelMode::TpEp);
            if (!pre_pc.stages.empty()) {
              planned_stage_devs.clear();
              for (const auto& stg : pre_pc.stages) planned_stage_devs.push_back(stg.device);
            }
          } catch (...) {
          }
        }
      }
      c.max_rows = align_bucket(explicit_rows ? parsed_engine_rows
                                              : default_engine_max_rows(has_multi_stages, 0, slots));
      uint64_t card_vram_free = 0;
      std::string card_driver_model;
      std::string card_uuid;
      std::string card_pci_bus_id;
      int card_numa_node = -1;
      int card_mem_clk_mhz = 0;
      bool card_integrated = false;
      for (const auto& g : pr.gpus)
        if (g.index == c.device) {
          c.card.name = g.name;
          c.card.vram = g.vram_total;
          card_vram_free = g.vram_free;
          card_driver_model = g.driver_model;
          card_uuid = g.uuid;
          card_pci_bus_id = g.pci_bus_id;
          card_numa_node = g.numa_node;
          card_mem_clk_mhz = g.mem_clock_max_mhz;
          card_integrated = g.integrated;
          c.card_integrated = g.integrated;
          c.card.cc_major = g.cc_major;
          c.card.cc_minor = g.cc_minor;
          c.card.set_pcie_link(g.pcie_gen, g.pcie_width, g.pcie_gen_max, g.pcie_width_max);
          c.card.app_clock_mhz = g.sm_clock_cur_mhz > 0 ? g.sm_clock_cur_mhz : g.sm_clock_max_mhz;
        }
      card_tier_vram = tier_vram_for_device(c.card.vram, c.device);
      bool sim_applied = false;
      eff_vram = effective_vram_budget(c.card.vram, card_vram_free, card_driver_model, c.device, &sim_applied);
      if (sim_applied) {
        c.card.vram = eff_vram;
        c.sim_vram_applied = true;
      }
      std::vector<int> probe_devs;
      if (!has_multi_stages) {
        probe_devs.push_back(c.device);
      } else if (stages_str != "auto") {
        for (const auto& st_tok : split(stages_str, ',')) {
          const auto cln = st_tok.find(':');
          probe_devs.push_back(parse_strict_int(cln == std::string::npos ? st_tok : st_tok.substr(0, cln), "--stages"));
        }
      }
      const probe::Result hw_pr = load_cached_hw_probe(std::move(probe_devs));
      int matched_gpu_idx = -1;
      auto sync_from_hw_gpu = [&](const probe::GpuInfo& g) {
        matched_gpu_idx = g.index;
        if (card_numa_node < 0 && g.numa_node >= 0) card_numa_node = g.numa_node;
        c.card.set_pcie_link(g.pcie_gen, g.pcie_width, g.pcie_gen_max, g.pcie_width_max, !hw_pr.links.empty());
        if (c.card.app_clock_mhz <= 0) {
          c.card.app_clock_mhz = g.sm_clock_cur_mhz > 0 ? g.sm_clock_cur_mhz : g.sm_clock_max_mhz;
        }
        if (!card_integrated && g.integrated) {
          card_integrated = true;
          c.card_integrated = true;
        }
      };
      if (!card_uuid.empty()) {
        for (const auto& g : hw_pr.gpus) {
          if (g.uuid == card_uuid) {
            sync_from_hw_gpu(g);
            break;
          }
        }
      }
      if (matched_gpu_idx < 0 && !card_pci_bus_id.empty()) {
        for (const auto& g : hw_pr.gpus) {
          if (g.pci_bus_id == card_pci_bus_id) {
            sync_from_hw_gpu(g);
            break;
          }
        }
      }
      if (matched_gpu_idx < 0) {
        for (const auto& g : hw_pr.gpus) {
          if (g.index == c.device) {
            sync_from_hw_gpu(g);
            break;
          }
        }
      }
      if (matched_gpu_idx >= 0) {
        for (const auto& l : hw_pr.links) {
          if (l.gpu == matched_gpu_idx && l.h2d_gbs > 0.0) {
            card_h2d_gbs = l.h2d_gbs;
            card_d2h_gbs = l.d2h_gbs;
            card_hbm_gbs = l.hbm_gbs;
            break;
          }
        }
      }
      if (card_h2d_gbs <= 0.0 && eff_opts.count("link-bw-gbs")) {
        card_h2d_gbs = std::max(0.0, parse_strict_double(eff_opts.at("link-bw-gbs"), "--link-bw-gbs"));
      }
      if (card_hbm_gbs <= 0.0 && eff_opts.count("hbm-bw-gbs")) {
        card_hbm_gbs = std::max(0.0, parse_strict_double(eff_opts.at("hbm-bw-gbs"), "--hbm-bw-gbs"));
      }
      if (card_h2d_gbs <= 0.0) {
        double h2d = 0.0, d2h = 0.0, hbm = 0.0;
        probe::measure_device_bandwidth(c.device, h2d, d2h, hbm);
        card_h2d_gbs = h2d;
        card_d2h_gbs = d2h;
        if (hbm > 0.0) card_hbm_gbs = hbm;
      }
      if (const char* sl = std::getenv("VX_SIM_LINK_GBS"); sl && *sl) {
        card_h2d_gbs = std::max(0.0, std::atof(sl));
        card_d2h_gbs = card_h2d_gbs;
      }
      if (card_h2d_gbs <= 0.0 && c.card.pcie_width > 0) {
        const double lane_gbs = (c.card.pcie_gen >= 4) ? 1.8 : 0.8;
        card_h2d_gbs = std::max(1.5, static_cast<double>(c.card.pcie_width) * lane_gbs);
      }
      if (card_hbm_gbs <= 0.0 && c.card.vram > 0) {
        card_hbm_gbs = plan::estimate_unprobed_hbm_gbs(c.card.cc_major, c.card.cc_minor, c.card.vram,
                                                       card_mem_clk_mhz, card_integrated);
      }
      if (const char* shbw = std::getenv("VX_SIM_HOST_BW_GBS"); shbw && *shbw) {
        host_dram_bw_gbs = std::max(0.0, std::atof(shbw));
      } else if (eff_opts.count("host-bw-gbs")) {
        host_dram_bw_gbs = std::max(0.0, parse_strict_double(eff_opts.at("host-bw-gbs"), "--host-bw-gbs"));
      } else {
        double measured_bw = 0.0;
        for (const auto& mbw : hw_pr.membw) {
          if (mbw.node < 0) measured_bw = std::max(measured_bw, mbw.read_gbs);
        }
        if (measured_bw <= 0.0) {
          measured_bw = probe::interpolate_worker_bw_gbs(hw_pr.membw, 8, card_numa_node);
        }
        if (measured_bw <= 0.0) {
          for (const auto& mbw : hw_pr.membw) measured_bw = std::max(measured_bw, mbw.read_gbs);
        }
        host_dram_bw_gbs = measured_bw;
      }
      c.cached_h2d_gbs = card_h2d_gbs;
      c.cached_d2h_gbs = card_d2h_gbs > 0.0 ? card_d2h_gbs : card_h2d_gbs;
      c.cached_hbm_gbs = card_hbm_gbs;
      c.cached_cpu_bw_gbs = host_dram_bw_gbs;
      c.card.hbm_gbs = card_hbm_gbs;
      c.card_integrated = card_integrated;
      const char* auto_kv_env = std::getenv("VX_AUTO_KV_BUDGET");
      const bool auto_kv_on = auto_kv_env ? (std::atoi(auto_kv_env) != 0) : true;
      const uint64_t bgt_vram = has_multi_stages ? min_stage_eff_vram : eff_vram;
      const uint64_t bgt_tier_vram = has_multi_stages ? min_stage_tier_vram : card_tier_vram;
      auto_kv_on_outer = auto_kv_on;
      bgt_vram_outer = bgt_vram;
      bgt_tier_vram_outer = bgt_tier_vram;
      apply_vram_and_kv_budget(true);
      // S3 enforces max_rows <= 64 whenever active; only allow auto-128 when S3 is disabled or TP+EP is estimated 100% resident.
      const bool allow_auto_128 = (std::find(c.tracks_off.begin(), c.tracks_off.end(), "s3") != c.tracks_off.end()) ||
                                  (planned_tp_ep && tp_ep_all_resident_est_outer);
      if (!explicit_rows) {
        const int row_cap = allow_auto_128 ? gpu::kMaxWindowRows : 64;
        c.max_rows = std::min(row_cap, align_bucket(default_engine_max_rows(
                                           has_multi_stages, card_tier_vram, slots, allow_auto_128, single_high_res_est_outer)));
      }
    }
    gpu::resolve_max_context(mb, c);
    spec::SpecConfig sc;
    sc.allow_dflash2 = allow_d2_session;
    sc.dflash2_plan.prefer_en_vocab = prefer_en_vocab_early;
    sc.auto_max_rows = !explicit_rows;
    bool d2_model_on = allow_d2_env && (d2_env && !d2_env->empty());
    const bool d2_is_dmtp_dir = d2_model_on && spec::dflash2::checkpoint_is_dmtp(*d2_env);
    const bool d2_hybrid_mtp = [&] {
      const char* s = std::getenv("VX_DFLASH2_HYBRID_MTP");
      if (s && *s) return std::atoi(s) > 0;
      return d2_is_dmtp_dir;
    }();
    const bool s3_disabled = std::find(c.tracks_off.begin(), c.tracks_off.end(), "s3") != c.tracks_off.end();
    const bool s4_track_off = std::find(c.tracks_off.begin(), c.tracks_off.end(), "s4") != c.tracks_off.end();
    const int dflt_spec_rows =
        (!o.count("max-rows") && !o.count("rows") && !has_multi_stages && card_tier_vram > 0 && plan::is_small_vram_card(card_tier_vram))
            ? std::max(8, c.max_rows)
            : (d2_model_on ? std::max(40, c.max_rows) : 40);
    const int raw_max_rows = parse_strict_int(get(o, "max-rows", get(o, "rows", std::to_string(dflt_spec_rows))), "--max-rows");
    if (raw_max_rows < 1 || raw_max_rows > kMaxRows) fail("--max-rows {}: expected in [1, {}]", raw_max_rows, kMaxRows);
    sc.max_rows = align_bucket(raw_max_rows);
    sc.max_req = slots;
    sc.max_save = parse_strict_int(get(o, "max-save", "24"), "--max-save");
    if (sc.max_save < 0) fail("--max-save {}: expected >= 0", sc.max_save);
    const int req_staging = o.count("s3-staging") ? parse_strict_int(o.at("s3-staging"), "--s3-staging")
                          : o.count("staging-slots") ? parse_strict_int(o.at("staging-slots"), "--staging-slots") : 0;
    if (req_staging < 0) fail("--staging-slots {}: expected >= 0", req_staging);
    sc.staging_slots = req_staging > 0 ? req_staging
                     : explicit_rows ? std::max(96, std::min(512, c.max_rows * 10)) : 96;
    sc.draft_topk = parse_strict_int(get(o, "draft-topk", "10"), "--draft-topk");
    if (sc.draft_topk < 1) fail("--draft-topk {}: expected >= 1", sc.draft_topk);
    sc.draft_topk = spec::draft_topk_for({spec::TreePolicy{}}, sc.draft_topk);
    sc.device_sampler = get(o, "dsampler", "1") != "0";
    sc.qsa_short = get(o, "qsa-short", "1") != "0";
    sc.qsa_long = get(o, "qsa-long", "1") != "0";
    sc.topk_mapped = get(o, "topk-mapped", "1") != "0";
    auto sync_auto_rows_after_topology = [&](uint64_t tier_vram_now) {
      sc.max_req = slots;
      const bool allow_auto_128_now = s3_disabled || (planned_tp_ep && tp_ep_all_resident_est_outer);
      if (!explicit_rows) {
        const int row_cap_now = allow_auto_128_now ? gpu::kMaxWindowRows : 64;
        c.max_rows = std::min(row_cap_now,
                              align_bucket(default_engine_max_rows(
                                  has_multi_stages, tier_vram_now, slots, allow_auto_128_now, single_high_res_est_outer)));
      }
      if (!o.count("max-rows") && !o.count("rows")) {
        const int new_spec_rows =
            (!has_multi_stages && tier_vram_now > 0 && plan::is_small_vram_card(tier_vram_now))
                ? std::max(8, c.max_rows)
                : (d2_model_on ? std::max(40, c.max_rows) : 40);
        sc.max_rows = align_bucket(new_spec_rows);
      }
      if (!has_multi_stages && !o.count("mtp-rows") && !o.count("rows")) {
        sc.mtp_max_rows = align_bucket((tier_vram_now > 0 && plan::is_small_vram_card(tier_vram_now)) ? 16 : 32);
      }
    };
    // Re-evaluate multi-GPU topology WITH actual S2 SpecConfig before deciding standalone DFlash2 skip or >64 rows.
    if (has_multi_stages) {
      const bool prev_tp_ep = planned_tp_ep;
      const size_t prev_stages = n_planned_stages;
      const std::vector<int> prev_devs = planned_stage_devs;
      std::vector<int> chk_devs;
      try {
        Opt chk_opts = eff_opts;
        chk_opts["vx_quiet_preselect"] = "1";
        const auto chk_pc = multi::pipeline_from_options(chk_opts, c, mf, mb, &sc);
        n_planned_stages = std::max<size_t>(1, chk_pc.stages.size());
        planned_tp_ep = (chk_pc.mode == multi::ParallelMode::TpEp);
        for (const auto& stg : chk_pc.stages) chk_devs.push_back(stg.device);
        if (!planned_tp_ep && !explicit_rows && !s3_disabled && (c.max_rows > 64 || sc.max_rows > 64)) {
          c.max_rows = std::min(c.max_rows, 64);
          sc.max_rows = std::min(sc.max_rows, 64);
        }
      } catch (...) {
      }
      if (!chk_devs.empty() &&
          (planned_tp_ep != prev_tp_ep || n_planned_stages != prev_stages || chk_devs != prev_devs)) {
        refresh_stage_budget_from_devs(chk_devs, planned_tp_ep, true);
        sync_auto_rows_after_topology(bgt_tier_vram_outer > 0 ? bgt_tier_vram_outer : card_tier_vram);
      }
    }
    const bool d2_can_attach_topology =
        spec::dflash2::topology_allows_attach(has_multi_stages, n_planned_stages, planned_tp_ep);
    const bool d2_standalone = d2_model_on && spec::dflash2::live_enabled() && !d2_hybrid_mtp && d2_can_attach_topology;
    sc.drafter = get(o, "drafter", "");
    sc.draft_vocab = get(o, "draft-vocab", "");
    if (spec::dflash2::is_full_draft_vocab_spec(sc.draft_vocab)) {
      sc.draft_vocab.clear();
    }
    sc.draft_pph = get(o, "draft-pph", "");
    sc.mtp_joint_norm = get(o, "mtp-norm", "joint") != "stream";
    sc.draft_with_main_head = explicit_main_head_early;
    const bool dmtp_diet_active = d2_is_dmtp_dir && vram_plan.dmtp_diet && !has_multi_stages &&
                                  c.sel.mode == kern::Mode::Default && !c.sel.require_batch_invariance;
    if (dmtp_diet_active && !has_explicit_main_head_early && !has_explicit_draft_vocab_early) {
      sc.draft_with_main_head = true;  // M6.2: share target lm_head (0 B vs 147 MB duplicate Q8_0 head, exact 248K T1 vocab)
    }
    bool drafter_was_auto = false;
    if (d2_mode_ok && !o.count("arm")) {
      namespace fs = std::filesystem;
      const fs::path model_dir = mf.shards().empty() ? fs::path() : mf.shards().front().path.parent_path();
      auto pick_existing = [](const std::vector<fs::path>& cands) -> std::string {
        std::error_code ec;
        for (const auto& p : cands) {
          if (!p.empty() && fs::exists(p, ec) && fs::is_regular_file(p, ec)) return path_to_utf8(p);
        }
        return "";
      };
      auto pick_valid_drafter = [](const std::vector<fs::path>& cands) -> std::string {
        std::error_code ec;
        for (const auto& p : cands) {
          if (p.empty() || !fs::exists(p, ec) || !fs::is_regular_file(p, ec)) continue;
          const uint64_t fsz = fs::file_size(p, ec);
          if (ec || fsz < (64ULL << 20)) continue;
          std::ifstream in(p, std::ios::binary);
          char magic[4] = {0, 0, 0, 0};
          if (!in.read(magic, 4)) continue;
          const bool valid_vxd = (magic[0] == 'V' && magic[1] == 'X');
          const bool valid_gguf = (magic[0] == 'G' && magic[1] == 'G' && magic[2] == 'U' && magic[3] == 'F');
          if (valid_vxd || valid_gguf) return path_to_utf8(p);
        }
        return "";
      };
      std::vector<fs::path> public_asset_dirs;
      if (const char* ad = std::getenv("VX_ASSETS_DIR"); ad && *ad) {
        public_asset_dirs.push_back(utf8_path(ad));
      }
      if (const fs::path cdir = platform::cache_dir(); !cdir.empty()) {
        public_asset_dirs.push_back(cdir);
        public_asset_dirs.push_back(cdir / "assets");
      }
      if (const fs::path edir = executable_dir(); !edir.empty()) {
        public_asset_dirs.push_back(edir / "assets");
        if (edir.has_parent_path()) {
          public_asset_dirs.push_back(edir.parent_path() / "assets");
#ifndef CX_BRAND_SLUG
#define CX_BRAND_SLUG "cudaxceed"
#endif
          public_asset_dirs.push_back(edir.parent_path() / "share" / CX_BRAND_SLUG / "assets");
          public_asset_dirs.push_back(edir.parent_path() / "share" / "voltaxceed" / "assets");
        }
      }
      public_asset_dirs.push_back(fs::path("assets"));
      const bool is_flash_next = (mb.hp.n_layer == 48 && mb.hp.n_expert == 512 && mb.hp.n_vocab == 248320);
      const bool is_qwen4_35b = (mb.hp.n_layer == 40 && mb.hp.n_expert == 256 && mb.hp.n_vocab == 248320);
      if (c.popularity.empty() && !o.count("popularity")) {
        std::vector<fs::path> pop_cands;
        if (const char* ep = std::getenv("VX_POPULARITY"); ep && *ep) pop_cands.push_back(utf8_path(ep));
        if (!model_dir.empty()) {
          if (is_flash_next) pop_cands.push_back(model_dir / "qwen38fn_popularity.txt");
          else if (is_qwen4_35b) pop_cands.push_back(model_dir / "qwen4_popularity.txt");
          pop_cands.push_back(model_dir / "popularity.txt");
          if (is_flash_next) pop_cands.push_back(model_dir / "vx_assets" / "qwen38fn_popularity.txt");
          else if (is_qwen4_35b) pop_cands.push_back(model_dir / "vx_assets" / "qwen4_popularity.txt");
          pop_cands.push_back(model_dir / "vx_assets" / "popularity.txt");
          pop_cands.push_back(model_dir / "pop_all.bin");
        }
        for (const auto& dir : public_asset_dirs) {
          if (is_flash_next) pop_cands.push_back(dir / "qwen38fn_popularity.txt");
          else if (is_qwen4_35b) pop_cands.push_back(dir / "qwen4_popularity.txt");
          pop_cands.push_back(dir / "popularity.txt");
        }
        c.popularity = pick_existing(pop_cands);
      }
      auto resolve_auto_mtp = [&]() -> std::string {
        if (mb.has_embedded_mtp) return "@embedded";
        std::vector<fs::path> d_cands;
        if (!model_dir.empty()) {
          d_cands.push_back(model_dir / "mtp.vxd");
          if (is_flash_next) {
            d_cands.push_back(model_dir / "qwen38fn_mtp.vxd");
            d_cands.push_back(model_dir / "qwen38fn-mtp-q8dense-iq4nl-q4khead.vxd");
          }
        }
        return pick_valid_drafter(d_cands);
      };
      if (sc.drafter.empty() && !o.count("drafter") && draft_enabled_opt) {
        const char* env_drafter = std::getenv("VX_DRAFTER");
        const bool explicit_env_drafter = (env_drafter && *env_drafter);
        if (explicit_env_drafter) {
          const std::string_view ev(env_drafter);
          if (ev == "@embedded" || ev == "embedded") {
            if (!mb.has_embedded_mtp) {
              fail("VX_DRAFTER=@embedded requested, but model has no embedded MTP layer");
            }
            sc.drafter = "@embedded";
          } else {
            sc.drafter = pick_valid_drafter({utf8_path(env_drafter)});
            if (sc.drafter.empty()) {
              fail("VX_DRAFTER='{}' does not point to a valid .vxd or .gguf drafter", env_drafter);
            }
          }
        } else if (d2_standalone) {
          // Standalone DFlash2 replaces the embedded MTP drafter; skip loading ~0.8 GB of unused MTP weights,
          // while recording the fallback candidate in case the final multi-GPU plan drops to PP/Hybrid.
          sc.pp_fallback_drafter = resolve_auto_mtp();
          if (!sc.pp_fallback_drafter.empty() && !sc.draft_vocab.empty()) {
            sc.pp_fallback_draft_vocab = std::move(sc.draft_vocab);
            sc.draft_vocab.clear();
          }
          std::fprintf(stderr,
                       "[vx serve] note: standalone VX_DFLASH2_MODEL active; skipping auto-load of unused embedded MTP drafter (saves ~0.8 GB VRAM; set VX_DFLASH2_HYBRID_MTP=1 to keep MTP)\n");
        } else {
          if (d2_model_on && !d2_can_attach_topology) {
            std::fprintf(stderr,
                         "[vx serve] note: VX_DFLASH2_MODEL requires single-GPU or --parallel tp_ep (all tap layers on one rank); falling back to embedded/file MTP drafter on pipeline-parallel stages\n");
          }
          sc.drafter = resolve_auto_mtp();
        }
        drafter_was_auto = !sc.drafter.empty() && !explicit_env_drafter;
        if (sc.drafter.empty() && !d2_standalone) {
          std::fprintf(stderr,
                       "[vx serve] note: MTP drafter (embedded GGUF MTP / .vxd) not found; running target-only decode (pass --drafter <path.vxd|path.gguf|@embedded> to enable speculative decoding)\n");
        }
      }
      const bool prefer_en_vocab = prefer_en_vocab_early;
      auto resolve_auto_vocab = [&](const std::string& drafter_ref) -> std::string {
        const char* ev = std::getenv("VX_DRAFT_VOCAB");
        const std::string_view ev_sv = (ev && *ev) ? std::string_view(ev) : std::string_view{};
        if (!ev_sv.empty() && spec::dflash2::is_full_draft_vocab_spec(ev_sv)) return "";
        const fs::path d_dir = (drafter_ref == "@embedded" || drafter_ref == "embedded")
                                   ? model_dir
                                   : utf8_path(drafter_ref).parent_path();
        const uint64_t vocab_vram = has_multi_stages ? min_stage_eff_vram : eff_vram;
        const bool prefer_128k = !prefer_en_vocab && (vocab_vram == 0 || vocab_vram >= (10ULL << 30));
        std::vector<fs::path> v_cands;
        if (!ev_sv.empty()) v_cands.push_back(utf8_path(ev));
        if (prefer_en_vocab) {
          auto push_en64k = [&](const fs::path& dir) {
            if (dir.empty()) return;
            v_cands.push_back(dir / "vocab64k_en.txt");
            if (is_flash_next) v_cands.push_back(dir / "qwen38fn_en_vocab64k_ids.txt");
            if (is_qwen4_35b) v_cands.push_back(dir / "qwen4_en_vocab64k_ids.txt");
          };
          push_en64k(d_dir);
          if (!model_dir.empty()) {
            push_en64k(model_dir);
            push_en64k(model_dir / "vx_assets");
          }
          for (const auto& dir : public_asset_dirs) push_en64k(dir);
        }
        if (!d_dir.empty()) {
          v_cands.push_back(d_dir / "vocab64k_en.txt");
          if (is_flash_next && prefer_128k) v_cands.push_back(d_dir / "qwen38fn_enko_vocab128k_ids.txt");
          if (is_flash_next) v_cands.push_back(d_dir / "qwen38fn_vocab64k_ids.txt");
          if (is_qwen4_35b && prefer_128k) v_cands.push_back(d_dir / "qwen4_enko_vocab128k_ids.txt");
          if (is_qwen4_35b) v_cands.push_back(d_dir / "qwen4_ko_vocab64k_ids.txt");
          v_cands.push_back(d_dir / "vocab64k_ids.txt");
        }
        if (!model_dir.empty()) {
          if (is_flash_next && prefer_128k) v_cands.push_back(model_dir / "qwen38fn_enko_vocab128k_ids.txt");
          if (is_flash_next) v_cands.push_back(model_dir / "qwen38fn_vocab64k_ids.txt");
          if (is_qwen4_35b && prefer_128k) v_cands.push_back(model_dir / "qwen4_enko_vocab128k_ids.txt");
          if (is_qwen4_35b) v_cands.push_back(model_dir / "qwen4_ko_vocab64k_ids.txt");
          v_cands.push_back(model_dir / "vocab64k_ids.txt");
          if (is_flash_next && prefer_128k) v_cands.push_back(model_dir / "vx_assets" / "qwen38fn_enko_vocab128k_ids.txt");
          if (is_flash_next) v_cands.push_back(model_dir / "vx_assets" / "qwen38fn_vocab64k_ids.txt");
          if (is_qwen4_35b && prefer_128k) v_cands.push_back(model_dir / "vx_assets" / "qwen4_enko_vocab128k_ids.txt");
          if (is_qwen4_35b) v_cands.push_back(model_dir / "vx_assets" / "qwen4_ko_vocab64k_ids.txt");
          v_cands.push_back(model_dir / "vx_assets" / "vocab64k_ids.txt");
        }
        for (const auto& dir : public_asset_dirs) {
          if (is_flash_next && prefer_128k) v_cands.push_back(dir / "qwen38fn_enko_vocab128k_ids.txt");
          if (is_flash_next) v_cands.push_back(dir / "qwen38fn_vocab64k_ids.txt");
          if (is_qwen4_35b && prefer_128k) v_cands.push_back(dir / "qwen4_enko_vocab128k_ids.txt");
          if (is_qwen4_35b && lg_mode_early != spec::LangGuardMode::Off) v_cands.push_back(dir / "qwen4_ko_vocab64k_ids.txt");
          v_cands.push_back(dir / "vocab64k_ids.txt");
        }
        return pick_existing(v_cands);
      };
      if (sc.draft_vocab.empty() && !o.count("draft-vocab") && !sc.draft_with_main_head) {
        if (!sc.drafter.empty()) {
          sc.draft_vocab = resolve_auto_vocab(sc.drafter);
        } else if (!sc.pp_fallback_drafter.empty() && sc.pp_fallback_draft_vocab.empty()) {
          sc.pp_fallback_draft_vocab = resolve_auto_vocab(sc.pp_fallback_drafter);
        }
      }
      if (!sc.drafter.empty() && !sc.draft_vocab.empty() && sc.draft_pph.empty() && !o.count("draft-pph")) {
        if (const char* epph = std::getenv("VX_DRAFT_PPH");
            epph && *epph && std::string_view(epph) != "0" && std::string_view(epph) != "off" && std::string_view(epph) != "none") {
          sc.draft_pph = pick_existing({utf8_path(epph)});
        }
      }
    }
    const int dflt_mtp_rows =
        (dmtp_diet_active && !has_explicit_mtp_rows_early)
            ? spec::dflash2::dmtp_diet_default_mtp_rows(slots)
            : ((!has_explicit_mtp_rows_early && !has_multi_stages && card_tier_vram > 0 && plan::is_small_vram_card(card_tier_vram))
                   ? 16
                   : 32);
    const int raw_mtp_rows = has_explicit_mtp_rows_early ? explicit_mtp_rows_early : dflt_mtp_rows;
    sc.mtp_max_rows = align_bucket(raw_mtp_rows);
    auto estimate_mtp_vram_now = [&](const spec::SpecConfig& cur_sc, size_t cur_stages, bool cur_tp_ep,
                                     int cur_slots, bool cur_dmtp_diet) -> uint64_t {
      if (cur_sc.drafter.empty()) return 0ULL;
      spec::dflash2::NativeMtpVramParams mp{};
      mp.kind = (cur_sc.drafter == "@embedded" || cur_sc.drafter == "embedded")
                    ? spec::dflash2::MtpDrafterKind::Embedded
                    : spec::dflash2::MtpDrafterKind::External;
      mp.embedded_mtp_bytes = mb.bytes.mtp;
      mp.n_expert = mb.hp.n_expert;
      mp.n_expert_used = mb.hp.n_expert_used;
      mp.n_stages = std::max<size_t>(1, cur_stages);
      mp.tp_ep = cur_tp_ep;
      mp.slots = cur_slots;
      mp.explicit_mtp_rows = has_explicit_mtp_rows_early ? explicit_mtp_rows_early : -1;
      mp.allow_auto_vocab = allow_auto_vocab_early;
      mp.allow_mtp_lru = allow_mtp_lru_early;
      mp.has_explicit_main_head = has_explicit_main_head_early;
      mp.explicit_main_head = explicit_main_head_early;
      mp.has_explicit_draft_vocab = has_explicit_draft_vocab_early;
      mp.explicit_draft_vocab = explicit_draft_vocab_early;
      if (!cur_sc.draft_with_main_head) {
        mp.resolved_compact_vocab = !cur_sc.draft_vocab.empty();
      }
      mp.has_explicit_mtp_resident = has_explicit_mtp_resident_early;
      mp.explicit_mtp_resident = explicit_mtp_resident_early;
      const auto est = spec::dflash2::estimate_native_mtp_vram(mp);
      return cur_dmtp_diet ? est.diet_bytes : est.base_bytes;
    };
    {
      const uint64_t fit_vram = has_multi_stages ? min_stage_eff_vram : eff_vram;
      if (fit_vram > 0) {
        const uint64_t raw_fit_dense =
            has_multi_stages ? ((mb.bytes.dense / std::max<size_t>(1, n_planned_stages)) + 550'000'000ULL) : mb.bytes.dense;
        const uint64_t stg_dense = raw_fit_dense > vram_plan_dense_savings
                                       ? (raw_fit_dense - vram_plan_dense_savings)
                                       : 0ULL;
        const bool s4_active_fit = c.prefill_allowed && !s4_track_off && !planned_tp_ep;
        const bool pf_1buf_fit = vram_plan.pf_1buf || c.auto_prefill_bufs == 1 ||
                                 (std::getenv("VX_PF_BUFS") && std::atoi(std::getenv("VX_PF_BUFS")) == 1);
        const uint64_t s4_min_b =
            s4_active_fit ? (c.prefill_workspace_bytes >= 0
                                 ? static_cast<uint64_t>(c.prefill_workspace_bytes)
                                 : (pf_1buf_fit ? 1'100'000'000ULL : 1'570'000'000ULL))
                          : 0ULL;
        const uint64_t mtp_est_b =
            estimate_mtp_vram_now(sc, has_multi_stages ? n_planned_stages : 1, planned_tp_ep, slots, dmtp_diet_active);
        const uint64_t base_rt_b =
            has_multi_stages ? 900'000'000ULL : (c.max_rows <= 8 ? 500'000'000ULL : 1'100'000'000ULL);
        const uint64_t rt_fixed_b = base_rt_b + (drafter_was_auto ? 0ULL : mtp_est_b);
        const uint64_t auto_mtp_b = drafter_was_auto ? mtp_est_b : 0ULL;
        plan::ExtraKvCurve fit_d2_curve{};
        if (d2_model_on && sc.allow_dflash2 && d2_can_attach_topology && (!d2_is_dmtp_dir || !sc.drafter.empty())) {
          const bool d2_req_auto_mtp = d2_is_dmtp_dir && drafter_was_auto;
          if (!has_multi_stages) {
            stage_eff_vram_by_dev[c.device] = eff_vram;
            fit_d2_curve = make_dflash2_kv_curve_for_devs({c.device}, fit_vram, slots, c.max_context, d2_req_auto_mtp, stage_d2_hint, vram_d2_plan);
          } else if (planned_tp_ep && !planned_stage_devs.empty()) {
            fit_d2_curve = make_dflash2_kv_curve_for_devs(planned_stage_devs, fit_vram, slots, c.max_context, d2_req_auto_mtp, stage_d2_hint, vram_d2_plan);
          }
        }
        auto fit = plan::resolve_kv_budget(fit_vram, stg_dense, s4_min_b, rt_fixed_b, auto_mtp_b,
                                           kv_b_per_tok, state_b_per_slot, slots, c.max_context,
                                           pin_slots, pin_ctx, pin_prefill || has_multi_stages, fit_d2_curve);
        if (fit.disable_s4_prefill && s4_active_fit && c.prefill_workspace_bytes < 0 && !pin_prefill && !has_multi_stages) {
          constexpr uint64_t kS4Compact1BufMinBytes = 960'000'000ULL;
          if (s4_min_b > kS4Compact1BufMinBytes) {
            const auto fit_1buf = plan::resolve_kv_budget(
                fit_vram, stg_dense, kS4Compact1BufMinBytes, rt_fixed_b, auto_mtp_b,
                kv_b_per_tok, state_b_per_slot, slots, c.max_context,
                pin_slots, pin_ctx, false, fit_d2_curve);
            if (!fit_1buf.disable_s4_prefill) {
              fit = fit_1buf;
              c.auto_prefill_bufs = 1;
            }
          }
        }
        if (fit.disable_auto_mtp && !sc.drafter.empty()) {
          std::fprintf(stderr,
                       "[vx serve] note: disabling auto-discovered MTP drafter on %.2f GB VRAM budget to fit model dense + prefill workspace (pass --drafter <path.vxd> to force)\n",
                       static_cast<double>(fit_vram) / 1e9);
          sc.drafter.clear();
          sc.draft_vocab.clear();
          sc.draft_pph.clear();
          drafter_was_auto = false;
        }
        if (fit.disable_s4_prefill && !pin_prefill && !has_multi_stages) {
          std::fprintf(stderr,
                       "[vx serve] note: disabling S4 prefill workspace on %.2f GB ultra-low VRAM budget; using decode-chain prefill (pass --prefill-ws-mb <MB> to override)\n",
                       static_cast<double>(fit_vram) / 1e9);
          c.prefill_allowed = false;
        }
        if (fit.clamped) {
          const char* env_kvr = std::getenv("VX_KV_RAM");
          const bool kv_ram_ok = (!env_kvr || !*env_kvr || std::atoi(env_kvr) != 0);
          if (pin_ctx && kv_ram_ok && fit.ctx < c.max_context && fit.ctx >= 2048) {
            const int vram_pool_pg = std::max<int>(64, (fit.slots * fit.ctx + 63) / 64);
            c.kv_pool_pages = (c.kv_pool_pages > 0) ? std::min(c.kv_pool_pages, vram_pool_pg) : vram_pool_pg;
            c.kv_ram_overflow = true;
            std::fprintf(stderr,
                         "[vx serve] note: keeping pinned --ctx %d via active KvTier::Ram overflow (VRAM KV capped to %d pages = %dx%d tokens, %.2f GB VRAM budget)\n",
                         c.max_context, c.kv_pool_pages, fit.slots, fit.ctx, static_cast<double>(fit_vram) / 1e9);
            slots = fit.slots;
            c.max_requests = slots;
            sc.max_req = slots;
          } else {
            std::fprintf(stderr,
                         "[vx serve] note: clamped serving KV budget from %dx%d to %dx%d to fit %.2f GB VRAM budget\n",
                         slots, c.max_context, fit.slots, fit.ctx, static_cast<double>(fit_vram) / 1e9);
            slots = fit.slots;
            c.max_requests = slots;
            sc.max_req = slots;
            c.max_context = fit.ctx;
          }
          if (!explicit_rows) {
            c.max_rows = align_bucket(default_engine_max_rows(has_multi_stages, card_tier_vram, slots,
                                                              false, single_high_res_est_outer));
          }
        }
      }
    }
    if (d2_model_on && d2_is_dmtp_dir && sc.drafter.empty()) {
      d2_model_on = false;
      sc.allow_dflash2 = false;
    }
    sc.dflash2_plan = vram_d2_plan;
    sc.dflash2_model_hint = stage_d2_hint;
    sc.dflash2_ep_world = (has_multi_stages && planned_tp_ep) ? static_cast<int>(n_planned_stages) : 1;
    sc.dflash2_tp_devices = (has_multi_stages && !planned_stage_devs.empty())
                                ? planned_stage_devs
                                : std::vector<int>{c.device};
    auto apply_single_gpu_dflash2_s3_reserve = [&](gpu::Config& target_c, const spec::SpecConfig& target_sc,
                                                   int target_slots, int target_ctx) {
      target_c.dflash2_reserve_bytes = 0ULL;
      if (!d2_model_on || !target_sc.allow_dflash2 || (d2_is_dmtp_dir && target_sc.drafter.empty()) ||
          !d2_build_live) return;
      const auto da_single = spec::dflash2::resolve_env_device_assignment();
      const bool on_primary = da_single.primary_on(target_c.device, target_c.device);
      const bool on_secondary = !on_primary && da_single.secondary_on(target_c.device, target_c.device);
      if (!on_primary && !on_secondary) return;
      const auto d2_shape_res = spec::dflash2::read_checkpoint_shape(*d2_env, mb.hp.n_embd, mb.hp.n_vocab);
      const int d1_phys_dev = on_primary ? target_c.device : da_single.resolved_dev1(target_c.device);
      const auto itp_s = phys_vram_by_dev.find(d1_phys_dev);
      const uint64_t d1_raw_phys =
          (itp_s != phys_vram_by_dev.end()) ? itp_s->second : (d1_phys_dev == target_c.device ? target_c.card.vram : 0ULL);
      const uint64_t d1_eff_vram = spec::dflash2::effective_draft_vram_bytes(d1_phys_dev, d1_raw_phys);
      const auto itp_exec = phys_vram_by_dev.find(target_c.device);
      const uint64_t exec_raw_phys =
          (itp_exec != phys_vram_by_dev.end()) ? itp_exec->second : target_c.card.vram;
      const uint64_t exec_eff_vram = on_secondary
          ? spec::dflash2::effective_draft_vram_bytes(target_c.device, exec_raw_phys)
          : d1_eff_vram;
      const int cc_maj = cc_major_for_dev(target_c.device, target_c.card.cc_major);
      const int eff_slots = on_secondary ? 1 : target_slots;
      const auto single_hint = (target_sc.dflash2_model_hint.total_model_vram_bytes > 0)
                                   ? target_sc.dflash2_model_hint
                                   : make_d2_hint(
                                         mb.bytes.dense > vram_plan_dense_savings ? (mb.bytes.dense - vram_plan_dense_savings) : 0ULL,
                                         mb.bytes.routed_expert);
      const auto vp_res = spec::dflash2::make_env_engine_vram_params(
          *d2_env, d2_shape_res, gguf_dir_d2, emb_type_d2, mb.hp.n_vocab, eff_slots, target_ctx,
          d1_eff_vram, {}, out_type_d2, cc_maj, emb_rows_d2, out_rows_d2, exec_eff_vram, single_hint,
          target_sc.dflash2_plan);
      target_c.dflash2_reserve_bytes = spec::dflash2::estimate_engine_vram_bytes(d2_shape_res, vp_res);
    };
    if (!has_multi_stages) {
      apply_single_gpu_dflash2_s3_reserve(c, sc, slots, c.max_context);
    }
    sc.draft_topk = parse_strict_int(get(o, "draft-topk", "10"), "--draft-topk");
    if (sc.draft_topk < 1) fail("--draft-topk {}: expected >= 1", sc.draft_topk);
    sc.prune_lambda_mb = parse_strict_double(get(o, "prune", "8"), "--prune");
    if (sc.prune_lambda_mb < 0.0) fail("--prune {}: expected >= 0", sc.prune_lambda_mb);
    sc.device_sampler = get(o, "dsampler", "1") != "0";
    sc.gdn_fork = parse_strict_int(get(o, "gdn-fork", "15"), "--gdn-fork");
    sc.qsa_fork = parse_strict_int(get(o, "qsa-fork", "15"), "--qsa-fork");
    sc.shared_fork = parse_strict_int(get(o, "shared-fork", "15"), "--shared-fork");
    sc.qsa_short = get(o, "qsa-short", "1") != "0";
    sc.qsa_long = get(o, "qsa-long", "1") != "0";
    sc.topk_mapped = get(o, "topk-mapped", "1") != "0";
    sc.qsa_fold = parse_strict_int(get(o, "qsa-fold", "2"), "--qsa-fold");
    if (sc.qsa_fold < 1) fail("--qsa-fold {}: expected >= 1", sc.qsa_fold);
    sc.mtp_attn_c16 = get(o, "mtp-attn-c16", "1") != "0";
    sc.mtp_in_fuse = get(o, "mtp-in-fuse", "1") != "0";
    sc.mtp_miss_skip = get(o, "mtp-miss-skip", "0") != "0";
    sc.mtp_resident = explicit_mtp_resident_early;
    if (dmtp_diet_active && !has_explicit_mtp_resident_early && sc.mtp_resident < 0 &&
        mb.hp.n_expert >= 128 && allow_mtp_lru_early) {
      const int diet_res =
          spec::dflash2::compute_dmtp_diet_mtp_resident(mb.hp.n_expert, mb.hp.n_expert_used, sc.mtp_max_rows);
      if (diet_res > 0) sc.mtp_resident = diet_res;
      std::fprintf(stderr,
                   "[vx serve] note: lightweight DMTP diet active (main-head=%d, mtp_rows=%d, mtp_resident=%d/%d, dflash2 q4=%d)\n",
                   sc.draft_with_main_head ? 1 : 0, sc.mtp_max_rows, sc.mtp_resident, mb.hp.n_expert, vram_plan.dflash2_q4);
    }
    sc.after_late = get(o, "after-late", "1") == "1";
    sc.commit_sync = get(o, "commit-sync", "0") != "0";
    if (const char* cs_e = std::getenv("VX_COMMIT_SYNC"); cs_e && *cs_e) sc.commit_sync = (std::atoi(cs_e) != 0);
    sc.s3_prune = get(o, "s3-prune", "1") != "0";
    sc.ple_ahead = parse_strict_int(get(o, "ple-ahead", "2"), "--ple-ahead");
    if (sc.ple_ahead < 0) fail("--ple-ahead {}: expected >= 0", sc.ple_ahead);
    sc.commit_pass0 = get(o, "commit-pass0", "1") != "0";
    if (o.count("batch-adapt")) sc.batch_adapt = parse_strict_int(o.at("batch-adapt"), "--batch-adapt");
    if (o.count("fuse-chain")) {
      const std::string& fs = o.at("fuse-chain");
      const int v = (fs == "all") ? 15 : std::max(0, parse_strict_int(fs, "--fuse-chain"));
      sc.fuse_chain = v | 0x100;
    } else if (const char* s = std::getenv("VX_FUSE_CHAIN"); s && *s) {
      const int v = (std::strcmp(s, "all") == 0) ? 15 : std::max(0, std::atoi(s));
      sc.fuse_chain = v | 0x100;
    }
    // Language guard (--lang-guard off|auto|force|auto-en|force-en|auto-latin|force-latin|auto-ko-only|force-ko-only,
    // --lang-profile ko-en|en|latin|ko, optional --ban-mask <file>) and Korean-conversation-only
    // soft English prose penalty (--ko-en-penalty off|on|<float>|force[:<float>], VX_KO_EN_PENALTY).
    {
      lg_mode_ = lg_mode_early;
      const spec::LangGuardProfile lg_profile = lg_profile_early;
      sc.dflash2_plan.prefer_en_vocab = prefer_en_vocab_early;

      // Default OFF (opt-in via `--ko-en-penalty on|<float>` or `VX_KO_EN_PENALTY=on|<float>`).
      std::string ko_en_str = o.count("ko-en-penalty") ? o.at("ko-en-penalty") : "";
      if (ko_en_str.empty()) {
        if (const char* eke = std::getenv("VX_KO_EN_PENALTY"); eke && *eke) ko_en_str = eke;
      }
      ko_en_cfg_ = spec::parse_ko_en_penalty_opt(ko_en_str, /*auto_default_on=*/false);

      {
        std::string bm_path = o.count("ban-mask") ? o.at("ban-mask") : "";
        if (bm_path.empty()) {
          if (const auto ebm = platform::env_utf8("VX_BAN_MASK"); ebm && !ebm->empty()) bm_path = *ebm;
        }
        const auto* tv = mf.kv("tokenizer.ggml.tokens");
        const bool has_gguf_tokens =
            tv && tv->type == gguf::ValueType::ARRAY && tv->elem == gguf::ValueType::STRING && !tv->strings.empty();
        if (lg_mode_ != spec::LangGuardMode::Off) {
          if (!bm_path.empty()) {
            lg_mask_ = spec::load_lang_guard_mask_file(utf8_path(bm_path), mb.hp.n_vocab, lg_profile);
            if (!spec::populate_lang_guard_aux_from_gguf(lg_mask_, mf, mb.hp.n_vocab, lg_profile)) {
              std::fprintf(stderr,
                           "[vx serve] note: GGUF lacks tokenizer.ggml.tokens; --ban-mask auto mode uses raw ban bits without role/punct/hangul heuristics\n");
            }
          } else {
            lg_mask_ = spec::build_lang_guard_mask_from_gguf(mf, mb.hp.n_vocab, lg_profile);
          }
          sc.lang_guard_ban_bits = lg_mask_.ban_bits;
          c.lang_guard_ban_bits = lg_mask_.ban_bits;
          std::fprintf(stderr, "[vx serve] lang-guard=%s profile=%s active (%d/%d banned tokens, source=%s)\n",
                       spec::lang_guard_mode_name(lg_mode_), spec::lang_guard_profile_name(lg_profile),
                       lg_mask_.n_banned, lg_mask_.vocab,
                       bm_path.empty() ? "gguf-tokenizer" : bm_path.c_str());
        } else if (has_gguf_tokens) {
          // Hard ban is off; build en_soft mask + UTF-8 table so per-request vx_ko_en_penalty works
          // out of the box even under default server config (with zero overhead when unused via standby).
          lg_mask_ = spec::build_lang_guard_mask_from_gguf(mf, mb.hp.n_vocab, spec::LangGuardProfile::KoEn);
        } else {
          ko_en_cfg_ = spec::KoEnPenaltyConfig{};
        }
        if (lg_mask_.has_en_soft()) {
          sc.lang_guard_en_soft_bits = lg_mask_.en_soft_bits;
          c.lang_guard_en_soft_bits = lg_mask_.en_soft_bits;
          if (ko_en_cfg_.enabled) {
            std::fprintf(stderr,
                         "[vx serve] ko-en-penalty=%s (%.2f on %d/%d Latin prose tokens, %s)\n",
                         ko_en_cfg_.force ? "force" : "auto",
                         ko_en_cfg_.penalty, lg_mask_.n_en_soft, lg_mask_.vocab,
                         ko_en_cfg_.force ? "all requests" : "Korean conversations only");
          }
        } else if (ko_en_cfg_.enabled) {
          ko_en_cfg_ = spec::KoEnPenaltyConfig{};
        }
        sc.lang_guard_standby = (lg_mode_ == spec::LangGuardMode::Off && !ko_en_cfg_.enabled);
        c.lang_guard_standby = sc.lang_guard_standby;
      }
      has_lang_guard_engine_ = !sc.lang_guard_ban_bits.empty() || !sc.lang_guard_en_soft_bits.empty();
    }
    // the scheduler drafts chains only (sched.cpp: an item's policy is the configured c_.policy, branch 1)
    sc.draft_topk = spec::draft_topk_for({spec::TreePolicy{}}, sc.draft_topk);
    host_sampler_ = get(o, "dsampler", "1") == "0";
    mf_ = &mf;
    mb_ = &mb;
    cfg_ = c;
    scfg_ = sc;
    opts_ = eff_opts;
    if (!sc.allow_dflash2 && dflash2_pin_.dev >= 0) {
      spec::dflash2::release_replica_draft_device(dflash2_pin_.dev);
      dflash2_pin_.dev = -1;
    }
    const bool auto_multi = has_multi_stages && orig_auto_multi;
    try {
      se_ = spec::internal::make_pipeline_spec(mf, mb, c, sc, opts_);
    } catch (const std::exception& ex) {
      if (!auto_multi) throw;
      probe::Result pr_fb;
      probe::Options po_fb;
      po_fb.measure_memory = false;
      po_fb.measure_links = false;
      probe::probe_gpus(pr_fb, po_fb);
      int best_dev = c.device;
      uint64_t best_vram = 0;
      uint64_t best_vram_free = 0;
      std::string best_driver_model;
      int best_link_score = -1;
      int best_mem_clk_mhz = 0;
      for (const auto& g : pr_fb.gpus) {
        if (!g.error.empty()) continue;
        kern::CardKey ck;
        ck.set_pcie_link(g.pcie_gen, g.pcie_width, g.pcie_gen_max, g.pcie_width_max);
        const int link_score = std::max(1, ck.pcie_gen) * std::max(1, ck.pcie_width);
        if (g.vram_total > best_vram || (g.vram_total == best_vram && link_score > best_link_score)) {
          best_vram = g.vram_total;
          best_vram_free = g.vram_free;
          best_driver_model = g.driver_model;
          best_link_score = link_score;
          best_mem_clk_mhz = g.mem_clock_max_mhz;
          best_dev = g.index;
          c.card.name = g.name;
          c.card.vram = g.vram_total;
          c.card.cc_major = g.cc_major;
          c.card.cc_minor = g.cc_minor;
          c.card.set_pcie_link(g.pcie_gen, g.pcie_width, g.pcie_gen_max, g.pcie_width_max);
          c.card.app_clock_mhz = g.sm_clock_cur_mhz > 0 ? g.sm_clock_cur_mhz : g.sm_clock_max_mhz;
          c.card_integrated = g.integrated;
        }
      }
      c.device = best_dev;
      const uint64_t fb_tier_vram = tier_vram_for_device(best_vram, c.device);
      bool fb_sim_applied = false;
      const uint64_t fb_eff_vram =
          effective_vram_budget(c.card.vram, best_vram_free, best_driver_model, c.device, &fb_sim_applied);
      if (fb_sim_applied) {
        c.card.vram = fb_eff_vram;
        c.sim_vram_applied = true;
      }
      const probe::Result hw_fb = load_cached_hw_probe({c.device});
      for (const auto& l : hw_fb.links) {
        if (l.gpu == c.device && l.h2d_gbs > 0.0) {
          c.cached_h2d_gbs = l.h2d_gbs;
          c.cached_d2h_gbs = l.d2h_gbs > 0.0 ? l.d2h_gbs : l.h2d_gbs;
          if (l.hbm_gbs > 0.0) c.cached_hbm_gbs = l.hbm_gbs;
          break;
        }
      }
      if (c.cached_hbm_gbs <= 0.0 && c.card.vram > 0) {
        c.cached_hbm_gbs = plan::estimate_unprobed_hbm_gbs(c.card.cc_major, c.card.cc_minor, c.card.vram,
                                                           best_mem_clk_mhz, c.card_integrated);
      }
      c.card.hbm_gbs = c.cached_hbm_gbs;
      if (fb_tier_vram > 0 && plan::is_small_vram_card(fb_tier_vram)) {
        if (!pin_slots) {
          slots = plan::recommended_serve_slots(fb_tier_vram);
          c.max_requests = slots;
          sc.max_req = slots;
        }
        if (!pin_ctx && c.max_context > plan::recommended_serve_context(fb_tier_vram)) {
          c.max_context = plan::recommended_serve_context(fb_tier_vram);
        }
      }
      if (!explicit_rows) {
        c.max_rows = align_bucket(default_engine_max_rows(false, fb_tier_vram, slots, false, single_high_res_est_outer));
        if (!o.count("max-rows") && !o.count("rows")) {
          sc.max_rows = align_bucket((fb_tier_vram > 0 && plan::is_small_vram_card(fb_tier_vram))
                                         ? std::max(8, c.max_rows)
                                         : 40);
        }
        if (!o.count("mtp-rows") && !o.count("rows")) {
          sc.mtp_max_rows = align_bucket((fb_tier_vram > 0 && plan::is_small_vram_card(fb_tier_vram)) ? 16 : 32);
        }
        if (!o.count("s3-staging") && !o.count("staging-slots")) {
          sc.staging_slots = 96;
        }
      }
      if (d2_model_on && sc.allow_dflash2 && !d2_hybrid_mtp && drafter_was_auto && !sc.drafter.empty()) {
        // Multi-GPU previously loaded auto-MTP because PP could not attach standalone DFlash2; on single-GPU fallback
        // standalone DFlash2 attaches directly, so drop the unused auto-MTP to reclaim ~0.8 GB VRAM.
        sc.pp_fallback_drafter = std::move(sc.drafter);
        sc.drafter.clear();
        if (!sc.draft_vocab.empty()) {
          sc.pp_fallback_draft_vocab = std::move(sc.draft_vocab);
          sc.draft_vocab.clear();
        }
        sc.draft_pph.clear();
        drafter_was_auto = false;
      }
      if (fb_eff_vram > 0) {
        // Re-evaluate fallback GPU bandwidth, unpinned slots/ctx KV budget, VRAM plan, auto rows, and DFlash2 plan.
        refresh_stage_budget_from_devs({c.device}, /*is_tp_ep_now=*/false, true, fb_eff_vram, fb_tier_vram);
        sync_auto_rows_after_topology(fb_tier_vram);
        const bool fb_dmtp_diet_active = d2_is_dmtp_dir && vram_plan.dmtp_diet &&
                                         c.sel.mode == kern::Mode::Default && !c.sel.require_batch_invariance;
        if (fb_dmtp_diet_active) {
          if (!has_explicit_main_head_early && !has_explicit_draft_vocab_early) {
            sc.draft_with_main_head = true;
            sc.draft_vocab.clear();
          }
          if (!has_explicit_mtp_rows_early) {
            sc.mtp_max_rows = spec::dflash2::dmtp_diet_default_mtp_rows(slots);
          }
          if (!has_explicit_mtp_resident_early && sc.mtp_resident < 0 &&
              mb.hp.n_expert >= 128 && allow_mtp_lru_early) {
            const int diet_res =
                spec::dflash2::compute_dmtp_diet_mtp_resident(mb.hp.n_expert, mb.hp.n_expert_used, sc.mtp_max_rows);
            if (diet_res > 0) sc.mtp_resident = diet_res;
          }
        }
        const bool s4_active_fb = c.prefill_allowed && !s4_track_off;
        const bool pf_1buf_fb = c.auto_prefill_bufs == 1 ||
                                (std::getenv("VX_PF_BUFS") && std::atoi(std::getenv("VX_PF_BUFS")) == 1);
        const uint64_t s4_min_b =
            s4_active_fb ? (c.prefill_workspace_bytes >= 0
                                ? static_cast<uint64_t>(c.prefill_workspace_bytes)
                                : (pf_1buf_fb ? 1'100'000'000ULL : 1'570'000'000ULL))
                         : 0ULL;
        const uint64_t mtp_est_b = estimate_mtp_vram_now(sc, 1, false, slots, fb_dmtp_diet_active);
        const uint64_t base_rt_b = c.max_rows <= 8 ? 500'000'000ULL : 1'100'000'000ULL;
        const uint64_t rt_fixed_b = base_rt_b + (drafter_was_auto ? 0ULL : mtp_est_b);
        const uint64_t auto_mtp_b = drafter_was_auto ? mtp_est_b : 0ULL;
        plan::ExtraKvCurve fb_d2_curve{};
        const uint64_t fb_dense = mb.bytes.dense > vram_plan_dense_savings ? (mb.bytes.dense - vram_plan_dense_savings) : 0ULL;
        sc.dflash2_plan = vram_d2_plan;
        sc.dflash2_plan.prefer_en_vocab = prefer_en_vocab_early;
        sc.dflash2_ep_world = 1;
        sc.dflash2_tp_devices = {c.device};
        sc.dflash2_model_hint = stage_d2_hint.total_model_vram_bytes > 0
                                    ? stage_d2_hint
                                    : make_d2_hint(fb_dense, mb.bytes.routed_expert);
        if (d2_model_on && sc.allow_dflash2 && (!d2_is_dmtp_dir || !sc.drafter.empty())) {
          stage_eff_vram_by_dev[c.device] = fb_eff_vram;
          fb_d2_curve = make_dflash2_kv_curve_for_devs(
              {c.device}, fb_eff_vram, slots, c.max_context, d2_is_dmtp_dir && drafter_was_auto,
              sc.dflash2_model_hint, sc.dflash2_plan);
        }
        auto fit = plan::resolve_kv_budget(fb_eff_vram, fb_dense, s4_min_b, rt_fixed_b, auto_mtp_b,
                                           kv_b_per_tok, state_b_per_slot, slots, c.max_context,
                                           pin_slots, pin_ctx, pin_prefill, fb_d2_curve);
        if (fit.disable_s4_prefill && s4_active_fb && c.prefill_workspace_bytes < 0 && !pin_prefill) {
          constexpr uint64_t kS4Compact1BufMinBytes = 960'000'000ULL;
          if (s4_min_b > kS4Compact1BufMinBytes) {
            const auto fit_1buf = plan::resolve_kv_budget(
                fb_eff_vram, fb_dense, kS4Compact1BufMinBytes, rt_fixed_b, auto_mtp_b,
                kv_b_per_tok, state_b_per_slot, slots, c.max_context,
                pin_slots, pin_ctx, false, fb_d2_curve);
            if (!fit_1buf.disable_s4_prefill) {
              fit = fit_1buf;
              c.auto_prefill_bufs = 1;
            }
          }
        }
        if (fit.disable_auto_mtp && !sc.drafter.empty()) {
          sc.drafter.clear();
          sc.draft_vocab.clear();
          sc.draft_pph.clear();
          drafter_was_auto = false;
        }
        if (fit.disable_s4_prefill && !pin_prefill) c.prefill_allowed = false;
        if (fit.clamped) {
          const char* env_kvr = std::getenv("VX_KV_RAM");
          const bool kv_ram_ok = (!env_kvr || !*env_kvr || std::atoi(env_kvr) != 0);
          if (pin_ctx && kv_ram_ok && fit.ctx < c.max_context && fit.ctx >= 2048) {
            const int vram_pool_pg = std::max<int>(64, (fit.slots * fit.ctx + 63) / 64);
            c.kv_pool_pages = (c.kv_pool_pages > 0) ? std::min(c.kv_pool_pages, vram_pool_pg) : vram_pool_pg;
            c.kv_ram_overflow = true;
            slots = fit.slots;
            c.max_requests = slots;
            sc.max_req = slots;
          } else {
            slots = fit.slots;
            c.max_requests = slots;
            sc.max_req = slots;
            c.max_context = fit.ctx;
          }
          if (!explicit_rows) {
            c.max_rows = align_bucket(default_engine_max_rows(false, fb_tier_vram, slots,
                                                              false, single_high_res_est_outer));
          }
        }
      }
      if (d2_is_dmtp_dir && sc.drafter.empty()) sc.allow_dflash2 = false;
      gpu::resolve_max_context(mb, c);
      apply_single_gpu_dflash2_s3_reserve(c, sc, slots, c.max_context);
      opts_.erase("stages");
      opts_.erase("stages_auto");
      opts_["device"] = std::to_string(c.device);
      c.track_opts.erase("s7");
      cfg_ = c;
      scfg_ = sc;
      std::fprintf(stderr,
                   "[vx serve] warning: multi-card auto-stage initialization failed (%s); falling back to single card %d\n",
                   ex.what(), c.device);
      se_ = spec::internal::make_pipeline_spec(mf, mb, c, sc, opts_);
    }
    se_->set_device_sampler(sc.device_sampler);
    const bool d2_live_attached = sync_from_live_engine(*se_, &c, &sc, /*update_max_rows_info=*/false);
    auto* pp = spec::internal::pipeline_of(*se_);
    const bool multi_pp = pp && pp->n_stages() > 1;
    const bool multi_tpep = multi_pp && pp->has_tp_ep();
    const bool multi_hybrid = multi_pp && pp->is_hybrid();
    const char* env_ws_lend = std::getenv("VX_WS_LEND");
    ws_lend_on_ = (!env_ws_lend || !*env_ws_lend || std::atoi(env_ws_lend) != 0) &&
                  cfg_.prefill_allowed && !multi_tpep && cfg_.sel.mode == kern::Mode::Default && !cfg_.sel.verify;
    if (ws_lend_on_) {
      (void)se_->release_prefill_workspace();
      ws_lent_ = true;
    }

    info_.name = std::format("gpu: S2 verify windows on S1{}{}", c.tracks_off.empty() ? " + tracks" : " (tracks off: " + track_off + ")",
                             multi_pp ? std::format(" ({}-{})", multi_hybrid ? "Hybrid" : (multi_tpep ? "TP-EP" : "PP"), pp->n_stages()) : "");
    info_.n_vocab = mb.hp.n_vocab;
    if (const auto* t = mf.kv("tokenizer.ggml.tokens"))
      for (size_t i = 0; i < t->strings.size(); ++i)
        if (t->strings[i] == "<|im_end|>" || t->strings[i] == "<|endoftext|>") info_.eos.push_back(static_cast<int32_t>(i));
    if (const auto* e = mf.kv("tokenizer.ggml.eos_token_id"); e && e->is_int()) {
      const int32_t eid = static_cast<int32_t>(e->as_int());
      if (eid >= 0 && eid < info_.n_vocab &&
          std::find(info_.eos.begin(), info_.eos.end(), eid) == info_.eos.end())
        info_.eos.push_back(eid);
    }
    info_.tp_ep = multi_tpep;
    info_.max_slots = slots;
    info_.max_context = c.max_context;
    info_.device_sampler = sc.device_sampler;
    info_.drafter = se_->has_drafter();
    info_.drafter_path = sc.drafter;
    std::string draft_policy_note;
    if (info_.drafter) {
      std::string why;
      const auto sr_dr = offload::ssd_regime();
      const std::string ap = offload::auto_draft_policy(sr_dr, &why);
      if (ap.rfind("chain1", 0) == 0) {
        info_.auto_draft_nodes = 1;
        info_.auto_draft_conf = 0.f;
      } else if (ap.rfind("chain2", 0) == 0) {
        info_.auto_draft_nodes = 2;
        info_.auto_draft_conf = 0.5f;
      } else {
        const uint64_t res_ap = multi_pp ? pp->resident_expert_bytes() : se_->base().resident_expert_bytes();
        const double fv_ap = mb.bytes.routed_expert > 0
                                 ? static_cast<double>(res_ap) / static_cast<double>(mb.bytes.routed_expert)
                                 : 1.0;
        const char* env_tpep_d = std::getenv("VX_TPEP_AUTO_DRAFT");
        const int tpep_d = (env_tpep_d && *env_tpep_d) ? std::atoi(env_tpep_d) : 7;
        const char* env_tpep_c = std::getenv("VX_TPEP_AUTO_CONF");
        const float tpep_c = (env_tpep_c && *env_tpep_c) ? static_cast<float>(std::atof(env_tpep_c)) : 0.4f;
        const bool d2_attached = d2_live_attached;
        const double fv_thresh = d2_attached ? 0.80 : 0.95;
        const bool draft_mode_ok =
            (c.sel.mode == kern::Mode::Default || c.sel.lossless_preset) &&
            !c.sel.require_batch_invariance && !c.sel.verify;
        const bool all_vram_auto = !sr_dr.tier && fv_ap >= fv_thresh && draft_mode_ok;
        const int d2_bs = d2_attached ? d2_block_hint : 8;
        const int cap_nodes = std::max(3, std::min(c.max_rows, sc.max_rows) - 1);
        if (all_vram_auto && tpep_d > 3) {
          int want_nodes = tpep_d;
          if (d2_attached) want_nodes = std::max(want_nodes, d2_bs - 1);
          info_.auto_draft_nodes = std::min(want_nodes, cap_nodes);
          info_.auto_draft_conf = tpep_c;
        } else if (d2_attached && !sr_dr.tier && draft_mode_ok) {
          // Single-pass parallel DFlash2 / DMTP pays ~constant drafter cost up to block_size, so match
          // the captured engine window (e.g. R=8 -> 7 or R=16 -> 15 draft nodes on offload GPUs) instead of capping at 3.
          info_.auto_draft_nodes = std::min(d2_bs - 1, cap_nodes);
          info_.auto_draft_conf = tpep_c;
        } else {
          info_.auto_draft_nodes = 3;
          info_.auto_draft_conf = 0.5f;
        }
      }
      const std::string ap_lbl =
          (info_.auto_draft_nodes > 3)
              ? std::format("chain{}c{:.1f}", info_.auto_draft_nodes, info_.auto_draft_conf)
              : ap;
      draft_policy_note = std::format("draft policy auto -> {} (nodes={} conf={:.2f}; {})\n",
                                      ap_lbl, info_.auto_draft_nodes, info_.auto_draft_conf, why);
      const std::string dr_opt = get(eff_opts, "depth-rule", "");
      if (!dr_opt.empty()) {
        if (dr_opt != "none" && dr_opt != "0" && dr_opt != "off") {
          info_.auto_depth_rule = (dr_opt == "default" || dr_opt == "auto")
                                      ? spec::DepthRule::default_16g()
                                      : spec::DepthRule::load(dr_opt);
        }
      } else if (!d2_live_attached &&
                 c.sel.mode == kern::Mode::Default && !c.sel.require_batch_invariance && !c.sel.verify && !o.count("arm")) {
        const bool tier_chain3_ok = !sr_dr.tier || (sr_dr.live_skip && sr_dr.ssd_only <= 0.55 && sr_dr.ssd_gbs >= 1.0);
        if (tier_chain3_ok) {
          const uint64_t res_dr = multi_pp ? pp->resident_expert_bytes() : se_->base().resident_expert_bytes();
          const double fv_dr = mb.bytes.routed_expert > 0
                                   ? static_cast<double>(res_dr) / static_cast<double>(mb.bytes.routed_expert)
                                   : 1.0;
          const char* env_pa = std::getenv("VX_PIPE_ALLVRAM_CHAIN3");
          const bool pipe_allvram_c3 = !(env_pa && *env_pa && std::atoi(env_pa) == 0);
          if (fv_dr < 0.45 || (multi_pp && (!pipe_allvram_c3 || fv_dr < 0.85)))
            info_.auto_depth_rule = spec::DepthRule::default_16g();
        }
      }
      if (info_.auto_depth_rule) {
        draft_policy_note += std::format("chain policies: {}\n", info_.auto_depth_rule->describe());
      }
    } else {
      info_.auto_draft_nodes = 0;
      info_.auto_draft_conf = 0.f;
    }
    const int draft_opt = explicit_draft_opt.value_or(info_.drafter ? info_.auto_draft_nodes : 0);
    draft_opt_ = draft_opt;
    const int actual_max_rows = se_->effective_max_rows();
    const int64_t want_rows = static_cast<int64_t>(std::max(1, slots)) * (1LL + static_cast<int64_t>(draft_opt));
    const int64_t cap_rows = static_cast<int64_t>(
        actual_max_rows > 0 ? std::min({c.max_rows, sc.max_rows, actual_max_rows}) : std::min(c.max_rows, sc.max_rows));
    info_.max_rows = static_cast<int>(std::min(cap_rows, want_rows));
    max_lanes_.store(se_->pp_lanes_available() ? 2 : 1, std::memory_order_release);
    sleeping_.store(false, std::memory_order_release);
    info_.prefill_rows = 0;
    refresh_residency_info();
    const double f_vram = info_.expert_residency;
    const double eff_link_gbs = card_h2d_gbs > 0.5 ? card_h2d_gbs : 12.0;
    const double stage_exp_gb =
        (static_cast<double>(mb.bytes.routed_expert) / (multi_pp ? static_cast<double>(pp->n_stages()) : 1.0)) / 1e9;
    const char* auto_pf_fixed_env = std::getenv("VX_AUTO_PF_FIXED_MS");
    const bool auto_pf_fixed_on = !(auto_pf_fixed_env && auto_pf_fixed_env[0] == '0');
    if (auto_pf_fixed_on) {
      if (f_vram >= plan::kFullResidencyThreshold) {
        prefill_pass_fixed_ms_ = 0.0;
      } else if (eff_link_gbs > 0.0 && stage_exp_gb > 0.0) {
        prefill_pass_fixed_ms_ = (1.0 - f_vram) * (stage_exp_gb / eff_link_gbs) * 35.0;
      } else {
        prefill_pass_fixed_ms_ = 0.0;
      }
    } else {
      prefill_pass_fixed_ms_ = 0.0;
    }
    info_.prefill_pass_fixed_ms = prefill_pass_fixed_ms_;
    const bool snaps_allowed = get(eff_opts, "snapshots-off", "0") == "0";
    const bool paged_ckpt_ok = se_->paged_kv_enabled();
    info_.page_tokens = 64;
    info_.radix_cache = paged_ckpt_ok && snaps_allowed;
    info_.snapshots = (pp ? paged_ckpt_ok : eng::can_snapshot(*se_)) && snaps_allowed;
    const auto env_gdn_fp16_off = []() -> bool {
      if (const char* s = std::getenv("VX_GDN_STATE_FP16"); s && *s) {
        const std::string_view v(s);
        if (v == "0" || v == "off" || v == "false") return true;
      }
      if (const char* s_rad = std::getenv("VX_RADIX_GDN_FP16"); s_rad && *s_rad && std::atoi(s_rad) == 0) {
        return true;
      }
      return false;
    }();
    const bool has_gdn_fp16 =
        c.sel.mode == kern::Mode::Default && !c.sel.require_batch_invariance &&
        !env_gdn_fp16_off &&
        c.sel.has_opt_in("gdn-fp16") && !c.sel.has_disable("gdn-fp16");
    info_.snapshot_bytes = !pp ? eng::dense_bytes(*se_) : (has_gdn_fp16 ? (state_b_per_slot / 2u) : state_b_per_slot);
    info_.kv_bytes_per_token = !pp ? eng::kv_bytes_per_token(*se_) : 0;
    info_.kv_mode = gpu::resolve_kv_mode(cfg_);
    info_.dense_rq_savings_bytes = vram_plan_total_dense_savings;
    eff_link_gbs_ = eff_link_gbs;
    measured_short_cap_ = resolve_short_prefill_cap(*se_);
    sc.pf_short_max = measured_short_cap_;
    scfg_.pf_short_max = measured_short_cap_;
    se_->set_pf_short_max(measured_short_cap_);
    info_.measured_short_prefill_cap = measured_short_cap_;
    info_.mode = mode;
    refresh_lossy_info();
#if defined(VX_ENABLE_TEST_HOOKS)
    refresh_test_hooks();
#endif
    notes = info_.measured_short_prefill_cap > 0
                ? "prefill plan: measured fixed cap" + std::to_string(info_.measured_short_prefill_cap) +
                      " profile; reproducible cap" + std::to_string(info_.measured_short_prefill_cap) +
                      " requests use CertainChain (S4 reservation retained).\n"
                : "";
    notes += se_->report();
    notes += draft_policy_note;
    // Vision encoder (mmproj-*.gguf or embedded v.* tensors in main GGUF)
    {
      int explicit_vis_max_tok = 0;
      if (o.count("vision-max-tokens")) {
        explicit_vis_max_tok = parse_strict_int(get(o, "vision-max-tokens", "1024"), "--vision-max-tokens");
        if (explicit_vis_max_tok < 4 || explicit_vis_max_tok > 16384)
          fail("--vision-max-tokens {}: expected in [4, 16384]", explicit_vis_max_tok);
      }
      const std::string explicit_mmproj = get(o, "mmproj", "");
      const std::string model_path_str = !mf.shards().empty() ? platform::path_to_utf8(mf.shards().front().path) : std::string();
      if (!explicit_mmproj.empty() &&
          (explicit_mmproj == "0" || explicit_mmproj == "off" || explicit_mmproj == "none")) {
        // explicitly disabled
      } else {
        const std::string mm_path = vision::discover_mmproj_path(model_path_str, explicit_mmproj);
        if (!mm_path.empty()) {
          vision_enc_ = vision::VisionEncoder::load_file(mm_path, mb.hp.n_embd);
        } else if (vision::has_vision_tensors(mf)) {
          vision_enc_ = vision::VisionEncoder::load(mf, model_path_str, mb.hp.n_embd);
        }
        if (vision_enc_) {
          if (explicit_vis_max_tok > 0) {
            const int64_t patch_px = static_cast<int64_t>(vision_enc_->config().patch_size) *
                                     static_cast<int64_t>(vision_enc_->config().spatial_merge_size);
            vision_enc_->set_default_max_pixels(static_cast<int64_t>(explicit_vis_max_tok) * patch_px * patch_px);
          }
          info_.has_vision = true;
          info_.vision_device = (pp && !pp->config().stages.empty()) ? pp->config().stages[0].device : c.device;
          notes += vision_enc_->summary() + "\n";
        }
      }
    }
    pos_hint_.assign(static_cast<size_t>(slots), 0);
    // Model shard fingerprint for M3 HiCache L3 NVMe compatibility guard
    {
      std::lock_guard lk(lora_state_mu_);
      lora_snapshot_ = se_->lora_adapters();
    }
    // Full-content model shard hash is computed lazily in prefix_compat_hash() so runs without L3 disk cache pay 0 ms.
    model_pfx_hash_ = 0;
  }

  ~GpuBackend() override {
    release_all_prefix_checkpoints();
  }

  const BackendInfo& info() const override { return info_; }
  int max_lanes() const override { return max_lanes_.load(std::memory_order_acquire); }
  // Scheduler manages async lanes directly via drain_lanes(); has_inflight_overlap() tracks single-request L1 PW only.
  bool has_inflight_overlap() const override {
    if (lane_ctx_[0].active || lane_ctx_[1].active) return false;
    return se_ && se_->has_inflight_overlap();
  }
  void abort_inflight_overlap() override {
    if (lane_ctx_[0].active || lane_ctx_[1].active) return;
    if (se_) se_->abort_inflight_overlap();
  }
  int kv_free_pages() const override { return se_ ? query_spec_kv_free_pages(*se_) : -1; }
  int kv_total_pages() const override { return se_ ? query_spec_kv_total_pages(*se_) : -1; }
  int kv_pages_needed(int slot, size_t cur_len, size_t add_len) const override {
    return se_ ? query_spec_kv_pages_needed(*se_, slot, cur_len, add_len, info_.page_tokens) : 0;
  }
  int open() override {
    require_awake();
    return se_->open_request();
  }
  void close(int slot) override {
    require_awake();
    se_->close_request(slot);
  }
  int position(int slot) const override {
    require_awake();
    return se_->position(slot);
  }

  std::shared_ptr<vision::VisionEncoder> vision_encoder() const override { return vision_enc_; }

  bool apply_first_token_lang_guard(int slot, const std::vector<int32_t>& prompt,
                                    bool has_grammar, std::vector<float>& logits,
                                    bool has_tools = false,
                                    float ko_en_penalty_override = -1.f,
                                    bool ko_en_penalty_force = false) override {
    require_awake();
    if (!has_lang_guard_engine_ || !se_) return false;
    const int32_t code = compute_slot_lang_guard_code(prompt, has_grammar, has_tools,
                                                      ko_en_penalty_override, ko_en_penalty_force);
    se_->set_slot_lang_guard_code(slot, code);
    if (code != 0 && !logits.empty()) spec::apply_lang_guard_logits(logits, lg_mask_, code);
    return lg_mode_ == spec::LangGuardMode::Force;
  }

  void prefill(std::vector<PrefillItem>& items) override {
    require_awake();
    const auto t0 = std::chrono::steady_clock::now();
    bool ran_s4 = false;
    for (auto& it : items) {
      if (it.tokens.empty()) continue;
      try {
        spec::PrefillRoute route;
        switch (it.path) {
          case PrefillPath::Existing: route = spec::PrefillRoute::Existing; break;
          case PrefillPath::CertainChain: route = spec::PrefillRoute::CertainChain; break;
          case PrefillPath::S4: route = spec::PrefillRoute::S4; break;
          default: fail_request(it.slot, "invalid serving prefill path");
        }
        const bool s4_enabled = cfg_.prefill_allowed &&
                                std::find(cfg_.tracks_off.begin(), cfg_.tracks_off.end(), "s4") == cfg_.tracks_off.end();
        const bool will_run_s4 = s4_enabled &&
                                 (!it.vision_spans.empty() ||
                                  route == spec::PrefillRoute::S4 ||
                                  (route == spec::PrefillRoute::Existing &&
                                   static_cast<int>(it.tokens.size()) > std::max(0, measured_short_cap_)));
        for (size_t ti = 0; ti < it.tokens.size(); ++ti) {
          const int32_t tk = it.tokens[ti];
          if (tk < 0 || tk >= info_.n_vocab)
            fail_request(it.slot, "serve: prefill token {} at index {} outside active vocabulary ({})", tk, ti, info_.n_vocab);
        }
        if (ws_lent_ && will_run_s4) {
          acquire_prefill_workspace();
        }
        eng::continue_with(*se_, it.slot, it.tokens.front());  // a parked slot continues after its last window
        // Produce raw (unmasked) prompt logits during prefill so radix/snapshot caches stay policy-neutral;
        // apply_first_token_lang_guard() masks per-request logits in sample_first().
        if (has_lang_guard_engine_) se_->set_slot_lang_guard_code(it.slot, 0);
        auto z = se_->prefill(it.slot, it.tokens, route, it.vision_spans, it.prompt_tokens, it.prefix_tokens);
        update_slot_lang_guard(it.slot, {}, it.has_grammar, it.has_tools, it.ko_en_penalty_override,
                               it.ko_en_penalty_force);
        if (will_run_s4) ran_s4 = true;
        if (it.want_logits) it.logits = std::move(z);
        {
          std::lock_guard lk(stat_mu_);
          st_.prefill_tokens += it.tokens.size();
        }
      } catch (const ResourceExhaustedError& e) {
        refresh_residency_info();
        if (e.slot < 0) fail_resource(it.slot, "{}", e.what());
        throw;
      } catch (const RequestError& e) {
        refresh_residency_info();
        if (e.slot < 0) throw RequestError(it.slot, e.what(), e.http_status);
        throw;
      } catch (const std::bad_alloc& e) {
        refresh_residency_info();
        fail_resource(it.slot, "prefill out of host memory: {}", e.what());
      }
    }
    if (ran_s4 && ws_lend_on_) ws_lent_ = true;
    refresh_residency_info();
    {
      std::lock_guard lk(stat_mu_);
      st_.prefill_ms += ms_since(t0);
    }
  }

  void decode(std::vector<DecodeItem>& items) override {
    require_awake();
    const auto t0 = std::chrono::steady_clock::now();
    const size_t N = items.size();
    struct HostOnlyDecider final : public spec::Decider {
      explicit HostOnlyDecider(spec::Decider& d) : d_(d) {}
      bool coin(double a, int32_t p, int32_t n, int32_t r) override { return d_.coin(a, p, n, r); }
      int32_t pick(const spec::Dist& dist, int32_t p, int32_t n, int32_t r, spec::Draw k) override {
        return d_.pick(dist, p, n, r, k);
      }
      bool philox_seed(uint64_t*) const override { return false; }

     private:
      spec::Decider& d_;
    };
    thread_local std::vector<int> rs;
    thread_local std::vector<int32_t> roots;
    thread_local std::vector<spec::TreePolicy> pols;
    thread_local std::vector<const spec::SamplerConfig*> cfgs;
    thread_local std::vector<const spec::SamplerConfig*> draft_cfgs;
    thread_local std::vector<spec::SamplerConfig> draft_cfg_storage;
    thread_local std::vector<const spec::SamplerState*> sts;
    thread_local std::vector<spec::PhiloxDecider> decs;
    thread_local std::vector<HostOnlyDecider> host_decs;
    thread_local std::vector<spec::Decider*> dps;
    thread_local std::vector<uint8_t> greedy, host;
    rs.resize(N);
    roots.resize(N);
    pols.resize(N);
    cfgs.resize(N);
    draft_cfgs.resize(N);
    draft_cfg_storage.clear();
    draft_cfg_storage.reserve(N);
    spec::SamplerConfig unshaped_draft_cfg{};
    sts.resize(N);
    decs.clear();
    decs.reserve(N);
    host_decs.clear();
    host_decs.reserve(N);
    dps.resize(N);
    greedy.assign(N, 0);
    host.assign(N, 0);
    bool any_suppress_overlap = false;
    const bool pph_active = !scfg_.draft_pph.empty();
    const int ds_cap = std::max(scfg_.max_req, 1);
    int ds_used = 0;
    for (size_t k = 0; k < N; ++k) {
      const DecodeItem& it = items[k];
      rs[k] = it.slot;
      roots[k] = it.root;
      pols[k] = it.policy;
      cfgs[k] = it.cfg;
      if (lg_mode_ == spec::LangGuardMode::Force && it.cfg->grammar) {
        draft_cfg_storage.push_back(*it.cfg);
        draft_cfg_storage.back().strict_grammar_on_premasked = true;
        draft_cfgs[k] = &draft_cfg_storage.back();
      } else {
        draft_cfgs[k] = it.cfg;
      }
      sts[k] = it.st;
      decs.emplace_back(it.seed);
      dps[k] = &decs.back();
      const auto& c = *it.cfg;
      if ((lg_mode_ == spec::LangGuardMode::Auto || ko_en_cfg_.enabled) && c.grammar) {
        update_slot_lang_guard(it.slot, {}, /*has_grammar=*/true);
      }
      const bool shaped = c.grammar || c.repeat_penalty != 1.f || c.presence_penalty != 0.f ||
                          c.frequency_penalty != 0.f || c.dry_multiplier > 0.f || !c.logit_bias.empty();
      if (pph_active && (shaped || pols[k].kind == spec::ProposalMode::Sampled)) {
        pols[k].kind = spec::ProposalMode::Deterministic;
        pols[k].max_nodes = 0;
        pols[k].max_depth = 0;
        draft_cfgs[k] = &unshaped_draft_cfg;
      }
      if (it.suppress_overlap || c.grammar != nullptr) any_suppress_overlap = true;
      const float eff_relax_r = (it.relax_r >= 0.f) ? it.relax_r : (c.relaxed() ? c.relax_r : 0.f);
      greedy[k] = c.greedy() && (!(eff_relax_r > 0.f) || pols[k].max_nodes <= 0) && !shaped;
      const bool want_lp = it.want_top_logprobs >= 0;
      host[k] = (!greedy[k] && (host_sampler_ || !spec::device_sampler_supports(c))) || (want_lp && !greedy[k]);
      if (!greedy[k] && !host[k] && ++ds_used > ds_cap) host[k] = 1;
      if (host[k] != 0) {
        host_decs.emplace_back(decs.back());
        dps[k] = &host_decs.back();
      }
    }
    auto trees = se_->draft(rs, roots, pols, draft_cfgs, sts, dps);
    thread_local std::vector<spec::VerifyItem> vi;
    vi.assign(N, spec::VerifyItem{});
    for (size_t k = 0; k < N; ++k) {
      vi[k].req = rs[k];
      vi[k].tree = &trees[k];
      vi[k].want_logits = host[k] || (items[k].want_top_logprobs >= 0);
      set_verify_suppress_overlap(vi[k], items[k].suppress_overlap || (cfgs[k] && cfgs[k]->grammar != nullptr));
      if (!greedy[k] && !host[k]) {
        vi[k].cfg = cfgs[k];
        vi[k].st = sts[k];
        dps[k]->philox_seed(&vi[k].seed);
        if (cfgs[k]->relaxed()) {
          vi[k].relax_r = items[k].relax_r >= 0.f ? items[k].relax_r : cfgs[k]->relax_r;
        }
      }
    }
    const spec::VerifyOut vo = se_->verify(vi);
#if defined(VX_ENABLE_TEST_HOOKS)
    if (inject_decode_err_on_ && !injected_decode_err_ && static_cast<int>(N) >= inject_decode_err_min_n_) {
      injected_decode_err_ = true;
      fail_request(rs.back(), "injected decode window request error (VX_TEST_INJECT_DECODE_ERR)");
    }
#endif
    thread_local std::vector<std::vector<int32_t>> paths;
    thread_local std::vector<int32_t> finals;
    thread_local std::vector<spec::SamplerState> next_states;
    thread_local std::vector<std::vector<int32_t>> next_tokens;
    thread_local std::vector<uint32_t> next_flags;
    thread_local std::vector<int> next_drafted;
    thread_local std::vector<int> next_relaxed;
    struct ScratchRelease {
      ~ScratchRelease() noexcept {
        cfgs.clear();
        draft_cfgs.clear();
        draft_cfg_storage.clear();
        sts.clear();
        decs.clear();
        host_decs.clear();
        dps.clear();
        vi.clear();
        next_states.clear();
      }
    } scratch_release;
    paths.resize(N);
    for (auto& p_v : paths) p_v.clear();
    finals.assign(N, 0);
    next_states.resize(N);
    next_tokens.resize(N);
    for (auto& nt_v : next_tokens) nt_v.clear();
    next_flags.assign(N, 0);
    next_drafted.assign(N, 0);
    next_relaxed.assign(N, 0);
    bool any_item_error = false;
    auto record_item_error = [&](size_t k, int status, std::string msg) {
      items[k].error_status = status > 0 ? status : 500;
      items[k].error_msg = std::move(msg);
      items[k].out.clear();
      paths[k].clear();
      finals[k] = (!vo.nodes[k].empty() && vo.nodes[k][0].argmax >= 0 && vo.nodes[k][0].argmax < info_.n_vocab)
                      ? vo.nodes[k][0].argmax
                      : 0;
      any_item_error = true;
    };
    for (size_t k = 0; k < N; ++k) {
      items[k].error_status = 0;
      items[k].error_msg.clear();
      try {
        spec::DraftTree& t = trees[k];
        const spec::SamplerConfig& cfg = *cfgs[k];
        const float eff_rr = cfg.relaxed() ? (items[k].relax_r >= 0.f ? items[k].relax_r : cfg.relax_r) : 0.f;
        next_drafted[k] = std::max(0, static_cast<int>(t.nodes.size()) - 1);
        spec::SamplerConfig eff_cfg = cfg;
        if (lg_mode_ == spec::LangGuardMode::Force) eff_cfg.strict_grammar_on_premasked = true;
        spec::AcceptResult ar;
        if (vi[k].cfg) {
          const spec::WalkResult& w = vo.walk[k];
          if (!w.done)
            fail_request(rs[k], "sampler: every token is masked or device sampler limit exceeded (flags {})", w.flags);
          ar.path = w.path;
          for (int32_t v : w.path) ar.tokens.push_back(t.nodes[static_cast<size_t>(v)].token);
          ar.tokens.push_back(w.bonus);
          next_flags[k] = w.flags;
          next_relaxed[k] = w.relaxed;
        } else if (!greedy[k] && eff_rr > 0.f) {
          const spec::SamplerState& base = *sts[k];
          const double R = static_cast<double>(eff_rr);
          ar = spec::verify_relaxed(t, [&](int32_t v) {
            const spec::RowOut& ro = vo.nodes[k][static_cast<size_t>(v)];
            if (ro.logits.empty()) fail_request(rs[k], "serve: verify missing logits for host-sampled request");
            std::vector<float> z = ro.logits;
            std::vector<int32_t> path;
            for (int32_t a = v; a > 0; a = t.nodes[static_cast<size_t>(a)].parent) path.push_back(t.nodes[static_cast<size_t>(a)].token);
            spec::SamplerState s = spec::advance(base, eff_cfg, t.nodes[0].token);
            for (size_t a = path.size(); a-- > 0;) s = spec::advance(s, eff_cfg, path[a]);
            spec::apply_mask_and_penalties(z, eff_cfg, s);
            return z;
          }, R, resolve_mtp3_runner_up_host());
          next_relaxed[k] = ar.rejections;
        } else {
          std::vector<spec::Dist> pd(t.nodes.size());
          const spec::SamplerState& base = *sts[k];
          const spec::TargetFn tgt = [&](int32_t v) -> const spec::Dist& {
            const spec::RowOut& ro = vo.nodes[k][static_cast<size_t>(v)];
            if (greedy[k]) {
              if (ro.argmax < 0) fail_request(rs[k], "sampler: every token is masked");
              pd[static_cast<size_t>(v)] = spec::point_mass(ro.argmax);
            } else {
              std::vector<int32_t> path;
              for (int32_t a = v; a > 0; a = t.nodes[static_cast<size_t>(a)].parent) path.push_back(t.nodes[static_cast<size_t>(a)].token);
              spec::SamplerState s = spec::advance(base, eff_cfg, t.nodes[0].token);
              for (size_t a = path.size(); a-- > 0;) s = spec::advance(s, eff_cfg, path[a]);
              pd[static_cast<size_t>(v)] = spec::make_dist(ro.logits.data(), static_cast<int32_t>(ro.logits.size()), eff_cfg, s);
            }
            return pd[static_cast<size_t>(v)];
          };
          ar = spec::verify_tree(t, tgt, *dps[k]);
        }
        items[k].logprobs.clear();
        if (items[k].want_top_logprobs >= 0) {
          items[k].logprobs.reserve(ar.tokens.size());
          spec::SamplerState lps = spec::advance(*items[k].st, eff_cfg, t.nodes[0].token);
          for (size_t idx = 0; idx < ar.tokens.size(); ++idx) {
            const int32_t src_node = (idx == 0) ? 0 : ar.path[idx - 1];
            const auto& ro = vo.nodes[k][static_cast<size_t>(src_node)];
            std::vector<float> z_lp = ro.logits;
            if (!z_lp.empty()) spec::apply_mask_and_penalties(z_lp, eff_cfg, lps);
            items[k].logprobs.push_back(compute_token_logprob(z_lp.data(), z_lp.size(), ar.tokens[idx], items[k].want_top_logprobs));
            if (idx < ar.path.size()) lps = spec::advance(lps, eff_cfg, t.nodes[static_cast<size_t>(ar.path[idx])].token);
          }
        }
        paths[k] = ar.path;
        finals[k] = ar.tokens.back();
        spec::SamplerState s = spec::advance(*items[k].st, cfg, t.nodes[0].token);  // root + accepted path are committed (rule 7)
        for (int32_t v : ar.path) s = spec::advance(s, cfg, t.nodes[static_cast<size_t>(v)].token);
        // Normally only the live request and s own this base. Preserve that append-in-place fast path; detach when
        // another request/checkpoint shares it, or when the base contains a suffix beyond this state's visible prefix.
        if (s.base.use_count() > 2 || s.base->size() != s.nbase)
          s.base = std::make_shared<std::vector<int32_t>>(s.base->begin(), s.base->begin() + static_cast<std::ptrdiff_t>(s.nbase));
        s.base->reserve(s.nbase + s.tail.size());  // allocation may fail here; logical history is still unchanged
        next_states[k] = std::move(s);
        next_tokens[k] = std::move(ar.tokens);
      } catch (const ResourceExhaustedError& re) {
        record_item_error(k, re.http_status, re.what());
      } catch (const RequestError& re) {
        record_item_error(k, re.http_status, re.what());
      } catch (const std::bad_alloc& ba) {
        record_item_error(k, 503, ba.what());
      }
    }
    const bool more = compute_more_follows(items, next_tokens, any_suppress_overlap, any_item_error);
    se_->commit(vi, paths, finals, more);
    // Successful synchronous return is the current one-lane completion boundary. All allocations happened above;
    // int32 append within reserved capacity, vector swap, and state moves publish without allocation. This is host
    // publication ordering, not rollback of GPU writes if the engine throws. Requests remain scheduler-owned here.
    static_assert(std::is_nothrow_move_assignable_v<spec::SamplerState>);
    for (size_t k = 0; k < N; ++k) {
      if (items[k].error_status != 0) continue;
      auto& s = next_states[k];
      s.base->insert(s.base->end(), s.tail.begin(), s.tail.end());
      s.nbase = s.base->size();
      s.tail.clear();
      *items[k].st = std::move(s);
      items[k].out.swap(next_tokens[k]);
      items[k].drafted = next_drafted[k];
      items[k].relaxed = next_relaxed[k];
      items[k].flags = next_flags[k];
    }
    {
      std::lock_guard lk(stat_mu_);
      st_.windows++;
      st_.decode_rows += vo.rows;
      st_.misses += vo.misses;
      st_.miss_bytes += vo.miss_bytes;
      st_.decode_ms += ms_since(t0);
    }
  }

  void decode_launch(int lane, std::vector<DecodeItem>& items) override {
    if (lane < 0 || lane > 1 || !se_ || !se_->pp_lanes_available()) {
      decode(items);
      return;
    }
    require_awake();
    LaneCtx& lc = lane_ctx_[lane];
    lc = {};
    lc.items_ptr = &items;
    lc.t0 = std::chrono::steady_clock::now();
    const size_t N = items.size();
    lc.rs.resize(N);
    lc.roots.resize(N);
    lc.pols.resize(N);
    lc.cfgs.resize(N);
    lc.draft_cfgs.resize(N);
    lc.draft_cfg_storage.clear();
    lc.draft_cfg_storage.reserve(N);
    lc.sts.resize(N);
    lc.decs.reserve(N);
    lc.host_decs.reserve(N);
    lc.dps.resize(N);
    lc.greedy.resize(N);
    lc.host.resize(N);
    lc.any_suppress_overlap = false;
    const bool pph_active = !scfg_.draft_pph.empty();
    const int ds_cap = std::max(scfg_.max_req, 1);
    int ds_used = 0;
    for (size_t k = 0; k < N; ++k) {
      const DecodeItem& it = items[k];
      lc.rs[k] = it.slot;
      lc.roots[k] = it.root;
      lc.pols[k] = it.policy;
      lc.cfgs[k] = it.cfg;
      if (lg_mode_ == spec::LangGuardMode::Force && it.cfg->grammar) {
        lc.draft_cfg_storage.push_back(*it.cfg);
        lc.draft_cfg_storage.back().strict_grammar_on_premasked = true;
        lc.draft_cfgs[k] = &lc.draft_cfg_storage.back();
      } else {
        lc.draft_cfgs[k] = it.cfg;
      }
      lc.sts[k] = it.st;
      lc.decs.emplace_back(it.seed);
      lc.dps[k] = &lc.decs.back();
      const auto& c = *it.cfg;
      if ((lg_mode_ == spec::LangGuardMode::Auto || ko_en_cfg_.enabled) && c.grammar) {
        update_slot_lang_guard(it.slot, {}, /*has_grammar=*/true);
      }
      const bool shaped = c.grammar || c.repeat_penalty != 1.f || c.presence_penalty != 0.f ||
                          c.frequency_penalty != 0.f || c.dry_multiplier > 0.f || !c.logit_bias.empty();
      if (pph_active && (shaped || lc.pols[k].kind == spec::ProposalMode::Sampled)) {
        lc.pols[k].kind = spec::ProposalMode::Deterministic;
        lc.pols[k].max_nodes = 0;
        lc.pols[k].max_depth = 0;
        lc.draft_cfgs[k] = &lc.unshaped_draft_cfg;
      }
      if (it.suppress_overlap || c.grammar != nullptr) lc.any_suppress_overlap = true;
      const float eff_relax_r = (it.relax_r >= 0.f) ? it.relax_r : (c.relaxed() ? c.relax_r : 0.f);
      lc.greedy[k] = c.greedy() && (!(eff_relax_r > 0.f) || lc.pols[k].max_nodes <= 0) && !shaped;
      const bool want_lp = it.want_top_logprobs >= 0;
      lc.host[k] = (!lc.greedy[k] && (host_sampler_ || !spec::device_sampler_supports(c))) || (want_lp && !lc.greedy[k]);
      if (!lc.greedy[k] && !lc.host[k] && ++ds_used > ds_cap) lc.host[k] = 1;
      if (lc.host[k] != 0) {
        lc.host_decs.emplace_back(lc.decs.back());
        lc.dps[k] = &lc.host_decs.back();
      }
    }
    try {
      lc.trees = se_->draft(lc.rs, lc.roots, lc.pols, lc.draft_cfgs, lc.sts, lc.dps);
      lc.vi.resize(N);
      for (size_t k = 0; k < N; ++k) {
        lc.vi[k].req = lc.rs[k];
        lc.vi[k].tree = &lc.trees[k];
        lc.vi[k].want_logits = lc.host[k] || (items[k].want_top_logprobs >= 0);
        set_verify_suppress_overlap(lc.vi[k], items[k].suppress_overlap || (lc.cfgs[k] && lc.cfgs[k]->grammar != nullptr));
        if (!lc.greedy[k] && !lc.host[k]) {
          lc.vi[k].cfg = lc.cfgs[k];
          lc.vi[k].st = lc.sts[k];
          lc.dps[k]->philox_seed(&lc.vi[k].seed);
          if (lc.cfgs[k]->relaxed()) {
            lc.vi[k].relax_r = items[k].relax_r >= 0.f ? items[k].relax_r : lc.cfgs[k]->relax_r;
          }
        }
      }
      se_->pp_verify_launch(lane, lc.vi);
      lc.active = true;
    } catch (...) {
      try {
        if (se_) se_->pp_abort_lanes();
      } catch (...) {
      }
      lane_ctx_[0] = {};
      lane_ctx_[1] = {};
      throw;
    }
  }

  void decode_wait(int lane) override {
    if (lane < 0 || lane > 1 || !lane_ctx_[lane].active) return;
    LaneCtx& lc = lane_ctx_[lane];
    auto& items = *lc.items_ptr;
    const size_t N = items.size();
    struct LaneCleanupGuard {
      spec::SpecEngine* se;
      LaneCtx (&ctx)[2];
      bool ok = false;
      ~LaneCleanupGuard() {
        if (!ok) {
          try {
            if (se) se->pp_abort_lanes();
          } catch (...) {
          }
          ctx[0] = {};
          ctx[1] = {};
        }
      }
    } lane_guard{se_.get(), lane_ctx_, false};
    const spec::VerifyOut vo = se_->pp_verify_finish(lane, lc.vi);
    std::vector<std::vector<int32_t>> paths(N);
    std::vector<int32_t> finals(N, 0);
    std::vector<spec::SamplerState> next_states(N);
    std::vector<std::vector<int32_t>> next_tokens(N);
    std::vector<uint32_t> next_flags(N, 0);
    std::vector<int> next_drafted(N, 0);
    std::vector<int> next_relaxed(N, 0);
    bool any_item_error = false;
    auto record_item_error = [&](size_t k, int status, std::string msg) {
      items[k].error_status = status > 0 ? status : 500;
      items[k].error_msg = std::move(msg);
      items[k].out.clear();
      paths[k].clear();
      finals[k] = (!vo.nodes[k].empty() && vo.nodes[k][0].argmax >= 0 && vo.nodes[k][0].argmax < info_.n_vocab)
                      ? vo.nodes[k][0].argmax
                      : 0;
      any_item_error = true;
    };
    for (size_t k = 0; k < N; ++k) {
      items[k].error_status = 0;
      items[k].error_msg.clear();
      try {
        spec::DraftTree& t = lc.trees[k];
        const spec::SamplerConfig& cfg = *lc.cfgs[k];
        const float eff_rr = cfg.relaxed() ? (items[k].relax_r >= 0.f ? items[k].relax_r : cfg.relax_r) : 0.f;
        next_drafted[k] = std::max(0, static_cast<int>(t.nodes.size()) - 1);
        spec::SamplerConfig eff_cfg = cfg;
        if (lg_mode_ == spec::LangGuardMode::Force) eff_cfg.strict_grammar_on_premasked = true;
        spec::AcceptResult ar;
        if (lc.vi[k].cfg) {
          const spec::WalkResult& w = vo.walk[k];
          if (!w.done)
            fail_request(lc.rs[k], "sampler: every token is masked or device sampler limit exceeded (flags {})", w.flags);
          ar.path = w.path;
          for (int32_t v : w.path) ar.tokens.push_back(t.nodes[static_cast<size_t>(v)].token);
          ar.tokens.push_back(w.bonus);
          next_flags[k] = w.flags;
          next_relaxed[k] = w.relaxed;
        } else if (!lc.greedy[k] && eff_rr > 0.f) {
          const spec::SamplerState& base = *lc.sts[k];
          const double R = static_cast<double>(eff_rr);
          ar = spec::verify_relaxed(t, [&](int32_t v) {
            const spec::RowOut& ro = vo.nodes[k][static_cast<size_t>(v)];
            if (ro.logits.empty()) fail_request(lc.rs[k], "serve: verify missing logits for host-sampled request");
            std::vector<float> z = ro.logits;
            std::vector<int32_t> path;
            for (int32_t a = v; a > 0; a = t.nodes[static_cast<size_t>(a)].parent) path.push_back(t.nodes[static_cast<size_t>(a)].token);
            spec::SamplerState s = spec::advance(base, eff_cfg, t.nodes[0].token);
            for (size_t a = path.size(); a-- > 0;) s = spec::advance(s, eff_cfg, path[a]);
            spec::apply_mask_and_penalties(z, eff_cfg, s);
            return z;
          }, R, resolve_mtp3_runner_up_host());
          next_relaxed[k] = ar.rejections;
        } else {
          std::vector<spec::Dist> pd(t.nodes.size());
          const spec::SamplerState& base = *lc.sts[k];
          const spec::TargetFn tgt = [&](int32_t v) -> const spec::Dist& {
            const spec::RowOut& ro = vo.nodes[k][static_cast<size_t>(v)];
            if (lc.greedy[k]) {
              if (ro.argmax < 0) fail_request(lc.rs[k], "sampler: every token is masked");
              pd[static_cast<size_t>(v)] = spec::point_mass(ro.argmax);
            } else {
              std::vector<int32_t> path;
              for (int32_t a = v; a > 0; a = t.nodes[static_cast<size_t>(a)].parent) path.push_back(t.nodes[static_cast<size_t>(a)].token);
              spec::SamplerState s = spec::advance(base, eff_cfg, t.nodes[0].token);
              for (size_t a = path.size(); a-- > 0;) s = spec::advance(s, eff_cfg, path[a]);
              pd[static_cast<size_t>(v)] = spec::make_dist(ro.logits.data(), static_cast<int32_t>(ro.logits.size()), eff_cfg, s);
            }
            return pd[static_cast<size_t>(v)];
          };
          ar = spec::verify_tree(t, tgt, *lc.dps[k]);
        }
        items[k].logprobs.clear();
        if (items[k].want_top_logprobs >= 0) {
          items[k].logprobs.reserve(ar.tokens.size());
          spec::SamplerState lps = spec::advance(*items[k].st, eff_cfg, t.nodes[0].token);
          for (size_t idx = 0; idx < ar.tokens.size(); ++idx) {
            const int32_t src_node = (idx == 0) ? 0 : ar.path[idx - 1];
            const auto& ro = vo.nodes[k][static_cast<size_t>(src_node)];
            std::vector<float> z_lp = ro.logits;
            if (!z_lp.empty()) spec::apply_mask_and_penalties(z_lp, eff_cfg, lps);
            items[k].logprobs.push_back(compute_token_logprob(z_lp.data(), z_lp.size(), ar.tokens[idx], items[k].want_top_logprobs));
            if (idx < ar.path.size()) lps = spec::advance(lps, eff_cfg, t.nodes[static_cast<size_t>(ar.path[idx])].token);
          }
        }
        paths[k] = ar.path;
        finals[k] = ar.tokens.back();
        spec::SamplerState s = spec::advance(*items[k].st, cfg, t.nodes[0].token);
        for (int32_t v : ar.path) s = spec::advance(s, cfg, t.nodes[static_cast<size_t>(v)].token);
        if (s.base.use_count() > 2 || s.base->size() != s.nbase)
          s.base = std::make_shared<std::vector<int32_t>>(s.base->begin(), s.base->begin() + static_cast<std::ptrdiff_t>(s.nbase));
        s.base->reserve(s.nbase + s.tail.size());
        next_states[k] = std::move(s);
        next_tokens[k] = std::move(ar.tokens);
      } catch (const ResourceExhaustedError& re) {
        record_item_error(k, re.http_status, re.what());
      } catch (const RequestError& re) {
        record_item_error(k, re.http_status, re.what());
      } catch (const std::bad_alloc& ba) {
        record_item_error(k, 503, ba.what());
      }
    }
    const bool more = compute_more_follows(items, next_tokens, lc.any_suppress_overlap, any_item_error);
    se_->pp_commit_lane(lane, lc.vi, paths, finals, more);
    for (size_t k = 0; k < N; ++k) {
      if (items[k].error_status != 0) continue;
      auto& s = next_states[k];
      s.base->insert(s.base->end(), s.tail.begin(), s.tail.end());
      s.nbase = s.base->size();
      s.tail.clear();
      *items[k].st = std::move(s);
      items[k].out.swap(next_tokens[k]);
      items[k].drafted = next_drafted[k];
      items[k].relaxed = next_relaxed[k];
      items[k].flags = next_flags[k];
    }
    {
      std::lock_guard lk(stat_mu_);
      st_.windows++;
      st_.decode_rows += vo.rows;
      st_.misses += vo.misses;
      st_.miss_bytes += vo.miss_bytes;
      st_.decode_ms += ms_since(lc.t0);
    }
    lane_guard.ok = true;
    lc = {};
  }

  SnapshotId snapshot(int slot) override {
    if (!info_.snapshots || !se_) return -1;
    auto* pp = spec::internal::pipeline_of(*se_);
    const uint64_t avail_b = platform::ram_probe().avail;
    const uint64_t reserve_b = 1'500'000'000ULL;
    const int pos = std::max(0, se_->position(slot));
    const uint64_t est_snap_bytes = info_.snapshot_bytes + info_.kv_bytes_per_token * static_cast<uint64_t>(pos);
    if (avail_b > 0 && avail_b <= reserve_b + 2 * est_snap_bytes) return -1;
    const uint64_t max_snapshot_bytes = (avail_b > reserve_b) ? (avail_b - reserve_b) / 4u : ~0ULL;
    if (est_snap_bytes > max_snapshot_bytes) return -1;
    if (pp) {
      const auto t0 = std::chrono::steady_clock::now();
      try {
        struct CpGuard {
          spec::SpecEngine* se;
          spec::SpecEngine::PrefixCheckpoint cp;
          bool active = true;
          ~CpGuard() {
            if (active && se) {
              try { se->release_prefix_checkpoint(cp); } catch (...) {}
            }
          }
        } cg{se_.get(), se_->save_prefix_checkpoint(slot), true};
        const uint64_t cp_bytes = cg.cp.host_bytes();
        std::lock_guard lk(snaps_mu_);
        uint64_t used_bytes = 0;
        for (const auto& [id, pcp] : pp_snaps_) used_bytes += pcp.host_bytes();
        while (!pp_snaps_.empty() && used_bytes + cp_bytes > max_snapshot_bytes) {
          used_bytes -= std::min(used_bytes, pp_snaps_.begin()->second.host_bytes());
          se_->release_prefix_checkpoint(pp_snaps_.begin()->second);
          pp_snaps_.erase(pp_snaps_.begin());
        }
        if (cp_bytes > max_snapshot_bytes) {
          return -1;
        }
        const SnapshotId id = next_++;
        pp_snaps_.emplace(id, std::move(cg.cp));
        cg.active = false;
        {
          std::lock_guard slk(stat_mu_);
          st_.snapshots++;
          st_.snapshot_ms += ms_since(t0);
        }
        return id;
      } catch (const DeviceFaultError&) {
        (void)cudaGetLastError();
        throw;
      } catch (...) {
        (void)cudaGetLastError();
        return -1;
      }
    }
    {
      std::lock_guard lk(snaps_mu_);
      uint64_t used_bytes = 0;
      for (const auto& [id, img] : snaps_) used_bytes += img.payload.bytes;
      while (!snaps_.empty() && used_bytes + est_snap_bytes > max_snapshot_bytes) {
        used_bytes -= std::min(used_bytes, static_cast<uint64_t>(snaps_.begin()->second.payload.bytes));
        snaps_.erase(snaps_.begin());
      }
    }
    const auto t0 = std::chrono::steady_clock::now();
    try {
      auto s = eng::save(*se_, slot);
      if (!s) return -1;
      // Store the slot snapshot payload and host metadata in the memory tier; publish only after storage succeeds.
      auto image = tier::store_slot_snapshot(se_->base(), *s);
      const uint64_t snap_bytes = image.payload.bytes;
      std::lock_guard lk(snaps_mu_);
      uint64_t used_bytes = 0;
      for (const auto& [id, img] : snaps_) used_bytes += img.payload.bytes;
      while (!snaps_.empty() && used_bytes + snap_bytes > max_snapshot_bytes) {
        used_bytes -= std::min(used_bytes, static_cast<uint64_t>(snaps_.begin()->second.payload.bytes));
        snaps_.erase(snaps_.begin());
      }
      if (snap_bytes > max_snapshot_bytes) return -1;
      const SnapshotId id = next_;
      snaps_.emplace(id, std::move(image));
      ++next_;
      {
        std::lock_guard slk(stat_mu_);
        st_.snapshots++;
        st_.snapshot_ms += ms_since(t0);
      }
      return id;
    } catch (const DeviceFaultError&) {
      (void)cudaGetLastError();
      throw;
    } catch (...) {
      (void)cudaGetLastError();
      return -1;
    }
  }
  bool restore(SnapshotId id, int slot) override {
    if (!se_) return false;
    if (spec::internal::pipeline_of(*se_)) {
      const spec::SpecEngine::PrefixCheckpoint* cp_ptr = nullptr;
      {
        std::lock_guard lk(snaps_mu_);
        auto pf = pp_snaps_.find(id);
        if (pf == pp_snaps_.end()) return false;
        cp_ptr = &pf->second;
      }
      const auto t0 = std::chrono::steady_clock::now();
      try {
        se_->restore_prefix_checkpoint(slot, *cp_ptr);
        update_slot_lang_guard(slot, {});
        {
          std::lock_guard slk(stat_mu_);
          st_.restores++;
          st_.restore_ms += ms_since(t0);
        }
        return true;
      } catch (const DeviceFaultError&) {
        (void)cudaGetLastError();
        throw;
      } catch (...) {
        (void)cudaGetLastError();
        return false;
      }
    }
    const tier::SlotStateImage* img_ptr = nullptr;
    {
      std::lock_guard lk(snaps_mu_);
      auto f = snaps_.find(id);
      if (f == snaps_.end()) return false;
      img_ptr = &f->second;
    }
    const auto t0 = std::chrono::steady_clock::now();
    try {
      const auto s = tier::load_slot_snapshot(se_->base(), *img_ptr);
      const bool ok = eng::load(*se_, s, slot);
      if (ok) update_slot_lang_guard(slot, {});
      {
        std::lock_guard slk(stat_mu_);
        st_.restores += ok;
        st_.restore_ms += ms_since(t0);
      }
      return ok;
    } catch (const DeviceFaultError&) {
      (void)cudaGetLastError();
      throw;
    } catch (...) {
      (void)cudaGetLastError();
      return false;
    }
  }
  void drop(SnapshotId id) override {
    std::lock_guard lk(snaps_mu_);
    auto pf = pp_snaps_.find(id);
    if (pf != pp_snaps_.end()) {
      if (se_) se_->release_prefix_checkpoint(pf->second);
      pp_snaps_.erase(pf);
      return;
    }
    snaps_.erase(id);
  }
  int snapshot_position(SnapshotId id) const override {
    std::lock_guard lk(snaps_mu_);
    auto pf = pp_snaps_.find(id);
    if (pf != pp_snaps_.end()) return pf->second.position;
    auto f = snaps_.find(id);
    return f == snaps_.end() ? -1 : f->second.host.position;
  }

  PrefixId save_prefix(int slot) override {
    if (!info_.radix_cache || !se_) return -1;
    const auto t0 = std::chrono::steady_clock::now();
    try {
      struct CpGuard {
        spec::SpecEngine* se;
        spec::SpecEngine::PrefixCheckpoint cp;
        bool active = true;
        ~CpGuard() {
          if (active && se) {
            try { se->release_prefix_checkpoint(cp); } catch (...) {}
          }
        }
      } cg{se_.get(), se_->save_prefix_checkpoint(slot), true};
      std::lock_guard lk(snaps_mu_);
      const PrefixId id = next_prefix_++;
      prefixes_.emplace(id, std::move(cg.cp));
      cg.active = false;
      {
        std::lock_guard slk(stat_mu_);
        st_.snapshots++;
        st_.snapshot_ms += ms_since(t0);
      }
      return id;
    } catch (const DeviceFaultError&) {
      (void)cudaGetLastError();
      throw;
    } catch (...) {
      (void)cudaGetLastError();
      return -1;
    }
  }
  bool restore_prefix(PrefixId id, int slot) override {
    if (!info_.radix_cache || !se_) return false;
    const spec::SpecEngine::PrefixCheckpoint* cp_ptr = nullptr;
    {
      std::lock_guard lk(snaps_mu_);
      auto f = prefixes_.find(id);
      if (f == prefixes_.end()) return false;
      cp_ptr = &f->second;
    }
    const auto t0 = std::chrono::steady_clock::now();
    try {
      se_->restore_prefix_checkpoint(slot, *cp_ptr);
      update_slot_lang_guard(slot, {});
      {
        std::lock_guard slk(stat_mu_);
        st_.restores++;
        st_.restore_ms += ms_since(t0);
      }
      return true;
    } catch (const DeviceFaultError&) {
      (void)cudaGetLastError();
      throw;
    } catch (...) {
      (void)cudaGetLastError();
      return false;
    }
  }
  void drop_prefix(PrefixId id) override {
    std::lock_guard lk(snaps_mu_);
    auto f = prefixes_.find(id);
    if (f != prefixes_.end()) {
      if (se_) se_->release_prefix_checkpoint(f->second);
      prefixes_.erase(f);
    }
  }
  int prefix_position(PrefixId id) const override {
    std::lock_guard lk(snaps_mu_);
    auto f = prefixes_.find(id);
    return f == prefixes_.end() ? -1 : f->second.position;
  }
  uint64_t prefix_host_bytes(PrefixId id = -1) const override {
    std::lock_guard lk(snaps_mu_);
    if (id < 0) {
      uint64_t total = 0;
      for (const auto& kv : prefixes_) total += kv.second.host_bytes();
      return total;
    }
    auto f = prefixes_.find(id);
    return f == prefixes_.end() ? 0 : f->second.host_bytes();
  }
  uint64_t prefix_demoted_bytes(PrefixId id) const override {
    std::lock_guard lk(snaps_mu_);
    auto f = prefixes_.find(id);
    if (f == prefixes_.end()) return 0;
    return se_ ? se_->prefix_checkpoint_demoted_bytes(f->second) : f->second.host_bytes();
  }
  bool demote_prefix_to_ram(PrefixId id) override {
    if (!info_.radix_cache || !se_) return false;
    spec::SpecEngine::PrefixCheckpoint* cp_ptr = nullptr;
    {
      std::lock_guard lk(snaps_mu_);
      auto f = prefixes_.find(id);
      if (f == prefixes_.end() || f->second.on_host) return false;
      cp_ptr = &f->second;
    }
    try {
      return se_->demote_prefix_checkpoint(*cp_ptr);
    } catch (const DeviceFaultError&) {
      (void)cudaGetLastError();
      throw;
    } catch (...) {
      (void)cudaGetLastError();
      return false;
    }
  }
  bool prefix_in_ram(PrefixId id) const override {
    std::lock_guard lk(snaps_mu_);
    auto f = prefixes_.find(id);
    return f != prefixes_.end() && f->second.on_host;
  }
  uint64_t prefix_compat_hash() const override {
    if (!se_) return 0;
    uint64_t mh = 0;
    {
      std::lock_guard lk(pfx_hash_mu_);
      if (model_pfx_hash_ == 0 && mf_) {
        model_pfx_hash_ = gguf::hash_model_files_content(*mf_);
      }
      mh = model_pfx_hash_;
    }
    const uint64_t h = se_->prefix_compat_hash() ^ (mh * 1099511628211ULL);
    return h ? h : 1ULL;
  }
  std::vector<uint8_t> export_prefix_blob(PrefixId id) override {
    if (!info_.radix_cache || !se_) return {};
    const spec::SpecEngine::PrefixCheckpoint* cp_ptr = nullptr;
    {
      std::lock_guard lk(snaps_mu_);
      auto f = prefixes_.find(id);
      if (f == prefixes_.end()) return {};
      cp_ptr = &f->second;
    }
    try {
      return se_->serialize_prefix_checkpoint(*cp_ptr);
    } catch (...) {
      (void)cudaGetLastError();
      return {};
    }
  }
  PrefixId import_prefix_blob(const uint8_t* data, size_t n) override {
    if (!info_.radix_cache || !se_ || !data || n == 0) return -1;
    try {
      auto cp = se_->deserialize_prefix_checkpoint(data, n);
      std::lock_guard lk(snaps_mu_);
      const PrefixId id = next_prefix_++;
      prefixes_.emplace(id, std::move(cp));
      return id;
    } catch (...) {
      return -1;
    }
  }
  void set_kv_evict_callback(std::function<int(int)> cb) override {
    kv_evict_cb_ = std::move(cb);
    if (se_) se_->set_kv_evict_callback(kv_evict_cb_);
  }

  uint64_t release_prefill_workspace() override {
    if (!se_ || !ws_lend_on_) return 0;
    const uint64_t gained = se_->release_prefill_workspace();
    ws_lent_ = true;
    refresh_residency_info();
    return gained;
  }
  void acquire_prefill_workspace() override {
    if (!se_ || !ws_lent_) return;
    se_->acquire_prefill_workspace();
    ws_lent_ = false;
    refresh_residency_info();
  }

  // Daemon sleep / wake: sleeping releases the engine while keeping configuration, counters, and snapshots. Each stored
  // snapshot image retains its host RAM allocation across unload; waking reloads the engine (reusing OS page cache when
  // resident). Invoked by the scheduler only when no requests are active.
  bool sleep() override {
    if (!se_) return true;
    const auto t0 = std::chrono::steady_clock::now();
    release_all_prefix_checkpoints();
    max_lanes_.store(1, std::memory_order_release);
    sleeping_.store(true, std::memory_order_release);
    lane_ctx_[0] = {};
    lane_ctx_[1] = {};
    try {
      se_->close();
    } catch (...) {
    }
    se_.reset();
    ws_lent_ = false;
    {
      std::lock_guard lk(stat_mu_);
      sleep_ms_ += ms_since(t0);
    }
    return true;
  }
  bool wake() override {
    if (se_) return true;
    const auto t0 = std::chrono::steady_clock::now();
    spec::dflash2::ScopedPinnedDraftDevice d2_pin_scope(dflash2_pin_.dev);
    auto next_se = spec::internal::make_pipeline_spec(*mf_, *mb_, cfg_, scfg_, opts_);
    {
      std::vector<lora::AdapterInfo> saved_lora;
      {
        std::lock_guard lk(lora_state_mu_);
        saved_lora = lora_snapshot_;
      }
      for (size_t i = 0; i < saved_lora.size(); ++i) {
        if (!next_se->set_lora_scale(std::to_string(i), saved_lora[i].scale)) {
          fail("serve: failed to restore LoRA adapter '{}' scale ({:.6g}) on wake",
               saved_lora[i].name, saved_lora[i].scale);
        }
      }
      std::lock_guard lk(lora_state_mu_);
      lora_snapshot_ = next_se->lora_adapters();
    }
    bool next_lent = false;
    next_se->set_device_sampler(scfg_.device_sampler);
    if (kv_evict_cb_) next_se->set_kv_evict_callback(kv_evict_cb_);
    if (ws_lend_on_) {
      (void)next_se->release_prefill_workspace();
      next_lent = true;
    }
    measured_short_cap_ = resolve_short_prefill_cap(*next_se);
    scfg_.pf_short_max = measured_short_cap_;
    next_se->set_pf_short_max(measured_short_cap_);
    const int lanes_now = next_se->pp_lanes_available() ? 2 : 1;
    se_ = std::move(next_se);
    ws_lent_ = next_lent;
    (void)sync_from_live_engine(*se_, nullptr, nullptr, /*update_max_rows_info=*/true);
    info_.measured_short_prefill_cap = measured_short_cap_;
    refresh_residency_info();
#if defined(VX_ENABLE_TEST_HOOKS)
    refresh_test_hooks();
#endif
    max_lanes_.store(lanes_now, std::memory_order_release);
    sleeping_.store(false, std::memory_order_release);
    {
      std::lock_guard lk(stat_mu_);
      wake_ms_ = ms_since(t0);
      ++wakes_;
    }
    return true;
  }
  bool sleeping() const override { return sleeping_.load(std::memory_order_acquire); }

  std::vector<LoraAdapterState> lora_adapters_state() const override {
    std::lock_guard lk(lora_state_mu_);
    std::vector<LoraAdapterState> out;
    out.reserve(lora_snapshot_.size());
    for (const auto& ad : lora_snapshot_) {
      out.push_back(LoraAdapterState{ad.name, ad.path, ad.scale, ad.alpha, ad.n_pairs});
    }
    return out;
  }
  std::string lora_json() const override {
    std::vector<lora::AdapterInfo> ads;
    {
      std::lock_guard lk(lora_state_mu_);
      ads = lora_snapshot_;
    }
    std::string out = "{\"adapters\":[";
    auto append_escaped = [&](const std::string& s) {
      for (unsigned char ch : s) {
        if (ch == '"' || ch == '\\') { out.push_back('\\'); out.push_back(static_cast<char>(ch)); }
        else if (ch >= 0x20) out.push_back(static_cast<char>(ch));
      }
    };
    for (size_t i = 0; i < ads.size(); ++i) {
      if (i > 0) out += ",";
      out += std::format("{{\"index\":{},\"name\":\"", i);
      append_escaped(ads[i].name);
      out += std::format("\",\"scale\":{:.6g},\"alpha\":{:.6g},\"tensors\":{}}}",
                         ads[i].scale, ads[i].alpha, ads[i].n_pairs);
    }
    out += "]}";
    return out;
  }
  bool set_lora_scale(const std::string& name_or_idx, float scale) override {
    if (!std::isfinite(scale)) return false;
    if (sleeping_.load(std::memory_order_acquire) || !se_) {
      // Allow scale adjustments while sleeping; wake() restores lora_snapshot_ onto the reloaded engine.
      std::lock_guard lk(lora_state_mu_);
      if (lora_snapshot_.empty()) return false;
      char* end = nullptr;
      const long idx = std::strtol(name_or_idx.c_str(), &end, 10);
      if (end && end != name_or_idx.c_str() && *end == '\0' && idx >= 0 &&
          static_cast<size_t>(idx) < lora_snapshot_.size()) {
        lora_snapshot_[static_cast<size_t>(idx)].scale = scale;
        return true;
      }
      for (auto& ad : lora_snapshot_) {
        if (ad.name == name_or_idx || ad.path == name_or_idx) {
          ad.scale = scale;
          return true;
        }
      }
      return false;
    }
    if (!se_->set_lora_scale(name_or_idx, scale)) return false;
    try {
      auto updated = se_->lora_adapters();
      std::lock_guard lk(lora_state_mu_);
      lora_snapshot_ = std::move(updated);
    } catch (...) {
      throw DeviceFaultError(-1, "serve: failed to refresh LoRA adapter state after GPU update");
    }
    return true;
  }
  BackendStats stats() const override {
    std::lock_guard lk(stat_mu_);
    return st_;
  }
  std::string status_json() const override {
    uint64_t held = 0;
    size_t n_snaps = 0;
    size_t n_prefixes = 0;
    {
      std::lock_guard lk(snaps_mu_);
      n_snaps = snaps_.size() + pp_snaps_.size();
      n_prefixes = prefixes_.size();
      for (const auto& [id, s] : snaps_) held += s.payload.bytes;
      for (const auto& [id, cp] : pp_snaps_) held += cp.host_bytes();
      for (const auto& [id, cp] : prefixes_) held += cp.host_bytes();
    }
    int wakes = 0;
    double wake_ms = 0, sleep_ms = 0;
    {
      std::lock_guard lk(stat_mu_);
      wakes = wakes_;
      wake_ms = wake_ms_;
      sleep_ms = sleep_ms_;
    }
    const bool is_sleeping = sleeping_.load(std::memory_order_acquire);
    return std::format(R"({{"snapshots_held":{},"prefixes_held":{},"snapshot_bytes":{},"sleeping":{},"wakes":{},"last_wake_ms":{:.0f},"sleep_ms":{:.0f}}})",
                       n_snaps, n_prefixes, held, is_sleeping ? "true" : "false", wakes, wake_ms, sleep_ms);
  }

 private:
  bool compute_more_follows(const std::vector<DecodeItem>& items,
                            const std::vector<std::vector<int32_t>>& next_tokens,
                            bool any_suppress_overlap, bool any_item_error) const {
    if (any_suppress_overlap || any_item_error) return false;
    static const bool no_eos = []() {
      const char* e = std::getenv("VX_NO_EOS_STOP");
      return e && *e && std::atoi(e) != 0;
    }();
    const size_t N = items.size();
    for (size_t k = 0; k < N; ++k) {
      if (!items[k].more_follows) continue;
      if (items[k].max_tokens_rem >= 0 && static_cast<int>(next_tokens[k].size()) >= items[k].max_tokens_rem) continue;
      bool hit_eos = false;
      for (int32_t tk : next_tokens[k]) {
        if (!no_eos && std::find(info_.eos.begin(), info_.eos.end(), tk) != info_.eos.end()) {
          hit_eos = true;
          break;
        }
        if (items[k].stop_tokens &&
            std::find(items[k].stop_tokens->begin(), items[k].stop_tokens->end(), tk) != items[k].stop_tokens->end()) {
          hit_eos = true;
          break;
        }
      }
      if (!hit_eos) return true;
    }
    return false;
  }
  void require_awake() const {
    if (!se_) fail_resource(-1, "backend is sleeping (wake failed due to insufficient memory)");
  }

  void refresh_residency_info() {
    if (!se_ || !mb_) return;
    auto* pp = spec::internal::pipeline_of(*se_);
    const uint64_t cur = pp ? pp->resident_expert_bytes() : se_->base().resident_expert_bytes();
    info_.offloading = cur < mb_->bytes.routed_expert;
    if (mb_->bytes.routed_expert > 0) {
      info_.expert_residency = std::min(1.0, static_cast<double>(cur) / static_cast<double>(mb_->bytes.routed_expert));
    } else {
      info_.expert_residency = 1.0;
    }
  }

  void refresh_lossy_info() {
    if (!se_) return;
    std::set<std::string> lossy;
    bool pf_far_active = false;
    auto* pp = spec::internal::pipeline_of(*se_);
    const bool s4_active = cfg_.prefill_allowed &&
                           std::find(cfg_.tracks_off.begin(), cfg_.tracks_off.end(), "s4") == cfg_.tracks_off.end();
    const bool any_gdn = !mb_ || std::find(mb_->kinds.begin(), mb_->kinds.end(), model::LayerKind::GDN) != mb_->kinds.end();
    auto collect_from_engine = [&](const gpu::Engine& eng) {
      for (const auto& lv : eng.active_lossy_levers()) lossy.insert(lv);
      if (cfg_.sel.mode == kern::Mode::Exact) return;
      const bool pf_hi_opt =
          (cfg_.sel.has_opt_in("pf_hi") || cfg_.sel.has_opt_in("pf-hi") ||
           (std::getenv("VX_PF_HI") && std::atoi(std::getenv("VX_PF_HI")) != 0)) &&
          !cfg_.sel.has_disable("pf_hi") && !cfg_.sel.has_disable("pf_gemm_hi");
      if (pf_hi_opt && (s4_active || (cfg_.sel.mode == kern::Mode::Default && !cfg_.sel.require_batch_invariance))) {
        lossy.insert("pf-hi (opt-in)");
      }
      if (!s4_active) return;
      if (cfg_.sel.mode == kern::Mode::Default && !cfg_.sel.require_batch_invariance) {
        if (cfg_.sel.pf_far_topk != 0 &&
            eng.registry().find("pf_moe_far", kern::kAnyFormat, 2048, eng.card(), cfg_.sel) != nullptr) {
          lossy.insert("pf-far (opt-in)");
          pf_far_active = true;
        }
        if (cfg_.sel.route_tau > 0.f && !cfg_.sel.has_disable("route-tau")) {
          lossy.insert("route-tau (opt-in)");
        }
        const kern::Entry* e_gch =
            any_gdn ? eng.registry().find("pf_gdn_gch", kern::kAnyFormat, 2048, eng.card(), cfg_.sel) : nullptr;
        if (e_gch && e_gch->grade(2048) != kern::Precision::Exact) {
          const char* s_gch = std::getenv("VX_PF_GDN_GCH");
          const int gch_min_cfg = (s_gch && *s_gch) ? std::atoi(s_gch) : 128;
          if (gch_min_cfg > 0) lossy.insert("pf-gdn-gch");
        }
      }
    };
    if (pp) {
      for (size_t k = 0; k < pp->n_stages(); ++k) collect_from_engine(pp->stage(k));
    } else {
      collect_from_engine(se_->base());
    }
    if (cfg_.sel.mode != kern::Mode::Exact) {
      float eff_rr = 0.0f, eff_rp = -1.0f;
      resolve_serve_relax_defaults(opts_, cfg_.sel, eff_rr, eff_rp);
      if (eff_rr > 0.0f || eff_rp > 0.0f) {
        lossy.insert("relax");
      }
    }
    info_.lossy.assign(lossy.begin(), lossy.end());
    info_.exact_prompt_reuse_only = pf_far_active;
  }

  bool resolve_mtp3_runner_up_host() const {
    const bool opted =
        cfg_.sel.mode == kern::Mode::Default && !cfg_.sel.require_batch_invariance &&
        cfg_.sel.has_opt_in("mtp3-runner-up") && !cfg_.sel.has_disable("mtp3-runner-up");
    const char* s = std::getenv("VX_MTP3_RUNNER_UP");
    const bool env_on = s && *s && std::atoi(s) != 0;
    const bool env_off = s && *s && std::atoi(s) == 0;
    if (env_on && !opted) {
      fail("spec: VX_MTP3_RUNNER_UP=1 requires Default mode (non-reproducible) and --opt-in mtp3-runner-up");
    }
    return opted && !env_off;
  }

  void release_all_prefix_checkpoints() {
    if (!se_) return;
    std::lock_guard lk(snaps_mu_);
    for (const auto& [id, cp] : prefixes_) se_->release_prefix_checkpoint(cp);
    prefixes_.clear();
    for (const auto& [id, cp] : pp_snaps_) se_->release_prefix_checkpoint(cp);
    pp_snaps_.clear();
  }
  int32_t compute_slot_lang_guard_code(const std::vector<int32_t>& prompt,
                                       bool has_grammar = false,
                                       bool has_tools = false,
                                       float ko_en_penalty_override = -1.f,
                                       bool ko_en_penalty_force = false) const {
    bool hard_on = false;
    if (lg_mode_ == spec::LangGuardMode::Force) {
      hard_on = true;
    } else if (lg_mode_ == spec::LangGuardMode::Auto) {
      hard_on = !has_grammar && spec::should_enable_lang_guard(lg_mode_, lg_mask_, prompt);
    }
    float soft_pen = 0.0f;
    if (!has_grammar && !has_tools && lg_mask_.has_en_soft()) {
      const bool req_disabled = (ko_en_penalty_override == 0.0f);
      const float eff_pen = (ko_en_penalty_override > 0.0f) ? ko_en_penalty_override
                                                            : (ko_en_cfg_.enabled ? ko_en_cfg_.penalty : 0.0f);
      if (!req_disabled && eff_pen > 0.0f) {
        if (ko_en_cfg_.force || ko_en_penalty_force ||
            spec::should_enable_ko_en_soft_penalty(lg_mask_, prompt, has_grammar, has_tools)) {
          soft_pen = eff_pen;
        }
      }
    }
    return spec::encode_lang_guard_slot(hard_on, soft_pen);
  }

  void update_slot_lang_guard(int slot, const std::vector<int32_t>& extra_tokens,
                              bool has_grammar = false, bool has_tools = false,
                              float ko_en_penalty_override = -1.f,
                              bool ko_en_penalty_force = false) {
    if (!has_lang_guard_engine_ || !se_) return;
    const auto& hist = se_->history(slot);
    int32_t code = 0;
    if (extra_tokens.empty()) {
      code = compute_slot_lang_guard_code(hist, has_grammar, has_tools, ko_en_penalty_override, ko_en_penalty_force);
    } else {
      std::vector<int32_t> merged = hist;
      merged.insert(merged.end(), extra_tokens.begin(), extra_tokens.end());
      code = compute_slot_lang_guard_code(merged, has_grammar, has_tools, ko_en_penalty_override, ko_en_penalty_force);
    }
    se_->set_slot_lang_guard_code(slot, code);
  }

  struct PinnedDFlash2Lease {
    int dev = -1;
    PinnedDFlash2Lease() = default;
    PinnedDFlash2Lease(const PinnedDFlash2Lease&) = delete;
    PinnedDFlash2Lease& operator=(const PinnedDFlash2Lease&) = delete;
    ~PinnedDFlash2Lease() {
      if (dev >= 0) spec::dflash2::release_replica_draft_device(dev);
    }
  } dflash2_pin_;
  std::unique_ptr<spec::SpecEngine> se_;
  std::shared_ptr<vision::VisionEncoder> vision_enc_;
  spec::LangGuardMode lg_mode_ = spec::LangGuardMode::Off;
  spec::KoEnPenaltyConfig ko_en_cfg_;
  bool has_lang_guard_engine_ = false;
  spec::LangGuardMask lg_mask_;
  const gguf::ModelFiles* mf_ = nullptr;
  const model::ModelBinding* mb_ = nullptr;
  gpu::Config cfg_;
  spec::SpecConfig scfg_;
  Opt opts_;
  double sleep_ms_ = 0, wake_ms_ = 0;
  double prefill_pass_fixed_ms_ = 0.0;
  double eff_link_gbs_ = 12.0;
  int measured_short_cap_ = 32;
  int wakes_ = 0;
  bool ws_lend_on_ = false;
  bool ws_lent_ = false;
  std::function<int(int)> kv_evict_cb_;
  mutable std::mutex snaps_mu_;
  mutable std::mutex stat_mu_;
  mutable std::mutex lora_state_mu_;
  std::vector<lora::AdapterInfo> lora_snapshot_;
  std::atomic<int> max_lanes_{1};
  std::atomic<bool> sleeping_{false};
  BackendInfo info_;
  BackendStats st_;
  bool host_sampler_ = false;
  int draft_opt_ = 0;
  // Shared post-load sync used by both constructor and wake() so BackendInfo and saved configs always match
  // the actual engine's verify window limit (Rw), restored fallback MTP drafter+vocab, and DFlash2 session state.
  bool sync_from_live_engine(spec::SpecEngine& se, gpu::Config* c_local, spec::SpecConfig* sc_local,
                             bool update_max_rows_info) {
    const int actual_rows = se.effective_max_rows();
    if (actual_rows > 0) {
      cfg_.max_rows = std::min(cfg_.max_rows, actual_rows);
      scfg_.max_rows = std::min(scfg_.max_rows, actual_rows);
      if (c_local) c_local->max_rows = std::min(c_local->max_rows, actual_rows);
      if (sc_local) sc_local->max_rows = std::min(sc_local->max_rows, actual_rows);
    }
    const bool d2_live = se.has_dflash2();
    const bool d2_any_sess = se.has_dflash2_session();
    const std::string actual_drafter = se.effective_drafter_path();
    const std::string actual_vocab = se.effective_draft_vocab_path();
    if (!actual_drafter.empty()) {
      scfg_.drafter = actual_drafter;
      if (sc_local) sc_local->drafter = actual_drafter;
      if (!actual_vocab.empty()) {
        scfg_.draft_vocab = actual_vocab;
        if (sc_local) sc_local->draft_vocab = actual_vocab;
      }
    }
    if (!d2_any_sess) {
      scfg_.allow_dflash2 = false;
      if (sc_local) sc_local->allow_dflash2 = false;
    }
    if (update_max_rows_info) {
      auto* pp_live = spec::internal::pipeline_of(se);
      info_.tp_ep = pp_live && pp_live->n_stages() > 1 && pp_live->has_tp_ep();
      info_.drafter = se.has_drafter();
      info_.drafter_path = scfg_.drafter;
      const int eff_draft = info_.drafter ? draft_opt_ : 0;
      const int64_t want_rows = static_cast<int64_t>(std::max(1, info_.max_slots)) * (1LL + static_cast<int64_t>(eff_draft));
      const int64_t cap_rows = static_cast<int64_t>(
          actual_rows > 0 ? std::min({cfg_.max_rows, scfg_.max_rows, actual_rows})
                          : std::min(cfg_.max_rows, scfg_.max_rows));
      info_.max_rows = static_cast<int>(std::min(cap_rows, want_rows));
    }
    return d2_live;
  }
#if defined(VX_ENABLE_TEST_HOOKS)
  bool inject_decode_err_on_ = false;
  int inject_decode_err_min_n_ = 1;
  bool injected_decode_err_ = false;
  void refresh_test_hooks() {
    const char* inj = std::getenv("VX_TEST_INJECT_DECODE_ERR");
    inject_decode_err_on_ = inj && *inj && std::atoi(inj) != 0;
    const char* min_n_env = std::getenv("VX_TEST_INJECT_DECODE_MIN_N");
    inject_decode_err_min_n_ = (min_n_env && *min_n_env) ? std::max(1, std::atoi(min_n_env)) : 1;
  }
#endif
  std::map<SnapshotId, tier::SlotStateImage> snaps_;
  std::map<SnapshotId, spec::SpecEngine::PrefixCheckpoint> pp_snaps_;
  std::map<PrefixId, spec::SpecEngine::PrefixCheckpoint> prefixes_;
  SnapshotId next_ = 1;
  PrefixId next_prefix_ = 1;
  mutable std::mutex pfx_hash_mu_;
  mutable uint64_t model_pfx_hash_ = 0;
  struct LaneHostOnlyDecider final : public spec::Decider {
    explicit LaneHostOnlyDecider(spec::Decider& d) : d_(d) {}
    bool coin(double a, int32_t p, int32_t n, int32_t r) override { return d_.coin(a, p, n, r); }
    int32_t pick(const spec::Dist& dist, int32_t p, int32_t n, int32_t r, spec::Draw k) override {
      return d_.pick(dist, p, n, r, k);
    }
    bool philox_seed(uint64_t*) const override { return false; }
   private:
    spec::Decider& d_;
  };
  struct LaneCtx {
    bool active = false;
    std::vector<DecodeItem>* items_ptr = nullptr;
    std::chrono::steady_clock::time_point t0;
    std::vector<int> rs;
    std::vector<int32_t> roots;
    std::vector<spec::TreePolicy> pols;
    std::vector<const spec::SamplerConfig*> cfgs;
    std::vector<const spec::SamplerConfig*> draft_cfgs;
    std::vector<spec::SamplerConfig> draft_cfg_storage;
    spec::SamplerConfig unshaped_draft_cfg{};
    std::vector<const spec::SamplerState*> sts;
    std::vector<spec::PhiloxDecider> decs;
    std::vector<LaneHostOnlyDecider> host_decs;
    std::vector<spec::Decider*> dps;
    std::vector<uint8_t> greedy, host;
    bool any_suppress_overlap = false;
    std::vector<spec::DraftTree> trees;
    std::vector<spec::VerifyItem> vi;
  };
  LaneCtx lane_ctx_[2];
  std::vector<int> pos_hint_;
};

std::unique_ptr<Backend> make_gpu(const gguf::ModelFiles& mf, const model::ModelBinding& mb, const Opt& o, std::string& notes) {
  if (mb.hp.is_mistral5()) return mistral5::make_gpu_backend(mf, mb, o, notes);
  return std::make_unique<GpuBackend>(mf, mb, o, notes);
}

}  // namespace

const GpuHooks* gpu_hooks() {
  static const GpuHooks h{&make_gpu, &probe::probe_gpus, &probe::probe_multi_topology};
  return &h;
}

}  // namespace vx::serve
