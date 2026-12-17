// vx-spec: S2 (speculation) tools and tests, kept apart from the main `vx` CLI while S2 lands.
//   vx-spec selftest            exact-enumeration distribution tests of the sampler / tree verification (no GPU)
//   vx-spec convert|check|bench|stat|diag|dsampler|dchi|tfkl ...   GPU commands (src/spec/vx_spec_gpu.cpp; CUDA builds)
#include <cctype>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <map>
#include <optional>
#include <set>
#include <string>
#include <string_view>
#include <vector>

#include "core/error.h"
#include "gguf/gguf.h"
#include "kern/registry.h"
#include "platform/platform.h"
#include "serve/selection_opts.h"
#include "spec/drafter_file.h"
#include "spec/selftest.h"

namespace {
int run_host_convert(const std::map<std::string, std::string>& o) {
  auto has_opt = [&](const char* k) { return o.find(k) != o.end(); };
  auto get_opt = [&](const char* k, const char* def = "") -> std::string {
    const auto it = o.find(k);
    return it == o.end() ? std::string(def) : it->second;
  };
  auto u8p = [](const std::string& s) {
    return std::filesystem::path(reinterpret_cast<const char8_t*>(s.data()),
                                 reinterpret_cast<const char8_t*>(s.data() + s.size()));
  };
  if (!has_opt("mtp") || !has_opt("model") || !has_opt("out"))
    vx::fail("usage: vx-spec convert --mtp DIR --model M.gguf --out F.vxd [options]");
  const auto mf = vx::gguf::ModelFiles::open(u8p(get_opt("model")));
  vx::spec::DrafterRecipe r;
  const std::string ex = get_opt("experts", "iq4_nl");
  const std::string de = get_opt("dense", "q8_0");
  const std::string hd = get_opt("head", "q4_k");
  r.experts = ex == "q8_0" ? 8 : 20;
  r.dense = de == "bf16" ? 30 : 8;
  r.head = (hd == "none" || (has_opt("no-head") && get_opt("no-head") != "0")) ? 0 : 12;
  const std::string th_s = get_opt("threads", "8");
  size_t th_pos = 0;
  int th = 0;
  try {
    th = std::stoi(th_s, &th_pos);
  } catch (const std::exception&) {
    vx::fail("convert: invalid --threads '{}'", th_s);
  }
  if (th_pos != th_s.size() || th < 1 || th > 1024)
    vx::fail("convert: --threads must be in 1..1024, got '{}'", th_s);
  std::printf("convert %s (+ head of %s) -> %s, recipe %s, %d threads\n",
              get_opt("mtp").c_str(), get_opt("model").c_str(), get_opt("out").c_str(),
              r.describe().c_str(), th);
  const auto mtp_p = u8p(get_opt("mtp"));
  const auto out_p = u8p(get_opt("out"));
  const auto rep = vx::spec::convert_drafter(mtp_p, mf, r, out_p, th);
  std::printf("done: %.3f GB in %.1f s, fingerprint %s; round-trip rel. error (max over sampled rows): experts %.4f dense %.4f head %.4f\n",
              rep.bytes / 1e9, rep.seconds, rep.fingerprint.c_str(),
              rep.max_rel_err_experts, rep.max_rel_err_dense, rep.max_rel_err_head);
  const auto chk = vx::spec::open_drafter(out_p, rep.fingerprint);
  std::printf("reopened: %zu tensors, fingerprint matches\n", chk.tensors().size());
  return 0;
}
}  // namespace

#if defined(VX_HAVE_CUDA)
namespace vx::spec {
int run_gpu_command(const std::string& cmd, const std::vector<std::string>& pos, const std::map<std::string, std::string>& o);
}
#endif

namespace vx::spec {
void apply_spec_flag_token(const std::vector<std::string>& args, size_t& i,
                           std::map<std::string, std::string>& opt, const std::string& ctx_prefix) {
  static const std::set<std::string> kBoolFlags = {
      "batch", "spec-only", "ds-only", "mtp-inv", "p4-n2-only",
      "prefill-greedy-only", "sampling-state-only", "hch-consumer-check",
      "no-s1", "no-prefill", "no-head", "verify-gold", "main-head",
      "ple-map", "warm", "s1-after", "find-profile", "find-only",
      "no-drafter", "no-profile-cache", "re-find-profile", "use-profile-cache",
      "prefill", "help"};
  static const std::set<std::string> kBool01Flags = {
      "verify", "reproducible", "no-relax", "allow-hdd", "allow-lossy-search", "ple-direct",
      "qsa-short", "qsa-long", "topk-mapped", "mtp-attn-c16", "mtp-in-fuse",
      "mtp-miss-skip", "stage-ts", "gap-ts", "after-late", "commit-sync", "s3-prune",
      "commit-pass0", "pf-lastdead"};
  auto norm_bool01 = [](std::string_view sv) -> std::optional<std::string> {
    std::string lv(sv);
    for (char& ch : lv) ch = static_cast<char>(std::tolower(static_cast<unsigned char>(ch)));
    if (lv == "1" || lv == "true" || lv == "on") return std::string("1");
    if (lv == "0" || lv == "false" || lv == "off") return std::string("0");
    return std::nullopt;
  };
  auto norm_dsampler = [&](std::string_view sv) -> std::optional<std::string> {
    if (auto nb = norm_bool01(sv)) return nb;
    std::string lv(sv);
    for (char& ch : lv) ch = static_cast<char>(std::tolower(static_cast<unsigned char>(ch)));
    if (lv == "both") return std::string("both");
    return std::nullopt;
  };
  const std::string& a = args[i];
  const std::string rest = a.substr(2);
  const size_t eq = rest.find('=');
  const std::string key = eq != std::string::npos ? rest.substr(0, eq) : rest;
  if (key == "dsampler") {
    if (eq != std::string::npos) {
      const std::string val = rest.substr(eq + 1);
      if (auto nd = norm_dsampler(val)) opt[key] = *nd;
      else vx::fail("{}--dsampler: invalid value '{}' (expected 1|0|true|false|on|off|both)", ctx_prefix, val);
    } else if (i + 1 < args.size()) {
      if (auto nd = norm_dsampler(args[i + 1])) {
        opt[key] = *nd;
        ++i;
      } else {
        opt[key] = "1";
      }
    } else {
      opt[key] = "1";
    }
  } else if (kBool01Flags.count(key)) {
    if (eq != std::string::npos) {
      const std::string val = rest.substr(eq + 1);
      if (auto nb = norm_bool01(val)) opt[key] = *nb;
      else vx::fail("{}--{}: invalid boolean value '{}' (expected 1|0|true|false|on|off)", ctx_prefix, key, val);
    } else if (i + 1 < args.size()) {
      if (auto nb = norm_bool01(args[i + 1])) {
        opt[key] = *nb;
        ++i;
      } else {
        opt[key] = "1";
      }
    } else {
      opt[key] = "1";
    }
  } else if (kBoolFlags.count(key)) {
    if (eq == std::string::npos) {
      opt[key] = "1";
    } else {
      const std::string val = rest.substr(eq + 1);
      if (auto nb = norm_bool01(val)) {
        if (*nb == "1") opt[key] = "1";
        else opt.erase(key);
      } else {
        vx::fail("{}--{}: invalid boolean value '{}' (expected 1|0|true|false|on|off)", ctx_prefix, key, val);
      }
    }
  } else if (eq != std::string::npos) {
    opt[key] = rest.substr(eq + 1);
  } else if (i + 1 < args.size() && args[i + 1].rfind("--", 0) != 0) {
    opt[key] = args[++i];
  } else {
    vx::fail("{}--{} needs a value", ctx_prefix, key);
  }
}
}  // namespace vx::spec

int main(int argc, char** argv) {
  vx::platform::ensure_cuda_runtime_env();
  std::setvbuf(stdout, nullptr, _IONBF, 0);
  std::setvbuf(stderr, nullptr, _IONBF, 0);
  std::set_terminate([] {
    if (auto ep = std::current_exception()) {
      try {
        std::rethrow_exception(ep);
      } catch (const std::exception& e) {
        std::printf("vx-spec terminate: %s\n", e.what());
        std::fflush(stdout);
      } catch (...) {
        std::printf("vx-spec terminate: unknown exception\n");
        std::fflush(stdout);
      }
    } else {
      std::printf("vx-spec terminate: no active exception\n");
      std::fflush(stdout);
    }
    std::abort();
  });
  try {
    const std::string cmd = argc > 1 ? argv[1] : "";
    auto print_usage = []() {
      std::printf(
          "vx-spec — " CX_BRAND_NAME " speculative decoding tools\n"
          "  vx-spec selftest [-v]\n"
          "  vx-spec convert --mtp DIR --model M.gguf --out F.vxd [--experts iq4_nl|q8_0] [--dense q8_0|bf16] [--head q4_k|none] [--no-head]\n"
          "  vx-spec check <model.gguf> --prompts F1[,F2..] [--drafter F.vxd] [--gen N] [options]\n"
          "  vx-spec bench <model.gguf> --prompts F1[,F2..] --drafter F.vxd [--policies ...] [--gen N] [--batch] [options]\n"
          "  vx-spec stat <model.gguf> --prompt F --drafter F.vxd [--policies ...] [--samples N] [--temp T] [--top-k K]\n"
          "  vx-spec diag <model.gguf> --prompts F [--tokens N]\n"
          "  vx-spec dsampler [--vocab V] [--rows N] [--walks N] [--reps N]\n"
          "  vx-spec dchi <model.gguf> --prompt F --drafter F.vxd [--samples N]\n"
          "  vx-spec tfkl <model.gguf> --prompts F1[,F2..] [options]\n"
          "  vx-spec --version\n");
    };
    if (cmd.empty() || cmd == "-h" || cmd == "--help" || cmd == "help") {
      print_usage();
      return cmd.empty() ? 2 : 0;
    }
    if (cmd == "-V" || cmd == "--version" || cmd == "version") {
      std::printf("%s %s (%s)\n", CX_BRAND_NAME, VX_VERSION_STR, vx::platform::build_id());
      return 0;
    }
    if (cmd == "selftest") return vx::spec::run_selftest(argc > 2 && std::strcmp(argv[2], "-v") == 0) ? 1 : 0;
    std::vector<std::string> raw_args;
    raw_args.reserve(argc > 2 ? static_cast<size_t>(argc - 2) : 0);
    for (int i = 2; i < argc; ++i) raw_args.emplace_back(argv[i]);
    std::vector<std::string> pos;
    std::map<std::string, std::string> opt;
    for (size_t i = 0; i < raw_args.size(); ++i) {
      const std::string& a = raw_args[i];
      if (a == "-h" || a == "--help") {
        print_usage();
        return 0;
      }
      if (a.rfind("--", 0) == 0) {
        vx::spec::apply_spec_flag_token(raw_args, i, opt, "");
      } else {
        pos.push_back(a);
      }
    }
    // --env K=V[,K=V..]: process-wide lever switches - the env the kernels read once into statics -
    // set before any engine exists, so a launcher gives them per arm like any option (bench --arms refuses them per arm)
    if (const auto it = opt.find("env"); it != opt.end()) {
      std::string s = it->second;
      for (size_t a = 0; a <= s.size();) {
        size_t b = s.find(',', a);
        if (b == std::string::npos) b = s.size();
        const std::string kv = s.substr(a, b - a);
        const size_t eq = kv.find('=');
        if (eq == std::string::npos || eq == 0) {
          std::fprintf(stderr, "vx-spec: --env wants K=V[,K=V..], got '%s'\n", kv.c_str());
          return 2;
        }
#if defined(_WIN32)
        _putenv_s(kv.substr(0, eq).c_str(), kv.substr(eq + 1).c_str());
#else
        setenv(kv.substr(0, eq).c_str(), kv.substr(eq + 1).c_str(), 1);
#endif
        std::fprintf(stderr, "vx-spec: env %s\n", kv.c_str());
        a = b + 1;
      }
    }
    if (!cmd.empty()) {
      const auto it_oi = opt.find("opt-in");
      const auto it_dis = opt.find("disable");
      vx::kern::validate_selection_csv(it_oi != opt.end() ? it_oi->second : "", it_oi != opt.end(),
                                       it_dis != opt.end() ? it_dis->second : "", it_dis != opt.end());
      vx::kern::Selection sel;
      const auto it_m = opt.find("mode");
      const std::string m = vx::kern::resolve_mode_string(
          it_m != opt.end() ? std::optional<std::string>(it_m->second) : std::nullopt, "default");
      const vx::kern::ModePreset mp = vx::kern::parse_mode_preset(m, "--mode");
      sel.mode = mp.mode;
      sel.fast_preset = mp.fast_preset;
      sel.lossless_preset = mp.lossless_alias;
      if (it_oi != opt.end()) sel.opt_in = vx::kern::split_selection_csv(it_oi->second, "--opt-in");
      if (it_dis != opt.end()) sel.disable = vx::kern::split_selection_csv(it_dis->second, "--disable");
      if (const auto it_to = opt.find("track-opt");
          it_to != opt.end() && it_to->second.rfind("s3:", 0) == 0 && it_to->second.find("repro=1") != std::string::npos) {
        sel.require_batch_invariance = true;
      }
      if (const auto it_rp = opt.find("reproducible"); it_rp != opt.end() && it_rp->second != "0") {
        sel.require_batch_invariance = true;
      }
      if (const auto it_nr = opt.find("no-relax"); it_nr != opt.end() && it_nr->second != "0") {
        if (!sel.has_disable("relax", false)) {
          if (sel.disable.size() == 1 && sel.disable[0] == "none") sel.disable[0] = "relax";
          else sel.disable.push_back("relax");
        }
      }
      vx::serve::apply_cli_selection_overrides(opt, sel);
      vx::kern::apply_mode_preset(sel, mp);
      vx::kern::validate_selection_options(sel);
    }
    if (cmd == "convert" || cmd == "convert-mtp") return run_host_convert(opt);
#if defined(VX_HAVE_CUDA)
    const int r = vx::spec::run_gpu_command(cmd, pos, opt);
    if (r >= 0) return r;
#endif
    std::fprintf(stderr, "usage: vx-spec selftest | convert | check | bench | stat | diag | dsampler | dchi | tfkl  (see src/spec/vx_spec_gpu.cpp)\n");
    return 2;
  } catch (const std::exception& e) {
    std::printf("vx-spec: %s\n", e.what());
    std::fflush(stdout);
    std::fprintf(stderr, "vx-spec: %s\n", e.what());
    return 1;
  } catch (...) {
    std::printf("vx-spec: unknown exception\n");
    std::fflush(stdout);
    return 1;
  }
}
