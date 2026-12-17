// vx-prefill: S4 (prefill) tools, kept apart from the main `vx` CLI while S4 lands (engine hook v1: a track does not
// edit S1's vx_main.cpp).
//   vx-prefill prefill <model.gguf> --prompts ... [...]   reference / invariance / mixed-window checks, TTFT bench
//   vx-prefill pf-kcheck <model.gguf> [--rows N] [--timing]  kernel checks of the prefill kernels
//   vx-prefill pf-oomtest <model.gguf> --prompts ... [--hold-free-gb G]  workspace fallback under a VRAM hold
// (options: src/cli/vx_pf_cmd.cpp)
#include <cctype>
#include <cstdio>
#include <cstring>
#include <exception>
#include <map>
#include <optional>
#include <set>
#include <string>
#include <string_view>
#include <vector>

#include "core/error.h"
#include "gpu/engine.h"
#include "platform/platform.h"

namespace vx {
int pf_command(const std::string& cmd, const std::vector<std::string>& pos, const std::map<std::string, std::string>& opt);
}

int main(int argc, char** argv) {
  try {
    const std::string cmd = argc > 1 ? argv[1] : "";
    if (cmd.empty() || cmd == "-h" || cmd == "--help" || cmd == "help") {
      std::printf(
          "vx-prefill — " CX_BRAND_NAME " prefill tools\n"
          "  vx-prefill prefill <model.gguf> --prompts FILE[,FILE..] [options]\n"
          "  vx-prefill pf-kcheck <model.gguf> [--rows N] [--timing]\n"
          "  vx-prefill pf-oomtest <model.gguf> --prompts FILE[,FILE..] [--hold-free-gb G] [--release-after-fail]\n"
          "  vx-prefill --version\n");
      return cmd.empty() ? 2 : 0;
    }
    if (cmd == "-V" || cmd == "--version" || cmd == "version") {
      std::printf("%s %s (%s)\n", CX_BRAND_NAME, VX_VERSION_STR, vx::platform::build_id());
      return 0;
    }
    static const std::set<std::string> kBoolFlags = {
        "timing", "check-together", "check-mixed", "check-window", "release-after-fail",
        "single", "auto-size", "ple-map", "drop-file-cache", "help"};
    static const std::set<std::string> kBool01Flags = {"verify", "allow-hdd", "no-relax", "pf-lastdead"};
    auto norm_bool01 = [](std::string_view sv) -> std::optional<std::string> {
      std::string lv(sv);
      for (char& ch : lv) ch = static_cast<char>(std::tolower(static_cast<unsigned char>(ch)));
      if (lv == "1" || lv == "true" || lv == "on") return std::string("1");
      if (lv == "0" || lv == "false" || lv == "off") return std::string("0");
      return std::nullopt;
    };
    std::vector<std::string> pos;
    std::map<std::string, std::string> opt;
    for (int i = 2; i < argc; ++i) {
      const std::string a = argv[i];
      if (a == "-h" || a == "--help") {
        std::printf(
            "vx-prefill — " CX_BRAND_NAME " prefill tools\n"
            "  vx-prefill prefill <model.gguf> --prompts FILE[,FILE..] [options]\n"
            "  vx-prefill pf-kcheck <model.gguf> [--rows N] [--timing]\n"
            "  vx-prefill pf-oomtest <model.gguf> --prompts FILE[,FILE..] [--hold-free-gb G] [--release-after-fail]\n");
        return 0;
      }
      if (a.rfind("--", 0) == 0) {
        const std::string rest = a.substr(2);
        const size_t eq = rest.find('=');
        const std::string key = eq != std::string::npos ? rest.substr(0, eq) : rest;
        if (kBool01Flags.count(key)) {
          if (eq != std::string::npos) {
            const std::string val = rest.substr(eq + 1);
            if (auto nb = norm_bool01(val)) opt[key] = *nb;
            else vx::fail("--{}: invalid boolean value '{}' (expected 1|0|true|false|on|off)", key, val);
          } else if (i + 1 < argc) {
            if (auto nb = norm_bool01(argv[i + 1])) {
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
              vx::fail("--{}: invalid boolean value '{}' (expected 1|0|true|false|on|off)", key, val);
            }
          }
        } else if (eq != std::string::npos) {
          opt[key] = rest.substr(eq + 1);
        } else if (i + 1 < argc && std::strncmp(argv[i + 1], "--", 2) != 0) {
          opt[key] = argv[++i];
        } else {
          vx::fail("--{} needs a value", key);
        }
      } else {
        pos.push_back(a);
      }
    }
    if (const auto it = opt.find("kv"); it != opt.end()) {
      if (!vx::parse_kv_mode(it->second) && it->second != "auto")
        vx::fail("unknown --kv mode '{}': expected f16, k32, f32, or i8", it->second);
    }
    const int r = vx::pf_command(cmd, pos, opt);
    if (r >= 0) return r;
    std::fprintf(stderr, "usage: vx-prefill prefill | pf-kcheck | pf-oomtest <model.gguf> ...  (see src/cli/vx_pf_cmd.cpp)\n");
    return 2;
  } catch (const std::exception& e) {
    std::fprintf(stderr, "vx-prefill: %s\n", e.what());
    return 1;
  }
}
