#pragma once
// Shared kernel Selection and relaxed-acceptance default builder for `vx serve`, `vx bench`, and CLI tools
// (`cli.cpp`, `gpu_backend.cpp`, `vx_pf_cmd.cpp`, `vx_gpu_cmd.cpp`, `vx_main.cpp`). Ensures
// `--mode exact|lossless|reproducible|default|fast`, `VX_MODE`, `--reproducible`, `--check-invariance`,
// `--check`, multi-segment `--track-opt "...|s3:...repro=1"`, and individual acceleration overrides
// (`--route-tau`, `--pf-far-topk`, `--pf-far-near`, `--pf-lastdead`, `--relax`, `--relax-prose`, `--no-relax`)
// are consistently resolved across CLI planning/validation and GPU backend initialization.
#include <cmath>
#include <cstdlib>
#include <map>
#include <optional>
#include <string>
#include <string_view>

#include "core/error.h"
#include "core/parse_util.h"
#include "kern/registry.h"

namespace vx::serve {

inline bool track_opt_requests_s3_repro(std::string_view topt,
                                        std::string_view track_off_csv = "",
                                        std::optional<std::string_view> vx_s3_override = std::nullopt) {
  std::map<std::string, std::string> parsed;
  if (!cli::trim_ascii(topt).empty()) cli::parse_track_opts(topt, parsed);
  return cli::track_opts_s3_repro(parsed, track_off_csv, vx_s3_override);
}

inline void apply_cli_selection_overrides(const std::map<std::string, std::string>& opts,
                                          kern::Selection& s) {
  auto has_key = [&](const char* k) -> bool { return opts.find(k) != opts.end(); };
  auto get_opt = [&](const char* k, const char* def_v) -> std::string {
    auto it = opts.find(k);
    return it == opts.end() ? std::string(def_v) : it->second;
  };

  // Individual --route-tau F (overrides VX_ROUTE_TAU)
  if (has_key("route-tau")) {
    const double tau = cli::parse_strict_double(get_opt("route-tau", "0"), "--route-tau");
    if (!std::isfinite(tau) || tau < 0.0 || tau >= 1.0) {
      fail("--route-tau {}: expected finite value in [0, 1)", tau);
    }
    s.route_tau = static_cast<float>(tau);
  } else if (const char* env_tau = std::getenv("VX_ROUTE_TAU"); env_tau && *env_tau) {
    const double tau = cli::parse_strict_double(env_tau, "VX_ROUTE_TAU");
    if (!std::isfinite(tau) || tau < 0.0 || tau >= 1.0) {
      fail("VX_ROUTE_TAU={}: expected finite value in [0, 1)", env_tau);
    }
    if (tau > 0.0) s.route_tau = static_cast<float>(tau);
  }
  if (s.route_tau > 0.0f && !s.has_disable("route-tau") && !s.has_opt_in("route-tau")) {
    if (s.mode == kern::Mode::Default && !s.require_batch_invariance) {
      s.opt_in.emplace_back("route-tau");
    }
  }

  // Individual --pf-far-topk N / --pf-far-near N / --pf-lastdead 0|1
  if (has_key("pf-far-topk")) {
    const int k = cli::parse_strict_int(get_opt("pf-far-topk", "0"), "--pf-far-topk");
    if (k < 0) fail("--pf-far-topk {}: expected >= 0", k);
    s.pf_far_topk = k;
    if (k == 0) {
      if (!s.has_disable("pf_far", false)) {
        if (s.disable.size() == 1 && s.disable[0] == "none") s.disable[0] = "pf_far";
        else s.disable.push_back("pf_far");
      }
    } else if (s.mode == kern::Mode::Default && !s.require_batch_invariance &&
               !s.has_disable("pf_far") && !s.has_opt_in("pf_far")) {
      s.opt_in.emplace_back("pf_far");
    }
  }
  if (has_key("pf-far-near")) {
    const int n = cli::parse_strict_int(get_opt("pf-far-near", "0"), "--pf-far-near");
    if (n < 0) fail("--pf-far-near {}: expected >= 0", n);
    s.pf_far_near = n;
  }
  if (has_key("pf-lastdead")) {
    const std::string raw = get_opt("pf-lastdead", "1");
    if (auto nb = cli::norm_bool01(raw)) s.pf_lastdead = (*nb == "1") ? 1 : 0;
    else fail("--pf-lastdead {}: expected 0|1|true|false|on|off", raw);
  }
}

inline kern::Selection build_serve_selection(const std::map<std::string, std::string>& opts) {
  auto get_opt = [&](const char* k, const char* def_v) -> std::string {
    auto it = opts.find(k);
    return it == opts.end() ? std::string(def_v) : it->second;
  };
  auto flag_on = [&](const char* k) -> bool {
    auto it = opts.find(k);
    return it != opts.end() && it->second != "0";
  };

  const std::optional<std::string> cli_mode =
      opts.find("mode") != opts.end() ? std::optional<std::string>(opts.at("mode")) : std::nullopt;
  const std::string mode_str = kern::resolve_mode_string(cli_mode, "default");
  const kern::ModePreset preset = kern::parse_mode_preset(mode_str, "--mode");
  const bool has_opt_in = opts.find("opt-in") != opts.end();
  const bool has_disable = opts.find("disable") != opts.end();
  kern::validate_selection_csv(get_opt("opt-in", ""), has_opt_in, get_opt("disable", ""), has_disable);

  std::map<std::string, std::string> track_opts;
  if (const auto it_to = opts.find("track-opt"); it_to != opts.end() && !cli::trim_ascii(it_to->second).empty()) {
    cli::parse_track_opts(it_to->second, track_opts);
  }

  kern::Selection s;
  s.mode = preset.mode;
  s.fast_preset = preset.fast_preset;
  s.lossless_preset = preset.lossless_alias;
  s.verify = flag_on("verify");
  s.require_batch_invariance =
      flag_on("reproducible") || flag_on("check-invariance") || flag_on("check") ||
      cli::track_opts_s3_repro(track_opts, get_opt("track-off", ""));

  if (has_opt_in) s.opt_in = kern::split_selection_csv(get_opt("opt-in", ""), "--opt-in");
  if (has_disable) {
    s.disable = kern::split_selection_csv(get_opt("disable", ""), "--disable");
  } else {
    s.disable = {(s.mode == kern::Mode::Default || preset.lossless_alias) ? "none" : "*/dense2"};
  }
  if (s.mode != kern::Mode::Default && !preset.lossless_alias && !s.has_disable("*/dense2", false)) {
    if (s.disable.size() == 1 && s.disable[0] == "none") s.disable[0] = "*/dense2";
    else s.disable.push_back("*/dense2");
  }
  if (flag_on("no-relax")) {
    if (s.has_opt_in("relax") && !s.has_disable("relax")) {
      fail("--no-relax cannot be combined with --relax / --relax-prose / --opt-in relax");
    }
    if (!s.has_disable("relax", false)) {
      if (s.disable.size() == 1 && s.disable[0] == "none") s.disable[0] = "relax";
      else s.disable.push_back("relax");
    }
  }
  // Apply individual CLI/env overrides BEFORE the fast bundle so `--pf-far-topk 0`, `--no-relax`,
  // `--disable pf_far` etc. selectively override individual items of `--mode fast`.
  apply_cli_selection_overrides(opts, s);
  kern::apply_mode_preset(s, preset);
  kern::validate_selection_options(s);
  return s;
}

inline void resolve_serve_relax_defaults(const std::map<std::string, std::string>& opts,
                                         const kern::Selection& sel,
                                         float& out_relax_r,
                                         float& out_relax_prose,
                                         bool* out_relax_domain = nullptr) {
  auto has_key = [&](const char* k) -> bool { return opts.find(k) != opts.end(); };
  auto get_opt = [&](const char* k, const char* def_v) -> std::string {
    auto it = opts.find(k);
    return it == opts.end() ? std::string(def_v) : it->second;
  };

  const std::optional<std::string> cli_mode =
      has_key("mode") ? std::optional<std::string>(opts.at("mode")) : std::nullopt;
  const std::string mode = kern::resolve_mode_string(cli_mode, "default");
  const bool exact_or_repro = (sel.mode != kern::Mode::Default) || sel.require_batch_invariance;
  const bool dis_relax = sel.has_disable("relax");
  const bool opt_in_relax = sel.has_opt_in("relax") && !dis_relax;
  const bool no_relax_flag = get_opt("no-relax", "0") != "0";
  const char* env_dr = std::getenv("VX_DEFAULT_RELAX");
  const bool env_dr_set = (env_dr != nullptr && *env_dr != '\0');
  const bool env_dr_on = env_dr_set && std::strtod(env_dr, nullptr) > 0.0;
  const bool env_dr_off = env_dr_set && std::strtod(env_dr, nullptr) <= 0.0;

  const bool relax_is_auto = has_key("relax") && get_opt("relax", "") == "auto";
  const double explicit_relax_val =
      relax_is_auto ? 0.30 : (has_key("relax") ? cli::parse_strict_double(get_opt("relax", "0"), "--relax") : 0.0);
  const double explicit_relax_prose_val =
      has_key("relax-prose") ? cli::parse_strict_double(get_opt("relax-prose", "-1"), "--relax-prose") : -1.0;
  const bool explicit_relax = has_key("relax") && (relax_is_auto || explicit_relax_val > 0.0);
  const bool explicit_relax_prose = has_key("relax-prose") && explicit_relax_prose_val > 0.0;

  if (no_relax_flag && (explicit_relax || explicit_relax_prose || (opt_in_relax && !sel.fast_preset))) {
    fail("--no-relax cannot be combined with --relax / --relax-prose / --opt-in relax");
  }
  if (explicit_relax || explicit_relax_prose || (opt_in_relax && !sel.fast_preset)) {
    if (exact_or_repro) {
      fail("relaxed acceptance (--relax / --opt-in relax) is lossy and cannot be used in {} mode",
           (mode != "default" && mode != "fast") ? mode : "reproducible");
    }
  }
  if (dis_relax && (explicit_relax || explicit_relax_prose)) {
    fail("--disable relax cannot be combined with --relax / --relax-prose");
  }

  // Quality-first default (v0.4.0+): `--mode default` keeps greedy speculative verification strictly lossless
  // (`relax=0.0`) unless the user opts into `--mode fast`, `--relax auto`, explicit `--relax`, or `VX_DEFAULT_RELAX=1`.
  const bool want_default_relax = sel.fast_preset || env_dr_on;
  const bool dflt_on = !exact_or_repro && !dis_relax && !no_relax_flag && !env_dr_off && want_default_relax;
  const double rr = has_key("relax") ? explicit_relax_val : (dflt_on ? 0.30 : 0.0);
  if (rr < 0.0 || rr > 1.0) fail("--relax {}: expected a value in [0, 1]", rr);
  if (has_key("relax") && !relax_is_auto && !opt_in_relax && rr > 0.0 && static_cast<float>(rr) < 0.30f) {
    fail("--relax below 0.30 requires --opt-in relax");
  }
  out_relax_r = static_cast<float>(rr);

  const double rp = has_key("relax-prose") ? explicit_relax_prose_val : ((rr > 0.0 && !env_dr_off) ? 0.10 : -1.0);
  if (has_key("relax-prose") && (rp < -1.0 || rp > 1.0)) {
    fail("--relax-prose {}: expected a value in [-1, 1]", rp);
  }
  if (has_key("relax-prose") && !opt_in_relax && rp > 0.0 && static_cast<float>(rp) < 0.10f) {
    fail("--relax-prose below 0.10 requires --opt-in relax");
  }
  out_relax_prose = static_cast<float>(rp);
  if (out_relax_domain) {
    // 5-domain adaptive relaxed acceptance activates on `--mode fast` / `--relax auto` / `VX_DEFAULT_RELAX=1`;
    // explicit numeric `--relax <val>` preserves legacy 2-tier (base/prose) behavior for backwards compatibility.
    *out_relax_domain = (rr > 0.0 || rp > 0.0) && (relax_is_auto || (!has_key("relax") && dflt_on));
  }
}

}  // namespace vx::serve
