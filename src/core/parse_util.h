#pragma once
// Shared strict CLI argument parsing utilities used across vx, vx-serve, and vx-spec.
#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <map>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

#include "core/error.h"
#include "platform/platform.h"

namespace vx::cli {

inline std::string_view trim_ascii(std::string_view sv) {
  size_t b = 0;
  size_t e = sv.size();
  while (b < e && std::isspace(static_cast<unsigned char>(sv[b]))) ++b;
  while (e > b && std::isspace(static_cast<unsigned char>(sv[e - 1]))) --e;
  return sv.substr(b, e - b);
}

// Normalizes a case-insensitive boolean flag token ("1"/"true"/"on" -> "1", "0"/"false"/"off" -> "0").
inline std::optional<std::string> norm_bool01(std::string_view sv) {
  std::string lv(sv);
  for (char& ch : lv) ch = static_cast<char>(std::tolower(static_cast<unsigned char>(ch)));
  if (lv == "1" || lv == "true" || lv == "on") return std::string("1");
  if (lv == "0" || lv == "false" || lv == "off") return std::string("0");
  return std::nullopt;
}

inline int parse_strict_int(std::string_view raw, std::string_view label) {
  const std::string s(trim_ascii(raw));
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

inline int64_t parse_strict_i64(std::string_view raw, std::string_view label) {
  const std::string s(trim_ascii(raw));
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

inline uint64_t parse_strict_u64(std::string_view raw, std::string_view label) {
  const std::string s(trim_ascii(raw));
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

inline double parse_strict_double(std::string_view raw, std::string_view label) {
  const std::string s(trim_ascii(raw));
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

// Parses '|'-separated `--track-opt NAME:key=value;...[|NAME2:...]` segments into `out`.
// Repeated segments for the same track name are concatenated with ';' while preserving a leading '+' env-merge prefix
// from the first segment and stripping any inner '+' prefix on subsequent segments.
inline void parse_track_opts(std::string_view raw, std::map<std::string, std::string>& out) {
  const std::string_view trimmed = trim_ascii(raw);
  if (trimmed.empty()) return;
  size_t pos = 0;
  while (pos <= trimmed.size()) {
    const size_t bar = trimmed.find('|', pos);
    const std::string_view seg =
        trim_ascii((bar == std::string_view::npos) ? trimmed.substr(pos) : trimmed.substr(pos, bar - pos));
    if (seg.empty()) fail("--track-opt {}: empty track segment", raw);
    const size_t colon = seg.find(':');
    if (colon == std::string_view::npos || colon == 0) {
      fail("--track-opt {}: expected NAME:key=value;...", seg);
    }
    const std::string name(trim_ascii(seg.substr(0, colon)));
    if (name.empty()) fail("--track-opt {}: expected NAME:key=value;...", seg);
    const std::string body(trim_ascii(seg.substr(colon + 1)));
    auto it = out.find(name);
    if (it == out.end() || it->second.empty()) {
      out[name] = body;
    } else if (!body.empty()) {
      const std::string_view app =
          (body[0] == '+') ? trim_ascii(std::string_view(body).substr(1)) : std::string_view(body);
      if (!app.empty()) {
        if (it->second != "+") it->second += ";";
        it->second.append(app.data(), app.size());
      }
    }
    if (bar == std::string_view::npos) break;
    pos = bar + 1;
  }
}

// Normalizes a comma-separated `--track-off` list: trims ASCII whitespace per token and drops empty items / "none".
inline std::vector<std::string> parse_track_off_csv(std::string_view raw) {
  std::vector<std::string> out;
  const std::string_view trimmed = trim_ascii(raw);
  if (trimmed.empty() || trimmed == "none") return out;
  size_t pos = 0;
  while (pos <= trimmed.size()) {
    const size_t comma = trimmed.find(',', pos);
    const std::string_view item =
        trim_ascii((comma == std::string_view::npos) ? trimmed.substr(pos) : trimmed.substr(pos, comma - pos));
    if (!item.empty() && item != "none") {
      out.emplace_back(item.data(), item.size());
    }
    if (comma == std::string_view::npos) break;
    pos = comma + 1;
  }
  return out;
}

// Parses ';'-separated `key=value` (or bare `key` -> `"1"`) tokens with ASCII trimming and last-key-wins precedence.
inline std::map<std::string, std::string> parse_semicolon_kv_map(std::string_view src) {
  std::map<std::string, std::string> m;
  size_t pos = 0;
  while (pos <= src.size()) {
    const size_t semi = src.find(';', pos);
    const std::string_view kv =
        trim_ascii((semi == std::string_view::npos) ? src.substr(pos) : src.substr(pos, semi - pos));
    if (!kv.empty()) {
      const size_t eq = kv.find('=');
      if (eq == std::string_view::npos) {
        m[std::string(kv)] = "1";
      } else {
        const std::string_view k = trim_ascii(kv.substr(0, eq));
        const std::string_view v = trim_ascii(kv.substr(eq + 1));
        if (!k.empty()) m[std::string(k)] = std::string(v);
      }
    }
    if (semi == std::string_view::npos) break;
    pos = semi + 1;
  }
  return m;
}

// Canonical S3 options resolver shared across CLI Selection builders, Engine::Impl, s3track, SpecEngine, and MultiEngine.
inline std::map<std::string, std::string> resolve_s3_opts_map(
    const std::map<std::string, std::string>& track_opts,
    std::optional<std::string_view> vx_s3_override = std::nullopt) {
  std::string env_s;
  if (vx_s3_override.has_value()) {
    env_s.assign(vx_s3_override->data(), vx_s3_override->size());
  } else if (const auto env_opt = platform::env_utf8("VX_S3")) {
    env_s = *env_opt;
  }
  std::string src;
  const auto it = track_opts.find("s3");
  if (it != track_opts.end()) {
    const std::string_view body = trim_ascii(it->second);
    if (!body.empty() && body[0] == '+') {
      src = (!env_s.empty() ? (env_s + ";") : std::string());
      src.append(body.data() + 1, body.size() - 1);
    } else {
      src.assign(body.data(), body.size());
    }
  } else if (!env_s.empty()) {
    src = env_s;
  }
  if (src.empty()) return {};
  return parse_semicolon_kv_map(src);
}

inline bool s3_opts_flag_on(const std::map<std::string, std::string>& s3_opts, std::string_view key) {
  const auto it = s3_opts.find(std::string(key));
  if (it == s3_opts.end()) return false;
  std::string lv(trim_ascii(it->second));
  for (char& ch : lv) ch = static_cast<char>(std::tolower(static_cast<unsigned char>(ch)));
  return !lv.empty() && lv != "0" && lv != "false" && lv != "off" && lv != "no";
}

inline bool s3_opts_is_off(const std::map<std::string, std::string>& s3_opts) {
  return s3_opts_flag_on(s3_opts, "off");
}

inline bool s3_opts_is_builtin_moe(const std::map<std::string, std::string>& s3_opts) {
  return s3_opts_flag_on(s3_opts, "builtin_moe");
}

// Evaluates whether S3 reproducibility (`repro=1`) is effectively active, matching `Engine::Impl` and `s3track` 1:1.
inline bool track_opts_s3_repro(const std::map<std::string, std::string>& track_opts,
                                std::string_view track_off_csv = "",
                                std::optional<std::string_view> vx_s3_override = std::nullopt) {
  const auto off_vec = parse_track_off_csv(track_off_csv);
  if (std::find(off_vec.begin(), off_vec.end(), "s3") != off_vec.end()) return false;
  const auto s3_opts = resolve_s3_opts_map(track_opts, vx_s3_override);
  if (s3_opts_is_off(s3_opts)) return false;
  const auto r = s3_opts.find("repro");
  return r != s3_opts.end() && r->second == "1";
}

}  // namespace vx::cli
