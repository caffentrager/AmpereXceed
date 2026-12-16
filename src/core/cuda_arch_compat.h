#pragma once
// Pure C++20 CUDA architecture compatibility matcher shared by host VRAM planning (prefill/host_plan.h)
// and runtime GPU probe (probe/probe_cuda.cu).
// Follows NVIDIA CUDA binary (cubin) and PTX compatibility rules:
//   - Regular SASS (sm_N / N-real): compatible with same major version and minor >= arch_minor.
//   - Architecture-accelerated ('a' suffix, e.g. 90a / 100a / 120a): exact CC match only.
//   - Family-specific ('f' suffix, e.g. 100f / 120f): same major version and minor >= arch_minor (both SASS and PTX).
//   - Regular virtual PTX (compute_N / N-virtual): forward-compatible with any CC >= arch_num (including higher major).
//   - Bare arch token (e.g. "86"): CMake compiles both SASS and PTX.

#include <cstddef>
#include <string_view>

namespace vx::core {

inline bool cuda_arch_token_supports(std::string_view tok, int cc_major, int cc_minor, int min_arch = 0) {
  if (cc_major <= 0 || cc_minor < 0 || cc_minor > 9) return false;
  const int cc = cc_major * 10 + cc_minor;
  if (cc < min_arch) return false;
  if (tok == "all" || tok == "all-major" || tok == "native") return true;

  std::string_view s = tok;
  bool prefix_real = false;
  bool prefix_virtual = false;
  if (s.starts_with("sm_")) {
    prefix_real = true;
    s.remove_prefix(3);
  } else if (s.starts_with("compute_")) {
    prefix_virtual = true;
    s.remove_prefix(8);
  }

  int arch_num = 0;
  size_t digits = 0;
  while (digits < s.size() && s[digits] >= '0' && s[digits] <= '9') {
    if (digits >= 4) return false;
    arch_num = arch_num * 10 + (s[digits] - '0');
    ++digits;
  }
  if (digits == 0 || arch_num < min_arch) return false;

  std::string_view tail = s.substr(digits);
  bool arch_specific = false;    // 'a' suffix: exact CC only
  bool family_specific = false;  // 'f' suffix: same major, minor >= arch_minor
  if (!tail.empty()) {
    if (tail[0] == 'a') {
      arch_specific = true;
      tail.remove_prefix(1);
    } else if (tail[0] == 'f') {
      family_specific = true;
      tail.remove_prefix(1);
    }
  }

  bool is_real = true;
  bool is_virtual = true;
  if (tail == "-real") {
    if (prefix_virtual) return false;
    is_real = true;
    is_virtual = false;
  } else if (tail == "-virtual") {
    if (prefix_real) return false;
    is_real = false;
    is_virtual = true;
  } else if (tail.empty()) {
    if (prefix_real) {
      is_real = true;
      is_virtual = false;
    } else if (prefix_virtual) {
      is_real = false;
      is_virtual = true;
    }
  } else {
    return false;
  }

  const bool same_major = (arch_num / 10) == cc_major;
  if (is_real) {
    if (arch_specific ? (cc == arch_num) : (same_major && cc >= arch_num)) return true;
  }
  if (is_virtual) {
    if (arch_specific) {
      if (cc == arch_num) return true;
    } else if (family_specific) {
      if (same_major && cc >= arch_num) return true;
    } else {
      if (cc >= arch_num) return true;
    }
  }
  return false;
}

inline bool cuda_arch_list_supports(int cc_major, int cc_minor, int min_arch, const char* csv,
                                    bool empty_means_supported = false) {
  if (cc_major <= 0 || cc_minor < 0 || cc_minor > 9) return false;
  const int cc = cc_major * 10 + cc_minor;
  if (cc < min_arch) return false;
  if (csv == nullptr || *csv == '\0') return empty_means_supported;

  bool parsed_any = false;
  const char* p = csv;
  while (*p) {
    while (*p == ',' || *p == ';' || *p == ' ' || *p == '\t') ++p;
    if (!*p) break;
    const char* tok_start = p;
    while (*p && *p != ',' && *p != ';' && *p != ' ' && *p != '\t') ++p;
    const std::string_view tok(tok_start, static_cast<size_t>(p - tok_start));
    if (tok == "all" || tok == "all-major" || tok == "native") return true;
    std::string_view s = tok;
    if (s.starts_with("sm_")) s.remove_prefix(3);
    else if (s.starts_with("compute_")) s.remove_prefix(8);
    if (!s.empty() && s[0] >= '0' && s[0] <= '9') parsed_any = true;
    if (cuda_arch_token_supports(tok, cc_major, cc_minor, min_arch)) return true;
  }
  return !parsed_any && empty_means_supported;
}

}  // namespace vx::core
