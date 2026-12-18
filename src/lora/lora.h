#pragma once
// Runtime GGUF LoRA Adapter Loader & Host Reference (`--lora <adapter.gguf>[:scale]`).
// Loads llama.cpp-format GGUF LoRA files (`adapter.lora.alpha` + `*.lora_a` / `*.lora_b` pairs)
// supporting F32, F16, BF16, and any GGML quantized format via `quant::dequant_row`.
// Multiple adapters can be stacked and dynamically scaled/toggled at runtime via `POST /v1/lora`.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <format>
#include <map>
#include <string>
#include <string_view>
#include <unordered_map>
#include <utility>
#include <vector>

#include "core/error.h"
#include "core/ggml_types.h"
#include "gguf/gguf.h"
#include "quant/dequant.h"

namespace vx::lora {

struct LoraSpec {
  std::string path;
  float scale = 1.0f;
};

// Parses "<path.gguf>" or "<path.gguf>:<scale>" safely on Windows (preserving drive letters like C:\...).
inline LoraSpec parse_lora_spec(std::string_view raw) {
  LoraSpec sp;
  if (raw.empty()) fail("lora: empty adapter specification");
  const size_t colon = raw.rfind(':');
  // Avoid splitting on Windows drive prefix ("C:\...") or when suffix isn't a valid finite number.
  if (colon != std::string_view::npos && colon > 1) {
    const std::string tail(raw.substr(colon + 1));
    char* end = nullptr;
    const float sc = std::strtof(tail.c_str(), &end);
    if (end && end != tail.c_str() && *end == '\0' && std::isfinite(sc) && sc >= -16.0f && sc <= 16.0f) {
      sp.path = std::string(raw.substr(0, colon));
      sp.scale = sc;
      return sp;
    }
  }
  sp.path = std::string(raw);
  sp.scale = 1.0f;
  return sp;
}

inline std::string normalize_base_tensor(std::string_view name) {
  constexpr std::string_view kWeight = ".weight";
  if (name.size() > kWeight.size() && name.substr(name.size() - kWeight.size()) == kWeight) {
    return std::string(name.substr(0, name.size() - kWeight.size()));
  }
  return std::string(name);
}

struct LoraPair {
  std::string base_tensor;  // normalized without trailing ".weight", e.g. "blk.0.attn_q"
  int adapter_idx = 0;
  int rank = 0;
  int in_dim = 0;
  int out_dim = 0;
  float alpha_scale = 1.0f;  // alpha / rank
  std::vector<float> a;      // [rank, in_dim] row-major
  std::vector<float> b;      // [out_dim, rank] row-major
};

struct AdapterInfo {
  std::string name;
  std::string path;
  float scale = 1.0f;
  float alpha = 0.0f;
  int n_pairs = 0;
  uint64_t content_hash = 0;
};

class LoraSet {
 public:
  void clear() {
    adapters_.clear();
    pairs_.clear();
    by_tensor_.clear();
  }

  bool empty() const { return pairs_.empty(); }
  const std::vector<AdapterInfo>& adapters() const { return adapters_; }
  const std::vector<LoraPair>& pairs() const { return pairs_; }

  // Find all LoRA pair indices matching a GGUF base tensor name (with or without ".weight").
  std::vector<int> find_pairs(std::string_view tensor_name) const {
    const auto it = by_tensor_.find(normalize_base_tensor(tensor_name));
    return it == by_tensor_.end() ? std::vector<int>{} : it->second;
  }

  // Programmatic injection (for host unit tests without needing a GGUF file on disk).
  int add_adapter_synthetic(std::string name, float scale, float alpha) {
    const int idx = static_cast<int>(adapters_.size());
    adapters_.push_back(AdapterInfo{std::move(name), {}, scale, alpha, 0});
    return idx;
  }

  void add_pair_synthetic(LoraPair pair) {
    if (pair.adapter_idx < 0 || pair.adapter_idx >= static_cast<int>(adapters_.size()))
      fail("lora: invalid adapter index {}", pair.adapter_idx);
    if (pair.rank <= 0 || pair.in_dim <= 0 || pair.out_dim <= 0)
      fail("lora: invalid LoRA dimensions ({}x{} r={})", pair.out_dim, pair.in_dim, pair.rank);
    if (pair.a.size() != static_cast<size_t>(pair.rank) * static_cast<size_t>(pair.in_dim) ||
        pair.b.size() != static_cast<size_t>(pair.out_dim) * static_cast<size_t>(pair.rank))
      fail("lora: synthetic A/B buffer size mismatch");
    pair.base_tensor = normalize_base_tensor(pair.base_tensor);
    const int pidx = static_cast<int>(pairs_.size());
    by_tensor_[pair.base_tensor].push_back(pidx);
    auto& ad = adapters_[static_cast<size_t>(pair.adapter_idx)];
    ++ad.n_pairs;
    hash_pair_into(ad.content_hash, pair);
    pairs_.push_back(std::move(pair));
  }

  // Load a standard llama.cpp GGUF LoRA adapter file (`--lora path.gguf[:scale]`).
  int load(const LoraSpec& spec) {
    const std::u8string u8(reinterpret_cast<const char8_t*>(spec.path.data()), spec.path.size());
    const std::filesystem::path fs_path(u8);
    const auto mf = gguf::ModelFiles::open(fs_path);
    float alpha = 0.0f;
    if (const auto* av = mf.kv("adapter.lora.alpha")) {
      try {
        alpha = static_cast<float>(av->as_float());
      } catch (...) {
        alpha = 0.0f;
      }
    }
    const int adapter_idx = static_cast<int>(adapters_.size());
    const std::string raw_name = fs_path.stem().string();
    const std::string ad_name = raw_name.empty() ? std::format("lora_{}", adapter_idx) : raw_name;

    // Discover all *.lora_a and *.lora_b tensors across shards.
    struct Ref {
      const gguf::TensorInfo* ti = nullptr;
      const uint8_t* data = nullptr;
    };
    std::map<std::string, Ref> map_a, map_b;
    constexpr std::string_view kSfxA = ".lora_a";
    constexpr std::string_view kSfxB = ".lora_b";
    for (const auto& sh : mf.shards()) {
      for (const auto& t : sh.tensors) {
        const std::string_view nm(t.name);
        if (nm.size() > kSfxA.size() && nm.substr(nm.size() - kSfxA.size()) == kSfxA) {
          const std::string base = normalize_base_tensor(nm.substr(0, nm.size() - kSfxA.size()));
          if (map_a.contains(base)) {
            fail("lora: adapter '{}' has duplicate .lora_a tensor for '{}'", ad_name, base);
          }
          map_a[base] = {&t, mf.tensor_data(t)};
        } else if (nm.size() > kSfxB.size() && nm.substr(nm.size() - kSfxB.size()) == kSfxB) {
          const std::string base = normalize_base_tensor(nm.substr(0, nm.size() - kSfxB.size()));
          if (map_b.contains(base)) {
            fail("lora: adapter '{}' has duplicate .lora_b tensor for '{}'", ad_name, base);
          }
          map_b[base] = {&t, mf.tensor_data(t)};
        }
      }
    }
    for (const auto& [base, ra] : map_a) {
      if (!map_b.contains(base)) {
        fail("lora: adapter '{}' has unmatched .lora_a tensor '{}' without .lora_b", ad_name, ra.ti->name);
      }
    }
    for (const auto& [base, rb] : map_b) {
      if (!map_a.contains(base)) {
        fail("lora: adapter '{}' has unmatched .lora_b tensor '{}' without .lora_a", ad_name, rb.ti->name);
      }
    }
    if (map_a.empty()) {
      fail("lora: adapter '{}' contains no valid .lora_a/.lora_b tensor pairs", ad_name);
    }

    auto dequant_matrix = [](const gguf::TensorInfo& ti, const uint8_t* ptr, int cols, int rows) -> std::vector<float> {
      if (!quant::dequant_supported(ti.type))
        fail("lora: unsupported tensor type {} for {}", ti.type, ti.name);
      const auto rb_opt = ggml_tensor_bytes(ti.type, static_cast<uint64_t>(cols));
      if (!rb_opt || *rb_opt == 0) fail("lora: invalid row bytes for {}", ti.name);
      const size_t rb = static_cast<size_t>(*rb_opt);
      std::vector<float> out(static_cast<size_t>(rows) * static_cast<size_t>(cols));
      for (int r = 0; r < rows; ++r) {
        quant::dequant_row(ti.type, ptr + static_cast<size_t>(r) * rb,
                           out.data() + static_cast<size_t>(r) * static_cast<size_t>(cols), cols);
      }
      return out;
    };

    AdapterInfo ad{ad_name, spec.path, spec.scale, alpha, 0, 0};
    std::vector<LoraPair> loaded_pairs;
    loaded_pairs.reserve(map_a.size());
    for (const auto& [base, ra] : map_a) {
      const auto& rb = map_b.at(base);
      const auto& ta = *ra.ti;
      const auto& tb = *rb.ti;
      if (ta.shape.size() != 2 || tb.shape.size() != 2) {
        fail("lora: adapter '{}' tensor '{}' requires 2D .lora_a/.lora_b tensors (got {}D and {}D)",
             ad_name, base, ta.shape.size(), tb.shape.size());
      }
      // GGUF convention: lora_a has shape = [in_dim, rank] (rows = rank, cols = in_dim);
      //                  lora_b has shape = [rank, out_dim] (rows = out_dim, cols = rank).
      const int in_dim = static_cast<int>(ta.shape[0]);
      const int rank_a = static_cast<int>(ta.shape[1]);
      const int rank_b = static_cast<int>(tb.shape[0]);
      const int out_dim = static_cast<int>(tb.shape[1]);
      if (rank_a <= 0 || rank_a != rank_b || in_dim <= 0 || out_dim <= 0)
        fail("lora: rank/shape mismatch for {} (A=[{},{}], B=[{},{}])", base, in_dim, rank_a, rank_b, out_dim);
      LoraPair pair;
      pair.base_tensor = base;
      pair.adapter_idx = adapter_idx;
      pair.rank = rank_a;
      pair.in_dim = in_dim;
      pair.out_dim = out_dim;
      pair.alpha_scale = (alpha > 0.0f) ? (alpha / static_cast<float>(rank_a)) : 1.0f;
      pair.a = dequant_matrix(ta, ra.data, in_dim, rank_a);
      pair.b = dequant_matrix(tb, rb.data, rank_b, out_dim);
      ++ad.n_pairs;
      hash_pair_into(ad.content_hash, pair);
      loaded_pairs.push_back(std::move(pair));
    }
    adapters_.push_back(std::move(ad));
    for (auto& pair : loaded_pairs) {
      const int pidx = static_cast<int>(pairs_.size());
      by_tensor_[pair.base_tensor].push_back(pidx);
      pairs_.push_back(std::move(pair));
    }
    return adapter_idx;
  }

  bool set_scale(int idx, float scale) {
    if (idx < 0 || idx >= static_cast<int>(adapters_.size()) || !std::isfinite(scale)) return false;
    adapters_[static_cast<size_t>(idx)].scale = scale;
    return true;
  }

  bool set_scale_by_name(std::string_view name, float scale) {
    if (!std::isfinite(scale)) return false;
    for (auto& ad : adapters_) {
      if (ad.name == name || ad.path == name) {
        ad.scale = scale;
        return true;
      }
    }
    return false;
  }

  // Exact host reference: y[r, o] += sum_p (adapter_scale * alpha_scale * (B_p @ (A_p @ x[r])))
  void apply_host(std::string_view tensor_name, const float* x, int ldx, float* y, int ldy, int R) const {
    const auto pids = find_pairs(tensor_name);
    if (pids.empty() || !x || !y || R <= 0) return;
    std::vector<float> tmp;
    for (int pid : pids) {
      const auto& p = pairs_[static_cast<size_t>(pid)];
      const float sc = adapters_[static_cast<size_t>(p.adapter_idx)].scale * p.alpha_scale;
      if (sc == 0.0f) continue;
      tmp.assign(static_cast<size_t>(p.rank), 0.0f);
      for (int r = 0; r < R; ++r) {
        const float* xr = x + static_cast<size_t>(r) * static_cast<size_t>(ldx);
        float* yr = y + static_cast<size_t>(r) * static_cast<size_t>(ldy);
        for (int k = 0; k < p.rank; ++k) {
          const float* ak = p.a.data() + static_cast<size_t>(k) * static_cast<size_t>(p.in_dim);
          double s = 0.0;
          for (int i = 0; i < p.in_dim; ++i) s += static_cast<double>(ak[i]) * static_cast<double>(xr[i]);
          tmp[static_cast<size_t>(k)] = static_cast<float>(s);
        }
        for (int o = 0; o < p.out_dim; ++o) {
          const float* bo = p.b.data() + static_cast<size_t>(o) * static_cast<size_t>(p.rank);
          double s = 0.0;
          for (int k = 0; k < p.rank; ++k) s += static_cast<double>(bo[k]) * static_cast<double>(tmp[static_cast<size_t>(k)]);
          yr[o] += static_cast<float>(static_cast<double>(sc) * s);
        }
      }
    }
  }

 private:
  static void mix_fnv64(uint64_t& h, const void* ptr, size_t n) {
    if (h == 0) h = 14695981039346656037ULL;
    const auto* b = static_cast<const uint8_t*>(ptr);
    for (size_t i = 0; i < n; ++i) {
      h ^= static_cast<uint64_t>(b[i]);
      h *= 1099511628211ULL;
    }
  }

  static void hash_pair_into(uint64_t& h, const LoraPair& p) {
    if (h == 0) h = 14695981039346656037ULL;
    const uint64_t name_len = static_cast<uint64_t>(p.base_tensor.size());
    mix_fnv64(h, &name_len, sizeof(name_len));
    mix_fnv64(h, p.base_tensor.data(), p.base_tensor.size());
    const int32_t dims[3] = {p.rank, p.in_dim, p.out_dim};
    mix_fnv64(h, dims, sizeof(dims));
    uint32_t alpha_bits = 0;
    std::memcpy(&alpha_bits, &p.alpha_scale, sizeof(alpha_bits));
    mix_fnv64(h, &alpha_bits, sizeof(alpha_bits));
    mix_fnv64(h, p.a.data(), p.a.size() * sizeof(float));
    mix_fnv64(h, p.b.data(), p.b.size() * sizeof(float));
    if (h == 0) h = 1ULL;
  }

  std::vector<AdapterInfo> adapters_;
  std::vector<LoraPair> pairs_;
  std::unordered_map<std::string, std::vector<int>> by_tensor_;
};

}  // namespace vx::lora
