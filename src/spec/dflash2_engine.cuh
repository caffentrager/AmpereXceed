#pragma once
// Complete, exact, self-contained CUDA implementation of DFlash2DraftModel
// matching `z-lab/dflash/dflash/model.py` (Qwen3DFlashAttention + GroupedDynamicCausalConv + CandidateSelector)
// + target GGUF `token_embd.weight` (IQ4_XS) & `output.weight` (Q6_K, full 248K or compact 64K).
// Uses dynamic `dlopen("libcublas.so.12")` for V100 FP16 Tensor Core GEMMs (zero extra link deps)
// and optional Q8_0 weight quantization for half-bandwidth drafting.

#include "gpu/cublas_loader.h"
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#if defined(_WIN32)
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#else
#include <dlfcn.h>
#endif
#include <mma.h>

#include <algorithm>
#include <array>
#include <cerrno>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <map>
#include <nlohmann/json.hpp>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "core/ggml_types.h"
#include "gpu/arch_policy.cuh"
#include "platform/platform.h"
#include "quant/dequant.h"
#include "spec/dmtp_policy.h"

namespace vx::spec::dflash2 {

struct D2Config {
  int layers = 5;
  int H = 2560;
  int inter = 7680;
  int q_heads = 32;
  int kv_heads = 8;
  int head_dim = 128;
  int conv_group_size = 16;
  int sel_rank = 256;
  int mask_tok = 248077;
  int vocab = 248320;
  int window = 2048;
  int block_size = 16;
  bool has_block_size = false;
  float eps = 1e-6f;
  float rope_theta = 10000.0f;
  std::array<int, 5> tap_layers = {5, 15, 25, 35, 45};
  bool tap_attn_mix = false;
  bool has_tap_attn_mix = false;
  bool loaded_from_file = false;
};

inline bool parse_d2_config_json(const std::string& model_dir, D2Config& out) {
  std::string cfg_path = model_dir;
  const auto ends_with = [](const std::string& s, const char* suf) {
    const size_t n = std::strlen(suf);
    return s.size() >= n && s.compare(s.size() - n, n, suf) == 0;
  };
  if (ends_with(cfg_path, ".safetensors")) {
    const auto sl = cfg_path.find_last_of("/\\");
    cfg_path = (sl == std::string::npos) ? "config.json" : (cfg_path.substr(0, sl) + "/config.json");
  } else {
    cfg_path += "/config.json";
  }
  std::ifstream f(vx::platform::utf8_path(cfg_path));
  if (!f) return false;
  std::string s((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
  if (s.empty()) return false;

  // Exact decimal-integer check shared with host planner (`dmtp_policy.h`).
  auto is_exact_decimal_int_token = [](const std::string& raw) -> bool {
    return vx::spec::dflash2::is_exact_decimal_int_token(raw);
  };

  // Single-pass nlohmann::json SAX collector:
  // - Preserves full RFC 8259 parsing, document-order tie-breaking, and duplicate-key conflict detection
  // - Applies scope priority: top-level (prio 0) > dflash_config/draft_config (prio 1) > other nested objects like text_config (prio 2)
  // - Skips JSON null values so outer null cleanly falls through to inner scopes without clobbering earlier non-null values
  struct ConfigSax final : nlohmann::json_sax<nlohmann::json> {
    enum class Kind { Int, Uint, Float, Bool, Str, Array, Object };
    struct Hit {
      int prio = 99;
      std::string key;
      Kind kind = Kind::Object;
      int64_t iv = 0;
      uint64_t uv = 0;
      double fv = 0.0;
      bool bv = false;
      std::string str;  // string value OR raw float token
      std::vector<int64_t> int_arr;
      bool int_arr_ok = false;
    };
    std::vector<Hit> field_hits;
    std::vector<Hit> tap_hits;
    std::string err_msg;
    bool saw_root = false;
    bool root_is_object = false;

    int depth = 0;
    int cfg_depth = -1;
    int arr_depth = 0;
    std::string cur_key;
    bool active_field = false;
    bool active_tap = false;
    int active_prio = 99;

    // Active target_layer_ids array capture
    bool cap_arr = false;
    int cap_arr_depth = 0;
    Hit pending_arr;

    static bool is_tap_key(const std::string& k) {
      return k == "tap_mode" || k == "target_tap_mode" || k == "attn_mix";
    }
    static bool is_cfg_key(const std::string& k) {
      return k == "num_hidden_layers" || k == "hidden_size" || k == "intermediate_size" ||
             k == "num_attention_heads" || k == "num_key_value_heads" || k == "head_dim" ||
             k == "vocab_size" || k == "sliding_window" || k == "rms_norm_eps" ||
             k == "rope_theta" || k == "block_size" || k == "conv_group_size" ||
             k == "selector_rank" || k == "mask_token_id" || k == "target_layer_ids";
    }
    void push_hit(Hit h) {
      if (active_tap) tap_hits.push_back(std::move(h));
      else if (active_field) field_hits.push_back(std::move(h));
      active_tap = false;
      active_field = false;
      cur_key.clear();
    }
    void fail_arr_elem() {
      if (cap_arr) pending_arr.int_arr_ok = false;
    }

    bool null() override {
      if (!saw_root) saw_root = true;
      if (cap_arr) fail_arr_elem();
      active_tap = false;
      active_field = false;
      cur_key.clear();
      return true;
    }
    bool boolean(bool v) override {
      if (!saw_root) saw_root = true;
      if (cap_arr) {
        fail_arr_elem();
      } else if ((active_tap || active_field) && arr_depth == 0) {
        Hit h;
        h.prio = active_prio;
        h.key = cur_key;
        h.kind = Kind::Bool;
        h.bv = v;
        push_hit(std::move(h));
      }
      cur_key.clear();
      return true;
    }
    bool number_integer(number_integer_t v) override {
      if (!saw_root) saw_root = true;
      if (cap_arr && arr_depth == cap_arr_depth) {
        if (pending_arr.int_arr.size() < 64) pending_arr.int_arr.push_back(static_cast<int64_t>(v));
        else pending_arr.int_arr_ok = false;
      } else if (cap_arr) {
        fail_arr_elem();
      } else if ((active_tap || active_field) && arr_depth == 0) {
        Hit h;
        h.prio = active_prio;
        h.key = cur_key;
        h.kind = Kind::Int;
        h.iv = static_cast<int64_t>(v);
        push_hit(std::move(h));
      }
      cur_key.clear();
      return true;
    }
    bool number_unsigned(number_unsigned_t v) override {
      if (!saw_root) saw_root = true;
      if (cap_arr && arr_depth == cap_arr_depth) {
        if (v > static_cast<uint64_t>(std::numeric_limits<int64_t>::max())) {
          pending_arr.int_arr_ok = false;
        } else if (pending_arr.int_arr.size() < 64) {
          pending_arr.int_arr.push_back(static_cast<int64_t>(v));
        } else {
          pending_arr.int_arr_ok = false;
        }
      } else if (cap_arr) {
        fail_arr_elem();
      } else if ((active_tap || active_field) && arr_depth == 0) {
        Hit h;
        h.prio = active_prio;
        h.key = cur_key;
        h.kind = Kind::Uint;
        h.uv = static_cast<uint64_t>(v);
        push_hit(std::move(h));
      }
      cur_key.clear();
      return true;
    }
    bool number_float(number_float_t v, const string_t& raw) override {
      if (!saw_root) saw_root = true;
      if (cap_arr) {
        fail_arr_elem();
      } else if ((active_tap || active_field) && arr_depth == 0) {
        Hit h;
        h.prio = active_prio;
        h.key = cur_key;
        h.kind = Kind::Float;
        h.fv = static_cast<double>(v);
        h.str = raw;
        push_hit(std::move(h));
      }
      cur_key.clear();
      return true;
    }
    bool string(string_t& v) override {
      if (!saw_root) saw_root = true;
      if (cap_arr) {
        fail_arr_elem();
      } else if ((active_tap || active_field) && arr_depth == 0) {
        Hit h;
        h.prio = active_prio;
        h.key = cur_key;
        h.kind = Kind::Str;
        h.str = v;
        push_hit(std::move(h));
      }
      cur_key.clear();
      return true;
    }
    bool binary(binary_t&) override {
      if (!saw_root) saw_root = true;
      if (cap_arr) fail_arr_elem();
      else if ((active_tap || active_field) && arr_depth == 0) {
        Hit h;
        h.prio = active_prio;
        h.key = cur_key;
        h.kind = Kind::Object;
        push_hit(std::move(h));
      }
      cur_key.clear();
      return true;
    }
    bool start_object(std::size_t) override {
      if (!saw_root) {
        saw_root = true;
        root_is_object = true;
      }
      if (cap_arr) {
        fail_arr_elem();
      } else if ((active_tap || active_field) && arr_depth == 0) {
        Hit h;
        h.prio = active_prio;
        h.key = cur_key;
        h.kind = Kind::Object;
        push_hit(std::move(h));
      }
      ++depth;
      if (depth == 2 && arr_depth == 0 && (cur_key == "dflash_config" || cur_key == "draft_config")) cfg_depth = 2;
      cur_key.clear();
      return true;
    }
    bool end_object() override {
      if (depth == cfg_depth) cfg_depth = -1;
      if (depth > 0) --depth;
      return true;
    }
    bool start_array(std::size_t) override {
      if (!saw_root) saw_root = true;
      ++arr_depth;
      if (cap_arr) {
        fail_arr_elem();
      } else if (active_field && arr_depth == 1 && cur_key == "target_layer_ids") {
        cap_arr = true;
        cap_arr_depth = arr_depth;
        pending_arr = Hit{};
        pending_arr.prio = active_prio;
        pending_arr.key = cur_key;
        pending_arr.kind = Kind::Array;
        pending_arr.int_arr_ok = true;
        active_field = false;
      } else if ((active_tap || active_field) && arr_depth == 1) {
        Hit h;
        h.prio = active_prio;
        h.key = cur_key;
        h.kind = Kind::Array;
        push_hit(std::move(h));
      }
      cur_key.clear();
      return true;
    }
    bool end_array() override {
      if (cap_arr && arr_depth == cap_arr_depth) {
        field_hits.push_back(std::move(pending_arr));
        pending_arr = Hit{};
        cap_arr = false;
      }
      if (arr_depth > 0) --arr_depth;
      return true;
    }
    bool key(string_t& k) override {
      cur_key = k;
      active_tap = false;
      active_field = false;
      if (arr_depth == 0 && !cap_arr) {
        const int prio = (depth == 1) ? 0 : ((depth == 2 && cfg_depth == 2) ? 1 : 2);
        if (is_tap_key(k) && prio <= 1) {
          active_tap = true;
          active_prio = prio;
        } else if (is_cfg_key(k)) {
          active_field = true;
          active_prio = prio;
        }
      }
      return true;
    }
    bool parse_error(std::size_t, const std::string&, const nlohmann::detail::exception& ex) override {
      err_msg = ex.what();
      return false;
    }
  };

  ConfigSax sax;
  if (!nlohmann::json::sax_parse(s, &sax)) {
    throw std::runtime_error("dflash2: malformed JSON in " + cfg_path +
                             (sax.err_msg.empty() ? "" : (": " + sax.err_msg)));
  }
  if (!sax.root_is_object) {
    throw std::runtime_error("dflash2: root of " + cfg_path + " must be a JSON object");
  }

  auto find_first_best = [&](const char* key) -> const ConfigSax::Hit* {
    const ConfigSax::Hit* best = nullptr;
    for (const auto& h : sax.field_hits) {
      if (h.key != key) continue;
      if (!best || h.prio < best->prio) best = &h;
    }
    return best;
  };

  auto find_int = [&](const char* key, int& out_i, int lo, int hi) -> bool {
    const auto* h = find_first_best(key);
    if (!h) return false;
    bool ok = false;
    if (h->kind == ConfigSax::Kind::Int) {
      if (h->iv >= lo && h->iv <= hi) {
        out_i = static_cast<int>(h->iv);
        ok = true;
      }
    } else if (h->kind == ConfigSax::Kind::Uint) {
      if (lo < 0 ? (h->uv <= static_cast<uint64_t>(hi))
                 : (h->uv >= static_cast<uint64_t>(lo) && h->uv <= static_cast<uint64_t>(hi))) {
        out_i = static_cast<int>(h->uv);
        ok = true;
      }
    } else if (h->kind == ConfigSax::Kind::Float) {
      if (is_exact_decimal_int_token(h->str) && std::isfinite(h->fv) && std::trunc(h->fv) == h->fv &&
          h->fv >= static_cast<double>(lo) && h->fv <= static_cast<double>(hi)) {
        out_i = static_cast<int>(static_cast<int64_t>(h->fv));
        ok = true;
      }
    }
    if (!ok) {
      throw std::runtime_error(std::string("dflash2: invalid integer field '") + key + "' in " + cfg_path +
                               " (expected integer in [" + std::to_string(lo) + ", " + std::to_string(hi) + "])");
    }
    return true;
  };

  auto find_pos_float = [&](const char* key, float& out_f, double lo) {
    const auto* h = find_first_best(key);
    if (!h) return;
    double raw = 0.0;
    if (h->kind == ConfigSax::Kind::Int) raw = static_cast<double>(h->iv);
    else if (h->kind == ConfigSax::Kind::Uint) raw = static_cast<double>(h->uv);
    else if (h->kind == ConfigSax::Kind::Float) raw = h->fv;
    else {
      throw std::runtime_error(std::string("dflash2: invalid float field '") + key + "' in " + cfg_path);
    }
    const double max_f = static_cast<double>(std::numeric_limits<float>::max());
    if (!std::isfinite(raw) || raw < lo || raw > max_f) {
      throw std::runtime_error(std::string("dflash2: invalid float field '") + key + "' in " + cfg_path);
    }
    const float fv = static_cast<float>(raw);
    if (!std::isfinite(fv) || fv <= 0.0f) {
      throw std::runtime_error(std::string("dflash2: float overflow in field '") + key + "' in " + cfg_path);
    }
    out_f = fv;
  };

  (void)find_int("num_hidden_layers", out.layers, 1, 16);
  (void)find_int("hidden_size", out.H, 256, 65536);
  (void)find_int("intermediate_size", out.inter, 256, 262144);
  (void)find_int("num_attention_heads", out.q_heads, 1, 256);
  (void)find_int("num_key_value_heads", out.kv_heads, 1, 256);
  (void)find_int("head_dim", out.head_dim, 32, 1024);
  (void)find_int("vocab_size", out.vocab, 1024, 262144);
  (void)find_int("sliding_window", out.window, 64, 1048576);
  find_pos_float("rms_norm_eps", out.eps, 1e-12);
  find_pos_float("rope_theta", out.rope_theta, 100.0);
  if (find_int("block_size", out.block_size, 2, 16)) out.has_block_size = true;
  (void)find_int("conv_group_size", out.conv_group_size, 1, 1024);
  if (find_int("selector_rank", out.sel_rank, 1, 256)) {
    if ((out.sel_rank % 16) != 0) {
      throw std::runtime_error("dflash2: selector_rank must be a multiple of 16 in " + cfg_path);
    }
  }
  (void)find_int("mask_token_id", out.mask_tok, 0, 262143);
  if (out.mask_tok < 0 || out.mask_tok >= out.vocab) {
    throw std::runtime_error("dflash2: mask_token_id " + std::to_string(out.mask_tok) +
                             " out of range for vocab_size " + std::to_string(out.vocab) + " in " + cfg_path);
  }

  bool has_tids = false;
  if (const auto* tv = find_first_best("target_layer_ids")) {
    if (tv->kind != ConfigSax::Kind::Array) {
      throw std::runtime_error("dflash2: target_layer_ids must be a JSON array in " + cfg_path);
    }
    if (!tv->int_arr_ok) {
      throw std::runtime_error("dflash2: invalid integer in target_layer_ids in " + cfg_path);
    }
    if (tv->int_arr.size() != 5) {
      throw std::runtime_error("dflash2: target_layer_ids must have exactly 5 entries in " + cfg_path);
    }
    for (size_t i = 0; i < 5; ++i) {
      const int64_t lv = tv->int_arr[i];
      if (lv < 0 || lv >= std::numeric_limits<int>::max()) {
        throw std::runtime_error("dflash2: invalid integer in target_layer_ids in " + cfg_path);
      }
      out.tap_layers[i] = static_cast<int>(lv);
    }
    has_tids = true;
  }

  if (!sax.tap_hits.empty()) {
    int min_prio = sax.tap_hits[0].prio;
    for (const auto& h : sax.tap_hits) min_prio = std::min(min_prio, h.prio);
    bool have_win = false;
    bool win_val = false;
    std::string win_field;
    for (const auto& h : sax.tap_hits) {
      if (h.prio != min_prio) continue;
      bool cand_val = false;
      if (h.key == "attn_mix") {
        if (h.kind != ConfigSax::Kind::Bool) {
          throw std::runtime_error("dflash2: invalid boolean field 'attn_mix' in " + cfg_path);
        }
        cand_val = h.bv;
      } else {
        if (h.kind != ConfigSax::Kind::Str) {
          throw std::runtime_error("dflash2: invalid string field '" + h.key + "' in " + cfg_path);
        }
        if (h.str == "attn_mix" || h.str == "mixed") {
          cand_val = true;
        } else if (h.str == "hc4_mean" || h.str == "hc4" || h.str == "post_layer") {
          cand_val = false;
        } else {
          throw std::runtime_error("dflash2: unsupported " + h.key + " '" + h.str + "' in " + cfg_path);
        }
      }
      if (!have_win) {
        have_win = true;
        win_val = cand_val;
        win_field = h.key;
      } else if (cand_val != win_val) {
        throw std::runtime_error("dflash2: conflicting tap mode fields '" + win_field +
                                 "' and '" + h.key + "' in " + cfg_path);
      }
    }
    out.has_tap_attn_mix = true;
    out.tap_attn_mix = win_val;
  } else {
    out.has_tap_attn_mix = false;
    out.tap_attn_mix = (out.H == 2048);
  }
  if (!has_tids && out.H == 2048) {
    // Qwen4-35B-A3B (40 layers, H=2048) DMTP-v3 default tap anchors before +1 attn_mix offset -> {20,24,28,32,36}.
    out.tap_layers = {19, 23, 27, 31, 35};
  }
  out.loaded_from_file = true;
  return true;
}

#define D2_CK(call)                                                                                     \
  do {                                                                                                  \
    cudaError_t _e = (call);                                                                            \
    if (_e != cudaSuccess) {                                                                            \
      std::fprintf(stderr, "dflash2 CUDA error %s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(_e)); \
      throw std::runtime_error(std::string("dflash2 CUDA error: ") + cudaGetErrorString(_e));           \
    }                                                                                                   \
  } while (0)

// ---- Dynamic cuBLAS loader (no static link dependency) ---------------------------------------------------------------
struct CublasApi {
  using Handle = void*;
  using Status = int;
  static constexpr int OP_N = 0;
  static constexpr int OP_T = 1;
  static constexpr int R_16F = 2;
  static constexpr int R_32F = 0;
  static constexpr int COMPUTE_32F = 68;        // CUBLAS_COMPUTE_32F
  static constexpr int GEMM_DEFAULT = -1;       // CUBLAS_GEMM_DEFAULT
  static constexpr int GEMM_DEFAULT_TC = 99;    // CUBLAS_GEMM_DEFAULT_TENSOR_OP
  static constexpr int MATH_TC = 1;             // CUBLAS_TENSOR_OP_MATH

  void* lib = nullptr;
  Status (*create_fn)(Handle*) = nullptr;
  Status (*destroy_fn)(Handle) = nullptr;
  Status (*set_stream_fn)(Handle, cudaStream_t) = nullptr;
  Status (*set_math_fn)(Handle, int) = nullptr;
  Status (*gemm_ex_fn)(Handle, int, int, int, int, int, const void*,
                       const void*, int, int, const void*, int, int,
                       const void*, void*, int, int, int, int) = nullptr;

  bool loaded() const noexcept { return lib != nullptr && gemm_ex_fn != nullptr; }

  bool try_load() noexcept {
    if (loaded()) return true;
    try {
      lib = vx::gpu::dlopen_cublas(reinterpret_cast<const void*>(&cudaGetDevice));
    } catch (...) {
      return false;
    }
    if (!lib) return false;
    auto sym = [&](const char* name) -> void* { return vx::gpu::dlsym_cublas(lib, name); };
    create_fn = reinterpret_cast<decltype(create_fn)>(sym("cublasCreate_v2"));
    destroy_fn = reinterpret_cast<decltype(destroy_fn)>(sym("cublasDestroy_v2"));
    set_stream_fn = reinterpret_cast<decltype(set_stream_fn)>(sym("cublasSetStream_v2"));
    set_math_fn = reinterpret_cast<decltype(set_math_fn)>(sym("cublasSetMathMode"));
    gemm_ex_fn = reinterpret_cast<decltype(gemm_ex_fn)>(sym("cublasGemmEx"));
    if (!create_fn || !destroy_fn || !set_stream_fn || !gemm_ex_fn) {
      unload();
      return false;
    }
    return true;
  }

  void load() {
    if (!try_load()) {
#if defined(_WIN32)
      throw std::runtime_error("dflash2: failed to load cublas64_13.dll / cublas64_12.dll (set VX_CUBLAS_LIB=/path/to/cublas64_12.dll)");
#else
      const char* err = dlerror();
      throw std::runtime_error(std::string("dflash2: failed to dlopen libcublas.so.12/13 (set VX_CUBLAS_LIB=/path/to/libcublas.so.12 or add its directory to LD_LIBRARY_PATH): ") + (err ? err : "not found"));
#endif
    }
  }
  void unload() noexcept {
    if (lib) {
      vx::gpu::dlclose_cublas(lib);
      lib = nullptr;
    }
    create_fn = nullptr;
    destroy_fn = nullptr;
    set_stream_fn = nullptr;
    set_math_fn = nullptr;
    gemm_ex_fn = nullptr;
  }
  ~CublasApi() { unload(); }
};

// ---- Minimal JSON + Safetensors header parser ------------------------------------------------------------------------
struct StTensorMeta {
  std::string dtype;
  std::vector<int64_t> shape;
  uint64_t off_begin = 0;
  uint64_t off_end = 0;
};

struct SafetensorsFile {
  std::string path;
  uint64_t data_base = 0;
  uint64_t file_size = 0;
  std::map<std::string, StTensorMeta> tensors;

  static void skip_ws(const std::string& s, size_t& i) {
    while (i < s.size() && (s[i] == ' ' || s[i] == '\t' || s[i] == '\r' || s[i] == '\n')) ++i;
  }
  static std::string parse_str(const std::string& s, size_t& i) {
    skip_ws(s, i);
    if (i >= s.size() || s[i] != '"') throw std::runtime_error("safetensors JSON expected '\"'");
    ++i;
    std::string out;
    while (i < s.size() && s[i] != '"') {
      if (s[i] == '\\' && i + 1 < s.size()) { ++i; out.push_back(s[i++]); }
      else out.push_back(s[i++]);
    }
    if (i >= s.size()) throw std::runtime_error("safetensors JSON unterminated string");
    ++i;
    return out;
  }
  static uint64_t parse_u64(const std::string& s, size_t& i) {
    skip_ws(s, i);
    uint64_t v = 0;
    bool any = false;
    while (i < s.size() && s[i] >= '0' && s[i] <= '9') {
      const uint64_t d = static_cast<uint64_t>(s[i] - '0');
      if (v > (UINT64_MAX - d) / 10ULL) throw std::runtime_error("safetensors JSON integer overflow");
      v = v * 10ULL + d;
      ++i; any = true;
    }
    if (!any) throw std::runtime_error("safetensors JSON expected integer");
    return v;
  }
  static void skip_value(const std::string& s, size_t& i, int depth = 0) {
    if (depth > 64) throw std::runtime_error("safetensors JSON nesting too deep");
    skip_ws(s, i);
    if (i >= s.size()) throw std::runtime_error("safetensors JSON unexpected EOF");
    if (s[i] == '"') { parse_str(s, i); return; }
    if (s[i] == '{') {
      ++i;
      while (i < s.size()) {
        skip_ws(s, i);
        if (i >= s.size()) throw std::runtime_error("safetensors JSON unterminated object");
        if (s[i] == '}') { ++i; return; }
        parse_str(s, i);
        skip_ws(s, i);
        if (i >= s.size() || s[i] != ':') throw std::runtime_error("safetensors JSON expected ':'");
        ++i;
        skip_value(s, i, depth + 1);
        skip_ws(s, i);
        if (i < s.size() && s[i] == ',') ++i;
      }
      throw std::runtime_error("safetensors JSON unterminated object");
    }
    if (s[i] == '[') {
      ++i;
      while (i < s.size()) {
        skip_ws(s, i);
        if (i >= s.size()) throw std::runtime_error("safetensors JSON unterminated array");
        if (s[i] == ']') { ++i; return; }
        skip_value(s, i, depth + 1);
        skip_ws(s, i);
        if (i < s.size() && s[i] == ',') ++i;
      }
      throw std::runtime_error("safetensors JSON unterminated array");
    }
    const size_t start = i;
    while (i < s.size() && s[i] != ',' && s[i] != '}' && s[i] != ']' && s[i] != ' ' && s[i] != '\n' && s[i] != '\r' && s[i] != '\t') ++i;
    if (i == start) throw std::runtime_error("safetensors JSON invalid token");
  }

  void open(const std::string& file_path) {
    path = file_path;
    std::ifstream f(vx::platform::utf8_path(path), std::ios::binary);
    if (!f) throw std::runtime_error("dflash2: cannot open safetensors " + path);
    f.seekg(0, std::ios::end);
    const std::streamoff end_pos = f.tellg();
    if (end_pos < 8) throw std::runtime_error("dflash2: truncated safetensors file " + path);
    file_size = static_cast<uint64_t>(end_pos);
    f.seekg(0, std::ios::beg);
    uint64_t hlen = 0;
    f.read(reinterpret_cast<char*>(&hlen), 8);
    if (!f || hlen == 0 || hlen > (64ull << 20) || hlen > file_size - 8)
      throw std::runtime_error("dflash2: invalid safetensors header len");
    std::string hdr(static_cast<size_t>(hlen), '\0');
    f.read(hdr.data(), static_cast<std::streamsize>(hlen));
    if (!f) throw std::runtime_error("dflash2: truncated safetensors header");
    data_base = 8 + hlen;
    const uint64_t data_len = file_size - data_base;

    size_t i = 0;
    skip_ws(hdr, i);
    if (i >= hdr.size() || hdr[i] != '{') throw std::runtime_error("dflash2: expected JSON object");
    ++i;
    while (i < hdr.size()) {
      skip_ws(hdr, i);
      if (i >= hdr.size()) throw std::runtime_error("dflash2: unterminated safetensors header object");
      if (hdr[i] == '}') break;
      std::string name = parse_str(hdr, i);
      skip_ws(hdr, i);
      if (i >= hdr.size() || hdr[i] != ':') throw std::runtime_error("dflash2: expected ':'");
      ++i;
      if (name == "__metadata__") {
        skip_value(hdr, i);
      } else {
        skip_ws(hdr, i);
        if (i >= hdr.size() || hdr[i] != '{') throw std::runtime_error("dflash2: expected tensor object");
        ++i;
        StTensorMeta m;
        while (i < hdr.size()) {
          skip_ws(hdr, i);
          if (i >= hdr.size()) throw std::runtime_error("dflash2: unterminated tensor object");
          if (hdr[i] == '}') { ++i; break; }
          std::string k = parse_str(hdr, i);
          skip_ws(hdr, i);
          if (i >= hdr.size() || hdr[i] != ':') throw std::runtime_error("dflash2: expected ':'");
          ++i;
          if (k == "dtype") {
            m.dtype = parse_str(hdr, i);
          } else if (k == "shape") {
            skip_ws(hdr, i);
            if (i >= hdr.size() || hdr[i] != '[') throw std::runtime_error("dflash2: expected '['");
            ++i;
            while (i < hdr.size()) {
              skip_ws(hdr, i);
              if (i >= hdr.size()) throw std::runtime_error("dflash2: unterminated shape array");
              if (hdr[i] == ']') { ++i; break; }
              m.shape.push_back(static_cast<int64_t>(parse_u64(hdr, i)));
              skip_ws(hdr, i);
              if (i < hdr.size() && hdr[i] == ',') ++i;
            }
          } else if (k == "data_offsets") {
            skip_ws(hdr, i);
            if (i >= hdr.size() || hdr[i] != '[') throw std::runtime_error("dflash2: expected '['");
            ++i;
            m.off_begin = parse_u64(hdr, i);
            skip_ws(hdr, i);
            if (i < hdr.size() && hdr[i] == ',') ++i;
            m.off_end = parse_u64(hdr, i);
            skip_ws(hdr, i);
            if (i >= hdr.size() || hdr[i] != ']') throw std::runtime_error("dflash2: expected ']'");
            ++i;
          } else {
            skip_value(hdr, i);
          }
          skip_ws(hdr, i);
          if (i < hdr.size() && hdr[i] == ',') ++i;
        }
        if (m.off_end < m.off_begin || m.off_end > data_len)
          throw std::runtime_error("dflash2: invalid data_offsets for " + name);
        tensors[name] = std::move(m);
      }
      skip_ws(hdr, i);
      if (i < hdr.size() && hdr[i] == ',') ++i;
    }
  }

  const StTensorMeta& meta(const std::string& name) const {
    auto it = tensors.find(name);
    if (it == tensors.end()) throw std::runtime_error("dflash2: missing safetensors key " + name);
    return it->second;
  }

  void read_raw(const std::string& name, std::vector<uint8_t>& buf, uint64_t expected_bytes = 0) const {
    const auto& m = meta(name);
    if (m.off_end < m.off_begin) throw std::runtime_error("dflash2: inverted data_offsets for " + name);
    const uint64_t len64 = m.off_end - m.off_begin;
    if (expected_bytes > 0 && len64 != expected_bytes)
      throw std::runtime_error("dflash2: tensor byte size mismatch for " + name);
    if (data_base > file_size || m.off_begin > (file_size - data_base) || len64 > (file_size - data_base - m.off_begin))
      throw std::runtime_error("dflash2: tensor offsets exceed file size for " + name);
    if (len64 > (16ull << 30) || m.off_begin > (UINT64_MAX - data_base))
      throw std::runtime_error("dflash2: oversized tensor " + name);
    std::ifstream f(vx::platform::utf8_path(path), std::ios::binary);
    if (!f) throw std::runtime_error("dflash2: cannot reopen safetensors " + path);
    f.seekg(0, std::ios::end);
    const std::streamoff live_end = f.tellg();
    if (live_end < 0 || static_cast<uint64_t>(live_end) < data_base + m.off_end)
      throw std::runtime_error("dflash2: truncated safetensors file for " + name);
    const size_t n = static_cast<size_t>(len64);
    buf.resize(n);
    f.seekg(static_cast<std::streamoff>(data_base + m.off_begin), std::ios::beg);
    f.read(reinterpret_cast<char*>(buf.data()), static_cast<std::streamsize>(n));
    if (!f || static_cast<size_t>(f.gcount()) != n) throw std::runtime_error("dflash2: short read for " + name);
  }
};

// ---- Verified GGUF tensor descriptor for `token_embd` and `output` ---------------------------------------------------
struct GgufTensorLoc {
  std::filesystem::path file_path;
  int32_t ggml_type = -1;
  uint64_t data_offset = 0;  // absolute byte offset in shard file
  uint64_t nbytes = 0;       // verified byte span from gguf::ModelFiles
  std::vector<uint64_t> dims;
  const uint8_t* mapped_ptr = nullptr;  // optional already-mapped tensor payload pointer
};

inline bool find_gguf_tensors(const std::filesystem::path& gguf_path,
                              const std::vector<std::string>& wanted,
                              std::map<std::string, GgufTensorLoc>& out) {
  std::ifstream f(gguf_path, std::ios::binary);
  if (!f) return false;
  char magic[4] = {};
  uint32_t ver = 0;
  uint64_t nt = 0, nkv = 0;
  f.read(magic, 4);
  if (!f || std::memcmp(magic, "GGUF", 4) != 0) return false;
  f.read(reinterpret_cast<char*>(&ver), 4);
  f.read(reinterpret_cast<char*>(&nt), 8);
  f.read(reinterpret_cast<char*>(&nkv), 8);
  if (!f || nt > (1ull << 24) || nkv > (1ull << 20)) return false;

  auto r_u32 = [&] {
    uint32_t v = 0;
    if (!f.read(reinterpret_cast<char*>(&v), 4)) throw std::runtime_error("dflash2: truncated gguf");
    return v;
  };
  auto r_u64 = [&] {
    uint64_t v = 0;
    if (!f.read(reinterpret_cast<char*>(&v), 8)) throw std::runtime_error("dflash2: truncated gguf");
    return v;
  };
  auto r_str = [&] {
    uint64_t n = r_u64();
    if (n > (64ull << 20)) throw std::runtime_error("dflash2: gguf string too large");
    std::string s(static_cast<size_t>(n), '\0');
    if (n && !f.read(s.data(), static_cast<std::streamsize>(n))) throw std::runtime_error("dflash2: truncated gguf string");
    return s;
  };
  uint64_t alignment = 32;
  auto skip_val = [&](auto& self, uint32_t vt, bool capture_align, int depth = 0) -> void {
    if (depth > 16) throw std::runtime_error("dflash2: gguf kv nesting too deep");
    switch (vt) {
      case 0: case 1: case 7: f.seekg(1, std::ios::cur); if (!f) throw std::runtime_error("dflash2: truncated gguf"); break;
      case 2: case 3: f.seekg(2, std::ios::cur); if (!f) throw std::runtime_error("dflash2: truncated gguf"); break;
      case 4: case 5: case 6: {
        uint32_t v = r_u32();
        if (capture_align && vt == 4 && v > 0) alignment = v;
        break;
      }
      case 10: case 11: case 12: {
        uint64_t v = r_u64();
        if (capture_align && vt == 10 && v > 0) alignment = v;
        break;
      }
      case 8: (void)r_str(); break;
      case 9: {
        uint32_t et = r_u32();
        uint64_t cnt = r_u64();
        if (cnt > (1ull << 26)) throw std::runtime_error("dflash2: gguf array too large");
        for (uint64_t c = 0; c < cnt; ++c) self(self, et, false, depth + 1);
        break;
      }
      default: throw std::runtime_error("dflash2: unknown gguf kv type");
    }
  };
  for (uint64_t k = 0; k < nkv; ++k) {
    std::string key = r_str();
    uint32_t vt = r_u32();
    skip_val(skip_val, vt, key == "general.alignment");
  }
  struct RawInfo { std::string name; std::vector<uint64_t> dims; int32_t tt; uint64_t off; };
  std::vector<RawInfo> found;
  for (uint64_t t = 0; t < nt; ++t) {
    std::string name = r_str();
    uint32_t nd = r_u32();
    if (nd > 8) throw std::runtime_error("dflash2: gguf tensor rank too large");
    std::vector<uint64_t> dims(nd);
    for (uint32_t d = 0; d < nd; ++d) dims[d] = r_u64();
    int32_t tt = static_cast<int32_t>(r_u32());
    uint64_t off = r_u64();
    for (const auto& w : wanted) {
      if (name == w) found.push_back({name, std::move(dims), tt, off});
    }
  }
  const auto raw_pos = f.tellg();
  if (raw_pos < 0) return false;
  const uint64_t pos = static_cast<uint64_t>(raw_pos);
  const uint64_t data_base = ((pos + alignment - 1) / alignment) * alignment;
  for (const auto& r : found) {
    out[r.name] = {gguf_path, r.tt, data_base + r.off, 0u, r.dims, nullptr};
  }
  return !found.empty();
}

// ---- CUDA Kernels ----------------------------------------------------------------------------------------------------
__device__ __constant__ int8_t d2_kvalues_iq4nl[16] = {
    -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113
};

inline float bf16_to_f32_host(uint16_t u) {
  uint32_t w = static_cast<uint32_t>(u) << 16;
  float f = 0.0f;
  std::memcpy(&f, &w, 4);
  return f;
}

inline __half f32_to_fp16_host(float f) {
  if (f > 65504.0f) f = 65504.0f;
  if (f < -65504.0f) f = -65504.0f;
  return __float2half_rn(f);
}

// Dequantize token_embd rows for `tokens[0..B-1]` (IQ4_XS type=23, 136 B per 256 elems)
__global__ void d2_embed_iq4xs_kernel(const uint8_t* __restrict__ emb_raw, int64_t row_bytes,
                                      const int32_t* __restrict__ tokens, int B, int H, int vocab,
                                      float* __restrict__ out_f32) {
  const int r = static_cast<int>(blockIdx.y);
  const int blk = static_cast<int>(blockIdx.x); // 256 elems per block
  const int ib = static_cast<int>(threadIdx.x); // 0..7 (8 sub-blocks of 32 elems)
  if (r >= B || blk * 256 >= H || ib >= 8) return;
  const int32_t raw_tok = tokens[r];
  const int32_t tok = (raw_tok >= 0 && raw_tok < vocab) ? raw_tok : 0;
  const uint8_t* b = emb_raw + static_cast<int64_t>(tok) * row_bytes + static_cast<int64_t>(blk) * 136;
  const uint32_t* p = reinterpret_cast<const uint32_t*>(b);
  const uint32_t w0 = __ldg(p), w1 = __ldg(p + 1);
  const uint16_t d16 = static_cast<uint16_t>(w0 & 0xffffu);
  const float d = __half2float(*reinterpret_cast<const __half*>(&d16));
  const uint32_t sh = w0 >> 16;
  const uint32_t sl = (w1 >> (8 * (ib / 2))) & 0xffu;
  const int ls = static_cast<int>(((sl >> (4 * (ib % 2))) & 0xfu) | (((sh >> (2 * ib)) & 3u) << 4));
  const float dl = d * static_cast<float>(ls - 32);
  const uint32_t* q = p + 2 + 4 * ib;
  float* dst = out_f32 + static_cast<int64_t>(r) * H + blk * 256 + ib * 32;
#pragma unroll
  for (int k = 0; k < 4; ++k) {
    const uint32_t v = __ldg(q + k);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const uint32_t qb = (v >> (8 * i)) & 0xffu;
      dst[4 * k + i] = dl * static_cast<float>(d2_kvalues_iq4nl[qb & 0xf]);
      dst[4 * k + i + 16] = dl * static_cast<float>(d2_kvalues_iq4nl[qb >> 4]);
    }
  }
}

// Dequantize token_embd rows for `tokens[0..B-1]` (Q8_0 type=8, 34 B per 32 elems)
__global__ void d2_embed_q8_0_kernel(const uint8_t* __restrict__ emb_raw, int64_t row_bytes,
                                     const int32_t* __restrict__ tokens, int B, int H, int vocab,
                                     float* __restrict__ out_f32) {
  const int r = static_cast<int>(blockIdx.y);
  const int blk = static_cast<int>(blockIdx.x);
  const int lane = static_cast<int>(threadIdx.x);
  if (r >= B || blk * 32 + lane >= H || lane >= 32) return;
  const int32_t raw_tok = tokens[r];
  const int32_t tok = (raw_tok >= 0 && raw_tok < vocab) ? raw_tok : 0;
  const uint8_t* b = emb_raw + static_cast<int64_t>(tok) * row_bytes + static_cast<int64_t>(blk) * 34;
  const uint16_t d16 = static_cast<uint16_t>(b[0]) | (static_cast<uint16_t>(b[1]) << 8);
  const float d = __half2float(*reinterpret_cast<const __half*>(&d16));
  const float q = static_cast<float>(static_cast<int8_t>(b[2 + lane]));
  out_f32[static_cast<int64_t>(r) * H + blk * 32 + lane] = d * q;
}

// RMSNorm: f32 -> (f32 + fp16)
__global__ void d2_rmsnorm_f32_kernel(const float* __restrict__ x, const float* __restrict__ w,
                                      int rows, int H, float eps,
                                      float* __restrict__ out_f32, __half* __restrict__ out_f16) {
  __shared__ float smem[32];
  const int r = static_cast<int>(blockIdx.x);
  if (r >= rows) return;
  const float* xr = x + static_cast<int64_t>(r) * H;
  float ss = 0.0f;
  for (int i = static_cast<int>(threadIdx.x); i < H; i += static_cast<int>(blockDim.x)) {
    const float v = xr[i];
    ss = fmaf(v, v, ss);
  }
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
  for (int off = 16; off > 0; off >>= 1) ss += __shfl_down_sync(0xffffffffu, ss, off);
  if (lane == 0) smem[warp] = ss;
  __syncthreads();
  float tot = 0.0f;
  if (warp == 0) {
    tot = (lane < static_cast<int>(blockDim.x >> 5)) ? smem[lane] : 0.0f;
    for (int off = 16; off > 0; off >>= 1) tot += __shfl_down_sync(0xffffffffu, tot, off);
    if (lane == 0) smem[0] = rsqrtf(tot / static_cast<float>(H) + eps);
  }
  __syncthreads();
  const float rr = smem[0];
  float* y32 = out_f32 ? (out_f32 + static_cast<int64_t>(r) * H) : nullptr;
  __half* y16 = out_f16 ? (out_f16 + static_cast<int64_t>(r) * H) : nullptr;
  for (int i = static_cast<int>(threadIdx.x); i < H; i += static_cast<int>(blockDim.x)) {
    const float v = xr[i] * rr * w[i];
    if (y32) y32[i] = v;
    if (y16) y16[i] = __float2half_rn(v);
  }
}

// GroupedDynamicCausalConv (kernel_size=2, group_size=16, groups=160, H=2560):
// dyn has shape [B, 2, 2, 160] (stage in {0,1}, offset in {0,1}, grp in 0..159)
// base has shape [2, 2, 2560] (stage in {0,1}, offset in {0,1}, ch in 0..2559)
// stage == 0: writes out_f16
// stage == 1: adds directly to residual_io (`residual_io[t, c] += out`)!
__global__ void d2_gdcc_kernel(const float* __restrict__ x, const float* __restrict__ dyn,
                               const float* __restrict__ base, int B, int H, int groups, int stage,
                               __half* __restrict__ out_f16, float* __restrict__ residual_io) {
  const int t = static_cast<int>(blockIdx.y);
  const int c = static_cast<int>(blockIdx.x) * static_cast<int>(blockDim.x) + static_cast<int>(threadIdx.x);
  if (t >= B || c >= H) return;
  const int g = c >> 4; // group_size = 16
  const float* dt = dyn + static_cast<int64_t>(t) * (4 * groups) + stage * (2 * groups);
  const float* bs = base + static_cast<int64_t>(stage) * (2 * H);
  const float k0 = bs[c] + dt[g];
  float acc = k0 * x[static_cast<int64_t>(t) * H + c];
  if (t > 0) {
    const float k1 = bs[H + c] + dt[groups + g];
    acc = fmaf(k1, x[static_cast<int64_t>(t - 1) * H + c], acc);
  }
  if (out_f16) out_f16[static_cast<int64_t>(t) * H + c] = __float2half_rn(acc);
  if (residual_io) residual_io[static_cast<int64_t>(t) * H + c] += acc;
}

// Device control block for zero-recapture CUDA-Graph draft_block replay
struct D2DraftCtrl {
  int32_t anchor;
  int32_t start_pos;
  int32_t ctx_len;
  int32_t t1_token; // -1 for vanilla DFlash2; >= 0 for DMTP Native-MTP T1 in slot 1
  int32_t guard_on; // 0 = off, 1 = mask banned tokens in top-k stage 1
};

// kMaxBatchReqs is defined in spec/dmtp_policy.h (= 16).
static constexpr int kMaxBatchRows = 128;

struct D2BatchCtrl {
  int32_t n_batch;
  int32_t B;
  int32_t slot[kMaxBatchReqs];
  int32_t anchor[kMaxBatchReqs];
  int32_t start_pos[kMaxBatchReqs];
  int32_t ctx_len[kMaxBatchReqs];
  int32_t t1_token[kMaxBatchReqs];
  int32_t guard_on[kMaxBatchReqs];
};

__global__ void d2_set_blk_tokens_kernel(const D2DraftCtrl* __restrict__ ctrl, int B, int32_t mask_tok,
                                         int32_t* __restrict__ out_toks) {
  const int i = static_cast<int>(threadIdx.x);
  if (i < B) {
    if (i == 0) out_toks[i] = ctrl->anchor;
    else if (i == 1 && ctrl->t1_token >= 0) out_toks[i] = ctrl->t1_token;
    else out_toks[i] = mask_tok;
  }
}

__global__ void d2_set_blk_tokens_batch_kernel(const D2BatchCtrl* __restrict__ ctrl, int32_t mask_tok,
                                               int32_t* __restrict__ out_toks) {
  const int b = static_cast<int>(blockIdx.x);
  const int i = static_cast<int>(threadIdx.x);
  const int B = ctrl->B;
  if (b >= ctrl->n_batch || i >= B) return;
  int32_t tok = mask_tok;
  if (i == 0) tok = ctrl->anchor[b];
  else if (i == 1 && ctrl->t1_token[b] >= 0) tok = ctrl->t1_token[b];
  out_toks[b * B + i] = tok;
}

__global__ void d2_dmtp_t1_norm_concat_batch_kernel(const float* __restrict__ hidden_all,
                                                    const float* __restrict__ mtp_hid_slots,
                                                    const float* __restrict__ norm1,
                                                    const float* __restrict__ norm2,
                                                    const D2BatchCtrl* __restrict__ ctrl,
                                                    int H, float eps,
                                                    __half* __restrict__ out_cat_f16) {
  __shared__ float smem[32];
  const int part = static_cast<int>(blockIdx.x); // 0 = E(T1), 1 = h_MTP
  const int b = static_cast<int>(blockIdx.y);
  if (part >= 2 || b >= ctrl->n_batch) return;
  const int B = ctrl->B;
  const int slot = ctrl->slot[b];
  const float* x = (part == 0) ? (hidden_all + static_cast<int64_t>(b * B + 1) * H)
                               : (mtp_hid_slots + static_cast<int64_t>(slot) * H);
  const float* w = (part == 0) ? norm1 : norm2;
  __half* dst = out_cat_f16 + static_cast<int64_t>(b * 2 + part) * H;
  float ss = 0.0f;
  for (int i = static_cast<int>(threadIdx.x); i < H; i += static_cast<int>(blockDim.x)) {
    const float v = x[i];
    ss = fmaf(v, v, ss);
  }
  const int lane = static_cast<int>(threadIdx.x) & 31;
  const int warp = static_cast<int>(threadIdx.x) >> 5;
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) ss += __shfl_down_sync(0xffffffffu, ss, off);
  if (lane == 0) smem[warp] = ss;
  __syncthreads();
  if (warp == 0) {
    const int nwarps = static_cast<int>(blockDim.x) >> 5;
    float s = (lane < nwarps) ? smem[lane] : 0.0f;
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) s += __shfl_down_sync(0xffffffffu, s, off);
    if (lane == 0) smem[0] = rsqrtf(s / static_cast<float>(H) + eps);
  }
  __syncthreads();
  const float inv = smem[0];
  for (int i = static_cast<int>(threadIdx.x); i < H; i += static_cast<int>(blockDim.x)) {
    dst[i] = __float2half_rn(x[i] * inv * w[i]);
  }
}

__global__ void d2_dmtp_t1_add_residual_batch_kernel(float* __restrict__ hidden_all,
                                                     const float* __restrict__ delta_all,
                                                     int n_batch, int B, int H) {
  const int b = static_cast<int>(blockIdx.y);
  const int i = static_cast<int>(blockIdx.x) * static_cast<int>(blockDim.x) + static_cast<int>(threadIdx.x);
  if (b < n_batch && i < H) {
    hidden_all[static_cast<int64_t>(b * B + 1) * H + i] += delta_all[static_cast<int64_t>(b) * H + i];
  }
}

__global__ void d2_gdcc_batch_kernel(const float* __restrict__ x, const float* __restrict__ dyn,
                                     const float* __restrict__ base, int total_rows, int B, int H, int groups, int stage,
                                     __half* __restrict__ out_f16, float* __restrict__ residual_io) {
  const int row = static_cast<int>(blockIdx.y);
  const int c = static_cast<int>(blockIdx.x) * static_cast<int>(blockDim.x) + static_cast<int>(threadIdx.x);
  if (row >= total_rows || c >= H) return;
  const int t_local = row % B;
  const int g = c >> 4;
  const float* dt = dyn + static_cast<int64_t>(row) * (4 * groups) + stage * (2 * groups);
  const float* bs = base + static_cast<int64_t>(stage) * (2 * H);
  const float k0 = bs[c] + dt[g];
  float acc = k0 * x[static_cast<int64_t>(row) * H + c];
  if (t_local > 0) {
    const float k1 = bs[H + c] + dt[groups + g];
    acc = fmaf(k1, x[static_cast<int64_t>(row - 1) * H + c], acc);
  }
  if (out_f16) out_f16[static_cast<int64_t>(row) * H + c] = __float2half_rn(acc);
  if (residual_io) residual_io[static_cast<int64_t>(row) * H + c] += acc;
}

__global__ void d2_qkv_prep_f16_batch_kernel(const __half* __restrict__ qkv_f16, int row_stride,
                                             const float* __restrict__ q_norm_w,
                                             const float* __restrict__ k_norm_w,
                                             const D2BatchCtrl* __restrict__ ctrl,
                                             int total_rows, int B, int q_heads, int kv_heads,
                                             float eps, float rope_log2_step,
                                             __half* __restrict__ q_out,
                                             __half* __restrict__ k_out,
                                             __half* __restrict__ v_out) {
  __shared__ float s_x[128];
  __shared__ float s_warp[4];
  const int h = static_cast<int>(blockIdx.x); // 0 .. q_heads + 2*kv_heads - 1
  const int row = static_cast<int>(blockIdx.y); // 0..total_rows-1
  const int tid = static_cast<int>(threadIdx.x); // 0..127
  const int total_h = q_heads + 2 * kv_heads;
  if (h >= total_h || row >= total_rows || tid >= 128) return;

  const int q_dim = q_heads * 128;
  const int kv_dim = kv_heads * 128;
  if (h >= q_heads + kv_heads) {
    const int hv = h - (q_heads + kv_heads);
    v_out[(static_cast<int64_t>(row) * kv_heads + hv) * 128 + tid] =
        qkv_f16[static_cast<int64_t>(row) * row_stride + q_dim + kv_dim + hv * 128 + tid];
    return;
  }

  const bool is_q = (h < q_heads);
  const int col_off = is_q ? (h * 128) : (q_dim + (h - q_heads) * 128);
  const float* norm_w = is_q ? q_norm_w : k_norm_w;
  const float v = __half2float(qkv_f16[static_cast<int64_t>(row) * row_stride + col_off + tid]);
  s_x[tid] = v;
  float ss = v * v;
  const int lane = tid & 31, warp = tid >> 5;
  for (int off = 16; off > 0; off >>= 1) ss += __shfl_down_sync(0xffffffffu, ss, off);
  if (lane == 0) s_warp[warp] = ss;
  __syncthreads();
  if (warp == 0) {
    float tot = (lane < 4) ? s_warp[lane] : 0.0f;
    for (int off = 2; off > 0; off >>= 1) tot += __shfl_down_sync(0xffffffffu, tot, off);
    if (lane == 0) s_warp[0] = rsqrtf(tot / 128.0f + eps);
  }
  __syncthreads();
  const float rr = s_warp[0];
  s_x[tid] = v * rr * norm_w[tid];
  __syncthreads();

  const int b = row / B;
  const int t_local = row - b * B;
  const int pos = ctrl->start_pos[b] + t_local;
  const int j = tid & 63;
  const float inv_freq = exp2f(static_cast<float>(-2 * j) * rope_log2_step);
  const float ang = static_cast<float>(pos) * inv_freq;
  float s, c;
  __sincosf(ang, &s, &c);
  const float x0 = s_x[j];
  const float x1 = s_x[j + 64];
  const float y = (tid < 64) ? (x0 * c - x1 * s) : (x1 * c + x0 * s);
  if (is_q) {
    q_out[(static_cast<int64_t>(row) * q_heads + h) * 128 + tid] = __float2half_rn(y);
  } else {
    k_out[(static_cast<int64_t>(row) * kv_heads + (h - q_heads)) * 128 + tid] = __float2half_rn(y);
  }
}

// Multi-slot Batched Sliding-Window GQA Attention (4 Q-heads per CTA; works for both 32Q/8KV and 16Q/2KV):
// Grid = dim3(B, q_heads / 4, n_batch) so all B tokens of (b, qgrp) share V100 L2 cache!
__global__ void d2_gqa_attn_batch_kernel(const __half* __restrict__ q_all,        // [n_batch * B, q_heads, 128]
                                         const __half* __restrict__ k_cache_pool, // [kv_slots, max_ctx, kv_heads, 128]
                                         const __half* __restrict__ v_cache_pool, // [kv_slots, max_ctx, kv_heads, 128]
                                         int64_t kv_slot_stride,
                                         const __half* __restrict__ k_noise,      // [n_batch * B, kv_heads, 128]
                                         const __half* __restrict__ v_noise,      // [n_batch * B, kv_heads, 128]
                                         const D2BatchCtrl* __restrict__ ctrl,
                                         int B, int q_heads, int kv_heads, int sliding_window,
                                         __half* __restrict__ out_all,
                                         int kv_ring_mask = 0) {          // [n_batch * B, q_heads, 128]
  __shared__ float s_q[4][128];
  __shared__ float s_m[8];
  __shared__ float s_l[8];
  __shared__ float s_o[8][128];

  const int t = static_cast<int>(blockIdx.x);    // 0..B-1
  const int qgrp = static_cast<int>(blockIdx.y); // 0..(q_heads/4)-1
  const int b = static_cast<int>(blockIdx.z);    // 0..n_batch-1
  const int tid = static_cast<int>(threadIdx.x); // 0..255
  const int lane = tid & 31;
  const int warp = tid >> 5;
  const int n_qgrp = q_heads >> 2;
  if (t >= B || qgrp >= n_qgrp || b >= ctrl->n_batch) return;

  const int gqa_ratio = q_heads / kv_heads;
  const int hq_base = qgrp * 4;
  const int hkv = hq_base / gqa_ratio;

  const int row = b * B + t;
  const int slot = ctrl->slot[b];
  const int ctx_len = ctrl->ctx_len[b];
  const int start_pos = ctrl->start_pos[b];
  const __half* k_cache = k_cache_pool + static_cast<int64_t>(slot) * kv_slot_stride;
  const __half* v_cache = v_cache_pool + static_cast<int64_t>(slot) * kv_slot_stride;
  const __half* k_noise_b = k_noise + static_cast<int64_t>(b * B) * kv_heads * 128;
  const __half* v_noise_b = v_noise + static_cast<int64_t>(b * B) * kv_heads * 128;

#pragma unroll
  for (int idx = tid; idx < 512; idx += 256) {
    const int g = idx >> 7;
    const int d = idx & 127;
    s_q[g][d] = __half2float(q_all[(static_cast<int64_t>(row) * q_heads + hq_base + g) * 128 + d]);
  }
  __syncthreads();

  const int q_pos = start_pos + t;
  const int k_lo = max(0, q_pos - (sliding_window - 1));
  const int k_ctx_hi = min(ctx_len, q_pos + sliding_window);
  const int n_ctx = max(0, k_ctx_hi - k_lo);
  const int total_k = n_ctx + B;

  const float scale = 0.08838834764831845f;
  const int c4 = lane * 4;
  float qv[4][4];
  float ov[4][4];
  float mi[4];
  float li[4];
#pragma unroll
  for (int g = 0; g < 4; ++g) {
    qv[g][0] = s_q[g][c4 + 0];
    qv[g][1] = s_q[g][c4 + 1];
    qv[g][2] = s_q[g][c4 + 2];
    qv[g][3] = s_q[g][c4 + 3];
    ov[g][0] = 0.f; ov[g][1] = 0.f; ov[g][2] = 0.f; ov[g][3] = 0.f;
    mi[g] = -1e30f;
    li[g] = 0.f;
  }

  for (int idx = warp; idx < total_k; idx += 8) {
    const __half* kp;
    const __half* vp;
    if (idx < n_ctx) {
      const int kpos = k_lo + idx;
      const int rpos = (kv_ring_mask > 0) ? (kpos & kv_ring_mask) : kpos;
      const int64_t off = (static_cast<int64_t>(rpos) * kv_heads + hkv) * 128;
      kp = k_cache + off;
      vp = v_cache + off;
    } else {
      const int u = idx - n_ctx;
      const int64_t off = (static_cast<int64_t>(u) * kv_heads + hkv) * 128;
      kp = k_noise_b + off;
      vp = v_noise_b + off;
    }
    const uint2 kpack = *reinterpret_cast<const uint2*>(kp + c4);
    const float2 kf0 = __half22float2(*reinterpret_cast<const __half2*>(&kpack.x));
    const float2 kf1 = __half22float2(*reinterpret_cast<const __half2*>(&kpack.y));
    const uint2 vpack = *reinterpret_cast<const uint2*>(vp + c4);
    const float2 vf0 = __half22float2(*reinterpret_cast<const __half2*>(&vpack.x));
    const float2 vf1 = __half22float2(*reinterpret_cast<const __half2*>(&vpack.y));

#pragma unroll
    for (int g = 0; g < 4; ++g) {
      float dot = qv[g][0] * kf0.x + qv[g][1] * kf0.y + qv[g][2] * kf1.x + qv[g][3] * kf1.y;
#pragma unroll
      for (int off = 16; off > 0; off >>= 1) dot += __shfl_xor_sync(0xffffffffu, dot, off);
      const float sc = dot * scale;
      const float m_new = fmaxf(mi[g], sc);
      const float a = (li[g] > 0.f) ? __expf(mi[g] - m_new) : 0.f;
      const float bv = __expf(sc - m_new);
      ov[g][0] = fmaf(ov[g][0], a, bv * vf0.x);
      ov[g][1] = fmaf(ov[g][1], a, bv * vf0.y);
      ov[g][2] = fmaf(ov[g][2], a, bv * vf1.x);
      ov[g][3] = fmaf(ov[g][3], a, bv * vf1.y);
      li[g] = li[g] * a + bv;
      mi[g] = m_new;
    }
  }

#pragma unroll
  for (int g = 0; g < 4; ++g) {
    if (lane == 0) {
      s_m[warp] = mi[g];
      s_l[warp] = li[g];
    }
    s_o[warp][c4 + 0] = ov[g][0];
    s_o[warp][c4 + 1] = ov[g][1];
    s_o[warp][c4 + 2] = ov[g][2];
    s_o[warp][c4 + 3] = ov[g][3];
    __syncthreads();

    if (tid < 128) {
      float m_all = s_m[0];
#pragma unroll
      for (int w = 1; w < 8; ++w) m_all = fmaxf(m_all, s_m[w]);
      float num = 0.f, den = 0.f;
#pragma unroll
      for (int w = 0; w < 8; ++w) {
        if (s_l[w] > 0.f) {
          const float fac = __expf(s_m[w] - m_all);
          num = fmaf(s_o[w][tid], fac, num);
          den = fmaf(s_l[w], fac, den);
        }
      }
      const float out_val = (den > 0.f) ? (num / den) : 0.f;
      out_all[(static_cast<int64_t>(row) * q_heads + hq_base + g) * 128 + tid] = __float2half_rn(out_val);
    }
    __syncthreads();
  }
}

// Gather DMTP scored rows [hid_start .. hid_start + M_per - 1] per request + final RMSNorm -> contiguous [n_batch * M_per, H] fp16
__global__ void d2_dmtp_gather_norm_batch_kernel(const float* __restrict__ hidden_all,
                                                 const float* __restrict__ w,
                                                 int n_batch, int B, int M_per, int hid_start, int H, float eps,
                                                 __half* __restrict__ out_f16) {
  __shared__ float smem[32];
  const int mg = static_cast<int>(blockIdx.x);
  if (mg >= n_batch * M_per) return;
  const int b = mg / M_per;
  const int ml = mg - b * M_per;
  const float* xr = hidden_all + static_cast<int64_t>(b * B + hid_start + ml) * H;
  float ss = 0.0f;
  for (int i = static_cast<int>(threadIdx.x); i < H; i += static_cast<int>(blockDim.x)) {
    const float v = xr[i];
    ss = fmaf(v, v, ss);
  }
  const int lane = static_cast<int>(threadIdx.x) & 31;
  const int warp = static_cast<int>(threadIdx.x) >> 5;
  for (int off = 16; off > 0; off >>= 1) ss += __shfl_down_sync(0xffffffffu, ss, off);
  if (lane == 0) smem[warp] = ss;
  __syncthreads();
  if (warp == 0) {
    float tot = (lane < static_cast<int>(blockDim.x >> 5)) ? smem[lane] : 0.0f;
    for (int off = 16; off > 0; off >>= 1) tot += __shfl_down_sync(0xffffffffu, tot, off);
    if (lane == 0) smem[0] = rsqrtf(tot / static_cast<float>(H) + eps);
  }
  __syncthreads();
  const float rr = smem[0];
  __half* y16 = out_f16 + static_cast<int64_t>(mg) * H;
  for (int i = static_cast<int>(threadIdx.x); i < H; i += static_cast<int>(blockDim.x)) {
    y16[i] = __float2half_rn(xr[i] * rr * w[i]);
  }
}

// DMTP T1 conditioner pre-projection: Block 0 = RMSNorm(E(T1), norm1) -> out[0..H-1],
// Block 1 = RMSNorm(h_MTP, norm2) -> out[H..2H-1] (matches reference T1Conditioner).
__global__ void d2_dmtp_t1_norm_concat_kernel(const float* __restrict__ t1_emb,
                                              const float* __restrict__ mtp_hid,
                                              const float* __restrict__ norm1,
                                              const float* __restrict__ norm2,
                                              int H, float eps,
                                              __half* __restrict__ out_cat_f16) {
  __shared__ float smem[32];
  const int b = static_cast<int>(blockIdx.x); // 0 = E(T1), 1 = h_MTP
  if (b >= 2) return;
  const float* x = (b == 0) ? t1_emb : mtp_hid;
  const float* w = (b == 0) ? norm1 : norm2;
  __half* dst = out_cat_f16 + static_cast<int64_t>(b) * H;
  float ss = 0.0f;
  for (int i = static_cast<int>(threadIdx.x); i < H; i += static_cast<int>(blockDim.x)) {
    const float v = x[i];
    ss = fmaf(v, v, ss);
  }
  const int lane = static_cast<int>(threadIdx.x) & 31;
  const int warp = static_cast<int>(threadIdx.x) >> 5;
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) ss += __shfl_down_sync(0xffffffffu, ss, off);
  if (lane == 0) smem[warp] = ss;
  __syncthreads();
  if (warp == 0) {
    const int nwarps = static_cast<int>(blockDim.x) >> 5;
    float s = (lane < nwarps) ? smem[lane] : 0.0f;
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) s += __shfl_down_sync(0xffffffffu, s, off);
    if (lane == 0) smem[0] = rsqrtf(s / static_cast<float>(H) + eps);
  }
  __syncthreads();
  const float inv = smem[0];
  for (int i = static_cast<int>(threadIdx.x); i < H; i += static_cast<int>(blockDim.x)) {
    dst[i] = __float2half_rn(x[i] * inv * w[i]);
  }
}

__global__ void d2_dmtp_t1_add_residual_kernel(float* __restrict__ t1_emb_io,
                                               const float* __restrict__ delta, int H) {
  const int i = static_cast<int>(blockIdx.x) * static_cast<int>(blockDim.x) + static_cast<int>(threadIdx.x);
  if (i < H) t1_emb_io[i] += delta[i];
}

// Helper: exact dot product of 4 packed Q8 bytes (pre-xored 0x80) with 4 FP16 inputs in FP32.
__device__ __forceinline__ float d2_dot4_q8_h4(uint32_t q4, uint32_t h01, uint32_t h23) {
  const float2 f01 = __half22float2(*reinterpret_cast<const __half2*>(&h01));
  const float2 f23 = __half22float2(*reinterpret_cast<const __half2*>(&h23));
  const float q0 = static_cast<float>(static_cast<int>( q4        & 0xffu) - 128);
  const float q1 = static_cast<float>(static_cast<int>((q4 >>  8) & 0xffu) - 128);
  const float q2 = static_cast<float>(static_cast<int>((q4 >> 16) & 0xffu) - 128);
  const float q3 = static_cast<float>(static_cast<int>((q4 >> 24) & 0xffu) - 128);
  return fmaf(q3, f23.y, fmaf(q2, f23.x, fmaf(q1, f01.y, q0 * f01.x)));
}

// Fused M=1 Q8_0 GEMV + Residual Add for DMTP `mtp_prefix_conditioner.linear_fc` ([N, K] x [K] -> y_io[N] += delta):
//   - Consumes the exact lane-native `d2_pack_f16_to_q8_mma64_kernel` layout (N%8==0, K%64==0).
//   - 1 warp computes all 8 output rows in a tile simultaneously (4 lanes per row across K), 0 SMEM, 0 split-K,
//     100% coalesced 16B uint4 weight loads + L1-cached 10 KB FP16 input vector, in-place residual add!
template <int WARPS>
__global__ void __launch_bounds__(WARPS * 32)
d2_q8_gemv_add_kernel(const uint8_t* __restrict__ w_qs,
                      const __half2* __restrict__ w_sc2,
                      int N, int K,
                      const __half* __restrict__ x_f16,
                      float* __restrict__ y_io) {
  const int tid  = static_cast<int>(threadIdx.x);
  const int lane = tid & 31;
  const int warp = tid >> 5;
  const int nt8  = static_cast<int>(blockIdx.x) * WARPS + warp;
  const int K64  = K >> 6;
  if (nt8 >= (N >> 3) || K64 <= 0) return;

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  // Native sm_80+ m16n8k16-packed layout: lane = (g << 2) | t (g = row 0..7, t = 0..3).
  // Each lane holds 4 u32 words covering K-offsets [2t, 2t+1, 2t+8, 2t+9] + {0, 16, 32, 48}.
  const int g = lane >> 2;
  const int t = lane & 3;
  const int64_t tile0 = static_cast<int64_t>(nt8) * K64;
  const uint4* wp = reinterpret_cast<const uint4*>(w_qs + tile0 * 512) + lane;
  const __half2* sp = w_sc2 + tile0 * 8 + g;

  uint4 qv_cur = __ldg(wp);
  __half2 sc_cur = __ldg(sp);
  float acc = 0.0f;

#pragma unroll 1
  for (int k64 = 0; k64 < K64; ++k64) {
    uint4 qv_nxt{};
    __half2 sc_nxt{};
    if (k64 + 1 < K64) {
      qv_nxt = __ldg(wp + static_cast<int64_t>(k64 + 1) * 32);
      sc_nxt = __ldg(sp + static_cast<int64_t>(k64 + 1) * 8);
    }
    const __half* xp = x_f16 + (k64 << 6) + (t << 1);
    const uint32_t x0_lo = __ldg(reinterpret_cast<const uint32_t*>(xp));
    const uint32_t x0_hi = __ldg(reinterpret_cast<const uint32_t*>(xp + 8));
    const uint32_t x1_lo = __ldg(reinterpret_cast<const uint32_t*>(xp + 16));
    const uint32_t x1_hi = __ldg(reinterpret_cast<const uint32_t*>(xp + 24));
    const uint32_t x2_lo = __ldg(reinterpret_cast<const uint32_t*>(xp + 32));
    const uint32_t x2_hi = __ldg(reinterpret_cast<const uint32_t*>(xp + 40));
    const uint32_t x3_lo = __ldg(reinterpret_cast<const uint32_t*>(xp + 48));
    const uint32_t x3_hi = __ldg(reinterpret_cast<const uint32_t*>(xp + 56));
    const float sc0 = __low2float(sc_cur);
    const float sc1 = __high2float(sc_cur);
    const float s0 = d2_dot4_q8_h4(qv_cur.x, x0_lo, x0_hi) + d2_dot4_q8_h4(qv_cur.y, x1_lo, x1_hi);
    const float s1 = d2_dot4_q8_h4(qv_cur.z, x2_lo, x2_hi) + d2_dot4_q8_h4(qv_cur.w, x3_lo, x3_hi);
    acc = fmaf(s0, sc0, fmaf(s1, sc1, acc));
    qv_cur = qv_nxt;
    sc_cur = sc_nxt;
  }

  acc += __shfl_xor_sync(0xffffffffu, acc, 1);
  acc += __shfl_xor_sync(0xffffffffu, acc, 2);
  if (t == 0) {
    y_io[nt8 * 8 + g] += acc;
  }
#else
  const int h  = lane >> 4;
  const int qp = (lane & 15) >> 2;
  const int t4 = lane & 3;
  const int rr = (h << 2) | t4;  // 0..7 output row inside this 8-row tile
  const int c0 = qp << 3;        // 0, 8, 16, 24 column offset within each 32-col sub-block

  const int64_t tile0 = static_cast<int64_t>(nt8) * K64;
  const uint4* wp = reinterpret_cast<const uint4*>(w_qs + tile0 * 512) + lane;
  const __half2* sp = w_sc2 + tile0 * 8 + rr;

  uint4 qv_cur = __ldg(wp);
  __half2 sc_cur = __ldg(sp);
  float acc = 0.0f;

#pragma unroll 1
  for (int k64 = 0; k64 < K64; ++k64) {
    uint4 qv_nxt{};
    __half2 sc_nxt{};
    if (k64 + 1 < K64) {
      qv_nxt = __ldg(wp + static_cast<int64_t>(k64 + 1) * 32);
      sc_nxt = __ldg(sp + static_cast<int64_t>(k64 + 1) * 8);
    }
    const __half* xp = x_f16 + (k64 << 6) + c0;
    const uint4 xv0 = __ldg(reinterpret_cast<const uint4*>(xp));
    const uint4 xv1 = __ldg(reinterpret_cast<const uint4*>(xp + 32));
    const float sc0 = __low2float(sc_cur);
    const float sc1 = __high2float(sc_cur);
    const float s0 = d2_dot4_q8_h4(qv_cur.x, xv0.x, xv0.y) + d2_dot4_q8_h4(qv_cur.y, xv0.z, xv0.w);
    const float s1 = d2_dot4_q8_h4(qv_cur.z, xv1.x, xv1.y) + d2_dot4_q8_h4(qv_cur.w, xv1.z, xv1.w);
    acc = fmaf(s0, sc0, fmaf(s1, sc1, acc));
    qv_cur = qv_nxt;
    sc_cur = sc_nxt;
  }

  acc += __shfl_xor_sync(0xffffffffu, acc, 4);
  acc += __shfl_xor_sync(0xffffffffu, acc, 8);
  if (qp == 0) {
    y_io[nt8 * 8 + rr] += acc;
  }
#endif
}

// One-time GPU Q6_K -> FP16 dequantizer for LM-head (`[V, H]` -> cuBLAS FP16 Tensor Core GEMM!)
// NOTE: row uses blockIdx.x (max 2^31-1) so V=98304/248320 never exceeds gridDim.y limit (65535)!
__global__ void d2_dequant_q6k_to_f16_kernel(const uint8_t* __restrict__ w_q6k, int V, int H, __half* __restrict__ out_f16) {
  const int row = static_cast<int>(blockIdx.x);
  const int sb = static_cast<int>(blockIdx.y); // 0..(H/256 - 1)
  const int lane = static_cast<int>(threadIdx.x); // 0..31
  const int n_sb = H / 256;
  if (row >= V || sb >= n_sb || lane >= 32) return;
  const int64_t row_bytes = static_cast<int64_t>(n_sb) * 210;
  const uint8_t* b = w_q6k + static_cast<int64_t>(row) * row_bytes + sb * 210;
  const uint16_t d16 = static_cast<uint16_t>(b[208]) | (static_cast<uint16_t>(b[209]) << 8);
  const float d = __half2float(*reinterpret_cast<const __half*>(&d16));
  __half* dst = out_f16 + static_cast<int64_t>(row) * H + sb * 256;
#pragma unroll
  for (int n = 0; n < 2; ++n) {
    const uint8_t ql0 = b[64 * n + lane];
    const uint8_t ql1 = b[64 * n + 32 + lane];
    const uint8_t qh = b[128 + 32 * n + lane];
    const int sc_off = 192 + 8 * n + (lane >= 16 ? 1 : 0);
    const float s0 = d * static_cast<float>(static_cast<int8_t>(b[sc_off + 0]));
    const float s1 = d * static_cast<float>(static_cast<int8_t>(b[sc_off + 2]));
    const float s2 = d * static_cast<float>(static_cast<int8_t>(b[sc_off + 4]));
    const float s3 = d * static_cast<float>(static_cast<int8_t>(b[sc_off + 6]));
    const float w0 = s0 * static_cast<float>(static_cast<int>((ql0 & 0xFu) | (((qh >> 0) & 3u) << 4)) - 32);
    const float w1 = s1 * static_cast<float>(static_cast<int>((ql1 & 0xFu) | (((qh >> 2) & 3u) << 4)) - 32);
    const float w2 = s2 * static_cast<float>(static_cast<int>((ql0 >> 4)  | (((qh >> 4) & 3u) << 4)) - 32);
    const float w3 = s3 * static_cast<float>(static_cast<int>((ql1 >> 4)  | (((qh >> 6) & 3u) << 4)) - 32);
    const int c0 = 128 * n + lane;
    dst[c0 + 0]  = __float2half_rn(w0);
    dst[c0 + 32] = __float2half_rn(w1);
    dst[c0 + 64] = __float2half_rn(w2);
    dst[c0 + 96] = __float2half_rn(w3);
  }
}

__global__ void d2_dequant_q8_0_to_f16_kernel(const uint8_t* __restrict__ w_q8, int V, int H, int row_bytes,
                                              __half* __restrict__ out_f16) {
  const int row = static_cast<int>(blockIdx.x);
  const int blk = static_cast<int>(blockIdx.y);
  const int lane = static_cast<int>(threadIdx.x);
  const int nblk = H / 32;
  if (row >= V || blk >= nblk || lane >= 32) return;
  const uint8_t* b = w_q8 + static_cast<int64_t>(row) * row_bytes + static_cast<int64_t>(blk) * 34;
  const uint16_t d16 = static_cast<uint16_t>(b[0]) | (static_cast<uint16_t>(b[1]) << 8);
  const float d = __half2float(*reinterpret_cast<const __half*>(&d16));
  const float q = static_cast<float>(static_cast<int8_t>(b[2 + lane]));
  out_f16[static_cast<int64_t>(row) * H + blk * 32 + lane] = __float2half_rn(d * q);
}

// Per-head Qwen3RMSNorm (head_dim=128) + NeoX RoPE (theta=10000, half-split rotate_half)
// Supports strided fused-QKV input (`row_stride` + `col_offset`) and device-side `ctrl->start_pos`.
__global__ void d2_head_rmsnorm_rope_kernel(const float* __restrict__ in_f32,
                                            int row_stride, int col_offset,
                                            const float* __restrict__ norm_w,
                                            const int32_t* __restrict__ positions,
                                            const D2DraftCtrl* __restrict__ ctrl,
                                            int start_pos_linear,
                                            int B, int n_heads, float eps, float rope_theta,
                                            __half* __restrict__ out_contig,
                                            __half* __restrict__ kv_cache_dst,
                                            int kv_cache_max_ctx,
                                            int kv_ring_mask = 0,
                                            const int32_t* __restrict__ slots = nullptr,
                                            int64_t kv_slot_stride = 0) {
  __shared__ float s_x[128];
  __shared__ float s_warp[4];
  const int h = static_cast<int>(blockIdx.x);
  const int t = static_cast<int>(blockIdx.y);
  const int tid = static_cast<int>(threadIdx.x); // 128 threads, head_dim = 128
  if (h >= n_heads || t >= B || tid >= 128) return;
  const float v = in_f32[static_cast<int64_t>(t) * row_stride + col_offset + h * 128 + tid];
  s_x[tid] = v;
  float ss = v * v;
  const int lane = tid & 31, warp = tid >> 5;
  for (int off = 16; off > 0; off >>= 1) ss += __shfl_down_sync(0xffffffffu, ss, off);
  if (lane == 0) s_warp[warp] = ss;
  __syncthreads();
  if (warp == 0) {
    float tot = (lane < 4) ? s_warp[lane] : 0.0f;
    for (int off = 2; off > 0; off >>= 1) tot += __shfl_down_sync(0xffffffffu, tot, off);
    if (lane == 0) s_warp[0] = rsqrtf(tot / 128.0f + eps);
  }
  __syncthreads();
  const float rr = s_warp[0];
  s_x[tid] = v * rr * norm_w[tid];
  __syncthreads();

  const int base_pos = ctrl ? ctrl->start_pos : start_pos_linear;
  const int pos = positions ? positions[t] : (base_pos + t);
  const int j = tid & 63;
  const float inv_freq = powf(rope_theta, -static_cast<float>(2 * j) / 128.0f);
  const float ang = static_cast<float>(pos) * inv_freq;
  float s, c;
  __sincosf(ang, &s, &c);
  const float x0 = s_x[j];
  const float x1 = s_x[j + 64];
  const float y = (tid < 64) ? (x0 * c - x1 * s) : (x1 * c + x0 * s);
  const __half yh = __float2half_rn(y);
  if (out_contig) out_contig[(static_cast<int64_t>(t) * n_heads + h) * 128 + tid] = yh;
  if (kv_cache_dst && pos >= 0 && pos < kv_cache_max_ctx) {
    const int sl = slots ? slots[t] : 0;
    if (sl >= 0) {
      const int wpos = (kv_ring_mask > 0) ? (pos & kv_ring_mask) : pos;
      kv_cache_dst[static_cast<int64_t>(sl) * kv_slot_stride + (static_cast<int64_t>(wpos) * n_heads + h) * 128 + tid] = yh;
    }
  }
}

// Scatter V context [B, 8, 128] f32 (strided) -> kv_cache_v [pos, 8, 128] fp16
__global__ void d2_scatter_v_kernel(const float* __restrict__ v_f32, int row_stride, int col_offset,
                                    const int32_t* __restrict__ positions,
                                    int B, int n_kv, __half* __restrict__ v_cache, int max_ctx,
                                    int kv_ring_mask = 0,
                                    const int32_t* __restrict__ slots = nullptr,
                                    int64_t kv_slot_stride = 0) {
  const int t = static_cast<int>(blockIdx.y);
  const int idx = static_cast<int>(blockIdx.x) * static_cast<int>(blockDim.x) + static_cast<int>(threadIdx.x);
  const int dim = n_kv * 128;
  if (t >= B || idx >= dim) return;
  const int pos = positions[t];
  if (pos < 0 || pos >= max_ctx) return;
  const int sl = slots ? slots[t] : 0;
  if (sl < 0) return;
  const int wpos = (kv_ring_mask > 0) ? (pos & kv_ring_mask) : pos;
  v_cache[static_cast<int64_t>(sl) * kv_slot_stride + static_cast<int64_t>(wpos) * dim + idx] =
      __float2half_rn(v_f32[static_cast<int64_t>(t) * row_stride + col_offset + idx]);
}

// Fused Q-RMSNorm+RoPE + K-RMSNorm+RoPE + V-copy (generalized over q_heads, kv_heads, rope_theta)
__global__ void d2_qkv_prep_f16_kernel(const __half* __restrict__ qkv_f16, int row_stride,
                                       const float* __restrict__ q_norm_w,
                                       const float* __restrict__ k_norm_w,
                                       const D2DraftCtrl* __restrict__ ctrl,
                                       int start_pos_linear, int B, int q_heads, int kv_heads,
                                       float eps, float rope_log2_step,
                                       __half* __restrict__ q_out,
                                       __half* __restrict__ k_out,
                                       __half* __restrict__ v_out) {
  __shared__ float s_x[128];
  __shared__ float s_warp[4];
  const int h = static_cast<int>(blockIdx.x);
  const int t = static_cast<int>(blockIdx.y); // 0..B-1
  const int tid = static_cast<int>(threadIdx.x); // 0..127
  const int total_h = q_heads + 2 * kv_heads;
  if (h >= total_h || t >= B || tid >= 128) return;

  const int q_dim = q_heads * 128;
  const int kv_dim = kv_heads * 128;
  if (h >= q_heads + kv_heads) {
    const int hv = h - (q_heads + kv_heads);
    v_out[(static_cast<int64_t>(t) * kv_heads + hv) * 128 + tid] =
        qkv_f16[static_cast<int64_t>(t) * row_stride + q_dim + kv_dim + hv * 128 + tid];
    return;
  }

  const bool is_q = (h < q_heads);
  const int col_off = is_q ? (h * 128) : (q_dim + (h - q_heads) * 128);
  const float* norm_w = is_q ? q_norm_w : k_norm_w;
  const float v = __half2float(qkv_f16[static_cast<int64_t>(t) * row_stride + col_off + tid]);
  s_x[tid] = v;
  float ss = v * v;
  const int lane = tid & 31, warp = tid >> 5;
  for (int off = 16; off > 0; off >>= 1) ss += __shfl_down_sync(0xffffffffu, ss, off);
  if (lane == 0) s_warp[warp] = ss;
  __syncthreads();
  if (warp == 0) {
    float tot = (lane < 4) ? s_warp[lane] : 0.0f;
    for (int off = 2; off > 0; off >>= 1) tot += __shfl_down_sync(0xffffffffu, tot, off);
    if (lane == 0) s_warp[0] = rsqrtf(tot / 128.0f + eps);
  }
  __syncthreads();
  const float rr = s_warp[0];
  s_x[tid] = v * rr * norm_w[tid];
  __syncthreads();

  const int pos = (ctrl ? ctrl->start_pos : start_pos_linear) + t;
  const int j = tid & 63;
  const float inv_freq = exp2f(static_cast<float>(-2 * j) * rope_log2_step);
  const float ang = static_cast<float>(pos) * inv_freq;
  float s, c;
  __sincosf(ang, &s, &c);
  const float x0 = s_x[j];
  const float x1 = s_x[j + 64];
  const float y = (tid < 64) ? (x0 * c - x1 * s) : (x1 * c + x0 * s);
  if (is_q) {
    q_out[(static_cast<int64_t>(t) * q_heads + h) * 128 + tid] = __float2half_rn(y);
  } else {
    k_out[(static_cast<int64_t>(t) * kv_heads + (h - q_heads)) * 128 + tid] = __float2half_rn(y);
  }
}

__global__ void d2_head_rmsnorm_rope_f16_kernel(const __half* __restrict__ in_f16,
                                                int row_stride, int col_offset,
                                                const float* __restrict__ norm_w,
                                                const D2DraftCtrl* __restrict__ ctrl,
                                                int start_pos_linear,
                                                int B, int n_heads, float eps, float rope_theta,
                                                __half* __restrict__ out_contig) {
  __shared__ float s_x[128];
  __shared__ float s_warp[4];
  const int h = static_cast<int>(blockIdx.x);
  const int t = static_cast<int>(blockIdx.y);
  const int tid = static_cast<int>(threadIdx.x);
  if (h >= n_heads || t >= B || tid >= 128) return;
  const float v = __half2float(in_f16[static_cast<int64_t>(t) * row_stride + col_offset + h * 128 + tid]);
  s_x[tid] = v;
  float ss = v * v;
  const int lane = tid & 31, warp = tid >> 5;
  for (int off = 16; off > 0; off >>= 1) ss += __shfl_down_sync(0xffffffffu, ss, off);
  if (lane == 0) s_warp[warp] = ss;
  __syncthreads();
  if (warp == 0) {
    float tot = (lane < 4) ? s_warp[lane] : 0.0f;
    for (int off = 2; off > 0; off >>= 1) tot += __shfl_down_sync(0xffffffffu, tot, off);
    if (lane == 0) s_warp[0] = rsqrtf(tot / 128.0f + eps);
  }
  __syncthreads();
  const float rr = s_warp[0];
  s_x[tid] = v * rr * norm_w[tid];
  __syncthreads();

  const int base_pos = ctrl ? ctrl->start_pos : start_pos_linear;
  const int pos = base_pos + t;
  const int j = tid & 63;
  const float inv_freq = powf(rope_theta, -static_cast<float>(2 * j) / 128.0f);
  const float ang = static_cast<float>(pos) * inv_freq;
  float s, c;
  __sincosf(ang, &s, &c);
  const float x0 = s_x[j];
  const float x1 = s_x[j + 64];
  const float y = (tid < 64) ? (x0 * c - x1 * s) : (x1 * c + x0 * s);
  out_contig[(static_cast<int64_t>(t) * n_heads + h) * 128 + tid] = __float2half_rn(y);
}

__global__ void d2_copy_f16_strided_kernel(const __half* __restrict__ src, int row_stride, int col_offset,
                                           __half* __restrict__ dst, int B, int cols) {
  const int t = static_cast<int>(blockIdx.y);
  const int c = static_cast<int>(blockIdx.x) * static_cast<int>(blockDim.x) + static_cast<int>(threadIdx.x);
  if (t < B && c < cols) {
    dst[static_cast<int64_t>(t) * cols + c] = src[static_cast<int64_t>(t) * row_stride + col_offset + c];
  }
}

__global__ void d2_swiglu_interleaved_f16_kernel(const __half* __restrict__ gu_f16, __half* __restrict__ out, int B, int inter) {
  const int t = static_cast<int>(blockIdx.y);
  const int i = static_cast<int>(blockIdx.x) * static_cast<int>(blockDim.x) + static_cast<int>(threadIdx.x);
  if (t < B && i < inter) {
    const __half* row = gu_f16 + static_cast<int64_t>(t) * (2 * inter);
    const float g = __half2float(row[i]);
    const float u = __half2float(row[inter + i]);
    const float s = g / (1.0f + expf(-g));
    out[static_cast<int64_t>(t) * inter + i] = __float2half_rn(s * u);
  }
}

__global__ void d2_f32_to_f16_strided_kernel(const float* __restrict__ src, int row_stride, int col_offset,
                                             __half* __restrict__ dst, int B, int cols) {
  const int t = static_cast<int>(blockIdx.y);
  const int c = static_cast<int>(blockIdx.x) * static_cast<int>(blockDim.x) + static_cast<int>(threadIdx.x);
  if (t < B && c < cols) {
    dst[static_cast<int64_t>(t) * cols + c] = __float2half_rn(src[static_cast<int64_t>(t) * row_stride + col_offset + c]);
  }
}

__global__ void d2_swiglu_interleaved_kernel(const float* __restrict__ gu_f32, __half* __restrict__ out, int B, int inter) {
  const int t = static_cast<int>(blockIdx.y);
  const int i = static_cast<int>(blockIdx.x) * static_cast<int>(blockDim.x) + static_cast<int>(threadIdx.x);
  if (t < B && i < inter) {
    const float* row = gu_f32 + static_cast<int64_t>(t) * (2 * inter);
    const float g = row[i];
    const float u = row[inter + i];
    const float s = g / (1.0f + expf(-g));
    out[static_cast<int64_t>(t) * inter + i] = __float2half_rn(s * u);
  }
}

// Non-causal Sliding-Window GQA Attention (4 Q-heads per CTA; works for both 32Q/8KV and 16Q/2KV, head_dim=128).
// Grouped 4-Q-head / 8-warp kernel: grid=(q_heads/4, B), block=256 (8 warps) -> 4x fewer KV reads + __expf!
__global__ void d2_gqa_attn_kernel(const __half* __restrict__ q_all,      // [B, q_heads, 128]
                                   const __half* __restrict__ k_cache,    // [max_ctx, kv_heads, 128]
                                   const __half* __restrict__ v_cache,    // [max_ctx, kv_heads, 128]
                                   const __half* __restrict__ k_noise,    // [B, kv_heads, 128]
                                   const __half* __restrict__ v_noise,    // [B, kv_heads, 128]
                                   int B, int q_heads, int kv_heads, const D2DraftCtrl* __restrict__ ctrl,
                                   int ctx_len_arg, int start_pos_arg, int sliding_window,
                                   __half* __restrict__ out_all,
                                   int kv_ring_mask = 0) {        // [B, q_heads, 128]
  __shared__ float s_q[4][128];
  __shared__ float s_m[8];
  __shared__ float s_l[8];
  __shared__ float s_o[8][128];

  const int qgrp = static_cast<int>(blockIdx.x); // 0..(q_heads/4)-1
  const int t = static_cast<int>(blockIdx.y);    // 0..B-1
  const int tid = static_cast<int>(threadIdx.x); // 0..255
  const int lane = tid & 31;
  const int warp = tid >> 5; // 0..7
  if (qgrp >= (q_heads >> 2) || t >= B) return;

  const int gqa_ratio = q_heads / kv_heads;
  const int hq_base = qgrp * 4;
  const int hkv = hq_base / gqa_ratio;

  const int ctx_len = ctrl ? ctrl->ctx_len : ctx_len_arg;
  const int start_pos = ctrl ? ctrl->start_pos : start_pos_arg;

  // Cooperatively load all 4 Q-heads for this subgroup (512 floats / 256 threads = 2/thread)
#pragma unroll
  for (int idx = tid; idx < 512; idx += 256) {
    const int g = idx >> 7;
    const int d = idx & 127;
    s_q[g][d] = __half2float(q_all[(static_cast<int64_t>(t) * q_heads + hq_base + g) * 128 + d]);
  }
  __syncthreads();

  const int q_pos = start_pos + t;
  const int k_lo = max(0, q_pos - (sliding_window - 1));
  const int k_ctx_hi = min(ctx_len, q_pos + sliding_window);
  const int n_ctx = max(0, k_ctx_hi - k_lo);
  const int total_k = n_ctx + B;

  const float scale = 0.08838834764831845f; // 1 / sqrt(128)
  const int c4 = lane * 4;
  float qv[4][4];
  float ov[4][4];
  float mi[4];
  float li[4];
#pragma unroll
  for (int g = 0; g < 4; ++g) {
    qv[g][0] = s_q[g][c4 + 0];
    qv[g][1] = s_q[g][c4 + 1];
    qv[g][2] = s_q[g][c4 + 2];
    qv[g][3] = s_q[g][c4 + 3];
    ov[g][0] = 0.f; ov[g][1] = 0.f; ov[g][2] = 0.f; ov[g][3] = 0.f;
    mi[g] = -1e30f;
    li[g] = 0.f;
  }

  for (int idx = warp; idx < total_k; idx += 8) {
    const __half* kp;
    const __half* vp;
    if (idx < n_ctx) {
      const int kpos = k_lo + idx;
      const int rpos = (kv_ring_mask > 0) ? (kpos & kv_ring_mask) : kpos;
      const int64_t off = (static_cast<int64_t>(rpos) * kv_heads + hkv) * 128;
      kp = k_cache + off;
      vp = v_cache + off;
    } else {
      const int u = idx - n_ctx;
      const int64_t off = (static_cast<int64_t>(u) * kv_heads + hkv) * 128;
      kp = k_noise + off;
      vp = v_noise + off;
    }
    const uint2 kpack = *reinterpret_cast<const uint2*>(kp + c4);
    const float2 kf0 = __half22float2(*reinterpret_cast<const __half2*>(&kpack.x));
    const float2 kf1 = __half22float2(*reinterpret_cast<const __half2*>(&kpack.y));
    const uint2 vpack = *reinterpret_cast<const uint2*>(vp + c4);
    const float2 vf0 = __half22float2(*reinterpret_cast<const __half2*>(&vpack.x));
    const float2 vf1 = __half22float2(*reinterpret_cast<const __half2*>(&vpack.y));

#pragma unroll
    for (int g = 0; g < 4; ++g) {
      float dot = qv[g][0] * kf0.x + qv[g][1] * kf0.y + qv[g][2] * kf1.x + qv[g][3] * kf1.y;
#pragma unroll
      for (int off = 16; off > 0; off >>= 1) dot += __shfl_xor_sync(0xffffffffu, dot, off);
      const float sc = dot * scale;
      const float m_new = fmaxf(mi[g], sc);
      const float a = (li[g] > 0.f) ? __expf(mi[g] - m_new) : 0.f;
      const float b = __expf(sc - m_new);
      ov[g][0] = fmaf(ov[g][0], a, b * vf0.x);
      ov[g][1] = fmaf(ov[g][1], a, b * vf0.y);
      ov[g][2] = fmaf(ov[g][2], a, b * vf1.x);
      ov[g][3] = fmaf(ov[g][3], a, b * vf1.y);
      li[g] = li[g] * a + b;
      mi[g] = m_new;
    }
  }

#pragma unroll
  for (int g = 0; g < 4; ++g) {
    if (lane == 0) {
      s_m[warp] = mi[g];
      s_l[warp] = li[g];
    }
    s_o[warp][c4 + 0] = ov[g][0];
    s_o[warp][c4 + 1] = ov[g][1];
    s_o[warp][c4 + 2] = ov[g][2];
    s_o[warp][c4 + 3] = ov[g][3];
    __syncthreads();

    if (tid < 128) {
      float m_all = s_m[0];
#pragma unroll
      for (int w = 1; w < 8; ++w) m_all = fmaxf(m_all, s_m[w]);
      float num = 0.f, den = 0.f;
#pragma unroll
      for (int w = 0; w < 8; ++w) {
        if (s_l[w] > 0.f) {
          const float fac = __expf(s_m[w] - m_all);
          num = fmaf(s_o[w][tid], fac, num);
          den = fmaf(s_l[w], fac, den);
        }
      }
      const float out_val = (den > 0.f) ? (num / den) : 0.f;
      out_all[(static_cast<int64_t>(t) * q_heads + hq_base + g) * 128 + tid] = __float2half_rn(out_val);
    }
    __syncthreads();
  }
}

// Volta sm_70 Shared-KV Flash-Decoding WMMA GQA Attention (16x16x16 Tensor Cores, B <= 16).
// Reads K_cache and V_cache ONCE per 4-Q-head subgroup across all B<=16 block tokens (16x less HBM2 traffic!).
// Grid: dim3(Q_HEADS / 4, SPLIT_KV), Block: 128 (4 warps = 1 warp per Q-head in the subgroup).
// Works for both Flash-Next <10, 32, 8> (80 CTAs) and Qwen4-35B-A3B <20, 16, 2> (80 CTAs), reusing `d_splitk_buf`!
template <int SPLIT_KV, int Q_HEADS, int KV_HEADS>
__global__ void d2_gqa_flash_wmma_kernel(const __half* __restrict__ q_all,      // [B, Q_HEADS, 128]
                                         const __half* __restrict__ k_cache,    // [max_ctx, KV_HEADS, 128]
                                         const __half* __restrict__ v_cache,    // [max_ctx, KV_HEADS, 128]
                                         const __half* __restrict__ k_noise,    // [B, KV_HEADS, 128]
                                         const __half* __restrict__ v_noise,    // [B, KV_HEADS, 128]
                                         int B, const D2DraftCtrl* __restrict__ ctrl,
                                         int ctx_len_arg, int start_pos_arg, int sliding_window,
                                         float* __restrict__ part_buf,
                                         int kv_ring_mask = 0) {
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 700
  using namespace nvcuda;
  static_assert(Q_HEADS % 4 == 0 && (Q_HEADS / KV_HEADS) % 4 == 0, "Q_HEADS and GQA ratio must be multiples of 4");
  constexpr int kGqa = Q_HEADS / KV_HEADS;
  __shared__ alignas(16) float s_o[4][16][132];
  __shared__ alignas(16) __half s_kv[16][136];
  __shared__ alignas(16) float s_sc[4][16][16];
  __shared__ alignas(16) __half s_p[4][16][16];
  __shared__ float s_alpha[4][16];

  const int qgrp = static_cast<int>(blockIdx.x); // 0..(Q_HEADS/4)-1
  const int sp = static_cast<int>(blockIdx.y);   // 0..SPLIT_KV-1
  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5; // 0..3 (Q-head offset g within 4-head subgroup)
  const int lane = tid & 31;
  const int hq_base = qgrp * 4;
  const int hq = hq_base + warp;
  const int hkv = hq_base / kGqa;

  const int ctx_len = ctrl ? ctrl->ctx_len : ctx_len_arg;
  const int start_pos = ctrl ? ctrl->start_pos : start_pos_arg;
  const int k_lo_min = max(0, start_pos - (sliding_window - 1));
  const int k_ctx_hi_max = min(ctx_len, start_pos + (B - 1) + sliding_window);
  const int n_ctx = max(0, k_ctx_hi_max - k_lo_min);
  const int total_k = n_ctx + B;
  const int n_tiles = (total_k + 15) >> 4;
  const int t_per = (n_tiles + SPLIT_KV - 1) / SPLIT_KV;
  const int tile_lo = sp * t_per;
  const int tile_hi = min(n_tiles, tile_lo + t_per);

  constexpr int64_t kPartOElems = static_cast<int64_t>(SPLIT_KV) * Q_HEADS * 16 * 128;
  constexpr int64_t kPartMLElems = static_cast<int64_t>(SPLIT_KV) * Q_HEADS * 16;
  float* part_m = part_buf + kPartOElems;
  float* part_l = part_buf + kPartOElems + kPartMLElems;

  if (tile_lo >= tile_hi) {
    if (lane < B) {
      const int64_t ml_off = (static_cast<int64_t>(sp) * Q_HEADS + hq) * 16 + lane;
      part_m[ml_off] = -1e30f;
      part_l[ml_off] = 0.0f;
    }
    return;
  }

  // Cooperatively stage each of the 4 Q-heads into s_kv and load permanently into WMMA registers!
  wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> frag_q[8];
#pragma unroll
  for (int g = 0; g < 4; ++g) {
#pragma unroll
    for (int pass = 0; pass < 2; ++pass) {
      const int idx = tid + pass * 128;
      const int r = idx >> 4;
      const int col8 = (idx & 15) << 3;
      if (r < B) {
        *reinterpret_cast<int4*>(&s_kv[r][col8]) =
            *reinterpret_cast<const int4*>(q_all + (static_cast<int64_t>(r) * Q_HEADS + hq_base + g) * 128 + col8);
      } else {
        *reinterpret_cast<int4*>(&s_kv[r][col8]) = make_int4(0, 0, 0, 0);
      }
    }
    __syncthreads();
    if (warp == g) {
#pragma unroll
      for (int kk = 0; kk < 8; ++kk) {
        wmma::load_matrix_sync(frag_q[kk], &s_kv[0][kk * 16], 136);
      }
    }
    __syncthreads();
  }

  // Zero-initialize s_o[warp][0..15][0..127]
  const int r_lane = lane >> 1;       // 0..15
  const int h_lane = lane & 1;        // 0 or 1
  const int c64 = h_lane * 64;
  const int c8 = h_lane * 8;
#pragma unroll
  for (int j = 0; j < 64; j += 4) {
    *reinterpret_cast<float4*>(&s_o[warp][r_lane][c64 + j]) = make_float4(0.f, 0.f, 0.f, 0.f);
  }
  __syncwarp();

  float m_r = -1e30f;
  float l_r = 0.0f;
  const float scale = 0.08838834764831845f; // 1 / sqrt(128)
  const int q_pos_r = start_pos + r_lane;

  for (int tile = tile_lo; tile < tile_hi; ++tile) {
    const int k_base = tile * 16;

    // 1. Load 16 K rows ONCE for all 4 Q-heads x B<=16 tokens!
#pragma unroll
    for (int pass = 0; pass < 2; ++pass) {
      const int idx = tid + pass * 128;
      const int c = idx >> 4;
      const int col8 = (idx & 15) << 3;
      const int gidx = k_base + c;
      if (gidx < n_ctx) {
        const int kpos = k_lo_min + gidx;
        const int rpos = (kv_ring_mask > 0) ? (kpos & kv_ring_mask) : kpos;
        *reinterpret_cast<int4*>(&s_kv[c][col8]) =
            *reinterpret_cast<const int4*>(k_cache + (static_cast<int64_t>(rpos) * KV_HEADS + hkv) * 128 + col8);
      } else if (gidx < total_k) {
        const int u = gidx - n_ctx;
        *reinterpret_cast<int4*>(&s_kv[c][col8]) =
            *reinterpret_cast<const int4*>(k_noise + (static_cast<int64_t>(u) * KV_HEADS + hkv) * 128 + col8);
      } else {
        *reinterpret_cast<int4*>(&s_kv[c][col8]) = make_int4(0, 0, 0, 0);
      }
    }
    __syncthreads();

    // 2. S[16, 16] = Q[16, 128] @ K[16, 128]^T using Volta 16x16x16 WMMA Tensor Cores!
    wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc_s;
    wmma::fill_fragment(acc_s, 0.0f);
#pragma unroll
    for (int kk = 0; kk < 8; ++kk) {
      wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::col_major> frag_k;
      wmma::load_matrix_sync(frag_k, &s_kv[0][kk * 16], 136);
      wmma::mma_sync(acc_s, frag_q[kk], frag_k, acc_s);
    }
    wmma::store_matrix_sync(&s_sc[warp][0][0], acc_s, 16, wmma::mem_row_major);
    __syncwarp();

    // 3. Online Softmax across 16 keys per query row (2 lanes per row, 0 __syncthreads!)
    float scv[8];
    float m_loc = -1e30f;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      const int gidx = k_base + c8 + j;
      float v = -1e30f;
      if (r_lane < B && gidx < total_k) {
        bool valid = true;
        if (gidx < n_ctx) {
          const int kpos = k_lo_min + gidx;
          if (kpos < q_pos_r - (sliding_window - 1) || kpos >= q_pos_r + sliding_window) valid = false;
        }
        if (valid) v = s_sc[warp][r_lane][c8 + j] * scale;
      }
      scv[j] = v;
      m_loc = fmaxf(m_loc, v);
    }
    const float m_tile = fmaxf(m_loc, __shfl_xor_sync(0xffffffffu, m_loc, 1));
    const float m_new = fmaxf(m_r, m_tile);
    const float alpha = (l_r > 0.0f) ? __expf(m_r - m_new) : 0.0f;
    float l_loc = 0.0f;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      const float p = (scv[j] > -1e29f) ? __expf(scv[j] - m_new) : 0.0f;
      l_loc += p;
      s_p[warp][r_lane][c8 + j] = __float2half_rn(p);
    }
    const float l_tile = l_loc + __shfl_xor_sync(0xffffffffu, l_loc, 1);
    l_r = l_r * alpha + l_tile;
    m_r = m_new;
    if (h_lane == 0) s_alpha[warp][r_lane] = alpha;

    // Wait for all 4 warps to finish reading K from s_kv before loading V!
    __syncthreads();

    // 4. Load 16 V rows ONCE for all 4 Q-heads x B<=16 tokens!
#pragma unroll
    for (int pass = 0; pass < 2; ++pass) {
      const int idx = tid + pass * 128;
      const int c = idx >> 4;
      const int col8 = (idx & 15) << 3;
      const int gidx = k_base + c;
      if (gidx < n_ctx) {
        const int kpos = k_lo_min + gidx;
        const int rpos = (kv_ring_mask > 0) ? (kpos & kv_ring_mask) : kpos;
        *reinterpret_cast<int4*>(&s_kv[c][col8]) =
            *reinterpret_cast<const int4*>(v_cache + (static_cast<int64_t>(rpos) * KV_HEADS + hkv) * 128 + col8);
      } else if (gidx < total_k) {
        const int u = gidx - n_ctx;
        *reinterpret_cast<int4*>(&s_kv[c][col8]) =
            *reinterpret_cast<const int4*>(v_noise + (static_cast<int64_t>(u) * KV_HEADS + hkv) * 128 + col8);
      } else {
        *reinterpret_cast<int4*>(&s_kv[c][col8]) = make_int4(0, 0, 0, 0);
      }
    }
    __syncthreads();

    // 5. Rescale s_o[warp] by alpha and accumulate O += P[16, 16] @ V[16, 128] via 8 WMMA ops!
    const float a_r = s_alpha[warp][r_lane];
#pragma unroll
    for (int j = 0; j < 64; j += 4) {
      float4 ov = *reinterpret_cast<const float4*>(&s_o[warp][r_lane][c64 + j]);
      ov.x *= a_r; ov.y *= a_r; ov.z *= a_r; ov.w *= a_r;
      *reinterpret_cast<float4*>(&s_o[warp][r_lane][c64 + j]) = ov;
    }
    __syncwarp();

    wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> frag_p;
    wmma::load_matrix_sync(frag_p, &s_p[warp][0][0], 16);
#pragma unroll
    for (int nn = 0; nn < 8; ++nn) {
      wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::row_major> frag_v;
      wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc_o;
      wmma::load_matrix_sync(frag_v, &s_kv[0][nn * 16], 136);
      wmma::load_matrix_sync(acc_o, &s_o[warp][0][nn * 16], 132, wmma::mem_row_major);
      wmma::mma_sync(acc_o, frag_p, frag_v, acc_o);
      wmma::store_matrix_sync(&s_o[warp][0][nn * 16], acc_o, 132, wmma::mem_row_major);
    }
    __syncthreads();
  }

  // Epilogue: store partial O, m, l to part_buf
  if (r_lane < B) {
    const int64_t o_base = ((static_cast<int64_t>(sp) * Q_HEADS + hq) * 16 + r_lane) * 128;
#pragma unroll
    for (int j = 0; j < 64; j += 4) {
      *reinterpret_cast<float4*>(part_buf + o_base + c64 + j) =
          *reinterpret_cast<const float4*>(&s_o[warp][r_lane][c64 + j]);
    }
    if (h_lane == 0) {
      const int64_t ml_off = (static_cast<int64_t>(sp) * Q_HEADS + hq) * 16 + r_lane;
      part_m[ml_off] = m_r;
      part_l[ml_off] = l_r;
    }
  }
#else
  (void)q_all; (void)k_cache; (void)v_cache; (void)k_noise; (void)v_noise;
  (void)B; (void)ctrl; (void)ctx_len_arg; (void)start_pos_arg; (void)sliding_window; (void)part_buf;
  __trap();
#endif
}

template <int SPLIT_KV, int Q_HEADS>
__global__ void d2_gqa_flash_reduce_kernel(const float* __restrict__ part_buf, int B,
                                           __half* __restrict__ out_all) {
  const int hq = static_cast<int>(blockIdx.x); // 0..(Q_HEADS-1)
  const int t = static_cast<int>(blockIdx.y);  // 0..B-1
  const int d = static_cast<int>(threadIdx.x); // 0..127
  if (hq >= Q_HEADS || t >= B || d >= 128) return;

  constexpr int64_t kPartOElems = static_cast<int64_t>(SPLIT_KV) * Q_HEADS * 16 * 128;
  constexpr int64_t kPartMLElems = static_cast<int64_t>(SPLIT_KV) * Q_HEADS * 16;
  const float* part_m = part_buf + kPartOElems;
  const float* part_l = part_buf + kPartOElems + kPartMLElems;

  float ms[SPLIT_KV], ls[SPLIT_KV];
  float m_all = -1e30f;
#pragma unroll
  for (int sp = 0; sp < SPLIT_KV; ++sp) {
    const int64_t ml_off = (static_cast<int64_t>(sp) * Q_HEADS + hq) * 16 + t;
    ms[sp] = part_m[ml_off];
    ls[sp] = part_l[ml_off];
    if (ls[sp] > 0.0f) m_all = fmaxf(m_all, ms[sp]);
  }
  float num = 0.0f, den = 0.0f;
#pragma unroll
  for (int sp = 0; sp < SPLIT_KV; ++sp) {
    if (ls[sp] > 0.0f) {
      const float fac = __expf(ms[sp] - m_all);
      const int64_t o_off = ((static_cast<int64_t>(sp) * Q_HEADS + hq) * 16 + t) * 128 + d;
      num = fmaf(part_buf[o_off], fac, num);
      den = fmaf(ls[sp], fac, den);
    }
  }
  const float out_val = (den > 0.0f) ? (num / den) : 0.0f;
  out_all[(static_cast<int64_t>(t) * Q_HEADS + hq) * 128 + d] = __float2half_rn(out_val);
}

template <int SPLIT_KV, int Q_HEADS, int KV_HEADS>
__global__ void d2_gqa_flash_wmma_batch_kernel(const __half* __restrict__ q_all_b0,
                                               const __half* __restrict__ k_cache_pool,
                                               const __half* __restrict__ v_cache_pool,
                                               int64_t kv_slot_stride,
                                               const __half* __restrict__ k_noise_b0,
                                               const __half* __restrict__ v_noise_b0,
                                               int B, const D2BatchCtrl* __restrict__ ctrl,
                                               int sliding_window,
                                               float* __restrict__ part_buf_b0,
                                               int kv_ring_mask = 0) {
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 700
  using namespace nvcuda;
  static_assert(Q_HEADS % 4 == 0 && (Q_HEADS / KV_HEADS) % 4 == 0, "Q_HEADS and GQA ratio must be multiples of 4");
  constexpr int kGqa = Q_HEADS / KV_HEADS;
  __shared__ alignas(16) float s_o[4][16][132];
  __shared__ alignas(16) __half s_kv[16][136];
  __shared__ alignas(16) float s_sc[4][16][16];
  __shared__ alignas(16) __half s_p[4][16][16];
  __shared__ float s_alpha[4][16];

  const int b = static_cast<int>(blockIdx.z);
  if (b >= ctrl->n_batch) return;
  const int qgrp = static_cast<int>(blockIdx.x);
  const int sp = static_cast<int>(blockIdx.y);
  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int hq_base = qgrp * 4;
  const int hq = hq_base + warp;
  const int hkv = hq_base / kGqa;

  const int slot = ctrl->slot[b];
  const int ctx_len = ctrl->ctx_len[b];
  const int start_pos = ctrl->start_pos[b];
  const __half* q_all = q_all_b0 + static_cast<int64_t>(b * B) * Q_HEADS * 128;
  const __half* k_cache = k_cache_pool + static_cast<int64_t>(slot) * kv_slot_stride;
  const __half* v_cache = v_cache_pool + static_cast<int64_t>(slot) * kv_slot_stride;
  const __half* k_noise = k_noise_b0 + static_cast<int64_t>(b * B) * KV_HEADS * 128;
  const __half* v_noise = v_noise_b0 + static_cast<int64_t>(b * B) * KV_HEADS * 128;
  constexpr int64_t kPartStride = static_cast<int64_t>(SPLIT_KV) * Q_HEADS * 16 * 130;
  float* part_buf = part_buf_b0 + static_cast<int64_t>(b) * kPartStride;

  const int k_lo_min = max(0, start_pos - (sliding_window - 1));
  const int k_ctx_hi_max = min(ctx_len, start_pos + (B - 1) + sliding_window);
  const int n_ctx = max(0, k_ctx_hi_max - k_lo_min);
  const int total_k = n_ctx + B;
  const int n_tiles = (total_k + 15) >> 4;
  const int t_per = (n_tiles + SPLIT_KV - 1) / SPLIT_KV;
  const int tile_lo = sp * t_per;
  const int tile_hi = min(n_tiles, tile_lo + t_per);

  constexpr int64_t kPartOElems = static_cast<int64_t>(SPLIT_KV) * Q_HEADS * 16 * 128;
  constexpr int64_t kPartMLElems = static_cast<int64_t>(SPLIT_KV) * Q_HEADS * 16;
  float* part_m = part_buf + kPartOElems;
  float* part_l = part_buf + kPartOElems + kPartMLElems;

  if (tile_lo >= tile_hi) {
    if (lane < B) {
      const int64_t ml_off = (static_cast<int64_t>(sp) * Q_HEADS + hq) * 16 + lane;
      part_m[ml_off] = -1e30f;
      part_l[ml_off] = 0.0f;
    }
    return;
  }

  wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> frag_q[8];
#pragma unroll
  for (int g = 0; g < 4; ++g) {
#pragma unroll
    for (int pass = 0; pass < 2; ++pass) {
      const int idx = tid + pass * 128;
      const int r = idx >> 4;
      const int col8 = (idx & 15) << 3;
      if (r < B) {
        *reinterpret_cast<int4*>(&s_kv[r][col8]) =
            *reinterpret_cast<const int4*>(q_all + (static_cast<int64_t>(r) * Q_HEADS + hq_base + g) * 128 + col8);
      } else {
        *reinterpret_cast<int4*>(&s_kv[r][col8]) = make_int4(0, 0, 0, 0);
      }
    }
    __syncthreads();
    if (warp == g) {
#pragma unroll
      for (int kk = 0; kk < 8; ++kk) {
        wmma::load_matrix_sync(frag_q[kk], &s_kv[0][kk * 16], 136);
      }
    }
    __syncthreads();
  }

  const int r_lane = lane >> 1;
  const int h_lane = lane & 1;
  const int c64 = h_lane * 64;
  const int c8 = h_lane * 8;
#pragma unroll
  for (int j = 0; j < 64; j += 4) {
    *reinterpret_cast<float4*>(&s_o[warp][r_lane][c64 + j]) = make_float4(0.f, 0.f, 0.f, 0.f);
  }
  __syncwarp();

  float m_r = -1e30f;
  float l_r = 0.0f;
  const float scale = 0.08838834764831845f;
  const int q_pos_r = start_pos + r_lane;

  for (int tile = tile_lo; tile < tile_hi; ++tile) {
    const int k_base = tile * 16;
#pragma unroll
    for (int pass = 0; pass < 2; ++pass) {
      const int idx = tid + pass * 128;
      const int c = idx >> 4;
      const int col8 = (idx & 15) << 3;
      const int gidx = k_base + c;
      if (gidx < n_ctx) {
        const int kpos = k_lo_min + gidx;
        const int rpos = (kv_ring_mask > 0) ? (kpos & kv_ring_mask) : kpos;
        *reinterpret_cast<int4*>(&s_kv[c][col8]) =
            *reinterpret_cast<const int4*>(k_cache + (static_cast<int64_t>(rpos) * KV_HEADS + hkv) * 128 + col8);
      } else if (gidx < total_k) {
        const int u = gidx - n_ctx;
        *reinterpret_cast<int4*>(&s_kv[c][col8]) =
            *reinterpret_cast<const int4*>(k_noise + (static_cast<int64_t>(u) * KV_HEADS + hkv) * 128 + col8);
      } else {
        *reinterpret_cast<int4*>(&s_kv[c][col8]) = make_int4(0, 0, 0, 0);
      }
    }
    __syncthreads();

    wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc_s;
    wmma::fill_fragment(acc_s, 0.0f);
#pragma unroll
    for (int kk = 0; kk < 8; ++kk) {
      wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::col_major> frag_k;
      wmma::load_matrix_sync(frag_k, &s_kv[0][kk * 16], 136);
      wmma::mma_sync(acc_s, frag_q[kk], frag_k, acc_s);
    }
    wmma::store_matrix_sync(&s_sc[warp][0][0], acc_s, 16, wmma::mem_row_major);
    __syncwarp();

    float scv[8];
    float m_loc = -1e30f;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      const int gidx = k_base + c8 + j;
      float v = -1e30f;
      if (r_lane < B && gidx < total_k) {
        bool valid = true;
        if (gidx < n_ctx) {
          const int kpos = k_lo_min + gidx;
          if (kpos < q_pos_r - (sliding_window - 1) || kpos >= q_pos_r + sliding_window) valid = false;
        }
        if (valid) v = s_sc[warp][r_lane][c8 + j] * scale;
      }
      scv[j] = v;
      m_loc = fmaxf(m_loc, v);
    }
    const float m_tile = fmaxf(m_loc, __shfl_xor_sync(0xffffffffu, m_loc, 1));
    const float m_new = fmaxf(m_r, m_tile);
    const float alpha = (l_r > 0.0f) ? __expf(m_r - m_new) : 0.0f;
    float l_loc = 0.0f;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      const float p = (scv[j] > -1e29f) ? __expf(scv[j] - m_new) : 0.0f;
      l_loc += p;
      s_p[warp][r_lane][c8 + j] = __float2half_rn(p);
    }
    const float l_tile = l_loc + __shfl_xor_sync(0xffffffffu, l_loc, 1);
    l_r = l_r * alpha + l_tile;
    m_r = m_new;
    if (h_lane == 0) s_alpha[warp][r_lane] = alpha;

    __syncthreads();

#pragma unroll
    for (int pass = 0; pass < 2; ++pass) {
      const int idx = tid + pass * 128;
      const int c = idx >> 4;
      const int col8 = (idx & 15) << 3;
      const int gidx = k_base + c;
      if (gidx < n_ctx) {
        const int kpos = k_lo_min + gidx;
        const int rpos = (kv_ring_mask > 0) ? (kpos & kv_ring_mask) : kpos;
        *reinterpret_cast<int4*>(&s_kv[c][col8]) =
            *reinterpret_cast<const int4*>(v_cache + (static_cast<int64_t>(rpos) * KV_HEADS + hkv) * 128 + col8);
      } else if (gidx < total_k) {
        const int u = gidx - n_ctx;
        *reinterpret_cast<int4*>(&s_kv[c][col8]) =
            *reinterpret_cast<const int4*>(v_noise + (static_cast<int64_t>(u) * KV_HEADS + hkv) * 128 + col8);
      } else {
        *reinterpret_cast<int4*>(&s_kv[c][col8]) = make_int4(0, 0, 0, 0);
      }
    }
    __syncthreads();

    const float a_r = s_alpha[warp][r_lane];
#pragma unroll
    for (int j = 0; j < 64; j += 4) {
      float4 ov = *reinterpret_cast<const float4*>(&s_o[warp][r_lane][c64 + j]);
      ov.x *= a_r; ov.y *= a_r; ov.z *= a_r; ov.w *= a_r;
      *reinterpret_cast<float4*>(&s_o[warp][r_lane][c64 + j]) = ov;
    }
    __syncwarp();

    wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> frag_p;
    wmma::load_matrix_sync(frag_p, &s_p[warp][0][0], 16);
#pragma unroll
    for (int nn = 0; nn < 8; ++nn) {
      wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::row_major> frag_v;
      wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc_o;
      wmma::load_matrix_sync(frag_v, &s_kv[0][nn * 16], 136);
      wmma::load_matrix_sync(acc_o, &s_o[warp][0][nn * 16], 132, wmma::mem_row_major);
      wmma::mma_sync(acc_o, frag_p, frag_v, acc_o);
      wmma::store_matrix_sync(&s_o[warp][0][nn * 16], acc_o, 132, wmma::mem_row_major);
    }
    __syncthreads();
  }

  if (r_lane < B) {
    const int64_t o_base = ((static_cast<int64_t>(sp) * Q_HEADS + hq) * 16 + r_lane) * 128;
#pragma unroll
    for (int j = 0; j < 64; j += 4) {
      *reinterpret_cast<float4*>(part_buf + o_base + c64 + j) =
          *reinterpret_cast<const float4*>(&s_o[warp][r_lane][c64 + j]);
    }
    if (h_lane == 0) {
      const int64_t ml_off = (static_cast<int64_t>(sp) * Q_HEADS + hq) * 16 + r_lane;
      part_m[ml_off] = m_r;
      part_l[ml_off] = l_r;
    }
  }
#else
  (void)q_all_b0; (void)k_cache_pool; (void)v_cache_pool; (void)kv_slot_stride;
  (void)k_noise_b0; (void)v_noise_b0; (void)B; (void)ctrl; (void)sliding_window; (void)part_buf_b0;
  (void)kv_ring_mask;
  __trap();
#endif
}

template <int SPLIT_KV, int Q_HEADS>
__global__ void d2_gqa_flash_reduce_batch_kernel(const float* __restrict__ part_buf_b0, int B, int n_batch,
                                                 __half* __restrict__ out_all_b0) {
  const int hq = static_cast<int>(blockIdx.x);
  const int t = static_cast<int>(blockIdx.y);
  const int b = static_cast<int>(blockIdx.z);
  const int d = static_cast<int>(threadIdx.x);
  if (b >= n_batch || hq >= Q_HEADS || t >= B || d >= 128) return;

  constexpr int64_t kPartStride = static_cast<int64_t>(SPLIT_KV) * Q_HEADS * 16 * 130;
  constexpr int64_t kPartOElems = static_cast<int64_t>(SPLIT_KV) * Q_HEADS * 16 * 128;
  constexpr int64_t kPartMLElems = static_cast<int64_t>(SPLIT_KV) * Q_HEADS * 16;
  const float* part_buf = part_buf_b0 + static_cast<int64_t>(b) * kPartStride;
  const float* part_m = part_buf + kPartOElems;
  const float* part_l = part_buf + kPartOElems + kPartMLElems;
  __half* out_all = out_all_b0 + static_cast<int64_t>(b * B) * Q_HEADS * 128;

  float ms[SPLIT_KV], ls[SPLIT_KV];
  float m_all = -1e30f;
#pragma unroll
  for (int sp = 0; sp < SPLIT_KV; ++sp) {
    const int64_t ml_off = (static_cast<int64_t>(sp) * Q_HEADS + hq) * 16 + t;
    ms[sp] = part_m[ml_off];
    ls[sp] = part_l[ml_off];
    if (ls[sp] > 0.0f) m_all = fmaxf(m_all, ms[sp]);
  }
  float num = 0.0f, den = 0.0f;
#pragma unroll
  for (int sp = 0; sp < SPLIT_KV; ++sp) {
    if (ls[sp] > 0.0f) {
      const float fac = __expf(ms[sp] - m_all);
      const int64_t o_off = ((static_cast<int64_t>(sp) * Q_HEADS + hq) * 16 + t) * 128 + d;
      num = fmaf(part_buf[o_off], fac, num);
      den = fmaf(ls[sp], fac, den);
    }
  }
  const float out_val = (den > 0.0f) ? (num / den) : 0.0f;
  out_all[(static_cast<int64_t>(t) * Q_HEADS + hq) * 128 + d] = __float2half_rn(out_val);
}

// Fast Multi-Row Q6_K LM-Head GEMV (reads Q6_K output.weight ONCE for all M rows, M <= MAX_M).
template <int MAX_M>
__global__ void d2_q6k_lmhead_kernel(const uint8_t* __restrict__ w_q6k, int V_out,
                                     const __half* __restrict__ x_f16, int M,
                                     float* __restrict__ logits_out) {
  __shared__ alignas(16) __half s_x[MAX_M][512];
  const int tid = static_cast<int>(threadIdx.x);
  const int lane = tid & 31;
  const int warp = tid >> 5;
  const int row = static_cast<int>(blockIdx.x) * 4 + warp;

  float acc[MAX_M];
#pragma unroll
  for (int m = 0; m < MAX_M; ++m) acc[m] = 0.0f;

  const uint8_t* wrow = (row < V_out) ? (w_q6k + static_cast<int64_t>(row) * 2100) : nullptr;

  for (int chunk = 0; chunk < 5; ++chunk) {
    const int col_base = chunk * 512;
    for (int m = 0; m < M; ++m) {
      const uint2* src = reinterpret_cast<const uint2*>(x_f16 + static_cast<int64_t>(m) * 2560 + col_base);
      uint2* dst = reinterpret_cast<uint2*>(&s_x[m][0]);
      dst[tid] = src[tid];
    }
    __syncthreads();

    if (wrow) {
#pragma unroll
      for (int sb_local = 0; sb_local < 2; ++sb_local) {
        const int sb = chunk * 2 + sb_local;
        const uint8_t* b = wrow + sb * 210;
        const uint16_t d16 = static_cast<uint16_t>(b[208]) | (static_cast<uint16_t>(b[209]) << 8);
        const float d = __half2float(*reinterpret_cast<const __half*>(&d16));
        const int x_sb = sb_local * 256;

#pragma unroll
        for (int n = 0; n < 2; ++n) {
          const uint8_t ql0 = b[64 * n + lane];
          const uint8_t ql1 = b[64 * n + 32 + lane];
          const uint8_t qh = b[128 + 32 * n + lane];
          const int sc_off = 192 + 8 * n + (lane >= 16 ? 1 : 0);
          const float s0 = d * static_cast<float>(static_cast<int8_t>(b[sc_off + 0]));
          const float s1 = d * static_cast<float>(static_cast<int8_t>(b[sc_off + 2]));
          const float s2 = d * static_cast<float>(static_cast<int8_t>(b[sc_off + 4]));
          const float s3 = d * static_cast<float>(static_cast<int8_t>(b[sc_off + 6]));
          const float w0 = s0 * static_cast<float>(static_cast<int>((ql0 & 0xFu) | (((qh >> 0) & 3u) << 4)) - 32);
          const float w1 = s1 * static_cast<float>(static_cast<int>((ql1 & 0xFu) | (((qh >> 2) & 3u) << 4)) - 32);
          const float w2 = s2 * static_cast<float>(static_cast<int>((ql0 >> 4)  | (((qh >> 4) & 3u) << 4)) - 32);
          const float w3 = s3 * static_cast<float>(static_cast<int>((ql1 >> 4)  | (((qh >> 6) & 3u) << 4)) - 32);
          const int c0 = x_sb + 128 * n + lane;
#pragma unroll
          for (int m = 0; m < MAX_M; ++m) {
            if (m < M) {
              float a = acc[m];
              a = fmaf(w0, __half2float(s_x[m][c0 + 0]), a);
              a = fmaf(w1, __half2float(s_x[m][c0 + 32]), a);
              a = fmaf(w2, __half2float(s_x[m][c0 + 64]), a);
              a = fmaf(w3, __half2float(s_x[m][c0 + 96]), a);
              acc[m] = a;
            }
          }
        }
      }
    }
    __syncthreads();
  }

  if (row < V_out) {
#pragma unroll
    for (int m = 0; m < MAX_M; ++m) {
      if (m < M) {
        float v = acc[m];
        for (int off = 16; off > 0; off >>= 1) v += __shfl_down_sync(0xffffffffu, v, off);
        if (lane == 0) logits_out[static_cast<int64_t>(m) * V_out + row] = v;
      }
    }
  }
}

// Fast Multi-Row Q8_0 GEMV for optional Q8_0 draft layer weights (16-byte coalesced int4 loads).
template <int MAX_M>
__global__ void d2_q8_gemv_kernel(const int8_t* __restrict__ w_qs,
                                  const __half* __restrict__ w_sc,
                                  int N, int K,
                                  const __half* __restrict__ x_f16, int M,
                                  float* __restrict__ y_f32) {
  __shared__ alignas(16) __half s_x[MAX_M][512];
  const int tid = static_cast<int>(threadIdx.x);
  const int lane = tid & 31;
  const int warp = tid >> 5;
  const int row = static_cast<int>(blockIdx.x) * 4 + warp;

  float acc[MAX_M];
#pragma unroll
  for (int m = 0; m < MAX_M; ++m) acc[m] = 0.0f;

  const int n_chunks = K / 512;
  const int n_grp = K >> 5;
  const int8_t* wrow = (row < N) ? (w_qs + static_cast<int64_t>(row) * K) : nullptr;
  const __half* srow = (row < N) ? (w_sc + static_cast<int64_t>(row) * n_grp) : nullptr;

  for (int ch = 0; ch < n_chunks; ++ch) {
    const int cbase = ch * 512;
    for (int m = 0; m < M; ++m) {
      const uint2* src = reinterpret_cast<const uint2*>(x_f16 + static_cast<int64_t>(m) * K + cbase);
      uint2* dst = reinterpret_cast<uint2*>(&s_x[m][0]);
      dst[tid] = src[tid];
    }
    __syncthreads();

    if (wrow) {
      const int g_local = lane >> 1;      // 0..15
      const int off16 = (lane & 1) << 4;  // 0 or 16
      const float sc = __half2float(srow[ch * 16 + g_local]);
      const int4 qv = *reinterpret_cast<const int4*>(wrow + cbase + g_local * 32 + off16);
      const int8_t* qb = reinterpret_cast<const int8_t*>(&qv);
      const int xc = g_local * 32 + off16;
#pragma unroll
      for (int m = 0; m < MAX_M; ++m) {
        if (m < M) {
          float s = 0.0f;
#pragma unroll
          for (int k = 0; k < 16; ++k) {
            s = fmaf(static_cast<float>(qb[k]), __half2float(s_x[m][xc + k]), s);
          }
          acc[m] = fmaf(s, sc, acc[m]);
        }
      }
    }
    __syncthreads();
  }

  if (row < N) {
#pragma unroll
    for (int m = 0; m < MAX_M; ++m) {
      if (m < M) {
        float v = acc[m];
        for (int off = 16; off > 0; off >>= 1) v += __shfl_down_sync(0xffffffffu, v, off);
        if (lane == 0) y_f32[static_cast<int64_t>(m) * N + row] = v;
      }
    }
  }
}

// ---- Volta sm_70 Direct-Register mma.m8n8k4 Q8_0 (0 weight SMEM, 0 __syncwarp, 16B coalesced uint4 loads!) -----------
__device__ __forceinline__ void d2_mma_m8n8k4(float (&d)[8], uint32_t a0, uint32_t a1, uint32_t b0, uint32_t b1,
                                              const float (&c)[8]) {
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ == 700
  asm volatile(
      "mma.sync.aligned.m8n8k4.row.col.f32.f16.f16.f32 {%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9}, {%10,%11}, "
      "{%12,%13,%14,%15,%16,%17,%18,%19};\n"
      : "=f"(d[0]), "=f"(d[1]), "=f"(d[2]), "=f"(d[3]), "=f"(d[4]), "=f"(d[5]), "=f"(d[6]), "=f"(d[7])
      : "r"(a0), "r"(a1), "r"(b0), "r"(b1),
        "f"(c[0]), "f"(c[1]), "f"(c[2]), "f"(c[3]), "f"(c[4]), "f"(c[5]), "f"(c[6]), "f"(c[7]));
#else
  // Fallback for non-sm_70 build targets (never hit on V100 sm_70)
  const int lane = threadIdx.x & 31;
  const int src_r0 = lane & 0x1d, src_r1 = src_r0 | 2;
  const uint32_t ar0_0 = __shfl_sync(0xffffffffu, a0, src_r0), ar0_1 = __shfl_sync(0xffffffffu, a1, src_r0);
  const uint32_t ar1_0 = __shfl_sync(0xffffffffu, a0, src_r1), ar1_1 = __shfl_sync(0xffffffffu, a1, src_r1);
  const float2 fa0_0 = __half22float2(*reinterpret_cast<const __half2*>(&ar0_0));
  const float2 fa0_1 = __half22float2(*reinterpret_cast<const __half2*>(&ar0_1));
  const float2 fa1_0 = __half22float2(*reinterpret_cast<const __half2*>(&ar1_0));
  const float2 fa1_1 = __half22float2(*reinterpret_cast<const __half2*>(&ar1_1));
#pragma unroll
  for (int ci = 0; ci < 4; ++ci) {
    const int src_c = (lane & 0x0e) | (ci & 1) | ((ci & 2) << 3);
    const uint32_t bc0 = __shfl_sync(0xffffffffu, b0, src_c), bc1 = __shfl_sync(0xffffffffu, b1, src_c);
    const float2 fb0 = __half22float2(*reinterpret_cast<const __half2*>(&bc0));
    const float2 fb1 = __half22float2(*reinterpret_cast<const __half2*>(&bc1));
    const int idx0 = (ci & 1) + ((ci & 2) << 1), idx1 = idx0 + 2;
    d[idx0] = c[idx0] + fa0_0.x * fb0.x + fa0_0.y * fb0.y + fa0_1.x * fb1.x + fa0_1.y * fb1.y;
    d[idx1] = c[idx1] + fa1_0.x * fb0.x + fa1_0.y * fb0.y + fa1_1.x * fb1.x + fa1_1.y * fb1.y;
  }
#endif
}

// Exact zero-cancellation int8->scaled-half2: raw = 1024 + (q+128), h_int = raw - 1152 = exact q in [-127..127], h = h_int * sc!
__device__ __forceinline__ uint32_t d2_code2_i8_sc(uint32_t qv_xor80, uint32_t sel, __half2 sc2) {
  const uint32_t raw = __byte_perm(qv_xor80, 0x64646464u, sel);
  const uint32_t c1152 = 0x64806480u;
  const __half2 h_int = __hsub2(*reinterpret_cast<const __half2*>(&raw), *reinterpret_cast<const __half2*>(&c1152));
  const __half2 h = __hmul2(h_int, sc2);
  return *reinterpret_cast<const uint32_t*>(&h);
}

// On GeForce/Workstation sm_86/89/120, f16-accumulate HMMA runs at 2x throughput of f32-accumulate HMMA.
// Folding per 64-K tile into FP32 prevents FP16 accumulation drift while keeping sm_80/90/100 on full-rate f32-acc.
__device__ __forceinline__ constexpr bool d2_use_f16_acc_mma() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  return vx::gpu::device_arch_traits().prefer_imma_over_hmma_f32;
#else
  return false;
#endif
}

__device__ __forceinline__ void d2_fold_h2_to_f32(float (&acc)[4], uint32_t h0, uint32_t h1) {
  const float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&h0));
  const float2 f1 = __half22float2(*reinterpret_cast<const __half2*>(&h1));
  acc[0] += f0.x;
  acc[1] += f0.y;
  acc[2] += f1.x;
  acc[3] += f1.y;
}

// Exact Q4_1 nibble pair (low nibble -> lo half, high nibble -> hi half) -> scaled+shifted half2 direct-in-register!
__device__ __forceinline__ uint32_t d2_code2_q4_sm(uint32_t b, __half2 sc2, __half2 mn2) {
  const uint32_t raw = 0x64006400u | (b & 0x0Fu) | ((b & 0xF0u) << 12);
  const uint32_t c1024 = 0x64006400u;
  const __half2 h_int = __hsub2(*reinterpret_cast<const __half2*>(&raw), *reinterpret_cast<const __half2*>(&c1024));
  const __half2 h = __hfma2(h_int, sc2, mn2);
  return *reinterpret_cast<const uint32_t*>(&h);
}

// Pack [N, K] FP16 -> lane-native Volta mma.m8n8k4 Q8_0 (K % 64 == 0, N % 8 == 0):
//   w_qs:  [N/8, K/64, 32, 16] uint8_t (pre-xored 0x80 -> 1 coalesced 16B uint4/lane covering 64 K-cols!)
//   w_sc2: [N/8, K/64, 8]      __half2 ({sc_even_32, sc_odd_32} per row, exact same byte size as [N/16, K/32, 16] __half!)
__global__ void d2_pack_f16_to_q8_mma64_kernel(const __half* __restrict__ w_f16, int N, int K,
                                               uint8_t* __restrict__ w_qs, __half2* __restrict__ w_sc2) {
  const int nt8 = static_cast<int>(blockIdx.x); // 0 .. N/8 - 1
  const int k64 = static_cast<int>(blockIdx.y); // 0 .. K/64 - 1
  const int r   = static_cast<int>(threadIdx.x >> 5); // 0..7 (8 warps = 256 threads)
  const int c   = static_cast<int>(threadIdx.x & 31); // 0..31
  const int K64 = K >> 6;
  const int64_t tile64 = static_cast<int64_t>(nt8) * K64 + k64;
  __half sc_pair[2];
#pragma unroll
  for (int sub = 0; sub < 2; ++sub) {
    const float v = __half2float(w_f16[static_cast<int64_t>(nt8 * 8 + r) * K + k64 * 64 + sub * 32 + c]);
    float amax = fabsf(v);
    for (int off = 16; off > 0; off >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, off));
    const float d = amax / 127.0f;
    const float inv = (d > 0.0f) ? (1.0f / d) : 0.0f;
    int q = __float2int_rn(v * inv);
    if (q > 127) q = 127;
    if (q < -127) q = -127;
    const uint8_t qu = static_cast<uint8_t>(static_cast<int8_t>(q)) ^ 0x80u;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    // Native Ampere+ m16n8k16 B-fragment lane layout (A=X[16x16], B=W[8x16] col-major):
    // lane = (r << 2) | t, word_idx = (sub << 1) | (c >> 4), byte_in_word = ((c16 >> 3) << 1) | (c16 & 1).
    const int c16 = c & 15;
    const int t = (c16 & 7) >> 1;
    const int lane = (r << 2) | t;
    const int word_idx = (sub << 1) | (c >> 4);
    const int biw = ((c16 >> 3) << 1) | (c16 & 1);
    w_qs[tile64 * 512 + lane * 16 + (word_idx << 2) + biw] = qu;
#else
    const int lane = ((r >> 2) << 4) | ((c >> 3) << 2) | (r & 3);
    const int bi   = c & 7;
    w_qs[tile64 * 512 + lane * 16 + sub * 8 + bi] = qu;
#endif
    sc_pair[sub] = __float2half_rn(d);
  }
  if (c == 0) w_sc2[tile64 * 8 + r] = __halves2half2(sc_pair[0], sc_pair[1]);
}

// Direct-Register Q8_0 Tensor Core GEMM:
//   - sm_80+ (Ampere/Ada/Hopper/Blackwell): native mma.m16n8k16 + ldmatrix.x4 + cp.async.cg (4 accum regs, 0 shuffle reduce!).
//   - sm_70  (Volta): native mma.m8n8k4 direct-reg path with HALF_M=true specializing M<=8.
//   - Supports arbitrary M via blockIdx.y * M_TILE (16 rows when HALF_M=false, 8 rows when HALF_M=true).
template <int WARPS, int K_CHUNK, bool OUT_F16, int SPLIT_K, bool HALF_M = false>
__global__ void __launch_bounds__(WARPS * 32)
d2_q8_mma64_kernel(const uint8_t* __restrict__ w_qs,
                   const __half2* __restrict__ w_sc2,
                   int N, int K,
                   const __half* __restrict__ X, int M,
                   float* __restrict__ y_f32,
                   __half* __restrict__ y_f16) {
  constexpr int M_TILE = HALF_M ? 8 : 16;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  constexpr int KCP = K_CHUNK + 8;  // 1-way conflict-free stride for sm_80+ ldmatrix.m8n8.x4
#else
  constexpr int KCP = K_CHUNK + 16; // bank-conflict-minimized stride for sm_70 (rr, qp) uint4
#endif
  __shared__ alignas(16) __half xsm[M_TILE * KCP];

  const int tid    = static_cast<int>(threadIdx.x);
  const int lane   = tid & 31;
  const int warp   = tid >> 5;
  const int nt8    = static_cast<int>(blockIdx.x) * WARPS + warp;
  const int m_base = static_cast<int>(blockIdx.y) * M_TILE;
  const int NT8    = N >> 3;
  const int K64    = K >> 6;

  const int k64_begin = (SPLIT_K > 1) ? ((K64 * static_cast<int>(blockIdx.z)) / SPLIT_K) : 0;
  const int k64_end   = (SPLIT_K > 1) ? ((K64 * (static_cast<int>(blockIdx.z) + 1)) / SPLIT_K) : K64;

  constexpr int n_threads = WARPS * 32;
  constexpr int k64_chunk = K_CHUNK >> 6;

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  const int g = lane >> 2;
  const int t = lane & 3;
  const int t_row = HALF_M ? (lane & 7) : (lane & 15);
  const int t_col = (lane >> 4) << 3;
  float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};

  for (int c0 = k64_begin; c0 < k64_end; c0 += k64_chunk) {
    const int c1 = min(c0 + k64_chunk, k64_end);
    const int nc = c1 - c0;
    const int k_base = c0 << 6;
    const int k_len8 = nc << 3;
    const int tot_vec = M_TILE * k_len8;
#pragma unroll 2
    for (int idx = tid; idx < tot_vec; idx += n_threads) {
      const int r = idx / k_len8;
      const int c8 = idx - r * k_len8;
      const int m_g = m_base + r;
      const __half* src = X + static_cast<int64_t>(m_g < M ? m_g : 0) * K + k_base + (c8 << 3);
      vx::gpu::cp_async_cg_16B_pred(xsm + r * KCP + (c8 << 3), src, m_g < M);
    }
    vx::gpu::cp_async_wait_all();
    __syncthreads();

    if (nt8 < NT8 && nc > 0) {
      const int64_t tile = static_cast<int64_t>(nt8) * K64 + c0;
      const uint4* wp = reinterpret_cast<const uint4*>(w_qs + tile * 512) + lane;
      const __half2* sp = w_sc2 + tile * 8 + g;
      const __half* xm_row = xsm + t_row * KCP + t_col;

      uint4 qv_cur = __ldg(wp);
      __half2 sc_cur = __ldg(sp);
#pragma unroll 1
      for (int j = 0; j < nc; ++j) {
        uint4 qv_nxt{};
        __half2 sc_nxt{};
        if (j + 1 < nc) {
          qv_nxt = __ldg(wp + (j + 1) * 32);
          sc_nxt = __ldg(sp + (j + 1) * 8);
        }
        const __half* xj = xm_row + (j << 6);
        {
          const __half2 s2 = __low2half2(sc_cur);
          uint32_t a[4];
          vx::gpu::ldmatrix_m8n8_x4_b16(a, xj);
          const uint32_t b0 = d2_code2_i8_sc(qv_cur.x, 0x4140u, s2);
          const uint32_t b1 = d2_code2_i8_sc(qv_cur.x, 0x4342u, s2);
          vx::gpu::mma_m16n8k16_f32_f16(acc[0], acc[1], acc[2], acc[3], a[0], a[1], a[2], a[3], b0, b1);

          vx::gpu::ldmatrix_m8n8_x4_b16(a, xj + 16);
          const uint32_t b2 = d2_code2_i8_sc(qv_cur.y, 0x4140u, s2);
          const uint32_t b3 = d2_code2_i8_sc(qv_cur.y, 0x4342u, s2);
          vx::gpu::mma_m16n8k16_f32_f16(acc[0], acc[1], acc[2], acc[3], a[0], a[1], a[2], a[3], b2, b3);
        }
        {
          const __half2 s2 = __high2half2(sc_cur);
          uint32_t a[4];
          vx::gpu::ldmatrix_m8n8_x4_b16(a, xj + 32);
          const uint32_t b0 = d2_code2_i8_sc(qv_cur.z, 0x4140u, s2);
          const uint32_t b1 = d2_code2_i8_sc(qv_cur.z, 0x4342u, s2);
          vx::gpu::mma_m16n8k16_f32_f16(acc[0], acc[1], acc[2], acc[3], a[0], a[1], a[2], a[3], b0, b1);

          vx::gpu::ldmatrix_m8n8_x4_b16(a, xj + 48);
          const uint32_t b2 = d2_code2_i8_sc(qv_cur.w, 0x4140u, s2);
          const uint32_t b3 = d2_code2_i8_sc(qv_cur.w, 0x4342u, s2);
          vx::gpu::mma_m16n8k16_f32_f16(acc[0], acc[1], acc[2], acc[3], a[0], a[1], a[2], a[3], b2, b3);
        }
        qv_cur = qv_nxt;
        sc_cur = sc_nxt;
      }
    }
    if (c1 < k64_end) __syncthreads();
  }

  if (nt8 < NT8) {
    const int row0 = nt8 * 8 + (t << 1);
    const int64_t sb_off = (SPLIT_K > 1) ? (static_cast<int64_t>(blockIdx.z) * M * N) : 0;
    const int t0 = m_base + g;
    if (t0 < M) {
      const int64_t idx0 = sb_off + static_cast<int64_t>(t0) * N + row0;
      if constexpr (SPLIT_K > 1) {
        y_f32[idx0] = acc[0];
        y_f32[idx0 + 1] = acc[1];
      } else if constexpr (OUT_F16) {
        y_f16[idx0] = __float2half_rn(acc[0]);
        y_f16[idx0 + 1] = __float2half_rn(acc[1]);
      } else {
        y_f32[idx0] = acc[0];
        y_f32[idx0 + 1] = acc[1];
      }
    }
    if constexpr (!HALF_M) {
      const int t1 = t0 + 8;
      if (t1 < M) {
        const int64_t idx0 = sb_off + static_cast<int64_t>(t1) * N + row0;
        if constexpr (SPLIT_K > 1) {
          y_f32[idx0] = acc[2];
          y_f32[idx0 + 1] = acc[3];
        } else if constexpr (OUT_F16) {
          y_f16[idx0] = __float2half_rn(acc[2]);
          y_f16[idx0 + 1] = __float2half_rn(acc[3]);
        } else {
          y_f32[idx0] = acc[2];
          y_f32[idx0 + 1] = acc[3];
        }
      }
    }
  }
#else
  const int h      = lane >> 4;
  const int qp     = (lane & 15) >> 2;
  const int t4     = lane & 3;
  const int rr     = t4 + 4 * h;

  float acc0[8] = {};
  float acc1[HALF_M ? 1 : 8] = {};

  for (int c0 = k64_begin; c0 < k64_end; c0 += k64_chunk) {
    const int c1 = min(c0 + k64_chunk, k64_end);
    const int nc = c1 - c0;
    const int k_base = c0 << 6;
    const int k_len8 = nc << 3;
    const int tot_vec = M_TILE * k_len8;
#pragma unroll 2
    for (int idx = tid; idx < tot_vec; idx += n_threads) {
      const int r = idx / k_len8;
      const int c8 = idx - r * k_len8;
      const int m_g = m_base + r;
      int4 v = make_int4(0, 0, 0, 0);
      if (m_g < M) v = __ldg(reinterpret_cast<const int4*>(X + static_cast<int64_t>(m_g) * K + k_base) + c8);
      *reinterpret_cast<int4*>(xsm + r * KCP + (c8 << 3)) = v;
    }
    __syncthreads();

    if (nt8 < NT8 && nc > 0) {
      const int64_t tile = static_cast<int64_t>(nt8) * K64 + c0;
      const uint4* wp = reinterpret_cast<const uint4*>(w_qs + tile * 512) + lane;
      const __half2* sp = w_sc2 + tile * 8 + rr;
      const __half* xl0 = xsm + rr * KCP + (qp << 3);
      const __half* xl1 = HALF_M ? nullptr : (xsm + (rr + 8) * KCP + (qp << 3));

      uint4 qv_cur = __ldg(wp);
      __half2 sc_cur = __ldg(sp);
#pragma unroll 1
      for (int j = 0; j < nc; ++j) {
        uint4 qv_nxt;
        __half2 sc_nxt;
        if (j + 1 < nc) {
          qv_nxt = __ldg(wp + (j + 1) * 32);
          sc_nxt = __ldg(sp + (j + 1) * 8);
        }
        {
          const __half2 s2 = __low2half2(sc_cur);
          const uint32_t a0 = d2_code2_i8_sc(qv_cur.x, 0x4140u, s2);
          const uint32_t a1 = d2_code2_i8_sc(qv_cur.x, 0x4342u, s2);
          const uint32_t a2 = d2_code2_i8_sc(qv_cur.y, 0x4140u, s2);
          const uint32_t a3 = d2_code2_i8_sc(qv_cur.y, 0x4342u, s2);
          const uint4 bb0 = *reinterpret_cast<const uint4*>(xl0 + (j << 6));
          d2_mma_m8n8k4(acc0, a0, a1, bb0.x, bb0.y, acc0);
          d2_mma_m8n8k4(acc0, a2, a3, bb0.z, bb0.w, acc0);
          if constexpr (!HALF_M) {
            const uint4 bb1 = *reinterpret_cast<const uint4*>(xl1 + (j << 6));
            d2_mma_m8n8k4(acc1, a0, a1, bb1.x, bb1.y, acc1);
            d2_mma_m8n8k4(acc1, a2, a3, bb1.z, bb1.w, acc1);
          }
        }
        {
          const __half2 s2 = __high2half2(sc_cur);
          const uint32_t a0 = d2_code2_i8_sc(qv_cur.z, 0x4140u, s2);
          const uint32_t a1 = d2_code2_i8_sc(qv_cur.z, 0x4342u, s2);
          const uint32_t a2 = d2_code2_i8_sc(qv_cur.w, 0x4140u, s2);
          const uint32_t a3 = d2_code2_i8_sc(qv_cur.w, 0x4342u, s2);
          const uint4 bb0 = *reinterpret_cast<const uint4*>(xl0 + (j << 6) + 32);
          d2_mma_m8n8k4(acc0, a0, a1, bb0.x, bb0.y, acc0);
          d2_mma_m8n8k4(acc0, a2, a3, bb0.z, bb0.w, acc0);
          if constexpr (!HALF_M) {
            const uint4 bb1 = *reinterpret_cast<const uint4*>(xl1 + (j << 6) + 32);
            d2_mma_m8n8k4(acc1, a0, a1, bb1.x, bb1.y, acc1);
            d2_mma_m8n8k4(acc1, a2, a3, bb1.z, bb1.w, acc1);
          }
        }
        qv_cur = qv_nxt;
        sc_cur = sc_nxt;
      }
    }
    if (c1 < k64_end) __syncthreads();
  }

  if (nt8 < NT8) {
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      acc0[i] += __shfl_xor_sync(0xffffffffu, acc0[i], 4);
      acc0[i] += __shfl_xor_sync(0xffffffffu, acc0[i], 8);
      if constexpr (!HALF_M) {
        acc1[i] += __shfl_xor_sync(0xffffffffu, acc1[i], 4);
        acc1[i] += __shfl_xor_sync(0xffffffffu, acc1[i], 8);
      }
    }
    if (qp == 0) {
      const int row0 = nt8 * 8;
      const int64_t sb_off = (SPLIT_K > 1) ? (static_cast<int64_t>(blockIdx.z) * M * N) : 0;
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        const int r = row0 + (lane & 1) + (i & 2) + 4 * h;
        const int t0 = m_base + (i & 4) + (lane & 2) + (i & 1);
        if (t0 < M) {
          const int64_t idx0 = sb_off + static_cast<int64_t>(t0) * N + r;
          if constexpr (SPLIT_K > 1) y_f32[idx0] = acc0[i];
          else if constexpr (OUT_F16) y_f16[idx0] = __float2half_rn(acc0[i]);
          else y_f32[idx0] = acc0[i];
        }
        if constexpr (!HALF_M) {
          const int t1 = t0 + 8;
          if (t1 < M) {
            const int64_t idx1 = sb_off + static_cast<int64_t>(t1) * N + r;
            if constexpr (SPLIT_K > 1) y_f32[idx1] = acc1[i];
            else if constexpr (OUT_F16) y_f16[idx1] = __float2half_rn(acc1[i]);
            else y_f32[idx1] = acc1[i];
          }
        }
      }
    }
  }
#endif
}

// Fused gate_up MMA64 + FP32-intermediate SwiGLU (0 d_gu_f16 traffic, 0 extra regs, 5 fewer graph nodes!)
template <int K_CHUNK, bool HALF_M = false>
__global__ void __launch_bounds__(256)
d2_q8_mma64_swiglu_kernel(const uint8_t* __restrict__ w_qs,
                          const __half2* __restrict__ w_sc2,
                          int inter, int K,
                          const __half* __restrict__ X, int M,
                          __half* __restrict__ act_out) {
  constexpr int M_TILE = HALF_M ? 8 : 16;
  constexpr int SG_STRIDE = HALF_M ? 64 : 128;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  constexpr int KCP = K_CHUNK + 8;
#else
  constexpr int KCP = K_CHUNK + 16;
#endif
  __shared__ alignas(16) __half xsm[M_TILE * KCP];

  const int tid    = static_cast<int>(threadIdx.x);
  const int lane   = tid & 31;
  const int warp   = tid >> 5;   // 0..7
  const int half_w = warp >> 1;  // 0..3 (4 gate/up warp pairs)
  const int is_up  = warp & 1;   // 0=gate, 1=up
  const int nt8_g  = static_cast<int>(blockIdx.x) * 4 + half_w;
  const int NT8_I  = inter >> 3;
  const int nt8    = is_up ? (nt8_g + NT8_I) : nt8_g;
  const int m_base = static_cast<int>(blockIdx.y) * M_TILE;
  const int K64    = K >> 6;
  constexpr int k64_chunk = K_CHUNK >> 6;

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  const int g = lane >> 2;
  const int t = lane & 3;
  const int t_row = HALF_M ? (lane & 7) : (lane & 15);
  const int t_col = (lane >> 4) << 3;
  float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};

  for (int c0 = 0; c0 < K64; c0 += k64_chunk) {
    const int c1 = min(c0 + k64_chunk, K64);
    const int nc = c1 - c0;
    const int k_base = c0 << 6;
    const int k_len8 = nc << 3;
    const int tot_vec = M_TILE * k_len8;
#pragma unroll 2
    for (int idx = tid; idx < tot_vec; idx += 256) {
      const int r = idx / k_len8;
      const int c8 = idx - r * k_len8;
      const int m_g = m_base + r;
      const __half* src = X + static_cast<int64_t>(m_g < M ? m_g : 0) * K + k_base + (c8 << 3);
      vx::gpu::cp_async_cg_16B_pred(xsm + r * KCP + (c8 << 3), src, m_g < M);
    }
    vx::gpu::cp_async_wait_all();
    __syncthreads();

    if (nt8_g < NT8_I && nc > 0) {
      const int64_t tile = static_cast<int64_t>(nt8) * K64 + c0;
      const uint4* wp = reinterpret_cast<const uint4*>(w_qs + tile * 512) + lane;
      const __half2* sp = w_sc2 + tile * 8 + g;
      const __half* xm_row = xsm + t_row * KCP + t_col;

      uint4 qv_cur = __ldg(wp);
      __half2 sc_cur = __ldg(sp);
#pragma unroll 1
      for (int j = 0; j < nc; ++j) {
        uint4 qv_nxt{};
        __half2 sc_nxt{};
        if (j + 1 < nc) {
          qv_nxt = __ldg(wp + (j + 1) * 32);
          sc_nxt = __ldg(sp + (j + 1) * 8);
        }
        const __half* xj = xm_row + (j << 6);
        {
          const __half2 s2 = __low2half2(sc_cur);
          uint32_t a[4];
          vx::gpu::ldmatrix_m8n8_x4_b16(a, xj);
          const uint32_t b0 = d2_code2_i8_sc(qv_cur.x, 0x4140u, s2);
          const uint32_t b1 = d2_code2_i8_sc(qv_cur.x, 0x4342u, s2);
          vx::gpu::mma_m16n8k16_f32_f16(acc[0], acc[1], acc[2], acc[3], a[0], a[1], a[2], a[3], b0, b1);

          vx::gpu::ldmatrix_m8n8_x4_b16(a, xj + 16);
          const uint32_t b2 = d2_code2_i8_sc(qv_cur.y, 0x4140u, s2);
          const uint32_t b3 = d2_code2_i8_sc(qv_cur.y, 0x4342u, s2);
          vx::gpu::mma_m16n8k16_f32_f16(acc[0], acc[1], acc[2], acc[3], a[0], a[1], a[2], a[3], b2, b3);
        }
        {
          const __half2 s2 = __high2half2(sc_cur);
          uint32_t a[4];
          vx::gpu::ldmatrix_m8n8_x4_b16(a, xj + 32);
          const uint32_t b0 = d2_code2_i8_sc(qv_cur.z, 0x4140u, s2);
          const uint32_t b1 = d2_code2_i8_sc(qv_cur.z, 0x4342u, s2);
          vx::gpu::mma_m16n8k16_f32_f16(acc[0], acc[1], acc[2], acc[3], a[0], a[1], a[2], a[3], b0, b1);

          vx::gpu::ldmatrix_m8n8_x4_b16(a, xj + 48);
          const uint32_t b2 = d2_code2_i8_sc(qv_cur.w, 0x4140u, s2);
          const uint32_t b3 = d2_code2_i8_sc(qv_cur.w, 0x4342u, s2);
          vx::gpu::mma_m16n8k16_f32_f16(acc[0], acc[1], acc[2], acc[3], a[0], a[1], a[2], a[3], b2, b3);
        }
        qv_cur = qv_nxt;
        sc_cur = sc_nxt;
      }
    }
    __syncthreads();
  }

  float* s_gate = reinterpret_cast<float*>(xsm);
  const int r_loc0 = t << 1;
  if (nt8_g < NT8_I && !is_up) {
    float* sg = s_gate + half_w * SG_STRIDE;
    sg[g * 8 + r_loc0] = acc[0];
    sg[g * 8 + r_loc0 + 1] = acc[1];
    if constexpr (!HALF_M) {
      sg[(g + 8) * 8 + r_loc0] = acc[2];
      sg[(g + 8) * 8 + r_loc0 + 1] = acc[3];
    }
  }
  __syncthreads();
  if (nt8_g < NT8_I && is_up) {
    const float* sg = s_gate + half_w * SG_STRIDE;
    const int col0 = nt8_g * 8 + r_loc0;
    const int t0 = m_base + g;
    if (t0 < M) {
      const float g0 = sg[g * 8 + r_loc0];
      const float g1 = sg[g * 8 + r_loc0 + 1];
      act_out[static_cast<int64_t>(t0) * inter + col0] = __float2half_rn((g0 / (1.0f + __expf(-g0))) * acc[0]);
      act_out[static_cast<int64_t>(t0) * inter + col0 + 1] = __float2half_rn((g1 / (1.0f + __expf(-g1))) * acc[1]);
    }
    if constexpr (!HALF_M) {
      const int t1 = t0 + 8;
      if (t1 < M) {
        const float g2 = sg[(g + 8) * 8 + r_loc0];
        const float g3 = sg[(g + 8) * 8 + r_loc0 + 1];
        act_out[static_cast<int64_t>(t1) * inter + col0] = __float2half_rn((g2 / (1.0f + __expf(-g2))) * acc[2]);
        act_out[static_cast<int64_t>(t1) * inter + col0 + 1] = __float2half_rn((g3 / (1.0f + __expf(-g3))) * acc[3]);
      }
    }
  }
#else
  const int h      = lane >> 4;
  const int qp     = (lane & 15) >> 2;
  const int t4     = lane & 3;
  const int rr     = t4 + 4 * h;

  float acc0[8] = {};
  float acc1[HALF_M ? 1 : 8] = {};

  for (int c0 = 0; c0 < K64; c0 += k64_chunk) {
    const int c1 = min(c0 + k64_chunk, K64);
    const int nc = c1 - c0;
    const int k_base = c0 << 6;
    const int k_len8 = nc << 3;
    const int tot_vec = M_TILE * k_len8;
#pragma unroll 2
    for (int idx = tid; idx < tot_vec; idx += 256) {
      const int r = idx / k_len8;
      const int c8 = idx - r * k_len8;
      const int m_g = m_base + r;
      int4 v = make_int4(0, 0, 0, 0);
      if (m_g < M) v = __ldg(reinterpret_cast<const int4*>(X + static_cast<int64_t>(m_g) * K + k_base) + c8);
      *reinterpret_cast<int4*>(xsm + r * KCP + (c8 << 3)) = v;
    }
    __syncthreads();

    if (nt8_g < NT8_I && nc > 0) {
      const int64_t tile = static_cast<int64_t>(nt8) * K64 + c0;
      const uint4* wp = reinterpret_cast<const uint4*>(w_qs + tile * 512) + lane;
      const __half2* sp = w_sc2 + tile * 8 + rr;
      const __half* xl0 = xsm + rr * KCP + (qp << 3);
      const __half* xl1 = HALF_M ? nullptr : (xsm + (rr + 8) * KCP + (qp << 3));

      uint4 qv_cur = __ldg(wp);
      __half2 sc_cur = __ldg(sp);
#pragma unroll 1
      for (int j = 0; j < nc; ++j) {
        uint4 qv_nxt;
        __half2 sc_nxt;
        if (j + 1 < nc) {
          qv_nxt = __ldg(wp + (j + 1) * 32);
          sc_nxt = __ldg(sp + (j + 1) * 8);
        }
        {
          const __half2 s2 = __low2half2(sc_cur);
          const uint32_t a0 = d2_code2_i8_sc(qv_cur.x, 0x4140u, s2);
          const uint32_t a1 = d2_code2_i8_sc(qv_cur.x, 0x4342u, s2);
          const uint32_t a2 = d2_code2_i8_sc(qv_cur.y, 0x4140u, s2);
          const uint32_t a3 = d2_code2_i8_sc(qv_cur.y, 0x4342u, s2);
          const uint4 bb0 = *reinterpret_cast<const uint4*>(xl0 + (j << 6));
          d2_mma_m8n8k4(acc0, a0, a1, bb0.x, bb0.y, acc0);
          d2_mma_m8n8k4(acc0, a2, a3, bb0.z, bb0.w, acc0);
          if constexpr (!HALF_M) {
            const uint4 bb1 = *reinterpret_cast<const uint4*>(xl1 + (j << 6));
            d2_mma_m8n8k4(acc1, a0, a1, bb1.x, bb1.y, acc1);
            d2_mma_m8n8k4(acc1, a2, a3, bb1.z, bb1.w, acc1);
          }
        }
        {
          const __half2 s2 = __high2half2(sc_cur);
          const uint32_t a0 = d2_code2_i8_sc(qv_cur.z, 0x4140u, s2);
          const uint32_t a1 = d2_code2_i8_sc(qv_cur.z, 0x4342u, s2);
          const uint32_t a2 = d2_code2_i8_sc(qv_cur.w, 0x4140u, s2);
          const uint32_t a3 = d2_code2_i8_sc(qv_cur.w, 0x4342u, s2);
          const uint4 bb0 = *reinterpret_cast<const uint4*>(xl0 + (j << 6) + 32);
          d2_mma_m8n8k4(acc0, a0, a1, bb0.x, bb0.y, acc0);
          d2_mma_m8n8k4(acc0, a2, a3, bb0.z, bb0.w, acc0);
          if constexpr (!HALF_M) {
            const uint4 bb1 = *reinterpret_cast<const uint4*>(xl1 + (j << 6) + 32);
            d2_mma_m8n8k4(acc1, a0, a1, bb1.x, bb1.y, acc1);
            d2_mma_m8n8k4(acc1, a2, a3, bb1.z, bb1.w, acc1);
          }
        }
        qv_cur = qv_nxt;
        sc_cur = sc_nxt;
      }
    }
    __syncthreads();
  }

  float* s_gate = reinterpret_cast<float*>(xsm);
  if (nt8_g < NT8_I) {
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      acc0[i] += __shfl_xor_sync(0xffffffffu, acc0[i], 4);
      acc0[i] += __shfl_xor_sync(0xffffffffu, acc0[i], 8);
      if constexpr (!HALF_M) {
        acc1[i] += __shfl_xor_sync(0xffffffffu, acc1[i], 4);
        acc1[i] += __shfl_xor_sync(0xffffffffu, acc1[i], 8);
      }
    }
    if (!is_up && qp == 0) {
      float* sg = s_gate + half_w * SG_STRIDE;
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        const int r_loc = (lane & 1) + (i & 2) + 4 * h;
        const int t0_loc = (i & 4) + (lane & 2) + (i & 1);
        sg[t0_loc * 8 + r_loc] = acc0[i];
        if constexpr (!HALF_M) sg[(t0_loc + 8) * 8 + r_loc] = acc1[i];
      }
    }
  }
  __syncthreads();
  if (nt8_g < NT8_I && is_up && qp == 0) {
    const float* sg = s_gate + half_w * SG_STRIDE;
    const int col0 = nt8_g * 8;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      const int r_loc = (lane & 1) + (i & 2) + 4 * h;
      const int t0_loc = (i & 4) + (lane & 2) + (i & 1);
      const int t0 = m_base + t0_loc;
      if (t0 < M) {
        const float g = sg[t0_loc * 8 + r_loc];
        act_out[static_cast<int64_t>(t0) * inter + col0 + r_loc] = __float2half_rn((g / (1.0f + __expf(-g))) * acc0[i]);
      }
      if constexpr (!HALF_M) {
        const int t1 = t0 + 8;
        if (t1 < M) {
          const float g = sg[(t0_loc + 8) * 8 + r_loc];
          act_out[static_cast<int64_t>(t1) * inter + col0 + r_loc] = __float2half_rn((g / (1.0f + __expf(-g))) * acc1[i]);
        }
      }
    }
  }
#endif
}

// Single-pass M_TILE=32 weight-reuse MMA64 kernel (reads Q8 weights ONCE instead of TWICE for 16 < M <= 32!):
//   - sm_80+ (Ampere/Ada/Hopper/Blackwell): native mma.m16n8k16 + ldmatrix.x4 + cp.async.cg across two 16-row tiles.
//   - sm_70  (Volta): native mma.m8n8k4 across four 8-row tiles.
template <int WARPS, int K_CHUNK, bool OUT_F16, int SPLIT_K, int MIN_BLK = (WARPS == 8 ? 3 : 5), bool DYN_SMEM = false>
__global__ void __launch_bounds__(WARPS * 32, MIN_BLK)
d2_q8_mma64_m32_kernel(const uint8_t* __restrict__ w_qs,
                       const __half2* __restrict__ w_sc2,
                       int N, int K,
                       const __half* __restrict__ X, int M,
                       float* __restrict__ y_f32,
                       __half* __restrict__ y_f16) {
  constexpr int M_TILE = 32;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  constexpr int KCP = K_CHUNK + 8;
#else
  constexpr int KCP = K_CHUNK + 16;
#endif
  extern __shared__ __half dyn_xsm[];
  __shared__ alignas(16) __half stat_xsm[DYN_SMEM ? 1 : (M_TILE * KCP)];
  __half* xsm = DYN_SMEM ? dyn_xsm : stat_xsm;

  const int tid    = static_cast<int>(threadIdx.x);
  const int lane   = tid & 31;
  const int warp   = tid >> 5;
  const int nt8    = static_cast<int>(blockIdx.x) * WARPS + warp;
  const int m_base = static_cast<int>(blockIdx.y) * M_TILE;
  const int NT8    = N >> 3;
  const int K64    = K >> 6;

  const int k64_begin = (SPLIT_K > 1) ? ((K64 * static_cast<int>(blockIdx.z)) / SPLIT_K) : 0;
  const int k64_end   = (SPLIT_K > 1) ? ((K64 * (static_cast<int>(blockIdx.z) + 1)) / SPLIT_K) : K64;

  constexpr int n_threads = WARPS * 32;
  constexpr int k64_chunk = K_CHUNK >> 6;

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  const int g = lane >> 2;
  const int t = lane & 3;
  const int t_row = lane & 15;
  const int t_col = (lane >> 4) << 3;
  float acc0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
  float acc1[4] = {0.0f, 0.0f, 0.0f, 0.0f};

  for (int c0 = k64_begin; c0 < k64_end; c0 += k64_chunk) {
    const int c1 = min(c0 + k64_chunk, k64_end);
    const int nc = c1 - c0;
    const int k_base = c0 << 6;
    const int k_len8 = nc << 3;
    const int tot_vec = M_TILE * k_len8;
#pragma unroll 2
    for (int idx = tid; idx < tot_vec; idx += n_threads) {
      const int r = idx / k_len8;
      const int c8 = idx - r * k_len8;
      const int m_g = m_base + r;
      const __half* src = X + static_cast<int64_t>(m_g < M ? m_g : 0) * K + k_base + (c8 << 3);
      vx::gpu::cp_async_cg_16B_pred(xsm + r * KCP + (c8 << 3), src, m_g < M);
    }
    vx::gpu::cp_async_wait_all();
    __syncthreads();

    if (nt8 < NT8 && nc > 0) {
      const int64_t tile = static_cast<int64_t>(nt8) * K64 + c0;
      const uint4* wp = reinterpret_cast<const uint4*>(w_qs + tile * 512) + lane;
      const __half2* sp = w_sc2 + tile * 8 + g;
      const __half* xm_row0 = xsm + t_row * KCP + t_col;
      const __half* xm_row1 = xm_row0 + 16 * KCP;

      uint4 qv_cur = __ldg(wp);
      __half2 sc_cur = __ldg(sp);
#pragma unroll 1
      for (int j = 0; j < nc; ++j) {
        uint4 qv_nxt{};
        __half2 sc_nxt{};
        if (j + 1 < nc) {
          qv_nxt = __ldg(wp + (j + 1) * 32);
          sc_nxt = __ldg(sp + (j + 1) * 8);
        }
        const __half* xj0 = xm_row0 + (j << 6);
        const __half* xj1 = xm_row1 + (j << 6);
        uint32_t h00 = 0u, h01 = 0u, h10 = 0u, h11 = 0u;
        {
          const __half2 s2 = __low2half2(sc_cur);
          const uint32_t b0 = d2_code2_i8_sc(qv_cur.x, 0x4140u, s2);
          const uint32_t b1 = d2_code2_i8_sc(qv_cur.x, 0x4342u, s2);
          uint32_t a[4];
          vx::gpu::ldmatrix_m8n8_x4_b16(a, xj0);
          if constexpr (d2_use_f16_acc_mma()) {
            vx::gpu::mma_m16n8k16_f16_f16(h00, h01, a[0], a[1], a[2], a[3], b0, b1);
          } else {
            vx::gpu::mma_m16n8k16_f32_f16(acc0[0], acc0[1], acc0[2], acc0[3], a[0], a[1], a[2], a[3], b0, b1);
          }
          vx::gpu::ldmatrix_m8n8_x4_b16(a, xj1);
          if constexpr (d2_use_f16_acc_mma()) {
            vx::gpu::mma_m16n8k16_f16_f16(h10, h11, a[0], a[1], a[2], a[3], b0, b1);
          } else {
            vx::gpu::mma_m16n8k16_f32_f16(acc1[0], acc1[1], acc1[2], acc1[3], a[0], a[1], a[2], a[3], b0, b1);
          }

          const uint32_t b2 = d2_code2_i8_sc(qv_cur.y, 0x4140u, s2);
          const uint32_t b3 = d2_code2_i8_sc(qv_cur.y, 0x4342u, s2);
          vx::gpu::ldmatrix_m8n8_x4_b16(a, xj0 + 16);
          if constexpr (d2_use_f16_acc_mma()) {
            vx::gpu::mma_m16n8k16_f16_f16(h00, h01, a[0], a[1], a[2], a[3], b2, b3);
          } else {
            vx::gpu::mma_m16n8k16_f32_f16(acc0[0], acc0[1], acc0[2], acc0[3], a[0], a[1], a[2], a[3], b2, b3);
          }
          vx::gpu::ldmatrix_m8n8_x4_b16(a, xj1 + 16);
          if constexpr (d2_use_f16_acc_mma()) {
            vx::gpu::mma_m16n8k16_f16_f16(h10, h11, a[0], a[1], a[2], a[3], b2, b3);
          } else {
            vx::gpu::mma_m16n8k16_f32_f16(acc1[0], acc1[1], acc1[2], acc1[3], a[0], a[1], a[2], a[3], b2, b3);
          }
        }
        {
          const __half2 s2 = __high2half2(sc_cur);
          const uint32_t b0 = d2_code2_i8_sc(qv_cur.z, 0x4140u, s2);
          const uint32_t b1 = d2_code2_i8_sc(qv_cur.z, 0x4342u, s2);
          uint32_t a[4];
          vx::gpu::ldmatrix_m8n8_x4_b16(a, xj0 + 32);
          if constexpr (d2_use_f16_acc_mma()) {
            vx::gpu::mma_m16n8k16_f16_f16(h00, h01, a[0], a[1], a[2], a[3], b0, b1);
          } else {
            vx::gpu::mma_m16n8k16_f32_f16(acc0[0], acc0[1], acc0[2], acc0[3], a[0], a[1], a[2], a[3], b0, b1);
          }
          vx::gpu::ldmatrix_m8n8_x4_b16(a, xj1 + 32);
          if constexpr (d2_use_f16_acc_mma()) {
            vx::gpu::mma_m16n8k16_f16_f16(h10, h11, a[0], a[1], a[2], a[3], b0, b1);
          } else {
            vx::gpu::mma_m16n8k16_f32_f16(acc1[0], acc1[1], acc1[2], acc1[3], a[0], a[1], a[2], a[3], b0, b1);
          }

          const uint32_t b2 = d2_code2_i8_sc(qv_cur.w, 0x4140u, s2);
          const uint32_t b3 = d2_code2_i8_sc(qv_cur.w, 0x4342u, s2);
          vx::gpu::ldmatrix_m8n8_x4_b16(a, xj0 + 48);
          if constexpr (d2_use_f16_acc_mma()) {
            vx::gpu::mma_m16n8k16_f16_f16(h00, h01, a[0], a[1], a[2], a[3], b2, b3);
          } else {
            vx::gpu::mma_m16n8k16_f32_f16(acc0[0], acc0[1], acc0[2], acc0[3], a[0], a[1], a[2], a[3], b2, b3);
          }
          vx::gpu::ldmatrix_m8n8_x4_b16(a, xj1 + 48);
          if constexpr (d2_use_f16_acc_mma()) {
            vx::gpu::mma_m16n8k16_f16_f16(h10, h11, a[0], a[1], a[2], a[3], b2, b3);
          } else {
            vx::gpu::mma_m16n8k16_f32_f16(acc1[0], acc1[1], acc1[2], acc1[3], a[0], a[1], a[2], a[3], b2, b3);
          }
        }
        if constexpr (d2_use_f16_acc_mma()) {
          d2_fold_h2_to_f32(acc0, h00, h01);
          d2_fold_h2_to_f32(acc1, h10, h11);
        }
        qv_cur = qv_nxt;
        sc_cur = sc_nxt;
      }
    }
    if (c1 < k64_end) __syncthreads();
  }

  if (nt8 < NT8) {
    const int row0 = nt8 * 8 + (t << 1);
    const int64_t sb_off = (SPLIT_K > 1) ? (static_cast<int64_t>(blockIdx.z) * M * N) : 0;
    auto write_pair = [&](int m_row, float v0, float v1) {
      if (m_row < M) {
        const int64_t idx0 = sb_off + static_cast<int64_t>(m_row) * N + row0;
        if constexpr (SPLIT_K > 1) {
          y_f32[idx0] = v0;
          y_f32[idx0 + 1] = v1;
        } else if constexpr (OUT_F16) {
          y_f16[idx0] = __float2half_rn(v0);
          y_f16[idx0 + 1] = __float2half_rn(v1);
        } else {
          y_f32[idx0] = v0;
          y_f32[idx0 + 1] = v1;
        }
      }
    };
    write_pair(m_base + g, acc0[0], acc0[1]);
    write_pair(m_base + g + 8, acc0[2], acc0[3]);
    write_pair(m_base + g + 16, acc1[0], acc1[1]);
    write_pair(m_base + g + 24, acc1[2], acc1[3]);
  }
#else
  const int h      = lane >> 4;
  const int qp     = (lane & 15) >> 2;
  const int t4     = lane & 3;
  const int rr     = t4 + 4 * h;

  float acc0[8] = {};
  float acc1[8] = {};
  float acc2[8] = {};
  float acc3[8] = {};

  for (int c0 = k64_begin; c0 < k64_end; c0 += k64_chunk) {
    const int c1 = min(c0 + k64_chunk, k64_end);
    const int nc = c1 - c0;
    const int k_base = c0 << 6;
    const int k_len8 = nc << 3;
    const int tot_vec = M_TILE * k_len8;
#pragma unroll 2
    for (int idx = tid; idx < tot_vec; idx += n_threads) {
      const int r = idx / k_len8;
      const int c8 = idx - r * k_len8;
      const int m_g = m_base + r;
      int4 v = make_int4(0, 0, 0, 0);
      if (m_g < M) v = __ldg(reinterpret_cast<const int4*>(X + static_cast<int64_t>(m_g) * K + k_base) + c8);
      *reinterpret_cast<int4*>(xsm + r * KCP + (c8 << 3)) = v;
    }
    __syncthreads();

    if (nt8 < NT8 && nc > 0) {
      const int64_t tile = static_cast<int64_t>(nt8) * K64 + c0;
      const uint4* wp = reinterpret_cast<const uint4*>(w_qs + tile * 512) + lane;
      const __half2* sp = w_sc2 + tile * 8 + rr;
      const __half* xl0 = xsm + rr * KCP + (qp << 3);

      uint4 qv_cur = __ldg(wp);
      __half2 sc_cur = __ldg(sp);
#pragma unroll 1
      for (int j = 0; j < nc; ++j) {
        uint4 qv_nxt;
        __half2 sc_nxt;
        if (j + 1 < nc) {
          qv_nxt = __ldg(wp + (j + 1) * 32);
          sc_nxt = __ldg(sp + (j + 1) * 8);
        }
        {
          const __half2 s2 = __low2half2(sc_cur);
          const uint32_t a0 = d2_code2_i8_sc(qv_cur.x, 0x4140u, s2);
          const uint32_t a1 = d2_code2_i8_sc(qv_cur.x, 0x4342u, s2);
          const uint32_t a2 = d2_code2_i8_sc(qv_cur.y, 0x4140u, s2);
          const uint32_t a3 = d2_code2_i8_sc(qv_cur.y, 0x4342u, s2);
          const __half* xp = xl0 + (j << 6);
          uint4 bb = *reinterpret_cast<const uint4*>(xp);
          uint4 bb_n = *reinterpret_cast<const uint4*>(xp + 8 * KCP);
          d2_mma_m8n8k4(acc0, a0, a1, bb.x, bb.y, acc0);
          d2_mma_m8n8k4(acc0, a2, a3, bb.z, bb.w, acc0);
          bb = *reinterpret_cast<const uint4*>(xp + 16 * KCP);
          d2_mma_m8n8k4(acc1, a0, a1, bb_n.x, bb_n.y, acc1);
          d2_mma_m8n8k4(acc1, a2, a3, bb_n.z, bb_n.w, acc1);
          bb_n = *reinterpret_cast<const uint4*>(xp + 24 * KCP);
          d2_mma_m8n8k4(acc2, a0, a1, bb.x, bb.y, acc2);
          d2_mma_m8n8k4(acc2, a2, a3, bb.z, bb.w, acc2);
          d2_mma_m8n8k4(acc3, a0, a1, bb_n.x, bb_n.y, acc3);
          d2_mma_m8n8k4(acc3, a2, a3, bb_n.z, bb_n.w, acc3);
        }
        {
          const __half2 s2 = __high2half2(sc_cur);
          const uint32_t a0 = d2_code2_i8_sc(qv_cur.z, 0x4140u, s2);
          const uint32_t a1 = d2_code2_i8_sc(qv_cur.z, 0x4342u, s2);
          const uint32_t a2 = d2_code2_i8_sc(qv_cur.w, 0x4140u, s2);
          const uint32_t a3 = d2_code2_i8_sc(qv_cur.w, 0x4342u, s2);
          const __half* xp = xl0 + (j << 6) + 32;
          uint4 bb = *reinterpret_cast<const uint4*>(xp);
          uint4 bb_n = *reinterpret_cast<const uint4*>(xp + 8 * KCP);
          d2_mma_m8n8k4(acc0, a0, a1, bb.x, bb.y, acc0);
          d2_mma_m8n8k4(acc0, a2, a3, bb.z, bb.w, acc0);
          bb = *reinterpret_cast<const uint4*>(xp + 16 * KCP);
          d2_mma_m8n8k4(acc1, a0, a1, bb_n.x, bb_n.y, acc1);
          d2_mma_m8n8k4(acc1, a2, a3, bb_n.z, bb_n.w, acc1);
          bb_n = *reinterpret_cast<const uint4*>(xp + 24 * KCP);
          d2_mma_m8n8k4(acc2, a0, a1, bb.x, bb.y, acc2);
          d2_mma_m8n8k4(acc2, a2, a3, bb.z, bb.w, acc2);
          d2_mma_m8n8k4(acc3, a0, a1, bb_n.x, bb_n.y, acc3);
          d2_mma_m8n8k4(acc3, a2, a3, bb_n.z, bb_n.w, acc3);
        }
        qv_cur = qv_nxt;
        sc_cur = sc_nxt;
      }
    }
    if (c1 < k64_end) __syncthreads();
  }

  if (nt8 < NT8) {
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      acc0[i] += __shfl_xor_sync(0xffffffffu, acc0[i], 4);
      acc0[i] += __shfl_xor_sync(0xffffffffu, acc0[i], 8);
      acc1[i] += __shfl_xor_sync(0xffffffffu, acc1[i], 4);
      acc1[i] += __shfl_xor_sync(0xffffffffu, acc1[i], 8);
      acc2[i] += __shfl_xor_sync(0xffffffffu, acc2[i], 4);
      acc2[i] += __shfl_xor_sync(0xffffffffu, acc2[i], 8);
      acc3[i] += __shfl_xor_sync(0xffffffffu, acc3[i], 4);
      acc3[i] += __shfl_xor_sync(0xffffffffu, acc3[i], 8);
    }
    if (qp == 0) {
      const int row0 = nt8 * 8;
      const int64_t sb_off = (SPLIT_K > 1) ? (static_cast<int64_t>(blockIdx.z) * M * N) : 0;
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        const int r = row0 + (lane & 1) + (i & 2) + 4 * h;
        const int t0 = m_base + (i & 4) + (lane & 2) + (i & 1);
        if (t0 < M) {
          const int64_t idx0 = sb_off + static_cast<int64_t>(t0) * N + r;
          if constexpr (SPLIT_K > 1) y_f32[idx0] = acc0[i];
          else if constexpr (OUT_F16) y_f16[idx0] = __float2half_rn(acc0[i]);
          else y_f32[idx0] = acc0[i];
        }
        const int t1 = t0 + 8;
        if (t1 < M) {
          const int64_t idx1 = sb_off + static_cast<int64_t>(t1) * N + r;
          if constexpr (SPLIT_K > 1) y_f32[idx1] = acc1[i];
          else if constexpr (OUT_F16) y_f16[idx1] = __float2half_rn(acc1[i]);
          else y_f32[idx1] = acc1[i];
        }
        const int t2 = t0 + 16;
        if (t2 < M) {
          const int64_t idx2 = sb_off + static_cast<int64_t>(t2) * N + r;
          if constexpr (SPLIT_K > 1) y_f32[idx2] = acc2[i];
          else if constexpr (OUT_F16) y_f16[idx2] = __float2half_rn(acc2[i]);
          else y_f32[idx2] = acc2[i];
        }
        const int t3 = t0 + 24;
        if (t3 < M) {
          const int64_t idx3 = sb_off + static_cast<int64_t>(t3) * N + r;
          if constexpr (SPLIT_K > 1) y_f32[idx3] = acc3[i];
          else if constexpr (OUT_F16) y_f16[idx3] = __float2half_rn(acc3[i]);
          else y_f32[idx3] = acc3[i];
        }
      }
    }
  }
#endif
}

// Single-pass M_TILE=32 weight-reuse fused gate_up + SwiGLU kernel (dual-arch sm_80+ m16n8k16 & sm_70 m8n8k4!)
template <int K_CHUNK>
__global__ void __launch_bounds__(256, 3)
d2_q8_mma64_swiglu_m32_kernel(const uint8_t* __restrict__ w_qs,
                              const __half2* __restrict__ w_sc2,
                              int inter, int K,
                              const __half* __restrict__ X, int M,
                              __half* __restrict__ act_out) {
  constexpr int M_TILE = 32;
  constexpr int SG_STRIDE = 256;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  constexpr int KCP = K_CHUNK + 8;
#else
  constexpr int KCP = K_CHUNK + 16;
#endif
  static_assert(M_TILE * KCP * sizeof(__half) >= 4 * SG_STRIDE * sizeof(float), "xsm too small for s_gate");
  __shared__ alignas(16) __half xsm[M_TILE * KCP];

  const int tid    = static_cast<int>(threadIdx.x);
  const int lane   = tid & 31;
  const int warp   = tid >> 5;
  const int half_w = warp >> 1;
  const int is_up  = warp & 1;
  const int nt8_g  = static_cast<int>(blockIdx.x) * 4 + half_w;
  const int NT8_I  = inter >> 3;
  const int nt8    = is_up ? (nt8_g + NT8_I) : nt8_g;
  const int m_base = static_cast<int>(blockIdx.y) * M_TILE;
  const int K64    = K >> 6;
  constexpr int k64_chunk = K_CHUNK >> 6;

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  const int g = lane >> 2;
  const int t = lane & 3;
  const int t_row = lane & 15;
  const int t_col = (lane >> 4) << 3;
  float acc0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
  float acc1[4] = {0.0f, 0.0f, 0.0f, 0.0f};

  for (int c0 = 0; c0 < K64; c0 += k64_chunk) {
    const int c1 = min(c0 + k64_chunk, K64);
    const int nc = c1 - c0;
    const int k_base = c0 << 6;
    const int k_len8 = nc << 3;
    const int tot_vec = M_TILE * k_len8;
#pragma unroll 2
    for (int idx = tid; idx < tot_vec; idx += 256) {
      const int r = idx / k_len8;
      const int c8 = idx - r * k_len8;
      const int m_g = m_base + r;
      const __half* src = X + static_cast<int64_t>(m_g < M ? m_g : 0) * K + k_base + (c8 << 3);
      vx::gpu::cp_async_cg_16B_pred(xsm + r * KCP + (c8 << 3), src, m_g < M);
    }
    vx::gpu::cp_async_wait_all();
    __syncthreads();

    if (nt8_g < NT8_I && nc > 0) {
      const int64_t tile = static_cast<int64_t>(nt8) * K64 + c0;
      const uint4* wp = reinterpret_cast<const uint4*>(w_qs + tile * 512) + lane;
      const __half2* sp = w_sc2 + tile * 8 + g;
      const __half* xm_row0 = xsm + t_row * KCP + t_col;
      const __half* xm_row1 = xm_row0 + 16 * KCP;

      uint4 qv_cur = __ldg(wp);
      __half2 sc_cur = __ldg(sp);
#pragma unroll 1
      for (int j = 0; j < nc; ++j) {
        uint4 qv_nxt{};
        __half2 sc_nxt{};
        if (j + 1 < nc) {
          qv_nxt = __ldg(wp + (j + 1) * 32);
          sc_nxt = __ldg(sp + (j + 1) * 8);
        }
        const __half* xj0 = xm_row0 + (j << 6);
        const __half* xj1 = xm_row1 + (j << 6);
        uint32_t h00 = 0u, h01 = 0u, h10 = 0u, h11 = 0u;
        {
          const __half2 s2 = __low2half2(sc_cur);
          const uint32_t b0 = d2_code2_i8_sc(qv_cur.x, 0x4140u, s2);
          const uint32_t b1 = d2_code2_i8_sc(qv_cur.x, 0x4342u, s2);
          uint32_t a[4];
          vx::gpu::ldmatrix_m8n8_x4_b16(a, xj0);
          if constexpr (d2_use_f16_acc_mma()) {
            vx::gpu::mma_m16n8k16_f16_f16(h00, h01, a[0], a[1], a[2], a[3], b0, b1);
          } else {
            vx::gpu::mma_m16n8k16_f32_f16(acc0[0], acc0[1], acc0[2], acc0[3], a[0], a[1], a[2], a[3], b0, b1);
          }
          vx::gpu::ldmatrix_m8n8_x4_b16(a, xj1);
          if constexpr (d2_use_f16_acc_mma()) {
            vx::gpu::mma_m16n8k16_f16_f16(h10, h11, a[0], a[1], a[2], a[3], b0, b1);
          } else {
            vx::gpu::mma_m16n8k16_f32_f16(acc1[0], acc1[1], acc1[2], acc1[3], a[0], a[1], a[2], a[3], b0, b1);
          }

          const uint32_t b2 = d2_code2_i8_sc(qv_cur.y, 0x4140u, s2);
          const uint32_t b3 = d2_code2_i8_sc(qv_cur.y, 0x4342u, s2);
          vx::gpu::ldmatrix_m8n8_x4_b16(a, xj0 + 16);
          if constexpr (d2_use_f16_acc_mma()) {
            vx::gpu::mma_m16n8k16_f16_f16(h00, h01, a[0], a[1], a[2], a[3], b2, b3);
          } else {
            vx::gpu::mma_m16n8k16_f32_f16(acc0[0], acc0[1], acc0[2], acc0[3], a[0], a[1], a[2], a[3], b2, b3);
          }
          vx::gpu::ldmatrix_m8n8_x4_b16(a, xj1 + 16);
          if constexpr (d2_use_f16_acc_mma()) {
            vx::gpu::mma_m16n8k16_f16_f16(h10, h11, a[0], a[1], a[2], a[3], b2, b3);
          } else {
            vx::gpu::mma_m16n8k16_f32_f16(acc1[0], acc1[1], acc1[2], acc1[3], a[0], a[1], a[2], a[3], b2, b3);
          }
        }
        {
          const __half2 s2 = __high2half2(sc_cur);
          const uint32_t b0 = d2_code2_i8_sc(qv_cur.z, 0x4140u, s2);
          const uint32_t b1 = d2_code2_i8_sc(qv_cur.z, 0x4342u, s2);
          uint32_t a[4];
          vx::gpu::ldmatrix_m8n8_x4_b16(a, xj0 + 32);
          if constexpr (d2_use_f16_acc_mma()) {
            vx::gpu::mma_m16n8k16_f16_f16(h00, h01, a[0], a[1], a[2], a[3], b0, b1);
          } else {
            vx::gpu::mma_m16n8k16_f32_f16(acc0[0], acc0[1], acc0[2], acc0[3], a[0], a[1], a[2], a[3], b0, b1);
          }
          vx::gpu::ldmatrix_m8n8_x4_b16(a, xj1 + 32);
          if constexpr (d2_use_f16_acc_mma()) {
            vx::gpu::mma_m16n8k16_f16_f16(h10, h11, a[0], a[1], a[2], a[3], b0, b1);
          } else {
            vx::gpu::mma_m16n8k16_f32_f16(acc1[0], acc1[1], acc1[2], acc1[3], a[0], a[1], a[2], a[3], b0, b1);
          }

          const uint32_t b2 = d2_code2_i8_sc(qv_cur.w, 0x4140u, s2);
          const uint32_t b3 = d2_code2_i8_sc(qv_cur.w, 0x4342u, s2);
          vx::gpu::ldmatrix_m8n8_x4_b16(a, xj0 + 48);
          if constexpr (d2_use_f16_acc_mma()) {
            vx::gpu::mma_m16n8k16_f16_f16(h00, h01, a[0], a[1], a[2], a[3], b2, b3);
          } else {
            vx::gpu::mma_m16n8k16_f32_f16(acc0[0], acc0[1], acc0[2], acc0[3], a[0], a[1], a[2], a[3], b2, b3);
          }
          vx::gpu::ldmatrix_m8n8_x4_b16(a, xj1 + 48);
          if constexpr (d2_use_f16_acc_mma()) {
            vx::gpu::mma_m16n8k16_f16_f16(h10, h11, a[0], a[1], a[2], a[3], b2, b3);
          } else {
            vx::gpu::mma_m16n8k16_f32_f16(acc1[0], acc1[1], acc1[2], acc1[3], a[0], a[1], a[2], a[3], b2, b3);
          }
        }
        if constexpr (d2_use_f16_acc_mma()) {
          d2_fold_h2_to_f32(acc0, h00, h01);
          d2_fold_h2_to_f32(acc1, h10, h11);
        }
        qv_cur = qv_nxt;
        sc_cur = sc_nxt;
      }
    }
    __syncthreads();
  }

  float* s_gate = reinterpret_cast<float*>(xsm);
  const int r_loc0 = t << 1;
  if (nt8_g < NT8_I && !is_up) {
    float* sg = s_gate + half_w * SG_STRIDE;
    sg[g * 8 + r_loc0] = acc0[0];
    sg[g * 8 + r_loc0 + 1] = acc0[1];
    sg[(g + 8) * 8 + r_loc0] = acc0[2];
    sg[(g + 8) * 8 + r_loc0 + 1] = acc0[3];
    sg[(g + 16) * 8 + r_loc0] = acc1[0];
    sg[(g + 16) * 8 + r_loc0 + 1] = acc1[1];
    sg[(g + 24) * 8 + r_loc0] = acc1[2];
    sg[(g + 24) * 8 + r_loc0 + 1] = acc1[3];
  }
  __syncthreads();
  if (nt8_g < NT8_I && is_up) {
    const float* sg = s_gate + half_w * SG_STRIDE;
    const int col0 = nt8_g * 8 + r_loc0;
    auto swiglu_pair = [&](int row_in_tile, float u0, float u1) {
      const int tm = m_base + row_in_tile;
      if (tm < M) {
        const float g0 = sg[row_in_tile * 8 + r_loc0];
        const float g1 = sg[row_in_tile * 8 + r_loc0 + 1];
        act_out[static_cast<int64_t>(tm) * inter + col0] = __float2half_rn((g0 / (1.0f + __expf(-g0))) * u0);
        act_out[static_cast<int64_t>(tm) * inter + col0 + 1] = __float2half_rn((g1 / (1.0f + __expf(-g1))) * u1);
      }
    };
    swiglu_pair(g, acc0[0], acc0[1]);
    swiglu_pair(g + 8, acc0[2], acc0[3]);
    swiglu_pair(g + 16, acc1[0], acc1[1]);
    swiglu_pair(g + 24, acc1[2], acc1[3]);
  }
#else
  const int h      = lane >> 4;
  const int qp     = (lane & 15) >> 2;
  const int t4     = lane & 3;
  const int rr     = t4 + 4 * h;

  float acc0[8] = {};
  float acc1[8] = {};
  float acc2[8] = {};
  float acc3[8] = {};

  for (int c0 = 0; c0 < K64; c0 += k64_chunk) {
    const int c1 = min(c0 + k64_chunk, K64);
    const int nc = c1 - c0;
    const int k_base = c0 << 6;
    const int k_len8 = nc << 3;
    const int tot_vec = M_TILE * k_len8;
#pragma unroll 2
    for (int idx = tid; idx < tot_vec; idx += 256) {
      const int r = idx / k_len8;
      const int c8 = idx - r * k_len8;
      const int m_g = m_base + r;
      int4 v = make_int4(0, 0, 0, 0);
      if (m_g < M) v = __ldg(reinterpret_cast<const int4*>(X + static_cast<int64_t>(m_g) * K + k_base) + c8);
      *reinterpret_cast<int4*>(xsm + r * KCP + (c8 << 3)) = v;
    }
    __syncthreads();

    if (nt8_g < NT8_I && nc > 0) {
      const int64_t tile = static_cast<int64_t>(nt8) * K64 + c0;
      const uint4* wp = reinterpret_cast<const uint4*>(w_qs + tile * 512) + lane;
      const __half2* sp = w_sc2 + tile * 8 + rr;
      const __half* xl0 = xsm + rr * KCP + (qp << 3);

      uint4 qv_cur = __ldg(wp);
      __half2 sc_cur = __ldg(sp);
#pragma unroll 1
      for (int j = 0; j < nc; ++j) {
        uint4 qv_nxt;
        __half2 sc_nxt;
        if (j + 1 < nc) {
          qv_nxt = __ldg(wp + (j + 1) * 32);
          sc_nxt = __ldg(sp + (j + 1) * 8);
        }
        {
          const __half2 s2 = __low2half2(sc_cur);
          const uint32_t a0 = d2_code2_i8_sc(qv_cur.x, 0x4140u, s2);
          const uint32_t a1 = d2_code2_i8_sc(qv_cur.x, 0x4342u, s2);
          const uint32_t a2 = d2_code2_i8_sc(qv_cur.y, 0x4140u, s2);
          const uint32_t a3 = d2_code2_i8_sc(qv_cur.y, 0x4342u, s2);
          const __half* xp = xl0 + (j << 6);
          uint4 bb = *reinterpret_cast<const uint4*>(xp);
          uint4 bb_n = *reinterpret_cast<const uint4*>(xp + 8 * KCP);
          d2_mma_m8n8k4(acc0, a0, a1, bb.x, bb.y, acc0);
          d2_mma_m8n8k4(acc0, a2, a3, bb.z, bb.w, acc0);
          bb = *reinterpret_cast<const uint4*>(xp + 16 * KCP);
          d2_mma_m8n8k4(acc1, a0, a1, bb_n.x, bb_n.y, acc1);
          d2_mma_m8n8k4(acc1, a2, a3, bb_n.z, bb_n.w, acc1);
          bb_n = *reinterpret_cast<const uint4*>(xp + 24 * KCP);
          d2_mma_m8n8k4(acc2, a0, a1, bb.x, bb.y, acc2);
          d2_mma_m8n8k4(acc2, a2, a3, bb.z, bb.w, acc2);
          d2_mma_m8n8k4(acc3, a0, a1, bb_n.x, bb_n.y, acc3);
          d2_mma_m8n8k4(acc3, a2, a3, bb_n.z, bb_n.w, acc3);
        }
        {
          const __half2 s2 = __high2half2(sc_cur);
          const uint32_t a0 = d2_code2_i8_sc(qv_cur.z, 0x4140u, s2);
          const uint32_t a1 = d2_code2_i8_sc(qv_cur.z, 0x4342u, s2);
          const uint32_t a2 = d2_code2_i8_sc(qv_cur.w, 0x4140u, s2);
          const uint32_t a3 = d2_code2_i8_sc(qv_cur.w, 0x4342u, s2);
          const __half* xp = xl0 + (j << 6) + 32;
          uint4 bb = *reinterpret_cast<const uint4*>(xp);
          uint4 bb_n = *reinterpret_cast<const uint4*>(xp + 8 * KCP);
          d2_mma_m8n8k4(acc0, a0, a1, bb.x, bb.y, acc0);
          d2_mma_m8n8k4(acc0, a2, a3, bb.z, bb.w, acc0);
          bb = *reinterpret_cast<const uint4*>(xp + 16 * KCP);
          d2_mma_m8n8k4(acc1, a0, a1, bb_n.x, bb_n.y, acc1);
          d2_mma_m8n8k4(acc1, a2, a3, bb_n.z, bb_n.w, acc1);
          bb_n = *reinterpret_cast<const uint4*>(xp + 24 * KCP);
          d2_mma_m8n8k4(acc2, a0, a1, bb.x, bb.y, acc2);
          d2_mma_m8n8k4(acc2, a2, a3, bb.z, bb.w, acc2);
          d2_mma_m8n8k4(acc3, a0, a1, bb_n.x, bb_n.y, acc3);
          d2_mma_m8n8k4(acc3, a2, a3, bb_n.z, bb_n.w, acc3);
        }
        qv_cur = qv_nxt;
        sc_cur = sc_nxt;
      }
    }
    __syncthreads();
  }

  float* s_gate = reinterpret_cast<float*>(xsm);
  if (nt8_g < NT8_I) {
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      acc0[i] += __shfl_xor_sync(0xffffffffu, acc0[i], 4);
      acc0[i] += __shfl_xor_sync(0xffffffffu, acc0[i], 8);
      acc1[i] += __shfl_xor_sync(0xffffffffu, acc1[i], 4);
      acc1[i] += __shfl_xor_sync(0xffffffffu, acc1[i], 8);
      acc2[i] += __shfl_xor_sync(0xffffffffu, acc2[i], 4);
      acc2[i] += __shfl_xor_sync(0xffffffffu, acc2[i], 8);
      acc3[i] += __shfl_xor_sync(0xffffffffu, acc3[i], 4);
      acc3[i] += __shfl_xor_sync(0xffffffffu, acc3[i], 8);
    }
    if (!is_up && qp == 0) {
      float* sg = s_gate + half_w * SG_STRIDE;
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        const int r_loc = (lane & 1) + (i & 2) + 4 * h;
        const int t0_loc = (i & 4) + (lane & 2) + (i & 1);
        sg[t0_loc * 8 + r_loc] = acc0[i];
        sg[(t0_loc + 8) * 8 + r_loc] = acc1[i];
        sg[(t0_loc + 16) * 8 + r_loc] = acc2[i];
        sg[(t0_loc + 24) * 8 + r_loc] = acc3[i];
      }
    }
  }
  __syncthreads();
  if (nt8_g < NT8_I && is_up && qp == 0) {
    const float* sg = s_gate + half_w * SG_STRIDE;
    const int col0 = nt8_g * 8;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      const int r_loc = (lane & 1) + (i & 2) + 4 * h;
      const int t0_loc = (i & 4) + (lane & 2) + (i & 1);
      const int t0 = m_base + t0_loc;
      if (t0 < M) {
        const float g = sg[t0_loc * 8 + r_loc];
        act_out[static_cast<int64_t>(t0) * inter + col0 + r_loc] = __float2half_rn((g / (1.0f + __expf(-g))) * acc0[i]);
      }
      const int t1 = t0 + 8;
      if (t1 < M) {
        const float g = sg[(t0_loc + 8) * 8 + r_loc];
        act_out[static_cast<int64_t>(t1) * inter + col0 + r_loc] = __float2half_rn((g / (1.0f + __expf(-g))) * acc1[i]);
      }
      const int t2 = t0 + 16;
      if (t2 < M) {
        const float g = sg[(t0_loc + 16) * 8 + r_loc];
        act_out[static_cast<int64_t>(t2) * inter + col0 + r_loc] = __float2half_rn((g / (1.0f + __expf(-g))) * acc2[i]);
      }
      const int t3 = t0 + 24;
      if (t3 < M) {
        const float g = sg[(t0_loc + 24) * 8 + r_loc];
        act_out[static_cast<int64_t>(t3) * inter + col0 + r_loc] = __float2half_rn((g / (1.0f + __expf(-g))) * acc3[i]);
      }
    }
  }
#endif
}

// ---- Ampere+ sm_80+ Direct-Register mma.m16n8k16 Q4_1 (Asymmetric 4-bit, 0 weight SMEM, 2x less HBM than Q8_0!) ------
// Pack [N, K] FP16 -> lane-native Ampere+ m16n8k16 Q4_1 (K % 64 == 0, N % 8 == 0):
//   w_q4: [N/8, K/64, 32, 8] uint8_t  (256 B/tile64; 1 coalesced 8B uint2/lane covering 64 K-cols!)
//   w_sm: [N/8, K/64, 8, 2]  __half2  (64 B/tile64; {sc0, mn0}, {sc1, mn1} per row = 1 coalesced uint2/lane!)
// Exact same total buffer sizes as Volta Q4 tile layout (elems/2 and (elems/32)*sizeof(__half2)), compatible with
// chunked head_f16 packing!
__global__ void d2_pack_f16_to_q4_mma64_kernel(const __half* __restrict__ w_f16, int N, int K,
                                               uint8_t* __restrict__ w_q4, __half2* __restrict__ w_sm) {
  const int nt8 = static_cast<int>(blockIdx.x);        // 0 .. N/8 - 1
  const int k64 = static_cast<int>(blockIdx.y);        // 0 .. K/64 - 1
  const int r   = static_cast<int>(threadIdx.x >> 5);  // 0..7 (8 warps = 256 threads)
  const int c   = static_cast<int>(threadIdx.x & 31);  // 0..31
  const int K64 = K >> 6;
  const int64_t tile64 = static_cast<int64_t>(nt8) * K64 + k64;
  __half2 sm_pair[2];
#pragma unroll
  for (int sub = 0; sub < 2; ++sub) {
    const float v = __half2float(w_f16[static_cast<int64_t>(nt8 * 8 + r) * K + k64 * 64 + sub * 32 + c]);
    float mn = v, mx = v;
    for (int off = 16; off > 0; off >>= 1) {
      mn = fminf(mn, __shfl_xor_sync(0xffffffffu, mn, off));
      mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, off));
    }
    const float span = mx - mn;
    const float sc = (span > 1e-8f) ? (span / 15.0f) : 0.0f;
    const float inv = (sc > 0.0f) ? (1.0f / sc) : 0.0f;
    int q = __float2int_rn((v - mn) * inv);
    if (q < 0) q = 0;
    if (q > 15) q = 15;
    const int q_hi = __shfl_down_sync(0xffffffffu, q, 1);
    if ((c & 1) == 0) {
      const int c16 = c & 15;
      const int t = (c16 & 7) >> 1;
      const int lane = (r << 2) | t;
      const int byte_idx = (sub << 2) | ((c >> 4) << 1) | (c16 >> 3);
      w_q4[tile64 * 256 + lane * 8 + byte_idx] = static_cast<uint8_t>((q_hi << 4) | q);
    }
    sm_pair[sub] = __halves2half2(__float2half_rn(sc), __float2half_rn(mn));
  }
  if (c == 0) {
    w_sm[tile64 * 16 + r * 2 + 0] = sm_pair[0];
    w_sm[tile64 * 16 + r * 2 + 1] = sm_pair[1];
  }
}

template <int WARPS, int K_CHUNK, bool OUT_F16, int SPLIT_K, bool HALF_M = false>
__global__ void __launch_bounds__(WARPS * 32)
d2_q4_mma64_kernel(const uint8_t* __restrict__ w_q4,
                   const __half2* __restrict__ w_sm,
                   int N, int K,
                   const __half* __restrict__ X, int M,
                   float* __restrict__ y_f32,
                   __half* __restrict__ y_f16) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  constexpr int M_TILE = HALF_M ? 8 : 16;
  constexpr int KCP = K_CHUNK + 8;
  __shared__ alignas(16) __half xsm[M_TILE * KCP];

  const int tid    = static_cast<int>(threadIdx.x);
  const int lane   = tid & 31;
  const int warp   = tid >> 5;
  const int nt8    = static_cast<int>(blockIdx.x) * WARPS + warp;
  const int m_base = static_cast<int>(blockIdx.y) * M_TILE;
  const int NT8    = N >> 3;
  const int K64    = K >> 6;

  const int k64_begin = (SPLIT_K > 1) ? ((K64 * static_cast<int>(blockIdx.z)) / SPLIT_K) : 0;
  const int k64_end   = (SPLIT_K > 1) ? ((K64 * (static_cast<int>(blockIdx.z) + 1)) / SPLIT_K) : K64;

  constexpr int n_threads = WARPS * 32;
  constexpr int k64_chunk = K_CHUNK >> 6;

  const int g = lane >> 2;
  const int t = lane & 3;
  const int t_row = HALF_M ? (lane & 7) : (lane & 15);
  const int t_col = (lane >> 4) << 3;
  float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};

  for (int c0 = k64_begin; c0 < k64_end; c0 += k64_chunk) {
    const int c1 = min(c0 + k64_chunk, k64_end);
    const int nc = c1 - c0;
    const int k_base = c0 << 6;
    const int k_len8 = nc << 3;
    const int tot_vec = M_TILE * k_len8;
#pragma unroll 2
    for (int idx = tid; idx < tot_vec; idx += n_threads) {
      const int r = idx / k_len8;
      const int c8 = idx - r * k_len8;
      const int m_g = m_base + r;
      const __half* src = X + static_cast<int64_t>(m_g < M ? m_g : 0) * K + k_base + (c8 << 3);
      vx::gpu::cp_async_cg_16B_pred(xsm + r * KCP + (c8 << 3), src, m_g < M);
    }
    vx::gpu::cp_async_wait_all();
    __syncthreads();

    if (nt8 < NT8 && nc > 0) {
      const int64_t tile = static_cast<int64_t>(nt8) * K64 + c0;
      const uint2* wp = reinterpret_cast<const uint2*>(w_q4 + tile * 256) + lane;
      const uint2* sp = reinterpret_cast<const uint2*>(w_sm + tile * 16) + g;
      const __half* xm_row = xsm + t_row * KCP + t_col;

      uint2 qv_cur = __ldg(wp);
      uint2 sm_cur = __ldg(sp);
#pragma unroll 1
      for (int j = 0; j < nc; ++j) {
        uint2 qv_nxt{};
        uint2 sm_nxt{};
        if (j + 1 < nc) {
          qv_nxt = __ldg(wp + (j + 1) * 32);
          sm_nxt = __ldg(sp + (j + 1) * 8);
        }
        const __half* xj = xm_row + (j << 6);
        {
          const __half2 sm0 = *reinterpret_cast<const __half2*>(&sm_cur.x);
          const __half2 sc2 = __low2half2(sm0);
          const __half2 mn2 = __high2half2(sm0);
          uint32_t a[4];
          vx::gpu::ldmatrix_m8n8_x4_b16(a, xj);
          const uint32_t b0 = d2_code2_q4_sm(qv_cur.x & 0xFFu, sc2, mn2);
          const uint32_t b1 = d2_code2_q4_sm((qv_cur.x >> 8) & 0xFFu, sc2, mn2);
          vx::gpu::mma_m16n8k16_f32_f16(acc[0], acc[1], acc[2], acc[3], a[0], a[1], a[2], a[3], b0, b1);

          vx::gpu::ldmatrix_m8n8_x4_b16(a, xj + 16);
          const uint32_t b2 = d2_code2_q4_sm((qv_cur.x >> 16) & 0xFFu, sc2, mn2);
          const uint32_t b3 = d2_code2_q4_sm(qv_cur.x >> 24, sc2, mn2);
          vx::gpu::mma_m16n8k16_f32_f16(acc[0], acc[1], acc[2], acc[3], a[0], a[1], a[2], a[3], b2, b3);
        }
        {
          const __half2 sm1 = *reinterpret_cast<const __half2*>(&sm_cur.y);
          const __half2 sc2 = __low2half2(sm1);
          const __half2 mn2 = __high2half2(sm1);
          uint32_t a[4];
          vx::gpu::ldmatrix_m8n8_x4_b16(a, xj + 32);
          const uint32_t b0 = d2_code2_q4_sm(qv_cur.y & 0xFFu, sc2, mn2);
          const uint32_t b1 = d2_code2_q4_sm((qv_cur.y >> 8) & 0xFFu, sc2, mn2);
          vx::gpu::mma_m16n8k16_f32_f16(acc[0], acc[1], acc[2], acc[3], a[0], a[1], a[2], a[3], b0, b1);

          vx::gpu::ldmatrix_m8n8_x4_b16(a, xj + 48);
          const uint32_t b2 = d2_code2_q4_sm((qv_cur.y >> 16) & 0xFFu, sc2, mn2);
          const uint32_t b3 = d2_code2_q4_sm(qv_cur.y >> 24, sc2, mn2);
          vx::gpu::mma_m16n8k16_f32_f16(acc[0], acc[1], acc[2], acc[3], a[0], a[1], a[2], a[3], b2, b3);
        }
        qv_cur = qv_nxt;
        sm_cur = sm_nxt;
      }
    }
    if (c1 < k64_end) __syncthreads();
  }

  if (nt8 < NT8) {
    const int row0 = nt8 * 8 + (t << 1);
    const int64_t sb_off = (SPLIT_K > 1) ? (static_cast<int64_t>(blockIdx.z) * M * N) : 0;
    const int t0 = m_base + g;
    if (t0 < M) {
      const int64_t idx0 = sb_off + static_cast<int64_t>(t0) * N + row0;
      if constexpr (SPLIT_K > 1) {
        y_f32[idx0] = acc[0];
        y_f32[idx0 + 1] = acc[1];
      } else if constexpr (OUT_F16) {
        y_f16[idx0] = __float2half_rn(acc[0]);
        y_f16[idx0 + 1] = __float2half_rn(acc[1]);
      } else {
        y_f32[idx0] = acc[0];
        y_f32[idx0 + 1] = acc[1];
      }
    }
    if constexpr (!HALF_M) {
      const int t1 = t0 + 8;
      if (t1 < M) {
        const int64_t idx0 = sb_off + static_cast<int64_t>(t1) * N + row0;
        if constexpr (SPLIT_K > 1) {
          y_f32[idx0] = acc[2];
          y_f32[idx0 + 1] = acc[3];
        } else if constexpr (OUT_F16) {
          y_f16[idx0] = __float2half_rn(acc[2]);
          y_f16[idx0 + 1] = __float2half_rn(acc[3]);
        } else {
          y_f32[idx0] = acc[2];
          y_f32[idx0 + 1] = acc[3];
        }
      }
    }
  }
#else
  (void)w_q4; (void)w_sm; (void)N; (void)K; (void)X; (void)M; (void)y_f32; (void)y_f16;
#endif
}

template <int K_CHUNK, bool HALF_M = false>
__global__ void __launch_bounds__(256)
d2_q4_mma64_swiglu_kernel(const uint8_t* __restrict__ w_q4,
                          const __half2* __restrict__ w_sm,
                          int inter, int K,
                          const __half* __restrict__ X, int M,
                          __half* __restrict__ act_out) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  constexpr int M_TILE = HALF_M ? 8 : 16;
  constexpr int SG_STRIDE = HALF_M ? 64 : 128;
  constexpr int KCP = K_CHUNK + 8;
  __shared__ alignas(16) __half xsm[M_TILE * KCP];

  const int tid    = static_cast<int>(threadIdx.x);
  const int lane   = tid & 31;
  const int warp   = tid >> 5;
  const int half_w = warp >> 1;
  const int is_up  = warp & 1;
  const int nt8_g  = static_cast<int>(blockIdx.x) * 4 + half_w;
  const int NT8_I  = inter >> 3;
  const int nt8    = is_up ? (nt8_g + NT8_I) : nt8_g;
  const int m_base = static_cast<int>(blockIdx.y) * M_TILE;
  const int K64    = K >> 6;
  constexpr int k64_chunk = K_CHUNK >> 6;

  const int g = lane >> 2;
  const int t = lane & 3;
  const int t_row = HALF_M ? (lane & 7) : (lane & 15);
  const int t_col = (lane >> 4) << 3;
  float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};

  for (int c0 = 0; c0 < K64; c0 += k64_chunk) {
    const int c1 = min(c0 + k64_chunk, K64);
    const int nc = c1 - c0;
    const int k_base = c0 << 6;
    const int k_len8 = nc << 3;
    const int tot_vec = M_TILE * k_len8;
#pragma unroll 2
    for (int idx = tid; idx < tot_vec; idx += 256) {
      const int r = idx / k_len8;
      const int c8 = idx - r * k_len8;
      const int m_g = m_base + r;
      const __half* src = X + static_cast<int64_t>(m_g < M ? m_g : 0) * K + k_base + (c8 << 3);
      vx::gpu::cp_async_cg_16B_pred(xsm + r * KCP + (c8 << 3), src, m_g < M);
    }
    vx::gpu::cp_async_wait_all();
    __syncthreads();

    if (nt8_g < NT8_I && nc > 0) {
      const int64_t tile = static_cast<int64_t>(nt8) * K64 + c0;
      const uint2* wp = reinterpret_cast<const uint2*>(w_q4 + tile * 256) + lane;
      const uint2* sp = reinterpret_cast<const uint2*>(w_sm + tile * 16) + g;
      const __half* xm_row = xsm + t_row * KCP + t_col;

      uint2 qv_cur = __ldg(wp);
      uint2 sm_cur = __ldg(sp);
#pragma unroll 1
      for (int j = 0; j < nc; ++j) {
        uint2 qv_nxt{};
        uint2 sm_nxt{};
        if (j + 1 < nc) {
          qv_nxt = __ldg(wp + (j + 1) * 32);
          sm_nxt = __ldg(sp + (j + 1) * 8);
        }
        const __half* xj = xm_row + (j << 6);
        {
          const __half2 sm0 = *reinterpret_cast<const __half2*>(&sm_cur.x);
          const __half2 sc2 = __low2half2(sm0);
          const __half2 mn2 = __high2half2(sm0);
          uint32_t a[4];
          vx::gpu::ldmatrix_m8n8_x4_b16(a, xj);
          const uint32_t b0 = d2_code2_q4_sm(qv_cur.x & 0xFFu, sc2, mn2);
          const uint32_t b1 = d2_code2_q4_sm((qv_cur.x >> 8) & 0xFFu, sc2, mn2);
          vx::gpu::mma_m16n8k16_f32_f16(acc[0], acc[1], acc[2], acc[3], a[0], a[1], a[2], a[3], b0, b1);

          vx::gpu::ldmatrix_m8n8_x4_b16(a, xj + 16);
          const uint32_t b2 = d2_code2_q4_sm((qv_cur.x >> 16) & 0xFFu, sc2, mn2);
          const uint32_t b3 = d2_code2_q4_sm(qv_cur.x >> 24, sc2, mn2);
          vx::gpu::mma_m16n8k16_f32_f16(acc[0], acc[1], acc[2], acc[3], a[0], a[1], a[2], a[3], b2, b3);
        }
        {
          const __half2 sm1 = *reinterpret_cast<const __half2*>(&sm_cur.y);
          const __half2 sc2 = __low2half2(sm1);
          const __half2 mn2 = __high2half2(sm1);
          uint32_t a[4];
          vx::gpu::ldmatrix_m8n8_x4_b16(a, xj + 32);
          const uint32_t b0 = d2_code2_q4_sm(qv_cur.y & 0xFFu, sc2, mn2);
          const uint32_t b1 = d2_code2_q4_sm((qv_cur.y >> 8) & 0xFFu, sc2, mn2);
          vx::gpu::mma_m16n8k16_f32_f16(acc[0], acc[1], acc[2], acc[3], a[0], a[1], a[2], a[3], b0, b1);

          vx::gpu::ldmatrix_m8n8_x4_b16(a, xj + 48);
          const uint32_t b2 = d2_code2_q4_sm((qv_cur.y >> 16) & 0xFFu, sc2, mn2);
          const uint32_t b3 = d2_code2_q4_sm(qv_cur.y >> 24, sc2, mn2);
          vx::gpu::mma_m16n8k16_f32_f16(acc[0], acc[1], acc[2], acc[3], a[0], a[1], a[2], a[3], b2, b3);
        }
        qv_cur = qv_nxt;
        sm_cur = sm_nxt;
      }
    }
    __syncthreads();
  }

  float* s_gate = reinterpret_cast<float*>(xsm);
  const int r_loc0 = t << 1;
  if (nt8_g < NT8_I && !is_up) {
    float* sg = s_gate + half_w * SG_STRIDE;
    sg[g * 8 + r_loc0] = acc[0];
    sg[g * 8 + r_loc0 + 1] = acc[1];
    if constexpr (!HALF_M) {
      sg[(g + 8) * 8 + r_loc0] = acc[2];
      sg[(g + 8) * 8 + r_loc0 + 1] = acc[3];
    }
  }
  __syncthreads();
  if (nt8_g < NT8_I && is_up) {
    const float* sg = s_gate + half_w * SG_STRIDE;
    const int col0 = nt8_g * 8 + r_loc0;
    const int t0 = m_base + g;
    if (t0 < M) {
      const float g0 = sg[g * 8 + r_loc0];
      const float g1 = sg[g * 8 + r_loc0 + 1];
      act_out[static_cast<int64_t>(t0) * inter + col0] = __float2half_rn((g0 / (1.0f + __expf(-g0))) * acc[0]);
      act_out[static_cast<int64_t>(t0) * inter + col0 + 1] = __float2half_rn((g1 / (1.0f + __expf(-g1))) * acc[1]);
    }
    if constexpr (!HALF_M) {
      const int t1 = t0 + 8;
      if (t1 < M) {
        const float g2 = sg[(g + 8) * 8 + r_loc0];
        const float g3 = sg[(g + 8) * 8 + r_loc0 + 1];
        act_out[static_cast<int64_t>(t1) * inter + col0] = __float2half_rn((g2 / (1.0f + __expf(-g2))) * acc[2]);
        act_out[static_cast<int64_t>(t1) * inter + col0 + 1] = __float2half_rn((g3 / (1.0f + __expf(-g3))) * acc[3]);
      }
    }
  }
#else
  (void)w_q4; (void)w_sm; (void)inter; (void)K; (void)X; (void)M; (void)act_out;
#endif
}

template <int WARPS, int K_CHUNK, bool OUT_F16, int SPLIT_K, int MIN_BLK = (WARPS == 8 ? 3 : 5), bool DYN_SMEM = false>
__global__ void __launch_bounds__(WARPS * 32, MIN_BLK)
d2_q4_mma64_m32_kernel(const uint8_t* __restrict__ w_q4,
                       const __half2* __restrict__ w_sm,
                       int N, int K,
                       const __half* __restrict__ X, int M,
                       float* __restrict__ y_f32,
                       __half* __restrict__ y_f16) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  constexpr int M_TILE = 32;
  constexpr int KCP = K_CHUNK + 8;
  extern __shared__ __half dyn_xsm_q4[];
  __shared__ alignas(16) __half stat_xsm[DYN_SMEM ? 1 : (M_TILE * KCP)];
  __half* xsm = DYN_SMEM ? dyn_xsm_q4 : stat_xsm;

  const int tid    = static_cast<int>(threadIdx.x);
  const int lane   = tid & 31;
  const int warp   = tid >> 5;
  const int nt8    = static_cast<int>(blockIdx.x) * WARPS + warp;
  const int m_base = static_cast<int>(blockIdx.y) * M_TILE;
  const int NT8    = N >> 3;
  const int K64    = K >> 6;

  const int k64_begin = (SPLIT_K > 1) ? ((K64 * static_cast<int>(blockIdx.z)) / SPLIT_K) : 0;
  const int k64_end   = (SPLIT_K > 1) ? ((K64 * (static_cast<int>(blockIdx.z) + 1)) / SPLIT_K) : K64;

  constexpr int n_threads = WARPS * 32;
  constexpr int k64_chunk = K_CHUNK >> 6;

  const int g = lane >> 2;
  const int t = lane & 3;
  const int t_row = lane & 15;
  const int t_col = (lane >> 4) << 3;
  float acc0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
  float acc1[4] = {0.0f, 0.0f, 0.0f, 0.0f};

  for (int c0 = k64_begin; c0 < k64_end; c0 += k64_chunk) {
    const int c1 = min(c0 + k64_chunk, k64_end);
    const int nc = c1 - c0;
    const int k_base = c0 << 6;
    const int k_len8 = nc << 3;
    const int tot_vec = M_TILE * k_len8;
#pragma unroll 2
    for (int idx = tid; idx < tot_vec; idx += n_threads) {
      const int r = idx / k_len8;
      const int c8 = idx - r * k_len8;
      const int m_g = m_base + r;
      const __half* src = X + static_cast<int64_t>(m_g < M ? m_g : 0) * K + k_base + (c8 << 3);
      vx::gpu::cp_async_cg_16B_pred(xsm + r * KCP + (c8 << 3), src, m_g < M);
    }
    vx::gpu::cp_async_wait_all();
    __syncthreads();

    if (nt8 < NT8 && nc > 0) {
      const int64_t tile = static_cast<int64_t>(nt8) * K64 + c0;
      const uint2* wp = reinterpret_cast<const uint2*>(w_q4 + tile * 256) + lane;
      const uint2* sp = reinterpret_cast<const uint2*>(w_sm + tile * 16) + g;
      const __half* xm_row0 = xsm + t_row * KCP + t_col;
      const __half* xm_row1 = xm_row0 + 16 * KCP;

      uint2 qv_cur = __ldg(wp);
      uint2 sm_cur = __ldg(sp);
#pragma unroll 1
      for (int j = 0; j < nc; ++j) {
        uint2 qv_nxt{};
        uint2 sm_nxt{};
        if (j + 1 < nc) {
          qv_nxt = __ldg(wp + (j + 1) * 32);
          sm_nxt = __ldg(sp + (j + 1) * 8);
        }
        const __half* xj0 = xm_row0 + (j << 6);
        const __half* xj1 = xm_row1 + (j << 6);
        uint32_t h00 = 0u, h01 = 0u, h10 = 0u, h11 = 0u;
        {
          const __half2 sm0 = *reinterpret_cast<const __half2*>(&sm_cur.x);
          const __half2 sc2 = __low2half2(sm0);
          const __half2 mn2 = __high2half2(sm0);
          const uint32_t b0 = d2_code2_q4_sm(qv_cur.x & 0xFFu, sc2, mn2);
          const uint32_t b1 = d2_code2_q4_sm((qv_cur.x >> 8) & 0xFFu, sc2, mn2);
          uint32_t a[4];
          vx::gpu::ldmatrix_m8n8_x4_b16(a, xj0);
          if constexpr (d2_use_f16_acc_mma()) {
            vx::gpu::mma_m16n8k16_f16_f16(h00, h01, a[0], a[1], a[2], a[3], b0, b1);
          } else {
            vx::gpu::mma_m16n8k16_f32_f16(acc0[0], acc0[1], acc0[2], acc0[3], a[0], a[1], a[2], a[3], b0, b1);
          }
          vx::gpu::ldmatrix_m8n8_x4_b16(a, xj1);
          if constexpr (d2_use_f16_acc_mma()) {
            vx::gpu::mma_m16n8k16_f16_f16(h10, h11, a[0], a[1], a[2], a[3], b0, b1);
          } else {
            vx::gpu::mma_m16n8k16_f32_f16(acc1[0], acc1[1], acc1[2], acc1[3], a[0], a[1], a[2], a[3], b0, b1);
          }

          const uint32_t b2 = d2_code2_q4_sm((qv_cur.x >> 16) & 0xFFu, sc2, mn2);
          const uint32_t b3 = d2_code2_q4_sm(qv_cur.x >> 24, sc2, mn2);
          vx::gpu::ldmatrix_m8n8_x4_b16(a, xj0 + 16);
          if constexpr (d2_use_f16_acc_mma()) {
            vx::gpu::mma_m16n8k16_f16_f16(h00, h01, a[0], a[1], a[2], a[3], b2, b3);
          } else {
            vx::gpu::mma_m16n8k16_f32_f16(acc0[0], acc0[1], acc0[2], acc0[3], a[0], a[1], a[2], a[3], b2, b3);
          }
          vx::gpu::ldmatrix_m8n8_x4_b16(a, xj1 + 16);
          if constexpr (d2_use_f16_acc_mma()) {
            vx::gpu::mma_m16n8k16_f16_f16(h10, h11, a[0], a[1], a[2], a[3], b2, b3);
          } else {
            vx::gpu::mma_m16n8k16_f32_f16(acc1[0], acc1[1], acc1[2], acc1[3], a[0], a[1], a[2], a[3], b2, b3);
          }
        }
        {
          const __half2 sm1 = *reinterpret_cast<const __half2*>(&sm_cur.y);
          const __half2 sc2 = __low2half2(sm1);
          const __half2 mn2 = __high2half2(sm1);
          const uint32_t b0 = d2_code2_q4_sm(qv_cur.y & 0xFFu, sc2, mn2);
          const uint32_t b1 = d2_code2_q4_sm((qv_cur.y >> 8) & 0xFFu, sc2, mn2);
          uint32_t a[4];
          vx::gpu::ldmatrix_m8n8_x4_b16(a, xj0 + 32);
          if constexpr (d2_use_f16_acc_mma()) {
            vx::gpu::mma_m16n8k16_f16_f16(h00, h01, a[0], a[1], a[2], a[3], b0, b1);
          } else {
            vx::gpu::mma_m16n8k16_f32_f16(acc0[0], acc0[1], acc0[2], acc0[3], a[0], a[1], a[2], a[3], b0, b1);
          }
          vx::gpu::ldmatrix_m8n8_x4_b16(a, xj1 + 32);
          if constexpr (d2_use_f16_acc_mma()) {
            vx::gpu::mma_m16n8k16_f16_f16(h10, h11, a[0], a[1], a[2], a[3], b0, b1);
          } else {
            vx::gpu::mma_m16n8k16_f32_f16(acc1[0], acc1[1], acc1[2], acc1[3], a[0], a[1], a[2], a[3], b0, b1);
          }

          const uint32_t b2 = d2_code2_q4_sm((qv_cur.y >> 16) & 0xFFu, sc2, mn2);
          const uint32_t b3 = d2_code2_q4_sm(qv_cur.y >> 24, sc2, mn2);
          vx::gpu::ldmatrix_m8n8_x4_b16(a, xj0 + 48);
          if constexpr (d2_use_f16_acc_mma()) {
            vx::gpu::mma_m16n8k16_f16_f16(h00, h01, a[0], a[1], a[2], a[3], b2, b3);
          } else {
            vx::gpu::mma_m16n8k16_f32_f16(acc0[0], acc0[1], acc0[2], acc0[3], a[0], a[1], a[2], a[3], b2, b3);
          }
          vx::gpu::ldmatrix_m8n8_x4_b16(a, xj1 + 48);
          if constexpr (d2_use_f16_acc_mma()) {
            vx::gpu::mma_m16n8k16_f16_f16(h10, h11, a[0], a[1], a[2], a[3], b2, b3);
          } else {
            vx::gpu::mma_m16n8k16_f32_f16(acc1[0], acc1[1], acc1[2], acc1[3], a[0], a[1], a[2], a[3], b2, b3);
          }
        }
        if constexpr (d2_use_f16_acc_mma()) {
          d2_fold_h2_to_f32(acc0, h00, h01);
          d2_fold_h2_to_f32(acc1, h10, h11);
        }
        qv_cur = qv_nxt;
        sm_cur = sm_nxt;
      }
    }
    if (c1 < k64_end) __syncthreads();
  }

  if (nt8 < NT8) {
    const int row0 = nt8 * 8 + (t << 1);
    const int64_t sb_off = (SPLIT_K > 1) ? (static_cast<int64_t>(blockIdx.z) * M * N) : 0;
    auto write_pair = [&](int m_row, float v0, float v1) {
      if (m_row < M) {
        const int64_t idx0 = sb_off + static_cast<int64_t>(m_row) * N + row0;
        if constexpr (SPLIT_K > 1) {
          y_f32[idx0] = v0;
          y_f32[idx0 + 1] = v1;
        } else if constexpr (OUT_F16) {
          y_f16[idx0] = __float2half_rn(v0);
          y_f16[idx0 + 1] = __float2half_rn(v1);
        } else {
          y_f32[idx0] = v0;
          y_f32[idx0 + 1] = v1;
        }
      }
    };
    write_pair(m_base + g, acc0[0], acc0[1]);
    write_pair(m_base + g + 8, acc0[2], acc0[3]);
    write_pair(m_base + g + 16, acc1[0], acc1[1]);
    write_pair(m_base + g + 24, acc1[2], acc1[3]);
  }
#else
  (void)w_q4; (void)w_sm; (void)N; (void)K; (void)X; (void)M; (void)y_f32; (void)y_f16;
#endif
}

template <int K_CHUNK>
__global__ void __launch_bounds__(256, 3)
d2_q4_mma64_swiglu_m32_kernel(const uint8_t* __restrict__ w_q4,
                              const __half2* __restrict__ w_sm,
                              int inter, int K,
                              const __half* __restrict__ X, int M,
                              __half* __restrict__ act_out) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  constexpr int M_TILE = 32;
  constexpr int SG_STRIDE = 256;
  constexpr int KCP = K_CHUNK + 8;
  static_assert(M_TILE * KCP * sizeof(__half) >= 4 * SG_STRIDE * sizeof(float), "xsm too small for s_gate");
  __shared__ alignas(16) __half xsm[M_TILE * KCP];

  const int tid    = static_cast<int>(threadIdx.x);
  const int lane   = tid & 31;
  const int warp   = tid >> 5;
  const int half_w = warp >> 1;
  const int is_up  = warp & 1;
  const int nt8_g  = static_cast<int>(blockIdx.x) * 4 + half_w;
  const int NT8_I  = inter >> 3;
  const int nt8    = is_up ? (nt8_g + NT8_I) : nt8_g;
  const int m_base = static_cast<int>(blockIdx.y) * M_TILE;
  const int K64    = K >> 6;
  constexpr int k64_chunk = K_CHUNK >> 6;

  const int g = lane >> 2;
  const int t = lane & 3;
  const int t_row = lane & 15;
  const int t_col = (lane >> 4) << 3;
  float acc0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
  float acc1[4] = {0.0f, 0.0f, 0.0f, 0.0f};

  for (int c0 = 0; c0 < K64; c0 += k64_chunk) {
    const int c1 = min(c0 + k64_chunk, K64);
    const int nc = c1 - c0;
    const int k_base = c0 << 6;
    const int k_len8 = nc << 3;
    const int tot_vec = M_TILE * k_len8;
#pragma unroll 2
    for (int idx = tid; idx < tot_vec; idx += 256) {
      const int r = idx / k_len8;
      const int c8 = idx - r * k_len8;
      const int m_g = m_base + r;
      const __half* src = X + static_cast<int64_t>(m_g < M ? m_g : 0) * K + k_base + (c8 << 3);
      vx::gpu::cp_async_cg_16B_pred(xsm + r * KCP + (c8 << 3), src, m_g < M);
    }
    vx::gpu::cp_async_wait_all();
    __syncthreads();

    if (nt8_g < NT8_I && nc > 0) {
      const int64_t tile = static_cast<int64_t>(nt8) * K64 + c0;
      const uint2* wp = reinterpret_cast<const uint2*>(w_q4 + tile * 256) + lane;
      const uint2* sp = reinterpret_cast<const uint2*>(w_sm + tile * 16) + g;
      const __half* xm_row0 = xsm + t_row * KCP + t_col;
      const __half* xm_row1 = xm_row0 + 16 * KCP;

      uint2 qv_cur = __ldg(wp);
      uint2 sm_cur = __ldg(sp);
#pragma unroll 1
      for (int j = 0; j < nc; ++j) {
        uint2 qv_nxt{};
        uint2 sm_nxt{};
        if (j + 1 < nc) {
          qv_nxt = __ldg(wp + (j + 1) * 32);
          sm_nxt = __ldg(sp + (j + 1) * 8);
        }
        const __half* xj0 = xm_row0 + (j << 6);
        const __half* xj1 = xm_row1 + (j << 6);
        uint32_t h00 = 0u, h01 = 0u, h10 = 0u, h11 = 0u;
        {
          const __half2 sm0 = *reinterpret_cast<const __half2*>(&sm_cur.x);
          const __half2 sc2 = __low2half2(sm0);
          const __half2 mn2 = __high2half2(sm0);
          const uint32_t b0 = d2_code2_q4_sm(qv_cur.x & 0xFFu, sc2, mn2);
          const uint32_t b1 = d2_code2_q4_sm((qv_cur.x >> 8) & 0xFFu, sc2, mn2);
          uint32_t a[4];
          vx::gpu::ldmatrix_m8n8_x4_b16(a, xj0);
          if constexpr (d2_use_f16_acc_mma()) {
            vx::gpu::mma_m16n8k16_f16_f16(h00, h01, a[0], a[1], a[2], a[3], b0, b1);
          } else {
            vx::gpu::mma_m16n8k16_f32_f16(acc0[0], acc0[1], acc0[2], acc0[3], a[0], a[1], a[2], a[3], b0, b1);
          }
          vx::gpu::ldmatrix_m8n8_x4_b16(a, xj1);
          if constexpr (d2_use_f16_acc_mma()) {
            vx::gpu::mma_m16n8k16_f16_f16(h10, h11, a[0], a[1], a[2], a[3], b0, b1);
          } else {
            vx::gpu::mma_m16n8k16_f32_f16(acc1[0], acc1[1], acc1[2], acc1[3], a[0], a[1], a[2], a[3], b0, b1);
          }

          const uint32_t b2 = d2_code2_q4_sm((qv_cur.x >> 16) & 0xFFu, sc2, mn2);
          const uint32_t b3 = d2_code2_q4_sm(qv_cur.x >> 24, sc2, mn2);
          vx::gpu::ldmatrix_m8n8_x4_b16(a, xj0 + 16);
          if constexpr (d2_use_f16_acc_mma()) {
            vx::gpu::mma_m16n8k16_f16_f16(h00, h01, a[0], a[1], a[2], a[3], b2, b3);
          } else {
            vx::gpu::mma_m16n8k16_f32_f16(acc0[0], acc0[1], acc0[2], acc0[3], a[0], a[1], a[2], a[3], b2, b3);
          }
          vx::gpu::ldmatrix_m8n8_x4_b16(a, xj1 + 16);
          if constexpr (d2_use_f16_acc_mma()) {
            vx::gpu::mma_m16n8k16_f16_f16(h10, h11, a[0], a[1], a[2], a[3], b2, b3);
          } else {
            vx::gpu::mma_m16n8k16_f32_f16(acc1[0], acc1[1], acc1[2], acc1[3], a[0], a[1], a[2], a[3], b2, b3);
          }
        }
        {
          const __half2 sm1 = *reinterpret_cast<const __half2*>(&sm_cur.y);
          const __half2 sc2 = __low2half2(sm1);
          const __half2 mn2 = __high2half2(sm1);
          const uint32_t b0 = d2_code2_q4_sm(qv_cur.y & 0xFFu, sc2, mn2);
          const uint32_t b1 = d2_code2_q4_sm((qv_cur.y >> 8) & 0xFFu, sc2, mn2);
          uint32_t a[4];
          vx::gpu::ldmatrix_m8n8_x4_b16(a, xj0 + 32);
          if constexpr (d2_use_f16_acc_mma()) {
            vx::gpu::mma_m16n8k16_f16_f16(h00, h01, a[0], a[1], a[2], a[3], b0, b1);
          } else {
            vx::gpu::mma_m16n8k16_f32_f16(acc0[0], acc0[1], acc0[2], acc0[3], a[0], a[1], a[2], a[3], b0, b1);
          }
          vx::gpu::ldmatrix_m8n8_x4_b16(a, xj1 + 32);
          if constexpr (d2_use_f16_acc_mma()) {
            vx::gpu::mma_m16n8k16_f16_f16(h10, h11, a[0], a[1], a[2], a[3], b0, b1);
          } else {
            vx::gpu::mma_m16n8k16_f32_f16(acc1[0], acc1[1], acc1[2], acc1[3], a[0], a[1], a[2], a[3], b0, b1);
          }

          const uint32_t b2 = d2_code2_q4_sm((qv_cur.y >> 16) & 0xFFu, sc2, mn2);
          const uint32_t b3 = d2_code2_q4_sm(qv_cur.y >> 24, sc2, mn2);
          vx::gpu::ldmatrix_m8n8_x4_b16(a, xj0 + 48);
          if constexpr (d2_use_f16_acc_mma()) {
            vx::gpu::mma_m16n8k16_f16_f16(h00, h01, a[0], a[1], a[2], a[3], b2, b3);
          } else {
            vx::gpu::mma_m16n8k16_f32_f16(acc0[0], acc0[1], acc0[2], acc0[3], a[0], a[1], a[2], a[3], b2, b3);
          }
          vx::gpu::ldmatrix_m8n8_x4_b16(a, xj1 + 48);
          if constexpr (d2_use_f16_acc_mma()) {
            vx::gpu::mma_m16n8k16_f16_f16(h10, h11, a[0], a[1], a[2], a[3], b2, b3);
          } else {
            vx::gpu::mma_m16n8k16_f32_f16(acc1[0], acc1[1], acc1[2], acc1[3], a[0], a[1], a[2], a[3], b2, b3);
          }
        }
        if constexpr (d2_use_f16_acc_mma()) {
          d2_fold_h2_to_f32(acc0, h00, h01);
          d2_fold_h2_to_f32(acc1, h10, h11);
        }
        qv_cur = qv_nxt;
        sm_cur = sm_nxt;
      }
    }
    __syncthreads();
  }

  float* s_gate = reinterpret_cast<float*>(xsm);
  const int r_loc0 = t << 1;
  if (nt8_g < NT8_I && !is_up) {
    float* sg = s_gate + half_w * SG_STRIDE;
    sg[g * 8 + r_loc0] = acc0[0];
    sg[g * 8 + r_loc0 + 1] = acc0[1];
    sg[(g + 8) * 8 + r_loc0] = acc0[2];
    sg[(g + 8) * 8 + r_loc0 + 1] = acc0[3];
    sg[(g + 16) * 8 + r_loc0] = acc1[0];
    sg[(g + 16) * 8 + r_loc0 + 1] = acc1[1];
    sg[(g + 24) * 8 + r_loc0] = acc1[2];
    sg[(g + 24) * 8 + r_loc0 + 1] = acc1[3];
  }
  __syncthreads();
  if (nt8_g < NT8_I && is_up) {
    const float* sg = s_gate + half_w * SG_STRIDE;
    const int col0 = nt8_g * 8 + r_loc0;
    auto swiglu_pair = [&](int row_in_tile, float u0, float u1) {
      const int tm = m_base + row_in_tile;
      if (tm < M) {
        const float g0 = sg[row_in_tile * 8 + r_loc0];
        const float g1 = sg[row_in_tile * 8 + r_loc0 + 1];
        act_out[static_cast<int64_t>(tm) * inter + col0] = __float2half_rn((g0 / (1.0f + __expf(-g0))) * u0);
        act_out[static_cast<int64_t>(tm) * inter + col0 + 1] = __float2half_rn((g1 / (1.0f + __expf(-g1))) * u1);
      }
    };
    swiglu_pair(g, acc0[0], acc0[1]);
    swiglu_pair(g + 8, acc0[2], acc0[3]);
    swiglu_pair(g + 16, acc1[0], acc1[1]);
    swiglu_pair(g + 24, acc1[2], acc1[3]);
  }
#else
  (void)w_q4; (void)w_sm; (void)inter; (void)K; (void)X; (void)M; (void)act_out;
#endif
}

// ---- Volta sm_70 Tile-Packed Q8_0 WMMA (16x16x16 Tensor Core) + GPU Packer -------------------------------------------
// Layout:
//   w_qs: [N/16, K/32, 16, 32] int8_t  (512 B/tile, 16B coalesced load per warp lane!)
//   w_sc: [N/16, K/32, 16]     __half  (32 B/tile, 1 fp16 scale per row per 32-K group)
__global__ void d2_pack_f16_to_q8_tile_kernel(const __half* __restrict__ w_f16, int N, int K,
                                              int8_t* __restrict__ w_qs, __half* __restrict__ w_sc) {
  const int nt = static_cast<int>(blockIdx.x); // 0 .. N/16 - 1
  const int kt = static_cast<int>(blockIdx.y); // 0 .. K/32 - 1
  const int r = static_cast<int>(threadIdx.x >> 5); // 0..15 (1 warp per row)
  const int c = static_cast<int>(threadIdx.x & 31); // 0..31
  const int KT = K >> 5;
  const float v = __half2float(w_f16[static_cast<int64_t>(nt * 16 + r) * K + kt * 32 + c]);
  float amax = fabsf(v);
  for (int off = 16; off > 0; off >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, off));
  const float d = amax / 127.0f;
  const float inv = (d > 0.0f) ? (1.0f / d) : 0.0f;
  int q = __float2int_rn(v * inv);
  if (q > 127) q = 127;
  if (q < -127) q = -127;
  const int64_t tile_idx = static_cast<int64_t>(nt) * KT + kt;
  w_qs[tile_idx * 512 + r * 32 + c] = static_cast<int8_t>(q);
  if (c == 0) w_sc[tile_idx * 16 + r] = __float2half_rn(d);
}

__device__ __forceinline__ void d2_unpack4_i8_to_h2(uint32_t u, float sc, __half2& o0, __half2& o1) {
  const int8_t b0 = static_cast<int8_t>(u & 0xffu);
  const int8_t b1 = static_cast<int8_t>((u >> 8) & 0xffu);
  const int8_t b2 = static_cast<int8_t>((u >> 16) & 0xffu);
  const int8_t b3 = static_cast<int8_t>(u >> 24);
  o0 = __floats2half2_rn(static_cast<float>(b0) * sc, static_cast<float>(b1) * sc);
  o1 = __floats2half2_rn(static_cast<float>(b2) * sc, static_cast<float>(b3) * sc);
}

template <int WARPS, bool OUT_F16, int SPLIT_K>
__global__ void d2_q8_wmma_kernel(const int8_t* __restrict__ w_qs,
                                  const __half* __restrict__ w_sc,
                                  int N, int K,
                                  const __half* __restrict__ X, int M,
                                  float* __restrict__ y_f32,
                                  __half* __restrict__ y_f16) {
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 700
  using namespace nvcuda;
  __shared__ alignas(16) uint16_t s_x_raw[16 * 136];       // __half[16][136]
  __shared__ alignas(16) uint16_t s_bc_raw[WARPS * 640];   // __half[WARPS][16][40] OR float[WARPS][16][16]

  __half* s_x = reinterpret_cast<__half*>(s_x_raw);
  const int tid = static_cast<int>(threadIdx.x);
  const int lane = tid & 31;
  const int warp = tid >> 5;
  const int nt = static_cast<int>(blockIdx.x) * WARPS + warp;
  const int NT = N >> 4;
  const int KT = K >> 5;
  const int m_base = static_cast<int>(blockIdx.y) * 16;

  const int k_chunks = K >> 7; // K / 128 (exact!)
  const int k_begin = (SPLIT_K > 1) ? ((k_chunks * static_cast<int>(blockIdx.z)) / SPLIT_K) : 0;
  const int k_end   = (SPLIT_K > 1) ? ((k_chunks * (static_cast<int>(blockIdx.z) + 1)) / SPLIT_K) : k_chunks;

  wmma::fragment<wmma::accumulator, 16, 16, 16, float> fc_acc;
  wmma::fill_fragment(fc_acc, 0.0f);

  constexpr int n_threads = WARPS * 32;
  const int wr = lane >> 1;          // 0..15
  const int wc0 = (lane & 1) << 4;   // 0 or 16
  __half* sb_warp = reinterpret_cast<__half*>(&s_bc_raw[warp * 640]);

  for (int kc = k_begin; kc < k_end; ++kc) {
    const int k_base = kc << 7;
#pragma unroll
    for (int idx = tid; idx < 256; idx += n_threads) {
      const int r = idx >> 4;
      const int c8 = idx & 15;
      const int m_g = m_base + r;
      int4 val;
      if (m_g < M) {
        val = *reinterpret_cast<const int4*>(X + static_cast<int64_t>(m_g) * K + k_base + (c8 << 3));
      } else {
        val = make_int4(0, 0, 0, 0);
      }
      *reinterpret_cast<int4*>(s_x + r * 136 + (c8 << 3)) = val;
    }
    __syncthreads();

    if (nt < NT) {
      int64_t tile_idx = static_cast<int64_t>(nt) * KT + (kc << 2);
      int4 qv_cur = *reinterpret_cast<const int4*>(w_qs + tile_idx * 512 + (lane << 4));
      float sc_cur = __half2float(__ldg(w_sc + tile_idx * 16 + wr));
#pragma unroll
      for (int g = 0; g < 4; ++g) {
        int4 qv_nxt;
        float sc_nxt;
        if (g < 3) {
          const int64_t tidx_nxt = tile_idx + 1;
          qv_nxt = *reinterpret_cast<const int4*>(w_qs + tidx_nxt * 512 + (lane << 4));
          sc_nxt = __half2float(__ldg(w_sc + tidx_nxt * 16 + wr));
        }
        __half2 h0, h1, h2, h3, h4, h5, h6, h7;
        d2_unpack4_i8_to_h2(static_cast<uint32_t>(qv_cur.x), sc_cur, h0, h1);
        d2_unpack4_i8_to_h2(static_cast<uint32_t>(qv_cur.y), sc_cur, h2, h3);
        d2_unpack4_i8_to_h2(static_cast<uint32_t>(qv_cur.z), sc_cur, h4, h5);
        d2_unpack4_i8_to_h2(static_cast<uint32_t>(qv_cur.w), sc_cur, h6, h7);
        uint4 p0, p1;
        p0.x = *reinterpret_cast<uint32_t*>(&h0);
        p0.y = *reinterpret_cast<uint32_t*>(&h1);
        p0.z = *reinterpret_cast<uint32_t*>(&h2);
        p0.w = *reinterpret_cast<uint32_t*>(&h3);
        p1.x = *reinterpret_cast<uint32_t*>(&h4);
        p1.y = *reinterpret_cast<uint32_t*>(&h5);
        p1.z = *reinterpret_cast<uint32_t*>(&h6);
        p1.w = *reinterpret_cast<uint32_t*>(&h7);
        uint4* sdst = reinterpret_cast<uint4*>(sb_warp + wr * 40 + wc0);
        sdst[0] = p0;
        sdst[1] = p1;
        __syncwarp();

        wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> fa0, fa1;
        wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::col_major> fb0, fb1;
        wmma::load_matrix_sync(fa0, s_x + (g << 5), 136);
        wmma::load_matrix_sync(fb0, sb_warp, 40);
        wmma::mma_sync(fc_acc, fa0, fb0, fc_acc);

        wmma::load_matrix_sync(fa1, s_x + (g << 5) + 16, 136);
        wmma::load_matrix_sync(fb1, sb_warp + 16, 40);
        wmma::mma_sync(fc_acc, fa1, fb1, fc_acc);
        __syncwarp();
        if (g < 3) {
          qv_cur = qv_nxt;
          sc_cur = sc_nxt;
          ++tile_idx;
        }
      }
    }
    __syncthreads();
  }

  if (nt < NT) {
    float* sc_warp = reinterpret_cast<float*>(&s_bc_raw[warp * 640]);
    wmma::store_matrix_sync(sc_warp, fc_acc, 16, wmma::mem_row_major);
    __syncwarp();
    const int n_base = nt * 16;
#pragma unroll
    for (int idx = lane; idx < 256; idx += 32) {
      const int r = idx >> 4;
      const int c = idx & 15;
      const int m_g = m_base + r;
      const int n_g = n_base + c;
      if (m_g < M && n_g < N) {
        const float val = sc_warp[idx];
        if constexpr (SPLIT_K > 1) {
          y_f32[(static_cast<int64_t>(blockIdx.z) * M + m_g) * N + n_g] = val;
        } else if constexpr (OUT_F16) {
          y_f16[static_cast<int64_t>(m_g) * N + n_g] = __float2half_rn(val);
        } else {
          y_f32[static_cast<int64_t>(m_g) * N + n_g] = val;
        }
      }
    }
  }
#else
  (void)w_qs; (void)w_sc; (void)N; (void)K; (void)X; (void)M; (void)y_f32; (void)y_f16;
  __trap();
#endif
}

// High-occupancy Intra-CTA Split-K Q8_0 WMMA kernel (1 N-tile/CTA, WARPS_K warps split K with ZERO barriers in K-loop!)
template <int WARPS_K, bool OUT_F16, int GRID_SK>
__global__ void d2_q8_wmma_k_kernel(const int8_t* __restrict__ w_qs,
                                    const __half* __restrict__ w_sc,
                                    int N, int K,
                                    const __half* __restrict__ X, int M,
                                    float* __restrict__ y_f32,
                                    __half* __restrict__ y_f16) {
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 700
  using namespace nvcuda;
  // Per-warp private buffers: sx[16][40] (1280 B) + sb[16][40] (1280 B) = 2560 B/warp
  // Reused in epilogue as float s_red[WARPS_K][256] (1024 B/warp <= 2560 B/warp)!
  __shared__ alignas(16) uint16_t s_raw[WARPS_K * 1280];

  const int tid = static_cast<int>(threadIdx.x);
  const int lane = tid & 31;
  const int warp = tid >> 5;
  const int nt = static_cast<int>(blockIdx.x);
  const int NT = N >> 4;
  if (nt >= NT) return;
  const int KT = K >> 5;
  const int m_base = static_cast<int>(blockIdx.y) * 16;

  const int kt_begin = (GRID_SK > 1) ? ((KT * static_cast<int>(blockIdx.z)) / GRID_SK) : 0;
  const int kt_end   = (GRID_SK > 1) ? ((KT * (static_cast<int>(blockIdx.z) + 1)) / GRID_SK) : KT;

  wmma::fragment<wmma::accumulator, 16, 16, 16, float> fc_acc;
  wmma::fill_fragment(fc_acc, 0.0f);

  __half* sx_w = reinterpret_cast<__half*>(&s_raw[warp * 1280]);
  __half* sb_w = reinterpret_cast<__half*>(&s_raw[warp * 1280 + 640]);

  const int wr = lane >> 1;          // 0..15
  const int wc0 = (lane & 1) << 4;   // 0 or 16
  const int m_row = m_base + wr;
  const bool m_valid = (m_row < M);
  const __half* x_row_ptr = m_valid ? (X + static_cast<int64_t>(m_row) * K) : nullptr;
  const int64_t tile_base = static_cast<int64_t>(nt) * KT;

  for (int kt = kt_begin + warp; kt < kt_end; kt += WARPS_K) {
    // 1. Load X[16, 32] from L2 into sx_w[16][40] (2x int4 per lane, 100% coalesced)
    const int k_off = (kt << 5) + wc0;
    int4 x0, x1;
    if (m_valid) {
      x0 = *reinterpret_cast<const int4*>(x_row_ptr + k_off);
      x1 = *reinterpret_cast<const int4*>(x_row_ptr + k_off + 8);
    } else {
      x0 = make_int4(0, 0, 0, 0);
      x1 = make_int4(0, 0, 0, 0);
    }
    int4* xdst = reinterpret_cast<int4*>(sx_w + wr * 40 + wc0);
    xdst[0] = x0;
    xdst[1] = x1;

    // 2. Load Q8_0 tile [16, 32] (1x int4 per lane) + scale, unpack to sb_w[16][40]
    const int64_t tile_idx = tile_base + kt;
    const int4 qv = *reinterpret_cast<const int4*>(w_qs + tile_idx * 512 + (lane << 4));
    const float sc = __half2float(__ldg(w_sc + tile_idx * 16 + wr));
    __half2 h0, h1, h2, h3, h4, h5, h6, h7;
    d2_unpack4_i8_to_h2(static_cast<uint32_t>(qv.x), sc, h0, h1);
    d2_unpack4_i8_to_h2(static_cast<uint32_t>(qv.y), sc, h2, h3);
    d2_unpack4_i8_to_h2(static_cast<uint32_t>(qv.z), sc, h4, h5);
    d2_unpack4_i8_to_h2(static_cast<uint32_t>(qv.w), sc, h6, h7);
    uint4 p0, p1;
    p0.x = *reinterpret_cast<uint32_t*>(&h0);
    p0.y = *reinterpret_cast<uint32_t*>(&h1);
    p0.z = *reinterpret_cast<uint32_t*>(&h2);
    p0.w = *reinterpret_cast<uint32_t*>(&h3);
    p1.x = *reinterpret_cast<uint32_t*>(&h4);
    p1.y = *reinterpret_cast<uint32_t*>(&h5);
    p1.z = *reinterpret_cast<uint32_t*>(&h6);
    p1.w = *reinterpret_cast<uint32_t*>(&h7);
    uint4* sdst = reinterpret_cast<uint4*>(sb_w + wr * 40 + wc0);
    sdst[0] = p0;
    sdst[1] = p1;
    __syncwarp();

    // 3. Two 16x16x16 Volta HMMA ops (ZERO __syncthreads() in entire K-loop!)
    wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> fa0, fa1;
    wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::col_major> fb0, fb1;
    wmma::load_matrix_sync(fa0, sx_w, 40);
    wmma::load_matrix_sync(fb0, sb_w, 40);
    wmma::mma_sync(fc_acc, fa0, fb0, fc_acc);

    wmma::load_matrix_sync(fa1, sx_w + 16, 40);
    wmma::load_matrix_sync(fb1, sb_w + 16, 40);
    wmma::mma_sync(fc_acc, fa1, fb1, fc_acc);
    __syncwarp();
  }

  // Single CTA reduction across WARPS_K warps in shared memory
  // Must wait for ALL warps to finish reading s_raw before reusing s_raw as s_red!
  __syncthreads();
  float* s_red = reinterpret_cast<float*>(s_raw);
  wmma::store_matrix_sync(s_red + warp * 256, fc_acc, 16, wmma::mem_row_major);
  __syncthreads();

  const int n_base = nt * 16;
  constexpr int n_threads = WARPS_K * 32;
  for (int idx = tid; idx < 256; idx += n_threads) {
    const int r = idx >> 4;
    const int c = idx & 15;
    const int m_g = m_base + r;
    const int n_g = n_base + c;
    if (m_g < M && n_g < N) {
      float sum = s_red[idx];
#pragma unroll
      for (int w = 1; w < WARPS_K; ++w) sum += s_red[w * 256 + idx];
      if constexpr (GRID_SK > 1) {
        y_f32[(static_cast<int64_t>(blockIdx.z) * M + m_g) * N + n_g] = sum;
      } else if constexpr (OUT_F16) {
        y_f16[static_cast<int64_t>(m_g) * N + n_g] = __float2half_rn(sum);
      } else {
        y_f32[static_cast<int64_t>(m_g) * N + n_g] = sum;
      }
    }
  }
#else
  (void)w_qs; (void)w_sc; (void)N; (void)K; (void)X; (void)M; (void)y_f32; (void)y_f16;
  __trap();
#endif
}

template <bool OUT_F16>
__global__ void d2_splitk_reduce_kernel(const float* __restrict__ partials, int split_k, int total_elems,
                                        float* __restrict__ out_f32, __half* __restrict__ out_f16) {
  const int i = static_cast<int>(blockIdx.x) * static_cast<int>(blockDim.x) + static_cast<int>(threadIdx.x);
  if (i >= total_elems) return;
  float sum = 0.0f;
#pragma unroll 4
  for (int s = 0; s < split_k; ++s) sum += partials[static_cast<int64_t>(s) * total_elems + i];
  if constexpr (OUT_F16) out_f16[i] = __float2half_rn(sum);
  else out_f32[i] = sum;
}

// Fused SplitK-Reduce + Interleaved SwiGLU (eliminates d_gu_f16 roundtrip + 5 kernels/draft!)
__global__ void d2_splitk_reduce_swiglu_kernel(const float* __restrict__ partials, int split_k,
                                               int B, int inter, __half* __restrict__ out_f16) {
  const int t = static_cast<int>(blockIdx.y);
  const int i = static_cast<int>(blockIdx.x) * static_cast<int>(blockDim.x) + static_cast<int>(threadIdx.x);
  if (t >= B || i >= inter) return;
  const int64_t stride = static_cast<int64_t>(B) * (2 * inter);
  const int64_t off_g = static_cast<int64_t>(t) * (2 * inter) + i;
  const int64_t off_u = off_g + inter;
  float g = 0.0f, u = 0.0f;
#pragma unroll 4
  for (int s = 0; s < split_k; ++s) {
    const int64_t sb = static_cast<int64_t>(s) * stride;
    g += partials[sb + off_g];
    u += partials[sb + off_u];
  }
  const float act = (g / (1.0f + __expf(-g))) * u;
  out_f16[static_cast<int64_t>(t) * inter + i] = __float2half_rn(act);
}

// Fused SplitK-Reduce + GDCC Stage-1 + Residual Add (eliminates d_o_f32/d_down_f32 roundtrip + 10 kernels/draft!)
__global__ void d2_splitk_reduce_gdcc1_kernel(const float* __restrict__ partials, int split_k,
                                              const float* __restrict__ dyn, const float* __restrict__ base,
                                              int B, int H, int groups, float* __restrict__ residual_io) {
  const int t = static_cast<int>(blockIdx.y);
  const int c = static_cast<int>(blockIdx.x) * static_cast<int>(blockDim.x) + static_cast<int>(threadIdx.x);
  if (t >= B || c >= H) return;
  const int64_t stride = static_cast<int64_t>(B) * H;
  const int64_t off_cur = static_cast<int64_t>(t) * H + c;
  float x_cur = 0.0f;
#pragma unroll 4
  for (int s = 0; s < split_k; ++s) x_cur += partials[static_cast<int64_t>(s) * stride + off_cur];
  const int g = c >> 4;
  const float* dt = dyn + static_cast<int64_t>(t) * (4 * groups) + (2 * groups);
  const float* bs = base + static_cast<int64_t>(2 * H);
  float acc = (bs[c] + dt[g]) * x_cur;
  if (t > 0) {
    const int64_t off_prev = static_cast<int64_t>(t - 1) * H + c;
    float x_prev = 0.0f;
#pragma unroll 4
    for (int s = 0; s < split_k; ++s) x_prev += partials[static_cast<int64_t>(s) * stride + off_prev];
    acc = fmaf(bs[H + c] + dt[groups + g], x_prev, acc);
  }
  residual_io[off_cur] += acc;
}

// Fused SplitK-Reduce (attn_kproj/mlp_kproj) + GDCC Stage-0 via warp-shuffle broadcast (eliminates 10 kernels/draft!)
__global__ void d2_splitk_reduce_gdcc0_kernel(const float* __restrict__ partials, int split_k,
                                              const float* __restrict__ norm_f32, const float* __restrict__ base,
                                              int B, int H, int groups,
                                              float* __restrict__ dyn_out, __half* __restrict__ out_f16) {
  const int t = static_cast<int>(blockIdx.y);
  const int c = static_cast<int>(blockIdx.x) * static_cast<int>(blockDim.x) + static_cast<int>(threadIdx.x);
  if (t >= B || c >= H) return;
  const int lane = static_cast<int>(threadIdx.x) & 31;
  const int g = c >> 4;     // 0..159 (group_size = 16 -> 16 contiguous threads in half-warp!)
  const int sub = c & 15;   // 0..15
  const int dyn_dim = 4 * groups;
  const int64_t stride = static_cast<int64_t>(B) * dyn_dim;

  float dval = 0.0f;
  if (sub < 4) {
    const int64_t col_dyn = static_cast<int64_t>(sub) * groups + g;
    const int64_t off = static_cast<int64_t>(t) * dyn_dim + col_dyn;
#pragma unroll 4
    for (int s = 0; s < split_k; ++s) dval += partials[static_cast<int64_t>(s) * stride + off];
    dyn_out[off] = dval;
  }
  const int half_base = lane & 16;
  const float dt0 = __shfl_sync(0xffffffffu, dval, half_base + 0);
  const float dt1 = __shfl_sync(0xffffffffu, dval, half_base + 1);
  float acc = (base[c] + dt0) * norm_f32[static_cast<int64_t>(t) * H + c];
  if (t > 0) {
    acc = fmaf(base[H + c] + dt1, norm_f32[static_cast<int64_t>(t - 1) * H + c], acc);
  }
  out_f16[static_cast<int64_t>(t) * H + c] = __float2half_rn(acc);
}

// Fused SplitK-Reduce + Q/K RMSNorm + NeoX RoPE + V-Copy (generalized over q_heads, kv_heads, rope_theta)
__global__ void d2_splitk_qkv_prep_kernel(const float* __restrict__ partials, int split_k, int row_stride,
                                          const float* __restrict__ q_norm_w, const float* __restrict__ k_norm_w,
                                          const D2DraftCtrl* __restrict__ ctrl, int start_pos_linear,
                                          int B, int q_heads, int kv_heads, float eps, float rope_log2_step,
                                          __half* __restrict__ q_out,
                                          __half* __restrict__ k_out,
                                          __half* __restrict__ v_out) {
  __shared__ float s_x[128];
  __shared__ float s_warp[4];
  const int h = static_cast<int>(blockIdx.x);
  const int t = static_cast<int>(blockIdx.y); // 0..B-1
  const int tid = static_cast<int>(threadIdx.x); // 0..127
  const int total_h = q_heads + 2 * kv_heads;
  if (h >= total_h || t >= B || tid >= 128) return;

  const int64_t stride = static_cast<int64_t>(B) * row_stride;
  const int64_t off = static_cast<int64_t>(t) * row_stride + h * 128 + tid;
  float v = 0.0f;
#pragma unroll
  for (int s = 0; s < split_k; ++s) v += partials[static_cast<int64_t>(s) * stride + off];

  if (h >= q_heads + kv_heads) {
    v_out[(static_cast<int64_t>(t) * kv_heads + (h - q_heads - kv_heads)) * 128 + tid] = __float2half_rn(v);
    return;
  }
  const bool is_q = (h < q_heads);
  const float* nw = is_q ? q_norm_w : k_norm_w;
  s_x[tid] = v;
  float ss = v * v;
  const int lane = tid & 31, warp = tid >> 5;
  for (int o = 16; o > 0; o >>= 1) ss += __shfl_down_sync(0xffffffffu, ss, o);
  if (lane == 0) s_warp[warp] = ss;
  __syncthreads();
  if (warp == 0) {
    float tot = (lane < 4) ? s_warp[lane] : 0.0f;
    for (int o = 2; o > 0; o >>= 1) tot += __shfl_down_sync(0xffffffffu, tot, o);
    if (lane == 0) s_warp[0] = rsqrtf(tot / 128.0f + eps);
  }
  __syncthreads();
  s_x[tid] = v * s_warp[0] * nw[tid];
  __syncthreads();

  const int base_pos = ctrl ? ctrl->start_pos : start_pos_linear;
  const int pos = base_pos + t;
  const int j = tid & 63;
  const float inv_freq = exp2f(static_cast<float>(-2 * j) * rope_log2_step);
  const float ang = static_cast<float>(pos) * inv_freq;
  float s, c;
  __sincosf(ang, &s, &c);
  const float x0 = s_x[j];
  const float x1 = s_x[j + 64];
  const float y = (tid < 64) ? (x0 * c - x1 * s) : (x1 * c + x0 * s);
  if (is_q) q_out[(static_cast<int64_t>(t) * q_heads + h) * 128 + tid] = __float2half_rn(y);
  else k_out[(static_cast<int64_t>(t) * kv_heads + (h - q_heads)) * 128 + tid] = __float2half_rn(y);
}

// 0-ULP bit-exact Multi-Slot Batched SplitK-Reduce + GDCC Stage-0
__global__ void d2_splitk_reduce_gdcc0_batch_kernel(const float* __restrict__ partials, int split_k,
                                                    const float* __restrict__ norm_f32, const float* __restrict__ base,
                                                    int total_rows, int B, int H, int groups,
                                                    float* __restrict__ dyn_out, __half* __restrict__ out_f16) {
  const int row = static_cast<int>(blockIdx.y);
  const int c = static_cast<int>(blockIdx.x) * static_cast<int>(blockDim.x) + static_cast<int>(threadIdx.x);
  if (row >= total_rows || c >= H) return;
  const int t_local = row % B;
  const int lane = static_cast<int>(threadIdx.x) & 31;
  const int g = c >> 4;
  const int sub = c & 15;
  const int dyn_dim = 4 * groups;
  const int64_t stride = static_cast<int64_t>(total_rows) * dyn_dim;

  float dval = 0.0f;
  if (sub < 4) {
    const int64_t col_dyn = static_cast<int64_t>(sub) * groups + g;
    const int64_t off = static_cast<int64_t>(row) * dyn_dim + col_dyn;
#pragma unroll 4
    for (int s = 0; s < split_k; ++s) dval += partials[static_cast<int64_t>(s) * stride + off];
    dyn_out[off] = dval;
  }
  const int half_base = lane & 16;
  const float dt0 = __shfl_sync(0xffffffffu, dval, half_base + 0);
  const float dt1 = __shfl_sync(0xffffffffu, dval, half_base + 1);
  float acc = (base[c] + dt0) * norm_f32[static_cast<int64_t>(row) * H + c];
  if (t_local > 0) {
    acc = fmaf(base[H + c] + dt1, norm_f32[static_cast<int64_t>(row - 1) * H + c], acc);
  }
  out_f16[static_cast<int64_t>(row) * H + c] = __float2half_rn(acc);
}

// 0-ULP bit-exact Multi-Slot Batched SplitK-Reduce + GDCC Stage-1 + Residual Add
__global__ void d2_splitk_reduce_gdcc1_batch_kernel(const float* __restrict__ partials, int split_k,
                                                    const float* __restrict__ dyn, const float* __restrict__ base,
                                                    int total_rows, int B, int H, int groups,
                                                    float* __restrict__ residual_io) {
  const int row = static_cast<int>(blockIdx.y);
  const int c = static_cast<int>(blockIdx.x) * static_cast<int>(blockDim.x) + static_cast<int>(threadIdx.x);
  if (row >= total_rows || c >= H) return;
  const int t_local = row % B;
  const int64_t stride = static_cast<int64_t>(total_rows) * H;
  const int64_t off_cur = static_cast<int64_t>(row) * H + c;
  float x_cur = 0.0f;
#pragma unroll 4
  for (int s = 0; s < split_k; ++s) x_cur += partials[static_cast<int64_t>(s) * stride + off_cur];
  const int g = c >> 4;
  const float* dt = dyn + static_cast<int64_t>(row) * (4 * groups) + (2 * groups);
  const float* bs = base + static_cast<int64_t>(2 * H);
  float acc = (bs[c] + dt[g]) * x_cur;
  if (t_local > 0) {
    const int64_t off_prev = static_cast<int64_t>(row - 1) * H + c;
    float x_prev = 0.0f;
#pragma unroll 4
    for (int s = 0; s < split_k; ++s) x_prev += partials[static_cast<int64_t>(s) * stride + off_prev];
    acc = fmaf(bs[H + c] + dt[groups + g], x_prev, acc);
  }
  residual_io[off_cur] += acc;
}

// 0-ULP bit-exact Multi-Slot Batched SplitK-Reduce + Q/K RMSNorm + NeoX RoPE + V-Copy
__global__ void d2_splitk_qkv_prep_batch_kernel(const float* __restrict__ partials, int split_k, int row_stride,
                                                const float* __restrict__ q_norm_w, const float* __restrict__ k_norm_w,
                                                const D2BatchCtrl* __restrict__ ctrl,
                                                int total_rows, int B, int q_heads, int kv_heads,
                                                float eps, float rope_log2_step,
                                                __half* __restrict__ q_out,
                                                __half* __restrict__ k_out,
                                                __half* __restrict__ v_out) {
  __shared__ float s_x[128];
  __shared__ float s_warp[4];
  const int h = static_cast<int>(blockIdx.x);
  const int row = static_cast<int>(blockIdx.y);
  const int tid = static_cast<int>(threadIdx.x);
  const int total_h = q_heads + 2 * kv_heads;
  if (h >= total_h || row >= total_rows || tid >= 128) return;

  const int64_t stride = static_cast<int64_t>(total_rows) * row_stride;
  const int64_t off = static_cast<int64_t>(row) * row_stride + h * 128 + tid;
  float sum = 0.0f;
#pragma unroll
  for (int s = 0; s < split_k; ++s) sum += partials[static_cast<int64_t>(s) * stride + off];
  const __half vh = __float2half_rn(sum);

  if (h >= q_heads + kv_heads) {
    const int hv = h - (q_heads + kv_heads);
    v_out[(static_cast<int64_t>(row) * kv_heads + hv) * 128 + tid] = vh;
    return;
  }

  const bool is_q = (h < q_heads);
  const float* norm_w = is_q ? q_norm_w : k_norm_w;
  const float v = __half2float(vh);
  s_x[tid] = v;
  float ss = v * v;
  const int lane = tid & 31, warp = tid >> 5;
  for (int off_s = 16; off_s > 0; off_s >>= 1) ss += __shfl_down_sync(0xffffffffu, ss, off_s);
  if (lane == 0) s_warp[warp] = ss;
  __syncthreads();
  if (warp == 0) {
    float tot = (lane < 4) ? s_warp[lane] : 0.0f;
    for (int off_s = 2; off_s > 0; off_s >>= 1) tot += __shfl_down_sync(0xffffffffu, tot, off_s);
    if (lane == 0) s_warp[0] = rsqrtf(tot / 128.0f + eps);
  }
  __syncthreads();
  const float rr = s_warp[0];
  s_x[tid] = v * rr * norm_w[tid];
  __syncthreads();

  const int b = row / B;
  const int t_local = row - b * B;
  const int pos = ctrl->start_pos[b] + t_local;
  const int j = tid & 63;
  const float inv_freq = exp2f(static_cast<float>(-2 * j) * rope_log2_step);
  const float ang = static_cast<float>(pos) * inv_freq;
  float s, c;
  __sincosf(ang, &s, &c);
  const float x0 = s_x[j];
  const float x1 = s_x[j + 64];
  const float y = (tid < 64) ? (x0 * c - x1 * s) : (x1 * c + x0 * s);
  if (is_q) q_out[(static_cast<int64_t>(row) * q_heads + h) * 128 + tid] = __float2half_rn(y);
  else k_out[(static_cast<int64_t>(row) * kv_heads + (h - q_heads)) * 128 + tid] = __float2half_rn(y);
}

// Fused SplitK-Reduce + K-RMSNorm+RoPE (exp2f) + V-scatter for ingest (generalized over kv_heads, rope_theta)
__global__ void d2_splitk_kv_ingest_kernel(const float* __restrict__ partials, int split_k,
                                           const float* __restrict__ k_norm_w,
                                           const int32_t* __restrict__ positions,
                                           int B, int kv_heads, float eps, float rope_log2_step,
                                           __half* __restrict__ k_cache,
                                           __half* __restrict__ v_cache,
                                           int max_ctx,
                                           int kv_ring_mask = 0,
                                           const int32_t* __restrict__ slots = nullptr,
                                           int64_t kv_slot_stride = 0) {
  __shared__ float s_x[128];
  __shared__ float s_warp[4];
  const int h = static_cast<int>(blockIdx.x);   // 0 .. 2*kv_heads - 1
  const int t = static_cast<int>(blockIdx.y);   // 0..B-1
  const int tid = static_cast<int>(threadIdx.x);// 0..127
  if (h >= 2 * kv_heads || t >= B || tid >= 128) return;
  const int pos = positions[t];
  if (pos < 0 || pos >= max_ctx) return;
  const int sl = slots ? slots[t] : 0;
  if (sl < 0) return;
  const int64_t slot_off = static_cast<int64_t>(sl) * kv_slot_stride;
  const int wpos = (kv_ring_mask > 0) ? (pos & kv_ring_mask) : pos;

  const int row_elems = 2 * kv_heads * 128;
  const int64_t stride = static_cast<int64_t>(B) * row_elems;
  const int64_t off = static_cast<int64_t>(t) * row_elems + h * 128 + tid;
  float v = 0.0f;
#pragma unroll 4
  for (int s = 0; s < split_k; ++s) v += partials[static_cast<int64_t>(s) * stride + off];

  if (h >= kv_heads) {
    v_cache[slot_off + (static_cast<int64_t>(wpos) * kv_heads + (h - kv_heads)) * 128 + tid] = __float2half_rn(v);
    return;
  }
  s_x[tid] = v;
  float ss = v * v;
  const int lane = tid & 31, warp = tid >> 5;
  for (int o = 16; o > 0; o >>= 1) ss += __shfl_down_sync(0xffffffffu, ss, o);
  if (lane == 0) s_warp[warp] = ss;
  __syncthreads();
  if (warp == 0) {
    float tot = (lane < 4) ? s_warp[lane] : 0.0f;
    for (int o = 2; o > 0; o >>= 1) tot += __shfl_down_sync(0xffffffffu, tot, o);
    if (lane == 0) s_warp[0] = rsqrtf(tot / 128.0f + eps);
  }
  __syncthreads();
  s_x[tid] = v * s_warp[0] * k_norm_w[tid];
  __syncthreads();
  const int j = tid & 63;
  const float inv_freq = exp2f(static_cast<float>(-2 * j) * rope_log2_step);
  const float ang = static_cast<float>(pos) * inv_freq;
  float s, c;
  __sincosf(ang, &s, &c);
  const float x0 = s_x[j], x1 = s_x[j + 64];
  const float y = (tid < 64) ? (x0 * c - x1 * s) : (x1 * c + x0 * s);
  k_cache[slot_off + (static_cast<int64_t>(wpos) * kv_heads + h) * 128 + tid] = __float2half_rn(y);
}

// ---- Volta sm_70 Tile-Packed Q4_1 (Asymmetric 4-bit) WMMA (16x16x16 Tensor Core) + GPU Packer ------------------------
// Layout:
//   w_q4: [N/16, K/32, 16, 16] uint8_t  (256 B/tile, 8B uint2 coalesced load per warp lane = 2x less HBM than Q8_0!)
//   w_sm: [N/16, K/32, 16]     __half2  (64 B/tile, {scale, min} per row per 32-K group -> single HFMA2 dequant!)
__global__ void d2_pack_f16_to_q4_tile_kernel(const __half* __restrict__ w_f16, int N, int K,
                                              uint8_t* __restrict__ w_q4, __half2* __restrict__ w_sm) {
  const int nt = static_cast<int>(blockIdx.x); // 0 .. N/16 - 1
  const int kt = static_cast<int>(blockIdx.y); // 0 .. K/32 - 1
  const int r = static_cast<int>(threadIdx.x >> 5); // 0..15 (1 warp per row)
  const int c = static_cast<int>(threadIdx.x & 31); // 0..31
  const int KT = K >> 5;
  const float v = __half2float(w_f16[static_cast<int64_t>(nt * 16 + r) * K + kt * 32 + c]);
  float mn = v, mx = v;
  for (int off = 16; off > 0; off >>= 1) {
    mn = fminf(mn, __shfl_xor_sync(0xffffffffu, mn, off));
    mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, off));
  }
  const float span = mx - mn;
  const float sc = (span > 1e-8f) ? (span / 15.0f) : 0.0f;
  const float inv = (sc > 0.0f) ? (1.0f / sc) : 0.0f;
  int q = __float2int_rn((v - mn) * inv);
  if (q < 0) q = 0;
  if (q > 15) q = 15;
  const int q_hi = __shfl_down_sync(0xffffffffu, q, 1);
  const int64_t tile_idx = static_cast<int64_t>(nt) * KT + kt;
  if ((c & 1) == 0) {
    w_q4[tile_idx * 256 + r * 16 + (c >> 1)] = static_cast<uint8_t>((q_hi << 4) | q);
  }
  if (c == 0) {
    w_sm[tile_idx * 16 + r] = __halves2half2(__float2half_rn(sc), __float2half_rn(mn));
  }
}

__device__ __forceinline__ void d2_unpack4_u8_q4_to_h2(uint32_t u, __half2 sc2, __half2 mn2, __half2 c1024,
                                                       __half2& o0, __half2& o1, __half2& o2, __half2& o3) {
  auto dec = [&](uint32_t b) -> __half2 {
    const uint32_t raw = 0x64006400u | (b & 0x0Fu) | ((b & 0xF0u) << 12);
    return __hfma2(__hsub2(*reinterpret_cast<const __half2*>(&raw), c1024), sc2, mn2);
  };
  o0 = dec(u & 0xFFu);
  o1 = dec((u >> 8) & 0xFFu);
  o2 = dec((u >> 16) & 0xFFu);
  o3 = dec(u >> 24);
}

template <int WARPS, bool OUT_F16, int SPLIT_K>
__global__ void d2_q4_wmma_kernel(const uint8_t* __restrict__ w_q4,
                                  const __half2* __restrict__ w_sm,
                                  int N, int K,
                                  const __half* __restrict__ X, int M,
                                  float* __restrict__ y_f32,
                                  __half* __restrict__ y_f16) {
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 700
  using namespace nvcuda;
  __shared__ alignas(16) uint16_t s_x_raw[16 * 136];
  __shared__ alignas(16) uint16_t s_bc_raw[WARPS * 640];

  __half* s_x = reinterpret_cast<__half*>(s_x_raw);
  const int tid = static_cast<int>(threadIdx.x);
  const int lane = tid & 31;
  const int warp = tid >> 5;
  const int nt = static_cast<int>(blockIdx.x) * WARPS + warp;
  const int NT = N >> 4;
  const int KT = K >> 5;
  const int m_base = static_cast<int>(blockIdx.y) * 16;

  const int k_chunks = K >> 7; // K / 128
  const int k_begin = (SPLIT_K > 1) ? ((k_chunks * static_cast<int>(blockIdx.z)) / SPLIT_K) : 0;
  const int k_end   = (SPLIT_K > 1) ? ((k_chunks * (static_cast<int>(blockIdx.z) + 1)) / SPLIT_K) : k_chunks;

  wmma::fragment<wmma::accumulator, 16, 16, 16, float> fc_acc;
  wmma::fill_fragment(fc_acc, 0.0f);

  constexpr int n_threads = WARPS * 32;
  const int wr = lane >> 1;          // 0..15
  const int wc0 = (lane & 1) << 4;   // 0 or 16
  __half* sb_warp = reinterpret_cast<__half*>(&s_bc_raw[warp * 640]);
  const __half2 c1024 = __float2half2_rn(1024.0f);

  for (int kc = k_begin; kc < k_end; ++kc) {
    const int k_base = kc << 7;
#pragma unroll
    for (int idx = tid; idx < 256; idx += n_threads) {
      const int r = idx >> 4;
      const int c8 = idx & 15;
      const int m_g = m_base + r;
      int4 val;
      if (m_g < M) {
        val = *reinterpret_cast<const int4*>(X + static_cast<int64_t>(m_g) * K + k_base + (c8 << 3));
      } else {
        val = make_int4(0, 0, 0, 0);
      }
      *reinterpret_cast<int4*>(s_x + r * 136 + (c8 << 3)) = val;
    }
    __syncthreads();

    if (nt < NT) {
      int64_t tile_idx = static_cast<int64_t>(nt) * KT + (kc << 2);
      uint2 qv_cur = *reinterpret_cast<const uint2*>(w_q4 + tile_idx * 256 + (lane << 3));
      __half2 sm_cur = __ldg(w_sm + tile_idx * 16 + wr);
#pragma unroll
      for (int g = 0; g < 4; ++g) {
        uint2 qv_nxt;
        __half2 sm_nxt;
        if (g < 3) {
          const int64_t tidx_nxt = tile_idx + 1;
          qv_nxt = *reinterpret_cast<const uint2*>(w_q4 + tidx_nxt * 256 + (lane << 3));
          sm_nxt = __ldg(w_sm + tidx_nxt * 16 + wr);
        }
        const __half2 sc2 = __half2half2(__low2half(sm_cur));
        const __half2 mn2 = __half2half2(__high2half(sm_cur));
        __half2 h0, h1, h2, h3, h4, h5, h6, h7;
        d2_unpack4_u8_q4_to_h2(qv_cur.x, sc2, mn2, c1024, h0, h1, h2, h3);
        d2_unpack4_u8_q4_to_h2(qv_cur.y, sc2, mn2, c1024, h4, h5, h6, h7);
        uint4 p0, p1;
        p0.x = *reinterpret_cast<uint32_t*>(&h0);
        p0.y = *reinterpret_cast<uint32_t*>(&h1);
        p0.z = *reinterpret_cast<uint32_t*>(&h2);
        p0.w = *reinterpret_cast<uint32_t*>(&h3);
        p1.x = *reinterpret_cast<uint32_t*>(&h4);
        p1.y = *reinterpret_cast<uint32_t*>(&h5);
        p1.z = *reinterpret_cast<uint32_t*>(&h6);
        p1.w = *reinterpret_cast<uint32_t*>(&h7);
        uint4* sdst = reinterpret_cast<uint4*>(sb_warp + wr * 40 + wc0);
        sdst[0] = p0;
        sdst[1] = p1;
        __syncwarp();

        wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> fa0, fa1;
        wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::col_major> fb0, fb1;
        wmma::load_matrix_sync(fa0, s_x + (g << 5), 136);
        wmma::load_matrix_sync(fb0, sb_warp, 40);
        wmma::mma_sync(fc_acc, fa0, fb0, fc_acc);

        wmma::load_matrix_sync(fa1, s_x + (g << 5) + 16, 136);
        wmma::load_matrix_sync(fb1, sb_warp + 16, 40);
        wmma::mma_sync(fc_acc, fa1, fb1, fc_acc);
        __syncwarp();
        if (g < 3) {
          qv_cur = qv_nxt;
          sm_cur = sm_nxt;
          ++tile_idx;
        }
      }
    }
    __syncthreads();
  }

  if (nt < NT) {
    float* sc_warp = reinterpret_cast<float*>(&s_bc_raw[warp * 640]);
    wmma::store_matrix_sync(sc_warp, fc_acc, 16, wmma::mem_row_major);
    __syncwarp();
    const int n_base = nt * 16;
#pragma unroll
    for (int idx = lane; idx < 256; idx += 32) {
      const int r = idx >> 4;
      const int c = idx & 15;
      const int m_g = m_base + r;
      const int n_g = n_base + c;
      if (m_g < M && n_g < N) {
        const float val = sc_warp[idx];
        if constexpr (SPLIT_K > 1) {
          y_f32[(static_cast<int64_t>(blockIdx.z) * M + m_g) * N + n_g] = val;
        } else if constexpr (OUT_F16) {
          y_f16[static_cast<int64_t>(m_g) * N + n_g] = __float2half_rn(val);
        } else {
          y_f32[static_cast<int64_t>(m_g) * N + n_g] = val;
        }
      }
    }
  }
#else
  (void)w_q4; (void)w_sm; (void)N; (void)K; (void)X; (void)M; (void)y_f32; (void)y_f16;
  __trap();
#endif
}

template <int WARPS_K, bool OUT_F16, int GRID_SK>
__global__ void d2_q4_wmma_k_kernel(const uint8_t* __restrict__ w_q4,
                                    const __half2* __restrict__ w_sm,
                                    int N, int K,
                                    const __half* __restrict__ X, int M,
                                    float* __restrict__ y_f32,
                                    __half* __restrict__ y_f16) {
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 700
  using namespace nvcuda;
  __shared__ alignas(16) uint16_t s_raw[WARPS_K * 1280];

  const int tid = static_cast<int>(threadIdx.x);
  const int lane = tid & 31;
  const int warp = tid >> 5;
  const int nt = static_cast<int>(blockIdx.x);
  const int NT = N >> 4;
  if (nt >= NT) return;
  const int KT = K >> 5;
  const int m_base = static_cast<int>(blockIdx.y) * 16;

  const int kt_begin = (GRID_SK > 1) ? ((KT * static_cast<int>(blockIdx.z)) / GRID_SK) : 0;
  const int kt_end   = (GRID_SK > 1) ? ((KT * (static_cast<int>(blockIdx.z) + 1)) / GRID_SK) : KT;

  wmma::fragment<wmma::accumulator, 16, 16, 16, float> fc_acc;
  wmma::fill_fragment(fc_acc, 0.0f);

  __half* sx_w = reinterpret_cast<__half*>(&s_raw[warp * 1280]);
  __half* sb_w = reinterpret_cast<__half*>(&s_raw[warp * 1280 + 640]);

  const int wr = lane >> 1;
  const int wc0 = (lane & 1) << 4;
  const int m_row = m_base + wr;
  const bool m_valid = (m_row < M);
  const __half* x_row_ptr = m_valid ? (X + static_cast<int64_t>(m_row) * K) : nullptr;
  const int64_t tile_base = static_cast<int64_t>(nt) * KT;
  const __half2 c1024 = __float2half2_rn(1024.0f);

  for (int kt = kt_begin + warp; kt < kt_end; kt += WARPS_K) {
    const int k_off = (kt << 5) + wc0;
    int4 x0, x1;
    if (m_valid) {
      x0 = *reinterpret_cast<const int4*>(x_row_ptr + k_off);
      x1 = *reinterpret_cast<const int4*>(x_row_ptr + k_off + 8);
    } else {
      x0 = make_int4(0, 0, 0, 0);
      x1 = make_int4(0, 0, 0, 0);
    }
    int4* xdst = reinterpret_cast<int4*>(sx_w + wr * 40 + wc0);
    xdst[0] = x0;
    xdst[1] = x1;

    const int64_t tile_idx = tile_base + kt;
    const uint2 qv = *reinterpret_cast<const uint2*>(w_q4 + tile_idx * 256 + (lane << 3));
    const __half2 sm = __ldg(w_sm + tile_idx * 16 + wr);
    const __half2 sc2 = __half2half2(__low2half(sm));
    const __half2 mn2 = __half2half2(__high2half(sm));
    __half2 h0, h1, h2, h3, h4, h5, h6, h7;
    d2_unpack4_u8_q4_to_h2(qv.x, sc2, mn2, c1024, h0, h1, h2, h3);
    d2_unpack4_u8_q4_to_h2(qv.y, sc2, mn2, c1024, h4, h5, h6, h7);
    uint4 p0, p1;
    p0.x = *reinterpret_cast<uint32_t*>(&h0);
    p0.y = *reinterpret_cast<uint32_t*>(&h1);
    p0.z = *reinterpret_cast<uint32_t*>(&h2);
    p0.w = *reinterpret_cast<uint32_t*>(&h3);
    p1.x = *reinterpret_cast<uint32_t*>(&h4);
    p1.y = *reinterpret_cast<uint32_t*>(&h5);
    p1.z = *reinterpret_cast<uint32_t*>(&h6);
    p1.w = *reinterpret_cast<uint32_t*>(&h7);
    uint4* sdst = reinterpret_cast<uint4*>(sb_w + wr * 40 + wc0);
    sdst[0] = p0;
    sdst[1] = p1;
    __syncwarp();

    wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> fa0, fa1;
    wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::col_major> fb0, fb1;
    wmma::load_matrix_sync(fa0, sx_w, 40);
    wmma::load_matrix_sync(fb0, sb_w, 40);
    wmma::mma_sync(fc_acc, fa0, fb0, fc_acc);

    wmma::load_matrix_sync(fa1, sx_w + 16, 40);
    wmma::load_matrix_sync(fb1, sb_w + 16, 40);
    wmma::mma_sync(fc_acc, fa1, fb1, fc_acc);
    __syncwarp();
  }

  __syncthreads();
  float* s_red = reinterpret_cast<float*>(s_raw);
  wmma::store_matrix_sync(s_red + warp * 256, fc_acc, 16, wmma::mem_row_major);
  __syncthreads();

  const int n_base = nt * 16;
  constexpr int n_threads = WARPS_K * 32;
  for (int idx = tid; idx < 256; idx += n_threads) {
    const int r = idx >> 4;
    const int c = idx & 15;
    const int m_g = m_base + r;
    const int n_g = n_base + c;
    if (m_g < M && n_g < N) {
      float sum = s_red[idx];
#pragma unroll
      for (int w = 1; w < WARPS_K; ++w) sum += s_red[w * 256 + idx];
      if constexpr (GRID_SK > 1) {
        y_f32[(static_cast<int64_t>(blockIdx.z) * M + m_g) * N + n_g] = sum;
      } else if constexpr (OUT_F16) {
        y_f16[static_cast<int64_t>(m_g) * N + n_g] = __float2half_rn(sum);
      } else {
        y_f32[static_cast<int64_t>(m_g) * N + n_g] = sum;
      }
    }
  }
#else
  (void)w_q4; (void)w_sm; (void)N; (void)K; (void)X; (void)M; (void)y_f32; (void)y_f16;
  __trap();
#endif
}

// Exact Two-stage GPU Top-16 over [M, V] logits -> (top_val[M, 16], top_id[M, 16])
static constexpr int kTopK = 16;
static constexpr int kTopParts = 32;

// Fast warp-shuffle GPU Top-16 over [M, V] FP16 logits:
// Winning-thread-only rescan + 32 parts (2x fewer waves, 100% bit-exact for V <= 262,144!).
// Optional 1-bit language-guard masks (`ban_bits` hard -inf + `soft_bits` soft penalty via bit-packed `guard_flags`): 0 overhead when inactive.
__global__ void d2_topk_stage1_f16_kernel(const __half* __restrict__ logits, int V,
                                          const int32_t* __restrict__ vocab_map,
                                          const uint32_t* __restrict__ ban_bits,
                                          const uint32_t* __restrict__ soft_bits,
                                          const int32_t* __restrict__ guard_flags,
                                          int m_per_req,
                                          float* __restrict__ part_v, int32_t* __restrict__ part_i) {
  __shared__ float s_v[8];
  __shared__ int32_t s_i[8];
  __shared__ int32_t s_win_i;
  const int p = static_cast<int>(blockIdx.x);
  const int m = static_cast<int>(blockIdx.y);
  const int tid = static_cast<int>(threadIdx.x);
  const int lane = tid & 31;
  const int warp = tid >> 5;
  const __half* row = logits + static_cast<int64_t>(m) * V;
  const int chunk = ((V + kTopParts - 1) / kTopParts + 1) & ~1;
  const int lo = p * chunk;
  const int hi = min(V, lo + chunk);
  const int32_t gcode = (guard_flags != nullptr) ? guard_flags[(m_per_req > 0) ? (m / m_per_req) : 0] : 0;
  const bool guard = (ban_bits != nullptr && (gcode & 1) != 0);
  const float spen = (soft_bits != nullptr && gcode >= 2) ? (static_cast<float>(gcode >> 1) * 0.01f) : 0.0f;
  const bool any_guard = guard || (spen > 0.0f);
  auto mask_val = [&](int idx, float val) -> float {
    if (!isfinite(val)) return -INFINITY;
    if (!any_guard) return val;
    const int32_t gid = vocab_map ? vocab_map[idx] : idx;
    if (gid >= 0) {
      const int w = gid >> 5;
      const uint32_t bit = 1u << (gid & 31);
      if (guard && (ban_bits[w] & bit)) return -INFINITY;
      if (spen > 0.0f && (soft_bits[w] & bit)) return val - spen;
    }
    return val;
  };

  float rv[32];
  int32_t ri[32];
  int cnt = 0;
  float bv = -INFINITY;
  int32_t bi = -1;
  int bj = -1;
  for (int idx = lo + tid * 2; idx < hi && cnt < 32; idx += 512) {
    if (idx + 1 < hi && ((reinterpret_cast<uintptr_t>(row + idx) & 3u) == 0u)) {
      const float2 fv = __half22float2(*reinterpret_cast<const __half2*>(row + idx));
      const float vx = mask_val(idx, fv.x);
      rv[cnt] = vx; ri[cnt] = idx;
      if (isfinite(vx) && (vx > bv || (vx == bv && idx < bi))) { bv = vx; bi = idx; bj = cnt; }
      ++cnt;
      if (cnt < 32) {
        const float vy = mask_val(idx + 1, fv.y);
        rv[cnt] = vy; ri[cnt] = idx + 1;
        if (isfinite(vy) && (vy > bv || (vy == bv && (idx + 1) < bi))) { bv = vy; bi = idx + 1; bj = cnt; }
        ++cnt;
      }
    } else if (idx + 1 < hi) {
      const float fx = mask_val(idx, __half2float(row[idx]));
      rv[cnt] = fx; ri[cnt] = idx;
      if (isfinite(fx) && (fx > bv || (fx == bv && idx < bi))) { bv = fx; bi = idx; bj = cnt; }
      ++cnt;
      if (cnt < 32) {
        const float fy = mask_val(idx + 1, __half2float(row[idx + 1]));
        rv[cnt] = fy; ri[cnt] = idx + 1;
        if (isfinite(fy) && (fy > bv || (fy == bv && (idx + 1) < bi))) { bv = fy; bi = idx + 1; bj = cnt; }
        ++cnt;
      }
    } else {
      const float fx = mask_val(idx, __half2float(row[idx]));
      rv[cnt] = fx; ri[cnt] = idx;
      if (isfinite(fx) && (fx > bv || (fx == bv && idx < bi))) { bv = fx; bi = idx; bj = cnt; }
      ++cnt;
    }
  }

  for (int k = 0; k < kTopK; ++k) {
    float wv = bv;
    int32_t wi = bi;
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
      const float ov = __shfl_down_sync(0xffffffffu, wv, off);
      const int32_t oi = __shfl_down_sync(0xffffffffu, wi, off);
      if (oi >= 0 && (wi < 0 || ov > wv || (ov == wv && oi < wi))) { wv = ov; wi = oi; }
    }
    if (lane == 0) { s_v[warp] = wv; s_i[warp] = wi; }
    __syncthreads();
    if (warp == 0) {
      float tv = (lane < 8) ? s_v[lane] : -INFINITY;
      int32_t ti = (lane < 8) ? s_i[lane] : -1;
#pragma unroll
      for (int off = 4; off > 0; off >>= 1) {
        const float ov = __shfl_down_sync(0xffffffffu, tv, off);
        const int32_t oi = __shfl_down_sync(0xffffffffu, ti, off);
        if (oi >= 0 && (ti < 0 || ov > tv || (ov == tv && oi < ti))) { tv = ov; ti = oi; }
      }
      if (lane == 0) {
        s_win_i = ti;
        const int64_t out_off = (static_cast<int64_t>(m) * kTopParts + p) * kTopK + k;
        const bool valid = (ti >= 0 && isfinite(tv));
        part_v[out_off] = valid ? tv : -INFINITY;
        part_i[out_off] = valid ? (vocab_map ? vocab_map[ti] : ti) : -1;
      }
    }
    __syncthreads();
    // ONLY the single winning thread out of 256 rescans its register array!
    if (bj >= 0 && bi == s_win_i) {
      rv[bj] = -INFINITY;
      bv = -INFINITY; bi = -1; bj = -1;
      for (int j = 0; j < cnt; ++j) {
        if (isfinite(rv[j]) && (rv[j] > bv || (rv[j] == bv && ri[j] < bi))) { bv = rv[j]; bi = ri[j]; bj = j; }
      }
    }
  }
}

// Register-cached single-read GPU Top-16 over [M, V] logits (V <= 262144 -> <= 16 floats/thread!)
__global__ void d2_topk_stage1_kernel(const float* __restrict__ logits, int V,
                                      const int32_t* __restrict__ vocab_map,
                                      float* __restrict__ part_v, int32_t* __restrict__ part_i) {
  __shared__ float s_v[8];
  __shared__ int32_t s_i[8];
  __shared__ int32_t s_win_i;
  const int p = static_cast<int>(blockIdx.x);
  const int m = static_cast<int>(blockIdx.y);
  const int tid = static_cast<int>(threadIdx.x);
  const int lane = tid & 31;
  const int warp = tid >> 5;
  const float* row = logits + static_cast<int64_t>(m) * V;
  const int stride = kTopParts * 256;
  const int start = p * 256 + tid;

  float rv[32];
  int32_t ri[32];
  int cnt = 0;
  for (int idx = start; idx < V && cnt < 32; idx += stride) {
    const float val = row[idx];
    rv[cnt] = isfinite(val) ? val : -INFINITY;
    ri[cnt] = idx;
    ++cnt;
  }

  for (int k = 0; k < kTopK; ++k) {
    float bv = -INFINITY;
    int32_t bi = -1;
    int bj = -1;
    for (int j = 0; j < cnt; ++j) {
      if (isfinite(rv[j]) && (rv[j] > bv || (rv[j] == bv && ri[j] < bi))) { bv = rv[j]; bi = ri[j]; bj = j; }
    }
    float wv = bv;
    int32_t wi = bi;
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
      const float ov = __shfl_down_sync(0xffffffffu, wv, off);
      const int32_t oi = __shfl_down_sync(0xffffffffu, wi, off);
      if (oi >= 0 && (wi < 0 || ov > wv || (ov == wv && oi < wi))) { wv = ov; wi = oi; }
    }
    if (lane == 0) { s_v[warp] = wv; s_i[warp] = wi; }
    __syncthreads();
    if (warp == 0) {
      float tv = (lane < 8) ? s_v[lane] : -INFINITY;
      int32_t ti = (lane < 8) ? s_i[lane] : -1;
#pragma unroll
      for (int off = 4; off > 0; off >>= 1) {
        const float ov = __shfl_down_sync(0xffffffffu, tv, off);
        const int32_t oi = __shfl_down_sync(0xffffffffu, ti, off);
        if (oi >= 0 && (ti < 0 || ov > tv || (ov == tv && oi < ti))) { tv = ov; ti = oi; }
      }
      if (lane == 0) {
        s_win_i = ti;
        const int64_t out_off = (static_cast<int64_t>(m) * kTopParts + p) * kTopK + k;
        const bool valid = (ti >= 0 && isfinite(tv));
        part_v[out_off] = valid ? tv : -INFINITY;
        part_i[out_off] = valid ? (vocab_map ? vocab_map[ti] : ti) : -1;
      }
    }
    __syncthreads();
    if (bj >= 0 && bi == s_win_i) rv[bj] = -INFINITY;
  }
}

__global__ void d2_topk_stage2_kernel(const float* __restrict__ part_v, const int32_t* __restrict__ part_i,
                                      float* __restrict__ out_v, int32_t* __restrict__ out_i) {
  __shared__ float s_v[8];
  __shared__ int32_t s_i[8];
  __shared__ int32_t s_win_p;
  const int m = static_cast<int>(blockIdx.x);
  const int tid = static_cast<int>(threadIdx.x);
  const int lane = tid & 31;
  const int warp = tid >> 5;
  const int total = kTopParts * kTopK; // 1024 -> 4 elems/thread!
  const float* pv = part_v + static_cast<int64_t>(m) * total;
  const int32_t* pi = part_i + static_cast<int64_t>(m) * total;

  float rv[4];
  int32_t rp[4];
  int cnt = 0;
  for (int idx = tid; idx < total && cnt < 4; idx += 256) {
    const bool ok = (pi[idx] >= 0 && isfinite(pv[idx]));
    rv[cnt] = ok ? pv[idx] : -INFINITY;
    rp[cnt] = ok ? idx : -1;
    ++cnt;
  }

  for (int k = 0; k < kTopK; ++k) {
    float bv = -INFINITY;
    int32_t bp = -1;
    int bj = -1;
    for (int j = 0; j < cnt; ++j) {
      if (rp[j] >= 0 && isfinite(rv[j]) && (bp < 0 || rv[j] > bv || (rv[j] == bv && rp[j] < bp))) {
        bv = rv[j]; bp = rp[j]; bj = j;
      }
    }
    float wv = bv;
    int32_t wp = bp;
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
      const float ov = __shfl_down_sync(0xffffffffu, wv, off);
      const int32_t op = __shfl_down_sync(0xffffffffu, wp, off);
      if (op >= 0 && (wp < 0 || ov > wv || (ov == wv && op < wp))) { wv = ov; wp = op; }
    }
    if (lane == 0) { s_v[warp] = wv; s_i[warp] = wp; }
    __syncthreads();
    if (warp == 0) {
      float tv = (lane < 8) ? s_v[lane] : -INFINITY;
      int32_t tp = (lane < 8) ? s_i[lane] : -1;
#pragma unroll
      for (int off = 4; off > 0; off >>= 1) {
        const float ov = __shfl_down_sync(0xffffffffu, tv, off);
        const int32_t op = __shfl_down_sync(0xffffffffu, tp, off);
        if (op >= 0 && (tp < 0 || ov > tv || (ov == tv && op < tp))) { tv = ov; tp = op; }
      }
      if (lane == 0) {
        s_win_p = tp;
        const bool valid = (tp >= 0 && pi[tp] >= 0 && isfinite(tv));
        out_v[static_cast<int64_t>(m) * kTopK + k] = valid ? tv : -INFINITY;
        out_i[static_cast<int64_t>(m) * kTopK + k] = valid ? pi[tp] : -1;
      }
    }
    __syncthreads();
    if (bj >= 0 && bp == s_win_p) { rv[bj] = -INFINITY; rp[bj] = -1; }
  }
}

// Zero-spill register-only Top-16 Stage 1 + Full-64K/128K partition logsumexp
// (V == 65536 w/ PARTS=16, or V == 131072 w/ PARTS=32 -> 16 halfs = 2x uint4 loads/thread, 0 extra HBM reads!)
template <int PARTS, int V_FIXED = 65536>
__global__ void d2_topk_stage1_f16_v64k_kernel(const __half* __restrict__ logits, int V,
                                               const int32_t* __restrict__ vocab_map,
                                               const uint32_t* __restrict__ ban_bits,
                                               const uint32_t* __restrict__ soft_bits,
                                               const int32_t* __restrict__ guard_flags,
                                               int m_per_req,
                                               float* __restrict__ part_v, int32_t* __restrict__ part_i,
                                               float* __restrict__ part_lse = nullptr) {
  __shared__ float s_v[8];
  __shared__ int32_t s_i[8];
  __shared__ int32_t s_win_i;
  __shared__ float s_pmax;
  const int p = static_cast<int>(blockIdx.x);
  const int m = static_cast<int>(blockIdx.y);
  const int tid = static_cast<int>(threadIdx.x);
  const int lane = tid & 31;
  const int warp = tid >> 5;
  const __half* row = logits + static_cast<int64_t>(m) * V;
  constexpr int N_PER = V_FIXED / (PARTS * 256); // 16 for (16, 65536) and (32, 131072)
  const int base = (p * 256 + tid) * N_PER;
  const int32_t gcode = (guard_flags != nullptr) ? guard_flags[(m_per_req > 0) ? (m / m_per_req) : 0] : 0;
  const bool guard = (ban_bits != nullptr && (gcode & 1) != 0);
  const float spen = (soft_bits != nullptr && gcode >= 2) ? (static_cast<float>(gcode >> 1) * 0.01f) : 0.0f;
  const bool any_guard = guard || (spen > 0.0f);

  float rv[N_PER];
  uint32_t alive = (1u << N_PER) - 1u;
  float bv = -INFINITY;
  int32_t bi = -1;
  int bj = -1;
#pragma unroll
  for (int q = 0; q < N_PER / 8; ++q) {
    const uint4 u = *reinterpret_cast<const uint4*>(row + base + q * 8);
    const float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&u.x));
    const float2 f1 = __half22float2(*reinterpret_cast<const __half2*>(&u.y));
    const float2 f2 = __half22float2(*reinterpret_cast<const __half2*>(&u.z));
    const float2 f3 = __half22float2(*reinterpret_cast<const __half2*>(&u.w));
    const float vals[8] = {f0.x, f0.y, f1.x, f1.y, f2.x, f2.y, f3.x, f3.y};
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      const int idx = q * 8 + j;
      const int32_t gi = base + idx;
      float val = isfinite(vals[j]) ? vals[j] : -INFINITY;
      if (any_guard && isfinite(val)) {
        const int32_t gid = vocab_map ? vocab_map[gi] : gi;
        if (gid >= 0) {
          const int w = gid >> 5;
          const uint32_t bit = 1u << (gid & 31);
          if (guard && (ban_bits[w] & bit)) val = -INFINITY;
          else if (spen > 0.0f && (soft_bits[w] & bit)) val -= spen;
        }
      }
      rv[idx] = val;
      if (isfinite(val) && (bi < 0 || val > bv || (val == bv && gi < bi))) { bv = val; bi = gi; bj = idx; }
    }
  }

  for (int k = 0; k < kTopK; ++k) {
    float wv = bv;
    int32_t wi = bi;
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
      const float ov = __shfl_down_sync(0xffffffffu, wv, off);
      const int32_t oi = __shfl_down_sync(0xffffffffu, wi, off);
      if (oi >= 0 && (wi < 0 || ov > wv || (ov == wv && oi < wi))) { wv = ov; wi = oi; }
    }
    if (lane == 0) { s_v[warp] = wv; s_i[warp] = wi; }
    __syncthreads();
    if (warp == 0) {
      float tv = (lane < 8) ? s_v[lane] : -INFINITY;
      int32_t ti = (lane < 8) ? s_i[lane] : -1;
#pragma unroll
      for (int off = 4; off > 0; off >>= 1) {
        const float ov = __shfl_down_sync(0xffffffffu, tv, off);
        const int32_t oi = __shfl_down_sync(0xffffffffu, ti, off);
        if (oi >= 0 && (ti < 0 || ov > tv || (ov == tv && oi < ti))) { tv = ov; ti = oi; }
      }
      if (lane == 0) {
        s_win_i = ti;
        const int64_t out_off = (static_cast<int64_t>(m) * PARTS + p) * kTopK + k;
        const bool valid = (ti >= 0 && isfinite(tv));
        if (k == 0) s_pmax = valid ? tv : -INFINITY;
        part_v[out_off] = valid ? tv : -INFINITY;
        part_i[out_off] = valid ? (vocab_map ? vocab_map[ti] : ti) : -1;
      }
    }
    __syncthreads();
    if (k == 0 && part_lse != nullptr) {
      const float pmax = s_pmax;
      float lsum = 0.0f;
      if (isfinite(pmax)) {
#pragma unroll
        for (int j = 0; j < N_PER; ++j) {
          if (isfinite(rv[j])) lsum += __expf(rv[j] - pmax);
        }
      }
#pragma unroll
      for (int off = 16; off > 0; off >>= 1) lsum += __shfl_down_sync(0xffffffffu, lsum, off);
      if (lane == 0) s_v[warp] = lsum;
      __syncthreads();
      if (warp == 0) {
        float tsum = (lane < 8) ? s_v[lane] : 0.0f;
#pragma unroll
        for (int off = 4; off > 0; off >>= 1) tsum += __shfl_down_sync(0xffffffffu, tsum, off);
        if (lane == 0) {
          part_lse[static_cast<int64_t>(m) * PARTS + p] =
              (isfinite(pmax) && isfinite(tsum) && tsum > 0.0f) ? (pmax + __logf(tsum)) : -INFINITY;
        }
      }
      __syncthreads();
    }
    if (bj >= 0 && bi == s_win_i) {
      alive &= ~(1u << bj);
      bv = -INFINITY; bi = -1; bj = -1;
#pragma unroll
      for (int j = 0; j < N_PER; ++j) {
        if ((alive & (1u << j)) && isfinite(rv[j])) {
          const int32_t gi = base + j;
          if (bi < 0 || rv[j] > bv || (rv[j] == bv && gi < bi)) { bv = rv[j]; bi = gi; bj = j; }
        }
      }
    }
  }
}

// 1-warp (32 threads, ZERO __syncthreads!) Top-16 Stage 2 + Full-64K unary mass_top16 for PARTS == 16
template <int PARTS>
__global__ void d2_topk_stage2_warp_kernel(const float* __restrict__ part_v, const int32_t* __restrict__ part_i,
                                           float* __restrict__ out_v, int32_t* __restrict__ out_i,
                                           const float* __restrict__ part_lse = nullptr,
                                           float* __restrict__ out_mass = nullptr) {
  const int m = static_cast<int>(blockIdx.x);
  const int lane = static_cast<int>(threadIdx.x); // 0..31
  constexpr int TOTAL = PARTS * kTopK;
  constexpr int N_PER = TOTAL / 32;
  const float* pv = part_v + static_cast<int64_t>(m) * TOTAL;
  const int32_t* pi = part_i + static_cast<int64_t>(m) * TOTAL;

  float rv[N_PER];
  int32_t rp[N_PER];
  uint32_t alive = (1u << N_PER) - 1u;
  float bv = -INFINITY;
  int32_t bp = -1;
  int bj = -1;
#pragma unroll
  for (int j = 0; j < N_PER; ++j) {
    const int idx = lane + j * 32;
    const bool ok = (pi[idx] >= 0 && isfinite(pv[idx]));
    rv[j] = ok ? pv[idx] : -INFINITY;
    rp[j] = ok ? idx : -1;
    if (ok && (bp < 0 || rv[j] > bv || (rv[j] == bv && idx < bp))) { bv = rv[j]; bp = idx; bj = j; }
  }
  float my_top_u = -INFINITY;
  float top0_u = -INFINITY;
  for (int k = 0; k < kTopK; ++k) {
    float wv = bv;
    int32_t wp = bp;
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
      const float ov = __shfl_xor_sync(0xffffffffu, wv, off);
      const int32_t op = __shfl_xor_sync(0xffffffffu, wp, off);
      if (op >= 0 && (wp < 0 || ov > wv || (ov == wv && op < wp))) { wv = ov; wp = op; }
    }
    const bool valid = (wp >= 0 && pi[wp] >= 0 && isfinite(wv));
    if (k == 0) top0_u = valid ? wv : -INFINITY;
    if (lane == k) my_top_u = valid ? wv : -INFINITY;
    if (lane == 0) {
      out_v[static_cast<int64_t>(m) * kTopK + k] = valid ? wv : -INFINITY;
      out_i[static_cast<int64_t>(m) * kTopK + k] = valid ? pi[wp] : -1;
    }
    if (bj >= 0 && bp == wp) {
      alive &= ~(1u << bj);
      bv = -INFINITY; bp = -1; bj = -1;
#pragma unroll
      for (int j = 0; j < N_PER; ++j) {
        if ((alive & (1u << j)) && rp[j] >= 0 && isfinite(rv[j]) &&
            (bp < 0 || rv[j] > bv || (rv[j] == bv && rp[j] < bp))) {
          bv = rv[j]; bp = rp[j]; bj = j;
        }
      }
    }
  }
  if (part_lse != nullptr && out_mass != nullptr) {
    const float pl = (lane < PARTS) ? part_lse[static_cast<int64_t>(m) * PARTS + lane] : -INFINITY;
    float lmax = isfinite(pl) ? pl : -INFINITY;
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) lmax = fmaxf(lmax, __shfl_xor_sync(0xffffffffu, lmax, off));
    float psum = (lane < PARTS && isfinite(pl) && isfinite(lmax)) ? __expf(pl - lmax) : 0.0f;
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) psum += __shfl_xor_sync(0xffffffffu, psum, off);
    const float l_full = (isfinite(lmax) && isfinite(psum) && psum > 0.0f) ? (lmax + __logf(psum)) : -INFINITY;

    float usum = (lane < kTopK && isfinite(my_top_u) && isfinite(top0_u)) ? __expf(my_top_u - top0_u) : 0.0f;
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) usum += __shfl_xor_sync(0xffffffffu, usum, off);
    const float l_top = (isfinite(top0_u) && isfinite(usum) && usum > 0.0f) ? (top0_u + __logf(usum)) : -INFINITY;
    if (lane == 0) {
      const float mass = (isfinite(l_full) && isfinite(l_top))
          ? fminf(1.0f, fmaxf(0.0f, __expf(l_top - l_full)))
          : 1.0f;
      out_mass[m] = mass;
    }
  }
}

// CandidateSelector sequential argmax over M = B - 1 positions (uint4 vectorized + parallel warp softmax).
// Writes rank-1 tokens/probs to [0..M-1] and rank-2 tokens/probs to [16..16+M-1].
__global__ void d2_candidate_select_kernel(const float* __restrict__ unary,       // [M, 16]
                                           const int32_t* __restrict__ cands,     // [M, 16]
                                           const float* __restrict__ hs,          // [M, 256]
                                           const __half* __restrict__ pred_cb,    // [V, 256]
                                           const __half* __restrict__ succ_cb,    // [V, 256]
                                           const D2DraftCtrl* __restrict__ ctrl,
                                           int32_t anchor_token_arg, int M, int rank, int vocab,
                                           int32_t* __restrict__ out_tokens,      // [32]
                                           float* __restrict__ out_probs,         // [32]
                                           const float* __restrict__ row_mass = nullptr) { // [M] optional Z_full mass
  __shared__ alignas(16) float s_ph[256];
  __shared__ float s_scores[kTopK];
  __shared__ int32_t s_pred;
  const int tid = static_cast<int>(threadIdx.x); // 0..511
  const int lane = tid & 31;
  const int k = tid >> 5; // 0..15 (1 warp per candidate!)
  if (tid == 0) {
    s_pred = (ctrl && ctrl->t1_token >= 0) ? ctrl->t1_token : (ctrl ? ctrl->anchor : anchor_token_arg);
  }
  __syncthreads();

  for (int pos = 0; pos < M; ++pos) {
    const int32_t pred = (s_pred >= 0 && s_pred < vocab) ? s_pred : 0;
    if (rank == 256) {
      if (tid < 32) {
        const int r0 = tid * 8;
        const uint4 p = *reinterpret_cast<const uint4*>(pred_cb + static_cast<int64_t>(pred) * 256 + r0);
        const float4 h0 = *reinterpret_cast<const float4*>(hs + static_cast<int64_t>(pos) * 256 + r0);
        const float4 h1 = *reinterpret_cast<const float4*>(hs + static_cast<int64_t>(pos) * 256 + r0 + 4);
        const float2 p0 = __half22float2(*reinterpret_cast<const __half2*>(&p.x));
        const float2 p1 = __half22float2(*reinterpret_cast<const __half2*>(&p.y));
        const float2 p2 = __half22float2(*reinterpret_cast<const __half2*>(&p.z));
        const float2 p3 = __half22float2(*reinterpret_cast<const __half2*>(&p.w));
        *reinterpret_cast<float4*>(s_ph + r0)     = make_float4(p0.x * h0.x, p0.y * h0.y, p1.x * h0.z, p1.y * h0.w);
        *reinterpret_cast<float4*>(s_ph + r0 + 4) = make_float4(p2.x * h1.x, p2.y * h1.y, p3.x * h1.z, p3.y * h1.w);
      }
    } else if (tid < rank) {
      s_ph[tid] = __half2float(pred_cb[static_cast<int64_t>(pred) * rank + tid]) *
                  hs[static_cast<int64_t>(pos) * rank + tid];
    }
    __syncthreads();

    if (k < kTopK) {
      const int32_t raw_cid = cands[pos * kTopK + k];
      const float u_val = unary[pos * kTopK + k];
      const bool valid_cid = (raw_cid >= 0 && raw_cid < vocab && isfinite(u_val));
      const int32_t cid = valid_cid ? raw_cid : 0;
      float acc = 0.0f;
      if (valid_cid) {
        if (rank == 256) {
          const int r0 = lane * 8;
          const uint4 sv = *reinterpret_cast<const uint4*>(succ_cb + static_cast<int64_t>(cid) * 256 + r0);
          const float4 ph0 = *reinterpret_cast<const float4*>(s_ph + r0);
          const float4 ph1 = *reinterpret_cast<const float4*>(s_ph + r0 + 4);
          const float2 s0 = __half22float2(*reinterpret_cast<const __half2*>(&sv.x));
          const float2 s1 = __half22float2(*reinterpret_cast<const __half2*>(&sv.y));
          const float2 s2 = __half22float2(*reinterpret_cast<const __half2*>(&sv.z));
          const float2 s3 = __half22float2(*reinterpret_cast<const __half2*>(&sv.w));
          acc = ph0.x * s0.x + ph0.y * s0.y + ph0.z * s1.x + ph0.w * s1.y
              + ph1.x * s2.x + ph1.y * s2.y + ph1.z * s3.x + ph1.w * s3.y;
        } else {
          const __half* srow = succ_cb + static_cast<int64_t>(cid) * rank;
          for (int r = lane; r < rank; r += 32) {
            acc = fmaf(s_ph[r], __half2float(srow[r]), acc);
          }
        }
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) acc += __shfl_down_sync(0xffffffffu, acc, off);
      }
      if (lane == 0) s_scores[k] = valid_cid ? (u_val + acc) : -INFINITY;
    }
    __syncthreads();

    if (k == 0) {
      const float raw_s = (lane < kTopK) ? s_scores[lane] : -INFINITY;
      const float my_s = isfinite(raw_s) ? raw_s : -INFINITY;
      float best_s = my_s;
      int best_k = (lane < kTopK && isfinite(my_s)) ? lane : 0x7fffffff;
#pragma unroll
      for (int off = 8; off > 0; off >>= 1) {
        const float os = __shfl_xor_sync(0xffffffffu, best_s, off);
        const int ok = __shfl_xor_sync(0xffffffffu, best_k, off);
        if (ok < kTopK && (best_k >= kTopK || os > best_s || (os == best_s && ok < best_k))) { best_s = os; best_k = ok; }
      }
      const float my_s2 = (lane < kTopK && lane != best_k) ? my_s : -INFINITY;
      float sec_s = my_s2;
      int sec_k = (lane < kTopK && lane != best_k && isfinite(my_s2)) ? lane : 0x7fffffff;
#pragma unroll
      for (int off = 8; off > 0; off >>= 1) {
        const float os = __shfl_xor_sync(0xffffffffu, sec_s, off);
        const int ok = __shfl_xor_sync(0xffffffffu, sec_k, off);
        if (ok < kTopK && (sec_k >= kTopK || os > sec_s || (os == sec_s && ok < sec_k))) { sec_s = os; sec_k = ok; }
      }
      const bool has_best = (best_k < kTopK && isfinite(best_s));
      const bool has_sec = (sec_k < kTopK && isfinite(sec_s));
      const bool ok_e = (has_best && lane < kTopK && isfinite(my_s));
      float e = ok_e ? __expf(my_s - best_s) : 0.0f;
#pragma unroll
      for (int off = 8; off > 0; off >>= 1) e += __shfl_xor_sync(0xffffffffu, e, off);
      if (lane == 0) {
        const int32_t tok = has_best ? cands[pos * kTopK + best_k] : -1;
        out_tokens[pos] = tok;
        out_tokens[16 + pos] = has_sec ? cands[pos * kTopK + sec_k] : -1;
        if (out_probs) {
          const float mass = (row_mass && isfinite(row_mass[pos]) && row_mass[pos] >= 0.0f)
              ? fminf(1.0f, row_mass[pos])
              : 1.0f;
          const float p1 = (has_best && isfinite(e) && e > 0.0f) ? (mass / e) : 0.0f;
          out_probs[pos] = p1;
          out_probs[16 + pos] = (has_sec && p1 > 0.0f) ? (p1 * __expf(sec_s - best_s)) : 0.0f;
        }
        s_pred = tok;
      }
    }
    __syncthreads();
  }
}

// Multi-slot Parallel CandidateSelector: grid = n_batch (1 CTA/req), block = 512 (16 warps = 1 warp/candidate).
__global__ void d2_candidate_select_batch_kernel(const float* __restrict__ unary_all,   // [n_batch * M_per, 16]
                                                 const int32_t* __restrict__ cands_all, // [n_batch * M_per, 16]
                                                 const float* __restrict__ hs_all,      // [n_batch * M_per, 256]
                                                 const __half* __restrict__ pred_cb,    // [V, 256]
                                                 const __half* __restrict__ succ_cb,    // [V, 256]
                                                 const D2BatchCtrl* __restrict__ ctrl,
                                                 int M_per, int rank, int vocab,
                                                 int32_t* __restrict__ out_tokens_all,  // [n_batch, 32]
                                                 float* __restrict__ out_probs_all,     // [n_batch, 32]
                                                 const float* __restrict__ row_mass_all = nullptr) {
  __shared__ alignas(16) float s_ph[256];
  __shared__ float s_scores[kTopK];
  __shared__ int32_t s_pred;
  const int b = static_cast<int>(blockIdx.x);
  if (b >= ctrl->n_batch) return;
  const int tid = static_cast<int>(threadIdx.x); // 0..511
  const int lane = tid & 31;
  const int k = tid >> 5; // 0..15

  const int64_t row_base = static_cast<int64_t>(b) * M_per;
  const float* unary = unary_all + row_base * kTopK;
  const int32_t* cands = cands_all + row_base * kTopK;
  const float* hs = hs_all + row_base * rank;
  const float* row_mass = row_mass_all ? (row_mass_all + row_base) : nullptr;
  int32_t* out_tokens = out_tokens_all + static_cast<int64_t>(b) * 32;
  float* out_probs = out_probs_all ? (out_probs_all + static_cast<int64_t>(b) * 32) : nullptr;

  if (tid == 0) {
    s_pred = (ctrl->t1_token[b] >= 0) ? ctrl->t1_token[b] : ctrl->anchor[b];
  }
  __syncthreads();

  for (int pos = 0; pos < M_per; ++pos) {
    const int32_t pred = (s_pred >= 0 && s_pred < vocab) ? s_pred : 0;
    if (rank == 256) {
      if (tid < 32) {
        const int r0 = tid * 8;
        const uint4 p = *reinterpret_cast<const uint4*>(pred_cb + static_cast<int64_t>(pred) * 256 + r0);
        const float4 h0 = *reinterpret_cast<const float4*>(hs + static_cast<int64_t>(pos) * 256 + r0);
        const float4 h1 = *reinterpret_cast<const float4*>(hs + static_cast<int64_t>(pos) * 256 + r0 + 4);
        const float2 p0 = __half22float2(*reinterpret_cast<const __half2*>(&p.x));
        const float2 p1 = __half22float2(*reinterpret_cast<const __half2*>(&p.y));
        const float2 p2 = __half22float2(*reinterpret_cast<const __half2*>(&p.z));
        const float2 p3 = __half22float2(*reinterpret_cast<const __half2*>(&p.w));
        *reinterpret_cast<float4*>(s_ph + r0)     = make_float4(p0.x * h0.x, p0.y * h0.y, p1.x * h0.z, p1.y * h0.w);
        *reinterpret_cast<float4*>(s_ph + r0 + 4) = make_float4(p2.x * h1.x, p2.y * h1.y, p3.x * h1.z, p3.y * h1.w);
      }
    } else if (tid < rank) {
      s_ph[tid] = __half2float(pred_cb[static_cast<int64_t>(pred) * rank + tid]) *
                  hs[static_cast<int64_t>(pos) * rank + tid];
    }
    __syncthreads();

    if (k < kTopK) {
      const int32_t raw_cid = cands[pos * kTopK + k];
      const float u_val = unary[pos * kTopK + k];
      const bool valid_cid = (raw_cid >= 0 && raw_cid < vocab && isfinite(u_val));
      const int32_t cid = valid_cid ? raw_cid : 0;
      float acc = 0.0f;
      if (valid_cid) {
        if (rank == 256) {
          const int r0 = lane * 8;
          const uint4 sv = *reinterpret_cast<const uint4*>(succ_cb + static_cast<int64_t>(cid) * 256 + r0);
          const float4 ph0 = *reinterpret_cast<const float4*>(s_ph + r0);
          const float4 ph1 = *reinterpret_cast<const float4*>(s_ph + r0 + 4);
          const float2 s0 = __half22float2(*reinterpret_cast<const __half2*>(&sv.x));
          const float2 s1 = __half22float2(*reinterpret_cast<const __half2*>(&sv.y));
          const float2 s2 = __half22float2(*reinterpret_cast<const __half2*>(&sv.z));
          const float2 s3 = __half22float2(*reinterpret_cast<const __half2*>(&sv.w));
          acc = ph0.x * s0.x + ph0.y * s0.y + ph0.z * s1.x + ph0.w * s1.y
              + ph1.x * s2.x + ph1.y * s2.y + ph1.z * s3.x + ph1.w * s3.y;
        } else {
          const __half* srow = succ_cb + static_cast<int64_t>(cid) * rank;
          for (int r = lane; r < rank; r += 32) {
            acc = fmaf(s_ph[r], __half2float(srow[r]), acc);
          }
        }
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) acc += __shfl_down_sync(0xffffffffu, acc, off);
      }
      if (lane == 0) s_scores[k] = valid_cid ? (u_val + acc) : -INFINITY;
    }
    __syncthreads();

    if (k == 0) {
      const float raw_s = (lane < kTopK) ? s_scores[lane] : -INFINITY;
      const float my_s = isfinite(raw_s) ? raw_s : -INFINITY;
      float best_s = my_s;
      int best_k = (lane < kTopK && isfinite(my_s)) ? lane : 0x7fffffff;
#pragma unroll
      for (int off = 8; off > 0; off >>= 1) {
        const float os = __shfl_xor_sync(0xffffffffu, best_s, off);
        const int ok = __shfl_xor_sync(0xffffffffu, best_k, off);
        if (ok < kTopK && (best_k >= kTopK || os > best_s || (os == best_s && ok < best_k))) { best_s = os; best_k = ok; }
      }
      const float my_s2 = (lane < kTopK && lane != best_k) ? my_s : -INFINITY;
      float sec_s = my_s2;
      int sec_k = (lane < kTopK && lane != best_k && isfinite(my_s2)) ? lane : 0x7fffffff;
#pragma unroll
      for (int off = 8; off > 0; off >>= 1) {
        const float os = __shfl_xor_sync(0xffffffffu, sec_s, off);
        const int ok = __shfl_xor_sync(0xffffffffu, sec_k, off);
        if (ok < kTopK && (sec_k >= kTopK || os > sec_s || (os == sec_s && ok < sec_k))) { sec_s = os; sec_k = ok; }
      }
      const bool has_best = (best_k < kTopK && isfinite(best_s));
      const bool has_sec = (sec_k < kTopK && isfinite(sec_s));
      const bool ok_e = (has_best && lane < kTopK && isfinite(my_s));
      float e = ok_e ? __expf(my_s - best_s) : 0.0f;
#pragma unroll
      for (int off = 8; off > 0; off >>= 1) e += __shfl_xor_sync(0xffffffffu, e, off);
      if (lane == 0) {
        const int32_t tok = has_best ? cands[pos * kTopK + best_k] : -1;
        out_tokens[pos] = tok;
        out_tokens[16 + pos] = has_sec ? cands[pos * kTopK + sec_k] : -1;
        if (out_probs) {
          const float mass = (row_mass && isfinite(row_mass[pos]) && row_mass[pos] >= 0.0f)
              ? fminf(1.0f, row_mass[pos])
              : 1.0f;
          const float p1 = (has_best && isfinite(e) && e > 0.0f) ? (mass / e) : 0.0f;
          out_probs[pos] = p1;
          out_probs[16 + pos] = (has_sec && p1 > 0.0f) ? (p1 * __expf(sec_s - best_s)) : 0.0f;
        }
        s_pred = tok;
      }
    }
    __syncthreads();
  }
}

struct D2Mat {
  int N = 0, K = 0;
  __half* d_f16 = nullptr;
  int8_t* d_q8 = nullptr;
  __half* d_q8s = nullptr;
  uint8_t* d_q4 = nullptr;
  __half2* d_q4sm = nullptr;
  bool use_q8 = false;
  bool use_q4 = false;
  bool owns_mem = true;

  void free() {
    if (owns_mem) {
      if (d_f16) cudaFree(d_f16);
      if (d_q8)  cudaFree(d_q8);
      if (d_q8s) cudaFree(d_q8s);
      if (d_q4)  cudaFree(d_q4);
      if (d_q4sm) cudaFree(d_q4sm);
    }
    d_f16 = nullptr;
    d_q8 = nullptr;
    d_q8s = nullptr;
    d_q4 = nullptr;
    d_q4sm = nullptr;
  }
};

struct D2Layer {
  float* d_in_norm = nullptr;
  float* d_post_norm = nullptr;
  float* d_q_norm = nullptr;
  float* d_k_norm = nullptr;
  float* d_attn_base = nullptr;
  float* d_mlp_base = nullptr;
  D2Mat attn_kproj;
  D2Mat mlp_kproj;
  D2Mat qkv_proj;     // fused [kQDim + 2*kKVDim, kH]
  D2Mat kv_proj;      // zero-copy slice [kQDim .. kQDim+2*kKVDim) of qkv_proj for ingest_context_host!
  D2Mat o_proj;
  D2Mat gate_up_proj; // fused [2*kInter, kH]
  D2Mat down_proj;
};

class DFlash2Engine {
 public:
  static constexpr int kLayers = 5;
  int kH = 2560;
  int kInter = 7680;
  int kQHeads = 32;
  int kKVHeads = 8;
  int kHeadDim = 128;
  int kQDim = 32 * 128;
  int kKVDim = 8 * 128;
  int kConvGroups = 160;
  int kConvProj = 640;
  int kSelRank = 256;
  int kMaskTok = 248077;
  int kVocab = 248320;
  int kEmbdRows = 248320;
  int kActiveVocab = 248320;
  int kWindow = 2048;
  float kEps = 1e-6f;
  float kRopeTheta = 10000.0f;
  float rope_log2_step = 0.10381025296523007f; // log2(rope_theta) / head_dim
  std::array<int, 5> tap_layers = {5, 15, 25, 35, 45};
  bool dmtp_inplace_mask = false; // true on Qwen4DMTPT1DraftModel (rows 2..B-1 predict T2..T_{B-1}; Flash-Next shifted uses 1..B-2)

  int dev = -1;
  int cc_major = 0;
  int max_ctx = 4096;
  int kv_ring_cap = 4096;
  int kv_ring_mask = 0;
  int max_block = 16;
  int kv_slots = 1;
  int max_batch_rows = 16;
  size_t kv_slot_stride = 0;
  int vocab_head = 248320;
  std::string resolved_vocab_file;
  bool quant_q8 = false;
  int quant_q4_mode = 0; // 0=Q8 all, 1=head, 2=all, 3=head+mlp, 4=Q8 head + Q4 mlp, 5=Q8 head + Q4 all body
  uint32_t* d_ban_bits = nullptr;
  size_t ban_words = 0;
  uint32_t* d_soft_bits = nullptr;
  size_t soft_words = 0;
  int32_t slot_guard_on[kMaxBatchReqs] = {};

  CublasApi cublas;
  CublasApi::Handle handle = nullptr;
  cudaStream_t st = nullptr;
  cudaEvent_t sync_ev = nullptr;
  bool m32_dyn_smem_ok = false;

  D2Mat fc;
  float* d_hidden_norm = nullptr;
  float* d_norm = nullptr;
  // Optional DMTP T1 residual conditioner (`mtp_prefix_conditioner.*`)
  bool is_dmtp = false;
  float* d_t1_norm1 = nullptr;
  float* d_t1_norm2 = nullptr;
  D2Mat t1_fc;
  float* d_mtp_hid = nullptr;   // [kMaxBatchReqs, kH] (slot 0 = offset 0 for N==1 CUDA Graph!)
  float* h_mtp_hid = nullptr;   // [kMaxBatchReqs, kH] pinned
  __half* d_t1_cat = nullptr;   // [kMaxBatchReqs, 2*kH]
  float* d_t1_delta = nullptr;  // [kMaxBatchReqs, kH]
  D2Layer layers[kLayers];
  D2Mat sel_hproj;
  __half* d_pred_cb = nullptr;
  __half* d_succ_cb = nullptr;
  __half* h_pred_cb = nullptr;
  __half* h_succ_cb = nullptr;
  bool pred_cb_host_mapped = false;
  bool succ_cb_host_mapped = false;
  bool cb_is_host_mapped = false;

  uint8_t* d_emb_raw = nullptr;
  uint8_t* h_emb_raw = nullptr;
  bool emb_is_host_mapped = false;
  int64_t emb_row_bytes = 1360;
  int emb_ggml_type = 23;
  D2Mat head_f16;
  int32_t* d_vocab_map = nullptr;

  __half* d_k_cache[kLayers] = {};
  __half* d_v_cache[kLayers] = {};
  int ctx_len = 0;
  int slot_ctx_len[kMaxBatchReqs] = {};
  int slot_kv_written_max[kMaxBatchReqs] = {};

  bool kv_ring_covers(int slot, int start_pos) const {
    if (kv_ring_mask <= 0 || slot < 0 || slot >= kMaxBatchReqs) return true;
    const int k_lo = std::max(0, start_pos - (kWindow - 1));
    const int min_valid = std::max(0, slot_kv_written_max[slot] - kv_ring_cap + 1);
    return k_lo >= min_valid;
  }

  int max_ctx_batch = 512;
  static constexpr int kPosRingSlots = 32;
  static constexpr int kPosRingStride = 64;
  __half* d_tap_in = nullptr;
  float*  d_ctx_f32 = nullptr;
  __half* d_ctx_f16 = nullptr;
  float*  d_kv_tmp = nullptr;
  int32_t* d_pos_tmp = nullptr;
  int32_t* h_pos_tmp = nullptr;
  int32_t* h_pos_ring = nullptr;
  int32_t* d_slot_tmp = nullptr;
  int32_t* h_slot_tmp = nullptr;
  int32_t* h_slot_ring = nullptr;
  int pos_ring_cursor = 0;
  int pos_ring_used = 0;

  D2DraftCtrl* d_ctrl = nullptr;
  D2DraftCtrl* h_ctrl = nullptr;
  D2BatchCtrl* d_bctrl = nullptr;
  D2BatchCtrl* h_bctrl = nullptr;
  cudaGraphExec_t graph_exec[17] = {};
  cudaGraphExec_t ingest_graph_exec[kMaxBatchReqs][17] = {};
  std::map<int, cudaGraphExec_t> batch_graph_exec;
  bool use_zfull = false;

  int32_t* d_blk_toks = nullptr;
  float*  d_hidden = nullptr;
  float*  d_norm_f32 = nullptr;
  __half* d_norm_f16 = nullptr;
  float*  d_dyn = nullptr;
  __half* d_conv_f16 = nullptr;
  __half* d_qkv_f16 = nullptr;
  __half* d_q_f16 = nullptr;
  __half* d_k_f16 = nullptr;
  __half* d_v_f16 = nullptr;
  __half* d_attn_f16 = nullptr;
  float*  d_o_f32 = nullptr;
  __half* d_gu_f16 = nullptr;
  __half* d_act_f16 = nullptr;
  float*  d_down_f32 = nullptr;
  __half* d_logits = nullptr;
  float*  d_part_v = nullptr;
  int32_t* d_part_i = nullptr;
  float*  d_part_lse = nullptr;
  float*  d_row_mass = nullptr;
  float*  d_top_v = nullptr;
  int32_t* d_top_i = nullptr;
  float*  d_hs_f32 = nullptr;
  float*  d_splitk_buf = nullptr;
  size_t  splitk_buf_cap = 0;
  int32_t* d_out_toks = nullptr;
  float*  d_out_probs = nullptr;
  int32_t* h_out_toks = nullptr;
  float*  h_out_probs = nullptr;

  ~DFlash2Engine() { destroy(); }

  void destroy() {
    if (dev < 0) return;
    int prev = -1;
    cudaGetDevice(&prev);
    cudaSetDevice(dev);
    for (int b = 0; b <= 16; ++b) {
      if (graph_exec[b]) { cudaGraphExecDestroy(graph_exec[b]); graph_exec[b] = nullptr; }
    }
    for (int sl = 0; sl < kMaxBatchReqs; ++sl) {
      for (int b = 0; b <= 16; ++b) {
        if (ingest_graph_exec[sl][b]) { cudaGraphExecDestroy(ingest_graph_exec[sl][b]); ingest_graph_exec[sl][b] = nullptr; }
      }
    }
    for (auto& [k, g] : batch_graph_exec) {
      if (g) cudaGraphExecDestroy(g);
    }
    batch_graph_exec.clear();
    if (handle && cublas.destroy_fn) { cublas.destroy_fn(handle); handle = nullptr; }
    if (sync_ev) { cudaEventDestroy(sync_ev); sync_ev = nullptr; }
    if (st) { cudaStreamDestroy(st); st = nullptr; }
    m32_dyn_smem_ok = false;
    fc.free();
    t1_fc.free();
    head_f16.free();
    if (d_hidden_norm) { cudaFree(d_hidden_norm); d_hidden_norm = nullptr; }
    if (d_norm) { cudaFree(d_norm); d_norm = nullptr; }
    if (d_t1_norm1) { cudaFree(d_t1_norm1); d_t1_norm1 = nullptr; }
    if (d_t1_norm2) { cudaFree(d_t1_norm2); d_t1_norm2 = nullptr; }
    if (d_mtp_hid) { cudaFree(d_mtp_hid); d_mtp_hid = nullptr; }
    if (d_t1_cat) { cudaFree(d_t1_cat); d_t1_cat = nullptr; }
    if (d_t1_delta) { cudaFree(d_t1_delta); d_t1_delta = nullptr; }
    if (h_mtp_hid) { cudaFreeHost(h_mtp_hid); h_mtp_hid = nullptr; }
    is_dmtp = false;
    for (int l = 0; l < kLayers; ++l) {
      auto& L = layers[l];
      if (L.d_in_norm) { cudaFree(L.d_in_norm); L.d_in_norm = nullptr; }
      if (L.d_post_norm) { cudaFree(L.d_post_norm); L.d_post_norm = nullptr; }
      if (L.d_q_norm) { cudaFree(L.d_q_norm); L.d_q_norm = nullptr; }
      if (L.d_k_norm) { cudaFree(L.d_k_norm); L.d_k_norm = nullptr; }
      if (L.d_attn_base) { cudaFree(L.d_attn_base); L.d_attn_base = nullptr; }
      if (L.d_mlp_base) { cudaFree(L.d_mlp_base); L.d_mlp_base = nullptr; }
      L.attn_kproj.free(); L.mlp_kproj.free();
      L.kv_proj.free(); L.qkv_proj.free(); L.o_proj.free();
      L.gate_up_proj.free(); L.down_proj.free();
      if (d_k_cache[l]) { cudaFree(d_k_cache[l]); d_k_cache[l] = nullptr; }
      if (d_v_cache[l]) { cudaFree(d_v_cache[l]); d_v_cache[l] = nullptr; }
    }
    sel_hproj.free();
    auto fdev = [](auto*& p) { if (p) { cudaFree(p); p = nullptr; } };
    if (pred_cb_host_mapped) {
      if (h_pred_cb) { cudaFreeHost(h_pred_cb); h_pred_cb = nullptr; }
      d_pred_cb = nullptr;
      pred_cb_host_mapped = false;
    } else {
      fdev(d_pred_cb);
      h_pred_cb = nullptr;
    }
    if (succ_cb_host_mapped) {
      if (h_succ_cb) { cudaFreeHost(h_succ_cb); h_succ_cb = nullptr; }
      d_succ_cb = nullptr;
      succ_cb_host_mapped = false;
    } else {
      fdev(d_succ_cb);
      h_succ_cb = nullptr;
    }
    cb_is_host_mapped = false;
    if (emb_is_host_mapped) {
      if (h_emb_raw) { cudaFreeHost(h_emb_raw); h_emb_raw = nullptr; }
      d_emb_raw = nullptr;
      emb_is_host_mapped = false;
    } else {
      fdev(d_emb_raw);
      h_emb_raw = nullptr;
    }
    fdev(d_vocab_map); fdev(d_ban_bits); fdev(d_soft_bits);
    ban_words = 0;
    soft_words = 0;
    for (int sl = 0; sl < kMaxBatchReqs; ++sl) slot_guard_on[sl] = 0;
    fdev(d_tap_in); fdev(d_ctx_f32); fdev(d_ctx_f16); fdev(d_kv_tmp); fdev(d_pos_tmp); fdev(d_slot_tmp);
    fdev(d_ctrl); fdev(d_bctrl);
    fdev(d_blk_toks); fdev(d_hidden); fdev(d_norm_f32); fdev(d_norm_f16); fdev(d_dyn); fdev(d_conv_f16);
    fdev(d_qkv_f16); fdev(d_q_f16); fdev(d_k_f16); fdev(d_v_f16);
    fdev(d_attn_f16); fdev(d_o_f32); fdev(d_gu_f16); fdev(d_act_f16); fdev(d_down_f32);
    fdev(d_logits); fdev(d_part_v); fdev(d_part_i); fdev(d_part_lse); fdev(d_row_mass);
    fdev(d_top_v); fdev(d_top_i); fdev(d_hs_f32); fdev(d_splitk_buf);
    splitk_buf_cap = 0;
    fdev(d_out_toks); fdev(d_out_probs);
    if (h_ctrl) { cudaFreeHost(h_ctrl); h_ctrl = nullptr; }
    if (h_bctrl) { cudaFreeHost(h_bctrl); h_bctrl = nullptr; }
    if (h_pos_tmp) { cudaFreeHost(h_pos_tmp); h_pos_tmp = nullptr; }
    if (h_pos_ring) { cudaFreeHost(h_pos_ring); h_pos_ring = nullptr; }
    if (h_slot_tmp) { cudaFreeHost(h_slot_tmp); h_slot_tmp = nullptr; }
    if (h_slot_ring) { cudaFreeHost(h_slot_ring); h_slot_ring = nullptr; }
    pos_ring_cursor = 0;
    pos_ring_used = 0;
    if (h_out_toks) { cudaFreeHost(h_out_toks); h_out_toks = nullptr; }
    if (h_out_probs) { cudaFreeHost(h_out_probs); h_out_probs = nullptr; }
    cublas.unload();
    resolved_vocab_file.clear();
    if (prev >= 0) cudaSetDevice(prev);
    dev = -1;
  }

  template <typename T>
  struct DevBufGuard {
    T* ptr = nullptr;
    ~DevBufGuard() { if (ptr) cudaFree(ptr); }
    T* release() { T* p = ptr; ptr = nullptr; return p; }
  };

  float* load_bf16_as_f32(const SafetensorsFile& sf, const std::string& name, size_t expected_elems) {
    if (sf.meta(name).dtype != "BF16") throw std::runtime_error("dflash2: expected BF16 dtype for " + name);
    if (expected_elems > (UINT64_MAX / 2ULL)) throw std::runtime_error("dflash2: size overflow for " + name);
    std::vector<uint8_t> raw;
    sf.read_raw(name, raw, static_cast<uint64_t>(expected_elems) * 2ULL);
    if (raw.size() != expected_elems * 2) throw std::runtime_error("dflash2: size mismatch for " + name);
    std::vector<float> tmp(expected_elems);
    const auto* u = reinterpret_cast<const uint16_t*>(raw.data());
    for (size_t i = 0; i < expected_elems; ++i) tmp[i] = bf16_to_f32_host(u[i]);
    DevBufGuard<float> g;
    D2_CK(cudaMalloc(&g.ptr, expected_elems * sizeof(float)));
    D2_CK(cudaMemcpy(g.ptr, tmp.data(), expected_elems * sizeof(float), cudaMemcpyHostToDevice));
    return g.release();
  }

  __half* load_bf16_as_f16(const SafetensorsFile& sf, const std::string& name, size_t expected_elems) {
    if (sf.meta(name).dtype != "BF16") throw std::runtime_error("dflash2: expected BF16 dtype for " + name);
    if (expected_elems > (UINT64_MAX / 2ULL)) throw std::runtime_error("dflash2: size overflow for " + name);
    std::vector<uint8_t> raw;
    sf.read_raw(name, raw, static_cast<uint64_t>(expected_elems) * 2ULL);
    if (raw.size() != expected_elems * 2) throw std::runtime_error("dflash2: size mismatch for " + name);
    std::vector<__half> tmp(expected_elems);
    const auto* u = reinterpret_cast<const uint16_t*>(raw.data());
    for (size_t i = 0; i < expected_elems; ++i) tmp[i] = f32_to_fp16_host(bf16_to_f32_host(u[i]));
    DevBufGuard<__half> g;
    D2_CK(cudaMalloc(&g.ptr, expected_elems * sizeof(__half)));
    D2_CK(cudaMemcpy(g.ptr, tmp.data(), expected_elems * sizeof(__half), cudaMemcpyHostToDevice));
    return g.release();
  }

  // Zero-copy pinned mapped host codebook loader (strict fail-fast: never silently consumes unreserved VRAM).
  __half* load_bf16_as_f16_mapped_or_throw(const SafetensorsFile& sf, const std::string& name,
                                           size_t expected_elems, __half*& out_host_ptr) {
    if (sf.meta(name).dtype != "BF16") throw std::runtime_error("dflash2: expected BF16 dtype for " + name);
    if (expected_elems > (UINT64_MAX / 2ULL)) throw std::runtime_error("dflash2: size overflow for " + name);
    std::vector<uint8_t> raw;
    sf.read_raw(name, raw, static_cast<uint64_t>(expected_elems) * 2ULL);
    if (raw.size() != expected_elems * 2) throw std::runtime_error("dflash2: size mismatch for " + name);
    void* h_ptr = nullptr;
    const size_t nbytes = expected_elems * sizeof(__half);
    const cudaError_t e_alloc = cudaHostAlloc(&h_ptr, nbytes, cudaHostAllocMapped | cudaHostAllocPortable);
    if (e_alloc != cudaSuccess || !h_ptr) {
      throw std::runtime_error(
          std::string("dflash2: VX_DFLASH2_HOST_CB=1 requires mapped pinned host RAM for ") + name + " (" +
          std::to_string(nbytes / (1024ULL * 1024ULL)) + " MiB), but cudaHostAllocMapped failed (" +
          cudaGetErrorString(e_alloc) + "); pass VX_DFLASH2_HOST_CB=0 to reserve VRAM instead");
    }
    void* d_ptr = nullptr;
    const cudaError_t e_dev = cudaHostGetDevicePointer(&d_ptr, h_ptr, 0);
    if (e_dev != cudaSuccess || !d_ptr) {
      cudaFreeHost(h_ptr);
      throw std::runtime_error(
          std::string("dflash2: VX_DFLASH2_HOST_CB=1 cudaHostGetDevicePointer failed for ") + name + " (" +
          cudaGetErrorString(e_dev) + "); pass VX_DFLASH2_HOST_CB=0 to reserve VRAM instead");
    }
    auto* dst = static_cast<__half*>(h_ptr);
    const auto* u = reinterpret_cast<const uint16_t*>(raw.data());
    for (size_t i = 0; i < expected_elems; ++i) dst[i] = f32_to_fp16_host(bf16_to_f32_host(u[i]));
    out_host_ptr = dst;
    return static_cast<__half*>(d_ptr);
  }

  void pack_mat_f16_to_q8(D2Mat& m, __half* d_src_f16, bool free_src_f16) {
    const size_t elems = static_cast<size_t>(m.N) * static_cast<size_t>(m.K);
    const size_t n_grp = elems / 32;
    D2_CK(cudaMalloc(&m.d_q8, elems));
    D2_CK(cudaMalloc(&m.d_q8s, n_grp * sizeof(__half)));
    d2_pack_f16_to_q8_mma64_kernel<<<dim3(m.N / 8, m.K / 64), 256, 0, st>>>(
        d_src_f16, m.N, m.K, reinterpret_cast<uint8_t*>(m.d_q8), reinterpret_cast<__half2*>(m.d_q8s));
    D2_CK(cudaGetLastError());
    D2_CK(cudaStreamSynchronize(st));
    m.use_q8 = true;
    m.use_q4 = false;
    m.owns_mem = true;
    if (free_src_f16 && d_src_f16) {
      cudaFree(d_src_f16);
      if (m.d_f16 == d_src_f16) m.d_f16 = nullptr;
    }
  }

  void pack_mat_f16_to_q4(D2Mat& m, __half* d_src_f16, bool free_src_f16) {
    const size_t elems = static_cast<size_t>(m.N) * static_cast<size_t>(m.K);
    const size_t n_grp = elems / 32;
    D2_CK(cudaMalloc(&m.d_q4, elems / 2));
    D2_CK(cudaMalloc(&m.d_q4sm, n_grp * sizeof(__half2)));
    if (cc_major >= 8) {
      d2_pack_f16_to_q4_mma64_kernel<<<dim3(m.N / 8, m.K / 64), 256, 0, st>>>(d_src_f16, m.N, m.K, m.d_q4, m.d_q4sm);
    } else {
      d2_pack_f16_to_q4_tile_kernel<<<dim3(m.N / 16, m.K / 32), 512, 0, st>>>(d_src_f16, m.N, m.K, m.d_q4, m.d_q4sm);
    }
    D2_CK(cudaGetLastError());
    D2_CK(cudaStreamSynchronize(st));
    m.use_q4 = true;
    m.use_q8 = false;
    m.owns_mem = true;
    if (free_src_f16 && d_src_f16) {
      cudaFree(d_src_f16);
      if (m.d_f16 == d_src_f16) m.d_f16 = nullptr;
    }
  }

  void load_mat(const SafetensorsFile& sf, const std::string& name, int N, int K, D2Mat& m, bool allow_q8, bool allow_q4 = false) {
    if (sf.meta(name).dtype != "BF16") throw std::runtime_error("dflash2: expected BF16 dtype for " + name);
    if (N <= 0 || K <= 0) throw std::runtime_error("dflash2: invalid mat dims for " + name);
    m.N = N; m.K = K; m.use_q8 = false; m.use_q4 = false; m.owns_mem = true;
    const size_t elems = static_cast<size_t>(N) * static_cast<size_t>(K);
    std::vector<uint8_t> raw;
    sf.read_raw(name, raw, static_cast<uint64_t>(elems) * 2ULL);
    if (raw.size() != elems * 2) throw std::runtime_error("dflash2: mat size mismatch " + name);
    const auto* u = reinterpret_cast<const uint16_t*>(raw.data());
    std::vector<__half> tmp(elems);
    for (size_t i = 0; i < elems; ++i) tmp[i] = f32_to_fp16_host(bf16_to_f32_host(u[i]));
    DevBufGuard<__half> d_tmp;
    D2_CK(cudaMalloc(&d_tmp.ptr, elems * sizeof(__half)));
    // Must copy on `st` (non-blocking stream) or sync device before launching pack kernel on `st`!
    D2_CK(cudaMemcpyAsync(d_tmp.ptr, tmp.data(), elems * sizeof(__half), cudaMemcpyHostToDevice, st));
    D2_CK(cudaStreamSynchronize(st));
    const bool aligned = (N % 16 == 0) && (K % 128 == 0);
    if (allow_q4 && aligned) {
      pack_mat_f16_to_q4(m, d_tmp.ptr, /*free_src_f16=*/false);
    } else if (allow_q8 && quant_q8 && aligned) {
      pack_mat_f16_to_q8(m, d_tmp.ptr, /*free_src_f16=*/false);
    } else {
      m.d_f16 = d_tmp.release();
    }
  }

  void load_mat_concat(const SafetensorsFile& sf, const std::vector<std::pair<std::string, int>>& parts,
                       int K, D2Mat& m, bool allow_q8 = true, bool allow_q4 = false) {
    int Ntot = 0;
    for (const auto& [nm, nr] : parts) Ntot += nr;
    m.N = Ntot; m.K = K; m.use_q8 = false; m.use_q4 = false; m.owns_mem = true;
    std::vector<__half> tmp(static_cast<size_t>(Ntot) * static_cast<size_t>(K));
    size_t row_off = 0;
    for (const auto& [nm, nr] : parts) {
      if (sf.meta(nm).dtype != "BF16") throw std::runtime_error("dflash2: expected BF16 dtype for " + nm);
      if (nr <= 0 || K <= 0) throw std::runtime_error("dflash2: invalid mat_concat dims for " + nm);
      const size_t elems = static_cast<size_t>(nr) * static_cast<size_t>(K);
      std::vector<uint8_t> raw;
      sf.read_raw(nm, raw, static_cast<uint64_t>(elems) * 2ULL);
      if (raw.size() != elems * 2) throw std::runtime_error("dflash2: mat_concat size mismatch " + nm);
      const auto* u = reinterpret_cast<const uint16_t*>(raw.data());
      for (size_t i = 0; i < elems; ++i) tmp[row_off * K + i] = f32_to_fp16_host(bf16_to_f32_host(u[i]));
      row_off += static_cast<size_t>(nr);
    }
    DevBufGuard<__half> d_tmp;
    D2_CK(cudaMalloc(&d_tmp.ptr, tmp.size() * sizeof(__half)));
    D2_CK(cudaMemcpyAsync(d_tmp.ptr, tmp.data(), tmp.size() * sizeof(__half), cudaMemcpyHostToDevice, st));
    D2_CK(cudaStreamSynchronize(st));
    const bool aligned = (Ntot % 16 == 0) && (K % 128 == 0);
    if (allow_q4 && aligned) {
      pack_mat_f16_to_q4(m, d_tmp.ptr, /*free_src_f16=*/false);
    } else if (allow_q8 && quant_q8 && aligned) {
      pack_mat_f16_to_q8(m, d_tmp.ptr, /*free_src_f16=*/false);
    } else {
      m.d_f16 = d_tmp.release();
    }
  }

  void set_lang_guard_mask(const uint32_t* bits, size_t n_words,
                           const uint32_t* sbits = nullptr, size_t n_swords = 0) {
    if (dev < 0) return;
    int prev = -1;
    cudaGetDevice(&prev);
    D2_CK(cudaSetDevice(dev));
    if (d_ban_bits) {
      cudaFree(d_ban_bits);
      d_ban_bits = nullptr;
      ban_words = 0;
    }
    if (d_soft_bits) {
      cudaFree(d_soft_bits);
      d_soft_bits = nullptr;
      soft_words = 0;
    }
    // Re-capture CUDA graphs on next draft so the newly bound d_ban_bits/d_soft_bits pointers are reflected in graph nodes.
    for (int b = 0; b <= 16; ++b) {
      if (graph_exec[b]) { cudaGraphExecDestroy(graph_exec[b]); graph_exec[b] = nullptr; }
    }
    for (auto& [k, g] : batch_graph_exec) {
      if (g) cudaGraphExecDestroy(g);
    }
    batch_graph_exec.clear();
    const size_t need = static_cast<size_t>((kVocab + 31) / 32);
    if (bits && n_words > 0) {
      const size_t words = std::max(n_words, need);
      std::vector<uint32_t> padded(words, 0u);
      std::memcpy(padded.data(), bits, std::min(n_words, words) * sizeof(uint32_t));
      D2_CK(cudaMalloc(&d_ban_bits, words * sizeof(uint32_t)));
      D2_CK(cudaMemcpy(d_ban_bits, padded.data(), words * sizeof(uint32_t), cudaMemcpyHostToDevice));
      ban_words = words;
    }
    if (sbits && n_swords > 0) {
      const size_t words = std::max(n_swords, need);
      std::vector<uint32_t> padded(words, 0u);
      std::memcpy(padded.data(), sbits, std::min(n_swords, words) * sizeof(uint32_t));
      D2_CK(cudaMalloc(&d_soft_bits, words * sizeof(uint32_t)));
      D2_CK(cudaMemcpy(d_soft_bits, padded.data(), words * sizeof(uint32_t), cudaMemcpyHostToDevice));
      soft_words = words;
    }
    if (prev >= 0) cudaSetDevice(prev);
  }

  void set_slot_lang_guard_code(int slot, int32_t code) {
    if (slot >= 0 && slot < kMaxBatchReqs) slot_guard_on[slot] = code;
  }
  void set_slot_lang_guard(int slot, bool on) {
    set_slot_lang_guard_code(slot, on ? 1 : 0);
  }

  static void quantize_f32_row_to_q8_0(const float* src, int n, uint8_t* dst) {
    const int nblk = n / 32;
    for (int b = 0; b < nblk; ++b) {
      const float* x = src + b * 32;
      float amax = 0.0f;
      for (int i = 0; i < 32; ++i) amax = std::max(amax, std::fabs(x[i]));
      const float d = amax / 127.0f;
      const __half dh = f32_to_fp16_host(d);
      const float df = __half2float(dh);
      const float inv = (df > 0.0f) ? (1.0f / df) : 0.0f;
      uint8_t* out = dst + b * 34;
      std::memcpy(out, &dh, 2);
      for (int i = 0; i < 32; ++i) {
        int q = static_cast<int>(std::lrintf(x[i] * inv));
        q = std::clamp(q, -127, 127);
        out[2 + i] = static_cast<uint8_t>(static_cast<int8_t>(q));
      }
    }
  }

  void init(int device_id, const std::string& dflash2_dir,
            const GgufTensorLoc& emb_loc, const GgufTensorLoc& out_loc,
            const std::string& compact_vocab_txt = "", bool use_q8 = false, int max_context = 4096,
            int max_kv_slots = 1, int target_valid_vocab = 0,
            const std::filesystem::path& auto_vocab_gguf_dir = {},
            bool auto_vocab_enable = false, bool auto_vocab_prefer_128k = true,
            const vx::spec::dflash2::ModelFootprintHint& model_hint = {},
            const vx::spec::dflash2::DraftPlanOverride& plan_ov = {}) {
    try {
    dev = device_id;
    max_ctx = max_context;
    quant_q8 = use_q8;

    D2Config cfg;
    parse_d2_config_json(dflash2_dir, cfg);
    if (cfg.layers != kLayers) {
      throw std::runtime_error("dflash2: unsupported num_hidden_layers=" + std::to_string(cfg.layers) + " (expected 5)");
    }
    if (cfg.head_dim != 128) {
      throw std::runtime_error("dflash2: unsupported head_dim=" + std::to_string(cfg.head_dim) + " (expected 128)");
    }
    if (cfg.H <= 0 || (cfg.H % 16) != 0) {
      throw std::runtime_error("dflash2: unsupported hidden_size=" + std::to_string(cfg.H) +
                               " (must be a positive multiple of 16)");
    }
    if (cfg.conv_group_size != 16) {
      throw std::runtime_error("dflash2: unsupported conv_group_size=" + std::to_string(cfg.conv_group_size) +
                               " (expected 16 for GDCC kernel)");
    }
    if (cfg.q_heads <= 0 || cfg.kv_heads <= 0 || (cfg.q_heads % 4) != 0 ||
        (cfg.q_heads % cfg.kv_heads) != 0 || ((cfg.q_heads / cfg.kv_heads) % 4) != 0) {
      throw std::runtime_error("dflash2: unsupported head geometry Q=" + std::to_string(cfg.q_heads) +
                               " KV=" + std::to_string(cfg.kv_heads) +
                               " (requires Q%4==0, Q%KV==0, and (Q/KV)%4==0)");
    }
    if (cfg.sel_rank <= 0 || cfg.sel_rank > 256 || (cfg.sel_rank % 16) != 0) {
      throw std::runtime_error("dflash2: unsupported selector_rank=" + std::to_string(cfg.sel_rank) +
                               " (must be a positive multiple of 16 and <= 256)");
    }
    if (cfg.vocab <= 0 || cfg.vocab > 262144) {
      throw std::runtime_error("dflash2: unsupported vocab_size=" + std::to_string(cfg.vocab));
    }
    if (cfg.mask_tok < 0 || cfg.mask_tok >= cfg.vocab) {
      throw std::runtime_error("dflash2: mask_token_id=" + std::to_string(cfg.mask_tok) +
                               " out of range for vocab_size=" + std::to_string(cfg.vocab));
    }
    if (!std::isfinite(cfg.eps) || cfg.eps <= 0.0f || !std::isfinite(cfg.rope_theta) || cfg.rope_theta <= 1.0f) {
      throw std::runtime_error("dflash2: invalid non-finite or out-of-range rms_norm_eps/rope_theta");
    }
    kH = cfg.H;
    kInter = cfg.inter;
    kQHeads = cfg.q_heads;
    kKVHeads = cfg.kv_heads;
    kHeadDim = cfg.head_dim;
    kQDim = kQHeads * kHeadDim;
    kKVDim = kKVHeads * kHeadDim;
    kConvGroups = kH / std::max(1, cfg.conv_group_size);
    kConvProj = 4 * kConvGroups;
    kSelRank = cfg.sel_rank;
    kMaskTok = cfg.mask_tok;
    kVocab = cfg.vocab;
    kEmbdRows = cfg.vocab;
    kActiveVocab = cfg.vocab;
    kWindow = cfg.window;
    kEps = cfg.eps;
    kRopeTheta = cfg.rope_theta;
    rope_log2_step = static_cast<float>(std::log2(static_cast<double>(kRopeTheta)) / static_cast<double>(kHeadDim));
    tap_layers = cfg.tap_layers;
    dmtp_inplace_mask = cfg.tap_attn_mix;
    vocab_head = kVocab;

    D2_CK(cudaSetDevice(dev));
    D2_CK(cudaDeviceGetAttribute(&cc_major, cudaDevAttrComputeCapabilityMajor, dev));
    cudaDeviceProp dprop{};
    const uint64_t phys_vram_b = (cudaGetDeviceProperties(&dprop, dev) == cudaSuccess)
                                     ? static_cast<uint64_t>(dprop.totalGlobalMem)
                                     : 0ULL;
    const uint64_t eff_vram_b = vx::spec::dflash2::effective_draft_vram_bytes(dev, phys_vram_b);
    use_zfull = false;
    if (const char* zf = std::getenv("VX_DFLASH2_ZFULL"); zf && *zf) use_zfull = (std::atoi(zf) != 0);
    quant_q4_mode = vx::spec::dflash2::env_q4_mode(cc_major, eff_vram_b, quant_q8, model_hint, plan_ov);
    const bool want_host_emb = vx::spec::dflash2::env_host_emb(eff_vram_b, model_hint, plan_ov);
    const bool want_host_cb = vx::spec::dflash2::env_host_cb(eff_vram_b, model_hint, plan_ov);
    max_ctx_batch = (want_host_emb || want_host_cb) ? 128 : 512;
    const bool q4_head = (quant_q4_mode == 1 || quant_q4_mode == 2 || quant_q4_mode == 3);
    const bool q4_mlp  = (quant_q4_mode == 2 || quant_q4_mode == 3 || quant_q4_mode == 4 || quant_q4_mode == 5);
    const bool q4_all  = (quant_q4_mode == 2 || quant_q4_mode == 5);
    D2_CK(cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking));
    D2_CK(cudaEventCreateWithFlags(&sync_ev, cudaEventDisableTiming));
    if (cublas.try_load()) {
      if (cublas.create_fn(&handle) != 0) throw std::runtime_error("dflash2: cublasCreate failed");
      cublas.set_stream_fn(handle, st);
      if (cublas.set_math_fn && cc_major >= 7) cublas.set_math_fn(handle, CublasApi::MATH_TC);
    } else if (!quant_q8) {
      cublas.load();  // throw descriptive error when FP16 cuBLAS path is strictly required
    }

    SafetensorsFile sf;
    {
      std::string st_path;
      const auto ends_with = [](const std::string& s, const char* suf) {
        const size_t n = std::strlen(suf);
        return s.size() >= n && s.compare(s.size() - n, n, suf) == 0;
      };
      if (ends_with(dflash2_dir, ".safetensors")) {
        st_path = dflash2_dir;
      } else {
        const std::string p1 = dflash2_dir + "/model.safetensors";
        const std::string p2 = dflash2_dir + "/model-00001-of-00001.safetensors";
        if (std::ifstream(vx::platform::utf8_path(p1), std::ios::binary).good()) st_path = p1;
        else if (std::ifstream(vx::platform::utf8_path(p2), std::ios::binary).good()) st_path = p2;
        else st_path = p1;
      }
      sf.open(st_path);
    }
    load_mat(sf, "fc.weight", kH, 5 * kH, fc, true, q4_all);
    d_hidden_norm = load_bf16_as_f32(sf, "hidden_norm.weight", kH);
    d_norm = load_bf16_as_f32(sf, "norm.weight", kH);
    is_dmtp = (sf.tensors.count("mtp_prefix_conditioner.linear_fc.weight") > 0);
    if (is_dmtp) {
      d_t1_norm1 = load_bf16_as_f32(sf, "mtp_prefix_conditioner.norm1.weight", kH);
      d_t1_norm2 = load_bf16_as_f32(sf, "mtp_prefix_conditioner.norm2.weight", kH);
      load_mat(sf, "mtp_prefix_conditioner.linear_fc.weight", kH, 2 * kH, t1_fc, true, false);
      D2_CK(cudaMalloc(&d_mtp_hid, static_cast<size_t>(kMaxBatchReqs) * kH * sizeof(float)));
      D2_CK(cudaMallocHost(&h_mtp_hid, static_cast<size_t>(kMaxBatchReqs) * kH * sizeof(float)));
      D2_CK(cudaMalloc(&d_t1_cat, static_cast<size_t>(kMaxBatchReqs) * (2 * kH) * sizeof(__half)));
      D2_CK(cudaMemset(d_t1_cat, 0, static_cast<size_t>(kMaxBatchReqs) * (2 * kH) * sizeof(__half)));
      D2_CK(cudaMalloc(&d_t1_delta, static_cast<size_t>(kMaxBatchReqs) * kH * sizeof(float)));
    }
    for (int l = 0; l < kLayers; ++l) {
      const std::string p = "layers." + std::to_string(l) + ".";
      auto& L = layers[l];
      L.d_in_norm = load_bf16_as_f32(sf, p + "input_layernorm.weight", kH);
      L.d_post_norm = load_bf16_as_f32(sf, p + "post_attention_layernorm.weight", kH);
      L.d_q_norm = load_bf16_as_f32(sf, p + "self_attn.q_norm.weight", kHeadDim);
      L.d_k_norm = load_bf16_as_f32(sf, p + "self_attn.k_norm.weight", kHeadDim);
      L.d_attn_base = load_bf16_as_f32(sf, p + "attention_conv.base_kernel", 2 * 2 * kH);
      L.d_mlp_base = load_bf16_as_f32(sf, p + "mlp_conv.base_kernel", 2 * 2 * kH);
      load_mat(sf, p + "attention_conv.kernel_projection.weight", kConvProj, kH, L.attn_kproj, true, false);
      load_mat(sf, p + "mlp_conv.kernel_projection.weight", kConvProj, kH, L.mlp_kproj, true, false);
      load_mat_concat(sf, {{p + "self_attn.q_proj.weight", kQDim},
                           {p + "self_attn.k_proj.weight", kKVDim},
                           {p + "self_attn.v_proj.weight", kKVDim}}, kH, L.qkv_proj, true, q4_all);
      // Zero-copy slice [kQDim .. kQDim+2*kKVDim) of qkv_proj for fused K+V ingest!
      L.kv_proj.N = 2 * kKVDim;
      L.kv_proj.K = kH;
      L.kv_proj.use_q8 = L.qkv_proj.use_q8;
      L.kv_proj.use_q4 = L.qkv_proj.use_q4;
      L.kv_proj.owns_mem = false;
      L.kv_proj.d_f16 = L.qkv_proj.d_f16 ? (L.qkv_proj.d_f16 + static_cast<size_t>(kQDim) * kH) : nullptr;
      L.kv_proj.d_q8 = L.qkv_proj.d_q8 ? (L.qkv_proj.d_q8 + static_cast<size_t>(kQDim / 8) * (kH / 64) * 512) : nullptr;
      L.kv_proj.d_q8s = L.qkv_proj.d_q8s ? (L.qkv_proj.d_q8s + static_cast<size_t>(kQDim / 8) * (kH / 64) * 16) : nullptr;
      L.kv_proj.d_q4 = L.qkv_proj.d_q4 ? (L.qkv_proj.d_q4 + static_cast<size_t>(kQDim / 16) * (kH / 32) * 256) : nullptr;
      L.kv_proj.d_q4sm = L.qkv_proj.d_q4sm ? (L.qkv_proj.d_q4sm + static_cast<size_t>(kQDim / 16) * (kH / 32) * 16) : nullptr;
      load_mat(sf, p + "self_attn.o_proj.weight", kH, kQDim, L.o_proj, true, q4_all);
      load_mat_concat(sf, {{p + "mlp.gate_proj.weight", kInter},
                           {p + "mlp.up_proj.weight", kInter}}, kH, L.gate_up_proj, true, q4_mlp);
      load_mat(sf, p + "mlp.down_proj.weight", kH, kInter, L.down_proj, true, q4_mlp);
    }
    load_mat(sf, "candidate_selector.hidden_projection.weight", kSelRank, kH, sel_hproj, !cublas.loaded());
    if (want_host_cb) {
      d_pred_cb = load_bf16_as_f16_mapped_or_throw(
          sf, "candidate_selector.predecessor_codebook", static_cast<size_t>(kVocab) * kSelRank, h_pred_cb);
      pred_cb_host_mapped = true;
      d_succ_cb = load_bf16_as_f16_mapped_or_throw(
          sf, "candidate_selector.successor_codebook", static_cast<size_t>(kVocab) * kSelRank, h_succ_cb);
      succ_cb_host_mapped = true;
      cb_is_host_mapped = true;
    } else {
      d_pred_cb = load_bf16_as_f16(sf, "candidate_selector.predecessor_codebook", static_cast<size_t>(kVocab) * kSelRank);
      pred_cb_host_mapped = false;
      d_succ_cb = load_bf16_as_f16(sf, "candidate_selector.successor_codebook", static_cast<size_t>(kVocab) * kSelRank);
      succ_cb_host_mapped = false;
      cb_is_host_mapped = false;
    }

    auto read_loc_into = [](const GgufTensorLoc& loc, size_t nbytes, const char* label, uint8_t* dst) {
      if (loc.nbytes > 0 && static_cast<uint64_t>(nbytes) > loc.nbytes) {
        throw std::runtime_error(std::string("dflash2: ") + label + " byte span " + std::to_string(nbytes) +
                                 " exceeds verified tensor size " + std::to_string(loc.nbytes));
      }
      if (loc.mapped_ptr) {
        std::memcpy(dst, loc.mapped_ptr, nbytes);
        return;
      }
      std::ifstream f(loc.file_path, std::ios::binary);
      if (!f) {
        throw std::runtime_error(std::string("dflash2: cannot open shard for ") + label + ": " +
                                 vx::platform::path_to_utf8(loc.file_path));
      }
      f.seekg(static_cast<std::streamoff>(loc.data_offset), std::ios::beg);
      f.read(reinterpret_cast<char*>(dst), static_cast<std::streamsize>(nbytes));
      if (!f || static_cast<size_t>(f.gcount()) != nbytes) {
        throw std::runtime_error(std::string("dflash2: short read for ") + label);
      }
    };
    auto read_loc_bytes = [&](const GgufTensorLoc& loc, size_t nbytes, const char* label, std::vector<uint8_t>& out_buf) {
      out_buf.resize(nbytes);
      read_loc_into(loc, nbytes, label, out_buf.data());
    };
    {
      if (emb_loc.dims.size() != 2 || emb_loc.dims[0] != static_cast<uint64_t>(kH) || emb_loc.dims[1] == 0) {
        throw std::runtime_error("dflash2: unexpected token_embd dimensions in target GGUF");
      }
      if (out_loc.dims.size() != 2 || out_loc.dims[0] != static_cast<uint64_t>(kH) || out_loc.dims[1] == 0) {
        throw std::runtime_error("dflash2: unexpected output dimensions in target GGUF");
      }
      const uint64_t emb_rows = emb_loc.dims[1];
      const uint64_t out_rows = out_loc.dims[1];
      const uint64_t phys_emb_rows = std::min<uint64_t>(static_cast<uint64_t>(kVocab), emb_rows);
      if (phys_emb_rows == 0 || phys_emb_rows > static_cast<uint64_t>(std::numeric_limits<int>::max())) {
        throw std::runtime_error("dflash2: invalid input embedding row count between drafter and target GGUF");
      }
      kEmbdRows = static_cast<int>(phys_emb_rows);
      uint64_t eff_rows = std::min<uint64_t>({static_cast<uint64_t>(kVocab), emb_rows, out_rows});
      if (target_valid_vocab > 0) {
        eff_rows = std::min<uint64_t>(eff_rows, static_cast<uint64_t>(target_valid_vocab));
      }
      if (eff_rows == 0 || eff_rows > static_cast<uint64_t>(std::numeric_limits<int>::max())) {
        throw std::runtime_error("dflash2: invalid active vocabulary size between drafter and target GGUF");
      }
      kActiveVocab = resolve_active_vocab(kVocab, target_valid_vocab, emb_rows, out_rows);
      if (kMaskTok < 0 || kMaskTok >= kEmbdRows) {
        throw std::runtime_error("dflash2: mask_token_id " + std::to_string(kMaskTok) +
                                 " outside target physical embedding rows " + std::to_string(kEmbdRows));
      }
    }
    {
      const auto& loc = emb_loc;
      // When `want_host_emb` is true, host planners (split_plan / gpu_backend / spec_env_config) reserved
      // 0 GPU VRAM bytes for token_embd before S3/S4 placement. Never silently fall back to unreserved
      // cudaMalloc() into S3/S4 VRAM; fail cleanly with actionable remediation (`VX_DFLASH2_HOST_EMB=0`).
      auto alloc_host_emb_or_throw = [&](size_t nbytes) -> uint8_t* {
        int can_map = 0;
        const cudaError_t attr_ce = cudaDeviceGetAttribute(&can_map, cudaDevAttrCanMapHostMemory, dev);
        if (attr_ce != cudaSuccess || can_map == 0) {
          if (attr_ce != cudaSuccess) (void)cudaGetLastError();
          throw std::runtime_error(
              "dflash2: zero-copy mapped host token_embd is unsupported on dev=" + std::to_string(dev) +
              " (cudaDevAttrCanMapHostMemory=" + std::to_string(can_map) +
              "); set VX_DFLASH2_HOST_EMB=0 to reserve and place token_embd in GPU VRAM");
        }
        void* hp = nullptr;
        cudaError_t ce = cudaHostAlloc(&hp, nbytes, cudaHostAllocMapped);
        if (ce != cudaSuccess || hp == nullptr) {
          (void)cudaGetLastError();
          throw std::runtime_error(
              "dflash2: failed to allocate zero-copy mapped host token_embd (" + std::to_string(nbytes) +
              " bytes) on dev=" + std::to_string(dev) + ": " + cudaGetErrorString(ce) +
              " (set VX_DFLASH2_HOST_EMB=0 to reserve and place token_embd in GPU VRAM)");
        }
        void* dp = nullptr;
        ce = cudaHostGetDevicePointer(&dp, hp, 0);
        if (ce != cudaSuccess || dp == nullptr) {
          (void)cudaFreeHost(hp);
          (void)cudaGetLastError();
          throw std::runtime_error(
              "dflash2: cudaHostGetDevicePointer failed for token_embd on dev=" + std::to_string(dev) + ": " +
              cudaGetErrorString(ce) + " (set VX_DFLASH2_HOST_EMB=0 to reserve and place token_embd in GPU VRAM)");
        }
        h_emb_raw = static_cast<uint8_t*>(hp);
        d_emb_raw = static_cast<uint8_t*>(dp);
        emb_is_host_mapped = true;
        return h_emb_raw;
      };
      if (loc.ggml_type == 23 || loc.ggml_type == 8) {
        emb_ggml_type = loc.ggml_type;
        emb_row_bytes = (loc.ggml_type == 23) ? ((kH / 256) * 136) : ((kH / 32) * 34);
        const size_t nbytes = static_cast<size_t>(kEmbdRows) * static_cast<size_t>(emb_row_bytes);
        if (loc.nbytes > 0 && static_cast<uint64_t>(nbytes) > loc.nbytes) {
          throw std::runtime_error("dflash2: token_embd byte span " + std::to_string(nbytes) +
                                   " exceeds verified tensor size " + std::to_string(loc.nbytes));
        }
        if (want_host_emb) {
          uint8_t* hdst = alloc_host_emb_or_throw(nbytes);
          read_loc_into(loc, nbytes, "token_embd", hdst);
        } else {
          std::vector<uint8_t> hbuf;
          read_loc_bytes(loc, nbytes, "token_embd", hbuf);
          D2_CK(cudaMalloc(&d_emb_raw, nbytes));
          D2_CK(cudaMemcpy(d_emb_raw, hbuf.data(), nbytes, cudaMemcpyHostToDevice));
        }
      } else {
        // Universal fallback for all 38 GGUF formats (incl. FITQ_T2..T5, Q4_K, Q5_K, Q6_K, IQ4_NL, BF16, F16, F32)
        const uint32_t ut = static_cast<uint32_t>(loc.ggml_type);
        const auto rb_opt = vx::ggml_tensor_bytes(ut, static_cast<uint64_t>(kH));
        if (!rb_opt || !vx::quant::dequant_supported(ut)) {
          throw std::runtime_error("dflash2: unsupported token_embd ggml type " + std::to_string(loc.ggml_type));
        }
        const size_t src_row_b = static_cast<size_t>(*rb_opt);
        const size_t src_nbytes = static_cast<size_t>(kEmbdRows) * src_row_b;
        if (loc.nbytes > 0 && static_cast<uint64_t>(src_nbytes) > loc.nbytes) {
          throw std::runtime_error("dflash2: token_embd byte span " + std::to_string(src_nbytes) +
                                   " exceeds verified tensor size " + std::to_string(loc.nbytes));
        }
        emb_ggml_type = 8;
        emb_row_bytes = (kH / 32) * 34;
        const size_t q8_nbytes = static_cast<size_t>(kEmbdRows) * static_cast<size_t>(emb_row_bytes);
        const uint8_t* src_base = nullptr;
        std::vector<uint8_t> src_all;
        if (loc.mapped_ptr) {
          src_base = static_cast<const uint8_t*>(loc.mapped_ptr);
        } else {
          read_loc_bytes(loc, src_nbytes, "token_embd", src_all);
          src_base = src_all.data();
        }
        uint8_t* hdst = nullptr;
        std::vector<uint8_t> q8_all;
        if (want_host_emb) {
          hdst = alloc_host_emb_or_throw(q8_nbytes);
        } else {
          q8_all.resize(q8_nbytes);
          hdst = q8_all.data();
        }
        std::vector<float> tmp_f32(static_cast<size_t>(kH));
        for (int r = 0; r < kEmbdRows; ++r) {
          vx::quant::dequant_row(ut, src_base + static_cast<size_t>(r) * src_row_b, tmp_f32.data(), kH);
          quantize_f32_row_to_q8_0(tmp_f32.data(), kH, hdst + static_cast<size_t>(r) * static_cast<size_t>(emb_row_bytes));
        }
        if (!emb_is_host_mapped) {
          D2_CK(cudaMalloc(&d_emb_raw, q8_nbytes));
          D2_CK(cudaMemcpy(d_emb_raw, q8_all.data(), q8_nbytes, cudaMemcpyHostToDevice));
        }
      }
    }
    {
      const auto& loc = out_loc;
      const int out_type = loc.ggml_type;
      const uint32_t uout = static_cast<uint32_t>(out_type);
      const auto rb_opt = vx::ggml_tensor_bytes(uout, static_cast<uint64_t>(kH));
      if (!rb_opt) {
        throw std::runtime_error("dflash2: unsupported output ggml type " + std::to_string(out_type));
      }
      if (!(out_type == 14 || out_type == 8) && !vx::quant::dequant_supported(uout)) {
        throw std::runtime_error("dflash2: unsupported output.weight ggml type " + std::to_string(out_type));
      }
      const size_t row_b = static_cast<size_t>(*rb_opt);
      const size_t full_out_bytes = static_cast<size_t>(kActiveVocab) * row_b;
      if (loc.nbytes > 0 && static_cast<uint64_t>(full_out_bytes) > loc.nbytes) {
        throw std::runtime_error("dflash2: output byte span " + std::to_string(full_out_bytes) +
                                 " exceeds verified tensor size " + std::to_string(loc.nbytes));
      }

      constexpr int kMaxTopkVocab = kTopParts * 256 * 32;  // 262,144: exact per-thread register capacity of d2_topk_stage1_f16_kernel
      std::string eff_vocab_txt = compact_vocab_txt;
      if (eff_vocab_txt.empty() && auto_vocab_enable) {
        eff_vocab_txt = resolve_vocab_file_path(
            dflash2_dir, auto_vocab_gguf_dir, kH, kActiveVocab, auto_vocab_prefer_128k);
      }
      resolved_vocab_file = eff_vocab_txt;
      std::vector<int32_t> keep_ids;
      if (!eff_vocab_txt.empty()) {
        keep_ids = load_compact_vocab_ids(eff_vocab_txt, kActiveVocab, kMaxTopkVocab);
      }

      const size_t head_n = keep_ids.empty() ? static_cast<size_t>(kActiveVocab) : keep_ids.size();
      if (head_n == 0 || head_n > static_cast<size_t>(kMaxTopkVocab)) {
        throw std::runtime_error("dflash2: head vocabulary size " + std::to_string(head_n) +
                                 " exceeds top-k kernel limit " + std::to_string(kMaxTopkVocab));
      }
      head_f16.N = static_cast<int>(head_n);
      vocab_head = head_f16.N;
      head_f16.K = kH;
      head_f16.use_q8 = false;
      head_f16.use_q4 = false;
      head_f16.owns_mem = true;

      const bool head_aligned = (vocab_head % 16 == 0) && (kH % 128 == 0);
      const bool use_q4_head = q4_head && head_aligned;
      const bool use_q8_head = !use_q4_head && quant_q8 && head_aligned;
      const bool quantizes_head = use_q4_head || use_q8_head;
      const size_t head_elems = static_cast<size_t>(vocab_head) * static_cast<size_t>(kH);
      if (use_q4_head) {
        D2_CK(cudaMalloc(&head_f16.d_q4, head_elems / 2));
        D2_CK(cudaMalloc(&head_f16.d_q4sm, (head_elems / 32) * sizeof(__half2)));
        head_f16.use_q4 = true;
      } else if (use_q8_head) {
        D2_CK(cudaMalloc(&head_f16.d_q8, head_elems));
        D2_CK(cudaMalloc(&head_f16.d_q8s, (head_elems / 32) * sizeof(__half)));
        head_f16.use_q8 = true;
      } else {
        D2_CK(cudaMalloc(&head_f16.d_f16, head_elems * sizeof(__half)));
      }

      if (!keep_ids.empty()) {
        D2_CK(cudaMalloc(&d_vocab_map, static_cast<size_t>(vocab_head) * sizeof(int32_t)));
        D2_CK(cudaMemcpyAsync(d_vocab_map, keep_ids.data(), static_cast<size_t>(vocab_head) * sizeof(int32_t), cudaMemcpyHostToDevice, st));
      }

      const uint8_t* out_src_base = nullptr;
      std::vector<uint8_t> full_b;
      if (loc.mapped_ptr) {
        out_src_base = static_cast<const uint8_t*>(loc.mapped_ptr);
      } else {
        read_loc_bytes(loc, full_out_bytes, "output", full_b);
        out_src_base = full_b.data();
      }

      // Stream output head dequant + Q4/Q8 pack in 4096-row chunks (bit-identical to full-matrix pack,
      // cutting temporary GPU scratch from 430-1557 MB down to ~25-31 MB on all GPUs).
      const int chunk_max = std::min(vocab_head, vx::spec::dflash2::kHeadInitChunkRows);
      DevBufGuard<__half> d_head_chunk;
      if (quantizes_head) {
        D2_CK(cudaMalloc(&d_head_chunk.ptr, static_cast<size_t>(chunk_max) * static_cast<size_t>(kH) * sizeof(__half)));
      }
      DevBufGuard<uint8_t> d_tmp_q;
      std::vector<uint8_t> h_chunk_q;
      std::vector<__half> h_chunk_f16;
      std::vector<float> tmp_f32;
      if (out_type == 14 || out_type == 8) {
        D2_CK(cudaMalloc(&d_tmp_q.ptr, static_cast<size_t>(chunk_max) * row_b));
        if (!keep_ids.empty()) h_chunk_q.resize(static_cast<size_t>(chunk_max) * row_b);
      } else {
        h_chunk_f16.resize(static_cast<size_t>(chunk_max) * static_cast<size_t>(kH));
        tmp_f32.resize(static_cast<size_t>(kH));
      }

      for (int r0 = 0; r0 < vocab_head; r0 += chunk_max) {
        const int rc = std::min(chunk_max, vocab_head - r0);
        __half* const d_chunk_f16 = quantizes_head
            ? d_head_chunk.ptr
            : (head_f16.d_f16 + static_cast<size_t>(r0) * static_cast<size_t>(kH));
        if (out_type == 14 || out_type == 8) {
          const uint8_t* src_chunk = nullptr;
          if (!keep_ids.empty()) {
            for (int i = 0; i < rc; ++i) {
              const size_t src_row = static_cast<size_t>(keep_ids[static_cast<size_t>(r0 + i)]);
              std::memcpy(h_chunk_q.data() + static_cast<size_t>(i) * row_b,
                          out_src_base + src_row * row_b, row_b);
            }
            src_chunk = h_chunk_q.data();
          } else {
            src_chunk = out_src_base + static_cast<size_t>(r0) * row_b;
          }
          D2_CK(cudaMemcpyAsync(d_tmp_q.ptr, src_chunk, static_cast<size_t>(rc) * row_b, cudaMemcpyHostToDevice, st));
          if (out_type == 8) {
            d2_dequant_q8_0_to_f16_kernel<<<dim3(rc, kH / 32), 32, 0, st>>>(
                d_tmp_q.ptr, rc, kH, static_cast<int>(row_b), d_chunk_f16);
          } else {
            d2_dequant_q6k_to_f16_kernel<<<dim3(rc, kH / 256), 32, 0, st>>>(
                d_tmp_q.ptr, rc, kH, d_chunk_f16);
          }
        } else {
          for (int i = 0; i < rc; ++i) {
            const size_t src_row = keep_ids.empty()
                ? static_cast<size_t>(r0 + i)
                : static_cast<size_t>(keep_ids[static_cast<size_t>(r0 + i)]);
            vx::quant::dequant_row(uout, out_src_base + src_row * row_b, tmp_f32.data(), kH);
            __half* dst = h_chunk_f16.data() + static_cast<size_t>(i) * static_cast<size_t>(kH);
            for (int c = 0; c < kH; ++c) dst[c] = f32_to_fp16_host(tmp_f32[static_cast<size_t>(c)]);
          }
          D2_CK(cudaMemcpyAsync(d_chunk_f16, h_chunk_f16.data(),
                                static_cast<size_t>(rc) * static_cast<size_t>(kH) * sizeof(__half),
                                cudaMemcpyHostToDevice, st));
        }
        if (use_q4_head) {
          if (cc_major >= 8) {
            d2_pack_f16_to_q4_mma64_kernel<<<dim3(rc / 8, kH / 64), 256, 0, st>>>(
                d_chunk_f16, rc, kH,
                head_f16.d_q4 + (static_cast<size_t>(r0) * static_cast<size_t>(kH)) / 2,
                head_f16.d_q4sm + (static_cast<size_t>(r0) * static_cast<size_t>(kH)) / 32);
          } else {
            d2_pack_f16_to_q4_tile_kernel<<<dim3(rc / 16, kH / 32), 512, 0, st>>>(
                d_chunk_f16, rc, kH,
                head_f16.d_q4 + (static_cast<size_t>(r0) * static_cast<size_t>(kH)) / 2,
                head_f16.d_q4sm + (static_cast<size_t>(r0) * static_cast<size_t>(kH)) / 32);
          }
        } else if (use_q8_head) {
          d2_pack_f16_to_q8_mma64_kernel<<<dim3(rc / 8, kH / 64), 256, 0, st>>>(
              d_chunk_f16, rc, kH,
              reinterpret_cast<uint8_t*>(head_f16.d_q8) + static_cast<size_t>(r0) * static_cast<size_t>(kH),
              reinterpret_cast<__half2*>(head_f16.d_q8s) + (static_cast<size_t>(r0) * static_cast<size_t>(kH)) / 64);
        }
        D2_CK(cudaGetLastError());
        D2_CK(cudaStreamSynchronize(st));
      }
    }

    kv_slots = 1;
    if (max_kv_slots > 1) {
      size_t free_b = 0, tot_b = 0;
      const bool got_mem = (cudaMemGetInfo(&free_b, &tot_b) == cudaSuccess);
      if (!got_mem) (void)cudaGetLastError();
      std::optional<uint64_t> measured_free;
      if (got_mem) {
        uint64_t fb = static_cast<uint64_t>(free_b);
        if (eff_vram_b > 0 && tot_b > 0 && eff_vram_b < tot_b) {
          const uint64_t used_b = (tot_b > free_b) ? static_cast<uint64_t>(tot_b - free_b) : 0ULL;
          fb = (eff_vram_b > used_b) ? (eff_vram_b - used_b) : 0ULL;
        }
        measured_free = fb;
      }
      const size_t per_slot_kv = static_cast<size_t>(kv_bytes_per_slot(kLayers, kKVHeads, kHeadDim, max_ctx, kWindow));
      kv_slots = effective_kv_slots(max_kv_slots, static_cast<uint64_t>(per_slot_kv), measured_free);
      if (kv_slots < max_kv_slots) {
        std::fprintf(stderr,
                     "dflash2: [WARN] clamped kv_slots %d -> %d (max_ctx=%d, per_slot_kv=%.1f MB, free=%.2f GB, cap=%.2f GB)\n",
                     max_kv_slots, kv_slots, max_ctx, static_cast<double>(per_slot_kv) / 1e6,
                     measured_free ? (static_cast<double>(*measured_free) / 1e9) : -1.0,
                     static_cast<double>(kMaxKvCacheBudgetBytes) / 1e9);
      }
    }
    const bool compact_ws = (want_host_emb || want_host_cb) && (kv_slots <= 1);
    max_batch_rows = compact_ws
        ? max_block
        : std::max({max_block, 64, (kv_slots > 1) ? std::min(kMaxBatchRows, kv_slots * 8) : 64});
    kv_ring_cap = vx::spec::dflash2::kv_ring_capacity(max_ctx, kWindow);
    kv_ring_mask = (kv_ring_cap < max_ctx && (kv_ring_cap & (kv_ring_cap - 1)) == 0) ? (kv_ring_cap - 1) : 0;
    kv_slot_stride = static_cast<size_t>(kv_ring_cap) * kKVDim;
    for (int sl = 0; sl < kMaxBatchReqs; ++sl) {
      slot_ctx_len[sl] = 0;
      slot_kv_written_max[sl] = 0;
    }

    const size_t kv_elems = static_cast<size_t>(kv_slots) * kv_slot_stride;
    for (int l = 0; l < kLayers; ++l) {
      D2_CK(cudaMalloc(&d_k_cache[l], kv_elems * sizeof(__half)));
      D2_CK(cudaMalloc(&d_v_cache[l], kv_elems * sizeof(__half)));
    }
    D2_CK(cudaMalloc(&d_tap_in, static_cast<size_t>(max_ctx_batch) * 5 * kH * sizeof(__half)));
    D2_CK(cudaMalloc(&d_ctx_f32, static_cast<size_t>(max_ctx_batch) * kH * sizeof(float)));
    D2_CK(cudaMalloc(&d_ctx_f16, static_cast<size_t>(max_ctx_batch) * kH * sizeof(__half)));
    D2_CK(cudaMalloc(&d_kv_tmp, static_cast<size_t>(max_ctx_batch) * (2 * kKVDim) * sizeof(float)));
    D2_CK(cudaMalloc(&d_pos_tmp, static_cast<size_t>(max_ctx_batch) * sizeof(int32_t)));
    D2_CK(cudaMallocHost(&h_pos_tmp, static_cast<size_t>(max_ctx_batch) * sizeof(int32_t)));
    D2_CK(cudaMallocHost(&h_pos_ring, static_cast<size_t>(kPosRingSlots) * kPosRingStride * sizeof(int32_t)));
    D2_CK(cudaMalloc(&d_slot_tmp, static_cast<size_t>(max_ctx_batch) * sizeof(int32_t)));
    D2_CK(cudaMallocHost(&h_slot_tmp, static_cast<size_t>(max_ctx_batch) * sizeof(int32_t)));
    D2_CK(cudaMallocHost(&h_slot_ring, static_cast<size_t>(kPosRingSlots) * kPosRingStride * sizeof(int32_t)));
    pos_ring_cursor = 0;
    pos_ring_used = 0;

    D2_CK(cudaMalloc(&d_ctrl, sizeof(D2DraftCtrl)));
    D2_CK(cudaMallocHost(&h_ctrl, sizeof(D2DraftCtrl)));
    D2_CK(cudaMalloc(&d_bctrl, sizeof(D2BatchCtrl)));
    D2_CK(cudaMallocHost(&h_bctrl, sizeof(D2BatchCtrl)));
    const int alloc_rows = compact_ws ? ((max_batch_rows + 7) & ~7) : (max_batch_rows + 16);
    D2_CK(cudaMalloc(&d_blk_toks, static_cast<size_t>(alloc_rows) * sizeof(int32_t)));
    D2_CK(cudaMalloc(&d_hidden, static_cast<size_t>(alloc_rows) * kH * sizeof(float)));
    D2_CK(cudaMalloc(&d_norm_f32, static_cast<size_t>(alloc_rows) * kH * sizeof(float)));
    D2_CK(cudaMalloc(&d_norm_f16, static_cast<size_t>(alloc_rows) * kH * sizeof(__half)));
    D2_CK(cudaMalloc(&d_dyn, static_cast<size_t>(alloc_rows) * kConvProj * sizeof(float)));
    D2_CK(cudaMalloc(&d_conv_f16, static_cast<size_t>(alloc_rows) * kH * sizeof(__half)));
    D2_CK(cudaMalloc(&d_qkv_f16, static_cast<size_t>(alloc_rows) * (kQDim + 2 * kKVDim) * sizeof(__half)));
    D2_CK(cudaMalloc(&d_q_f16, static_cast<size_t>(alloc_rows) * kQDim * sizeof(__half)));
    D2_CK(cudaMalloc(&d_k_f16, static_cast<size_t>(alloc_rows) * kKVDim * sizeof(__half)));
    D2_CK(cudaMalloc(&d_v_f16, static_cast<size_t>(alloc_rows) * kKVDim * sizeof(__half)));
    D2_CK(cudaMalloc(&d_attn_f16, static_cast<size_t>(alloc_rows) * kQDim * sizeof(__half)));
    D2_CK(cudaMalloc(&d_o_f32, static_cast<size_t>(alloc_rows) * kH * sizeof(float)));
    D2_CK(cudaMalloc(&d_gu_f16, static_cast<size_t>(alloc_rows) * (2 * kInter) * sizeof(__half)));
    D2_CK(cudaMalloc(&d_act_f16, static_cast<size_t>(alloc_rows) * kInter * sizeof(__half)));
    D2_CK(cudaMalloc(&d_down_f32, static_cast<size_t>(alloc_rows) * kH * sizeof(float)));
    D2_CK(cudaMalloc(&d_logits, static_cast<size_t>(alloc_rows) * vocab_head * sizeof(__half)));
    D2_CK(cudaMalloc(&d_part_v, static_cast<size_t>(alloc_rows) * kTopParts * kTopK * sizeof(float)));
    D2_CK(cudaMalloc(&d_part_i, static_cast<size_t>(alloc_rows) * kTopParts * kTopK * sizeof(int32_t)));
    D2_CK(cudaMalloc(&d_part_lse, static_cast<size_t>(alloc_rows) * kTopParts * sizeof(float)));
    D2_CK(cudaMalloc(&d_row_mass, static_cast<size_t>(alloc_rows) * sizeof(float)));
    D2_CK(cudaMalloc(&d_top_v, static_cast<size_t>(alloc_rows) * kTopK * sizeof(float)));
    D2_CK(cudaMalloc(&d_top_i, static_cast<size_t>(alloc_rows) * kTopK * sizeof(int32_t)));
    D2_CK(cudaMalloc(&d_hs_f32, static_cast<size_t>(alloc_rows) * kSelRank * sizeof(float)));
    // Size split-K scratch from validated geometry (covers Flash-WMMA GQA for up to kv_slots + fused split-K Q8 dispatches).
    const size_t sk_rows = compact_ws
        ? static_cast<size_t>(std::min(max_block, 16))
        : static_cast<size_t>(std::max(max_block, 64));
    size_t sk_need = compact_ws ? static_cast<size_t>(1500000ULL) : static_cast<size_t>(4ULL * 665600ULL);
    if (!compact_ws && kv_slots > 1) {
      sk_need = std::max<size_t>(sk_need, static_cast<size_t>(kv_slots) * 332800ULL);
    }
    sk_need = std::max<size_t>(sk_need, sk_rows * static_cast<size_t>(kQDim + 2 * kKVDim) * static_cast<size_t>(2));  // qkv_proj (SK=2)
    sk_need = std::max<size_t>(sk_need, sk_rows * static_cast<size_t>(2 * kKVDim) * static_cast<size_t>(4));          // kv_proj  (SK=4)
    sk_need = std::max<size_t>(sk_need, sk_rows * static_cast<size_t>(kConvProj) * static_cast<size_t>(8));           // attn/mlp_kproj (SK=8)
    sk_need = std::max<size_t>(sk_need, sk_rows * static_cast<size_t>(kH) * static_cast<size_t>(8));                  // fc (SK=8), o_proj (SK=4), down_proj (SK=6)
    splitk_buf_cap = std::min<size_t>(sk_need, static_cast<size_t>(32) << 20);  // cap at 128 MiB; larger dispatches fall back cleanly
    D2_CK(cudaMalloc(&d_splitk_buf, splitk_buf_cap * sizeof(float)));
    D2_CK(cudaMalloc(&d_out_toks, static_cast<size_t>(kMaxBatchReqs) * 32 * sizeof(int32_t)));
    D2_CK(cudaMalloc(&d_out_probs, static_cast<size_t>(kMaxBatchReqs) * 32 * sizeof(float)));
    D2_CK(cudaMallocHost(&h_out_toks, static_cast<size_t>(kMaxBatchReqs) * 32 * sizeof(int32_t)));
    D2_CK(cudaMallocHost(&h_out_probs, static_cast<size_t>(kMaxBatchReqs) * 32 * sizeof(float)));
    // Enable 96 KB shared memory carveout on Volta+ so 2 CTAs/SM run concurrently in Flash WMMA GQA!
    m32_dyn_smem_ok = false;
    if (cc_major >= 7) {
      int max_smem_optin = 0;
      int max_smem_block = 0;
      (void)cudaDeviceGetAttribute(&max_smem_optin, cudaDevAttrMaxSharedMemoryPerBlockOptin, dev);
      (void)cudaDeviceGetAttribute(&max_smem_block, cudaDevAttrMaxSharedMemoryPerBlock, dev);
      (void)cudaGetLastError();
      if (max_smem_optin >= 96 * 1024) {
        auto set_carveout = [](const void* fn) {
          (void)cudaFuncSetAttribute(fn, cudaFuncAttributePreferredSharedMemoryCarveout, cudaSharedmemCarveoutMaxShared);
          (void)cudaGetLastError();
        };
        set_carveout(reinterpret_cast<const void*>(d2_gqa_flash_wmma_kernel<10, 32, 8>));
        set_carveout(reinterpret_cast<const void*>(d2_gqa_flash_wmma_kernel<20, 16, 2>));
        set_carveout(reinterpret_cast<const void*>(d2_gqa_flash_wmma_batch_kernel<5, 32, 8>));
        set_carveout(reinterpret_cast<const void*>(d2_gqa_flash_wmma_batch_kernel<10, 16, 2>));
        set_carveout(reinterpret_cast<const void*>(d2_q8_mma64_kernel<8, 512, true, 1, false>));
        set_carveout(reinterpret_cast<const void*>(d2_q8_mma64_kernel<8, 512, false, 1, false>));
        set_carveout(reinterpret_cast<const void*>(d2_q8_mma64_swiglu_kernel<256, false>));
        set_carveout(reinterpret_cast<const void*>(d2_q8_mma64_swiglu_kernel<256, true>));
        set_carveout(reinterpret_cast<const void*>(d2_q8_mma64_kernel<8, 512, true, 1, true>));
        set_carveout(reinterpret_cast<const void*>(d2_q8_mma64_kernel<8, 512, false, 1, true>));
        set_carveout(reinterpret_cast<const void*>(d2_q8_mma64_kernel<8, 256, true, 1, false>));
        set_carveout(reinterpret_cast<const void*>(d2_q8_mma64_kernel<8, 256, false, 1, false>));
        set_carveout(reinterpret_cast<const void*>(d2_q8_mma64_kernel<8, 256, true, 1, true>));
        set_carveout(reinterpret_cast<const void*>(d2_q8_mma64_kernel<8, 256, false, 1, true>));
        set_carveout(reinterpret_cast<const void*>(d2_q8_mma64_kernel<4, 256, true, 1, false>));
        set_carveout(reinterpret_cast<const void*>(d2_q8_mma64_kernel<4, 256, false, 1, false>));
        set_carveout(reinterpret_cast<const void*>(d2_q8_mma64_kernel<4, 256, false, 2, false>));
        set_carveout(reinterpret_cast<const void*>(d2_q8_mma64_kernel<4, 256, false, 4, false>));
        set_carveout(reinterpret_cast<const void*>(d2_q8_mma64_kernel<4, 256, false, 6, false>));
        set_carveout(reinterpret_cast<const void*>(d2_q8_mma64_kernel<4, 256, false, 8, false>));
        set_carveout(reinterpret_cast<const void*>(d2_q8_mma64_kernel<4, 320, false, 8, false>));
        set_carveout(reinterpret_cast<const void*>(d2_q8_mma64_kernel<4, 256, false, 2, true>));
        set_carveout(reinterpret_cast<const void*>(d2_q8_mma64_kernel<4, 256, false, 4, true>));
        set_carveout(reinterpret_cast<const void*>(d2_q8_mma64_kernel<4, 256, false, 6, true>));
        set_carveout(reinterpret_cast<const void*>(d2_q8_mma64_kernel<4, 320, false, 8, true>));
        set_carveout(reinterpret_cast<const void*>(d2_q8_mma64_swiglu_m32_kernel<256>));
        set_carveout(reinterpret_cast<const void*>(d2_q8_mma64_m32_kernel<8, 512, true, 1, 2, true>));
        set_carveout(reinterpret_cast<const void*>(d2_q8_mma64_m32_kernel<8, 512, false, 1, 2, true>));
        set_carveout(reinterpret_cast<const void*>(d2_q8_mma64_m32_kernel<8, 256, true, 1, 3, false>));
        set_carveout(reinterpret_cast<const void*>(d2_q8_mma64_m32_kernel<8, 256, false, 1, 3, false>));
        set_carveout(reinterpret_cast<const void*>(d2_q8_mma64_m32_kernel<4, 256, true, 1, 5, false>));
        set_carveout(reinterpret_cast<const void*>(d2_q8_mma64_m32_kernel<4, 256, false, 1, 5, false>));
        set_carveout(reinterpret_cast<const void*>(d2_q8_mma64_m32_kernel<4, 256, false, 2, 5, false>));
        set_carveout(reinterpret_cast<const void*>(d2_q8_mma64_m32_kernel<4, 256, false, 4, 5, false>));
        set_carveout(reinterpret_cast<const void*>(d2_q8_mma64_m32_kernel<4, 256, false, 6, 5, false>));
        set_carveout(reinterpret_cast<const void*>(d2_q8_mma64_m32_kernel<4, 256, false, 8, 5, false>));
        if (cc_major >= 8) {
          set_carveout(reinterpret_cast<const void*>(d2_q4_mma64_kernel<8, 512, true, 1, false>));
          set_carveout(reinterpret_cast<const void*>(d2_q4_mma64_kernel<8, 512, false, 1, false>));
          set_carveout(reinterpret_cast<const void*>(d2_q4_mma64_swiglu_kernel<256, false>));
          set_carveout(reinterpret_cast<const void*>(d2_q4_mma64_swiglu_kernel<256, true>));
          set_carveout(reinterpret_cast<const void*>(d2_q4_mma64_kernel<8, 512, true, 1, true>));
          set_carveout(reinterpret_cast<const void*>(d2_q4_mma64_kernel<8, 512, false, 1, true>));
          set_carveout(reinterpret_cast<const void*>(d2_q4_mma64_kernel<8, 256, true, 1, false>));
          set_carveout(reinterpret_cast<const void*>(d2_q4_mma64_kernel<8, 256, false, 1, false>));
          set_carveout(reinterpret_cast<const void*>(d2_q4_mma64_kernel<8, 256, true, 1, true>));
          set_carveout(reinterpret_cast<const void*>(d2_q4_mma64_kernel<8, 256, false, 1, true>));
          set_carveout(reinterpret_cast<const void*>(d2_q4_mma64_kernel<4, 256, true, 1, false>));
          set_carveout(reinterpret_cast<const void*>(d2_q4_mma64_kernel<4, 256, false, 1, false>));
          set_carveout(reinterpret_cast<const void*>(d2_q4_mma64_kernel<4, 256, false, 2, false>));
          set_carveout(reinterpret_cast<const void*>(d2_q4_mma64_kernel<4, 256, false, 4, false>));
          set_carveout(reinterpret_cast<const void*>(d2_q4_mma64_kernel<4, 256, false, 6, false>));
          set_carveout(reinterpret_cast<const void*>(d2_q4_mma64_kernel<4, 256, false, 8, false>));
          set_carveout(reinterpret_cast<const void*>(d2_q4_mma64_kernel<4, 320, false, 8, false>));
          set_carveout(reinterpret_cast<const void*>(d2_q4_mma64_kernel<4, 256, false, 2, true>));
          set_carveout(reinterpret_cast<const void*>(d2_q4_mma64_kernel<4, 256, false, 4, true>));
          set_carveout(reinterpret_cast<const void*>(d2_q4_mma64_kernel<4, 256, false, 6, true>));
          set_carveout(reinterpret_cast<const void*>(d2_q4_mma64_kernel<4, 256, false, 8, true>));
          set_carveout(reinterpret_cast<const void*>(d2_q4_mma64_kernel<4, 320, false, 8, true>));
          set_carveout(reinterpret_cast<const void*>(d2_q4_mma64_swiglu_m32_kernel<256>));
          set_carveout(reinterpret_cast<const void*>(d2_q4_mma64_m32_kernel<8, 512, true, 1, 2, true>));
          set_carveout(reinterpret_cast<const void*>(d2_q4_mma64_m32_kernel<8, 512, false, 1, 2, true>));
          set_carveout(reinterpret_cast<const void*>(d2_q4_mma64_m32_kernel<8, 256, true, 1, 3, false>));
          set_carveout(reinterpret_cast<const void*>(d2_q4_mma64_m32_kernel<8, 256, false, 1, 3, false>));
          set_carveout(reinterpret_cast<const void*>(d2_q4_mma64_m32_kernel<4, 256, true, 1, 5, false>));
          set_carveout(reinterpret_cast<const void*>(d2_q4_mma64_m32_kernel<4, 256, false, 1, 5, false>));
          set_carveout(reinterpret_cast<const void*>(d2_q4_mma64_m32_kernel<4, 256, false, 2, 5, false>));
          set_carveout(reinterpret_cast<const void*>(d2_q4_mma64_m32_kernel<4, 256, false, 4, 5, false>));
          set_carveout(reinterpret_cast<const void*>(d2_q4_mma64_m32_kernel<4, 256, false, 6, 5, false>));
          set_carveout(reinterpret_cast<const void*>(d2_q4_mma64_m32_kernel<4, 256, false, 8, 5, false>));
        }
      }
      constexpr int kM32DynSmemBytes = 32 * 528 * static_cast<int>(sizeof(__half));
      if (std::max(max_smem_optin, max_smem_block) >= kM32DynSmemBytes) {
        const cudaError_t e1 = cudaFuncSetAttribute(
            d2_q8_mma64_m32_kernel<8, 512, true, 1, 2, true>,
            cudaFuncAttributeMaxDynamicSharedMemorySize, kM32DynSmemBytes);
        const cudaError_t e2 = cudaFuncSetAttribute(
            d2_q8_mma64_m32_kernel<8, 512, false, 1, 2, true>,
            cudaFuncAttributeMaxDynamicSharedMemorySize, kM32DynSmemBytes);
        cudaError_t e3 = cudaSuccess, e4 = cudaSuccess;
        if (cc_major >= 8) {
          e3 = cudaFuncSetAttribute(
              d2_q4_mma64_m32_kernel<8, 512, true, 1, 2, true>,
              cudaFuncAttributeMaxDynamicSharedMemorySize, kM32DynSmemBytes);
          e4 = cudaFuncSetAttribute(
              d2_q4_mma64_m32_kernel<8, 512, false, 1, 2, true>,
              cudaFuncAttributeMaxDynamicSharedMemorySize, kM32DynSmemBytes);
        }
        if (e1 == cudaSuccess && e2 == cudaSuccess && e3 == cudaSuccess && e4 == cudaSuccess) {
          m32_dyn_smem_ok = true;
        } else {
          (void)cudaGetLastError();
        }
      }
    }
    D2_CK(cudaDeviceSynchronize());
    // Pre-capture single-pass batched lookahead CUDA graphs (nb = 2..4, B = 16) at init so 0ms capture happens during decode!
    if (!is_dmtp && max_block >= 16 && max_batch_rows >= 64) {
      for (int nb = 2; nb <= 4; ++nb) {
        const int B = 16, M_per = 15, R_tot = nb * 16, M_tot = nb * 15;
        const int gkey = (1 << 20) | (nb << 10) | (B << 5) | M_per;
        cudaGraph_t g = nullptr;
        cudaGraphExec_t ge = nullptr;
        D2_CK(cudaStreamBeginCapture(st, cudaStreamCaptureModeRelaxed));
        enqueue_batch_standalone_body(nb, B, R_tot, M_per, M_tot);
        D2_CK(cudaStreamEndCapture(st, &g));
        D2_CK(cudaGraphInstantiate(&ge, g, nullptr, nullptr, 0));
        cudaGraphDestroy(g);
        batch_graph_exec[gkey] = ge;
      }
      pos_ring_used = 0;
    }
    } catch (...) {
      destroy();
      throw;
    }
  }

  bool splitk_fits(int rows, int cols, int sk, size_t max_cap = 0) const {
    if (rows <= 0 || cols <= 0 || sk <= 0) return false;
    const size_t cap = (max_cap > 0) ? std::min(splitk_buf_cap, max_cap) : splitk_buf_cap;
    const size_t tot = static_cast<size_t>(rows) * static_cast<size_t>(cols);
    return tot <= static_cast<size_t>(std::numeric_limits<int>::max() - 255) &&
           tot <= cap / static_cast<size_t>(sk);
  }

  bool can_mma64(const D2Mat& W) const {
    return W.use_q8 || (W.use_q4 && cc_major >= 8);
  }

  template <int WARPS, int K_CHUNK, bool OUT_F16, int SPLIT_K>
  void launch_q8_mma64(const uint8_t* wq, const __half2* ws, int N, int K,
                       const __half* X, int M, float* y_f32, __half* y_f16) {
    const int NT8 = N >> 3;
    const int nx = (NT8 + WARPS - 1) / WARPS;
    if (M <= 8) {
      d2_q8_mma64_kernel<WARPS, K_CHUNK, OUT_F16, SPLIT_K, true><<<dim3(nx, 1, SPLIT_K), WARPS * 32, 0, st>>>(
          wq, ws, N, K, X, M, y_f32, y_f16);
    } else if (M <= 16) {
      d2_q8_mma64_kernel<WARPS, K_CHUNK, OUT_F16, SPLIT_K, false><<<dim3(nx, 1, SPLIT_K), WARPS * 32, 0, st>>>(
          wq, ws, N, K, X, M, y_f32, y_f16);
    } else if (cc_major >= 7) {
      const int m_blocks = (M + 31) >> 5;
      if constexpr (WARPS == 8 && K_CHUNK == 512 && SPLIT_K == 1) {
        if (m32_dyn_smem_ok) {
          d2_q8_mma64_m32_kernel<8, 512, OUT_F16, 1, 2, true><<<dim3(nx, m_blocks, 1), 256, 32 * 528 * sizeof(__half), st>>>(
              wq, ws, N, K, X, M, y_f32, y_f16);
        } else {
          d2_q8_mma64_m32_kernel<8, 256, OUT_F16, 1, 3, false><<<dim3(nx, m_blocks, 1), 256, 0, st>>>(
              wq, ws, N, K, X, M, y_f32, y_f16);
        }
      } else {
        constexpr int KC32 = (K_CHUNK > 256) ? 256 : K_CHUNK;
        constexpr int MB32 = (WARPS == 8) ? 3 : 5;
        d2_q8_mma64_m32_kernel<WARPS, KC32, OUT_F16, SPLIT_K, MB32, false><<<dim3(nx, m_blocks, SPLIT_K), WARPS * 32, 0, st>>>(
            wq, ws, N, K, X, M, y_f32, y_f16);
      }
    } else {
      const int m_blocks = (M + 15) >> 4;
      d2_q8_mma64_kernel<WARPS, K_CHUNK, OUT_F16, SPLIT_K, false><<<dim3(nx, m_blocks, SPLIT_K), WARPS * 32, 0, st>>>(
          wq, ws, N, K, X, M, y_f32, y_f16);
    }
  }

  template <int WARPS, int K_CHUNK, bool OUT_F16, int SPLIT_K>
  void launch_q4_mma64(const uint8_t* wq, const __half2* wsm, int N, int K,
                       const __half* X, int M, float* y_f32, __half* y_f16) {
    const int NT8 = N >> 3;
    const int nx = (NT8 + WARPS - 1) / WARPS;
    if (M <= 8) {
      d2_q4_mma64_kernel<WARPS, K_CHUNK, OUT_F16, SPLIT_K, true><<<dim3(nx, 1, SPLIT_K), WARPS * 32, 0, st>>>(
          wq, wsm, N, K, X, M, y_f32, y_f16);
    } else if (M <= 16) {
      d2_q4_mma64_kernel<WARPS, K_CHUNK, OUT_F16, SPLIT_K, false><<<dim3(nx, 1, SPLIT_K), WARPS * 32, 0, st>>>(
          wq, wsm, N, K, X, M, y_f32, y_f16);
    } else {
      const int m_blocks = (M + 31) >> 5;
      if constexpr (WARPS == 8 && K_CHUNK == 512 && SPLIT_K == 1) {
        if (m32_dyn_smem_ok) {
          d2_q4_mma64_m32_kernel<8, 512, OUT_F16, 1, 2, true><<<dim3(nx, m_blocks, 1), 256, 32 * 528 * sizeof(__half), st>>>(
              wq, wsm, N, K, X, M, y_f32, y_f16);
        } else {
          d2_q4_mma64_m32_kernel<8, 256, OUT_F16, 1, 3, false><<<dim3(nx, m_blocks, 1), 256, 0, st>>>(
              wq, wsm, N, K, X, M, y_f32, y_f16);
        }
      } else {
        constexpr int KC32 = (K_CHUNK > 256) ? 256 : K_CHUNK;
        constexpr int MB32 = (WARPS == 8) ? 3 : 5;
        d2_q4_mma64_m32_kernel<WARPS, KC32, OUT_F16, SPLIT_K, MB32, false><<<dim3(nx, m_blocks, SPLIT_K), WARPS * 32, 0, st>>>(
            wq, wsm, N, K, X, M, y_f32, y_f16);
      }
    }
  }

  template <int WARPS, int K_CHUNK, bool OUT_F16, int SPLIT_K>
  void launch_mat_mma64(const D2Mat& W, const __half* X, int M, float* y_f32, __half* y_f16) {
    if (W.use_q4 && cc_major >= 8) {
      launch_q4_mma64<WARPS, K_CHUNK, OUT_F16, SPLIT_K>(W.d_q4, W.d_q4sm, W.N, W.K, X, M, y_f32, y_f16);
    } else {
      launch_q8_mma64<WARPS, K_CHUNK, OUT_F16, SPLIT_K>(
          reinterpret_cast<const uint8_t*>(W.d_q8), reinterpret_cast<const __half2*>(W.d_q8s),
          W.N, W.K, X, M, y_f32, y_f16);
    }
  }

  void launch_swiglu_mma64(const D2Mat& W, const __half* X, int M, __half* act_out) {
    const int nx = ((kInter >> 3) + 3) / 4;
    if (W.use_q4 && cc_major >= 8) {
      if (M <= 8) {
        d2_q4_mma64_swiglu_kernel<256, true><<<dim3(nx, 1, 1), 256, 0, st>>>(
            W.d_q4, W.d_q4sm, kInter, W.K, X, M, act_out);
      } else if (M <= 16) {
        d2_q4_mma64_swiglu_kernel<256, false><<<dim3(nx, 1, 1), 256, 0, st>>>(
            W.d_q4, W.d_q4sm, kInter, W.K, X, M, act_out);
      } else {
        const int mb = (M + 31) >> 5;
        d2_q4_mma64_swiglu_m32_kernel<256><<<dim3(nx, mb, 1), 256, 0, st>>>(
            W.d_q4, W.d_q4sm, kInter, W.K, X, M, act_out);
      }
      return;
    }
    const auto* wq = reinterpret_cast<const uint8_t*>(W.d_q8);
    const auto* ws = reinterpret_cast<const __half2*>(W.d_q8s);
    if (M <= 8) {
      d2_q8_mma64_swiglu_kernel<256, true><<<dim3(nx, 1, 1), 256, 0, st>>>(wq, ws, kInter, W.K, X, M, act_out);
    } else if (M <= 16) {
      d2_q8_mma64_swiglu_kernel<256, false><<<dim3(nx, 1, 1), 256, 0, st>>>(wq, ws, kInter, W.K, X, M, act_out);
    } else if (cc_major >= 7) {
      const int mb = (M + 31) >> 5;
      d2_q8_mma64_swiglu_m32_kernel<256><<<dim3(nx, mb, 1), 256, 0, st>>>(wq, ws, kInter, W.K, X, M, act_out);
    } else {
      const int mb = (M + 15) >> 4;
      d2_q8_mma64_swiglu_kernel<256, false><<<dim3(nx, mb, 1), 256, 0, st>>>(wq, ws, kInter, W.K, X, M, act_out);
    }
  }

  template <bool OUT_F16>
  void launch_q8_wmma(const D2Mat& W, const __half* X, int M, float* y_f32, __half* y_f16) {
    const uint8_t* wq = reinterpret_cast<const uint8_t*>(W.d_q8);
    const __half2* ws = reinterpret_cast<const __half2*>(W.d_q8s);
    const int total = M * W.N;
    if (W.N >= 32768) {
      // LM-head (N=65536, K=2560): direct-reg mma.m8n8k4 W=8 KC=512 SK=1 (HALF_M for M<=8)
      launch_q8_mma64<8, 512, OUT_F16, 1>(wq, ws, W.N, W.K, X, M, y_f32, y_f16);
    } else if (W.N >= 15360) {
      // gate_up (N=15360, K=2560): direct-reg mma.m8n8k4 W=8 KC=256 SK=1 (HALF_M for M<=8)
      launch_q8_mma64<8, 256, OUT_F16, 1>(wq, ws, W.N, W.K, X, M, y_f32, y_f16);
    } else if (W.N >= 4096) {
      // qkv_proj (N=6144, K=2560): W=4 KC=256 SK=2
      if (M <= 64 && (W.K % 128 == 0) && splitk_fits(M, W.N, 2)) {
        launch_q8_mma64<4, 256, false, 2>(wq, ws, W.N, W.K, X, M, d_splitk_buf, nullptr);
        d2_splitk_reduce_kernel<OUT_F16><<<(total + 255) / 256, 256, 0, st>>>(d_splitk_buf, 2, total, y_f32, y_f16);
      } else {
        launch_q8_mma64<8, 256, OUT_F16, 1>(wq, ws, W.N, W.K, X, M, y_f32, y_f16);
      }
    } else if (M <= 64 && W.N >= 2048 && (W.K % 384 == 0) && splitk_fits(M, W.N, 6)) {
      // down_proj (N=2560, K=7680): W=4 KC=256 SK=6
      launch_q8_mma64<4, 256, false, 6>(wq, ws, W.N, W.K, X, M, d_splitk_buf, nullptr);
      d2_splitk_reduce_kernel<OUT_F16><<<(total + 255) / 256, 256, 0, st>>>(d_splitk_buf, 6, total, y_f32, y_f16);
    } else if (M <= 64 && W.N >= 2048 && (W.K % 256 == 0) && splitk_fits(M, W.N, 4)) {
      // o_proj / fc / kv_proj: W=4 KC=256 SK=4
      launch_q8_mma64<4, 256, false, 4>(wq, ws, W.N, W.K, X, M, d_splitk_buf, nullptr);
      d2_splitk_reduce_kernel<OUT_F16><<<(total + 255) / 256, 256, 0, st>>>(d_splitk_buf, 4, total, y_f32, y_f16);
    } else if (M <= 64 && W.N < 2048 && (W.K % 512 == 0) && splitk_fits(M, W.N, 8)) {
      // attn_kproj / mlp_kproj (N=640, K=2560): W=4 KC=320 SK=8
      launch_q8_mma64<4, 320, false, 8>(wq, ws, W.N, W.K, X, M, d_splitk_buf, nullptr);
      d2_splitk_reduce_kernel<OUT_F16><<<(total + 255) / 256, 256, 0, st>>>(d_splitk_buf, 8, total, y_f32, y_f16);
    } else {
      launch_q8_mma64<4, 256, OUT_F16, 1>(wq, ws, W.N, W.K, X, M, y_f32, y_f16);
    }
  }

  template <bool OUT_F16>
  void launch_q4_wmma(const D2Mat& W, const __half* X, int M, float* y_f32, __half* y_f16) {
    const int total = M * W.N;
    if (cc_major >= 8) {
      if (W.N >= 32768) {
        launch_q4_mma64<8, 512, OUT_F16, 1>(W.d_q4, W.d_q4sm, W.N, W.K, X, M, y_f32, y_f16);
      } else if (W.N >= 15360) {
        launch_q4_mma64<8, 256, OUT_F16, 1>(W.d_q4, W.d_q4sm, W.N, W.K, X, M, y_f32, y_f16);
      } else if (W.N >= 4096) {
        if (M <= 64 && (W.K % 128 == 0) && splitk_fits(M, W.N, 2)) {
          launch_q4_mma64<4, 256, false, 2>(W.d_q4, W.d_q4sm, W.N, W.K, X, M, d_splitk_buf, nullptr);
          d2_splitk_reduce_kernel<OUT_F16><<<(total + 255) / 256, 256, 0, st>>>(d_splitk_buf, 2, total, y_f32, y_f16);
        } else {
          launch_q4_mma64<8, 256, OUT_F16, 1>(W.d_q4, W.d_q4sm, W.N, W.K, X, M, y_f32, y_f16);
        }
      } else if (M <= 64 && W.N >= 2048 && (W.K % 384 == 0) && splitk_fits(M, W.N, 6)) {
        launch_q4_mma64<4, 256, false, 6>(W.d_q4, W.d_q4sm, W.N, W.K, X, M, d_splitk_buf, nullptr);
        d2_splitk_reduce_kernel<OUT_F16><<<(total + 255) / 256, 256, 0, st>>>(d_splitk_buf, 6, total, y_f32, y_f16);
      } else if (M <= 64 && W.N >= 2048 && (W.K % 256 == 0) && splitk_fits(M, W.N, 4)) {
        launch_q4_mma64<4, 256, false, 4>(W.d_q4, W.d_q4sm, W.N, W.K, X, M, d_splitk_buf, nullptr);
        d2_splitk_reduce_kernel<OUT_F16><<<(total + 255) / 256, 256, 0, st>>>(d_splitk_buf, 4, total, y_f32, y_f16);
      } else if (M <= 64 && W.N < 2048 && (W.K % 512 == 0) && splitk_fits(M, W.N, 8)) {
        if (W.K % 2048 == 0 && W.K != 2560) {
          launch_q4_mma64<4, 256, false, 8>(W.d_q4, W.d_q4sm, W.N, W.K, X, M, d_splitk_buf, nullptr);
        } else {
          launch_q4_mma64<4, 320, false, 8>(W.d_q4, W.d_q4sm, W.N, W.K, X, M, d_splitk_buf, nullptr);
        }
        d2_splitk_reduce_kernel<OUT_F16><<<(total + 255) / 256, 256, 0, st>>>(d_splitk_buf, 8, total, y_f32, y_f16);
      } else {
        launch_q4_mma64<4, 256, OUT_F16, 1>(W.d_q4, W.d_q4sm, W.N, W.K, X, M, y_f32, y_f16);
      }
      return;
    }
    const int NT = W.N >> 4;
    const int m_blocks = (M + 15) >> 4;
    if (W.N >= 32768) {
      constexpr int WARPS = 4;
      const int nx = (NT + WARPS - 1) / WARPS;
      d2_q4_wmma_kernel<WARPS, OUT_F16, 1><<<dim3(nx, m_blocks, 1), WARPS * 32, 0, st>>>(
          W.d_q4, W.d_q4sm, W.N, W.K, X, M, y_f32, y_f16);
    } else if (W.N >= 15360) {
      if (M <= 16 && (W.K % 256 == 0) && splitk_fits(M, W.N, 2, 1048576ULL)) {
        constexpr int WARPS = 4;
        const int nx = (NT + WARPS - 1) / WARPS;
        d2_q4_wmma_kernel<WARPS, false, 2><<<dim3(nx, m_blocks, 2), WARPS * 32, 0, st>>>(
            W.d_q4, W.d_q4sm, W.N, W.K, X, M, d_splitk_buf, nullptr);
        d2_splitk_reduce_kernel<OUT_F16><<<(total + 255) / 256, 256, 0, st>>>(d_splitk_buf, 2, total, y_f32, y_f16);
      } else {
        constexpr int WARPS = 4;
        const int nx = (NT + WARPS - 1) / WARPS;
        d2_q4_wmma_kernel<WARPS, OUT_F16, 1><<<dim3(nx, m_blocks, 1), WARPS * 32, 0, st>>>(
            W.d_q4, W.d_q4sm, W.N, W.K, X, M, y_f32, y_f16);
      }
    } else if (W.N >= 4096) {
      if (M <= 16 && (W.K % 640 == 0) && splitk_fits(M, W.N, 5, 1048576ULL)) {
        constexpr int WARPS = 4;
        const int nx = (NT + WARPS - 1) / WARPS;
        d2_q4_wmma_kernel<WARPS, false, 5><<<dim3(nx, m_blocks, 5), WARPS * 32, 0, st>>>(
            W.d_q4, W.d_q4sm, W.N, W.K, X, M, d_splitk_buf, nullptr);
        d2_splitk_reduce_kernel<OUT_F16><<<(total + 255) / 256, 256, 0, st>>>(d_splitk_buf, 5, total, y_f32, y_f16);
      } else if (M <= 16 && (W.K % 512 == 0) && splitk_fits(M, W.N, 4, 1048576ULL)) {
        constexpr int WARPS = 4;
        const int nx = (NT + WARPS - 1) / WARPS;
        d2_q4_wmma_kernel<WARPS, false, 4><<<dim3(nx, m_blocks, 4), WARPS * 32, 0, st>>>(
            W.d_q4, W.d_q4sm, W.N, W.K, X, M, d_splitk_buf, nullptr);
        d2_splitk_reduce_kernel<OUT_F16><<<(total + 255) / 256, 256, 0, st>>>(d_splitk_buf, 4, total, y_f32, y_f16);
      } else {
        d2_q4_wmma_k_kernel<8, OUT_F16, 1><<<dim3(NT, m_blocks, 1), 8 * 32, 0, st>>>(
            W.d_q4, W.d_q4sm, W.N, W.K, X, M, y_f32, y_f16);
      }
    } else if (M <= 16 && W.N >= 2048 && (W.K % 1536 == 0) && splitk_fits(M, W.N, 12, 1048576ULL)) {
      constexpr int WARPS = 4;
      const int nx = (NT + WARPS - 1) / WARPS;
      d2_q4_wmma_kernel<WARPS, false, 12><<<dim3(nx, m_blocks, 12), WARPS * 32, 0, st>>>(
          W.d_q4, W.d_q4sm, W.N, W.K, X, M, d_splitk_buf, nullptr);
      d2_splitk_reduce_kernel<OUT_F16><<<(total + 255) / 256, 256, 0, st>>>(d_splitk_buf, 12, total, y_f32, y_f16);
    } else if (M <= 16 && W.N >= 2048 && (W.K % 512 == 0) && splitk_fits(M, W.N, 8, 1048576ULL)) {
      constexpr int WARPS = 4;
      const int nx = (NT + WARPS - 1) / WARPS;
      d2_q4_wmma_kernel<WARPS, false, 8><<<dim3(nx, m_blocks, 8), WARPS * 32, 0, st>>>(
          W.d_q4, W.d_q4sm, W.N, W.K, X, M, d_splitk_buf, nullptr);
      d2_splitk_reduce_kernel<OUT_F16><<<(total + 255) / 256, 256, 0, st>>>(d_splitk_buf, 8, total, y_f32, y_f16);
    } else if (M <= 16 && W.N < 2048 && (W.K % 512 == 0) && splitk_fits(M, W.N, 4, 1048576ULL)) {
      d2_q4_wmma_k_kernel<8, false, 4><<<dim3(NT, m_blocks, 4), 8 * 32, 0, st>>>(
          W.d_q4, W.d_q4sm, W.N, W.K, X, M, d_splitk_buf, nullptr);
      d2_splitk_reduce_kernel<OUT_F16><<<(total + 255) / 256, 256, 0, st>>>(d_splitk_buf, 4, total, y_f32, y_f16);
    } else {
      d2_q4_wmma_k_kernel<8, OUT_F16, 1><<<dim3(NT, m_blocks, 1), 8 * 32, 0, st>>>(
          W.d_q4, W.d_q4sm, W.N, W.K, X, M, y_f32, y_f16);
    }
  }

  void matmul_f32(const D2Mat& W, const __half* X, int M, float* Y) {
    if (W.use_q4 && cc_major >= 7) {
      launch_q4_wmma<false>(W, X, M, Y, nullptr);
      return;
    }
    if (W.use_q8) {
      launch_q8_wmma<false>(W, X, M, Y, nullptr);
      return;
    }
    if (!handle || !cublas.gemm_ex_fn) {
      throw std::runtime_error("dflash2: cuBLAS required for unquantized FP16 matmul (set VX_CUBLAS_LIB)");
    }
    const float alpha = 1.0f, beta = 0.0f;
    const int M_tc = (M <= max_batch_rows) ? ((M + 7) & ~7) : M;
    const int algo = (cc_major >= 7) ? CublasApi::GEMM_DEFAULT_TC : CublasApi::GEMM_DEFAULT;
    int rc = cublas.gemm_ex_fn(handle, CublasApi::OP_T, CublasApi::OP_N,
                               W.N, M_tc, W.K, &alpha,
                               W.d_f16, CublasApi::R_16F, W.K,
                               X, CublasApi::R_16F, W.K,
                               &beta, Y, CublasApi::R_32F, W.N,
                               CublasApi::COMPUTE_32F, algo);
    if (rc != 0) throw std::runtime_error("dflash2: cublasGemmEx failed rc=" + std::to_string(rc));
  }

  void matmul_f16(const D2Mat& W, const __half* X, int M, __half* Y) {
    if (W.use_q4 && cc_major >= 7) {
      launch_q4_wmma<true>(W, X, M, nullptr, Y);
      return;
    }
    if (W.use_q8) {
      launch_q8_wmma<true>(W, X, M, nullptr, Y);
      return;
    }
    if (!handle || !cublas.gemm_ex_fn) {
      throw std::runtime_error("dflash2: cuBLAS required for unquantized FP16 matmul (set VX_CUBLAS_LIB)");
    }
    const float alpha = 1.0f, beta = 0.0f;
    // Pad M up to multiple of 8 (max 16) so Volta sm_70 cuBLAS ALWAYS hits native HMMA.884 Tensor Cores!
    const int M_tc = (M <= max_batch_rows) ? ((M + 7) & ~7) : M;
    const int algo = (cc_major >= 7) ? CublasApi::GEMM_DEFAULT_TC : CublasApi::GEMM_DEFAULT;
    int rc = cublas.gemm_ex_fn(handle, CublasApi::OP_T, CublasApi::OP_N,
                               W.N, M_tc, W.K, &alpha,
                               W.d_f16, CublasApi::R_16F, W.K,
                               X, CublasApi::R_16F, W.K,
                               &beta, Y, CublasApi::R_16F, W.N,
                               CublasApi::COMPUTE_32F, algo);
    if (rc != 0) throw std::runtime_error("dflash2: cublasGemmEx(f16) failed rc=" + std::to_string(rc));
  }

  void reset() {
    ctx_len = 0;
    for (int sl = 0; sl < kMaxBatchReqs; ++sl) {
      slot_ctx_len[sl] = 0;
      slot_kv_written_max[sl] = 0;
    }
  }

  void reset_slot(int slot) {
    if (slot >= 0 && slot < kMaxBatchReqs) {
      slot_ctx_len[slot] = 0;
      slot_kv_written_max[slot] = 0;
    }
    if (slot == 0) ctx_len = 0;
  }

  void enqueue_ingest_body(int chunk, int slot = 0) {
    const size_t kv_off = static_cast<size_t>(slot) * kv_slot_stride;
    if (chunk <= 16 && can_mma64(fc) && (fc.K % 512 == 0) && splitk_fits(chunk, fc.N, 8)) {
      launch_mat_mma64<4, 256, false, 8>(fc, d_tap_in, chunk, d_splitk_buf, nullptr);
      const int tot = chunk * fc.N;
      d2_splitk_reduce_kernel<false><<<(tot + 255) / 256, 256, 0, st>>>(d_splitk_buf, 8, tot, d_ctx_f32, nullptr);
    } else {
      matmul_f32(fc, d_tap_in, chunk, d_ctx_f32);
    }
    d2_rmsnorm_f32_kernel<<<chunk, 256, 0, st>>>(d_ctx_f32, d_hidden_norm, chunk, kH, kEps, nullptr, d_ctx_f16);
    for (int l = 0; l < kLayers; ++l) {
      const auto& L = layers[l];
      __half* kc = d_k_cache[l] + kv_off;
      __half* vc = d_v_cache[l] + kv_off;
      if (chunk <= 16 && can_mma64(L.kv_proj) && (L.kv_proj.K % 256 == 0) &&
          splitk_fits(chunk, L.kv_proj.N, 4)) {
        launch_mat_mma64<4, 256, false, 4>(L.kv_proj, d_ctx_f16, chunk, d_splitk_buf, nullptr);
        d2_splitk_kv_ingest_kernel<<<dim3(2 * kKVHeads, chunk), 128, 0, st>>>(
            d_splitk_buf, 4, L.d_k_norm, d_pos_tmp, chunk, kKVHeads, kEps, rope_log2_step, kc, vc, max_ctx, kv_ring_mask);
      } else {
        matmul_f32(L.kv_proj, d_ctx_f16, chunk, d_kv_tmp);
        d2_head_rmsnorm_rope_kernel<<<dim3(kKVHeads, chunk), 128, 0, st>>>(
            d_kv_tmp, 2 * kKVDim, 0, L.d_k_norm, d_pos_tmp, nullptr, 0, chunk, kKVHeads, kEps, kRopeTheta,
            nullptr, kc, max_ctx, kv_ring_mask);
        d2_scatter_v_kernel<<<dim3((kKVDim + 255) / 256, chunk), 256, 0, st>>>(
            d_kv_tmp, 2 * kKVDim, kKVDim, d_pos_tmp, chunk, kKVHeads, vc, max_ctx, kv_ring_mask);
      }
    }
  }

  void launch_ingest_chunk_graphed(int chunk, int slot) {
    if (slot >= 0 && slot < kMaxBatchReqs && chunk >= 1 && chunk <= 16) {
      cudaGraphExec_t& ge = ingest_graph_exec[slot][chunk];
      if (!ge) {
        enqueue_ingest_body(chunk, slot);
        D2_CK(cudaStreamSynchronize(st));
        cudaGraph_t g = nullptr;
        D2_CK(cudaStreamBeginCapture(st, cudaStreamCaptureModeRelaxed));
        try {
          enqueue_ingest_body(chunk, slot);
          D2_CK(cudaStreamEndCapture(st, &g));
          D2_CK(cudaGraphInstantiate(&ge, g, nullptr, nullptr, 0));
          cudaGraphDestroy(g);
          g = nullptr;
        } catch (...) {
          cudaStreamCaptureStatus cs = cudaStreamCaptureStatusNone;
          if (cudaStreamIsCapturing(st, &cs) == cudaSuccess && cs != cudaStreamCaptureStatusNone) {
            cudaGraph_t abandoned = nullptr;
            (void)cudaStreamEndCapture(st, &abandoned);
            if (abandoned) cudaGraphDestroy(abandoned);
          }
          (void)cudaGetLastError();
          if (g) cudaGraphDestroy(g);
          throw;
        }
      } else {
        D2_CK(cudaGraphLaunch(ge, st));
      }
    } else {
      enqueue_ingest_body(chunk, slot);
    }
  }

  void stage_positions_h2d(const int32_t* h_positions, int chunk) {
    if (h_pos_ring && chunk <= kPosRingStride) {
      if (pos_ring_used >= kPosRingSlots) {
        D2_CK(cudaStreamSynchronize(st));
        pos_ring_used = 0;
      }
      int32_t* hp = h_pos_ring + static_cast<size_t>(pos_ring_cursor) * kPosRingStride;
      pos_ring_cursor = (pos_ring_cursor + 1) & (kPosRingSlots - 1);
      ++pos_ring_used;
      std::memcpy(hp, h_positions, static_cast<size_t>(chunk) * sizeof(int32_t));
      D2_CK(cudaMemcpyAsync(d_pos_tmp, hp, static_cast<size_t>(chunk) * sizeof(int32_t), cudaMemcpyHostToDevice, st));
    } else {
      if (pos_ring_used > 0) {
        D2_CK(cudaStreamSynchronize(st));
        pos_ring_used = 0;
      }
      std::memcpy(h_pos_tmp, h_positions, static_cast<size_t>(chunk) * sizeof(int32_t));
      D2_CK(cudaMemcpyAsync(d_pos_tmp, h_pos_tmp, static_cast<size_t>(chunk) * sizeof(int32_t), cudaMemcpyHostToDevice, st));
    }
  }

  void ingest_context_impl(const uint16_t* tap_fp16, cudaMemcpyKind tap_kind,
                           const int32_t* h_positions, int count, int slot = 0) {
    if (count <= 0 || slot < 0 || slot >= kv_slots) return;
    D2_CK(cudaSetDevice(dev));
    int done = 0;
    while (done < count) {
      const int chunk = std::min(count - done, max_ctx_batch);
      D2_CK(cudaMemcpyAsync(d_tap_in, tap_fp16 + static_cast<size_t>(done) * 5 * kH,
                            static_cast<size_t>(chunk) * 5 * kH * sizeof(uint16_t), tap_kind, st));
      stage_positions_h2d(h_positions + done, chunk);
      launch_ingest_chunk_graphed(chunk, slot);
      for (int j = 0; j < chunk; ++j) {
        const int p = h_positions[done + j];
        if (p + 1 > slot_ctx_len[slot]) slot_ctx_len[slot] = p + 1;
        if (p > slot_kv_written_max[slot]) slot_kv_written_max[slot] = p;
      }
      if (slot == 0) ctx_len = slot_ctx_len[0];
      done += chunk;
      if (done < count || chunk > kPosRingStride) {
        // Must wait for async H2D DMA from pinned `h_pos_tmp` before the next chunk/call overwrites it.
        D2_CK(cudaStreamSynchronize(st));
        pos_ring_used = 0;
      }
    }
  }

  void ingest_context_host(const uint16_t* h_tap_fp16, const int32_t* h_positions, int count, int slot = 0) {
    ingest_context_impl(h_tap_fp16, cudaMemcpyHostToDevice, h_positions, count, slot);
  }

  // Co-resident 4+0 zero-PCIe direct-D2D ingest (same GPU HBM2 copy at 817 GB/s!).
  void ingest_context_device(const uint16_t* d_tap_fp16, const int32_t* h_positions, int count, int slot = 0) {
    ingest_context_impl(d_tap_fp16, cudaMemcpyDeviceToDevice, h_positions, count, slot);
  }

  // Same-GPU Zero-Copy context ingest directly from target d_tap_buf (handles non-contiguous rows,
  // 5- or 6-layer tap strides, and optional tap_copy_done_ev right after D2D before 5-layer KV ingest).
  void ingest_context_device(const uint16_t* d_tap_src, const int* rows, int row_layers,
                             const int32_t* h_positions, int count, int slot,
                             cudaStream_t target_st, cudaEvent_t ready_ev,
                             cudaEvent_t tap_copy_done_ev = nullptr) {
    if (count <= 0 || slot < 0 || slot >= kv_slots || !d_tap_src) return;
    D2_CK(cudaSetDevice(dev));
    if (ready_ev && target_st) {
      D2_CK(cudaEventRecord(ready_ev, target_st));
      D2_CK(cudaStreamWaitEvent(st, ready_ev, 0));
    }
    const size_t elems5 = static_cast<size_t>(5) * static_cast<size_t>(kH);
    const size_t row_elems = static_cast<size_t>(row_layers) * static_cast<size_t>(kH);
    const size_t bytes5 = elems5 * sizeof(uint16_t);
    int done = 0;
    while (done < count) {
      const int chunk = std::min(count - done, max_ctx_batch);
      bool contig = (row_layers == 5);
      int r0 = done;
      if (contig && rows != nullptr) {
        r0 = rows[done];
        for (int j = 1; j < chunk; ++j) {
          if (rows[done + j] != r0 + j) { contig = false; break; }
        }
      }
      if (contig) {
        D2_CK(cudaMemcpyAsync(d_tap_in,
                              d_tap_src + static_cast<size_t>(r0) * elems5,
                              static_cast<size_t>(chunk) * bytes5,
                              cudaMemcpyDeviceToDevice, st));
      } else {
        for (int j = 0; j < chunk; ++j) {
          const int r = rows ? rows[done + j] : (done + j);
          D2_CK(cudaMemcpyAsync(reinterpret_cast<uint16_t*>(d_tap_in) + static_cast<size_t>(j) * elems5,
                                d_tap_src + static_cast<size_t>(r) * row_elems,
                                bytes5, cudaMemcpyDeviceToDevice, st));
        }
      }
      // Record right after the ~5 us D2D copy of d_tap_src -> d_tap_in (BEFORE the 5-layer KV projection!)
      // so target_stream can safely reuse d_tap_src while DFlash2 KV ingest runs concurrently.
      if (tap_copy_done_ev && done + chunk >= count) {
        D2_CK(cudaEventRecord(tap_copy_done_ev, st));
      }
      stage_positions_h2d(h_positions + done, chunk);
      launch_ingest_chunk_graphed(chunk, slot);
      for (int j = 0; j < chunk; ++j) {
        const int p = h_positions[done + j];
        if (p + 1 > slot_ctx_len[slot]) slot_ctx_len[slot] = p + 1;
        if (p > slot_kv_written_max[slot]) slot_kv_written_max[slot] = p;
      }
      if (slot == 0) ctx_len = slot_ctx_len[0];
      done += chunk;
      if (done < count || chunk > kPosRingStride) {
        // Must wait for async H2D DMA from pinned `h_pos_tmp` before the next chunk/call overwrites it.
        D2_CK(cudaStreamSynchronize(st));
        pos_ring_used = 0;
      }
    }
  }

  void enqueue_ingest_batch_body(int chunk) {
    if (chunk <= 16 && can_mma64(fc) && (fc.K % 512 == 0) && splitk_fits(chunk, fc.N, 8)) {
      launch_mat_mma64<4, 256, false, 8>(fc, d_tap_in, chunk, d_splitk_buf, nullptr);
      const int tot = chunk * fc.N;
      d2_splitk_reduce_kernel<false><<<(tot + 255) / 256, 256, 0, st>>>(d_splitk_buf, 8, tot, d_ctx_f32, nullptr);
    } else {
      matmul_f32(fc, d_tap_in, chunk, d_ctx_f32);
    }
    d2_rmsnorm_f32_kernel<<<chunk, 256, 0, st>>>(d_ctx_f32, d_hidden_norm, chunk, kH, kEps, nullptr, d_ctx_f16);
    const int64_t slot_stride = static_cast<int64_t>(kv_slot_stride);
    for (int l = 0; l < kLayers; ++l) {
      const auto& L = layers[l];
      __half* kc = d_k_cache[l];
      __half* vc = d_v_cache[l];
      if (chunk <= 16 && can_mma64(L.kv_proj) && (L.kv_proj.K % 256 == 0) &&
          splitk_fits(chunk, L.kv_proj.N, 4)) {
        launch_mat_mma64<4, 256, false, 4>(L.kv_proj, d_ctx_f16, chunk, d_splitk_buf, nullptr);
        d2_splitk_kv_ingest_kernel<<<dim3(2 * kKVHeads, chunk), 128, 0, st>>>(
            d_splitk_buf, 4, L.d_k_norm, d_pos_tmp, chunk, kKVHeads, kEps, rope_log2_step, kc, vc, max_ctx, kv_ring_mask,
            d_slot_tmp, slot_stride);
      } else {
        matmul_f32(L.kv_proj, d_ctx_f16, chunk, d_kv_tmp);
        d2_head_rmsnorm_rope_kernel<<<dim3(kKVHeads, chunk), 128, 0, st>>>(
            d_kv_tmp, 2 * kKVDim, 0, L.d_k_norm, d_pos_tmp, nullptr, 0, chunk, kKVHeads, kEps, kRopeTheta,
            nullptr, kc, max_ctx, kv_ring_mask, d_slot_tmp, slot_stride);
        d2_scatter_v_kernel<<<dim3((kKVDim + 255) / 256, chunk), 256, 0, st>>>(
            d_kv_tmp, 2 * kKVDim, kKVDim, d_pos_tmp, chunk, kKVHeads, vc, max_ctx, kv_ring_mask, d_slot_tmp, slot_stride);
      }
    }
  }

  void stage_positions_and_slots_h2d(const int32_t* h_positions, const int32_t* h_slots, int chunk) {
    if (h_pos_ring && h_slot_ring && chunk <= kPosRingStride) {
      if (pos_ring_used >= kPosRingSlots) {
        D2_CK(cudaStreamSynchronize(st));
        pos_ring_used = 0;
      }
      const size_t roff = static_cast<size_t>(pos_ring_cursor) * kPosRingStride;
      int32_t* hp = h_pos_ring + roff;
      int32_t* hs = h_slot_ring + roff;
      pos_ring_cursor = (pos_ring_cursor + 1) & (kPosRingSlots - 1);
      ++pos_ring_used;
      std::memcpy(hp, h_positions, static_cast<size_t>(chunk) * sizeof(int32_t));
      std::memcpy(hs, h_slots, static_cast<size_t>(chunk) * sizeof(int32_t));
      D2_CK(cudaMemcpyAsync(d_pos_tmp, hp, static_cast<size_t>(chunk) * sizeof(int32_t), cudaMemcpyHostToDevice, st));
      D2_CK(cudaMemcpyAsync(d_slot_tmp, hs, static_cast<size_t>(chunk) * sizeof(int32_t), cudaMemcpyHostToDevice, st));
    } else {
      if (pos_ring_used > 0) {
        D2_CK(cudaStreamSynchronize(st));
        pos_ring_used = 0;
      }
      std::memcpy(h_pos_tmp, h_positions, static_cast<size_t>(chunk) * sizeof(int32_t));
      std::memcpy(h_slot_tmp, h_slots, static_cast<size_t>(chunk) * sizeof(int32_t));
      D2_CK(cudaMemcpyAsync(d_pos_tmp, h_pos_tmp, static_cast<size_t>(chunk) * sizeof(int32_t), cudaMemcpyHostToDevice, st));
      D2_CK(cudaMemcpyAsync(d_slot_tmp, h_slot_tmp, static_cast<size_t>(chunk) * sizeof(int32_t), cudaMemcpyHostToDevice, st));
    }
  }

  // Batched multi-slot same-GPU Zero-Copy context ingest: coalesces N concurrent requests into ONE
  // fc + rmsnorm + 5-layer kv_proj pass instead of N serial per-request weight sweeps!
  void ingest_context_batch_device(const uint16_t* d_tap_src, const int* rows, int row_layers,
                                   const int32_t* h_positions, const int32_t* h_slots, int total_count,
                                   cudaStream_t target_st, cudaEvent_t ready_ev,
                                   cudaEvent_t tap_copy_done_ev = nullptr) {
    if (total_count <= 0 || !d_tap_src || !h_positions || !h_slots) return;
    D2_CK(cudaSetDevice(dev));
    if (ready_ev && target_st) {
      D2_CK(cudaEventRecord(ready_ev, target_st));
      D2_CK(cudaStreamWaitEvent(st, ready_ev, 0));
    }
    const size_t elems5 = static_cast<size_t>(5) * static_cast<size_t>(kH);
    const size_t row_elems = static_cast<size_t>(row_layers) * static_cast<size_t>(kH);
    const size_t bytes5 = elems5 * sizeof(uint16_t);
    int done = 0;
    while (done < total_count) {
      const int chunk = std::min(total_count - done, max_ctx_batch);
      // Coalesce contiguous runs of target rows into minimal D2D memcpy calls.
      int j = 0;
      while (j < chunk) {
        const int r0 = rows ? rows[done + j] : (done + j);
        int run = 1;
        if (row_layers == 5) {
          while (j + run < chunk) {
            const int rnext = rows ? rows[done + j + run] : (done + j + run);
            if (rnext != r0 + run) break;
            ++run;
          }
        }
        D2_CK(cudaMemcpyAsync(reinterpret_cast<uint16_t*>(d_tap_in) + static_cast<size_t>(j) * elems5,
                              d_tap_src + static_cast<size_t>(r0) * row_elems,
                              static_cast<size_t>(run) * bytes5,
                              cudaMemcpyDeviceToDevice, st));
        j += run;
      }
      if (tap_copy_done_ev && done + chunk >= total_count) {
        D2_CK(cudaEventRecord(tap_copy_done_ev, st));
      }
      stage_positions_and_slots_h2d(h_positions + done, h_slots + done, chunk);
      enqueue_ingest_batch_body(chunk);
      for (int k = 0; k < chunk; ++k) {
        const int sl = h_slots[done + k];
        const int p = h_positions[done + k];
        if (sl >= 0 && sl < kv_slots && sl < kMaxBatchReqs) {
          if (p + 1 > slot_ctx_len[sl]) slot_ctx_len[sl] = p + 1;
          if (p > slot_kv_written_max[sl]) slot_kv_written_max[sl] = p;
          if (sl == 0) ctx_len = slot_ctx_len[0];
        }
      }
      done += chunk;
      if (done < total_count || chunk > kPosRingStride) {
        D2_CK(cudaStreamSynchronize(st));
        pos_ring_used = 0;
      }
    }
  }

  void enqueue_draft_body(int B, bool use_selector) {
    // DMTP runs all B query rows [A, T1*, MASK...] through the 5 draft layers, then scores rows 1..B-2
    // (M = B - 2: for B=8, rows 1..6 predict T2..T7 conditioned on Native MTP T1 -> 7 total drafts = R=8 verify).
    const int M = is_dmtp ? std::max(0, B - 2) : (B - 1);
    const int qkv_stride = kQDim + 2 * kKVDim;
    d2_set_blk_tokens_kernel<<<1, 32, 0, st>>>(d_ctrl, B, kMaskTok, d_blk_toks);
    if (emb_ggml_type == 8) {
      d2_embed_q8_0_kernel<<<dim3(kH / 32, B), 32, 0, st>>>(d_emb_raw, emb_row_bytes, d_blk_toks, B, kH, kEmbdRows, d_hidden);
    } else {
      d2_embed_iq4xs_kernel<<<dim3(kH / 256, B), 8, 0, st>>>(d_emb_raw, emb_row_bytes, d_blk_toks, B, kH, kEmbdRows, d_hidden);
    }
    if (is_dmtp && B >= 2) {
      d2_dmtp_t1_norm_concat_kernel<<<2, 256, 0, st>>>(d_hidden + kH, d_mtp_hid, d_t1_norm1, d_t1_norm2, kH, kEps, d_t1_cat);
      if (t1_fc.use_q8 && !t1_fc.use_q4 && (t1_fc.N % 8 == 0) && (t1_fc.K % 64 == 0)) {
        constexpr int WARPS = 4;
        const int grid_x = ((t1_fc.N >> 3) + WARPS - 1) / WARPS;
        d2_q8_gemv_add_kernel<WARPS><<<grid_x, WARPS * 32, 0, st>>>(
            reinterpret_cast<const uint8_t*>(t1_fc.d_q8),
            reinterpret_cast<const __half2*>(t1_fc.d_q8s),
            t1_fc.N, t1_fc.K, d_t1_cat, d_hidden + kH);
      } else {
        matmul_f32(t1_fc, d_t1_cat, 1, d_t1_delta);
        d2_dmtp_t1_add_residual_kernel<<<(kH + 255) / 256, 256, 0, st>>>(d_hidden + kH, d_t1_delta, kH);
      }
    }

    for (int l = 0; l < kLayers; ++l) {
      const auto& L = layers[l];
      d2_rmsnorm_f32_kernel<<<B, 256, 0, st>>>(d_hidden, L.d_in_norm, B, kH, kEps, d_norm_f32, d_norm_f16);
      if (B <= 16 && can_mma64(L.attn_kproj) && (L.attn_kproj.K % 512 == 0) &&
          splitk_fits(B, L.attn_kproj.N, 8)) {
        if (L.attn_kproj.K % 2048 == 0 && L.attn_kproj.K != 2560) {
          launch_mat_mma64<4, 256, false, 8>(L.attn_kproj, d_norm_f16, B, d_splitk_buf, nullptr);
        } else {
          launch_mat_mma64<4, 320, false, 8>(L.attn_kproj, d_norm_f16, B, d_splitk_buf, nullptr);
        }
        d2_splitk_reduce_gdcc0_kernel<<<dim3((kH + 255) / 256, B), 256, 0, st>>>(
            d_splitk_buf, 8, d_norm_f32, L.d_attn_base, B, kH, kConvGroups, d_dyn, d_conv_f16);
      } else {
        matmul_f32(L.attn_kproj, d_norm_f16, B, d_dyn);
        d2_gdcc_kernel<<<dim3((kH + 255) / 256, B), 256, 0, st>>>(
            d_norm_f32, d_dyn, L.d_attn_base, B, kH, kConvGroups, 0, d_conv_f16, nullptr);
      }
      if (B <= 16 && can_mma64(L.qkv_proj) && (L.qkv_proj.K % 128 == 0) &&
          splitk_fits(B, L.qkv_proj.N, 2)) {
        launch_mat_mma64<4, 256, false, 2>(L.qkv_proj, d_conv_f16, B, d_splitk_buf, nullptr);
        d2_splitk_qkv_prep_kernel<<<dim3(kQHeads + 2 * kKVHeads, B), 128, 0, st>>>(
            d_splitk_buf, 2, qkv_stride, L.d_q_norm, L.d_k_norm, d_ctrl, 0, B, kQHeads, kKVHeads,
            kEps, rope_log2_step, d_q_f16, d_k_f16, d_v_f16);
      } else {
        matmul_f16(L.qkv_proj, d_conv_f16, B, d_qkv_f16);
        d2_qkv_prep_f16_kernel<<<dim3(kQHeads + 2 * kKVHeads, B), 128, 0, st>>>(
            d_qkv_f16, qkv_stride, L.d_q_norm, L.d_k_norm, d_ctrl, 0, B, kQHeads, kKVHeads,
            kEps, rope_log2_step, d_q_f16, d_k_f16, d_v_f16);
      }
      constexpr size_t kFlashGqaPartElems = 665600ULL;  // SPLIT_KV*Q_HEADS*16*(128+2) for <10,32,8> and <20,16,2>
      if (B <= 16 && cc_major >= 7 && splitk_buf_cap >= kFlashGqaPartElems && kQHeads == 32 && kKVHeads == 8) {
        d2_gqa_flash_wmma_kernel<10, 32, 8><<<dim3(8, 10), 128, 0, st>>>(
            d_q_f16, d_k_cache[l], d_v_cache[l], d_k_f16, d_v_f16, B, d_ctrl, 0, 0, kWindow, d_splitk_buf, kv_ring_mask);
        d2_gqa_flash_reduce_kernel<10, 32><<<dim3(32, B), 128, 0, st>>>(d_splitk_buf, B, d_attn_f16);
      } else if (B <= 16 && cc_major >= 7 && splitk_buf_cap >= kFlashGqaPartElems && kQHeads == 16 && kKVHeads == 2) {
        d2_gqa_flash_wmma_kernel<20, 16, 2><<<dim3(4, 20), 128, 0, st>>>(
            d_q_f16, d_k_cache[l], d_v_cache[l], d_k_f16, d_v_f16, B, d_ctrl, 0, 0, kWindow, d_splitk_buf, kv_ring_mask);
        d2_gqa_flash_reduce_kernel<20, 16><<<dim3(16, B), 128, 0, st>>>(d_splitk_buf, B, d_attn_f16);
      } else {
        d2_gqa_attn_kernel<<<dim3(kQHeads / 4, B), 256, 0, st>>>(
            d_q_f16, d_k_cache[l], d_v_cache[l], d_k_f16, d_v_f16, B, kQHeads, kKVHeads, d_ctrl, 0, 0, kWindow, d_attn_f16, kv_ring_mask);
      }
      if (B <= 16 && can_mma64(L.o_proj) && (L.o_proj.K % 256 == 0) &&
          splitk_fits(B, L.o_proj.N, 4)) {
        launch_mat_mma64<4, 256, false, 4>(L.o_proj, d_attn_f16, B, d_splitk_buf, nullptr);
        d2_splitk_reduce_gdcc1_kernel<<<dim3((kH + 255) / 256, B), 256, 0, st>>>(
            d_splitk_buf, 4, d_dyn, L.d_attn_base, B, kH, kConvGroups, d_hidden);
      } else {
        matmul_f32(L.o_proj, d_attn_f16, B, d_o_f32);
        d2_gdcc_kernel<<<dim3((kH + 255) / 256, B), 256, 0, st>>>(
            d_o_f32, d_dyn, L.d_attn_base, B, kH, kConvGroups, 1, nullptr, d_hidden);
      }

      d2_rmsnorm_f32_kernel<<<B, 256, 0, st>>>(d_hidden, L.d_post_norm, B, kH, kEps, d_norm_f32, d_norm_f16);
      if (B <= 16 && can_mma64(L.mlp_kproj) && (L.mlp_kproj.K % 512 == 0) &&
          splitk_fits(B, L.mlp_kproj.N, 8)) {
        if (L.mlp_kproj.K % 2048 == 0 && L.mlp_kproj.K != 2560) {
          launch_mat_mma64<4, 256, false, 8>(L.mlp_kproj, d_norm_f16, B, d_splitk_buf, nullptr);
        } else {
          launch_mat_mma64<4, 320, false, 8>(L.mlp_kproj, d_norm_f16, B, d_splitk_buf, nullptr);
        }
        d2_splitk_reduce_gdcc0_kernel<<<dim3((kH + 255) / 256, B), 256, 0, st>>>(
            d_splitk_buf, 8, d_norm_f32, L.d_mlp_base, B, kH, kConvGroups, d_dyn, d_conv_f16);
      } else {
        matmul_f32(L.mlp_kproj, d_norm_f16, B, d_dyn);
        d2_gdcc_kernel<<<dim3((kH + 255) / 256, B), 256, 0, st>>>(
            d_norm_f32, d_dyn, L.d_mlp_base, B, kH, kConvGroups, 0, d_conv_f16, nullptr);
      }
      if (B <= 16 && can_mma64(L.gate_up_proj) && (L.gate_up_proj.K % 64 == 0)) {
        launch_swiglu_mma64(L.gate_up_proj, d_conv_f16, B, d_act_f16);
      } else {
        matmul_f16(L.gate_up_proj, d_conv_f16, B, d_gu_f16);
        d2_swiglu_interleaved_f16_kernel<<<dim3((kInter + 255) / 256, B), 256, 0, st>>>(d_gu_f16, d_act_f16, B, kInter);
      }
      if (B <= 16 && can_mma64(L.down_proj) && (L.down_proj.K % 384 == 0) &&
          splitk_fits(B, L.down_proj.N, 6)) {
        launch_mat_mma64<4, 256, false, 6>(L.down_proj, d_act_f16, B, d_splitk_buf, nullptr);
        d2_splitk_reduce_gdcc1_kernel<<<dim3((kH + 255) / 256, B), 256, 0, st>>>(
            d_splitk_buf, 6, d_dyn, L.d_mlp_base, B, kH, kConvGroups, d_hidden);
      } else {
        matmul_f32(L.down_proj, d_act_f16, B, d_down_f32);
        d2_gdcc_kernel<<<dim3((kH + 255) / 256, B), 256, 0, st>>>(
            d_down_f32, d_dyn, L.d_mlp_base, B, kH, kConvGroups, 1, nullptr, d_hidden);
      }
    }

    const int hid_start = (is_dmtp && dmtp_inplace_mask) ? 2 : 1;
    d2_rmsnorm_f32_kernel<<<M, 256, 0, st>>>(d_hidden + static_cast<size_t>(hid_start) * kH, d_norm, M, kH, kEps, nullptr, d_norm_f16);
    matmul_f16(head_f16, d_norm_f16, M, d_logits);

    const bool do_zfull = (use_zfull && (vocab_head == 16384 || vocab_head == 32768 || vocab_head == 65536 || vocab_head == 131072) &&
                           d_part_lse != nullptr && d_row_mass != nullptr);
    if (vocab_head == 16384) {
      d2_topk_stage1_f16_v64k_kernel<4, 16384><<<dim3(4, M), 256, 0, st>>>(
          d_logits, vocab_head, d_vocab_map, d_ban_bits, d_soft_bits, &d_ctrl->guard_on, 0, d_part_v, d_part_i,
          do_zfull ? d_part_lse : nullptr);
      d2_topk_stage2_warp_kernel<4><<<M, 32, 0, st>>>(
          d_part_v, d_part_i, d_top_v, d_top_i,
          do_zfull ? d_part_lse : nullptr, do_zfull ? d_row_mass : nullptr);
    } else if (vocab_head == 32768) {
      d2_topk_stage1_f16_v64k_kernel<8, 32768><<<dim3(8, M), 256, 0, st>>>(
          d_logits, vocab_head, d_vocab_map, d_ban_bits, d_soft_bits, &d_ctrl->guard_on, 0, d_part_v, d_part_i,
          do_zfull ? d_part_lse : nullptr);
      d2_topk_stage2_warp_kernel<8><<<M, 32, 0, st>>>(
          d_part_v, d_part_i, d_top_v, d_top_i,
          do_zfull ? d_part_lse : nullptr, do_zfull ? d_row_mass : nullptr);
    } else if (vocab_head == 65536) {
      d2_topk_stage1_f16_v64k_kernel<16, 65536><<<dim3(16, M), 256, 0, st>>>(
          d_logits, vocab_head, d_vocab_map, d_ban_bits, d_soft_bits, &d_ctrl->guard_on, 0, d_part_v, d_part_i,
          do_zfull ? d_part_lse : nullptr);
      d2_topk_stage2_warp_kernel<16><<<M, 32, 0, st>>>(
          d_part_v, d_part_i, d_top_v, d_top_i,
          do_zfull ? d_part_lse : nullptr, do_zfull ? d_row_mass : nullptr);
    } else if (vocab_head == 131072) {
      d2_topk_stage1_f16_v64k_kernel<32, 131072><<<dim3(32, M), 256, 0, st>>>(
          d_logits, vocab_head, d_vocab_map, d_ban_bits, d_soft_bits, &d_ctrl->guard_on, 0, d_part_v, d_part_i,
          do_zfull ? d_part_lse : nullptr);
      d2_topk_stage2_warp_kernel<32><<<M, 32, 0, st>>>(
          d_part_v, d_part_i, d_top_v, d_top_i,
          do_zfull ? d_part_lse : nullptr, do_zfull ? d_row_mass : nullptr);
    } else {
      d2_topk_stage1_f16_kernel<<<dim3(kTopParts, M), 256, 0, st>>>(
          d_logits, vocab_head, d_vocab_map, d_ban_bits, d_soft_bits, &d_ctrl->guard_on, 0, d_part_v, d_part_i);
      d2_topk_stage2_kernel<<<M, 256, 0, st>>>(d_part_v, d_part_i, d_top_v, d_top_i);
    }

    if (use_selector) {
      const int M_tc = (M <= 16) ? ((M + 7) & ~7) : M;
      matmul_f32(sel_hproj, d_norm_f16, M_tc, d_hs_f32);
      d2_candidate_select_kernel<<<1, 512, 0, st>>>(
          d_top_v, d_top_i, d_hs_f32, d_pred_cb, d_succ_cb, d_ctrl, 0, M, kSelRank, kVocab, d_out_toks, d_out_probs,
          do_zfull ? d_row_mass : nullptr);
      D2_CK(cudaMemcpyAsync(h_out_toks, d_out_toks, static_cast<size_t>(16 + M) * sizeof(int32_t), cudaMemcpyDeviceToHost, st));
      D2_CK(cudaMemcpyAsync(h_out_probs, d_out_probs, static_cast<size_t>(16 + M) * sizeof(float), cudaMemcpyDeviceToHost, st));
    }
  }

  // Non-blocking async launch of CUDA-Graph draft_block (use_selector=true, 2<=B<=16) on `st`.
  // Caller MUST synchronize `st` (or an event recorded on `st`) before reading `h_out_toks`/`h_out_probs`
  // or launching the next async draft_block.
  void launch_draft_block_async(int32_t anchor_token, int start_pos, int block_size, int guard_on = -1) {
    const int B = std::min(block_size, max_block);
    const int M = is_dmtp ? (B - 2) : (B - 1);
    if (M <= 0) return;
    D2_CK(cudaSetDevice(dev));

    h_ctrl->anchor = anchor_token;
    h_ctrl->start_pos = start_pos;
    h_ctrl->ctx_len = ctx_len;
    h_ctrl->t1_token = -1;
    h_ctrl->guard_on = (guard_on >= 0) ? guard_on : slot_guard_on[0];
    D2_CK(cudaMemcpyAsync(d_ctrl, h_ctrl, sizeof(D2DraftCtrl), cudaMemcpyHostToDevice, st));

    if (!graph_exec[B]) {
      enqueue_draft_body(B, true);
      D2_CK(cudaStreamSynchronize(st));
      cudaGraph_t g = nullptr;
      D2_CK(cudaStreamBeginCapture(st, cudaStreamCaptureModeRelaxed));
      try {
        enqueue_draft_body(B, true);
        D2_CK(cudaStreamEndCapture(st, &g));
        D2_CK(cudaGraphInstantiate(&graph_exec[B], g, nullptr, nullptr, 0));
        cudaGraphDestroy(g);
        g = nullptr;
      } catch (...) {
        cudaStreamCaptureStatus cs = cudaStreamCaptureStatusNone;
        if (cudaStreamIsCapturing(st, &cs) == cudaSuccess && cs != cudaStreamCaptureStatusNone) {
          cudaGraph_t abandoned = nullptr;
          (void)cudaStreamEndCapture(st, &abandoned);
          if (abandoned) cudaGraphDestroy(abandoned);
        }
        (void)cudaGetLastError();
        if (g) cudaGraphDestroy(g);
        throw;
      }
    } else {
      D2_CK(cudaGraphLaunch(graph_exec[B], st));
    }
  }

  void draft_block(int32_t anchor_token, int start_pos, int block_size,
                   int32_t* out_toks, float* out_probs = nullptr, bool use_selector = true, int guard_on = -1,
                   int32_t* out_alt_toks = nullptr, float* out_alt_probs = nullptr) {
    const int B = std::min(block_size, max_block);
    const int M = is_dmtp ? (B - 2) : (B - 1);
    if (M <= 0) return;
    D2_CK(cudaSetDevice(dev));

    h_ctrl->anchor = anchor_token;
    h_ctrl->start_pos = start_pos;
    h_ctrl->ctx_len = ctx_len;
    h_ctrl->t1_token = -1;
    h_ctrl->guard_on = (guard_on >= 0) ? guard_on : slot_guard_on[0];
    D2_CK(cudaMemcpyAsync(d_ctrl, h_ctrl, sizeof(D2DraftCtrl), cudaMemcpyHostToDevice, st));

    if (use_selector && B >= 2 && B <= 16) {
      if (!graph_exec[B]) {
        // Warm up cuBLAS once before CUDA Graph capture so workspace/algos are initialized
        enqueue_draft_body(B, true);
        D2_CK(cudaStreamSynchronize(st));
        cudaGraph_t g = nullptr;
        D2_CK(cudaStreamBeginCapture(st, cudaStreamCaptureModeRelaxed));
        try {
          enqueue_draft_body(B, true);
          D2_CK(cudaStreamEndCapture(st, &g));
          D2_CK(cudaGraphInstantiate(&graph_exec[B], g, nullptr, nullptr, 0));
          cudaGraphDestroy(g);
          g = nullptr;
        } catch (...) {
          cudaStreamCaptureStatus cs = cudaStreamCaptureStatusNone;
          if (cudaStreamIsCapturing(st, &cs) == cudaSuccess && cs != cudaStreamCaptureStatusNone) {
            cudaGraph_t abandoned = nullptr;
            (void)cudaStreamEndCapture(st, &abandoned);
            if (abandoned) cudaGraphDestroy(abandoned);
          }
          (void)cudaGetLastError();
          if (g) cudaGraphDestroy(g);
          throw;
        }
      } else {
        D2_CK(cudaGraphLaunch(graph_exec[B], st));
        D2_CK(cudaStreamSynchronize(st));
      }
      pos_ring_used = 0;
      for (int m = 0; m < M; ++m) {
        out_toks[m] = h_out_toks[m];
        if (out_probs) out_probs[m] = h_out_probs[m];
        if (out_alt_toks) out_alt_toks[m] = h_out_toks[16 + m];
        if (out_alt_probs) out_alt_probs[m] = h_out_probs[16 + m];
      }
      return;
    }

    enqueue_draft_body(B, use_selector);
    if (!use_selector) {
      std::vector<int32_t> tmp_top(static_cast<size_t>(M) * kTopK);
      D2_CK(cudaMemcpyAsync(tmp_top.data(), d_top_i, tmp_top.size() * sizeof(int32_t), cudaMemcpyDeviceToHost, st));
      D2_CK(cudaStreamSynchronize(st));
      for (int m = 0; m < M; ++m) {
        out_toks[m] = tmp_top[static_cast<size_t>(m) * kTopK];
        if (out_probs) out_probs[m] = 0.99f;
        if (out_alt_toks) out_alt_toks[m] = (kTopK > 1) ? tmp_top[static_cast<size_t>(m) * kTopK + 1] : -1;
        if (out_alt_probs) out_alt_probs[m] = 0.0f;
      }
      return;
    }
    D2_CK(cudaStreamSynchronize(st));
    for (int m = 0; m < M; ++m) {
      out_toks[m] = h_out_toks[m];
      if (out_probs) out_probs[m] = h_out_probs[m];
      if (out_alt_toks) out_alt_toks[m] = h_out_toks[16 + m];
      if (out_alt_probs) out_alt_probs[m] = h_out_probs[16 + m];
    }
  }

  // Async staged DMTP launch: assumes `d_mtp_hid` was either populated directly via GPU-to-GPU P2P
  // (`need_h2d_copy == false`, ordered by `wait_ev`) or staged in pinned `h_mtp_hid` (`need_h2d_copy == true`).
  // Launches the CUDA Graph on `st` and synchronizes `st` (called on Worker 0 or sync fallback).
  void run_draft_block_dmtp_staged(int32_t anchor_token, int32_t t1_token,
                                   int start_pos, int block_size,
                                   bool need_h2d_copy, cudaEvent_t wait_ev,
                                   int32_t* out_toks, float* out_probs = nullptr, int guard_on = -1,
                                   int32_t* out_alt_toks = nullptr, float* out_alt_probs = nullptr,
                                   int32_t* out_topi = nullptr) {
    const int B = std::min(block_size, max_block);
    const int M = B - 2;
    if (!is_dmtp || M <= 0 || t1_token < 0) return;
    D2_CK(cudaSetDevice(dev));

    if (wait_ev) {
      if (need_h2d_copy) {
        D2_CK(cudaEventSynchronize(wait_ev));
      } else {
        D2_CK(cudaStreamWaitEvent(st, wait_ev, 0));
      }
    }
    if (need_h2d_copy) {
      D2_CK(cudaMemcpyAsync(d_mtp_hid, h_mtp_hid, static_cast<size_t>(kH) * sizeof(float), cudaMemcpyHostToDevice, st));
    }

    h_ctrl->anchor = anchor_token;
    h_ctrl->start_pos = start_pos;
    h_ctrl->ctx_len = ctx_len;
    h_ctrl->t1_token = t1_token;
    h_ctrl->guard_on = (guard_on >= 0) ? guard_on : slot_guard_on[0];
    D2_CK(cudaMemcpyAsync(d_ctrl, h_ctrl, sizeof(D2DraftCtrl), cudaMemcpyHostToDevice, st));

    auto copy_outputs = [&]() {
      for (int m = 0; m < M; ++m) {
        out_toks[m] = h_out_toks[m];
        if (out_probs) out_probs[m] = h_out_probs[m];
        if (out_alt_toks) out_alt_toks[m] = h_out_toks[16 + m];
        if (out_alt_probs) out_alt_probs[m] = h_out_probs[16 + m];
      }
    };

    if (B >= 3 && B <= 16) {
      if (!graph_exec[B]) {
        enqueue_draft_body(B, true);
        D2_CK(cudaStreamSynchronize(st));
        cudaGraph_t g = nullptr;
        D2_CK(cudaStreamBeginCapture(st, cudaStreamCaptureModeRelaxed));
        try {
          enqueue_draft_body(B, true);
          D2_CK(cudaStreamEndCapture(st, &g));
          D2_CK(cudaGraphInstantiate(&graph_exec[B], g, nullptr, nullptr, 0));
          cudaGraphDestroy(g);
          g = nullptr;
        } catch (...) {
          cudaStreamCaptureStatus cs = cudaStreamCaptureStatusNone;
          if (cudaStreamIsCapturing(st, &cs) == cudaSuccess && cs != cudaStreamCaptureStatusNone) {
            cudaGraph_t abandoned = nullptr;
            (void)cudaStreamEndCapture(st, &abandoned);
            if (abandoned) cudaGraphDestroy(abandoned);
          }
          (void)cudaGetLastError();
          if (g) cudaGraphDestroy(g);
          throw;
        }
        if (out_topi) {
          D2_CK(cudaMemcpyAsync(out_topi, d_top_i, static_cast<size_t>(M) * kTopK * sizeof(int32_t),
                                cudaMemcpyDeviceToHost, st));
          D2_CK(cudaStreamSynchronize(st));
        }
      } else {
        D2_CK(cudaGraphLaunch(graph_exec[B], st));
        if (out_topi) {
          D2_CK(cudaMemcpyAsync(out_topi, d_top_i, static_cast<size_t>(M) * kTopK * sizeof(int32_t),
                                cudaMemcpyDeviceToHost, st));
        }
        D2_CK(cudaStreamSynchronize(st));
      }
      copy_outputs();
      return;
    }

    enqueue_draft_body(B, true);
    if (out_topi) {
      D2_CK(cudaMemcpyAsync(out_topi, d_top_i, static_cast<size_t>(M) * kTopK * sizeof(int32_t),
                            cudaMemcpyDeviceToHost, st));
    }
    D2_CK(cudaStreamSynchronize(st));
    copy_outputs();
  }

  // DMTP block drafting: conditions slot 1 on Native MTP `t1_token` + `h_mtp_hidden_f32[kH]`,
  // runs all B rows (default B=8) via CUDA Graph, and emits M = B - 2 continuation tokens (T2..T_{B-1}).
  void draft_block_dmtp(int32_t anchor_token, int32_t t1_token, const float* h_mtp_hidden_f32,
                        int start_pos, int block_size,
                        int32_t* out_toks, float* out_probs = nullptr, bool use_selector = true, int guard_on = -1) {
    const int B = std::min(block_size, max_block);
    const int M = B - 2;
    if (!is_dmtp || M <= 0 || t1_token < 0 || !h_mtp_hidden_f32) return;
    D2_CK(cudaSetDevice(dev));
    std::memcpy(h_mtp_hid, h_mtp_hidden_f32, static_cast<size_t>(kH) * sizeof(float));
    if (use_selector) {
      run_draft_block_dmtp_staged(anchor_token, t1_token, start_pos, block_size,
                                  /*need_h2d_copy=*/true, /*wait_ev=*/nullptr, out_toks, out_probs, guard_on);
      return;
    }
    D2_CK(cudaMemcpyAsync(d_mtp_hid, h_mtp_hid, static_cast<size_t>(kH) * sizeof(float), cudaMemcpyHostToDevice, st));
    h_ctrl->anchor = anchor_token;
    h_ctrl->start_pos = start_pos;
    h_ctrl->ctx_len = ctx_len;
    h_ctrl->t1_token = t1_token;
    h_ctrl->guard_on = (guard_on >= 0) ? guard_on : slot_guard_on[0];
    D2_CK(cudaMemcpyAsync(d_ctrl, h_ctrl, sizeof(D2DraftCtrl), cudaMemcpyHostToDevice, st));
    enqueue_draft_body(B, false);
    std::vector<int32_t> tmp_top(static_cast<size_t>(M) * kTopK);
    D2_CK(cudaMemcpyAsync(tmp_top.data(), d_top_i, tmp_top.size() * sizeof(int32_t), cudaMemcpyDeviceToHost, st));
    D2_CK(cudaStreamSynchronize(st));
    for (int m = 0; m < M; ++m) {
      out_toks[m] = tmp_top[static_cast<size_t>(m) * kTopK];
      if (out_probs) out_probs[m] = 0.99f;
    }
  }

  void enqueue_draft_batch_body(int n_batch, int B, int M_score) {
    const int R_tot = n_batch * B;
    const int M_tot = n_batch * M_score;
    const int qkv_stride = kQDim + 2 * kKVDim;
    d2_set_blk_tokens_batch_kernel<<<n_batch, 32, 0, st>>>(d_bctrl, kMaskTok, d_blk_toks);
    if (emb_ggml_type == 8) {
      d2_embed_q8_0_kernel<<<dim3(kH / 32, R_tot), 32, 0, st>>>(d_emb_raw, emb_row_bytes, d_blk_toks, R_tot, kH, kEmbdRows, d_hidden);
    } else {
      d2_embed_iq4xs_kernel<<<dim3(kH / 256, R_tot), 8, 0, st>>>(d_emb_raw, emb_row_bytes, d_blk_toks, R_tot, kH, kEmbdRows, d_hidden);
    }

    // Batched T1 residual conditioner (1 Tensor Core pass over all n_batch requests)
    d2_dmtp_t1_norm_concat_batch_kernel<<<dim3(2, n_batch), 256, 0, st>>>(
        d_hidden, d_mtp_hid, d_t1_norm1, d_t1_norm2, d_bctrl, kH, kEps, d_t1_cat);
    matmul_f32(t1_fc, d_t1_cat, n_batch, d_t1_delta);
    d2_dmtp_t1_add_residual_batch_kernel<<<dim3((kH + 255) / 256, n_batch), 256, 0, st>>>(
        d_hidden, d_t1_delta, n_batch, B, kH);

    for (int l = 0; l < kLayers; ++l) {
      const auto& L = layers[l];
      d2_rmsnorm_f32_kernel<<<R_tot, 256, 0, st>>>(d_hidden, L.d_in_norm, R_tot, kH, kEps, d_norm_f32, d_norm_f16);
      if (R_tot <= 64 && can_mma64(L.attn_kproj) && L.attn_kproj.N < 2048 &&
          (L.attn_kproj.K % 512 == 0) && splitk_fits(R_tot, L.attn_kproj.N, 8)) {
        if (L.attn_kproj.K % 2048 == 0 && L.attn_kproj.K != 2560) {
          launch_mat_mma64<4, 256, false, 8>(L.attn_kproj, d_norm_f16, R_tot, d_splitk_buf, nullptr);
        } else {
          launch_mat_mma64<4, 320, false, 8>(L.attn_kproj, d_norm_f16, R_tot, d_splitk_buf, nullptr);
        }
        d2_splitk_reduce_gdcc0_batch_kernel<<<dim3((kH + 255) / 256, R_tot), 256, 0, st>>>(
            d_splitk_buf, 8, d_norm_f32, L.d_attn_base, R_tot, B, kH, kConvGroups, d_dyn, d_conv_f16);
      } else {
        matmul_f32(L.attn_kproj, d_norm_f16, R_tot, d_dyn);
        d2_gdcc_batch_kernel<<<dim3((kH + 255) / 256, R_tot), 256, 0, st>>>(
            d_norm_f32, d_dyn, L.d_attn_base, R_tot, B, kH, kConvGroups, 0, d_conv_f16, nullptr);
      }
      if (R_tot <= 64 && can_mma64(L.qkv_proj) && L.qkv_proj.N >= 4096 && L.qkv_proj.N < 15360 &&
          (L.qkv_proj.K % 128 == 0) && splitk_fits(R_tot, L.qkv_proj.N, 2)) {
        launch_mat_mma64<4, 256, false, 2>(L.qkv_proj, d_conv_f16, R_tot, d_splitk_buf, nullptr);
        d2_splitk_qkv_prep_batch_kernel<<<dim3(kQHeads + 2 * kKVHeads, R_tot), 128, 0, st>>>(
            d_splitk_buf, 2, qkv_stride, L.d_q_norm, L.d_k_norm, d_bctrl, R_tot, B, kQHeads, kKVHeads,
            kEps, rope_log2_step, d_q_f16, d_k_f16, d_v_f16);
      } else {
        matmul_f16(L.qkv_proj, d_conv_f16, R_tot, d_qkv_f16);
        d2_qkv_prep_f16_batch_kernel<<<dim3(kQHeads + 2 * kKVHeads, R_tot), 128, 0, st>>>(
            d_qkv_f16, qkv_stride, L.d_q_norm, L.d_k_norm, d_bctrl, R_tot, B, kQHeads, kKVHeads,
            kEps, rope_log2_step, d_q_f16, d_k_f16, d_v_f16);
      }
      if (B <= 16 && cc_major >= 7 && splitk_buf_cap >= static_cast<size_t>(n_batch) * 332800ULL && kQHeads == 16 && kKVHeads == 2) {
        d2_gqa_flash_wmma_batch_kernel<10, 16, 2><<<dim3(4, 10, n_batch), 128, 0, st>>>(
            d_q_f16, d_k_cache[l], d_v_cache[l], static_cast<int64_t>(kv_slot_stride),
            d_k_f16, d_v_f16, B, d_bctrl, kWindow, d_splitk_buf, kv_ring_mask);
        d2_gqa_flash_reduce_batch_kernel<10, 16><<<dim3(16, B, n_batch), 128, 0, st>>>(
            d_splitk_buf, B, n_batch, d_attn_f16);
      } else if (B <= 16 && cc_major >= 7 && splitk_buf_cap >= static_cast<size_t>(n_batch) * 332800ULL && kQHeads == 32 && kKVHeads == 8) {
        d2_gqa_flash_wmma_batch_kernel<5, 32, 8><<<dim3(8, 5, n_batch), 128, 0, st>>>(
            d_q_f16, d_k_cache[l], d_v_cache[l], static_cast<int64_t>(kv_slot_stride),
            d_k_f16, d_v_f16, B, d_bctrl, kWindow, d_splitk_buf, kv_ring_mask);
        d2_gqa_flash_reduce_batch_kernel<5, 32><<<dim3(32, B, n_batch), 128, 0, st>>>(
            d_splitk_buf, B, n_batch, d_attn_f16);
      } else {
        d2_gqa_attn_batch_kernel<<<dim3(B, kQHeads / 4, n_batch), 256, 0, st>>>(
            d_q_f16, d_k_cache[l], d_v_cache[l], static_cast<int64_t>(kv_slot_stride),
            d_k_f16, d_v_f16, d_bctrl, B, kQHeads, kKVHeads, kWindow, d_attn_f16, kv_ring_mask);
      }
      if (R_tot <= 64 && can_mma64(L.o_proj) && L.o_proj.N >= 2048 && L.o_proj.N < 4096 &&
          !(L.o_proj.K % 384 == 0 && splitk_fits(R_tot, L.o_proj.N, 6)) &&
          (L.o_proj.K % 256 == 0) && splitk_fits(R_tot, L.o_proj.N, 4)) {
        launch_mat_mma64<4, 256, false, 4>(L.o_proj, d_attn_f16, R_tot, d_splitk_buf, nullptr);
        d2_splitk_reduce_gdcc1_batch_kernel<<<dim3((kH + 255) / 256, R_tot), 256, 0, st>>>(
            d_splitk_buf, 4, d_dyn, L.d_attn_base, R_tot, B, kH, kConvGroups, d_hidden);
      } else {
        matmul_f32(L.o_proj, d_attn_f16, R_tot, d_o_f32);
        d2_gdcc_batch_kernel<<<dim3((kH + 255) / 256, R_tot), 256, 0, st>>>(
            d_o_f32, d_dyn, L.d_attn_base, R_tot, B, kH, kConvGroups, 1, nullptr, d_hidden);
      }

      d2_rmsnorm_f32_kernel<<<R_tot, 256, 0, st>>>(d_hidden, L.d_post_norm, R_tot, kH, kEps, d_norm_f32, d_norm_f16);
      if (R_tot <= 64 && can_mma64(L.mlp_kproj) && L.mlp_kproj.N < 2048 &&
          (L.mlp_kproj.K % 512 == 0) && splitk_fits(R_tot, L.mlp_kproj.N, 8)) {
        if (L.mlp_kproj.K % 2048 == 0 && L.mlp_kproj.K != 2560) {
          launch_mat_mma64<4, 256, false, 8>(L.mlp_kproj, d_norm_f16, R_tot, d_splitk_buf, nullptr);
        } else {
          launch_mat_mma64<4, 320, false, 8>(L.mlp_kproj, d_norm_f16, R_tot, d_splitk_buf, nullptr);
        }
        d2_splitk_reduce_gdcc0_batch_kernel<<<dim3((kH + 255) / 256, R_tot), 256, 0, st>>>(
            d_splitk_buf, 8, d_norm_f32, L.d_mlp_base, R_tot, B, kH, kConvGroups, d_dyn, d_conv_f16);
      } else {
        matmul_f32(L.mlp_kproj, d_norm_f16, R_tot, d_dyn);
        d2_gdcc_batch_kernel<<<dim3((kH + 255) / 256, R_tot), 256, 0, st>>>(
            d_norm_f32, d_dyn, L.d_mlp_base, R_tot, B, kH, kConvGroups, 0, d_conv_f16, nullptr);
      }
      if (can_mma64(L.gate_up_proj) && (L.gate_up_proj.K % 64 == 0)) {
        launch_swiglu_mma64(L.gate_up_proj, d_conv_f16, R_tot, d_act_f16);
      } else {
        matmul_f16(L.gate_up_proj, d_conv_f16, R_tot, d_gu_f16);
        d2_swiglu_interleaved_f16_kernel<<<dim3((kInter + 255) / 256, R_tot), 256, 0, st>>>(d_gu_f16, d_act_f16, R_tot, kInter);
      }
      if (R_tot <= 64 && can_mma64(L.down_proj) && L.down_proj.N >= 2048 && L.down_proj.N < 4096 &&
          (L.down_proj.K % 384 == 0) && splitk_fits(R_tot, L.down_proj.N, 6)) {
        launch_mat_mma64<4, 256, false, 6>(L.down_proj, d_act_f16, R_tot, d_splitk_buf, nullptr);
        d2_splitk_reduce_gdcc1_batch_kernel<<<dim3((kH + 255) / 256, R_tot), 256, 0, st>>>(
            d_splitk_buf, 6, d_dyn, L.d_mlp_base, R_tot, B, kH, kConvGroups, d_hidden);
      } else {
        matmul_f32(L.down_proj, d_act_f16, R_tot, d_down_f32);
        d2_gdcc_batch_kernel<<<dim3((kH + 255) / 256, R_tot), 256, 0, st>>>(
            d_down_f32, d_dyn, L.d_mlp_base, R_tot, B, kH, kConvGroups, 1, nullptr, d_hidden);
      }
    }

    // Gather trimmed M_score rows [hid_start .. hid_start+M_score-1] per request + Final RMSNorm -> 64K Q8 LM-Head!
    const int hid_start = dmtp_inplace_mask ? 2 : 1;
    d2_dmtp_gather_norm_batch_kernel<<<M_tot, 256, 0, st>>>(
        d_hidden, d_norm, n_batch, B, M_score, hid_start, kH, kEps, d_norm_f16);
    matmul_f16(head_f16, d_norm_f16, M_tot, d_logits);

    const bool do_zfull = (use_zfull && (vocab_head == 16384 || vocab_head == 32768 || vocab_head == 65536 || vocab_head == 131072) &&
                           d_part_lse != nullptr && d_row_mass != nullptr);
    if (vocab_head == 16384) {
      d2_topk_stage1_f16_v64k_kernel<4, 16384><<<dim3(4, M_tot), 256, 0, st>>>(
          d_logits, vocab_head, d_vocab_map, d_ban_bits, d_soft_bits, d_bctrl->guard_on, M_score, d_part_v, d_part_i,
          do_zfull ? d_part_lse : nullptr);
      d2_topk_stage2_warp_kernel<4><<<M_tot, 32, 0, st>>>(
          d_part_v, d_part_i, d_top_v, d_top_i,
          do_zfull ? d_part_lse : nullptr, do_zfull ? d_row_mass : nullptr);
    } else if (vocab_head == 32768) {
      d2_topk_stage1_f16_v64k_kernel<8, 32768><<<dim3(8, M_tot), 256, 0, st>>>(
          d_logits, vocab_head, d_vocab_map, d_ban_bits, d_soft_bits, d_bctrl->guard_on, M_score, d_part_v, d_part_i,
          do_zfull ? d_part_lse : nullptr);
      d2_topk_stage2_warp_kernel<8><<<M_tot, 32, 0, st>>>(
          d_part_v, d_part_i, d_top_v, d_top_i,
          do_zfull ? d_part_lse : nullptr, do_zfull ? d_row_mass : nullptr);
    } else if (vocab_head == 65536) {
      d2_topk_stage1_f16_v64k_kernel<16, 65536><<<dim3(16, M_tot), 256, 0, st>>>(
          d_logits, vocab_head, d_vocab_map, d_ban_bits, d_soft_bits, d_bctrl->guard_on, M_score, d_part_v, d_part_i,
          do_zfull ? d_part_lse : nullptr);
      d2_topk_stage2_warp_kernel<16><<<M_tot, 32, 0, st>>>(
          d_part_v, d_part_i, d_top_v, d_top_i,
          do_zfull ? d_part_lse : nullptr, do_zfull ? d_row_mass : nullptr);
    } else if (vocab_head == 131072) {
      d2_topk_stage1_f16_v64k_kernel<32, 131072><<<dim3(32, M_tot), 256, 0, st>>>(
          d_logits, vocab_head, d_vocab_map, d_ban_bits, d_soft_bits, d_bctrl->guard_on, M_score, d_part_v, d_part_i,
          do_zfull ? d_part_lse : nullptr);
      d2_topk_stage2_warp_kernel<32><<<M_tot, 32, 0, st>>>(
          d_part_v, d_part_i, d_top_v, d_top_i,
          do_zfull ? d_part_lse : nullptr, do_zfull ? d_row_mass : nullptr);
    } else {
      d2_topk_stage1_f16_kernel<<<dim3(kTopParts, M_tot), 256, 0, st>>>(
          d_logits, vocab_head, d_vocab_map, d_ban_bits, d_soft_bits, d_bctrl->guard_on, M_score, d_part_v, d_part_i);
      d2_topk_stage2_kernel<<<M_tot, 256, 0, st>>>(d_part_v, d_part_i, d_top_v, d_top_i);
    }

    matmul_f32(sel_hproj, d_norm_f16, M_tot, d_hs_f32);
    d2_candidate_select_batch_kernel<<<n_batch, 512, 0, st>>>(
        d_top_v, d_top_i, d_hs_f32, d_pred_cb, d_succ_cb, d_bctrl, M_score, kSelRank, kVocab, d_out_toks, d_out_probs,
        do_zfull ? d_row_mass : nullptr);
    D2_CK(cudaMemcpyAsync(h_out_toks, d_out_toks, static_cast<size_t>(n_batch) * 32 * sizeof(int32_t), cudaMemcpyDeviceToHost, st));
    D2_CK(cudaMemcpyAsync(h_out_probs, d_out_probs, static_cast<size_t>(n_batch) * 32 * sizeof(float), cudaMemcpyDeviceToHost, st));
  }

  // Multi-slot Batched DMTP (N = 1..8 concurrent requests in ONE CUDA-Graphed GPU forward pass):
  // Shares all 5 draft layers + trimmed M_score 64K Q8 LM-Head weight reads across all N requests!
  // out_toks_flat: [n_batch * 16], out_probs_flat: [n_batch * 16] (first M_score valid per req, rest -1/0).
  bool draft_batch_dmtp(int n_batch, const int32_t* slots, const int32_t* anchors,
                        const int32_t* t1_tokens, const int32_t* start_pos,
                        const int32_t* ctx_lens, const bool* need_h2d,
                        int block_size, cudaEvent_t wait_ev,
                        int32_t* out_toks_flat, float* out_probs_flat,
                        const int32_t* guard_on_arr = nullptr,
                        int max_ext_per_req = 0) {
    if (!is_dmtp || n_batch <= 0 || n_batch > kMaxBatchReqs) return false;
    const int B = std::min({block_size, max_block, max_batch_rows / n_batch});
    const int M_per = B - 2;
    if (M_per <= 0) return false;
    const int M_score = (max_ext_per_req > 0) ? std::clamp(max_ext_per_req, 1, M_per) : M_per;
    D2_CK(cudaSetDevice(dev));

    bool any_h2d = false;
    for (int b = 0; b < n_batch; ++b) {
      if (need_h2d && need_h2d[b]) { any_h2d = true; break; }
    }
    if (wait_ev) {
      if (any_h2d) {
        D2_CK(cudaEventSynchronize(wait_ev));
      } else {
        D2_CK(cudaStreamWaitEvent(st, wait_ev, 0));
      }
    }
    if (any_h2d) {
      for (int b = 0; b < n_batch; ++b) {
        if (need_h2d[b]) {
          const int sl = slots[b];
          D2_CK(cudaMemcpyAsync(d_mtp_hid + static_cast<size_t>(sl) * kH,
                                h_mtp_hid + static_cast<size_t>(sl) * kH,
                                static_cast<size_t>(kH) * sizeof(float), cudaMemcpyHostToDevice, st));
        }
      }
    }

    h_bctrl->n_batch = n_batch;
    h_bctrl->B = B;
    for (int b = 0; b < n_batch; ++b) {
      h_bctrl->slot[b] = slots[b];
      h_bctrl->anchor[b] = anchors[b];
      h_bctrl->start_pos[b] = start_pos[b];
      h_bctrl->ctx_len[b] = ctx_lens[b];
      h_bctrl->t1_token[b] = t1_tokens[b];
      h_bctrl->guard_on[b] = guard_on_arr
          ? guard_on_arr[b]
          : ((slots[b] >= 0 && slots[b] < kMaxBatchReqs) ? slot_guard_on[slots[b]] : 0);
    }
    D2_CK(cudaMemcpyAsync(d_bctrl, h_bctrl, sizeof(D2BatchCtrl), cudaMemcpyHostToDevice, st));

    const int gkey = (n_batch << 10) | (B << 5) | M_score;
    auto it = batch_graph_exec.find(gkey);
    if (it == batch_graph_exec.end() || !it->second) {
      enqueue_draft_batch_body(n_batch, B, M_score);
      D2_CK(cudaStreamSynchronize(st));
      cudaGraph_t g = nullptr;
      cudaGraphExec_t ge = nullptr;
      D2_CK(cudaStreamBeginCapture(st, cudaStreamCaptureModeRelaxed));
      try {
        enqueue_draft_batch_body(n_batch, B, M_score);
        D2_CK(cudaStreamEndCapture(st, &g));
        D2_CK(cudaGraphInstantiate(&ge, g, nullptr, nullptr, 0));
        cudaGraphDestroy(g);
        g = nullptr;
        batch_graph_exec[gkey] = ge;
      } catch (...) {
        cudaStreamCaptureStatus cs = cudaStreamCaptureStatusNone;
        if (cudaStreamIsCapturing(st, &cs) == cudaSuccess && cs != cudaStreamCaptureStatusNone) {
          cudaGraph_t abandoned = nullptr;
          (void)cudaStreamEndCapture(st, &abandoned);
          if (abandoned) cudaGraphDestroy(abandoned);
        }
        (void)cudaGetLastError();
        if (g) cudaGraphDestroy(g);
        if (ge) cudaGraphExecDestroy(ge);
        throw;
      }
    } else {
      D2_CK(cudaGraphLaunch(it->second, st));
      D2_CK(cudaStreamSynchronize(st));
    }

    for (int b = 0; b < n_batch; ++b) {
      for (int m = 0; m < 16; ++m) {
        if (m < M_score) {
          out_toks_flat[b * 16 + m] = h_out_toks[b * 32 + m];
          if (out_probs_flat) out_probs_flat[b * 16 + m] = h_out_probs[b * 32 + m];
        } else {
          out_toks_flat[b * 16 + m] = -1;
          if (out_probs_flat) out_probs_flat[b * 16 + m] = 0.0f;
        }
      }
    }
    return true;
  }

  // Multi-slot Batched Standalone DFlash2 (N = 1..16 concurrent requests in ONE CUDA-Graphed GPU pass):
  // Shares all 5 draft layers + Q8/Q4 LM-Head weight reads + Top-K + CandidateSelector across all N requests!
  void enqueue_batch_standalone_body(int n_batch, int B, int R_tot, int M_per, int M_tot) {
    const int qkv_stride = kQDim + 2 * kKVDim;
    d2_set_blk_tokens_batch_kernel<<<n_batch, 32, 0, st>>>(d_bctrl, kMaskTok, d_blk_toks);
    if (emb_ggml_type == 8) {
      d2_embed_q8_0_kernel<<<dim3(kH / 32, R_tot), 32, 0, st>>>(d_emb_raw, emb_row_bytes, d_blk_toks, R_tot, kH, kEmbdRows, d_hidden);
    } else {
      d2_embed_iq4xs_kernel<<<dim3(kH / 256, R_tot), 8, 0, st>>>(d_emb_raw, emb_row_bytes, d_blk_toks, R_tot, kH, kEmbdRows, d_hidden);
    }

    for (int l = 0; l < kLayers; ++l) {
      const auto& L = layers[l];
      d2_rmsnorm_f32_kernel<<<R_tot, 256, 0, st>>>(d_hidden, L.d_in_norm, R_tot, kH, kEps, d_norm_f32, d_norm_f16);
      if (R_tot <= 64 && can_mma64(L.attn_kproj) && L.attn_kproj.N < 2048 &&
          (L.attn_kproj.K % 512 == 0) && splitk_fits(R_tot, L.attn_kproj.N, 8)) {
        if (L.attn_kproj.K % 2048 == 0 && L.attn_kproj.K != 2560) {
          launch_mat_mma64<4, 256, false, 8>(L.attn_kproj, d_norm_f16, R_tot, d_splitk_buf, nullptr);
        } else {
          launch_mat_mma64<4, 320, false, 8>(L.attn_kproj, d_norm_f16, R_tot, d_splitk_buf, nullptr);
        }
        d2_splitk_reduce_gdcc0_batch_kernel<<<dim3((kH + 255) / 256, R_tot), 256, 0, st>>>(
            d_splitk_buf, 8, d_norm_f32, L.d_attn_base, R_tot, B, kH, kConvGroups, d_dyn, d_conv_f16);
      } else {
        matmul_f32(L.attn_kproj, d_norm_f16, R_tot, d_dyn);
        d2_gdcc_batch_kernel<<<dim3((kH + 255) / 256, R_tot), 256, 0, st>>>(
            d_norm_f32, d_dyn, L.d_attn_base, R_tot, B, kH, kConvGroups, 0, d_conv_f16, nullptr);
      }
      if (R_tot <= 64 && can_mma64(L.qkv_proj) && L.qkv_proj.N >= 4096 && L.qkv_proj.N < 15360 &&
          (L.qkv_proj.K % 128 == 0) && splitk_fits(R_tot, L.qkv_proj.N, 2)) {
        launch_mat_mma64<4, 256, false, 2>(L.qkv_proj, d_conv_f16, R_tot, d_splitk_buf, nullptr);
        d2_splitk_qkv_prep_batch_kernel<<<dim3(kQHeads + 2 * kKVHeads, R_tot), 128, 0, st>>>(
            d_splitk_buf, 2, qkv_stride, L.d_q_norm, L.d_k_norm, d_bctrl, R_tot, B, kQHeads, kKVHeads,
            kEps, rope_log2_step, d_q_f16, d_k_f16, d_v_f16);
      } else {
        matmul_f16(L.qkv_proj, d_conv_f16, R_tot, d_qkv_f16);
        d2_qkv_prep_f16_batch_kernel<<<dim3(kQHeads + 2 * kKVHeads, R_tot), 128, 0, st>>>(
            d_qkv_f16, qkv_stride, L.d_q_norm, L.d_k_norm, d_bctrl, R_tot, B, kQHeads, kKVHeads,
            kEps, rope_log2_step, d_q_f16, d_k_f16, d_v_f16);
      }
      if (B <= 16 && cc_major >= 7 && splitk_buf_cap >= static_cast<size_t>(n_batch) * 332800ULL && kQHeads == 16 && kKVHeads == 2) {
        d2_gqa_flash_wmma_batch_kernel<10, 16, 2><<<dim3(4, 10, n_batch), 128, 0, st>>>(
            d_q_f16, d_k_cache[l], d_v_cache[l], static_cast<int64_t>(kv_slot_stride),
            d_k_f16, d_v_f16, B, d_bctrl, kWindow, d_splitk_buf, kv_ring_mask);
        d2_gqa_flash_reduce_batch_kernel<10, 16><<<dim3(16, B, n_batch), 128, 0, st>>>(
            d_splitk_buf, B, n_batch, d_attn_f16);
      } else if (B <= 16 && cc_major >= 7 && splitk_buf_cap >= static_cast<size_t>(n_batch) * 332800ULL && kQHeads == 32 && kKVHeads == 8) {
        d2_gqa_flash_wmma_batch_kernel<5, 32, 8><<<dim3(8, 5, n_batch), 128, 0, st>>>(
            d_q_f16, d_k_cache[l], d_v_cache[l], static_cast<int64_t>(kv_slot_stride),
            d_k_f16, d_v_f16, B, d_bctrl, kWindow, d_splitk_buf, kv_ring_mask);
        d2_gqa_flash_reduce_batch_kernel<5, 32><<<dim3(32, B, n_batch), 128, 0, st>>>(
            d_splitk_buf, B, n_batch, d_attn_f16);
      } else {
        d2_gqa_attn_batch_kernel<<<dim3(B, kQHeads / 4, n_batch), 256, 0, st>>>(
            d_q_f16, d_k_cache[l], d_v_cache[l], static_cast<int64_t>(kv_slot_stride),
            d_k_f16, d_v_f16, d_bctrl, B, kQHeads, kKVHeads, kWindow, d_attn_f16, kv_ring_mask);
      }
      if (R_tot <= 64 && can_mma64(L.o_proj) && L.o_proj.N >= 2048 && L.o_proj.N < 4096 &&
          !(L.o_proj.K % 384 == 0 && splitk_fits(R_tot, L.o_proj.N, 6)) &&
          (L.o_proj.K % 256 == 0) && splitk_fits(R_tot, L.o_proj.N, 4)) {
        launch_mat_mma64<4, 256, false, 4>(L.o_proj, d_attn_f16, R_tot, d_splitk_buf, nullptr);
        d2_splitk_reduce_gdcc1_batch_kernel<<<dim3((kH + 255) / 256, R_tot), 256, 0, st>>>(
            d_splitk_buf, 4, d_dyn, L.d_attn_base, R_tot, B, kH, kConvGroups, d_hidden);
      } else {
        matmul_f32(L.o_proj, d_attn_f16, R_tot, d_o_f32);
        d2_gdcc_batch_kernel<<<dim3((kH + 255) / 256, R_tot), 256, 0, st>>>(
            d_o_f32, d_dyn, L.d_attn_base, R_tot, B, kH, kConvGroups, 1, nullptr, d_hidden);
      }

      d2_rmsnorm_f32_kernel<<<R_tot, 256, 0, st>>>(d_hidden, L.d_post_norm, R_tot, kH, kEps, d_norm_f32, d_norm_f16);
      if (R_tot <= 64 && can_mma64(L.mlp_kproj) && L.mlp_kproj.N < 2048 &&
          (L.mlp_kproj.K % 512 == 0) && splitk_fits(R_tot, L.mlp_kproj.N, 8)) {
        if (L.mlp_kproj.K % 2048 == 0 && L.mlp_kproj.K != 2560) {
          launch_mat_mma64<4, 256, false, 8>(L.mlp_kproj, d_norm_f16, R_tot, d_splitk_buf, nullptr);
        } else {
          launch_mat_mma64<4, 320, false, 8>(L.mlp_kproj, d_norm_f16, R_tot, d_splitk_buf, nullptr);
        }
        d2_splitk_reduce_gdcc0_batch_kernel<<<dim3((kH + 255) / 256, R_tot), 256, 0, st>>>(
            d_splitk_buf, 8, d_norm_f32, L.d_mlp_base, R_tot, B, kH, kConvGroups, d_dyn, d_conv_f16);
      } else {
        matmul_f32(L.mlp_kproj, d_norm_f16, R_tot, d_dyn);
        d2_gdcc_batch_kernel<<<dim3((kH + 255) / 256, R_tot), 256, 0, st>>>(
            d_norm_f32, d_dyn, L.d_mlp_base, R_tot, B, kH, kConvGroups, 0, d_conv_f16, nullptr);
      }
      if (can_mma64(L.gate_up_proj) && (L.gate_up_proj.K % 64 == 0)) {
        launch_swiglu_mma64(L.gate_up_proj, d_conv_f16, R_tot, d_act_f16);
      } else {
        matmul_f16(L.gate_up_proj, d_conv_f16, R_tot, d_gu_f16);
        d2_swiglu_interleaved_f16_kernel<<<dim3((kInter + 255) / 256, R_tot), 256, 0, st>>>(d_gu_f16, d_act_f16, R_tot, kInter);
      }
      if (R_tot <= 64 && can_mma64(L.down_proj) && L.down_proj.N >= 2048 && L.down_proj.N < 4096 &&
          (L.down_proj.K % 384 == 0) && splitk_fits(R_tot, L.down_proj.N, 6)) {
        launch_mat_mma64<4, 256, false, 6>(L.down_proj, d_act_f16, R_tot, d_splitk_buf, nullptr);
        d2_splitk_reduce_gdcc1_batch_kernel<<<dim3((kH + 255) / 256, R_tot), 256, 0, st>>>(
            d_splitk_buf, 6, d_dyn, L.d_mlp_base, R_tot, B, kH, kConvGroups, d_hidden);
      } else {
        matmul_f32(L.down_proj, d_act_f16, R_tot, d_down_f32);
        d2_gdcc_batch_kernel<<<dim3((kH + 255) / 256, R_tot), 256, 0, st>>>(
            d_down_f32, d_dyn, L.d_mlp_base, R_tot, B, kH, kConvGroups, 1, nullptr, d_hidden);
      }
    }

    // Gather scored rows [1 .. B-1] per request + Final RMSNorm -> single LM-Head pass!
    d2_dmtp_gather_norm_batch_kernel<<<M_tot, 256, 0, st>>>(
        d_hidden, d_norm, n_batch, B, M_per, /*hid_start=*/1, kH, kEps, d_norm_f16);
    matmul_f16(head_f16, d_norm_f16, M_tot, d_logits);

    const bool do_zfull = (use_zfull && (vocab_head == 16384 || vocab_head == 32768 || vocab_head == 65536 || vocab_head == 131072) &&
                           d_part_lse != nullptr && d_row_mass != nullptr);
    if (vocab_head == 16384) {
      d2_topk_stage1_f16_v64k_kernel<4, 16384><<<dim3(4, M_tot), 256, 0, st>>>(
          d_logits, vocab_head, d_vocab_map, d_ban_bits, d_soft_bits, d_bctrl->guard_on, M_per, d_part_v, d_part_i,
          do_zfull ? d_part_lse : nullptr);
      d2_topk_stage2_warp_kernel<4><<<M_tot, 32, 0, st>>>(
          d_part_v, d_part_i, d_top_v, d_top_i,
          do_zfull ? d_part_lse : nullptr, do_zfull ? d_row_mass : nullptr);
    } else if (vocab_head == 32768) {
      d2_topk_stage1_f16_v64k_kernel<8, 32768><<<dim3(8, M_tot), 256, 0, st>>>(
          d_logits, vocab_head, d_vocab_map, d_ban_bits, d_soft_bits, d_bctrl->guard_on, M_per, d_part_v, d_part_i,
          do_zfull ? d_part_lse : nullptr);
      d2_topk_stage2_warp_kernel<8><<<M_tot, 32, 0, st>>>(
          d_part_v, d_part_i, d_top_v, d_top_i,
          do_zfull ? d_part_lse : nullptr, do_zfull ? d_row_mass : nullptr);
    } else if (vocab_head == 65536) {
      d2_topk_stage1_f16_v64k_kernel<16, 65536><<<dim3(16, M_tot), 256, 0, st>>>(
          d_logits, vocab_head, d_vocab_map, d_ban_bits, d_soft_bits, d_bctrl->guard_on, M_per, d_part_v, d_part_i,
          do_zfull ? d_part_lse : nullptr);
      d2_topk_stage2_warp_kernel<16><<<M_tot, 32, 0, st>>>(
          d_part_v, d_part_i, d_top_v, d_top_i,
          do_zfull ? d_part_lse : nullptr, do_zfull ? d_row_mass : nullptr);
    } else if (vocab_head == 131072) {
      d2_topk_stage1_f16_v64k_kernel<32, 131072><<<dim3(32, M_tot), 256, 0, st>>>(
          d_logits, vocab_head, d_vocab_map, d_ban_bits, d_soft_bits, d_bctrl->guard_on, M_per, d_part_v, d_part_i,
          do_zfull ? d_part_lse : nullptr);
      d2_topk_stage2_warp_kernel<32><<<M_tot, 32, 0, st>>>(
          d_part_v, d_part_i, d_top_v, d_top_i,
          do_zfull ? d_part_lse : nullptr, do_zfull ? d_row_mass : nullptr);
    } else {
      d2_topk_stage1_f16_kernel<<<dim3(kTopParts, M_tot), 256, 0, st>>>(
          d_logits, vocab_head, d_vocab_map, d_ban_bits, d_soft_bits, d_bctrl->guard_on, M_per, d_part_v, d_part_i);
      d2_topk_stage2_kernel<<<M_tot, 256, 0, st>>>(d_part_v, d_part_i, d_top_v, d_top_i);
    }

    matmul_f32(sel_hproj, d_norm_f16, M_tot, d_hs_f32);
    d2_candidate_select_batch_kernel<<<n_batch, 512, 0, st>>>(
        d_top_v, d_top_i, d_hs_f32, d_pred_cb, d_succ_cb, d_bctrl, M_per, kSelRank, kVocab, d_out_toks, d_out_probs,
        do_zfull ? d_row_mass : nullptr);
    D2_CK(cudaMemcpyAsync(h_out_toks, d_out_toks, static_cast<size_t>(n_batch) * 32 * sizeof(int32_t), cudaMemcpyDeviceToHost, st));
    D2_CK(cudaMemcpyAsync(h_out_probs, d_out_probs, static_cast<size_t>(n_batch) * 32 * sizeof(float), cudaMemcpyDeviceToHost, st));
  }

  // out_toks_flat: [n_batch * 16], out_probs_flat: [n_batch * 16] (first M_per = B - 1 valid per req, rest -1/0).
  // out_topi_flat (optional, grammar-guided drafting): [n_batch * M_per * kTopK] descending global token IDs.
  bool draft_batch_standalone(int n_batch, const int32_t* slots, const int32_t* anchors,
                              const int32_t* start_pos, const int32_t* ctx_lens,
                              int block_size,
                              int32_t* out_toks_flat, float* out_probs_flat,
                              const int32_t* guard_on_arr = nullptr,
                              int32_t* out_topi_flat = nullptr) {
    if (is_dmtp || n_batch <= 0 || n_batch > kMaxBatchReqs) return false;
    const int B = std::min({block_size, max_block, max_batch_rows / n_batch});
    const int M_per = B - 1;
    if (M_per <= 0) return false;
    const int R_tot = n_batch * B;
    const int M_tot = n_batch * M_per;
    D2_CK(cudaSetDevice(dev));

    h_bctrl->n_batch = n_batch;
    h_bctrl->B = B;
    for (int b = 0; b < n_batch; ++b) {
      h_bctrl->slot[b] = slots[b];
      h_bctrl->anchor[b] = anchors[b];
      h_bctrl->start_pos[b] = start_pos[b];
      h_bctrl->ctx_len[b] = ctx_lens[b];
      h_bctrl->t1_token[b] = -1;
      h_bctrl->guard_on[b] = guard_on_arr
          ? guard_on_arr[b]
          : ((slots[b] >= 0 && slots[b] < kMaxBatchReqs) ? slot_guard_on[slots[b]] : 0);
    }
    D2_CK(cudaMemcpyAsync(d_bctrl, h_bctrl, sizeof(D2BatchCtrl), cudaMemcpyHostToDevice, st));

    if (B >= 2 && B <= 16) {
      const int gkey = (1 << 20) | (n_batch << 10) | (B << 5) | M_per;
      auto it = batch_graph_exec.find(gkey);
      if (it == batch_graph_exec.end() || !it->second) {
        enqueue_batch_standalone_body(n_batch, B, R_tot, M_per, M_tot);
        D2_CK(cudaStreamSynchronize(st));
        cudaGraph_t g = nullptr;
        cudaGraphExec_t ge = nullptr;
        D2_CK(cudaStreamBeginCapture(st, cudaStreamCaptureModeRelaxed));
        try {
          enqueue_batch_standalone_body(n_batch, B, R_tot, M_per, M_tot);
          D2_CK(cudaStreamEndCapture(st, &g));
          D2_CK(cudaGraphInstantiate(&ge, g, nullptr, nullptr, 0));
          cudaGraphDestroy(g);
          g = nullptr;
          batch_graph_exec[gkey] = ge;
        } catch (...) {
          cudaStreamCaptureStatus cs = cudaStreamCaptureStatusNone;
          if (cudaStreamIsCapturing(st, &cs) == cudaSuccess && cs != cudaStreamCaptureStatusNone) {
            cudaGraph_t abandoned = nullptr;
            (void)cudaStreamEndCapture(st, &abandoned);
            if (abandoned) cudaGraphDestroy(abandoned);
          }
          (void)cudaGetLastError();
          if (g) cudaGraphDestroy(g);
          if (ge) cudaGraphExecDestroy(ge);
          throw;
        }
      } else {
        D2_CK(cudaGraphLaunch(it->second, st));
        D2_CK(cudaStreamSynchronize(st));
      }
    } else {
      enqueue_batch_standalone_body(n_batch, B, R_tot, M_per, M_tot);
      D2_CK(cudaStreamSynchronize(st));
    }
    pos_ring_used = 0;

    if (out_topi_flat) {
      D2_CK(cudaMemcpyAsync(out_topi_flat, d_top_i,
                            static_cast<size_t>(M_tot) * static_cast<size_t>(kTopK) * sizeof(int32_t),
                            cudaMemcpyDeviceToHost, st));
      D2_CK(cudaStreamSynchronize(st));
    }
    for (int b = 0; b < n_batch; ++b) {
      for (int m = 0; m < 16; ++m) {
        if (m < M_per) {
          out_toks_flat[b * 16 + m] = h_out_toks[b * 32 + m];
          if (out_probs_flat) out_probs_flat[b * 16 + m] = h_out_probs[b * 32 + m];
        } else {
          out_toks_flat[b * 16 + m] = -1;
          if (out_probs_flat) out_probs_flat[b * 16 + m] = 0.0f;
        }
      }
    }
    return true;
  }

  // Asynchronous CUDA-graphed batched lookahead (nb = 1..4 candidates sharing read-only KV slot 0):
  // Single pass over Q8 drafter weights; outputs both top-1 (b*32 + m) and top-2 (b*32 + 16 + m) into h_out_toks / h_out_probs!
  bool launch_draft_batch_lookahead_async(int n_batch, const int32_t* anchors, const int32_t* positions,
                                          int block_size, int guard_on) {
    if (is_dmtp || n_batch <= 0 || n_batch > 4) return false;
    if (n_batch == 1) {
      launch_draft_block_async(anchors[0], positions[0], block_size, guard_on);
      return true;
    }
    const int want_B = std::min(block_size, max_block);
    if (want_B < 2 || n_batch * want_B > max_batch_rows) return false;
    const int B = want_B;
    const int M_per = B - 1;
    if (M_per <= 0) return false;
    const int R_tot = n_batch * B;
    const int M_tot = n_batch * M_per;
    D2_CK(cudaSetDevice(dev));

    h_bctrl->n_batch = n_batch;
    h_bctrl->B = B;
    for (int b = 0; b < n_batch; ++b) {
      h_bctrl->slot[b] = 0;
      h_bctrl->anchor[b] = anchors[b];
      h_bctrl->start_pos[b] = positions[b];
      h_bctrl->ctx_len[b] = positions[b];
      h_bctrl->t1_token[b] = -1;
      h_bctrl->guard_on[b] = (guard_on >= 0) ? guard_on : slot_guard_on[0];
    }
    D2_CK(cudaMemcpyAsync(d_bctrl, h_bctrl, sizeof(D2BatchCtrl), cudaMemcpyHostToDevice, st));

    if (B >= 2 && B <= 16) {
      const int gkey = (1 << 20) | (n_batch << 10) | (B << 5) | M_per;
      auto it = batch_graph_exec.find(gkey);
      if (it == batch_graph_exec.end() || !it->second) {
        cudaGraph_t g = nullptr;
        cudaGraphExec_t ge = nullptr;
        D2_CK(cudaStreamBeginCapture(st, cudaStreamCaptureModeRelaxed));
        try {
          enqueue_batch_standalone_body(n_batch, B, R_tot, M_per, M_tot);
          D2_CK(cudaStreamEndCapture(st, &g));
          D2_CK(cudaGraphInstantiate(&ge, g, nullptr, nullptr, 0));
          cudaGraphDestroy(g);
          g = nullptr;
          batch_graph_exec[gkey] = ge;
        } catch (...) {
          cudaStreamCaptureStatus cs = cudaStreamCaptureStatusNone;
          if (cudaStreamIsCapturing(st, &cs) == cudaSuccess && cs != cudaStreamCaptureStatusNone) {
            cudaGraph_t abandoned = nullptr;
            (void)cudaStreamEndCapture(st, &abandoned);
            if (abandoned) cudaGraphDestroy(abandoned);
          }
          (void)cudaGetLastError();
          if (g) cudaGraphDestroy(g);
          if (ge) cudaGraphExecDestroy(ge);
          throw;
        }
        D2_CK(cudaGraphLaunch(ge, st));
      } else {
        D2_CK(cudaGraphLaunch(it->second, st));
      }
    } else {
      enqueue_batch_standalone_body(n_batch, B, R_tot, M_per, M_tot);
    }
    pos_ring_used = 0;
    return true;
  }
};

} // namespace vx::spec::dflash2
