// Mistral 5 / NemoChonk Ampere sm_80/sm_86 native execution engine (multi-GPU TP+EP, S3 VRAM/RAM routed expert offload,
// native mma.m16n8k16 WY GDP + FlashAttention NoPE MQA + DSA topk=2048 prefill, and native mistral5_mtp depth=3).
#include "mistral5/mistral5_engine.h"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <atomic>
#include <cctype>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <filesystem>
#include <format>
#include <fstream>
#include <limits>
#include <map>
#include <memory>
#include <mutex>
#include <numeric>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#include "core/error.h"
#include "core/ggml_types.h"
#include "fitq/fitq_file.h"
#include "gguf/gguf.h"
#include "kern/kcommon.cuh"
#include "mistral5/mistral5_fitq1.cuh"
#include "mistral5/mistral5_kernels.cuh"
#include "model/qwen4exp.h"
#include "plan/ledger.h"
#include "platform/platform.h"
#include "quant/dequant.h"
#include "quant/fitq.h"

namespace vx::mistral5 {
namespace {

constexpr int kMaxWorld = 8;
constexpr int kMaxVerifyChain = 4;

inline double ms_since(std::chrono::steady_clock::time_point t0) {
  return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
}

inline float host_sigmoid(float x) {
  return 1.0f / (1.0f + std::exp(-x));
}

template <typename Fn>
void run_parallel_range(int nt, int begin, int end, Fn&& fn) {
  const int cnt = end - begin;
  if (cnt <= 0) return;
  if (nt <= 1) {
    fn(begin, end);
    return;
  }
  std::vector<std::thread> ths;
  ths.reserve(static_cast<size_t>(nt));
  std::mutex err_mu;
  std::exception_ptr err;
  for (int t = 0; t < nt; ++t) {
    const int a = begin + (t * cnt) / nt;
    const int b = begin + ((t + 1) * cnt) / nt;
    ths.emplace_back([&, a, b]() {
      try {
        fn(a, b);
      } catch (...) {
        std::lock_guard<std::mutex> lk(err_mu);
        if (!err) err = std::current_exception();
      }
    });
  }
  for (auto& th : ths) th.join();
  if (err) std::rethrow_exception(err);
}

const gguf::TensorInfo* find_role(const gguf::ModelFiles& mf, const std::string& prefix,
                                  const std::string& role, bool required = true) {
  if (const auto* t = mf.tensor(prefix + role + ".weight")) return t;
  if (const auto* t = mf.tensor(prefix + role)) return t;
  if (required) fail("mistral5: missing required tensor '{}{}'", prefix, role);
  return nullptr;
}

const gguf::TensorInfo* find_role_any(const gguf::ModelFiles& mf, const std::string& prefix,
                                      std::initializer_list<const char*> roles, bool required = true) {
  for (const char* r : roles) {
    if (const auto* t = find_role(mf, prefix, r, false)) return t;
  }
  if (required) {
    std::string first = roles.size() ? std::string(*roles.begin()) : "";
    fail("mistral5: missing required tensor '{}{}'", prefix, first);
  }
  return nullptr;
}

bool is_supported_linear_ggml_type(uint32_t type) {
  return type == static_cast<uint32_t>(GgmlType::F32) ||
         type == static_cast<uint32_t>(GgmlType::F16) ||
         type == static_cast<uint32_t>(GgmlType::BF16) ||
         type == static_cast<uint32_t>(GgmlType::Q8_0);
}

bool is_supported_routed_expert_type(uint32_t type) {
  return quant::fitq::is_fitq(static_cast<int>(type)) ||
         type == static_cast<uint32_t>(GgmlType::MXFP4) ||
         is_supported_linear_ggml_type(type);
}

bool std_moe_uses_q8_act(uint32_t type) {
  return type == static_cast<uint32_t>(GgmlType::Q8_0) ||
         type == static_cast<uint32_t>(GgmlType::MXFP4);
}

size_t expert_matrix_bytes(uint32_t type, int rows, int cols, const char* what) {
  if (quant::fitq::is_fitq(static_cast<int>(type)) && (cols & 127) != 0) {
    fail("mistral5: FITQ routed expert '{}' cols={} must be divisible by 128", what, cols);
  }
  const auto rb = ggml_tensor_bytes(type, static_cast<uint64_t>(cols));
  if (!rb || *rb == 0) {
    fail("mistral5: unsupported routed expert type {} or unaligned cols {} for {}",
         ggml_type_name(type), cols, what);
  }
  return static_cast<size_t>(rows) * static_cast<size_t>(*rb);
}

void require_linear_type(const gguf::TensorInfo* t, const char* what) {
  if (!t) fail("mistral5: null tensor pointer for {}", what);
  if (!is_supported_linear_ggml_type(t->type)) {
    fail("mistral5: unsupported linear weight type {} ({}) for tensor '{}' ({}); supported: F32, F16, BF16, Q8_0",
         ggml_type_name(t->type), t->type, t->name, what);
  }
}

uint64_t row_bytes_checked(uint32_t type, int cols, const char* what) {
  const auto rb = ggml_tensor_bytes(type, static_cast<uint64_t>(cols));
  if (!rb || *rb == 0) {
    fail("mistral5: unsupported type {} or unaligned cols {} for {}", ggml_type_name(type), cols, what);
  }
  return *rb;
}

std::vector<float> dequant_tensor_f32_host(const gguf::ModelFiles& mf, const gguf::TensorInfo* t) {
  if (!t) return {};
  if (t->type != static_cast<uint32_t>(GgmlType::F32) && !quant::dequant_supported(t->type)) {
    fail("mistral5: unsupported tensor type {} ({}) for '{}'", ggml_type_name(t->type), t->type, t->name);
  }
  const auto need_b = ggml_tensor_bytes(t->type, t->n_elems);
  if (!need_b || *need_b > t->nbytes) {
    fail("mistral5: tensor '{}' byte size {} invalid for {} elems of type {}",
         t->name, t->nbytes, t->n_elems, ggml_type_name(t->type));
  }
  const uint8_t* src = mf.tensor_data(*t);
  std::vector<float> out(static_cast<size_t>(t->n_elems), 0.0f);
  if (t->type == static_cast<uint32_t>(GgmlType::F32)) {
    std::memcpy(out.data(), src, out.size() * sizeof(float));
  } else {
    quant::dequant_row(t->type, src, out.data(), static_cast<int64_t>(t->n_elems));
  }
  return out;
}

struct DevMatrix {
  void* ptr = nullptr;
  uint32_t type = 0;
  int rows = 0;
  int cols = 0;
  size_t bytes = 0;
  // Native Morrowmake FITQ 1.0 fields (zero-cost when fitq1_kind == 0)
  uint8_t fitq1_kind = 0;  // 0 = GGUF/exact, 1 = FITQ1 packed (t2..t6), 2 = FITQ1 plain8
  uint8_t fitq1_code = 0;  // fitq1::CodeId (1..7)
  float fitq1_unit = 0.0f;
  int32_t fitq1_c256 = 0;
  int fitq1_rot_in = 1;
  int fitq1_rot_out = 1;
  uint16_t* fitq1_s_row = nullptr;
  uint32_t* fitq1_out_signs = nullptr;
  const uint32_t* fitq1_sign_in = nullptr;
  uint32_t* fitq1_sign_in_owned = nullptr;
};

void free_dev(void*& p) {
  if (p) {
    cudaFree(p);
    p = nullptr;
  }
}

void free_dev_mat(DevMatrix& m) {
  free_dev(m.ptr);
  free_dev(reinterpret_cast<void*&>(m.fitq1_s_row));
  free_dev(reinterpret_cast<void*&>(m.fitq1_out_signs));
  free_dev(reinterpret_cast<void*&>(m.fitq1_sign_in_owned));
  m = {};
}

constexpr size_t align64(size_t n) { return (n + 63ULL) & ~63ULL; }

std::vector<uint32_t> extract_sign_bits_slice(const uint32_t* src, int bit0, int nbits) {
  const int nwords = (nbits + 31) >> 5;
  std::vector<uint32_t> out(static_cast<size_t>(nwords), 0u);
  if (!src || nbits <= 0) return out;
  if ((bit0 & 31) == 0) {
    std::memcpy(out.data(), src + (bit0 >> 5), static_cast<size_t>(nwords) * sizeof(uint32_t));
    const int rem = nbits & 31;
    if (rem != 0) out.back() &= ((1u << rem) - 1u);
    return out;
  }
  for (int i = 0; i < nbits; ++i) {
    const int sb = bit0 + i;
    if ((src[sb >> 5] >> (sb & 31)) & 1u) {
      out[static_cast<size_t>(i >> 5)] |= (1u << (i & 31));
    }
  }
  return out;
}

std::vector<float> decode_fitq1_f32_host(const fitq::FitqFile& ff, const std::string& name) {
  const auto& rec = ff.require(name);
  std::vector<float> out;
  if (rec.kind == fitq::StorageKind::Exact) {
    fitq::decode_exact_f32(ff, rec, out);
  } else {
    fail("mistral5 fitq1: expected exact tensor for '{}', got {}", name, fitq::storage_kind_name(rec.kind));
  }
  return out;
}

uint16_t host_f32_to_f16(float f) {
  uint32_t x = 0;
  std::memcpy(&x, &f, sizeof(x));
  const uint32_t sign = (x >> 16) & 0x8000u;
  const uint32_t exp = (x >> 23) & 0xFFu;
  const uint32_t mant = x & 0x007FFFFFu;
  if (exp == 0xFFu) {
    return static_cast<uint16_t>(sign | 0x7C00u | (mant ? (0x0200u | (mant >> 13)) : 0u));
  }
  const int e = static_cast<int>(exp) - 127 + 15;
  if (e >= 31) return static_cast<uint16_t>(sign | 0x7C00u);
  if (e <= 0) {
    if (e < -10) return static_cast<uint16_t>(sign);
    const uint32_t m = mant | 0x00800000u;
    const uint32_t shift = static_cast<uint32_t>(14 - e);
    uint32_t res = m >> shift;
    const uint32_t rem = m & ((1u << shift) - 1u);
    const uint32_t half = 1u << (shift - 1u);
    if (rem > half || (rem == half && (res & 1u))) ++res;
    return static_cast<uint16_t>(sign | res);
  }
  uint32_t res = (static_cast<uint32_t>(e) << 10) | (mant >> 13);
  const uint32_t rem = mant & 0x1FFFu;
  if (rem > 0x1000u || (rem == 0x1000u && (res & 1u))) ++res;
  return static_cast<uint16_t>(sign | res);
}

DevMatrix upload_row_slice(const gguf::ModelFiles& mf, const gguf::TensorInfo* t,
                           int r0, int nr, int cols, const char* what, int /*n_threads*/ = 4,
                           bool convert_f32_to_f16 = false) {
  require_linear_type(t, what);
  if ((cols & 3) != 0) {
    fail("mistral5: linear weight '{}' ({}) cols={} must be divisible by 4", t->name, what, cols);
  }
  DevMatrix m;
  m.type = t->type;
  m.rows = nr;
  m.cols = cols;
  const uint64_t rb = row_bytes_checked(t->type, cols, what);
  if (r0 < 0 || nr <= 0 || static_cast<uint64_t>(r0 + nr) * rb > t->nbytes) {
    fail("mistral5: tensor '{}' ({}) byte size {} too small for rows [{}..{}) x cols {}",
         t->name, what, t->nbytes, r0, r0 + nr, cols);
  }
  m.bytes = static_cast<size_t>(nr) * static_cast<size_t>(rb);
  const uint8_t* src = mf.tensor_data(*t) + static_cast<size_t>(r0) * static_cast<size_t>(rb);
  std::vector<uint16_t> f16_tmp;
  const void* h_src = src;
  if (convert_f32_to_f16 && t->type == static_cast<uint32_t>(GgmlType::F32)) {
    const size_t n_elem = static_cast<size_t>(nr) * static_cast<size_t>(cols);
    f16_tmp.resize(n_elem);
    const float* fsrc = reinterpret_cast<const float*>(src);
    for (size_t i = 0; i < n_elem; ++i) f16_tmp[i] = host_f32_to_f16(fsrc[i]);
    m.bytes = n_elem * sizeof(uint16_t);
    m.type = static_cast<uint32_t>(GgmlType::F16);
    h_src = f16_tmp.data();
  }
  VX_CK_ALLOC(cudaMalloc(&m.ptr, m.bytes));
  try {
    VX_CK(cudaMemcpy(m.ptr, h_src, m.bytes, cudaMemcpyHostToDevice));
  } catch (...) {
    free_dev(m.ptr);
    throw;
  }
  return m;
}

DevMatrix upload_col_slice(const gguf::ModelFiles& mf, const gguf::TensorInfo* t,
                           int c0, int nc, int total_cols, int rows, const char* what, int /*n_threads*/ = 4) {
  require_linear_type(t, what);
  if ((nc & 3) != 0) {
    fail("mistral5: linear weight '{}' ({}) slice cols={} must be divisible by 4", t->name, what, nc);
  }
  DevMatrix m;
  m.type = t->type;
  m.rows = rows;
  m.cols = nc;
  const uint64_t full_rb = row_bytes_checked(t->type, total_cols, what);
  const uint64_t off_b = (c0 > 0) ? row_bytes_checked(t->type, c0, what) : 0ULL;
  const uint64_t slice_rb = row_bytes_checked(t->type, nc, what);
  if (c0 < 0 || nc <= 0 || rows <= 0 || c0 + nc > total_cols ||
      static_cast<uint64_t>(rows) * full_rb > t->nbytes) {
    fail("mistral5: tensor '{}' ({}) byte size {} too small for {} rows x cols [{}..{}) of {}",
         t->name, what, t->nbytes, rows, c0, c0 + nc, total_cols);
  }
  m.bytes = static_cast<size_t>(rows) * static_cast<size_t>(slice_rb);
  const uint8_t* src = mf.tensor_data(*t);
  std::vector<uint8_t> tmp(m.bytes);
  for (int r = 0; r < rows; ++r) {
    std::memcpy(tmp.data() + static_cast<size_t>(r) * static_cast<size_t>(slice_rb),
                src + static_cast<size_t>(r) * static_cast<size_t>(full_rb) + static_cast<size_t>(off_b),
                static_cast<size_t>(slice_rb));
  }
  VX_CK_ALLOC(cudaMalloc(&m.ptr, m.bytes));
  try {
    VX_CK(cudaMemcpy(m.ptr, tmp.data(), m.bytes, cudaMemcpyHostToDevice));
  } catch (...) {
    free_dev(m.ptr);
    throw;
  }
  return m;
}

float* upload_f32_slice(const std::vector<float>& vec, int off, int count) {
  if (off < 0 || count <= 0 || static_cast<size_t>(off) + static_cast<size_t>(count) > vec.size()) {
    fail("mistral5: f32 slice [{}..{}) out of bounds for vector of size {}", off, off + count, vec.size());
  }
  float* d = nullptr;
  VX_CK_ALLOC(cudaMalloc(&d, static_cast<size_t>(count) * sizeof(float)));
  try {
    VX_CK(cudaMemcpy(d, vec.data() + off, static_cast<size_t>(count) * sizeof(float), cudaMemcpyHostToDevice));
  } catch (...) {
    free_dev(reinterpret_cast<void*&>(d));
    throw;
  }
  return d;
}

float* upload_f32_tensor(const gguf::ModelFiles& mf, const gguf::TensorInfo* t, int off = 0, int count = -1) {
  const auto v = dequant_tensor_f32_host(mf, t);
  if (count < 0) count = static_cast<int>(v.size()) - off;
  if (off < 0 || count <= 0 || static_cast<size_t>(off) + static_cast<size_t>(count) > v.size()) {
    fail("mistral5: tensor '{}' has {} elements, cannot slice [{}..{})",
         t ? t->name : std::string("<null>"), v.size(), off, off + count);
  }
  return upload_f32_slice(v, off, count);
}

struct WideResWeights {
  float read_w[3] = {1.0f, 1.0f, 1.0f};
  float write_w[3] = {1.0f, 1.0f, 1.0f};
  float ret_w[3] = {1.0f, 1.0f, 1.0f};
};

WideResWeights precompute_wide_res(const gguf::ModelFiles& mf, const std::string& prefix,
                                   const std::string& base, float max_forget) {
  WideResWeights w;
  const auto r_raw = dequant_tensor_f32_host(mf, find_role(mf, prefix, base + "_wide_res_read"));
  const auto w_raw = dequant_tensor_f32_host(mf, find_role(mf, prefix, base + "_wide_res_write"));
  const auto ret_raw = dequant_tensor_f32_host(mf, find_role(mf, prefix, base + "_wide_res_retention"));
  if (r_raw.size() < 3 || w_raw.size() < 3 || ret_raw.size() < 3) {
    fail("mistral5: wide_res tensors '{}{}_wide_res_*' must have at least 3 elements (got {}, {}, {})",
         prefix, base, r_raw.size(), w_raw.size(), ret_raw.size());
  }
  for (int s = 0; s < 3; ++s) {
    w.read_w[s] = host_sigmoid(r_raw[static_cast<size_t>(s)]);
    w.write_w[s] = 2.0f * host_sigmoid(w_raw[static_cast<size_t>(s)]);
    w.ret_w[s] = 1.0f - max_forget * host_sigmoid(-ret_raw[static_cast<size_t>(s)]);
  }
  return w;
}

WideResWeights precompute_wide_res_fitq1(const fitq::FitqFile& ff, const std::string& prefix,
                                         const std::string& conn, float max_forget) {
  WideResWeights w;
  const auto r_raw = decode_fitq1_f32_host(ff, prefix + conn + ".reader.read_logit");
  const auto w_raw = decode_fitq1_f32_host(ff, prefix + conn + ".writer.write_logit");
  const auto ret_raw = decode_fitq1_f32_host(ff, prefix + conn + ".writer.discount.retention_logit");
  if (r_raw.size() < 3 || w_raw.size() < 3 || ret_raw.size() < 3) {
    fail("mistral5 fitq1: wide_res tensors '{}{}.*' must have at least 3 elements (got {}, {}, {})",
         prefix, conn, r_raw.size(), w_raw.size(), ret_raw.size());
  }
  for (int s = 0; s < 3; ++s) {
    w.read_w[s] = host_sigmoid(r_raw[static_cast<size_t>(s)]);
    w.write_w[s] = 2.0f * host_sigmoid(w_raw[static_cast<size_t>(s)]);
    w.ret_w[s] = 1.0f - max_forget * host_sigmoid(-ret_raw[static_cast<size_t>(s)]);
  }
  return w;
}

float* upload_fitq1_f32_tensor(const fitq::FitqFile& ff, const std::string& name, int off = 0, int count = -1) {
  const auto v = decode_fitq1_f32_host(ff, name);
  if (count < 0) count = static_cast<int>(v.size()) - off;
  if (off < 0 || count <= 0 || static_cast<size_t>(off) + static_cast<size_t>(count) > v.size()) {
    fail("mistral5 fitq1: tensor '{}' has {} elements, cannot slice [{}..{})", name, v.size(), off, off + count);
  }
  return upload_f32_slice(v, off, count);
}

// Fast zero-dependency parser for optional Morrowmake fitq_stats.json activation counts `n`.
// Returns flat [n_layer * E] popularity counts (all 0 if file missing or unreadable).
std::vector<uint64_t> parse_fitq1_expert_popularity(const std::filesystem::path& stats_path,
                                                    const std::string& lpfx, const std::string& epfx,
                                                    int n_layer, int E) {
  std::vector<uint64_t> pop(static_cast<size_t>(n_layer) * static_cast<size_t>(E), 0ULL);
  std::error_code ec;
  if (!std::filesystem::is_regular_file(stats_path, ec) || ec) return pop;
  const uint64_t fsz = std::filesystem::file_size(stats_path, ec);
  if (ec || fsz == 0 || fsz > (64ULL << 20)) return pop;
  std::ifstream in(stats_path, std::ios::binary);
  if (!in) return pop;
  std::string buf(static_cast<size_t>(fsz), '\0');
  if (!in.read(buf.data(), static_cast<std::streamsize>(fsz))) return pop;

  const std::string key_head = "\"" + lpfx;
  const std::string mid = "." + epfx + ".";
  const std::string tail = ".down\":{";
  size_t pos = 0;
  while ((pos = buf.find(key_head, pos)) != std::string::npos) {
    pos += key_head.size();
    size_t p = pos;
    int L = 0;
    bool has_l = false;
    while (p < buf.size() && buf[p] >= '0' && buf[p] <= '9') {
      L = L * 10 + (buf[p] - '0');
      has_l = true;
      ++p;
      if (L >= n_layer) break;
    }
    if (!has_l || L < 0 || L >= n_layer) continue;
    if (p + mid.size() > buf.size() || buf.compare(p, mid.size(), mid) != 0) continue;
    p += mid.size();
    int ei = 0;
    bool has_e = false;
    while (p < buf.size() && buf[p] >= '0' && buf[p] <= '9') {
      ei = ei * 10 + (buf[p] - '0');
      has_e = true;
      ++p;
      if (ei >= E) break;
    }
    if (!has_e || ei < 0 || ei >= E) continue;
    if (p + tail.size() > buf.size() || buf.compare(p, tail.size(), tail) != 0) continue;
    const size_t obj_beg = p + tail.size();
    const size_t obj_end = buf.find('}', obj_beg);
    if (obj_end == std::string::npos) break;
    const size_t n_pos = buf.find("\"n\":", obj_beg);
    if (n_pos != std::string::npos && n_pos < obj_end) {
      size_t q = n_pos + 4;
      while (q < obj_end && (buf[q] == ' ' || buf[q] == '\t')) ++q;
      uint64_t cnt = 0;
      while (q < obj_end && buf[q] >= '0' && buf[q] <= '9') {
        cnt = cnt * 10ULL + static_cast<uint64_t>(buf[q] - '0');
        ++q;
      }
      pop[static_cast<size_t>(L) * static_cast<size_t>(E) + static_cast<size_t>(ei)] = cnt;
    }
    pos = obj_end + 1;
  }
  return pop;
}

// Per-layer routed expert weights on one rank (EP slice [e0, e1)).
struct MoeLayerWeights {
  struct Fitq1ExpMeta {
    uint8_t code = 0;
    float unit = 0.0f;
    int32_t c256 = 0;
    uint16_t rot_in = 1;
    uint16_t rot_out = 1;
    size_t blob_bytes = 0;
    size_t off_s_row = 0;
    size_t off_out_signs = 0;
    size_t off_sign_in = 0;
    size_t slab_off = 0;
  };

  float* ffn_norm = nullptr;
  float* sc_norm = nullptr;
  DevMatrix gate_inp;     // [512, D] F32/BF16/F16
  float* exp_bias = nullptr;  // [512] F32
  DevMatrix routed_down;  // [768, D] Q8_0 or FITQ1 plain8/packed
  float* routed_norm = nullptr;  // [768] F32
  DevMatrix routed_up;    // [D, 768] Q8_0 or FITQ1 plain8/packed
  DevMatrix sh_up;        // [SF_l, D] Q8_0 or FITQ1 packed
  DevMatrix sh_down;      // [D, SF_l] Q8_0 or FITQ1 packed

  bool is_fitq1 = false;
  const uint32_t* fitq1_up_sign_in = nullptr;
  int fitq1_up_rot_in = 1;
  std::vector<Fitq1ExpMeta> fitq1_up_meta;
  std::vector<Fitq1ExpMeta> fitq1_dn_meta;
  std::vector<const fitq::TensorRecord*> fitq1_up_recs;
  std::vector<const fitq::TensorRecord*> fitq1_dn_recs;
  std::vector<const fitq::TensorRecord*> fitq1_dn_srecs;
  fitq1::Fitq1ExpertDesc* d_fitq1_all_up = nullptr;
  fitq1::Fitq1ExpertDesc* d_fitq1_all_dn = nullptr;

  uint32_t ftype_up = 0;
  uint32_t ftype_down = 0;
  size_t up_exp_bytes = 0;
  size_t down_exp_bytes = 0;
  int e0 = 0;
  int E_l = 0;
  int n_res = 0;          // static prefix [0, n_res) or dynamic LRU slot count when lru_enabled
  uint8_t* d_up_slab = nullptr;
  uint8_t* d_down_slab = nullptr;
  uint8_t* h_up_slab = nullptr;
  uint8_t* h_down_slab = nullptr;
  bool h_pinned = false;
  bool h_owned = false;

  // Dynamic zero-copy LRU VRAM expert cache (active for partially resident FITQ 1.0 layers: 0 < n_res < E_l)
  bool lru_enabled = false;
  std::vector<int32_t> slot_of_exp;  // [E_l]: VRAM slot in [0..n_res) or -1 if currently offloaded
  std::vector<int32_t> exp_of_slot;  // [n_res]: local expert le occupying VRAM slot s
  std::vector<uint64_t> slot_lru;    // [n_res]: last-access tick of VRAM slot s
  uint64_t lru_clock = 0;
  uint64_t verify_step = 0;
  std::vector<uint64_t> verify_miss_tick;  // [E_l]: last verify_step where le had a 1-off draft miss
  std::vector<size_t> h_off_up;      // [E_l]: byte offset in h_up_slab, or SIZE_MAX if not stored in h_up_slab
  std::vector<size_t> h_off_dn;      // [E_l]: byte offset in h_down_slab, or SIZE_MAX if not stored in h_down_slab

  const uint8_t* dev_up(int le) const {
    if (!d_up_slab) return nullptr;
    if (lru_enabled) {
      const int32_t s = slot_of_exp[static_cast<size_t>(le)];
      return (s >= 0) ? (d_up_slab + static_cast<size_t>(s) * up_exp_bytes) : nullptr;
    }
    if (le >= n_res) return nullptr;
    return is_fitq1 ? (d_up_slab + fitq1_up_meta[static_cast<size_t>(le)].slab_off)
                    : (d_up_slab + static_cast<size_t>(le) * up_exp_bytes);
  }
  const uint8_t* dev_down(int le) const {
    if (!d_down_slab) return nullptr;
    if (lru_enabled) {
      const int32_t s = slot_of_exp[static_cast<size_t>(le)];
      return (s >= 0) ? (d_down_slab + static_cast<size_t>(s) * down_exp_bytes) : nullptr;
    }
    if (le >= n_res) return nullptr;
    return is_fitq1 ? (d_down_slab + fitq1_dn_meta[static_cast<size_t>(le)].slab_off)
                    : (d_down_slab + static_cast<size_t>(le) * down_exp_bytes);
  }
  const uint8_t* host_up(int le) const {
    if (!h_up_slab) return nullptr;
    if (lru_enabled) {
      const size_t off = h_off_up[static_cast<size_t>(le)];
      return (off != std::numeric_limits<size_t>::max()) ? (h_up_slab + off) : nullptr;
    }
    if (le < n_res) return nullptr;
    return is_fitq1 ? (h_up_slab + fitq1_up_meta[static_cast<size_t>(le)].slab_off)
                    : (h_up_slab + static_cast<size_t>(le - n_res) * up_exp_bytes);
  }
  const uint8_t* host_down(int le) const {
    if (!h_down_slab) return nullptr;
    if (lru_enabled) {
      const size_t off = h_off_dn[static_cast<size_t>(le)];
      return (off != std::numeric_limits<size_t>::max()) ? (h_down_slab + off) : nullptr;
    }
    if (le < n_res) return nullptr;
    return is_fitq1 ? (h_down_slab + fitq1_dn_meta[static_cast<size_t>(le)].slab_off)
                    : (h_down_slab + static_cast<size_t>(le - n_res) * down_exp_bytes);
  }
};

fitq1::Fitq1ExpertDesc make_fitq1_exp_desc(const MoeLayerWeights::Fitq1ExpMeta& em,
                                           const uint8_t* dev_base,
                                           const uint32_t* shared_sign_in) {
  fitq1::Fitq1ExpertDesc d{};
  d.streams = reinterpret_cast<const uint32_t*>(dev_base);
  d.s_row = reinterpret_cast<const uint16_t*>(dev_base + em.off_s_row);
  d.out_signs = (em.rot_out > 1) ? reinterpret_cast<const uint32_t*>(dev_base + em.off_out_signs) : nullptr;
  if (em.rot_in > 1) {
    d.sign_in = (em.off_sign_in > 0) ? reinterpret_cast<const uint32_t*>(dev_base + em.off_sign_in)
                                     : shared_sign_in;
  }
  d.unit = em.unit;
  d.c256 = em.c256;
  d.code = em.code;
  d.rot_in = em.rot_in;
  d.rot_out = em.rot_out;
  return d;
}

void pack_fitq1_expert_blob(const fitq::FitqFile& ff, const fitq::TensorRecord& rec,
                            const fitq::TensorRecord* sign_in_rec,
                            const MoeLayerWeights::Fitq1ExpMeta& em, uint8_t* dst) {
  std::memcpy(dst, ff.part_data(rec.streams), static_cast<size_t>(rec.streams.nbytes));
  std::memcpy(dst + em.off_s_row, ff.part_data(rec.s_row), static_cast<size_t>(rec.s_row.nbytes));
  if (em.rot_out > 1 && rec.has_out_signs) {
    std::memcpy(dst + em.off_out_signs, ff.part_data(rec.out_signs), static_cast<size_t>(rec.out_signs.nbytes));
  }
  if (em.off_sign_in > 0 && sign_in_rec && sign_in_rec->has_bits) {
    std::memcpy(dst + em.off_sign_in, ff.part_data(sign_in_rec->bits), static_cast<size_t>(sign_in_rec->bits.nbytes));
  }
}

struct MqaLayerWeights {
  float* attn_norm = nullptr;
  DevMatrix attn_q;       // [Q_l * 256, D]
  DevMatrix attn_k;       // [256, D]
  DevMatrix attn_v;       // [256, D]
  DevMatrix attn_output;  // [D, Q_l * 256]
  DevMatrix idx_q_b;      // [512, D]
  DevMatrix idx_k;        // [128, D]
  DevMatrix idx_proj;     // [4, D]
  float* idx_q_norm_w = nullptr;
  float* idx_q_norm_b = nullptr;
  float* idx_k_norm_w = nullptr;
  float* idx_k_norm_b = nullptr;
};

struct GdpLayerWeights {
  float* attn_norm = nullptr;
  bool qkv_fused = false;
  bool qkv_gate_fused = false;  // true => qkv_w packs [q, k, v, attn_gate] = H_l * 768 rows
  DevMatrix qkv_w;        // [H_l * 768, D] when qkv_gate_fused, or [H_l * 704, D] when qkv_fused
  DevMatrix attn_q;       // fallback if mixed types
  DevMatrix attn_k;
  DevMatrix attn_v;
  DevMatrix attn_gate;    // [H_l * 64, D] (empty if qkv_gate_fused)
  DevMatrix ssm_out;      // [D, H_l * 64]
  bool ab_fused = false;  // true => ab_w packs [ssm_alpha, ssm_beta] = H_l * 4 rows
  DevMatrix ab_w;         // [H_l * 4, D] when ab_fused
  DevMatrix ssm_alpha;    // [H_l, D] (empty if ab_fused)
  DevMatrix ssm_beta;     // [H_l * 3, D] (empty if ab_fused)
  float* conv_w = nullptr;    // [H_l * 704, 4] F32
  float* ssm_a = nullptr;     // [H_l] F32
  float* dt_bias = nullptr;   // [H_l] F32
  float* ssm_norm = nullptr;  // [H_l * 64] F32
};

struct DenseFfnWeights {
  float* ffn_norm = nullptr;
  DevMatrix ffn_up;    // [F_l, D]
  DevMatrix ffn_down;  // [D, F_l]
};

struct LayerWeights {
  bool is_gdp = false;
  int mixer_idx = -1;  // index into gdp_layers or kv_layers
  model::FfnKind ffn_kind = model::FfnKind::None;
  WideResWeights attn_wr;
  WideResWeights ffn_wr;
  float sc_read_w[3] = {1.0f, 1.0f, 1.0f};
  GdpLayerWeights gdp;
  MqaLayerWeights mqa;
  DenseFfnWeights dense;
  MoeLayerWeights moe;
};

struct MtpWeights {
  bool loaded = false;
  float* norm_e = nullptr;
  float* norm_h = nullptr;
  DevMatrix proj;      // [D, 2*D]
  MqaLayerWeights mqa;
  MoeLayerWeights moe;
  float* final_norm = nullptr;
};

struct RankCtx {
  int rank = 0;
  int dev = 0;
  bool dev_initialized = false;
  cudaStream_t stream = nullptr;
  cudaStream_t copy_stream = nullptr;
  cudaEvent_t ar_ready[2] = {};
  cudaEvent_t ar_done[2] = {};
  cudaEvent_t copy_done[2] = {};
  cudaEvent_t stage_free[2] = {};
  cudaEvent_t emb_done = nullptr;
  cudaEvent_t warmup_h2d_done = nullptr;
  cudaEvent_t router_done = nullptr;
  kern::CublasCtx cublas{};

  // Per-rank shard ranges
  int h0 = 0, H_l = 0;
  int q0 = 0, Q_l = 0;
  int f0 = 0, F_l = 0;
  int sf0 = 0, SF_l = 0;
  int e0 = 0, E_l = 0;
  int v0 = 0, V_l = 0;

  // Weights
  std::vector<LayerWeights> layers;
  float* output_norm = nullptr;
  float readout_w[3] = {1.0f, 1.0f, 1.0f};
  DevMatrix lm_head;  // [V_l, D]
  MtpWeights mtp;

  // Per-slot state pools
  float* d_gdp_S = nullptr;         // [max_req, n_gdp, H_l, 64, 128]
  float* d_gdp_conv = nullptr;      // [max_req, n_gdp, 3, H_l * 704]
  void* d_kv_k = nullptr;           // [max_req, n_mqa, max_ctx, 256] (7-mode KvMode)
  void* d_kv_v = nullptr;           // [max_req, n_mqa, max_ctx, 256]
  void* d_kv_k_scale = nullptr;     // optional scale pool for Int8 / K8V4 / Q4
  void* d_kv_v_scale = nullptr;     // optional scale pool for Int8 / K16V8 / K8V4 / Q4
  void* d_idx_k = nullptr;          // [max_req, n_mqa, max_ctx, 128] (F32 when KvMode::F32, else F16)
  float* d_slot_h_final = nullptr;  // [max_req, D]
  float* d_slot_h_mtp = nullptr;    // [max_req, D]
  void* d_mtp_kv_k = nullptr;       // [max_req, 1, max_ctx, 256]
  void* d_mtp_kv_v = nullptr;       // [max_req, 1, max_ctx, 256]
  void* d_mtp_kv_k_scale = nullptr;
  void* d_mtp_kv_v_scale = nullptr;
  void* d_mtp_idx_k = nullptr;      // [max_req, 1, max_ctx, 128]

  // Speculative verify temporary state pools (sized for max_verify_chains * max_chain_len)
  int max_ver_chains = 0;
  float* d_gdp_S_ver = nullptr;     // [max_ver_chains, kMaxVerifyChain, n_gdp, H_l, 64, 128]
  float* d_gdp_conv_ver = nullptr;  // [max_ver_chains, kMaxVerifyChain, n_gdp, 3, H_l * 704]
  float* d_h_final_ver = nullptr;   // [max_ver_chains * kMaxVerifyChain, D]

  // Activation scratch buffers (sized for max_buf_rows = max(max_rows, prefill_chunk))
  int buf_rows = 0;
  float* d_emb = nullptr;           // [buf_rows, D]
  float* d_streams = nullptr;       // [buf_rows, 3, D]
  float* d_x_mix = nullptr;         // [buf_rows, D]
  float* d_x_sc = nullptr;          // [buf_rows, D]
  float* d_x_ffn = nullptr;         // [buf_rows, D]
  float* d_qkv = nullptr;           // [buf_rows, H_l * 704]
  float* d_qkv_conv = nullptr;      // [buf_rows, H_l * 704]
  float* d_z_gate = nullptr;        // [buf_rows, H_l * 64]
  float* d_a_buf = nullptr;         // [buf_rows, H_l]
  float* d_b_buf = nullptr;         // [buf_rows, H_l * 3]
  float* d_u_gdp = nullptr;         // [buf_rows, H_l * 64]
  float* d_q_mqa = nullptr;         // [buf_rows, Q_l * 256]
  float* d_k_mqa = nullptr;         // [buf_rows, 256]
  float* d_v_mqa = nullptr;         // [buf_rows, 256]
  float* d_attn_out = nullptr;      // [buf_rows, Q_l * 256]
  float* d_k_idx_raw = nullptr;     // [buf_rows, 128]
  float* d_k_idx = nullptr;         // [buf_rows, 128]
  float* d_q_ln = nullptr;          // [buf_rows, D]
  float* d_idx_q = nullptr;         // [buf_rows, 512]
  float* d_idx_w = nullptr;         // [buf_rows, 4]
  int dsa_scores_rows_cap = 0;         // bounded tile rows for d_idx_scores (pre-allocated before expert load)
  float* d_idx_scores = nullptr;       // [dsa_scores_rows_cap, max_ctx] fixed-address pre-allocated DSA scores
  int32_t* d_idx_topk = nullptr;       // [buf_rows, idx_topk] fixed-address pre-allocated DSA topk
  float* d_split_attn = nullptr;    // [min(buf_rows, 64), 16, Q_l, 258]
  float* d_ff_h = nullptr;          // [buf_rows, max(F_l, SF_l)]
  float* d_router_logits = nullptr; // [buf_rows, E]
  int32_t* d_top_ids = nullptr;     // [buf_rows, K_top]
  float* d_top_w = nullptr;         // [buf_rows, K_top]
  float* d_z_in = nullptr;          // [buf_rows, D_lat]
  float* d_z_norm = nullptr;        // [buf_rows, D_lat]
  float* d_u_routed = nullptr;      // [buf_rows, D]
  float* d_h_final = nullptr;       // [buf_rows, D]
  float* d_mtp_cat = nullptr;       // [buf_rows, 2 * D]
  float* d_mtp_x = nullptr;         // [buf_rows, D]
  float* d_mtp_res = nullptr;       // [buf_rows, D]
  float* d_ar_buf = nullptr;        // [buf_rows, D_lat + D]
  __half* d_ar_f16[2] = {};         // [buf_rows, D_lat + D]
  float* d_ar_f32[2] = {};          // [buf_rows, D_lat + D]
  void* d_q8_x = nullptr;           // [buf_rows, max_K / 32 * 36]
  float* d_wy_ws = nullptr;         // GDP WY workspace (allocated lazily on first prefill)
  size_t wy_ws_floats = 0;

  // MoE execution scratch (FitqAct128 = 144 B/128 elems == 4 x 36 B Q8_0 act blocks!)
  kern::FitqAct128* d_z_xq = nullptr;  // [buf_rows, D_lat / 128]
  float* d_z_rot_f32 = nullptr;        // [buf_rows, D_lat] (exact mode)
  float* d_exp_h = nullptr;            // [max_batch_cells, exp_ff]
  kern::FitqAct128* d_exp_hq = nullptr; // [max_batch_cells, exp_ff / 128]
  float* d_exp_h_rot = nullptr;       // [max_batch_cells, exp_ff] (exact mode)
  float* d_exp_cell_out = nullptr;    // [det_cells_cap, D_lat]
  int max_cells_cap = 0;
  int det_cells_cap = 0;
  uint64_t* d_exp_ptrs_up = nullptr;
  uint64_t* d_exp_ptrs_down = nullptr;
  int32_t* d_exp_starts = nullptr;
  int32_t* d_exp_cell_row = nullptr;
  float* d_exp_cell_w = nullptr;
  int32_t* d_exp_counts = nullptr;    // [2] = {ng, n_cells} (GPU-side resident MoE!)

  // Zero-fence LL8 Direct-PUSH AllReduce ring & epoch counter
  uint2* d_ll8_ring = nullptr;        // [4][W][ll8_stride] (VRAM if p2p_all, mapped host ptr if host ring)
  bool owns_ll8_ring = false;
  uint32_t* d_ll8_epoch = nullptr;    // [1] monotonically incremented inside graph / pass

  // Fused Q8_0 LM head argmax Stage-1 block scratch ([16, 1024])
  float* d_lm_blk_val = nullptr;
  int32_t* d_lm_blk_idx = nullptr;

  // S3 Offload double-buffered staging slots in VRAM (only allocated when offloading active)
  int stage_slots_per_buf = 0;
  uint8_t* d_stage_up[2] = {};
  uint8_t* d_stage_down[2] = {};
  uint8_t* h_stage_up[2] = {};    // Optional pinned host bounce buffers for zero-duplicate FITQ 1.0 mmap offload
  uint8_t* h_stage_down[2] = {};

  // Native FITQ 1.0 per-rank resources (allocated only when mf->is_fitq())
  std::map<std::string, uint32_t*> d_fitq1_signs;
  fitq1::Fitq1ActScratch fitq1_act{};
  fitq1::Fitq1ExpertDesc* d_fitq1_act_up = nullptr;
  fitq1::Fitq1ExpertDesc* d_fitq1_act_dn = nullptr;
  int8_t* d_fitq1_z_i8 = nullptr;
  float* d_fitq1_z_scale = nullptr;
  int32_t* d_fitq1_z_sum = nullptr;
  int8_t* d_fitq1_exp_i8 = nullptr;
  float* d_fitq1_exp_scale = nullptr;
  int32_t* d_fitq1_exp_sum = nullptr;
  float* d_fitq1_cell_tmp = nullptr;

  // Small metadata, logits, and zero-copy GPU Top-K / grammar / penalty buffers
  int32_t* d_slot_ids = nullptr;
  int32_t* d_pos_ids = nullptr;
  int32_t* d_chain_slots = nullptr;
  int32_t* d_chain_offs = nullptr;
  int32_t* d_chain_lens = nullptr;
  float* d_logits = nullptr;        // [logits_rows_cap, V_l]
  int logits_rows_cap = 0;
  float* d_argmax_val = nullptr;    // [buf_rows]
  int32_t* d_argmax_idx = nullptr;  // [buf_rows]
  uint32_t* d_mask_words = nullptr;         // [kLl8MaxRows, mask_stride_words]
  kern::M5PenaltyDesc* d_pen_desc = nullptr;  // [kLl8MaxRows]
  float* d_topk_vals = nullptr;             // [kLl8MaxRows, kMaxGpuTopK]
  int32_t* d_topk_ids = nullptr;            // [kLl8MaxRows, kMaxGpuTopK]
  int32_t* d_topk_cnt = nullptr;            // [kLl8MaxRows]
  float* d_trace7 = nullptr;        // [7]

  // Pinned host buffers for low-latency H2D/D2H
  int32_t* h_top_ids = nullptr;
  float* h_top_w = nullptr;
  float* h_ar_buf = nullptr;
  float* h_argmax_val = nullptr;
  int32_t* h_argmax_idx = nullptr;
  float* h_topk_vals = nullptr;
  int32_t* h_topk_ids = nullptr;
  int32_t* h_topk_cnt = nullptr;
};

struct SlotMeta {
  bool active = false;
  int pos = 0;
  int mtp_draft_pos = 0;
  int mtp_kv_pos = 0;
  bool has_h_final = false;
};

struct HostSnapshot {
  int pos = 0;
  bool has_h_final = false;
  // Per-rank flat copies of live slot state (GDP S, conv, KV K/V + scales, Idx K, h_final, MTP KV + scales)
  std::vector<std::vector<uint8_t>> gdp_S;
  std::vector<std::vector<uint8_t>> gdp_conv;
  std::vector<uint8_t> kv_k;
  std::vector<uint8_t> kv_v;
  std::vector<uint8_t> kv_k_scale;
  std::vector<uint8_t> kv_v_scale;
  std::vector<uint8_t> idx_k;
  std::vector<uint8_t> h_final;
  std::vector<uint8_t> mtp_kv_k;
  std::vector<uint8_t> mtp_kv_v;
  std::vector<uint8_t> mtp_kv_k_scale;
  std::vector<uint8_t> mtp_kv_v_scale;
  std::vector<uint8_t> mtp_idx_k;
};

constexpr int kLl8MaxRows = 16;
constexpr int kMaxGpuTopK = 128;

enum class FastPassKind : int {
  Decode = 0,
  Verify = 1,
  MtpTrunk = 2,
  MtpSelf = 3,
  MtpWarmupVer = 4,
  MtpWarmupSlot = 5,
};

struct GraphKey {
  int kind = 0;
  int R = 0;
  int n_chains = 0;
  int sparse = 0;
  int want_logits = 0;
  int has_mask = 0;
  bool operator<(const GraphKey& o) const {
    if (kind != o.kind) return kind < o.kind;
    if (R != o.R) return R < o.R;
    if (n_chains != o.n_chains) return n_chains < o.n_chains;
    if (sparse != o.sparse) return sparse < o.sparse;
    if (want_logits != o.want_logits) return want_logits < o.want_logits;
    return has_mask < o.has_mask;
  }
};

struct GraphEntry {
  cudaGraphExec_t exec[kMaxWorld] = {};
};

}  // namespace

struct Mistral5Engine::Impl {
  const gguf::ModelFiles* mf = nullptr;
  model::HParams hp{};
  std::vector<model::LayerKind> kinds;
  std::vector<model::FfnKind> ffn_kinds;
  Mistral5Config cfg;
  EngineInfo info{};
  EngineStats st{};

  int W = 1;
  int n_gdp = 0;
  int n_mqa = 0;
  int n_moe = 0;
  int D = 3072;
  int V = 262144;
  int D_lat = 768;
  int E = 512;
  int K_top = 10;
  int exp_ff = 4096;
  int shared_ff = 4096;
  int dense_ff = 12288;
  int H_gdp = 24;
  int H_q = 16;
  int idx_H = 4;
  int idx_D = 128;
  int idx_topk = 2048;
  float rms_eps = 1e-5f;
  float ln_eps = 1e-6f;
  float clamp_c = 16.0f;
  float routed_scale = 3.16f;
  float max_forget = 0.1f;
  float decay_min = 0.0f;
  bool weights_norm = true;
  bool bias_in_logits = false;
  bool kv_is_f32 = false;
  bool p2p_all = false;
  bool p2p_nvlink = false;
  int p2p_root = 0;
  bool trace_on = false;
  bool prof_on = false;
  bool emb_inflight = false;
  bool low_vram = false;
  struct ProfAcc {
    double wide_res = 0, gdp_proj = 0, gdp_ssm = 0, mqa_proj = 0, mqa_attn = 0;
    double dense_ffn = 0, moe_route = 0, moe_shared = 0, moe_exp = 0, allreduce = 0, lm_head = 0;
    int calls = 0;
    void reset() { *this = {}; }
  } prof{};
  cudaEvent_t prof_e0 = nullptr, prof_e1 = nullptr;
  int ar_parity = 0;
  bool ar_buf_in_use[2] = {false, false};
  bool host_ar_bcast_inflight = false;
  bool all_resident = false;
  bool ll8_enabled = false;
  bool ll8_is_host = false;
  bool ll8_use_f16 = false;
  bool router_f16 = false;
  bool graphs_enabled = false;
  uint2* h_ll8_ring = nullptr;
  size_t ll8_stride = 0;
  kern::Ll8Peers8 ll8_peers{};
  int cur_sync_id = 0;
  int ll8_next_slot = 0;
  bool ll8_eager_pending = false;
  std::map<GraphKey, GraphEntry> graph_cache;

  // Host token embedding table (zero VRAM!) & pinned host staging buffers
  const uint8_t* h_tok_embd = nullptr;
  uint32_t tok_embd_type = 0;
  uint64_t tok_embd_row_bytes = 0;
  const fitq::TensorRecord* fitq_tok_embd = nullptr;
  float* h_emb_pinned = nullptr;
  float* h_warmup_emb_pinned = nullptr;        // [kLl8MaxRows * D] dedicated async MTP warmup staging
  int32_t* h_warmup_meta_pinned = nullptr;     // [2 * kLl8MaxRows] dedicated async MTP warmup slot/pos staging
  bool warmup_h2d_inflight = false;
  int mask_stride_words = 0;
  int32_t* h_meta_pinned = nullptr;            // [5 * kLl8MaxRows] pinned step metadata (sids/pids/ch_*)
  uint32_t* h_mask_pinned = nullptr;           // [kLl8MaxRows * mask_stride_words] pinned grammar bitmasks
  kern::M5PenaltyDesc* h_pen_pinned = nullptr;  // [kLl8MaxRows] pinned penalty descriptors
  int load_threads = 4;

  // Optional sidecar MTP file
  std::unique_ptr<gguf::ModelFiles> mtp_mf;

  std::vector<RankCtx> ranks;
  std::vector<SlotMeta> slots;
  std::map<int64_t, HostSnapshot> snaps;
  int64_t next_snap_id = 1;

  // Cached last verify metadata for commit_chains
  std::vector<int32_t> last_ver_slots;
  std::vector<int32_t> last_ver_offs;
  std::vector<int32_t> last_ver_lens;

  Impl(const gguf::ModelFiles& mf_in, const model::ModelBinding& mb_in, const Mistral5Config& cfg_in)
      : mf(&mf_in), hp(mb_in.hp), kinds(mb_in.kinds), ffn_kinds(mb_in.ffn_kinds), cfg(cfg_in) {}

  void init() {
    const auto t_load0 = std::chrono::steady_clock::now();
    if (!hp.is_mistral5()) fail("mistral5: model architecture '{}' is not mistral5", hp.arch);
    if (hp.n_layer < 1 || hp.n_layer > 256) {
      fail("mistral5: block_count {} out of supported range [1..256]", hp.n_layer);
    }
    if (static_cast<int>(kinds.size()) != hp.n_layer || static_cast<int>(ffn_kinds.size()) != hp.n_layer) {
      fail("mistral5: layer kind arrays ({}, {}) do not match block_count {}",
           kinds.size(), ffn_kinds.size(), hp.n_layer);
    }

    D = hp.n_embd;
    V = hp.effective_vocab();
    D_lat = hp.moe_latent_dim > 0 ? hp.moe_latent_dim : D;
    E = hp.n_expert > 0 ? hp.n_expert : 512;
    K_top = hp.n_expert_used > 0 ? hp.n_expert_used : 10;
    exp_ff = hp.expert_ff > 0 ? hp.expert_ff : 4096;
    shared_ff = hp.shared_ff > 0 ? hp.shared_ff : 4096;
    dense_ff = hp.dense_ff > 0 ? hp.dense_ff : 12288;
    H_gdp = hp.ssm_dt_rank > 0 ? hp.ssm_dt_rank : 24;
    H_q = hp.n_head > 0 ? hp.n_head : 16;
    idx_H = hp.indexer_heads > 0 ? hp.indexer_heads : 4;
    idx_D = hp.indexer_key_length > 0 ? hp.indexer_key_length : 128;
    idx_topk = hp.indexer_top_k > 0 ? hp.indexer_top_k : 2048;
    rms_eps = hp.rms_eps > 0.0 ? static_cast<float>(hp.rms_eps) : 1e-5f;
    ln_eps = hp.norm_eps > 0.0 ? static_cast<float>(hp.norm_eps) : 1e-6f;
    clamp_c = static_cast<float>(hp.relu_sqr_clamp);
    routed_scale = static_cast<float>(hp.routed_scale);
    max_forget = static_cast<float>(hp.wide_res_max_forget);
    decay_min = static_cast<float>(hp.ssm_decay_min);
    weights_norm = hp.expert_weights_norm;
    bias_in_logits = hp.expert_bias_in_logits;

    if (cfg.exact_mode) cfg.kv_mode = KvMode::F32;
    kv_is_f32 = (cfg.kv_mode == KvMode::F32);
    if (cfg.devices.empty()) cfg.devices = {0};
    W = static_cast<int>(cfg.devices.size());
    if (W < 1 || W > kMaxWorld) fail("mistral5: device count {} out of supported range [1..{}]", W, kMaxWorld);
    cfg.max_requests = std::max(1, cfg.max_requests);
    cfg.max_context = std::max(64, cfg.max_context);
    cfg.max_rows = std::max(16, cfg.max_rows);
    cfg.prefill_chunk = std::clamp(cfg.prefill_chunk, 64, 2048);

    const char* trace_env = std::getenv("VX_M5_TRACE");
    trace_on = cfg.trace_layers || (trace_env && *trace_env && std::atoi(trace_env) != 0);
    const char* prof_env = std::getenv("VX_M5_PROF");
    prof_on = (prof_env && *prof_env && std::atoi(prof_env) != 0);
    const char* ll8_f16_env = std::getenv("VX_M5_LL8_F16");
    ll8_use_f16 = !det_mode() && (ll8_f16_env && *ll8_f16_env && std::atoi(ll8_f16_env) != 0);
    const char* router_f32_env = std::getenv("VX_M5_ROUTER_F32");
    router_f16 = !det_mode() && !(router_f32_env && *router_f32_env && std::atoi(router_f32_env) != 0);

    const unsigned hw = std::thread::hardware_concurrency();
    load_threads = cfg.load_threads > 0 ? cfg.load_threads : static_cast<int>(std::clamp<unsigned>(hw ? hw : 4, 1, 16));

    // Count layer types
    n_gdp = 0;
    n_mqa = 0;
    n_moe = 0;
    int n_dense_cnt = 0;
    for (int l = 0; l < hp.n_layer; ++l) {
      if (kinds[static_cast<size_t>(l)] == model::LayerKind::GDN) ++n_gdp;
      else ++n_mqa;
      if (ffn_kinds[static_cast<size_t>(l)] == model::FfnKind::MoE) ++n_moe;
      else if (ffn_kinds[static_cast<size_t>(l)] == model::FfnKind::DenseReLU2) ++n_dense_cnt;
    }

    // Auto-discover or open MTP sidecar GGUF before validating MTP-dependent kernel bounds
    std::string resolved_mtp;
    if (cfg.draft_depth > 0 && cfg.drafter_path != "none" && cfg.drafter_path != "off") {
      auto try_open_mtp = [&](const std::filesystem::path& p, bool warn_on_fail) -> bool {
        try {
          auto opened = std::make_unique<gguf::ModelFiles>(gguf::ModelFiles::open(p));
          const auto* ma = opened->kv("general.architecture");
          if (ma && ma->as_string() == "mistral5_mtp") {
            mtp_mf = std::move(opened);
            resolved_mtp = platform::path_to_utf8(p);
            return true;
          }
          if (warn_on_fail) {
            std::fprintf(stderr, "mistral5: note: ignoring drafter '%s' (arch is not mistral5_mtp)\n",
                         platform::path_to_utf8(p).c_str());
          }
        } catch (const std::exception& e) {
          if (warn_on_fail) {
            std::fprintf(stderr, "mistral5: note: could not open MTP drafter '%s': %s\n",
                         platform::path_to_utf8(p).c_str(), e.what());
          }
        }
        return false;
      };

      auto verify_fitq_single_path = [&](const std::filesystem::path& p) {
        if (!mf->is_fitq() || !mf->fitq()) return;
        std::error_code ec, sec;
        const auto fitq_dir = std::filesystem::weakly_canonical(mf->fitq()->folder(), ec);
        const auto base_dir = ec ? mf->fitq()->folder() : fitq_dir;
        const auto p_canon = std::filesystem::weakly_canonical(p, sec);
        const auto p_eff = sec ? p : p_canon;
        const auto rel = p_eff.lexically_relative(base_dir);
        if (!rel.empty() && !rel.is_absolute() && rel.begin()->string() != "..") {
          std::string rel_u8 = platform::path_to_utf8(rel);
          std::replace(rel_u8.begin(), rel_u8.end(), '\\', '/');
          mf->fitq()->verify_used_source_file(rel_u8);
        }
      };
      auto verify_fitq_companion_path = [&](const std::filesystem::path& p) {
        verify_fitq_single_path(p);
        // If p is a split GGUF shard ("<stem>-DDDDD-of-NNNNN.gguf"), also verify sibling shards before opening
        // so a header-corrupted sibling shard registered in meta.source_files is never silently skipped.
        const std::string fn = platform::path_to_utf8(p.filename());
        if (fn.size() > 20 && fn.ends_with(".gguf")) {
          const size_t n = fn.size();
          const bool fmt_ok = (fn[n - 20] == '-') && (fn.compare(n - 14, 4, "-of-") == 0);
          bool digits_ok = fmt_ok;
          for (size_t i = n - 19; digits_ok && i < n - 14; ++i) digits_ok = std::isdigit(static_cast<unsigned char>(fn[i])) != 0;
          for (size_t i = n - 10; digits_ok && i < n - 5; ++i) digits_ok = std::isdigit(static_cast<unsigned char>(fn[i])) != 0;
          if (digits_ok) {
            const int count = std::stoi(fn.substr(n - 10, 5));
            const std::string stem = fn.substr(0, n - 20);
            for (int k = 1; k <= count && k <= 256; ++k) {
              char tail[32];
              std::snprintf(tail, sizeof(tail), "-%05d-of-%05d.gguf", k, count);
              verify_fitq_single_path(p.parent_path() / platform::utf8_path(stem + tail));
            }
          }
        }
      };

      if (!cfg.drafter_path.empty()) {
        const auto cand = platform::utf8_path(cfg.drafter_path);
        verify_fitq_companion_path(cand);
        (void)try_open_mtp(cand, true);
      } else if (!hp.mtp_file.empty() && !mf->shards().empty()) {
        const auto dir = mf->shards()[0].path.parent_path();
        const auto cand = dir / platform::utf8_path(hp.mtp_file);
        std::error_code ec;
        if (std::filesystem::is_regular_file(cand, ec) && !ec) {
          verify_fitq_companion_path(cand);
          (void)try_open_mtp(cand, true);
        }
      } else if (mf->is_fitq() && mf->fitq()) {
        // Deterministic FITQ 1.0 folder auto-discovery: prefer mtp.gguf, then sorted *mtp*.gguf
        std::vector<std::filesystem::path> cands;
        std::error_code ec;
        for (const auto& ent : std::filesystem::directory_iterator(mf->fitq()->folder(), ec)) {
          if (ec) break;
          if (!ent.is_regular_file(ec) || ec) continue;
          const auto p = ent.path();
          std::string fname = platform::path_to_utf8(p.filename());
          for (char& ch : fname) ch = static_cast<char>(std::tolower(static_cast<unsigned char>(ch)));
          if (fname.size() > 5 && fname.ends_with(".gguf") && fname.find("mtp") != std::string::npos) {
            cands.push_back(p);
          }
        }
        std::sort(cands.begin(), cands.end(), [](const std::filesystem::path& a, const std::filesystem::path& b) {
          std::string fa = platform::path_to_utf8(a.filename());
          std::string fb = platform::path_to_utf8(b.filename());
          for (char& ch : fa) ch = static_cast<char>(std::tolower(static_cast<unsigned char>(ch)));
          for (char& ch : fb) ch = static_cast<char>(std::tolower(static_cast<unsigned char>(ch)));
          const bool ae = (fa == "mtp.gguf");
          const bool be = (fb == "mtp.gguf");
          if (ae != be) return ae;
          return fa < fb;
        });
        for (const auto& p : cands) {
          verify_fitq_companion_path(p);
          if (try_open_mtp(p, false)) break;
        }
      }

      // Verify ALL shards of the selected MTP GGUF (single or split shards, explicit or auto-discovered)
      // that reside inside the FITQ model folder (propagating integrity errors outside any catch).
      if (mtp_mf && mf->is_fitq() && mf->fitq()) {
        for (const auto& sh : mtp_mf->shards()) {
          verify_fitq_companion_path(sh.path);
        }
      }
    }

    // Validate all model metadata bounds against fixed CUDA kernel array & sharding assumptions (P1-04)
    if (D < 4 || (D % 4) != 0) fail("mistral5: embedding_length {} must be >= 4 and divisible by 4", D);
    if (V < W) fail("mistral5: vocab size {} must be >= device count {}", V, W);
    if (hp.hc_count != 3) {
      fail("mistral5: unsupported wide_residual.stream_count={} (supported: 3)", hp.hc_count);
    }
    if (n_gdp > 0) {
      if (hp.ssm_conv_kernel != 4) {
        fail("mistral5: unsupported ssm.conv_kernel={} (supported: 4)", hp.ssm_conv_kernel);
      }
      if (hp.ssm_state != 128) {
        fail("mistral5: unsupported ssm.state_size={} (supported: 128)", hp.ssm_state);
      }
      if (hp.gdp_householder != 3) {
        fail("mistral5: unsupported gdp.householder_count={} (supported: 3)", hp.gdp_householder);
      }
      if (H_gdp < 1 || H_gdp > 512) {
        fail("mistral5: unsupported ssm.time_step_rank={} (supported: [1..512])", H_gdp);
      }
      if (hp.ssm_group > 0 && hp.ssm_group != H_gdp) {
        fail("mistral5: unsupported ssm.group_count={} (must equal ssm.time_step_rank={})", hp.ssm_group, H_gdp);
      }
      if (hp.ssm_inner > 0 && hp.ssm_inner != H_gdp * 64) {
        fail("mistral5: unsupported ssm.inner_size={} (must equal ssm.time_step_rank * 64 = {})",
             hp.ssm_inner, H_gdp * 64);
      }
      if (H_gdp < W) {
        fail("mistral5: ssm.time_step_rank {} must be >= device count {}", H_gdp, W);
      }
    }
    if (n_mqa > 0 || mtp_mf) {
      if (H_q < 1 || H_q > 32) {
        fail("mistral5: unsupported attention.head_count={} (supported: [1..32])", H_q);
      }
      if (hp.n_head_kv > 1) {
        fail("mistral5: unsupported attention.head_count_kv={} (supported: 1 for MQA)", hp.n_head_kv);
      }
      for (int l = 0; l < static_cast<int>(hp.head_count_kv_arr.size()); ++l) {
        const int kvh = hp.head_count_kv_arr[static_cast<size_t>(l)];
        if (kvh != 0 && kvh != 1) {
          fail("mistral5: layer {} has unsupported attention.head_count_kv={} (supported: 0 or 1)", l, kvh);
        }
      }
      if (hp.key_length != 256 || hp.value_length != 256) {
        fail("mistral5: unsupported MQA key_length={} value_length={} (supported: 256)",
             hp.key_length, hp.value_length);
      }
      if (idx_H < 1 || idx_H > 8) {
        fail("mistral5: unsupported attention.indexer.head_count={} (supported: [1..8])", idx_H);
      }
      if (idx_D != 128) {
        fail("mistral5: unsupported attention.indexer.key_length={} (supported: 128)", idx_D);
      }
      if (idx_topk < 1 || idx_topk > 262144) {
        fail("mistral5: unsupported attention.indexer.top_k={} (supported: [1..262144])", idx_topk);
      }
      if (H_q < W) {
        fail("mistral5: attention.head_count {} must be >= device count {}", H_q, W);
      }
    }
    if (n_dense_cnt > 0) {
      if (dense_ff < 32 || (dense_ff % 32) != 0) {
        fail("mistral5: feed_forward_length {} must be >= 32 and divisible by 32", dense_ff);
      }
      if ((dense_ff / 32) < W) {
        fail("mistral5: feed_forward_length {} too small to shard across {} devices", dense_ff, W);
      }
    }
    if (n_moe > 0 || mtp_mf) {
      if (E < 1 || E > 512) {
        fail("mistral5: unsupported expert_count={} (supported: [1..512])", E);
      }
      if (K_top < 1 || K_top > 32 || K_top > E) {
        fail("mistral5: unsupported expert_used_count={} for expert_count={} (supported: [1..min(32, E)])", K_top, E);
      }
      if (exp_ff < 128 || (exp_ff % 128) != 0) {
        fail("mistral5: expert_feed_forward_length {} must be >= 128 and divisible by 128", exp_ff);
      }
      if (D_lat < 128 || (D_lat % 128) != 0) {
        fail("mistral5: expert_latent_length {} must be >= 128 and divisible by 128", D_lat);
      }
      if (shared_ff < 32 || (shared_ff % 32) != 0) {
        fail("mistral5: expert_shared_feed_forward_length {} must be >= 32 and divisible by 32", shared_ff);
      }
      if ((shared_ff / 32) < W) {
        fail("mistral5: expert_shared_feed_forward_length {} too small to shard across {} devices", shared_ff, W);
      }
      if (E < W) {
        fail("mistral5: expert_count {} must be >= device count {}", E, W);
      }
    }

    // Bind host token_embd table (stays in mmap, zero VRAM)
    if (mf->is_fitq()) {
      const auto& ff = *mf->fitq();
      const std::string emb_name = ff.names().embedding.empty() ? "tok_embeddings.weight" : ff.names().embedding;
      fitq_tok_embd = &ff.require(emb_name);
      if (fitq_tok_embd->shape.size() != 2 || fitq_tok_embd->shape[0] < V || fitq_tok_embd->shape[1] != D) {
        fail("mistral5 fitq1: embedding '{}' shape invalid for vocab={} dim={}", emb_name, V, D);
      }
      if (fitq_tok_embd->kind == fitq::StorageKind::Int8Row) {
        if (!fitq_tok_embd->has_u8 || !fitq_tok_embd->has_scale) {
          fail("mistral5 fitq1: Int8Row embedding '{}' missing required u8/scale parts", emb_name);
        }
      } else if (fitq_tok_embd->kind == fitq::StorageKind::PackedRow) {
        if (!fitq_tok_embd->has_streams || !fitq_tok_embd->has_scale) {
          fail("mistral5 fitq1: PackedRow embedding '{}' missing required streams/scale parts", emb_name);
        }
      } else if (fitq_tok_embd->kind == fitq::StorageKind::Exact) {
        if (fitq_tok_embd->dtype != fitq::ExactDtype::F32 &&
            fitq_tok_embd->dtype != fitq::ExactDtype::BF16 &&
            fitq_tok_embd->dtype != fitq::ExactDtype::F16) {
          fail("mistral5 fitq1: unsupported exact embedding dtype '{}' for '{}' (supported: f32, bf16, f16)",
               fitq::exact_dtype_name(fitq_tok_embd->dtype), emb_name);
        }
        const uint64_t need_b = static_cast<uint64_t>(V) * static_cast<uint64_t>(D) *
                                fitq::exact_dtype_bytes(fitq_tok_embd->dtype);
        if (!fitq_tok_embd->has_data || fitq_tok_embd->data.nbytes < need_b) {
          fail("mistral5 fitq1: exact embedding '{}' data too small ({} < {})",
               emb_name, fitq_tok_embd->has_data ? fitq_tok_embd->data.nbytes : 0ULL, need_b);
        }
      } else {
        fail("mistral5 fitq1: unsupported embedding storage kind '{}' for '{}'",
             fitq::storage_kind_name(fitq_tok_embd->kind), emb_name);
      }
    } else {
      const auto* te = find_role(*mf, "", "token_embd");
      if (te->type != static_cast<uint32_t>(GgmlType::F32) && !quant::dequant_supported(te->type)) {
        fail("mistral5: unsupported token_embd type {} ({}) for '{}'", ggml_type_name(te->type), te->type, te->name);
      }
      h_tok_embd = mf->tensor_data(*te);
      tok_embd_type = te->type;
      tok_embd_row_bytes = row_bytes_checked(te->type, D, "token_embd");
      if (static_cast<uint64_t>(V) * tok_embd_row_bytes > te->nbytes) {
        fail("mistral5: token_embd '{}' byte size {} too small for vocab {} x dim {}",
             te->name, te->nbytes, V, D);
      }
    }

    // Detect low-VRAM devices (<= 14 GiB, e.g. RTX 3060 12 GB / 3070 8 GB / 3080 10 GB) to scale scratch leanly.
    size_t min_vram_total = std::numeric_limits<size_t>::max();
    for (int r = 0; r < W; ++r) {
      VX_CK(cudaSetDevice(cfg.devices[static_cast<size_t>(r)]));
      size_t vf = 0, vt = 0;
      if (cudaMemGetInfo(&vf, &vt) == cudaSuccess && vt > 0) {
        min_vram_total = std::min(min_vram_total, vt);
      } else {
        (void)cudaGetLastError();
      }
    }
    low_vram = (min_vram_total <= (14ULL << 30));
    if (low_vram && !cfg.prefill_chunk_explicit) {
      cfg.prefill_chunk = std::min(cfg.prefill_chunk, 256);
    }

    // Initialize CUDA devices, streams, P2P NVLink access
    ranks.resize(static_cast<size_t>(W));
    const int buf_rows = std::max(cfg.max_rows, cfg.prefill_chunk);
    mask_stride_words = (V + 31) >> 5;
    VX_CK_ALLOC(cudaHostAlloc(&h_emb_pinned, static_cast<size_t>(buf_rows) * D * sizeof(float), cudaHostAllocPortable));
    VX_CK_ALLOC(cudaHostAlloc(&h_warmup_emb_pinned, static_cast<size_t>(kLl8MaxRows) * D * sizeof(float), cudaHostAllocPortable));
    VX_CK_ALLOC(cudaHostAlloc(&h_warmup_meta_pinned, static_cast<size_t>(2 * kLl8MaxRows) * sizeof(int32_t), cudaHostAllocPortable));
    VX_CK_ALLOC(cudaHostAlloc(&h_meta_pinned, static_cast<size_t>(5 * kLl8MaxRows) * sizeof(int32_t), cudaHostAllocPortable));
    VX_CK_ALLOC(cudaHostAlloc(&h_mask_pinned,
                              static_cast<size_t>(kLl8MaxRows) * static_cast<size_t>(mask_stride_words) * sizeof(uint32_t),
                              cudaHostAllocPortable));
    VX_CK_ALLOC(cudaHostAlloc(&h_pen_pinned, static_cast<size_t>(kLl8MaxRows) * sizeof(kern::M5PenaltyDesc),
                              cudaHostAllocPortable));

    for (int r = 0; r < W; ++r) {
      RankCtx& Rk = ranks[static_cast<size_t>(r)];
      Rk.rank = r;
      Rk.dev = cfg.devices[static_cast<size_t>(r)];
      Rk.buf_rows = buf_rows;
      VX_CK(cudaSetDevice(Rk.dev));
      Rk.dev_initialized = true;
      VX_CK(vx_fd::create_prio_stream(&Rk.stream, true));
      VX_CK(cudaStreamCreateWithFlags(&Rk.copy_stream, cudaStreamNonBlocking));
      for (int p = 0; p < 2; ++p) {
        VX_CK(cudaEventCreateWithFlags(&Rk.ar_ready[p], cudaEventDisableTiming));
        VX_CK(cudaEventCreateWithFlags(&Rk.ar_done[p], cudaEventDisableTiming));
        VX_CK(cudaEventCreateWithFlags(&Rk.copy_done[p], cudaEventDisableTiming));
        VX_CK(cudaEventCreateWithFlags(&Rk.stage_free[p], cudaEventDisableTiming));
      }
      VX_CK(cudaEventCreateWithFlags(&Rk.emb_done, cudaEventDisableTiming));
      VX_CK(cudaEventCreateWithFlags(&Rk.warmup_h2d_done, cudaEventDisableTiming));
      VX_CK(cudaEventCreateWithFlags(&Rk.router_done, cudaEventDisableTiming));
      kern::cublas_init(Rk.cublas, Rk.dev, Rk.stream);

      // Compute TP+EP shard slices
      Rk.h0 = (r * H_gdp) / W;
      Rk.H_l = ((r + 1) * H_gdp) / W - Rk.h0;
      Rk.q0 = (r * H_q) / W;
      Rk.Q_l = ((r + 1) * H_q) / W - Rk.q0;
      const int f_blks = dense_ff / 32;
      Rk.f0 = ((r * f_blks) / W) * 32;
      Rk.F_l = (((r + 1) * f_blks) / W) * 32 - Rk.f0;
      const int sf_blks = shared_ff / 32;
      Rk.sf0 = ((r * sf_blks) / W) * 32;
      Rk.SF_l = (((r + 1) * sf_blks) / W) * 32 - Rk.sf0;
      Rk.e0 = (r * E) / W;
      Rk.E_l = ((r + 1) * E) / W - Rk.e0;
      Rk.v0 = (r * V) / W;
      Rk.V_l = ((r + 1) * V) / W - Rk.v0;
    }

    // Probe and enable P2P access across all pairs if W > 1; distinguish true NVLink vs PCIe P2P!
    // Default-safe IOMMU policy: only enable direct BAR1 P2P / VRAM LL8 when ALL pairs have native NVLink
    // (cudaDevP2PAttrNativeAtomicSupported == 1), because PCIe P2P BAR1 writes can trigger AMD-Vi/VT-d
    // IO_PAGE_FAULT hangs when host IOMMU translation is active. Non-NVLink/mixed topologies use
    // IOMMU-safe mapped host-RAM LL8 (`ll8=host`) unless the user explicitly opts in via VX_M5_P2P=1.
    p2p_all = (W > 1);
    p2p_nvlink = (W > 1);
    p2p_root = 0;
    const M5P2pPolicy p2p_policy = parse_m5_p2p_env(std::getenv("VX_M5_P2P"));
    const bool p2p_force_pcie = (p2p_policy == M5P2pPolicy::ForceOn);
    if (p2p_policy == M5P2pPolicy::ForceOff) {
      p2p_all = false;
      p2p_nvlink = false;
    }
    if (p2p_all) {
      int best_nv_deg = -1;
      for (int i = 0; i < W && p2p_all; ++i) {
        int nv_deg = 0;
        for (int j = 0; j < W && p2p_all; ++j) {
          if (i == j) continue;
          int can = 0;
          if (cudaDeviceCanAccessPeer(&can, ranks[static_cast<size_t>(i)].dev, ranks[static_cast<size_t>(j)].dev) !=
                  cudaSuccess ||
              !can) {
            p2p_all = false;
            p2p_nvlink = false;
            break;
          }
          int native_atomic = 0;
          if (cudaDeviceGetP2PAttribute(&native_atomic, cudaDevP2PAttrNativeAtomicSupported,
                                        ranks[static_cast<size_t>(i)].dev,
                                        ranks[static_cast<size_t>(j)].dev) == cudaSuccess &&
              native_atomic > 0) {
            ++nv_deg;
          } else {
            p2p_nvlink = false;
          }
        }
        if (nv_deg > best_nv_deg) {
          best_nv_deg = nv_deg;
          p2p_root = i;
        }
      }
      if (p2p_all && !p2p_nvlink && !p2p_force_pcie) {
        p2p_all = false;
      }
      if (p2p_all) {
        for (int i = 0; i < W && p2p_all; ++i) {
          VX_CK(cudaSetDevice(ranks[static_cast<size_t>(i)].dev));
          for (int j = 0; j < W && p2p_all; ++j) {
            if (i == j) continue;
            const cudaError_t pe = cudaDeviceEnablePeerAccess(ranks[static_cast<size_t>(j)].dev, 0);
            if (pe == cudaErrorPeerAccessAlreadyEnabled) {
              (void)cudaGetLastError();
            } else if (pe != cudaSuccess) {
              (void)cudaGetLastError();
              p2p_all = false;
              p2p_nvlink = false;
            }
          }
        }
      }
    }

    // Load dense weights, allocate per-slot states & scratch, then load routed experts with S3 VRAM/RAM split.
    uint64_t total_exp_bytes_all = 0;
    uint64_t total_res_bytes_all = 0;
    bool any_offload = false;

    for (int r = 0; r < W; ++r) {
      load_rank_dense_and_scratch(ranks[static_cast<size_t>(r)]);
    }

    // Initialize Zero-Fence LL8 Direct-PUSH AllReduce rings (NVLink P2P VRAM or Mapped Host-RAM for PCIe/mixed!)
    const char* ll8_env = std::getenv("VX_M5_LL8");
    const bool ll8_want = (W > 1) && !(ll8_env && *ll8_env && std::atoi(ll8_env) == 0);
    if (ll8_want) {
      ll8_stride = static_cast<size_t>(kLl8MaxRows) * static_cast<size_t>(D_lat + D);
      const size_t ring_bytes = 4ULL * static_cast<size_t>(W) * ll8_stride * sizeof(uint2);
      if (p2p_all) {
        ll8_enabled = true;
        ll8_is_host = false;
        for (int r = 0; r < W; ++r) {
          RankCtx& Rk = ranks[static_cast<size_t>(r)];
          VX_CK(cudaSetDevice(Rk.dev));
          VX_CK_ALLOC(cudaMalloc(&Rk.d_ll8_ring, ring_bytes));
          Rk.owns_ll8_ring = true;
          VX_CK(cudaMemset(Rk.d_ll8_ring, 0, ring_bytes));
          ll8_peers.ptr[r] = Rk.d_ll8_ring;
        }
      } else {
        bool all_map = true;
        for (int r = 0; r < W; ++r) {
          cudaDeviceProp prop{};
          if (cudaGetDeviceProperties(&prop, ranks[static_cast<size_t>(r)].dev) != cudaSuccess || !prop.canMapHostMemory) {
            all_map = false;
          }
        }
        if (all_map && cudaHostAlloc(&h_ll8_ring, ring_bytes, cudaHostAllocPortable | cudaHostAllocMapped) == cudaSuccess) {
          std::memset(h_ll8_ring, 0, ring_bytes);
          ll8_enabled = true;
          ll8_is_host = true;
          for (int r = 0; r < W; ++r) {
            RankCtx& Rk = ranks[static_cast<size_t>(r)];
            VX_CK(cudaSetDevice(Rk.dev));
            void* dev_p = nullptr;
            VX_CK(cudaHostGetDevicePointer(&dev_p, h_ll8_ring, 0));
            Rk.d_ll8_ring = static_cast<uint2*>(dev_p);
            Rk.owns_ll8_ring = false;
            ll8_peers.ptr[r] = Rk.d_ll8_ring;
          }
        } else {
          (void)cudaGetLastError();
        }
      }
    }

    for (int r = 0; r < W; ++r) {
      uint64_t rank_exp = 0, rank_res = 0;
      bool rank_off = false;
      load_rank_experts(ranks[static_cast<size_t>(r)], rank_exp, rank_res, rank_off);
      total_exp_bytes_all += rank_exp;
      total_res_bytes_all += rank_res;
      if (rank_off || rank_res < rank_exp) any_offload = true;
    }

    all_resident = !any_offload;
    const char* graph_env = std::getenv("VX_M5_GRAPH");
    const bool graph_want = !(graph_env && *graph_env && std::atoi(graph_env) == 0);
    graphs_enabled = graph_want && all_resident && !trace_on && !prof_on && !cfg.exact_mode && (W == 1 || ll8_enabled);
    if (prof_on) {
      VX_CK(cudaSetDevice(ranks[0].dev));
      VX_CK(cudaEventCreate(&prof_e0));
      VX_CK(cudaEventCreate(&prof_e1));
    }

    slots.resize(static_cast<size_t>(cfg.max_requests));

    // Populate EngineInfo
    st.load_s = ms_since(t_load0) * 1e-3;
    info.n_vocab = V;
    info.n_layer = hp.n_layer;
    info.n_embd = D;
    info.max_requests = cfg.max_requests;
    info.max_context = cfg.max_context;
    info.max_rows = cfg.max_rows;
    info.world_size = W;
    info.has_mtp = (mtp_mf != nullptr);
    info.mtp_depth = info.has_mtp ? std::min(cfg.draft_depth, hp.mtp_depth > 0 ? hp.mtp_depth : 3) : 0;
    info.drafter_path = resolved_mtp;
    info.offloading = any_offload;
    info.tp_ep = (W > 1);
    info.p2p_nvlink = p2p_nvlink;
    info.expert_residency = total_exp_bytes_all > 0
                                ? static_cast<double>(total_res_bytes_all) / static_cast<double>(total_exp_bytes_all)
                                : 1.0;
    info.kv_mode = cfg.kv_mode;
    const uint64_t idx_elem_b = kv_is_f32 ? 4ULL : 2ULL;
    const uint64_t per_tok_kv_b =
        kv_k_span_bytes(cfg.kv_mode, 256ULL) + kv_v_span_bytes(cfg.kv_mode, 256ULL) +
        kv_k_scale_span_bytes(cfg.kv_mode, 256ULL) + kv_v_scale_span_bytes(cfg.kv_mode, 256ULL) +
        128ULL * idx_elem_b;
    const uint64_t mqa_layers_tot = static_cast<uint64_t>(n_mqa + (info.has_mtp ? 1 : 0));
    info.kv_bytes_per_token = mqa_layers_tot * per_tok_kv_b;
    info.snapshot_bytes = static_cast<uint64_t>(n_gdp) *
                          (static_cast<uint64_t>(H_gdp) * 64ULL * 128ULL + 3ULL * static_cast<uint64_t>(H_gdp) * 704ULL) *
                          sizeof(float);

    std::string devs_s;
    for (int i = 0; i < W; ++i) {
      if (i) devs_s += ",";
      devs_s += std::to_string(cfg.devices[static_cast<size_t>(i)]);
    }
    info.load_report = std::format(
        "mistral5: loaded {} layers ({} GDP + {} MQA/DSA, {} MoE + {} Dense + {} None) on {} GPU(s) [{}] "
        "(p2p={}, ll8={}, graph={}, kv={}, exact={}, experts={:.1f}% VRAM [{:.2f}/{:.2f} GB], mtp={}) in {:.2f} s\n",
        hp.n_layer, n_gdp, n_mqa, n_moe, hp.n_dense_ffn_layer, hp.n_mixer_only_layer,
        W, devs_s, p2p_nvlink ? "nvlink" : (p2p_all ? "pcie" : (W > 1 ? "host" : "single")),
        ll8_enabled ? (ll8_is_host ? (ll8_use_f16 ? "host-f16" : "host")
                                   : (p2p_nvlink ? (ll8_use_f16 ? "nvlink-f16" : "nvlink")
                                                 : (ll8_use_f16 ? "p2p-f16" : "p2p")))
                    : "off",
        graphs_enabled ? "on" : "off",
        kv_mode_name(cfg.kv_mode), cfg.exact_mode ? "on" : "off",
        100.0 * info.expert_residency,
        static_cast<double>(total_res_bytes_all) / 1e9,
        static_cast<double>(total_exp_bytes_all) / 1e9,
        info.has_mtp ? std::format("depth={}", info.mtp_depth) : std::string("off"),
        st.load_s);
  }

  void invalidate_graph_cache() {
    if (graph_cache.empty()) return;
    int saved_dev = -1;
    const bool has_saved = (cudaGetDevice(&saved_dev) == cudaSuccess);
    for (size_t r = 0; r < ranks.size(); ++r) {
      if (ranks[r].dev_initialized && ranks[r].stream) {
        (void)cudaSetDevice(ranks[r].dev);
        (void)cudaStreamSynchronize(ranks[r].stream);
      }
    }
    for (auto& [k, e] : graph_cache) {
      (void)k;
      for (size_t r = 0; r < ranks.size() && r < static_cast<size_t>(kMaxWorld); ++r) {
        if (e.exec[r]) {
          if (ranks[r].dev_initialized) (void)cudaSetDevice(ranks[r].dev);
          cudaGraphExecDestroy(e.exec[r]);
          e.exec[r] = nullptr;
        }
      }
    }
    graph_cache.clear();
    warmup_h2d_inflight = false;
    if (has_saved) (void)cudaSetDevice(saved_dev);
  }

  ~Impl() {
    invalidate_graph_cache();
    if (prof_e0 || prof_e1) {
      if (!ranks.empty() && ranks[0].dev_initialized) {
        (void)cudaSetDevice(ranks[0].dev);
      }
      if (prof_e0) {
        cudaEventDestroy(prof_e0);
        prof_e0 = nullptr;
      }
      if (prof_e1) {
        cudaEventDestroy(prof_e1);
        prof_e1 = nullptr;
      }
    }
    for (auto& Rk : ranks) destroy_rank(Rk);
    if (h_ll8_ring) {
      cudaFreeHost(h_ll8_ring);
      h_ll8_ring = nullptr;
    }
    if (h_emb_pinned) {
      cudaFreeHost(h_emb_pinned);
      h_emb_pinned = nullptr;
    }
    if (h_warmup_emb_pinned) {
      cudaFreeHost(h_warmup_emb_pinned);
      h_warmup_emb_pinned = nullptr;
    }
    if (h_warmup_meta_pinned) {
      cudaFreeHost(h_warmup_meta_pinned);
      h_warmup_meta_pinned = nullptr;
    }
    if (h_meta_pinned) {
      cudaFreeHost(h_meta_pinned);
      h_meta_pinned = nullptr;
    }
    if (h_mask_pinned) {
      cudaFreeHost(h_mask_pinned);
      h_mask_pinned = nullptr;
    }
    if (h_pen_pinned) {
      cudaFreeHost(h_pen_pinned);
      h_pen_pinned = nullptr;
    }
    (void)cudaGetLastError();
  }

  void destroy_rank(RankCtx& Rk) {
    if (!Rk.dev_initialized) return;
    (void)cudaSetDevice(Rk.dev);
    (void)cudaDeviceSynchronize();
    kern::cublas_destroy(Rk.cublas);

    auto free_mqa = [&](MqaLayerWeights& m) {
      free_dev(reinterpret_cast<void*&>(m.attn_norm));
      free_dev_mat(m.attn_q);
      free_dev_mat(m.attn_k);
      free_dev_mat(m.attn_v);
      free_dev_mat(m.attn_output);
      free_dev_mat(m.idx_q_b);
      free_dev_mat(m.idx_k);
      free_dev_mat(m.idx_proj);
      free_dev(reinterpret_cast<void*&>(m.idx_q_norm_w));
      free_dev(reinterpret_cast<void*&>(m.idx_q_norm_b));
      free_dev(reinterpret_cast<void*&>(m.idx_k_norm_w));
      free_dev(reinterpret_cast<void*&>(m.idx_k_norm_b));
    };
    auto free_moe = [&](MoeLayerWeights& m) {
      free_dev(reinterpret_cast<void*&>(m.ffn_norm));
      free_dev(reinterpret_cast<void*&>(m.sc_norm));
      free_dev_mat(m.gate_inp);
      free_dev(reinterpret_cast<void*&>(m.exp_bias));
      free_dev_mat(m.routed_down);
      free_dev(reinterpret_cast<void*&>(m.routed_norm));
      free_dev_mat(m.routed_up);
      free_dev_mat(m.sh_up);
      free_dev_mat(m.sh_down);
      free_dev(reinterpret_cast<void*&>(m.d_fitq1_all_up));
      free_dev(reinterpret_cast<void*&>(m.d_fitq1_all_dn));
      free_dev(reinterpret_cast<void*&>(m.d_up_slab));
      free_dev(reinterpret_cast<void*&>(m.d_down_slab));
      if (m.h_up_slab) {
        if (m.h_owned) {
          if (m.h_pinned) cudaFreeHost(m.h_up_slab);
          else platform::free_aligned_bytes(m.h_up_slab);
        }
        m.h_up_slab = nullptr;
      }
      if (m.h_down_slab) {
        if (m.h_owned) {
          if (m.h_pinned) cudaFreeHost(m.h_down_slab);
          else platform::free_aligned_bytes(m.h_down_slab);
        }
        m.h_down_slab = nullptr;
      }
      m.h_pinned = false;
      m.h_owned = false;
    };

    for (auto& lw : Rk.layers) {
      free_dev(reinterpret_cast<void*&>(lw.gdp.attn_norm));
      free_dev_mat(lw.gdp.qkv_w);
      free_dev_mat(lw.gdp.attn_q);
      free_dev_mat(lw.gdp.attn_k);
      free_dev_mat(lw.gdp.attn_v);
      free_dev_mat(lw.gdp.attn_gate);
      free_dev_mat(lw.gdp.ssm_out);
      free_dev_mat(lw.gdp.ab_w);
      free_dev_mat(lw.gdp.ssm_alpha);
      free_dev_mat(lw.gdp.ssm_beta);
      free_dev(reinterpret_cast<void*&>(lw.gdp.conv_w));
      free_dev(reinterpret_cast<void*&>(lw.gdp.ssm_a));
      free_dev(reinterpret_cast<void*&>(lw.gdp.dt_bias));
      free_dev(reinterpret_cast<void*&>(lw.gdp.ssm_norm));
      free_mqa(lw.mqa);
      free_dev(reinterpret_cast<void*&>(lw.dense.ffn_norm));
      free_dev_mat(lw.dense.ffn_up);
      free_dev_mat(lw.dense.ffn_down);
      free_moe(lw.moe);
    }
    free_dev(reinterpret_cast<void*&>(Rk.output_norm));
    free_dev_mat(Rk.lm_head);
    free_dev(reinterpret_cast<void*&>(Rk.mtp.norm_e));
    free_dev(reinterpret_cast<void*&>(Rk.mtp.norm_h));
    free_dev_mat(Rk.mtp.proj);
    free_mqa(Rk.mtp.mqa);
    free_moe(Rk.mtp.moe);
    free_dev(reinterpret_cast<void*&>(Rk.mtp.final_norm));
    Rk.mtp.loaded = false;

    free_dev(reinterpret_cast<void*&>(Rk.d_gdp_S));
    free_dev(reinterpret_cast<void*&>(Rk.d_gdp_conv));
    free_dev(Rk.d_kv_k);
    free_dev(Rk.d_kv_v);
    free_dev(Rk.d_kv_k_scale);
    free_dev(Rk.d_kv_v_scale);
    free_dev(Rk.d_idx_k);
    free_dev(reinterpret_cast<void*&>(Rk.d_slot_h_final));
    free_dev(reinterpret_cast<void*&>(Rk.d_slot_h_mtp));
    free_dev(Rk.d_mtp_kv_k);
    free_dev(Rk.d_mtp_kv_v);
    free_dev(Rk.d_mtp_kv_k_scale);
    free_dev(Rk.d_mtp_kv_v_scale);
    free_dev(Rk.d_mtp_idx_k);
    free_dev(reinterpret_cast<void*&>(Rk.d_gdp_S_ver));
    free_dev(reinterpret_cast<void*&>(Rk.d_gdp_conv_ver));
    free_dev(reinterpret_cast<void*&>(Rk.d_h_final_ver));

    free_dev(reinterpret_cast<void*&>(Rk.d_emb));
    free_dev(reinterpret_cast<void*&>(Rk.d_streams));
    free_dev(reinterpret_cast<void*&>(Rk.d_x_mix));
    free_dev(reinterpret_cast<void*&>(Rk.d_x_sc));
    free_dev(reinterpret_cast<void*&>(Rk.d_x_ffn));
    free_dev(reinterpret_cast<void*&>(Rk.d_qkv));
    free_dev(reinterpret_cast<void*&>(Rk.d_qkv_conv));
    free_dev(reinterpret_cast<void*&>(Rk.d_z_gate));
    free_dev(reinterpret_cast<void*&>(Rk.d_a_buf));
    free_dev(reinterpret_cast<void*&>(Rk.d_b_buf));
    free_dev(reinterpret_cast<void*&>(Rk.d_u_gdp));
    free_dev(reinterpret_cast<void*&>(Rk.d_q_mqa));
    free_dev(reinterpret_cast<void*&>(Rk.d_k_mqa));
    free_dev(reinterpret_cast<void*&>(Rk.d_v_mqa));
    free_dev(reinterpret_cast<void*&>(Rk.d_attn_out));
    free_dev(reinterpret_cast<void*&>(Rk.d_k_idx_raw));
    free_dev(reinterpret_cast<void*&>(Rk.d_k_idx));
    free_dev(reinterpret_cast<void*&>(Rk.d_q_ln));
    free_dev(reinterpret_cast<void*&>(Rk.d_idx_q));
    free_dev(reinterpret_cast<void*&>(Rk.d_idx_w));
    free_dev(reinterpret_cast<void*&>(Rk.d_idx_scores));
    Rk.dsa_scores_rows_cap = 0;
    free_dev(reinterpret_cast<void*&>(Rk.d_idx_topk));
    free_dev(reinterpret_cast<void*&>(Rk.d_split_attn));
    free_dev(reinterpret_cast<void*&>(Rk.d_ff_h));
    free_dev(reinterpret_cast<void*&>(Rk.d_router_logits));
    free_dev(reinterpret_cast<void*&>(Rk.d_top_ids));
    free_dev(reinterpret_cast<void*&>(Rk.d_top_w));
    free_dev(reinterpret_cast<void*&>(Rk.d_z_in));
    free_dev(reinterpret_cast<void*&>(Rk.d_z_norm));
    free_dev(reinterpret_cast<void*&>(Rk.d_u_routed));
    free_dev(reinterpret_cast<void*&>(Rk.d_h_final));
    free_dev(reinterpret_cast<void*&>(Rk.d_mtp_cat));
    free_dev(reinterpret_cast<void*&>(Rk.d_mtp_x));
    free_dev(reinterpret_cast<void*&>(Rk.d_mtp_res));
    free_dev(reinterpret_cast<void*&>(Rk.d_ar_buf));
    for (int p = 0; p < 2; ++p) {
      free_dev(reinterpret_cast<void*&>(Rk.d_ar_f16[p]));
      free_dev(reinterpret_cast<void*&>(Rk.d_ar_f32[p]));
      free_dev(reinterpret_cast<void*&>(Rk.d_stage_up[p]));
      free_dev(reinterpret_cast<void*&>(Rk.d_stage_down[p]));
      if (Rk.h_stage_up[p]) { cudaFreeHost(Rk.h_stage_up[p]); Rk.h_stage_up[p] = nullptr; }
      if (Rk.h_stage_down[p]) { cudaFreeHost(Rk.h_stage_down[p]); Rk.h_stage_down[p] = nullptr; }
    }
    for (auto& kv : Rk.d_fitq1_signs) {
      free_dev(reinterpret_cast<void*&>(kv.second));
    }
    Rk.d_fitq1_signs.clear();
    free_dev(reinterpret_cast<void*&>(Rk.fitq1_act.x_i8));
    free_dev(reinterpret_cast<void*&>(Rk.fitq1_act.x_scale));
    free_dev(reinterpret_cast<void*&>(Rk.fitq1_act.x_sum));
    free_dev(reinterpret_cast<void*&>(Rk.fitq1_act.x_rot_f32));
    free_dev(reinterpret_cast<void*&>(Rk.fitq1_act.y_tmp));
    free_dev(reinterpret_cast<void*&>(Rk.d_fitq1_act_up));
    free_dev(reinterpret_cast<void*&>(Rk.d_fitq1_act_dn));
    free_dev(reinterpret_cast<void*&>(Rk.d_fitq1_z_i8));
    free_dev(reinterpret_cast<void*&>(Rk.d_fitq1_z_scale));
    free_dev(reinterpret_cast<void*&>(Rk.d_fitq1_z_sum));
    free_dev(reinterpret_cast<void*&>(Rk.d_fitq1_exp_i8));
    free_dev(reinterpret_cast<void*&>(Rk.d_fitq1_exp_scale));
    free_dev(reinterpret_cast<void*&>(Rk.d_fitq1_exp_sum));
    free_dev(reinterpret_cast<void*&>(Rk.d_fitq1_cell_tmp));
    free_dev(Rk.d_q8_x);
    free_dev(reinterpret_cast<void*&>(Rk.d_wy_ws));
    Rk.wy_ws_floats = 0;
    free_dev(reinterpret_cast<void*&>(Rk.d_z_xq));
    free_dev(reinterpret_cast<void*&>(Rk.d_z_rot_f32));
    free_dev(reinterpret_cast<void*&>(Rk.d_exp_h));
    free_dev(reinterpret_cast<void*&>(Rk.d_exp_hq));
    free_dev(reinterpret_cast<void*&>(Rk.d_exp_h_rot));
    free_dev(reinterpret_cast<void*&>(Rk.d_exp_cell_out));
    free_dev(reinterpret_cast<void*&>(Rk.d_exp_ptrs_up));
    free_dev(reinterpret_cast<void*&>(Rk.d_exp_ptrs_down));
    free_dev(reinterpret_cast<void*&>(Rk.d_exp_starts));
    free_dev(reinterpret_cast<void*&>(Rk.d_exp_cell_row));
    free_dev(reinterpret_cast<void*&>(Rk.d_exp_cell_w));
    free_dev(reinterpret_cast<void*&>(Rk.d_exp_counts));
    if (Rk.owns_ll8_ring) free_dev(reinterpret_cast<void*&>(Rk.d_ll8_ring));
    else Rk.d_ll8_ring = nullptr;
    Rk.owns_ll8_ring = false;
    free_dev(reinterpret_cast<void*&>(Rk.d_ll8_epoch));
    free_dev(reinterpret_cast<void*&>(Rk.d_lm_blk_val));
    free_dev(reinterpret_cast<void*&>(Rk.d_lm_blk_idx));
    free_dev(reinterpret_cast<void*&>(Rk.d_slot_ids));
    free_dev(reinterpret_cast<void*&>(Rk.d_pos_ids));
    free_dev(reinterpret_cast<void*&>(Rk.d_chain_slots));
    free_dev(reinterpret_cast<void*&>(Rk.d_chain_offs));
    free_dev(reinterpret_cast<void*&>(Rk.d_chain_lens));
    free_dev(reinterpret_cast<void*&>(Rk.d_logits));
    free_dev(reinterpret_cast<void*&>(Rk.d_argmax_val));
    free_dev(reinterpret_cast<void*&>(Rk.d_argmax_idx));
    free_dev(reinterpret_cast<void*&>(Rk.d_mask_words));
    free_dev(reinterpret_cast<void*&>(Rk.d_pen_desc));
    free_dev(reinterpret_cast<void*&>(Rk.d_topk_vals));
    free_dev(reinterpret_cast<void*&>(Rk.d_topk_ids));
    free_dev(reinterpret_cast<void*&>(Rk.d_topk_cnt));
    free_dev(reinterpret_cast<void*&>(Rk.d_trace7));

    if (Rk.h_top_ids) { cudaFreeHost(Rk.h_top_ids); Rk.h_top_ids = nullptr; }
    if (Rk.h_top_w) { cudaFreeHost(Rk.h_top_w); Rk.h_top_w = nullptr; }
    if (Rk.h_ar_buf) { cudaFreeHost(Rk.h_ar_buf); Rk.h_ar_buf = nullptr; }
    if (Rk.h_argmax_val) { cudaFreeHost(Rk.h_argmax_val); Rk.h_argmax_val = nullptr; }
    if (Rk.h_argmax_idx) { cudaFreeHost(Rk.h_argmax_idx); Rk.h_argmax_idx = nullptr; }
    if (Rk.h_topk_vals) { cudaFreeHost(Rk.h_topk_vals); Rk.h_topk_vals = nullptr; }
    if (Rk.h_topk_ids) { cudaFreeHost(Rk.h_topk_ids); Rk.h_topk_ids = nullptr; }
    if (Rk.h_topk_cnt) { cudaFreeHost(Rk.h_topk_cnt); Rk.h_topk_cnt = nullptr; }
    for (int p = 0; p < 2; ++p) {
      if (Rk.ar_ready[p]) { cudaEventDestroy(Rk.ar_ready[p]); Rk.ar_ready[p] = nullptr; }
      if (Rk.ar_done[p]) { cudaEventDestroy(Rk.ar_done[p]); Rk.ar_done[p] = nullptr; }
      if (Rk.copy_done[p]) { cudaEventDestroy(Rk.copy_done[p]); Rk.copy_done[p] = nullptr; }
      if (Rk.stage_free[p]) { cudaEventDestroy(Rk.stage_free[p]); Rk.stage_free[p] = nullptr; }
    }
    if (Rk.emb_done) { cudaEventDestroy(Rk.emb_done); Rk.emb_done = nullptr; }
    if (Rk.warmup_h2d_done) { cudaEventDestroy(Rk.warmup_h2d_done); Rk.warmup_h2d_done = nullptr; }
    if (Rk.router_done) { cudaEventDestroy(Rk.router_done); Rk.router_done = nullptr; }
    if (Rk.stream) { cudaStreamDestroy(Rk.stream); Rk.stream = nullptr; }
    if (Rk.copy_stream) { cudaStreamDestroy(Rk.copy_stream); Rk.copy_stream = nullptr; }
    Rk.dev_initialized = false;
    (void)cudaGetLastError();
  }

  const uint32_t* get_or_upload_fitq1_signs(const fitq::FitqFile& ff, RankCtx& Rk, const std::string& sign_name) {
    if (sign_name.empty()) return nullptr;
    auto it = Rk.d_fitq1_signs.find(sign_name);
    if (it != Rk.d_fitq1_signs.end()) return it->second;
    const auto& srec = ff.require(sign_name);
    if (srec.kind != fitq::StorageKind::Signs || !srec.has_bits) {
      fail("mistral5 fitq1: sign record '{}' is not a valid signs tensor", sign_name);
    }
    uint32_t* d = nullptr;
    const size_t nb = static_cast<size_t>(srec.bits.nbytes);
    VX_CK_ALLOC(cudaMalloc(&d, nb));
    try {
      VX_CK(cudaMemcpy(d, ff.part_data(srec.bits), nb, cudaMemcpyHostToDevice));
    } catch (...) {
      free_dev(reinterpret_cast<void*&>(d));
      throw;
    }
    Rk.d_fitq1_signs.emplace(sign_name, d);
    return d;
  }

  DevMatrix upload_f32_host_mat(const float* data, int nr, int nc, bool to_f16) {
    DevMatrix m;
    m.rows = nr;
    m.cols = nc;
    const size_t n_elem = static_cast<size_t>(nr) * static_cast<size_t>(nc);
    if (to_f16) {
      std::vector<uint16_t> h16(n_elem);
      for (size_t i = 0; i < n_elem; ++i) h16[i] = host_f32_to_f16(data[i]);
      m.type = static_cast<uint32_t>(GgmlType::F16);
      m.bytes = n_elem * sizeof(uint16_t);
      VX_CK_ALLOC(cudaMalloc(&m.ptr, m.bytes));
      try {
        VX_CK(cudaMemcpy(m.ptr, h16.data(), m.bytes, cudaMemcpyHostToDevice));
      } catch (...) {
        free_dev_mat(m);
        throw;
      }
    } else {
      m.type = static_cast<uint32_t>(GgmlType::F32);
      m.bytes = n_elem * sizeof(float);
      VX_CK_ALLOC(cudaMalloc(&m.ptr, m.bytes));
      try {
        VX_CK(cudaMemcpy(m.ptr, data, m.bytes, cudaMemcpyHostToDevice));
      } catch (...) {
        free_dev_mat(m);
        throw;
      }
    }
    return m;
  }

  DevMatrix upload_fitq1_row_slice(const fitq::FitqFile& ff, RankCtx& Rk, const std::string& name,
                                   int r0, int nr, int cols, const char* what,
                                   bool convert_f32_to_f16 = false) {
    const auto& rec = ff.require(name);
    if (rec.shape.size() != 2 || rec.shape[0] < static_cast<int64_t>(r0 + nr) ||
        rec.shape[1] != static_cast<int64_t>(cols)) {
      fail("mistral5 fitq1: tensor '{}' ({}) shape invalid for rows [{}..{}) x cols {}",
           name, what, r0, r0 + nr, cols);
    }
    if ((cols & 3) != 0) {
      fail("mistral5 fitq1: tensor '{}' ({}) cols={} must be divisible by 4", name, what, cols);
    }

    if (rec.kind == fitq::StorageKind::Exact) {
      if (rec.dtype == fitq::ExactDtype::F16 || rec.dtype == fitq::ExactDtype::BF16 ||
          rec.dtype == fitq::ExactDtype::F32) {
        const size_t eb = fitq::exact_dtype_bytes(rec.dtype);
        const uint8_t* src = ff.part_data(rec.data) + static_cast<size_t>(r0) * static_cast<size_t>(cols) * eb;
        if (convert_f32_to_f16 && rec.dtype == fitq::ExactDtype::F32) {
          return upload_f32_host_mat(reinterpret_cast<const float*>(src), nr, cols, true);
        }
        DevMatrix m;
        m.rows = nr;
        m.cols = cols;
        m.type = (rec.dtype == fitq::ExactDtype::F16)
                     ? static_cast<uint32_t>(GgmlType::F16)
                     : ((rec.dtype == fitq::ExactDtype::BF16) ? static_cast<uint32_t>(GgmlType::BF16)
                                                              : static_cast<uint32_t>(GgmlType::F32));
        m.bytes = static_cast<size_t>(nr) * static_cast<size_t>(cols) * eb;
        VX_CK_ALLOC(cudaMalloc(&m.ptr, m.bytes));
        try {
          VX_CK(cudaMemcpy(m.ptr, src, m.bytes, cudaMemcpyHostToDevice));
        } catch (...) {
          free_dev_mat(m);
          throw;
        }
        return m;
      }
      std::vector<float> full;
      fitq::decode_exact_f32(ff, rec, full);
      return upload_f32_host_mat(full.data() + static_cast<size_t>(r0) * static_cast<size_t>(cols),
                                 nr, cols, convert_f32_to_f16);
    }

    if (rec.kind != fitq::StorageKind::Packed && rec.kind != fitq::StorageKind::Plain8) {
      fail("mistral5 fitq1: unsupported linear storage kind '{}' for '{}' ({})",
           fitq::storage_kind_name(rec.kind), name, what);
    }

    const bool is_packed = (rec.kind == fitq::StorageKind::Packed);
    const bool aligned = (r0 % rec.rot_out == 0) && (nr % rec.rot_out == 0) &&
                         (rec.rot_in <= 4096) && (rec.rot_out <= 4096) &&
                         (!is_packed || (((r0 & 15) == 0) && ((nr & 15) == 0) && ((cols & 15) == 0)));
    if (aligned) {
      DevMatrix m;
      m.rows = nr;
      m.cols = cols;
      m.fitq1_kind = is_packed ? 1 : 2;
      m.fitq1_rot_in = rec.rot_in;
      m.fitq1_rot_out = rec.rot_out;
      if (rec.rot_in > 1) {
        m.fitq1_sign_in = get_or_upload_fitq1_signs(ff, Rk, rec.sign_in);
      }
      try {
        const size_t sr_bytes = static_cast<size_t>(nr) * sizeof(uint16_t);
        VX_CK_ALLOC(cudaMalloc(&m.fitq1_s_row, sr_bytes));
        VX_CK(cudaMemcpy(m.fitq1_s_row,
                         ff.part_data(rec.s_row) + static_cast<size_t>(r0) * sizeof(uint16_t),
                         sr_bytes, cudaMemcpyHostToDevice));
        if (rec.rot_out > 1 && rec.has_out_signs) {
          const auto os = extract_sign_bits_slice(
              reinterpret_cast<const uint32_t*>(ff.part_data(rec.out_signs)), r0, nr);
          VX_CK_ALLOC(cudaMalloc(&m.fitq1_out_signs, os.size() * sizeof(uint32_t)));
          VX_CK(cudaMemcpy(m.fitq1_out_signs, os.data(), os.size() * sizeof(uint32_t), cudaMemcpyHostToDevice));
        }
        if (is_packed) {
          const auto* cs = fitq::code_spec(rec.code);
          if (!cs) fail("mistral5 fitq1: invalid code for '{}'", name);
          m.fitq1_code = static_cast<uint8_t>(rec.code);
          m.fitq1_unit = rec.unit;
          m.fitq1_c256 = cs->c256;
          const size_t tc_n = static_cast<size_t>(cols >> 4);
          const size_t tr0 = static_cast<size_t>(r0 >> 4);
          const size_t tr_n = static_cast<size_t>(nr >> 4);
          const size_t tile_row_bytes = tc_n * static_cast<size_t>(cs->W) * sizeof(uint32_t);
          m.bytes = tr_n * tile_row_bytes;
          VX_CK_ALLOC(cudaMalloc(&m.ptr, m.bytes));
          VX_CK(cudaMemcpy(m.ptr, ff.part_data(rec.streams) + tr0 * tile_row_bytes,
                           m.bytes, cudaMemcpyHostToDevice));
        } else {
          m.bytes = static_cast<size_t>(nr) * static_cast<size_t>(cols);
          VX_CK_ALLOC(cudaMalloc(&m.ptr, m.bytes));
          VX_CK(cudaMemcpy(m.ptr, ff.part_data(rec.u8) + static_cast<size_t>(r0) * static_cast<size_t>(cols),
                           m.bytes, cudaMemcpyHostToDevice));
        }
      } catch (...) {
        free_dev_mat(m);
        throw;
      }
      return m;
    }

    // Fallback when TP row sharding splits a rot_out Hadamard block (e.g. odd H_l on W=8): exact unrotate to F16/F32.
    const int64_t N_full = rec.shape[0];
    std::vector<float> w_rot(static_cast<size_t>(N_full) * static_cast<size_t>(cols));
    if (is_packed) fitq::decode_packed_rotated_f32(ff, rec, w_rot.data());
    else fitq::decode_plain8_rotated_f32(ff, rec, w_rot.data());
    const uint32_t* sig_in = nullptr;
    if (rec.rot_in > 1) sig_in = reinterpret_cast<const uint32_t*>(ff.part_data(ff.require(rec.sign_in).bits));
    const uint32_t* sig_out = (rec.rot_out > 1 && rec.has_out_signs)
                                  ? reinterpret_cast<const uint32_t*>(ff.part_data(rec.out_signs))
                                  : nullptr;
    std::vector<float> w_orig(w_rot.size());
    fitq::unrotate_matrix_f32(w_rot.data(), N_full, cols, sig_in, rec.rot_in, sig_out, rec.rot_out, w_orig.data());
    return upload_f32_host_mat(w_orig.data() + static_cast<size_t>(r0) * static_cast<size_t>(cols),
                               nr, cols, !cfg.exact_mode);
  }

  DevMatrix upload_fitq1_col_slice(const fitq::FitqFile& ff, RankCtx& Rk, const std::string& name,
                                   int c0, int nc, int total_cols, int rows, const char* what) {
    if (c0 == 0 && nc == total_cols) {
      return upload_fitq1_row_slice(ff, Rk, name, 0, rows, total_cols, what);
    }
    const auto& rec = ff.require(name);
    if (rec.shape.size() != 2 || rec.shape[0] != static_cast<int64_t>(rows) ||
        rec.shape[1] != static_cast<int64_t>(total_cols) || c0 < 0 || nc <= 0 || c0 + nc > total_cols) {
      fail("mistral5 fitq1: tensor '{}' ({}) shape invalid for {} rows x cols [{}..{}) of {}",
           name, what, rows, c0, c0 + nc, total_cols);
    }
    if ((nc & 3) != 0) {
      fail("mistral5 fitq1: tensor '{}' ({}) slice cols={} must be divisible by 4", name, what, nc);
    }

    if (rec.kind == fitq::StorageKind::Exact) {
      if (rec.dtype == fitq::ExactDtype::F16 || rec.dtype == fitq::ExactDtype::BF16 ||
          rec.dtype == fitq::ExactDtype::F32) {
        const size_t eb = fitq::exact_dtype_bytes(rec.dtype);
        const uint8_t* src = ff.part_data(rec.data);
        const size_t full_rb = static_cast<size_t>(total_cols) * eb;
        const size_t slice_rb = static_cast<size_t>(nc) * eb;
        const size_t off_b = static_cast<size_t>(c0) * eb;
        std::vector<uint8_t> tmp(static_cast<size_t>(rows) * slice_rb);
        for (int r = 0; r < rows; ++r) {
          std::memcpy(tmp.data() + static_cast<size_t>(r) * slice_rb,
                      src + static_cast<size_t>(r) * full_rb + off_b, slice_rb);
        }
        DevMatrix m;
        m.rows = rows;
        m.cols = nc;
        m.type = (rec.dtype == fitq::ExactDtype::F16)
                     ? static_cast<uint32_t>(GgmlType::F16)
                     : ((rec.dtype == fitq::ExactDtype::BF16) ? static_cast<uint32_t>(GgmlType::BF16)
                                                              : static_cast<uint32_t>(GgmlType::F32));
        m.bytes = tmp.size();
        VX_CK_ALLOC(cudaMalloc(&m.ptr, m.bytes));
        try {
          VX_CK(cudaMemcpy(m.ptr, tmp.data(), m.bytes, cudaMemcpyHostToDevice));
        } catch (...) {
          free_dev_mat(m);
          throw;
        }
        return m;
      }
      std::vector<float> full;
      fitq::decode_exact_f32(ff, rec, full);
      std::vector<float> sl(static_cast<size_t>(rows) * static_cast<size_t>(nc));
      for (int r = 0; r < rows; ++r) {
        std::memcpy(sl.data() + static_cast<size_t>(r) * static_cast<size_t>(nc),
                    full.data() + static_cast<size_t>(r) * static_cast<size_t>(total_cols) + c0,
                    static_cast<size_t>(nc) * sizeof(float));
      }
      return upload_f32_host_mat(sl.data(), rows, nc, false);
    }

    if (rec.kind != fitq::StorageKind::Packed && rec.kind != fitq::StorageKind::Plain8) {
      fail("mistral5 fitq1: unsupported linear storage kind '{}' for '{}' ({})",
           fitq::storage_kind_name(rec.kind), name, what);
    }

    const bool is_packed = (rec.kind == fitq::StorageKind::Packed);
    const bool aligned = (c0 % rec.rot_in == 0) && (nc % rec.rot_in == 0) &&
                         (rec.rot_in <= 4096) && (rec.rot_out <= 4096) &&
                         (!is_packed || (((c0 & 15) == 0) && ((nc & 15) == 0) && ((rows & 15) == 0)));
    if (aligned) {
      DevMatrix m;
      m.rows = rows;
      m.cols = nc;
      m.fitq1_kind = is_packed ? 1 : 2;
      m.fitq1_rot_in = rec.rot_in;
      m.fitq1_rot_out = rec.rot_out;
      try {
        if (rec.rot_in > 1) {
          const auto& srec = ff.require(rec.sign_in);
          const auto si = extract_sign_bits_slice(
              reinterpret_cast<const uint32_t*>(ff.part_data(srec.bits)), c0, nc);
          VX_CK_ALLOC(cudaMalloc(&m.fitq1_sign_in_owned, si.size() * sizeof(uint32_t)));
          VX_CK(cudaMemcpy(m.fitq1_sign_in_owned, si.data(), si.size() * sizeof(uint32_t), cudaMemcpyHostToDevice));
          m.fitq1_sign_in = m.fitq1_sign_in_owned;
        }
        const size_t sr_bytes = static_cast<size_t>(rows) * sizeof(uint16_t);
        VX_CK_ALLOC(cudaMalloc(&m.fitq1_s_row, sr_bytes));
        VX_CK(cudaMemcpy(m.fitq1_s_row, ff.part_data(rec.s_row), sr_bytes, cudaMemcpyHostToDevice));
        if (rec.rot_out > 1 && rec.has_out_signs) {
          const size_t os_bytes = static_cast<size_t>(rec.out_signs.nbytes);
          VX_CK_ALLOC(cudaMalloc(&m.fitq1_out_signs, os_bytes));
          VX_CK(cudaMemcpy(m.fitq1_out_signs, ff.part_data(rec.out_signs), os_bytes, cudaMemcpyHostToDevice));
        }
        if (is_packed) {
          const auto* cs = fitq::code_spec(rec.code);
          if (!cs) fail("mistral5 fitq1: invalid code for '{}'", name);
          m.fitq1_code = static_cast<uint8_t>(rec.code);
          m.fitq1_unit = rec.unit;
          m.fitq1_c256 = cs->c256;
          const size_t tr_n = static_cast<size_t>(rows >> 4);
          const size_t tc_tot = static_cast<size_t>(total_cols >> 4);
          const size_t tc0 = static_cast<size_t>(c0 >> 4);
          const size_t tc_sl = static_cast<size_t>(nc >> 4);
          const size_t tile_b = static_cast<size_t>(cs->W) * sizeof(uint32_t);
          const size_t full_tr_b = tc_tot * tile_b;
          const size_t sl_tr_b = tc_sl * tile_b;
          std::vector<uint8_t> tmp(tr_n * sl_tr_b);
          const uint8_t* src = ff.part_data(rec.streams);
          for (size_t tr = 0; tr < tr_n; ++tr) {
            std::memcpy(tmp.data() + tr * sl_tr_b, src + tr * full_tr_b + tc0 * tile_b, sl_tr_b);
          }
          m.bytes = tmp.size();
          VX_CK_ALLOC(cudaMalloc(&m.ptr, m.bytes));
          VX_CK(cudaMemcpy(m.ptr, tmp.data(), m.bytes, cudaMemcpyHostToDevice));
        } else {
          std::vector<uint8_t> tmp(static_cast<size_t>(rows) * static_cast<size_t>(nc));
          const uint8_t* src = ff.part_data(rec.u8);
          for (int r = 0; r < rows; ++r) {
            std::memcpy(tmp.data() + static_cast<size_t>(r) * static_cast<size_t>(nc),
                        src + static_cast<size_t>(r) * static_cast<size_t>(total_cols) + c0,
                        static_cast<size_t>(nc));
          }
          m.bytes = tmp.size();
          VX_CK_ALLOC(cudaMalloc(&m.ptr, m.bytes));
          VX_CK(cudaMemcpy(m.ptr, tmp.data(), m.bytes, cudaMemcpyHostToDevice));
        }
      } catch (...) {
        free_dev_mat(m);
        throw;
      }
      return m;
    }

    // Fallback when TP col sharding splits a rot_in Hadamard block (e.g. W=2 on tp_div=1 GDP wo): exact unrotate.
    std::vector<float> w_rot(static_cast<size_t>(rows) * static_cast<size_t>(total_cols));
    if (is_packed) fitq::decode_packed_rotated_f32(ff, rec, w_rot.data());
    else fitq::decode_plain8_rotated_f32(ff, rec, w_rot.data());
    const uint32_t* sig_in = nullptr;
    if (rec.rot_in > 1) sig_in = reinterpret_cast<const uint32_t*>(ff.part_data(ff.require(rec.sign_in).bits));
    const uint32_t* sig_out = (rec.rot_out > 1 && rec.has_out_signs)
                                  ? reinterpret_cast<const uint32_t*>(ff.part_data(rec.out_signs))
                                  : nullptr;
    std::vector<float> w_orig(w_rot.size());
    fitq::unrotate_matrix_f32(w_rot.data(), rows, total_cols, sig_in, rec.rot_in, sig_out, rec.rot_out, w_orig.data());
    std::vector<float> sl(static_cast<size_t>(rows) * static_cast<size_t>(nc));
    for (int r = 0; r < rows; ++r) {
      std::memcpy(sl.data() + static_cast<size_t>(r) * static_cast<size_t>(nc),
                  w_orig.data() + static_cast<size_t>(r) * static_cast<size_t>(total_cols) + c0,
                  static_cast<size_t>(nc) * sizeof(float));
    }
    return upload_f32_host_mat(sl.data(), rows, nc, !cfg.exact_mode);
  }

  void load_mqa_block_fitq1(const fitq::FitqFile& ff, const std::string& pfx,
                            RankCtx& Rk, MqaLayerWeights& m) {
    m.attn_norm = upload_fitq1_f32_tensor(ff, pfx + "attention_norm.weight", 0, D);
    m.attn_q = upload_fitq1_row_slice(ff, Rk, pfx + "attention.wq.weight", Rk.q0 * 256, Rk.Q_l * 256, D, "mqa.wq");
    m.attn_k = upload_fitq1_row_slice(ff, Rk, pfx + "attention.wk.weight", 0, 256, D, "mqa.wk");
    m.attn_v = upload_fitq1_row_slice(ff, Rk, pfx + "attention.wv.weight", 0, 256, D, "mqa.wv");
    m.attn_output = upload_fitq1_col_slice(ff, Rk, pfx + "attention.wo.weight",
                                           Rk.q0 * 256, Rk.Q_l * 256, H_q * 256, D, "mqa.wo");
    m.idx_q_b = upload_fitq1_row_slice(ff, Rk, pfx + "attention.indexer.wq_b.weight",
                                       0, idx_H * idx_D, D, "indexer.wq_b");
    m.idx_k = upload_fitq1_row_slice(ff, Rk, pfx + "attention.indexer.wk.weight",
                                     0, idx_D, D, "indexer.wk");
    m.idx_proj = upload_fitq1_row_slice(ff, Rk, pfx + "attention.indexer.weights_proj.weight",
                                        0, idx_H, D, "indexer.weights_proj");
    m.idx_q_norm_w = upload_fitq1_f32_tensor(ff, pfx + "attention.indexer.q_input_norm.weight", 0, D);
    if (ff.find(pfx + "attention.indexer.q_input_norm.bias")) {
      m.idx_q_norm_b = upload_fitq1_f32_tensor(ff, pfx + "attention.indexer.q_input_norm.bias", 0, D);
    }
    m.idx_k_norm_w = upload_fitq1_f32_tensor(ff, pfx + "attention.indexer.k_norm.weight", 0, idx_D);
    if (ff.find(pfx + "attention.indexer.k_norm.bias")) {
      m.idx_k_norm_b = upload_fitq1_f32_tensor(ff, pfx + "attention.indexer.k_norm.bias", 0, idx_D);
    }
  }

  void load_moe_dense_part_fitq1(const fitq::FitqFile& ff, const std::string& pfx,
                                 const std::string& epfx, RankCtx& Rk, MoeLayerWeights& m) {
    m.is_fitq1 = true;
    m.ffn_norm = upload_fitq1_f32_tensor(ff, pfx + "ffn_norm.weight", 0, D);
    m.sc_norm = upload_fitq1_f32_tensor(ff, pfx + "shortcut_moe_pre_norm.weight", 0, D);
    m.gate_inp = upload_fitq1_row_slice(ff, Rk, pfx + "gate.weight", 0, E, D, "gate", router_f16);
    if (ff.find(pfx + "router_biases")) {
      m.exp_bias = upload_fitq1_f32_tensor(ff, pfx + "router_biases", 0, E);
    }
    m.routed_down = upload_fitq1_row_slice(ff, Rk, pfx + "routed_expert_down_proj.weight",
                                           0, D_lat, D, "routed_down");
    m.routed_norm = upload_fitq1_f32_tensor(ff, pfx + "routed_expert_norm.weight", 0, D_lat);
    m.routed_up = upload_fitq1_row_slice(ff, Rk, pfx + "routed_expert_up_proj.weight",
                                         0, D, D_lat, "routed_up");
    m.sh_up = upload_fitq1_row_slice(ff, Rk, pfx + "shared_experts.w1.weight", Rk.sf0, Rk.SF_l, D, "sh_up");
    m.sh_down = upload_fitq1_col_slice(ff, Rk, pfx + "shared_experts.w2.weight",
                                       Rk.sf0, Rk.SF_l, shared_ff, D, "sh_down");

    m.e0 = Rk.e0;
    m.E_l = Rk.E_l;
    m.fitq1_up_meta.resize(static_cast<size_t>(m.E_l));
    m.fitq1_dn_meta.resize(static_cast<size_t>(m.E_l));
    m.fitq1_up_recs.resize(static_cast<size_t>(m.E_l), nullptr);
    m.fitq1_dn_recs.resize(static_cast<size_t>(m.E_l), nullptr);
    m.fitq1_dn_srecs.resize(static_cast<size_t>(m.E_l), nullptr);
    m.up_exp_bytes = 0;
    m.down_exp_bytes = 0;

    std::string shared_up_sign;
    for (int le = 0; le < m.E_l; ++le) {
      const int ge = m.e0 + le;
      const std::string ep = pfx + epfx + "." + std::to_string(ge) + ".";
      const std::string uname = ff.find(ep + "gate_up") ? (ep + "gate_up") : (ep + "gate_up.weight");
      const std::string dname = ff.find(ep + "down") ? (ep + "down") : (ep + "down.weight");
      const fitq::TensorRecord* ru = &ff.require(uname);
      const fitq::TensorRecord* rd = &ff.require(dname);

      if (ru->kind != fitq::StorageKind::Packed || rd->kind != fitq::StorageKind::Packed) {
        fail("mistral5 fitq1: routed expert '{}{{gate_up,down}}' must use packed storage (got {}, {})",
             ep, fitq::storage_kind_name(ru->kind), fitq::storage_kind_name(rd->kind));
      }
      if (!ru->has_streams || !ru->has_s_row || !rd->has_streams || !rd->has_s_row) {
        fail("mistral5 fitq1: routed expert '{}{{gate_up,down}}' missing required streams/s_row parts", ep);
      }
      if (ru->shape.size() != 2 || ru->shape[0] != exp_ff || ru->shape[1] != D_lat ||
          rd->shape.size() != 2 || rd->shape[0] != D_lat || rd->shape[1] != exp_ff) {
        fail("mistral5 fitq1: routed expert '{}' shape mismatch (expected up=[{},{}], down=[{},{}])",
             ep, exp_ff, D_lat, D_lat, exp_ff);
      }
      if (ru->rot_out > 128 || rd->rot_out > 128 || ru->rot_in > 4096 || rd->rot_in > 4096) {
        fail("mistral5 fitq1: routed expert '{}' unsupported rot_in/rot_out ({}/{} , {}/{})",
             ep, ru->rot_in, ru->rot_out, rd->rot_in, rd->rot_out);
      }
      const auto* csu = fitq::code_spec(ru->code);
      const auto* csd = fitq::code_spec(rd->code);
      if (!csu || !csd) fail("mistral5 fitq1: invalid code spec in routed expert '{}'", ep);

      if (le == 0) {
        shared_up_sign = ru->sign_in;
        m.fitq1_up_rot_in = ru->rot_in;
        if (ru->rot_in > 1) m.fitq1_up_sign_in = get_or_upload_fitq1_signs(ff, Rk, shared_up_sign);
      } else if (ru->rot_in != m.fitq1_up_rot_in || ru->sign_in != shared_up_sign) {
        fail("mistral5 fitq1: routed expert '{}' gate_up must share layer input rotation group ('{}', rot_in={})",
             ep, shared_up_sign, m.fitq1_up_rot_in);
      }

      MoeLayerWeights::Fitq1ExpMeta mu{};
      mu.code = static_cast<uint8_t>(ru->code);
      mu.unit = ru->unit;
      mu.c256 = csu->c256;
      mu.rot_in = static_cast<uint16_t>(ru->rot_in);
      mu.rot_out = static_cast<uint16_t>(ru->rot_out);
      size_t off = align64(static_cast<size_t>(ru->streams.nbytes));
      mu.off_s_row = off;
      off += align64(static_cast<size_t>(ru->s_row.nbytes));
      if (ru->rot_out > 1 && ru->has_out_signs) {
        mu.off_out_signs = off;
        off += align64(static_cast<size_t>(ru->out_signs.nbytes));
      }
      mu.blob_bytes = off;
      m.fitq1_up_meta[static_cast<size_t>(le)] = mu;
      m.fitq1_up_recs[static_cast<size_t>(le)] = ru;
      m.up_exp_bytes = std::max(m.up_exp_bytes, mu.blob_bytes);

      MoeLayerWeights::Fitq1ExpMeta md{};
      md.code = static_cast<uint8_t>(rd->code);
      md.unit = rd->unit;
      md.c256 = csd->c256;
      md.rot_in = static_cast<uint16_t>(rd->rot_in);
      md.rot_out = static_cast<uint16_t>(rd->rot_out);
      off = align64(static_cast<size_t>(rd->streams.nbytes));
      md.off_s_row = off;
      off += align64(static_cast<size_t>(rd->s_row.nbytes));
      if (rd->rot_out > 1 && rd->has_out_signs) {
        md.off_out_signs = off;
        off += align64(static_cast<size_t>(rd->out_signs.nbytes));
      }
      const fitq::TensorRecord* dsrec = nullptr;
      if (rd->rot_in > 1) {
        dsrec = &ff.require(rd->sign_in);
        if (dsrec->kind != fitq::StorageKind::Signs || !dsrec->has_bits) {
          fail("mistral5 fitq1: invalid down sign_in '{}' for expert '{}'", rd->sign_in, ep);
        }
        md.off_sign_in = off;
        off += align64(static_cast<size_t>(dsrec->bits.nbytes));
      }
      md.blob_bytes = off;
      m.fitq1_dn_meta[static_cast<size_t>(le)] = md;
      m.fitq1_dn_recs[static_cast<size_t>(le)] = rd;
      m.fitq1_dn_srecs[static_cast<size_t>(le)] = dsrec;
      m.down_exp_bytes = std::max(m.down_exp_bytes, md.blob_bytes);
    }
  }

  void prepare_fitq1_input(RankCtx& Rk, const DevMatrix& mat, const float* x, int R,
                           bool apply_relu2 = false) {
    if (mat.fitq1_kind == 0) return;
    if (cfg.exact_mode) {
      fitq1::launch_m5_fitq1_rot_f32(x, mat.fitq1_sign_in, R, mat.cols, mat.fitq1_rot_in,
                                     apply_relu2, clamp_c, Rk.fitq1_act.x_rot_f32, Rk.stream);
    } else {
      fitq1::launch_m5_fitq1_rot_a8(x, mat.fitq1_sign_in, R, mat.cols, mat.fitq1_rot_in,
                                    apply_relu2, clamp_c,
                                    Rk.fitq1_act.x_i8, Rk.fitq1_act.x_scale, Rk.fitq1_act.x_sum,
                                    Rk.fitq1_act.x_rot_f32, Rk.stream);
    }
  }

  void run_linear_mat(RankCtx& Rk, const DevMatrix& mat, const float* x, float* y,
                      int R, int M, int K, int ld_x, int ld_y, bool add_to_y, bool det,
                      bool reuse_fitq1_input = false, bool allow_q8_act = true) {
    if (mat.fitq1_kind == 1) {
      if (!reuse_fitq1_input) prepare_fitq1_input(Rk, mat, x, R, false);
      fitq1::launch_m5_fitq1_packed_linear(
          mat.fitq1_code, static_cast<const uint32_t*>(mat.ptr), mat.fitq1_s_row,
          mat.fitq1_out_signs, mat.fitq1_unit, mat.fitq1_c256, mat.fitq1_rot_out,
          Rk.fitq1_act.x_i8, Rk.fitq1_act.x_scale, Rk.fitq1_act.x_sum, Rk.fitq1_act.x_rot_f32,
          R, M, K, ld_y, add_to_y, cfg.exact_mode, det, y, Rk.fitq1_act.y_tmp, Rk.stream);
    } else if (mat.fitq1_kind == 2) {
      if (!reuse_fitq1_input) prepare_fitq1_input(Rk, mat, x, R, false);
      fitq1::launch_m5_fitq1_plain8_linear(
          static_cast<const uint8_t*>(mat.ptr), mat.fitq1_s_row,
          mat.fitq1_out_signs, mat.fitq1_rot_out,
          Rk.fitq1_act.x_i8, Rk.fitq1_act.x_scale, Rk.fitq1_act.x_sum, Rk.fitq1_act.x_rot_f32,
          R, M, K, ld_y, add_to_y, cfg.exact_mode, det, y, Rk.fitq1_act.y_tmp, Rk.stream);
    } else {
      kern::launch_m5_linear(&Rk.cublas, mat.type, mat.ptr, x, y,
                             R, M, K, ld_x, ld_y, add_to_y, cfg.exact_mode, det,
                             allow_q8_act ? Rk.d_q8_x : nullptr, Rk.stream);
    }
  }

  void decode_token_embedding_row(int32_t tok, float* dst) const {
    if (tok < 0 || tok >= V) tok = 0;
    if (fitq_tok_embd) {
      const auto& ff = *mf->fitq();
      if (fitq_tok_embd->kind == fitq::StorageKind::Int8Row) {
        fitq::decode_int8row_row_f32(ff, *fitq_tok_embd, tok, dst);
      } else if (fitq_tok_embd->kind == fitq::StorageKind::PackedRow) {
        fitq::decode_packedrow_row_f32(ff, *fitq_tok_embd, tok, dst);
      } else {
        const size_t eb = fitq::exact_dtype_bytes(fitq_tok_embd->dtype);
        const uint8_t* p = ff.part_data(fitq_tok_embd->data) + static_cast<size_t>(tok) * static_cast<size_t>(D) * eb;
        if (fitq_tok_embd->dtype == fitq::ExactDtype::F32) {
          std::memcpy(dst, p, static_cast<size_t>(D) * sizeof(float));
        } else if (fitq_tok_embd->dtype == fitq::ExactDtype::BF16) {
          const uint16_t* bp = reinterpret_cast<const uint16_t*>(p);
          for (int i = 0; i < D; ++i) dst[i] = fitq::bf16_bits_to_f32(bp[i]);
        } else if (fitq_tok_embd->dtype == fitq::ExactDtype::F16) {
          const uint16_t* fp = reinterpret_cast<const uint16_t*>(p);
          for (int i = 0; i < D; ++i) dst[i] = fitq::f16_bits_to_f32(fp[i]);
        } else {
          fail("mistral5 fitq1: unsupported exact tok_embeddings dtype {}",
               fitq::exact_dtype_name(fitq_tok_embd->dtype));
        }
      }
      return;
    }
    const uint8_t* row_p = h_tok_embd + static_cast<size_t>(tok) * static_cast<size_t>(tok_embd_row_bytes);
    if (tok_embd_type == static_cast<uint32_t>(GgmlType::F32)) {
      std::memcpy(dst, row_p, static_cast<size_t>(D) * sizeof(float));
    } else {
      quant::dequant_row(tok_embd_type, row_p, dst, D);
    }
  }

  void load_mqa_block(const gguf::ModelFiles& src_mf, const std::string& pfx,
                      const RankCtx& Rk, MqaLayerWeights& m) {
    m.attn_norm = upload_f32_tensor(src_mf, find_role(src_mf, pfx, "attn_norm"), 0, D);
    m.attn_q = upload_row_slice(src_mf, find_role(src_mf, pfx, "attn_q"), Rk.q0 * 256, Rk.Q_l * 256, D, "attn_q");
    m.attn_k = upload_row_slice(src_mf, find_role(src_mf, pfx, "attn_k"), 0, 256, D, "attn_k");
    m.attn_v = upload_row_slice(src_mf, find_role(src_mf, pfx, "attn_v"), 0, 256, D, "attn_v");
    m.attn_output = upload_col_slice(src_mf, find_role(src_mf, pfx, "attn_output"),
                                     Rk.q0 * 256, Rk.Q_l * 256, H_q * 256, D, "attn_output");
    m.idx_q_b = upload_row_slice(src_mf, find_role(src_mf, pfx, "indexer.attn_q_b"),
                                 0, idx_H * idx_D, D, "indexer.attn_q_b");
    m.idx_k = upload_row_slice(src_mf, find_role(src_mf, pfx, "indexer.attn_k"),
                               0, idx_D, D, "indexer.attn_k");
    m.idx_proj = upload_row_slice(src_mf, find_role(src_mf, pfx, "indexer.proj"),
                                  0, idx_H, D, "indexer.proj");
    if (const auto* t = find_role_any(src_mf, pfx, {"indexer.q_norm", "indexer.attn_q_norm"}, false)) {
      m.idx_q_norm_w = upload_f32_tensor(src_mf, t, 0, D);
    }
    if (const auto* t = find_role_any(src_mf, pfx, {"indexer.q_norm.bias", "indexer.attn_q_norm.bias"}, false)) {
      m.idx_q_norm_b = upload_f32_tensor(src_mf, t, 0, D);
    }
    if (const auto* t = find_role_any(src_mf, pfx, {"indexer.k_norm", "indexer.attn_k_norm"}, false)) {
      m.idx_k_norm_w = upload_f32_tensor(src_mf, t, 0, idx_D);
    }
    if (const auto* t = find_role_any(src_mf, pfx, {"indexer.k_norm.bias", "indexer.attn_k_norm.bias"}, false)) {
      m.idx_k_norm_b = upload_f32_tensor(src_mf, t, 0, idx_D);
    }
  }

  void load_moe_dense_part(const gguf::ModelFiles& src_mf, const std::string& pfx,
                           const RankCtx& Rk, MoeLayerWeights& m) {
    m.ffn_norm = upload_f32_tensor(src_mf, find_role(src_mf, pfx, "ffn_norm"), 0, D);
    m.sc_norm = upload_f32_tensor(src_mf, find_role(src_mf, pfx, "ffn_shortcut_norm"), 0, D);
    m.gate_inp = upload_row_slice(src_mf, find_role(src_mf, pfx, "ffn_gate_inp"), 0, E, D, "ffn_gate_inp",
                                  load_threads, router_f16);
    if (const auto* tb = find_role_any(src_mf, pfx, {"exp_probs_b.bias", "ffn_exp_probs_b.bias"}, false)) {
      m.exp_bias = upload_f32_tensor(src_mf, tb, 0, E);
    }
    m.routed_down = upload_row_slice(src_mf, find_role(src_mf, pfx, "ffn_routed_down"), 0, D_lat, D, "ffn_routed_down");
    m.routed_norm = upload_f32_tensor(src_mf, find_role(src_mf, pfx, "ffn_routed_norm"), 0, D_lat);
    m.routed_up = upload_row_slice(src_mf, find_role(src_mf, pfx, "ffn_routed_up"), 0, D, D_lat, "ffn_routed_up");
    m.sh_up = upload_row_slice(src_mf, find_role(src_mf, pfx, "ffn_up_shexp"), Rk.sf0, Rk.SF_l, D, "ffn_up_shexp");
    m.sh_down = upload_col_slice(src_mf, find_role(src_mf, pfx, "ffn_down_shexp"),
                                 Rk.sf0, Rk.SF_l, shared_ff, D, "ffn_down_shexp");
    const auto* tu = find_role(src_mf, pfx, "ffn_up_exps");
    const auto* td = find_role(src_mf, pfx, "ffn_down_exps");
    if (!is_supported_routed_expert_type(tu->type) || !is_supported_routed_expert_type(td->type)) {
      fail("mistral5: unsupported routed expert types (got up={}, down={}); supported: FITQ_T2..T5 (58..63), MXFP4 (39), Q8_0, BF16, F16, F32",
           ggml_type_name(tu->type), ggml_type_name(td->type));
    }
    m.ftype_up = tu->type;
    m.ftype_down = td->type;
    m.up_exp_bytes = expert_matrix_bytes(m.ftype_up, exp_ff, D_lat, "ffn_up_exps");
    m.down_exp_bytes = expert_matrix_bytes(m.ftype_down, D_lat, exp_ff, "ffn_down_exps");
    if (static_cast<uint64_t>(E) * static_cast<uint64_t>(m.up_exp_bytes) > tu->nbytes) {
      fail("mistral5: routed expert tensor '{}' byte size {} too small for {} experts", tu->name, tu->nbytes, E);
    }
    if (static_cast<uint64_t>(E) * static_cast<uint64_t>(m.down_exp_bytes) > td->nbytes) {
      fail("mistral5: routed expert tensor '{}' byte size {} too small for {} experts", td->name, td->nbytes, E);
    }
    m.e0 = Rk.e0;
    m.E_l = Rk.E_l;
  }

  void load_rank_dense_and_scratch(RankCtx& Rk) {
    VX_CK(cudaSetDevice(Rk.dev));
    Rk.layers.resize(static_cast<size_t>(hp.n_layer));
    int gdp_i = 0, mqa_i = 0;

    if (mf->is_fitq()) {
      const auto& ff = *mf->fitq();
      const std::string lpfx = ff.names().layers;
      const std::string epfx = ff.names().experts;

      for (int l = 0; l < hp.n_layer; ++l) {
        LayerWeights& lw = Rk.layers[static_cast<size_t>(l)];
        const std::string p = lpfx + std::to_string(l) + ".";
        lw.is_gdp = (kinds[static_cast<size_t>(l)] == model::LayerKind::GDN);
        lw.mixer_idx = lw.is_gdp ? gdp_i++ : mqa_i++;
        lw.ffn_kind = ffn_kinds[static_cast<size_t>(l)];
        lw.attn_wr = precompute_wide_res_fitq1(ff, p, "attention_connection", max_forget);

        if (lw.is_gdp) {
          GdpLayerWeights& g = lw.gdp;
          g.attn_norm = upload_fitq1_f32_tensor(ff, p + "attention_norm.weight", 0, D);
          g.qkv_fused = false;
          g.qkv_gate_fused = false;
          const auto& rq = ff.require(p + "attention.wq.weight");
          const auto& rk = ff.require(p + "attention.wk.weight");
          const auto& rv = ff.require(p + "attention.wv.weight");
          const auto& rg = ff.require(p + "attention.wo_gate.weight");
          const int rq0 = Rk.h0 * 128, nrq = Rk.H_l * 128;
          const int rk0 = Rk.h0 * 384, nrk = Rk.H_l * 384;
          const int rv0 = Rk.h0 * 192, nrv = Rk.H_l * 192;
          const int rg0 = Rk.h0 * 64,  nrg = Rk.H_l * 64;
          const bool can_fuse_qkvg =
              rq.kind == fitq::StorageKind::Packed && rk.kind == fitq::StorageKind::Packed &&
              rv.kind == fitq::StorageKind::Packed && rg.kind == fitq::StorageKind::Packed &&
              rq.has_streams && rq.has_s_row && rk.has_streams && rk.has_s_row &&
              rv.has_streams && rv.has_s_row && rg.has_streams && rg.has_s_row &&
              rq.shape.size() == 2 && rk.shape.size() == 2 && rv.shape.size() == 2 && rg.shape.size() == 2 &&
              rq.shape[1] == D && rk.shape[1] == D && rv.shape[1] == D && rg.shape[1] == D &&
              rq.shape[0] >= rq0 + nrq && rk.shape[0] >= rk0 + nrk &&
              rv.shape[0] >= rv0 + nrv && rg.shape[0] >= rg0 + nrg &&
              rq.code == rk.code && rq.code == rv.code && rq.code == rg.code &&
              rq.unit == rk.unit && rq.unit == rv.unit && rq.unit == rg.unit &&
              rq.rot_in == rk.rot_in && rq.rot_in == rv.rot_in && rq.rot_in == rg.rot_in &&
              rq.sign_in == rk.sign_in && rq.sign_in == rv.sign_in && rq.sign_in == rg.sign_in &&
              rq.rot_out == rk.rot_out && rq.rot_out == rv.rot_out && rq.rot_out == rg.rot_out &&
              rq.has_out_signs == rk.has_out_signs && rq.has_out_signs == rv.has_out_signs &&
              rq.has_out_signs == rg.has_out_signs &&
              rq.rot_in <= 4096 && rq.rot_out <= 4096 && ((D & 15) == 0) &&
              ((rq0 & 15) == 0) && ((rk0 & 15) == 0) && ((rv0 & 15) == 0) && ((rg0 & 15) == 0) &&
              ((nrq & 31) == 0) && ((nrk & 31) == 0) && ((nrv & 31) == 0) && ((nrg & 31) == 0) &&
              (rq0 % rq.rot_out == 0) && (nrq % rq.rot_out == 0) &&
              (rk0 % rq.rot_out == 0) && (nrk % rq.rot_out == 0) &&
              (rv0 % rq.rot_out == 0) && (nrv % rq.rot_out == 0) &&
              (rg0 % rq.rot_out == 0) && (nrg % rq.rot_out == 0);
          if (can_fuse_qkvg) {
            const auto* cs = fitq::code_spec(rq.code);
            if (!cs) fail("mistral5 fitq1: invalid code for GDP qkv+gate in layer {}", l);
            const size_t tile_row_bytes_chk = static_cast<size_t>(D >> 4) * static_cast<size_t>(cs->W) * sizeof(uint32_t);
            auto check_part_bounds = [&](const fitq::TensorRecord& rec, int r0_s, int nr_s, const char* nm) {
              const uint64_t end_row = static_cast<uint64_t>(r0_s + nr_s);
              if (end_row * sizeof(uint16_t) > rec.s_row.nbytes ||
                  (end_row >> 4) * tile_row_bytes_chk > rec.streams.nbytes) {
                fail("mistral5 fitq1: GDP {} part byte size too small in layer {}", nm, l);
              }
              if (rec.rot_out > 1 && rec.has_out_signs &&
                  ((end_row + 31ULL) / 32ULL) * sizeof(uint32_t) > rec.out_signs.nbytes) {
                fail("mistral5 fitq1: GDP {} out_signs byte size too small in layer {}", nm, l);
              }
            };
            check_part_bounds(rq, rq0, nrq, "wq");
            check_part_bounds(rk, rk0, nrk, "wk");
            check_part_bounds(rv, rv0, nrv, "wv");
            check_part_bounds(rg, rg0, nrg, "wo_gate");
            g.qkv_fused = true;
            g.qkv_gate_fused = true;
            DevMatrix& qm = g.qkv_w;
            qm.rows = nrq + nrk + nrv + nrg;
            qm.cols = D;
            qm.fitq1_kind = 1;
            qm.fitq1_code = static_cast<uint8_t>(rq.code);
            qm.fitq1_unit = rq.unit;
            qm.fitq1_c256 = cs->c256;
            qm.fitq1_rot_in = rq.rot_in;
            qm.fitq1_rot_out = rq.rot_out;
            if (rq.rot_in > 1) qm.fitq1_sign_in = get_or_upload_fitq1_signs(ff, Rk, rq.sign_in);
            try {
              // Concatenate s_row [nrq + nrk + nrv + nrg]
              std::vector<uint16_t> sr_all(static_cast<size_t>(qm.rows));
              auto copy_sr = [&](const fitq::TensorRecord& rec, int r0_s, int nr_s, size_t dst_off) {
                std::memcpy(sr_all.data() + dst_off,
                            ff.part_data(rec.s_row) + static_cast<size_t>(r0_s) * sizeof(uint16_t),
                            static_cast<size_t>(nr_s) * sizeof(uint16_t));
              };
              copy_sr(rq, rq0, nrq, 0);
              copy_sr(rk, rk0, nrk, static_cast<size_t>(nrq));
              copy_sr(rv, rv0, nrv, static_cast<size_t>(nrq + nrk));
              copy_sr(rg, rg0, nrg, static_cast<size_t>(nrq + nrk + nrv));
              VX_CK_ALLOC(cudaMalloc(&qm.fitq1_s_row, sr_all.size() * sizeof(uint16_t)));
              VX_CK(cudaMemcpy(qm.fitq1_s_row, sr_all.data(), sr_all.size() * sizeof(uint16_t), cudaMemcpyHostToDevice));

              // Concatenate out_signs bit-slices (all nr_* are multiples of 32 -> exact word-aligned append!)
              if (rq.rot_out > 1 && rq.has_out_signs) {
                std::vector<uint32_t> os_all;
                os_all.reserve(static_cast<size_t>(qm.rows >> 5));
                auto append_os = [&](const fitq::TensorRecord& rec, int r0_s, int nr_s) {
                  const auto sl = extract_sign_bits_slice(
                      reinterpret_cast<const uint32_t*>(ff.part_data(rec.out_signs)), r0_s, nr_s);
                  os_all.insert(os_all.end(), sl.begin(), sl.end());
                };
                append_os(rq, rq0, nrq);
                append_os(rk, rk0, nrk);
                append_os(rv, rv0, nrv);
                append_os(rg, rg0, nrg);
                VX_CK_ALLOC(cudaMalloc(&qm.fitq1_out_signs, os_all.size() * sizeof(uint32_t)));
                VX_CK(cudaMemcpy(qm.fitq1_out_signs, os_all.data(), os_all.size() * sizeof(uint32_t), cudaMemcpyHostToDevice));
              }

              // Concatenate packed 16x16 tile streams
              const size_t tile_row_bytes = static_cast<size_t>(D >> 4) * static_cast<size_t>(cs->W) * sizeof(uint32_t);
              const size_t bq = static_cast<size_t>(nrq >> 4) * tile_row_bytes;
              const size_t bk = static_cast<size_t>(nrk >> 4) * tile_row_bytes;
              const size_t bv = static_cast<size_t>(nrv >> 4) * tile_row_bytes;
              const size_t bg = static_cast<size_t>(nrg >> 4) * tile_row_bytes;
              qm.bytes = bq + bk + bv + bg;
              VX_CK_ALLOC(cudaMalloc(&qm.ptr, qm.bytes));
              uint8_t* dst = static_cast<uint8_t*>(qm.ptr);
              VX_CK(cudaMemcpy(dst, ff.part_data(rq.streams) + static_cast<size_t>(rq0 >> 4) * tile_row_bytes,
                               bq, cudaMemcpyHostToDevice));
              VX_CK(cudaMemcpy(dst + bq, ff.part_data(rk.streams) + static_cast<size_t>(rk0 >> 4) * tile_row_bytes,
                               bk, cudaMemcpyHostToDevice));
              VX_CK(cudaMemcpy(dst + bq + bk, ff.part_data(rv.streams) + static_cast<size_t>(rv0 >> 4) * tile_row_bytes,
                               bv, cudaMemcpyHostToDevice));
              VX_CK(cudaMemcpy(dst + bq + bk + bv, ff.part_data(rg.streams) + static_cast<size_t>(rg0 >> 4) * tile_row_bytes,
                               bg, cudaMemcpyHostToDevice));
            } catch (...) {
              free_dev_mat(qm);
              throw;
            }
          } else {
            g.attn_q = upload_fitq1_row_slice(ff, Rk, p + "attention.wq.weight", rq0, nrq, D, "gdp.wq");
            g.attn_k = upload_fitq1_row_slice(ff, Rk, p + "attention.wk.weight", rk0, nrk, D, "gdp.wk");
            g.attn_v = upload_fitq1_row_slice(ff, Rk, p + "attention.wv.weight", rv0, nrv, D, "gdp.wv");
            g.attn_gate = upload_fitq1_row_slice(ff, Rk, p + "attention.wo_gate.weight", rg0, nrg, D, "gdp.wo_gate");
          }
          g.ssm_out = upload_fitq1_col_slice(ff, Rk, p + "attention.wo.weight",
                                             Rk.h0 * 64, Rk.H_l * 64, H_gdp * 64, D, "gdp.wo");

          const auto& ta = ff.require(p + "attention.w_decay.weight");
          const auto& tb = ff.require(p + "attention.w_beta.weight");
          if (ta.kind == fitq::StorageKind::Exact && tb.kind == fitq::StorageKind::Exact &&
              ta.dtype == tb.dtype && ta.has_data && tb.has_data &&
              (ta.dtype == fitq::ExactDtype::F16 || ta.dtype == fitq::ExactDtype::BF16 || ta.dtype == fitq::ExactDtype::F32)) {
            if (ta.shape.size() != 2 || ta.shape[0] != H_gdp || ta.shape[1] != D ||
                tb.shape.size() != 2 || tb.shape[0] != H_gdp * 3 || tb.shape[1] != D) {
              fail("mistral5 fitq1: GDP w_decay/w_beta shape mismatch in layer {} (expected [{},{}] and [{},{}])",
                   l, H_gdp, D, H_gdp * 3, D);
            }
            const size_t eb = fitq::exact_dtype_bytes(ta.dtype);
            const size_t rb = static_cast<size_t>(D) * eb;
            const uint64_t need_a = static_cast<uint64_t>(Rk.h0 + Rk.H_l) * rb;
            const uint64_t need_b = static_cast<uint64_t>((Rk.h0 + Rk.H_l) * 3) * rb;
            if (need_a > ta.data.nbytes || need_b > tb.data.nbytes) {
              fail("mistral5 fitq1: GDP w_decay/w_beta data size too small in layer {}", l);
            }
            g.ab_fused = true;
            const size_t a_b = static_cast<size_t>(Rk.H_l) * rb;
            const size_t b_b = static_cast<size_t>(Rk.H_l * 3) * rb;
            g.ab_w.type = (ta.dtype == fitq::ExactDtype::F16)
                              ? static_cast<uint32_t>(GgmlType::F16)
                              : ((ta.dtype == fitq::ExactDtype::BF16) ? static_cast<uint32_t>(GgmlType::BF16)
                                                                      : static_cast<uint32_t>(GgmlType::F32));
            g.ab_w.rows = Rk.H_l * 4;
            g.ab_w.cols = D;
            g.ab_w.bytes = a_b + b_b;
            VX_CK_ALLOC(cudaMalloc(&g.ab_w.ptr, g.ab_w.bytes));
            uint8_t* dst = static_cast<uint8_t*>(g.ab_w.ptr);
            VX_CK(cudaMemcpy(dst, ff.part_data(ta.data) + static_cast<size_t>(Rk.h0) * rb, a_b, cudaMemcpyHostToDevice));
            VX_CK(cudaMemcpy(dst + a_b, ff.part_data(tb.data) + static_cast<size_t>(Rk.h0 * 3) * rb, b_b, cudaMemcpyHostToDevice));
          } else {
            g.ab_fused = false;
            g.ssm_alpha = upload_fitq1_row_slice(ff, Rk, p + "attention.w_decay.weight", Rk.h0, Rk.H_l, D, "gdp.w_decay");
            g.ssm_beta = upload_fitq1_row_slice(ff, Rk, p + "attention.w_beta.weight", Rk.h0 * 3, Rk.H_l * 3, D, "gdp.w_beta");
          }

          // Concatenate separate q_conv1d, k_conv1d, v_conv1d [C, 4] into local [H_l * 704, 4]
          const auto cq = decode_fitq1_f32_host(ff, p + "attention.q_conv1d.weight");
          const auto ck = decode_fitq1_f32_host(ff, p + "attention.k_conv1d.weight");
          const auto cv = decode_fitq1_f32_host(ff, p + "attention.v_conv1d.weight");
          if (cq.size() < static_cast<size_t>(H_gdp * 128) * 4 ||
              ck.size() < static_cast<size_t>(H_gdp * 384) * 4 ||
              cv.size() < static_cast<size_t>(H_gdp * 192) * 4) {
            fail("mistral5 fitq1: GDP conv1d weight size too small in layer {}", l);
          }
          std::vector<float> conv_local(static_cast<size_t>(Rk.H_l * 704) * 4, 0.0f);
          float* dst_c = conv_local.data();
          const size_t qn = static_cast<size_t>(Rk.H_l * 128) * 4;
          const size_t kn = static_cast<size_t>(Rk.H_l * 384) * 4;
          const size_t vn = static_cast<size_t>(Rk.H_l * 192) * 4;
          std::memcpy(dst_c, cq.data() + static_cast<size_t>(Rk.h0 * 128) * 4, qn * sizeof(float));
          std::memcpy(dst_c + qn, ck.data() + static_cast<size_t>(Rk.h0 * 384) * 4, kn * sizeof(float));
          std::memcpy(dst_c + qn + kn, cv.data() + static_cast<size_t>(Rk.h0 * 192) * 4, vn * sizeof(float));
          g.conv_w = upload_f32_slice(conv_local, 0, static_cast<int>(conv_local.size()));

          // CRITICAL: FITQ 1.0 stores raw A_log; engine kernel expects ssm_a = -exp(A_log)
          auto a_log = decode_fitq1_f32_host(ff, p + "attention.decay.A_log");
          if (a_log.size() < static_cast<size_t>(H_gdp)) {
            fail("mistral5 fitq1: '{}attention.decay.A_log' has {} elems, expected >= {}", p, a_log.size(), H_gdp);
          }
          for (float& v : a_log) v = -std::exp(v);
          g.ssm_a = upload_f32_slice(a_log, Rk.h0, Rk.H_l);
          g.dt_bias = upload_fitq1_f32_tensor(ff, p + "attention.decay.dt_bias", Rk.h0, Rk.H_l);
          const auto sn_full = decode_fitq1_f32_host(ff, p + "attention.o_norm.weight");
          if (static_cast<int>(sn_full.size()) == 64) {
            std::vector<float> sn_rep(static_cast<size_t>(Rk.H_l) * 64);
            for (int h = 0; h < Rk.H_l; ++h) {
              std::memcpy(sn_rep.data() + static_cast<size_t>(h) * 64, sn_full.data(), 64 * sizeof(float));
            }
            g.ssm_norm = upload_f32_slice(sn_rep, 0, Rk.H_l * 64);
          } else if (sn_full.size() >= static_cast<size_t>(H_gdp) * 64) {
            g.ssm_norm = upload_f32_slice(sn_full, Rk.h0 * 64, Rk.H_l * 64);
          } else {
            fail("mistral5 fitq1: '{}attention.o_norm.weight' has {} elements, expected 64 or {}",
                 p, sn_full.size(), H_gdp * 64);
          }
        } else {
          load_mqa_block_fitq1(ff, p, Rk, lw.mqa);
        }

        if (lw.ffn_kind == model::FfnKind::DenseReLU2) {
          lw.ffn_wr = precompute_wide_res_fitq1(ff, p, "ffn_connection", max_forget);
          lw.dense.ffn_norm = upload_fitq1_f32_tensor(ff, p + "ffn_norm.weight", 0, D);
          lw.dense.ffn_up = upload_fitq1_row_slice(ff, Rk, p + "ffn.ffn.w1.weight", Rk.f0, Rk.F_l, D, "ffn.w1");
          lw.dense.ffn_down = upload_fitq1_col_slice(ff, Rk, p + "ffn.ffn.w2.weight",
                                                     Rk.f0, Rk.F_l, dense_ff, D, "ffn.w2");
        } else if (lw.ffn_kind == model::FfnKind::MoE) {
          lw.ffn_wr = precompute_wide_res_fitq1(ff, p, "ffn_connection", max_forget);
          const auto sc_raw = decode_fitq1_f32_host(ff, p + "shortcut_moe_reader.read_logit");
          if (sc_raw.size() < 3) {
            fail("mistral5 fitq1: '{}shortcut_moe_reader.read_logit' has {} elements, expected >= 3", p, sc_raw.size());
          }
          for (int s = 0; s < 3; ++s) lw.sc_read_w[s] = host_sigmoid(sc_raw[static_cast<size_t>(s)]);
          load_moe_dense_part_fitq1(ff, p, epfx, Rk, lw.moe);
        }
      }

      Rk.output_norm = upload_fitq1_f32_tensor(ff, "norm.weight", 0, D);
      const auto ro_raw = decode_fitq1_f32_host(ff, "wide_residual_readout.read_logit");
      if (ro_raw.size() < 3) fail("mistral5 fitq1: 'wide_residual_readout.read_logit' has {} elements, expected >= 3", ro_raw.size());
      for (int s = 0; s < 3; ++s) Rk.readout_w[s] = host_sigmoid(ro_raw[static_cast<size_t>(s)]);
      const std::string head_name = ff.names().head.empty() ? "output.weight" : ff.names().head;
      Rk.lm_head = upload_fitq1_row_slice(ff, Rk, head_name, Rk.v0, Rk.V_l, D, "output");
    } else {
      for (int l = 0; l < hp.n_layer; ++l) {
        LayerWeights& lw = Rk.layers[static_cast<size_t>(l)];
        const std::string pfx = std::format("blk.{}.", l);
        lw.is_gdp = (kinds[static_cast<size_t>(l)] == model::LayerKind::GDN);
        lw.mixer_idx = lw.is_gdp ? gdp_i++ : mqa_i++;
        lw.ffn_kind = ffn_kinds[static_cast<size_t>(l)];
        lw.attn_wr = precompute_wide_res(*mf, pfx, "attn", max_forget);

        if (lw.is_gdp) {
          GdpLayerWeights& g = lw.gdp;
          g.attn_norm = upload_f32_tensor(*mf, find_role(*mf, pfx, "attn_norm"), 0, D);
          const auto* tq = find_role(*mf, pfx, "attn_q");
          const auto* tk = find_role(*mf, pfx, "attn_k");
          const auto* tv = find_role(*mf, pfx, "attn_v");
          const auto* tg = find_role(*mf, pfx, "attn_gate");
          require_linear_type(tq, "gdp attn_q");
          require_linear_type(tk, "gdp attn_k");
          require_linear_type(tv, "gdp attn_v");
          require_linear_type(tg, "gdp attn_gate");
          if (tq->type == tk->type && tq->type == tv->type) {
            g.qkv_fused = true;
            g.qkv_gate_fused = (tq->type == tg->type);
            const uint64_t rb = row_bytes_checked(tq->type, D, "gdp_qkv");
            if (static_cast<uint64_t>(Rk.h0 + Rk.H_l) * 128ULL * rb > tq->nbytes ||
                static_cast<uint64_t>(Rk.h0 + Rk.H_l) * 384ULL * rb > tk->nbytes ||
                static_cast<uint64_t>(Rk.h0 + Rk.H_l) * 192ULL * rb > tv->nbytes ||
                (g.qkv_gate_fused && static_cast<uint64_t>(Rk.h0 + Rk.H_l) * 64ULL * rb > tg->nbytes)) {
              fail("mistral5: GDP QKV/gate tensor byte size too small in layer {}", l);
            }
            const size_t q_b = static_cast<size_t>(Rk.H_l * 128) * static_cast<size_t>(rb);
            const size_t k_b = static_cast<size_t>(Rk.H_l * 384) * static_cast<size_t>(rb);
            const size_t v_b = static_cast<size_t>(Rk.H_l * 192) * static_cast<size_t>(rb);
            const size_t g_b = g.qkv_gate_fused ? static_cast<size_t>(Rk.H_l * 64) * static_cast<size_t>(rb) : 0ULL;
            g.qkv_w.type = tq->type;
            g.qkv_w.rows = Rk.H_l * (g.qkv_gate_fused ? 768 : 704);
            g.qkv_w.cols = D;
            g.qkv_w.bytes = q_b + k_b + v_b + g_b;
            VX_CK_ALLOC(cudaMalloc(&g.qkv_w.ptr, g.qkv_w.bytes));
            uint8_t* dst = static_cast<uint8_t*>(g.qkv_w.ptr);
            VX_CK(cudaMemcpy(dst, mf->tensor_data(*tq) + static_cast<size_t>(Rk.h0 * 128) * static_cast<size_t>(rb),
                             q_b, cudaMemcpyHostToDevice));
            VX_CK(cudaMemcpy(dst + q_b, mf->tensor_data(*tk) + static_cast<size_t>(Rk.h0 * 384) * static_cast<size_t>(rb),
                             k_b, cudaMemcpyHostToDevice));
            VX_CK(cudaMemcpy(dst + q_b + k_b, mf->tensor_data(*tv) + static_cast<size_t>(Rk.h0 * 192) * static_cast<size_t>(rb),
                             v_b, cudaMemcpyHostToDevice));
            if (g.qkv_gate_fused) {
              VX_CK(cudaMemcpy(dst + q_b + k_b + v_b,
                               mf->tensor_data(*tg) + static_cast<size_t>(Rk.h0 * 64) * static_cast<size_t>(rb),
                               g_b, cudaMemcpyHostToDevice));
            }
          } else {
            g.qkv_fused = false;
            g.qkv_gate_fused = false;
            g.attn_q = upload_row_slice(*mf, tq, Rk.h0 * 128, Rk.H_l * 128, D, "attn_q");
            g.attn_k = upload_row_slice(*mf, tk, Rk.h0 * 384, Rk.H_l * 384, D, "attn_k");
            g.attn_v = upload_row_slice(*mf, tv, Rk.h0 * 192, Rk.H_l * 192, D, "attn_v");
          }
          if (!g.qkv_gate_fused) {
            g.attn_gate = upload_row_slice(*mf, tg, Rk.h0 * 64, Rk.H_l * 64, D, "attn_gate");
          }
          g.ssm_out = upload_col_slice(*mf, find_role(*mf, pfx, "ssm_out"),
                                       Rk.h0 * 64, Rk.H_l * 64, H_gdp * 64, D, "ssm_out");
          const auto* ta = find_role(*mf, pfx, "ssm_alpha");
          const auto* tb = find_role(*mf, pfx, "ssm_beta");
          require_linear_type(ta, "gdp ssm_alpha");
          require_linear_type(tb, "gdp ssm_beta");
          if (ta->type == tb->type) {
            g.ab_fused = true;
            const uint64_t rb = row_bytes_checked(ta->type, D, "gdp_ab");
            if (static_cast<uint64_t>(Rk.h0 + Rk.H_l) * rb > ta->nbytes ||
                static_cast<uint64_t>(Rk.h0 + Rk.H_l) * 3ULL * rb > tb->nbytes) {
              fail("mistral5: GDP alpha/beta tensor byte size too small in layer {}", l);
            }
            const size_t a_b = static_cast<size_t>(Rk.H_l) * static_cast<size_t>(rb);
            const size_t b_b = static_cast<size_t>(Rk.H_l * 3) * static_cast<size_t>(rb);
            g.ab_w.type = ta->type;
            g.ab_w.rows = Rk.H_l * 4;
            g.ab_w.cols = D;
            g.ab_w.bytes = a_b + b_b;
            VX_CK_ALLOC(cudaMalloc(&g.ab_w.ptr, g.ab_w.bytes));
            uint8_t* dst = static_cast<uint8_t*>(g.ab_w.ptr);
            VX_CK(cudaMemcpy(dst, mf->tensor_data(*ta) + static_cast<size_t>(Rk.h0) * static_cast<size_t>(rb),
                             a_b, cudaMemcpyHostToDevice));
            VX_CK(cudaMemcpy(dst + a_b, mf->tensor_data(*tb) + static_cast<size_t>(Rk.h0 * 3) * static_cast<size_t>(rb),
                             b_b, cudaMemcpyHostToDevice));
          } else {
            g.ab_fused = false;
            g.ssm_alpha = upload_row_slice(*mf, ta, Rk.h0, Rk.H_l, D, "ssm_alpha");
            g.ssm_beta = upload_row_slice(*mf, tb, Rk.h0 * 3, Rk.H_l * 3, D, "ssm_beta");
          }

          // Shard conv1d weights [4, 16896] into [4, H_l * 704] matching [q_local, k_local, v_local]
          const auto* tc = find_role(*mf, pfx, "ssm_conv1d");
          const auto conv_full = dequant_tensor_f32_host(*mf, tc);
          const int full_C = H_gdp * 704;
          if (conv_full.size() < static_cast<size_t>(full_C) * 4) {
            fail("mistral5: '{}' has {} elements, expected at least {}", tc->name, conv_full.size(),
                 static_cast<size_t>(full_C) * 4);
          }
          std::vector<float> conv_local(static_cast<size_t>(Rk.H_l * 704) * 4, 0.0f);
          const bool transposed = (tc->shape.size() >= 2 && tc->shape[0] != 4 && tc->shape[1] == 4);
          auto get_cw = [&](int ch, int k) -> float {
            return transposed ? conv_full[static_cast<size_t>(k) * full_C + ch]
                              : conv_full[static_cast<size_t>(ch) * 4 + k];
          };
          int dst_c = 0;
          for (int i = 0; i < Rk.H_l * 128; ++i, ++dst_c)
            for (int k = 0; k < 4; ++k) conv_local[static_cast<size_t>(dst_c) * 4 + k] = get_cw(Rk.h0 * 128 + i, k);
          for (int i = 0; i < Rk.H_l * 384; ++i, ++dst_c)
            for (int k = 0; k < 4; ++k) conv_local[static_cast<size_t>(dst_c) * 4 + k] = get_cw(H_gdp * 128 + Rk.h0 * 384 + i, k);
          for (int i = 0; i < Rk.H_l * 192; ++i, ++dst_c)
            for (int k = 0; k < 4; ++k) conv_local[static_cast<size_t>(dst_c) * 4 + k] = get_cw(H_gdp * 512 + Rk.h0 * 192 + i, k);
          g.conv_w = upload_f32_slice(conv_local, 0, static_cast<int>(conv_local.size()));

          g.ssm_a = upload_f32_tensor(*mf, find_role(*mf, pfx, "ssm_a"), Rk.h0, Rk.H_l);
          g.dt_bias = upload_f32_tensor(*mf, find_role(*mf, pfx, "ssm_dt.bias"), Rk.h0, Rk.H_l);
          const auto* tsn = find_role(*mf, pfx, "ssm_norm");
          const auto sn_full = dequant_tensor_f32_host(*mf, tsn);
          if (static_cast<int>(sn_full.size()) == 64) {
            std::vector<float> sn_rep(static_cast<size_t>(Rk.H_l) * 64);
            for (int h = 0; h < Rk.H_l; ++h)
              std::memcpy(sn_rep.data() + static_cast<size_t>(h) * 64, sn_full.data(), 64 * sizeof(float));
            g.ssm_norm = upload_f32_slice(sn_rep, 0, Rk.H_l * 64);
          } else if (sn_full.size() >= static_cast<size_t>(H_gdp) * 64) {
            g.ssm_norm = upload_f32_slice(sn_full, Rk.h0 * 64, Rk.H_l * 64);
          } else {
            fail("mistral5: '{}' has {} elements, expected 64 or {}", tsn->name, sn_full.size(), H_gdp * 64);
          }
        } else {
          load_mqa_block(*mf, pfx, Rk, lw.mqa);
        }

        if (lw.ffn_kind == model::FfnKind::DenseReLU2) {
          lw.ffn_wr = precompute_wide_res(*mf, pfx, "ffn", max_forget);
          lw.dense.ffn_norm = upload_f32_tensor(*mf, find_role(*mf, pfx, "ffn_norm"), 0, D);
          lw.dense.ffn_up = upload_row_slice(*mf, find_role(*mf, pfx, "ffn_up"), Rk.f0, Rk.F_l, D, "ffn_up");
          lw.dense.ffn_down = upload_col_slice(*mf, find_role(*mf, pfx, "ffn_down"),
                                               Rk.f0, Rk.F_l, dense_ff, D, "ffn_down");
        } else if (lw.ffn_kind == model::FfnKind::MoE) {
          lw.ffn_wr = precompute_wide_res(*mf, pfx, "ffn", max_forget);
          const auto sc_raw = dequant_tensor_f32_host(*mf, find_role(*mf, pfx, "ffn_shortcut_wide_res_read"));
          if (sc_raw.size() < 3) fail("mistral5: '{}ffn_shortcut_wide_res_read' has {} elements, expected >= 3", pfx, sc_raw.size());
          for (int s = 0; s < 3; ++s) lw.sc_read_w[s] = host_sigmoid(sc_raw[static_cast<size_t>(s)]);
          load_moe_dense_part(*mf, pfx, Rk, lw.moe);
        }
      }

      // Global readout & vocab-sharded LM head
      Rk.output_norm = upload_f32_tensor(*mf, find_role(*mf, "", "output_norm"), 0, D);
      const auto ro_raw = dequant_tensor_f32_host(*mf, find_role(*mf, "", "wide_res_readout"));
      if (ro_raw.size() < 3) fail("mistral5: 'wide_res_readout' has {} elements, expected >= 3", ro_raw.size());
      for (int s = 0; s < 3; ++s) Rk.readout_w[s] = host_sigmoid(ro_raw[static_cast<size_t>(s)]);
      const auto* t_out = find_role(*mf, "", "output", false);
      if (!t_out) t_out = find_role(*mf, "", "token_embd");
      Rk.lm_head = upload_row_slice(*mf, t_out, Rk.v0, Rk.V_l, D, "output");
    }

    // Optional MTP sidecar dense weights
    if (mtp_mf) {
      Rk.mtp.loaded = true;
      Rk.mtp.norm_e = upload_f32_tensor(*mtp_mf, find_role(*mtp_mf, "", "mtp.norm_e"), 0, D);
      Rk.mtp.norm_h = upload_f32_tensor(*mtp_mf, find_role(*mtp_mf, "", "mtp.norm_h"), 0, D);
      Rk.mtp.proj = upload_row_slice(*mtp_mf, find_role(*mtp_mf, "", "mtp.proj"), 0, D, 2 * D, "mtp.proj");
      load_mqa_block(*mtp_mf, "mtp.blk.0.", Rk, Rk.mtp.mqa);
      load_moe_dense_part(*mtp_mf, "mtp.blk.0.", Rk, Rk.mtp.moe);
      Rk.mtp.final_norm = upload_f32_tensor(*mtp_mf, find_role_any(*mtp_mf, "", {"mtp.norm", "output_norm"}), 0, D);
    }

    // Allocate per-slot state pools (7-mode KvMode: F32, F16, K32V16, Int8, K16V8, K8V4, Q4)
    const size_t idx_eb = kv_is_f32 ? sizeof(float) : sizeof(__half);
    const size_t kv_tot_elems = static_cast<size_t>(cfg.max_requests) * n_mqa * cfg.max_context * 256ULL;
    const size_t kv_k_scale_b = kv_k_scale_span_bytes(cfg.kv_mode, kv_tot_elems);
    const size_t kv_v_scale_b = kv_v_scale_span_bytes(cfg.kv_mode, kv_tot_elems);
    VX_CK_ALLOC(cudaMalloc(&Rk.d_gdp_S, static_cast<size_t>(cfg.max_requests) * n_gdp * Rk.H_l * 64 * 128 * sizeof(float)));
    VX_CK_ALLOC(cudaMalloc(&Rk.d_gdp_conv, static_cast<size_t>(cfg.max_requests) * n_gdp * 3 * Rk.H_l * 704 * sizeof(float)));
    VX_CK_ALLOC(cudaMalloc(&Rk.d_kv_k, kv_k_span_bytes(cfg.kv_mode, kv_tot_elems)));
    VX_CK_ALLOC(cudaMalloc(&Rk.d_kv_v, kv_v_span_bytes(cfg.kv_mode, kv_tot_elems)));
    if (kv_k_scale_b > 0) VX_CK_ALLOC(cudaMalloc(&Rk.d_kv_k_scale, kv_k_scale_b));
    if (kv_v_scale_b > 0) VX_CK_ALLOC(cudaMalloc(&Rk.d_kv_v_scale, kv_v_scale_b));
    VX_CK_ALLOC(cudaMalloc(&Rk.d_idx_k, static_cast<size_t>(cfg.max_requests) * n_mqa * cfg.max_context * 128 * idx_eb));
    VX_CK_ALLOC(cudaMalloc(&Rk.d_slot_h_final, static_cast<size_t>(cfg.max_requests) * D * sizeof(float)));
    VX_CK_ALLOC(cudaMalloc(&Rk.d_slot_h_mtp, static_cast<size_t>(cfg.max_requests) * D * sizeof(float)));
    if (mtp_mf) {
      const size_t mtp_kv_elems = static_cast<size_t>(cfg.max_requests) * cfg.max_context * 256ULL;
      const size_t mtp_ks_b = kv_k_scale_span_bytes(cfg.kv_mode, mtp_kv_elems);
      const size_t mtp_vs_b = kv_v_scale_span_bytes(cfg.kv_mode, mtp_kv_elems);
      VX_CK_ALLOC(cudaMalloc(&Rk.d_mtp_kv_k, kv_k_span_bytes(cfg.kv_mode, mtp_kv_elems)));
      VX_CK_ALLOC(cudaMalloc(&Rk.d_mtp_kv_v, kv_v_span_bytes(cfg.kv_mode, mtp_kv_elems)));
      if (mtp_ks_b > 0) VX_CK_ALLOC(cudaMalloc(&Rk.d_mtp_kv_k_scale, mtp_ks_b));
      if (mtp_vs_b > 0) VX_CK_ALLOC(cudaMalloc(&Rk.d_mtp_kv_v_scale, mtp_vs_b));
      VX_CK_ALLOC(cudaMalloc(&Rk.d_mtp_idx_k, static_cast<size_t>(cfg.max_requests) * cfg.max_context * 128 * idx_eb));
      // Speculative verify temporary state snapshots (sized for up to 1 chain on <=14 GiB GPUs, else min(max_requests, 8))
      Rk.max_ver_chains = std::min(cfg.max_requests, low_vram ? 1 : 8);
      VX_CK_ALLOC(cudaMalloc(&Rk.d_gdp_S_ver,
                             static_cast<size_t>(Rk.max_ver_chains) * kMaxVerifyChain * n_gdp * Rk.H_l * 64 * 128 * sizeof(float)));
      VX_CK_ALLOC(cudaMalloc(&Rk.d_gdp_conv_ver,
                             static_cast<size_t>(Rk.max_ver_chains) * kMaxVerifyChain * n_gdp * 3 * Rk.H_l * 704 * sizeof(float)));
      VX_CK_ALLOC(cudaMalloc(&Rk.d_h_final_ver,
                             static_cast<size_t>(Rk.max_ver_chains) * kMaxVerifyChain * D * sizeof(float)));
    }

    // Allocate activation scratch buffers
    const int br = Rk.buf_rows;
    VX_CK_ALLOC(cudaMalloc(&Rk.d_emb, static_cast<size_t>(br) * D * sizeof(float)));
    VX_CK_ALLOC(cudaMalloc(&Rk.d_streams, static_cast<size_t>(br) * 3 * D * sizeof(float)));
    VX_CK_ALLOC(cudaMalloc(&Rk.d_x_mix, static_cast<size_t>(br) * D * sizeof(float)));
    VX_CK_ALLOC(cudaMalloc(&Rk.d_x_sc, static_cast<size_t>(br) * D * sizeof(float)));
    VX_CK_ALLOC(cudaMalloc(&Rk.d_x_ffn, static_cast<size_t>(br) * D * sizeof(float)));
    VX_CK_ALLOC(cudaMalloc(&Rk.d_qkv, static_cast<size_t>(br) * Rk.H_l * 704 * sizeof(float)));
    VX_CK_ALLOC(cudaMalloc(&Rk.d_qkv_conv, static_cast<size_t>(br) * Rk.H_l * 704 * sizeof(float)));
    VX_CK_ALLOC(cudaMalloc(&Rk.d_z_gate, static_cast<size_t>(br) * Rk.H_l * 64 * sizeof(float)));
    VX_CK_ALLOC(cudaMalloc(&Rk.d_a_buf, static_cast<size_t>(br) * Rk.H_l * sizeof(float)));
    VX_CK_ALLOC(cudaMalloc(&Rk.d_b_buf, static_cast<size_t>(br) * Rk.H_l * 3 * sizeof(float)));
    VX_CK_ALLOC(cudaMalloc(&Rk.d_u_gdp, static_cast<size_t>(br) * Rk.H_l * 64 * sizeof(float)));
    VX_CK_ALLOC(cudaMalloc(&Rk.d_q_mqa, static_cast<size_t>(br) * Rk.Q_l * 256 * sizeof(float)));
    VX_CK_ALLOC(cudaMalloc(&Rk.d_k_mqa, static_cast<size_t>(br) * 256 * sizeof(float)));
    VX_CK_ALLOC(cudaMalloc(&Rk.d_v_mqa, static_cast<size_t>(br) * 256 * sizeof(float)));
    VX_CK_ALLOC(cudaMalloc(&Rk.d_attn_out, static_cast<size_t>(br) * Rk.Q_l * 256 * sizeof(float)));
    VX_CK_ALLOC(cudaMalloc(&Rk.d_k_idx_raw, static_cast<size_t>(br) * idx_D * sizeof(float)));
    VX_CK_ALLOC(cudaMalloc(&Rk.d_k_idx, static_cast<size_t>(br) * idx_D * sizeof(float)));
    VX_CK_ALLOC(cudaMalloc(&Rk.d_q_ln, static_cast<size_t>(br) * D * sizeof(float)));
    VX_CK_ALLOC(cudaMalloc(&Rk.d_idx_q, static_cast<size_t>(br) * idx_H * idx_D * sizeof(float)));
    VX_CK_ALLOC(cudaMalloc(&Rk.d_idx_w, static_cast<size_t>(br) * idx_H * sizeof(float)));
    // Pre-allocate bounded tiled DSA sparse scratch and WY GDP workspace BEFORE auto expert VRAM budgeting
    // so long-context prefill/decode never fails with mid-run cudaMalloc OOM.
    if ((n_mqa > 0 || mtp_mf) && cfg.max_context > idx_topk) {
      const auto dsa_ws = plan::mistral5_dsa_ws_shape(cfg.max_context, br, idx_topk);
      Rk.dsa_scores_rows_cap = dsa_ws.tile_rows;
      VX_CK_ALLOC(cudaMalloc(&Rk.d_idx_scores, dsa_ws.scores_bytes));
      VX_CK_ALLOC(cudaMalloc(&Rk.d_idx_topk, dsa_ws.topk_bytes));
    }
    if (n_gdp > 0 && br > 8 && !det_mode()) {
      const size_t wy_n = kern::m5_gdp_wy_workspace_floats(br, Rk.H_l);
      VX_CK_ALLOC(cudaMalloc(&Rk.d_wy_ws, wy_n * sizeof(float)));
      Rk.wy_ws_floats = wy_n;
    }
    const size_t split_attn_slots = std::max<size_t>(static_cast<size_t>(std::max(cfg.max_rows, 64)) * 16ULL,
                                                     static_cast<size_t>(br));
    VX_CK_ALLOC(cudaMalloc(&Rk.d_split_attn, split_attn_slots * static_cast<size_t>(Rk.Q_l) * 258ULL * sizeof(float)));
    VX_CK_ALLOC(cudaMalloc(&Rk.d_ff_h, static_cast<size_t>(br) * std::max(Rk.F_l, Rk.SF_l) * sizeof(float)));
    VX_CK_ALLOC(cudaMalloc(&Rk.d_router_logits, static_cast<size_t>(br) * E * sizeof(float)));
    VX_CK_ALLOC(cudaMalloc(&Rk.d_top_ids, static_cast<size_t>(br) * K_top * sizeof(int32_t)));
    VX_CK_ALLOC(cudaMalloc(&Rk.d_top_w, static_cast<size_t>(br) * K_top * sizeof(float)));
    VX_CK_ALLOC(cudaMalloc(&Rk.d_z_in, static_cast<size_t>(br) * D_lat * sizeof(float)));
    VX_CK_ALLOC(cudaMalloc(&Rk.d_z_norm, static_cast<size_t>(br) * D_lat * sizeof(float)));
    VX_CK_ALLOC(cudaMalloc(&Rk.d_u_routed, static_cast<size_t>(br) * D * sizeof(float)));
    VX_CK_ALLOC(cudaMalloc(&Rk.d_h_final, static_cast<size_t>(br) * D * sizeof(float)));
    if (mtp_mf) {
      VX_CK_ALLOC(cudaMalloc(&Rk.d_mtp_cat, static_cast<size_t>(br) * 2 * D * sizeof(float)));
      VX_CK_ALLOC(cudaMalloc(&Rk.d_mtp_x, static_cast<size_t>(br) * D * sizeof(float)));
      VX_CK_ALLOC(cudaMalloc(&Rk.d_mtp_res, static_cast<size_t>(br) * D * sizeof(float)));
    }
    const size_t ar_elems = static_cast<size_t>(br) * (D_lat + D);
    VX_CK_ALLOC(cudaMalloc(&Rk.d_ar_buf, ar_elems * sizeof(float)));
    if (W > 1) {
      for (int p = 0; p < 2; ++p) {
        VX_CK_ALLOC(cudaMalloc(&Rk.d_ar_f16[p], ar_elems * sizeof(__half)));
        if (cfg.exact_mode || cfg.reproducible) {
          VX_CK_ALLOC(cudaMalloc(&Rk.d_ar_f32[p], ar_elems * sizeof(float)));
        }
      }
      VX_CK_ALLOC(cudaHostAlloc(&Rk.h_ar_buf, ar_elems * sizeof(float), cudaHostAllocPortable));
    }
    const int max_k_q8 = std::max({D, D_lat, Rk.F_l, Rk.SF_l, Rk.Q_l * 256, 2 * D});
    VX_CK_ALLOC(cudaMalloc(&Rk.d_q8_x, static_cast<size_t>(br) * static_cast<size_t>((max_k_q8 + 31) / 32) * 36));

    // MoE grouped FITQ-128 / FITQ 1.0 / standard GGUF scratch (scaled leanly on <= 14 GiB GPUs).
    const int cap_limit = low_vram ? 2560 : ((br > 1024 && W >= 4) ? 20480 : 10240);
    Rk.max_cells_cap = std::min(br * K_top, cap_limit);
    Rk.det_cells_cap = std::min(Rk.max_cells_cap, 64 * K_top);
    if (!mf->is_fitq() || mtp_mf) {
      VX_CK_ALLOC(cudaMalloc(&Rk.d_z_xq, static_cast<size_t>(br) * (D_lat >> 7) * sizeof(kern::FitqAct128)));
      VX_CK_ALLOC(cudaMalloc(&Rk.d_exp_hq, static_cast<size_t>(Rk.max_cells_cap) * (exp_ff >> 7) * sizeof(kern::FitqAct128)));
    }
    if (cfg.exact_mode || (mf->is_fitq() && D_lat > 4096)) {
      VX_CK_ALLOC(cudaMalloc(&Rk.d_z_rot_f32, static_cast<size_t>(br) * D_lat * sizeof(float)));
    }
    if (cfg.exact_mode || (mf->is_fitq() && exp_ff > 4096)) {
      VX_CK_ALLOC(cudaMalloc(&Rk.d_exp_h_rot, static_cast<size_t>(Rk.max_cells_cap) * exp_ff * sizeof(float)));
    }
    if (mf->is_fitq()) {
      const int max_k_fitq1 = std::max({D, D_lat, Rk.F_l, Rk.SF_l, Rk.Q_l * 256, Rk.H_l * 64, 2 * D});
      VX_CK_ALLOC(cudaMalloc(&Rk.fitq1_act.x_i8, static_cast<size_t>(br) * static_cast<size_t>(max_k_fitq1)));
      VX_CK_ALLOC(cudaMalloc(&Rk.fitq1_act.x_scale, static_cast<size_t>(br) * sizeof(float)));
      VX_CK_ALLOC(cudaMalloc(&Rk.fitq1_act.x_sum, static_cast<size_t>(br) * sizeof(int32_t)));
      if (cfg.exact_mode || max_k_fitq1 > 4096) {
        VX_CK_ALLOC(cudaMalloc(&Rk.fitq1_act.x_rot_f32,
                               static_cast<size_t>(br) * static_cast<size_t>(max_k_fitq1) * sizeof(float)));
      }
      VX_CK_ALLOC(cudaMalloc(&Rk.d_fitq1_act_up, static_cast<size_t>(E) * sizeof(fitq1::Fitq1ExpertDesc)));
      VX_CK_ALLOC(cudaMalloc(&Rk.d_fitq1_act_dn, static_cast<size_t>(E) * sizeof(fitq1::Fitq1ExpertDesc)));
      VX_CK_ALLOC(cudaMalloc(&Rk.d_fitq1_z_i8, static_cast<size_t>(br) * static_cast<size_t>(D_lat)));
      VX_CK_ALLOC(cudaMalloc(&Rk.d_fitq1_z_scale, static_cast<size_t>(br) * sizeof(float)));
      VX_CK_ALLOC(cudaMalloc(&Rk.d_fitq1_z_sum, static_cast<size_t>(br) * sizeof(int32_t)));
      VX_CK_ALLOC(cudaMalloc(&Rk.d_fitq1_exp_i8, static_cast<size_t>(Rk.max_cells_cap) * static_cast<size_t>(exp_ff)));
      VX_CK_ALLOC(cudaMalloc(&Rk.d_fitq1_exp_scale, static_cast<size_t>(Rk.max_cells_cap) * sizeof(float)));
      VX_CK_ALLOC(cudaMalloc(&Rk.d_fitq1_exp_sum, static_cast<size_t>(Rk.max_cells_cap) * sizeof(int32_t)));
      VX_CK_ALLOC(cudaMalloc(&Rk.d_fitq1_cell_tmp,
                             static_cast<size_t>(Rk.max_cells_cap) * static_cast<size_t>(D_lat) * sizeof(float)));
    }
    VX_CK_ALLOC(cudaMalloc(&Rk.d_exp_h, static_cast<size_t>(Rk.max_cells_cap) * exp_ff * sizeof(float)));
    VX_CK_ALLOC(cudaMalloc(&Rk.d_exp_cell_out, static_cast<size_t>(Rk.det_cells_cap) * D_lat * sizeof(float)));
    VX_CK_ALLOC(cudaMalloc(&Rk.d_exp_ptrs_up, static_cast<size_t>(E) * sizeof(uint64_t)));
    VX_CK_ALLOC(cudaMalloc(&Rk.d_exp_ptrs_down, static_cast<size_t>(E) * sizeof(uint64_t)));
    VX_CK_ALLOC(cudaMalloc(&Rk.d_exp_starts, static_cast<size_t>(E + 1) * sizeof(int32_t)));
    VX_CK_ALLOC(cudaMalloc(&Rk.d_exp_cell_row, static_cast<size_t>(Rk.max_cells_cap) * sizeof(int32_t)));
    VX_CK_ALLOC(cudaMalloc(&Rk.d_exp_cell_w, static_cast<size_t>(Rk.max_cells_cap) * sizeof(float)));
    VX_CK_ALLOC(cudaMalloc(&Rk.d_exp_counts, 2 * sizeof(int32_t)));
    VX_CK_ALLOC(cudaMalloc(&Rk.d_ll8_epoch, sizeof(uint32_t)));
    const uint32_t init_ll8_epoch = 1u;
    VX_CK(cudaMemcpy(Rk.d_ll8_epoch, &init_ll8_epoch, sizeof(uint32_t), cudaMemcpyHostToDevice));
    VX_CK_ALLOC(cudaMalloc(&Rk.d_lm_blk_val, static_cast<size_t>(kLl8MaxRows) * 1024 * sizeof(float)));
    VX_CK_ALLOC(cudaMalloc(&Rk.d_lm_blk_idx, static_cast<size_t>(kLl8MaxRows) * 1024 * sizeof(int32_t)));

    VX_CK_ALLOC(cudaMalloc(&Rk.d_slot_ids, static_cast<size_t>(br) * sizeof(int32_t)));
    VX_CK_ALLOC(cudaMalloc(&Rk.d_pos_ids, static_cast<size_t>(br) * sizeof(int32_t)));
    VX_CK_ALLOC(cudaMalloc(&Rk.d_chain_slots, static_cast<size_t>(br) * sizeof(int32_t)));
    VX_CK_ALLOC(cudaMalloc(&Rk.d_chain_offs, static_cast<size_t>(br) * sizeof(int32_t)));
    VX_CK_ALLOC(cudaMalloc(&Rk.d_chain_lens, static_cast<size_t>(br) * sizeof(int32_t)));

    // Logits & zero-copy GPU Top-K / grammar / penalty scratch (lean on <= 14 GiB GPUs)
    Rk.logits_rows_cap = std::min(br, low_vram ? 4 : 16);
    VX_CK_ALLOC(cudaMalloc(&Rk.d_logits, static_cast<size_t>(Rk.logits_rows_cap) * Rk.V_l * sizeof(float)));
    VX_CK_ALLOC(cudaMalloc(&Rk.d_argmax_val, static_cast<size_t>(br) * sizeof(float)));
    VX_CK_ALLOC(cudaMalloc(&Rk.d_argmax_idx, static_cast<size_t>(br) * sizeof(int32_t)));
    VX_CK_ALLOC(cudaMalloc(&Rk.d_mask_words,
                           static_cast<size_t>(kLl8MaxRows) * static_cast<size_t>(mask_stride_words) * sizeof(uint32_t)));
    VX_CK_ALLOC(cudaMalloc(&Rk.d_pen_desc, static_cast<size_t>(kLl8MaxRows) * sizeof(kern::M5PenaltyDesc)));
    VX_CK_ALLOC(cudaMalloc(&Rk.d_topk_vals, static_cast<size_t>(kLl8MaxRows) * kMaxGpuTopK * sizeof(float)));
    VX_CK_ALLOC(cudaMalloc(&Rk.d_topk_ids, static_cast<size_t>(kLl8MaxRows) * kMaxGpuTopK * sizeof(int32_t)));
    VX_CK_ALLOC(cudaMalloc(&Rk.d_topk_cnt, static_cast<size_t>(kLl8MaxRows) * sizeof(int32_t)));
    VX_CK_ALLOC(cudaMalloc(&Rk.d_trace7, 7 * sizeof(float)));

    VX_CK_ALLOC(cudaHostAlloc(&Rk.h_top_ids, static_cast<size_t>(br) * K_top * sizeof(int32_t), cudaHostAllocPortable));
    VX_CK_ALLOC(cudaHostAlloc(&Rk.h_top_w, static_cast<size_t>(br) * K_top * sizeof(float), cudaHostAllocPortable));
    VX_CK_ALLOC(cudaHostAlloc(&Rk.h_argmax_val, static_cast<size_t>(br) * sizeof(float), cudaHostAllocPortable));
    VX_CK_ALLOC(cudaHostAlloc(&Rk.h_argmax_idx, static_cast<size_t>(br) * sizeof(int32_t), cudaHostAllocPortable));
    VX_CK_ALLOC(cudaHostAlloc(&Rk.h_topk_vals, static_cast<size_t>(kLl8MaxRows) * kMaxGpuTopK * sizeof(float), cudaHostAllocPortable));
    VX_CK_ALLOC(cudaHostAlloc(&Rk.h_topk_ids, static_cast<size_t>(kLl8MaxRows) * kMaxGpuTopK * sizeof(int32_t), cudaHostAllocPortable));
    VX_CK_ALLOC(cudaHostAlloc(&Rk.h_topk_cnt, static_cast<size_t>(kLl8MaxRows) * sizeof(int32_t), cudaHostAllocPortable));
  }

  void load_rank_experts(RankCtx& Rk, uint64_t& out_total_bytes, uint64_t& out_res_bytes, bool& out_any_offload) {
    VX_CK(cudaSetDevice(Rk.dev));
    struct MoeRef {
      const gguf::ModelFiles* src_mf;
      std::string pfx;
      MoeLayerWeights* m;
      int layer_idx;
      bool is_mtp;
    };
    std::vector<MoeRef> refs;
    for (int l = 0; l < hp.n_layer; ++l) {
      if (ffn_kinds[static_cast<size_t>(l)] == model::FfnKind::MoE) {
        refs.push_back({mf, std::format("blk.{}.", l), &Rk.layers[static_cast<size_t>(l)].moe, l, false});
      }
    }
    if (Rk.mtp.loaded) {
      refs.push_back({mtp_mf.get(), "mtp.blk.0.", &Rk.mtp.moe, -1, true});
    }
    out_total_bytes = 0;
    out_res_bytes = 0;
    out_any_offload = false;
    if (refs.empty()) return;

    size_t max_up_b = 0, max_dn_b = 0;
    uint64_t total_need = 0;
    for (const auto& rf : refs) {
      max_up_b = std::max(max_up_b, rf.m->up_exp_bytes);
      max_dn_b = std::max(max_dn_b, rf.m->down_exp_bytes);
      if (rf.m->is_fitq1) {
        for (int le = 0; le < rf.m->E_l; ++le) {
          total_need += rf.m->fitq1_up_meta[static_cast<size_t>(le)].blob_bytes +
                        rf.m->fitq1_dn_meta[static_cast<size_t>(le)].blob_bytes;
        }
      } else {
        total_need += static_cast<uint64_t>(rf.m->E_l) * (rf.m->up_exp_bytes + rf.m->down_exp_bytes);
      }
    }
    out_total_bytes = total_need;

    size_t vram_free = 0, vram_total = 0;
    VX_CK(cudaMemGetInfo(&vram_free, &vram_total));
    const uint64_t margin_b = static_cast<uint64_t>(std::max(0.25, cfg.vram_margin_gb) * 1e9);
    uint64_t budget = (vram_free > margin_b) ? (vram_free - margin_b) : 0ULL;
    if (cfg.expert_vram_gb >= 0.0) {
      const uint64_t cap = static_cast<uint64_t>(cfg.expert_vram_gb * 1e9);
      budget = std::min(budget, cap);
    }

    const bool need_offload = (total_need > budget);
    if (need_offload) {
      // Double-buffered staging pool for S3 pulls: 2 x 16 experts (~76-130 MB max)
      int per_buf = 16;
      while (per_buf > 2 &&
             static_cast<uint64_t>(2 * per_buf) * (max_up_b + max_dn_b) > std::max<uint64_t>(budget / 4, 32ULL << 20)) {
        per_buf /= 2;
      }
      Rk.stage_slots_per_buf = per_buf;
      const uint64_t stage_b = static_cast<uint64_t>(2 * per_buf) * (max_up_b + max_dn_b);
      for (int p = 0; p < 2; ++p) {
        VX_CK_ALLOC(cudaMalloc(&Rk.d_stage_up[p], static_cast<size_t>(per_buf) * max_up_b));
        VX_CK_ALLOC(cudaMalloc(&Rk.d_stage_down[p], static_cast<size_t>(per_buf) * max_dn_b));
      }
      budget = (budget > stage_b) ? (budget - stage_b) : 0ULL;
    }

    // Distribute VRAM expert budget: prioritize 100% VRAM residency for the single MTP layer first (when it fits
    // within 75% of budget), then distribute remaining VRAM evenly across trunk MoE layers.
    const int n_refs = static_cast<int>(refs.size());
    std::vector<int> res_per_ref(static_cast<size_t>(n_refs), 0);
    if (!need_offload) {
      for (int i = 0; i < n_refs; ++i) res_per_ref[static_cast<size_t>(i)] = refs[static_cast<size_t>(i)].m->E_l;
    } else {
      uint64_t rem = budget;
      for (int i = 0; i < n_refs; ++i) {
        if (!refs[static_cast<size_t>(i)].is_mtp) continue;
        const MoeLayerWeights& m = *refs[static_cast<size_t>(i)].m;
        const uint64_t mtp_need = static_cast<uint64_t>(m.E_l) * (m.up_exp_bytes + m.down_exp_bytes);
        if (mtp_need <= (rem * 3ULL) / 4ULL) {
          res_per_ref[static_cast<size_t>(i)] = m.E_l;
          rem -= mtp_need;
        }
      }
      bool added = true;
      while (added) {
        added = false;
        for (int i = 0; i < n_refs; ++i) {
          const MoeLayerWeights& m = *refs[static_cast<size_t>(i)].m;
          const int cur = res_per_ref[static_cast<size_t>(i)];
          if (cur >= m.E_l) continue;
          // Use uniform slot stride (up_exp_bytes + down_exp_bytes) for dynamic LRU swap safety!
          const uint64_t need = m.up_exp_bytes + m.down_exp_bytes;
          if (need <= rem) {
            rem -= need;
            res_per_ref[static_cast<size_t>(i)] = cur + 1;
            added = true;
          }
        }
      }
    }

    // Load optional fitq_stats.json popularity counts once when any FITQ 1.0 MoE layer is partially resident.
    std::vector<uint64_t> fitq1_pop;
    bool has_partial_fitq1 = false;
    for (int i = 0; i < n_refs; ++i) {
      const MoeLayerWeights& m = *refs[static_cast<size_t>(i)].m;
      if (m.is_fitq1 && res_per_ref[static_cast<size_t>(i)] < m.E_l) {
        has_partial_fitq1 = true;
        break;
      }
    }
    if (has_partial_fitq1 && mf->is_fitq() && mf->fitq()) {
      const auto& ff = *mf->fitq();
      ff.verify_used_source_file("fitq_stats.json");
      fitq1_pop = parse_fitq1_expert_popularity(
          ff.folder() / "fitq_stats.json", ff.names().layers, ff.names().experts, hp.n_layer, E);
    }

    // Build per-layer hot-first expert ordering for partially resident FITQ 1.0 layers (hottest in VRAM slots 0..n_res-1!)
    std::vector<std::vector<int>> ref_order(static_cast<size_t>(n_refs));
    uint64_t total_offload_bytes = 0;
    uint64_t total_lru_res_bytes = 0;
    for (int i = 0; i < n_refs; ++i) {
      const auto& rf = refs[static_cast<size_t>(i)];
      const MoeLayerWeights& m = *rf.m;
      const int n_res_i = res_per_ref[static_cast<size_t>(i)];
      if (n_res_i < m.E_l) out_any_offload = true;
      if (m.is_fitq1 && n_res_i > 0 && n_res_i < m.E_l) {
        auto& ord = ref_order[static_cast<size_t>(i)];
        ord.resize(static_cast<size_t>(m.E_l));
        std::iota(ord.begin(), ord.end(), 0);
        if (!fitq1_pop.empty() && rf.layer_idx >= 0 && rf.layer_idx < hp.n_layer) {
          const uint64_t* lpop = fitq1_pop.data() + static_cast<size_t>(rf.layer_idx) * static_cast<size_t>(E);
          std::stable_sort(ord.begin(), ord.end(), [&](int a, int b) {
            return lpop[static_cast<size_t>(m.e0 + a)] > lpop[static_cast<size_t>(m.e0 + b)];
          });
        }
        for (int k = 0; k < n_res_i; ++k) {
          const size_t ule = static_cast<size_t>(ord[static_cast<size_t>(k)]);
          total_lru_res_bytes += m.fitq1_up_meta[ule].blob_bytes + m.fitq1_dn_meta[ule].blob_bytes;
        }
        for (int k = n_res_i; k < m.E_l; ++k) {
          const size_t ule = static_cast<size_t>(ord[static_cast<size_t>(k)]);
          total_offload_bytes += m.fitq1_up_meta[ule].blob_bytes + m.fitq1_dn_meta[ule].blob_bytes;
        }
      } else if (n_res_i < m.E_l) {
        if (m.is_fitq1) {
          for (int le = n_res_i; le < m.E_l; ++le) {
            total_offload_bytes += m.fitq1_up_meta[static_cast<size_t>(le)].blob_bytes +
                                   m.fitq1_dn_meta[static_cast<size_t>(le)].blob_bytes;
          }
        } else {
          total_offload_bytes += static_cast<uint64_t>(m.E_l - n_res_i) * (m.up_exp_bytes + m.down_exp_bytes);
        }
      }
    }

    const auto mi = platform::memory_info();
    uint64_t avail_ram = mi.available;
    if (mi.commit_avail > 0) avail_ram = std::min(avail_ram, mi.commit_avail);
    constexpr uint64_t kHeadroom = 10ULL << 30;
    const uint64_t pinned_budget = (avail_ram > kHeadroom) ? std::min((avail_ram * 6ULL) / 10ULL, avail_ram - kHeadroom) : 0ULL;

    const char* mmap_env = std::getenv("VX_M5_MMAP_OFFLOAD");
    bool use_mmap_offload = false;
    if (mmap_env && *mmap_env) {
      use_mmap_offload = (std::atoi(mmap_env) != 0);
    } else if (total_offload_bytes > 0) {
      // Auto policy: avoid duplicating multi-GB mmap'd weights into pinned RAM when host RAM / Windows commit
      // headroom is tight (prevents OS pagefile thrashing while keeping pinned DMA on large-RAM servers).
      const uint64_t world_offload = total_offload_bytes * static_cast<uint64_t>(W);
      if (world_offload > pinned_budget) {
        use_mmap_offload = true;
      }
    }
    // When sufficient pinned host RAM is available, also mirror initial-VRAM LRU experts in h_up/down_slab so
    // re-loading an evicted hot expert uses direct zero-stall async DMA without CPU bounce repacking.
    const bool pin_all_fitq1_lru =
        !use_mmap_offload && has_partial_fitq1 && total_lru_res_bytes > 0 &&
        ((total_offload_bytes + total_lru_res_bytes) * static_cast<uint64_t>(W) <= pinned_budget);

    // Always allocate the small ~25 MB pinned host bounce buffers when any FITQ 1.0 layer offloads,
    // so zero-copy mmap fallback AND re-loading an evicted initial-VRAM expert both work seamlessly!
    if (has_partial_fitq1 && !Rk.h_stage_up[0]) {
      const int per_buf = std::max(1, Rk.stage_slots_per_buf);
      for (int p = 0; p < 2; ++p) {
        VX_CK_ALLOC(cudaHostAlloc(&Rk.h_stage_up[p], static_cast<size_t>(per_buf) * max_up_b, cudaHostAllocPortable));
        VX_CK_ALLOC(cudaHostAlloc(&Rk.h_stage_down[p], static_cast<size_t>(per_buf) * max_dn_b, cudaHostAllocPortable));
      }
    }

    auto pack_fitq1_range = [&](const fitq::FitqFile& ff, const MoeLayerWeights& m, int le0, int le1,
                                uint8_t* dst_u, uint8_t* dst_d) {
      const int cnt = le1 - le0;
      const int nt = std::min(std::min(load_threads, 8), cnt / 16);
      run_parallel_range(nt, le0, le1, [&](int a, int b) {
        for (int le = a; le < b; ++le) {
          const size_t ule = static_cast<size_t>(le);
          pack_fitq1_expert_blob(ff, *m.fitq1_up_recs[ule], nullptr, m.fitq1_up_meta[ule],
                                 dst_u + m.fitq1_up_meta[ule].slab_off);
          pack_fitq1_expert_blob(ff, *m.fitq1_dn_recs[ule], m.fitq1_dn_srecs[ule], m.fitq1_dn_meta[ule],
                                 dst_d + m.fitq1_dn_meta[ule].slab_off);
        }
      });
    };

    auto pack_fitq1_indexed = [&](const fitq::FitqFile& ff, const MoeLayerWeights& m,
                                  const std::vector<int>& ord, int k0, int k1, bool uniform_slots,
                                  uint8_t* dst_u, uint8_t* dst_d) {
      const int cnt = k1 - k0;
      const int nt = std::min(std::min(load_threads, 8), cnt / 16);
      run_parallel_range(nt, k0, k1, [&](int a, int b) {
        for (int k = a; k < b; ++k) {
          const int le = ord[static_cast<size_t>(k)];
          const size_t ule = static_cast<size_t>(le);
          const size_t ou = uniform_slots ? (static_cast<size_t>(k - k0) * m.up_exp_bytes) : m.h_off_up[ule];
          const size_t od = uniform_slots ? (static_cast<size_t>(k - k0) * m.down_exp_bytes) : m.h_off_dn[ule];
          pack_fitq1_expert_blob(ff, *m.fitq1_up_recs[ule], nullptr, m.fitq1_up_meta[ule], dst_u + ou);
          pack_fitq1_expert_blob(ff, *m.fitq1_dn_recs[ule], m.fitq1_dn_srecs[ule], m.fitq1_dn_meta[ule], dst_d + od);
        }
      });
    };

    out_res_bytes = 0;
    for (int i = 0; i < n_refs; ++i) {
      const auto& rf = refs[static_cast<size_t>(i)];
      MoeLayerWeights& m = *rf.m;
      m.n_res = res_per_ref[static_cast<size_t>(i)];
      const int n_off = m.E_l - m.n_res;

      if (m.is_fitq1) {
        const auto& ff = *rf.src_mf->fitq();
        if (m.n_res > 0 && n_off > 0) {
          // Partially resident FITQ 1.0 layer: hot-first VRAM placement + dynamic zero-copy LRU cache!
          const auto& ord = ref_order[static_cast<size_t>(i)];
          m.lru_enabled = true;
          m.slot_of_exp.assign(static_cast<size_t>(m.E_l), -1);
          m.exp_of_slot.assign(static_cast<size_t>(m.n_res), -1);
          m.slot_lru.assign(static_cast<size_t>(m.n_res), 0ULL);
          m.h_off_up.assign(static_cast<size_t>(m.E_l), std::numeric_limits<size_t>::max());
          m.h_off_dn.assign(static_cast<size_t>(m.E_l), std::numeric_limits<size_t>::max());
          m.lru_clock = static_cast<uint64_t>(m.n_res);
          m.verify_step = 0ULL;
          m.verify_miss_tick.assign(static_cast<size_t>(m.E_l), 0ULL);

          uint64_t actual_res_b = 0;
          for (int s = 0; s < m.n_res; ++s) {
            const int le = ord[static_cast<size_t>(s)];
            m.slot_of_exp[static_cast<size_t>(le)] = s;
            m.exp_of_slot[static_cast<size_t>(s)] = le;
            // Seed hotter experts with higher initial tick so coldest ones evict first
            m.slot_lru[static_cast<size_t>(s)] = static_cast<uint64_t>(m.n_res - s);
            actual_res_b += m.fitq1_up_meta[static_cast<size_t>(le)].blob_bytes +
                            m.fitq1_dn_meta[static_cast<size_t>(le)].blob_bytes;
          }
          const size_t v_ub = static_cast<size_t>(m.n_res) * m.up_exp_bytes;
          const size_t v_db = static_cast<size_t>(m.n_res) * m.down_exp_bytes;
          std::vector<uint8_t> h_u(v_ub), h_d(v_db);
          pack_fitq1_indexed(ff, m, ord, 0, m.n_res, true, h_u.data(), h_d.data());
          VX_CK_ALLOC(cudaMalloc(&m.d_up_slab, v_ub));
          VX_CK_ALLOC(cudaMalloc(&m.d_down_slab, v_db));
          VX_CK(cudaMemcpy(m.d_up_slab, h_u.data(), v_ub, cudaMemcpyHostToDevice));
          VX_CK(cudaMemcpy(m.d_down_slab, h_d.data(), v_db, cudaMemcpyHostToDevice));
          out_res_bytes += actual_res_b;

          bool pinned_ok = false;
          if (!use_mmap_offload) {
            auto try_pin_from = [&](int k0) -> bool {
              m.h_off_up.assign(static_cast<size_t>(m.E_l), std::numeric_limits<size_t>::max());
              m.h_off_dn.assign(static_cast<size_t>(m.E_l), std::numeric_limits<size_t>::max());
              size_t h_ub = 0, h_db = 0;
              for (int k = k0; k < m.E_l; ++k) {
                const size_t ule = static_cast<size_t>(ord[static_cast<size_t>(k)]);
                m.h_off_up[ule] = h_ub;
                m.h_off_dn[ule] = h_db;
                h_ub += m.fitq1_up_meta[ule].blob_bytes;
                h_db += m.fitq1_dn_meta[ule].blob_bytes;
              }
              const cudaError_t e1 = cudaHostAlloc(&m.h_up_slab, h_ub, cudaHostAllocPortable);
              const cudaError_t e2 = (e1 == cudaSuccess) ? cudaHostAlloc(&m.h_down_slab, h_db, cudaHostAllocPortable) : e1;
              if (e1 == cudaSuccess && e2 == cudaSuccess) {
                if (k0 == 0) {
                  for (int s = 0; s < m.n_res; ++s) {
                    const size_t ule = static_cast<size_t>(ord[static_cast<size_t>(s)]);
                    std::memcpy(m.h_up_slab + m.h_off_up[ule],
                                h_u.data() + static_cast<size_t>(s) * m.up_exp_bytes,
                                m.fitq1_up_meta[ule].blob_bytes);
                    std::memcpy(m.h_down_slab + m.h_off_dn[ule],
                                h_d.data() + static_cast<size_t>(s) * m.down_exp_bytes,
                                m.fitq1_dn_meta[ule].blob_bytes);
                  }
                }
                pack_fitq1_indexed(ff, m, ord, m.n_res, m.E_l, false, m.h_up_slab, m.h_down_slab);
                m.h_pinned = true;
                m.h_owned = true;
                return true;
              }
              (void)cudaGetLastError();
              if (m.h_up_slab) { cudaFreeHost(m.h_up_slab); m.h_up_slab = nullptr; }
              if (m.h_down_slab) { cudaFreeHost(m.h_down_slab); m.h_down_slab = nullptr; }
              return false;
            };
            if (pin_all_fitq1_lru) pinned_ok = try_pin_from(0);
            if (!pinned_ok) pinned_ok = try_pin_from(m.n_res);
          }
          if (!pinned_ok) {
            m.h_off_up.assign(static_cast<size_t>(m.E_l), std::numeric_limits<size_t>::max());
            m.h_off_dn.assign(static_cast<size_t>(m.E_l), std::numeric_limits<size_t>::max());
            m.h_up_slab = nullptr;
            m.h_down_slab = nullptr;
            m.h_pinned = false;
            m.h_owned = false;
          }
          continue;
        }

        if (m.n_res > 0) {
          size_t ub = 0, db = 0;
          for (int le = 0; le < m.n_res; ++le) {
            m.fitq1_up_meta[static_cast<size_t>(le)].slab_off = ub;
            m.fitq1_dn_meta[static_cast<size_t>(le)].slab_off = db;
            ub += m.fitq1_up_meta[static_cast<size_t>(le)].blob_bytes;
            db += m.fitq1_dn_meta[static_cast<size_t>(le)].blob_bytes;
          }
          std::vector<uint8_t> h_u(ub), h_d(db);
          pack_fitq1_range(ff, m, 0, m.n_res, h_u.data(), h_d.data());
          VX_CK_ALLOC(cudaMalloc(&m.d_up_slab, ub));
          VX_CK_ALLOC(cudaMalloc(&m.d_down_slab, db));
          VX_CK(cudaMemcpy(m.d_up_slab, h_u.data(), ub, cudaMemcpyHostToDevice));
          VX_CK(cudaMemcpy(m.d_down_slab, h_d.data(), db, cudaMemcpyHostToDevice));
          out_res_bytes += ub + db;

          if (m.n_res == m.E_l) {
            std::vector<fitq1::Fitq1ExpertDesc> du(static_cast<size_t>(m.E_l));
            std::vector<fitq1::Fitq1ExpertDesc> dd(static_cast<size_t>(m.E_l));
            for (int le = 0; le < m.E_l; ++le) {
              const size_t ule = static_cast<size_t>(le);
              du[ule] = make_fitq1_exp_desc(m.fitq1_up_meta[ule], m.dev_up(le), m.fitq1_up_sign_in);
              dd[ule] = make_fitq1_exp_desc(m.fitq1_dn_meta[ule], m.dev_down(le), nullptr);
            }
            VX_CK_ALLOC(cudaMalloc(&m.d_fitq1_all_up, du.size() * sizeof(fitq1::Fitq1ExpertDesc)));
            VX_CK_ALLOC(cudaMalloc(&m.d_fitq1_all_dn, dd.size() * sizeof(fitq1::Fitq1ExpertDesc)));
            VX_CK(cudaMemcpy(m.d_fitq1_all_up, du.data(), du.size() * sizeof(fitq1::Fitq1ExpertDesc), cudaMemcpyHostToDevice));
            VX_CK(cudaMemcpy(m.d_fitq1_all_dn, dd.data(), dd.size() * sizeof(fitq1::Fitq1ExpertDesc), cudaMemcpyHostToDevice));
          }
        }
        if (n_off > 0) {
          size_t ub = 0, db = 0;
          for (int le = m.n_res; le < m.E_l; ++le) {
            m.fitq1_up_meta[static_cast<size_t>(le)].slab_off = ub;
            m.fitq1_dn_meta[static_cast<size_t>(le)].slab_off = db;
            ub += m.fitq1_up_meta[static_cast<size_t>(le)].blob_bytes;
            db += m.fitq1_dn_meta[static_cast<size_t>(le)].blob_bytes;
          }
          bool pinned_ok = false;
          if (!use_mmap_offload) {
            const cudaError_t e1 = cudaHostAlloc(&m.h_up_slab, ub, cudaHostAllocPortable);
            const cudaError_t e2 = (e1 == cudaSuccess) ? cudaHostAlloc(&m.h_down_slab, db, cudaHostAllocPortable) : e1;
            if (e1 == cudaSuccess && e2 == cudaSuccess) {
              pack_fitq1_range(ff, m, m.n_res, m.E_l, m.h_up_slab, m.h_down_slab);
              m.h_pinned = true;
              m.h_owned = true;
              pinned_ok = true;
            } else {
              (void)cudaGetLastError();
              if (m.h_up_slab) { cudaFreeHost(m.h_up_slab); m.h_up_slab = nullptr; }
              if (m.h_down_slab) { cudaFreeHost(m.h_down_slab); m.h_down_slab = nullptr; }
            }
          }
          if (!pinned_ok) {
            m.h_up_slab = nullptr;
            m.h_down_slab = nullptr;
            m.h_pinned = false;
            m.h_owned = false;
          }
        }
        continue;
      }

      const auto* tu = find_role(*rf.src_mf, rf.pfx, "ffn_up_exps");
      const auto* td = find_role(*rf.src_mf, rf.pfx, "ffn_down_exps");
      const uint8_t* src_up_base = rf.src_mf->tensor_data(*tu);
      const uint8_t* src_dn_base = rf.src_mf->tensor_data(*td);

      if (m.n_res > 0) {
        const size_t ub = static_cast<size_t>(m.n_res) * m.up_exp_bytes;
        const size_t db = static_cast<size_t>(m.n_res) * m.down_exp_bytes;
        const uint8_t* su = src_up_base + static_cast<size_t>(m.e0) * m.up_exp_bytes;
        const uint8_t* sd = src_dn_base + static_cast<size_t>(m.e0) * m.down_exp_bytes;
        VX_CK_ALLOC(cudaMalloc(&m.d_up_slab, ub));
        VX_CK_ALLOC(cudaMalloc(&m.d_down_slab, db));
        VX_CK(cudaMemcpy(m.d_up_slab, su, ub, cudaMemcpyHostToDevice));
        VX_CK(cudaMemcpy(m.d_down_slab, sd, db, cudaMemcpyHostToDevice));
        out_res_bytes += ub + db;
      }
      if (n_off > 0) {
        const size_t ub = static_cast<size_t>(n_off) * m.up_exp_bytes;
        const size_t db = static_cast<size_t>(n_off) * m.down_exp_bytes;
        const uint8_t* su = src_up_base + static_cast<size_t>(m.e0 + m.n_res) * m.up_exp_bytes;
        const uint8_t* sd = src_dn_base + static_cast<size_t>(m.e0 + m.n_res) * m.down_exp_bytes;
        bool pinned_ok = false;
        if (!use_mmap_offload) {
          const cudaError_t e1 = cudaHostAlloc(&m.h_up_slab, ub, cudaHostAllocPortable);
          const cudaError_t e2 = (e1 == cudaSuccess) ? cudaHostAlloc(&m.h_down_slab, db, cudaHostAllocPortable) : e1;
          if (e1 == cudaSuccess && e2 == cudaSuccess) {
            std::memcpy(m.h_up_slab, su, ub);
            std::memcpy(m.h_down_slab, sd, db);
            m.h_pinned = true;
            m.h_owned = true;
            pinned_ok = true;
          } else {
            (void)cudaGetLastError();
            if (m.h_up_slab) { cudaFreeHost(m.h_up_slab); m.h_up_slab = nullptr; }
            if (m.h_down_slab) { cudaFreeHost(m.h_down_slab); m.h_down_slab = nullptr; }
          }
        }
        if (!pinned_ok) {
          // Zero-copy mmap fallback: canonical GGUF FITQ-128 / standard GGUF needs zero host duplication!
          m.h_up_slab = const_cast<uint8_t*>(su);
          m.h_down_slab = const_cast<uint8_t*>(sd);
          m.h_pinned = false;
          m.h_owned = false;
        }
      }
    }
  }

  void prof_begin() {
    if (!prof_on) return;
    VX_CK(cudaSetDevice(ranks[0].dev));
    VX_CK(cudaEventRecord(prof_e0, ranks[0].stream));
  }
  void prof_end(double& dst_ms) {
    if (!prof_on) return;
    VX_CK(cudaSetDevice(ranks[0].dev));
    VX_CK(cudaEventRecord(prof_e1, ranks[0].stream));
    VX_CK(cudaEventSynchronize(prof_e1));
    float ms = 0.0f;
    VX_CK(cudaEventElapsedTime(&ms, prof_e0, prof_e1));
    dst_ms += static_cast<double>(ms);
  }
  void prof_print(const char* tag) {
    if (!prof_on || prof.calls <= 0) return;
    const double d = static_cast<double>(prof.calls);
    const double tot = (prof.wide_res + prof.gdp_proj + prof.gdp_ssm + prof.mqa_proj + prof.mqa_attn +
                        prof.dense_ffn + prof.moe_route + prof.moe_shared + prof.moe_exp + prof.allreduce + prof.lm_head) / d;
    std::printf("[m5-prof %-8s n=%d] tot=%.3fms | wide=%.3f gdp_p=%.3f gdp_s=%.3f mqa_p=%.3f mqa_a=%.3f "
                "dense=%.3f moe_r=%.3f moe_sh=%.3f moe_exp=%.3f ar=%.3f lm=%.3f\n",
                tag, prof.calls, tot,
                prof.wide_res / d, prof.gdp_proj / d, prof.gdp_ssm / d, prof.mqa_proj / d, prof.mqa_attn / d,
                prof.dense_ffn / d, prof.moe_route / d, prof.moe_shared / d, prof.moe_exp / d,
                prof.allreduce / d, prof.lm_head / d);
    std::fflush(stdout);
    prof.reset();
  }

  bool det_mode() const { return cfg.exact_mode || cfg.reproducible; }

  // ---- Unified LL8 Eligibility & Pass-Boundary Epoch Management (P1-06) ----
  bool can_use_ll8(int64_t n_elems) const {
    return ll8_enabled && n_elems > 0 && static_cast<size_t>(n_elems) <= ll8_stride;
  }

  void begin_ll8_pass() {
    if (!ll8_enabled) return;
    cur_sync_id = ll8_next_slot;
    for (int r = 0; r < W; ++r) {
      RankCtx& Rk = ranks[static_cast<size_t>(r)];
      VX_CK(cudaSetDevice(Rk.dev));
      kern::launch_m5_bump_epoch(Rk.d_ll8_epoch, Rk.stream);
    }
  }

  // ---- Multi-GPU AllReduce on RankCtx::d_ar_buf (n_elems contiguous floats) ----
  void allreduce_ar_buf(int64_t n_elems, bool force_f32 = false) {
    if (W <= 1 || n_elems <= 0) return;
    prof_begin();
    if (can_use_ll8(n_elems)) {
      if (cur_sync_id >= 256) {
        begin_ll8_pass();
      }
      const int sid = cur_sync_id++;
      ll8_next_slot = (sid + 1) & 3;
      ll8_eager_pending = true;
      for (int r = 0; r < W; ++r) {
        RankCtx& Rk = ranks[static_cast<size_t>(r)];
        VX_CK(cudaSetDevice(Rk.dev));
        kern::launch_m5_ll8_allreduce(ll8_peers, r, W, ll8_is_host, Rk.d_ll8_epoch, sid, ll8_stride,
                                      Rk.d_ar_buf, n_elems, Rk.stream, ll8_use_f16 && !force_f32);
      }
      prof_end(prof.allreduce);
      return;
    }
    const bool use_f32 = force_f32 || cfg.exact_mode || cfg.reproducible;
    const int p = ar_parity;
    ar_parity ^= 1;

    if (p2p_all) {
      const bool use_1root = (!p2p_nvlink && W >= 4);
      kern::PeerPtrs8 peers{};
      for (int r = 0; r < W; ++r) {
        RankCtx& Rk = ranks[static_cast<size_t>(r)];
        VX_CK(cudaSetDevice(Rk.dev));
        // Double-buffered ping-pong barrier: only wait for peers to finish reading parity `p` from TWO AllReduces ago!
        if (ar_buf_in_use[p]) {
          if (use_1root && r != p2p_root) {
            VX_CK(cudaStreamWaitEvent(Rk.stream, ranks[static_cast<size_t>(p2p_root)].ar_done[p], 0));
          } else {
            for (int o = 0; o < W; ++o) {
              if (o != r) VX_CK(cudaStreamWaitEvent(Rk.stream, ranks[static_cast<size_t>(o)].ar_done[p], 0));
            }
          }
        }
        if (use_f32) {
          if (!Rk.d_ar_f32[p]) {
            const size_t max_e = static_cast<size_t>(Rk.buf_rows) * (D_lat + D);
            VX_CK_ALLOC(cudaMalloc(&Rk.d_ar_f32[p], max_e * sizeof(float)));
          }
          VX_CK(cudaMemcpyAsync(Rk.d_ar_f32[p], Rk.d_ar_buf, static_cast<size_t>(n_elems) * sizeof(float),
                                cudaMemcpyDeviceToDevice, Rk.stream));
          peers.ptr[r] = Rk.d_ar_f32[p];
        } else {
          kern::launch_m5_f32_to_f16(Rk.d_ar_buf, Rk.d_ar_f16[p], n_elems, Rk.stream);
          peers.ptr[r] = Rk.d_ar_f16[p];
        }
        VX_CK(cudaEventRecord(Rk.ar_ready[p], Rk.stream));
      }
      if (use_1root) {
        // Mixed PCIe+NVLink topology (when explicitly opted in via VX_M5_P2P=1):
        // 1-Root Reduce on p2p_root (inside NVLink clique!) + Broadcast cuts cross-PCIe traffic by 4.5x!
        RankCtx& Root = ranks[static_cast<size_t>(p2p_root)];
        VX_CK(cudaSetDevice(Root.dev));
        for (int o = 0; o < W; ++o) {
          if (o != p2p_root) VX_CK(cudaStreamWaitEvent(Root.stream, ranks[static_cast<size_t>(o)].ar_ready[p], 0));
        }
        if (use_f32) {
          kern::launch_m5_p2p_allreduce_f32(peers, p2p_root, W, Root.d_ar_buf, n_elems, Root.stream);
          VX_CK(cudaMemcpyAsync(Root.d_ar_f32[p], Root.d_ar_buf, static_cast<size_t>(n_elems) * sizeof(float),
                                cudaMemcpyDeviceToDevice, Root.stream));
        } else {
          // Fused FP16 reduce + round-back so Root and non-root ranks consume 100% bit-identical values (P1-07).
          kern::launch_m5_p2p_allreduce_f16_root(peers, W, Root.d_ar_buf, Root.d_ar_f16[p], n_elems, Root.stream);
        }
        VX_CK(cudaEventRecord(Root.ar_done[p], Root.stream));

        kern::PeerPtrs8 bcast_peer{};
        bcast_peer.ptr[0] = use_f32 ? static_cast<const void*>(Root.d_ar_f32[p])
                                    : static_cast<const void*>(Root.d_ar_f16[p]);
        for (int r = 0; r < W; ++r) {
          if (r == p2p_root) continue;
          RankCtx& Rk = ranks[static_cast<size_t>(r)];
          VX_CK(cudaSetDevice(Rk.dev));
          VX_CK(cudaStreamWaitEvent(Rk.stream, Root.ar_done[p], 0));
          if (use_f32) {
            kern::launch_m5_p2p_allreduce_f32(bcast_peer, 0, 1, Rk.d_ar_buf, n_elems, Rk.stream);
          } else {
            kern::launch_m5_p2p_allreduce_f16(bcast_peer, 0, 1, Rk.d_ar_buf, n_elems, Rk.stream);
          }
          VX_CK(cudaEventRecord(Rk.ar_done[p], Rk.stream));
        }
        ar_buf_in_use[p] = true;
        prof_end(prof.allreduce);
        return;
      }

      for (int r = 0; r < W; ++r) {
        RankCtx& Rk = ranks[static_cast<size_t>(r)];
        VX_CK(cudaSetDevice(Rk.dev));
        for (int o = 0; o < W; ++o) {
          if (o != r) VX_CK(cudaStreamWaitEvent(Rk.stream, ranks[static_cast<size_t>(o)].ar_ready[p], 0));
        }
        if (use_f32) {
          kern::launch_m5_p2p_allreduce_f32(peers, r, W, Rk.d_ar_buf, n_elems, Rk.stream);
        } else {
          kern::launch_m5_p2p_allreduce_f16(peers, r, W, Rk.d_ar_buf, n_elems, Rk.stream);
        }
        VX_CK(cudaEventRecord(Rk.ar_done[p], Rk.stream));
      }
      ar_buf_in_use[p] = true;
      prof_end(prof.allreduce);
      return;
    }

    // Host-pinned fallback AllReduce (PCIe-only / no P2P)
    const size_t bytes = static_cast<size_t>(n_elems) * sizeof(float);
    if (host_ar_bcast_inflight) {
      // Wait for every peer rank [1..W-1] to finish reading `ranks[0].h_ar_buf` from the previous
      // host broadcast before rank 0's next D2H overwrites `ranks[0].h_ar_buf`.
      VX_CK(cudaSetDevice(ranks[0].dev));
      for (int o = 1; o < W; ++o) {
        VX_CK(cudaStreamWaitEvent(ranks[0].stream, ranks[static_cast<size_t>(o)].ar_done[0], 0));
      }
      host_ar_bcast_inflight = false;
    }
    for (int r = 0; r < W; ++r) {
      RankCtx& Rk = ranks[static_cast<size_t>(r)];
      VX_CK(cudaSetDevice(Rk.dev));
      VX_CK(cudaMemcpyAsync(Rk.h_ar_buf, Rk.d_ar_buf, bytes, cudaMemcpyDeviceToHost, Rk.stream));
    }
    for (int r = 0; r < W; ++r) {
      VX_CK(cudaSetDevice(ranks[static_cast<size_t>(r)].dev));
      VX_CK(cudaStreamSynchronize(ranks[static_cast<size_t>(r)].stream));
    }
    float* acc = ranks[0].h_ar_buf;
    for (int64_t i = 0; i < n_elems; ++i) acc[i] = 0.0f + acc[i];
    for (int r = 1; r < W; ++r) {
      const float* src = ranks[static_cast<size_t>(r)].h_ar_buf;
      for (int64_t i = 0; i < n_elems; ++i) acc[i] += src[i];
    }
    for (int r = 0; r < W; ++r) {
      RankCtx& Rk = ranks[static_cast<size_t>(r)];
      VX_CK(cudaSetDevice(Rk.dev));
      VX_CK(cudaMemcpyAsync(Rk.d_ar_buf, acc, bytes, cudaMemcpyHostToDevice, Rk.stream));
      VX_CK(cudaEventRecord(Rk.ar_done[0], Rk.stream));
    }
    host_ar_bcast_inflight = true;
    prof_end(prof.allreduce);
  }

  bool same_fitq1_input(const DevMatrix& a, const DevMatrix& b) const {
    return a.fitq1_kind != 0 && b.fitq1_kind != 0 &&
           a.cols == b.cols && a.fitq1_rot_in == b.fitq1_rot_in &&
           a.fitq1_sign_in == b.fitq1_sign_in;
  }

  void run_gdp_projs(RankCtx& Rk, const GdpLayerWeights& g, int R, int conv_C, bool det) {
    if (g.qkv_gate_fused) {
      if (g.qkv_w.fitq1_kind == 1) {
        prepare_fitq1_input(Rk, g.qkv_w, Rk.d_x_mix, R, false);
        fitq1::launch_m5_fitq1_packed_linear_split2(
            g.qkv_w.fitq1_code, static_cast<const uint32_t*>(g.qkv_w.ptr), g.qkv_w.fitq1_s_row,
            g.qkv_w.fitq1_out_signs, g.qkv_w.fitq1_unit, g.qkv_w.fitq1_c256, g.qkv_w.fitq1_rot_out,
            Rk.fitq1_act.x_i8, Rk.fitq1_act.x_scale, Rk.fitq1_act.x_sum, Rk.fitq1_act.x_rot_f32,
            R, conv_C, Rk.H_l * 768, D, Rk.d_qkv, conv_C, Rk.d_z_gate, Rk.H_l * 64,
            cfg.exact_mode, det, Rk.stream);
      } else {
        kern::launch_m5_linear_split2(&Rk.cublas, g.qkv_w.type, g.qkv_w.ptr, Rk.d_x_mix,
                                      Rk.d_qkv, conv_C, Rk.d_z_gate, Rk.H_l * 64,
                                      R, conv_C, Rk.H_l * 768, D, D, cfg.exact_mode, det, Rk.d_q8_x, Rk.stream);
      }
    } else {
      const DevMatrix* last_in = nullptr;
      if (g.qkv_fused) {
        kern::launch_m5_linear(&Rk.cublas, g.qkv_w.type, g.qkv_w.ptr, Rk.d_x_mix, Rk.d_qkv,
                               R, conv_C, D, D, conv_C, false, cfg.exact_mode, det, Rk.d_q8_x, Rk.stream);
      } else {
        run_linear_mat(Rk, g.attn_q, Rk.d_x_mix, Rk.d_qkv, R, Rk.H_l * 128, D, D, conv_C, false, det, false);
        if (g.attn_q.fitq1_kind != 0) last_in = &g.attn_q;
        const bool rk = last_in && same_fitq1_input(*last_in, g.attn_k);
        run_linear_mat(Rk, g.attn_k, Rk.d_x_mix, Rk.d_qkv + Rk.H_l * 128, R, Rk.H_l * 384, D, D, conv_C, false, det, rk);
        if (g.attn_k.fitq1_kind != 0) last_in = &g.attn_k;
        const bool rv = last_in && same_fitq1_input(*last_in, g.attn_v);
        run_linear_mat(Rk, g.attn_v, Rk.d_x_mix, Rk.d_qkv + Rk.H_l * 512, R, Rk.H_l * 192, D, D, conv_C, false, det, rv);
        if (g.attn_v.fitq1_kind != 0) last_in = &g.attn_v;
      }
      const bool rg = last_in && same_fitq1_input(*last_in, g.attn_gate);
      run_linear_mat(Rk, g.attn_gate, Rk.d_x_mix, Rk.d_z_gate, R, Rk.H_l * 64, D, D, Rk.H_l * 64, false, det, rg);
    }
    if (g.ab_fused) {
      kern::launch_m5_linear_split2(&Rk.cublas, g.ab_w.type, g.ab_w.ptr, Rk.d_x_mix,
                                    Rk.d_a_buf, Rk.H_l, Rk.d_b_buf, Rk.H_l * 3,
                                    R, Rk.H_l, Rk.H_l * 4, D, D, cfg.exact_mode, det, Rk.d_q8_x, Rk.stream);
    } else {
      run_linear_mat(Rk, g.ssm_alpha, Rk.d_x_mix, Rk.d_a_buf, R, Rk.H_l, D, D, Rk.H_l, false, det);
      run_linear_mat(Rk, g.ssm_beta, Rk.d_x_mix, Rk.d_b_buf, R, Rk.H_l * 3, D, D, Rk.H_l * 3, false, det);
    }
  }

  void run_clamped_mlp(RankCtx& Rk, const DevMatrix& up, const DevMatrix& down,
                       const float* x_in, float* y_out, int R, int inter, bool det) {
    run_linear_mat(Rk, up, x_in, Rk.d_ff_h, R, inter, D, D, inter, false, det);
    if (down.fitq1_kind != 0) {
      prepare_fitq1_input(Rk, down, Rk.d_ff_h, R, /*apply_relu2=*/true);
      run_linear_mat(Rk, down, Rk.d_ff_h, y_out, R, D, inter, inter, D, false, det, /*reuse_fitq1_input=*/true);
    } else {
      kern::launch_m5_clamped_relu2_inplace(Rk.d_ff_h, static_cast<int64_t>(R) * inter, clamp_c, Rk.stream);
      run_linear_mat(Rk, down, Rk.d_ff_h, y_out, R, D, inter, inter, D, false, det);
    }
  }

  void gather_embeddings_to_gpus(const std::vector<int32_t>& tokens) {
    if (emb_inflight) {
      for (int r = 0; r < W; ++r) {
        VX_CK(cudaSetDevice(ranks[static_cast<size_t>(r)].dev));
        VX_CK(cudaEventSynchronize(ranks[static_cast<size_t>(r)].emb_done));
      }
      emb_inflight = false;
    }
    const int R = static_cast<int>(tokens.size());
    const int nt = (R >= 64 && load_threads > 1) ? std::min(load_threads, R / 32) : 1;
    run_parallel_range(nt, 0, R, [&](int r0, int r1) {
      for (int r = r0; r < r1; ++r) {
        decode_token_embedding_row(tokens[static_cast<size_t>(r)], h_emb_pinned + static_cast<size_t>(r) * D);
      }
    });
    const size_t bytes = static_cast<size_t>(R) * D * sizeof(float);
    for (int r = 0; r < W; ++r) {
      RankCtx& Rk = ranks[static_cast<size_t>(r)];
      VX_CK(cudaSetDevice(Rk.dev));
      VX_CK(cudaMemcpyAsync(Rk.d_emb, h_emb_pinned, bytes, cudaMemcpyHostToDevice, Rk.stream));
      VX_CK(cudaEventRecord(Rk.emb_done, Rk.stream));
    }
    emb_inflight = true;
  }

  void enqueue_dsa_topk_tiled(RankCtx& Rk, int R, const void* idx_k_pool, int n_kv_layers, int eff_kv_l,
                              bool det = false, bool single_slot_prefill = false, int max_kv_len = 0) {
    if (R <= 0) return;
    if (!Rk.d_idx_scores || !Rk.d_idx_topk || Rk.dsa_scores_rows_cap <= 0 || R > Rk.buf_rows) {
      fail("mistral5: DSA sparse scratch not pre-allocated for R={} (buf_rows={}, max_context={})",
           R, Rk.buf_rows, cfg.max_context);
    }
    for (int r0 = 0; r0 < R; r0 += Rk.dsa_scores_rows_cap) {
      const int nr = std::min(Rk.dsa_scores_rows_cap, R - r0);
      kern::launch_m5_dsa_topk(
          Rk.d_idx_q + static_cast<size_t>(r0) * idx_H * idx_D,
          Rk.d_idx_w + static_cast<size_t>(r0) * idx_H,
          idx_k_pool,
          Rk.d_slot_ids + r0, Rk.d_pos_ids + r0,
          nr, cfg.max_context, n_kv_layers, eff_kv_l,
          idx_H, idx_D, idx_topk, kv_is_f32,
          Rk.d_idx_scores,
          Rk.d_idx_topk + static_cast<size_t>(r0) * idx_topk,
          Rk.stream, det, single_slot_prefill, max_kv_len);
    }
  }

  void ensure_wy_scratch(RankCtx& Rk, int T) {
    const size_t need = kern::m5_gdp_wy_workspace_floats(T, Rk.H_l);
    if (Rk.d_wy_ws && Rk.wy_ws_floats >= need) return;
    invalidate_graph_cache();
    VX_CK(cudaSetDevice(Rk.dev));
    VX_CK(cudaStreamSynchronize(Rk.stream));
    free_dev(reinterpret_cast<void*&>(Rk.d_wy_ws));
    Rk.wy_ws_floats = 0;
    VX_CK_ALLOC(cudaMalloc(&Rk.d_wy_ws, need * sizeof(float)));
    Rk.wy_ws_floats = need;
  }

  bool can_use_fused_lm_argmax(int R, bool want_logits) const {
    if (want_logits || R <= 0 || R > kLl8MaxRows || (D & 31) != 0) return false;
    for (int r = 0; r < W; ++r) {
      const RankCtx& Rk = ranks[static_cast<size_t>(r)];
      if (Rk.V_l <= 0) return false;
      const bool q8_ok = (Rk.lm_head.fitq1_kind == 0 && Rk.lm_head.type == static_cast<uint32_t>(GgmlType::Q8_0));
      const bool p8_ok = (Rk.lm_head.fitq1_kind == 2 && Rk.lm_head.fitq1_rot_out == 1 && (D & 15) == 0);
      if (!q8_ok && !p8_ok) return false;
    }
    return true;
  }

  bool can_use_fast_graph(int R, bool want_logits, int eff_topk = 0, bool any_pen = false) const {
    if (!graphs_enabled || R < 1 || R > kLl8MaxRows) return false;
    if (R * K_top > ranks[0].max_cells_cap) return false;
    const bool need_logits_buf = want_logits || (eff_topk > 0) || any_pen;
    if (need_logits_buf || !can_use_fused_lm_argmax(R, false)) {
      for (int r = 0; r < W; ++r) {
        if (R > ranks[static_cast<size_t>(r)].logits_rows_cap) return false;
      }
    }
    return true;
  }

  // ---- Shared Sparse MQA + DSA Block (used by both trunk layers and MTP blk.0!) ----
  void run_mqa_dsa(int R, int max_kv_len, bool is_prefill_single, int pf_slot, int pf_pos0,
                   int n_kv_layers, int kv_l, bool is_mtp) {
    const bool need_sparse = (max_kv_len > idx_topk);
    for (int r = 0; r < W; ++r) {
      RankCtx& Rk = ranks[static_cast<size_t>(r)];
      VX_CK(cudaSetDevice(Rk.dev));
      const MqaLayerWeights& m = is_mtp ? Rk.mtp.mqa : Rk.layers[static_cast<size_t>(kv_l)].mqa;
      const int eff_kv_l = is_mtp ? 0 : Rk.layers[static_cast<size_t>(kv_l)].mixer_idx;
      void* kv_k_pool = is_mtp ? Rk.d_mtp_kv_k : Rk.d_kv_k;
      void* kv_v_pool = is_mtp ? Rk.d_mtp_kv_v : Rk.d_kv_v;
      void* kv_ks_pool = is_mtp ? Rk.d_mtp_kv_k_scale : Rk.d_kv_k_scale;
      void* kv_vs_pool = is_mtp ? Rk.d_mtp_kv_v_scale : Rk.d_kv_v_scale;
      void* idx_k_pool = is_mtp ? Rk.d_mtp_idx_k : Rk.d_idx_k;

      if (prof_on && r == 0) prof_begin();
      const bool det = det_mode();
      const DevMatrix* last_in = nullptr;
      run_linear_mat(Rk, m.attn_q, Rk.d_x_mix, Rk.d_q_mqa, R, Rk.Q_l * 256, D, D, Rk.Q_l * 256, false, det, false);
      if (m.attn_q.fitq1_kind != 0) last_in = &m.attn_q;
      const bool rk = last_in && same_fitq1_input(*last_in, m.attn_k);
      run_linear_mat(Rk, m.attn_k, Rk.d_x_mix, Rk.d_k_mqa, R, 256, D, D, 256, false, det, rk);
      if (m.attn_k.fitq1_kind != 0) last_in = &m.attn_k;
      const bool rv = last_in && same_fitq1_input(*last_in, m.attn_v);
      run_linear_mat(Rk, m.attn_v, Rk.d_x_mix, Rk.d_v_mqa, R, 256, D, D, 256, false, det, rv);
      if (m.attn_v.fitq1_kind != 0) last_in = &m.attn_v;
      const bool rix = last_in && same_fitq1_input(*last_in, m.idx_k);
      run_linear_mat(Rk, m.idx_k, Rk.d_x_mix, Rk.d_k_idx_raw, R, idx_D, D, D, idx_D, false, det, rix);
      kern::launch_m5_layernorm(Rk.d_k_idx_raw, m.idx_k_norm_w, m.idx_k_norm_b, ln_eps,
                                Rk.d_k_idx, R, idx_D, Rk.stream);
      if (prof_on && r == 0) prof_end(prof.mqa_proj);

      if (prof_on && r == 0) prof_begin();
      kern::launch_m5_kv_append(Rk.d_k_mqa, Rk.d_v_mqa, Rk.d_k_idx,
                                kv_k_pool, kv_v_pool, idx_k_pool,
                                Rk.d_slot_ids, Rk.d_pos_ids, R, cfg.max_context, n_kv_layers, eff_kv_l,
                                cfg.kv_mode, Rk.stream, kv_ks_pool, kv_vs_pool);

      const int32_t* sparse_ptr = nullptr;
      if (need_sparse) {
        kern::launch_m5_layernorm(Rk.d_x_mix, m.idx_q_norm_w, m.idx_q_norm_b, ln_eps,
                                  Rk.d_q_ln, R, D, Rk.stream);
        run_linear_mat(Rk, m.idx_q_b, Rk.d_q_ln, Rk.d_idx_q, R, idx_H * idx_D, D, D, idx_H * idx_D, false, det);
        run_linear_mat(Rk, m.idx_proj, Rk.d_x_mix, Rk.d_idx_w, R, idx_H, D, D, idx_H, false, det);
        enqueue_dsa_topk_tiled(Rk, R, idx_k_pool, n_kv_layers, eff_kv_l, det, is_prefill_single, max_kv_len);
        sparse_ptr = Rk.d_idx_topk;
      }

      if (is_prefill_single && R > 64 && !det) {
        const size_t slot_elems = (static_cast<size_t>(pf_slot) * n_kv_layers + eff_kv_l) * cfg.max_context * 256ULL;
        const size_t k_off = kv_k_span_bytes(cfg.kv_mode, slot_elems);
        const size_t v_off = kv_v_span_bytes(cfg.kv_mode, slot_elems);
        const size_t ks_off = kv_k_scale_span_bytes(cfg.kv_mode, slot_elems);
        const size_t vs_off = kv_v_scale_span_bytes(cfg.kv_mode, slot_elems);
        const void* ks_slot = kv_ks_pool ? (static_cast<const uint8_t*>(kv_ks_pool) + ks_off) : nullptr;
        const void* vs_slot = kv_vs_pool ? (static_cast<const uint8_t*>(kv_vs_pool) + vs_off) : nullptr;
        kern::launch_m5_mqa_prefill(Rk.d_q_mqa,
                                    static_cast<const uint8_t*>(kv_k_pool) + k_off,
                                    static_cast<const uint8_t*>(kv_v_pool) + v_off,
                                    sparse_ptr, idx_topk, R, pf_pos0, Rk.Q_l, cfg.kv_mode,
                                    Rk.d_attn_out, Rk.stream, ks_slot, vs_slot);
      } else {
        kern::launch_m5_mqa_decode(Rk.d_q_mqa, kv_k_pool, kv_v_pool,
                                   Rk.d_slot_ids, Rk.d_pos_ids, sparse_ptr, idx_topk,
                                   R, Rk.Q_l, cfg.max_context, n_kv_layers, eff_kv_l,
                                   max_kv_len, cfg.kv_mode, Rk.d_split_attn, Rk.d_attn_out, Rk.stream,
                                   det ? 1 : 0, kv_ks_pool, kv_vs_pool);
      }
      if (prof_on && r == 0) prof_end(prof.mqa_attn);

      if (prof_on && r == 0) prof_begin();
      run_linear_mat(Rk, m.attn_output, Rk.d_attn_out, Rk.d_ar_buf, R, D, Rk.Q_l * 256, Rk.Q_l * 256, D, false, det);
      if (prof_on && r == 0) prof_end(prof.mqa_proj);
    }
    allreduce_ar_buf(static_cast<int64_t>(R) * D);
  }

  // ---- Single-Rank 100% GPU-Side Resident MoE (ZERO Host Sync, CUDA-Graph Safe!) ----
  void enqueue_resident_moe_routed_chunk(RankCtx& Rk, const MoeLayerWeights& m, int r,
                                         int r0, int rb, bool use_det) {
    const float* x_sc_sub = Rk.d_x_sc + static_cast<size_t>(r0) * D;
    float* ar_sub = Rk.d_ar_buf + static_cast<size_t>(r0) * D_lat;

    if (prof_on && r == 0) prof_begin();
    run_linear_mat(Rk, m.gate_inp, x_sc_sub, Rk.d_router_logits, rb, E, D, D, E, false, use_det, false, false);
    if (m.is_fitq1) {
      fitq1::launch_m5_fitq1_router_topk_bucket_resident(
          Rk.d_router_logits, m.exp_bias, rb, E, K_top,
          bias_in_logits, weights_norm, routed_scale,
          m.e0, m.E_l, D_lat,
          m.d_fitq1_all_up, m.d_fitq1_all_dn,
          Rk.d_top_ids, Rk.d_top_w,
          Rk.d_fitq1_act_up, Rk.d_fitq1_act_dn, Rk.d_exp_starts,
          Rk.d_exp_cell_row, Rk.d_exp_cell_w, Rk.d_exp_counts, ar_sub, Rk.stream);
    } else {
      kern::launch_m5_router_topk_bucket_resident(
          Rk.d_router_logits, m.exp_bias, rb, E, K_top,
          bias_in_logits, weights_norm, routed_scale,
          m.e0, m.E_l, D_lat,
          m.d_up_slab, m.up_exp_bytes, m.d_down_slab, m.down_exp_bytes,
          Rk.d_top_ids, Rk.d_top_w,
          Rk.d_exp_ptrs_up, Rk.d_exp_ptrs_down, Rk.d_exp_starts,
          Rk.d_exp_cell_row, Rk.d_exp_cell_w, Rk.d_exp_counts, ar_sub, Rk.stream);
    }
    if (prof_on && r == 0) prof_end(prof.moe_route);

    if (prof_on && r == 0) prof_begin();
    run_linear_mat(Rk, m.routed_down, x_sc_sub, Rk.d_z_in, rb, D_lat, D, D, D_lat, false, use_det);
    const int ng_max = std::min(rb * K_top, m.E_l);
    const int cells_max = rb * K_top;
    const bool decode_fast = use_det || (rb <= 8);
    const bool cell_reduce = use_det || (rb <= 8 && cells_max <= Rk.det_cells_cap);
    float* down_dst = cell_reduce ? Rk.d_exp_cell_out : ar_sub;
    const bool atomic_out = !cell_reduce;

    if (m.is_fitq1) {
      if (cfg.exact_mode) {
        fitq1::launch_m5_fitq1_rot_f32(Rk.d_z_in, m.fitq1_up_sign_in, rb, D_lat, m.fitq1_up_rot_in,
                                       false, 0.0f, Rk.d_z_rot_f32, Rk.stream);
      } else {
        fitq1::launch_m5_fitq1_rot_a8(Rk.d_z_in, m.fitq1_up_sign_in, rb, D_lat, m.fitq1_up_rot_in,
                                      false, 0.0f, Rk.d_fitq1_z_i8, Rk.d_fitq1_z_scale, Rk.d_fitq1_z_sum,
                                      Rk.d_z_rot_f32, Rk.stream);
      }
      fitq1::launch_m5_fitq1_moe_up(
          ng_max, cells_max, D_lat, exp_ff, cfg.exact_mode, use_det, decode_fast,
          Rk.d_fitq1_act_up, Rk.d_exp_starts, Rk.d_exp_cell_row,
          Rk.d_fitq1_z_i8, Rk.d_fitq1_z_scale, Rk.d_fitq1_z_sum, Rk.d_z_rot_f32,
          Rk.d_exp_h, Rk.stream, Rk.d_exp_counts);
      if (cfg.exact_mode) {
        fitq1::launch_m5_fitq1_moe_rot_f32(
            Rk.d_exp_h, Rk.d_fitq1_act_dn, Rk.d_exp_starts, ng_max, cells_max, exp_ff,
            true, clamp_c, Rk.d_exp_h_rot, Rk.stream, Rk.d_exp_counts);
      } else {
        fitq1::launch_m5_fitq1_moe_rot_a8(
            Rk.d_exp_h, Rk.d_fitq1_act_dn, Rk.d_exp_starts, ng_max, cells_max, exp_ff,
            true, clamp_c, Rk.d_fitq1_exp_i8, Rk.d_fitq1_exp_scale, Rk.d_fitq1_exp_sum,
            Rk.d_exp_h_rot, Rk.stream, Rk.d_exp_counts);
      }
      fitq1::launch_m5_fitq1_moe_down(
          ng_max, cells_max, exp_ff, D_lat, cfg.exact_mode, use_det, atomic_out, decode_fast,
          Rk.d_fitq1_act_dn, Rk.d_exp_starts, Rk.d_exp_cell_row, Rk.d_exp_cell_w,
          Rk.d_fitq1_exp_i8, Rk.d_fitq1_exp_scale, Rk.d_fitq1_exp_sum, Rk.d_exp_h_rot,
          Rk.d_fitq1_cell_tmp, down_dst, Rk.stream, Rk.d_exp_counts);
      if (cell_reduce) {
        kern::launch_m5_moe_reduce_cells(Rk.d_exp_cell_out, Rk.d_exp_cell_row, cells_max, rb, D_lat,
                                         ar_sub, Rk.stream, Rk.d_exp_counts);
      }
      if (prof_on && r == 0) prof_end(prof.moe_exp);
      return;
    }

    const bool up_fitq = quant::fitq::is_fitq(static_cast<int>(m.ftype_up));
    const bool dn_fitq = quant::fitq::is_fitq(static_cast<int>(m.ftype_down));

    if (up_fitq) {
      const void* z_act = nullptr;
      if (cfg.exact_mode) {
        kern::launch_m5_moe_fitq_rot_f32(Rk.d_z_in, Rk.d_z_rot_f32, rb, D_lat, false, 0.0f, Rk.stream);
        z_act = Rk.d_z_rot_f32;
      } else {
        kern::launch_m5_moe_fitq_quant_act(Rk.d_z_in, Rk.d_z_xq, rb, D_lat, Rk.stream);
        z_act = Rk.d_z_xq;
      }
      kern::launch_m5_moe_fitq_up(static_cast<int>(m.ftype_up), ng_max, D_lat, exp_ff, cfg.exact_mode,
                                  Rk.d_exp_ptrs_up, Rk.d_exp_starts, Rk.d_exp_cell_row,
                                  z_act, Rk.d_exp_h, Rk.stream, Rk.d_exp_counts, decode_fast);
    } else {
      const void* z_q8 = nullptr;
      if (std_moe_uses_q8_act(m.ftype_up) && !cfg.exact_mode) {
        kern::launch_m5_moe_q8_quant_act(Rk.d_z_in, Rk.d_z_xq, rb, D_lat, false, 0.0f, Rk.stream);
        z_q8 = Rk.d_z_xq;
      }
      kern::launch_m5_moe_std_up(m.ftype_up, ng_max, D_lat, exp_ff, cfg.exact_mode,
                                 Rk.d_exp_ptrs_up, Rk.d_exp_starts, Rk.d_exp_cell_row,
                                 Rk.d_z_in, z_q8, Rk.d_exp_h, Rk.stream, Rk.d_exp_counts);
    }

    if (dn_fitq) {
      const void* h_act = nullptr;
      if (cfg.exact_mode) {
        kern::launch_m5_moe_fitq_rot_f32(Rk.d_exp_h, Rk.d_exp_h_rot, cells_max, exp_ff, true, clamp_c,
                                         Rk.stream, Rk.d_exp_counts);
        h_act = Rk.d_exp_h_rot;
      } else {
        kern::launch_m5_moe_fitq_relu2_quant_act(Rk.d_exp_h, Rk.d_exp_hq, cells_max, exp_ff, clamp_c,
                                                 Rk.stream, Rk.d_exp_counts);
        h_act = Rk.d_exp_hq;
      }
      kern::launch_m5_moe_fitq_down(static_cast<int>(m.ftype_down), ng_max, exp_ff, D_lat, cfg.exact_mode, atomic_out,
                                    Rk.d_exp_ptrs_down, Rk.d_exp_starts, Rk.d_exp_cell_row, Rk.d_exp_cell_w,
                                    h_act, down_dst, Rk.stream, Rk.d_exp_counts, decode_fast);
    } else {
      const void* h_q8 = nullptr;
      if (std_moe_uses_q8_act(m.ftype_down) && !cfg.exact_mode) {
        kern::launch_m5_moe_q8_quant_act(Rk.d_exp_h, Rk.d_exp_hq, cells_max, exp_ff, true, clamp_c,
                                         Rk.stream, Rk.d_exp_counts);
        h_q8 = Rk.d_exp_hq;
      } else {
        kern::launch_m5_clamped_relu2_counted(Rk.d_exp_h, cells_max, exp_ff, clamp_c, Rk.stream, Rk.d_exp_counts);
      }
      kern::launch_m5_moe_std_down(m.ftype_down, ng_max, exp_ff, D_lat, cfg.exact_mode, atomic_out,
                                   Rk.d_exp_ptrs_down, Rk.d_exp_starts, Rk.d_exp_cell_row, Rk.d_exp_cell_w,
                                   Rk.d_exp_h, h_q8, down_dst, Rk.stream, Rk.d_exp_counts);
    }
    if (cell_reduce) {
      kern::launch_m5_moe_reduce_cells(Rk.d_exp_cell_out, Rk.d_exp_cell_row, cells_max, rb, D_lat,
                                       ar_sub, Rk.stream, Rk.d_exp_counts);
    }
    if (prof_on && r == 0) prof_end(prof.moe_exp);
  }

  void enqueue_resident_moe_rank(int r, int R, int layer_idx, bool is_mtp, bool use_ll8, int& sync_id) {
    RankCtx& Rk = ranks[static_cast<size_t>(r)];
    const MoeLayerWeights& m = is_mtp ? Rk.mtp.moe : Rk.layers[static_cast<size_t>(layer_idx)].moe;
    const bool det_reduce = cfg.exact_mode || cfg.reproducible;

    // 1. Shared Expert (writes directly to d_ar_buf + R * D_lat)
    if (prof_on && r == 0) prof_begin();
    run_clamped_mlp(Rk, m.sh_up, m.sh_down, Rk.d_x_ffn, Rk.d_ar_buf + static_cast<size_t>(R) * D_lat,
                    R, Rk.SF_l, det_reduce);
    if (prof_on && r == 0) prof_end(prof.moe_shared);

    // 2. Routed Experts: slice cleanly whenever R * K_top exceeds scratch capacity (zero host-sync on chunk=2048!)
    //    and keep <= 64-row sub-batches in reproducible/exact mode (P1-09)!
    if (det_reduce && (R > 64 || R * K_top > Rk.det_cells_cap)) {
      const int row_step = std::max(1, std::min(64, Rk.det_cells_cap / K_top));
      for (int r0 = 0; r0 < R; r0 += row_step) {
        const int rb = std::min(row_step, R - r0);
        enqueue_resident_moe_routed_chunk(Rk, m, r, r0, rb, true);
      }
    } else if (!det_reduce && R * K_top > Rk.max_cells_cap) {
      const int row_step = std::max(1, Rk.max_cells_cap / K_top);
      for (int r0 = 0; r0 < R; r0 += row_step) {
        const int rb = std::min(row_step, R - r0);
        enqueue_resident_moe_routed_chunk(Rk, m, r, r0, rb, false);
      }
    } else {
      enqueue_resident_moe_routed_chunk(Rk, m, r, 0, R, det_reduce);
    }

    // 3. Combined AllReduce of [z_out_partial (R*768) | u_shared_partial (R*3072)] + routed_norm + routed_up (if inline!)
    if (use_ll8) {
      if (W > 1) {
        if (sync_id >= 256) {
          kern::launch_m5_bump_epoch(Rk.d_ll8_epoch, Rk.stream);
          sync_id = 0;
        }
        const int sid = sync_id++;
        kern::launch_m5_ll8_allreduce(ll8_peers, r, W, ll8_is_host, Rk.d_ll8_epoch, sid, ll8_stride,
                                      Rk.d_ar_buf, static_cast<int64_t>(R) * (D_lat + D), Rk.stream, ll8_use_f16);
      }
      kern::launch_m5_rmsnorm(Rk.d_ar_buf, m.routed_norm, rms_eps, Rk.d_z_norm, R, D_lat, Rk.stream);
      run_linear_mat(Rk, m.routed_up, Rk.d_z_norm, Rk.d_u_routed, R, D, D_lat, D_lat, D, false, det_reduce);
    }
  }

  // ---- Shared Latent Shortcut MoE (used by both trunk MoE layers and MTP blk.0!) ----
  // Produces d_u_routed [R, D] and u_shared at d_ar_buf + R * D_lat [R, D] on all ranks.
  void run_latent_moe(int R, int layer_idx, bool is_mtp) {
    const bool det_reduce = cfg.exact_mode || cfg.reproducible;
    // Fast Path: 100% GPU-side resident MoE (ZERO host sync, ZERO heap allocs, ZERO H2D copies!)
    bool layer_all_res = true;
    for (int r = 0; r < W; ++r) {
      const RankCtx& Rk = ranks[static_cast<size_t>(r)];
      const MoeLayerWeights& m = is_mtp ? Rk.mtp.moe : Rk.layers[static_cast<size_t>(layer_idx)].moe;
      const bool fits_cells = det_reduce ? (K_top <= Rk.det_cells_cap) : (K_top <= Rk.max_cells_cap);
      if (m.n_res < m.E_l || !fits_cells) {
        layer_all_res = false;
        break;
      }
    }
    if (layer_all_res) {
      st.expert_cells += static_cast<uint64_t>(R) * K_top;
      for (int r = 0; r < W; ++r) {
        VX_CK(cudaSetDevice(ranks[static_cast<size_t>(r)].dev));
        int dummy_sid = 0;
        enqueue_resident_moe_rank(r, R, layer_idx, is_mtp, false, dummy_sid);
      }
      allreduce_ar_buf(static_cast<int64_t>(R) * (D_lat + D));
      for (int r = 0; r < W; ++r) {
        RankCtx& Rk = ranks[static_cast<size_t>(r)];
        VX_CK(cudaSetDevice(Rk.dev));
        if (prof_on && r == 0) prof_begin();
        const MoeLayerWeights& m = is_mtp ? Rk.mtp.moe : Rk.layers[static_cast<size_t>(layer_idx)].moe;
        kern::launch_m5_rmsnorm(Rk.d_ar_buf, m.routed_norm, rms_eps, Rk.d_z_norm, R, D_lat, Rk.stream);
        run_linear_mat(Rk, m.routed_up, Rk.d_z_norm, Rk.d_u_routed, R, D, D_lat, D_lat, D, false, det_reduce);
        if (prof_on && r == 0) prof_end(prof.moe_exp);
      }
      return;
    }

    // S3 Offload / Overflow Host-Orchestrated Fallback Path:
    // Step 1: Router on rank 0
    {
      RankCtx& R0 = ranks[0];
      VX_CK(cudaSetDevice(R0.dev));
      const MoeLayerWeights& m0 = is_mtp ? R0.mtp.moe : R0.layers[static_cast<size_t>(layer_idx)].moe;
      run_linear_mat(R0, m0.gate_inp, R0.d_x_sc, R0.d_router_logits, R, E, D, D, E, false, det_reduce, false, false);
      kern::launch_m5_router_topk(R0.d_router_logits, m0.exp_bias, R, E, K_top,
                                  bias_in_logits, weights_norm, routed_scale,
                                  R0.d_top_ids, R0.d_top_w, R0.stream);
      VX_CK(cudaMemcpyAsync(R0.h_top_ids, R0.d_top_ids, static_cast<size_t>(R) * K_top * sizeof(int32_t),
                            cudaMemcpyDeviceToHost, R0.stream));
      VX_CK(cudaMemcpyAsync(R0.h_top_w, R0.d_top_w, static_cast<size_t>(R) * K_top * sizeof(float),
                            cudaMemcpyDeviceToHost, R0.stream));
      VX_CK(cudaEventRecord(R0.router_done, R0.stream));
    }

    // Step 2: While router D2H completes on rank 0, enqueue shared expert + routed_down + z_in quant on ALL ranks!
    const size_t z_out_bytes = static_cast<size_t>(R) * D_lat * sizeof(float);
    for (int r = 0; r < W; ++r) {
      RankCtx& Rk = ranks[static_cast<size_t>(r)];
      VX_CK(cudaSetDevice(Rk.dev));
      const MoeLayerWeights& m = is_mtp ? Rk.mtp.moe : Rk.layers[static_cast<size_t>(layer_idx)].moe;

      // Zero z_out_partial at d_ar_buf[0 .. R*D_lat)
      VX_CK(cudaMemsetAsync(Rk.d_ar_buf, 0, z_out_bytes, Rk.stream));

      // Shared expert -> writes directly to d_ar_buf + R * D_lat (contiguous for 1 combined AllReduce!)
      run_clamped_mlp(Rk, m.sh_up, m.sh_down, Rk.d_x_ffn, Rk.d_ar_buf + static_cast<size_t>(R) * D_lat,
                      R, Rk.SF_l, det_reduce);

      // Latent bottleneck projection z_in [R, 768] + quantize/rotate once for all active routed experts
      run_linear_mat(Rk, m.routed_down, Rk.d_x_sc, Rk.d_z_in, R, D_lat, D, D, D_lat, false, det_reduce);
      if (m.is_fitq1) {
        if (cfg.exact_mode) {
          fitq1::launch_m5_fitq1_rot_f32(Rk.d_z_in, m.fitq1_up_sign_in, R, D_lat, m.fitq1_up_rot_in,
                                         false, 0.0f, Rk.d_z_rot_f32, Rk.stream);
        } else {
          fitq1::launch_m5_fitq1_rot_a8(Rk.d_z_in, m.fitq1_up_sign_in, R, D_lat, m.fitq1_up_rot_in,
                                        false, 0.0f, Rk.d_fitq1_z_i8, Rk.d_fitq1_z_scale, Rk.d_fitq1_z_sum,
                                        Rk.d_z_rot_f32, Rk.stream);
        }
      } else if (quant::fitq::is_fitq(static_cast<int>(m.ftype_up))) {
        if (cfg.exact_mode) {
          kern::launch_m5_moe_fitq_rot_f32(Rk.d_z_in, Rk.d_z_rot_f32, R, D_lat, false, 0.0f, Rk.stream);
        } else {
          kern::launch_m5_moe_fitq_quant_act(Rk.d_z_in, Rk.d_z_xq, R, D_lat, Rk.stream);
        }
      } else if (std_moe_uses_q8_act(m.ftype_up) && !cfg.exact_mode) {
        kern::launch_m5_moe_q8_quant_act(Rk.d_z_in, Rk.d_z_xq, R, D_lat, false, 0.0f, Rk.stream);
      }
    }

    // Sync ONLY router_done event so miss DMA on copy_stream overlaps 100% with shared expert + routed_down on stream!
    VX_CK(cudaSetDevice(ranks[0].dev));
    VX_CK(cudaEventSynchronize(ranks[0].router_done));
    const int32_t* top_ids = ranks[0].h_top_ids;
    const float* top_w = ranks[0].h_top_w;
    st.expert_cells += static_cast<uint64_t>(R) * K_top;

    // Step 3: Build per-rank expert buckets (splitting resident vs offloaded) and execute Up -> ReLU2 -> Down!
    const bool decode_fast = det_reduce || (R <= 8);
    const bool cell_reduce_r = det_reduce || (R <= 8);

    auto launch_moe_sub_batch = [&](RankCtx& Rk, const MoeLayerWeights& m,
                                    int sub_ng, int sub_cells, bool dfast) {
      const bool cell_reduce = cell_reduce_r && (sub_cells <= Rk.det_cells_cap);
      float* down_dst = cell_reduce ? Rk.d_exp_cell_out : Rk.d_ar_buf;
      const bool atomic_out = !cell_reduce;
      if (m.is_fitq1) {
        fitq1::launch_m5_fitq1_moe_up(
            sub_ng, sub_cells, D_lat, exp_ff, cfg.exact_mode, det_reduce, dfast,
            Rk.d_fitq1_act_up, Rk.d_exp_starts, Rk.d_exp_cell_row,
            Rk.d_fitq1_z_i8, Rk.d_fitq1_z_scale, Rk.d_fitq1_z_sum, Rk.d_z_rot_f32,
            Rk.d_exp_h, Rk.stream);
        if (cfg.exact_mode) {
          fitq1::launch_m5_fitq1_moe_rot_f32(
              Rk.d_exp_h, Rk.d_fitq1_act_dn, Rk.d_exp_starts, sub_ng, sub_cells, exp_ff,
              true, clamp_c, Rk.d_exp_h_rot, Rk.stream);
        } else {
          fitq1::launch_m5_fitq1_moe_rot_a8(
              Rk.d_exp_h, Rk.d_fitq1_act_dn, Rk.d_exp_starts, sub_ng, sub_cells, exp_ff,
              true, clamp_c, Rk.d_fitq1_exp_i8, Rk.d_fitq1_exp_scale, Rk.d_fitq1_exp_sum,
              Rk.d_exp_h_rot, Rk.stream);
        }
        fitq1::launch_m5_fitq1_moe_down(
            sub_ng, sub_cells, exp_ff, D_lat, cfg.exact_mode, det_reduce, atomic_out, dfast,
            Rk.d_fitq1_act_dn, Rk.d_exp_starts, Rk.d_exp_cell_row, Rk.d_exp_cell_w,
            Rk.d_fitq1_exp_i8, Rk.d_fitq1_exp_scale, Rk.d_fitq1_exp_sum, Rk.d_exp_h_rot,
            Rk.d_fitq1_cell_tmp, down_dst, Rk.stream);
        if (cell_reduce) {
          kern::launch_m5_moe_reduce_cells(Rk.d_exp_cell_out, Rk.d_exp_cell_row, sub_cells, R, D_lat,
                                           Rk.d_ar_buf, Rk.stream);
        }
        return;
      }

      const bool up_fitq = quant::fitq::is_fitq(static_cast<int>(m.ftype_up));
      const bool dn_fitq = quant::fitq::is_fitq(static_cast<int>(m.ftype_down));
      if (up_fitq) {
        const void* z_act = cfg.exact_mode ? static_cast<const void*>(Rk.d_z_rot_f32)
                                           : static_cast<const void*>(Rk.d_z_xq);
        kern::launch_m5_moe_fitq_up(static_cast<int>(m.ftype_up), sub_ng, D_lat, exp_ff, cfg.exact_mode,
                                    Rk.d_exp_ptrs_up, Rk.d_exp_starts, Rk.d_exp_cell_row,
                                    z_act, Rk.d_exp_h, Rk.stream, nullptr, dfast);
      } else {
        const void* z_q8 = (std_moe_uses_q8_act(m.ftype_up) && !cfg.exact_mode)
                               ? static_cast<const void*>(Rk.d_z_xq)
                               : nullptr;
        kern::launch_m5_moe_std_up(m.ftype_up, sub_ng, D_lat, exp_ff, cfg.exact_mode,
                                   Rk.d_exp_ptrs_up, Rk.d_exp_starts, Rk.d_exp_cell_row,
                                   Rk.d_z_in, z_q8, Rk.d_exp_h, Rk.stream);
      }

      if (dn_fitq) {
        const void* h_act = nullptr;
        if (cfg.exact_mode) {
          kern::launch_m5_moe_fitq_rot_f32(Rk.d_exp_h, Rk.d_exp_h_rot, sub_cells, exp_ff, true, clamp_c, Rk.stream);
          h_act = Rk.d_exp_h_rot;
        } else {
          kern::launch_m5_moe_fitq_relu2_quant_act(Rk.d_exp_h, Rk.d_exp_hq, sub_cells, exp_ff, clamp_c, Rk.stream);
          h_act = Rk.d_exp_hq;
        }
        kern::launch_m5_moe_fitq_down(static_cast<int>(m.ftype_down), sub_ng, exp_ff, D_lat, cfg.exact_mode, atomic_out,
                                      Rk.d_exp_ptrs_down, Rk.d_exp_starts, Rk.d_exp_cell_row, Rk.d_exp_cell_w,
                                      h_act, down_dst, Rk.stream, nullptr, dfast);
      } else {
        const void* h_q8 = nullptr;
        if (std_moe_uses_q8_act(m.ftype_down) && !cfg.exact_mode) {
          kern::launch_m5_moe_q8_quant_act(Rk.d_exp_h, Rk.d_exp_hq, sub_cells, exp_ff, true, clamp_c, Rk.stream);
          h_q8 = Rk.d_exp_hq;
        } else {
          kern::launch_m5_clamped_relu2_inplace(Rk.d_exp_h, static_cast<int64_t>(sub_cells) * exp_ff, clamp_c, Rk.stream);
        }
        kern::launch_m5_moe_std_down(m.ftype_down, sub_ng, exp_ff, D_lat, cfg.exact_mode, atomic_out,
                                     Rk.d_exp_ptrs_down, Rk.d_exp_starts, Rk.d_exp_cell_row, Rk.d_exp_cell_w,
                                     Rk.d_exp_h, h_q8, down_dst, Rk.stream);
      }
      if (cell_reduce) {
        kern::launch_m5_moe_reduce_cells(Rk.d_exp_cell_out, Rk.d_exp_cell_row, sub_cells, R, D_lat,
                                         Rk.d_ar_buf, Rk.stream);
      }
    };

    // Helper to execute a batch of already-in-VRAM GGUF expert pointers (in chunks of batch_cells_cap)
    auto exec_exp_batch = [&](RankCtx& Rk, const MoeLayerWeights& m,
                              const std::vector<uint64_t>& p_up, const std::vector<uint64_t>& p_dn,
                              const std::vector<int32_t>& starts, const std::vector<int32_t>& crow,
                              const std::vector<float>& cw, int ng, int n_cells) {
      if (ng <= 0 || n_cells <= 0) return;
      const int batch_cells_cap = cell_reduce_r ? Rk.det_cells_cap : Rk.max_cells_cap;
      int g0 = 0;
      while (g0 < ng) {
        int g1 = g0;
        const int c_base = starts[static_cast<size_t>(g0)];
        while (g1 < ng && (starts[static_cast<size_t>(g1 + 1)] - c_base) <= batch_cells_cap) ++g1;
        if (g1 == g0) {
          const int c_end = starts[static_cast<size_t>(g0 + 1)];
          for (int cb = c_base; cb < c_end; cb += batch_cells_cap) {
            const int cn = std::min(batch_cells_cap, c_end - cb);
            const int32_t sub_st[2] = {0, cn};
            const uint64_t su = p_up[static_cast<size_t>(g0)];
            const uint64_t sd = p_dn[static_cast<size_t>(g0)];
            VX_CK(cudaMemcpyAsync(Rk.d_exp_ptrs_up, &su, sizeof(uint64_t), cudaMemcpyHostToDevice, Rk.stream));
            VX_CK(cudaMemcpyAsync(Rk.d_exp_ptrs_down, &sd, sizeof(uint64_t), cudaMemcpyHostToDevice, Rk.stream));
            VX_CK(cudaMemcpyAsync(Rk.d_exp_starts, sub_st, 2 * sizeof(int32_t), cudaMemcpyHostToDevice, Rk.stream));
            VX_CK(cudaMemcpyAsync(Rk.d_exp_cell_row, crow.data() + cb, static_cast<size_t>(cn) * sizeof(int32_t),
                                  cudaMemcpyHostToDevice, Rk.stream));
            VX_CK(cudaMemcpyAsync(Rk.d_exp_cell_w, cw.data() + cb, static_cast<size_t>(cn) * sizeof(float),
                                  cudaMemcpyHostToDevice, Rk.stream));
            launch_moe_sub_batch(Rk, m, 1, cn, decode_fast);
          }
          g0 = g0 + 1;
          continue;
        }

        const int sub_ng = g1 - g0;
        const int sub_cells = starts[static_cast<size_t>(g1)] - c_base;
        std::vector<int32_t> rel_st(static_cast<size_t>(sub_ng + 1));
        for (int i = 0; i <= sub_ng; ++i) rel_st[static_cast<size_t>(i)] = starts[static_cast<size_t>(g0 + i)] - c_base;

        VX_CK(cudaMemcpyAsync(Rk.d_exp_ptrs_up, p_up.data() + g0, static_cast<size_t>(sub_ng) * sizeof(uint64_t),
                              cudaMemcpyHostToDevice, Rk.stream));
        VX_CK(cudaMemcpyAsync(Rk.d_exp_ptrs_down, p_dn.data() + g0, static_cast<size_t>(sub_ng) * sizeof(uint64_t),
                              cudaMemcpyHostToDevice, Rk.stream));
        VX_CK(cudaMemcpyAsync(Rk.d_exp_starts, rel_st.data(), static_cast<size_t>(sub_ng + 1) * sizeof(int32_t),
                              cudaMemcpyHostToDevice, Rk.stream));
        VX_CK(cudaMemcpyAsync(Rk.d_exp_cell_row, crow.data() + c_base, static_cast<size_t>(sub_cells) * sizeof(int32_t),
                              cudaMemcpyHostToDevice, Rk.stream));
        VX_CK(cudaMemcpyAsync(Rk.d_exp_cell_w, cw.data() + c_base, static_cast<size_t>(sub_cells) * sizeof(float),
                              cudaMemcpyHostToDevice, Rk.stream));
        launch_moe_sub_batch(Rk, m, sub_ng, sub_cells, decode_fast);
        g0 = g1;
      }
    };

    // Helper to execute a batch of already-in-VRAM FITQ 1.0 expert descriptors (in chunks of batch_cells_cap)
    auto exec_fitq1_exp_batch = [&](RankCtx& Rk, const MoeLayerWeights& m,
                                    const std::vector<fitq1::Fitq1ExpertDesc>& d_up,
                                    const std::vector<fitq1::Fitq1ExpertDesc>& d_dn,
                                    const std::vector<int32_t>& starts, const std::vector<int32_t>& crow,
                                    const std::vector<float>& cw, int ng, int n_cells) {
      if (ng <= 0 || n_cells <= 0) return;
      const int batch_cells_cap = cell_reduce_r ? Rk.det_cells_cap : Rk.max_cells_cap;
      int g0 = 0;
      while (g0 < ng) {
        int g1 = g0;
        const int c_base = starts[static_cast<size_t>(g0)];
        while (g1 < ng && (starts[static_cast<size_t>(g1 + 1)] - c_base) <= batch_cells_cap) ++g1;
        if (g1 == g0) {
          const int c_end = starts[static_cast<size_t>(g0 + 1)];
          for (int cb = c_base; cb < c_end; cb += batch_cells_cap) {
            const int cn = std::min(batch_cells_cap, c_end - cb);
            const int32_t sub_st[2] = {0, cn};
            VX_CK(cudaMemcpyAsync(Rk.d_fitq1_act_up, &d_up[static_cast<size_t>(g0)], sizeof(fitq1::Fitq1ExpertDesc),
                                  cudaMemcpyHostToDevice, Rk.stream));
            VX_CK(cudaMemcpyAsync(Rk.d_fitq1_act_dn, &d_dn[static_cast<size_t>(g0)], sizeof(fitq1::Fitq1ExpertDesc),
                                  cudaMemcpyHostToDevice, Rk.stream));
            VX_CK(cudaMemcpyAsync(Rk.d_exp_starts, sub_st, 2 * sizeof(int32_t), cudaMemcpyHostToDevice, Rk.stream));
            VX_CK(cudaMemcpyAsync(Rk.d_exp_cell_row, crow.data() + cb, static_cast<size_t>(cn) * sizeof(int32_t),
                                  cudaMemcpyHostToDevice, Rk.stream));
            VX_CK(cudaMemcpyAsync(Rk.d_exp_cell_w, cw.data() + cb, static_cast<size_t>(cn) * sizeof(float),
                                  cudaMemcpyHostToDevice, Rk.stream));
            launch_moe_sub_batch(Rk, m, 1, cn, decode_fast);
          }
          g0 = g0 + 1;
          continue;
        }

        const int sub_ng = g1 - g0;
        const int sub_cells = starts[static_cast<size_t>(g1)] - c_base;
        std::vector<int32_t> rel_st(static_cast<size_t>(sub_ng + 1));
        for (int i = 0; i <= sub_ng; ++i) rel_st[static_cast<size_t>(i)] = starts[static_cast<size_t>(g0 + i)] - c_base;

        VX_CK(cudaMemcpyAsync(Rk.d_fitq1_act_up, d_up.data() + g0,
                              static_cast<size_t>(sub_ng) * sizeof(fitq1::Fitq1ExpertDesc),
                              cudaMemcpyHostToDevice, Rk.stream));
        VX_CK(cudaMemcpyAsync(Rk.d_fitq1_act_dn, d_dn.data() + g0,
                              static_cast<size_t>(sub_ng) * sizeof(fitq1::Fitq1ExpertDesc),
                              cudaMemcpyHostToDevice, Rk.stream));
        VX_CK(cudaMemcpyAsync(Rk.d_exp_starts, rel_st.data(), static_cast<size_t>(sub_ng + 1) * sizeof(int32_t),
                              cudaMemcpyHostToDevice, Rk.stream));
        VX_CK(cudaMemcpyAsync(Rk.d_exp_cell_row, crow.data() + c_base, static_cast<size_t>(sub_cells) * sizeof(int32_t),
                              cudaMemcpyHostToDevice, Rk.stream));
        VX_CK(cudaMemcpyAsync(Rk.d_exp_cell_w, cw.data() + c_base, static_cast<size_t>(sub_cells) * sizeof(float),
                              cudaMemcpyHostToDevice, Rk.stream));
        launch_moe_sub_batch(Rk, m, sub_ng, sub_cells, decode_fast);
        g0 = g1;
      }
    };

    // Bucket assignments by global expert id [0..E) once on host
    std::vector<int32_t> e_cnt(static_cast<size_t>(E), 0);
    for (int i = 0; i < R * K_top; ++i) {
      const int32_t e = top_ids[i];
      if (e >= 0 && e < E) ++e_cnt[static_cast<size_t>(e)];
    }
    std::vector<int32_t> e_off(static_cast<size_t>(E + 1), 0);
    for (int e = 0; e < E; ++e) e_off[static_cast<size_t>(e + 1)] = e_off[static_cast<size_t>(e)] + e_cnt[static_cast<size_t>(e)];
    std::vector<int32_t> cur_pos = e_off;
    std::vector<int32_t> all_row(static_cast<size_t>(R * K_top));
    std::vector<float> all_w(static_cast<size_t>(R * K_top));
    for (int r = 0; r < R; ++r) {
      for (int k = 0; k < K_top; ++k) {
        const int idx = r * K_top + k;
        const int32_t e = top_ids[idx];
        if (e >= 0 && e < E) {
          const int32_t p = cur_pos[static_cast<size_t>(e)]++;
          all_row[static_cast<size_t>(p)] = r;
          all_w[static_cast<size_t>(p)] = top_w[idx];
        }
      }
    }

    for (int r = 0; r < W; ++r) {
      RankCtx& Rk = ranks[static_cast<size_t>(r)];
      VX_CK(cudaSetDevice(Rk.dev));
      MoeLayerWeights& m = is_mtp ? Rk.mtp.moe : Rk.layers[static_cast<size_t>(layer_idx)].moe;

      if (m.is_fitq1) {
        const auto& ff = *mf->fitq();
        std::vector<int> act_les;
        act_les.reserve(static_cast<size_t>(std::min(R * K_top, m.E_l)));
        for (int le = 0; le < m.E_l; ++le) {
          if (e_cnt[static_cast<size_t>(m.e0 + le)] > 0) act_les.push_back(le);
        }

        // Fast Decode/Verify Zero-Copy Dynamic LRU VRAM Promotion Path (R <= 8):
        // - R == 1 (AR decode): promotes misses into evicted cold VRAM slots and runs ONE ascending-le batch.
        // - R > 1 (speculative verify): 2-hit admission filter (promote if row 0, cnt >= 2, or seen again within 4
        //   verify steps); 1-off draft misses stream through d_stage without evicting hot VRAM slots!
        if (R <= 8 && m.lru_enabled) {
          if (R > 1) ++m.verify_step;
          std::vector<uint8_t> pinned(static_cast<size_t>(m.n_res), 0u);
          int n_pinned = 0;
          std::vector<int> miss_les;
          for (int le : act_les) {
            const int32_t s = m.slot_of_exp[static_cast<size_t>(le)];
            if (s >= 0) {
              pinned[static_cast<size_t>(s)] = 1u;
              ++n_pinned;
              m.slot_lru[static_cast<size_t>(s)] = ++m.lru_clock;
            } else {
              miss_les.push_back(le);
            }
          }
          const int max_promote = std::max(0, m.n_res - n_pinned);
          std::vector<int> promote_les;
          std::vector<int> stage_les;
          for (int le : miss_les) {
            const int ge = m.e0 + le;
            const int cnt = e_cnt[static_cast<size_t>(ge)];
            const bool has_row0 = (all_row[static_cast<size_t>(e_off[static_cast<size_t>(ge)])] == 0);
            bool should_promote = (R == 1) || has_row0 || (cnt >= 2);
            if (!should_promote) {
              const uint64_t prev = m.verify_miss_tick[static_cast<size_t>(le)];
              if (prev != 0ULL && (m.verify_step - prev) <= 4ULL) {
                should_promote = true;
              }
            }
            if (should_promote && static_cast<int>(promote_les.size()) < max_promote) {
              m.verify_miss_tick[static_cast<size_t>(le)] = 0ULL;
              promote_les.push_back(le);
            } else {
              if (R > 1) m.verify_miss_tick[static_cast<size_t>(le)] = m.verify_step;
              stage_les.push_back(le);
            }
          }

          const int cap = std::max(1, Rk.stage_slots_per_buf);
          const bool single_batch = (static_cast<int>(stage_les.size()) <= cap);
          const bool need_dma = !promote_les.empty() || (single_batch && !stage_les.empty());

          std::vector<int> stage_slot;
          if (single_batch && !stage_les.empty()) {
            stage_slot.assign(static_cast<size_t>(m.E_l), -1);
          }

          if (need_dma) {
            st.expert_misses += static_cast<uint64_t>(promote_les.size() + (single_batch ? stage_les.size() : 0u));
            VX_CK(cudaStreamWaitEvent(Rk.copy_stream, Rk.stage_free[0], 0));
            int bounce_buf = 0;
            int bounce_used = 0;
            bool synced_buf[2] = {false, false};
            auto dma_fitq1_expert = [&](int le, uint8_t* du, uint8_t* dd) {
              const size_t ule = static_cast<size_t>(le);
              const auto& mu = m.fitq1_up_meta[ule];
              const auto& md = m.fitq1_dn_meta[ule];
              st.expert_miss_bytes += static_cast<uint64_t>(mu.blob_bytes + md.blob_bytes);
              const uint8_t* hu_src = m.host_up(le);
              const uint8_t* hd_src = m.host_down(le);
              if (hu_src && hd_src) {
                VX_CK(cudaMemcpyAsync(du, hu_src, mu.blob_bytes, cudaMemcpyHostToDevice, Rk.copy_stream));
                VX_CK(cudaMemcpyAsync(dd, hd_src, md.blob_bytes, cudaMemcpyHostToDevice, Rk.copy_stream));
              } else {
                if (!synced_buf[bounce_buf]) {
                  VX_CK(cudaEventSynchronize(Rk.copy_done[bounce_buf]));
                  synced_buf[bounce_buf] = true;
                }
                uint8_t* hu = Rk.h_stage_up[bounce_buf] + static_cast<size_t>(bounce_used) * m.up_exp_bytes;
                uint8_t* hd = Rk.h_stage_down[bounce_buf] + static_cast<size_t>(bounce_used) * m.down_exp_bytes;
                pack_fitq1_expert_blob(ff, *m.fitq1_up_recs[ule], nullptr, mu, hu);
                pack_fitq1_expert_blob(ff, *m.fitq1_dn_recs[ule], m.fitq1_dn_srecs[ule], md, hd);
                VX_CK(cudaMemcpyAsync(du, hu, mu.blob_bytes, cudaMemcpyHostToDevice, Rk.copy_stream));
                VX_CK(cudaMemcpyAsync(dd, hd, md.blob_bytes, cudaMemcpyHostToDevice, Rk.copy_stream));
                ++bounce_used;
                if (bounce_used == cap) {
                  VX_CK(cudaEventRecord(Rk.copy_done[bounce_buf], Rk.copy_stream));
                  bounce_buf ^= 1;
                  bounce_used = 0;
                  synced_buf[bounce_buf] = false;
                }
              }
            };

            for (int le : promote_les) {
              // Pick least-recently-used unpinned VRAM slot
              int victim = -1;
              uint64_t best_t = std::numeric_limits<uint64_t>::max();
              for (int s = 0; s < m.n_res; ++s) {
                if (!pinned[static_cast<size_t>(s)] && m.slot_lru[static_cast<size_t>(s)] < best_t) {
                  best_t = m.slot_lru[static_cast<size_t>(s)];
                  victim = s;
                }
              }
              if (victim < 0) fail("mistral5 fitq1: LRU cache internal error (no unpinned victim slot)");
              const int32_t old_le = m.exp_of_slot[static_cast<size_t>(victim)];
              if (old_le >= 0) m.slot_of_exp[static_cast<size_t>(old_le)] = -1;
              m.exp_of_slot[static_cast<size_t>(victim)] = le;
              m.slot_of_exp[static_cast<size_t>(le)] = victim;
              m.slot_lru[static_cast<size_t>(victim)] = ++m.lru_clock;
              pinned[static_cast<size_t>(victim)] = 1u;
              uint8_t* du = m.d_up_slab + static_cast<size_t>(victim) * m.up_exp_bytes;
              uint8_t* dd = m.d_down_slab + static_cast<size_t>(victim) * m.down_exp_bytes;
              dma_fitq1_expert(le, du, dd);
            }

            if (single_batch) {
              for (size_t k = 0; k < stage_les.size(); ++k) {
                const int le = stage_les[k];
                stage_slot[static_cast<size_t>(le)] = static_cast<int>(k);
                uint8_t* du = Rk.d_stage_up[0] + k * m.up_exp_bytes;
                uint8_t* dd = Rk.d_stage_down[0] + k * m.down_exp_bytes;
                dma_fitq1_expert(le, du, dd);
              }
            }

            VX_CK(cudaEventRecord(Rk.copy_done[bounce_buf], Rk.copy_stream));
            VX_CK(cudaStreamWaitEvent(Rk.stream, Rk.copy_done[bounce_buf], 0));
          }

          if (single_batch) {
            if (!act_les.empty()) {
              std::vector<fitq1::Fitq1ExpertDesc> all_up, all_dn;
              std::vector<int32_t> all_st{0}, all_r;
              std::vector<float> all_wt;
              all_up.reserve(act_les.size());
              all_dn.reserve(act_les.size());
              for (int le : act_les) {
                const size_t ule = static_cast<size_t>(le);
                const uint8_t* du = m.dev_up(le);
                const uint8_t* dd = m.dev_down(le);
                if (!du) {
                  const int sk = stage_slot[ule];
                  du = Rk.d_stage_up[0] + static_cast<size_t>(sk) * m.up_exp_bytes;
                  dd = Rk.d_stage_down[0] + static_cast<size_t>(sk) * m.down_exp_bytes;
                }
                all_up.push_back(make_fitq1_exp_desc(m.fitq1_up_meta[ule], du, m.fitq1_up_sign_in));
                all_dn.push_back(make_fitq1_exp_desc(m.fitq1_dn_meta[ule], dd, nullptr));
                const int ge = m.e0 + le;
                const int b = e_off[static_cast<size_t>(ge)];
                const int cnt = e_cnt[static_cast<size_t>(ge)];
                for (int i = 0; i < cnt; ++i) {
                  all_r.push_back(all_row[static_cast<size_t>(b + i)]);
                  all_wt.push_back(all_w[static_cast<size_t>(b + i)]);
                }
                all_st.push_back(static_cast<int32_t>(all_r.size()));
              }
              exec_fitq1_exp_batch(Rk, m, all_up, all_dn, all_st, all_r, all_wt,
                                   static_cast<int>(all_up.size()), static_cast<int>(all_r.size()));
              VX_CK(cudaEventRecord(Rk.stage_free[0], Rk.stream));
            }
            continue;
          }
        }

        // Deterministic Prefill Path when LRU scattered resident slots (strict ascending-le order -> bit_diffs=0!)
        if (det_reduce && m.lru_enabled) {
          const int cap = std::max(1, Rk.stage_slots_per_buf);
          int buf_idx = 0;
          size_t idx = 0;
          while (idx < act_les.size()) {
            std::vector<fitq1::Fitq1ExpertDesc> ch_up, ch_dn;
            std::vector<int32_t> ch_st{0}, ch_row;
            std::vector<float> ch_w;
            int staged = 0;
            bool waited_stage = false;
            bool synced_bounce = false;
            while (idx < act_les.size()) {
              const int le = act_les[idx];
              const size_t ule = static_cast<size_t>(le);
              const uint8_t* du = m.dev_up(le);
              const uint8_t* dd = m.dev_down(le);
              if (!du) {
                if (staged >= cap) break;
                if (!waited_stage) {
                  VX_CK(cudaStreamWaitEvent(Rk.copy_stream, Rk.stage_free[buf_idx], 0));
                  waited_stage = true;
                }
                const auto& mu = m.fitq1_up_meta[ule];
                const auto& md = m.fitq1_dn_meta[ule];
                st.expert_misses += 1;
                st.expert_miss_bytes += static_cast<uint64_t>(mu.blob_bytes + md.blob_bytes);
                uint8_t* dst_u = Rk.d_stage_up[buf_idx] + static_cast<size_t>(staged) * m.up_exp_bytes;
                uint8_t* dst_d = Rk.d_stage_down[buf_idx] + static_cast<size_t>(staged) * m.down_exp_bytes;
                const uint8_t* hu_src = m.host_up(le);
                const uint8_t* hd_src = m.host_down(le);
                if (hu_src && hd_src) {
                  VX_CK(cudaMemcpyAsync(dst_u, hu_src, mu.blob_bytes, cudaMemcpyHostToDevice, Rk.copy_stream));
                  VX_CK(cudaMemcpyAsync(dst_d, hd_src, md.blob_bytes, cudaMemcpyHostToDevice, Rk.copy_stream));
                } else {
                  if (!synced_bounce) {
                    VX_CK(cudaEventSynchronize(Rk.copy_done[buf_idx]));
                    synced_bounce = true;
                  }
                  uint8_t* hu = Rk.h_stage_up[buf_idx] + static_cast<size_t>(staged) * m.up_exp_bytes;
                  uint8_t* hd = Rk.h_stage_down[buf_idx] + static_cast<size_t>(staged) * m.down_exp_bytes;
                  pack_fitq1_expert_blob(ff, *m.fitq1_up_recs[ule], nullptr, mu, hu);
                  pack_fitq1_expert_blob(ff, *m.fitq1_dn_recs[ule], m.fitq1_dn_srecs[ule], md, hd);
                  VX_CK(cudaMemcpyAsync(dst_u, hu, mu.blob_bytes, cudaMemcpyHostToDevice, Rk.copy_stream));
                  VX_CK(cudaMemcpyAsync(dst_d, hd, md.blob_bytes, cudaMemcpyHostToDevice, Rk.copy_stream));
                }
                du = dst_u;
                dd = dst_d;
                ++staged;
              }
              ch_up.push_back(make_fitq1_exp_desc(m.fitq1_up_meta[ule], du, m.fitq1_up_sign_in));
              ch_dn.push_back(make_fitq1_exp_desc(m.fitq1_dn_meta[ule], dd, nullptr));
              const int ge = m.e0 + le;
              const int b = e_off[static_cast<size_t>(ge)];
              const int cnt = e_cnt[static_cast<size_t>(ge)];
              for (int i = 0; i < cnt; ++i) {
                ch_row.push_back(all_row[static_cast<size_t>(b + i)]);
                ch_w.push_back(all_w[static_cast<size_t>(b + i)]);
              }
              ch_st.push_back(static_cast<int32_t>(ch_row.size()));
              ++idx;
            }
            if (staged > 0) {
              VX_CK(cudaEventRecord(Rk.copy_done[buf_idx], Rk.copy_stream));
              VX_CK(cudaStreamWaitEvent(Rk.stream, Rk.copy_done[buf_idx], 0));
            }
            exec_fitq1_exp_batch(Rk, m, ch_up, ch_dn, ch_st, ch_row, ch_w,
                                 static_cast<int>(ch_up.size()), static_cast<int>(ch_row.size()));
            if (staged > 0) {
              VX_CK(cudaEventRecord(Rk.stage_free[buf_idx], Rk.stream));
              buf_idx ^= 1;
            }
          }
          VX_CK(cudaEventRecord(Rk.stage_free[0], Rk.stream));
          continue;
        }

        // Fast Non-Polluting Prefill / Fallback Path: all resident hits in 1 IMMA batch + double-buffered staging!
        std::vector<fitq1::Fitq1ExpertDesc> res_up, res_dn;
        std::vector<int32_t> res_st{0}, res_row;
        std::vector<float> res_w;
        std::vector<int> off_les;

        for (int le : act_les) {
          const int ge = m.e0 + le;
          const int cnt = e_cnt[static_cast<size_t>(ge)];
          if (const uint8_t* du = m.dev_up(le)) {
            const size_t ule = static_cast<size_t>(le);
            res_up.push_back(make_fitq1_exp_desc(m.fitq1_up_meta[ule], du, m.fitq1_up_sign_in));
            res_dn.push_back(make_fitq1_exp_desc(m.fitq1_dn_meta[ule], m.dev_down(le), nullptr));
            const int b = e_off[static_cast<size_t>(ge)];
            for (int i = 0; i < cnt; ++i) {
              res_row.push_back(all_row[static_cast<size_t>(b + i)]);
              res_w.push_back(all_w[static_cast<size_t>(b + i)]);
            }
            res_st.push_back(static_cast<int32_t>(res_row.size()));
          } else {
            off_les.push_back(le);
          }
        }

        if (!res_up.empty()) {
          exec_fitq1_exp_batch(Rk, m, res_up, res_dn, res_st, res_row, res_w,
                               static_cast<int>(res_up.size()), static_cast<int>(res_row.size()));
          if (m.lru_enabled) VX_CK(cudaEventRecord(Rk.stage_free[0], Rk.stream));
        }

        if (!off_les.empty()) {
          const int cap = std::max(1, Rk.stage_slots_per_buf);
          const int n_off = static_cast<int>(off_les.size());
          const int eff_cap = (R <= 2 && n_off > 2) ? std::min(cap, 2) : cap;
          st.expert_misses += static_cast<uint64_t>(n_off);

          int buf_idx = 0;
          for (int o0 = 0; o0 < n_off; o0 += eff_cap) {
            const int ob = std::min(eff_cap, n_off - o0);
            VX_CK(cudaStreamWaitEvent(Rk.copy_stream, Rk.stage_free[buf_idx], 0));
            bool synced_bounce = false;
            std::vector<fitq1::Fitq1ExpertDesc> st_up, st_dn;
            std::vector<int32_t> st_starts{0}, st_row;
            std::vector<float> st_w;
            st_up.reserve(static_cast<size_t>(ob));
            st_dn.reserve(static_cast<size_t>(ob));

            for (int k = 0; k < ob; ++k) {
              const int le = off_les[static_cast<size_t>(o0 + k)];
              const size_t ule = static_cast<size_t>(le);
              const auto& mu = m.fitq1_up_meta[ule];
              const auto& md = m.fitq1_dn_meta[ule];
              st.expert_miss_bytes += static_cast<uint64_t>(mu.blob_bytes + md.blob_bytes);
              uint8_t* du = Rk.d_stage_up[buf_idx] + static_cast<size_t>(k) * m.up_exp_bytes;
              uint8_t* dd = Rk.d_stage_down[buf_idx] + static_cast<size_t>(k) * m.down_exp_bytes;
              const uint8_t* hu_src = m.host_up(le);
              const uint8_t* hd_src = m.host_down(le);
              if (hu_src && hd_src) {
                VX_CK(cudaMemcpyAsync(du, hu_src, mu.blob_bytes, cudaMemcpyHostToDevice, Rk.copy_stream));
                VX_CK(cudaMemcpyAsync(dd, hd_src, md.blob_bytes, cudaMemcpyHostToDevice, Rk.copy_stream));
              } else {
                if (!synced_bounce) {
                  VX_CK(cudaEventSynchronize(Rk.copy_done[buf_idx]));
                  synced_bounce = true;
                }
                uint8_t* hu = Rk.h_stage_up[buf_idx] + static_cast<size_t>(k) * m.up_exp_bytes;
                uint8_t* hd = Rk.h_stage_down[buf_idx] + static_cast<size_t>(k) * m.down_exp_bytes;
                pack_fitq1_expert_blob(ff, *m.fitq1_up_recs[ule], nullptr, mu, hu);
                pack_fitq1_expert_blob(ff, *m.fitq1_dn_recs[ule], m.fitq1_dn_srecs[ule], md, hd);
                VX_CK(cudaMemcpyAsync(du, hu, mu.blob_bytes, cudaMemcpyHostToDevice, Rk.copy_stream));
                VX_CK(cudaMemcpyAsync(dd, hd, md.blob_bytes, cudaMemcpyHostToDevice, Rk.copy_stream));
              }
              st_up.push_back(make_fitq1_exp_desc(mu, du, m.fitq1_up_sign_in));
              st_dn.push_back(make_fitq1_exp_desc(md, dd, nullptr));

              const int ge = m.e0 + le;
              const int b = e_off[static_cast<size_t>(ge)];
              const int cnt = e_cnt[static_cast<size_t>(ge)];
              for (int i = 0; i < cnt; ++i) {
                st_row.push_back(all_row[static_cast<size_t>(b + i)]);
                st_w.push_back(all_w[static_cast<size_t>(b + i)]);
              }
              st_starts.push_back(static_cast<int32_t>(st_row.size()));
            }
            VX_CK(cudaEventRecord(Rk.copy_done[buf_idx], Rk.copy_stream));
            VX_CK(cudaStreamWaitEvent(Rk.stream, Rk.copy_done[buf_idx], 0));
            exec_fitq1_exp_batch(Rk, m, st_up, st_dn, st_starts, st_row, st_w, ob, static_cast<int>(st_row.size()));
            VX_CK(cudaEventRecord(Rk.stage_free[buf_idx], Rk.stream));
            buf_idx ^= 1;
          }
        }
        continue;
      }

      // Resident experts batch (GGUF)
      std::vector<uint64_t> res_up, res_dn;
      std::vector<int32_t> res_st{0}, res_row;
      std::vector<float> res_w;
      std::vector<int> off_les;

      for (int le = 0; le < m.E_l; ++le) {
        const int ge = m.e0 + le;
        const int cnt = e_cnt[static_cast<size_t>(ge)];
        if (cnt == 0) continue;
        if (const uint8_t* du = m.dev_up(le)) {
          res_up.push_back(static_cast<uint64_t>(reinterpret_cast<uintptr_t>(du)));
          res_dn.push_back(static_cast<uint64_t>(reinterpret_cast<uintptr_t>(m.dev_down(le))));
          const int b = e_off[static_cast<size_t>(ge)];
          for (int i = 0; i < cnt; ++i) {
            res_row.push_back(all_row[static_cast<size_t>(b + i)]);
            res_w.push_back(all_w[static_cast<size_t>(b + i)]);
          }
          res_st.push_back(static_cast<int32_t>(res_row.size()));
        } else {
          off_les.push_back(le);
        }
      }

      if (!res_up.empty()) {
        exec_exp_batch(Rk, m, res_up, res_dn, res_st, res_row, res_w,
                       static_cast<int>(res_up.size()), static_cast<int>(res_row.size()));
      }

      // Offloaded S3 experts: double-buffered async H2D pull on copy_stream + overlapped compute on stream!
      if (!off_les.empty()) {
        const int cap = std::max(1, Rk.stage_slots_per_buf);
        const int n_off = static_cast<int>(off_les.size());
        const int eff_cap = (R <= 2 && n_off > 2) ? std::min(cap, 2) : cap;
        st.expert_misses += static_cast<uint64_t>(n_off);
        st.expert_miss_bytes += static_cast<uint64_t>(n_off) * (m.up_exp_bytes + m.down_exp_bytes);

        int buf_idx = 0;
        for (int o0 = 0; o0 < n_off; o0 += eff_cap) {
          const int ob = std::min(eff_cap, n_off - o0);
          VX_CK(cudaStreamWaitEvent(Rk.copy_stream, Rk.stage_free[buf_idx], 0));
          std::vector<uint64_t> st_up, st_dn;
          std::vector<int32_t> st_starts{0}, st_row;
          std::vector<float> st_w;
          st_up.reserve(static_cast<size_t>(ob));
          st_dn.reserve(static_cast<size_t>(ob));

          for (int k = 0; k < ob; ++k) {
            const int le = off_les[static_cast<size_t>(o0 + k)];
            uint8_t* du = Rk.d_stage_up[buf_idx] + static_cast<size_t>(k) * m.up_exp_bytes;
            uint8_t* dd = Rk.d_stage_down[buf_idx] + static_cast<size_t>(k) * m.down_exp_bytes;
            VX_CK(cudaMemcpyAsync(du, m.host_up(le), m.up_exp_bytes, cudaMemcpyHostToDevice, Rk.copy_stream));
            VX_CK(cudaMemcpyAsync(dd, m.host_down(le), m.down_exp_bytes, cudaMemcpyHostToDevice, Rk.copy_stream));
            st_up.push_back(static_cast<uint64_t>(reinterpret_cast<uintptr_t>(du)));
            st_dn.push_back(static_cast<uint64_t>(reinterpret_cast<uintptr_t>(dd)));

            const int ge = m.e0 + le;
            const int b = e_off[static_cast<size_t>(ge)];
            const int cnt = e_cnt[static_cast<size_t>(ge)];
            for (int i = 0; i < cnt; ++i) {
              st_row.push_back(all_row[static_cast<size_t>(b + i)]);
              st_w.push_back(all_w[static_cast<size_t>(b + i)]);
            }
            st_starts.push_back(static_cast<int32_t>(st_row.size()));
          }
          VX_CK(cudaEventRecord(Rk.copy_done[buf_idx], Rk.copy_stream));
          VX_CK(cudaStreamWaitEvent(Rk.stream, Rk.copy_done[buf_idx], 0));
          exec_exp_batch(Rk, m, st_up, st_dn, st_starts, st_row, st_w, ob, static_cast<int>(st_row.size()));
          VX_CK(cudaEventRecord(Rk.stage_free[buf_idx], Rk.stream));
          buf_idx ^= 1;
        }
      }
    }

    // Step 4: ONE combined AllReduce of [z_out_partial (R*768) | u_shared_partial (R*3072)]!
    allreduce_ar_buf(static_cast<int64_t>(R) * (D_lat + D));

    // Step 5: z_norm = RMSNorm(z_out, ffn_routed_norm) -> u_routed = ffn_routed_up @ z_norm
    for (int r = 0; r < W; ++r) {
      RankCtx& Rk = ranks[static_cast<size_t>(r)];
      VX_CK(cudaSetDevice(Rk.dev));
      const MoeLayerWeights& m = is_mtp ? Rk.mtp.moe : Rk.layers[static_cast<size_t>(layer_idx)].moe;
      kern::launch_m5_rmsnorm(Rk.d_ar_buf, m.routed_norm, rms_eps, Rk.d_z_norm, R, D_lat, Rk.stream);
      run_linear_mat(Rk, m.routed_up, Rk.d_z_norm, Rk.d_u_routed, R, D, D_lat, D_lat, D, false, det_reduce);
    }
  }

  // ---- Zero-Copy GPU Shape Helpers (Grammar Bitmask + <=64 Penalties + Global Top-K Merge) ----
  void prepare_gpu_shapes(const LogitShapeRow* shapes, int R, int row_off, bool& any_mask, bool& any_pen) {
    any_mask = false;
    any_pen = false;
    if (!shapes || R <= 0) return;
    for (int i = 0; i < R; ++i) {
      const LogitShapeRow& sh = shapes[row_off + i];
      if (sh.has_mask()) any_mask = true;
      if (sh.has_penalties()) any_pen = true;
    }
    if (any_mask) {
      for (int i = 0; i < R; ++i) {
        uint32_t* dst = h_mask_pinned + static_cast<size_t>(i) * static_cast<size_t>(mask_stride_words);
        const LogitShapeRow& sh = shapes[row_off + i];
        if (sh.has_mask()) {
          const size_t copy_w = std::min(sh.mask_words.size(), static_cast<size_t>(mask_stride_words));
          std::memcpy(dst, sh.mask_words.data(), copy_w * sizeof(uint32_t));
          if (copy_w < static_cast<size_t>(mask_stride_words)) {
            std::memset(dst + copy_w, 0, (static_cast<size_t>(mask_stride_words) - copy_w) * sizeof(uint32_t));
          }
        } else {
          std::memset(dst, 0xFF, static_cast<size_t>(mask_stride_words) * sizeof(uint32_t));
        }
      }
    }
    if (any_pen) {
      for (int i = 0; i < R; ++i) {
        kern::M5PenaltyDesc& d = h_pen_pinned[i];
        d = {};
        const LogitShapeRow& sh = shapes[row_off + i];
        if (sh.has_penalties()) {
          const int n = static_cast<int>(std::min<size_t>({sh.pen_ids.size(), sh.pen_cnts.size(), 64}));
          d.n = n;
          d.repeat_penalty = sh.repeat_penalty;
          d.presence_penalty = sh.presence_penalty;
          d.frequency_penalty = sh.frequency_penalty;
          for (int k = 0; k < n; ++k) {
            d.ids[k] = sh.pen_ids[static_cast<size_t>(k)];
            d.cnts[k] = sh.pen_cnts[static_cast<size_t>(k)];
          }
        }
      }
    }
  }

  void upload_rank_mask_slice(RankCtx& Rk, int R) {
    if (R <= 0 || Rk.V_l <= 0) return;
    const int w_beg = Rk.v0 >> 5;
    const int w_end = ((Rk.v0 + Rk.V_l - 1) >> 5) + 1;
    const int w_cnt = std::max(0, std::min(mask_stride_words, w_end) - w_beg);
    if (w_cnt <= 0) return;
    if (R == 1 || w_cnt == mask_stride_words) {
      VX_CK(cudaMemcpyAsync(Rk.d_mask_words + w_beg, h_mask_pinned + w_beg,
                            static_cast<size_t>(R == 1 ? w_cnt : R * mask_stride_words) * sizeof(uint32_t),
                            cudaMemcpyHostToDevice, Rk.stream));
    } else {
      for (int i = 0; i < R; ++i) {
        const size_t off = static_cast<size_t>(i) * static_cast<size_t>(mask_stride_words) + static_cast<size_t>(w_beg);
        VX_CK(cudaMemcpyAsync(Rk.d_mask_words + off, h_mask_pinned + off,
                              static_cast<size_t>(w_cnt) * sizeof(uint32_t),
                              cudaMemcpyHostToDevice, Rk.stream));
      }
    }
  }

  void merge_global_topk_rows(int R, int K_fetch, int K_out, int row_off,
                              std::vector<TopKRow>& topk_out, std::vector<int32_t>& argmax_out) {
    std::vector<std::pair<float, int32_t>> buf;
    buf.reserve(static_cast<size_t>(W) * static_cast<size_t>(K_fetch));
    for (int i = 0; i < R; ++i) {
      buf.clear();
      for (int r = 0; r < W; ++r) {
        const RankCtx& Rk = ranks[static_cast<size_t>(r)];
        const int cnt = std::clamp(Rk.h_topk_cnt[i], 0, K_fetch);
        const float* vr = Rk.h_topk_vals + static_cast<size_t>(i) * static_cast<size_t>(K_fetch);
        const int32_t* ir = Rk.h_topk_ids + static_cast<size_t>(i) * static_cast<size_t>(K_fetch);
        for (int k = 0; k < cnt; ++k) {
          buf.emplace_back(vr[k], ir[k]);
        }
      }
      auto cmp = [](const std::pair<float, int32_t>& a, const std::pair<float, int32_t>& b) {
        return a.first > b.first || (a.first == b.first && a.second < b.second);
      };
      const int keep = std::min<int>(K_out, static_cast<int>(buf.size()));
      if (keep < static_cast<int>(buf.size())) {
        std::partial_sort(buf.begin(), buf.begin() + keep, buf.end(), cmp);
        buf.resize(static_cast<size_t>(keep));
      } else {
        std::sort(buf.begin(), buf.end(), cmp);
      }
      TopKRow& dst = topk_out[static_cast<size_t>(row_off + i)];
      dst.vals.resize(static_cast<size_t>(keep));
      dst.ids.resize(static_cast<size_t>(keep));
      for (int k = 0; k < keep; ++k) {
        dst.vals[static_cast<size_t>(k)] = buf[static_cast<size_t>(k)].first;
        dst.ids[static_cast<size_t>(k)] = buf[static_cast<size_t>(k)].second;
      }
      argmax_out[static_cast<size_t>(row_off + i)] = (keep > 0) ? dst.ids[0] : -1;
    }
  }

  // ---- Distributed Vocab-Sharded LM Head + Argmax / Shaped Top-K / Optional Full Logits Gather ----
  void run_lm_head(const float* const* h_in_per_rank, int n_rows, bool want_logits,
                   std::vector<int32_t>& argmax_out, std::vector<std::vector<float>>* logits_out,
                   int top_k = 0, const LogitShapeRow* shapes = nullptr,
                   std::vector<TopKRow>* topk_out = nullptr) {
    argmax_out.assign(static_cast<size_t>(n_rows), -1);
    if (want_logits && logits_out) {
      logits_out->resize(static_cast<size_t>(n_rows));
      for (int i = 0; i < n_rows; ++i) (*logits_out)[static_cast<size_t>(i)].resize(static_cast<size_t>(V));
    }
    const int eff_topk = (!want_logits && top_k > 0 && topk_out != nullptr) ? std::min(top_k, kMaxGpuTopK) : 0;
    if (eff_topk > 0) topk_out->resize(static_cast<size_t>(n_rows));

    const bool det = det_mode();
    const int chunk_cap = std::min(ranks[0].logits_rows_cap, kLl8MaxRows);
    for (int r0 = 0; r0 < n_rows; r0 += chunk_cap) {
      const int rb = std::min(chunk_cap, n_rows - r0);
      bool any_mask = false, any_pen = false;
      if (!want_logits && shapes) prepare_gpu_shapes(shapes, rb, r0, any_mask, any_pen);
      const bool need_topk_or_pen = !want_logits && (eff_topk > 0 || any_pen);

      for (int r = 0; r < W; ++r) {
        RankCtx& Rk = ranks[static_cast<size_t>(r)];
        VX_CK(cudaSetDevice(Rk.dev));
        if (any_mask) upload_rank_mask_slice(Rk, rb);
        if (any_pen) {
          VX_CK(cudaMemcpyAsync(Rk.d_pen_desc, h_pen_pinned,
                                static_cast<size_t>(rb) * sizeof(kern::M5PenaltyDesc),
                                cudaMemcpyHostToDevice, Rk.stream));
        }
        if (prof_on && r == 0) prof_begin();
        const float* h_ptr = h_in_per_rank[r] + static_cast<size_t>(r0) * D;
        const uint32_t* mw = any_mask ? Rk.d_mask_words : nullptr;
        const int ms = any_mask ? mask_stride_words : 0;
        bool fused_lm_ok = false;
        if (!want_logits && !need_topk_or_pen && rb <= kLl8MaxRows) {
          if (Rk.lm_head.fitq1_kind == 0 && Rk.lm_head.type == static_cast<uint32_t>(GgmlType::Q8_0)) {
            fused_lm_ok = kern::launch_m5_lm_head_q8_0_argmax(
                Rk.lm_head.ptr, h_ptr, rb, Rk.V_l, Rk.v0, D, cfg.exact_mode, Rk.d_q8_x,
                Rk.d_lm_blk_val, Rk.d_lm_blk_idx, Rk.d_argmax_val, Rk.d_argmax_idx, Rk.stream, mw, ms);
          } else if (Rk.lm_head.fitq1_kind == 2 && Rk.lm_head.fitq1_rot_out == 1 && (D & 15) == 0) {
            prepare_fitq1_input(Rk, Rk.lm_head, h_ptr, rb, false);
            fused_lm_ok = fitq1::launch_m5_fitq1_plain8_lm_argmax(
                static_cast<const uint8_t*>(Rk.lm_head.ptr), Rk.lm_head.fitq1_s_row,
                Rk.fitq1_act.x_i8, Rk.fitq1_act.x_scale, Rk.fitq1_act.x_sum, Rk.fitq1_act.x_rot_f32,
                rb, Rk.V_l, Rk.v0, D, cfg.exact_mode,
                Rk.d_lm_blk_val, Rk.d_lm_blk_idx, Rk.d_argmax_val, Rk.d_argmax_idx, Rk.stream, mw, ms);
          }
        }
        if (!fused_lm_ok) {
          run_linear_mat(Rk, Rk.lm_head, h_ptr, Rk.d_logits, rb, Rk.V_l, D, D, Rk.V_l, false, det);
          if (any_pen) {
            kern::launch_m5_apply_logit_penalties(Rk.d_logits, rb, Rk.V_l, Rk.v0, Rk.d_pen_desc, Rk.stream);
          }
          if (eff_topk > 0) {
            kern::launch_m5_logits_topk(Rk.d_logits, rb, Rk.V_l, Rk.v0, eff_topk, mw, ms,
                                        Rk.d_topk_vals, Rk.d_topk_ids, Rk.d_topk_cnt, Rk.stream);
          } else {
            kern::launch_m5_argmax(Rk.d_logits, rb, Rk.V_l, Rk.v0, Rk.d_argmax_val, Rk.d_argmax_idx,
                                   Rk.stream, mw, ms);
          }
        }
        if (prof_on && r == 0) prof_end(prof.lm_head);
        if (eff_topk > 0) {
          VX_CK(cudaMemcpyAsync(Rk.h_topk_vals, Rk.d_topk_vals,
                                static_cast<size_t>(rb) * static_cast<size_t>(eff_topk) * sizeof(float),
                                cudaMemcpyDeviceToHost, Rk.stream));
          VX_CK(cudaMemcpyAsync(Rk.h_topk_ids, Rk.d_topk_ids,
                                static_cast<size_t>(rb) * static_cast<size_t>(eff_topk) * sizeof(int32_t),
                                cudaMemcpyDeviceToHost, Rk.stream));
          VX_CK(cudaMemcpyAsync(Rk.h_topk_cnt, Rk.d_topk_cnt,
                                static_cast<size_t>(rb) * sizeof(int32_t),
                                cudaMemcpyDeviceToHost, Rk.stream));
        } else {
          VX_CK(cudaMemcpyAsync(Rk.h_argmax_val, Rk.d_argmax_val, static_cast<size_t>(rb) * sizeof(float),
                                cudaMemcpyDeviceToHost, Rk.stream));
          VX_CK(cudaMemcpyAsync(Rk.h_argmax_idx, Rk.d_argmax_idx, static_cast<size_t>(rb) * sizeof(int32_t),
                                cudaMemcpyDeviceToHost, Rk.stream));
        }
        if (want_logits && logits_out) {
          for (int i = 0; i < rb; ++i) {
            float* dst = (*logits_out)[static_cast<size_t>(r0 + i)].data() + Rk.v0;
            VX_CK(cudaMemcpyAsync(dst, Rk.d_logits + static_cast<size_t>(i) * Rk.V_l,
                                  static_cast<size_t>(Rk.V_l) * sizeof(float), cudaMemcpyDeviceToHost, Rk.stream));
          }
        }
      }
      for (int r = 0; r < W; ++r) {
        VX_CK(cudaSetDevice(ranks[static_cast<size_t>(r)].dev));
        VX_CK(cudaStreamSynchronize(ranks[static_cast<size_t>(r)].stream));
      }
      ll8_eager_pending = false;
      if (eff_topk > 0) {
        merge_global_topk_rows(rb, eff_topk, eff_topk, r0, *topk_out, argmax_out);
      } else {
        for (int i = 0; i < rb; ++i) {
          float best_v = -std::numeric_limits<float>::infinity();
          int32_t best_id = V;
          for (int r = 0; r < W; ++r) {
            const float v = ranks[static_cast<size_t>(r)].h_argmax_val[i];
            const int32_t id = ranks[static_cast<size_t>(r)].h_argmax_idx[i];
            if (id >= 0 && (best_id >= V || v > best_v || (v == best_v && id < best_id))) {
              best_v = v;
              best_id = id;
            }
          }
          argmax_out[static_cast<size_t>(r0 + i)] = (best_id < V) ? best_id : -1;
        }
      }
    }
  }

  void trace_streams_row0(const char* tag) {
    if (!trace_on) return;
    RankCtx& R0 = ranks[0];
    VX_CK(cudaSetDevice(R0.dev));
    kern::launch_m5_stream_trace(R0.d_streams, D, R0.d_trace7, R0.stream);
    float h7[7] = {};
    VX_CK(cudaMemcpyAsync(h7, R0.d_trace7, sizeof(h7), cudaMemcpyDeviceToHost, R0.stream));
    VX_CK(cudaStreamSynchronize(R0.stream));
    std::printf("[m5-trace] %-7s s_l2=[%.4f, %.4f, %.4f] s0_head4=[%.6f, %.6f, %.6f, %.6f]\n",
                tag, h7[0], h7[1], h7[2], h7[3], h7[4], h7[5], h7[6]);
    std::fflush(stdout);
  }

  // Emits WideResWrite(wr, u1, u2) fused with next_l's input [Dual]Read_RMSNorm (or final readout if next_l == n_layer).
  void enqueue_wide_res_write_and_next(RankCtx& Rk, const WideResWeights& wr,
                                       const float* u1, const float* u2,
                                       int next_l, int R) {
    if (next_l < hp.n_layer) {
      const LayerWeights& nlw = Rk.layers[static_cast<size_t>(next_l)];
      const float* next_anorm = nlw.is_gdp ? nlw.gdp.attn_norm : nlw.mqa.attn_norm;
      if (nlw.ffn_kind == model::FfnKind::MoE) {
        kern::launch_m5_wide_res_write_dual_read_rmsnorm(
            Rk.d_streams, wr.ret_w[0], wr.ret_w[1], wr.ret_w[2],
            wr.write_w[0], wr.write_w[1], wr.write_w[2], u1, u2,
            nlw.attn_wr.read_w[0], nlw.attn_wr.read_w[1], nlw.attn_wr.read_w[2], next_anorm,
            nlw.sc_read_w[0], nlw.sc_read_w[1], nlw.sc_read_w[2], nlw.moe.sc_norm,
            rms_eps, Rk.d_x_mix, Rk.d_x_sc, R, D, Rk.stream);
      } else {
        kern::launch_m5_wide_res_write_read_rmsnorm(
            Rk.d_streams, wr.ret_w[0], wr.ret_w[1], wr.ret_w[2],
            wr.write_w[0], wr.write_w[1], wr.write_w[2], u1, u2,
            nlw.attn_wr.read_w[0], nlw.attn_wr.read_w[1], nlw.attn_wr.read_w[2], next_anorm,
            rms_eps, Rk.d_x_mix, R, D, Rk.stream);
      }
    } else {
      kern::launch_m5_wide_res_write_read_rmsnorm(
          Rk.d_streams, wr.ret_w[0], wr.ret_w[1], wr.ret_w[2],
          wr.write_w[0], wr.write_w[1], wr.write_w[2], u1, u2,
          Rk.readout_w[0], Rk.readout_w[1], Rk.readout_w[2], Rk.output_norm,
          rms_eps, Rk.d_h_final, R, D, Rk.stream);
    }
  }

  // ---- MTP KV-Only Warmup (CUDA-Graph-accelerated for commit_chains & decode, eager fallback for prefill!) ----
  void mtp_warmup_kv_pairs_graph(FastPassKind gkind, const std::vector<int32_t>& tokens,
                                 const std::vector<int32_t>& slot_ids,
                                 const std::vector<int32_t>& mtp_pos_ids) {
    const int R = static_cast<int>(tokens.size());
    if (!mtp_mf || R <= 0) return;
    if (warmup_h2d_inflight) {
      for (int r = 0; r < W; ++r) {
        VX_CK(cudaSetDevice(ranks[static_cast<size_t>(r)].dev));
        VX_CK(cudaEventSynchronize(ranks[static_cast<size_t>(r)].warmup_h2d_done));
      }
      warmup_h2d_inflight = false;
    }
    const GraphKey key{static_cast<int>(gkind), R, 0, 0, 0, 0};
    auto it = graph_cache.find(key);
    if (it == graph_cache.end()) {
      GraphEntry entry{};
      const bool det = det_mode();
      try {
        for (int r = 0; r < W; ++r) {
          RankCtx& Rk = ranks[static_cast<size_t>(r)];
          VX_CK(cudaSetDevice(Rk.dev));
          VX_CK(cudaStreamSynchronize(Rk.stream));
          VX_CK(cudaStreamBeginCapture(Rk.stream, cudaStreamCaptureModeThreadLocal));
          cudaGraph_t g = nullptr;
          try {
            const float* h_prev = Rk.d_h_final_ver;
            if (gkind == FastPassKind::MtpWarmupSlot) {
              kern::launch_m5_gather_rows(Rk.d_slot_h_final, Rk.d_slot_ids, Rk.d_h_final, R, D, Rk.stream);
              h_prev = Rk.d_h_final;
            }
            kern::launch_m5_rmsnorm_concat2(Rk.d_emb, Rk.mtp.norm_e, h_prev, Rk.mtp.norm_h,
                                            rms_eps, Rk.d_mtp_cat, R, D, Rk.stream);
            kern::launch_m5_linear(&Rk.cublas, Rk.mtp.proj.type, Rk.mtp.proj.ptr, Rk.d_mtp_cat, Rk.d_mtp_x,
                                   R, D, 2 * D, 2 * D, D, false, cfg.exact_mode, det, Rk.d_q8_x, Rk.stream);
            kern::launch_m5_rmsnorm(Rk.d_mtp_x, Rk.mtp.mqa.attn_norm, rms_eps, Rk.d_x_mix, R, D, Rk.stream);
            kern::launch_m5_linear(&Rk.cublas, Rk.mtp.mqa.attn_k.type, Rk.mtp.mqa.attn_k.ptr, Rk.d_x_mix, Rk.d_k_mqa,
                                   R, 256, D, D, 256, false, cfg.exact_mode, det, Rk.d_q8_x, Rk.stream);
            kern::launch_m5_linear(&Rk.cublas, Rk.mtp.mqa.attn_v.type, Rk.mtp.mqa.attn_v.ptr, Rk.d_x_mix, Rk.d_v_mqa,
                                   R, 256, D, D, 256, false, cfg.exact_mode, det, Rk.d_q8_x, Rk.stream);
            kern::launch_m5_linear(&Rk.cublas, Rk.mtp.mqa.idx_k.type, Rk.mtp.mqa.idx_k.ptr, Rk.d_x_mix, Rk.d_k_idx_raw,
                                   R, idx_D, D, D, idx_D, false, cfg.exact_mode, det, Rk.d_q8_x, Rk.stream);
            kern::launch_m5_layernorm(Rk.d_k_idx_raw, Rk.mtp.mqa.idx_k_norm_w, Rk.mtp.mqa.idx_k_norm_b, ln_eps,
                                      Rk.d_k_idx, R, idx_D, Rk.stream);
            kern::launch_m5_kv_append(Rk.d_k_mqa, Rk.d_v_mqa, Rk.d_k_idx,
                                      Rk.d_mtp_kv_k, Rk.d_mtp_kv_v, Rk.d_mtp_idx_k,
                                      Rk.d_slot_ids, Rk.d_pos_ids, R, cfg.max_context, 1, 0, cfg.kv_mode, Rk.stream,
                                      Rk.d_mtp_kv_k_scale, Rk.d_mtp_kv_v_scale);
            VX_CK(cudaStreamEndCapture(Rk.stream, &g));
            VX_CK(cudaGraphInstantiate(&entry.exec[r], g, nullptr, nullptr, 0));
            VX_CK(cudaGraphDestroy(g));
            g = nullptr;
          } catch (...) {
            if (g) {
              cudaGraphDestroy(g);
            } else {
              cudaGraph_t tmp_g = nullptr;
              if (cudaStreamEndCapture(Rk.stream, &tmp_g) == cudaSuccess && tmp_g) {
                cudaGraphDestroy(tmp_g);
              }
              (void)cudaGetLastError();
            }
            throw;
          }
        }
      } catch (...) {
        for (int r = 0; r < W; ++r) {
          if (entry.exec[r]) {
            (void)cudaSetDevice(ranks[static_cast<size_t>(r)].dev);
            cudaGraphExecDestroy(entry.exec[r]);
            entry.exec[r] = nullptr;
          }
        }
        throw;
      }
      it = graph_cache.emplace(key, entry).first;
    }

    for (int i = 0; i < R; ++i) {
      decode_token_embedding_row(tokens[static_cast<size_t>(i)], h_warmup_emb_pinned + static_cast<size_t>(i) * D);
    }
    int32_t* wm_sids = h_warmup_meta_pinned;
    int32_t* wm_pids = h_warmup_meta_pinned + kLl8MaxRows;
    std::memcpy(wm_sids, slot_ids.data(), static_cast<size_t>(R) * sizeof(int32_t));
    std::memcpy(wm_pids, mtp_pos_ids.data(), static_cast<size_t>(R) * sizeof(int32_t));
    const size_t emb_bytes = static_cast<size_t>(R) * D * sizeof(float);
    const GraphEntry& entry = it->second;
    for (int r = 0; r < W; ++r) {
      RankCtx& Rk = ranks[static_cast<size_t>(r)];
      VX_CK(cudaSetDevice(Rk.dev));
      VX_CK(cudaMemcpyAsync(Rk.d_emb, h_warmup_emb_pinned, emb_bytes, cudaMemcpyHostToDevice, Rk.stream));
      VX_CK(cudaMemcpyAsync(Rk.d_slot_ids, wm_sids, static_cast<size_t>(R) * sizeof(int32_t),
                            cudaMemcpyHostToDevice, Rk.stream));
      VX_CK(cudaMemcpyAsync(Rk.d_pos_ids, wm_pids, static_cast<size_t>(R) * sizeof(int32_t),
                            cudaMemcpyHostToDevice, Rk.stream));
      VX_CK(cudaEventRecord(Rk.warmup_h2d_done, Rk.stream));
      VX_CK(cudaGraphLaunch(entry.exec[r], Rk.stream));
    }
    warmup_h2d_inflight = true;
  }

  void mtp_warmup_kv_pairs(const std::vector<int32_t>& tokens,
                           const std::vector<int32_t>& slot_ids,
                           const std::vector<int32_t>& mtp_pos_ids,
                           const float* const* h_prev_per_rank) {
    if (!mtp_mf || tokens.empty()) return;
    const int R = static_cast<int>(tokens.size());
    gather_embeddings_to_gpus(tokens);
    for (int r = 0; r < W; ++r) {
      RankCtx& Rk = ranks[static_cast<size_t>(r)];
      VX_CK(cudaSetDevice(Rk.dev));
      VX_CK(cudaMemcpyAsync(Rk.d_slot_ids, slot_ids.data(), static_cast<size_t>(R) * sizeof(int32_t),
                            cudaMemcpyHostToDevice, Rk.stream));
      VX_CK(cudaMemcpyAsync(Rk.d_pos_ids, mtp_pos_ids.data(), static_cast<size_t>(R) * sizeof(int32_t),
                            cudaMemcpyHostToDevice, Rk.stream));
      const bool det = det_mode();
      kern::launch_m5_rmsnorm_concat2(Rk.d_emb, Rk.mtp.norm_e, h_prev_per_rank[r], Rk.mtp.norm_h,
                                      rms_eps, Rk.d_mtp_cat, R, D, Rk.stream);
      kern::launch_m5_linear(&Rk.cublas, Rk.mtp.proj.type, Rk.mtp.proj.ptr, Rk.d_mtp_cat, Rk.d_mtp_x,
                             R, D, 2 * D, 2 * D, D, false, cfg.exact_mode, det, Rk.d_q8_x, Rk.stream);
      kern::launch_m5_rmsnorm(Rk.d_mtp_x, Rk.mtp.mqa.attn_norm, rms_eps, Rk.d_x_mix, R, D, Rk.stream);
      kern::launch_m5_linear(&Rk.cublas, Rk.mtp.mqa.attn_k.type, Rk.mtp.mqa.attn_k.ptr, Rk.d_x_mix, Rk.d_k_mqa,
                             R, 256, D, D, 256, false, cfg.exact_mode, det, Rk.d_q8_x, Rk.stream);
      kern::launch_m5_linear(&Rk.cublas, Rk.mtp.mqa.attn_v.type, Rk.mtp.mqa.attn_v.ptr, Rk.d_x_mix, Rk.d_v_mqa,
                             R, 256, D, D, 256, false, cfg.exact_mode, det, Rk.d_q8_x, Rk.stream);
      kern::launch_m5_linear(&Rk.cublas, Rk.mtp.mqa.idx_k.type, Rk.mtp.mqa.idx_k.ptr, Rk.d_x_mix, Rk.d_k_idx_raw,
                             R, idx_D, D, D, idx_D, false, cfg.exact_mode, det, Rk.d_q8_x, Rk.stream);
      kern::launch_m5_layernorm(Rk.d_k_idx_raw, Rk.mtp.mqa.idx_k_norm_w, Rk.mtp.mqa.idx_k_norm_b, ln_eps,
                                Rk.d_k_idx, R, idx_D, Rk.stream);
      kern::launch_m5_kv_append(Rk.d_k_mqa, Rk.d_v_mqa, Rk.d_k_idx,
                                Rk.d_mtp_kv_k, Rk.d_mtp_kv_v, Rk.d_mtp_idx_k,
                                Rk.d_slot_ids, Rk.d_pos_ids, R, cfg.max_context, 1, 0, cfg.kv_mode, Rk.stream,
                                Rk.d_mtp_kv_k_scale, Rk.d_mtp_kv_v_scale);
    }
  }

  // ---- Unified Trunk Forward Pass (Decode, Verify, or Prefill chunk) ----
  enum class RunMode { Decode, Verify, Prefill };

  void run_trunk_chunk(RunMode mode, const std::vector<int32_t>& tokens,
                       const std::vector<int32_t>& slot_ids, const std::vector<int32_t>& pos_ids,
                       const std::vector<int32_t>& chain_slots, const std::vector<int32_t>& chain_offs,
                       const std::vector<int32_t>& chain_lens, int pf_slot, int pf_pos0) {
    const int R = static_cast<int>(tokens.size());
    int max_kv_len = 1;
    for (int32_t p : pos_ids) max_kv_len = std::max(max_kv_len, p + 1);

    gather_embeddings_to_gpus(tokens);

    const int n_chains = static_cast<int>(chain_slots.size());
    begin_ll8_pass();
    for (int r = 0; r < W; ++r) {
      RankCtx& Rk = ranks[static_cast<size_t>(r)];
      VX_CK(cudaSetDevice(Rk.dev));
      VX_CK(cudaMemcpyAsync(Rk.d_slot_ids, slot_ids.data(), static_cast<size_t>(R) * sizeof(int32_t),
                            cudaMemcpyHostToDevice, Rk.stream));
      VX_CK(cudaMemcpyAsync(Rk.d_pos_ids, pos_ids.data(), static_cast<size_t>(R) * sizeof(int32_t),
                            cudaMemcpyHostToDevice, Rk.stream));
      if (n_chains > 0) {
        VX_CK(cudaMemcpyAsync(Rk.d_chain_slots, chain_slots.data(), static_cast<size_t>(n_chains) * sizeof(int32_t),
                              cudaMemcpyHostToDevice, Rk.stream));
        VX_CK(cudaMemcpyAsync(Rk.d_chain_offs, chain_offs.data(), static_cast<size_t>(n_chains) * sizeof(int32_t),
                              cudaMemcpyHostToDevice, Rk.stream));
        VX_CK(cudaMemcpyAsync(Rk.d_chain_lens, chain_lens.data(), static_cast<size_t>(n_chains) * sizeof(int32_t),
                              cudaMemcpyHostToDevice, Rk.stream));
      }
      kern::launch_m5_init_streams(Rk.d_emb, Rk.d_streams, R, D, Rk.stream);
    }
    trace_streams_row0("embed");

    bool next_attn_ready = false;
    bool final_ready = false;
    for (int l = 0; l < hp.n_layer; ++l) {
      const bool is_gdp = ranks[0].layers[static_cast<size_t>(l)].is_gdp;
      const model::FfnKind fk = ranks[0].layers[static_cast<size_t>(l)].ffn_kind;

      // 1. Wide Residual Reader(s) from streams_pre (skipped when fused with previous layer's WideResWrite!)
      if (!next_attn_ready) {
        for (int r = 0; r < W; ++r) {
          RankCtx& Rk = ranks[static_cast<size_t>(r)];
          VX_CK(cudaSetDevice(Rk.dev));
          if (prof_on && r == 0) prof_begin();
          const LayerWeights& lw = Rk.layers[static_cast<size_t>(l)];
          const float* anorm = is_gdp ? lw.gdp.attn_norm : lw.mqa.attn_norm;
          if (fk == model::FfnKind::MoE) {
            kern::launch_m5_wide_res_dual_read_rmsnorm(
                Rk.d_streams,
                lw.attn_wr.read_w[0], lw.attn_wr.read_w[1], lw.attn_wr.read_w[2], anorm,
                lw.sc_read_w[0], lw.sc_read_w[1], lw.sc_read_w[2], lw.moe.sc_norm,
                rms_eps, Rk.d_x_mix, Rk.d_x_sc, R, D, Rk.stream);
          } else {
            kern::launch_m5_wide_res_read_rmsnorm(
                Rk.d_streams,
                lw.attn_wr.read_w[0], lw.attn_wr.read_w[1], lw.attn_wr.read_w[2], anorm,
                rms_eps, Rk.d_x_mix, R, D, Rk.stream);
          }
          if (prof_on && r == 0) prof_end(prof.wide_res);
        }
      }
      next_attn_ready = false;

      // 2. Mixer (GDP or Sparse MQA+DSA)
      const bool det = det_mode();
      if (is_gdp) {
        for (int r = 0; r < W; ++r) {
          RankCtx& Rk = ranks[static_cast<size_t>(r)];
          VX_CK(cudaSetDevice(Rk.dev));
          const LayerWeights& lw = Rk.layers[static_cast<size_t>(l)];
          const GdpLayerWeights& g = lw.gdp;
          const int conv_C = Rk.H_l * 704;

          if (prof_on && r == 0) prof_begin();
          run_gdp_projs(Rk, g, R, conv_C, det);
          if (prof_on && r == 0) prof_end(prof.gdp_proj);

          if (prof_on && r == 0) prof_begin();
          if (mode == RunMode::Decode) {
            kern::launch_m5_gdp_conv_decode(Rk.d_qkv, g.conv_w, Rk.d_gdp_conv, Rk.d_slot_ids,
                                            n_gdp, lw.mixer_idx, R, conv_C, Rk.d_qkv_conv, Rk.stream);
            kern::launch_m5_gdp_chain_fused(Rk.d_qkv_conv, Rk.d_z_gate, Rk.d_a_buf, Rk.d_b_buf,
                                            g.ssm_a, g.dt_bias, g.ssm_norm, rms_eps, decay_min, Rk.H_l,
                                            Rk.d_gdp_S, nullptr, Rk.d_chain_slots, Rk.d_chain_offs, Rk.d_chain_lens,
                                            n_chains, 1, n_gdp, lw.mixer_idx, true, Rk.d_u_gdp, Rk.stream, R);
          } else if (mode == RunMode::Verify) {
            kern::launch_m5_gdp_conv_verify(Rk.d_qkv, g.conv_w, Rk.d_gdp_conv, Rk.d_gdp_conv_ver,
                                            Rk.d_chain_slots, Rk.d_chain_offs, Rk.d_chain_lens,
                                            n_chains, kMaxVerifyChain, n_gdp, lw.mixer_idx, conv_C,
                                            Rk.d_qkv_conv, Rk.stream);
            kern::launch_m5_gdp_chain_fused(Rk.d_qkv_conv, Rk.d_z_gate, Rk.d_a_buf, Rk.d_b_buf,
                                            g.ssm_a, g.dt_bias, g.ssm_norm, rms_eps, decay_min, Rk.H_l,
                                            Rk.d_gdp_S, Rk.d_gdp_S_ver, Rk.d_chain_slots, Rk.d_chain_offs, Rk.d_chain_lens,
                                            n_chains, kMaxVerifyChain, n_gdp, lw.mixer_idx, false, Rk.d_u_gdp, Rk.stream, R);
          } else {  // Prefill (single slot pf_slot, R tokens)
            float* conv_slot = Rk.d_gdp_conv + (static_cast<size_t>(pf_slot) * n_gdp + lw.mixer_idx) * 3 * conv_C;
            kern::launch_m5_gdp_conv_prefill(Rk.d_qkv, g.conv_w, conv_slot, R, conv_C, Rk.d_qkv_conv, Rk.stream);
            if (R > 8 && !det) {
              ensure_wy_scratch(Rk, R);
              float* S_slot = Rk.d_gdp_S + (static_cast<size_t>(pf_slot) * n_gdp + lw.mixer_idx) * Rk.H_l * 64 * 128;
              kern::launch_m5_gdp_prefill_wy(Rk.d_qkv_conv, Rk.d_z_gate, Rk.d_a_buf, Rk.d_b_buf,
                                             g.ssm_a, g.dt_bias, g.ssm_norm, rms_eps, decay_min,
                                             R, Rk.H_l, S_slot, Rk.d_wy_ws, Rk.d_u_gdp, Rk.stream);
            } else {
              kern::launch_m5_gdp_chain_fused(Rk.d_qkv_conv, Rk.d_z_gate, Rk.d_a_buf, Rk.d_b_buf,
                                              g.ssm_a, g.dt_bias, g.ssm_norm, rms_eps, decay_min, Rk.H_l,
                                              Rk.d_gdp_S, nullptr, Rk.d_chain_slots, Rk.d_chain_offs, Rk.d_chain_lens,
                                              1, R, n_gdp, lw.mixer_idx, true, Rk.d_u_gdp, Rk.stream, R);
            }
          }
          if (prof_on && r == 0) prof_end(prof.gdp_ssm);

          if (prof_on && r == 0) prof_begin();
          run_linear_mat(Rk, g.ssm_out, Rk.d_u_gdp, Rk.d_ar_buf, R, D, Rk.H_l * 64, Rk.H_l * 64, D, false, det);
          if (prof_on && r == 0) prof_end(prof.gdp_proj);
        }
        allreduce_ar_buf(static_cast<int64_t>(R) * D);
      } else {
        run_mqa_dsa(R, max_kv_len, mode == RunMode::Prefill, pf_slot, pf_pos0, n_mqa, l, false);
      }

      // 3. Mixer Wide Residual Writer fused with FFN Reader (or next layer / final readout if FfnKind::None!)
      for (int r = 0; r < W; ++r) {
        RankCtx& Rk = ranks[static_cast<size_t>(r)];
        VX_CK(cudaSetDevice(Rk.dev));
        if (prof_on && r == 0) prof_begin();
        const LayerWeights& lw = Rk.layers[static_cast<size_t>(l)];
        if (fk == model::FfnKind::DenseReLU2) {
          kern::launch_m5_wide_res_write_read_rmsnorm(
              Rk.d_streams,
              lw.attn_wr.ret_w[0], lw.attn_wr.ret_w[1], lw.attn_wr.ret_w[2],
              lw.attn_wr.write_w[0], lw.attn_wr.write_w[1], lw.attn_wr.write_w[2],
              Rk.d_ar_buf, nullptr,
              lw.ffn_wr.read_w[0], lw.ffn_wr.read_w[1], lw.ffn_wr.read_w[2],
              lw.dense.ffn_norm, rms_eps, Rk.d_x_ffn, R, D, Rk.stream);
        } else if (fk == model::FfnKind::MoE) {
          kern::launch_m5_wide_res_write_read_rmsnorm(
              Rk.d_streams,
              lw.attn_wr.ret_w[0], lw.attn_wr.ret_w[1], lw.attn_wr.ret_w[2],
              lw.attn_wr.write_w[0], lw.attn_wr.write_w[1], lw.attn_wr.write_w[2],
              Rk.d_ar_buf, nullptr,
              lw.ffn_wr.read_w[0], lw.ffn_wr.read_w[1], lw.ffn_wr.read_w[2],
              lw.moe.ffn_norm, rms_eps, Rk.d_x_ffn, R, D, Rk.stream);
        } else {
          enqueue_wide_res_write_and_next(Rk, lw.attn_wr, Rk.d_ar_buf, nullptr, l + 1, R);
        }
        if (prof_on && r == 0) prof_end(prof.wide_res);
      }
      if (fk == model::FfnKind::None) {
        if (l + 1 < hp.n_layer) next_attn_ready = true;
        else final_ready = true;
      }

      // 4. FFN (None, DenseReLU2, or Latent Shortcut MoE)
      if (fk == model::FfnKind::DenseReLU2) {
        for (int r = 0; r < W; ++r) {
          RankCtx& Rk = ranks[static_cast<size_t>(r)];
          VX_CK(cudaSetDevice(Rk.dev));
          if (prof_on && r == 0) prof_begin();
          const LayerWeights& lw = Rk.layers[static_cast<size_t>(l)];
          run_clamped_mlp(Rk, lw.dense.ffn_up, lw.dense.ffn_down, Rk.d_x_ffn, Rk.d_ar_buf, R, Rk.F_l, det);
          if (prof_on && r == 0) prof_end(prof.dense_ffn);
        }
        allreduce_ar_buf(static_cast<int64_t>(R) * D);
        for (int r = 0; r < W; ++r) {
          RankCtx& Rk = ranks[static_cast<size_t>(r)];
          VX_CK(cudaSetDevice(Rk.dev));
          if (prof_on && r == 0) prof_begin();
          const LayerWeights& lw = Rk.layers[static_cast<size_t>(l)];
          enqueue_wide_res_write_and_next(Rk, lw.ffn_wr, Rk.d_ar_buf, nullptr, l + 1, R);
          if (prof_on && r == 0) prof_end(prof.wide_res);
        }
        if (l + 1 < hp.n_layer) next_attn_ready = true;
        else final_ready = true;
      } else if (fk == model::FfnKind::MoE) {
        run_latent_moe(R, l, false);
        for (int r = 0; r < W; ++r) {
          RankCtx& Rk = ranks[static_cast<size_t>(r)];
          VX_CK(cudaSetDevice(Rk.dev));
          if (prof_on && r == 0) prof_begin();
          const LayerWeights& lw = Rk.layers[static_cast<size_t>(l)];
          const float* u_sh = Rk.d_ar_buf + static_cast<size_t>(R) * D_lat;
          enqueue_wide_res_write_and_next(Rk, lw.ffn_wr, Rk.d_u_routed, u_sh, l + 1, R);
          if (prof_on && r == 0) prof_end(prof.wide_res);
        }
        if (l + 1 < hp.n_layer) next_attn_ready = true;
        else final_ready = true;
      }

      if (trace_on) {
        const std::string tag = std::format("blk.{}", l);
        trace_streams_row0(tag.c_str());
      }
    }

    // 5. Final Readout -> d_h_final [R, D] (skipped when already fused with last layer's WideResWrite!)
    if (!final_ready) {
      for (int r = 0; r < W; ++r) {
        RankCtx& Rk = ranks[static_cast<size_t>(r)];
        VX_CK(cudaSetDevice(Rk.dev));
        kern::launch_m5_wide_res_read_rmsnorm(Rk.d_streams,
                                              Rk.readout_w[0], Rk.readout_w[1], Rk.readout_w[2],
                                              Rk.output_norm, rms_eps, Rk.d_h_final, R, D, Rk.stream);
      }
    }
    if (prof_on) {
      prof.calls += 1;
      if (mode == RunMode::Prefill || prof.calls >= 8) {
        const char* tag = (mode == RunMode::Prefill) ? "prefill" : (mode == RunMode::Verify ? "verify" : "decode");
        prof_print(tag);
      }
    }
  }

  // ---- Slot Lifecycle ----
  int open_slot() {
    for (int s = 0; s < cfg.max_requests; ++s) {
      if (!slots[static_cast<size_t>(s)].active) {
        slots[static_cast<size_t>(s)] = {true, 0, 0, 0, false};
        for (int r = 0; r < W; ++r) {
          RankCtx& Rk = ranks[static_cast<size_t>(r)];
          VX_CK(cudaSetDevice(Rk.dev));
          const size_t s_bytes = static_cast<size_t>(n_gdp) * Rk.H_l * 64 * 128 * sizeof(float);
          const size_t c_bytes = static_cast<size_t>(n_gdp) * 3 * Rk.H_l * 704 * sizeof(float);
          VX_CK(cudaMemsetAsync(Rk.d_gdp_S + static_cast<size_t>(s) * n_gdp * Rk.H_l * 64 * 128, 0, s_bytes, Rk.stream));
          VX_CK(cudaMemsetAsync(Rk.d_gdp_conv + static_cast<size_t>(s) * n_gdp * 3 * Rk.H_l * 704, 0, c_bytes, Rk.stream));
        }
        return s;
      }
    }
    return -1;
  }

  void close_slot(int slot) {
    if (slot >= 0 && slot < cfg.max_requests) {
      slots[static_cast<size_t>(slot)] = {false, 0, 0, 0, false};
    }
  }

  // ---- Prefill ----
  void prefill(int slot, const std::vector<int32_t>& tokens, bool want_last_logits,
               std::vector<float>* logits_out, int32_t* argmax_out,
               bool want_all_logits, std::vector<std::vector<float>>* all_logits_out) {
    if (slot < 0 || slot >= cfg.max_requests || !slots[static_cast<size_t>(slot)].active) {
      fail_request(slot, "mistral5: invalid slot {}", slot);
    }
    if (tokens.empty()) return;
    SlotMeta& sm = slots[static_cast<size_t>(slot)];
    if (sm.pos + static_cast<int>(tokens.size()) > cfg.max_context) {
      fail_request(slot, "mistral5: prompt exceeds max_context ({} + {} > {})", sm.pos, tokens.size(), cfg.max_context);
    }

    const auto t0 = std::chrono::steady_clock::now();
    if (want_all_logits && all_logits_out) all_logits_out->clear();

    const int n_tot = static_cast<int>(tokens.size());
    const int chunk = cfg.prefill_chunk;
    int32_t last_am = -1;

    for (int c0 = 0; c0 < n_tot; c0 += chunk) {
      const int cb = std::min(chunk, n_tot - c0);
      const bool is_last_chunk = (c0 + cb == n_tot);
      const int pos0 = sm.pos;

      std::vector<int32_t> c_toks(tokens.begin() + c0, tokens.begin() + c0 + cb);
      std::vector<int32_t> c_slots(static_cast<size_t>(cb), slot);
      std::vector<int32_t> c_pos(static_cast<size_t>(cb));
      for (int i = 0; i < cb; ++i) c_pos[static_cast<size_t>(i)] = pos0 + i;
      const std::vector<int32_t> ch_s{slot}, ch_o{0}, ch_l{cb};

      // If MTP loaded and slot already had a previous h_final (from earlier chunk), warm up MTP KV for (c_toks[0], prev_h_final) at pos0 - 1!
      if (mtp_mf && sm.has_h_final && pos0 > 0) {
        const float* h_prevs[kMaxWorld] = {};
        for (int r = 0; r < W; ++r) h_prevs[r] = ranks[static_cast<size_t>(r)].d_slot_h_final + static_cast<size_t>(slot) * D;
        mtp_warmup_kv_pairs({c_toks[0]}, {slot}, {pos0 - 1}, h_prevs);
      }

      run_trunk_chunk(RunMode::Prefill, c_toks, c_slots, c_pos, ch_s, ch_o, ch_l, slot, pos0);

      // Warm up MTP KV for pairs (c_toks[1..cb-1], d_h_final[0..cb-2]) at positions pos0 .. pos0 + cb - 2!
      if (mtp_mf && cb > 1) {
        std::vector<int32_t> mt(c_toks.begin() + 1, c_toks.end());
        std::vector<int32_t> ms(static_cast<size_t>(cb - 1), slot);
        std::vector<int32_t> mp(static_cast<size_t>(cb - 1));
        for (int i = 0; i < cb - 1; ++i) mp[static_cast<size_t>(i)] = pos0 + i;
        const float* h_prevs[kMaxWorld] = {};
        for (int r = 0; r < W; ++r) h_prevs[r] = ranks[static_cast<size_t>(r)].d_h_final;
        mtp_warmup_kv_pairs(mt, ms, mp, h_prevs);
      }

      // Save last token's h_final into slot.d_slot_h_final
      for (int r = 0; r < W; ++r) {
        RankCtx& Rk = ranks[static_cast<size_t>(r)];
        VX_CK(cudaSetDevice(Rk.dev));
        VX_CK(cudaMemcpyAsync(Rk.d_slot_h_final + static_cast<size_t>(slot) * D,
                              Rk.d_h_final + static_cast<size_t>(cb - 1) * D,
                              static_cast<size_t>(D) * sizeof(float), cudaMemcpyDeviceToDevice, Rk.stream));
      }
      sm.pos += cb;
      sm.mtp_kv_pos = std::max(0, sm.pos - 1);
      sm.has_h_final = true;

      if (want_all_logits && all_logits_out) {
        const float* h_ptrs[kMaxWorld] = {};
        for (int r = 0; r < W; ++r) h_ptrs[r] = ranks[static_cast<size_t>(r)].d_h_final;
        std::vector<int32_t> ams;
        std::vector<std::vector<float>> chunk_lg;
        run_lm_head(h_ptrs, cb, true, ams, &chunk_lg);
        last_am = ams.back();
        for (auto& row_lg : chunk_lg) all_logits_out->push_back(std::move(row_lg));
        if (is_last_chunk && want_last_logits && logits_out && !all_logits_out->empty()) {
          *logits_out = all_logits_out->back();
        }
      } else if (is_last_chunk && (want_last_logits || argmax_out != nullptr)) {
        const float* h_ptrs[kMaxWorld] = {};
        for (int r = 0; r < W; ++r) h_ptrs[r] = ranks[static_cast<size_t>(r)].d_h_final + static_cast<size_t>(cb - 1) * D;
        std::vector<int32_t> ams;
        std::vector<std::vector<float>> last_lg;
        run_lm_head(h_ptrs, 1, want_last_logits, ams, want_last_logits ? &last_lg : nullptr);
        last_am = ams[0];
        if (want_last_logits && logits_out) *logits_out = std::move(last_lg[0]);
      }
    }

    if (argmax_out) *argmax_out = last_am;
    st.prefill_tokens += static_cast<uint64_t>(n_tot);
    st.prefill_ms += ms_since(t0);
  }

  // ---- Per-Rank Full Fast Forward Pass (ZERO Host Syncs, 100% CUDA-Graph Capturable!) ----
  void enqueue_mqa_dsa_rank(int r, int R, bool need_sparse, int n_kv_layers, int kv_l, bool is_mtp) {
    RankCtx& Rk = ranks[static_cast<size_t>(r)];
    const MqaLayerWeights& m = is_mtp ? Rk.mtp.mqa : Rk.layers[static_cast<size_t>(kv_l)].mqa;
    const int eff_kv_l = is_mtp ? 0 : Rk.layers[static_cast<size_t>(kv_l)].mixer_idx;
    void* kv_k_pool = is_mtp ? Rk.d_mtp_kv_k : Rk.d_kv_k;
    void* kv_v_pool = is_mtp ? Rk.d_mtp_kv_v : Rk.d_kv_v;
    void* kv_ks_pool = is_mtp ? Rk.d_mtp_kv_k_scale : Rk.d_kv_k_scale;
    void* kv_vs_pool = is_mtp ? Rk.d_mtp_kv_v_scale : Rk.d_kv_v_scale;
    void* idx_k_pool = is_mtp ? Rk.d_mtp_idx_k : Rk.d_idx_k;

    const bool det = det_mode();
    const DevMatrix* last_in = nullptr;
    run_linear_mat(Rk, m.attn_q, Rk.d_x_mix, Rk.d_q_mqa, R, Rk.Q_l * 256, D, D, Rk.Q_l * 256, false, det, false);
    if (m.attn_q.fitq1_kind != 0) last_in = &m.attn_q;
    const bool rk = last_in && same_fitq1_input(*last_in, m.attn_k);
    run_linear_mat(Rk, m.attn_k, Rk.d_x_mix, Rk.d_k_mqa, R, 256, D, D, 256, false, det, rk);
    if (m.attn_k.fitq1_kind != 0) last_in = &m.attn_k;
    const bool rv = last_in && same_fitq1_input(*last_in, m.attn_v);
    run_linear_mat(Rk, m.attn_v, Rk.d_x_mix, Rk.d_v_mqa, R, 256, D, D, 256, false, det, rv);
    if (m.attn_v.fitq1_kind != 0) last_in = &m.attn_v;
    const bool rix = last_in && same_fitq1_input(*last_in, m.idx_k);
    run_linear_mat(Rk, m.idx_k, Rk.d_x_mix, Rk.d_k_idx_raw, R, idx_D, D, D, idx_D, false, det, rix);
    kern::launch_m5_layernorm(Rk.d_k_idx_raw, m.idx_k_norm_w, m.idx_k_norm_b, ln_eps,
                              Rk.d_k_idx, R, idx_D, Rk.stream);
    kern::launch_m5_kv_append(Rk.d_k_mqa, Rk.d_v_mqa, Rk.d_k_idx,
                              kv_k_pool, kv_v_pool, idx_k_pool,
                              Rk.d_slot_ids, Rk.d_pos_ids, R, cfg.max_context, n_kv_layers, eff_kv_l,
                              cfg.kv_mode, Rk.stream, kv_ks_pool, kv_vs_pool);

    const int32_t* sparse_ptr = nullptr;
    if (need_sparse) {
      kern::launch_m5_layernorm(Rk.d_x_mix, m.idx_q_norm_w, m.idx_q_norm_b, ln_eps,
                                Rk.d_q_ln, R, D, Rk.stream);
      run_linear_mat(Rk, m.idx_q_b, Rk.d_q_ln, Rk.d_idx_q, R, idx_H * idx_D, D, D, idx_H * idx_D, false, det);
      run_linear_mat(Rk, m.idx_proj, Rk.d_x_mix, Rk.d_idx_w, R, idx_H, D, D, idx_H, false, det);
      enqueue_dsa_topk_tiled(Rk, R, idx_k_pool, n_kv_layers, eff_kv_l, det, false, 0);
      sparse_ptr = Rk.d_idx_topk;
    }

    // Fixed split count (1 in reproducible/exact mode; 8 when sparse or >= 1024, 4 otherwise -> graph-invariant!)
    const int fixed_sp = det ? 1 : (need_sparse ? 8 : 4);
    kern::launch_m5_mqa_decode(Rk.d_q_mqa, kv_k_pool, kv_v_pool,
                               Rk.d_slot_ids, Rk.d_pos_ids, sparse_ptr, idx_topk,
                               R, Rk.Q_l, cfg.max_context, n_kv_layers, eff_kv_l,
                               idx_topk, cfg.kv_mode, Rk.d_split_attn, Rk.d_attn_out, Rk.stream, fixed_sp,
                               kv_ks_pool, kv_vs_pool);
    run_linear_mat(Rk, m.attn_output, Rk.d_attn_out, Rk.d_ar_buf, R, D, Rk.Q_l * 256, Rk.Q_l * 256, D, false, det);
  }

  void enqueue_fast_pass_rank(int r, FastPassKind kind, int R, int n_chains, bool need_sparse,
                              bool want_logits, bool has_mask) {
    RankCtx& Rk = ranks[static_cast<size_t>(r)];
    const bool det = det_mode();
    int sync_id = 0;
    if (W > 1) kern::launch_m5_bump_epoch(Rk.d_ll8_epoch, Rk.stream);

    if (kind == FastPassKind::MtpTrunk || kind == FastPassKind::MtpSelf) {
      const float* h_pool = (kind == FastPassKind::MtpTrunk) ? Rk.d_slot_h_final : Rk.d_slot_h_mtp;
      kern::launch_m5_gather_rows(h_pool, Rk.d_slot_ids, Rk.d_h_final, R, D, Rk.stream);
      kern::launch_m5_rmsnorm_concat2(Rk.d_emb, Rk.mtp.norm_e, Rk.d_h_final, Rk.mtp.norm_h,
                                      rms_eps, Rk.d_mtp_cat, R, D, Rk.stream);
      kern::launch_m5_linear(&Rk.cublas, Rk.mtp.proj.type, Rk.mtp.proj.ptr, Rk.d_mtp_cat, Rk.d_mtp_x,
                             R, D, 2 * D, 2 * D, D, false, cfg.exact_mode, det, Rk.d_q8_x, Rk.stream);
      kern::launch_m5_rmsnorm(Rk.d_mtp_x, Rk.mtp.mqa.attn_norm, rms_eps, Rk.d_x_mix, R, D, Rk.stream);

      enqueue_mqa_dsa_rank(r, R, need_sparse, 1, 0, true);
      if (W > 1) {
        if (sync_id >= 256) {
          kern::launch_m5_bump_epoch(Rk.d_ll8_epoch, Rk.stream);
          sync_id = 0;
        }
        const int sid = sync_id++;
        kern::launch_m5_ll8_allreduce(ll8_peers, r, W, ll8_is_host, Rk.d_ll8_epoch, sid, ll8_stride,
                                      Rk.d_ar_buf, static_cast<int64_t>(R) * D, Rk.stream, ll8_use_f16);
      }

      kern::launch_m5_add2(Rk.d_mtp_res, Rk.d_mtp_x, Rk.d_ar_buf, nullptr, static_cast<int64_t>(R) * D, Rk.stream);
      kern::launch_m5_rmsnorm(Rk.d_mtp_res, Rk.mtp.moe.ffn_norm, rms_eps, Rk.d_x_ffn, R, D, Rk.stream);
      kern::launch_m5_rmsnorm(Rk.d_mtp_x, Rk.mtp.moe.sc_norm, rms_eps, Rk.d_x_sc, R, D, Rk.stream);

      enqueue_resident_moe_rank(r, R, 0, true, true, sync_id);

      const float* u_sh = Rk.d_ar_buf + static_cast<size_t>(R) * D_lat;
      kern::launch_m5_add2(Rk.d_mtp_x, Rk.d_mtp_res, Rk.d_u_routed, u_sh, static_cast<int64_t>(R) * D, Rk.stream);
      kern::launch_m5_rmsnorm(Rk.d_mtp_x, Rk.mtp.final_norm, rms_eps, Rk.d_h_final, R, D, Rk.stream);
      kern::launch_m5_scatter_rows(Rk.d_h_final, Rk.d_slot_ids, Rk.d_slot_h_mtp, R, D, Rk.stream);
    } else {
      const bool is_verify = (kind == FastPassKind::Verify);
      kern::launch_m5_init_streams(Rk.d_emb, Rk.d_streams, R, D, Rk.stream);

      bool next_attn_ready = false;
      bool final_ready = false;
      for (int l = 0; l < hp.n_layer; ++l) {
        const LayerWeights& lw = Rk.layers[static_cast<size_t>(l)];
        const bool is_gdp = lw.is_gdp;
        const model::FfnKind fk = lw.ffn_kind;
        const float* anorm = is_gdp ? lw.gdp.attn_norm : lw.mqa.attn_norm;

        if (!next_attn_ready) {
          if (fk == model::FfnKind::MoE) {
            kern::launch_m5_wide_res_dual_read_rmsnorm(
                Rk.d_streams,
                lw.attn_wr.read_w[0], lw.attn_wr.read_w[1], lw.attn_wr.read_w[2], anorm,
                lw.sc_read_w[0], lw.sc_read_w[1], lw.sc_read_w[2], lw.moe.sc_norm,
                rms_eps, Rk.d_x_mix, Rk.d_x_sc, R, D, Rk.stream);
          } else {
            kern::launch_m5_wide_res_read_rmsnorm(
                Rk.d_streams,
                lw.attn_wr.read_w[0], lw.attn_wr.read_w[1], lw.attn_wr.read_w[2], anorm,
                rms_eps, Rk.d_x_mix, R, D, Rk.stream);
          }
        }
        next_attn_ready = false;

        if (is_gdp) {
          const GdpLayerWeights& g = lw.gdp;
          const int conv_C = Rk.H_l * 704;
          run_gdp_projs(Rk, g, R, conv_C, det);
          if (!is_verify) {
            kern::launch_m5_gdp_conv_decode(Rk.d_qkv, g.conv_w, Rk.d_gdp_conv, Rk.d_slot_ids,
                                            n_gdp, lw.mixer_idx, R, conv_C, Rk.d_qkv_conv, Rk.stream);
            kern::launch_m5_gdp_chain_fused(Rk.d_qkv_conv, Rk.d_z_gate, Rk.d_a_buf, Rk.d_b_buf,
                                            g.ssm_a, g.dt_bias, g.ssm_norm, rms_eps, decay_min, Rk.H_l,
                                            Rk.d_gdp_S, nullptr, Rk.d_chain_slots, Rk.d_chain_offs, Rk.d_chain_lens,
                                            n_chains, 1, n_gdp, lw.mixer_idx, true, Rk.d_u_gdp, Rk.stream, R);
          } else {
            kern::launch_m5_gdp_conv_verify(Rk.d_qkv, g.conv_w, Rk.d_gdp_conv, Rk.d_gdp_conv_ver,
                                            Rk.d_chain_slots, Rk.d_chain_offs, Rk.d_chain_lens,
                                            n_chains, kMaxVerifyChain, n_gdp, lw.mixer_idx, conv_C,
                                            Rk.d_qkv_conv, Rk.stream);
            kern::launch_m5_gdp_chain_fused(Rk.d_qkv_conv, Rk.d_z_gate, Rk.d_a_buf, Rk.d_b_buf,
                                            g.ssm_a, g.dt_bias, g.ssm_norm, rms_eps, decay_min, Rk.H_l,
                                            Rk.d_gdp_S, Rk.d_gdp_S_ver, Rk.d_chain_slots, Rk.d_chain_offs, Rk.d_chain_lens,
                                            n_chains, kMaxVerifyChain, n_gdp, lw.mixer_idx, false, Rk.d_u_gdp, Rk.stream, R);
          }
          run_linear_mat(Rk, g.ssm_out, Rk.d_u_gdp, Rk.d_ar_buf, R, D, Rk.H_l * 64, Rk.H_l * 64, D, false, det);
        } else {
          enqueue_mqa_dsa_rank(r, R, need_sparse, n_mqa, l, false);
        }

        // Fused LL8 AllReduce + WideResWrite (W > 1) OR Fused WideResWrite + Next Read (W == 1)!
        bool ffn_in_ready = false;
        if (W > 1) {
          if (sync_id >= 256) {
            kern::launch_m5_bump_epoch(Rk.d_ll8_epoch, Rk.stream);
            sync_id = 0;
          }
          const int sid = sync_id++;
          kern::launch_m5_ll8_allreduce_wide_res_write(
              ll8_peers, r, W, ll8_is_host, Rk.d_ll8_epoch, sid, ll8_stride,
              Rk.d_ar_buf, Rk.d_streams,
              lw.attn_wr.ret_w[0], lw.attn_wr.ret_w[1], lw.attn_wr.ret_w[2],
              lw.attn_wr.write_w[0], lw.attn_wr.write_w[1], lw.attn_wr.write_w[2],
              R, D, Rk.stream, ll8_use_f16);
        } else if (fk == model::FfnKind::DenseReLU2) {
          kern::launch_m5_wide_res_write_read_rmsnorm(
              Rk.d_streams,
              lw.attn_wr.ret_w[0], lw.attn_wr.ret_w[1], lw.attn_wr.ret_w[2],
              lw.attn_wr.write_w[0], lw.attn_wr.write_w[1], lw.attn_wr.write_w[2],
              Rk.d_ar_buf, nullptr,
              lw.ffn_wr.read_w[0], lw.ffn_wr.read_w[1], lw.ffn_wr.read_w[2],
              lw.dense.ffn_norm, rms_eps, Rk.d_x_ffn, R, D, Rk.stream);
          ffn_in_ready = true;
        } else if (fk == model::FfnKind::MoE) {
          kern::launch_m5_wide_res_write_read_rmsnorm(
              Rk.d_streams,
              lw.attn_wr.ret_w[0], lw.attn_wr.ret_w[1], lw.attn_wr.ret_w[2],
              lw.attn_wr.write_w[0], lw.attn_wr.write_w[1], lw.attn_wr.write_w[2],
              Rk.d_ar_buf, nullptr,
              lw.ffn_wr.read_w[0], lw.ffn_wr.read_w[1], lw.ffn_wr.read_w[2],
              lw.moe.ffn_norm, rms_eps, Rk.d_x_ffn, R, D, Rk.stream);
          ffn_in_ready = true;
        } else {
          enqueue_wide_res_write_and_next(Rk, lw.attn_wr, Rk.d_ar_buf, nullptr, l + 1, R);
          if (l + 1 < hp.n_layer) next_attn_ready = true;
          else final_ready = true;
        }

        if (fk == model::FfnKind::DenseReLU2) {
          if (!ffn_in_ready) {
            kern::launch_m5_wide_res_read_rmsnorm(Rk.d_streams,
                                                  lw.ffn_wr.read_w[0], lw.ffn_wr.read_w[1], lw.ffn_wr.read_w[2],
                                                  lw.dense.ffn_norm, rms_eps, Rk.d_x_ffn, R, D, Rk.stream);
          }
          run_clamped_mlp(Rk, lw.dense.ffn_up, lw.dense.ffn_down, Rk.d_x_ffn, Rk.d_ar_buf, R, Rk.F_l, det);
          if (W > 1) {
            if (sync_id >= 256) {
              kern::launch_m5_bump_epoch(Rk.d_ll8_epoch, Rk.stream);
              sync_id = 0;
            }
            const int sid = sync_id++;
            kern::launch_m5_ll8_allreduce_wide_res_write(
                ll8_peers, r, W, ll8_is_host, Rk.d_ll8_epoch, sid, ll8_stride,
                Rk.d_ar_buf, Rk.d_streams,
                lw.ffn_wr.ret_w[0], lw.ffn_wr.ret_w[1], lw.ffn_wr.ret_w[2],
                lw.ffn_wr.write_w[0], lw.ffn_wr.write_w[1], lw.ffn_wr.write_w[2],
                R, D, Rk.stream, ll8_use_f16);
          } else {
            enqueue_wide_res_write_and_next(Rk, lw.ffn_wr, Rk.d_ar_buf, nullptr, l + 1, R);
            if (l + 1 < hp.n_layer) next_attn_ready = true;
            else final_ready = true;
          }
        } else if (fk == model::FfnKind::MoE) {
          if (!ffn_in_ready) {
            kern::launch_m5_wide_res_read_rmsnorm(Rk.d_streams,
                                                  lw.ffn_wr.read_w[0], lw.ffn_wr.read_w[1], lw.ffn_wr.read_w[2],
                                                  lw.moe.ffn_norm, rms_eps, Rk.d_x_ffn, R, D, Rk.stream);
          }
          enqueue_resident_moe_rank(r, R, l, false, true, sync_id);
          const float* u_sh = Rk.d_ar_buf + static_cast<size_t>(R) * D_lat;
          enqueue_wide_res_write_and_next(Rk, lw.ffn_wr, Rk.d_u_routed, u_sh, l + 1, R);
          if (l + 1 < hp.n_layer) next_attn_ready = true;
          else final_ready = true;
        }
      }

      if (!final_ready) {
        kern::launch_m5_wide_res_read_rmsnorm(Rk.d_streams,
                                              Rk.readout_w[0], Rk.readout_w[1], Rk.readout_w[2],
                                              Rk.output_norm, rms_eps, Rk.d_h_final, R, D, Rk.stream);
      }
      if (is_verify) {
        VX_CK(cudaMemcpyAsync(Rk.d_h_final_ver, Rk.d_h_final, static_cast<size_t>(R) * D * sizeof(float),
                              cudaMemcpyDeviceToDevice, Rk.stream));
      } else {
        kern::launch_m5_scatter_rows(Rk.d_h_final, Rk.d_slot_ids, Rk.d_slot_h_final, R, D, Rk.stream);
      }
    }

    // Vocab-sharded LM head + argmax (fused masked Q8_0 or FITQ 1.0 plain8 skips 95%+ HBM traffic!) + pinned D2H
    const uint32_t* mw = has_mask ? Rk.d_mask_words : nullptr;
    const int ms = has_mask ? mask_stride_words : 0;
    bool fused_lm_ok = false;
    if (can_use_fused_lm_argmax(R, want_logits)) {
      if (Rk.lm_head.fitq1_kind == 0 && Rk.lm_head.type == static_cast<uint32_t>(GgmlType::Q8_0)) {
        fused_lm_ok = kern::launch_m5_lm_head_q8_0_argmax(
            Rk.lm_head.ptr, Rk.d_h_final, R, Rk.V_l, Rk.v0, D, cfg.exact_mode, Rk.d_q8_x,
            Rk.d_lm_blk_val, Rk.d_lm_blk_idx, Rk.d_argmax_val, Rk.d_argmax_idx, Rk.stream, mw, ms);
      } else if (Rk.lm_head.fitq1_kind == 2 && Rk.lm_head.fitq1_rot_out == 1 && (D & 15) == 0) {
        prepare_fitq1_input(Rk, Rk.lm_head, Rk.d_h_final, R, false);
        fused_lm_ok = fitq1::launch_m5_fitq1_plain8_lm_argmax(
            static_cast<const uint8_t*>(Rk.lm_head.ptr), Rk.lm_head.fitq1_s_row,
            Rk.fitq1_act.x_i8, Rk.fitq1_act.x_scale, Rk.fitq1_act.x_sum, Rk.fitq1_act.x_rot_f32,
            R, Rk.V_l, Rk.v0, D, cfg.exact_mode,
            Rk.d_lm_blk_val, Rk.d_lm_blk_idx, Rk.d_argmax_val, Rk.d_argmax_idx, Rk.stream, mw, ms);
      }
    }
    if (!fused_lm_ok) {
      if (R > Rk.logits_rows_cap) {
        fail("mistral5: internal error: graph pass rows {} exceeds d_logits capacity {}", R, Rk.logits_rows_cap);
      }
      run_linear_mat(Rk, Rk.lm_head, Rk.d_h_final, Rk.d_logits, R, Rk.V_l, D, D, Rk.V_l, false, det);
      kern::launch_m5_argmax(Rk.d_logits, R, Rk.V_l, Rk.v0, Rk.d_argmax_val, Rk.d_argmax_idx, Rk.stream, mw, ms);
    }
    VX_CK(cudaMemcpyAsync(Rk.h_argmax_val, Rk.d_argmax_val, static_cast<size_t>(R) * sizeof(float),
                          cudaMemcpyDeviceToHost, Rk.stream));
    VX_CK(cudaMemcpyAsync(Rk.h_argmax_idx, Rk.d_argmax_idx, static_cast<size_t>(R) * sizeof(int32_t),
                          cudaMemcpyDeviceToHost, Rk.stream));
  }

  void run_fast_graph_pass(FastPassKind kind, const std::vector<int32_t>& tokens,
                           const std::vector<int32_t>& sids, const std::vector<int32_t>& pids,
                           const std::vector<int32_t>& ch_slots, const std::vector<int32_t>& ch_offs,
                           const std::vector<int32_t>& ch_lens, int max_kv_len, bool want_logits,
                           std::vector<int32_t>& argmax_out, std::vector<std::vector<float>>* logits_out,
                           int top_k = 0, const LogitShapeRow* shapes = nullptr,
                           std::vector<TopKRow>* topk_out = nullptr) {
    const int R = static_cast<int>(tokens.size());
    const int n_chains = static_cast<int>(ch_slots.size());
    const bool need_sparse = (max_kv_len > idx_topk);

    if (ll8_eager_pending) {
      for (int r = 0; r < W; ++r) {
        VX_CK(cudaSetDevice(ranks[static_cast<size_t>(r)].dev));
        VX_CK(cudaStreamSynchronize(ranks[static_cast<size_t>(r)].stream));
      }
      ll8_eager_pending = false;
    }

    bool any_mask = false, any_pen = false;
    if (!want_logits && shapes) prepare_gpu_shapes(shapes, R, 0, any_mask, any_pen);
    const int eff_topk = (!want_logits && top_k > 0 && topk_out != nullptr) ? std::min(top_k, kMaxGpuTopK) : 0;
    const bool need_epilogue = !want_logits && (eff_topk > 0 || any_pen);
    const bool graph_want_logits = want_logits || need_epilogue;
    const bool graph_has_mask = (!graph_want_logits && any_mask);

    const GraphKey key{static_cast<int>(kind), R, n_chains, need_sparse ? 1 : 0,
                       graph_want_logits ? 1 : 0, graph_has_mask ? 1 : 0};
    auto it = graph_cache.find(key);
    if (it == graph_cache.end()) {
      GraphEntry entry{};
      try {
        for (int r = 0; r < W; ++r) {
          RankCtx& Rk = ranks[static_cast<size_t>(r)];
          VX_CK(cudaSetDevice(Rk.dev));
          VX_CK(cudaStreamSynchronize(Rk.stream));
          VX_CK(cudaStreamBeginCapture(Rk.stream, cudaStreamCaptureModeThreadLocal));
          cudaGraph_t g = nullptr;
          try {
            enqueue_fast_pass_rank(r, kind, R, n_chains, need_sparse, graph_want_logits, graph_has_mask);
            VX_CK(cudaStreamEndCapture(Rk.stream, &g));
            VX_CK(cudaGraphInstantiate(&entry.exec[r], g, nullptr, nullptr, 0));
            VX_CK(cudaGraphDestroy(g));
            g = nullptr;
          } catch (...) {
            if (g) {
              cudaGraphDestroy(g);
            } else {
              cudaGraph_t tmp_g = nullptr;
              if (cudaStreamEndCapture(Rk.stream, &tmp_g) == cudaSuccess && tmp_g) {
                cudaGraphDestroy(tmp_g);
              }
              (void)cudaGetLastError();
            }
            throw;
          }
        }
      } catch (...) {
        for (int r = 0; r < W; ++r) {
          if (entry.exec[r]) {
            (void)cudaSetDevice(ranks[static_cast<size_t>(r)].dev);
            cudaGraphExecDestroy(entry.exec[r]);
            entry.exec[r] = nullptr;
          }
        }
        throw;
      }
      it = graph_cache.emplace(key, entry).first;
    }

    // 1. Async pinned H2D of tiny step metadata, embeddings, and (when masked) per-rank vocab bitmask slice
    gather_embeddings_to_gpus(tokens);
    int32_t* hm_sids = h_meta_pinned;
    int32_t* hm_pids = h_meta_pinned + kLl8MaxRows;
    int32_t* hm_csl = h_meta_pinned + 2 * kLl8MaxRows;
    int32_t* hm_cof = h_meta_pinned + 3 * kLl8MaxRows;
    int32_t* hm_cln = h_meta_pinned + 4 * kLl8MaxRows;
    std::memcpy(hm_sids, sids.data(), static_cast<size_t>(R) * sizeof(int32_t));
    std::memcpy(hm_pids, pids.data(), static_cast<size_t>(R) * sizeof(int32_t));
    if (n_chains > 0) {
      std::memcpy(hm_csl, ch_slots.data(), static_cast<size_t>(n_chains) * sizeof(int32_t));
      std::memcpy(hm_cof, ch_offs.data(), static_cast<size_t>(n_chains) * sizeof(int32_t));
      std::memcpy(hm_cln, ch_lens.data(), static_cast<size_t>(n_chains) * sizeof(int32_t));
    }
    for (int r = 0; r < W; ++r) {
      RankCtx& Rk = ranks[static_cast<size_t>(r)];
      VX_CK(cudaSetDevice(Rk.dev));
      VX_CK(cudaMemcpyAsync(Rk.d_slot_ids, hm_sids, static_cast<size_t>(R) * sizeof(int32_t),
                            cudaMemcpyHostToDevice, Rk.stream));
      VX_CK(cudaMemcpyAsync(Rk.d_pos_ids, hm_pids, static_cast<size_t>(R) * sizeof(int32_t),
                            cudaMemcpyHostToDevice, Rk.stream));
      if (n_chains > 0) {
        VX_CK(cudaMemcpyAsync(Rk.d_chain_slots, hm_csl, static_cast<size_t>(n_chains) * sizeof(int32_t),
                              cudaMemcpyHostToDevice, Rk.stream));
        VX_CK(cudaMemcpyAsync(Rk.d_chain_offs, hm_cof, static_cast<size_t>(n_chains) * sizeof(int32_t),
                              cudaMemcpyHostToDevice, Rk.stream));
        VX_CK(cudaMemcpyAsync(Rk.d_chain_lens, hm_cln, static_cast<size_t>(n_chains) * sizeof(int32_t),
                              cudaMemcpyHostToDevice, Rk.stream));
      }
      if (graph_has_mask) upload_rank_mask_slice(Rk, R);
    }

    // 2. Launch per-rank CUDA Graphs concurrently across all GPUs!
    const GraphEntry& entry = it->second;
    for (int r = 0; r < W; ++r) {
      RankCtx& Rk = ranks[static_cast<size_t>(r)];
      VX_CK(cudaSetDevice(Rk.dev));
      VX_CK(cudaGraphLaunch(entry.exec[r], Rk.stream));
    }

    // 3. Optional zero-copy GPU penalty + Top-K/argmax epilogue OR full logits D2H
    if (need_epilogue) {
      for (int r = 0; r < W; ++r) {
        RankCtx& Rk = ranks[static_cast<size_t>(r)];
        VX_CK(cudaSetDevice(Rk.dev));
        if (any_pen) {
          VX_CK(cudaMemcpyAsync(Rk.d_pen_desc, h_pen_pinned,
                                static_cast<size_t>(R) * sizeof(kern::M5PenaltyDesc),
                                cudaMemcpyHostToDevice, Rk.stream));
          kern::launch_m5_apply_logit_penalties(Rk.d_logits, R, Rk.V_l, Rk.v0, Rk.d_pen_desc, Rk.stream);
        }
        if (any_mask) upload_rank_mask_slice(Rk, R);
        const uint32_t* mw = any_mask ? Rk.d_mask_words : nullptr;
        const int ms = any_mask ? mask_stride_words : 0;
        if (eff_topk > 0) {
          kern::launch_m5_logits_topk(Rk.d_logits, R, Rk.V_l, Rk.v0, eff_topk, mw, ms,
                                      Rk.d_topk_vals, Rk.d_topk_ids, Rk.d_topk_cnt, Rk.stream);
          VX_CK(cudaMemcpyAsync(Rk.h_topk_vals, Rk.d_topk_vals,
                                static_cast<size_t>(R) * static_cast<size_t>(eff_topk) * sizeof(float),
                                cudaMemcpyDeviceToHost, Rk.stream));
          VX_CK(cudaMemcpyAsync(Rk.h_topk_ids, Rk.d_topk_ids,
                                static_cast<size_t>(R) * static_cast<size_t>(eff_topk) * sizeof(int32_t),
                                cudaMemcpyDeviceToHost, Rk.stream));
          VX_CK(cudaMemcpyAsync(Rk.h_topk_cnt, Rk.d_topk_cnt,
                                static_cast<size_t>(R) * sizeof(int32_t),
                                cudaMemcpyDeviceToHost, Rk.stream));
        } else {
          kern::launch_m5_argmax(Rk.d_logits, R, Rk.V_l, Rk.v0, Rk.d_argmax_val, Rk.d_argmax_idx, Rk.stream, mw, ms);
          VX_CK(cudaMemcpyAsync(Rk.h_argmax_val, Rk.d_argmax_val, static_cast<size_t>(R) * sizeof(float),
                                cudaMemcpyDeviceToHost, Rk.stream));
          VX_CK(cudaMemcpyAsync(Rk.h_argmax_idx, Rk.d_argmax_idx, static_cast<size_t>(R) * sizeof(int32_t),
                                cudaMemcpyDeviceToHost, Rk.stream));
        }
      }
    } else if (want_logits && logits_out) {
      logits_out->resize(static_cast<size_t>(R));
      for (int i = 0; i < R; ++i) (*logits_out)[static_cast<size_t>(i)].resize(static_cast<size_t>(V));
      for (int r = 0; r < W; ++r) {
        RankCtx& Rk = ranks[static_cast<size_t>(r)];
        VX_CK(cudaSetDevice(Rk.dev));
        for (int i = 0; i < R; ++i) {
          float* dst = (*logits_out)[static_cast<size_t>(i)].data() + Rk.v0;
          VX_CK(cudaMemcpyAsync(dst, Rk.d_logits + static_cast<size_t>(i) * Rk.V_l,
                                static_cast<size_t>(Rk.V_l) * sizeof(float), cudaMemcpyDeviceToHost, Rk.stream));
        }
      }
    }

    // 4. Synchronize all ranks & merge global Top-K / argmax
    for (int r = 0; r < W; ++r) {
      VX_CK(cudaSetDevice(ranks[static_cast<size_t>(r)].dev));
      VX_CK(cudaStreamSynchronize(ranks[static_cast<size_t>(r)].stream));
    }
    emb_inflight = false;
    st.expert_cells += static_cast<uint64_t>(R) * K_top *
                       static_cast<uint64_t>((kind == FastPassKind::MtpTrunk || kind == FastPassKind::MtpSelf) ? 1 : n_moe);

    argmax_out.assign(static_cast<size_t>(R), -1);
    if (eff_topk > 0) {
      topk_out->resize(static_cast<size_t>(R));
      merge_global_topk_rows(R, eff_topk, eff_topk, 0, *topk_out, argmax_out);
    } else {
      for (int i = 0; i < R; ++i) {
        float best_v = -std::numeric_limits<float>::infinity();
        int32_t best_id = V;
        for (int r = 0; r < W; ++r) {
          const float v = ranks[static_cast<size_t>(r)].h_argmax_val[i];
          const int32_t id = ranks[static_cast<size_t>(r)].h_argmax_idx[i];
          if (id >= 0 && (best_id >= V || v > best_v || (v == best_v && id < best_id))) {
            best_v = v;
            best_id = id;
          }
        }
        argmax_out[static_cast<size_t>(i)] = (best_id < V) ? best_id : -1;
      }
    }
  }

  // ---- Standard Batched Decode (1 token per slot, commits immediately) ----
  void decode_batch(const std::vector<StepRowIn>& rows, StepOut& out) {
    out.argmax.clear();
    out.logits.clear();
    out.topk.clear();
    if (rows.empty()) return;
    const auto t0 = std::chrono::steady_clock::now();
    const int R = static_cast<int>(rows.size());
    if (R > ranks[0].buf_rows) fail("mistral5: decode_batch rows {} exceeds buf_rows {}", R, ranks[0].buf_rows);
    std::vector<int32_t> tokens(static_cast<size_t>(R));
    std::vector<int32_t> sids(static_cast<size_t>(R));
    std::vector<int32_t> pids(static_cast<size_t>(R));
    std::vector<int32_t> offs(static_cast<size_t>(R));
    std::vector<int32_t> lens(static_cast<size_t>(R), 1);
    std::vector<LogitShapeRow> shapes(static_cast<size_t>(R));
    bool any_logits = false;
    bool any_shape = false;
    bool any_pen = false;
    int max_topk = 0;

    for (int i = 0; i < R; ++i) {
      const int sl = rows[static_cast<size_t>(i)].slot;
      if (sl < 0 || sl >= cfg.max_requests || !slots[static_cast<size_t>(sl)].active) {
        fail_request(sl, "mistral5: invalid slot {}", sl);
      }
      if (slots[static_cast<size_t>(sl)].pos >= cfg.max_context) {
        fail_request(sl, "mistral5: slot {} reached max_context {}", sl, cfg.max_context);
      }
      tokens[static_cast<size_t>(i)] = rows[static_cast<size_t>(i)].token;
      sids[static_cast<size_t>(i)] = sl;
      pids[static_cast<size_t>(i)] = slots[static_cast<size_t>(sl)].pos;
      offs[static_cast<size_t>(i)] = i;
      if (rows[static_cast<size_t>(i)].want_logits) {
        any_logits = true;
      } else {
        if (rows[static_cast<size_t>(i)].top_k > 0) max_topk = std::max(max_topk, rows[static_cast<size_t>(i)].top_k);
        if (rows[static_cast<size_t>(i)].shape.has_mask() || rows[static_cast<size_t>(i)].shape.has_penalties()) {
          any_shape = true;
          if (rows[static_cast<size_t>(i)].shape.has_penalties()) any_pen = true;
          shapes[static_cast<size_t>(i)] = rows[static_cast<size_t>(i)].shape;
        }
      }
    }
    const int eff_topk = any_logits ? 0 : std::min(max_topk, kMaxGpuTopK);
    const LogitShapeRow* shapes_ptr = (!any_logits && any_shape) ? shapes.data() : nullptr;

    auto finalize_decode_outputs = [&](std::vector<std::vector<float>>& all_lg) {
      if (any_logits) {
        out.logits.resize(static_cast<size_t>(R));
        if (max_topk > 0) out.topk.resize(static_cast<size_t>(R));
        for (int i = 0; i < R; ++i) {
          const size_t ui = static_cast<size_t>(i);
          if (rows[ui].want_logits) {
            out.logits[ui] = std::move(all_lg[ui]);
          } else if (rows[ui].top_k > 0 || shapes[ui].has_mask() || shapes[ui].has_penalties()) {
            apply_host_shape_and_topk_row(all_lg[ui].data(), V, shapes[ui], rows[ui].top_k,
                                          out.argmax[ui], rows[ui].top_k > 0 ? &out.topk[ui] : nullptr);
          }
        }
      } else if (eff_topk > 0) {
        for (int i = 0; i < R; ++i) {
          const size_t ui = static_cast<size_t>(i);
          const int req_k = std::min(rows[ui].top_k, kMaxGpuTopK);
          if (req_k <= 0) {
            out.topk[ui].vals.clear();
            out.topk[ui].ids.clear();
          } else if (static_cast<int>(out.topk[ui].ids.size()) > req_k) {
            out.topk[ui].ids.resize(static_cast<size_t>(req_k));
            out.topk[ui].vals.resize(static_cast<size_t>(req_k));
          }
        }
      }
    };

    // Keep MTP KV synchronized on non-speculative decode steps
    if (mtp_mf) {
      std::vector<int32_t> wt, ws, wp;
      for (int i = 0; i < R; ++i) {
        const int sl = sids[static_cast<size_t>(i)];
        if (slots[static_cast<size_t>(sl)].has_h_final && pids[static_cast<size_t>(i)] > 0) {
          wt.push_back(tokens[static_cast<size_t>(i)]);
          ws.push_back(sl);
          wp.push_back(pids[static_cast<size_t>(i)] - 1);
        }
      }
      if (!wt.empty()) {
        if (graphs_enabled && static_cast<int>(wt.size()) <= kLl8MaxRows) {
          mtp_warmup_kv_pairs_graph(FastPassKind::MtpWarmupSlot, wt, ws, wp);
        } else {
          for (size_t i = 0; i < wt.size(); ++i) {
            const int sl = ws[i];
            const float* h_prevs[kMaxWorld] = {};
            for (int r = 0; r < W; ++r) {
              h_prevs[r] = ranks[static_cast<size_t>(r)].d_slot_h_final + static_cast<size_t>(sl) * D;
            }
            mtp_warmup_kv_pairs({wt[i]}, {sl}, {wp[i]}, h_prevs);
          }
        }
      }
    }

    if (can_use_fast_graph(R, any_logits, eff_topk, !any_logits && any_pen)) {
      int max_kv_len = 1;
      for (int32_t p : pids) max_kv_len = std::max(max_kv_len, p + 1);
      std::vector<std::vector<float>> all_lg;
      run_fast_graph_pass(FastPassKind::Decode, tokens, sids, pids, sids, offs, lens, max_kv_len,
                          any_logits, out.argmax, any_logits ? &all_lg : nullptr,
                          eff_topk, shapes_ptr, eff_topk > 0 ? &out.topk : nullptr);
      for (int i = 0; i < R; ++i) {
        SlotMeta& sm = slots[static_cast<size_t>(sids[static_cast<size_t>(i)])];
        sm.pos += 1;
        sm.mtp_kv_pos = std::max(0, sm.pos - 1);
        sm.has_h_final = true;
      }
      finalize_decode_outputs(all_lg);
    } else {
      run_trunk_chunk(RunMode::Decode, tokens, sids, pids, sids, offs, lens, -1, 0);

      // Save h_final per slot and advance positions
      for (int r = 0; r < W; ++r) {
        RankCtx& Rk = ranks[static_cast<size_t>(r)];
        VX_CK(cudaSetDevice(Rk.dev));
        for (int i = 0; i < R; ++i) {
          VX_CK(cudaMemcpyAsync(Rk.d_slot_h_final + static_cast<size_t>(sids[static_cast<size_t>(i)]) * D,
                                Rk.d_h_final + static_cast<size_t>(i) * D,
                                static_cast<size_t>(D) * sizeof(float), cudaMemcpyDeviceToDevice, Rk.stream));
        }
      }
      for (int i = 0; i < R; ++i) {
        SlotMeta& sm = slots[static_cast<size_t>(sids[static_cast<size_t>(i)])];
        sm.pos += 1;
        sm.mtp_kv_pos = std::max(0, sm.pos - 1);
        sm.has_h_final = true;
      }

      const float* h_ptrs[kMaxWorld] = {};
      for (int r = 0; r < W; ++r) h_ptrs[r] = ranks[static_cast<size_t>(r)].d_h_final;
      std::vector<std::vector<float>> all_lg;
      run_lm_head(h_ptrs, R, any_logits, out.argmax, any_logits ? &all_lg : nullptr,
                  eff_topk, shapes_ptr, eff_topk > 0 ? &out.topk : nullptr);
      finalize_decode_outputs(all_lg);
    }

    st.decode_tokens += static_cast<uint64_t>(R);
    st.decode_windows += 1;
    st.decode_ms += ms_since(t0);
  }

  // ---- Native MTP Single-Stream Draft Step ----
  void mtp_draft_batch_impl(const std::vector<int>& req_slots, const std::vector<int32_t>& tokens,
                            bool use_trunk_h, bool want_logits, int top_k,
                            const LogitShapeRow* shapes,
                            std::vector<std::vector<float>>* logits_out,
                            std::vector<TopKRow>* topk_out,
                            std::vector<int32_t>& argmax_out) {
    if (!mtp_mf || req_slots.empty()) return;
    const int B = static_cast<int>(req_slots.size());
    std::vector<int32_t> sids(static_cast<size_t>(B));
    std::vector<int32_t> pids(static_cast<size_t>(B));
    int max_kv_len = 1;
    bool any_pen = false;
    for (int i = 0; i < B; ++i) {
      const int sl = req_slots[static_cast<size_t>(i)];
      SlotMeta& sm = slots[static_cast<size_t>(sl)];
      const int mp = use_trunk_h ? (sm.pos - 1) : sm.mtp_draft_pos;
      sm.mtp_draft_pos = mp + 1;
      if (use_trunk_h) sm.mtp_kv_pos = std::max(sm.mtp_kv_pos, sm.pos);
      sids[static_cast<size_t>(i)] = sl;
      pids[static_cast<size_t>(i)] = mp;
      max_kv_len = std::max(max_kv_len, mp + 1);
      if (!want_logits && shapes && shapes[i].has_penalties()) any_pen = true;
    }
    const int eff_topk = want_logits ? 0 : std::min(top_k, kMaxGpuTopK);

    if (can_use_fast_graph(B, want_logits, eff_topk, any_pen)) {
      const std::vector<int32_t> empty_v;
      run_fast_graph_pass(use_trunk_h ? FastPassKind::MtpTrunk : FastPassKind::MtpSelf,
                          tokens, sids, pids, empty_v, empty_v, empty_v, max_kv_len,
                          want_logits, argmax_out, want_logits ? logits_out : nullptr,
                          eff_topk, want_logits ? nullptr : shapes,
                          eff_topk > 0 ? topk_out : nullptr);
      return;
    }

    begin_ll8_pass();

    gather_embeddings_to_gpus(tokens);

    for (int r = 0; r < W; ++r) {
      RankCtx& Rk = ranks[static_cast<size_t>(r)];
      VX_CK(cudaSetDevice(Rk.dev));
      VX_CK(cudaMemcpyAsync(Rk.d_slot_ids, sids.data(), static_cast<size_t>(B) * sizeof(int32_t),
                            cudaMemcpyHostToDevice, Rk.stream));
      VX_CK(cudaMemcpyAsync(Rk.d_pos_ids, pids.data(), static_cast<size_t>(B) * sizeof(int32_t),
                            cudaMemcpyHostToDevice, Rk.stream));
      // Gather h_prev per slot into d_h_final scratch
      const float* h_pool = use_trunk_h ? Rk.d_slot_h_final : Rk.d_slot_h_mtp;
      for (int i = 0; i < B; ++i) {
        VX_CK(cudaMemcpyAsync(Rk.d_h_final + static_cast<size_t>(i) * D,
                              h_pool + static_cast<size_t>(sids[static_cast<size_t>(i)]) * D,
                              static_cast<size_t>(D) * sizeof(float), cudaMemcpyDeviceToDevice, Rk.stream));
      }
      kern::launch_m5_rmsnorm_concat2(Rk.d_emb, Rk.mtp.norm_e, Rk.d_h_final, Rk.mtp.norm_h,
                                      rms_eps, Rk.d_mtp_cat, B, D, Rk.stream);
      kern::launch_m5_linear(&Rk.cublas, Rk.mtp.proj.type, Rk.mtp.proj.ptr, Rk.d_mtp_cat, Rk.d_mtp_x,
                             B, D, 2 * D, 2 * D, D, false, cfg.exact_mode, det_mode(), Rk.d_q8_x, Rk.stream);
      kern::launch_m5_rmsnorm(Rk.d_mtp_x, Rk.mtp.mqa.attn_norm, rms_eps, Rk.d_x_mix, B, D, Rk.stream);
    }

    run_mqa_dsa(B, max_kv_len, false, -1, 0, 1, 0, true);

    for (int r = 0; r < W; ++r) {
      RankCtx& Rk = ranks[static_cast<size_t>(r)];
      VX_CK(cudaSetDevice(Rk.dev));
      kern::launch_m5_add2(Rk.d_mtp_res, Rk.d_mtp_x, Rk.d_ar_buf, nullptr, static_cast<int64_t>(B) * D, Rk.stream);
      kern::launch_m5_rmsnorm(Rk.d_mtp_res, Rk.mtp.moe.ffn_norm, rms_eps, Rk.d_x_ffn, B, D, Rk.stream);
      kern::launch_m5_rmsnorm(Rk.d_mtp_x, Rk.mtp.moe.sc_norm, rms_eps, Rk.d_x_sc, B, D, Rk.stream);
    }

    run_latent_moe(B, 0, true);

    for (int r = 0; r < W; ++r) {
      RankCtx& Rk = ranks[static_cast<size_t>(r)];
      VX_CK(cudaSetDevice(Rk.dev));
      const float* u_sh = Rk.d_ar_buf + static_cast<size_t>(B) * D_lat;
      kern::launch_m5_add2(Rk.d_mtp_x, Rk.d_mtp_res, Rk.d_u_routed, u_sh, static_cast<int64_t>(B) * D, Rk.stream);
      kern::launch_m5_rmsnorm(Rk.d_mtp_x, Rk.mtp.final_norm, rms_eps, Rk.d_h_final, B, D, Rk.stream);
      for (int i = 0; i < B; ++i) {
        VX_CK(cudaMemcpyAsync(Rk.d_slot_h_mtp + static_cast<size_t>(sids[static_cast<size_t>(i)]) * D,
                              Rk.d_h_final + static_cast<size_t>(i) * D,
                              static_cast<size_t>(D) * sizeof(float), cudaMemcpyDeviceToDevice, Rk.stream));
      }
    }

    const float* h_ptrs[kMaxWorld] = {};
    for (int r = 0; r < W; ++r) h_ptrs[r] = ranks[static_cast<size_t>(r)].d_h_final;
    run_lm_head(h_ptrs, B, want_logits, argmax_out, want_logits ? logits_out : nullptr,
                eff_topk, want_logits ? nullptr : shapes,
                eff_topk > 0 ? topk_out : nullptr);
  }

  void mtp_draft_batch(const std::vector<int>& req_slots, const std::vector<int32_t>& tokens,
                       bool use_trunk_h, bool want_logits,
                       std::vector<std::vector<float>>& logits_out,
                       std::vector<int32_t>& argmax_out) {
    mtp_draft_batch_impl(req_slots, tokens, use_trunk_h, want_logits, 0, nullptr,
                         want_logits ? &logits_out : nullptr, nullptr, argmax_out);
  }

  void mtp_draft_batch_shaped(const std::vector<int>& req_slots, const std::vector<int32_t>& tokens,
                              bool use_trunk_h, int top_k,
                              const std::vector<LogitShapeRow>& shapes,
                              std::vector<TopKRow>& topk_out,
                              std::vector<int32_t>& argmax_out) {
    const LogitShapeRow* sp = (shapes.size() == req_slots.size()) ? shapes.data() : nullptr;
    mtp_draft_batch_impl(req_slots, tokens, use_trunk_h, false, top_k, sp,
                         nullptr, top_k > 0 ? &topk_out : nullptr, argmax_out);
  }

  // ---- Batched Target Verification of Speculative Chains (Without Mutating Live GDP State!) ----
  void verify_chains(const std::vector<ChainVerifyIn>& chains, std::vector<ChainVerifyOut>& out) {
    out.clear();
    if (chains.empty()) return;
    if (!mtp_mf) fail("mistral5: verify_chains called without MTP drafter loaded");
    const auto t0 = std::chrono::steady_clock::now();

    const int n_ch = static_cast<int>(chains.size());
    if (n_ch > ranks[0].max_ver_chains) {
      fail("mistral5: verify_chains count {} exceeds max_ver_chains {}", n_ch, ranks[0].max_ver_chains);
    }

    std::vector<int32_t> tokens, sids, pids, ch_slots, ch_offs, ch_lens;
    std::vector<LogitShapeRow> all_shapes;
    bool any_logits = false;
    bool any_shape = false;
    bool any_pen = false;
    int max_topk = 0;
    for (int ci = 0; ci < n_ch; ++ci) {
      const auto& ch = chains[static_cast<size_t>(ci)];
      const int sl = ch.slot;
      const int cl = static_cast<int>(ch.tokens.size());
      if (cl < 1 || cl > kMaxVerifyChain) fail("mistral5: invalid verify chain len {}", cl);
      if (sl < 0 || sl >= cfg.max_requests || !slots[static_cast<size_t>(sl)].active) {
        fail_request(sl, "mistral5: invalid slot {}", sl);
      }
      if (slots[static_cast<size_t>(sl)].pos + cl > cfg.max_context) {
        fail_request(sl, "mistral5: verify chain exceeds max_context");
      }
      ch_slots.push_back(sl);
      ch_offs.push_back(static_cast<int32_t>(tokens.size()));
      ch_lens.push_back(cl);
      for (int t = 0; t < cl; ++t) {
        tokens.push_back(ch.tokens[static_cast<size_t>(t)]);
        sids.push_back(sl);
        pids.push_back(slots[static_cast<size_t>(sl)].pos + t);
        if (!ch.want_logits && static_cast<int>(ch.shapes.size()) == cl) {
          const auto& sh = ch.shapes[static_cast<size_t>(t)];
          if (sh.has_mask() || sh.has_penalties()) any_shape = true;
          if (sh.has_penalties()) any_pen = true;
          all_shapes.push_back(sh);
        } else {
          all_shapes.emplace_back();
        }
      }
      if (ch.want_logits) {
        any_logits = true;
      } else if (ch.top_k > 0) {
        max_topk = std::max(max_topk, ch.top_k);
      }
    }

    last_ver_slots = ch_slots;
    last_ver_offs = ch_offs;
    last_ver_lens = ch_lens;

    const int R = static_cast<int>(tokens.size());
    if (R > ranks[0].buf_rows) fail("mistral5: verify_chains rows {} exceeds buf_rows {}", R, ranks[0].buf_rows);
    const int eff_topk = any_logits ? 0 : std::min(max_topk, kMaxGpuTopK);
    const LogitShapeRow* shapes_ptr = (!any_logits && any_shape) ? all_shapes.data() : nullptr;

    std::vector<int32_t> all_am;
    std::vector<std::vector<float>> all_lg;
    std::vector<TopKRow> all_tk;
    if (can_use_fast_graph(R, any_logits, eff_topk, !any_logits && any_pen)) {
      int max_kv_len = 1;
      for (int32_t p : pids) max_kv_len = std::max(max_kv_len, p + 1);
      run_fast_graph_pass(FastPassKind::Verify, tokens, sids, pids, ch_slots, ch_offs, ch_lens,
                          max_kv_len, any_logits, all_am, any_logits ? &all_lg : nullptr,
                          eff_topk, shapes_ptr, eff_topk > 0 ? &all_tk : nullptr);
    } else {
      run_trunk_chunk(RunMode::Verify, tokens, sids, pids, ch_slots, ch_offs, ch_lens, -1, 0);

      // Save d_h_final -> d_h_final_ver for commit_chains
      for (int r = 0; r < W; ++r) {
        RankCtx& Rk = ranks[static_cast<size_t>(r)];
        VX_CK(cudaSetDevice(Rk.dev));
        VX_CK(cudaMemcpyAsync(Rk.d_h_final_ver, Rk.d_h_final, static_cast<size_t>(R) * D * sizeof(float),
                              cudaMemcpyDeviceToDevice, Rk.stream));
      }

      const float* h_ptrs[kMaxWorld] = {};
      for (int r = 0; r < W; ++r) h_ptrs[r] = ranks[static_cast<size_t>(r)].d_h_final;
      run_lm_head(h_ptrs, R, any_logits, all_am, any_logits ? &all_lg : nullptr,
                  eff_topk, shapes_ptr, eff_topk > 0 ? &all_tk : nullptr);
    }

    out.resize(static_cast<size_t>(n_ch));
    for (int ci = 0; ci < n_ch; ++ci) {
      const auto& ch = chains[static_cast<size_t>(ci)];
      const int off = ch_offs[static_cast<size_t>(ci)];
      const int cl = ch_lens[static_cast<size_t>(ci)];
      out[static_cast<size_t>(ci)].argmax.assign(all_am.begin() + off, all_am.begin() + off + cl);
      if (ch.want_logits) {
        out[static_cast<size_t>(ci)].logits.resize(static_cast<size_t>(cl));
        for (int t = 0; t < cl; ++t) {
          out[static_cast<size_t>(ci)].logits[static_cast<size_t>(t)] = std::move(all_lg[static_cast<size_t>(off + t)]);
        }
      } else if (any_logits) {
        const bool need_tk = (ch.top_k > 0);
        if (need_tk) out[static_cast<size_t>(ci)].topk.resize(static_cast<size_t>(cl));
        for (int t = 0; t < cl; ++t) {
          const size_t ri = static_cast<size_t>(off + t);
          if (need_tk || all_shapes[ri].has_mask() || all_shapes[ri].has_penalties()) {
            apply_host_shape_and_topk_row(all_lg[ri].data(), V, all_shapes[ri], ch.top_k,
                                          out[static_cast<size_t>(ci)].argmax[static_cast<size_t>(t)],
                                          need_tk ? &out[static_cast<size_t>(ci)].topk[static_cast<size_t>(t)] : nullptr);
          }
        }
      } else if (eff_topk > 0 && ch.top_k > 0) {
        const int req_k = std::min(ch.top_k, kMaxGpuTopK);
        out[static_cast<size_t>(ci)].topk.resize(static_cast<size_t>(cl));
        for (int t = 0; t < cl; ++t) {
          TopKRow tk = std::move(all_tk[static_cast<size_t>(off + t)]);
          if (static_cast<int>(tk.ids.size()) > req_k) {
            tk.ids.resize(static_cast<size_t>(req_k));
            tk.vals.resize(static_cast<size_t>(req_k));
          }
          out[static_cast<size_t>(ci)].topk[static_cast<size_t>(t)] = std::move(tk);
        }
      }
    }

    st.decode_windows += 1;
    st.mtp_windows += 1;
    st.decode_ms += ms_since(t0);
  }

  // ---- Exact GDP/Conv/KV/MTP Commit & Rollback ----
  void commit_chains(const std::vector<ChainCommitIn>& commits) {
    for (size_t ci = 0; ci < commits.size(); ++ci) {
      const auto& cm = commits[ci];
      const int sl = cm.slot;
      const int n_acc = cm.n_accept_total;
      const int step_idx = n_acc - 1;  // [0 .. cl-1]
      const int row_off = last_ver_offs[ci];
      SlotMeta& sm = slots[static_cast<size_t>(sl)];
      const int old_pos = sm.pos;

      // 0. If draft step 0 was skipped (e.g. lossless Grammar Jump), backfill MTP KV at old_pos - 1
      //    using the still-intact committed d_slot_h_final BEFORE overwriting it below!
      if (mtp_mf && old_pos > 0 && sm.mtp_kv_pos < old_pos && !cm.tokens.empty()) {
        if (graphs_enabled) {
          mtp_warmup_kv_pairs_graph(FastPassKind::MtpWarmupSlot, {cm.tokens[0]}, {sl}, {old_pos - 1});
        } else {
          const float* h_prevs[kMaxWorld] = {};
          for (int r = 0; r < W; ++r) {
            h_prevs[r] = ranks[static_cast<size_t>(r)].d_slot_h_final + static_cast<size_t>(sl) * D;
          }
          mtp_warmup_kv_pairs({cm.tokens[0]}, {sl}, {old_pos - 1}, h_prevs);
        }
      }

      // 1. Copy exact post-accept GDP S & conv state from verify buffer into live slot state!
      for (int r = 0; r < W; ++r) {
        RankCtx& Rk = ranks[static_cast<size_t>(r)];
        VX_CK(cudaSetDevice(Rk.dev));
        const size_t s_slot_elems = static_cast<size_t>(n_gdp) * Rk.H_l * 64 * 128;
        const size_t c_slot_elems = static_cast<size_t>(n_gdp) * 3 * Rk.H_l * 704;
        const size_t ver_idx = ci * kMaxVerifyChain + static_cast<size_t>(step_idx);
        VX_CK(cudaMemcpyAsync(Rk.d_gdp_S + static_cast<size_t>(sl) * s_slot_elems,
                              Rk.d_gdp_S_ver + ver_idx * s_slot_elems,
                              s_slot_elems * sizeof(float), cudaMemcpyDeviceToDevice, Rk.stream));
        VX_CK(cudaMemcpyAsync(Rk.d_gdp_conv + static_cast<size_t>(sl) * c_slot_elems,
                              Rk.d_gdp_conv_ver + ver_idx * c_slot_elems,
                              c_slot_elems * sizeof(float), cudaMemcpyDeviceToDevice, Rk.stream));
        VX_CK(cudaMemcpyAsync(Rk.d_slot_h_final + static_cast<size_t>(sl) * D,
                              Rk.d_h_final_ver + static_cast<size_t>(row_off + step_idx) * D,
                              static_cast<size_t>(D) * sizeof(float), cudaMemcpyDeviceToDevice, Rk.stream));
      }

      // 2. Refresh MTP KV positions [old_pos .. old_pos + n_acc - 2] using EXACT trunk h_final_ver[0..n_acc-2]!
      // (Position old_pos - 1 was already written either in draft step 0 or in step 0 above!)
      if (mtp_mf && n_acc > 1) {
        std::vector<int32_t> mt, ms, mp;
        for (int j = 1; j < n_acc; ++j) {
          mt.push_back(cm.tokens[static_cast<size_t>(j)]);
          ms.push_back(sl);
          mp.push_back(old_pos + j - 1);
        }
        if (graphs_enabled && row_off == 0 && static_cast<int>(mt.size()) <= kLl8MaxRows) {
          mtp_warmup_kv_pairs_graph(FastPassKind::MtpWarmupVer, mt, ms, mp);
        } else {
          const float* h_prevs[kMaxWorld] = {};
          for (int r = 0; r < W; ++r) {
            h_prevs[r] = ranks[static_cast<size_t>(r)].d_h_final_ver + static_cast<size_t>(row_off) * D;
          }
          mtp_warmup_kv_pairs(mt, ms, mp, h_prevs);
        }
      }

      sm.pos = old_pos + n_acc;
      sm.mtp_kv_pos = std::max(0, sm.pos - 1);
      sm.has_h_final = true;
      st.decode_tokens += static_cast<uint64_t>(n_acc);
      st.mtp_drafted += static_cast<uint64_t>(std::max<int>(0, static_cast<int>(cm.tokens.size()) - 1));
      st.mtp_accepted += static_cast<uint64_t>(std::max<int>(0, n_acc - 1));
    }
  }

  // ---- Host-RAM Slot Snapshots / Restore (Supports All 7 KvModes + Scales!) ----
  int64_t snapshot_slot(int slot) {
    if (slot < 0 || slot >= cfg.max_requests || !slots[static_cast<size_t>(slot)].active) return -1;
    const SlotMeta& sm = slots[static_cast<size_t>(slot)];
    HostSnapshot hs;
    hs.pos = sm.pos;
    hs.has_h_final = sm.has_h_final;
    hs.gdp_S.resize(static_cast<size_t>(W));
    hs.gdp_conv.resize(static_cast<size_t>(W));
    const size_t idx_eb = kv_is_f32 ? sizeof(float) : sizeof(__half);

    for (int r = 0; r < W; ++r) {
      RankCtx& Rk = ranks[static_cast<size_t>(r)];
      VX_CK(cudaSetDevice(Rk.dev));
      VX_CK(cudaStreamSynchronize(Rk.stream));
      const size_t sb = static_cast<size_t>(n_gdp) * Rk.H_l * 64 * 128 * sizeof(float);
      const size_t cb = static_cast<size_t>(n_gdp) * 3 * Rk.H_l * 704 * sizeof(float);
      hs.gdp_S[static_cast<size_t>(r)].resize(sb);
      hs.gdp_conv[static_cast<size_t>(r)].resize(cb);
      VX_CK(cudaMemcpy(hs.gdp_S[static_cast<size_t>(r)].data(),
                       Rk.d_gdp_S + static_cast<size_t>(slot) * n_gdp * Rk.H_l * 64 * 128, sb, cudaMemcpyDeviceToHost));
      VX_CK(cudaMemcpy(hs.gdp_conv[static_cast<size_t>(r)].data(),
                       Rk.d_gdp_conv + static_cast<size_t>(slot) * n_gdp * 3 * Rk.H_l * 704, cb, cudaMemcpyDeviceToHost));
    }
    // KV / Indexer / h_final are identical across ranks -> capture from rank 0
    {
      RankCtx& R0 = ranks[0];
      VX_CK(cudaSetDevice(R0.dev));
      hs.h_final.resize(static_cast<size_t>(D) * sizeof(float));
      VX_CK(cudaMemcpy(hs.h_final.data(), R0.d_slot_h_final + static_cast<size_t>(slot) * D,
                       hs.h_final.size(), cudaMemcpyDeviceToHost));
      if (sm.pos > 0) {
        const size_t row_elems = static_cast<size_t>(sm.pos) * 256ULL;
        const size_t per_l_k = kv_k_span_bytes(cfg.kv_mode, row_elems);
        const size_t per_l_v = kv_v_span_bytes(cfg.kv_mode, row_elems);
        const size_t per_l_ks = kv_k_scale_span_bytes(cfg.kv_mode, row_elems);
        const size_t per_l_vs = kv_v_scale_span_bytes(cfg.kv_mode, row_elems);
        const size_t per_l_ix = static_cast<size_t>(sm.pos) * 128ULL * idx_eb;
        hs.kv_k.resize(static_cast<size_t>(n_mqa) * per_l_k);
        hs.kv_v.resize(static_cast<size_t>(n_mqa) * per_l_v);
        if (per_l_ks > 0) hs.kv_k_scale.resize(static_cast<size_t>(n_mqa) * per_l_ks);
        if (per_l_vs > 0) hs.kv_v_scale.resize(static_cast<size_t>(n_mqa) * per_l_vs);
        hs.idx_k.resize(static_cast<size_t>(n_mqa) * per_l_ix);
        for (int ql = 0; ql < n_mqa; ++ql) {
          const size_t base_elems = (static_cast<size_t>(slot) * n_mqa + ql) * cfg.max_context * 256ULL;
          const size_t off_k = kv_k_span_bytes(cfg.kv_mode, base_elems);
          const size_t off_v = kv_v_span_bytes(cfg.kv_mode, base_elems);
          const size_t off_ix = (static_cast<size_t>(slot) * n_mqa + ql) * cfg.max_context * 128ULL * idx_eb;
          VX_CK(cudaMemcpy(hs.kv_k.data() + static_cast<size_t>(ql) * per_l_k,
                           static_cast<const uint8_t*>(R0.d_kv_k) + off_k, per_l_k, cudaMemcpyDeviceToHost));
          VX_CK(cudaMemcpy(hs.kv_v.data() + static_cast<size_t>(ql) * per_l_v,
                           static_cast<const uint8_t*>(R0.d_kv_v) + off_v, per_l_v, cudaMemcpyDeviceToHost));
          if (per_l_ks > 0 && R0.d_kv_k_scale) {
            const size_t off_ks = kv_k_scale_span_bytes(cfg.kv_mode, base_elems);
            VX_CK(cudaMemcpy(hs.kv_k_scale.data() + static_cast<size_t>(ql) * per_l_ks,
                             static_cast<const uint8_t*>(R0.d_kv_k_scale) + off_ks, per_l_ks, cudaMemcpyDeviceToHost));
          }
          if (per_l_vs > 0 && R0.d_kv_v_scale) {
            const size_t off_vs = kv_v_scale_span_bytes(cfg.kv_mode, base_elems);
            VX_CK(cudaMemcpy(hs.kv_v_scale.data() + static_cast<size_t>(ql) * per_l_vs,
                             static_cast<const uint8_t*>(R0.d_kv_v_scale) + off_vs, per_l_vs, cudaMemcpyDeviceToHost));
          }
          VX_CK(cudaMemcpy(hs.idx_k.data() + static_cast<size_t>(ql) * per_l_ix,
                           static_cast<const uint8_t*>(R0.d_idx_k) + off_ix, per_l_ix, cudaMemcpyDeviceToHost));
        }
        if (mtp_mf && sm.pos > 1) {
          const size_t mtp_elems = static_cast<size_t>(sm.pos - 1) * 256ULL;
          const size_t mk = kv_k_span_bytes(cfg.kv_mode, mtp_elems);
          const size_t mv = kv_v_span_bytes(cfg.kv_mode, mtp_elems);
          const size_t mks = kv_k_scale_span_bytes(cfg.kv_mode, mtp_elems);
          const size_t mvs = kv_v_scale_span_bytes(cfg.kv_mode, mtp_elems);
          const size_t mix = static_cast<size_t>(sm.pos - 1) * 128ULL * idx_eb;
          hs.mtp_kv_k.resize(mk);
          hs.mtp_kv_v.resize(mv);
          if (mks > 0) hs.mtp_kv_k_scale.resize(mks);
          if (mvs > 0) hs.mtp_kv_v_scale.resize(mvs);
          hs.mtp_idx_k.resize(mix);
          const size_t mbase = static_cast<size_t>(slot) * cfg.max_context * 256ULL;
          const size_t oix = static_cast<size_t>(slot) * cfg.max_context * 128ULL * idx_eb;
          VX_CK(cudaMemcpy(hs.mtp_kv_k.data(), static_cast<const uint8_t*>(R0.d_mtp_kv_k) + kv_k_span_bytes(cfg.kv_mode, mbase),
                           mk, cudaMemcpyDeviceToHost));
          VX_CK(cudaMemcpy(hs.mtp_kv_v.data(), static_cast<const uint8_t*>(R0.d_mtp_kv_v) + kv_v_span_bytes(cfg.kv_mode, mbase),
                           mv, cudaMemcpyDeviceToHost));
          if (mks > 0 && R0.d_mtp_kv_k_scale) {
            VX_CK(cudaMemcpy(hs.mtp_kv_k_scale.data(),
                             static_cast<const uint8_t*>(R0.d_mtp_kv_k_scale) + kv_k_scale_span_bytes(cfg.kv_mode, mbase),
                             mks, cudaMemcpyDeviceToHost));
          }
          if (mvs > 0 && R0.d_mtp_kv_v_scale) {
            VX_CK(cudaMemcpy(hs.mtp_kv_v_scale.data(),
                             static_cast<const uint8_t*>(R0.d_mtp_kv_v_scale) + kv_v_scale_span_bytes(cfg.kv_mode, mbase),
                             mvs, cudaMemcpyDeviceToHost));
          }
          VX_CK(cudaMemcpy(hs.mtp_idx_k.data(), static_cast<const uint8_t*>(R0.d_mtp_idx_k) + oix, mix, cudaMemcpyDeviceToHost));
        }
      }
    }
    const int64_t id = next_snap_id++;
    snaps.emplace(id, std::move(hs));
    return id;
  }

  bool restore_slot(int64_t snap_id, int slot) {
    auto it = snaps.find(snap_id);
    if (it == snaps.end() || slot < 0 || slot >= cfg.max_requests || !slots[static_cast<size_t>(slot)].active) {
      return false;
    }
    const HostSnapshot& hs = it->second;
    const size_t idx_eb = kv_is_f32 ? sizeof(float) : sizeof(__half);
    for (int r = 0; r < W; ++r) {
      RankCtx& Rk = ranks[static_cast<size_t>(r)];
      VX_CK(cudaSetDevice(Rk.dev));
      VX_CK(cudaMemcpyAsync(Rk.d_gdp_S + static_cast<size_t>(slot) * n_gdp * Rk.H_l * 64 * 128,
                            hs.gdp_S[static_cast<size_t>(r)].data(), hs.gdp_S[static_cast<size_t>(r)].size(),
                            cudaMemcpyHostToDevice, Rk.stream));
      VX_CK(cudaMemcpyAsync(Rk.d_gdp_conv + static_cast<size_t>(slot) * n_gdp * 3 * Rk.H_l * 704,
                            hs.gdp_conv[static_cast<size_t>(r)].data(), hs.gdp_conv[static_cast<size_t>(r)].size(),
                            cudaMemcpyHostToDevice, Rk.stream));
      VX_CK(cudaMemcpyAsync(Rk.d_slot_h_final + static_cast<size_t>(slot) * D,
                            hs.h_final.data(), hs.h_final.size(), cudaMemcpyHostToDevice, Rk.stream));
      if (hs.pos > 0) {
        const size_t row_elems = static_cast<size_t>(hs.pos) * 256ULL;
        const size_t per_l_k = kv_k_span_bytes(cfg.kv_mode, row_elems);
        const size_t per_l_v = kv_v_span_bytes(cfg.kv_mode, row_elems);
        const size_t per_l_ks = kv_k_scale_span_bytes(cfg.kv_mode, row_elems);
        const size_t per_l_vs = kv_v_scale_span_bytes(cfg.kv_mode, row_elems);
        const size_t per_l_ix = static_cast<size_t>(hs.pos) * 128ULL * idx_eb;
        for (int ql = 0; ql < n_mqa; ++ql) {
          const size_t base_elems = (static_cast<size_t>(slot) * n_mqa + ql) * cfg.max_context * 256ULL;
          const size_t off_k = kv_k_span_bytes(cfg.kv_mode, base_elems);
          const size_t off_v = kv_v_span_bytes(cfg.kv_mode, base_elems);
          const size_t off_ix = (static_cast<size_t>(slot) * n_mqa + ql) * cfg.max_context * 128ULL * idx_eb;
          VX_CK(cudaMemcpyAsync(static_cast<uint8_t*>(Rk.d_kv_k) + off_k,
                                hs.kv_k.data() + static_cast<size_t>(ql) * per_l_k, per_l_k,
                                cudaMemcpyHostToDevice, Rk.stream));
          VX_CK(cudaMemcpyAsync(static_cast<uint8_t*>(Rk.d_kv_v) + off_v,
                                hs.kv_v.data() + static_cast<size_t>(ql) * per_l_v, per_l_v,
                                cudaMemcpyHostToDevice, Rk.stream));
          if (per_l_ks > 0 && Rk.d_kv_k_scale && !hs.kv_k_scale.empty()) {
            const size_t off_ks = kv_k_scale_span_bytes(cfg.kv_mode, base_elems);
            VX_CK(cudaMemcpyAsync(static_cast<uint8_t*>(Rk.d_kv_k_scale) + off_ks,
                                  hs.kv_k_scale.data() + static_cast<size_t>(ql) * per_l_ks, per_l_ks,
                                  cudaMemcpyHostToDevice, Rk.stream));
          }
          if (per_l_vs > 0 && Rk.d_kv_v_scale && !hs.kv_v_scale.empty()) {
            const size_t off_vs = kv_v_scale_span_bytes(cfg.kv_mode, base_elems);
            VX_CK(cudaMemcpyAsync(static_cast<uint8_t*>(Rk.d_kv_v_scale) + off_vs,
                                  hs.kv_v_scale.data() + static_cast<size_t>(ql) * per_l_vs, per_l_vs,
                                  cudaMemcpyHostToDevice, Rk.stream));
          }
          VX_CK(cudaMemcpyAsync(static_cast<uint8_t*>(Rk.d_idx_k) + off_ix,
                                hs.idx_k.data() + static_cast<size_t>(ql) * per_l_ix, per_l_ix,
                                cudaMemcpyHostToDevice, Rk.stream));
        }
        if (mtp_mf && !hs.mtp_kv_k.empty()) {
          const size_t mbase = static_cast<size_t>(slot) * cfg.max_context * 256ULL;
          const size_t oix = static_cast<size_t>(slot) * cfg.max_context * 128ULL * idx_eb;
          VX_CK(cudaMemcpyAsync(static_cast<uint8_t*>(Rk.d_mtp_kv_k) + kv_k_span_bytes(cfg.kv_mode, mbase),
                                hs.mtp_kv_k.data(), hs.mtp_kv_k.size(), cudaMemcpyHostToDevice, Rk.stream));
          VX_CK(cudaMemcpyAsync(static_cast<uint8_t*>(Rk.d_mtp_kv_v) + kv_v_span_bytes(cfg.kv_mode, mbase),
                                hs.mtp_kv_v.data(), hs.mtp_kv_v.size(), cudaMemcpyHostToDevice, Rk.stream));
          if (Rk.d_mtp_kv_k_scale && !hs.mtp_kv_k_scale.empty()) {
            VX_CK(cudaMemcpyAsync(static_cast<uint8_t*>(Rk.d_mtp_kv_k_scale) + kv_k_scale_span_bytes(cfg.kv_mode, mbase),
                                  hs.mtp_kv_k_scale.data(), hs.mtp_kv_k_scale.size(), cudaMemcpyHostToDevice, Rk.stream));
          }
          if (Rk.d_mtp_kv_v_scale && !hs.mtp_kv_v_scale.empty()) {
            VX_CK(cudaMemcpyAsync(static_cast<uint8_t*>(Rk.d_mtp_kv_v_scale) + kv_v_scale_span_bytes(cfg.kv_mode, mbase),
                                  hs.mtp_kv_v_scale.data(), hs.mtp_kv_v_scale.size(), cudaMemcpyHostToDevice, Rk.stream));
          }
          VX_CK(cudaMemcpyAsync(static_cast<uint8_t*>(Rk.d_mtp_idx_k) + oix, hs.mtp_idx_k.data(), hs.mtp_idx_k.size(),
                                cudaMemcpyHostToDevice, Rk.stream));
        }
      }
    }
    slots[static_cast<size_t>(slot)].pos = hs.pos;
    slots[static_cast<size_t>(slot)].mtp_kv_pos = std::max(0, hs.pos - 1);
    slots[static_cast<size_t>(slot)].has_h_final = hs.has_h_final;
    return true;
  }

  int run_kcheck() {
    auto count_bit_diffs = [](const std::vector<float>& a, const std::vector<float>& b, double& max_abs) -> size_t {
      max_abs = 0.0;
      const size_t n = std::min(a.size(), b.size());
      size_t diffs = (a.size() == b.size()) ? 0 : std::max(a.size(), b.size()) - n;
      for (size_t i = 0; i < n; ++i) {
        uint32_t ua = 0, ub = 0;
        std::memcpy(&ua, &a[i], sizeof(uint32_t));
        std::memcpy(&ub, &b[i], sizeof(uint32_t));
        if (ua != ub) ++diffs;
        max_abs = std::max(max_abs, std::fabs(static_cast<double>(a[i]) - static_cast<double>(b[i])));
      }
      return diffs;
    };

    // 1. End-to-end smoke & consistency check: compare 4-token chunk prefill vs 4 single-token decodes!
    const std::vector<int32_t> toks = {1, 22177, 1309, 1032};
    const int s_dec = open_slot();
    const int s_pf = open_slot();
    if (s_dec < 0 || s_pf < 0) fail("mistral5 kcheck: need at least 2 slots");

    std::vector<float> lg_dec, lg_pf;
    int32_t am_dec = -1, am_pf = -1;
    for (size_t i = 0; i < toks.size(); ++i) {
      StepOut so;
      decode_batch({{s_dec, toks[i], i + 1 == toks.size()}}, so);
      am_dec = so.argmax[0];
      if (i + 1 == toks.size()) lg_dec = std::move(so.logits[0]);
    }
    prefill(s_pf, toks, true, &lg_pf, &am_pf, false, nullptr);

    double max_diff = 0.0;
    const size_t bit_diffs_4 = count_bit_diffs(lg_dec, lg_pf, max_diff);
    double m_dec = -1e30, m_pf = -1e30;
    for (size_t i = 0; i < lg_dec.size(); ++i) {
      m_dec = std::max(m_dec, static_cast<double>(lg_dec[i]));
      m_pf = std::max(m_pf, static_cast<double>(lg_pf[i]));
    }
    double z_dec = 0.0, z_pf = 0.0;
    for (size_t i = 0; i < lg_dec.size(); ++i) {
      z_dec += std::exp(static_cast<double>(lg_dec[i]) - m_dec);
      z_pf += std::exp(static_cast<double>(lg_pf[i]) - m_pf);
    }
    const double lzd = std::log(z_dec) + m_dec;
    const double lzp = std::log(z_pf) + m_pf;
    double kl = 0.0;
    for (size_t i = 0; i < lg_dec.size(); ++i) {
      const double lp = static_cast<double>(lg_dec[i]) - lzd;
      const double lq = static_cast<double>(lg_pf[i]) - lzp;
      const double p = std::exp(lp);
      if (p > 1e-12) kl += p * (lp - lq);
    }
    std::printf("mistral5 kcheck: 4-tok decode vs prefill: argmax_dec=%d argmax_pf=%d bit_diffs=%zu max_abs_diff=%.4e kl=%.4e\n",
                am_dec, am_pf, bit_diffs_4, max_diff, kl);
    close_slot(s_dec);
    close_slot(s_pf);

    bool ok = (am_dec == am_pf) &&
              (det_mode() ? (bit_diffs_4 == 0) : (max_diff < 1e-2 && kl < 1e-4));

    // 2. Reproducible/Exact batch-size invariance gates (P1-09):
    //    (a) 65-row vs 69-row identical prefix prefill row[64] bitwise invariance (crosses 64-row MoE chunk & KS/R_BLK boundaries)
    //    (b) Single-request (R=1) vs multi-request (R=2..3, mixed positions) batched decode bitwise invariance
    if (det_mode()) {
      if (cfg.max_context >= 69) {
        const int32_t tok_mod = std::max(2, std::min(V - 1, 32000));
        std::vector<int32_t> toks69(69);
        toks69[0] = 1;
        for (int i = 1; i < 69; ++i) toks69[static_cast<size_t>(i)] = 1 + ((i * 997 + 13) % tok_mod);
        std::vector<int32_t> toks65(toks69.begin(), toks69.begin() + 65);

        const int s65 = open_slot();
        const int s69 = open_slot();
        if (s65 < 0 || s69 < 0) fail("mistral5 kcheck: need at least 2 slots for 65-vs-69 invariance check");
        std::vector<float> lg65;
        int32_t am65 = -1;
        prefill(s65, toks65, true, &lg65, &am65, false, nullptr);
        std::vector<std::vector<float>> all69;
        prefill(s69, toks69, false, nullptr, nullptr, true, &all69);
        double max_d65 = 0.0;
        const size_t diff_65_69 =
            (all69.size() > 64) ? count_bit_diffs(lg65, all69[64], max_d65) : static_cast<size_t>(V);
        std::printf("mistral5 kcheck: reproducible 65-vs-69 prefix row[64]: bit_diffs=%zu max_abs_diff=%.4e\n",
                    diff_65_69, max_d65);
        close_slot(s65);
        close_slot(s69);
        if (diff_65_69 != 0) ok = false;
      }

      const int multi_r = std::min(3, cfg.max_requests);
      if (multi_r >= 2 && cfg.max_context >= 16) {
        std::vector<int> mslots;
        mslots.reserve(static_cast<size_t>(multi_r));
        for (int m = 0; m < multi_r; ++m) {
          const int sl = open_slot();
          if (sl < 0) fail("mistral5 kcheck: failed to open slot for multi-request invariance check");
          mslots.push_back(sl);
        }
        // Offset sibling slots to distinct positions before concurrent batched decode with toks[0..3]
        prefill(mslots[1], {1, 500, 1200, 2345}, false, nullptr, nullptr, false, nullptr);
        if (multi_r >= 3) {
          prefill(mslots[2], {1, 888, 999, 1001, 2002, 3003}, false, nullptr, nullptr, false, nullptr);
        }
        std::vector<float> lg_multi;
        int32_t am_multi = -1;
        for (size_t i = 0; i < toks.size(); ++i) {
          std::vector<StepRowIn> batch;
          batch.push_back({mslots[0], toks[i], i + 1 == toks.size()});
          batch.push_back({mslots[1], static_cast<int32_t>(300 + i), false});
          if (multi_r >= 3) batch.push_back({mslots[2], static_cast<int32_t>(700 + i), false});
          StepOut so;
          decode_batch(batch, so);
          am_multi = so.argmax[0];
          if (i + 1 == toks.size()) lg_multi = std::move(so.logits[0]);
        }
        double max_dm = 0.0;
        const size_t diff_multi = count_bit_diffs(lg_dec, lg_multi, max_dm);
        std::printf("mistral5 kcheck: reproducible R=1 vs R=%d mixed-pos decode: argmax=%d bit_diffs=%zu max_abs_diff=%.4e\n",
                    multi_r, am_multi, diff_multi, max_dm);
        for (int sl : mslots) close_slot(sl);
        if (diff_multi != 0 || am_multi != am_dec) ok = false;
      }
    }
    return ok ? 0 : 2;
  }
};

// ---- Mistral5Engine Pimpl forwarding ----

Mistral5Engine::Mistral5Engine(const gguf::ModelFiles& mf, const model::ModelBinding& mb, const Mistral5Config& cfg)
    : impl_(std::make_unique<Impl>(mf, mb, cfg)) {
  impl_->init();
}

Mistral5Engine::~Mistral5Engine() = default;

const EngineInfo& Mistral5Engine::info() const { return impl_->info; }
EngineStats Mistral5Engine::stats() const { return impl_->st; }
void Mistral5Engine::reset_stats() {
  const double ls = impl_->st.load_s;
  impl_->st = {};
  impl_->st.load_s = ls;
}

int Mistral5Engine::open_slot() { return impl_->open_slot(); }
void Mistral5Engine::close_slot(int slot) { impl_->close_slot(slot); }
int Mistral5Engine::position(int slot) const {
  if (slot < 0 || slot >= impl_->cfg.max_requests) return 0;
  return impl_->slots[static_cast<size_t>(slot)].pos;
}

void Mistral5Engine::prefill(int slot, const std::vector<int32_t>& tokens, bool want_last_logits,
                             std::vector<float>* logits_out, int32_t* argmax_out,
                             bool want_all_logits, std::vector<std::vector<float>>* all_logits_out) {
  impl_->prefill(slot, tokens, want_last_logits, logits_out, argmax_out, want_all_logits, all_logits_out);
}

void Mistral5Engine::decode_batch(const std::vector<StepRowIn>& rows, StepOut& out) {
  impl_->decode_batch(rows, out);
}

bool Mistral5Engine::can_draft(int slot) const {
  if (!impl_->mtp_mf || impl_->info.mtp_depth <= 0) return false;
  if (slot < 0 || slot >= impl_->cfg.max_requests) return false;
  const auto& sm = impl_->slots[static_cast<size_t>(slot)];
  return sm.active && sm.has_h_final && sm.pos > 0;
}

int Mistral5Engine::max_verify_chains() const {
  return impl_->ranks.empty() ? 0 : impl_->ranks[0].max_ver_chains;
}

void Mistral5Engine::mtp_draft_batch(const std::vector<int>& slots, const std::vector<int32_t>& tokens,
                                     bool use_trunk_h, bool want_logits,
                                     std::vector<std::vector<float>>& logits_out,
                                     std::vector<int32_t>& argmax_out) {
  impl_->mtp_draft_batch(slots, tokens, use_trunk_h, want_logits, logits_out, argmax_out);
}

void Mistral5Engine::mtp_draft_batch_shaped(const std::vector<int>& slots, const std::vector<int32_t>& tokens,
                                            bool use_trunk_h, int top_k,
                                            const std::vector<LogitShapeRow>& shapes,
                                            std::vector<TopKRow>& topk_out,
                                            std::vector<int32_t>& argmax_out) {
  impl_->mtp_draft_batch_shaped(slots, tokens, use_trunk_h, top_k, shapes, topk_out, argmax_out);
}

void Mistral5Engine::verify_chains(const std::vector<ChainVerifyIn>& chains, std::vector<ChainVerifyOut>& out) {
  impl_->verify_chains(chains, out);
}

void Mistral5Engine::commit_chains(const std::vector<ChainCommitIn>& commits) {
  impl_->commit_chains(commits);
}

int64_t Mistral5Engine::snapshot_slot(int slot) { return impl_->snapshot_slot(slot); }
bool Mistral5Engine::restore_slot(int64_t snap_id, int slot) { return impl_->restore_slot(snap_id, slot); }
void Mistral5Engine::drop_snapshot(int64_t snap_id) { impl_->snaps.erase(snap_id); }
int Mistral5Engine::snapshot_position(int64_t snap_id) const {
  auto it = impl_->snaps.find(snap_id);
  return it == impl_->snaps.end() ? -1 : it->second.pos;
}
int Mistral5Engine::run_kcheck() { return impl_->run_kcheck(); }

int run_synthetic_kcheck(int dev) {
  int f = kern::run_synthetic_kcheck(dev);
  f += fitq1::run_fitq1_synthetic_kcheck(dev);
  return f;
}

}  // namespace vx::mistral5
