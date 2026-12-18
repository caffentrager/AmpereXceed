#include "nemochonk/nemochonk_ref.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <fstream>
#include <limits>
#include <numeric>
#include <string>
#include <thread>
#include <utility>

#include "core/error.h"
#include "core/ggml_types.h"
#include "quant/dequant.h"
#include "quant/nvfp4.h"

namespace vx::nemochonk {
namespace {

inline float silu_f32(float x) {
  return x / (1.0f + std::exp(-x));
}

inline float sigmoid_f32(float x) {
  return 1.0f / (1.0f + std::exp(-x));
}

inline float softplus_f32(float x) {
  // Matches ggml_softplus: log1p(exp(x)) with linear tail for stability
  if (x > 20.0f) return x;
  if (x < -20.0f) return std::exp(x);
  return std::log1p(std::exp(x));
}

inline float clamp_relu_sqr(float x, float limit) {
  if (x <= 0.0f) return 0.0f;
  if (limit > 0.0f) {
    x = limit * std::tanh(x / limit);
  }
  return x * x;
}

inline float l2_norm_vec(const float* x, size_t n) {
  double s = 0.0;
  for (size_t i = 0; i < n; ++i) s += static_cast<double>(x[i]) * x[i];
  return static_cast<float>(std::sqrt(s));
}

inline void rms_norm_vec(const float* x, const float* w, float* y, int n, float eps) {
  double ss = 0.0;
  for (int i = 0; i < n; ++i) ss += static_cast<double>(x[i]) * x[i];
  const float inv = 1.0f / std::sqrt(static_cast<float>(ss / static_cast<double>(n)) + eps);
  if (w) {
    for (int i = 0; i < n; ++i) y[i] = x[i] * inv * w[i];
  } else {
    for (int i = 0; i < n; ++i) y[i] = x[i] * inv;
  }
}

inline void layer_norm_vec(const float* x, const float* w, const float* b, float* y, int n, float eps) {
  double mean = 0.0;
  for (int i = 0; i < n; ++i) mean += static_cast<double>(x[i]);
  mean /= static_cast<double>(n);
  double var = 0.0;
  for (int i = 0; i < n; ++i) {
    const double d = static_cast<double>(x[i]) - mean;
    var += d * d;
  }
  const float inv = 1.0f / std::sqrt(static_cast<float>(var / static_cast<double>(n)) + eps);
  for (int i = 0; i < n; ++i) {
    float v = (x[i] - static_cast<float>(mean)) * inv;
    if (w) v *= w[i];
    if (b) v += b[i];
    y[i] = v;
  }
}

inline void gdn_l2_norm(float* x, int n, float eps) {
  // Matches llama.cpp build_gdn_l2_norm: ggml_scale(ggml_rms_norm(x, eps/n), 1/sqrt(n))
  // = x / sqrt(sum(x^2) + eps)
  double ss = 0.0;
  for (int i = 0; i < n; ++i) ss += static_cast<double>(x[i]) * x[i];
  const float inv = 1.0f / std::sqrt(static_cast<float>(ss) + eps);
  for (int i = 0; i < n; ++i) x[i] *= inv;
}

struct TensorView {
  const uint8_t* data = nullptr;
  uint32_t type = 0;
  int64_t ne0 = 0;
  int64_t ne1 = 0;
  int64_t ne2 = 0;
  size_t row_bytes = 0;
  size_t slice_bytes = 0;
};

TensorView bind_tensor_req(const gguf::ModelFiles& mf, const std::string& name) {
  const gguf::TensorInfo* ti = mf.tensor(name);
  if (!ti) fail("nemochonk ref: missing required tensor '{}'", name);
  if (!quant::dequant_supported(ti->type)) {
    fail("nemochonk ref: unsupported tensor type {} ({}) on '{}'",
         ti->type, ggml_type_name(ti->type), name);
  }
  TensorView tv;
  tv.data = mf.tensor_data(*ti);
  tv.type = ti->type;
  tv.ne0 = ti->shape.size() >= 1 ? static_cast<int64_t>(ti->shape[0]) : 1;
  tv.ne1 = ti->shape.size() >= 2 ? static_cast<int64_t>(ti->shape[1]) : 1;
  tv.ne2 = ti->shape.size() >= 3 ? static_cast<int64_t>(ti->shape[2]) : 1;
  const auto rb_opt = ggml_tensor_bytes(ti->type, static_cast<uint64_t>(tv.ne0));
  if (!rb_opt) fail("nemochonk ref: cannot compute row bytes for '{}' (type {}, ne0={})", name, ti->type, tv.ne0);
  tv.row_bytes = static_cast<size_t>(*rb_opt);
  tv.slice_bytes = tv.row_bytes * static_cast<size_t>(tv.ne1);
  return tv;
}

std::vector<float> load_f32_tensor(const gguf::ModelFiles& mf, const std::string& name) {
  const TensorView tv = bind_tensor_req(mf, name);
  const int64_t total = tv.ne0 * tv.ne1 * tv.ne2;
  std::vector<float> out(static_cast<size_t>(total));
  const int64_t nrows = tv.ne1 * tv.ne2;
  for (int64_t r = 0; r < nrows; ++r) {
    quant::dequant_row(tv.type, tv.data + static_cast<size_t>(r) * tv.row_bytes,
                       out.data() + static_cast<size_t>(r) * tv.ne0, tv.ne0);
  }
  return out;
}

// Parallel-for helper for CPU reference matvecs.
template <class Fn>
void run_parallel(int n_threads, int64_t count, Fn&& fn) {
  if (n_threads <= 1 || count < 64) {
    fn(0, count);
    return;
  }
  const int nt = static_cast<int>(std::min<int64_t>(n_threads, count));
  std::vector<std::thread> workers;
  workers.reserve(static_cast<size_t>(nt - 1));
  const int64_t chunk = (count + nt - 1) / nt;
  for (int t = 1; t < nt; ++t) {
    const int64_t b = t * chunk;
    const int64_t e = std::min(count, b + chunk);
    if (b >= e) break;
    workers.emplace_back([&, b, e] { fn(b, e); });
  }
  fn(0, std::min(count, chunk));
  for (auto& w : workers) w.join();
}

void matvec_slice(const TensorView& W, int64_t slice, const float* x, float* y, int n_threads) {
  const int64_t cols = W.ne0;
  const int64_t rows = W.ne1;
  const uint8_t* base = W.data + static_cast<size_t>(slice) * W.slice_bytes;
  run_parallel(n_threads, rows, [&](int64_t r0, int64_t r1) {
    std::vector<float> row_buf(static_cast<size_t>(cols));
    for (int64_t r = r0; r < r1; ++r) {
      const float* wrow = nullptr;
      if (W.type == static_cast<uint32_t>(GgmlType::F32)) {
        wrow = reinterpret_cast<const float*>(base + static_cast<size_t>(r) * W.row_bytes);
      } else {
        quant::dequant_row(W.type, base + static_cast<size_t>(r) * W.row_bytes, row_buf.data(), cols);
        wrow = row_buf.data();
      }
      double acc = 0.0;
      for (int64_t c = 0; c < cols; ++c) {
        acc += static_cast<double>(wrow[c]) * static_cast<double>(x[c]);
      }
      y[r] = static_cast<float>(acc);
    }
  });
}

void matvec(const TensorView& W, const float* x, float* y, int n_threads) {
  matvec_slice(W, 0, x, y, n_threads);
}

// ---- Synthetic GGUF v3 writer helpers --------------------------------------

struct SplitMix64 {
  uint64_t s;
  explicit SplitMix64(uint64_t seed) : s(seed) {}
  uint64_t next_u64() {
    uint64_t z = (s += 0x9e3779b97f4a7c15ull);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ull;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebull;
    return z ^ (z >> 31);
  }
  float uniform(float lo, float hi) {
    const double u = static_cast<double>(next_u64() >> 11) * (1.0 / 9007199254740992.0);
    return lo + static_cast<float>(u) * (hi - lo);
  }
};

uint16_t f32_to_bf16_rn(float f) {
  uint32_t u = 0;
  std::memcpy(&u, &f, 4);
  if ((u & 0x7FFFFFFFu) > 0x7F800000u) return static_cast<uint16_t>((u >> 16) | 0x0040u);
  const uint32_t lsb = (u >> 16) & 1u;
  u += 0x7FFFu + lsb;
  return static_cast<uint16_t>(u >> 16);
}

class GgufWriter {
 public:
  void add_str(const std::string& k, const std::string& v) {
    kv_buf_.push_back({});
    auto& b = kv_buf_.back();
    w_str(b, k);
    w_u32(b, 8);
    w_str(b, v);
  }
  void add_u32(const std::string& k, uint32_t v) {
    kv_buf_.push_back({});
    auto& b = kv_buf_.back();
    w_str(b, k);
    w_u32(b, 4);
    w_u32(b, v);
  }
  void add_f32(const std::string& k, float v) {
    kv_buf_.push_back({});
    auto& b = kv_buf_.back();
    w_str(b, k);
    w_u32(b, 6);
    w_f32(b, v);
  }
  void add_bool(const std::string& k, bool v) {
    kv_buf_.push_back({});
    auto& b = kv_buf_.back();
    w_str(b, k);
    w_u32(b, 7);
    b.push_back(v ? 1u : 0u);
  }
  void add_u32_arr(const std::string& k, const std::vector<uint32_t>& arr) {
    kv_buf_.push_back({});
    auto& b = kv_buf_.back();
    w_str(b, k);
    w_u32(b, 9);
    w_u32(b, 4);
    w_u64(b, arr.size());
    for (uint32_t x : arr) w_u32(b, x);
  }
  void add_i32_arr(const std::string& k, const std::vector<int32_t>& arr) {
    kv_buf_.push_back({});
    auto& b = kv_buf_.back();
    w_str(b, k);
    w_u32(b, 9);
    w_u32(b, 5);
    w_u64(b, arr.size());
    for (int32_t x : arr) w_u32(b, static_cast<uint32_t>(x));
  }
  void add_str_arr(const std::string& k, const std::vector<std::string>& arr) {
    kv_buf_.push_back({});
    auto& b = kv_buf_.back();
    w_str(b, k);
    w_u32(b, 9);
    w_u32(b, 8);
    w_u64(b, arr.size());
    for (const auto& s : arr) w_str(b, s);
  }

  void add_tensor_f32(const std::string& name, const std::vector<uint64_t>& dims, const std::vector<float>& vals) {
    TensorRec r;
    r.name = name;
    r.dims = dims;
    r.type = static_cast<uint32_t>(GgmlType::F32);
    r.bytes.resize(vals.size() * 4);
    std::memcpy(r.bytes.data(), vals.data(), r.bytes.size());
    tensors_.push_back(std::move(r));
  }

  void add_tensor_bf16(const std::string& name, const std::vector<uint64_t>& dims, const std::vector<float>& vals) {
    TensorRec r;
    r.name = name;
    r.dims = dims;
    r.type = static_cast<uint32_t>(GgmlType::BF16);
    r.bytes.resize(vals.size() * 2);
    auto* dst = reinterpret_cast<uint16_t*>(r.bytes.data());
    for (size_t i = 0; i < vals.size(); ++i) dst[i] = f32_to_bf16_rn(vals[i]);
    tensors_.push_back(std::move(r));
  }

  void add_tensor_mxfp4(const std::string& name, const std::vector<uint64_t>& dims, const std::vector<float>& vals) {
    const uint64_t ne0 = dims[0];
    const uint64_t nrows = vals.size() / ne0;
    const size_t rb = static_cast<size_t>(ggml_tensor_bytes(static_cast<uint32_t>(GgmlType::MXFP4), ne0).value());
    TensorRec r;
    r.name = name;
    r.dims = dims;
    r.type = static_cast<uint32_t>(GgmlType::MXFP4);
    r.bytes.resize(static_cast<size_t>(nrows) * rb);
    for (uint64_t row = 0; row < nrows; ++row) {
      quant::nvfp::quantize_row_mxfp4(vals.data() + row * ne0, static_cast<int64_t>(ne0),
                                      r.bytes.data() + static_cast<size_t>(row) * rb);
    }
    tensors_.push_back(std::move(r));
  }

  void write(const std::filesystem::path& path) {
    constexpr uint64_t kAlign = 32;
    std::vector<uint8_t> hdr;
    hdr.insert(hdr.end(), {'G', 'G', 'U', 'F'});
    w_u32(hdr, 3);
    w_u64(hdr, tensors_.size());
    w_u64(hdr, kv_buf_.size());
    for (const auto& kv : kv_buf_) hdr.insert(hdr.end(), kv.begin(), kv.end());

    uint64_t off = 0;
    for (const auto& t : tensors_) {
      w_str(hdr, t.name);
      w_u32(hdr, static_cast<uint32_t>(t.dims.size()));
      for (uint64_t d : t.dims) w_u64(hdr, d);
      w_u32(hdr, t.type);
      w_u64(hdr, off);
      off += ((t.bytes.size() + kAlign - 1) / kAlign) * kAlign;
    }
    const size_t pad = (kAlign - (hdr.size() % kAlign)) % kAlign;
    hdr.insert(hdr.end(), pad, 0u);

    std::ofstream f(path, std::ios::binary | std::ios::trunc);
    if (!f) fail("nemochonk synthetic gguf: cannot open '{}' for write", path.string());
    f.write(reinterpret_cast<const char*>(hdr.data()), static_cast<std::streamsize>(hdr.size()));
    const std::vector<uint8_t> zeros(kAlign, 0u);
    for (const auto& t : tensors_) {
      f.write(reinterpret_cast<const char*>(t.bytes.data()), static_cast<std::streamsize>(t.bytes.size()));
      const size_t tpad = (kAlign - (t.bytes.size() % kAlign)) % kAlign;
      if (tpad) f.write(reinterpret_cast<const char*>(zeros.data()), static_cast<std::streamsize>(tpad));
    }
    if (!f) fail("nemochonk synthetic gguf: write failed for '{}'", path.string());
  }

 private:
  struct TensorRec {
    std::string name;
    std::vector<uint64_t> dims;
    uint32_t type = 0;
    std::vector<uint8_t> bytes;
  };
  std::vector<std::vector<uint8_t>> kv_buf_;
  std::vector<TensorRec> tensors_;

  static void w_u32(std::vector<uint8_t>& b, uint32_t v) {
    const size_t p = b.size();
    b.resize(p + 4);
    std::memcpy(b.data() + p, &v, 4);
  }
  static void w_u64(std::vector<uint8_t>& b, uint64_t v) {
    const size_t p = b.size();
    b.resize(p + 8);
    std::memcpy(b.data() + p, &v, 8);
  }
  static void w_f32(std::vector<uint8_t>& b, float v) {
    const size_t p = b.size();
    b.resize(p + 4);
    std::memcpy(b.data() + p, &v, 4);
  }
  static void w_str(std::vector<uint8_t>& b, const std::string& s) {
    w_u64(b, s.size());
    b.insert(b.end(), s.begin(), s.end());
  }
};

}  // namespace

struct RefModel::Impl {
  model::HParams hp;
  int n_threads = 1;
  int pos = 0;

  TensorView token_embd;
  TensorView output;
  std::vector<float> output_norm;
  std::vector<float> hc_head_read;

  struct Layer {
    bool is_mqa = false;
    bool has_dense_ffn = false;
    bool has_moe = false;

    std::vector<float> attn_norm;
    std::vector<float> hc_attn_read;
    std::vector<float> hc_attn_write;
    std::vector<float> hc_attn_mix;  // [3, 3] row-major

    TensorView wq, wk, wv, wo;

    // GDP (is_mqa == false)
    TensorView wg, ssm_alpha, ssm_beta;
    std::vector<float> ssm_conv1d;  // [channels, conv_k]
    std::vector<float> ssm_a;       // [h]
    std::vector<float> ssm_dt_b;    // [h]
    std::vector<float> ssm_norm;    // [h * vd]

    // MQA + DSA Indexer (is_mqa == true)
    std::vector<float> idx_q_norm, idx_q_norm_b;
    std::vector<float> idx_k_norm, idx_k_norm_b;
    TensorView idx_attn_q_b, idx_attn_k, idx_proj;

    // FFN (if has_dense_ffn || has_moe)
    std::vector<float> ffn_norm;
    std::vector<float> hc_ffn_read;
    std::vector<float> hc_ffn_write;
    std::vector<float> hc_ffn_mix;

    // Dense FFN
    TensorView ffn_up, ffn_down;

    // Latent Shortcut MoE
    std::vector<float> hc_moe_read;
    std::vector<float> ffn_pre_exp_norm;
    std::vector<float> exp_probs_b;
    std::vector<float> ffn_routed_norm;
    TensorView ffn_gate_inp;
    TensorView ffn_latent_down;
    TensorView ffn_latent_up;
    TensorView ffn_up_exps;
    TensorView ffn_down_exps;
    TensorView ffn_up_shexp;
    TensorView ffn_down_shexp;

    // Recurrent / KV state
    std::vector<float> conv_state;   // [(conv_k - 1) * channels]
    std::vector<float> gdp_state;    // [h * vd * kd], layout M[h][j][i] = S[h][i][j]
    std::vector<float> k_cache;      // [pos * kv_heads * hd]
    std::vector<float> v_cache;      // [pos * kv_heads * hd]
    std::vector<float> idx_k_cache;  // [pos * ix_dim]
  };
  std::vector<Layer> layers;

  void reset_state() {
    pos = 0;
    const int h = hp.ssm_group;
    const int d = hp.ssm_state;
    const int vd = hp.ssm_inner / h;
    const int r = hp.ssm_householder_count;
    const int channels = h * (d + r * (d + vd));
    const int conv_hist = std::max(0, hp.ssm_conv_kernel - 1);
    for (auto& L : layers) {
      if (!L.is_mqa) {
        L.conv_state.assign(static_cast<size_t>(conv_hist) * channels, 0.0f);
        L.gdp_state.assign(static_cast<size_t>(h) * vd * d, 0.0f);
      } else {
        L.k_cache.clear();
        L.v_cache.clear();
        L.idx_k_cache.clear();
      }
    }
  }

  void hc_read(const std::vector<float>& streams, const std::vector<float>& w,
               const std::vector<float>& norm, float* out) const {
    const int H = hp.n_embd;
    const int S = hp.hc_count;
    std::vector<float> sum(static_cast<size_t>(H), 0.0f);
    for (int s = 0; s < S; ++s) {
      const float ws = w[static_cast<size_t>(s)];
      const float* src = streams.data() + static_cast<size_t>(s) * H;
      for (int c = 0; c < H; ++c) sum[static_cast<size_t>(c)] += ws * src[c];
    }
    rms_norm_vec(sum.data(), norm.data(), out, H, static_cast<float>(hp.rms_eps));
  }

  void hc_write(std::vector<float>& streams, const std::vector<float>& mix,
                const std::vector<float>& w, const float* upd) const {
    const int H = hp.n_embd;
    const int S = hp.hc_count;
    std::vector<float> next(static_cast<size_t>(S) * H, 0.0f);
    for (int m = 0; m < S; ++m) {
      float* dst = next.data() + static_cast<size_t>(m) * H;
      const float wm = w[static_cast<size_t>(m)];
      for (int c = 0; c < H; ++c) dst[c] = wm * upd[c];
      for (int k = 0; k < S; ++k) {
        const float mk = mix[static_cast<size_t>(m) * S + k];
        const float* src = streams.data() + static_cast<size_t>(k) * H;
        for (int c = 0; c < H; ++c) dst[c] += mk * src[c];
      }
    }
    streams.swap(next);
  }

  void run_gdp(Layer& L, const float* x, float* out) const {
    const int h = hp.ssm_group;
    const int d = hp.ssm_state;
    const int vd = hp.ssm_inner / h;
    const int r = hp.ssm_householder_count;
    const int conv_k = hp.ssm_conv_kernel;
    const int conv_hist = conv_k - 1;
    const int q_dim = h * d;
    const int k_dim = h * d * r;
    const int v_dim = h * vd * r;
    const int channels = q_dim + k_dim + v_dim;

    std::vector<float> qkv(static_cast<size_t>(channels));
    matvec(L.wq, x, qkv.data(), n_threads);
    matvec(L.wk, x, qkv.data() + q_dim, n_threads);
    matvec(L.wv, x, qkv.data() + q_dim + k_dim, n_threads);

    std::vector<float> mixed(static_cast<size_t>(channels));
    for (int ch = 0; ch < channels; ++ch) {
      float acc = 0.0f;
      for (int j = 0; j < conv_hist; ++j) {
        acc += L.ssm_conv1d[static_cast<size_t>(ch) * conv_k + j] *
               L.conv_state[static_cast<size_t>(j) * channels + ch];
      }
      acc += L.ssm_conv1d[static_cast<size_t>(ch) * conv_k + conv_hist] * qkv[static_cast<size_t>(ch)];
      mixed[static_cast<size_t>(ch)] = silu_f32(acc);
    }
    if (conv_hist > 0) {
      for (int j = 0; j + 1 < conv_hist; ++j) {
        std::memcpy(L.conv_state.data() + static_cast<size_t>(j) * channels,
                    L.conv_state.data() + static_cast<size_t>(j + 1) * channels,
                    static_cast<size_t>(channels) * sizeof(float));
      }
      std::memcpy(L.conv_state.data() + static_cast<size_t>(conv_hist - 1) * channels,
                  qkv.data(), static_cast<size_t>(channels) * sizeof(float));
    }

    std::vector<float> q_all(mixed.begin(), mixed.begin() + q_dim);
    std::vector<float> k_all(mixed.begin() + q_dim, mixed.begin() + q_dim + k_dim);
    const float* v_all = mixed.data() + q_dim + k_dim;
    for (int ih = 0; ih < h; ++ih) {
      gdn_l2_norm(q_all.data() + static_cast<size_t>(ih) * d, d, 1e-6f);
    }
    for (int s = 0; s < r; ++s) {
      for (int ih = 0; ih < h; ++ih) {
        gdn_l2_norm(k_all.data() + static_cast<size_t>(s * h + ih) * d, d, 1e-6f);
      }
    }

    std::vector<float> beta_raw(static_cast<size_t>(h * r));
    std::vector<float> alpha_raw(static_cast<size_t>(h));
    std::vector<float> gate_raw(static_cast<size_t>(h * vd));
    matvec(L.ssm_beta, x, beta_raw.data(), n_threads);
    matvec(L.ssm_alpha, x, alpha_raw.data(), n_threads);
    matvec(L.wg, x, gate_raw.data(), n_threads);

    std::vector<float> gdn_out(static_cast<size_t>(h * vd));
    const float q_scale = 1.0f / std::sqrt(static_cast<float>(d));
    const float rms_eps = static_cast<float>(hp.rms_eps);

    for (int ih = 0; ih < h; ++ih) {
      float* M = L.gdp_state.data() + static_cast<size_t>(ih) * vd * d;
      float g_val = softplus_f32(alpha_raw[static_cast<size_t>(ih)] + L.ssm_dt_b[static_cast<size_t>(ih)]) *
                    L.ssm_a[static_cast<size_t>(ih)];
      if (hp.ssm_decay_min < 0.0f) {
        g_val = std::clamp(g_val, hp.ssm_decay_min, 0.0f);
      }
      const float decay = std::exp(g_val);
      for (int idx = 0; idx < vd * d; ++idx) M[idx] *= decay;

      for (int step = 0; step < r; ++step) {
        const float beta = sigmoid_f32(beta_raw[static_cast<size_t>(step * h + ih)]);
        const float* k_vec = k_all.data() + static_cast<size_t>(step * h + ih) * d;
        const float* v_vec = v_all + static_cast<size_t>(step * h + ih) * vd;
        for (int j = 0; j < vd; ++j) {
          float* Mj = M + static_cast<size_t>(j) * d;
          double kv = 0.0;
          for (int i = 0; i < d; ++i) kv += static_cast<double>(Mj[i]) * k_vec[i];
          const float delta = (v_vec[j] - static_cast<float>(kv)) * beta;
          for (int i = 0; i < d; ++i) Mj[i] += delta * k_vec[i];
        }
      }

      const float* q_vec = q_all.data() + static_cast<size_t>(ih) * d;
      std::vector<float> head_o(static_cast<size_t>(vd));
      for (int j = 0; j < vd; ++j) {
        const float* Mj = M + static_cast<size_t>(j) * d;
        double acc = 0.0;
        for (int i = 0; i < d; ++i) acc += static_cast<double>(Mj[i]) * q_vec[i];
        const float z = gate_raw[static_cast<size_t>(ih) * vd + j];
        // Critical NemoChonk order: gate with silu(wg @ x) BEFORE per-head RMSNorm!
        head_o[static_cast<size_t>(j)] = static_cast<float>(acc) * q_scale * silu_f32(z);
      }
      rms_norm_vec(head_o.data(), L.ssm_norm.data() + static_cast<size_t>(ih) * vd,
                   gdn_out.data() + static_cast<size_t>(ih) * vd, vd, rms_eps);
    }
    matvec(L.wo, gdn_out.data(), out, n_threads);
  }

  void run_mqa(Layer& L, const float* x, float* out) const {
    const int n_head = hp.n_head;
    const int n_kv = hp.n_head_kv;
    const int hd = hp.key_length;
    const int ix_h = hp.indexer_heads;
    const int ix_d = hp.indexer_key_length;
    const int top_k = hp.indexer_top_k;
    const float norm_eps = static_cast<float>(hp.norm_eps);

    std::vector<float> q(static_cast<size_t>(n_head * hd));
    std::vector<float> k(static_cast<size_t>(n_kv * hd));
    std::vector<float> v(static_cast<size_t>(n_kv * hd));
    matvec(L.wq, x, q.data(), n_threads);
    matvec(L.wk, x, k.data(), n_threads);
    matvec(L.wv, x, v.data(), n_threads);

    L.k_cache.insert(L.k_cache.end(), k.begin(), k.end());
    L.v_cache.insert(L.v_cache.end(), v.begin(), v.end());

    // Indexer K update
    std::vector<float> ik_raw(static_cast<size_t>(ix_d));
    std::vector<float> ik(static_cast<size_t>(ix_d));
    matvec(L.idx_attn_k, x, ik_raw.data(), n_threads);
    layer_norm_vec(ik_raw.data(), L.idx_k_norm.data(), L.idx_k_norm_b.data(), ik.data(), ix_d, norm_eps);
    L.idx_k_cache.insert(L.idx_k_cache.end(), ik.begin(), ik.end());

    const int n_pos = pos + 1;
    std::vector<int> sel_pos;
    if (n_pos <= top_k) {
      sel_pos.resize(static_cast<size_t>(n_pos));
      std::iota(sel_pos.begin(), sel_pos.end(), 0);
    } else {
      std::vector<float> x_norm(static_cast<size_t>(hp.n_embd));
      layer_norm_vec(x, L.idx_q_norm.data(), L.idx_q_norm_b.data(), x_norm.data(), hp.n_embd, norm_eps);
      std::vector<float> iq(static_cast<size_t>(ix_h * ix_d));
      std::vector<float> iw(static_cast<size_t>(ix_h));
      matvec(L.idx_attn_q_b, x_norm.data(), iq.data(), n_threads);
      matvec(L.idx_proj, x, iw.data(), n_threads);
      const float iw_scale = 1.0f / std::sqrt(static_cast<float>(ix_h * ix_d));
      for (int ih = 0; ih < ix_h; ++ih) iw[static_cast<size_t>(ih)] *= iw_scale;

      std::vector<std::pair<float, int>> scores(static_cast<size_t>(n_pos));
      for (int p = 0; p < n_pos; ++p) {
        const float* kp = L.idx_k_cache.data() + static_cast<size_t>(p) * ix_d;
        float sc = 0.0f;
        for (int ih = 0; ih < ix_h; ++ih) {
          const float* qp = iq.data() + static_cast<size_t>(ih) * ix_d;
          double dot = 0.0;
          for (int d = 0; d < ix_d; ++d) dot += static_cast<double>(qp[d]) * kp[d];
          sc += std::max(0.0f, static_cast<float>(dot)) * iw[static_cast<size_t>(ih)];
        }
        scores[static_cast<size_t>(p)] = {sc, p};
      }
      std::nth_element(scores.begin(), scores.begin() + top_k, scores.end(),
                       [](const auto& a, const auto& b) {
                         return a.first != b.first ? a.first > b.first : a.second < b.second;
                       });
      sel_pos.resize(static_cast<size_t>(top_k));
      for (int i = 0; i < top_k; ++i) sel_pos[static_cast<size_t>(i)] = scores[static_cast<size_t>(i)].second;
      std::sort(sel_pos.begin(), sel_pos.end());
    }

    const float att_scale = 1.0f / std::sqrt(static_cast<float>(hd));
    std::vector<float> att_out(static_cast<size_t>(n_head * hd), 0.0f);
    std::vector<float> logits(sel_pos.size());
    const int gqa = n_head / n_kv;

    for (int h = 0; h < n_head; ++h) {
      const int kvh = h / gqa;
      const float* qh = q.data() + static_cast<size_t>(h) * hd;
      float mx = -std::numeric_limits<float>::infinity();
      for (size_t idx = 0; idx < sel_pos.size(); ++idx) {
        const int p = sel_pos[idx];
        const float* kh = L.k_cache.data() + (static_cast<size_t>(p) * n_kv + kvh) * hd;
        double dot = 0.0;
        for (int d = 0; d < hd; ++d) dot += static_cast<double>(qh[d]) * kh[d];
        const float s = static_cast<float>(dot) * att_scale;
        logits[idx] = s;
        if (s > mx) mx = s;
      }
      double denom = 0.0;
      for (size_t idx = 0; idx < sel_pos.size(); ++idx) {
        logits[idx] = std::exp(logits[idx] - mx);
        denom += static_cast<double>(logits[idx]);
      }
      const float inv = 1.0f / static_cast<float>(denom);
      float* oh = att_out.data() + static_cast<size_t>(h) * hd;
      for (size_t idx = 0; idx < sel_pos.size(); ++idx) {
        const float w = logits[idx] * inv;
        const int p = sel_pos[idx];
        const float* vh = L.v_cache.data() + (static_cast<size_t>(p) * n_kv + kvh) * hd;
        for (int d = 0; d < hd; ++d) oh[d] += w * vh[d];
      }
    }
    matvec(L.wo, att_out.data(), out, n_threads);
  }

  void run_moe(const Layer& L, const float* x, const float* shortcut, float* out, LayerTrace* lt) const {
    const int E = hp.n_expert;
    const int K = hp.n_expert_used;
    const int D = hp.moe_latent_size;
    const int FF = static_cast<int>(L.ffn_up_exps.ne1);
    const int SFF = static_cast<int>(L.ffn_up_shexp.ne1);
    const int H = hp.n_embd;

    std::vector<float> logits(static_cast<size_t>(E));
    matvec(L.ffn_gate_inp, shortcut, logits.data(), n_threads);
    std::vector<float> probs(static_cast<size_t>(E));
    std::vector<std::pair<float, int32_t>> sel(static_cast<size_t>(E));
    for (int e = 0; e < E; ++e) {
      const float pr = sigmoid_f32(logits[static_cast<size_t>(e)]);
      probs[static_cast<size_t>(e)] = pr;
      const float base = hp.router_bias_on_logits ? logits[static_cast<size_t>(e)] : pr;
      sel[static_cast<size_t>(e)] = {base + L.exp_probs_b[static_cast<size_t>(e)], e};
    }
    std::partial_sort(sel.begin(), sel.begin() + K, sel.end(),
                      [](const auto& a, const auto& b) {
                        return a.first != b.first ? a.first > b.first : a.second < b.second;
                      });

    std::vector<int32_t> top_ids(static_cast<size_t>(K));
    std::vector<float> top_w(static_cast<size_t>(K));
    double wsum = 0.0;
    for (int k = 0; k < K; ++k) {
      top_ids[static_cast<size_t>(k)] = sel[static_cast<size_t>(k)].second;
      top_w[static_cast<size_t>(k)] = probs[static_cast<size_t>(top_ids[static_cast<size_t>(k)])];
      wsum += static_cast<double>(top_w[static_cast<size_t>(k)]);
    }
    if (hp.expert_weights_norm) {
      const float denom = std::max(static_cast<float>(wsum), 6.103515625e-5f);
      for (int k = 0; k < K; ++k) top_w[static_cast<size_t>(k)] /= denom;
    }
    const float w_scale = static_cast<float>(hp.expert_weights_scale);
    for (int k = 0; k < K; ++k) top_w[static_cast<size_t>(k)] *= w_scale;

    if (lt) {
      lt->topk_ids = top_ids;
      lt->topk_weights = top_w;
    }

    // Latent projection + routed experts
    std::vector<float> latent_in(static_cast<size_t>(D));
    matvec(L.ffn_latent_down, shortcut, latent_in.data(), n_threads);

    std::vector<float> latent_acc(static_cast<size_t>(D), 0.0f);
    std::vector<float> exp_up(static_cast<size_t>(FF));
    std::vector<float> exp_dn(static_cast<size_t>(D));
    for (int k = 0; k < K; ++k) {
      const int32_t e = top_ids[static_cast<size_t>(k)];
      const float w = top_w[static_cast<size_t>(k)];
      matvec_slice(L.ffn_up_exps, e, latent_in.data(), exp_up.data(), n_threads);
      for (int i = 0; i < FF; ++i) exp_up[static_cast<size_t>(i)] = clamp_relu_sqr(exp_up[static_cast<size_t>(i)], hp.relu_clamp);
      matvec_slice(L.ffn_down_exps, e, exp_up.data(), exp_dn.data(), n_threads);
      for (int i = 0; i < D; ++i) latent_acc[static_cast<size_t>(i)] += w * exp_dn[static_cast<size_t>(i)];
    }

    std::vector<float> latent_norm(static_cast<size_t>(D));
    rms_norm_vec(latent_acc.data(), L.ffn_routed_norm.data(), latent_norm.data(), D, static_cast<float>(hp.rms_eps));
    std::vector<float> routed_out(static_cast<size_t>(H));
    matvec(L.ffn_latent_up, latent_norm.data(), routed_out.data(), n_threads);

    // Shared expert
    std::vector<float> sh_up(static_cast<size_t>(SFF));
    matvec(L.ffn_up_shexp, x, sh_up.data(), n_threads);
    for (int i = 0; i < SFF; ++i) sh_up[static_cast<size_t>(i)] = clamp_relu_sqr(sh_up[static_cast<size_t>(i)], hp.relu_clamp);
    std::vector<float> shared_out(static_cast<size_t>(H));
    matvec(L.ffn_down_shexp, sh_up.data(), shared_out.data(), n_threads);

    for (int i = 0; i < H; ++i) out[i] = shared_out[static_cast<size_t>(i)] + routed_out[static_cast<size_t>(i)];
  }
};

RefModel::RefModel(const gguf::ModelFiles& mf, const model::ModelBinding& mb, int n_threads)
    : impl_(std::make_unique<Impl>()) {
  if (!mb.hp.is_nemochonk()) fail("nemochonk ref: model arch '{}' is not nemochonk", mb.hp.arch);
  if (!mb.missing.empty()) fail("nemochonk ref: model is missing {} required tensors (first: {})",
                                mb.missing.size(), mb.missing.front());
  impl_->hp = mb.hp;
  impl_->n_threads = n_threads > 0 ? n_threads : std::max(1, static_cast<int>(std::thread::hardware_concurrency()));

  impl_->token_embd = bind_tensor_req(mf, "token_embd.weight");
  impl_->output = bind_tensor_req(mf, "output.weight");
  impl_->output_norm = load_f32_tensor(mf, "output_norm.weight");
  impl_->hc_head_read = load_f32_tensor(mf, "hc_head_read.weight");

  const int NL = impl_->hp.n_layer;
  impl_->layers.resize(static_cast<size_t>(NL));
  for (int l = 0; l < NL; ++l) {
    auto& L = impl_->layers[static_cast<size_t>(l)];
    const std::string p = "blk." + std::to_string(l) + ".";
    L.is_mqa = impl_->hp.n_head_kv_arr[static_cast<size_t>(l)] > 0;
    L.has_dense_ffn = impl_->hp.n_ff_arr[static_cast<size_t>(l)] > 0;
    L.has_moe = impl_->hp.n_ff_exp_arr[static_cast<size_t>(l)] > 0;

    L.attn_norm = load_f32_tensor(mf, p + "attn_norm.weight");
    L.hc_attn_read = load_f32_tensor(mf, p + "hc_attn_read.weight");
    L.hc_attn_write = load_f32_tensor(mf, p + "hc_attn_write.weight");
    L.hc_attn_mix = load_f32_tensor(mf, p + "hc_attn_mix.weight");
    L.wq = bind_tensor_req(mf, p + "attn_q.weight");
    L.wk = bind_tensor_req(mf, p + "attn_k.weight");
    L.wv = bind_tensor_req(mf, p + "attn_v.weight");
    L.wo = bind_tensor_req(mf, p + "attn_output.weight");

    if (!L.is_mqa) {
      L.wg = bind_tensor_req(mf, p + "attn_gate.weight");
      L.ssm_alpha = bind_tensor_req(mf, p + "ssm_alpha.weight");
      L.ssm_beta = bind_tensor_req(mf, p + "ssm_beta.weight");
      L.ssm_conv1d = load_f32_tensor(mf, p + "ssm_conv1d.weight");
      L.ssm_a = load_f32_tensor(mf, p + "ssm_a.weight");
      L.ssm_dt_b = load_f32_tensor(mf, p + "ssm_dt.bias");
      L.ssm_norm = load_f32_tensor(mf, p + "ssm_norm.weight");
    } else {
      L.idx_q_norm = load_f32_tensor(mf, p + "indexer.q_norm.weight");
      L.idx_q_norm_b = load_f32_tensor(mf, p + "indexer.q_norm.bias");
      L.idx_k_norm = load_f32_tensor(mf, p + "indexer.k_norm.weight");
      L.idx_k_norm_b = load_f32_tensor(mf, p + "indexer.k_norm.bias");
      L.idx_attn_q_b = bind_tensor_req(mf, p + "indexer.attn_q_b.weight");
      L.idx_attn_k = bind_tensor_req(mf, p + "indexer.attn_k.weight");
      L.idx_proj = bind_tensor_req(mf, p + "indexer.proj.weight");
    }

    if (L.has_dense_ffn || L.has_moe) {
      L.ffn_norm = load_f32_tensor(mf, p + "ffn_norm.weight");
      L.hc_ffn_read = load_f32_tensor(mf, p + "hc_ffn_read.weight");
      L.hc_ffn_write = load_f32_tensor(mf, p + "hc_ffn_write.weight");
      L.hc_ffn_mix = load_f32_tensor(mf, p + "hc_ffn_mix.weight");
    }
    if (L.has_dense_ffn) {
      L.ffn_up = bind_tensor_req(mf, p + "ffn_up.weight");
      L.ffn_down = bind_tensor_req(mf, p + "ffn_down.weight");
    } else if (L.has_moe) {
      L.hc_moe_read = load_f32_tensor(mf, p + "hc_moe_read.weight");
      L.ffn_pre_exp_norm = load_f32_tensor(mf, p + "ffn_pre_exp_norm.weight");
      L.exp_probs_b = load_f32_tensor(mf, p + "exp_probs_b.bias");
      L.ffn_routed_norm = load_f32_tensor(mf, p + "ffn_routed_norm.weight");
      L.ffn_gate_inp = bind_tensor_req(mf, p + "ffn_gate_inp.weight");
      L.ffn_latent_down = bind_tensor_req(mf, p + "ffn_latent_down.weight");
      L.ffn_latent_up = bind_tensor_req(mf, p + "ffn_latent_up.weight");
      L.ffn_up_exps = bind_tensor_req(mf, p + "ffn_up_exps.weight");
      L.ffn_down_exps = bind_tensor_req(mf, p + "ffn_down_exps.weight");
      L.ffn_up_shexp = bind_tensor_req(mf, p + "ffn_up_shexp.weight");
      L.ffn_down_shexp = bind_tensor_req(mf, p + "ffn_down_shexp.weight");
    }
  }
  impl_->reset_state();
}

RefModel::~RefModel() = default;

void RefModel::reset() { impl_->reset_state(); }

int RefModel::position() const { return impl_->pos; }

const model::HParams& RefModel::hp() const { return impl_->hp; }

std::vector<float> RefModel::step(int32_t token, StepTrace* trace) {
  auto& m = *impl_;
  const int H = m.hp.n_embd;
  const int S = m.hp.hc_count;
  if (token < 0 || token >= m.hp.n_vocab) fail("nemochonk ref: token {} out of range [0..{})", token, m.hp.n_vocab);

  // Token embedding lookup -> replicate across S streams
  std::vector<float> emb(static_cast<size_t>(H));
  quant::dequant_row(m.token_embd.type,
                     m.token_embd.data + static_cast<size_t>(token) * m.token_embd.row_bytes,
                     emb.data(), H);
  std::vector<float> streams(static_cast<size_t>(S * H));
  for (int s = 0; s < S; ++s) {
    std::memcpy(streams.data() + static_cast<size_t>(s) * H, emb.data(), static_cast<size_t>(H) * sizeof(float));
  }

  std::vector<float> attn_in(static_cast<size_t>(H));
  std::vector<float> shortcut(static_cast<size_t>(H));
  std::vector<float> attn_out(static_cast<size_t>(H));
  std::vector<float> ffn_in(static_cast<size_t>(H));
  std::vector<float> ffn_out(static_cast<size_t>(H));

  if (trace) {
    trace->layers.clear();
    trace->layers.reserve(m.layers.size());
  }

  for (int l = 0; l < m.hp.n_layer; ++l) {
    auto& L = m.layers[static_cast<size_t>(l)];
    LayerTrace lt;
    lt.layer = l;

    m.hc_read(streams, L.hc_attn_read, L.attn_norm, attn_in.data());
    if (L.has_moe) {
      // Captured BEFORE attention/GDP modifies streams (shortcut_moe_pos1)
      m.hc_read(streams, L.hc_moe_read, L.ffn_pre_exp_norm, shortcut.data());
    }
    if (trace) lt.attn_in_l2 = l2_norm_vec(attn_in.data(), static_cast<size_t>(H));

    if (!L.is_mqa) {
      m.run_gdp(L, attn_in.data(), attn_out.data());
    } else {
      m.run_mqa(L, attn_in.data(), attn_out.data());
    }
    if (trace) lt.attn_out_l2 = l2_norm_vec(attn_out.data(), static_cast<size_t>(H));
    m.hc_write(streams, L.hc_attn_mix, L.hc_attn_write, attn_out.data());

    if (L.has_dense_ffn || L.has_moe) {
      m.hc_read(streams, L.hc_ffn_read, L.ffn_norm, ffn_in.data());
      if (L.has_moe) {
        m.run_moe(L, ffn_in.data(), shortcut.data(), ffn_out.data(), trace ? &lt : nullptr);
      } else {
        const int FF = static_cast<int>(L.ffn_up.ne1);
        std::vector<float> up(static_cast<size_t>(FF));
        matvec(L.ffn_up, ffn_in.data(), up.data(), m.n_threads);
        for (int i = 0; i < FF; ++i) up[static_cast<size_t>(i)] = clamp_relu_sqr(up[static_cast<size_t>(i)], m.hp.relu_clamp);
        matvec(L.ffn_down, up.data(), ffn_out.data(), m.n_threads);
      }
      if (trace) lt.ffn_out_l2 = l2_norm_vec(ffn_out.data(), static_cast<size_t>(H));
      m.hc_write(streams, L.hc_ffn_mix, L.hc_ffn_write, ffn_out.data());
    }

    if (trace) {
      lt.streams_l2 = l2_norm_vec(streams.data(), streams.size());
      trace->layers.push_back(std::move(lt));
    }
  }

  m.pos++;

  std::vector<float> head_in(static_cast<size_t>(H));
  m.hc_read(streams, m.hc_head_read, m.output_norm, head_in.data());
  std::vector<float> logits(static_cast<size_t>(m.hp.n_vocab));
  matvec(m.output, head_in.data(), logits.data(), m.n_threads);

  if (trace) {
    trace->head_in_l2 = l2_norm_vec(head_in.data(), static_cast<size_t>(H));
    trace->logits_l2 = l2_norm_vec(logits.data(), logits.size());
  }
  return logits;
}

std::vector<float> RefModel::step_tokens(const std::vector<int32_t>& tokens, bool want_logits) {
  std::vector<float> last;
  for (size_t i = 0; i < tokens.size(); ++i) {
    auto z = step(tokens[i]);
    if (want_logits && i + 1 == tokens.size()) last = std::move(z);
  }
  return last;
}

void write_synthetic_nemochonk_gguf(const std::filesystem::path& path,
                                    uint64_t seed,
                                    bool use_mxfp4_experts,
                                    int indexer_top_k,
                                    const char* arch) {
  // Compact synthetic NemoChonk covering all layer types + embedded MTP layer 3:
  //   L0: GDP (h=4, kd=128, vd=64, r=3, k=4) + Dense FFN (256)
  //   L1: GDP (h=4, kd=128, vd=64, r=3, k=4) + Attention-only (no FFN)
  //   L2: NoPE MQA (n_head=4, kv=1, hd=64, ix_h=2, ix_d=32, top_k=indexer_top_k) + Latent MoE (E=16, K=4, D=64, FF=128)
  //   L3: MTP (n_layer_nextn = 1)
  constexpr int H = 128;
  constexpr int S = 3;
  constexpr int n_head = 4;
  constexpr int hd = 64;
  constexpr int ssm_h = 4;
  constexpr int ssm_d = 128;
  constexpr int ssm_vd = 64;
  constexpr int ssm_inner = ssm_h * ssm_vd;  // 256
  constexpr int ssm_r = 3;
  constexpr int ssm_k = 4;
  constexpr int channels = ssm_h * (ssm_d + ssm_r * (ssm_d + ssm_vd));  // 2816
  constexpr int ix_h = 2;
  constexpr int ix_d = 32;
  constexpr int E = 16;
  constexpr int K = 4;
  constexpr int D = 64;
  constexpr int exp_ff = 128;
  constexpr int dense_ff = 256;

  // Build GPT-2 byte-level tekken-num3 vocabulary: 256 bytes + 9 control/special + 2 merged tokens = 267
  std::vector<std::string> tokens;
  std::vector<int32_t> types;
  auto add_tok = [&](std::string s, int32_t tp) -> int32_t {
    const int32_t id = static_cast<int32_t>(tokens.size());
    tokens.push_back(std::move(s));
    types.push_back(tp);
    return id;
  };
  const int32_t id_unk = add_tok("<unk>", 2);
  const int32_t id_bos = add_tok("<s>", 3);
  const int32_t id_eos = add_tok("</s>", 3);
  (void)add_tok("[INST]", 3);
  (void)add_tok("[/INST]", 3);
  (void)add_tok("[THINK]", 3);
  (void)add_tok("[/THINK]", 3);
  (void)add_tok("[TOOL_CALLS]", 3);
  (void)add_tok("[ARGS]", 3);
  (void)add_tok("[SYSTEM_PROMPT]", 3);
  (void)add_tok("[/SYSTEM_PROMPT]", 3);
  const int32_t id_pad = add_tok("<pad>", 3);

  uint32_t extra = 0;
  for (uint32_t b = 0; b < 256; ++b) {
    const bool printable = (b >= 0x21 && b <= 0x7E) || (b >= 0xA1 && b <= 0xAC) || (b >= 0xAE);
    const uint32_t cp = printable ? b : (256 + extra++);
    std::string u8;
    if (cp < 0x80) {
      u8.push_back(static_cast<char>(cp));
    } else {
      u8.push_back(static_cast<char>(0xC0 | (cp >> 6)));
      u8.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
    }
    add_tok(std::move(u8), 1);
  }
  add_tok("he", 1);
  add_tok("ll", 1);
  add_tok("lo", 1);
  add_tok("hello", 1);
  const int n_vocab = static_cast<int>(tokens.size());

  GgufWriter w;
  const std::string arch_str = (arch && arch[0]) ? std::string(arch) : std::string("nemochonk");
  const std::string ap = arch_str + ".";
  w.add_str("general.architecture", arch_str);
  w.add_str("general.type", "model");
  w.add_str("general.name", "Synthetic-NemoChonk");
  w.add_u32(ap + "block_count", 4);
  w.add_u32(ap + "nextn_predict_layers", 1);
  w.add_u32(ap + "context_length", 1024);
  w.add_u32(ap + "embedding_length", H);
  w.add_u32(ap + "attention.head_count", n_head);
  w.add_u32_arr(ap + "attention.head_count_kv", {0, 0, 1, 1});
  w.add_u32(ap + "attention.key_length", hd);
  w.add_u32(ap + "attention.value_length", hd);
  w.add_u32_arr(ap + "feed_forward_length", {dense_ff, 0, 0, 0});
  w.add_u32_arr(ap + "expert_feed_forward_length", {0, 0, exp_ff, exp_ff});
  w.add_u32(ap + "expert_count", E);
  w.add_u32(ap + "expert_used_count", K);
  w.add_u32(ap + "expert_shared_count", 1);
  w.add_f32(ap + "expert_weights_scale", 3.16f);
  w.add_bool(ap + "expert_weights_norm", true);
  w.add_u32(ap + "expert_gating_func", 2);
  w.add_u32(ap + "moe_latent_size", D);
  w.add_str(ap + "router_bias_space", "score");
  w.add_u32(ap + "hyper_connection.count", S);
  w.add_u32(ap + "ssm.conv_kernel", ssm_k);
  w.add_u32(ap + "ssm.group_count", ssm_h);
  w.add_u32(ap + "ssm.state_size", ssm_d);
  w.add_u32(ap + "ssm.time_step_rank", ssm_h);
  w.add_u32(ap + "ssm.inner_size", ssm_inner);
  w.add_u32(ap + "attention.indexer.head_count", ix_h);
  w.add_u32(ap + "attention.indexer.key_length", ix_d);
  w.add_u32(ap + "attention.indexer.top_k", static_cast<uint32_t>(indexer_top_k));
  w.add_f32(ap + "attention.layer_norm_rms_epsilon", 1e-5f);
  w.add_f32(ap + "attention.layer_norm_epsilon", 1e-6f);
  w.add_f32(ap + "rope.freq_base", 10000.0f);
  w.add_u32(ap + "vocab_size", static_cast<uint32_t>(n_vocab));

  w.add_str("tokenizer.ggml.model", "gpt2");
  w.add_str("tokenizer.ggml.pre", "tekken-num3");
  w.add_str_arr("tokenizer.ggml.tokens", tokens);
  w.add_i32_arr("tokenizer.ggml.token_type", types);
  w.add_str_arr("tokenizer.ggml.merges", {"h e", "l l", "l o"});
  w.add_u32("tokenizer.ggml.unknown_token_id", static_cast<uint32_t>(id_unk));
  w.add_u32("tokenizer.ggml.bos_token_id", static_cast<uint32_t>(id_bos));
  w.add_u32("tokenizer.ggml.eos_token_id", static_cast<uint32_t>(id_eos));
  w.add_u32("tokenizer.ggml.padding_token_id", static_cast<uint32_t>(id_pad));
  w.add_bool("tokenizer.ggml.add_bos_token", true);
  w.add_bool("tokenizer.ggml.add_eos_token", false);
  w.add_str("tokenizer.chat_template",
            "{{- bos_token -}}"
            "{%- for message in messages -%}"
            "{%- if message['role'] == 'user' -%}[INST]{{ message['content'] }}[/INST]"
            "{%- elif message['role'] == 'assistant' -%}{{ message['content'] }}{{- eos_token -}}"
            "{%- endif -%}{%- endfor -%}");

  SplitMix64 rng(seed);
  auto rand_vec = [&](size_t n, float scale) {
    std::vector<float> v(n);
    for (size_t i = 0; i < n; ++i) v[i] = rng.uniform(-scale, scale);
    return v;
  };
  auto norm_vec = [&](size_t n) {
    std::vector<float> v(n);
    for (size_t i = 0; i < n; ++i) v[i] = rng.uniform(0.85f, 1.15f);
    return v;
  };
  auto hc_read_vec = [&]() {
    return std::vector<float>{0.5f, 0.3f, 0.2f};
  };
  auto hc_write_vec = [&]() {
    return std::vector<float>{0.4f, 0.35f, 0.25f};
  };
  auto hc_mix_mat = [&]() {
    return std::vector<float>{0.85f, 0.10f, 0.05f,
                              0.08f, 0.84f, 0.08f,
                              0.05f, 0.10f, 0.85f};
  };

  w.add_tensor_bf16("token_embd.weight", {H, static_cast<uint64_t>(n_vocab)}, rand_vec(static_cast<size_t>(H) * n_vocab, 0.35f));
  w.add_tensor_bf16("output.weight", {H, static_cast<uint64_t>(n_vocab)}, rand_vec(static_cast<size_t>(H) * n_vocab, 0.15f));
  w.add_tensor_f32("output_norm.weight", {H}, norm_vec(H));
  w.add_tensor_f32("hc_head_read.weight", {S}, hc_read_vec());

  // Layers 0..2 body
  for (int l = 0; l < 3; ++l) {
    const std::string p = "blk." + std::to_string(l) + ".";
    const bool is_mqa = (l == 2);
    w.add_tensor_f32(p + "attn_norm.weight", {H}, norm_vec(H));
    w.add_tensor_f32(p + "hc_attn_read.weight", {S}, hc_read_vec());
    w.add_tensor_f32(p + "hc_attn_write.weight", {S}, hc_write_vec());
    w.add_tensor_f32(p + "hc_attn_mix.weight", {S, S}, hc_mix_mat());

    if (!is_mqa) {
      w.add_tensor_bf16(p + "attn_q.weight", {H, ssm_h * ssm_d}, rand_vec(static_cast<size_t>(H) * ssm_h * ssm_d, 0.12f));
      w.add_tensor_bf16(p + "attn_k.weight", {H, ssm_h * ssm_d * ssm_r}, rand_vec(static_cast<size_t>(H) * ssm_h * ssm_d * ssm_r, 0.12f));
      w.add_tensor_bf16(p + "attn_v.weight", {H, ssm_inner * ssm_r}, rand_vec(static_cast<size_t>(H) * ssm_inner * ssm_r, 0.12f));
      w.add_tensor_bf16(p + "attn_output.weight", {ssm_inner, H}, rand_vec(static_cast<size_t>(ssm_inner) * H, 0.12f));
      w.add_tensor_bf16(p + "attn_gate.weight", {H, ssm_inner}, rand_vec(static_cast<size_t>(H) * ssm_inner, 0.12f));
      w.add_tensor_f32(p + "ssm_conv1d.weight", {ssm_k, channels}, rand_vec(static_cast<size_t>(ssm_k) * channels, 0.25f));
      w.add_tensor_bf16(p + "ssm_alpha.weight", {H, ssm_h}, rand_vec(static_cast<size_t>(H) * ssm_h, 0.15f));
      w.add_tensor_bf16(p + "ssm_beta.weight", {H, ssm_h * ssm_r}, rand_vec(static_cast<size_t>(H) * ssm_h * ssm_r, 0.15f));
      std::vector<float> sa(ssm_h);
      for (int i = 0; i < ssm_h; ++i) sa[static_cast<size_t>(i)] = -rng.uniform(0.5f, 1.5f);
      w.add_tensor_f32(p + "ssm_a.weight", {ssm_h}, sa);
      w.add_tensor_f32(p + "ssm_dt.bias", {ssm_h}, rand_vec(ssm_h, 0.2f));
      w.add_tensor_f32(p + "ssm_norm.weight", {ssm_inner}, norm_vec(ssm_inner));
    } else {
      w.add_tensor_bf16(p + "attn_q.weight", {H, n_head * hd}, rand_vec(static_cast<size_t>(H) * n_head * hd, 0.12f));
      w.add_tensor_bf16(p + "attn_k.weight", {H, hd}, rand_vec(static_cast<size_t>(H) * hd, 0.12f));
      w.add_tensor_bf16(p + "attn_v.weight", {H, hd}, rand_vec(static_cast<size_t>(H) * hd, 0.12f));
      w.add_tensor_bf16(p + "attn_output.weight", {n_head * hd, H}, rand_vec(static_cast<size_t>(n_head * hd) * H, 0.12f));
      w.add_tensor_f32(p + "indexer.q_norm.weight", {H}, norm_vec(H));
      w.add_tensor_f32(p + "indexer.q_norm.bias", {H}, rand_vec(H, 0.05f));
      w.add_tensor_f32(p + "indexer.k_norm.weight", {ix_d}, norm_vec(ix_d));
      w.add_tensor_f32(p + "indexer.k_norm.bias", {ix_d}, rand_vec(ix_d, 0.05f));
      w.add_tensor_bf16(p + "indexer.attn_q_b.weight", {H, ix_h * ix_d}, rand_vec(static_cast<size_t>(H) * ix_h * ix_d, 0.15f));
      w.add_tensor_bf16(p + "indexer.attn_k.weight", {H, ix_d}, rand_vec(static_cast<size_t>(H) * ix_d, 0.15f));
      w.add_tensor_f32(p + "indexer.proj.weight", {H, ix_h}, rand_vec(static_cast<size_t>(H) * ix_h, 0.25f));
    }

    if (l == 0) {
      w.add_tensor_f32(p + "ffn_norm.weight", {H}, norm_vec(H));
      w.add_tensor_f32(p + "hc_ffn_read.weight", {S}, hc_read_vec());
      w.add_tensor_f32(p + "hc_ffn_write.weight", {S}, hc_write_vec());
      w.add_tensor_f32(p + "hc_ffn_mix.weight", {S, S}, hc_mix_mat());
      w.add_tensor_bf16(p + "ffn_up.weight", {H, dense_ff}, rand_vec(static_cast<size_t>(H) * dense_ff, 0.12f));
      w.add_tensor_bf16(p + "ffn_down.weight", {dense_ff, H}, rand_vec(static_cast<size_t>(dense_ff) * H, 0.12f));
    } else if (l == 2) {
      w.add_tensor_f32(p + "ffn_norm.weight", {H}, norm_vec(H));
      w.add_tensor_f32(p + "hc_ffn_read.weight", {S}, hc_read_vec());
      w.add_tensor_f32(p + "hc_ffn_write.weight", {S}, hc_write_vec());
      w.add_tensor_f32(p + "hc_ffn_mix.weight", {S, S}, hc_mix_mat());
      w.add_tensor_f32(p + "hc_moe_read.weight", {S}, hc_read_vec());
      w.add_tensor_f32(p + "ffn_pre_exp_norm.weight", {H}, norm_vec(H));
      w.add_tensor_f32(p + "ffn_gate_inp.weight", {H, E}, rand_vec(static_cast<size_t>(H) * E, 0.2f));
      w.add_tensor_f32(p + "exp_probs_b.bias", {E}, rand_vec(E, 0.1f));
      w.add_tensor_bf16(p + "ffn_latent_down.weight", {H, D}, rand_vec(static_cast<size_t>(H) * D, 0.15f));
      w.add_tensor_bf16(p + "ffn_latent_up.weight", {D, H}, rand_vec(static_cast<size_t>(D) * H, 0.15f));
      w.add_tensor_f32(p + "ffn_routed_norm.weight", {D}, norm_vec(D));
      auto up_exps = rand_vec(static_cast<size_t>(D) * exp_ff * E, 0.2f);
      auto dn_exps = rand_vec(static_cast<size_t>(exp_ff) * D * E, 0.2f);
      if (use_mxfp4_experts) {
        w.add_tensor_mxfp4(p + "ffn_up_exps.weight", {D, exp_ff, E}, up_exps);
        w.add_tensor_mxfp4(p + "ffn_down_exps.weight", {exp_ff, D, E}, dn_exps);
      } else {
        w.add_tensor_bf16(p + "ffn_up_exps.weight", {D, exp_ff, E}, up_exps);
        w.add_tensor_bf16(p + "ffn_down_exps.weight", {exp_ff, D, E}, dn_exps);
      }
      w.add_tensor_bf16(p + "ffn_up_shexp.weight", {H, exp_ff}, rand_vec(static_cast<size_t>(H) * exp_ff, 0.12f));
      w.add_tensor_bf16(p + "ffn_down_shexp.weight", {exp_ff, H}, rand_vec(static_cast<size_t>(exp_ff) * H, 0.12f));
    }
  }

  // Complete 27-tensor embedded MTP layer at blk.3 (MQA+DSA + Latent Shortcut MoE)
  {
    const std::string mp = "blk.3.";
    w.add_tensor_f32(mp + "nextn.enorm.weight", {H}, norm_vec(H));
    w.add_tensor_f32(mp + "nextn.hnorm.weight", {H}, norm_vec(H));
    w.add_tensor_f32(mp + "nextn.shared_head_norm.weight", {H}, norm_vec(H));
    w.add_tensor_bf16(mp + "nextn.eh_proj.weight", {2 * H, H}, rand_vec(static_cast<size_t>(2 * H) * H, 0.10f));
    w.add_tensor_f32(mp + "attn_norm.weight", {H}, norm_vec(H));
    w.add_tensor_bf16(mp + "attn_q.weight", {H, n_head * hd}, rand_vec(static_cast<size_t>(H) * n_head * hd, 0.12f));
    w.add_tensor_bf16(mp + "attn_k.weight", {H, hd}, rand_vec(static_cast<size_t>(H) * hd, 0.12f));
    w.add_tensor_bf16(mp + "attn_v.weight", {H, hd}, rand_vec(static_cast<size_t>(H) * hd, 0.12f));
    w.add_tensor_bf16(mp + "attn_output.weight", {n_head * hd, H}, rand_vec(static_cast<size_t>(n_head * hd) * H, 0.12f));
    w.add_tensor_f32(mp + "indexer.q_norm.weight", {H}, norm_vec(H));
    w.add_tensor_f32(mp + "indexer.q_norm.bias", {H}, rand_vec(H, 0.05f));
    w.add_tensor_f32(mp + "indexer.k_norm.weight", {ix_d}, norm_vec(ix_d));
    w.add_tensor_f32(mp + "indexer.k_norm.bias", {ix_d}, rand_vec(ix_d, 0.05f));
    w.add_tensor_bf16(mp + "indexer.attn_q_b.weight", {H, ix_h * ix_d}, rand_vec(static_cast<size_t>(H) * ix_h * ix_d, 0.15f));
    w.add_tensor_bf16(mp + "indexer.attn_k.weight", {H, ix_d}, rand_vec(static_cast<size_t>(H) * ix_d, 0.15f));
    w.add_tensor_f32(mp + "indexer.proj.weight", {H, ix_h}, rand_vec(static_cast<size_t>(H) * ix_h, 0.25f));
    w.add_tensor_f32(mp + "ffn_norm.weight", {H}, norm_vec(H));
    w.add_tensor_f32(mp + "ffn_pre_exp_norm.weight", {H}, norm_vec(H));
    w.add_tensor_f32(mp + "ffn_gate_inp.weight", {H, E}, rand_vec(static_cast<size_t>(H) * E, 0.2f));
    w.add_tensor_f32(mp + "exp_probs_b.bias", {E}, rand_vec(E, 0.1f));
    w.add_tensor_bf16(mp + "ffn_latent_down.weight", {H, D}, rand_vec(static_cast<size_t>(H) * D, 0.15f));
    w.add_tensor_bf16(mp + "ffn_latent_up.weight", {D, H}, rand_vec(static_cast<size_t>(D) * H, 0.15f));
    w.add_tensor_f32(mp + "ffn_routed_norm.weight", {D}, norm_vec(D));
    auto mtp_up = rand_vec(static_cast<size_t>(D) * exp_ff * E, 0.2f);
    auto mtp_dn = rand_vec(static_cast<size_t>(exp_ff) * D * E, 0.2f);
    if (use_mxfp4_experts) {
      w.add_tensor_mxfp4(mp + "ffn_up_exps.weight", {D, exp_ff, E}, mtp_up);
      w.add_tensor_mxfp4(mp + "ffn_down_exps.weight", {exp_ff, D, E}, mtp_dn);
    } else {
      w.add_tensor_bf16(mp + "ffn_up_exps.weight", {D, exp_ff, E}, mtp_up);
      w.add_tensor_bf16(mp + "ffn_down_exps.weight", {exp_ff, D, E}, mtp_dn);
    }
    w.add_tensor_bf16(mp + "ffn_up_shexp.weight", {H, exp_ff}, rand_vec(static_cast<size_t>(H) * exp_ff, 0.12f));
    w.add_tensor_bf16(mp + "ffn_down_shexp.weight", {exp_ff, H}, rand_vec(static_cast<size_t>(exp_ff) * H, 0.12f));
  }

  w.write(path);
}

}  // namespace vx::nemochonk
