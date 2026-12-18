#pragma once
// S1 layer kernels besides the GEMV: embedding, HC mixing, GDN, QSA (+ indexer), MoE routing / plan / pull / experts /
// combine, PLE, head argmax, timing stamps. Every kernel works on window rows (row -> request indirection through
// exec::RequestSlot) and computes each row on its own, with fixed reduction orders (batch invariant).
// The arithmetic follows src/ref/ref_model.cpp (the CPU reference) step by step; where a borrowed piece shaped the
// code, the comment above the kernel names its provenance.
#include <cstdlib>
#include <mutex>

#include "core/kv_mode.h"
#include "exec/window.h"
#include "exec/work.h"
#include "kern/gemv.cuh"
#include "kern/registry.h"
#include "kern/kv_q8.cuh"
#include "kern/kv_q4.cuh"

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ != 700) && (__CUDA_ARCH__ != 800) && (__CUDA_ARCH__ != 900) && (__CUDA_ARCH__ != 1000)
#define VX_ARCH_SLOW_FP64 1
#else
#define VX_ARCH_SLOW_FP64 0
#endif

namespace vx::kern {

static __constant__ int d_fast_fp32_math = 0;

inline bool fast_fp32_math_env_on() {
  const char* s = std::getenv("VX_FAST_FP32_MATH");
  return !s || !*s || std::atoi(s) != 0;
}

inline void set_fast_fp32_math_device(bool enable) {
  int n_dev = 0;
  if (cudaGetDeviceCount(&n_dev) == cudaSuccess && n_dev > 0) {
    const int v = enable ? 1 : 0;
    (void)cudaMemcpyToSymbol(d_fast_fp32_math, &v, sizeof(int));
  }
  (void)cudaGetLastError();
}

__device__ __forceinline__ bool use_fast_fp32_math(int fast_fp32) {
#if VX_ARCH_SLOW_FP64
  return fast_fp32 >= 0 ? (fast_fp32 != 0) : (d_fast_fp32_math != 0);
#else
  (void)fast_fp32;
  return false;
#endif
}

using exec::RequestSlot;
using exec::Row;
using exec::WindowHeader;

// KV element types dispatched by KvMode at host launch time (zero runtime branches in device kernels).
__device__ __forceinline__ void kv_put(float& d, float x) { d = x; }
__device__ __forceinline__ void kv_put(__half& d, float x) { d = __float2half_rn(x); }
__device__ __forceinline__ float kv_get(float x) { return x; }
__device__ __forceinline__ float kv_get(__half x) { return __half2float(x); }

template <KvMode KM>
struct KvTypes;
template <>
struct KvTypes<KvMode::F16> {
  using k_t = __half;
  using v_t = __half;
  static constexpr bool k_is_int8 = false, k_is_q4 = false, k_is_quantized = false;
  static constexpr bool v_is_int8 = false, v_is_q4 = false, v_is_quantized = false;
  static constexpr bool is_int8 = false;
  static constexpr bool is_q4 = false;
  static constexpr bool is_quantized = false;
};
template <>
struct KvTypes<KvMode::K32V16> {
  using k_t = float;
  using v_t = __half;
  static constexpr bool k_is_int8 = false, k_is_q4 = false, k_is_quantized = false;
  static constexpr bool v_is_int8 = false, v_is_q4 = false, v_is_quantized = false;
  static constexpr bool is_int8 = false;
  static constexpr bool is_q4 = false;
  static constexpr bool is_quantized = false;
};
template <>
struct KvTypes<KvMode::F32> {
  using k_t = float;
  using v_t = float;
  static constexpr bool k_is_int8 = false, k_is_q4 = false, k_is_quantized = false;
  static constexpr bool v_is_int8 = false, v_is_q4 = false, v_is_quantized = false;
  static constexpr bool is_int8 = false;
  static constexpr bool is_q4 = false;
  static constexpr bool is_quantized = false;
};
template <>
struct KvTypes<KvMode::Int8> {
  using k_t = int8_t;
  using v_t = int8_t;
  static constexpr bool k_is_int8 = true, k_is_q4 = false, k_is_quantized = true;
  static constexpr bool v_is_int8 = true, v_is_q4 = false, v_is_quantized = true;
  static constexpr bool is_int8 = true;
  static constexpr bool is_q4 = false;
  static constexpr bool is_quantized = true;
};
template <>
struct KvTypes<KvMode::Q4> {
  using k_t = uint8_t;
  using v_t = uint8_t;
  static constexpr bool k_is_int8 = false, k_is_q4 = true, k_is_quantized = true;
  static constexpr bool v_is_int8 = false, v_is_q4 = true, v_is_quantized = true;
  static constexpr bool is_int8 = false;
  static constexpr bool is_q4 = true;
  static constexpr bool is_quantized = true;
};
template <>
struct KvTypes<KvMode::K16V8> {
  using k_t = __half;
  using v_t = int8_t;
  static constexpr bool k_is_int8 = false, k_is_q4 = false, k_is_quantized = false;
  static constexpr bool v_is_int8 = true, v_is_q4 = false, v_is_quantized = true;
  static constexpr bool is_int8 = false;
  static constexpr bool is_q4 = false;
  static constexpr bool is_quantized = true;
};
template <>
struct KvTypes<KvMode::K8V4> {
  using k_t = int8_t;
  using v_t = uint8_t;
  static constexpr bool k_is_int8 = true, k_is_q4 = false, k_is_quantized = true;
  static constexpr bool v_is_int8 = false, v_is_q4 = true, v_is_quantized = true;
  static constexpr bool is_int8 = false;
  static constexpr bool is_q4 = false;
  static constexpr bool is_quantized = true;
};

inline constexpr uint32_t kv_format_of(KvMode m) {
  return kv_format(kv_k_type_id(m), kv_v_type_id(m));
}

using k_t = typename KvTypes<kDefaultKvMode>::k_t;
using v_t = typename KvTypes<kDefaultKvMode>::v_t;
inline constexpr uint32_t kKvKFormat = kv_k_type_id(kDefaultKvMode);
inline constexpr uint32_t kKvVFormat = kv_v_type_id(kDefaultKvMode);
inline constexpr uint32_t kKvFormat = kv_format_of(kDefaultKvMode);

// Per-model shapes the kernels need (qwen4exp values come from the GGUF metadata at load).
struct Dims {
  int H = 2560, HC = 4, HCH = 10240;
  int conv_dim = 10240, k_heads = 16, v_heads = 48, kd = 128, vd = 128;
  int q_heads = 24, kv_heads = 2, hd = 256, ix_heads = 4, ix_dim = 128, ix_ratio = 4, ix_top_blocks = 512, rot = 64;
  int n_expert = 512, n_used = 10, ff = 640;
  float eps = 1e-6f;
  int vocab = 248320;
  int page = 64;           // KV page size (tokens)
  int max_pages = 0;       // pages per request per QSA layer
  int max_blocks = 0;      // indexer blocks per request (max_context / ix_ratio)
};

// Request state pools (device). Element offsets are computed from the slot numbers in RequestSlot.
struct Pools {
  float* gdn_state = nullptr;   // [slot][gdn layer][v_heads][kd][vd]
  __half* gdn_state_f16 = nullptr;  // opt-in (--opt-in gdn-fp16): IEEE FP16 S1 decode GDN state (default nullptr)
  float* gdn_conv = nullptr;    // [slot][gdn layer][3][conv_dim], oldest first
  float* ple_hist = nullptr;    // [slot][9][HCH] ring indexed by position % 9
  float* raw_keys = nullptr;    // [slot][qsa layer][4][ix_dim] ring indexed by position % 4
  void* k = nullptr;            // [qsa layer][vram page id][page][kv_heads][hd]
  void* v = nullptr;            // same layout
  __half* k_scale = nullptr;    // Int8/K8V4: fp16 scale/64; Q4: uint8 E4M3 scale/16
  __half* v_scale = nullptr;    // Int8/K16V8: fp16 scale/64; Q4/K8V4: uint8 E4M3 scale/16
  uint32_t* k_qjl = nullptr;    // KvMode::Q4 TurboQuant 1-bit QJL K residual sidecar (9 uint32_t/head; nullptr = off)
  // Optional active KvTier::Ram overflow pool (pinned zero-copy mapped host RAM; nullptr when inactive):
  // Physical pages [0, n_vram_pages) live in VRAM (`k`/`v`); [n_vram_pages, n_pages_total) live in RAM (`k_ram`/`v_ram`).
  // `pooled` (QSA indexer keys) stays 100% in VRAM for all `n_pages_total` pages so top-k scoring runs at full HBM speed.
  void* k_ram = nullptr;
  void* v_ram = nullptr;
  __half* k_scale_ram = nullptr;
  __half* v_scale_ram = nullptr;
  uint32_t* k_qjl_ram = nullptr;
  float* pooled = nullptr;      // [qsa layer][page id][page / ix_ratio][ix_dim] (always VRAM, stride = n_pages_total)
  const int32_t* block_table = nullptr;
  int64_t n_pages_total = 0;    // total pages per QSA layer (VRAM + RAM)
  int64_t n_vram_pages = 0;     // VRAM pages per QSA layer (0 => n_pages_total)
  int64_t n_ram_pages = 0;      // RAM overflow pages per QSA layer (0 => disabled)
  int n_gdn = 36, n_qsa = 12;
  int window_blocks = 0;        // > 0: only score the last window_blocks indexer blocks (MTP prefill window)
  KvMode kv_mode = kDefaultKvMode;
  // Multimodal 3D interleaved M-RoPE (Qwen4 / Qwen3-VL): zero-overhead when mrope_pos == nullptr and slot_rope_delta[req] == 0.
  const int32_t* slot_rope_delta = nullptr;  // [max_slots] per-request decode RoPE offset
  const int32_t* mrope_pos = nullptr;        // optional [3 * mrope_len] (T, H, W) during multimodal prefill
  int32_t mrope_req = -1;                    // request slot owning mrope_pos (-1 = inactive)
  int32_t mrope_base = 0;                    // first KV position covered by mrope_pos
  int32_t mrope_len = 0;                     // number of KV positions covered by mrope_pos
  int32_t mrope_prev_delta = 0;              // RoPE delta for positions < mrope_base (multi-turn boundary)
  int32_t mrope_sec[3] = {11, 11, 10};       // Qwen4 interleaved M-RoPE sections [T, H, W]

  __host__ __device__ __forceinline__ int64_t vram_pages_stride() const {
    return n_vram_pages > 0 ? n_vram_pages : n_pages_total;
  }
  __host__ __device__ __forceinline__ bool is_ram_page(int page_id) const {
    return k_ram != nullptr && n_ram_pages > 0 && page_id >= vram_pages_stride();
  }
  template <class T>
  __host__ __device__ __forceinline__ T* k_as() const { return static_cast<T*>(k); }
  template <class T>
  __host__ __device__ __forceinline__ T* v_as() const { return static_cast<T*>(v); }
  template <class T>
  __host__ __device__ __forceinline__ T* k_tier_as(bool is_ram) const { return static_cast<T*>(is_ram ? k_ram : k); }
  template <class T>
  __host__ __device__ __forceinline__ T* v_tier_as(bool is_ram) const { return static_cast<T*>(is_ram ? v_ram : v); }
  __host__ __device__ __forceinline__ __half* k_scale_tier(bool is_ram) const { return is_ram ? k_scale_ram : k_scale; }
  __host__ __device__ __forceinline__ __half* v_scale_tier(bool is_ram) const { return is_ram ? v_scale_ram : v_scale; }
  __host__ __device__ __forceinline__ uint8_t* k_scale_u8() const { return reinterpret_cast<uint8_t*>(k_scale); }
  __host__ __device__ __forceinline__ uint8_t* v_scale_u8() const { return reinterpret_cast<uint8_t*>(v_scale); }
  __host__ __device__ __forceinline__ uint8_t* k_scale_u8_tier(bool is_ram) const {
    return reinterpret_cast<uint8_t*>(is_ram ? k_scale_ram : k_scale);
  }
  __host__ __device__ __forceinline__ uint8_t* v_scale_u8_tier(bool is_ram) const {
    return reinterpret_cast<uint8_t*>(is_ram ? v_scale_ram : v_scale);
  }
  __host__ __device__ __forceinline__ uint32_t* k_qjl_tier(bool is_ram) const { return is_ram ? k_qjl_ram : k_qjl; }
  __host__ __device__ __forceinline__ int k_elem_bytes() const { return kv_k_bytes(kv_mode); }
  __host__ __device__ __forceinline__ int v_elem_bytes() const { return kv_v_bytes(kv_mode); }
};

__device__ __forceinline__ int64_t kv_index(const Dims& d, const Pools& p, int ql, int page_id, int t_in_page, int head) {
  const int64_t np = p.vram_pages_stride();
  return (((static_cast<int64_t>(ql) * np + page_id) * d.page + t_in_page) * d.kv_heads + head) * d.hd;
}

__device__ __forceinline__ int64_t kv_base_ram(const Dims& d, const Pools& p, int ql, int head) {
  return ((static_cast<int64_t>(ql) * p.n_ram_pages) * d.page * d.kv_heads + head) * d.hd;
}

__device__ __forceinline__ int64_t kv_index_tier(const Dims& d, const Pools& p, int ql, int page_id, int t_in_page,
                                                 int head, bool& is_ram) {
  is_ram = p.is_ram_page(page_id);
  const int64_t np = is_ram ? p.n_ram_pages : p.vram_pages_stride();
  const int64_t pid = is_ram ? (static_cast<int64_t>(page_id) - p.vram_pages_stride()) : static_cast<int64_t>(page_id);
  return (((static_cast<int64_t>(ql) * np + pid) * d.page + t_in_page) * d.kv_heads + head) * d.hd;
}

__device__ __forceinline__ int64_t kv_encode_off(int64_t off, bool is_ram) { return is_ram ? ~off : off; }

__device__ __forceinline__ int64_t kv_decode_off(const Pools& p, int64_t enc, bool& is_ram) {
  is_ram = (p.k_ram != nullptr) && (enc < 0);
  return is_ram ? ~enc : enc;
}

// KV block-table entry -> VRAM page (exec::kv_entry encoding; S1 places every block in VRAM).
__device__ __forceinline__ int page_of(int32_t e) { return static_cast<int>(exec::kv_slot(static_cast<uint32_t>(e))); }
// row group holding row r (groups cover the rows in order): binary search in the window's group table
__device__ __forceinline__ int group_of(const exec::RowGroup* g, int n, int r) {
  int lo = 0, hi = n - 1;
  while (lo < hi) {
    const int mid = (lo + hi + 1) / 2;
    if (g[mid].first <= r) lo = mid;
    else hi = mid - 1;
  }
  return lo;
}

// Test hook: dequantize `rows` rows of n elements (vx gpu-kcheck compares these bits with src/quant/dequant.cpp).
[[maybe_unused]] static __global__ void deq_rows_kernel(int type, const uint8_t* w, int64_t row_bytes, int n, float* out) {
  const int r = blockIdx.x;
  for (int g = threadIdx.x; g < n / 32; g += blockDim.x) {
    float y[32];
    deq32_rt(type, w + static_cast<int64_t>(r) * row_bytes, g, y);
    for (int j = 0; j < 32; ++j) out[static_cast<int64_t>(r) * n + 32 * g + j] = y[j];
  }
}

// ---- embedding: the host copies each row's raw token_embd row into the window input; dequantize + 4 streams ------
// The row is dequantised into shared memory first and the HC copies written with consecutive threads
// (avoids 32-sector uncoalesced warp stores); rows above kEmbedSmem keep the loop.
inline constexpr int kEmbedSmem = 4096;
[[maybe_unused]] static __global__ void embed_kernel(const WindowHeader* hdr, int type, const uint8_t* raw, int64_t raw_stride, Dims d, float* hyper,
                                                     int32_t* d_pruned = nullptr,
                                                     const float* vis_emb = nullptr, const int32_t* vis_idx = nullptr) {
  __shared__ float ys[kEmbedSmem];
  const int r = blockIdx.x;
  if (d_pruned && threadIdx.x == 0) d_pruned[r] = 0;
  if (r >= hdr->n_rows) return;
  if (vis_emb && vis_idx) {
    const int vi = vis_idx[r];
    if (vi >= 0) {
      const float* src = vis_emb + static_cast<int64_t>(vi) * d.H;
      float* out = hyper + static_cast<int64_t>(r) * d.HCH;
      for (int s = 0; s < d.HC; ++s)
        for (int i = threadIdx.x; i < d.H; i += blockDim.x) out[s * d.H + i] = src[i];
      return;
    }
  }
  if (d.H <= kEmbedSmem) {
    for (int g = threadIdx.x; g < d.H / 32; g += blockDim.x) {
      float y[32];
      deq32_rt(type, raw + r * raw_stride, g, y);
#pragma unroll
      for (int j = 0; j < 32; ++j) ys[32 * g + j] = y[j];
    }
    __syncthreads();
    float* out = hyper + static_cast<int64_t>(r) * d.HCH;
    for (int s = 0; s < d.HC; ++s)
      for (int i = threadIdx.x; i < d.H; i += blockDim.x) out[s * d.H + i] = ys[i];
    return;
  }
  for (int g = threadIdx.x; g < d.H / 32; g += blockDim.x) {
    float y[32];
    deq32_rt(type, raw + r * raw_stride, g, y);
    for (int s = 0; s < d.HC; ++s)
      for (int j = 0; j < 32; ++j) hyper[static_cast<int64_t>(r) * d.HCH + s * d.H + 32 * g + j] = y[j];
  }
}

// ---- HC mixing (ref: hc_mix) ------------------------------------------------------------------------------------
// normed = RMSNorm per stream (group H) x w
[[maybe_unused]] static __global__ void __launch_bounds__(256) hc_norm_kernel(const WindowHeader* hdr, const float* hyper, const float* w, Dims d,
                                                      float* normed) {
  __shared__ float sh[32];
  const int s = blockIdx.x, r = blockIdx.y;
  if (r >= hdr->n_rows) return;
  const float* x = hyper + static_cast<int64_t>(r) * d.HCH + s * d.H;
  float* y = normed + static_cast<int64_t>(r) * d.HCH + s * d.H;
  const float* ws = w + s * d.H;
  float ss = 0.f;
  if ((d.H & 3) == 0) {
    const int n4 = d.H >> 2;
    for (int i4 = threadIdx.x; i4 < n4; i4 += blockDim.x) {
      const float4 v = __ldg(reinterpret_cast<const float4*>(x) + i4);
      ss = fmaf(v.x, v.x, ss);
      ss = fmaf(v.y, v.y, ss);
      ss = fmaf(v.z, v.z, ss);
      ss = fmaf(v.w, v.w, ss);
    }
    ss = block_sum(ss, sh);
    const float rr = 1.f / sqrtf(ss / static_cast<float>(d.H) + d.eps);
    for (int i4 = threadIdx.x; i4 < n4; i4 += blockDim.x) {
      const float4 v = __ldg(reinterpret_cast<const float4*>(x) + i4);
      const float4 wv = __ldg(reinterpret_cast<const float4*>(ws) + i4);
      reinterpret_cast<float4*>(y)[i4] = make_float4(v.x * rr * wv.x, v.y * rr * wv.y, v.z * rr * wv.z, v.w * rr * wv.w);
    }
    return;
  }
  for (int i = threadIdx.x; i < d.H; i += blockDim.x) ss = fmaf(x[i], x[i], ss);
  ss = block_sum(ss, sh);
  const float rr = 1.f / sqrtf(ss / static_cast<float>(d.H) + d.eps);
  for (int i = threadIdx.x; i < d.H; i += blockDim.x) y[i] = x[i] * rr * ws[i];
}
// TP-sharded HC RMSNorm: norms streams [s0, s0 + s_local) and packs compactly into normed [R, s_local * H]
[[maybe_unused]] static __global__ void __launch_bounds__(256) hc_norm_shard_kernel(
    const WindowHeader* hdr, const float* hyper, const float* w, Dims d, int s0, int s_local, float* normed) {
  __shared__ float sh[32];
  const int ls = blockIdx.x, r = blockIdx.y;
  if (r >= hdr->n_rows || ls >= s_local) return;
  const int s = s0 + ls;
  const float* x = hyper + static_cast<int64_t>(r) * d.HCH + s * d.H;
  float ss = 0.f;
  for (int i = threadIdx.x; i < d.H; i += blockDim.x) ss = fmaf(x[i], x[i], ss);
  ss = block_sum(ss, sh);
  const float rr = 1.f / sqrtf(ss / static_cast<float>(d.H) + d.eps);
  float* y = normed + (static_cast<int64_t>(r) * s_local + ls) * d.H;
  for (int i = threadIdx.x; i < d.H; i += blockDim.x) y[i] = x[i] * rr * w[s * d.H + i];
}
// mixed = sum_s sigmoid(mw_s) * normed_s / HC
[[maybe_unused]] static __global__ void hc_mix_kernel(const WindowHeader* hdr, const float* mw, const float* normed, Dims d, float* mixed) {
  const int r = blockIdx.y, i = blockIdx.x * blockDim.x + threadIdx.x;
  if (r >= hdr->n_rows || i >= d.H) return;
  float m = 0.f;
  for (int s = 0; s < d.HC; ++s) {
    const int64_t k = static_cast<int64_t>(r) * d.HCH + s * d.H + i;
    m += sigmoid_f(mw[k]) * normed[k];
  }
  mixed[static_cast<int64_t>(r) * d.H + i] = m / static_cast<float>(d.HC);
}
// hyper_s += y * inj_s
[[maybe_unused]] static __global__ void inject_kernel(const WindowHeader* hdr, const float* y, const float* inj, Dims d, float* hyper) {
  const int r = blockIdx.y, i = blockIdx.x * blockDim.x + threadIdx.x;
  if (r >= hdr->n_rows || i >= d.H) return;
  const float v = y[static_cast<int64_t>(r) * d.H + i];
  for (int s = 0; s < d.HC; ++s) hyper[static_cast<int64_t>(r) * d.HCH + s * d.H + i] += v * inj[r * d.HC + s];
}

// ---- GDN ----------------------------------------------------------------------------------------------------------
// Causal depthwise conv (kernel 4) + SiLU over the committed history of the row's request, history shifted (commit),
// then L2 norm of the q and k heads (q also / sqrt(kd)). One block = 128 channels = one head of q, k or v.
// Shape after Strata gdn_conv_l2_multi_kernel (commit 8183c6b6, verify_kernels.cu, MIT (c) 2026 Niko1221 and the
// Strata contributors); history layout and order are the reference's. S1: rows start from the committed state only.
[[maybe_unused]] static __global__ void __launch_bounds__(128) gdn_conv_kernel(const WindowHeader* hdr, const Row* rows, const RequestSlot* slots,
                                                       Pools p, int gl, const float* qkv, const float* conv_w, Dims d,
                                                       float* out) {
  __shared__ float sh[32];
  const int r = blockIdx.y;
  if (r >= hdr->n_rows) return;
  const int c = blockIdx.x * 128 + threadIdx.x;
  const RequestSlot rs = slots[rows[r].req];
  float* hist = p.gdn_conv + (static_cast<int64_t>(rs.state) * p.n_gdn + gl) * 3 * d.conv_dim;
  const float x = qkv[static_cast<int64_t>(r) * d.conv_dim + c];
  const float h0 = hist[c], h1 = hist[d.conv_dim + c], h2 = hist[2 * d.conv_dim + c];
  float s = 0.f;
  s += conv_w[c * 4 + 0] * h0;
  s += conv_w[c * 4 + 1] * h1;
  s += conv_w[c * 4 + 2] * h2;
  s += conv_w[c * 4 + 3] * x;
  float y = silu_f(s);
  hist[c] = h1;
  hist[d.conv_dim + c] = h2;
  hist[2 * d.conv_dim + c] = x;
  const int nqk = 2 * d.k_heads;  // blocks holding q heads then k heads
  if (static_cast<int>(blockIdx.x) < nqk) {
    const float ss = block_sum(y * y, sh);
    y *= 1.f / sqrtf(ss + 1e-6f);
    if (static_cast<int>(blockIdx.x) < d.k_heads) y /= sqrtf(static_cast<float>(d.kd));
  }
  out[static_cast<int64_t>(r) * d.conv_dim + c] = y;
}

// Gated delta rule, one token per row: S *= exp(A softplus(a + dt)); delta = (v - S^T k) sigmoid(b); S += k delta^T;
// o = S^T q. Each head's 128 state columns are split over 4 blocks of 32 columns x 4 row groups; a thread keeps its 32
// state values in registers (read once, written once).
// Borrowed: block shape and register layout of Strata gdn_step_split_kernel (commit 8183c6b6, verify_kernels.cu,
// MIT (c) 2026 Niko1221 and the Strata contributors); operation order switched to the reference's (decay first).
[[maybe_unused]] static __global__ void __launch_bounds__(128) gdn_step_kernel(const WindowHeader* hdr, const Row* rows, const RequestSlot* slots,
                                                       Pools p, int gl, const float* conv_out, const float* a_in,
                                                       const float* b_in, const float* A, const float* dt_bias, Dims d,
                                                       float* o_out) {
  __shared__ float sk[128], sq[128];
  __shared__ float red[4][32];
  const int head = blockIdx.x, c0 = blockIdx.y * 32, r = blockIdx.z;
  if (r >= hdr->n_rows) return;
  const int lc = threadIdx.x, rg = threadIdx.y, tid = rg * 32 + lc, col = c0 + lc;
  const RequestSlot rs = slots[rows[r].req];
  const float* c = conv_out + static_cast<int64_t>(r) * d.conv_dim;
  const int kh = head % d.k_heads;  // value head h shares key head h % k_heads (GGUF tiled order, see ref)
  sq[tid] = c[kh * d.kd + tid];
  sk[tid] = c[d.k_heads * d.kd + kh * d.kd + tid];
  __syncthreads();
  const float v = c[2 * d.k_heads * d.kd + head * d.vd + col];
  const float beta = sigmoid_f(b_in[r * d.v_heads + head]);
  const float av = a_in[r * d.v_heads + head] + dt_bias[head];
  const float sp = av > 20.f ? av : log1pf(expf(av));
  const float decay = expf(A[head] * sp);
  float* S = p.gdn_state + ((static_cast<int64_t>(rs.state) * p.n_gdn + gl) * d.v_heads + head) * d.kd * d.vd;
  float s[32];
#pragma unroll
  for (int k = 0; k < 32; ++k) s[k] = sld(&S[(rg * 32 + k) * d.vd + col]) * decay;
  float kv = 0.f;
#pragma unroll
  for (int k = 0; k < 32; ++k) kv = fmaf(s[k], sk[rg * 32 + k], kv);
  red[rg][lc] = kv;
  __syncthreads();
  const float kvc = red[0][lc] + red[1][lc] + red[2][lc] + red[3][lc];
  const float delta = (v - kvc) * beta;
  float o = 0.f;
#pragma unroll
  for (int k = 0; k < 32; ++k) {
    s[k] = fmaf(sk[rg * 32 + k], delta, s[k]);
    o = fmaf(s[k], sq[rg * 32 + k], o);
  }
#pragma unroll
  for (int k = 0; k < 32; ++k) sst(&S[(rg * 32 + k) * d.vd + col], s[k]);
  __syncthreads();
  red[rg][lc] = o;
  __syncthreads();
  if (rg == 0) o_out[static_cast<int64_t>(r) * d.v_heads * d.vd + head * d.vd + col] = red[0][lc] + red[1][lc] + red[2][lc] + red[3][lc];
}

// Patch 9a: 1-warp COL_W=8 bitwise-identical gdn_step_kernel (0 __syncthreads(), 4-lane __shfl_sync; 192 CTAs under TP-4!)
[[maybe_unused]] static __global__ void __launch_bounds__(32, 8) gdn_step_w8_kernel(
    const WindowHeader* hdr, const Row* rows, const RequestSlot* slots, Pools p, int gl,
    const float* conv_out, const float* a_in, const float* b_in, const float* A, const float* dt_bias,
    Dims d, float* o_out) {
  __shared__ float sk[128], sq[128];
  const int head = blockIdx.x, c0 = blockIdx.y * 8, r = blockIdx.z;
  if (r >= hdr->n_rows) return;
  const int lane = threadIdx.x, lc = lane & 7, rg = lane >> 3, col = c0 + lc;
  const RequestSlot rs = slots[rows[r].req];
  const float* c = conv_out + static_cast<int64_t>(r) * d.conv_dim;
  const int kh = head % d.k_heads;
#pragma unroll
  for (int u = 0; u < 4; ++u) {
    sq[lane + u * 32] = c[kh * d.kd + lane + u * 32];
    sk[lane + u * 32] = c[d.k_heads * d.kd + kh * d.kd + lane + u * 32];
  }
  __syncwarp();
  const float v = c[2 * d.k_heads * d.kd + head * d.vd + col];
  const float beta = sigmoid_f(b_in[r * d.v_heads + head]);
  const float av = a_in[r * d.v_heads + head] + dt_bias[head];
  const float sp = av > 20.f ? av : log1pf(expf(av));
  const float decay = expf(A[head] * sp);
  float* S = p.gdn_state + ((static_cast<int64_t>(rs.state) * p.n_gdn + gl) * d.v_heads + head) * d.kd * d.vd;
  float s[32];
#pragma unroll
  for (int k = 0; k < 32; ++k) s[k] = sld(&S[(rg * 32 + k) * d.vd + col]) * decay;
  float kv = 0.f;
#pragma unroll
  for (int k = 0; k < 32; ++k) kv = fmaf(s[k], sk[rg * 32 + k], kv);
  const float kvc = __shfl_sync(0xffffffffu, kv, lc) + __shfl_sync(0xffffffffu, kv, lc + 8) +
                    __shfl_sync(0xffffffffu, kv, lc + 16) + __shfl_sync(0xffffffffu, kv, lc + 24);
  const float delta = (v - kvc) * beta;
  float o = 0.f;
#pragma unroll
  for (int k = 0; k < 32; ++k) {
    s[k] = fmaf(sk[rg * 32 + k], delta, s[k]);
    o = fmaf(s[k], sq[rg * 32 + k], o);
  }
#pragma unroll
  for (int k = 0; k < 32; ++k) sst(&S[(rg * 32 + k) * d.vd + col], s[k]);
  const float o0 = __shfl_sync(0xffffffffu, o, lc);
  const float o1 = __shfl_sync(0xffffffffu, o, lc + 8);
  const float o2 = __shfl_sync(0xffffffffu, o, lc + 16);
  const float o3 = __shfl_sync(0xffffffffu, o, lc + 24);
  if (rg == 0) o_out[static_cast<int64_t>(r) * d.v_heads * d.vd + head * d.vd + col] = o0 + o1 + o2 + o3;
}

[[maybe_unused]] static __global__ void __launch_bounds__(64, 6) gdn_step_w16_kernel(
    const WindowHeader* hdr, const Row* rows, const RequestSlot* slots, Pools p, int gl,
    const float* conv_out, const float* a_in, const float* b_in, const float* A, const float* dt_bias,
    Dims d, float* o_out) {
  __shared__ float sk[128], sq[128];
  __shared__ float red[4][16];
  const int head = blockIdx.x, c0 = blockIdx.y * 16, r = blockIdx.z;
  if (r >= hdr->n_rows) return;
  const int lc = threadIdx.x, rg = threadIdx.y, tid = rg * 16 + lc, col = c0 + lc;
  const RequestSlot rs = slots[rows[r].req];
  const float* c = conv_out + static_cast<int64_t>(r) * d.conv_dim;
  const int kh = head % d.k_heads;
  sq[tid] = c[kh * d.kd + tid];
  sq[tid + 64] = c[kh * d.kd + tid + 64];
  sk[tid] = c[d.k_heads * d.kd + kh * d.kd + tid];
  sk[tid + 64] = c[d.k_heads * d.kd + kh * d.kd + tid + 64];
  __syncthreads();
  const float v = c[2 * d.k_heads * d.kd + head * d.vd + col];
  const float beta = sigmoid_f(b_in[r * d.v_heads + head]);
  const float av = a_in[r * d.v_heads + head] + dt_bias[head];
  const float sp = av > 20.f ? av : log1pf(expf(av));
  const float decay = expf(A[head] * sp);
  float* S = p.gdn_state + ((static_cast<int64_t>(rs.state) * p.n_gdn + gl) * d.v_heads + head) * d.kd * d.vd;
  float s[32];
#pragma unroll
  for (int k = 0; k < 32; ++k) s[k] = sld(&S[(rg * 32 + k) * d.vd + col]) * decay;
  float kv = 0.f;
#pragma unroll
  for (int k = 0; k < 32; ++k) kv = fmaf(s[k], sk[rg * 32 + k], kv);
  red[rg][lc] = kv;
  __syncthreads();
  const float kvc = red[0][lc] + red[1][lc] + red[2][lc] + red[3][lc];
  const float delta = (v - kvc) * beta;
  float o = 0.f;
#pragma unroll
  for (int k = 0; k < 32; ++k) {
    s[k] = fmaf(sk[rg * 32 + k], delta, s[k]);
    o = fmaf(s[k], sq[rg * 32 + k], o);
  }
#pragma unroll
  for (int k = 0; k < 32; ++k) sst(&S[(rg * 32 + k) * d.vd + col], s[k]);
  __syncthreads();
  red[rg][lc] = o;
  __syncthreads();
  if (rg == 0) o_out[static_cast<int64_t>(r) * d.v_heads * d.vd + head * d.vd + col] = red[0][lc] + red[1][lc] + red[2][lc] + red[3][lc];
}

// Fused 1-warp COL_W=8 gdn_step + deterministic last-CTA single-warp gdn_out_norm (0 extra launches, L2-hot ob).
// Saturates 82..108 SMs on low-v_heads TP-2/TP-4 decode (e.g. Qwen4 TP-4 v_heads=8 -> 128 CTAs at R=1).
[[maybe_unused]] static __global__ void __launch_bounds__(32, 8) gdn_step_w8_norm_kernel(
    const WindowHeader* hdr, const Row* rows, const RequestSlot* slots, Pools p, int gl,
    const float* conv_out, const float* a_in, const float* b_in, const float* A, const float* dt_bias,
    const float* z_in, const float* ssm_w, unsigned* norm_cnt, Dims d, float* o_out, float* y_out) {
  __shared__ float sk[128], sq[128];
  const int head = blockIdx.x, c0 = blockIdx.y * 8, r = blockIdx.z;
  if (r >= hdr->n_rows) return;
  const int lane = threadIdx.x, lc = lane & 7, rg = lane >> 3, col = c0 + lc;
  const RequestSlot rs = slots[rows[r].req];
  const float* c = conv_out + static_cast<int64_t>(r) * d.conv_dim;
  const int kh = head % d.k_heads;
#pragma unroll
  for (int u = 0; u < 4; ++u) {
    sq[lane + u * 32] = c[kh * d.kd + lane + u * 32];
    sk[lane + u * 32] = c[d.k_heads * d.kd + kh * d.kd + lane + u * 32];
  }
  __syncwarp();
  const float v = c[2 * d.k_heads * d.kd + head * d.vd + col];
  const float beta = sigmoid_f(b_in[r * d.v_heads + head]);
  const float av = a_in[r * d.v_heads + head] + dt_bias[head];
  const float sp = av > 20.f ? av : log1pf(expf(av));
  const float decay = expf(A[head] * sp);
  float* S = p.gdn_state + ((static_cast<int64_t>(rs.state) * p.n_gdn + gl) * d.v_heads + head) * d.kd * d.vd;
  float s[32];
#pragma unroll
  for (int k = 0; k < 32; ++k) s[k] = sld(&S[(rg * 32 + k) * d.vd + col]) * decay;
  float kv = 0.f;
#pragma unroll
  for (int k = 0; k < 32; ++k) kv = fmaf(s[k], sk[rg * 32 + k], kv);
  const float kvc = __shfl_sync(0xffffffffu, kv, lc) + __shfl_sync(0xffffffffu, kv, lc + 8) +
                    __shfl_sync(0xffffffffu, kv, lc + 16) + __shfl_sync(0xffffffffu, kv, lc + 24);
  const float delta = (v - kvc) * beta;
  float o = 0.f;
#pragma unroll
  for (int k = 0; k < 32; ++k) {
    s[k] = fmaf(sk[rg * 32 + k], delta, s[k]);
    o = fmaf(s[k], sq[rg * 32 + k], o);
  }
#pragma unroll
  for (int k = 0; k < 32; ++k) sst(&S[(rg * 32 + k) * d.vd + col], s[k]);
  const float o0 = __shfl_sync(0xffffffffu, o, lc);
  const float o1 = __shfl_sync(0xffffffffu, o, lc + 8);
  const float o2 = __shfl_sync(0xffffffffu, o, lc + 16);
  const float o3 = __shfl_sync(0xffffffffu, o, lc + 24);
  const int64_t o_base = (static_cast<int64_t>(r) * d.v_heads + head) * 128;
  if (rg == 0) o_out[o_base + col] = o0 + o1 + o2 + o3;
  // Flush every rg==0 writer lane to L2/global FIRST, then warp-sync before lane 0 signals norm_cnt.
  __threadfence();
  __syncwarp();
  int is_last = 0;
  if (lane == 0) is_last = (atomicAdd(&norm_cnt[r * d.v_heads + head], 1u) == 15u) ? 1 : 0;
  is_last = __shfl_sync(0xffffffffu, is_last, 0);
  if (is_last) {
    __threadfence();
    float ov[4];
    float ws[4];
#pragma unroll
    for (int u = 0; u < 4; ++u) {
      const float ov_u = __ldcg(&o_out[o_base + lane + u * 32]);
      ov[u] = ov_u;
      float wu = ov_u * ov_u;
#pragma unroll
      for (int m = 16; m > 0; m >>= 1) wu += __shfl_xor_sync(0xffffffffu, wu, m);
      ws[u] = wu;
    }
    // Bit-identical reduction order to block_sum(v * v, sh) in 128-thread gdn_out_norm_kernel
    const float ss = (ws[0] + ws[2]) + (ws[1] + ws[3]);
    const float rr = 1.f / sqrtf(ss / 128.f + d.eps);
#pragma unroll
    for (int u = 0; u < 4; ++u) {
      const int j = lane + u * 32;
      y_out[o_base + j] = ov[u] * rr * ssm_w[j] * sigmoid_f(z_in[o_base + j]);
    }
    if (lane == 0) norm_cnt[r * d.v_heads + head] = 0u;
  }
}

inline bool gdn_step_norm_fuse_on() {
  static const int env = [] {
    const char* e = std::getenv("VX_GDN_STEP_NORM_FUSE");
    return (e && *e) ? (e[0] != '0' ? 1 : 0) : 1;
  }();
  return env != 0;
}

inline int gdn_step_mode(int v_heads, int vd, int z_dim) {
  static const int env = [] {
    const char* e = std::getenv("VX_GDN_STEP_MODE");
    return (e && *e) ? std::atoi(e) : -1;
  }();
  if (env >= 0) return env;
  // Auto-select 1-warp COL_W=8 (128+ CTAs, 0 __syncthreads()) when 16-col grid under-fills SMs
  // (e.g. Qwen4 TP-4: 8*8 = 64 < 80 -> 8*16 = 128 CTAs!), and 2-warp COL_W=16 when 32-col grid under-fills 80 SMs.
  if (v_heads * (vd / 16) * z_dim < 80 && (vd % 8) == 0) return 1;
  return (v_heads * (vd / 32) * z_dim < 80) ? 2 : 0;
}

inline void launch_gdn_step_norm(int R, const WindowHeader* hdr, const Row* rows, const RequestSlot* slots, Pools p, int gl,
                                 const float* conv_out, const float* a_in, const float* b_in, const float* A, const float* dt_bias,
                                 const float* z_in, const float* ssm_w, unsigned* norm_cnt, Dims d, float* o_out, float* y_out,
                                 cudaStream_t st) {
  gdn_step_w8_norm_kernel<<<dim3(d.v_heads, 16, R), 32, 0, st>>>(
      hdr, rows, slots, p, gl, conv_out, a_in, b_in, A, dt_bias, z_in, ssm_w, norm_cnt, d, o_out, y_out);
}

inline void launch_gdn_step(int R, const WindowHeader* hdr, const Row* rows, const RequestSlot* slots, Pools p, int gl,
                            const float* conv_out, const float* a_in, const float* b_in, const float* A, const float* dt_bias,
                            Dims d, float* o_out, cudaStream_t st) {
  const int m = (d.kd == 128 && d.vd % 16 == 0) ? gdn_step_mode(d.v_heads, d.vd, R) : 0;
  if (m == 1) {
    gdn_step_w8_kernel<<<dim3(d.v_heads, d.vd / 8, R), 32, 0, st>>>(
        hdr, rows, slots, p, gl, conv_out, a_in, b_in, A, dt_bias, d, o_out);
  } else if (m == 2) {
    gdn_step_w16_kernel<<<dim3(d.v_heads, d.vd / 16, R), dim3(16, 4), 0, st>>>(
        hdr, rows, slots, p, gl, conv_out, a_in, b_in, A, dt_bias, d, o_out);
  } else {
    gdn_step_kernel<<<dim3(d.v_heads, d.vd / 32, R), dim3(32, 4), 0, st>>>(
        hdr, rows, slots, p, gl, conv_out, a_in, b_in, A, dt_bias, d, o_out);
  }
}

// y = o * rsqrt(mean(o^2) + eps) * w * sigmoid(z), per value head
[[maybe_unused]] static __global__ void __launch_bounds__(128) gdn_out_norm_kernel(const WindowHeader* hdr, const float* o, const float* z,
                                                           const float* w, Dims d, float* y) {
  __shared__ float sh[32];
  const int head = blockIdx.x, r = blockIdx.y, j = threadIdx.x;
  if (r >= hdr->n_rows) return;
  const int64_t k = static_cast<int64_t>(r) * d.v_heads * d.vd + head * d.vd + j;
  const float v = o[k];
  const float ss = block_sum(v * v, sh);
  const float rr = 1.f / sqrtf(ss / static_cast<float>(d.vd) + d.eps);
  y[k] = v * rr * w[j] * sigmoid_f(z[k]);
}

// Fused gdn_step + gdn_out_norm (kd == 128, vd == 128): 1 CTA of 512 threads = 4 row-groups x 128 cols per (head, r).
// Preserves exact gdn_step_kernel + gdn_out_norm_kernel arithmetic order (0-ULP bit-identical, batch-invariant),
// eliminates the ob intermediate HBM write/read and saves 1 kernel launch per GDN layer (-36 Flash-Next / -30 Qwen4).
[[maybe_unused]] static __global__ void __launch_bounds__(512, 1) gdn_step_norm_fused_kernel(
    const WindowHeader* hdr, const Row* rows, const RequestSlot* slots, Pools p, int gl,
    const float* __restrict__ conv_out, const float* __restrict__ a_in, const float* __restrict__ b_in,
    const float* __restrict__ A, const float* __restrict__ dt_bias,
    const float* __restrict__ z, const float* __restrict__ ssm_norm, Dims d, float* __restrict__ y_out) {
  __shared__ float sk[128], sq[128];
  __shared__ float red[4][128];
  __shared__ float nsh[4];
  const int head = blockIdx.x, r = blockIdx.y;
  if (r >= hdr->n_rows) return;
  const int col = threadIdx.x, rg = threadIdx.y;  // col: 0..127, rg: 0..3
  const RequestSlot rs = slots[rows[r].req];
  const float* c = conv_out + static_cast<int64_t>(r) * d.conv_dim;
  const int kh = head % d.k_heads;
  if (rg == 0) sq[col] = __ldg(c + kh * d.kd + col);
  else if (rg == 1) sk[col] = __ldg(c + d.k_heads * d.kd + kh * d.kd + col);
  __syncthreads();
  const float v = __ldg(c + 2 * d.k_heads * d.kd + head * d.vd + col);
  const float beta = sigmoid_f(__ldg(b_in + r * d.v_heads + head));
  const float av = __ldg(a_in + r * d.v_heads + head) + __ldg(dt_bias + head);
  const float sp = av > 20.f ? av : log1pf(expf(av));
  const float decay = expf(__ldg(A + head) * sp);
  float* S = p.gdn_state + ((static_cast<int64_t>(rs.state) * p.n_gdn + gl) * d.v_heads + head) * d.kd * d.vd;
  float s[32];
#pragma unroll
  for (int k = 0; k < 32; ++k) s[k] = sld(&S[(rg * 32 + k) * d.vd + col]) * decay;
  float kv = 0.f;
#pragma unroll
  for (int k = 0; k < 32; ++k) kv = fmaf(s[k], sk[rg * 32 + k], kv);
  red[rg][col] = kv;
  __syncthreads();
  const float kvc = red[0][col] + red[1][col] + red[2][col] + red[3][col];
  const float delta = (v - kvc) * beta;
  float o = 0.f;
#pragma unroll
  for (int k = 0; k < 32; ++k) {
    s[k] = fmaf(sk[rg * 32 + k], delta, s[k]);
    o = fmaf(s[k], sq[rg * 32 + k], o);
  }
#pragma unroll
  for (int k = 0; k < 32; ++k) sst(&S[(rg * 32 + k) * d.vd + col], s[k]);
  __syncthreads();
  red[rg][col] = o;
  __syncthreads();
  if (rg == 0) {
    const float ov = red[0][col] + red[1][col] + red[2][col] + red[3][col];
    float ss = ov * ov;
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, off);
    const int lane = col & 31, warp = col >> 5;
    if (lane == 0) nsh[warp] = ss;
    asm volatile("bar.sync 1, 128;" ::: "memory");
    float tot = (nsh[0] + nsh[2]) + (nsh[1] + nsh[3]);
    const float rr = 1.f / sqrtf(tot / 128.f + d.eps);
    const int64_t idx = static_cast<int64_t>(r) * d.v_heads * d.vd + head * d.vd + col;
    y_out[idx] = ov * rr * __ldg(ssm_norm + col) * sigmoid_f(__ldg(z + idx));
  }
}

// 4-CTA/head split GDN step + last-CTA fused out_norm (128 CTAs on Qwen4 / 192 on Flash-Next at R=1 -> full 108/126 SM
// saturation across ALL R=1..16, 0-ULP deterministic (ss0+ss1)+(ss2+ss3) reduction, eliminates gdn_out_norm_kernel launch).
static __device__ float g_gdn_ss[16 * 64 * 4];
static __device__ unsigned g_gdn_cnt[16 * 64];

__device__ __forceinline__ float4 sld4(const float4* p) {
#if defined(__CUDA_ARCH__)
  float4 v;
  asm("ld.global.cs.v4.f32 {%0, %1, %2, %3}, [%4];"
      : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w)
      : "l"(p));
  return v;
#else
  return *p;
#endif
}

__device__ __forceinline__ void sst4(float4* p, float4 v) {
#if defined(__CUDA_ARCH__)
  asm("st.global.cs.v4.f32 [%0], {%1, %2, %3, %4};"
      :: "l"(p), "f"(v.x), "f"(v.y), "f"(v.z), "f"(v.w));
#else
  *p = v;
#endif
}

__device__ __forceinline__ float2 sld2(const float2* p) {
#if defined(__CUDA_ARCH__)
  float2 v;
  asm("ld.global.cs.v2.f32 {%0, %1}, [%2];" : "=f"(v.x), "=f"(v.y) : "l"(p));
  return v;
#else
  return *p;
#endif
}

__device__ __forceinline__ void sst2(float2* p, float2 v) {
#if defined(__CUDA_ARCH__)
  asm("st.global.cs.v2.f32 [%0], {%1, %2};" :: "l"(p), "f"(v.x), "f"(v.y));
#else
  *p = v;
#endif
}

// Ampere v3 128-bit float4 Zero-Atomic GDN step + fused out_norm (R >= 3, kd == 128, vd == 128):
// 1 CTA per (head, r) of 256 threads = 8 warps x 32 lanes (each lane owns 4 contiguous v-cols = 128-bit LDG/STG,
// each warp owns 16 k-rows = 64 FP32 state regs). ZERO atomicAdd, ZERO __threadfence, ZERO ob_scratch HBM traffic!
[[maybe_unused]] static __global__ void __launch_bounds__(256, 2) gdn_step_norm_v4_kernel(
    const WindowHeader* hdr, const Row* rows, const RequestSlot* slots, Pools p, int gl,
    const float* __restrict__ conv_out, const float* __restrict__ a_in, const float* __restrict__ b_in,
    const float* __restrict__ A, const float* __restrict__ dt_bias,
    const float* __restrict__ z, const float* __restrict__ ssm_norm, Dims d, float* __restrict__ y_out) {
  __shared__ float sq[128], sk[128];
  __shared__ float4 red4[8][32];
  const int head = static_cast<int>(blockIdx.x);
  const int r = static_cast<int>(blockIdx.y);
  if (r >= hdr->n_rows) return;
  const int lc = static_cast<int>(threadIdx.x);  // 0..31 -> v-cols [4*lc .. 4*lc+3]
  const int rg = static_cast<int>(threadIdx.y);  // 0..7  -> k-rows [16*rg .. 16*rg+15]
  const int tid = rg * 32 + lc;
  const RequestSlot rs = slots[rows[r].req];
  const float* c = conv_out + static_cast<int64_t>(r) * d.conv_dim;
  const int kh = head % d.k_heads;
  if (tid < 128) {
    sq[tid] = __ldg(c + kh * 128 + tid);
    sk[tid] = __ldg(c + d.k_heads * 128 + kh * 128 + tid);
  }
  __syncthreads();

  const float4 v4 = __ldg(reinterpret_cast<const float4*>(c + 2 * d.k_heads * 128 + head * 128) + lc);
  const float beta = sigmoid_f(__ldg(b_in + r * d.v_heads + head));
  const float av = __ldg(a_in + r * d.v_heads + head) + __ldg(dt_bias + head);
  const float sp = av > 20.f ? av : log1pf(expf(av));
  const float decay = expf(__ldg(A + head) * sp);

  float4* S4 = reinterpret_cast<float4*>(
      p.gdn_state + ((static_cast<int64_t>(rs.state) * p.n_gdn + gl) * d.v_heads + head) * 128 * 128);
  float4 s[16];
  float4 kv = make_float4(0.f, 0.f, 0.f, 0.f);
#pragma unroll
  for (int k = 0; k < 16; ++k) {
    const int kr = rg * 16 + k;
    float4 sv = sld4(&S4[kr * 32 + lc]);
    sv.x *= decay; sv.y *= decay; sv.z *= decay; sv.w *= decay;
    s[k] = sv;
    const float skv = sk[kr];
    kv.x = fmaf(sv.x, skv, kv.x);
    kv.y = fmaf(sv.y, skv, kv.y);
    kv.z = fmaf(sv.z, skv, kv.z);
    kv.w = fmaf(sv.w, skv, kv.w);
  }
  red4[rg][lc] = kv;
  __syncthreads();

  float4 kvc = make_float4(0.f, 0.f, 0.f, 0.f);
#pragma unroll
  for (int w = 0; w < 8; ++w) {
    const float4 r4 = red4[w][lc];
    kvc.x += r4.x; kvc.y += r4.y; kvc.z += r4.z; kvc.w += r4.w;
  }
  const float4 d4 = make_float4((v4.x - kvc.x) * beta, (v4.y - kvc.y) * beta,
                                (v4.z - kvc.z) * beta, (v4.w - kvc.w) * beta);

  float4 ov = make_float4(0.f, 0.f, 0.f, 0.f);
#pragma unroll
  for (int k = 0; k < 16; ++k) {
    const int kr = rg * 16 + k;
    const float skv = sk[kr];
    const float sqv = sq[kr];
    float4 sv = s[k];
    sv.x = fmaf(skv, d4.x, sv.x);
    sv.y = fmaf(skv, d4.y, sv.y);
    sv.z = fmaf(skv, d4.z, sv.z);
    sv.w = fmaf(skv, d4.w, sv.w);
    sst4(&S4[kr * 32 + lc], sv);
    ov.x = fmaf(sv.x, sqv, ov.x);
    ov.y = fmaf(sv.y, sqv, ov.y);
    ov.z = fmaf(sv.z, sqv, ov.z);
    ov.w = fmaf(sv.w, sqv, ov.w);
  }
  __syncthreads();
  red4[rg][lc] = ov;
  __syncthreads();

  if (rg == 0) {
    float4 o = make_float4(0.f, 0.f, 0.f, 0.f);
#pragma unroll
    for (int w = 0; w < 8; ++w) {
      const float4 r4 = red4[w][lc];
      o.x += r4.x; o.y += r4.y; o.z += r4.z; o.w += r4.w;
    }
    float ss = fmaf(o.x, o.x, fmaf(o.y, o.y, fmaf(o.z, o.z, o.w * o.w)));
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, off);
    const float rr = rsqrtf(ss / 128.f + d.eps);
    const int64_t base4 = (static_cast<int64_t>(r) * d.v_heads * 128 + head * 128) >> 2;
    const float4 nw = __ldg(reinterpret_cast<const float4*>(ssm_norm) + lc);
    const float4 zv = __ldg(reinterpret_cast<const float4*>(z) + base4 + lc);
    reinterpret_cast<float4*>(y_out)[base4 + lc] = make_float4(
        o.x * rr * nw.x * sigmoid_f(zv.x),
        o.y * rr * nw.y * sigmoid_f(zv.y),
        o.z * rr * nw.z * sigmoid_f(zv.z),
        o.w * rr * nw.w * sigmoid_f(zv.w));
  }
}

// 2-CTA/head 64-bit float2 split GDN step + fused out_norm (for R=1..2: 64-128 CTAs saturate 108 SMs with 2x wider
// coalesced float2 LDG/STG and 2x fewer global atomics vs 4-CTA scalar split).
[[maybe_unused]] static __global__ void __launch_bounds__(256, 2) gdn_step_norm_split2_v2_kernel(
    const WindowHeader* hdr, const Row* rows, const RequestSlot* slots, Pools p, int gl,
    const float* __restrict__ conv_out, const float* __restrict__ a_in, const float* __restrict__ b_in,
    const float* __restrict__ A, const float* __restrict__ dt_bias,
    const float* __restrict__ z, const float* __restrict__ ssm_norm, Dims d,
    float* __restrict__ ob_scratch, float* __restrict__ y_out) {
  __shared__ float sq[128], sk[128];
  __shared__ float2 red2[8][32];
  __shared__ int s_last;
  const int head = static_cast<int>(blockIdx.x);
  const int tile = static_cast<int>(blockIdx.y);  // 0..1 (64 cols each = 32 x float2)
  const int r = static_cast<int>(blockIdx.z);
  if (r >= hdr->n_rows) return;
  const int lc = static_cast<int>(threadIdx.x);   // 0..31
  const int rg = static_cast<int>(threadIdx.y);   // 0..7 (16 k-rows each)
  const int tid = rg * 32 + lc;
  const int col2 = tile * 32 + lc;
  const RequestSlot rs = slots[rows[r].req];
  const float* c = conv_out + static_cast<int64_t>(r) * d.conv_dim;
  const int kh = head % d.k_heads;
  if (tid < 128) {
    sq[tid] = __ldg(c + kh * 128 + tid);
    sk[tid] = __ldg(c + d.k_heads * 128 + kh * 128 + tid);
  }
  __syncthreads();

  const float2 v2 = __ldg(reinterpret_cast<const float2*>(c + 2 * d.k_heads * 128 + head * 128) + col2);
  const float beta = sigmoid_f(__ldg(b_in + r * d.v_heads + head));
  const float av = __ldg(a_in + r * d.v_heads + head) + __ldg(dt_bias + head);
  const float sp = av > 20.f ? av : log1pf(expf(av));
  const float decay = expf(__ldg(A + head) * sp);

  float2* S2 = reinterpret_cast<float2*>(
      p.gdn_state + ((static_cast<int64_t>(rs.state) * p.n_gdn + gl) * d.v_heads + head) * 128 * 128);
  float2 s[16];
  float2 kv = make_float2(0.f, 0.f);
#pragma unroll
  for (int k = 0; k < 16; ++k) {
    const int kr = rg * 16 + k;
    float2 sv = sld2(&S2[kr * 64 + col2]);
    sv.x *= decay; sv.y *= decay;
    s[k] = sv;
    const float skv = sk[kr];
    kv.x = fmaf(sv.x, skv, kv.x);
    kv.y = fmaf(sv.y, skv, kv.y);
  }
  red2[rg][lc] = kv;
  __syncthreads();

  float2 kvc = make_float2(0.f, 0.f);
#pragma unroll
  for (int w = 0; w < 8; ++w) {
    const float2 r2 = red2[w][lc];
    kvc.x += r2.x; kvc.y += r2.y;
  }
  const float2 d2 = make_float2((v2.x - kvc.x) * beta, (v2.y - kvc.y) * beta);

  float2 ov = make_float2(0.f, 0.f);
#pragma unroll
  for (int k = 0; k < 16; ++k) {
    const int kr = rg * 16 + k;
    const float skv = sk[kr];
    const float sqv = sq[kr];
    float2 sv = s[k];
    sv.x = fmaf(skv, d2.x, sv.x);
    sv.y = fmaf(skv, d2.y, sv.y);
    sst2(&S2[kr * 64 + col2], sv);
    ov.x = fmaf(sv.x, sqv, ov.x);
    ov.y = fmaf(sv.y, sqv, ov.y);
  }
  __syncthreads();
  red2[rg][lc] = ov;
  __syncthreads();

  const int hkey = r * d.v_heads + head;
  const int64_t base_idx = static_cast<int64_t>(r) * d.v_heads * 128 + head * 128;
  if (rg == 0) {
    float2 o = make_float2(0.f, 0.f);
#pragma unroll
    for (int w = 0; w < 8; ++w) {
      const float2 r2 = red2[w][lc];
      o.x += r2.x; o.y += r2.y;
    }
    reinterpret_cast<float2*>(ob_scratch + base_idx)[col2] = o;
    float ss = fmaf(o.x, o.x, o.y * o.y);
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, off);
    if (lc == 0) {
      g_gdn_ss[hkey * 4 + tile] = ss;
      __threadfence();
      s_last = (atomicAdd(&g_gdn_cnt[hkey], 1u) == 1u) ? 1 : 0;
    }
  }
  __syncthreads();
  if (!s_last) return;
  __threadfence();
  if (tid == 0) g_gdn_cnt[hkey] = 0u;
  if (tid < 128) {
    const float tot = __ldcg(&g_gdn_ss[hkey * 4 + 0]) + __ldcg(&g_gdn_ss[hkey * 4 + 1]);
    const float rr = rsqrtf(tot / 128.f + d.eps);
    const float o_s = __ldcg(&ob_scratch[base_idx + tid]);
    y_out[base_idx + tid] = o_s * rr * __ldg(ssm_norm + tid) * sigmoid_f(__ldg(z + base_idx + tid));
  }
}

[[maybe_unused]] static __global__ void __launch_bounds__(128, 4) gdn_step_norm_split_kernel(
    const WindowHeader* hdr, const Row* rows, const RequestSlot* slots, Pools p, int gl,
    const float* __restrict__ conv_out, const float* __restrict__ a_in, const float* __restrict__ b_in,
    const float* __restrict__ A, const float* __restrict__ dt_bias,
    const float* __restrict__ z, const float* __restrict__ ssm_norm, Dims d,
    float* __restrict__ ob_scratch, float* __restrict__ y_out) {
  __shared__ float sk[128], sq[128];
  __shared__ float red[4][32];
  __shared__ int s_last;
  const int head = static_cast<int>(blockIdx.x);
  const int tile = static_cast<int>(blockIdx.y);
  const int r = static_cast<int>(blockIdx.z);
  if (r >= hdr->n_rows) return;
  const int lc = static_cast<int>(threadIdx.x);
  const int rg = static_cast<int>(threadIdx.y);
  const int tid = rg * 32 + lc;
  const int col = tile * 32 + lc;
  const RequestSlot rs = slots[rows[r].req];
  const float* c = conv_out + static_cast<int64_t>(r) * d.conv_dim;
  const int kh = head % d.k_heads;
  sq[tid] = __ldg(c + kh * d.kd + tid);
  sk[tid] = __ldg(c + d.k_heads * d.kd + kh * d.kd + tid);
  __syncthreads();
  const float v = __ldg(c + 2 * d.k_heads * d.kd + head * d.vd + col);
  const float beta = sigmoid_f(__ldg(b_in + r * d.v_heads + head));
  const float av = __ldg(a_in + r * d.v_heads + head) + __ldg(dt_bias + head);
  const float sp = av > 20.f ? av : log1pf(expf(av));
  const float decay = expf(__ldg(A + head) * sp);
  float* S = p.gdn_state + ((static_cast<int64_t>(rs.state) * p.n_gdn + gl) * d.v_heads + head) * d.kd * d.vd;
  float s[32];
#pragma unroll
  for (int k = 0; k < 32; ++k) s[k] = sld(&S[(rg * 32 + k) * d.vd + col]) * decay;
  float kv = 0.f;
#pragma unroll
  for (int k = 0; k < 32; ++k) kv = fmaf(s[k], sk[rg * 32 + k], kv);
  red[rg][lc] = kv;
  __syncthreads();
  const float kvc = red[0][lc] + red[1][lc] + red[2][lc] + red[3][lc];
  const float delta = (v - kvc) * beta;
  float o = 0.f;
#pragma unroll
  for (int k = 0; k < 32; ++k) {
    s[k] = fmaf(sk[rg * 32 + k], delta, s[k]);
    o = fmaf(s[k], sq[rg * 32 + k], o);
  }
#pragma unroll
  for (int k = 0; k < 32; ++k) sst(&S[(rg * 32 + k) * d.vd + col], s[k]);
  __syncthreads();
  red[rg][lc] = o;
  __syncthreads();
  const int hkey = r * d.v_heads + head;
  const int64_t base_idx = static_cast<int64_t>(r) * d.v_heads * d.vd + head * d.vd;
  if (rg == 0) {
    const float ov = red[0][lc] + red[1][lc] + red[2][lc] + red[3][lc];
    ob_scratch[base_idx + col] = ov;
    float ss = ov * ov;
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, off);
    if (lc == 0) {
      g_gdn_ss[hkey * 4 + tile] = ss;
      __threadfence();
      s_last = (atomicAdd(&g_gdn_cnt[hkey], 1u) == 3u) ? 1 : 0;
    }
  }
  __syncthreads();
  if (!s_last) return;
  __threadfence();
  if (tid == 0) g_gdn_cnt[hkey] = 0u;
  const float tot = (__ldcg(&g_gdn_ss[hkey * 4 + 0]) + __ldcg(&g_gdn_ss[hkey * 4 + 2])) +
                    (__ldcg(&g_gdn_ss[hkey * 4 + 1]) + __ldcg(&g_gdn_ss[hkey * 4 + 3]));
  const float rr = 1.f / sqrtf(tot / 128.f + d.eps);
  const float ov = __ldcg(&ob_scratch[base_idx + tid]);
  y_out[base_idx + tid] = ov * rr * __ldg(ssm_norm + tid) * sigmoid_f(__ldg(z + base_idx + tid));
}

inline int gdn_fuse_norm_mode() {
  static const int mode = [] {
    const char* e = std::getenv("VX_GDN_FUSE_NORM");
#if defined(CX_ARCH_PACK_AMPERE)
    if (e && *e) return std::atoi(e);
    return 1;  // 1 = 4-CTA/head split fused norm (R=1..16), 2 = legacy 1-CTA 512T (R<=2), 0 = off
#else
    return (e && *e) ? std::atoi(e) : 0;
#endif
  }();
  return mode;
}

__device__ __forceinline__ uint2 sld2_u32(const uint2* p) {
#if defined(__CUDA_ARCH__)
  uint2 v;
  asm("ld.global.cs.v2.u32 {%0, %1}, [%2];" : "=r"(v.x), "=r"(v.y) : "l"(p));
  return v;
#else
  return *p;
#endif
}

__device__ __forceinline__ void sst2_u32(uint2* p, uint2 v) {
#if defined(__CUDA_ARCH__)
  asm("st.global.cs.v2.u32 [%0], {%1, %2};" :: "l"(p), "r"(v.x), "r"(v.y));
#else
  *p = v;
#endif
}

__device__ __forceinline__ uint32_t sld1_u32(const uint32_t* p) {
#if defined(__CUDA_ARCH__)
  uint32_t v;
  asm("ld.global.cs.u32 %0, [%1];" : "=r"(v) : "l"(p));
  return v;
#else
  return *p;
#endif
}

__device__ __forceinline__ void sst1_u32(uint32_t* p, uint32_t v) {
#if defined(__CUDA_ARCH__)
  asm("st.global.cs.u32 [%0], %1;" :: "l"(p), "r"(v));
#else
  *p = v;
#endif
}

// Opt-in (--opt-in gdn-fp16): IEEE FP16 S1 decode GDN state with FULL FP32 recurrence math & 2x occupancy.
// Halves HBM R+W traffic (33.55 MB -> 16.78 MB on R=8) and halves state register pressure (64 -> 32 regs).
[[maybe_unused]] static __global__ void __launch_bounds__(256, 2) gdn_step_norm_v4_fp16_kernel(
    const WindowHeader* hdr, const Row* rows, const RequestSlot* slots, Pools p, int gl,
    const float* __restrict__ conv_out, const float* __restrict__ a_in, const float* __restrict__ b_in,
    const float* __restrict__ A, const float* __restrict__ dt_bias,
    const float* __restrict__ z, const float* __restrict__ ssm_norm, Dims d, float* __restrict__ y_out) {
  __shared__ float sq[128], sk[128];
  __shared__ float4 red4[8][32];
  const int head = static_cast<int>(blockIdx.x);
  const int r = static_cast<int>(blockIdx.y);
  if (r >= hdr->n_rows) return;
  const int lc = static_cast<int>(threadIdx.x);
  const int rg = static_cast<int>(threadIdx.y);
  const int tid = rg * 32 + lc;
  const RequestSlot rs = slots[rows[r].req];
  const float* c = conv_out + static_cast<int64_t>(r) * d.conv_dim;
  const int kh = head % d.k_heads;
  if (tid < 128) {
    sq[tid] = __ldg(c + kh * 128 + tid);
    sk[tid] = __ldg(c + d.k_heads * 128 + kh * 128 + tid);
  }
  __syncthreads();

  const float4 v4 = __ldg(reinterpret_cast<const float4*>(c + 2 * d.k_heads * 128 + head * 128) + lc);
  const float beta = sigmoid_f(__ldg(b_in + r * d.v_heads + head));
  const float av = __ldg(a_in + r * d.v_heads + head) + __ldg(dt_bias + head);
  const float sp = av > 20.f ? av : log1pf(expf(av));
  const float decay = expf(__ldg(A + head) * sp);

  uint2* S4 = reinterpret_cast<uint2*>(
      p.gdn_state_f16 + ((static_cast<int64_t>(rs.state) * p.n_gdn + gl) * d.v_heads + head) * 128 * 128);
  uint2 s_pk[16];
  float4 kv = make_float4(0.f, 0.f, 0.f, 0.f);
#pragma unroll
  for (int k = 0; k < 16; ++k) {
    const int kr = rg * 16 + k;
    const uint2 pk = sld2_u32(&S4[kr * 32 + lc]);
    s_pk[k] = pk;
    const float2 f01 = __half22float2(*reinterpret_cast<const __half2*>(&pk.x));
    const float2 f23 = __half22float2(*reinterpret_cast<const __half2*>(&pk.y));
    const float skv = sk[kr] * decay;
    kv.x = fmaf(f01.x, skv, kv.x);
    kv.y = fmaf(f01.y, skv, kv.y);
    kv.z = fmaf(f23.x, skv, kv.z);
    kv.w = fmaf(f23.y, skv, kv.w);
  }
  red4[rg][lc] = kv;
  __syncthreads();

  float4 kvc = make_float4(0.f, 0.f, 0.f, 0.f);
#pragma unroll
  for (int w = 0; w < 8; ++w) {
    const float4 r4 = red4[w][lc];
    kvc.x += r4.x; kvc.y += r4.y; kvc.z += r4.z; kvc.w += r4.w;
  }
  const float4 d4 = make_float4((v4.x - kvc.x) * beta, (v4.y - kvc.y) * beta,
                                (v4.z - kvc.z) * beta, (v4.w - kvc.w) * beta);

  float4 ov = make_float4(0.f, 0.f, 0.f, 0.f);
#pragma unroll
  for (int k = 0; k < 16; ++k) {
    const int kr = rg * 16 + k;
    const float skv = sk[kr];
    const float sqv = sq[kr];
    const uint2 pk = s_pk[k];
    const float2 f01 = __half22float2(*reinterpret_cast<const __half2*>(&pk.x));
    const float2 f23 = __half22float2(*reinterpret_cast<const __half2*>(&pk.y));
    const float s0 = fmaf(skv, d4.x, f01.x * decay);
    const float s1 = fmaf(skv, d4.y, f01.y * decay);
    const float s2 = fmaf(skv, d4.z, f23.x * decay);
    const float s3 = fmaf(skv, d4.w, f23.y * decay);
    const __half2 h01 = __floats2half2_rn(s0, s1);
    const __half2 h23 = __floats2half2_rn(s2, s3);
    sst2_u32(&S4[kr * 32 + lc], make_uint2(*reinterpret_cast<const uint32_t*>(&h01),
                                           *reinterpret_cast<const uint32_t*>(&h23)));
    ov.x = fmaf(s0, sqv, ov.x);
    ov.y = fmaf(s1, sqv, ov.y);
    ov.z = fmaf(s2, sqv, ov.z);
    ov.w = fmaf(s3, sqv, ov.w);
  }
  __syncthreads();
  red4[rg][lc] = ov;
  __syncthreads();

  if (rg == 0) {
    float4 o = make_float4(0.f, 0.f, 0.f, 0.f);
#pragma unroll
    for (int w = 0; w < 8; ++w) {
      const float4 r4 = red4[w][lc];
      o.x += r4.x; o.y += r4.y; o.z += r4.z; o.w += r4.w;
    }
    float ss = fmaf(o.x, o.x, fmaf(o.y, o.y, fmaf(o.z, o.z, o.w * o.w)));
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, off);
    const float rr = rsqrtf(ss / 128.f + d.eps);
    const int64_t base4 = (static_cast<int64_t>(r) * d.v_heads * 128 + head * 128) >> 2;
    const float4 nw = __ldg(reinterpret_cast<const float4*>(ssm_norm) + lc);
    const float4 zv = __ldg(reinterpret_cast<const float4*>(z) + base4 + lc);
    reinterpret_cast<float4*>(y_out)[base4 + lc] = make_float4(
        o.x * rr * nw.x * sigmoid_f(zv.x),
        o.y * rr * nw.y * sigmoid_f(zv.y),
        o.z * rr * nw.z * sigmoid_f(zv.z),
        o.w * rr * nw.w * sigmoid_f(zv.w));
  }
}

[[maybe_unused]] static __global__ void __launch_bounds__(256, 2) gdn_step_norm_split2_v2_fp16_kernel(
    const WindowHeader* hdr, const Row* rows, const RequestSlot* slots, Pools p, int gl,
    const float* __restrict__ conv_out, const float* __restrict__ a_in, const float* __restrict__ b_in,
    const float* __restrict__ A, const float* __restrict__ dt_bias,
    const float* __restrict__ z, const float* __restrict__ ssm_norm, Dims d,
    float* __restrict__ ob_scratch, float* __restrict__ y_out) {
  __shared__ float sq[128], sk[128];
  __shared__ float2 red2[8][32];
  __shared__ int s_last;
  const int head = static_cast<int>(blockIdx.x);
  const int tile = static_cast<int>(blockIdx.y);
  const int r = static_cast<int>(blockIdx.z);
  if (r >= hdr->n_rows) return;
  const int lc = static_cast<int>(threadIdx.x);
  const int rg = static_cast<int>(threadIdx.y);
  const int tid = rg * 32 + lc;
  const int col2 = tile * 32 + lc;
  const RequestSlot rs = slots[rows[r].req];
  const float* c = conv_out + static_cast<int64_t>(r) * d.conv_dim;
  const int kh = head % d.k_heads;
  if (tid < 128) {
    sq[tid] = __ldg(c + kh * 128 + tid);
    sk[tid] = __ldg(c + d.k_heads * 128 + kh * 128 + tid);
  }
  __syncthreads();

  const float2 v2 = __ldg(reinterpret_cast<const float2*>(c + 2 * d.k_heads * 128 + head * 128) + col2);
  const float beta = sigmoid_f(__ldg(b_in + r * d.v_heads + head));
  const float av = __ldg(a_in + r * d.v_heads + head) + __ldg(dt_bias + head);
  const float sp = av > 20.f ? av : log1pf(expf(av));
  const float decay = expf(__ldg(A + head) * sp);

  uint32_t* S2 = reinterpret_cast<uint32_t*>(
      p.gdn_state_f16 + ((static_cast<int64_t>(rs.state) * p.n_gdn + gl) * d.v_heads + head) * 128 * 128);
  uint32_t s_pk[16];
  float2 kv = make_float2(0.f, 0.f);
#pragma unroll
  for (int k = 0; k < 16; ++k) {
    const int kr = rg * 16 + k;
    const uint32_t pk = sld1_u32(&S2[kr * 64 + col2]);
    s_pk[k] = pk;
    const float2 sv = __half22float2(*reinterpret_cast<const __half2*>(&pk));
    const float skv = sk[kr] * decay;
    kv.x = fmaf(sv.x, skv, kv.x);
    kv.y = fmaf(sv.y, skv, kv.y);
  }
  red2[rg][lc] = kv;
  __syncthreads();

  float2 kvc = make_float2(0.f, 0.f);
#pragma unroll
  for (int w = 0; w < 8; ++w) {
    const float2 r2 = red2[w][lc];
    kvc.x += r2.x; kvc.y += r2.y;
  }
  const float2 d2 = make_float2((v2.x - kvc.x) * beta, (v2.y - kvc.y) * beta);

  float2 ov = make_float2(0.f, 0.f);
#pragma unroll
  for (int k = 0; k < 16; ++k) {
    const int kr = rg * 16 + k;
    const float skv = sk[kr];
    const float sqv = sq[kr];
    const uint32_t pk = s_pk[k];
    const float2 sv0 = __half22float2(*reinterpret_cast<const __half2*>(&pk));
    const float s0 = fmaf(skv, d2.x, sv0.x * decay);
    const float s1 = fmaf(skv, d2.y, sv0.y * decay);
    const __half2 h01 = __floats2half2_rn(s0, s1);
    sst1_u32(&S2[kr * 64 + col2], *reinterpret_cast<const uint32_t*>(&h01));
    ov.x = fmaf(s0, sqv, ov.x);
    ov.y = fmaf(s1, sqv, ov.y);
  }
  __syncthreads();
  red2[rg][lc] = ov;
  __syncthreads();

  const int hkey = r * d.v_heads + head;
  const int64_t base_idx = static_cast<int64_t>(r) * d.v_heads * 128 + head * 128;
  if (rg == 0) {
    float2 o = make_float2(0.f, 0.f);
#pragma unroll
    for (int w = 0; w < 8; ++w) {
      const float2 r2 = red2[w][lc];
      o.x += r2.x; o.y += r2.y;
    }
    reinterpret_cast<float2*>(ob_scratch + base_idx)[col2] = o;
    float ss = fmaf(o.x, o.x, o.y * o.y);
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, off);
    if (lc == 0) {
      g_gdn_ss[hkey * 4 + tile] = ss;
      __threadfence();
      s_last = (atomicAdd(&g_gdn_cnt[hkey], 1u) == 1u) ? 1 : 0;
    }
  }
  __syncthreads();
  if (!s_last) return;
  __threadfence();
  if (tid == 0) g_gdn_cnt[hkey] = 0u;
  if (tid < 128) {
    const float tot = __ldcg(&g_gdn_ss[hkey * 4 + 0]) + __ldcg(&g_gdn_ss[hkey * 4 + 1]);
    const float rr = rsqrtf(tot / 128.f + d.eps);
    const float o_s = __ldcg(&ob_scratch[base_idx + tid]);
    y_out[base_idx + tid] = o_s * rr * __ldg(ssm_norm + tid) * sigmoid_f(__ldg(z + base_idx + tid));
  }
}

[[maybe_unused]] static __global__ void __launch_bounds__(256, 4) gdn_state_sync_f32_to_f16_kernel(
    const float* __restrict__ src, __half* __restrict__ dst, size_t n4) {
  const size_t step = static_cast<size_t>(gridDim.x) * 256ull;
  const float4* s4 = reinterpret_cast<const float4*>(src);
  uint2* d4 = reinterpret_cast<uint2*>(dst);
  for (size_t i = static_cast<size_t>(blockIdx.x) * 256ull + threadIdx.x; i < n4; i += step) {
    const float4 v = __ldg(s4 + i);
    const __half2 h01 = __floats2half2_rn(v.x, v.y);
    const __half2 h23 = __floats2half2_rn(v.z, v.w);
    d4[i] = make_uint2(*reinterpret_cast<const uint32_t*>(&h01),
                       *reinterpret_cast<const uint32_t*>(&h23));
  }
}

[[maybe_unused]] static __global__ void __launch_bounds__(256, 4) gdn_state_sync_f16_to_f32_kernel(
    const __half* __restrict__ src, float* __restrict__ dst, size_t n4) {
  const size_t step = static_cast<size_t>(gridDim.x) * 256ull;
  const uint2* s4 = reinterpret_cast<const uint2*>(src);
  float4* d4 = reinterpret_cast<float4*>(dst);
  for (size_t i = static_cast<size_t>(blockIdx.x) * 256ull + threadIdx.x; i < n4; i += step) {
    const uint2 u = __ldg(s4 + i);
    const float2 f01 = __half22float2(*reinterpret_cast<const __half2*>(&u.x));
    const float2 f23 = __half22float2(*reinterpret_cast<const __half2*>(&u.y));
    d4[i] = make_float4(f01.x, f01.y, f23.x, f23.y);
  }
}

inline bool try_launch_gdn_step_norm(
    int R, const WindowHeader* hdr, const Row* rows, const RequestSlot* slots, Pools p, int gl,
    const float* conv_out, const float* a_in, const float* b_in, const float* A, const float* dt_bias,
    const float* z, const float* ssm_norm, Dims d, float* y_out, cudaStream_t st,
    float* ob_scratch = nullptr, bool batch_invariant = false, unsigned* norm_cnt = nullptr) {
  const int mode = gdn_fuse_norm_mode();
  if (mode <= 0 || d.kd != 128 || d.vd != 128) return false;
  if (p.gdn_state_f16 != nullptr && !batch_invariant && R >= 1 && R <= 16 && d.v_heads > 0 && d.v_heads <= 64) {
    if (R >= 3) {
      gdn_step_norm_v4_fp16_kernel<<<dim3(d.v_heads, R), dim3(32, 8), 0, st>>>(
          hdr, rows, slots, p, gl, conv_out, a_in, b_in, A, dt_bias, z, ssm_norm, d, y_out);
      return true;
    }
    if (ob_scratch != nullptr) {
      gdn_step_norm_split2_v2_fp16_kernel<<<dim3(d.v_heads, 2, R), dim3(32, 8), 0, st>>>(
          hdr, rows, slots, p, gl, conv_out, a_in, b_in, A, dt_bias, z, ssm_norm, d, ob_scratch, y_out);
      return true;
    }
  }
  if (mode == 1 && R >= 1 && R <= 16 && d.v_heads > 0 && d.v_heads <= 64) {
    if (batch_invariant || R >= 3) {
      // Zero-atomic 128-bit float4 1-CTA-per-head (100% batch-invariant across R=1..16; >= 96 CTAs for R >= 3!)
      gdn_step_norm_v4_kernel<<<dim3(d.v_heads, R), dim3(32, 8), 0, st>>>(
          hdr, rows, slots, p, gl, conv_out, a_in, b_in, A, dt_bias, z, ssm_norm, d, y_out);
      return true;
    }
    // On TP-2/TP-4 where v_heads is sharded (e.g. 8 or 12), split2_v2 launches only 16..48 CTAs at R=1..2.
    // Switch to 1-warp COL_W=8 fused norm (128..384 CTAs, 0 __syncthreads()) while keeping single-GPU (v_heads>=32) on split2_v2!
    if (ob_scratch != nullptr && norm_cnt != nullptr && d.v_heads * 2 * R < 64 && gdn_step_norm_fuse_on()) {
      launch_gdn_step_norm(R, hdr, rows, slots, p, gl, conv_out, a_in, b_in, A, dt_bias, z, ssm_norm, norm_cnt, d, ob_scratch, y_out, st);
      return true;
    }
    if (ob_scratch != nullptr) {
      gdn_step_norm_split2_v2_kernel<<<dim3(d.v_heads, 2, R), dim3(32, 8), 0, st>>>(
          hdr, rows, slots, p, gl, conv_out, a_in, b_in, A, dt_bias, z, ssm_norm, d, ob_scratch, y_out);
      return true;
    }
  }
  if (mode == 3 && ob_scratch != nullptr && R >= 1 && R <= 16 && d.v_heads > 0 && d.v_heads <= 64) {
    gdn_step_norm_split_kernel<<<dim3(d.v_heads, 4, R), dim3(32, 4), 0, st>>>(
        hdr, rows, slots, p, gl, conv_out, a_in, b_in, A, dt_bias, z, ssm_norm, d, ob_scratch, y_out);
    return true;
  }
  if (R > 2) return false;
  gdn_step_norm_fused_kernel<<<dim3(d.v_heads, R), dim3(128, 4), 0, st>>>(
      hdr, rows, slots, p, gl, conv_out, a_in, b_in, A, dt_bias, z, ssm_norm, d, y_out);
  return true;
}

// ---- QSA -----------------------------------------------------------------------------------------------------------
// rotary on the first `rot` dims (rotate-half), angle in double as the reference (or fast FP32 sincosf on 1:64 FP64 consumer GPUs when enabled)
__device__ __forceinline__ void rope_smem(float* x, int rot, int pos, const float* inv_freq, int fast_fp32 = -1) {
  const int half = rot / 2;
  const int i = threadIdx.x;
  float x1 = 0.f, x2 = 0.f, c = 0.f, s = 0.f;
  if (i < half) {
#if VX_ARCH_SLOW_FP64
    if (use_fast_fp32_math(fast_fp32)) {
      const float af = __fmul_rn(static_cast<float>(pos), inv_freq[i]);
      sincosf(af, &s, &c);
    } else
#endif
    {
      (void)fast_fp32;
      const double a = static_cast<double>(pos) * static_cast<double>(inv_freq[i]);
      double sd, cd;
      sincos(a, &sd, &cd);
      c = static_cast<float>(cd), s = static_cast<float>(sd);
    }
    x1 = x[i], x2 = x[i + half];
  }
  __syncthreads();
  if (i < half) {
    x[i] = __fsub_rn(__fmul_rn(x1, c), __fmul_rn(x2, s));
    x[i + half] = __fadd_rn(__fmul_rn(x2, c), __fmul_rn(x1, s));
  }
  __syncthreads();
}
// Qwen4 / Qwen3-VL 3D interleaved M-RoPE (section=[11,11,10]): falls through to standard 1D rope_smem
// at `pos + slot_rope_delta[req]` when no multimodal prefill table is active (zero text-only overhead).
__device__ __forceinline__ void rope_smem_mrope(float* x, int rot, int pos, int req,
                                                const Pools& p, const float* inv_freq, int fast_fp32 = -1) {
  if (p.mrope_pos != nullptr && req == p.mrope_req) {
    int pt = 0, ph = 0, pw = 0;
    const int rel = pos - p.mrope_base;
    if (rel >= 0 && rel < p.mrope_len) {
      pt = p.mrope_pos[rel * 3 + 0];
      ph = p.mrope_pos[rel * 3 + 1];
      pw = p.mrope_pos[rel * 3 + 2];
    } else {
      const int dp = pos + p.mrope_prev_delta;
      pt = ph = pw = dp;
    }
    if (pt == ph && ph == pw) {
      rope_smem(x, rot, pt, inv_freq, fast_fp32);
      return;
    }
    const int half = rot / 2;
    const int i = threadIdx.x;
    float x1 = 0.f, x2 = 0.f, c = 0.f, s = 0.f;
    if (i < half) {
      int pi = pt;
      if ((i % 3) == 1 && i < p.mrope_sec[1] * 3) pi = ph;
      else if ((i % 3) == 2 && i < p.mrope_sec[2] * 3) pi = pw;
#if VX_ARCH_SLOW_FP64
      if (use_fast_fp32_math(fast_fp32)) {
        const float af = __fmul_rn(static_cast<float>(pi), inv_freq[i]);
        sincosf(af, &s, &c);
      } else
#endif
      {
        (void)fast_fp32;
        const double a = static_cast<double>(pi) * static_cast<double>(inv_freq[i]);
        double sd, cd;
        sincos(a, &sd, &cd);
        c = static_cast<float>(cd), s = static_cast<float>(sd);
      }
      x1 = x[i], x2 = x[i + half];
    }
    __syncthreads();
    if (i < half) {
      x[i] = __fsub_rn(__fmul_rn(x1, c), __fmul_rn(x2, s));
      x[i + half] = __fadd_rn(__fmul_rn(x2, c), __fmul_rn(x1, s));
    }
    __syncthreads();
    return;
  }
  const int rdelta = (p.slot_rope_delta != nullptr) ? p.slot_rope_delta[req] : 0;
  rope_smem(x, rot, pos + rdelta, inv_freq, fast_fp32);
}
// RMSNorm of n (<= 256) values in smem with weights w (the GGUF weights include HF's 1 + w)
__device__ __forceinline__ void rmsnorm_smem(float* x, int n, const float* w, float eps, float* sh) {
  const int i = threadIdx.x;
  const float v = i < n ? x[i] : 0.f;
  const float ss = block_sum(v * v, sh);
  const float rr = 1.f / sqrtf(ss / static_cast<float>(n) + eps);
  __syncthreads();
  if (i < n) x[i] = v * rr * w[i];
  __syncthreads();
}

// Per row: q heads (norm + rope), k heads (norm + rope -> fp16 KV page), v (fp16), indexer q heads (norm + rope),
// the raw indexer key into the request's ring and, when the row completes a 4-token block, the pooled block key
// (mean of the 4 raw keys -> norm -> rope at the block start), as the reference's qsa() does each step.
// Blocks: [0, q_heads) q heads, [q_heads, +kv_heads) k/v heads, then ix_heads indexer heads, then one for the key.
template <KvMode KM = kDefaultKvMode>
__global__ void __launch_bounds__(256) qsa_prep_kernel(const WindowHeader* hdr, const Row* rows, const RequestSlot* slots,
                                                       Pools p, int ql, const float* qg, const float* kin, const float* vin,
                                                       const float* iq_in, const float* rk_in, const float* q_norm,
                                                       const float* k_norm, const float* iq_norm, const float* ik_norm,
                                                       const float* inv_freq, Dims d, float* q_out, float* iq_out,
                                                       int fast_fp32 = -1) {
  __shared__ float x[256];
  __shared__ float sh[32];
  const int r = blockIdx.y, b = blockIdx.x, i = threadIdx.x;
  if (r >= hdr->n_rows) return;
  const Row row = rows[r];
  const RequestSlot rs = slots[row.req];
  const int pos = row.pos;
  if (b < d.q_heads) {
    x[i] = qg[static_cast<int64_t>(r) * d.q_heads * d.hd * 2 + b * 2 * d.hd + i];
    __syncthreads();
    rmsnorm_smem(x, d.hd, q_norm, d.eps, sh);
    rope_smem_mrope(x, d.rot, pos, row.req, p, inv_freq, fast_fp32);
    if constexpr (KvTypes<KM>::k_is_q4) {
      kvq4_hadamard256_inplace(x, i);
    }
    q_out[static_cast<int64_t>(r) * d.q_heads * d.hd + b * d.hd + i] = x[i];
  } else if (b < d.q_heads + d.kv_heads) {
    const int j = b - d.q_heads;
    x[i] = kin[static_cast<int64_t>(r) * d.kv_heads * d.hd + j * d.hd + i];
    __syncthreads();
    rmsnorm_smem(x, d.hd, k_norm, d.eps, sh);
    rope_smem_mrope(x, d.rot, pos, row.req, p, inv_freq, fast_fp32);
    const int page_id = page_of(p.block_table[rs.kv_table + ql * d.max_pages + pos / d.page]);
    bool is_ram = false;
    const int64_t k = kv_index_tier(d, p, ql, page_id, pos % d.page, j, is_ram);
    if constexpr (KvTypes<KM>::k_is_int8) {
      kvq8_store_row(p.k_tier_as<int8_t>(is_ram), p.k_scale_tier(is_ram), k, x[i], sh);
    } else if constexpr (KvTypes<KM>::k_is_q4) {
      kvq4_hadamard256_inplace(x, i);
      const float k_rot = x[i];
      const float k_hat = kvq4_store_row_nohad(p.k_tier_as<uint8_t>(is_ram), p.k_scale_u8_tier(is_ram), k, k_rot);
      if (uint32_t* qjl_p = p.k_qjl_tier(is_ram)) kvq4_store_qjl_256(qjl_p, k >> 8, k_rot, k_hat, x);
    } else {
      using KT = typename KvTypes<KM>::k_t;
      kv_put(p.k_tier_as<KT>(is_ram)[k + i], x[i]);
    }
    const float v_in_val = vin[static_cast<int64_t>(r) * d.kv_heads * d.hd + j * d.hd + i];
    if constexpr (KvTypes<KM>::v_is_int8) {
      kvq8_store_row(p.v_tier_as<int8_t>(is_ram), p.v_scale_tier(is_ram), k, v_in_val, sh);
    } else if constexpr (KvTypes<KM>::v_is_q4) {
      (void)kvq4_store_row_nohad(p.v_tier_as<uint8_t>(is_ram), p.v_scale_u8_tier(is_ram), k, v_in_val);
    } else {
      using VT = typename KvTypes<KM>::v_t;
      kv_put(p.v_tier_as<VT>(is_ram)[k + i], v_in_val);
    }
  } else if (b < d.q_heads + d.kv_heads + d.ix_heads) {
    const int h = b - d.q_heads - d.kv_heads;
    if (i < d.ix_dim) x[i] = iq_in[static_cast<int64_t>(r) * d.ix_heads * d.ix_dim + h * d.ix_dim + i];
    __syncthreads();
    rmsnorm_smem(x, d.ix_dim, iq_norm, d.eps, sh);
    rope_smem_mrope(x, d.rot, pos, row.req, p, inv_freq, fast_fp32);
    if (i < d.ix_dim) iq_out[static_cast<int64_t>(r) * d.ix_heads * d.ix_dim + h * d.ix_dim + i] = x[i];
  } else {
    float* ring = p.raw_keys + (static_cast<int64_t>(rs.state) * p.n_qsa + ql) * 4 * d.ix_dim;
    if (i < d.ix_dim) ring[(pos % 4) * d.ix_dim + i] = rk_in[static_cast<int64_t>(r) * d.ix_dim + i];
    if (pos % d.ix_ratio != d.ix_ratio - 1) return;
    __threadfence_block();
    __syncthreads();
    if (i < d.ix_dim) {
      float s = 0.f;
      for (int t = 0; t < d.ix_ratio; ++t) s += ring[t * d.ix_dim + i];  // positions pos-3 .. pos in order
      x[i] = s / static_cast<float>(d.ix_ratio);
    }
    __syncthreads();
    rmsnorm_smem(x, d.ix_dim, ik_norm, d.eps, sh);
    const int start = pos - (d.ix_ratio - 1);
    rope_smem_mrope(x, d.rot, start, row.req, p, inv_freq, fast_fp32);
    const int blk = pos / d.ix_ratio;
    const int page_id = page_of(p.block_table[rs.kv_table + ql * d.max_pages + start / d.page]);
    const int per_page = d.page / d.ix_ratio;
    if (i < d.ix_dim) p.pooled[((static_cast<int64_t>(ql) * p.n_pages_total + page_id) * per_page + blk % per_page) * d.ix_dim + i] = x[i];
  }
}

inline void launch_qsa_prep(dim3 grid, cudaStream_t st, const WindowHeader* hdr, const Row* rows,
                            const RequestSlot* slots, Pools p, int ql, const float* qg, const float* kin,
                            const float* vin, const float* iq_in, const float* rk_in, const float* q_norm,
                            const float* k_norm, const float* iq_norm, const float* ik_norm, const float* inv_freq,
                            Dims d, float* q_out, float* iq_out, int fast_fp32 = -1) {
  switch (p.kv_mode) {
    case KvMode::F16:
      qsa_prep_kernel<KvMode::F16><<<grid, 256, 0, st>>>(hdr, rows, slots, p, ql, qg, kin, vin, iq_in, rk_in, q_norm, k_norm, iq_norm, ik_norm, inv_freq, d, q_out, iq_out, fast_fp32);
      return;
    case KvMode::K32V16:
      qsa_prep_kernel<KvMode::K32V16><<<grid, 256, 0, st>>>(hdr, rows, slots, p, ql, qg, kin, vin, iq_in, rk_in, q_norm, k_norm, iq_norm, ik_norm, inv_freq, d, q_out, iq_out, fast_fp32);
      return;
    case KvMode::F32:
      qsa_prep_kernel<KvMode::F32><<<grid, 256, 0, st>>>(hdr, rows, slots, p, ql, qg, kin, vin, iq_in, rk_in, q_norm, k_norm, iq_norm, ik_norm, inv_freq, d, q_out, iq_out, fast_fp32);
      return;
    case KvMode::Int8:
      qsa_prep_kernel<KvMode::Int8><<<grid, 256, 0, st>>>(hdr, rows, slots, p, ql, qg, kin, vin, iq_in, rk_in, q_norm, k_norm, iq_norm, ik_norm, inv_freq, d, q_out, iq_out, fast_fp32);
      return;
    case KvMode::Q4:
      qsa_prep_kernel<KvMode::Q4><<<grid, 256, 0, st>>>(hdr, rows, slots, p, ql, qg, kin, vin, iq_in, rk_in, q_norm, k_norm, iq_norm, ik_norm, inv_freq, d, q_out, iq_out, fast_fp32);
      return;
    case KvMode::K16V8:
      qsa_prep_kernel<KvMode::K16V8><<<grid, 256, 0, st>>>(hdr, rows, slots, p, ql, qg, kin, vin, iq_in, rk_in, q_norm, k_norm, iq_norm, ik_norm, inv_freq, d, q_out, iq_out, fast_fp32);
      return;
    case KvMode::K8V4:
      qsa_prep_kernel<KvMode::K8V4><<<grid, 256, 0, st>>>(hdr, rows, slots, p, ql, qg, kin, vin, iq_in, rk_in, q_norm, k_norm, iq_norm, ik_norm, inv_freq, d, q_out, iq_out, fast_fp32);
      return;
  }
}

// Indexer block scores: score(b) = sum_h max(0, iq_h . pooled_b) / sqrt(ix_dim) for the complete blocks of the row.
// One warp per block (lane = 4 dims), 8 blocks per CTA.
[[maybe_unused]] static __global__ void __launch_bounds__(256) qsa_scores_kernel(const WindowHeader* hdr, const Row* rows, const RequestSlot* slots,
                                                         Pools p, int ql, const float* iq, Dims d, float* scores) {
  const int r = blockIdx.y;
  if (r >= hdr->n_rows) return;
  const int lane = threadIdx.x & 31, w = threadIdx.x >> 5;
  const int b = blockIdx.x * 8 + w;
  const Row row = rows[r];
  const int n_blocks = (row.pos + 1) / d.ix_ratio;
  if (b >= n_blocks) return;
  const RequestSlot rs = slots[row.req];
  const int per_page = d.page / d.ix_ratio;
  const int page_id = page_of(p.block_table[rs.kv_table + ql * d.max_pages + (b * d.ix_ratio) / d.page]);
  const float4 k4 = *reinterpret_cast<const float4*>(
      p.pooled + ((static_cast<int64_t>(ql) * p.n_pages_total + page_id) * per_page + b % per_page) * d.ix_dim + 4 * lane);
  float s = 0.f;
  for (int h = 0; h < d.ix_heads; ++h) {
    const float4 q4 = *reinterpret_cast<const float4*>(iq + (static_cast<int64_t>(r) * d.ix_heads + h) * d.ix_dim + 4 * lane);
    float t = q4.x * k4.x;
    t = fmaf(q4.y, k4.y, t);
    t = fmaf(q4.z, k4.z, t);
    t = fmaf(q4.w, k4.w, t);
    t = group_sum<32>(t);
    s += fmaxf(0.f, t);
  }
  if (lane == 0) scores[static_cast<int64_t>(r) * d.max_blocks + b] = s / sqrtf(static_cast<float>(d.ix_dim));
}

// Token selection: the top ix_top_blocks complete blocks by score (ties: lower block) expanded to their tokens, plus the
// tail of the incomplete block; ascending positions. With n_blocks <= ix_top_blocks every token is selected.
// Radix select over the score bits (all scores >= 0, so float order = unsigned order), then an ordered compaction.
// Warp-parallel digit search (VoltaXceed, MIT): per radix pass warp 0 finds the digit
// (8 bins per lane, suffix scan over the lanes, ballot for the highest lane with a hit) where thread 0 walked the 256
// bins one by one - the same integer comparisons, so the same digit, `need` and ids; the histogram is kept per warp
// (folded after the pass). Contexts
// with <= ix_top_blocks blocks take the direct copy path.
[[maybe_unused]] static __global__ void __launch_bounds__(1024) qsa_select_kernel(const WindowHeader* hdr, const Row* rows, const float* scores,
                                                          Dims d, int32_t* sel, int32_t* n_sel, int sel_stride) {
  __shared__ uint32_t hist[32][256];
  __shared__ uint32_t prefix, need, scan[1024 / 32], scan_eq[1024 / 32];
  __shared__ int32_t base_out, base_eq;
  const int r = blockIdx.x;
  if (r >= hdr->n_rows) return;
  const int pos = rows[r].pos, n_vis = pos + 1;
  const int n_blocks = n_vis / d.ix_ratio;
  int32_t* out = sel + static_cast<int64_t>(r) * sel_stride;
  const uint32_t* key = reinterpret_cast<const uint32_t*>(scores + static_cast<int64_t>(r) * d.max_blocks);
  const int tid = threadIdx.x;
  if (n_blocks <= d.ix_top_blocks) {
    for (int t = tid; t < n_vis; t += blockDim.x) out[t] = t;
    if (tid == 0) n_sel[r] = n_vis;
    return;
  }
  const int lane = tid & 31, w = tid >> 5, nw = blockDim.x >> 5;
  if (tid == 0) prefix = 0, need = d.ix_top_blocks;
  for (int pass = 0; pass < 4; ++pass) {
    const int shift = 24 - 8 * pass;
    const uint32_t mask_hi = pass == 0 ? 0u : (0xffffffffu << (shift + 8));
    for (int i = lane; i < 256; i += 32) hist[w][i] = 0;
    __syncthreads();
    const uint32_t pf = prefix;
    for (int b = tid; b < n_blocks; b += blockDim.x) {
      const uint32_t k = key[b];
      if ((k & mask_hi) == pf) atomicAdd(&hist[w][(k >> shift) & 0xffu], 1u);
    }
    __syncthreads();
    if (tid < 256) {
      uint32_t s = 0;
      for (int w2 = 0; w2 < nw; ++w2) s += hist[w2][tid];
      hist[0][tid] = s;
    }
    __syncthreads();
    // old: acc = 0; for v = 255 .. 0 { if (acc + hist[v] >= need) { digit v; need -= acc; break; } acc += hist[v]; }
    // = the largest v with S(v) = sum_{v' >= v} hist[v'] >= need, need -= S(v + 1). Lane l owns bins 8l .. 8l + 7.
    if (w == 0) {
      const uint32_t nd = need;
      uint32_t v[8], tot = 0;
#pragma unroll
      for (int i = 0; i < 8; ++i) v[i] = hist[0][8 * lane + i], tot += v[i];
      uint32_t suf = tot;  // inclusive suffix over lanes lane .. 31
#pragma unroll
      for (int o = 1; o < 32; o <<= 1) {
        const uint32_t y = __shfl_down_sync(0xffffffffu, suf, o);
        if (lane + o < 32) suf += y;
      }
      uint32_t run = suf - tot;  // S(8 lane + 8)
      int hit = -1;
      uint32_t hit_acc = 0;
#pragma unroll
      for (int i = 7; i >= 0; --i)
        if (hit < 0) {
          if (run + v[i] >= nd) hit = 8 * lane + i, hit_acc = run;
          else run += v[i];
        }
      const unsigned m = __ballot_sync(0xffffffffu, hit >= 0);
      if (m != 0u) {
        const int src = 31 - __clz(static_cast<int>(m));
        const int dg = __shfl_sync(0xffffffffu, hit, src);
        const uint32_t a = __shfl_sync(0xffffffffu, hit_acc, src);
        if (lane == 0) prefix |= static_cast<uint32_t>(dg) << shift, need = nd - a;
      }
    }
    __syncthreads();
  }
  const uint32_t thr = prefix;
  const uint32_t take_eq = need;
  if (tid == 0) base_out = 0, base_eq = 0;
  __syncthreads();
  for (int c0 = 0; c0 < n_blocks; c0 += blockDim.x) {
    const int b = c0 + tid;
    const uint32_t k = b < n_blocks ? key[b] : 0u;
    const bool gt = b < n_blocks && k > thr, eq = b < n_blocks && k == thr;
    const uint32_t eq_ball = __ballot_sync(0xffffffffu, eq);
    if (lane == 0) scan_eq[w] = __popc(eq_ball);
    __syncthreads();
    int eq_before = base_eq;
    for (int k2 = 0; k2 < w; ++k2) eq_before += scan_eq[k2];
    eq_before += __popc(eq_ball & ((1u << lane) - 1u));
    const bool take = gt || (eq && static_cast<uint32_t>(eq_before) < take_eq);
    const uint32_t ball = __ballot_sync(0xffffffffu, take);
    if (lane == 0) scan[w] = __popc(ball);
    __syncthreads();
    int before = base_out;
    for (int k2 = 0; k2 < w; ++k2) before += scan[k2];
    before += __popc(ball & ((1u << lane) - 1u));
    if (take)
      for (int t = 0; t < d.ix_ratio; ++t) out[(before) * d.ix_ratio + t] = b * d.ix_ratio + t;
    __syncthreads();
    if (tid == 0) {
      int tot = 0, tot_eq = 0;
      for (int k2 = 0; k2 < static_cast<int>(blockDim.x / 32); ++k2) tot += scan[k2], tot_eq += scan_eq[k2];
      base_out += tot;
      base_eq += tot_eq;
    }
    __syncthreads();
  }
  const int nb_sel = d.ix_top_blocks;
  for (int t = n_blocks * d.ix_ratio + tid; t < n_vis; t += blockDim.x) out[nb_sel * d.ix_ratio + (t - n_blocks * d.ix_ratio)] = t;
  if (tid == 0) n_sel[r] = nb_sel * d.ix_ratio + (n_vis - n_blocks * d.ix_ratio);
}

inline constexpr int kQsaSelectParts = 16;
inline constexpr int kQsaSelectMaxTop = 512;

inline bool qsa_split_select_on() {
  static const bool on = [] {
    const char* s = std::getenv("VX_QSA_SPLIT_SELECT");
    return !s || !*s || std::atoi(s) != 0;
  }();
  return on;
}

// 128K+ Partitioned Exact Top-K (kernel 1 of 2): each of kQsaSelectParts CTAs per row selects the exact local
// top-ix_top_blocks blocks from its contiguous partition [b_start, b_end), tie-broken by ascending block index.
// Any global top-K block MUST appear in its partition's local top-K, and writing partitions 0..P-1 in ascending order
// keeps all candidates globally sorted by block index -> 100.0% bit-identical to qsa_select_kernel across 16x SMs.
[[maybe_unused]] static __global__ void __launch_bounds__(512) qsa_select_part_topk_kernel(
    const WindowHeader* hdr, const Row* rows, const float* scores, Dims d, uint32_t* cand_key, int32_t* cand_blk) {
  __shared__ uint32_t hist[16][256];
  __shared__ uint32_t prefix, need, scan[16], scan_eq[16];
  __shared__ int32_t base_out, base_eq;
  const int part = blockIdx.x, r = blockIdx.y;
  if (r >= hdr->n_rows) return;
  const int pos = rows[r].pos, n_vis = pos + 1;
  const int n_blocks = n_vis / d.ix_ratio;
  const int K = d.ix_top_blocks;
  if (n_blocks <= K) return;  // handled directly by qsa_select_merge_kernel
  const int tid = threadIdx.x, lane = tid & 31, w = tid >> 5;
  uint32_t* o_key = cand_key + (static_cast<int64_t>(r) * kQsaSelectParts + part) * K;
  int32_t* o_blk = cand_blk + (static_cast<int64_t>(r) * kQsaSelectParts + part) * K;
  const int chunk = (n_blocks + kQsaSelectParts - 1) / kQsaSelectParts;
  const int b_start = part * chunk;
  const int b_end = min(n_blocks, b_start + chunk);
  const int len = max(0, b_end - b_start);
  const uint32_t* key = reinterpret_cast<const uint32_t*>(scores + static_cast<int64_t>(r) * d.max_blocks);
  if (len <= K) {
    for (int i = tid; i < K; i += 512) {
      if (i < len) {
        o_key[i] = key[b_start + i];
        o_blk[i] = b_start + i;
      } else {
        o_key[i] = 0u;
        o_blk[i] = -1;
      }
    }
    return;
  }
  if (tid == 0) prefix = 0u, need = static_cast<uint32_t>(K);
  if (len <= 4096) {
    uint32_t rk[8];
#pragma unroll
    for (int u = 0; u < 8; ++u) {
      const int idx = u * 512 + tid;
      rk[u] = idx < len ? key[b_start + idx] : 0u;
    }
    for (int pass = 0; pass < 4; ++pass) {
      const int shift = 24 - 8 * pass;
      const uint32_t mask_hi = pass == 0 ? 0u : (0xffffffffu << (shift + 8));
      for (int i = lane; i < 256; i += 32) hist[w][i] = 0u;
      __syncthreads();
      const uint32_t pf = prefix;
#pragma unroll
      for (int u = 0; u < 8; ++u) {
        if (u * 512 + tid < len && (rk[u] & mask_hi) == pf)
          atomicAdd(&hist[w][(rk[u] >> shift) & 0xffu], 1u);
      }
      __syncthreads();
      if (tid < 256) {
        uint32_t s = 0u;
#pragma unroll
        for (int w2 = 0; w2 < 16; ++w2) s += hist[w2][tid];
        hist[0][tid] = s;
      }
      __syncthreads();
      if (w == 0) {
        const uint32_t nd = need;
        uint32_t v[8], tot = 0u;
#pragma unroll
        for (int i = 0; i < 8; ++i) v[i] = hist[0][8 * lane + i], tot += v[i];
        uint32_t suf = tot;
#pragma unroll
        for (int o = 1; o < 32; o <<= 1) {
          const uint32_t y = __shfl_down_sync(0xffffffffu, suf, o);
          if (lane + o < 32) suf += y;
        }
        uint32_t run = suf - tot;
        int hit = -1;
        uint32_t hit_acc = 0u;
#pragma unroll
        for (int i = 7; i >= 0; --i)
          if (hit < 0) {
            if (run + v[i] >= nd) hit = 8 * lane + i, hit_acc = run;
            else run += v[i];
          }
        const unsigned m = __ballot_sync(0xffffffffu, hit >= 0);
        if (m != 0u) {
          const int src = 31 - __clz(static_cast<int>(m));
          const int dg = __shfl_sync(0xffffffffu, hit, src);
          const uint32_t a = __shfl_sync(0xffffffffu, hit_acc, src);
          if (lane == 0) prefix |= static_cast<uint32_t>(dg) << shift, need = nd - a;
        }
      }
      __syncthreads();
    }
    const uint32_t thr = prefix, take_eq = need;
    if (tid == 0) base_out = 0, base_eq = 0;
    __syncthreads();
    for (int u = 0; u < 8; ++u) {
      const int idx = u * 512 + tid;
      if (u * 512 >= len) break;
      const bool valid = idx < len;
      const uint32_t k = rk[u];
      const bool gt = valid && k > thr, eq = valid && k == thr;
      const uint32_t eq_ball = __ballot_sync(0xffffffffu, eq);
      if (lane == 0) scan_eq[w] = __popc(eq_ball);
      __syncthreads();
      int eq_before = base_eq;
      for (int k2 = 0; k2 < w; ++k2) eq_before += scan_eq[k2];
      eq_before += __popc(eq_ball & ((1u << lane) - 1u));
      const bool take = gt || (eq && static_cast<uint32_t>(eq_before) < take_eq);
      const uint32_t ball = __ballot_sync(0xffffffffu, take);
      if (lane == 0) scan[w] = __popc(ball);
      __syncthreads();
      int before = base_out;
      for (int k2 = 0; k2 < w; ++k2) before += scan[k2];
      before += __popc(ball & ((1u << lane) - 1u));
      if (take) {
        o_key[before] = k;
        o_blk[before] = b_start + idx;
      }
      __syncthreads();
      if (tid == 0) {
        int tot = 0, tot_eq = 0;
        for (int k2 = 0; k2 < 16; ++k2) tot += scan[k2], tot_eq += scan_eq[k2];
        base_out += tot;
        base_eq += tot_eq;
      }
      __syncthreads();
    }
    return;
  }
  // General fallback for > 256K context (len > 4096 per partition)
  for (int pass = 0; pass < 4; ++pass) {
    const int shift = 24 - 8 * pass;
    const uint32_t mask_hi = pass == 0 ? 0u : (0xffffffffu << (shift + 8));
    for (int i = lane; i < 256; i += 32) hist[w][i] = 0u;
    __syncthreads();
    const uint32_t pf = prefix;
    for (int idx = tid; idx < len; idx += 512) {
      const uint32_t k = key[b_start + idx];
      if ((k & mask_hi) == pf) atomicAdd(&hist[w][(k >> shift) & 0xffu], 1u);
    }
    __syncthreads();
    if (tid < 256) {
      uint32_t s = 0u;
      for (int w2 = 0; w2 < 16; ++w2) s += hist[w2][tid];
      hist[0][tid] = s;
    }
    __syncthreads();
    if (w == 0) {
      const uint32_t nd = need;
      uint32_t v[8], tot = 0u;
#pragma unroll
      for (int i = 0; i < 8; ++i) v[i] = hist[0][8 * lane + i], tot += v[i];
      uint32_t suf = tot;
#pragma unroll
      for (int o = 1; o < 32; o <<= 1) {
        const uint32_t y = __shfl_down_sync(0xffffffffu, suf, o);
        if (lane + o < 32) suf += y;
      }
      uint32_t run = suf - tot;
      int hit = -1;
      uint32_t hit_acc = 0u;
#pragma unroll
      for (int i = 7; i >= 0; --i)
        if (hit < 0) {
          if (run + v[i] >= nd) hit = 8 * lane + i, hit_acc = run;
          else run += v[i];
        }
      const unsigned m = __ballot_sync(0xffffffffu, hit >= 0);
      if (m != 0u) {
        const int src = 31 - __clz(static_cast<int>(m));
        const int dg = __shfl_sync(0xffffffffu, hit, src);
        const uint32_t a = __shfl_sync(0xffffffffu, hit_acc, src);
        if (lane == 0) prefix |= static_cast<uint32_t>(dg) << shift, need = nd - a;
      }
    }
    __syncthreads();
  }
  const uint32_t thr = prefix, take_eq = need;
  if (tid == 0) base_out = 0, base_eq = 0;
  __syncthreads();
  for (int c0 = 0; c0 < len; c0 += 512) {
    const int idx = c0 + tid;
    const uint32_t k = idx < len ? key[b_start + idx] : 0u;
    const bool gt = idx < len && k > thr, eq = idx < len && k == thr;
    const uint32_t eq_ball = __ballot_sync(0xffffffffu, eq);
    if (lane == 0) scan_eq[w] = __popc(eq_ball);
    __syncthreads();
    int eq_before = base_eq;
    for (int k2 = 0; k2 < w; ++k2) eq_before += scan_eq[k2];
    eq_before += __popc(eq_ball & ((1u << lane) - 1u));
    const bool take = gt || (eq && static_cast<uint32_t>(eq_before) < take_eq);
    const uint32_t ball = __ballot_sync(0xffffffffu, take);
    if (lane == 0) scan[w] = __popc(ball);
    __syncthreads();
    int before = base_out;
    for (int k2 = 0; k2 < w; ++k2) before += scan[k2];
    before += __popc(ball & ((1u << lane) - 1u));
    if (take) {
      o_key[before] = k;
      o_blk[before] = b_start + idx;
    }
    __syncthreads();
    if (tid == 0) {
      int tot = 0, tot_eq = 0;
      for (int k2 = 0; k2 < 16; ++k2) tot += scan[k2], tot_eq += scan_eq[k2];
      base_out += tot;
      base_eq += tot_eq;
    }
    __syncthreads();
  }
}

// 128K+ Partitioned Exact Top-K (kernel 2 of 2): merges at most kQsaSelectParts * ix_top_blocks (<= 8,192) pre-filtered
// (key, orig_blk) candidates completely in registers (8 items/thread) -> exact bit-identical output as qsa_select_kernel.
[[maybe_unused]] static __global__ void __launch_bounds__(1024) qsa_select_merge_kernel(
    const WindowHeader* hdr, const Row* rows, const uint32_t* cand_key, const int32_t* cand_blk, Dims d,
    int32_t* sel, int32_t* n_sel, int sel_stride) {
  __shared__ uint32_t hist[32][256];
  __shared__ uint32_t prefix, need, scan[32], scan_eq[32];
  __shared__ int32_t base_out, base_eq;
  const int r = blockIdx.x;
  if (r >= hdr->n_rows) return;
  const int pos = rows[r].pos, n_vis = pos + 1;
  const int n_blocks = n_vis / d.ix_ratio;
  const int K = d.ix_top_blocks;
  int32_t* out = sel + static_cast<int64_t>(r) * sel_stride;
  const int tid = threadIdx.x;
  if (n_blocks <= K) {
    for (int t = tid; t < n_vis; t += 1024) out[t] = t;
    if (tid == 0) n_sel[r] = n_vis;
    return;
  }
  const int lane = tid & 31, w = tid >> 5;
  const int M = kQsaSelectParts * K;
  const uint32_t* r_key = cand_key + static_cast<int64_t>(r) * M;
  const int32_t* r_blk = cand_blk + static_cast<int64_t>(r) * M;
  uint32_t rk[8];
  int32_t rb[8];
#pragma unroll
  for (int u = 0; u < 8; ++u) {
    const int idx = u * 1024 + tid;
    if (idx < M) {
      rb[u] = r_blk[idx];
      rk[u] = rb[u] >= 0 ? r_key[idx] : 0u;
    } else {
      rb[u] = -1;
      rk[u] = 0u;
    }
  }
  if (tid == 0) prefix = 0u, need = static_cast<uint32_t>(K);
  for (int pass = 0; pass < 4; ++pass) {
    const int shift = 24 - 8 * pass;
    const uint32_t mask_hi = pass == 0 ? 0u : (0xffffffffu << (shift + 8));
    for (int i = lane; i < 256; i += 32) hist[w][i] = 0u;
    __syncthreads();
    const uint32_t pf = prefix;
#pragma unroll
    for (int u = 0; u < 8; ++u) {
      if (rb[u] >= 0 && (rk[u] & mask_hi) == pf)
        atomicAdd(&hist[w][(rk[u] >> shift) & 0xffu], 1u);
    }
    __syncthreads();
    if (tid < 256) {
      uint32_t s = 0u;
#pragma unroll
      for (int w2 = 0; w2 < 32; ++w2) s += hist[w2][tid];
      hist[0][tid] = s;
    }
    __syncthreads();
    if (w == 0) {
      const uint32_t nd = need;
      uint32_t v[8], tot = 0u;
#pragma unroll
      for (int i = 0; i < 8; ++i) v[i] = hist[0][8 * lane + i], tot += v[i];
      uint32_t suf = tot;
#pragma unroll
      for (int o = 1; o < 32; o <<= 1) {
        const uint32_t y = __shfl_down_sync(0xffffffffu, suf, o);
        if (lane + o < 32) suf += y;
      }
      uint32_t run = suf - tot;
      int hit = -1;
      uint32_t hit_acc = 0u;
#pragma unroll
      for (int i = 7; i >= 0; --i)
        if (hit < 0) {
          if (run + v[i] >= nd) hit = 8 * lane + i, hit_acc = run;
          else run += v[i];
        }
      const unsigned m = __ballot_sync(0xffffffffu, hit >= 0);
      if (m != 0u) {
        const int src = 31 - __clz(static_cast<int>(m));
        const int dg = __shfl_sync(0xffffffffu, hit, src);
        const uint32_t a = __shfl_sync(0xffffffffu, hit_acc, src);
        if (lane == 0) prefix |= static_cast<uint32_t>(dg) << shift, need = nd - a;
      }
    }
    __syncthreads();
  }
  const uint32_t thr = prefix, take_eq = need;
  if (tid == 0) base_out = 0, base_eq = 0;
  __syncthreads();
  for (int u = 0; u < 8; ++u) {
    if (u * 1024 >= M) break;
    const bool valid = rb[u] >= 0;
    const uint32_t k = rk[u];
    const bool gt = valid && k > thr, eq = valid && k == thr;
    const uint32_t eq_ball = __ballot_sync(0xffffffffu, eq);
    if (lane == 0) scan_eq[w] = __popc(eq_ball);
    __syncthreads();
    int eq_before = base_eq;
    for (int k2 = 0; k2 < w; ++k2) eq_before += scan_eq[k2];
    eq_before += __popc(eq_ball & ((1u << lane) - 1u));
    const bool take = gt || (eq && static_cast<uint32_t>(eq_before) < take_eq);
    const uint32_t ball = __ballot_sync(0xffffffffu, take);
    if (lane == 0) scan[w] = __popc(ball);
    __syncthreads();
    int before = base_out;
    for (int k2 = 0; k2 < w; ++k2) before += scan[k2];
    before += __popc(ball & ((1u << lane) - 1u));
    if (take) {
      const int b = rb[u];
      for (int t = 0; t < d.ix_ratio; ++t) out[before * d.ix_ratio + t] = b * d.ix_ratio + t;
    }
    __syncthreads();
    if (tid == 0) {
      int tot = 0, tot_eq = 0;
      for (int k2 = 0; k2 < 32; ++k2) tot += scan[k2], tot_eq += scan_eq[k2];
      base_out += tot;
      base_eq += tot_eq;
    }
    __syncthreads();
  }
  for (int t = n_blocks * d.ix_ratio + tid; t < n_vis; t += 1024)
    out[K * d.ix_ratio + (t - n_blocks * d.ix_ratio)] = t;
  if (tid == 0) n_sel[r] = K * d.ix_ratio + (n_vis - n_blocks * d.ix_ratio);
}

namespace detail_qsa_select {
struct DevQsaScratch {
  uint32_t* key = nullptr;
  int32_t* blk = nullptr;
  size_t cap = 0;
  cudaStream_t owner_st = nullptr;
  cudaEvent_t done_ev = nullptr;
  bool ev_recorded = false;
  bool inited = false;
};
inline std::mutex& qsa_scratch_mutex() {
  static std::mutex mtx;
  return mtx;
}
inline DevQsaScratch* qsa_scratch_pool() {
  static DevQsaScratch pool[16];
  return pool;
}
}  // namespace detail_qsa_select

inline void release_qsa_select_scratch(int dev, cudaStream_t st = nullptr) noexcept {
  if (dev < 0 || dev >= 16) return;
  std::lock_guard<std::mutex> lk(detail_qsa_select::qsa_scratch_mutex());
  auto& s = detail_qsa_select::qsa_scratch_pool()[dev];
  if (st == nullptr || s.owner_st == st) {
    s.owner_st = nullptr;
    s.ev_recorded = false;
  }
}

inline void launch_qsa_select(const WindowHeader* hdr, const Row* rows, int R, int max_n_blocks, const float* scores,
                              Dims d, int32_t* sel, int32_t* n_sel, int sel_stride, cudaStream_t st = nullptr,
                              uint32_t* ext_key = nullptr, int32_t* ext_blk = nullptr) {
  if (R <= 0) return;
  if (!qsa_split_select_on() || R > 32 || max_n_blocks < 4096 || d.ix_top_blocks <= 0 ||
      d.ix_top_blocks > kQsaSelectMaxTop || max_n_blocks <= 2 * d.ix_top_blocks) {
    qsa_select_kernel<<<R, 1024, 0, st>>>(hdr, rows, scores, d, sel, n_sel, sel_stride);
    return;
  }
  uint32_t* wk = ext_key;
  int32_t* wb = ext_blk;
  std::unique_lock<std::mutex> lk(detail_qsa_select::qsa_scratch_mutex(), std::defer_lock);
  detail_qsa_select::DevQsaScratch* scratch_used = nullptr;
  if (!wk || !wb) {
    cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
    if (cudaStreamIsCapturing(st, &cap) != cudaSuccess || cap != cudaStreamCaptureStatusNone) {
      (void)cudaGetLastError();
      qsa_select_kernel<<<R, 1024, 0, st>>>(hdr, rows, scores, d, sel, n_sel, sel_stride);
      return;
    }
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 16) {
      (void)cudaGetLastError();
      qsa_select_kernel<<<R, 1024, 0, st>>>(hdr, rows, scores, d, sel, n_sel, sel_stride);
      return;
    }
    const size_t need_elems = static_cast<size_t>(R) * kQsaSelectParts * static_cast<size_t>(d.ix_top_blocks);
    lk.lock();
    detail_qsa_select::DevQsaScratch& s = detail_qsa_select::qsa_scratch_pool()[dev];
    if (s.inited && s.owner_st != st && s.ev_recorded && s.done_ev != nullptr) {
      const cudaError_t qerr = cudaEventQuery(s.done_ev);
      if (qerr != cudaSuccess) {
        (void)cudaGetLastError();
        lk.unlock();
        qsa_select_kernel<<<R, 1024, 0, st>>>(hdr, rows, scores, d, sel, n_sel, sel_stride);
        return;
      }
      s.owner_st = nullptr;
      s.ev_recorded = false;
    }
    if (!s.done_ev) {
      if (cudaEventCreateWithFlags(&s.done_ev, cudaEventDisableTiming) != cudaSuccess) {
        s.done_ev = nullptr;
        (void)cudaGetLastError();
        lk.unlock();
        qsa_select_kernel<<<R, 1024, 0, st>>>(hdr, rows, scores, d, sel, n_sel, sel_stride);
        return;
      }
    }
    if (need_elems > s.cap) {
      const size_t alloc_elems = 32ull * kQsaSelectParts * kQsaSelectMaxTop;  // max 2 MB per device (1 MB key + 1 MB blk)
      if (s.key) {
        (void)cudaDeviceSynchronize();
        (void)cudaFree(s.key);
        (void)cudaFree(s.blk);
        s.key = nullptr;
        s.blk = nullptr;
        s.cap = 0;
      }
      if (cudaMalloc(&s.key, alloc_elems * sizeof(uint32_t)) != cudaSuccess ||
          cudaMalloc(&s.blk, alloc_elems * sizeof(int32_t)) != cudaSuccess) {
        if (s.key) (void)cudaFree(s.key);
        if (s.blk) (void)cudaFree(s.blk);
        s.key = nullptr;
        s.blk = nullptr;
        s.cap = 0;
        (void)cudaGetLastError();
        lk.unlock();
        qsa_select_kernel<<<R, 1024, 0, st>>>(hdr, rows, scores, d, sel, n_sel, sel_stride);
        return;
      }
      s.cap = alloc_elems;
    }
    s.owner_st = st;
    s.inited = true;
    wk = s.key;
    wb = s.blk;
    scratch_used = &s;
  }
  qsa_select_part_topk_kernel<<<dim3(kQsaSelectParts, static_cast<unsigned>(R)), 512, 0, st>>>(hdr, rows, scores, d, wk, wb);
  qsa_select_merge_kernel<<<static_cast<unsigned>(R), 1024, 0, st>>>(hdr, rows, wk, wb, d, sel, n_sel, sel_stride);
  if (scratch_used && scratch_used->done_ev) {
    scratch_used->ev_recorded = false;
    if (cudaEventRecord(scratch_used->done_ev, st) == cudaSuccess)
      scratch_used->ev_recorded = true;
    else
      (void)cudaGetLastError();
  }
}

// Attention of one query head over the row's selected tokens (GQA), output gated by sigmoid(gate). fp16 K/V pages.
template <KvMode KM = kDefaultKvMode>
__global__ void __launch_bounds__(256) qsa_attn_kernel(const WindowHeader* hdr, const Row* rows, const RequestSlot* slots,
                                                       Pools p, int ql, const float* q, const float* qg,
                                                       const int32_t* sel, const int32_t* n_sel, int sel_stride, Dims d,
                                                       float* att) {
  extern __shared__ float sc[];  // [sel_stride] scores
  __shared__ float qs[256];
  __shared__ float sh[32];
  const int h = blockIdx.x, r = blockIdx.y, tid = threadIdx.x, lane = tid & 31, w = tid >> 5;
  if (r >= hdr->n_rows) return;
  const RequestSlot rs = slots[rows[r].req];
  const int j = h / (d.q_heads / d.kv_heads);
  qs[tid] = q[static_cast<int64_t>(r) * d.q_heads * d.hd + h * d.hd + tid];
  __syncthreads();
  const int n = n_sel[r];
  const int32_t* tok = sel + static_cast<int64_t>(r) * sel_stride;
  const float scale = 1.f / sqrtf(static_cast<float>(d.hd));
  float qv[8];
#pragma unroll
  for (int k = 0; k < 8; ++k) qv[k] = qs[lane * 8 + k];
  float qjl[KvTypes<KM>::k_is_q4 ? 8 : 1];
  (void)qjl;
  if constexpr (KvTypes<KM>::k_is_q4) {
    if (p.k_qjl) kvq4_prep_q_qjl_warp8(qv, qjl, lane);
  }
  const bool has_ram = (p.n_ram_pages > 0);
  for (int t = w; t < n; t += 8) {
    const int ti = tok[t];
    const int page_id = page_of(p.block_table[rs.kv_table + ql * d.max_pages + ti / d.page]);
    bool is_ram = false;
    const int64_t k_base = has_ram ? kv_index_tier(d, p, ql, page_id, ti % d.page, j, is_ram)
                                   : kv_index(d, p, ql, page_id, ti % d.page, j);
    float s = 0.f;
    if constexpr (KvTypes<KM>::k_is_int8) {
      float kf8[8];
      kvq8_load8(has_ram ? p.k_tier_as<const int8_t>(is_ram) : p.k_as<const int8_t>(),
                 has_ram ? p.k_scale_tier(is_ram) : p.k_scale, k_base + lane * 8, kf8);
#pragma unroll
      for (int k = 0; k < 8; ++k) s = fmaf(qv[k], kf8[k], s);
    } else if constexpr (KvTypes<KM>::k_is_q4) {
      float kf8[8];
      kvq4_load8(has_ram ? p.k_tier_as<const uint8_t>(is_ram) : p.k_as<const uint8_t>(),
                 has_ram ? p.k_scale_u8_tier(is_ram) : p.k_scale_u8(), k_base + lane * 8, kf8);
#pragma unroll
      for (int k = 0; k < 8; ++k) s = fmaf(qv[k], kf8[k], s);
      if (const uint32_t* qjl_p = (has_ram ? p.k_qjl_tier(is_ram) : p.k_qjl)) s += kvq4_dot_qjl_warp8(qjl_p, k_base >> 8, qjl, lane);
    } else {
      using KT = typename KvTypes<KM>::k_t;
      const KT* kr = (has_ram ? p.k_tier_as<const KT>(is_ram) : p.k_as<const KT>()) + k_base + lane * 8;
#pragma unroll
      for (int k = 0; k < 8; ++k) s = fmaf(qv[k], kv_get(kr[k]), s);
    }
    s = group_sum<32>(s);
    if (lane == 0) sc[t] = s * scale;
  }
  __syncthreads();
  float mx = -INFINITY;
  for (int t = tid; t < n; t += blockDim.x) mx = fmaxf(mx, sc[t]);
  // block max
  {
    float m = mx;
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, o));
    __syncthreads();
    if (lane == 0) sh[w] = m;
    __syncthreads();
    m = lane < static_cast<int>(blockDim.x / 32) ? sh[lane] : -INFINITY;
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, o));
    mx = m;
  }
  float ssum = 0.f;
  for (int t = tid; t < n; t += blockDim.x) {
    const float e = expf(sc[t] - mx);
    sc[t] = e;
    ssum += e;
  }
  ssum = block_sum(ssum, sh);
  __syncthreads();
  float acc = 0.f;
#pragma unroll 4
  for (int t = 0; t < n; ++t) {
    const int ti = tok[t];
    const int page_id = page_of(p.block_table[rs.kv_table + ql * d.max_pages + ti / d.page]);
    bool is_ram = false;
    const int64_t v_base = (has_ram ? kv_index_tier(d, p, ql, page_id, ti % d.page, j, is_ram)
                                    : kv_index(d, p, ql, page_id, ti % d.page, j)) + tid;
    if constexpr (KvTypes<KM>::v_is_int8) {
      acc = fmaf(sc[t], kvq8_get(has_ram ? p.v_tier_as<const int8_t>(is_ram) : p.v_as<const int8_t>(),
                                 has_ram ? p.v_scale_tier(is_ram) : p.v_scale, v_base), acc);
    } else if constexpr (KvTypes<KM>::v_is_q4) {
      acc = fmaf(sc[t], kvq4_get(has_ram ? p.v_tier_as<const uint8_t>(is_ram) : p.v_as<const uint8_t>(),
                                 has_ram ? p.v_scale_u8_tier(is_ram) : p.v_scale_u8(), v_base), acc);
    } else {
      using VT = typename KvTypes<KM>::v_t;
      acc = fmaf(sc[t], kv_get((has_ram ? p.v_tier_as<const VT>(is_ram) : p.v_as<const VT>())[v_base]), acc);
    }
  }
  const float gate = qg[static_cast<int64_t>(r) * d.q_heads * d.hd * 2 + h * 2 * d.hd + d.hd + tid];
  att[static_cast<int64_t>(r) * d.q_heads * d.hd + h * d.hd + tid] = (acc / ssum) * sigmoid_f(gate);
}

inline void launch_qsa_attn(dim3 grid, size_t smem, cudaStream_t st, const WindowHeader* hdr, const Row* rows,
                            const RequestSlot* slots, Pools p, int ql, const float* q, const float* qg,
                            const int32_t* sel, const int32_t* n_sel, int sel_stride, Dims d, float* att) {
  switch (p.kv_mode) {
    case KvMode::F16:
      qsa_attn_kernel<KvMode::F16><<<grid, 256, smem, st>>>(hdr, rows, slots, p, ql, q, qg, sel, n_sel, sel_stride, d, att);
      return;
    case KvMode::K32V16:
      qsa_attn_kernel<KvMode::K32V16><<<grid, 256, smem, st>>>(hdr, rows, slots, p, ql, q, qg, sel, n_sel, sel_stride, d, att);
      return;
    case KvMode::F32:
      qsa_attn_kernel<KvMode::F32><<<grid, 256, smem, st>>>(hdr, rows, slots, p, ql, q, qg, sel, n_sel, sel_stride, d, att);
      return;
    case KvMode::Int8:
      qsa_attn_kernel<KvMode::Int8><<<grid, 256, smem, st>>>(hdr, rows, slots, p, ql, q, qg, sel, n_sel, sel_stride, d, att);
      return;
    case KvMode::Q4:
      qsa_attn_kernel<KvMode::Q4><<<grid, 256, smem, st>>>(hdr, rows, slots, p, ql, q, qg, sel, n_sel, sel_stride, d, att);
      return;
    case KvMode::K16V8:
      qsa_attn_kernel<KvMode::K16V8><<<grid, 256, smem, st>>>(hdr, rows, slots, p, ql, q, qg, sel, n_sel, sel_stride, d, att);
      return;
    case KvMode::K8V4:
      qsa_attn_kernel<KvMode::K8V4><<<grid, 256, smem, st>>>(hdr, rows, slots, p, ql, q, qg, sel, n_sel, sel_stride, d, att);
      return;
  }
}

inline cudaError_t set_qsa_attn_max_smem(KvMode m, int bytes) {
  switch (m) {
    case KvMode::F16: return cudaFuncSetAttribute(qsa_attn_kernel<KvMode::F16>, cudaFuncAttributeMaxDynamicSharedMemorySize, bytes);
    case KvMode::K32V16: return cudaFuncSetAttribute(qsa_attn_kernel<KvMode::K32V16>, cudaFuncAttributeMaxDynamicSharedMemorySize, bytes);
    case KvMode::F32: return cudaFuncSetAttribute(qsa_attn_kernel<KvMode::F32>, cudaFuncAttributeMaxDynamicSharedMemorySize, bytes);
    case KvMode::Int8: return cudaFuncSetAttribute(qsa_attn_kernel<KvMode::Int8>, cudaFuncAttributeMaxDynamicSharedMemorySize, bytes);
    case KvMode::Q4: return cudaFuncSetAttribute(qsa_attn_kernel<KvMode::Q4>, cudaFuncAttributeMaxDynamicSharedMemorySize, bytes);
    case KvMode::K16V8: return cudaFuncSetAttribute(qsa_attn_kernel<KvMode::K16V8>, cudaFuncAttributeMaxDynamicSharedMemorySize, bytes);
    case KvMode::K8V4: return cudaFuncSetAttribute(qsa_attn_kernel<KvMode::K8V4>, cudaFuncAttributeMaxDynamicSharedMemorySize, bytes);
  }
  return cudaErrorInvalidValue;
}

// ---- MoE ------------------------------------------------------------------------------------------------------------
// Router softmax (double, as the reference) and top-n_used, renormalised; shared-expert gate sigmoid. One block per row;
// the body is shared with S3's route + plan launch (offload k_route_plan), so both write the same bits.
__device__ __forceinline__ void moe_route_row(const WindowHeader* hdr, const float* logits, const float* sh_logit, Dims d,
                                              int32_t* chosen, float* wts, float* sg, int r, int fast_fp32 = -1) {
  __shared__ double dsh[32];
  __shared__ float fsh[32];
  __shared__ int ish[32];
  __shared__ double top_p[16];
  __shared__ int top_e[16];
  const int e = threadIdx.x, lane = e & 31, w = e >> 5, nw = blockDim.x >> 5;
  if (r >= hdr->n_rows) return;
  if (e < d.n_used) {
    top_e[e] = e;
    top_p[e] = 0.0;
  }
  const float raw_lg = e < d.n_expert ? logits[static_cast<int64_t>(r) * d.n_expert + e] : -INFINITY;
  const float lg = isnan(raw_lg) ? -INFINITY : raw_lg;
  // max
  float m = lg;
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, o));
  if (lane == 0) fsh[w] = m;
  __syncthreads();
  m = lane < nw ? fsh[lane] : -INFINITY;
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, o));
  const bool m_fin = isfinite(m);
#if VX_ARCH_SLOW_FP64
  if (use_fast_fp32_math(fast_fp32)) {
    const float pef = (e < d.n_expert && m_fin) ? expf(lg - m) : 0.f;
    float sf = pef;
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) sf += __shfl_xor_sync(0xffffffffu, sf, o);
    __syncthreads();
    if (lane == 0) fsh[w] = sf;
    __syncthreads();
    sf = lane < nw ? fsh[lane] : 0.f;
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) sf += __shfl_xor_sync(0xffffffffu, sf, o);
    const float pf = (sf > 0.f) ? (pef / sf) : (1.f / static_cast<float>(d.n_used));
    float* top_pf = reinterpret_cast<float*>(top_p);
    if (e < d.n_used) top_pf[e] = 0.f;
    bool taken = e >= d.n_expert;
    for (int k = 0; k < d.n_used; ++k) {
      float bv = taken ? -INFINITY : lg;
      int bi = taken ? 0x7fffffff : e;
#pragma unroll
      for (int o = 16; o > 0; o >>= 1) {
        const float ov = __shfl_xor_sync(0xffffffffu, bv, o);
        const int oi = __shfl_xor_sync(0xffffffffu, bi, o);
        if (ov > bv || (ov == bv && oi < bi)) bv = ov, bi = oi;
      }
      __syncthreads();
      if (lane == 0) fsh[w] = bv, ish[w] = bi;
      __syncthreads();
      bv = lane < nw ? fsh[lane] : -INFINITY;
      bi = lane < nw ? ish[lane] : 0x7fffffff;
#pragma unroll
      for (int o = 16; o > 0; o >>= 1) {
        const float ov = __shfl_xor_sync(0xffffffffu, bv, o);
        const int oi = __shfl_xor_sync(0xffffffffu, bi, o);
        if (ov > bv || (ov == bv && oi < bi)) bv = ov, bi = oi;
      }
      if (e == bi) {
        taken = true;
        top_pf[k] = pf;
        top_e[k] = e;
      }
    }
    __syncthreads();
    if (e == 0) {
      float top = 0.f;
      for (int k = 0; k < d.n_used; ++k) top += top_pf[k];
      for (int k = 0; k < d.n_used; ++k) {
        chosen[r * d.n_used + k] = top_e[k];
        wts[r * d.n_used + k] = (top > 0.f) ? (top_pf[k] / top) : (1.f / static_cast<float>(d.n_used));
      }
      sg[r] = sigmoid_f(sh_logit[r]);
    }
    return;
  }
#endif
  (void)fast_fp32;
  const double pe = (e < d.n_expert && m_fin) ? exp(static_cast<double>(lg - m)) : 0.0;
  double s = pe;
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) s += __shfl_xor_sync(0xffffffffu, s, o);
  __syncthreads();
  if (lane == 0) dsh[w] = s;
  __syncthreads();
  s = lane < nw ? dsh[lane] : 0.0;
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) s += __shfl_xor_sync(0xffffffffu, s, o);
  const double p = (s > 0.0) ? (pe / s) : (1.0 / static_cast<double>(d.n_used));
  // top-k by logit (= by p), ties: lower expert id
  bool taken = e >= d.n_expert;
  for (int k = 0; k < d.n_used; ++k) {
    float bv = taken ? -INFINITY : lg;
    int bi = taken ? 0x7fffffff : e;
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
      const float ov = __shfl_xor_sync(0xffffffffu, bv, o);
      const int oi = __shfl_xor_sync(0xffffffffu, bi, o);
      if (ov > bv || (ov == bv && oi < bi)) bv = ov, bi = oi;
    }
    __syncthreads();
    if (lane == 0) fsh[w] = bv, ish[w] = bi;
    __syncthreads();
    bv = lane < nw ? fsh[lane] : -INFINITY;
    bi = lane < nw ? ish[lane] : 0x7fffffff;
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
      const float ov = __shfl_xor_sync(0xffffffffu, bv, o);
      const int oi = __shfl_xor_sync(0xffffffffu, bi, o);
      if (ov > bv || (ov == bv && oi < bi)) bv = ov, bi = oi;
    }
    if (e == bi) {
      taken = true;
      top_p[k] = p;
      top_e[k] = e;
    }
  }
  __syncthreads();
  if (e == 0) {
    double top = 0;
    for (int k = 0; k < d.n_used; ++k) top += top_p[k];
    for (int k = 0; k < d.n_used; ++k) {
      chosen[r * d.n_used + k] = top_e[k];
      wts[r * d.n_used + k] = static_cast<float>((top > 0.0) ? (top_p[k] / top) : (1.0 / static_cast<double>(d.n_used)));
    }
    sg[r] = sigmoid_f(sh_logit[r]);
  }
}
[[maybe_unused]] static __global__ void __launch_bounds__(512) moe_route_kernel(const WindowHeader* hdr, const float* logits, const float* sh_logit,
                                                        Dims d, int32_t* chosen, float* wts, float* sg, int fast_fp32 = -1) {
  moe_route_row(hdr, logits, sh_logit, d, chosen, wts, sg, blockIdx.x, fast_fp32);
}

// The same result (chosen, wts, sg bit for bit) with 2 block barriers instead of 2 + 2 x n_used:
// max / exp / sum follow moe_route_row's exact order; the top n_used come
// from a bitonic sort of (logit, expert) inside each warp (better = larger logit, then lower expert: moe_route_row's
// order) and a merge of the 16 warps' sorted lists in warp 0; p = pe / s and the final divisions run on n_used lanes.
// Needs blockDim 512 (16 warps), n_expert <= 512 and n_used <= 16 (the caller checks).
__device__ __forceinline__ bool route_better(float va, int ia, float vb, int ib) { return va > vb || (va == vb && ia < ib); }
__device__ __forceinline__ void moe_route_row_v2(const WindowHeader* hdr, const float* logits, const float* sh_logit, Dims d,
                                                 int32_t* chosen, float* wts, float* sg, int r, int fast_fp32 = -1) {
  __shared__ double dsh[32];
  __shared__ float fsh[32];
  __shared__ float cv[16][16];
  __shared__ int ci[16][16];
  __shared__ double spe[512];
  __shared__ double top_p[16];
  __shared__ int top_e[16];
  const int e = threadIdx.x, lane = e & 31, w = e >> 5, nw = blockDim.x >> 5;
  const int NU = d.n_used;
  if (r >= hdr->n_rows) return;
  const float raw_lg = e < d.n_expert ? logits[static_cast<int64_t>(r) * d.n_expert + e] : -INFINITY;
  const float lg = isnan(raw_lg) ? -INFINITY : raw_lg;
  float m = lg;
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, o));
  if (lane == 0) fsh[w] = m;
  // warp bitonic sort: lane L ends with its warp's L-th best (it needs only lg, so it overlaps the max / exp / sum)
  float v = e < d.n_expert ? lg : -INFINITY;
  int id = e < d.n_expert ? e : 0x7fffffff;
#pragma unroll
  for (int k = 2; k <= 32; k <<= 1) {
#pragma unroll
    for (int j = k >> 1; j > 0; j >>= 1) {
      const float ov = __shfl_xor_sync(0xffffffffu, v, j);
      const int oi = __shfl_xor_sync(0xffffffffu, id, j);
      const bool keep_better = ((lane & j) == 0) == ((lane & k) == 0);
      if (keep_better ? route_better(ov, oi, v, id) : route_better(v, id, ov, oi)) v = ov, id = oi;
    }
  }
  if (lane < NU) cv[w][lane] = v, ci[w][lane] = id;
  __syncthreads();
  m = lane < nw ? fsh[lane] : -INFINITY;
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, o));
  const bool m_fin = isfinite(m);
#if VX_ARCH_SLOW_FP64
  if (use_fast_fp32_math(fast_fp32)) {
    const float pef = (e < d.n_expert && m_fin) ? expf(lg - m) : 0.f;
    float* spe_f = reinterpret_cast<float*>(spe);
    float* top_pf = reinterpret_cast<float*>(top_p);
    spe_f[e] = pef;
    float sf = pef;
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) sf += __shfl_xor_sync(0xffffffffu, sf, o);
    __syncthreads();
    if (lane == 0) fsh[w] = sf;
    __syncthreads();
    if (w != 0) return;
    sf = lane < nw ? fsh[lane] : 0.f;
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) sf += __shfl_xor_sync(0xffffffffu, sf, o);
    int h = 0;
    float hv = lane < nw ? cv[lane][0] : -INFINITY;
    int hi = lane < nw ? ci[lane][0] : 0x7fffffff;
    int mine = -1;
    for (int k = 0; k < NU; ++k) {
      float bv = hv;
      int bi = hi;
#pragma unroll
      for (int o = 8; o > 0; o >>= 1) {
        const float ov = __shfl_xor_sync(0xffffffffu, bv, o, 16);
        const int oi = __shfl_xor_sync(0xffffffffu, bi, o, 16);
        if (route_better(ov, oi, bv, bi)) bv = ov, bi = oi;
      }
      if (lane == k) mine = bi;
      if (lane < nw && hi == bi) {
        ++h;
        hv = h < NU ? cv[lane][h] : -INFINITY;
        hi = h < NU ? ci[lane][h] : 0x7fffffff;
      }
    }
    if (lane < NU) {
      const int safe_e = (mine >= 0 && mine < d.n_expert) ? mine : lane;
      top_e[lane] = safe_e;
      top_pf[lane] = (sf > 0.f) ? (spe_f[safe_e] / sf) : (1.f / static_cast<float>(NU));
    }
    __syncwarp();
    float top = 0.f;
    for (int k = 0; k < NU; ++k) top += top_pf[k];
    if (lane < NU) {
      chosen[r * NU + lane] = top_e[lane];
      wts[r * NU + lane] = (top > 0.f) ? (top_pf[lane] / top) : (1.f / static_cast<float>(NU));
    }
    if (lane == 0) sg[r] = sigmoid_f(sh_logit[r]);
    return;
  }
#endif
  (void)fast_fp32;
  const double pe = (e < d.n_expert && m_fin) ? exp(static_cast<double>(lg - m)) : 0.0;
  spe[e] = pe;
  double s = pe;
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) s += __shfl_xor_sync(0xffffffffu, s, o);
  if (lane == 0) dsh[w] = s;
  __syncthreads();
  if (w != 0) return;
  s = lane < nw ? dsh[lane] : 0.0;
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) s += __shfl_xor_sync(0xffffffffu, s, o);
  // merge: lane L < nw owns warp L's sorted list; n_used rounds of a 16-lane arg-best of the list heads
  int h = 0;
  float hv = lane < nw ? cv[lane][0] : -INFINITY;
  int hi = lane < nw ? ci[lane][0] : 0x7fffffff;
  int mine = -1;
  for (int k = 0; k < NU; ++k) {
    float bv = hv;
    int bi = hi;
#pragma unroll
    for (int o = 8; o > 0; o >>= 1) {
      const float ov = __shfl_xor_sync(0xffffffffu, bv, o, 16);
      const int oi = __shfl_xor_sync(0xffffffffu, bi, o, 16);
      if (route_better(ov, oi, bv, bi)) bv = ov, bi = oi;
    }
    if (lane == k) mine = bi;
    if (lane < nw && hi == bi) {
      ++h;
      hv = h < NU ? cv[lane][h] : -INFINITY;
      hi = h < NU ? ci[lane][h] : 0x7fffffff;
    }
  }
  if (lane < NU) {
    const int safe_e = (mine >= 0 && mine < d.n_expert) ? mine : lane;
    top_e[lane] = safe_e;
    top_p[lane] = (s > 0.0) ? (spe[safe_e] / s) : (1.0 / static_cast<double>(NU));
  }
  __syncwarp();
  double top = 0;
  for (int k = 0; k < NU; ++k) top += top_p[k];
  if (lane < NU) {
    chosen[r * NU + lane] = top_e[lane];
    wts[r * NU + lane] = static_cast<float>((top > 0.0) ? (top_p[lane] / top) : (1.0 / static_cast<double>(NU)));
  }
  if (lane == 0) sg[r] = sigmoid_f(sh_logit[r]);
}

// Per-layer residency plan (one CTA, one thread per expert). Cells (row, k) whose expert is resident point at its VRAM
// slot; every missing expert gets one staging slot (ascending expert id, so the plan is reproducible) and one work
// descriptor (ExpertFetch, grade 0, lane LinkPull, row mask = the rows that chose it). A fetched expert serves all its
// rows. Counters: cells / misses per layer.
// Technique borrowed: device-side residency plan with a block prefix scan (Strata resident_plan_par_kernel, commit
// 8183c6b6, verify_kernels.cu, MIT (c) 2026 Niko1221 and the Strata contributors) - adapted to partial residency
// (resident subset + miss list) rather than all-or-nothing.
struct MoeStats {
  unsigned long long cells, misses, miss_bytes, windows;
};
[[maybe_unused]] static __global__ void __launch_bounds__(512) moe_plan_kernel(const WindowHeader* hdr, const exec::RowGroup* groups, int layer,
                                                       const int32_t* chosen,
                                                       const uint64_t* vram_ptr, uint64_t staging, uint64_t slot_bytes,
                                                       uint32_t expert_bytes, float miss_us, Dims d,
                                                       uint64_t* cell_ptr, exec::WorkDesc* list, exec::WorkList* list_hdr,
                                                       MoeStats* stats) {
  __shared__ unsigned long long mask[512][exec::kMaskWords];
  __shared__ int slot_of[512];
  __shared__ int wsum[16];
  const int e = threadIdx.x, lane = e & 31, w = e >> 5;
  const int n_rows = hdr->n_rows, n_cells = n_rows * d.n_used;
  for (int k = 0; k < exec::kMaskWords; ++k) mask[e][k] = 0ull;
  __syncthreads();
  for (int c = e; c < n_cells; c += blockDim.x) {
    const int ex = chosen[c], g = group_of(groups, hdr->n_groups, c / d.n_used);
    atomicOr(&mask[ex][g >> 6], 1ull << (g & 63));
  }
  __syncthreads();
  bool used = false;
  if (e < d.n_expert)
    for (int k = 0; k < exec::kMaskWords; ++k) used |= mask[e][k] != 0ull;
  const uint64_t res = (e < d.n_expert) ? vram_ptr[static_cast<int64_t>(layer) * d.n_expert + e] : 0ull;
  const bool miss = (e < d.n_expert) && used && res == 0;
  // exclusive prefix scan of `miss` over the 512 experts
  const unsigned ball = __ballot_sync(0xffffffffu, miss);
  if (lane == 0) wsum[w] = __popc(ball);
  __syncthreads();
  int before = __popc(ball & ((1u << lane) - 1u));
  for (int k = 0; k < w; ++k) before += wsum[k];
  slot_of[e] = miss ? before : -1;
  if (miss) {
    exec::WorkDesc wd{};
    wd.kind = exec::WorkKind::ExpertFetch;
    wd.deadline = exec::Deadline::ThisLayer;
    wd.lane = exec::LaneId::LinkPull;
    wd.layer = static_cast<int16_t>(layer);
    wd.item = e;
    wd.chunk = 0;
    wd.n_chunks = 1;
    wd.value_us = miss_us;
    wd.lane_inst = 0;               // this card
    wd.epoch = hdr->epoch;
    wd.ticket = hdr->epoch;         // S1: one use of each staging slot per window
    wd.take = hdr->epoch - 1u;      // not taken (rule 1: words start one below the target)
    wd.dst = static_cast<uint32_t>(before);
    wd.result = static_cast<uint32_t>(before);
    wd.rows_off = 0;                // fetch work: no row list (the cells read the routing table)
    wd.rows_n = 0;
    wd.route = static_cast<uint16_t>(layer);
    wd.ram_node = 0xff;
    for (int k = 0; k < exec::kMaskWords; ++k) wd.groups[k] = mask[e][k];
    list[before] = wd;
  }
  __syncthreads();
  for (int c = e; c < n_cells; c += blockDim.x) {
    const int ex = chosen[c];
    const uint64_t rp = vram_ptr[static_cast<int64_t>(layer) * d.n_expert + ex];
    cell_ptr[c] = rp ? rp : staging + static_cast<uint64_t>(slot_of[ex]) * slot_bytes;
  }
  if (e == 0) {
    int n_miss = 0;
    for (int k = 0; k < static_cast<int>(blockDim.x / 32); ++k) n_miss += wsum[k];
    list_hdr->n = static_cast<uint32_t>(n_miss);
    list_hdr->bytes = static_cast<uint32_t>(n_miss) * expert_bytes;
    list_hdr->epoch = hdr->epoch;
    stats[layer].cells += static_cast<unsigned long long>(n_cells);
    stats[layer].misses += static_cast<unsigned long long>(n_miss);
    stats[layer].miss_bytes += static_cast<unsigned long long>(n_miss) * expert_bytes;
    stats[layer].windows += 1ull;
  }
}

// Synchronous SM pull: the CTAs copy every listed expert from pinned host RAM (mapped pointer) to its staging slot in
// 64 KiB chunks over PCIe. No static shared memory (link-sched: a pull kernel with static smem never overlapped).
[[maybe_unused]] static __global__ void __launch_bounds__(256) moe_pull_kernel(int layer, const uint64_t* host_ptr, uint64_t staging,
                                                       uint64_t slot_bytes, uint32_t expert_bytes, Dims d,
                                                       const exec::WorkDesc* list, const exec::WorkList* list_hdr) {
  constexpr uint32_t kChunk = 64 * 1024;
  const uint32_t n = list_hdr->n;
  const uint32_t units = (expert_bytes + kChunk - 1) / kChunk;
  for (uint32_t u = blockIdx.x; u < n * units; u += gridDim.x) {
    const uint32_t m = u / units, c = u % units;
    const exec::WorkDesc& wd = list[m];  // S1 is synchronous: the kernel boundary is the done signal (no WorkDone words)
    const uint8_t* src = reinterpret_cast<const uint8_t*>(host_ptr[static_cast<int64_t>(layer) * d.n_expert + wd.item]) +
                         static_cast<uint64_t>(c) * kChunk;
    uint8_t* dst = reinterpret_cast<uint8_t*>(staging + static_cast<uint64_t>(wd.dst) * slot_bytes) + static_cast<uint64_t>(c) * kChunk;
    const uint32_t len = min(kChunk, expert_bytes - c * kChunk);
    if (((reinterpret_cast<uintptr_t>(src) | reinterpret_cast<uintptr_t>(dst)) & 15u) == 0u) {
      const uint4* s4 = reinterpret_cast<const uint4*>(src);
      uint4* d4 = reinterpret_cast<uint4*>(dst);
      for (uint32_t i = threadIdx.x; i < len / 16; i += blockDim.x) d4[i] = __ldcs(s4 + i);
      const uint32_t rem0 = len & ~15u;
      if (rem0 + threadIdx.x < len) dst[rem0 + threadIdx.x] = src[rem0 + threadIdx.x];
    } else {
      for (uint32_t i = threadIdx.x; i < len; i += blockDim.x) dst[i] = src[i];
    }
  }
}

// Routed expert gate + up for one cell (row, k): h = silu(gate . x) * (up . x), rows 0 .. ff of the expert blob
// [gate | up | down] at cell_ptr[cell]. Lane partition as gemv_kernel (LPR lanes per output row, groups ascending).
template <int T, int LPR>
__global__ void __launch_bounds__(128) expert_gate_up_kernel(const WindowHeader* hdr, const uint64_t* cell_ptr,
                                                             int64_t slab_bytes, const float* x, Dims d, float* hbuf) {
  constexpr int RPW = 32 / LPR, GPB = Fmt<T>::BE / 32;
  const int cell = blockIdx.y, r = cell / d.n_used;
  if (r >= hdr->n_rows || !cell_ptr[cell]) return;  // 0 = a cell the S3 CPU lane computes
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, li = lane % LPR;
  const int o = (blockIdx.x * 4 + warp) * RPW + lane / LPR;
  const bool valid = o < d.ff;
  const int64_t row_bytes = slab_bytes / d.ff;
  const uint8_t* base = reinterpret_cast<const uint8_t*>(cell_ptr[cell]);
  const float* xr = x + static_cast<int64_t>(r) * d.H;
  float ag = 0.f, au = 0.f;
  if (valid) {
    const uint8_t* wg = base + o * row_bytes;
    const uint8_t* wu = base + slab_bytes + o * row_bytes;
    for (int g = li; g < d.H / 32; g += LPR) {
      float wv[32];
      const int64_t off = static_cast<int64_t>(g / GPB) * Fmt<T>::BB;
      const float4* xp = reinterpret_cast<const float4*>(xr + 32 * g);
      deq32<T>(wg + off, g % GPB, wv);
#pragma unroll
      for (int k = 0; k < 8; ++k) {
        const float4 xv = __ldg(xp + k);
        ag = fmaf(wv[4 * k], xv.x, ag), ag = fmaf(wv[4 * k + 1], xv.y, ag);
        ag = fmaf(wv[4 * k + 2], xv.z, ag), ag = fmaf(wv[4 * k + 3], xv.w, ag);
      }
      deq32<T>(wu + off, g % GPB, wv);
#pragma unroll
      for (int k = 0; k < 8; ++k) {
        const float4 xv = __ldg(xp + k);
        au = fmaf(wv[4 * k], xv.x, au), au = fmaf(wv[4 * k + 1], xv.y, au);
        au = fmaf(wv[4 * k + 2], xv.z, au), au = fmaf(wv[4 * k + 3], xv.w, au);
      }
    }
  }
  ag = group_sum<LPR>(ag);
  au = group_sum<LPR>(au);
  if (valid && li == 0) hbuf[static_cast<int64_t>(cell) * d.ff + o] = silu_f(ag) * au;
}
// Routed expert down for one cell: out[cell] = down . h[cell] (the third slab of the blob).
template <int T, int LPR>
__global__ void __launch_bounds__(128) expert_down_kernel(const WindowHeader* hdr, const uint64_t* cell_ptr,
                                                          int64_t gu_slab_bytes, int64_t down_row_bytes, const float* hbuf,
                                                          Dims d, float* out) {
  constexpr int RPW = 32 / LPR, GPB = Fmt<T>::BE / 32;
  const int cell = blockIdx.y, r = cell / d.n_used;
  if (r >= hdr->n_rows || !cell_ptr[cell]) return;  // 0 = a cell the S3 CPU lane computes
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, li = lane % LPR;
  const int o = (blockIdx.x * 4 + warp) * RPW + lane / LPR;
  const bool valid = o < d.H;
  const uint8_t* base = reinterpret_cast<const uint8_t*>(cell_ptr[cell]) + 2 * gu_slab_bytes;
  const float* hr = hbuf + static_cast<int64_t>(cell) * d.ff;
  float a = 0.f;
  if (valid) {
    const uint8_t* wr = base + o * down_row_bytes;
    for (int g = li; g < d.ff / 32; g += LPR) {
      float wv[32];
      deq32<T>(wr + static_cast<int64_t>(g / GPB) * Fmt<T>::BB, g % GPB, wv);
      const float4* xp = reinterpret_cast<const float4*>(hr + 32 * g);
#pragma unroll
      for (int k = 0; k < 8; ++k) {
        const float4 xv = __ldg(xp + k);
        a = fmaf(wv[4 * k], xv.x, a), a = fmaf(wv[4 * k + 1], xv.y, a);
        a = fmaf(wv[4 * k + 2], xv.z, a), a = fmaf(wv[4 * k + 3], xv.w, a);
      }
    }
  }
  a = group_sum<LPR>(a);
  if (valid && li == 0) out[static_cast<int64_t>(cell) * d.H + o] = a;
}

template <int LPR>
__global__ void __launch_bounds__(128) expert_gate_up_rt_kernel(int type, const WindowHeader* hdr, const uint64_t* cell_ptr,
                                                                int64_t slab_bytes, const float* x, Dims d, float* hbuf) {
  constexpr int RPW = 32 / LPR;
  const int cell = blockIdx.y, r = cell / d.n_used;
  if (r >= hdr->n_rows || !cell_ptr[cell]) return;
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, li = lane % LPR;
  const int o = (blockIdx.x * 4 + warp) * RPW + lane / LPR;
  const bool valid = o < d.ff;
  const int64_t row_bytes = slab_bytes / d.ff;
  const uint8_t* base = reinterpret_cast<const uint8_t*>(cell_ptr[cell]);
  const float* xr = x + static_cast<int64_t>(r) * d.H;
  float ag = 0.f, au = 0.f;
  if (valid) {
    const uint8_t* wg = base + o * row_bytes;
    const uint8_t* wu = base + slab_bytes + o * row_bytes;
    for (int g = li; g < d.H / 32; g += LPR) {
      float wv[32];
      const float4* xp = reinterpret_cast<const float4*>(xr + 32 * g);
      deq32_rt(type, wg, g, wv);
#pragma unroll
      for (int k = 0; k < 8; ++k) {
        const float4 xv = __ldg(xp + k);
        ag = fmaf(wv[4 * k], xv.x, ag), ag = fmaf(wv[4 * k + 1], xv.y, ag);
        ag = fmaf(wv[4 * k + 2], xv.z, ag), ag = fmaf(wv[4 * k + 3], xv.w, ag);
      }
      deq32_rt(type, wu, g, wv);
#pragma unroll
      for (int k = 0; k < 8; ++k) {
        const float4 xv = __ldg(xp + k);
        au = fmaf(wv[4 * k], xv.x, au), au = fmaf(wv[4 * k + 1], xv.y, au);
        au = fmaf(wv[4 * k + 2], xv.z, au), au = fmaf(wv[4 * k + 3], xv.w, au);
      }
    }
  }
  ag = group_sum<LPR>(ag);
  au = group_sum<LPR>(au);
  if (valid && li == 0) hbuf[static_cast<int64_t>(cell) * d.ff + o] = silu_f(ag) * au;
}

template <int LPR>
__global__ void __launch_bounds__(128) expert_down_rt_kernel(int type, const WindowHeader* hdr, const uint64_t* cell_ptr,
                                                             int64_t gu_slab_bytes, int64_t down_row_bytes, const float* hbuf,
                                                             Dims d, float* out) {
  constexpr int RPW = 32 / LPR;
  const int cell = blockIdx.y, r = cell / d.n_used;
  if (r >= hdr->n_rows || !cell_ptr[cell]) return;
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, li = lane % LPR;
  const int o = (blockIdx.x * 4 + warp) * RPW + lane / LPR;
  const bool valid = o < d.H;
  const uint8_t* base = reinterpret_cast<const uint8_t*>(cell_ptr[cell]) + 2 * gu_slab_bytes;
  const float* hr = hbuf + static_cast<int64_t>(cell) * d.ff;
  float a = 0.f;
  if (valid) {
    const uint8_t* wr = base + o * down_row_bytes;
    for (int g = li; g < d.ff / 32; g += LPR) {
      float wv[32];
      deq32_rt(type, wr, g, wv);
      const float4* xp = reinterpret_cast<const float4*>(hr + 32 * g);
#pragma unroll
      for (int k = 0; k < 8; ++k) {
        const float4 xv = __ldg(xp + k);
        a = fmaf(wv[4 * k], xv.x, a), a = fmaf(wv[4 * k + 1], xv.y, a);
        a = fmaf(wv[4 * k + 2], xv.z, a), a = fmaf(wv[4 * k + 3], xv.w, a);
      }
    }
  }
  a = group_sum<LPR>(a);
  if (valid && li == 0) out[static_cast<int64_t>(cell) * d.H + o] = a;
}

inline void launch_expert_gate_up_rt(int type, const WindowHeader* hdr, const uint64_t* cell_ptr, int64_t slab,
                                     const float* x, const Dims& d, float* h, int cells, cudaStream_t s) {
  if (!deq32_rt_supported(type) || d.H <= 0 || d.H % 32 != 0 || d.ff <= 0)
    vx::fail("expert gate/up: unsupported format {} or shape (H {}, ff {})", type, d.H, d.ff);
  const int units = d.H / 32;
  if (units % 16 == 0) {
    const dim3 grid(static_cast<unsigned>((d.ff + 7) / 8), static_cast<unsigned>(cells));
    expert_gate_up_rt_kernel<16><<<grid, 128, 0, s>>>(type, hdr, cell_ptr, slab, x, d, h);
  } else if (units % 4 == 0) {
    const dim3 grid(static_cast<unsigned>((d.ff + 31) / 32), static_cast<unsigned>(cells));
    expert_gate_up_rt_kernel<4><<<grid, 128, 0, s>>>(type, hdr, cell_ptr, slab, x, d, h);
  } else {
    const dim3 grid(static_cast<unsigned>((d.ff + 127) / 128), static_cast<unsigned>(cells));
    expert_gate_up_rt_kernel<1><<<grid, 128, 0, s>>>(type, hdr, cell_ptr, slab, x, d, h);
  }
}

inline void launch_expert_down_rt(int type, const WindowHeader* hdr, const uint64_t* cell_ptr, int64_t gu_slab,
                                  int64_t down_row, const float* h, const Dims& d, float* out, int cells, cudaStream_t s) {
  if (!deq32_rt_supported(type) || d.ff <= 0 || d.ff % 32 != 0 || d.H <= 0)
    vx::fail("expert down: unsupported format {} or shape (H {}, ff {})", type, d.H, d.ff);
  const int units = d.ff / 32;
  if (units % 4 == 0) {
    const dim3 grid(static_cast<unsigned>((d.H + 31) / 32), static_cast<unsigned>(cells));
    expert_down_rt_kernel<4><<<grid, 128, 0, s>>>(type, hdr, cell_ptr, gu_slab, down_row, h, d, out);
  } else if (units % 2 == 0) {
    const dim3 grid(static_cast<unsigned>((d.H + 63) / 64), static_cast<unsigned>(cells));
    expert_down_rt_kernel<2><<<grid, 128, 0, s>>>(type, hdr, cell_ptr, gu_slab, down_row, h, d, out);
  } else {
    const dim3 grid(static_cast<unsigned>((d.H + 127) / 128), static_cast<unsigned>(cells));
    expert_down_rt_kernel<1><<<grid, 128, 0, s>>>(type, hdr, cell_ptr, gu_slab, down_row, h, d, out);
  }
}

[[maybe_unused]] static __global__ void silu_mul_kernel(const WindowHeader* hdr, const float* g, const float* u, int n, float* h,
                                                        int max_rows = 0x7fffffff) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;
  const int lim = hdr->n_rows < max_rows ? hdr->n_rows : max_rows;
  for (int r = static_cast<int>(blockIdx.y); r < lim; r += static_cast<int>(gridDim.y)) {
    const int64_t k = static_cast<int64_t>(r) * n + i;
    h[k] = silu_f(g[k]) * u[k];
  }
}

// y = sum_k w_k d_k (k in rank order, as the reference) + sg * shared; then hyper_s += y * inj_s
// Same sums in the same order; with n_used <= kCombineU and HC <= 4 every load of the thread is issued before the
// accumulation chain (avoids paying a dependent global load round trip per expert).
inline constexpr int kCombineU = 16;
[[maybe_unused]] static __global__ void moe_combine_kernel(const WindowHeader* hdr, const float* dbuf, const float* wts, const float* sg,
                                   const float* shared, const float* inj, Dims d, float* hyper) {
  const int r = blockIdx.y, i = blockIdx.x * blockDim.x + threadIdx.x;
  if (r >= hdr->n_rows || i >= d.H) return;
  float y = 0.f;
  if (d.n_used <= kCombineU && d.HC <= 4) {
    float wv[kCombineU], dv[kCombineU];
#pragma unroll
    for (int k = 0; k < kCombineU; ++k)
      if (k < d.n_used) wv[k] = wts[r * d.n_used + k], dv[k] = dbuf[(static_cast<int64_t>(r) * d.n_used + k) * d.H + i];
    const float sgr = sg[r], shv = shared[static_cast<int64_t>(r) * d.H + i];
    float hv[4], iv[4];
    float* hp = hyper + static_cast<int64_t>(r) * d.HCH + i;
#pragma unroll
    for (int s = 0; s < 4; ++s)
      if (s < d.HC) hv[s] = hp[s * d.H], iv[s] = inj[r * d.HC + s];
#pragma unroll
    for (int k = 0; k < kCombineU; ++k)
      if (k < d.n_used) y += wv[k] * dv[k];
    y += sgr * shv;
#pragma unroll
    for (int s = 0; s < 4; ++s)
      if (s < d.HC) hp[s * d.H] = hv[s] + y * iv[s];
    return;
  }
  for (int k = 0; k < d.n_used; ++k) y += wts[r * d.n_used + k] * dbuf[(static_cast<int64_t>(r) * d.n_used + k) * d.H + i];
  y += sg[r] * shared[static_cast<int64_t>(r) * d.H + i];
  for (int s = 0; s < d.HC; ++s) hyper[static_cast<int64_t>(r) * d.HCH + s * d.H + i] += y * inj[r * d.HC + s];
}

// ---- PLE (ref: ple) -------------------------------------------------------------------------------------------------
// The host hashes each row's n-grams and copies the 16 raw table rows into the window input; dequantize to emb.
[[maybe_unused]] static __global__ void ple_embed_kernel(const WindowHeader* hdr, int type, const uint8_t* raw, int64_t raw_stride, int n_rows_tab,
                                 int64_t row_bytes, int dim, float* emb) {
  const int r = blockIdx.x;
  if (r >= hdr->n_rows) return;
  const int groups = dim / 32;
  for (int u = threadIdx.x; u < n_rows_tab * groups; u += blockDim.x) {
    const int h = u / groups, g = u % groups;
    float y[32];
    deq32_rt(type, raw + r * raw_stride + h * row_bytes, g, y);
    for (int j = 0; j < 32; ++j) emb[static_cast<int64_t>(r) * n_rows_tab * dim + h * dim + 32 * g + j] = y[j];
  }
}
// Lossless VRAM-resident PLE lookup: reads raw table rows directly from HBM via int64_t row IDs (bit-identical to ple_embed_kernel).
[[maybe_unused]] static __global__ void ple_embed_vram_kernel(const WindowHeader* hdr, int type, const uint8_t* ple_vram_tab,
                                 const uint8_t* ids_base, int64_t ids_stride, int n_rows_tab,
                                 int64_t row_bytes, int dim, float* emb) {
  const int r = blockIdx.x;
  if (r >= hdr->n_rows) return;
  const int64_t* ids = reinterpret_cast<const int64_t*>(ids_base + static_cast<int64_t>(r) * ids_stride);
  const int groups = dim / 32;
  for (int u = threadIdx.x; u < n_rows_tab * groups; u += blockDim.x) {
    const int h = u / groups, g = u % groups;
    const int64_t pid = ids[h];
    float y[32];
    deq32_rt(type, ple_vram_tab + static_cast<uint64_t>(pid) * static_cast<uint64_t>(row_bytes), g, y);
    for (int j = 0; j < 32; ++j) emb[static_cast<int64_t>(r) * n_rows_tab * dim + h * dim + 32 * g + j] = y[j];
  }
}
// Per (stream, row): gate = sigmoid(sign * sqrt(|kn . qn| / sqrt(H))), gv = gate * value, gvn = RMSNorm(gv), depthwise
// conv (kernel 4, dilation ngram) over the request's history ring + SiLU; hyper += gv + silu(conv); ring <- gvn.
[[maybe_unused]] static __global__ void __launch_bounds__(256) ple_mix_kernel(const WindowHeader* hdr, const Row* rows, const RequestSlot* slots,
                                                      Pools p, const float* key, const float* value, const float* nkey,
                                                      const float* nquery, const float* nconv, const float* conv_w,
                                                      int kernel, int ngram, Dims d, float* hyper) {
  __shared__ float sh[32];
  const int s = blockIdx.x, r = blockIdx.y;
  if (r >= hdr->n_rows) return;
  const Row row = rows[r];
  const RequestSlot rs = slots[row.req];
  const float* kr = key + static_cast<int64_t>(r) * d.HCH + s * d.H;
  float* hr = hyper + static_cast<int64_t>(r) * d.HCH + s * d.H;
  const float* vr = value + static_cast<int64_t>(r) * d.H;
  float sk = 0.f, sq = 0.f;
  for (int i = threadIdx.x; i < d.H; i += blockDim.x) sk = fmaf(kr[i], kr[i], sk), sq = fmaf(hr[i], hr[i], sq);
  sk = block_sum(sk, sh);
  sq = block_sum(sq, sh);
  const float rk = 1.f / sqrtf(sk / static_cast<float>(d.H) + d.eps), rq = 1.f / sqrtf(sq / static_cast<float>(d.H) + d.eps);
  float dot = 0.f;
  for (int i = threadIdx.x; i < d.H; i += blockDim.x) {
    const float kn = kr[i] * rk * nkey[s * d.H + i], qn = hr[i] * rq * nquery[s * d.H + i];
    dot = fmaf(kn, qn, dot);
  }
  dot = block_sum(dot, sh);
  float g = dot / sqrtf(static_cast<float>(d.H));
  const float sgn = g > 0.f ? 1.f : (g < 0.f ? -1.f : 0.f);
  g = sqrtf(fmaxf(fabsf(g), 1e-6f)) * sgn;
  const float sig = sigmoid_f(g);
  float sv = 0.f;
  for (int i = threadIdx.x; i < d.H; i += blockDim.x) {
    const float gv = sig * vr[i];
    sv = fmaf(gv, gv, sv);
  }
  sv = block_sum(sv, sh);
  const float rv = 1.f / sqrtf(sv / static_cast<float>(d.H) + d.eps);
  float* ring = p.ple_hist + static_cast<int64_t>(rs.ple_slot) * 9 * d.HCH;
  const int span = (kernel - 1) * ngram;  // 9 history slots
  const int pos = row.pos;
  for (int i = threadIdx.x; i < d.H; i += blockDim.x) {
    const int ch = s * d.H + i;
    const float gv = sig * vr[i];
    const float gvn = gv * rv * nconv[ch];
    float acc = conv_w[ch * kernel + (kernel - 1)] * gvn;
    for (int k = 0; k < kernel - 1; ++k) {
      const int back = (kernel - 1 - k) * ngram;
      const int t = pos - back;
      const float hv = t >= 0 ? ring[static_cast<int64_t>(t % span) * d.HCH + ch] : 0.f;
      acc += conv_w[ch * kernel + k] * hv;
    }
    hr[i] += gv + silu_f(acc);
    ring[static_cast<int64_t>(pos % span) * d.HCH + ch] = gvn;
  }
}

// ---- head ---------------------------------------------------------------------------------------------------------
// greedy argmax over the vocabulary, ties to the lower id (two passes: 64 partials per row, then one)
[[maybe_unused]] static __global__ void __launch_bounds__(256) argmax_partial_kernel(const WindowHeader* hdr, const float* logits, int vocab,
                                                             float* pv, int32_t* pi) {
  __shared__ float sv[8];
  __shared__ int si[8];
  const int r = blockIdx.y, b = blockIdx.x, nb = gridDim.x;
  if (r >= hdr->n_rows) return;
  const int per = (vocab + nb - 1) / nb, lo = b * per, hi = min(vocab, lo + per);
  const float* __restrict__ row = logits + static_cast<int64_t>(r) * vocab;
  float bv = -INFINITY;
  int bi = 0x7fffffff;
  const int lo4 = (lo + 3) & ~3;
  const int hi4 = hi & ~3;
  const bool aligned16 = (hi4 > lo4) && ((reinterpret_cast<uintptr_t>(row + lo4) & 15u) == 0u);
  if (aligned16) {
    if (lo + static_cast<int>(threadIdx.x) < min(lo4, hi)) {
      const int i = lo + static_cast<int>(threadIdx.x);
      const float v = __ldg(row + i);
      if (isfinite(v) && (v > bv || (v == bv && i < bi))) bv = v, bi = i;
    }
    const int nvec = (hi4 - lo4) >> 2;
    const float4* __restrict__ row4 = reinterpret_cast<const float4*>(row + lo4);
    for (int vi = static_cast<int>(threadIdx.x); vi < nvec; vi += static_cast<int>(blockDim.x)) {
      const float4 v4 = __ldg(row4 + vi);
      const int base_i = lo4 + (vi << 2);
      const float vals[4] = {v4.x, v4.y, v4.z, v4.w};
#pragma unroll
      for (int u = 0; u < 4; ++u) {
        const float v = vals[u];
        const int idx = base_i + u;
        if (isfinite(v) && (v > bv || (v == bv && idx < bi))) bv = v, bi = idx;
      }
    }
    if (hi4 + static_cast<int>(threadIdx.x) < hi) {
      const int i = hi4 + static_cast<int>(threadIdx.x);
      const float v = __ldg(row + i);
      if (isfinite(v) && (v > bv || (v == bv && i < bi))) bv = v, bi = i;
    }
  } else {
    for (int i = lo + static_cast<int>(threadIdx.x); i < hi; i += static_cast<int>(blockDim.x)) {
      const float v = __ldg(row + i);
      if (isfinite(v) && (v > bv || (v == bv && i < bi))) bv = v, bi = i;
    }
  }
  for (int o = 16; o > 0; o >>= 1) {
    const float ov = __shfl_xor_sync(0xffffffffu, bv, o);
    const int oi = __shfl_xor_sync(0xffffffffu, bi, o);
    if (isfinite(ov) && (ov > bv || (ov == bv && oi < bi))) bv = ov, bi = oi;
  }
  if ((threadIdx.x & 31) == 0) sv[threadIdx.x >> 5] = bv, si[threadIdx.x >> 5] = bi;
  __syncthreads();
  if (threadIdx.x == 0) {
    for (int k = 1; k < 8; ++k)
      if (isfinite(sv[k]) && (sv[k] > bv || (sv[k] == bv && si[k] < bi))) bv = sv[k], bi = si[k];
    pv[r * nb + b] = bv;  // thread 0 already holds warp 0's result
    pi[r * nb + b] = bi;
  }
}
[[maybe_unused]] static __global__ void argmax_final_kernel(const WindowHeader* hdr, const float* pv, const int32_t* pi, int nb, int32_t* out) {
  const int r = blockIdx.x;
  if (r >= hdr->n_rows) return;
  float bv = -INFINITY;
  int bi = 0x7fffffff;
  for (int k = static_cast<int>(threadIdx.x); k < nb; k += static_cast<int>(blockDim.x)) {
    const float v = pv[r * nb + k];
    const int idx = pi[r * nb + k];
    if (isfinite(v) && (v > bv || (v == bv && idx < bi))) bv = v, bi = idx;
  }
  for (int o = 16; o > 0; o >>= 1) {
    const float ov = __shfl_xor_sync(0xffffffffu, bv, o);
    const int oi = __shfl_xor_sync(0xffffffffu, bi, o);
    if (isfinite(ov) && (ov > bv || (ov == bv && oi < bi))) bv = ov, bi = oi;
  }
  if (threadIdx.x == 0) out[r] = (bi >= 0 && bi < 0x7fffffff && isfinite(bv)) ? bi : -1;
}

// GPU timestamp (globaltimer, ns) - after Strata gpu_stamp_kernel (commit 8183c6b6, verify_kernels.cu, MIT).
[[maybe_unused]] static __global__ void stamp_kernel(unsigned long long* buf, int i) {
  unsigned long long t;
  asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
  buf[i] = t;
}

}  // namespace vx::kern
