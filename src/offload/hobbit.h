#pragma once
// v0.5.0 M6-A: HOBBIT Mixed-Precision Expert Offloading (Tang et al.)
// Dynamically serves high-weight routed experts at full model precision while allowing low-weight
// tail misses to use a compact GGML Q4_0 (4.5 bpw, 18 B / 32 floats) shadow blob in host RAM,
// cutting DRAM/PCIe bandwidth by 47% (vs Q8_0) to 72% (vs F16/BF16) with negligible KL impact.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <vector>

#include "core/ggml_types.h"
#include "quant/dequant.h"

#if defined(__CUDACC__)
#define VX_HOBBIT_HD __host__ __device__
#else
#define VX_HOBBIT_HD
#endif

namespace vx::offload::hobbit {

enum class PrecisionTier : uint8_t {
  Full = 0,  // Dominant routed expert: keep full original model precision
  Low4 = 1,  // Low-weight tail miss: eligible for compact Q4_0 shadow blob
  Low2 = 2,  // Ultra-low-weight tail miss: eligible for aggressive 2-bit / skip tier
};

struct Config {
  bool enabled = false;
  int min_rank = 4;        // Never downgrade top `min_rank` experts (0..min_rank-1 always Full)
  float tau_low4 = 0.08f;  // Weight share threshold for Low4 shadow precision
  float tau_low2 = 0.03f;  // Weight share threshold for Low2 tier
};

// Routing-weight-adaptive precision gate (host + device).
// Guarantees the highest-weight expert (ties broken by lowest index) and ranks < min_rank ALWAYS stay Full.
VX_HOBBIT_HD inline PrecisionTier pick_tier(const float* weights, int n_used, int slot,
                                            float tau_low4 = 0.08f, int min_rank = 4, float tau_low2 = 0.03f) {
  if (!weights || n_used <= 1 || slot < 0 || slot >= n_used || slot < min_rank) return PrecisionTier::Full;
  float tot = 0.f;
  int best = 0;
  for (int k = 0; k < n_used; ++k) {
    const float w = weights[k];
    if (!(w >= 0.f && w <= 3.402823466e+38f)) return PrecisionTier::Full;
    tot += w;
    if (w > weights[best]) best = k;
  }
  if (!(tot > 0.f) || slot == best) return PrecisionTier::Full;
  const float share = weights[slot] / tot;
  if (tau_low2 > 0.f && slot >= min_rank + 2 && share < tau_low2) return PrecisionTier::Low2;
  if (tau_low4 > 0.f && share < tau_low4) return PrecisionTier::Low4;
  return PrecisionTier::Full;
}

inline uint16_t f32_to_f16_bits(float v) {
  uint32_t x = 0;
  std::memcpy(&x, &v, 4);
  const uint32_t sign = (x >> 16) & 0x8000u;
  int32_t exp = static_cast<int32_t>((x >> 23) & 0xFFu) - 127 + 15;
  uint32_t mant = x & 0x7FFFFFu;
  if (exp <= 0) {
    if (exp < -10) return static_cast<uint16_t>(sign);
    mant = (mant | 0x800000u) >> (1 - exp);
    return static_cast<uint16_t>(sign | ((mant + 0x1000u) >> 13));
  }
  if (exp >= 31) return static_cast<uint16_t>(sign | 0x7C00u);
  mant += 0x1000u;
  if (mant & 0x800000u) {
    mant = 0;
    ++exp;
    if (exp >= 31) return static_cast<uint16_t>(sign | 0x7C00u);
  }
  return static_cast<uint16_t>(sign | (static_cast<uint32_t>(exp) << 10) | (mant >> 13));
}

// Exact GGML Q4_0 (type 2) row encoder: 18 bytes per 32 floats (2B fp16 d + 16B packed lo/hi nibbles with +8 bias).
// Output is 100% bit-compatible with quant::dequant_row(2, ...) and cpu::chunk_gu/chunk_down AVX2 kernels.
inline void quantize_row_q4_0(const float* src, int n, uint8_t* dst) {
  const int nb = n / 32;
  for (int b = 0; b < nb; ++b) {
    const float* x = src + b * 32;
    float amax = 0.f;
    float maxv = 0.f;
    for (int i = 0; i < 32; ++i) {
      const float av = std::fabs(x[i]);
      if (av > amax) {
        amax = av;
        maxv = x[i];
      }
    }
    const float d = maxv / -8.0f;
    const float id = (d != 0.f) ? (1.0f / d) : 0.f;
    uint8_t* blk = dst + static_cast<size_t>(b) * 18u;
    const uint16_t d16 = f32_to_f16_bits(d);
    std::memcpy(blk, &d16, 2);
    for (int i = 0; i < 16; ++i) {
      const float x0 = x[i] * id;
      const float x1 = x[i + 16] * id;
      const uint8_t q0 = static_cast<uint8_t>(std::clamp(static_cast<int>(x0 + 8.5f), 0, 15));
      const uint8_t q1 = static_cast<uint8_t>(std::clamp(static_cast<int>(x1 + 8.5f), 0, 15));
      blk[2 + i] = static_cast<uint8_t>(q0 | (q1 << 4));
    }
  }
}

inline int64_t q4_0_row_bytes(int n) { return static_cast<int64_t>(n / 32) * 18; }
inline int64_t q4_0_blob_bytes(int H, int ff) {
  return 2 * static_cast<int64_t>(ff) * q4_0_row_bytes(H) + static_cast<int64_t>(H) * q4_0_row_bytes(ff);
}

// Rotated-basis trellis/lattice (FITQ 58..63) and lane-interleaved internal formats (48..57) are skipped.
inline bool is_internal_or_rotated_type(uint32_t t) noexcept {
  return t >= static_cast<uint32_t>(GgmlType::IQ3_XXS_L4) && t <= static_cast<uint32_t>(GgmlType::FITQ_T5);
}

// Returns true if converting an expert blob of `(src_t_gu, src_t_down)` to a Q4_0 shadow saves >= 15% bandwidth.
inline bool worth_q4_shadow(uint32_t src_t_gu, uint32_t src_t_down, int H, int ff) {
  if ((H % 32) != 0 || (ff % 32) != 0) return false;
  if (is_internal_or_rotated_type(src_t_gu) || is_internal_or_rotated_type(src_t_down)) return false;
  if (!quant::dequant_supported(src_t_gu) || !quant::dequant_supported(src_t_down)) return false;
  const auto gu_rb_opt = ggml_tensor_bytes(src_t_gu, static_cast<uint64_t>(H));
  const auto dn_rb_opt = ggml_tensor_bytes(src_t_down, static_cast<uint64_t>(ff));
  if (!gu_rb_opt || !dn_rb_opt || *gu_rb_opt == 0 || *dn_rb_opt == 0) return false;
  const int64_t src_b = 2 * static_cast<int64_t>(ff) * static_cast<int64_t>(*gu_rb_opt) +
                        static_cast<int64_t>(H) * static_cast<int64_t>(*dn_rb_opt);
  const int64_t dst_b = q4_0_blob_bytes(H, ff);
  return src_b * 100 >= dst_b * 115;
}

// Builds a compact Q4_0 [gate | up | down] shadow blob from any canonical GGUF expert blob.
inline bool build_q4_shadow_blob(uint32_t src_t_gu, uint32_t src_t_down, const uint8_t* src_blob,
                                 int H, int ff, std::vector<uint8_t>& dst_blob) {
  if (!src_blob || !worth_q4_shadow(src_t_gu, src_t_down, H, ff)) return false;
  const int64_t src_gu_rb = static_cast<int64_t>(*ggml_tensor_bytes(src_t_gu, static_cast<uint64_t>(H)));
  const int64_t src_dn_rb = static_cast<int64_t>(*ggml_tensor_bytes(src_t_down, static_cast<uint64_t>(ff)));
  const int64_t src_slab_gu = static_cast<int64_t>(ff) * src_gu_rb;
  const int64_t dst_gu_rb = q4_0_row_bytes(H);
  const int64_t dst_dn_rb = q4_0_row_bytes(ff);
  const int64_t dst_slab_gu = static_cast<int64_t>(ff) * dst_gu_rb;
  dst_blob.resize(static_cast<size_t>(2 * dst_slab_gu + static_cast<int64_t>(H) * dst_dn_rb));
  std::vector<float> tmp(static_cast<size_t>(std::max(H, ff)));
  for (int r = 0; r < ff; ++r) {
    quant::dequant_row(src_t_gu, src_blob + static_cast<size_t>(r) * static_cast<size_t>(src_gu_rb), tmp.data(), H);
    quantize_row_q4_0(tmp.data(), H, dst_blob.data() + static_cast<size_t>(r) * static_cast<size_t>(dst_gu_rb));
  }
  for (int r = 0; r < ff; ++r) {
    quant::dequant_row(src_t_gu, src_blob + src_slab_gu + static_cast<size_t>(r) * static_cast<size_t>(src_gu_rb), tmp.data(), H);
    quantize_row_q4_0(tmp.data(), H, dst_blob.data() + dst_slab_gu + static_cast<size_t>(r) * static_cast<size_t>(dst_gu_rb));
  }
  for (int r = 0; r < H; ++r) {
    quant::dequant_row(src_t_down, src_blob + 2 * src_slab_gu + static_cast<size_t>(r) * static_cast<size_t>(src_dn_rb), tmp.data(), ff);
    quantize_row_q4_0(tmp.data(), ff, dst_blob.data() + 2 * dst_slab_gu + static_cast<size_t>(r) * static_cast<size_t>(dst_dn_rb));
  }
  return true;
}

}  // namespace vx::offload::hobbit
#undef VX_HOBBIT_HD
