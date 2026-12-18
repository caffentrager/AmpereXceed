#pragma once
// Runtime KV-cache element precision mode.
// Default initial mode comes from the CMake build variant (VX_KV_MODE = f16 | k32 | f32 | i8),
// while --kv f16|k32|f32|i8, VX_KV_DTYPE, or --mode exact can switch KV precision at runtime
// within a single binary without recompiling.
#include <cstdint>
#include <cstdlib>
#include <optional>
#include <string_view>

namespace vx {

enum class KvMode : uint8_t {
  F16 = 0,     // K fp16 (2 B) + V fp16 (2 B): 26,112 B/tok (default)
  K32V16 = 1,  // K fp32 (4 B) + V fp16 (2 B): 38,400 B/tok (opt-in kv_k32)
  F32 = 2,     // K fp32 (4 B) + V fp32 (4 B): 50,688 B/tok (Exact mode)
  Int8 = 3,    // K int8 (1 B) + V int8 (1 B) + fp16 scales per 64: opt-in kv_int8
  Q4 = 4,      // K/V NVFP4 (0.5 B/elem) + E4M3 scale per 16 + 256-pt Hadamard (+ optional TurboQuant 1-bit QJL on K)
  K16V8 = 5,   // Asymmetric: K fp16 (2 B, 0 K error) + V int8 (1 B + fp16 scale/64): 12.16 bpw (-24% VRAM vs F16, opt-in kv_k16v8)
  K8V4 = 6,    // Asymmetric: K int8 (1 B + fp16 scale/64) + V NVFP4 (0.5 B + E4M3 scale/16): 6.38 bpw (-60% VRAM vs F16, opt-in kv_k8v4)
};

inline constexpr KvMode kDefaultKvMode =
#if defined(VX_KV_Q4)
    KvMode::Q4;
#elif defined(VX_KV_INT8)
    KvMode::Int8;
#elif defined(VX_KV_FP32) || (defined(VX_K_FP32) && defined(VX_V_FP32))
    KvMode::F32;
#elif defined(VX_K_FP32)
    KvMode::K32V16;
#else
    KvMode::F16;
#endif

#if defined(__CUDACC__)
#define VX_KV_HD __host__ __device__
#else
#define VX_KV_HD
#endif

// Storage bytes for `elems` elements of K or V (exact for sub-byte Q4 where elems is even).
VX_KV_HD inline constexpr uint64_t kv_k_span_bytes(KvMode m, uint64_t elems) {
  if (m == KvMode::F32 || m == KvMode::K32V16) return elems * 4ULL;
  if (m == KvMode::Int8 || m == KvMode::K8V4) return elems;
  if (m == KvMode::Q4) return (elems + 1ULL) >> 1;
  return elems * 2ULL;  // F16, K16V8
}

VX_KV_HD inline constexpr uint64_t kv_v_span_bytes(KvMode m, uint64_t elems) {
  if (m == KvMode::F32) return elems * 4ULL;
  if (m == KvMode::Int8 || m == KvMode::K16V8) return elems;
  if (m == KvMode::Q4 || m == KvMode::K8V4) return (elems + 1ULL) >> 1;
  return elems * 2ULL;  // F16, K32V16
}

// Per-tensor scale buffer bytes for `elems` elements of K or V (Int8: 2B fp16 per 64; Q4: 1B E4M3 per 16).
VX_KV_HD inline constexpr uint64_t kv_k_scale_span_bytes(KvMode m, uint64_t elems) {
  if (m == KvMode::Int8 || m == KvMode::K8V4) return (elems >> 6) * 2ULL;
  if (m == KvMode::Q4) return elems >> 4;
  return 0ULL;
}

VX_KV_HD inline constexpr uint64_t kv_v_scale_span_bytes(KvMode m, uint64_t elems) {
  if (m == KvMode::Int8 || m == KvMode::K16V8) return (elems >> 6) * 2ULL;
  if (m == KvMode::Q4 || m == KvMode::K8V4) return elems >> 4;
  return 0ULL;
}

// Legacy combined max scale span (kept for compatibility with symmetric callers).
VX_KV_HD inline constexpr uint64_t kv_scale_span_bytes(KvMode m, uint64_t elems) {
  const uint64_t ks = kv_k_scale_span_bytes(m, elems);
  const uint64_t vs = kv_v_scale_span_bytes(m, elems);
  return ks > vs ? ks : vs;
}

// TurboQuant 1-bit QJL K-cache sidecar: 9 uint32_t words (36 bytes = 256 sign bits + 1 FP32 scale) per 256-elem head.
inline constexpr uint32_t kKvQjlWordsPerHead = 9u;
inline constexpr uint64_t kKvQjlBytesPerHead = static_cast<uint64_t>(kKvQjlWordsPerHead) * sizeof(uint32_t);
VX_KV_HD inline constexpr uint64_t kv_qjl_span_bytes(KvMode m, uint64_t elems) {
  return (m == KvMode::Q4) ? ((elems >> 8) * kKvQjlBytesPerHead) : 0ULL;
}

// Host-side runtime query for TurboQuant 1-bit QJL K-cache sidecar (enabled by default for KvMode::Q4; VX_KV_QJL=0 disables).
inline bool kv_qjl_env_enabled() {
  const char* e = std::getenv("VX_KV_QJL");
  return !e || !*e || std::atoi(e) != 0;
}

// Unified byte offsets and lengths for a KV slice [elem_off, elem_off + elems).
// Sub-byte & asymmetric safe across all 7 KvModes.
struct KvSliceBytes {
  uint64_t k_off = 0;
  uint64_t k_bytes = 0;
  uint64_t v_off = 0;
  uint64_t v_bytes = 0;
  uint64_t k_scale_off = 0;
  uint64_t k_scale_bytes = 0;
  uint64_t v_scale_off = 0;
  uint64_t v_scale_bytes = 0;
  uint64_t scale_off = 0;    // max(k, v) legacy alias
  uint64_t scale_bytes = 0;  // max(k, v) legacy alias
};

VX_KV_HD inline constexpr KvSliceBytes kv_slice_bytes(KvMode m, uint64_t elem_off, uint64_t elems) {
  return KvSliceBytes{
      kv_k_span_bytes(m, elem_off),
      kv_k_span_bytes(m, elems),
      kv_v_span_bytes(m, elem_off),
      kv_v_span_bytes(m, elems),
      kv_k_scale_span_bytes(m, elem_off),
      kv_k_scale_span_bytes(m, elems),
      kv_v_scale_span_bytes(m, elem_off),
      kv_v_scale_span_bytes(m, elems),
      kv_scale_span_bytes(m, elem_off),
      kv_scale_span_bytes(m, elems),
  };
}

// Total per-token bytes in a serialized/dumped slot layout (K + V + K scales + V scales + optional QJL sidecar).
VX_KV_HD inline constexpr uint64_t kv_token_dump_bytes(KvMode m, uint64_t row_elems, bool has_qjl) {
  const KvSliceBytes sl = kv_slice_bytes(m, 0ULL, row_elems);
  return sl.k_bytes + sl.v_bytes + sl.k_scale_bytes + sl.v_scale_bytes +
         (has_qjl ? kv_qjl_span_bytes(m, row_elems) : 0ULL);
}

VX_KV_HD inline constexpr int kv_k_bytes(KvMode m) {
  return (m == KvMode::F32 || m == KvMode::K32V16) ? 4
         : ((m == KvMode::Int8 || m == KvMode::K8V4) ? 1 : (m == KvMode::Q4 ? 0 : 2));
}

VX_KV_HD inline constexpr int kv_v_bytes(KvMode m) {
  return (m == KvMode::F32) ? 4
         : ((m == KvMode::Int8 || m == KvMode::K16V8) ? 1 : ((m == KvMode::Q4 || m == KvMode::K8V4) ? 0 : 2));
}

// Integer numerator of bytes/elem scaled by 2 (F32=8, F16=4, Int8=2, Q4=1) for exact sub-byte math.
VX_KV_HD inline constexpr int kv_k_bytes_x2(KvMode m) {
  return (m == KvMode::F32 || m == KvMode::K32V16) ? 8
         : ((m == KvMode::Int8 || m == KvMode::K8V4) ? 2 : (m == KvMode::Q4 ? 1 : 4));
}

VX_KV_HD inline constexpr int kv_v_bytes_x2(KvMode m) {
  return (m == KvMode::F32) ? 8
         : ((m == KvMode::Int8 || m == KvMode::K16V8) ? 2 : ((m == KvMode::Q4 || m == KvMode::K8V4) ? 1 : 4));
}

// Scale bytes per 64 elements (Int8: 2B fp16; Q4: 4 x 1B E4M3 = 4B per 64 elements).
VX_KV_HD inline constexpr int kv_k_group_scale_bytes(KvMode m) {
  return (m == KvMode::Int8 || m == KvMode::K8V4) ? 2 : (m == KvMode::Q4 ? 4 : 0);
}
VX_KV_HD inline constexpr int kv_v_group_scale_bytes(KvMode m) {
  return (m == KvMode::Int8 || m == KvMode::K16V8) ? 2 : ((m == KvMode::Q4 || m == KvMode::K8V4) ? 4 : 0);
}
VX_KV_HD inline constexpr int kv_group_scale_bytes(KvMode m) {
  const int ks = kv_k_group_scale_bytes(m);
  const int vs = kv_v_group_scale_bytes(m);
  return ks > vs ? ks : vs;
}

// ggml type id: F32 = 0, F16 = 1, I8 = 24, NVFP4 = 54
VX_KV_HD inline constexpr uint32_t kv_k_type_id(KvMode m) {
  return (m == KvMode::F32 || m == KvMode::K32V16) ? 0u
         : ((m == KvMode::Int8 || m == KvMode::K8V4) ? 24u : (m == KvMode::Q4 ? 54u : 1u));
}

VX_KV_HD inline constexpr uint32_t kv_v_type_id(KvMode m) {
  return (m == KvMode::F32) ? 0u
         : ((m == KvMode::Int8 || m == KvMode::K16V8) ? 24u : ((m == KvMode::Q4 || m == KvMode::K8V4) ? 54u : 1u));
}

#undef VX_KV_HD

inline constexpr const char* kv_mode_name(KvMode m) {
  switch (m) {
    case KvMode::F16: return "f16";
    case KvMode::K32V16: return "k32";
    case KvMode::F32: return "f32";
    case KvMode::Int8: return "i8";
    case KvMode::Q4: return "q4";
    case KvMode::K16V8: return "k16v8";
    case KvMode::K8V4: return "k8v4";
  }
  return "f16";
}

inline std::optional<KvMode> parse_kv_mode(std::string_view s) {
  if (s.empty() || s == "auto") return std::nullopt;
  if (s == "f16" || s == "fp16" || s == "kv_fp16" || s == "kv-fp16") return KvMode::F16;
  if (s == "k32" || s == "k32v16" || s == "kv_k32" || s == "kv-k32") return KvMode::K32V16;
  if (s == "f32" || s == "fp32" || s == "exact") return KvMode::F32;
  if (s == "i8" || s == "int8" || s == "q8" || s == "kv_int8" || s == "kv-int8") return KvMode::Int8;
  if (s == "q4" || s == "nvfp4" || s == "fp4" || s == "i4" || s == "int4" || s == "kv_q4" || s == "kv-q4") {
    return KvMode::Q4;
  }
  if (s == "k16v8" || s == "f16i8" || s == "kv_k16v8" || s == "kv-k16v8") return KvMode::K16V8;
  if (s == "k8v4" || s == "i8q4" || s == "q8q4" || s == "kv_k8v4" || s == "kv-k8v4") return KvMode::K8V4;
  return std::nullopt;
}

}  // namespace vx
