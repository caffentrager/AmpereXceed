#pragma once
// Native sm_80+ Tensor Core decode GEMV "tc2_16816" (mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32):
// serves R = 2..8 dense projections across Q6_K, Q5_K, Q4_K, and Q8_0 over raw GGUF blocks in-place.
//
// Hardware design constraints & occupancy budget:
//   1. Scope & guardrails:
//      - R=1 stays on gemv2; tc2_16816 serves R = 2..8 only where cold-L2 autotune beats native __dp4a/SIMT
//        gemv2 by >= 3%.
//      - Pure fp32 MMA accumulation + fp32 sub-block scale fold (no fp16 two-level accumulation loss).
//      - Template per (format, NP) with zero runtime format/token switch: 128-thread (4-warp) CTA at <= 28.4 KiB
//        smem runs 3..4 CTAs/SM = 12..16 MMA warps/SM (3..4 MMA warps/SMSP).
//      - Device body compiles to an empty stub on __CUDA_ARCH__ < 800 so sm_70 SASS and registry are 100%
//        unchanged; weights stream into register prefetch.
//   2. Per-256-col superblock x 16-row warp tile budget (NP in {1, 2}):
//      - Regs/lane -> warps/SM: NP=1 uses 113..128 regs/lane (4 CTAs/SM = 16 warps/SM), NP=2 uses 143..165 regs/lane
//        (3 CTAs/SM = 12 warps/SM), 0 stack / 0 spills across sm_80..sm_120a (sm_70 stub: 4 regs).
//      - Warp insts / 256-col superblock (NP=1, 4 tokens + hi/lo exact limbs in one m16n8k16): 16 HMMA.16816.F32
//        (32 for NP=2), 20..36 coalesced LDG.E.32 weight loads, 32 LDS.32 B loads, 64..96 LDS.32 A loads,
//        64 PRMT + 64 HSUB2 (0x6400 exact int->fp16), 32..64 FFMA scale/min folds (~270..350 warp insts / superblock).
//      - Smem bank cycles & Little's Law in-flight bytes/SM:
//        * xsm stride = 264 halves (132 words == 4 mod 32): (132*groupID + 8*j + t4) mod 32 = (lane + 8*j) mod 32
//          -> 1 wavefront / LDS.32 (0 bank conflicts).
//        * wsm stride RS in {44, 52, 60, 76} words (4 * odd): groupID * RS mod 32 permutes {0,4,8,12,16,20,24,28}
//          and row-pair STS stride 4 * RS == 16 mod 32 -> 1 wavefront / STS.32 & LDS.32 (0 bank conflicts).
//        * In-flight weight bytes/SM: 2.3..4.4 KiB/warp x 12..16 warps/SM = 27.6..69.6 KiB/SM (4x..9x Little's Law).
//   3. System / capacity impact: 0 extra weight VRAM (raw GGUF reads), 0 extra static workspace (reuses tc2v3::g_tc2_ws
//      and tc2v3::g_tc2_cnt), per-superblock x staging caps dynamic smem at 15.5..27.9 KiB regardless of ncols.
//
// Attribution: 0x6400 exact integer-to-fp16 trick, hi+lo power-of-two activation split, and s-ordered split-K
// reduction pattern from dense_tc2.cuh / dense_tc2_v3.cuh (Strata 8183c6b6, MIT, Copyright (c) 2026 Niko1221
// and the Strata contributors); ggml block layouts from ggml-quants (MIT, Copyright (c) 2023-2026 The ggml authors).
#include <algorithm>
#include <atomic>
#include <cstdint>
#include <cstdlib>
#include <cuda_bf16.h>
#include <mutex>
#include <type_traits>
#include <utility>
#include <vector>

#include "gpu/arch_policy.cuh"
#include "kern/dense_tc2_v3.cuh"

namespace vx::kern::dense::tc2_16816 {

inline constexpr int kRows = 64;
inline constexpr int kWarps = 4;
inline constexpr int kThreads = 128;
inline constexpr int kXStride = 264;  // halves per staged 256-col row (132 u32 words == 4 mod 32 -> 0 bank conflicts)

bool enabled() {
  static const bool on = [] {
    const char* e = std::getenv("VX_TC2_16816");
    return !(e && e[0] == '0');
  }();
  return on;
}

bool r16_enabled() {
  static const bool on = [] {
    const char* e = std::getenv("VX_TC2_16816_R16");
    return !(e && e[0] == '0');
  }();
  return on;
}

// VX_TC2_1LIMB: 1-limb FP16 activation packing for R=5..16 (packs 8 tokens into 1 m16n8k16 pass -> NP=1 for R=8,
// NP=2 for R=16: 2x fewer MMAs, 2x smaller xsm, higher occupancy; R<=4 stays exact 2-limb since 4x2=8 fills N=8 for free).
// Default ON on Ampere (CX_ARCH_PACK_AMPERE) in Default non-invariant mode (gated by gemv2_sm61_dp4a_flag() != 0).
bool hi_only_enabled() {
  static const bool on = [] {
    const char* e = std::getenv("VX_TC2_1LIMB");
    if (e && *e) return std::atoi(e) != 0;
#if defined(CX_ARCH_PACK_AMPERE)
    return true;
#else
    return false;
#endif
  }();
  return on;
}

// VX_SM120_FP4_TC: 1 (default) = hardware cvt.rn.f16x2.e2m1x2 (sm_100a/120a/121a) into exact m16n8k16;
//                  2 = native Blackwell sm_120a/121a block-scaled FP4xFP4 mma.m16n8k64 (2-limb e2m1 activation);
//                  0 = software PRMT/bit-math e2m1 -> f16x2.
inline int sm120_fp4_tc_mode() {
  static const int mode = [] {
    const char* e = std::getenv("VX_SM120_FP4_TC");
    return (e && *e) ? std::atoi(e) : 1;
  }();
  return mode;
}

inline int device_cc() {
  static std::mutex mu;
  static std::vector<std::pair<int, int>> devs;
  int dev = 0;
  VX_CK(cudaGetDevice(&dev));
  std::lock_guard<std::mutex> g(mu);
  for (const auto& kv : devs)
    if (kv.first == dev) return kv.second;
  const int cc = ::vx::gpu::device_arch_traits(dev).cc;
  devs.push_back({dev, cc});
  return cc;
}

__device__ __forceinline__ uint8_t srow_u8(const uint32_t* srow, int off) {
  return static_cast<uint8_t>((srow[off >> 2] >> ((off & 3) * 8)) & 0xffu);
}

__device__ __forceinline__ uint32_t srow_u16(const uint32_t* srow, int off) {
  return (srow[off >> 2] >> ((off & 2) * 8)) & 0xffffu;
}

__device__ __forceinline__ uint32_t srow_u32(const uint32_t* srow, int off) {
  const int w = off >> 2;
  const uint32_t sh = static_cast<uint32_t>(off & 3) * 8u;
  return sh ? __funnelshift_r(srow[w], srow[w + 1], sh) : srow[w];
}

// Warp-coalesced 16-row superblock loader/storer:
//   - Main 16-word (64 B) chunks pair rows (r0, r0 + 4) across half-warps (4 * RS == 16 mod 32 -> 0 STS bank conflicts).
//   - Tail words guard against reading past the last word overlapping [blk, blk + BLOCK).
template <int BLOCK, int WORDS, int RS>
struct WarpBlockIo {
  static constexpr int N16 = WORDS / 16;
  static constexpr int TAIL = WORDS - 16 * N16;
  static constexpr int NL = 8 * N16 + ((TAIL <= 8) ? 4 : 8);

  static __device__ __forceinline__ void load(const uint8_t* base_p, int64_t rb, int lsb, int lane, uint32_t (&raw)[NL]) {
    const int hi = lane >> 4, c16 = lane & 15;
#pragma unroll
    for (int rp = 0; rp < 8; ++rp) {
      const int r = (rp & 3) + 8 * (rp >> 2) + 4 * hi;
      const uintptr_t blk = reinterpret_cast<uintptr_t>(base_p + r * rb + static_cast<int64_t>(lsb) * BLOCK);
      const uint32_t* p4 = reinterpret_cast<const uint32_t*>(blk & ~uintptr_t(3));
#pragma unroll
      for (int c = 0; c < N16; ++c) raw[rp * N16 + c] = wld(p4 + 16 * c + c16);
    }
    if constexpr (TAIL <= 8) {
      const int g4 = lane >> 3, c8 = lane & 7;
#pragma unroll
      for (int rq = 0; rq < 4; ++rq) {
        const int r = rq + 4 * g4;
        const uintptr_t blk = reinterpret_cast<uintptr_t>(base_p + r * rb + static_cast<int64_t>(lsb) * BLOCK);
        const int w_lim = (static_cast<int>(blk & 3u) + BLOCK + 3) >> 2;
        const int w = 16 * N16 + c8;
        raw[8 * N16 + rq] = (w < w_lim) ? wld(reinterpret_cast<const uint32_t*>(blk & ~uintptr_t(3)) + w) : 0u;
      }
    } else {
#pragma unroll
      for (int rp = 0; rp < 8; ++rp) {
        const int r = (rp & 3) + 8 * (rp >> 2) + 4 * hi;
        const uintptr_t blk = reinterpret_cast<uintptr_t>(base_p + r * rb + static_cast<int64_t>(lsb) * BLOCK);
        const int w_lim = (static_cast<int>(blk & 3u) + BLOCK + 3) >> 2;
        const int w = 16 * N16 + c16;
        raw[8 * N16 + rp] = (w < w_lim) ? wld(reinterpret_cast<const uint32_t*>(blk & ~uintptr_t(3)) + w) : 0u;
      }
    }
  }

  static __device__ __forceinline__ void store(uint32_t* wsm_warp, int lane, const uint32_t (&raw)[NL]) {
    const int hi = lane >> 4, c16 = lane & 15;
#pragma unroll
    for (int rp = 0; rp < 8; ++rp) {
      const int r = (rp & 3) + 8 * (rp >> 2) + 4 * hi;
#pragma unroll
      for (int c = 0; c < N16; ++c) wsm_warp[r * RS + 16 * c + c16] = raw[rp * N16 + c];
    }
    if constexpr (TAIL <= 8) {
      const int g4 = lane >> 3, c8 = lane & 7;
      if (c8 < TAIL) {
#pragma unroll
        for (int rq = 0; rq < 4; ++rq) {
          const int r = rq + 4 * g4;
          wsm_warp[r * RS + 16 * N16 + c8] = raw[8 * N16 + rq];
        }
      }
    } else {
      if (c16 < TAIL) {
#pragma unroll
        for (int rp = 0; rp < 8; ++rp) {
          const int r = (rp & 3) + 8 * (rp >> 2) + 4 * hi;
          wsm_warp[r * RS + 16 * N16 + c16] = raw[8 * N16 + rp];
        }
      }
    }
  }
};

template <int F>
struct Fmt16816;

// Q6_K: 210-byte super-blocks (ql[128], qh[64], sc[16] int8, d fp16), 16 sub-blocks of 16 columns.
template <>
struct Fmt16816<T_Q6_K> {
  static constexpr int QK = 256, BLOCK = 210, WORDS = 53, RS = 60;
  static constexpr bool HAS_MIN = false;
  using Io = WarpBlockIo<BLOCK, WORDS, RS>;

  struct RowHdr {
    float d;
    uint32_t sc0, sc1, sc2, sc3;
  };

  static __device__ __forceinline__ RowHdr read_hdr(const uint32_t* srow, int base_b) {
    return {f16f(srow_u16(srow, base_b + 208)), srow_u32(srow, base_b + 192), srow_u32(srow, base_b + 196),
            srow_u32(srow, base_b + 200), srow_u32(srow, base_b + 204)};
  }

  static __device__ __forceinline__ float sub16_scale(const RowHdr& h, int j) {
    const uint32_t w = (j < 8) ? ((j < 4) ? h.sc0 : h.sc1) : ((j < 12) ? h.sc2 : h.sc3);
    return __fmul_rn(h.d, byte_i8f(w, j & 3));
  }

  static __device__ __forceinline__ void frag16(const uint32_t* srow, int base_b, int j, int t4, uint32_t sel,
                                                uint32_t& f_lo, uint32_t& f_hi) {
    const int half = j >> 3, jb = j & 7, q_hi = jb >> 2, qp = jb & 3;
    const int w_ql = (base_b + 64 * half + 16 * qp + 2 * t4) >> 2;
    const int w_qh = (base_b + 128 + 32 * half + 16 * (qp & 1) + 2 * t4) >> 2;
    const int qh_sh = 2 * (qp >> 1) + 4 * q_hi;
    const uint32_t ql0 = srow[w_ql], ql1 = srow[w_ql + 2];
    const uint32_t qh0 = srow[w_qh], qh1 = srow[w_qh + 2];
    const uint32_t l0 = q_hi ? ((ql0 >> 4) & 0x0f0f0f0fu) : (ql0 & 0x0f0f0f0fu);
    const uint32_t l1 = q_hi ? ((ql1 >> 4) & 0x0f0f0f0fu) : (ql1 & 0x0f0f0f0fu);
    const uint32_t qv0 = l0 | (((qh0 >> qh_sh) & 0x03030303u) << 4);
    const uint32_t qv1 = l1 | (((qh1 >> qh_sh) & 0x03030303u) << 4);
    f_lo = tc2_code2(qv0, sel, 0x64206420u);
    f_hi = tc2_code2(qv1, sel, 0x64206420u);
  }
};

// Q8_0: 8 x 34-byte blocks = 272 bytes per 256 columns. Each 32-col block spans two 16-col MMA steps sharing d.
inline constexpr int kFmtQ8_0_128 = 1008;  // Internal QK=128 Q8_0 tag (4 x 34B = 136B) for K%128==0 (e.g. K=640/512)

template <>
struct Fmt16816<T_Q8_0> {
  static constexpr int QK = 256, BLOCK = 272, WORDS = 69, RS = 76;
  static constexpr bool HAS_MIN = false;
  using Io = WarpBlockIo<BLOCK, WORDS, RS>;

  static __device__ __forceinline__ float sub32_scale(const uint32_t* srow, int base_b, int b8) {
    return f16f(srow_u16(srow, base_b + 34 * b8));
  }

  static __device__ __forceinline__ void frag16(const uint32_t* srow, int base_b, int b8, int half16, int t4,
                                                uint32_t& f_lo, uint32_t& f_hi) {
    const int off = base_b + 34 * b8 + 2 + 16 * half16 + 2 * t4;
    const uint32_t sel = (off & 2) ? 0x4342u : 0x4140u;
    const int w = off >> 2;
    f_lo = tc2_code2(srow[w] ^ 0x80808080u, sel, 0x64806480u);
    f_hi = tc2_code2(srow[w + 2] ^ 0x80808080u, sel, 0x64806480u);
  }
};

template <>
struct Fmt16816<kFmtQ8_0_128> {
  static constexpr int QK = 128, BLOCK = 136, WORDS = 35, RS = 44;
  static constexpr bool HAS_MIN = false;
  using Io = WarpBlockIo<BLOCK, WORDS, RS>;

  static __device__ __forceinline__ float sub32_scale(const uint32_t* srow, int base_b, int b4) {
    return Fmt16816<T_Q8_0>::sub32_scale(srow, base_b, b4);
  }

  static __device__ __forceinline__ void frag16(const uint32_t* srow, int base_b, int b4, int half16, int t4,
                                                uint32_t& f_lo, uint32_t& f_hi) {
    Fmt16816<T_Q8_0>::frag16(srow, base_b, b4, half16, t4, f_lo, f_hi);
  }
};

// Q4_K: 144-byte super-blocks (fp16 d, fp16 dmin, scales[12], qs[128]), 8 sub-blocks of 32 columns.
template <>
struct Fmt16816<T_Q4_K> {
  static constexpr int QK = 256, BLOCK = 144, WORDS = 37, RS = 44;
  static constexpr bool HAS_MIN = true;
  using Io = WarpBlockIo<BLOCK, WORDS, RS>;

  struct RowHdr {
    float d, dmin;
    uint32_t s0, s1, s2;
  };

  static __device__ __forceinline__ RowHdr read_hdr(const uint32_t* srow, int base_b) {
    const uint32_t dm = srow_u32(srow, base_b);
    return {f16f(dm & 0xffffu), f16f(dm >> 16), srow_u32(srow, base_b + 4), srow_u32(srow, base_b + 8),
            srow_u32(srow, base_b + 12)};
  }

  static __device__ __forceinline__ void sub32_scale_min(const RowHdr& h, int sub, float& sc_out, float& mn_out) {
    uint32_t sc_u = 0, mn_u = 0;
    k4_scale_min(0x4440u | static_cast<uint32_t>(sub & 3), sub >= 4, h.s0, h.s1, h.s2, sc_u, mn_u);
    sc_out = __fmul_rn(h.d, static_cast<float>(sc_u));
    mn_out = __fmul_rn(h.dmin, static_cast<float>(mn_u));
  }

  static __device__ __forceinline__ void frag16(const uint32_t* srow, int base_b, int sub, int half16, int t4,
                                                uint32_t sel, uint32_t& f_lo, uint32_t& f_hi) {
    const int chunk64 = sub >> 1, nib_hi = sub & 1;
    const int w = (base_b + 16 + 32 * chunk64 + 16 * half16 + 2 * t4) >> 2;
    const uint32_t q0 = srow[w], q1 = srow[w + 2];
    const uint32_t v0 = nib_hi ? ((q0 >> 4) & 0x0f0f0f0fu) : (q0 & 0x0f0f0f0fu);
    const uint32_t v1 = nib_hi ? ((q1 >> 4) & 0x0f0f0f0fu) : (q1 & 0x0f0f0f0fu);
    f_lo = tc2_code2(v0, sel, 0x64006400u);
    f_hi = tc2_code2(v1, sel, 0x64006400u);
  }
};

// Q5_K: 176-byte super-blocks (fp16 d, fp16 dmin, scales[12], qh[32], qs[128]), 8 sub-blocks of 32 columns.
template <>
struct Fmt16816<T_Q5_K> {
  static constexpr int QK = 256, BLOCK = 176, WORDS = 45, RS = 52;
  static constexpr bool HAS_MIN = true;
  using Io = WarpBlockIo<BLOCK, WORDS, RS>;
  using RowHdr = Fmt16816<T_Q4_K>::RowHdr;

  static __device__ __forceinline__ RowHdr read_hdr(const uint32_t* srow, int base_b) {
    return Fmt16816<T_Q4_K>::read_hdr(srow, base_b);
  }

  static __device__ __forceinline__ void sub32_scale_min(const RowHdr& h, int sub, float& sc_out, float& mn_out) {
    Fmt16816<T_Q4_K>::sub32_scale_min(h, sub, sc_out, mn_out);
  }

  static __device__ __forceinline__ void frag16(const uint32_t* srow, int base_b, int sub, int half16, int t4,
                                                uint32_t sel, uint32_t& f_lo, uint32_t& f_hi) {
    const int chunk64 = sub >> 1, nib_hi = sub & 1;
    const int w_ql = (base_b + 48 + 32 * chunk64 + 16 * half16 + 2 * t4) >> 2;
    const int w_qh = (base_b + 16 + 16 * half16 + 2 * t4) >> 2;
    const uint32_t ql0 = srow[w_ql], ql1 = srow[w_ql + 2];
    const uint32_t qh0 = srow[w_qh], qh1 = srow[w_qh + 2];
    const uint32_t l0 = nib_hi ? ((ql0 >> 4) & 0x0f0f0f0fu) : (ql0 & 0x0f0f0f0fu);
    const uint32_t l1 = nib_hi ? ((ql1 >> 4) & 0x0f0f0f0fu) : (ql1 & 0x0f0f0f0fu);
    const uint32_t v0 = l0 | (((qh0 >> sub) & 0x01010101u) << 4);
    const uint32_t v1 = l1 | (((qh1 >> sub) & 0x01010101u) << 4);
    f_lo = tc2_code2(v0, sel, 0x64006400u);
    f_hi = tc2_code2(v1, sel, 0x64006400u);
  }
};

__device__ __forceinline__ void iq4_nib_frag16(const uint32_t* srow, int qs_off, int half16, int t4,
                                               uint32_t& f_lo, uint32_t& f_hi) {
  const uint32_t raw_lo = srow_u16(srow, qs_off + 2 * t4);
  const uint32_t raw_hi = srow_u16(srow, qs_off + 2 * t4 + 8);
  const uint32_t n_lo =
      half16 ? (((raw_lo >> 4) & 0x0fu) | ((raw_lo >> 8) & 0xf0u)) : ((raw_lo & 0x0fu) | ((raw_lo >> 4) & 0xf0u));
  const uint32_t n_hi =
      half16 ? (((raw_hi >> 4) & 0x0fu) | ((raw_hi >> 8) & 0xf0u)) : ((raw_hi & 0x0fu) | ((raw_hi >> 4) & 0xf0u));
  const uint32_t b4 = iq4_look4(iq4_table(), n_lo | (n_hi << 8));
  f_lo = tc2_code2(b4, 0x4140u, 0x64806480u);
  f_hi = tc2_code2(b4, 0x4342u, 0x64806480u);
}

__device__ __forceinline__ uint32_t e2m1x2_sw_f16x2(uint8_t packed) {
  const uint32_t n0 = packed & 0xfu, n1 = (packed >> 4) & 0xfu;
  const uint32_t m0 = n0 & 7u, m1 = n1 & 7u;
  const uint32_t h0 = ((n0 & 8u) << 12) | (m0 == 0u ? 0u : (m0 == 1u ? 0x3800u : (0x3800u + (m0 << 9))));
  const uint32_t h1 = ((n1 & 8u) << 12) | (m1 == 0u ? 0u : (m1 == 1u ? 0x3800u : (0x3800u + (m1 << 9))));
  return h0 | (h1 << 16);
}

__device__ __forceinline__ void e2m1_nib_frag16(const uint32_t* srow, int qs_off, int half16, int t4, int fp4_mode,
                                                uint32_t& f_lo, uint32_t& f_hi) {
  const uint8_t b_lo0 = srow_u8(srow, qs_off + 2 * t4);
  const uint8_t b_lo1 = srow_u8(srow, qs_off + 2 * t4 + 1);
  const uint8_t b_hi0 = srow_u8(srow, qs_off + 2 * t4 + 8);
  const uint8_t b_hi1 = srow_u8(srow, qs_off + 2 * t4 + 9);
  const uint8_t p_lo =
      half16 ? static_cast<uint8_t>((b_lo0 >> 4) | (b_lo1 & 0xf0u)) : static_cast<uint8_t>((b_lo0 & 0x0fu) | ((b_lo1 & 0x0fu) << 4));
  const uint8_t p_hi =
      half16 ? static_cast<uint8_t>((b_hi0 >> 4) | (b_hi1 & 0xf0u)) : static_cast<uint8_t>((b_hi0 & 0x0fu) | ((b_hi1 & 0x0fu) << 4));
  if (fp4_mode != 0) {
    f_lo = ::vx::gpu::cvt_e2m1x2_to_f16x2_u32(p_lo);
    f_hi = ::vx::gpu::cvt_e2m1x2_to_f16x2_u32(p_hi);
  } else {
    f_lo = e2m1x2_sw_f16x2(p_lo);
    f_hi = e2m1x2_sw_f16x2(p_hi);
  }
}

__device__ __forceinline__ uint32_t fp4_pack8_e2m1(const uint32_t* srow, int qs_off, int t4, uint32_t sign_flip) {
  const int sh = (t4 >> 1) * 4;
  const int boff = 8 * (t4 & 1);
  const uint32_t w0 = srow_u32(srow, qs_off + boff);
  const uint32_t w1 = srow_u32(srow, qs_off + boff + 4);
  auto pack4 = [&](uint32_t w) -> uint32_t {
    const uint32_t u4 = (w >> sh) & 0x0f0f0f0fu;
    const uint32_t u2 = (u4 | (u4 >> 4)) & 0x00ff00ffu;
    return (u2 | (u2 >> 8)) & 0x0000ffffu;
  };
  return (pack4(w0) | (pack4(w1) << 16)) ^ sign_flip;
}

// IQ4_XS: 136-byte super-blocks (fp16 d, scales_h u16, scales_l[4], qs[128]), 8 sub-blocks of 32 columns.
template <>
struct Fmt16816<T_IQ4_XS> {
  static constexpr int QK = 256, BLOCK = 136, WORDS = 35, RS = 44;
  static constexpr bool HAS_MIN = false;
  using Io = WarpBlockIo<BLOCK, WORDS, RS>;

  struct RowHdr {
    float d;
    uint32_t sh, sl;
  };

  static __device__ __forceinline__ RowHdr read_hdr(const uint32_t* srow, int base_b) {
    const uint32_t w0 = srow_u32(srow, base_b), w1 = srow_u32(srow, base_b + 4);
    return {f16f(w0 & 0xffffu), w0 >> 16, w1};
  }

  static __device__ __forceinline__ float sub32_scale(const RowHdr& h, int ib) {
    const uint32_t sl_b = (h.sl >> (8 * (ib >> 1))) & 0xffu;
    const int ls = static_cast<int>(((sl_b >> (4 * (ib & 1))) & 0xfu) | (((h.sh >> (2 * ib)) & 3u) << 4));
    return __fmul_rn(h.d, static_cast<float>(ls - 32));
  }

  static __device__ __forceinline__ void frag16(const uint32_t* srow, int base_b, int ib, int half16, int t4,
                                                uint32_t& f_lo, uint32_t& f_hi) {
    iq4_nib_frag16(srow, base_b + 8 + 16 * ib, half16, t4, f_lo, f_hi);
  }
};

// IQ4_NL: 8 x 18-byte blocks = 144 bytes per 256 columns (fp16 d + 16B qs).
template <>
struct Fmt16816<T_IQ4_NL> {
  static constexpr int QK = 256, BLOCK = 144, WORDS = 37, RS = 44;
  static constexpr bool HAS_MIN = false;
  using Io = WarpBlockIo<BLOCK, WORDS, RS>;

  static __device__ __forceinline__ float sub32_scale(const uint32_t* srow, int base_b, int b8) {
    return f16f(srow_u16(srow, base_b + 18 * b8));
  }

  static __device__ __forceinline__ void frag16(const uint32_t* srow, int base_b, int b8, int half16, int t4,
                                                uint32_t& f_lo, uint32_t& f_hi) {
    iq4_nib_frag16(srow, base_b + 18 * b8 + 2, half16, t4, f_lo, f_hi);
  }
};

// IQ3_S: 110-byte super-blocks (fp16 d, qs[64], qh[8], signs[32], scales[4]), 8 sub-blocks of 32 columns.
template <>
struct Fmt16816<T_IQ3_S> {
  static constexpr int QK = 256, BLOCK = 110, WORDS = 29, RS = 36;
  static constexpr bool HAS_MIN = false;
  using Io = WarpBlockIo<BLOCK, WORDS, RS>;

  struct RowHdr {
    float d;
    uint32_t qh0, qh1, sc;
  };

  static __device__ __forceinline__ RowHdr read_hdr(const uint32_t* srow, int base_b) {
    return {f16f(srow_u16(srow, base_b)), srow_u32(srow, base_b + 66), srow_u32(srow, base_b + 70),
            srow_u32(srow, base_b + 106)};
  }

  static __device__ __forceinline__ float sub32_scale(const RowHdr& h, int g) {
    const uint32_t sb = (h.sc >> (8 * (g >> 1))) & 0xffu;
    const int sn = static_cast<int>((g & 1) ? (sb >> 4) : (sb & 0xfu));
    return __fmul_rn(h.d, static_cast<float>(1 + 2 * sn));
  }

  static __device__ __forceinline__ void frag16(const uint32_t* srow, int base_b, const RowHdr& h, int g, int half16,
                                                int t4, uint32_t& f_lo, uint32_t& f_hi) {
    const uint32_t qh = ((g < 4 ? h.qh0 : h.qh1) >> (8 * (g & 3))) & 0xffu;
    const uint32_t sg4 = srow_u32(srow, base_b + 74 + 4 * g);
    const int l0 = 2 * half16, l1 = l0 + 1, odd4 = t4 >> 1;
    const uint32_t sel = (t4 & 1) ? 0x4342u : 0x4140u;
    const int sign_sh = 15 - 2 * t4;
    const uint32_t qs0 = srow_u8(srow, base_b + 2 + 8 * g + 2 * l0 + odd4);
    const uint32_t qs1 = srow_u8(srow, base_b + 2 + 8 * g + 2 * l1 + odd4);
    const uint32_t gv0 = __ldg(&d_iq3s_grid[qs0 | (((qh >> (2 * l0 + odd4)) & 1u) << 8)]);
    const uint32_t gv1 = __ldg(&d_iq3s_grid[qs1 | (((qh >> (2 * l1 + odd4)) & 1u) << 8)]);
    const uint32_t s8_0 = (sg4 >> (8 * l0)) & 0xffu;
    const uint32_t s8_1 = (sg4 >> (8 * l1)) & 0xffu;
    f_lo = tc2_code2(gv0, sel, 0x64006400u) ^ (((s8_0 * 0x8001u) << sign_sh) & 0x80008000u);
    f_hi = tc2_code2(gv1, sel, 0x64006400u) ^ (((s8_1 * 0x8001u) << sign_sh) & 0x80008000u);
  }
};

// IQ3_XXS: 98-byte super-blocks (fp16 d, qs[64], scales_and_signs[32]), 8 sub-blocks of 32 columns.
template <>
struct Fmt16816<T_IQ3_XXS> {
  static constexpr int QK = 256, BLOCK = 98, WORDS = 26, RS = 28;
  static constexpr bool HAS_MIN = false;
  using Io = WarpBlockIo<BLOCK, WORDS, RS>;

  static __device__ __forceinline__ void frag16_and_scale(const uint32_t* srow, int base_b, float d, int ib, int half16,
                                                          int t4, float& sc_out, uint32_t& f_lo, uint32_t& f_hi) {
    const uint32_t aux32 = srow_u32(srow, base_b + 66 + 4 * ib);
    sc_out = __fmul_rn(__fmul_rn(d, 0.5f + static_cast<float>(aux32 >> 28)), 0.5f);
    const int l0 = 2 * half16, l1 = l0 + 1, odd4 = t4 >> 1;
    const uint32_t sel = (t4 & 1) ? 0x4342u : 0x4140u;
    const int sign_sh = 15 - 2 * t4;
    const uint32_t gv0 = __ldg(&d_iq3xxs_grid[srow_u8(srow, base_b + 2 + 8 * ib + 2 * l0 + odd4)]);
    const uint32_t gv1 = __ldg(&d_iq3xxs_grid[srow_u8(srow, base_b + 2 + 8 * ib + 2 * l1 + odd4)]);
    const uint32_t s8_0 = __ldg(&d_ksigns_iq2xs[(aux32 >> (7 * l0)) & 127u]);
    const uint32_t s8_1 = __ldg(&d_ksigns_iq2xs[(aux32 >> (7 * l1)) & 127u]);
    f_lo = tc2_code2(gv0, sel, 0x64006400u) ^ (((s8_0 * 0x8001u) << sign_sh) & 0x80008000u);
    f_hi = tc2_code2(gv1, sel, 0x64006400u) ^ (((s8_1 * 0x8001u) << sign_sh) & 0x80008000u);
  }
};

// IQ2_S: 82-byte super-blocks (fp16 d, qs[32], signs[32], qh[8], scales[8]), 16 sub-blocks of 16 columns.
template <>
struct Fmt16816<T_IQ2_S> {
  static constexpr int QK = 256, BLOCK = 82, WORDS = 22, RS = 28;
  static constexpr bool HAS_MIN = false;
  using Io = WarpBlockIo<BLOCK, WORDS, RS>;

  struct RowHdr {
    float d;
    uint32_t qh0, qh1, sc0, sc1;
  };

  static __device__ __forceinline__ RowHdr read_hdr(const uint32_t* srow, int base_b) {
    return {f16f(srow_u16(srow, base_b)), srow_u32(srow, base_b + 66), srow_u32(srow, base_b + 70),
            srow_u32(srow, base_b + 74), srow_u32(srow, base_b + 78)};
  }

  static __device__ __forceinline__ float sub16_scale(const RowHdr& h, int j) {
    const int ib = j >> 1, half16 = j & 1;
    const uint32_t sb = ((ib < 4 ? h.sc0 : h.sc1) >> (8 * (ib & 3))) & 0xffu;
    const uint32_t sn = half16 ? (sb >> 4) : (sb & 0xfu);
    return __fmul_rn(__fmul_rn(h.d, 0.5f + static_cast<float>(sn)), 0.25f);
  }

  static __device__ __forceinline__ void frag16(const uint32_t* srow, int base_b, const RowHdr& h, int j, int t4,
                                                uint32_t& f_lo, uint32_t& f_hi) {
    const int ib = j >> 1, half16 = j & 1;
    const int l0 = 2 * half16, l1 = l0 + 1, odd4 = t4 >> 1;
    const uint32_t sel = (t4 & 1) ? 0x4342u : 0x4140u;
    const int sign_sh = 15 - 2 * t4;
    const uint32_t qh = ((ib < 4 ? h.qh0 : h.qh1) >> (8 * (ib & 3))) & 0xffu;
    const uint32_t* grid32 = reinterpret_cast<const uint32_t*>(d_iq2s_grid);
    const uint32_t idx0 = srow_u8(srow, base_b + 2 + 4 * ib + l0) | (((qh >> (2 * l0)) & 3u) << 8);
    const uint32_t idx1 = srow_u8(srow, base_b + 2 + 4 * ib + l1) | (((qh >> (2 * l1)) & 3u) << 8);
    const uint32_t gv0 = __ldg(&grid32[2 * idx0 + odd4]);
    const uint32_t gv1 = __ldg(&grid32[2 * idx1 + odd4]);
    const uint32_t s8_0 = srow_u8(srow, base_b + 34 + 4 * ib + l0);
    const uint32_t s8_1 = srow_u8(srow, base_b + 34 + 4 * ib + l1);
    f_lo = tc2_code2(gv0, sel, 0x64006400u) ^ (((s8_0 * 0x8001u) << sign_sh) & 0x80008000u);
    f_hi = tc2_code2(gv1, sel, 0x64006400u) ^ (((s8_1 * 0x8001u) << sign_sh) & 0x80008000u);
  }
};

// Q3_K: 110-byte super-blocks (hm[32], qs[64], scales[12], fp16 d), 16 sub-blocks of 16 columns.
template <>
struct Fmt16816<T_Q3_K> {
  static constexpr int QK = 256, BLOCK = 110, WORDS = 29, RS = 36;
  static constexpr bool HAS_MIN = false;
  using Io = WarpBlockIo<BLOCK, WORDS, RS>;

  struct RowHdr {
    float d;
    uint32_t s0, s1, s2;
  };

  static __device__ __forceinline__ RowHdr read_hdr(const uint32_t* srow, int base_b) {
    return {f16f(srow_u16(srow, base_b + 108)), srow_u32(srow, base_b + 96), srow_u32(srow, base_b + 100),
            srow_u32(srow, base_b + 104)};
  }

  static __device__ __forceinline__ float sub16_scale(const RowHdr& h, int is) {
    auto sb = [&](int idx) -> uint32_t {
      const uint32_t w = (idx < 4) ? h.s0 : ((idx < 8) ? h.s1 : h.s2);
      return (w >> (8 * (idx & 3))) & 0xffu;
    };
    int sc6 = 0;
    if (is < 4) sc6 = static_cast<int>((sb(is) & 0xfu) | (((sb(is + 8) >> 0) & 3u) << 4));
    else if (is < 8) sc6 = static_cast<int>((sb(is) & 0xfu) | (((sb(is + 4) >> 2) & 3u) << 4));
    else if (is < 12) sc6 = static_cast<int>((sb(is - 8) >> 4) | (((sb(is) >> 4) & 3u) << 4));
    else sc6 = static_cast<int>((sb(is - 8) >> 4) | (((sb(is - 4) >> 6) & 3u) << 4));
    return __fmul_rn(h.d, static_cast<float>(sc6 - 32));
  }

  static __device__ __forceinline__ void frag16(const uint32_t* srow, int base_b, int is, int t4, uint32_t sel,
                                                uint32_t& f_lo, uint32_t& f_hi) {
    const int g = is >> 1, half16 = is & 1, n = g >> 2, jq = g & 3, shift = 2 * jq;
    const int w_qs = (base_b + 32 + 32 * n + 16 * half16 + 2 * t4) >> 2;
    const int w_hm = (base_b + 16 * half16 + 2 * t4) >> 2;
    const uint32_t qs0 = srow[w_qs], qs1 = srow[w_qs + 2];
    const uint32_t hm0 = srow[w_hm], hm1 = srow[w_hm + 2];
    const uint32_t v0 = ((qs0 >> shift) & 0x03030303u) | (((hm0 >> g) & 0x01010101u) << 2);
    const uint32_t v1 = ((qs1 >> shift) & 0x03030303u) | (((hm1 >> g) & 0x01010101u) << 2);
    f_lo = tc2_code2(v0, sel, 0x64046404u);
    f_hi = tc2_code2(v1, sel, 0x64046404u);
  }
};

// Q2_K: 84-byte super-blocks (scales[16], qs[64], fp16 dall, fp16 dmin), 16 sub-blocks of 16 columns.
template <>
struct Fmt16816<T_Q2_K> {
  static constexpr int QK = 256, BLOCK = 84, WORDS = 22, RS = 28;
  static constexpr bool HAS_MIN = true;
  using Io = WarpBlockIo<BLOCK, WORDS, RS>;

  struct RowHdr {
    float dall, dmin;
    uint32_t sc0, sc1, sc2, sc3;
  };

  static __device__ __forceinline__ RowHdr read_hdr(const uint32_t* srow, int base_b) {
    const uint32_t dm = srow_u32(srow, base_b + 80);
    return {f16f(dm & 0xffffu), f16f(dm >> 16), srow_u32(srow, base_b), srow_u32(srow, base_b + 4),
            srow_u32(srow, base_b + 8), srow_u32(srow, base_b + 12)};
  }

  static __device__ __forceinline__ void sub16_scale_min(const RowHdr& h, int is, float& sc_out, float& mn_out) {
    const uint32_t w = (is < 8) ? ((is < 4) ? h.sc0 : h.sc1) : ((is < 12) ? h.sc2 : h.sc3);
    const uint32_t sb = (w >> (8 * (is & 3))) & 0xffu;
    sc_out = __fmul_rn(h.dall, static_cast<float>(sb & 0xfu));
    mn_out = __fmul_rn(h.dmin, static_cast<float>(sb >> 4));
  }

  static __device__ __forceinline__ void frag16(const uint32_t* srow, int base_b, int is, int t4, uint32_t sel,
                                                uint32_t& f_lo, uint32_t& f_hi) {
    const int g = is >> 1, half16 = is & 1, n = g >> 2, jq = g & 3, shift = 2 * jq;
    const int w_qs = (base_b + 16 + 32 * n + 16 * half16 + 2 * t4) >> 2;
    const uint32_t v0 = (srow[w_qs] >> shift) & 0x03030303u;
    const uint32_t v1 = (srow[w_qs + 2] >> shift) & 0x03030303u;
    f_lo = tc2_code2(v0, sel, 0x64006400u);
    f_hi = tc2_code2(v1, sel, 0x64006400u);
  }
};

// F16 / BF16: 128-column chunks (256 bytes, RS = 68 words == 272 B = 17 * 16 B -> 16-byte aligned for ldmatrix.m8n8.x4.b16).
template <>
struct Fmt16816<T_F16> {
  static constexpr int QK = 128, BLOCK = 256, WORDS = 65, RS = 68;
  static constexpr bool HAS_MIN = false;
  using Io = WarpBlockIo<BLOCK, WORDS, RS>;
};

template <>
struct Fmt16816<T_BF16> {
  static constexpr int QK = 128, BLOCK = 256, WORDS = 65, RS = 68;
  static constexpr bool HAS_MIN = false;
  using Io = WarpBlockIo<BLOCK, WORDS, RS>;
};

// MXFP4: 8 x 17-byte blocks = 136 bytes per 256 columns (1B UE8M0 + 16B E2M1).
template <>
struct Fmt16816<T_MXFP4> {
  static constexpr int QK = 256, BLOCK = 136, WORDS = 35, RS = 44;
  static constexpr bool HAS_MIN = false;
  using Io = WarpBlockIo<BLOCK, WORDS, RS>;

  static __device__ __forceinline__ float sub32_scale(const uint32_t* srow, int base_b, int b8) {
    return 2.0f * ::vx::quant::nvfp::ue8m0_to_f32_half(srow_u8(srow, base_b + 17 * b8));
  }

  static __device__ __forceinline__ void frag16(const uint32_t* srow, int base_b, int b8, int half16, int t4,
                                                int fp4_mode, uint32_t& f_lo, uint32_t& f_hi) {
    e2m1_nib_frag16(srow, base_b + 17 * b8 + 1, half16, t4, fp4_mode, f_lo, f_hi);
  }
};

// NVFP4: 8 x 18-byte blocks = 144 bytes per 256 columns (2B dual E4M3 scales + 16B E2M1).
template <>
struct Fmt16816<T_NVFP4> {
  static constexpr int QK = 256, BLOCK = 144, WORDS = 37, RS = 44;
  static constexpr bool HAS_MIN = false;
  using Io = WarpBlockIo<BLOCK, WORDS, RS>;

  static __device__ __forceinline__ float sub16_scale(const uint32_t* srow, int base_b, int j) {
    const int b8 = j >> 1, half16 = j & 1;
    return ::vx::quant::nvfp::e4m3_to_f32(srow_u8(srow, base_b + 18 * b8 + half16));
  }

  static __device__ __forceinline__ void frag16(const uint32_t* srow, int base_b, int j, int t4, int fp4_mode,
                                                uint32_t& f_lo, uint32_t& f_hi) {
    const int b8 = j >> 1, half16 = j & 1;
    e2m1_nib_frag16(srow, base_b + 18 * b8 + 2, half16, t4, fp4_mode, f_lo, f_hi);
  }
};

template <int F>
struct Ok16816 {
  static constexpr bool value =
      (F == T_Q6_K || F == T_Q5_K || F == T_Q4_K || F == T_Q8_0 || F == kFmtQ8_0_128 || F == T_IQ4_XS || F == T_IQ4_NL ||
       F == T_IQ3_S || F == T_IQ3_XXS || F == T_IQ2_S || F == T_Q3_K || F == T_Q2_K || F == T_BF16 || F == T_F16 ||
       F == T_MXFP4 || F == T_NVFP4);
};

template <int F>
struct Ok16816R16 {
  static constexpr bool value =
      (F == T_Q6_K || F == T_Q5_K || F == T_Q4_K || F == T_Q8_0 || F == kFmtQ8_0_128 || F == T_IQ4_XS || F == T_IQ4_NL ||
       F == T_IQ3_S || F == T_BF16 || F == T_F16 || F == T_MXFP4 || F == T_NVFP4);
};

template <int F>
struct Ok16816HiOnly {
  static constexpr bool value =
      (F == T_Q6_K || F == T_Q5_K || F == T_Q4_K || F == T_Q8_0 || F == kFmtQ8_0_128 || F == T_IQ4_XS);
};

// =================================================================================================
// Ampere v3 Native INT8 IMMA m16n8k32 (624 TOPS) 2-Limb Dense Q8_0 Kernel (QK=256 & QK=128):
//   - ZERO weight dequantization (0 tc2_code2, 0 XOR, 0 FP16 weight conversion)!
//   - 2-limb symmetric per-32-col INT8 activation quantization (~1.8e-5 rel-L2, 50x better than FP16 1-limb!).
//   - R<=4 packs 4 tokens x 2 limbs into 1 single m16n8k32; R=8 uses 2 MMAs; R=16 uses 4 MMAs.
//   - Controlled by VX_TC2_Q8_IMMA (default 1 when hi_only_enabled() && cc >= 80; 0 to force FP16 HMMA).
// =================================================================================================
inline bool q8_imma_enabled() {
  static const int env = [] {
    const char* e = std::getenv("VX_TC2_Q8_IMMA");
    return (e && *e) ? (std::atoi(e) != 0 ? 1 : 0) : 0;
  }();
  return env != 0 && device_cc() >= 80;
}

__device__ __forceinline__ int32_t tc2_pack_s8x4(int q0, int q1, int q2, int q3) {
  const uint32_t u = (static_cast<uint32_t>(q0) & 0xffu) |
                     ((static_cast<uint32_t>(q1) & 0xffu) << 8) |
                     ((static_cast<uint32_t>(q2) & 0xffu) << 16) |
                     ((static_cast<uint32_t>(q3) & 0xffu) << 24);
  return static_cast<int32_t>(u);
}

__device__ __forceinline__ void tc2_quant32_2limb_warp(
    float y, int lane, int32_t* q1_dst, int32_t* q2_dst, float& d1_out, float& d2_out) {
  float am1 = fabsf(y);
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) am1 = fmaxf(am1, __shfl_xor_sync(0xffffffffu, am1, o));
  const bool ok1 = (am1 > 0.f && isfinite(am1));
  const float d1 = ok1 ? (am1 * (1.f / 127.f)) : 0.f;
  const float id1 = ok1 ? (127.f / am1) : 0.f;
  const int q1 = max(-127, min(127, __float2int_rn(y * id1)));
  const float res = y - static_cast<float>(q1) * d1;
  float am2 = fabsf(res);
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) am2 = fmaxf(am2, __shfl_xor_sync(0xffffffffu, am2, o));
  const bool ok2 = (am2 > 0.f && isfinite(am2));
  const float d2 = ok2 ? (am2 * (1.f / 127.f)) : 0.f;
  const float id2 = ok2 ? (127.f / am2) : 0.f;
  const int q2 = max(-127, min(127, __float2int_rn(res * id2)));
  const int q1_1 = __shfl_down_sync(0xffffffffu, q1, 1);
  const int q1_2 = __shfl_down_sync(0xffffffffu, q1, 2);
  const int q1_3 = __shfl_down_sync(0xffffffffu, q1, 3);
  const int q2_1 = __shfl_down_sync(0xffffffffu, q2, 1);
  const int q2_2 = __shfl_down_sync(0xffffffffu, q2, 2);
  const int q2_3 = __shfl_down_sync(0xffffffffu, q2, 3);
  if ((lane & 3) == 0) {
    q1_dst[lane >> 2] = tc2_pack_s8x4(q1, q1_1, q1_2, q1_3);
    q2_dst[lane >> 2] = tc2_pack_s8x4(q2, q2_1, q2_2, q2_3);
  }
  d1_out = d1;
  d2_out = d2;
}

template <int F, int R_CAP, class EP>
__global__ void __launch_bounds__(kThreads, (R_CAP <= 8) ? 4 : 3)
    tc2_q8_imma16832_kernel(const GemvArgs a, const EP ep, int S, int slot) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  static_assert(F == T_Q8_0 || F == kFmtQ8_0_128, "tc2_q8_imma16832_kernel is for Q8_0 / Q8_0_128 only");
  static_assert(R_CAP == 4 || R_CAP == 8 || R_CAP == 16, "R_CAP must be 4, 8, or 16");
  using D = Fmt16816<F>;
  using Io = typename D::Io;
  constexpr int kNB = D::QK / 32;
  constexpr int kQStride = (D::QK == 256) ? 68 : 36;  // %32 == 4 -> 0 SMEM bank conflicts across g_id=0..7!
  constexpr int NP = (R_CAP == 4) ? 1 : (R_CAP / 8);

  extern __shared__ __align__(16) uint8_t tc2_sm[];
  __shared__ int32_t sm_q1[R_CAP][kQStride];
  __shared__ int32_t sm_q2[R_CAP][kQStride];
  __shared__ float sm_d1[R_CAP][kNB];
  __shared__ float sm_d2[R_CAP][kNB];
  __shared__ int tc2_last;

  const int nb = a.ncols / D::QK;
  const int ntiles = (a.total_rows + kRows - 1) / kRows;
  const int s = static_cast<int>(blockIdx.x) % S;
  const int tb = static_cast<int>(blockIdx.x) / S;
  const int tstep = static_cast<int>(gridDim.x) / S;
  const int sb0 = (s * nb) / S, sb1 = ((s + 1) * nb) / S, nsb = sb1 - sb0;
  const int nt_b = tb < ntiles ? (ntiles - 1 - tb) / tstep + 1 : 0;
  const int ni = nt_b * nsb;
  if (ni <= 0 || nsb <= 0) return;

  const int lane = static_cast<int>(threadIdx.x) & 31;
  const int warp = static_cast<int>(threadIdx.x) >> 5;
  const int group_id = lane >> 2, t4 = lane & 3;
  const int n = active_rows(a.hdr, a.rows, R_CAP);
  if (n <= 0) return;

  if (n < R_CAP) {
    for (int i = static_cast<int>(threadIdx.x); i < (R_CAP - n) * kNB; i += kThreads) {
      const int t = n + i / kNB;
      const int b = i % kNB;
      sm_d1[t][b] = 0.f;
      sm_d2[t][b] = 0.f;
    }
  }

  uint32_t* wsm_warp = reinterpret_cast<uint32_t*>(tc2_sm) + warp * 16 * D::RS;
  struct Grp {
    const uint8_t* p;
    int64_t rb;
  };
  auto grp = [&](int tile) -> Grp {
    const int r0 = min(tile * kRows + warp * 16, a.total_rows - 16);
    int sg = 0, lo = 0;
    seg_of(a, r0, sg, lo);
    return Grp{a.seg[sg].w + static_cast<int64_t>(lo) * a.seg[sg].row_bytes + static_cast<int64_t>(sb0) * D::BLOCK,
               a.seg[sg].row_bytes};
  };

  int lt = tb, lsb = 0;
  Grp lg = grp(lt);
  uint32_t raw[Io::NL];
  auto load_next = [&]() {
    Io::load(lg.p, lg.rb, lsb, lane, raw);
    if (++lsb == nsb) {
      lsb = 0;
      lt += tstep;
      if (lt < ntiles) lg = grp(lt);
    }
  };
  load_next();

  const float* xs0 = a.x + static_cast<int64_t>(sb0) * D::QK;
  float* ws = tc2v3::g_tc2_ws[slot];
  float acc[NP][4];
  int ct = tb, csb = 0;
  Grp cg = grp(ct);

#pragma unroll 1
  for (int it = 0; it < ni; ++it) {
    if (it > 0) __syncthreads();
    Io::store(wsm_warp, lane, raw);
    if (it == 0 || nsb > 1) {
      const float* xb = xs0 + static_cast<int64_t>(csb) * D::QK;
      for (int bt = warp; bt < n * kNB; bt += kWarps) {
        const int t = bt / kNB;
        const int b = bt - t * kNB;
        const float y = __ldg(xb + static_cast<int64_t>(t) * a.ldx + b * 32 + lane);
        float d1 = 0.f, d2 = 0.f;
        tc2_quant32_2limb_warp(y, lane, &sm_q1[t][b * 8], &sm_q2[t][b * 8], d1, d2);
        if (lane == 0) {
          sm_d1[t][b] = d1;
          sm_d2[t][b] = d2;
        }
      }
    }
    __syncthreads();
    if (it + 1 < ni) load_next();

    if (csb == 0) {
#pragma unroll
      for (int p = 0; p < NP; ++p)
#pragma unroll
        for (int i = 0; i < 4; ++i) acc[p][i] = 0.f;
    }

    const uint32_t* srow0 = wsm_warp + group_id * D::RS;
    const uint32_t* srow1 = wsm_warp + (group_id + 8) * D::RS;
    const int base_b0 =
        static_cast<int>(reinterpret_cast<uintptr_t>(cg.p + group_id * cg.rb + static_cast<int64_t>(csb) * D::BLOCK) & 3u);
    const int base_b1 = static_cast<int>(
        reinterpret_cast<uintptr_t>(cg.p + (group_id + 8) * cg.rb + static_cast<int64_t>(csb) * D::BLOCK) & 3u);

#pragma unroll
    for (int b = 0; b < kNB; ++b) {
      const int off0 = base_b0 + 34 * b;
      const int off1 = base_b1 + 34 * b;
      const float d0 = f16f(srow_u16(srow0, off0));
      const float d1 = f16f(srow_u16(srow1, off1));
      const int32_t a0 = static_cast<int32_t>(srow_u32(srow0, off0 + 2 + 4 * t4));
      const int32_t a2 = static_cast<int32_t>(srow_u32(srow0, off0 + 18 + 4 * t4));
      const int32_t a1 = static_cast<int32_t>(srow_u32(srow1, off1 + 2 + 4 * t4));
      const int32_t a3 = static_cast<int32_t>(srow_u32(srow1, off1 + 18 + 4 * t4));
      const int qoff = b * 8 + t4;

      if constexpr (R_CAP == 4) {
        const int tok_b = group_id & 3;
        const int32_t b0 = (group_id < 4) ? sm_q1[tok_b][qoff] : sm_q2[tok_b][qoff];
        const int32_t b1 = (group_id < 4) ? sm_q1[tok_b][qoff + 4] : sm_q2[tok_b][qoff + 4];
        int32_t c0 = 0, c1 = 0, c2 = 0, c3 = 0;
        ::vx::gpu::mma_m16n8k32_s32_s8(c0, c1, c2, c3, a0, a1, a2, a3, b0, b1);
        const int tc0 = 2 * (t4 & 1);
        const float dx0 = (t4 < 2) ? sm_d1[tc0][b] : sm_d2[tc0][b];
        const float dx1 = (t4 < 2) ? sm_d1[tc0 + 1][b] : sm_d2[tc0 + 1][b];
        acc[0][0] = fmaf(static_cast<float>(c0), d0 * dx0, acc[0][0]);
        acc[0][1] = fmaf(static_cast<float>(c1), d0 * dx1, acc[0][1]);
        acc[0][2] = fmaf(static_cast<float>(c2), d1 * dx0, acc[0][2]);
        acc[0][3] = fmaf(static_cast<float>(c3), d1 * dx1, acc[0][3]);
      } else {
#pragma unroll
        for (int p = 0; p < NP; ++p) {
          const int tb_idx = p * 8 + group_id;
          int32_t h0 = 0, h1 = 0, h2 = 0, h3 = 0;
          int32_t l0 = 0, l1 = 0, l2 = 0, l3 = 0;
          ::vx::gpu::mma_m16n8k32_s32_s8(h0, h1, h2, h3, a0, a1, a2, a3, sm_q1[tb_idx][qoff], sm_q1[tb_idx][qoff + 4]);
          ::vx::gpu::mma_m16n8k32_s32_s8(l0, l1, l2, l3, a0, a1, a2, a3, sm_q2[tb_idx][qoff], sm_q2[tb_idx][qoff + 4]);
          const int tc0 = p * 8 + 2 * t4;
          const float d1_0 = sm_d1[tc0][b], d2_0 = sm_d2[tc0][b];
          const float d1_1 = sm_d1[tc0 + 1][b], d2_1 = sm_d2[tc0 + 1][b];
          acc[p][0] = fmaf(d0, fmaf(static_cast<float>(h0), d1_0, static_cast<float>(l0) * d2_0), acc[p][0]);
          acc[p][1] = fmaf(d0, fmaf(static_cast<float>(h1), d1_1, static_cast<float>(l1) * d2_1), acc[p][1]);
          acc[p][2] = fmaf(d1, fmaf(static_cast<float>(h2), d1_0, static_cast<float>(l2) * d2_0), acc[p][2]);
          acc[p][3] = fmaf(d1, fmaf(static_cast<float>(h3), d1_1, static_cast<float>(l3) * d2_1), acc[p][3]);
        }
      }
    }

    if (++csb < nsb) continue;

    if constexpr (R_CAP == 4) {
#pragma unroll
      for (int i = 0; i < 4; ++i) acc[0][i] += __shfl_xor_sync(0xffffffffu, acc[0][i], 2);
    }

    const int row0 = ct * kRows + warp * 16;
    if (R_CAP != 4 || t4 < 2) {
#pragma unroll
      for (int p = 0; p < NP; ++p) {
#pragma unroll
        for (int i = 0; i < 4; ++i) {
          const int r = row0 + group_id + ((i >= 2) ? 8 : 0);
          const int tok = (R_CAP == 4 ? 0 : (8 * p)) + 2 * t4 + (i & 1);
          if (r < a.total_rows && tok < n) {
            const float v = acc[p][i];
            if (S == 1) {
              int sg = 0, lo = 0;
              seg_of(a, r, sg, lo);
              ep.store(a, sg, lo, tok, v);
            } else {
              ws[(static_cast<int64_t>(s) * R_CAP + tok) * a.total_rows + r] = v;
            }
          }
        }
      }
    }

    if (S > 1) {
      __syncthreads();
      if (threadIdx.x == 0) {
        __threadfence();
        tc2_last = atomicAdd(&tc2v3::g_tc2_cnt[slot][ct], 1u) == static_cast<unsigned>(S - 1);
      }
      __syncthreads();
      if (tc2_last) {
        __threadfence();
        for (int e = static_cast<int>(threadIdx.x); e < kRows * R_CAP; e += kThreads) {
          const int tok = e / kRows, r = ct * kRows + e % kRows;
          if (r >= a.total_rows || tok >= n) continue;
          float v = 0.f;
          for (int k = 0; k < S; ++k) v += __ldcg(ws + (static_cast<int64_t>(k) * R_CAP + tok) * a.total_rows + r);
          int sg = 0, lo = 0;
          seg_of(a, r, sg, lo);
          ep.store(a, sg, lo, tok, v);
        }
        if (threadIdx.x == 0) tc2v3::g_tc2_cnt[slot][ct] = 0u;
      }
    }

    csb = 0;
    ct += tstep;
    if (ct < ntiles) cg = grp(ct);
  }
#else
  (void)a; (void)ep; (void)S; (void)slot;
  __trap();
#endif
}

template <int F>
inline constexpr size_t q8_imma_smem_bytes() {
  return static_cast<size_t>(kWarps) * 16 * Fmt16816<F>::RS * sizeof(uint32_t);
}

inline bool compiled_q8_imma_sm80() {
  int dev = 0;
  if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) {
    (void)cudaGetLastError();
    return false;
  }
  static std::atomic<int> s_ok[64] = {};
  const int cached = s_ok[dev].load(std::memory_order_relaxed);
  if (cached != 0) return cached > 0;
  cudaFuncAttributes fa{};
  if (cudaFuncGetAttributes(&fa, tc2_q8_imma16832_kernel<T_Q8_0, 8, EpStore>) != cudaSuccess) {
    (void)cudaGetLastError();
    s_ok[dev].store(-1, std::memory_order_relaxed);
    return false;
  }
  const bool ok = fa.binaryVersion >= 80 && fa.ptxVersion >= 80;
  s_ok[dev].store(ok ? 1 : -1, std::memory_order_relaxed);
  return ok;
}

template <int F, int R_CAP, class EP>
inline int prepare_q8_imma(size_t smem) {
  static std::mutex mu;
  static std::vector<std::pair<int, int>> recs;
  int dev = 0;
  VX_CK(cudaGetDevice(&dev));
  std::lock_guard<std::mutex> g(mu);
  for (const auto& e : recs) {
    if (e.first == dev) return e.second;
  }
  int bps = 0;
  VX_CK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&bps, tc2_q8_imma16832_kernel<F, R_CAP, EP>, kThreads, smem));
  bps = std::max(bps, 1);
  recs.push_back({dev, bps});
  return bps;
}

inline constexpr int kPrepXSlots = 6;
inline constexpr int kPrepXMaxR = 16;
inline constexpr int kPrepXMaxK = 4096;
static __device__ __half g_tc2_xf16[kPrepXSlots][kPrepXMaxR * kPrepXMaxK];
static __device__ float g_tc2_xscl[kPrepXSlots][kPrepXMaxR];

// Pre-convert [n, ncols] FP32 activations once into L2-resident scaled FP16 for wide persistent GEMVs (e.g. lm_head),
// eliminating 3,880x redundant FP32->FP16 conversions + per-CTA full-K amax scans while keeping 0 extra SMEM.
__global__ void __launch_bounds__(256) tc2_prep_xf16_kernel(
    const WindowHeader* hdr, int rows, const float* __restrict__ x, int ldx, int ncols, int slot) {
  const int n = active_rows(hdr, rows, kPrepXMaxR);
  const int t = static_cast<int>(blockIdx.x);
  if (t >= n) return;
  const float* xr = x + static_cast<int64_t>(t) * ldx;
  const int n4 = ncols >> 2;
  float am = 0.f;
  for (int k4 = static_cast<int>(threadIdx.x); k4 < n4; k4 += 256) {
    const float4 v = __ldg(reinterpret_cast<const float4*>(xr) + k4);
    am = fmaxf(am, fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w))));
  }
  am = warp_max_pos_f32(am);
  __shared__ float s_am[8];
  const int lane = static_cast<int>(threadIdx.x) & 31;
  const int warp = static_cast<int>(threadIdx.x) >> 5;
  if (lane == 0) s_am[warp] = am;
  __syncthreads();
  __shared__ float s_inv;
  if (threadIdx.x == 0) {
    float m = 0.f;
#pragma unroll
    for (int w = 0; w < 8; ++w) m = fmaxf(m, s_am[w]);
    int e = 0;
    if (m > 0.f && isfinite(m)) frexpf(m, &e);
    e = max(min(e, 120), -110);
    g_tc2_xscl[slot][t] = ldexpf(1.f, e - 14);
    s_inv = ldexpf(1.f, 14 - e);
  }
  __syncthreads();
  const float inv = s_inv;
  __half* dst = g_tc2_xf16[slot] + static_cast<int64_t>(t) * ncols;
  for (int k4 = static_cast<int>(threadIdx.x); k4 < n4; k4 += 256) {
    const float4 v = __ldg(reinterpret_cast<const float4*>(xr) + k4);
    const __half2 h0 = __floats2half2_rn(v.x * inv, v.y * inv);
    const __half2 h1 = __floats2half2_rn(v.z * inv, v.w * inv);
    uint2 uh;
    uh.x = *reinterpret_cast<const uint32_t*>(&h0);
    uh.y = *reinterpret_cast<const uint32_t*>(&h1);
    *reinterpret_cast<uint2*>(dst + 4 * k4) = uh;
  }
}

template <int F, int NP, class EP, bool HI_ONLY = false, bool FUSED_AM = false>
__global__ void __launch_bounds__(kThreads, (NP >= 4) ? 2 : ((NP == 2) ? 3 : 4))
    tc2_16816_kernel(const GemvArgs a, const EP ep, int S, int slot, [[maybe_unused]] int fp4_mode = 1,
                     [[maybe_unused]] bool prepped_x = false, [[maybe_unused]] float* __restrict__ am_v = nullptr,
                     [[maybe_unused]] int32_t* __restrict__ am_i = nullptr) {
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 750
  using D = Fmt16816<F>;
  using Io = typename D::Io;
  constexpr int kToksPerP = HI_ONLY ? 8 : 4;
  constexpr int kRowCap = kToksPerP * NP;
  constexpr bool kFusedAm = FUSED_AM && std::is_same_v<EP, EpStore>;
  extern __shared__ __align__(16) uint8_t tc2_sm[];
  __shared__ float tc2_red[kWarps][kRowCap];
  __shared__ float tc2_scl[kRowCap], tc2_inv[kRowCap];
  __shared__ float xsum32[D::HAS_MIN ? kRowCap : 1][(F == T_Q2_K) ? 16 : 8];
  __shared__ float s_amv[kFusedAm ? kWarps : 1][kFusedAm ? kRowCap : 1];
  __shared__ int32_t s_ami[kFusedAm ? kWarps : 1][kFusedAm ? kRowCap : 1];
#if VX_ARCH_HAS_MMA_SM120_FP4
  __shared__ uint8_t sfb_sm[(F == T_MXFP4 || F == T_NVFP4) ? (8 * NP) : 1][16];
#endif
  __shared__ int tc2_last;

  const int nb = a.ncols / D::QK;
  const int ntiles = (a.total_rows + kRows - 1) / kRows;
  const int s = static_cast<int>(blockIdx.x) % S;
  const int tb = static_cast<int>(blockIdx.x) / S;
  const int tstep = static_cast<int>(gridDim.x) / S;
  const int sb0 = (s * nb) / S, sb1 = ((s + 1) * nb) / S, nsb = sb1 - sb0;
  const int nt_b = tb < ntiles ? (ntiles - 1 - tb) / tstep + 1 : 0;
  const int ni = nt_b * nsb;
  if (ni <= 0 || nsb <= 0) return;

  const int KR = nsb * D::QK;
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
  const int group_id = lane >> 2, t4 = lane & 3;
  const int n = active_rows(a.hdr, a.rows, kRowCap);
  if constexpr (kFusedAm) {
    if (am_v && lane < kRowCap) {
      s_amv[warp][lane] = -INFINITY;
      s_ami[warp][lane] = 0x7fffffff;
    }
  }

  uint32_t* wsm_warp = reinterpret_cast<uint32_t*>(tc2_sm) + warp * 16 * D::RS;
  __half* xsm = reinterpret_cast<__half*>(tc2_sm + static_cast<size_t>(kWarps) * 16 * D::RS * sizeof(uint32_t));

  struct Grp {
    const uint8_t* p;
    int64_t rb;
  };
  auto grp = [&](int tile) -> Grp {
    const int r0 = min(tile * kRows + warp * 16, a.total_rows - 16);
    int sg = 0, lo = 0;
    seg_of(a, r0, sg, lo);
    return Grp{a.seg[sg].w + static_cast<int64_t>(lo) * a.seg[sg].row_bytes + static_cast<int64_t>(sb0) * D::BLOCK,
               a.seg[sg].row_bytes};
  };

  int lt = tb, lsb = 0;
  Grp lg = grp(lt);
  uint32_t raw[Io::NL];
  auto load_next = [&]() {
    Io::load(lg.p, lg.rb, lsb, lane, raw);
    if (++lsb == nsb) {
      lsb = 0;
      lt += tstep;
      if (lt < ntiles) lg = grp(lt);
    }
  };
  load_next();

  // 1. Per-token power-of-two activation scale across the CTA's K-slice [sb0 * QK, sb1 * QK).
  const float* xs0 = a.x + static_cast<int64_t>(sb0) * D::QK;
  constexpr bool kNativeBf16Mma =
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
      (F == T_BF16);
#else
      false;
#endif
  if constexpr (kNativeBf16Mma) {
    if (threadIdx.x < kRowCap) {
      tc2_scl[threadIdx.x] = 1.f;
      tc2_inv[threadIdx.x] = 1.f;
    }
    __syncthreads();
  } else if (kFusedAm && HI_ONLY && !D::HAS_MIN && prepped_x) {
    if (threadIdx.x < kRowCap) {
      tc2_scl[threadIdx.x] = (static_cast<int>(threadIdx.x) < n) ? g_tc2_xscl[slot][threadIdx.x] : 0.f;
      tc2_inv[threadIdx.x] = 1.f;
    }
    __syncthreads();
  } else {
    float am[kRowCap];
#pragma unroll
    for (int t = 0; t < kRowCap; ++t) am[t] = 0.f;
    for (int k4 = threadIdx.x; k4 < KR / 4; k4 += kThreads) {
#pragma unroll
      for (int t = 0; t < kRowCap; ++t) {
        if (t < n) {
          const float4 v = __ldg(reinterpret_cast<const float4*>(xs0 + static_cast<int64_t>(t) * a.ldx) + k4);
          am[t] = fmaxf(am[t], fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w))));
        }
      }
    }
#pragma unroll
    for (int t = 0; t < kRowCap; ++t) {
      am[t] = warp_max_pos_f32(am[t]);
      if (lane == 0) tc2_red[warp][t] = am[t];
    }
    __syncthreads();
    if (threadIdx.x < kRowCap) {
      float m = 0.f;
#pragma unroll
      for (int w = 0; w < kWarps; ++w) m = fmaxf(m, tc2_red[w][threadIdx.x]);
      int e = 0;
      if (m > 0.f && isfinite(m)) frexpf(m, &e);
      e = max(min(e, 120), -110);
      int exp_sh = 14;
#if VX_ARCH_HAS_MMA_SM120_FP4
      if constexpr (F == T_MXFP4 || F == T_NVFP4) {
        if (fp4_mode == 2) exp_sh = 6;
      }
#endif
      tc2_scl[threadIdx.x] = ldexpf(1.f, e - exp_sh);
      tc2_inv[threadIdx.x] = ldexpf(1.f, exp_sh - e);
    }
    __syncthreads();
  }

  // 2. Main loop over (tile ct, QK-col superblock csb) items.
  float* ws = tc2v3::g_tc2_ws[slot];
  float acc[NP][4];
  float min_acc[NP][4];
  int ct = tb, csb = 0;
  Grp cg = grp(ct);
  const int k4_lane = threadIdx.x & 63;
  const int t_half = threadIdx.x >> 6;

#pragma unroll 1
  for (int it = 0; it < ni; ++it) {
    if (it > 0) __syncthreads();

    // Stage current item's 4 x 16-row weight superblocks into wsm_warp, and current csb's QK cols of x into xsm.
    Io::store(wsm_warp, lane, raw);
    if (it == 0 || nsb > 1) {
      const float* xb = xs0 + static_cast<int64_t>(csb) * D::QK;
      if constexpr (D::QK == 128) {
        const int k4_128 = threadIdx.x & 31;
        const int t_q = threadIdx.x >> 5;
        if constexpr (HI_ONLY) {
          if constexpr (kFusedAm && !D::HAS_MIN) {
            if (prepped_x) {
              const __half* xh_sb = g_tc2_xf16[slot] + static_cast<int64_t>(csb) * D::QK;
#pragma unroll
              for (int m = 0; m < 2 * NP; ++m) {
                const int t = 4 * m + t_q;
                uint2 uh = make_uint2(0u, 0u);
                if (t < n) uh = __ldg(reinterpret_cast<const uint2*>(xh_sb + static_cast<int64_t>(t) * a.ncols) + k4_128);
                *reinterpret_cast<uint2*>(xsm + t * kXStride + 4 * k4_128) = uh;
              }
            } else {
#pragma unroll
              for (int m = 0; m < 2 * NP; ++m) {
                const int t = 4 * m + t_q;
                float4 v = make_float4(0.f, 0.f, 0.f, 0.f);
                if (t < n) v = __ldg(reinterpret_cast<const float4*>(xb + static_cast<int64_t>(t) * a.ldx) + k4_128);
                const float inv = tc2_inv[t];
                const __half2 h0 = __floats2half2_rn(v.x * inv, v.y * inv);
                const __half2 h1 = __floats2half2_rn(v.z * inv, v.w * inv);
                uint2 uh;
                uh.x = *reinterpret_cast<const uint32_t*>(&h0);
                uh.y = *reinterpret_cast<const uint32_t*>(&h1);
                *reinterpret_cast<uint2*>(xsm + t * kXStride + 4 * k4_128) = uh;
              }
            }
          } else {
#pragma unroll
            for (int m = 0; m < 2 * NP; ++m) {
              const int t = 4 * m + t_q;
              float4 v = make_float4(0.f, 0.f, 0.f, 0.f);
              if (t < n) v = __ldg(reinterpret_cast<const float4*>(xb + static_cast<int64_t>(t) * a.ldx) + k4_128);
              const float inv = tc2_inv[t];
              const __half2 h0 = __floats2half2_rn(v.x * inv, v.y * inv);
              const __half2 h1 = __floats2half2_rn(v.z * inv, v.w * inv);
              uint2 uh;
              uh.x = *reinterpret_cast<const uint32_t*>(&h0);
              uh.y = *reinterpret_cast<const uint32_t*>(&h1);
              *reinterpret_cast<uint2*>(xsm + t * kXStride + 4 * k4_128) = uh;
            }
          }
        } else if constexpr (kNativeBf16Mma) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
#pragma unroll
          for (int m = 0; m < NP; ++m) {
            const int t = 4 * m + t_q;
            float4 v = make_float4(0.f, 0.f, 0.f, 0.f);
            if (t < n) v = __ldg(reinterpret_cast<const float4*>(xb + static_cast<int64_t>(t) * a.ldx) + k4_128);
            const __nv_bfloat162 h0 = __floats2bfloat162_rn(v.x, v.y), h1 = __floats2bfloat162_rn(v.z, v.w);
            const float2 f0 = __bfloat1622float2(h0), f1 = __bfloat1622float2(h1);
            const __nv_bfloat162 l0 = __floats2bfloat162_rn(v.x - f0.x, v.y - f0.y);
            const __nv_bfloat162 l1 = __floats2bfloat162_rn(v.z - f1.x, v.w - f1.y);
            const int p = t >> 2, c = t & 3;
            uint2 uh, ul;
            uh.x = *reinterpret_cast<const uint32_t*>(&h0);
            uh.y = *reinterpret_cast<const uint32_t*>(&h1);
            ul.x = *reinterpret_cast<const uint32_t*>(&l0);
            ul.y = *reinterpret_cast<const uint32_t*>(&l1);
            *reinterpret_cast<uint2*>(xsm + (8 * p + c) * kXStride + 4 * k4_128) = uh;
            *reinterpret_cast<uint2*>(xsm + (8 * p + 4 + c) * kXStride + 4 * k4_128) = ul;
          }
#endif
        } else {
#pragma unroll
          for (int m = 0; m < NP; ++m) {
            const int t = 4 * m + t_q;
            float4 v = make_float4(0.f, 0.f, 0.f, 0.f);
            if (t < n) v = __ldg(reinterpret_cast<const float4*>(xb + static_cast<int64_t>(t) * a.ldx) + k4_128);
            const float inv = tc2_inv[t];
            const float y0 = v.x * inv, y1 = v.y * inv, y2 = v.z * inv, y3 = v.w * inv;
            const __half2 h0 = __floats2half2_rn(y0, y1), h1 = __floats2half2_rn(y2, y3);
            const float2 f0 = __half22float2(h0), f1 = __half22float2(h1);
            const __half2 l0 = __floats2half2_rn(y0 - f0.x, y1 - f0.y), l1 = __floats2half2_rn(y2 - f1.x, y3 - f1.y);
            const int p = t >> 2, c = t & 3;
            uint2 uh, ul;
            uh.x = *reinterpret_cast<const uint32_t*>(&h0);
            uh.y = *reinterpret_cast<const uint32_t*>(&h1);
            ul.x = *reinterpret_cast<const uint32_t*>(&l0);
            ul.y = *reinterpret_cast<const uint32_t*>(&l1);
            *reinterpret_cast<uint2*>(xsm + (8 * p + c) * kXStride + 4 * k4_128) = uh;
            *reinterpret_cast<uint2*>(xsm + (8 * p + 4 + c) * kXStride + 4 * k4_128) = ul;
          }
        }
      } else {
#if VX_ARCH_HAS_MMA_SM120_FP4
        if ((F == T_MXFP4 || F == T_NVFP4) && fp4_mode == 2) {
          uint16_t* xsm_u16 = reinterpret_cast<uint16_t*>(xsm);
#pragma unroll
          for (int m = 0; m < 2 * NP; ++m) {
            const int t = 2 * m + t_half;
            float4 v = make_float4(0.f, 0.f, 0.f, 0.f);
            if (t < n) v = __ldg(reinterpret_cast<const float4*>(xb + static_cast<int64_t>(t) * a.ldx) + k4_lane);
            const float inv = tc2_inv[t];
            const float y0 = v.x * inv, y1 = v.y * inv, y2 = v.z * inv, y3 = v.w * inv;
            float am_hi = fmaxf(fmaxf(fabsf(y0), fabsf(y1)), fmaxf(fabsf(y2), fabsf(y3)));
            am_hi = fmaxf(am_hi, __shfl_xor_sync(0xffffffffu, am_hi, 1));
            am_hi = fmaxf(am_hi, __shfl_xor_sync(0xffffffffu, am_hi, 2));
            if constexpr (F == T_MXFP4) am_hi = fmaxf(am_hi, __shfl_xor_sync(0xffffffffu, am_hi, 4));
            const uint8_t shi_u8 = (F == T_MXFP4)
                                       ? ::vx::quant::nvfp::f32_to_ue8m0(am_hi)
                                       : static_cast<uint8_t>(::vx::quant::nvfp::f32_to_e4m3_rn_satfinite(am_hi * (1.f / 6.f)) & 0x7fu);
            const float shi = (F == T_MXFP4) ? ::vx::quant::nvfp::ue8m0_to_f32(shi_u8)
                                             : ::vx::quant::nvfp::e4m3_to_f32(shi_u8);
            const float inv_hi = (shi > 0.f) ? (1.f / shi) : 0.f;
            const uint8_t qh0 = ::vx::quant::nvfp::f32_to_e2m1_rn(y0 * inv_hi);
            const uint8_t qh1 = ::vx::quant::nvfp::f32_to_e2m1_rn(y1 * inv_hi);
            const uint8_t qh2 = ::vx::quant::nvfp::f32_to_e2m1_rn(y2 * inv_hi);
            const uint8_t qh3 = ::vx::quant::nvfp::f32_to_e2m1_rn(y3 * inv_hi);
            const float r0 = y0 - shi * ::vx::quant::nvfp::e2m1_to_f32(qh0);
            const float r1 = y1 - shi * ::vx::quant::nvfp::e2m1_to_f32(qh1);
            const float r2 = y2 - shi * ::vx::quant::nvfp::e2m1_to_f32(qh2);
            const float r3 = y3 - shi * ::vx::quant::nvfp::e2m1_to_f32(qh3);
            float am_lo = fmaxf(fmaxf(fabsf(r0), fabsf(r1)), fmaxf(fabsf(r2), fabsf(r3)));
            am_lo = fmaxf(am_lo, __shfl_xor_sync(0xffffffffu, am_lo, 1));
            am_lo = fmaxf(am_lo, __shfl_xor_sync(0xffffffffu, am_lo, 2));
            if constexpr (F == T_MXFP4) am_lo = fmaxf(am_lo, __shfl_xor_sync(0xffffffffu, am_lo, 4));
            const uint8_t slo_u8 = (F == T_MXFP4)
                                       ? ::vx::quant::nvfp::f32_to_ue8m0(am_lo)
                                       : static_cast<uint8_t>(::vx::quant::nvfp::f32_to_e4m3_rn_satfinite(am_lo * (1.f / 6.f)) & 0x7fu);
            const float slo = (F == T_MXFP4) ? ::vx::quant::nvfp::ue8m0_to_f32(slo_u8)
                                             : ::vx::quant::nvfp::e4m3_to_f32(slo_u8);
            const float inv_lo = (slo > 0.f) ? (1.f / slo) : 0.f;
            const uint8_t ql0 = ::vx::quant::nvfp::f32_to_e2m1_rn(r0 * inv_lo);
            const uint8_t ql1 = ::vx::quant::nvfp::f32_to_e2m1_rn(r1 * inv_lo);
            const uint8_t ql2 = ::vx::quant::nvfp::f32_to_e2m1_rn(r2 * inv_lo);
            const uint8_t ql3 = ::vx::quant::nvfp::f32_to_e2m1_rn(r3 * inv_lo);
            const int p = t >> 2, c = t & 3;
            xsm_u16[(8 * p + c) * 68 + k4_lane] =
                static_cast<uint16_t>(qh0 | (qh1 << 4) | (qh2 << 8) | (qh3 << 12));
            xsm_u16[(8 * p + 4 + c) * 68 + k4_lane] =
                static_cast<uint16_t>(ql0 | (ql1 << 4) | (ql2 << 8) | (ql3 << 12));
            if constexpr (F == T_MXFP4) {
              if ((lane & 7) == 0) {
                sfb_sm[8 * p + c][k4_lane >> 3] = shi_u8;
                sfb_sm[8 * p + 4 + c][k4_lane >> 3] = slo_u8;
              }
            } else {
              if ((lane & 3) == 0) {
                sfb_sm[8 * p + c][k4_lane >> 2] = shi_u8;
                sfb_sm[8 * p + 4 + c][k4_lane >> 2] = slo_u8;
              }
            }
          }
        } else
#endif
        {
          if constexpr (HI_ONLY) {
            if constexpr (kFusedAm && !D::HAS_MIN) {
              if (prepped_x) {
                const __half* xh_sb = g_tc2_xf16[slot] + static_cast<int64_t>(csb) * D::QK;
#pragma unroll
                for (int m = 0; m < 4 * NP; ++m) {
                  const int t = 2 * m + t_half;
                  uint2 uh = make_uint2(0u, 0u);
                  if (t < n) uh = __ldg(reinterpret_cast<const uint2*>(xh_sb + static_cast<int64_t>(t) * a.ncols) + k4_lane);
                  *reinterpret_cast<uint2*>(xsm + t * kXStride + 4 * k4_lane) = uh;
                }
              } else {
#pragma unroll
                for (int m = 0; m < 4 * NP; ++m) {
                  const int t = 2 * m + t_half;
                  float4 v = make_float4(0.f, 0.f, 0.f, 0.f);
                  if (t < n) v = __ldg(reinterpret_cast<const float4*>(xb + static_cast<int64_t>(t) * a.ldx) + k4_lane);
                  const float inv = tc2_inv[t];
                  const __half2 h0 = __floats2half2_rn(v.x * inv, v.y * inv);
                  const __half2 h1 = __floats2half2_rn(v.z * inv, v.w * inv);
                  uint2 uh;
                  uh.x = *reinterpret_cast<const uint32_t*>(&h0);
                  uh.y = *reinterpret_cast<const uint32_t*>(&h1);
                  *reinterpret_cast<uint2*>(xsm + t * kXStride + 4 * k4_lane) = uh;
                }
              }
            } else {
#pragma unroll
              for (int m = 0; m < 4 * NP; ++m) {
                const int t = 2 * m + t_half;
                float4 v = make_float4(0.f, 0.f, 0.f, 0.f);
                if (t < n) v = __ldg(reinterpret_cast<const float4*>(xb + static_cast<int64_t>(t) * a.ldx) + k4_lane);
                const float inv = tc2_inv[t];
                const __half2 h0 = __floats2half2_rn(v.x * inv, v.y * inv);
                const __half2 h1 = __floats2half2_rn(v.z * inv, v.w * inv);
                uint2 uh;
                uh.x = *reinterpret_cast<const uint32_t*>(&h0);
                uh.y = *reinterpret_cast<const uint32_t*>(&h1);
                *reinterpret_cast<uint2*>(xsm + t * kXStride + 4 * k4_lane) = uh;
                float s16 = (v.x + v.y) + (v.z + v.w);
                s16 += __shfl_xor_sync(0xffffffffu, s16, 1);
                s16 += __shfl_xor_sync(0xffffffffu, s16, 2);
                if constexpr (F == T_Q2_K) {
                  if ((lane & 3) == 0) xsum32[t][k4_lane >> 2] = s16;
                } else {
                  const float s32 = s16 + __shfl_xor_sync(0xffffffffu, s16, 4);
                  if ((lane & 7) == 0) xsum32[t][k4_lane >> 3] = s32;
                }
              }
            }
          } else {
#pragma unroll
            for (int m = 0; m < 2 * NP; ++m) {
              const int t = 2 * m + t_half;
              float4 v = make_float4(0.f, 0.f, 0.f, 0.f);
              if (t < n) v = __ldg(reinterpret_cast<const float4*>(xb + static_cast<int64_t>(t) * a.ldx) + k4_lane);
              const float inv = tc2_inv[t];
              const float y0 = v.x * inv, y1 = v.y * inv, y2 = v.z * inv, y3 = v.w * inv;
              const __half2 h0 = __floats2half2_rn(y0, y1), h1 = __floats2half2_rn(y2, y3);
              const float2 f0 = __half22float2(h0), f1 = __half22float2(h1);
              const __half2 l0 = __floats2half2_rn(y0 - f0.x, y1 - f0.y), l1 = __floats2half2_rn(y2 - f1.x, y3 - f1.y);
              const int p = t >> 2, c = t & 3;
              uint2 uh, ul;
              uh.x = *reinterpret_cast<const uint32_t*>(&h0);
              uh.y = *reinterpret_cast<const uint32_t*>(&h1);
              ul.x = *reinterpret_cast<const uint32_t*>(&l0);
              ul.y = *reinterpret_cast<const uint32_t*>(&l1);
              *reinterpret_cast<uint2*>(xsm + (8 * p + c) * kXStride + 4 * k4_lane) = uh;
              *reinterpret_cast<uint2*>(xsm + (8 * p + 4 + c) * kXStride + 4 * k4_lane) = ul;
              if constexpr (D::HAS_MIN) {
                float s16 = (v.x + v.y) + (v.z + v.w);
                s16 += __shfl_xor_sync(0xffffffffu, s16, 1);
                s16 += __shfl_xor_sync(0xffffffffu, s16, 2);
                if constexpr (F == T_Q2_K) {
                  if ((lane & 3) == 0) xsum32[t][k4_lane >> 2] = s16;
                } else {
                  const float s32 = s16 + __shfl_xor_sync(0xffffffffu, s16, 4);
                  if ((lane & 7) == 0) xsum32[t][k4_lane >> 3] = s32;
                }
              }
            }
          }
        }
      }
    }
    __syncthreads();

    if (it + 1 < ni) load_next();

    if (csb == 0) {
#pragma unroll
      for (int p = 0; p < NP; ++p) {
#pragma unroll
        for (int i = 0; i < 4; ++i) {
          acc[p][i] = 0.f;
          min_acc[p][i] = 0.f;
        }
      }
    }

    const uint32_t* srow0 = wsm_warp + group_id * D::RS;
    const uint32_t* srow1 = wsm_warp + (group_id + 8) * D::RS;
    const int base_b0 =
        static_cast<int>(reinterpret_cast<uintptr_t>(cg.p + group_id * cg.rb + static_cast<int64_t>(csb) * D::BLOCK) & 3u);
    const int base_b1 = static_cast<int>(
        reinterpret_cast<uintptr_t>(cg.p + (group_id + 8) * cg.rb + static_cast<int64_t>(csb) * D::BLOCK) & 3u);

    auto load_b = [&](int p, int j16, uint32_t& b0, uint32_t& b1) {
      const __half* xp = xsm + (8 * p + group_id) * kXStride + 16 * j16 + 2 * t4;
      b0 = *reinterpret_cast<const uint32_t*>(xp);
      b1 = *reinterpret_cast<const uint32_t*>(xp + 8);
    };

    if constexpr (F == T_Q6_K || F == T_Q3_K) {
      const typename D::RowHdr h0 = D::read_hdr(srow0, base_b0);
      const typename D::RowHdr h1 = D::read_hdr(srow1, base_b1);
      const uint32_t sel0 = ((base_b0 + 2 * t4) & 2) ? 0x4342u : 0x4140u;
      const uint32_t sel1 = ((base_b1 + 2 * t4) & 2) ? 0x4342u : 0x4140u;
#pragma unroll 4
      for (int j = 0; j < 16; ++j) {
        uint32_t a0, a1, a2, a3;
        D::frag16(srow0, base_b0, j, t4, sel0, a0, a2);
        D::frag16(srow1, base_b1, j, t4, sel1, a1, a3);
        const float s0 = D::sub16_scale(h0, j);
        const float s1 = D::sub16_scale(h1, j);
#pragma unroll
        for (int p = 0; p < NP; ++p) {
          uint32_t b0, b1;
          load_b(p, j, b0, b1);
          float u0 = 0.f, u1 = 0.f, u2 = 0.f, u3 = 0.f;
          ::vx::gpu::mma_m16n8k16_f32_f16(u0, u1, u2, u3, a0, a1, a2, a3, b0, b1);
          acc[p][0] = fmaf(s0, u0, acc[p][0]);
          acc[p][1] = fmaf(s0, u1, acc[p][1]);
          acc[p][2] = fmaf(s1, u2, acc[p][2]);
          acc[p][3] = fmaf(s1, u3, acc[p][3]);
        }
      }
    } else if constexpr (F == T_IQ2_S) {
      const typename D::RowHdr h0 = D::read_hdr(srow0, base_b0);
      const typename D::RowHdr h1 = D::read_hdr(srow1, base_b1);
#pragma unroll 4
      for (int j = 0; j < 16; ++j) {
        uint32_t a0, a1, a2, a3;
        D::frag16(srow0, base_b0, h0, j, t4, a0, a2);
        D::frag16(srow1, base_b1, h1, j, t4, a1, a3);
        const float s0 = D::sub16_scale(h0, j);
        const float s1 = D::sub16_scale(h1, j);
#pragma unroll
        for (int p = 0; p < NP; ++p) {
          uint32_t b0, b1;
          load_b(p, j, b0, b1);
          float u0 = 0.f, u1 = 0.f, u2 = 0.f, u3 = 0.f;
          ::vx::gpu::mma_m16n8k16_f32_f16(u0, u1, u2, u3, a0, a1, a2, a3, b0, b1);
          acc[p][0] = fmaf(s0, u0, acc[p][0]);
          acc[p][1] = fmaf(s0, u1, acc[p][1]);
          acc[p][2] = fmaf(s1, u2, acc[p][2]);
          acc[p][3] = fmaf(s1, u3, acc[p][3]);
        }
      }
    } else if constexpr (F == T_Q2_K) {
      const typename D::RowHdr h0 = D::read_hdr(srow0, base_b0);
      const typename D::RowHdr h1 = D::read_hdr(srow1, base_b1);
      const uint32_t sel0 = ((base_b0 + 2 * t4) & 2) ? 0x4342u : 0x4140u;
      const uint32_t sel1 = ((base_b1 + 2 * t4) & 2) ? 0x4342u : 0x4140u;
      const int t_pair = HI_ONLY ? (2 * t4) : (2 * (t4 & 1));
#pragma unroll 4
      for (int is = 0; is < 16; ++is) {
        uint32_t a0, a1, a2, a3;
        D::frag16(srow0, base_b0, is, t4, sel0, a0, a2);
        D::frag16(srow1, base_b1, is, t4, sel1, a1, a3);
        float s0, m0, s1, m1;
        D::sub16_scale_min(h0, is, s0, m0);
        D::sub16_scale_min(h1, is, s1, m1);
#pragma unroll
        for (int p = 0; p < NP; ++p) {
          uint32_t b0, b1;
          load_b(p, is, b0, b1);
          float u0 = 0.f, u1 = 0.f, u2 = 0.f, u3 = 0.f;
          ::vx::gpu::mma_m16n8k16_f32_f16(u0, u1, u2, u3, a0, a1, a2, a3, b0, b1);
          acc[p][0] = fmaf(s0, u0, acc[p][0]);
          acc[p][1] = fmaf(s0, u1, acc[p][1]);
          acc[p][2] = fmaf(s1, u2, acc[p][2]);
          acc[p][3] = fmaf(s1, u3, acc[p][3]);
          const float xs_a = xsum32[kToksPerP * p + t_pair][is];
          const float xs_b = xsum32[kToksPerP * p + t_pair + 1][is];
          min_acc[p][0] = fmaf(m0, xs_a, min_acc[p][0]);
          min_acc[p][1] = fmaf(m0, xs_b, min_acc[p][1]);
          min_acc[p][2] = fmaf(m1, xs_a, min_acc[p][2]);
          min_acc[p][3] = fmaf(m1, xs_b, min_acc[p][3]);
        }
      }
    } else if constexpr (F == T_Q8_0 || F == kFmtQ8_0_128 || F == T_IQ4_NL) {
      constexpr int NB32 = D::QK / 32;
#pragma unroll 2
      for (int b8 = 0; b8 < NB32; ++b8) {
        float u[NP][4];
#pragma unroll
        for (int p = 0; p < NP; ++p)
#pragma unroll
          for (int i = 0; i < 4; ++i) u[p][i] = 0.f;
#pragma unroll
        for (int half16 = 0; half16 < 2; ++half16) {
          uint32_t a0, a1, a2, a3;
          D::frag16(srow0, base_b0, b8, half16, t4, a0, a2);
          D::frag16(srow1, base_b1, b8, half16, t4, a1, a3);
#pragma unroll
          for (int p = 0; p < NP; ++p) {
            uint32_t b0, b1;
            load_b(p, 2 * b8 + half16, b0, b1);
            ::vx::gpu::mma_m16n8k16_f32_f16(u[p][0], u[p][1], u[p][2], u[p][3], a0, a1, a2, a3, b0, b1);
          }
        }
        const float s0 = D::sub32_scale(srow0, base_b0, b8);
        const float s1 = D::sub32_scale(srow1, base_b1, b8);
#pragma unroll
        for (int p = 0; p < NP; ++p) {
          acc[p][0] = fmaf(s0, u[p][0], acc[p][0]);
          acc[p][1] = fmaf(s0, u[p][1], acc[p][1]);
          acc[p][2] = fmaf(s1, u[p][2], acc[p][2]);
          acc[p][3] = fmaf(s1, u[p][3], acc[p][3]);
        }
      }
    } else if constexpr (F == T_IQ4_XS) {
      const typename D::RowHdr h0 = D::read_hdr(srow0, base_b0);
      const typename D::RowHdr h1 = D::read_hdr(srow1, base_b1);
#pragma unroll 2
      for (int ib = 0; ib < 8; ++ib) {
        float u[NP][4];
#pragma unroll
        for (int p = 0; p < NP; ++p)
#pragma unroll
          for (int i = 0; i < 4; ++i) u[p][i] = 0.f;
#pragma unroll
        for (int half16 = 0; half16 < 2; ++half16) {
          uint32_t a0, a1, a2, a3;
          D::frag16(srow0, base_b0, ib, half16, t4, a0, a2);
          D::frag16(srow1, base_b1, ib, half16, t4, a1, a3);
#pragma unroll
          for (int p = 0; p < NP; ++p) {
            uint32_t b0, b1;
            load_b(p, 2 * ib + half16, b0, b1);
            ::vx::gpu::mma_m16n8k16_f32_f16(u[p][0], u[p][1], u[p][2], u[p][3], a0, a1, a2, a3, b0, b1);
          }
        }
        const float s0 = D::sub32_scale(h0, ib);
        const float s1 = D::sub32_scale(h1, ib);
#pragma unroll
        for (int p = 0; p < NP; ++p) {
          acc[p][0] = fmaf(s0, u[p][0], acc[p][0]);
          acc[p][1] = fmaf(s0, u[p][1], acc[p][1]);
          acc[p][2] = fmaf(s1, u[p][2], acc[p][2]);
          acc[p][3] = fmaf(s1, u[p][3], acc[p][3]);
        }
      }
    } else if constexpr (F == T_IQ3_S) {
      const typename D::RowHdr h0 = D::read_hdr(srow0, base_b0);
      const typename D::RowHdr h1 = D::read_hdr(srow1, base_b1);
#pragma unroll 2
      for (int g = 0; g < 8; ++g) {
        float u[NP][4];
#pragma unroll
        for (int p = 0; p < NP; ++p)
#pragma unroll
          for (int i = 0; i < 4; ++i) u[p][i] = 0.f;
#pragma unroll
        for (int half16 = 0; half16 < 2; ++half16) {
          uint32_t a0, a1, a2, a3;
          D::frag16(srow0, base_b0, h0, g, half16, t4, a0, a2);
          D::frag16(srow1, base_b1, h1, g, half16, t4, a1, a3);
#pragma unroll
          for (int p = 0; p < NP; ++p) {
            uint32_t b0, b1;
            load_b(p, 2 * g + half16, b0, b1);
            ::vx::gpu::mma_m16n8k16_f32_f16(u[p][0], u[p][1], u[p][2], u[p][3], a0, a1, a2, a3, b0, b1);
          }
        }
        const float s0 = D::sub32_scale(h0, g);
        const float s1 = D::sub32_scale(h1, g);
#pragma unroll
        for (int p = 0; p < NP; ++p) {
          acc[p][0] = fmaf(s0, u[p][0], acc[p][0]);
          acc[p][1] = fmaf(s0, u[p][1], acc[p][1]);
          acc[p][2] = fmaf(s1, u[p][2], acc[p][2]);
          acc[p][3] = fmaf(s1, u[p][3], acc[p][3]);
        }
      }
    } else if constexpr (F == T_IQ3_XXS) {
      const float d0 = f16f(srow_u16(srow0, base_b0));
      const float d1 = f16f(srow_u16(srow1, base_b1));
#pragma unroll 2
      for (int ib = 0; ib < 8; ++ib) {
        float u[NP][4];
#pragma unroll
        for (int p = 0; p < NP; ++p)
#pragma unroll
          for (int i = 0; i < 4; ++i) u[p][i] = 0.f;
        float s0 = 0.f, s1 = 0.f;
#pragma unroll
        for (int half16 = 0; half16 < 2; ++half16) {
          uint32_t a0, a1, a2, a3;
          D::frag16_and_scale(srow0, base_b0, d0, ib, half16, t4, s0, a0, a2);
          D::frag16_and_scale(srow1, base_b1, d1, ib, half16, t4, s1, a1, a3);
#pragma unroll
          for (int p = 0; p < NP; ++p) {
            uint32_t b0, b1;
            load_b(p, 2 * ib + half16, b0, b1);
            ::vx::gpu::mma_m16n8k16_f32_f16(u[p][0], u[p][1], u[p][2], u[p][3], a0, a1, a2, a3, b0, b1);
          }
        }
#pragma unroll
        for (int p = 0; p < NP; ++p) {
          acc[p][0] = fmaf(s0, u[p][0], acc[p][0]);
          acc[p][1] = fmaf(s0, u[p][1], acc[p][1]);
          acc[p][2] = fmaf(s1, u[p][2], acc[p][2]);
          acc[p][3] = fmaf(s1, u[p][3], acc[p][3]);
        }
      }
    } else if constexpr (F == T_F16) {
      const bool aligned16 =
          ((reinterpret_cast<uintptr_t>(cg.p) | static_cast<uintptr_t>(cg.rb)) & 3u) == 0u;
      const int m_row = lane & 15;
      const int m_col_b = (lane & 16) ? 16 : 0;
#pragma unroll 4
      for (int j = 0; j < 8; ++j) {
        uint32_t a_frag[4];
        if (aligned16) {
          ::vx::gpu::ldmatrix_m8n8_x4_b16(
              a_frag, reinterpret_cast<const uint8_t*>(wsm_warp + m_row * D::RS) + 32 * j + m_col_b);
        } else {
          a_frag[0] = srow_u32(srow0, base_b0 + 32 * j + 4 * t4);
          a_frag[2] = srow_u32(srow0, base_b0 + 32 * j + 16 + 4 * t4);
          a_frag[1] = srow_u32(srow1, base_b1 + 32 * j + 4 * t4);
          a_frag[3] = srow_u32(srow1, base_b1 + 32 * j + 16 + 4 * t4);
        }
#pragma unroll
        for (int p = 0; p < NP; ++p) {
          uint32_t b0, b1;
          load_b(p, j, b0, b1);
          ::vx::gpu::mma_m16n8k16_f32_f16(acc[p][0], acc[p][1], acc[p][2], acc[p][3],
                                          a_frag[0], a_frag[1], a_frag[2], a_frag[3], b0, b1);
        }
      }
    } else if constexpr (F == T_BF16) {
      const bool aligned16 =
          ((reinterpret_cast<uintptr_t>(cg.p) | static_cast<uintptr_t>(cg.rb)) & 3u) == 0u;
      const int m_row = lane & 15;
      const int m_col_b = (lane & 16) ? 16 : 0;
#pragma unroll 4
      for (int j = 0; j < 8; ++j) {
        uint32_t r_bf[4];
        if (aligned16) {
          ::vx::gpu::ldmatrix_m8n8_x4_b16(
              r_bf, reinterpret_cast<const uint8_t*>(wsm_warp + m_row * D::RS) + 32 * j + m_col_b);
        } else {
          r_bf[0] = srow_u32(srow0, base_b0 + 32 * j + 4 * t4);
          r_bf[2] = srow_u32(srow0, base_b0 + 32 * j + 16 + 4 * t4);
          r_bf[1] = srow_u32(srow1, base_b1 + 32 * j + 4 * t4);
          r_bf[3] = srow_u32(srow1, base_b1 + 32 * j + 16 + 4 * t4);
        }
        if constexpr (kNativeBf16Mma) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
#pragma unroll
          for (int p = 0; p < NP; ++p) {
            uint32_t b0, b1;
            load_b(p, j, b0, b1);
            ::vx::gpu::mma_m16n8k16_f32_bf16(acc[p][0], acc[p][1], acc[p][2], acc[p][3],
                                             r_bf[0], r_bf[1], r_bf[2], r_bf[3], b0, b1);
          }
#endif
        } else {
          auto bf_row_to_f16 = [&](uint32_t u_lo, uint32_t u_hi, float& s_out, uint32_t& f_lo, uint32_t& f_hi) {
            const float v0 = bf16f(u_lo & 0xffffu), v1 = bf16f(u_lo >> 16);
            const float v2 = bf16f(u_hi & 0xffffu), v3 = bf16f(u_hi >> 16);
            float am = fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3)));
            am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 1));
            am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 2));
            int ew = 0;
            if (am > 0.f && isfinite(am)) frexpf(am, &ew);
            ew = max(min(ew, 127), -118);
            s_out = (am > 0.f) ? ldexpf(1.f, ew - 14) : 0.f;
            const float inv_w = (am > 0.f) ? ldexpf(1.f, 14 - ew) : 0.f;
            const __half2 h_lo = __floats2half2_rn(v0 * inv_w, v1 * inv_w);
            const __half2 h_hi = __floats2half2_rn(v2 * inv_w, v3 * inv_w);
            f_lo = *reinterpret_cast<const uint32_t*>(&h_lo);
            f_hi = *reinterpret_cast<const uint32_t*>(&h_hi);
          };
          float s0 = 0.f, s1 = 0.f;
          uint32_t a0, a1, a2, a3;
          bf_row_to_f16(r_bf[0], r_bf[2], s0, a0, a2);
          bf_row_to_f16(r_bf[1], r_bf[3], s1, a1, a3);
#pragma unroll
          for (int p = 0; p < NP; ++p) {
            uint32_t b0, b1;
            load_b(p, j, b0, b1);
            float u0 = 0.f, u1 = 0.f, u2 = 0.f, u3 = 0.f;
            ::vx::gpu::mma_m16n8k16_f32_f16(u0, u1, u2, u3, a0, a1, a2, a3, b0, b1);
            acc[p][0] = fmaf(s0, u0, acc[p][0]);
            acc[p][1] = fmaf(s0, u1, acc[p][1]);
            acc[p][2] = fmaf(s1, u2, acc[p][2]);
            acc[p][3] = fmaf(s1, u3, acc[p][3]);
          }
        }
      }
    } else if constexpr (F == T_MXFP4) {
#if VX_ARCH_HAS_MMA_SM120_FP4
      if (fp4_mode == 2) {
        const uint16_t* xsm_u16 = reinterpret_cast<const uint16_t*>(xsm);
#pragma unroll
        for (int k64 = 0; k64 < 4; ++k64) {
          const int b0_idx = 2 * k64, b1_idx = 2 * k64 + 1;
          const uint32_t a0 = fp4_pack8_e2m1(srow0, base_b0 + 17 * b0_idx + 1, t4, 0u);
          const uint32_t a1 = fp4_pack8_e2m1(srow1, base_b1 + 17 * b0_idx + 1, t4, 0u);
          const uint32_t a2 = fp4_pack8_e2m1(srow0, base_b0 + 17 * b1_idx + 1, t4, 0u);
          const uint32_t a3 = fp4_pack8_e2m1(srow1, base_b1 + 17 * b1_idx + 1, t4, 0u);
          const uint32_t sfa0 = static_cast<uint32_t>(srow_u8(srow0, base_b0 + 17 * b0_idx)) |
                                (static_cast<uint32_t>(srow_u8(srow0, base_b0 + 17 * b1_idx)) << 8);
          const uint32_t sfa1 = static_cast<uint32_t>(srow_u8(srow1, base_b1 + 17 * b0_idx)) |
                                (static_cast<uint32_t>(srow_u8(srow1, base_b1 + 17 * b1_idx)) << 8);
          const uint32_t sfa = (t4 & 1) ? sfa1 : sfa0;
#pragma unroll
          for (int p = 0; p < NP; ++p) {
            const uint16_t* xb16 = xsm_u16 + (8 * p + group_id) * 68 + 16 * k64 + 2 * t4;
            const uint32_t b0 = *reinterpret_cast<const uint32_t*>(xb16);
            const uint32_t b1 = *reinterpret_cast<const uint32_t*>(xb16 + 8);
            const uint32_t sfb = static_cast<uint32_t>(sfb_sm[8 * p + group_id][b0_idx]) |
                                 (static_cast<uint32_t>(sfb_sm[8 * p + group_id][b1_idx]) << 8);
            ::vx::gpu::mma_m16n8k64_mxfp4_ue8m0(acc[p][0], acc[p][1], acc[p][2], acc[p][3],
                                                a0, a1, a2, a3, b0, b1, sfa, sfb);
          }
        }
      } else
#endif
      {
#pragma unroll 2
        for (int b8 = 0; b8 < 8; ++b8) {
          float u[NP][4];
#pragma unroll
          for (int p = 0; p < NP; ++p)
#pragma unroll
            for (int i = 0; i < 4; ++i) u[p][i] = 0.f;
#pragma unroll
          for (int half16 = 0; half16 < 2; ++half16) {
            uint32_t a0, a1, a2, a3;
            D::frag16(srow0, base_b0, b8, half16, t4, fp4_mode, a0, a2);
            D::frag16(srow1, base_b1, b8, half16, t4, fp4_mode, a1, a3);
#pragma unroll
            for (int p = 0; p < NP; ++p) {
              uint32_t b0, b1;
              load_b(p, 2 * b8 + half16, b0, b1);
              ::vx::gpu::mma_m16n8k16_f32_f16(u[p][0], u[p][1], u[p][2], u[p][3], a0, a1, a2, a3, b0, b1);
            }
          }
          const float s0 = D::sub32_scale(srow0, base_b0, b8);
          const float s1 = D::sub32_scale(srow1, base_b1, b8);
#pragma unroll
          for (int p = 0; p < NP; ++p) {
            acc[p][0] = fmaf(s0, u[p][0], acc[p][0]);
            acc[p][1] = fmaf(s0, u[p][1], acc[p][1]);
            acc[p][2] = fmaf(s1, u[p][2], acc[p][2]);
            acc[p][3] = fmaf(s1, u[p][3], acc[p][3]);
          }
        }
      }
    } else if constexpr (F == T_NVFP4) {
#if VX_ARCH_HAS_MMA_SM120_FP4
      if (fp4_mode == 2) {
        const uint16_t* xsm_u16 = reinterpret_cast<const uint16_t*>(xsm);
#pragma unroll
        for (int k64 = 0; k64 < 4; ++k64) {
          const int b0_idx = 2 * k64, b1_idx = 2 * k64 + 1;
          const uint8_t sc0_0 = srow_u8(srow0, base_b0 + 18 * b0_idx);
          const uint8_t sc0_1 = srow_u8(srow0, base_b0 + 18 * b0_idx + 1);
          const uint8_t sc0_2 = srow_u8(srow0, base_b0 + 18 * b1_idx);
          const uint8_t sc0_3 = srow_u8(srow0, base_b0 + 18 * b1_idx + 1);
          const uint8_t sc1_0 = srow_u8(srow1, base_b1 + 18 * b0_idx);
          const uint8_t sc1_1 = srow_u8(srow1, base_b1 + 18 * b0_idx + 1);
          const uint8_t sc1_2 = srow_u8(srow1, base_b1 + 18 * b1_idx);
          const uint8_t sc1_3 = srow_u8(srow1, base_b1 + 18 * b1_idx + 1);
          const uint32_t flip0_0 = ((t4 < 2 ? sc0_0 : sc0_1) & 0x80u) ? 0x88888888u : 0u;
          const uint32_t flip0_1 = ((t4 < 2 ? sc0_2 : sc0_3) & 0x80u) ? 0x88888888u : 0u;
          const uint32_t flip1_0 = ((t4 < 2 ? sc1_0 : sc1_1) & 0x80u) ? 0x88888888u : 0u;
          const uint32_t flip1_1 = ((t4 < 2 ? sc1_2 : sc1_3) & 0x80u) ? 0x88888888u : 0u;
          const uint32_t a0 = fp4_pack8_e2m1(srow0, base_b0 + 18 * b0_idx + 2, t4, flip0_0);
          const uint32_t a1 = fp4_pack8_e2m1(srow1, base_b1 + 18 * b0_idx + 2, t4, flip1_0);
          const uint32_t a2 = fp4_pack8_e2m1(srow0, base_b0 + 18 * b1_idx + 2, t4, flip0_1);
          const uint32_t a3 = fp4_pack8_e2m1(srow1, base_b1 + 18 * b1_idx + 2, t4, flip1_1);
          const uint32_t sfa0 = static_cast<uint32_t>(sc0_0 & 0x7fu) | (static_cast<uint32_t>(sc0_1 & 0x7fu) << 8) |
                                (static_cast<uint32_t>(sc0_2 & 0x7fu) << 16) | (static_cast<uint32_t>(sc0_3 & 0x7fu) << 24);
          const uint32_t sfa1 = static_cast<uint32_t>(sc1_0 & 0x7fu) | (static_cast<uint32_t>(sc1_1 & 0x7fu) << 8) |
                                (static_cast<uint32_t>(sc1_2 & 0x7fu) << 16) | (static_cast<uint32_t>(sc1_3 & 0x7fu) << 24);
          const uint32_t sfa = (t4 & 1) ? sfa1 : sfa0;
#pragma unroll
          for (int p = 0; p < NP; ++p) {
            const uint16_t* xb16 = xsm_u16 + (8 * p + group_id) * 68 + 16 * k64 + 2 * t4;
            const uint32_t b0 = *reinterpret_cast<const uint32_t*>(xb16);
            const uint32_t b1 = *reinterpret_cast<const uint32_t*>(xb16 + 8);
            const uint32_t sfb = *reinterpret_cast<const uint32_t*>(&sfb_sm[8 * p + group_id][4 * k64]);
            ::vx::gpu::mma_m16n8k64_nvfp4_ue4m3(acc[p][0], acc[p][1], acc[p][2], acc[p][3],
                                                a0, a1, a2, a3, b0, b1, sfa, sfb);
          }
        }
      } else
#endif
      {
#pragma unroll 4
        for (int j = 0; j < 16; ++j) {
          uint32_t a0, a1, a2, a3;
          D::frag16(srow0, base_b0, j, t4, fp4_mode, a0, a2);
          D::frag16(srow1, base_b1, j, t4, fp4_mode, a1, a3);
          const float s0 = D::sub16_scale(srow0, base_b0, j);
          const float s1 = D::sub16_scale(srow1, base_b1, j);
#pragma unroll
          for (int p = 0; p < NP; ++p) {
            uint32_t b0, b1;
            load_b(p, j, b0, b1);
            float u0 = 0.f, u1 = 0.f, u2 = 0.f, u3 = 0.f;
            ::vx::gpu::mma_m16n8k16_f32_f16(u0, u1, u2, u3, a0, a1, a2, a3, b0, b1);
            acc[p][0] = fmaf(s0, u0, acc[p][0]);
            acc[p][1] = fmaf(s0, u1, acc[p][1]);
            acc[p][2] = fmaf(s1, u2, acc[p][2]);
            acc[p][3] = fmaf(s1, u3, acc[p][3]);
          }
        }
      }
    } else {
      // T_Q4_K / T_Q5_K: 8 x 32-col sub-blocks (2 m16n8k16 steps per scale/min pair).
      const typename D::RowHdr h0 = D::read_hdr(srow0, base_b0);
      const typename D::RowHdr h1 = D::read_hdr(srow1, base_b1);
      const uint32_t sel0 = ((base_b0 + 2 * t4) & 2) ? 0x4342u : 0x4140u;
      const uint32_t sel1 = ((base_b1 + 2 * t4) & 2) ? 0x4342u : 0x4140u;
      const int t_pair = HI_ONLY ? (2 * t4) : (2 * (t4 & 1));
#pragma unroll 2
      for (int sub = 0; sub < 8; ++sub) {
        float u[NP][4];
#pragma unroll
        for (int p = 0; p < NP; ++p)
#pragma unroll
          for (int i = 0; i < 4; ++i) u[p][i] = 0.f;
#pragma unroll
        for (int half16 = 0; half16 < 2; ++half16) {
          uint32_t a0, a1, a2, a3;
          D::frag16(srow0, base_b0, sub, half16, t4, sel0, a0, a2);
          D::frag16(srow1, base_b1, sub, half16, t4, sel1, a1, a3);
#pragma unroll
          for (int p = 0; p < NP; ++p) {
            uint32_t b0, b1;
            load_b(p, 2 * sub + half16, b0, b1);
            ::vx::gpu::mma_m16n8k16_f32_f16(u[p][0], u[p][1], u[p][2], u[p][3], a0, a1, a2, a3, b0, b1);
          }
        }
        float s0, m0, s1, m1;
        D::sub32_scale_min(h0, sub, s0, m0);
        D::sub32_scale_min(h1, sub, s1, m1);
#pragma unroll
        for (int p = 0; p < NP; ++p) {
          acc[p][0] = fmaf(s0, u[p][0], acc[p][0]);
          acc[p][1] = fmaf(s0, u[p][1], acc[p][1]);
          acc[p][2] = fmaf(s1, u[p][2], acc[p][2]);
          acc[p][3] = fmaf(s1, u[p][3], acc[p][3]);
          const float xs0_v = xsum32[kToksPerP * p + t_pair][sub];
          const float xs1_v = xsum32[kToksPerP * p + t_pair + 1][sub];
          min_acc[p][0] = fmaf(m0, xs0_v, min_acc[p][0]);
          min_acc[p][1] = fmaf(m0, xs1_v, min_acc[p][1]);
          min_acc[p][2] = fmaf(m1, xs0_v, min_acc[p][2]);
          min_acc[p][3] = fmaf(m1, xs1_v, min_acc[p][3]);
        }
      }
    }

    if (++csb < nsb) continue;

    // 3. Tile epilogue: fold lo (t4 = 2, 3) into hi (t4 = 0, 1) when 2-limb, apply power-of-two scale & min offset, store / reduce.
    if constexpr (!HI_ONLY) {
#pragma unroll
      for (int p = 0; p < NP; ++p) {
#pragma unroll
        for (int i = 0; i < 4; ++i) acc[p][i] += __shfl_xor_sync(0xffffffffu, acc[p][i], 2);
      }
    }

    const int row0 = ct * kRows + warp * 16;
    if constexpr (kFusedAm) {
      auto am_upd = [](float& bv, int32_t& bi, float v, int32_t idx) {
        if (isfinite(v) && (v > bv || (v == bv && idx < bi))) {
          bv = v;
          bi = idx;
        }
      };
      const int r0 = row0 + group_id;
      const int r2 = r0 + 8;
      const bool active_t = HI_ONLY || (t4 < 2);
      const bool do_am = (am_v != nullptr && S == 1);
#pragma unroll
      for (int p = 0; p < NP; ++p) {
        const int tok0 = kToksPerP * p + 2 * t4;
        const int tok1 = tok0 + 1;
        float bv0 = -INFINITY, bv1 = -INFINITY;
        int32_t bi0 = 0x7fffffff, bi1 = 0x7fffffff;
        if (active_t) {
          if (tok0 < n) {
            if (r0 < a.total_rows) {
              float v = __fmul_rn(acc[p][0], tc2_scl[tok0]);
              if constexpr (D::HAS_MIN) v -= min_acc[p][0];
              if (S == 1) {
                int sg = 0, lo = 0;
                seg_of(a, r0, sg, lo);
                ep.store(a, sg, lo, tok0, v);
              } else {
                ws[(static_cast<int64_t>(s) * kRowCap + tok0) * a.total_rows + r0] = v;
              }
              if (do_am) am_upd(bv0, bi0, v, r0);
            }
            if (r2 < a.total_rows) {
              float v = __fmul_rn(acc[p][2], tc2_scl[tok0]);
              if constexpr (D::HAS_MIN) v -= min_acc[p][2];
              if (S == 1) {
                int sg = 0, lo = 0;
                seg_of(a, r2, sg, lo);
                ep.store(a, sg, lo, tok0, v);
              } else {
                ws[(static_cast<int64_t>(s) * kRowCap + tok0) * a.total_rows + r2] = v;
              }
              if (do_am) am_upd(bv0, bi0, v, r2);
            }
          }
          if (tok1 < n) {
            if (r0 < a.total_rows) {
              float v = __fmul_rn(acc[p][1], tc2_scl[tok1]);
              if constexpr (D::HAS_MIN) v -= min_acc[p][1];
              if (S == 1) {
                int sg = 0, lo = 0;
                seg_of(a, r0, sg, lo);
                ep.store(a, sg, lo, tok1, v);
              } else {
                ws[(static_cast<int64_t>(s) * kRowCap + tok1) * a.total_rows + r0] = v;
              }
              if (do_am) am_upd(bv1, bi1, v, r0);
            }
            if (r2 < a.total_rows) {
              float v = __fmul_rn(acc[p][3], tc2_scl[tok1]);
              if constexpr (D::HAS_MIN) v -= min_acc[p][3];
              if (S == 1) {
                int sg = 0, lo = 0;
                seg_of(a, r2, sg, lo);
                ep.store(a, sg, lo, tok1, v);
              } else {
                ws[(static_cast<int64_t>(s) * kRowCap + tok1) * a.total_rows + r2] = v;
              }
              if (do_am) am_upd(bv1, bi1, v, r2);
            }
          }
        }
        if (do_am) {
#pragma unroll
          for (int o = 4; o <= 16; o <<= 1) {
            const float ov0 = __shfl_xor_sync(0xffffffffu, bv0, o);
            const int32_t oi0 = __shfl_xor_sync(0xffffffffu, bi0, o);
            am_upd(bv0, bi0, ov0, oi0);
            const float ov1 = __shfl_xor_sync(0xffffffffu, bv1, o);
            const int32_t oi1 = __shfl_xor_sync(0xffffffffu, bi1, o);
            am_upd(bv1, bi1, ov1, oi1);
          }
          if (group_id == 0 && active_t) {
            if (tok0 < n) am_upd(s_amv[warp][tok0], s_ami[warp][tok0], bv0, bi0);
            if (tok1 < n) am_upd(s_amv[warp][tok1], s_ami[warp][tok1], bv1, bi1);
          }
        }
      }
    } else if (HI_ONLY || t4 < 2) {
      if constexpr (std::is_same_v<EP, EpCombine>) {
        float out_v[NP][4];
#pragma unroll
        for (int p = 0; p < NP; ++p) {
#pragma unroll
          for (int i = 0; i < 4; ++i) {
            const int tok = kToksPerP * p + 2 * t4 + (i & 1);
            float v = __fmul_rn(acc[p][i], tc2_scl[tok]);
            if constexpr (D::HAS_MIN) v -= min_acc[p][i];
            out_v[p][i] = v;
          }
        }
#pragma unroll 1
        for (int p = 0; p < NP; ++p) {
#pragma unroll 1
          for (int i = 0; i < 4; ++i) {
            const int r = row0 + group_id + ((i >= 2) ? 8 : 0);
            const int tok = kToksPerP * p + 2 * t4 + (i & 1);
            if (r < a.total_rows && tok < n) {
              if (S == 1) {
                int sg = 0, lo = 0;
                seg_of(a, r, sg, lo);
                ep.store(a, sg, lo, tok, out_v[p][i]);
              } else {
                ws[(static_cast<int64_t>(s) * kRowCap + tok) * a.total_rows + r] = out_v[p][i];
              }
            }
          }
        }
      } else {
#pragma unroll
        for (int p = 0; p < NP; ++p) {
#pragma unroll
          for (int i = 0; i < 4; ++i) {
            const int r = row0 + group_id + ((i >= 2) ? 8 : 0);
            const int tok = kToksPerP * p + 2 * t4 + (i & 1);
            if (r < a.total_rows && tok < n) {
              float v = __fmul_rn(acc[p][i], tc2_scl[tok]);
              if constexpr (D::HAS_MIN) v -= min_acc[p][i];
              if (S == 1) {
                int sg = 0, lo = 0;
                seg_of(a, r, sg, lo);
                ep.store(a, sg, lo, tok, v);
              } else {
                ws[(static_cast<int64_t>(s) * kRowCap + tok) * a.total_rows + r] = v;
              }
            }
          }
        }
      }
    }

    if (S > 1) {
      __syncthreads();
      if (threadIdx.x == 0) {
        __threadfence();
        tc2_last = atomicAdd(&tc2v3::g_tc2_cnt[slot][ct], 1u) == static_cast<unsigned>(S - 1);
      }
      __syncthreads();
      if (tc2_last) {
        __threadfence();
        for (int e = threadIdx.x; e < kRows * kRowCap; e += kThreads) {
          const int tok = e / kRows, r = ct * kRows + e % kRows;
          if (r >= a.total_rows || tok >= n) continue;
          float v = 0.f;
          for (int k = 0; k < S; ++k) v += __ldcg(ws + (static_cast<int64_t>(k) * kRowCap + tok) * a.total_rows + r);
          int sg = 0, lo = 0;
          seg_of(a, r, sg, lo);
          ep.store(a, sg, lo, tok, v);
        }
        if (threadIdx.x == 0) tc2v3::g_tc2_cnt[slot][ct] = 0u;
      }
    }

    csb = 0;
    ct += tstep;
    if (ct < ntiles) cg = grp(ct);
  }
  if constexpr (kFusedAm) {
    if (am_v && S == 1) {
      __syncthreads();
      if (threadIdx.x < kRowCap) {
        const int tok = static_cast<int>(threadIdx.x);
        if (tok < n) {
          float bv = s_amv[0][tok];
          int32_t bi = s_ami[0][tok];
#pragma unroll
          for (int w = 1; w < kWarps; ++w) {
            const float ov = s_amv[w][tok];
            const int32_t oi = s_ami[w][tok];
            if (isfinite(ov) && (ov > bv || (ov == bv && oi < bi))) {
              bv = ov;
              bi = oi;
            }
          }
          const int nb_parts = static_cast<int>(gridDim.x);
          am_v[static_cast<int64_t>(tok) * nb_parts + static_cast<int>(blockIdx.x)] = bv;
          am_i[static_cast<int64_t>(tok) * nb_parts + static_cast<int>(blockIdx.x)] = bi;
        }
      }
    }
  }
#else
  (void)a;
  (void)ep;
  (void)S;
  (void)slot;
  (void)fp4_mode;
  (void)prepped_x;
  (void)am_v;
  (void)am_i;
  __trap();
#endif
}

template <int F>
inline constexpr size_t smem_bytes(int np) {
  return static_cast<size_t>(kWarps) * 16 * Fmt16816<F>::RS * sizeof(uint32_t) +
         static_cast<size_t>(8 * np) * kXStride * sizeof(__half);
}

inline int splits(int ncols, int total_rows, int qk = 256, int row_cap = 8, int np_override = 0) {
  const int nb = ncols / qk;
  const int ntiles = (total_rows + kRows - 1) / kRows;
  if (nb <= 1 || (nb <= 5 && ntiles >= 16) || ntiles <= 0 || ntiles > tc2v3::kTc2MaxTiles || total_rows > 24576)
    return 1;
  const int sms = ::vx::kern::dense::tc2_sms();
  const int bps_est = (np_override > 0) ? ((np_override >= 4) ? 2 : (np_override == 2 ? 3 : 4))
                                        : ((row_cap > 8) ? 2 : (row_cap > 4 ? 3 : 4));
  const int slots = std::max(1, bps_est * sms);
  if (ntiles >= slots) return 1;
  const int64_t rc = static_cast<int64_t>(std::max(1, row_cap));
  const int ws_cap = static_cast<int>(tc2v3::kTc2WsFloats / (rc * std::max(1, total_rows)));
  const int max_s = std::min(8, std::min(std::max(1, nb / 2), std::max(1, ws_cap)));
#if defined(CX_ARCH_PACK_AMPERE)
  // Wave-aware Split-K optimizer for 108-SM GA100 / Ampere:
  // Eliminates tail-wave quantization (e.g. 2560x10240 R=8 picks S=2 -> 320<=324 CTAs in 1 wave instead of S=3 -> 2 waves).
  int best_s = 1;
  double best_cost = static_cast<double>(nb);
  int prev_ceil = nb;
  for (int s = 2; s <= max_s; ++s) {
    const int ceil_sb = (nb + s - 1) / s;
    if (ceil_sb >= prev_ceil) continue;  // redundant split count with identical max superblocks/CTA
    prev_ceil = ceil_sb;
    if (static_cast<int64_t>(s) * rc * total_rows > tc2v3::kTc2WsFloats) break;
    const int total_ctas = ntiles * s;
    const double raw_waves = static_cast<double>(total_ctas) / static_cast<double>(slots);
    const double full_waves = static_cast<double>((total_ctas + slots - 1) / slots);
    const double eff_waves = (total_ctas <= slots) ? 1.0 : (0.35 * raw_waves + 0.65 * full_waves);
    const double cost = eff_waves * static_cast<double>(ceil_sb) + 0.25;
    if (cost < best_cost) {
      best_cost = cost;
      best_s = s;
    }
  }
  return best_s;
#else
  int S = std::clamp((3 * sms + ntiles - 1) / ntiles, 1, max_s);
  const int ceil_sb = (nb + S - 1) / S;
  S = std::max(1, (nb + ceil_sb - 1) / ceil_sb);
  while (S > 1 && static_cast<int64_t>(S) * rc * total_rows > tc2v3::kTc2WsFloats) --S;
  return S;
#endif
}

inline constexpr bool is_supported_fmt(int type) {
  switch (type) {
    case T_Q6_K: case T_Q5_K: case T_Q4_K: case T_Q8_0:
    case T_IQ4_XS: case T_IQ4_NL: case T_IQ3_S: case T_IQ3_XXS: case T_IQ2_S:
    case T_Q3_K: case T_Q2_K: case T_BF16: case T_F16:
    case T_MXFP4: case T_NVFP4:
      return true;
    default:
      return false;
  }
}

inline constexpr bool is_r16_fmt(int type) {
  switch (type) {
    case T_Q6_K: case T_Q5_K: case T_Q4_K: case T_Q8_0:
    case T_IQ4_XS: case T_IQ4_NL: case T_IQ3_S:
    case T_BF16: case T_F16: case T_MXFP4: case T_NVFP4:
      return true;
    default:
      return false;
  }
}

bool compiled_sm75() {
  int dev = 0;
  if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) {
    (void)cudaGetLastError();
    return false;
  }
  static std::atomic<int> s_ok[64] = {};  // 0 = unknown, 1 = yes, -1 = no
  const int cached = s_ok[dev].load(std::memory_order_relaxed);
  if (cached != 0) return cached > 0;
  cudaFuncAttributes fa{};
  if (cudaFuncGetAttributes(&fa, tc2_16816_kernel<T_Q6_K, 1, EpStore>) != cudaSuccess) {
    (void)cudaGetLastError();
    s_ok[dev].store(-1, std::memory_order_relaxed);
    return false;
  }
  const bool ok = fa.binaryVersion >= 75 && fa.ptxVersion >= 75;
  s_ok[dev].store(ok ? 1 : -1, std::memory_order_relaxed);
  return ok;
}

inline constexpr int effective_qk(int type, int ncols) {
  if (type == T_F16 || type == T_BF16) return 128;
  if (type == T_Q8_0 && ((ncols % 256) != 0 || ncols <= 768)) return 128;
  return 256;
}

bool supported(int type, const GemvArgs& a, int R) {
  if (!enabled() || R < 2 || R > 16 || device_cc() < 75 || !compiled_sm75()) return false;
  if (R > 8) {
    if (!r16_enabled() || device_cc() < 80 || !is_r16_fmt(type)) return false;
  } else if (!is_supported_fmt(type)) {
    return false;
  }
  const int qk = effective_qk(type, a.ncols);
  if (a.ncols <= 0 || (a.ncols % qk) != 0 || a.total_rows < 16 || a.total_rows % 16 != 0 || a.nseg < 1) return false;
  for (int i = 0; i < a.nseg; ++i) {
    if (a.seg[i].rows < 16 || a.seg[i].rows % 16 != 0 || a.seg[i].row_bytes % 2 != 0) return false;
    if ((reinterpret_cast<uintptr_t>(a.seg[i].w) & 1u) != 0u) return false;
  }
  const int row_cap = (R > 8) ? 16 : (R > 4 ? 8 : 4);
  const int S = splits(a.ncols, a.total_rows, qk, row_cap);
  const int ntiles = (a.total_rows + kRows - 1) / kRows;
  return S == 1 || (ntiles <= tc2v3::kTc2MaxTiles &&
                    static_cast<int64_t>(S) * row_cap * a.total_rows <= tc2v3::kTc2WsFloats);
}

template <int F, int NP, class EP, bool HI_ONLY = false, bool FUSED_AM = false>
inline int prepare_f(size_t smem) {
  struct Rec {
    size_t smem;
    int bps;
  };
  static std::mutex mu;
  static std::vector<std::pair<int, Rec>> recs;
  int dev = 0;
  VX_CK(cudaGetDevice(&dev));
  std::lock_guard<std::mutex> g(mu);
  size_t opt = 0;
  for (const auto& e : recs) {
    if (e.first == dev) {
      if (e.second.smem == smem) return e.second.bps;
      opt = std::max(opt, e.second.smem);
    }
  }
  if (smem > 48 * 1024 && smem > opt) {
    VX_CK(cudaFuncSetAttribute(tc2_16816_kernel<F, NP, EP, HI_ONLY, FUSED_AM>, cudaFuncAttributeMaxDynamicSharedMemorySize,
                               static_cast<int>(smem)));
  }
  int bps = 0;
  VX_CK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&bps, tc2_16816_kernel<F, NP, EP, HI_ONLY, FUSED_AM>, kThreads, smem));
  bps = std::max(bps, 1);
  recs.push_back({dev, {smem, bps}});
  return bps;
}

template <int F, class EP = EpStore, bool FUSED_AM = false>
inline int launch_f_ret_grid(const GemvArgs& a, int T, cudaStream_t st, const EP& ep = EP{}, int s_override = 0,
                             int fp4_mode_override = -1, float* am_v = nullptr, int32_t* am_i = nullptr,
                             int max_parts = 0) {
  if constexpr (Ok16816<F>::value) {
    if constexpr (F == T_Q8_0 || F == kFmtQ8_0_128) {
      if (!am_v && q8_imma_enabled() && compiled_q8_imma_sm80()) {
        const int r_cap = (T > 8) ? 16 : (T > 4 ? 8 : 4);
        const int np_est = (r_cap > 8) ? 2 : 1;
        const int S = s_override > 0 ? s_override : splits(a.ncols, a.total_rows, Fmt16816<F>::QK, r_cap, np_est);
        const int ntiles = (a.total_rows + kRows - 1) / kRows;
        const int slot = S > 1 ? ::vx::kern::dense::tc2_slot(st) : 0;
        if (S > 1 && (ntiles > tc2v3::kTc2MaxTiles ||
                      static_cast<int64_t>(S) * r_cap * a.total_rows > tc2v3::kTc2WsFloats))
          ::vx::fail("tc2_q8_imma: split scratch too small ({} tiles, S {}, rows {}, cap {})", ntiles, S, a.total_rows, r_cap);
        const size_t smem = q8_imma_smem_bytes<F>();
        const int bps = (r_cap == 4) ? prepare_q8_imma<F, 4, EP>(smem)
                        : ((r_cap == 8) ? prepare_q8_imma<F, 8, EP>(smem) : prepare_q8_imma<F, 16, EP>(smem));
        const int bps_run = ::vx::kern::dense::tc2_bps_cap_tls() > 0 && ::vx::kern::dense::tc2_bps_cap_tls() < bps
                                ? ::vx::kern::dense::tc2_bps_cap_tls()
                                : bps;
        const int max_per_s = std::max(1, bps_run * ::vx::kern::dense::tc2_sms() / S);
#if defined(CX_ARCH_PACK_AMPERE)
        const int per_s = (ntiles <= 2 * max_per_s) ? ntiles : max_per_s;
#else
        const int per_s = std::min(ntiles, max_per_s);
#endif
        const int grid = per_s * S;
        if (r_cap == 4) tc2_q8_imma16832_kernel<F, 4, EP><<<grid, kThreads, smem, st>>>(a, ep, S, slot);
        else if (r_cap == 8) tc2_q8_imma16832_kernel<F, 8, EP><<<grid, kThreads, smem, st>>>(a, ep, S, slot);
        else tc2_q8_imma16832_kernel<F, 16, EP><<<grid, kThreads, smem, st>>>(a, ep, S, slot);
        return grid;
      }
    }
    if constexpr (Ok16816HiOnly<F>::value) {
      if (hi_only_enabled() && ::vx::kern::dense::gemv2_sm61_dp4a_flag() != 0 && T > 4) {
        const int np = (T > 8) ? 2 : 1;
        const int row_cap = 8 * np;
        const int S = s_override > 0 ? s_override : splits(a.ncols, a.total_rows, Fmt16816<F>::QK, row_cap, np);
        const int ntiles = (a.total_rows + kRows - 1) / kRows;
        const bool do_prep_x = FUSED_AM && (!Fmt16816<F>::HAS_MIN) && (F != T_MXFP4 && F != T_NVFP4) &&
                               (S == 1) && (ntiles >= 512) && (a.ncols <= kPrepXMaxK) && (row_cap <= kPrepXMaxR);
        const int slot = (S > 1 || do_prep_x) ? ::vx::kern::dense::tc2_slot(st) : 0;
        if (S > 1 && (ntiles > tc2v3::kTc2MaxTiles ||
                      static_cast<int64_t>(S) * row_cap * a.total_rows > tc2v3::kTc2WsFloats))
          ::vx::fail("tc2_16816: split scratch too small ({} tiles, S {}, rows {}, cap {})", ntiles, S, a.total_rows, row_cap);
        const size_t smem = smem_bytes<F>(np);
        const int bps = (np == 1) ? prepare_f<F, 1, EP, true, FUSED_AM>(smem) : prepare_f<F, 2, EP, true, FUSED_AM>(smem);
        const int bps_run = ::vx::kern::dense::tc2_bps_cap_tls() > 0 && ::vx::kern::dense::tc2_bps_cap_tls() < bps
                                ? ::vx::kern::dense::tc2_bps_cap_tls()
                                : bps;
        const int max_per_s = std::max(1, bps_run * ::vx::kern::dense::tc2_sms() / S);
#if defined(CX_ARCH_PACK_AMPERE)
        int per_s = (ntiles <= 2 * max_per_s) ? ntiles : max_per_s;
#else
        int per_s = std::min(ntiles, max_per_s);
#endif
        if (am_v && S == 1 && max_parts > 0) per_s = std::min(per_s, max_parts);
        const int grid = per_s * S;
        if (do_prep_x) {
          tc2_prep_xf16_kernel<<<row_cap, 256, 0, st>>>(a.hdr, a.rows, a.x, a.ldx, a.ncols, slot);
        }
        const int fp4_mode = (fp4_mode_override >= 0) ? fp4_mode_override : sm120_fp4_tc_mode();
        float* const pass_amv = (S == 1) ? am_v : nullptr;
        int32_t* const pass_ami = (S == 1) ? am_i : nullptr;
        if (np == 1) tc2_16816_kernel<F, 1, EP, true, FUSED_AM><<<grid, kThreads, smem, st>>>(a, ep, S, slot, fp4_mode, do_prep_x, pass_amv, pass_ami);
        else tc2_16816_kernel<F, 2, EP, true, FUSED_AM><<<grid, kThreads, smem, st>>>(a, ep, S, slot, fp4_mode, do_prep_x, pass_amv, pass_ami);
        return grid;
      }
    }
    const int np = (T > 8) ? 4 : (T > 4 ? 2 : 1);
    const int row_cap = 4 * np;
    const int S = s_override > 0 ? s_override : splits(a.ncols, a.total_rows, Fmt16816<F>::QK, row_cap);
    const int ntiles = (a.total_rows + kRows - 1) / kRows;
    const int slot = S > 1 ? ::vx::kern::dense::tc2_slot(st) : 0;
    if (S > 1 && (ntiles > tc2v3::kTc2MaxTiles ||
                  static_cast<int64_t>(S) * row_cap * a.total_rows > tc2v3::kTc2WsFloats))
      ::vx::fail("tc2_16816: split scratch too small ({} tiles, S {}, rows {}, cap {})", ntiles, S, a.total_rows, row_cap);
    const size_t smem = smem_bytes<F>(np);
    int bps = 1;
    if (np == 1) bps = prepare_f<F, 1, EP, false, FUSED_AM>(smem);
    else if (np == 2) bps = prepare_f<F, 2, EP, false, FUSED_AM>(smem);
    else if constexpr (Ok16816R16<F>::value) bps = prepare_f<F, 4, EP, false, FUSED_AM>(smem);
    const int bps_run = ::vx::kern::dense::tc2_bps_cap_tls() > 0 && ::vx::kern::dense::tc2_bps_cap_tls() < bps
                            ? ::vx::kern::dense::tc2_bps_cap_tls()
                            : bps;
    const int max_per_s = std::max(1, bps_run * ::vx::kern::dense::tc2_sms() / S);
#if defined(CX_ARCH_PACK_AMPERE)
    // Avoid static 2x tail-chaining when ntiles slightly exceeds max_per_s (e.g. 2560x12288 R=8: 192 vs 162 ->
    // launching all 192*2=384 CTAs lets hardware dynamically schedule the 60 tail CTAs instead of 2x serializing 30 CTAs).
    int per_s = (ntiles <= 2 * max_per_s) ? ntiles : max_per_s;
#else
    int per_s = std::min(ntiles, max_per_s);
#endif
    if (am_v && S == 1 && max_parts > 0) per_s = std::min(per_s, max_parts);
    const int grid = per_s * S;
    const int fp4_mode = (fp4_mode_override >= 0) ? fp4_mode_override : sm120_fp4_tc_mode();
    float* const pass_amv = (S == 1) ? am_v : nullptr;
    int32_t* const pass_ami = (S == 1) ? am_i : nullptr;
    if (np == 1) tc2_16816_kernel<F, 1, EP, false, FUSED_AM><<<grid, kThreads, smem, st>>>(a, ep, S, slot, fp4_mode, false, pass_amv, pass_ami);
    else if (np == 2) tc2_16816_kernel<F, 2, EP, false, FUSED_AM><<<grid, kThreads, smem, st>>>(a, ep, S, slot, fp4_mode, false, pass_amv, pass_ami);
    else if constexpr (Ok16816R16<F>::value) tc2_16816_kernel<F, 4, EP, false, FUSED_AM><<<grid, kThreads, smem, st>>>(a, ep, S, slot, fp4_mode, false, pass_amv, pass_ami);
    return grid;
  }
  return 0;
}

template <int F, class EP = EpStore>
inline void launch_f(const GemvArgs& a, int T, cudaStream_t st, const EP& ep = EP{}, int s_override = 0,
                     int fp4_mode_override = -1) {
  (void)launch_f_ret_grid<F, EP>(a, T, st, ep, s_override, fp4_mode_override, nullptr, nullptr);
}

template <class EP>
inline void prepare_ep_tpl(int type, const GemvArgs& a, int R, cudaStream_t st) {
  if (!supported(type, a, R)) return;
  const bool use_hi = hi_only_enabled() && (R > 4);
  const int np = (R > 8) ? 4 : (R > 4 ? 2 : 1);
  const int np_hi = (R > 8) ? 2 : 1;
  const int qk = effective_qk(type, a.ncols);
  const int S = use_hi ? splits(a.ncols, a.total_rows, qk, 8 * np_hi, np_hi)
                       : splits(a.ncols, a.total_rows, qk, 4 * np);
  (void)::vx::kern::dense::tc2_sms();
  if (S > 1) (void)::vx::kern::dense::tc2_slot(st);
#define VX_TC16816_PREP(FF) \
  case FF: \
    if constexpr (Ok16816HiOnly<FF>::value) { \
      if (use_hi) { \
        if (np_hi == 1) (void)prepare_f<FF, 1, EP, true>(smem_bytes<FF>(1)); \
        else (void)prepare_f<FF, 2, EP, true>(smem_bytes<FF>(2)); \
        break; \
      } \
    } \
    if (np == 1) (void)prepare_f<FF, 1, EP>(smem_bytes<FF>(1)); \
    else if (np == 2) (void)prepare_f<FF, 2, EP>(smem_bytes<FF>(2)); \
    else if constexpr (Ok16816R16<FF>::value) (void)prepare_f<FF, 4, EP>(smem_bytes<FF>(4)); \
    break;
  if (type == T_Q8_0) {
    if (q8_imma_enabled() && compiled_q8_imma_sm80()) {
      const int r_cap = (R > 8) ? 16 : (R > 4 ? 8 : 4);
      if (qk == 128) {
        if (r_cap == 4) (void)prepare_q8_imma<kFmtQ8_0_128, 4, EP>(q8_imma_smem_bytes<kFmtQ8_0_128>());
        else if (r_cap == 8) (void)prepare_q8_imma<kFmtQ8_0_128, 8, EP>(q8_imma_smem_bytes<kFmtQ8_0_128>());
        else (void)prepare_q8_imma<kFmtQ8_0_128, 16, EP>(q8_imma_smem_bytes<kFmtQ8_0_128>());
      } else {
        if (r_cap == 4) (void)prepare_q8_imma<T_Q8_0, 4, EP>(q8_imma_smem_bytes<T_Q8_0>());
        else if (r_cap == 8) (void)prepare_q8_imma<T_Q8_0, 8, EP>(q8_imma_smem_bytes<T_Q8_0>());
        else (void)prepare_q8_imma<T_Q8_0, 16, EP>(q8_imma_smem_bytes<T_Q8_0>());
      }
      return;
    }
    if (qk == 128) {
      if (use_hi) {
        if (np_hi == 1) (void)prepare_f<kFmtQ8_0_128, 1, EP, true>(smem_bytes<kFmtQ8_0_128>(1));
        else (void)prepare_f<kFmtQ8_0_128, 2, EP, true>(smem_bytes<kFmtQ8_0_128>(2));
      } else if (np == 1) (void)prepare_f<kFmtQ8_0_128, 1, EP>(smem_bytes<kFmtQ8_0_128>(1));
      else if (np == 2) (void)prepare_f<kFmtQ8_0_128, 2, EP>(smem_bytes<kFmtQ8_0_128>(2));
      else (void)prepare_f<kFmtQ8_0_128, 4, EP>(smem_bytes<kFmtQ8_0_128>(4));
      return;
    }
  }
  switch (type) {
    VX_TC16816_PREP(T_Q6_K)
    VX_TC16816_PREP(T_Q5_K)
    VX_TC16816_PREP(T_Q4_K)
    VX_TC16816_PREP(T_Q8_0)
    VX_TC16816_PREP(T_IQ4_XS)
    VX_TC16816_PREP(T_IQ4_NL)
    VX_TC16816_PREP(T_IQ3_S)
    VX_TC16816_PREP(T_IQ3_XXS)
    VX_TC16816_PREP(T_IQ2_S)
    VX_TC16816_PREP(T_Q3_K)
    VX_TC16816_PREP(T_Q2_K)
    VX_TC16816_PREP(T_BF16)
    VX_TC16816_PREP(T_F16)
    VX_TC16816_PREP(T_MXFP4)
    VX_TC16816_PREP(T_NVFP4)
    default: break;
  }
#undef VX_TC16816_PREP
}

template <class EP>
inline void launch_ep_s_tpl(int type, const GemvArgs& a, int T, const EP& ep, cudaStream_t st, int s_override,
                        int fp4_mode_override = -1) {
  if (type == T_Q8_0 && effective_qk(type, a.ncols) == 128) {
    launch_f<kFmtQ8_0_128, EP>(a, T, st, ep, s_override, fp4_mode_override);
    return;
  }
#define VX_TC16816_LAUNCH(FF) case FF: launch_f<FF, EP>(a, T, st, ep, s_override, fp4_mode_override); break;
  switch (type) {
    VX_TC16816_LAUNCH(T_Q6_K)
    VX_TC16816_LAUNCH(T_Q5_K)
    VX_TC16816_LAUNCH(T_Q4_K)
    VX_TC16816_LAUNCH(T_Q8_0)
    VX_TC16816_LAUNCH(T_IQ4_XS)
    VX_TC16816_LAUNCH(T_IQ4_NL)
    VX_TC16816_LAUNCH(T_IQ3_S)
    VX_TC16816_LAUNCH(T_IQ3_XXS)
    VX_TC16816_LAUNCH(T_IQ2_S)
    VX_TC16816_LAUNCH(T_Q3_K)
    VX_TC16816_LAUNCH(T_Q2_K)
    VX_TC16816_LAUNCH(T_BF16)
    VX_TC16816_LAUNCH(T_F16)
    VX_TC16816_LAUNCH(T_MXFP4)
    VX_TC16816_LAUNCH(T_NVFP4)
    default: ::vx::kern::dense::launch_gemv2_ep(type, a, T, ep, st); break;
  }
#undef VX_TC16816_LAUNCH
}

template <class EP>
inline void launch_ep_tpl(int type, const GemvArgs& a, int T, const EP& ep, cudaStream_t st) {
  launch_ep_s_tpl(type, a, T, ep, st, 0);
}

template <class EP>
inline bool try_launch_r16_tpl(int type, const GemvArgs& a, int R, const EP& ep, cudaStream_t st) {
  if (R < 9 || R > 16 || !supported(type, a, R)) return false;
  launch_ep_tpl(type, a, R, ep, st);
  return true;
}

inline bool try_launch_head_argmax_tpl(int type, const GemvArgs& a, int R, float* am_v, int32_t* am_i,
                                       int max_parts, int* out_parts, cudaStream_t st) {
  if (!am_v || !am_i || !out_parts || max_parts <= 0 || R < 2 || R > 16 || a.nseg != 1 ||
      a.seg[0].epi != EPI_NONE || a.total_rows <= 24576 || !supported(type, a, R)) {
    return false;
  }
  int grid = 0;
  if (type == T_Q8_0 && effective_qk(type, a.ncols) == 128) {
    grid = launch_f_ret_grid<kFmtQ8_0_128, EpStore, true>(a, R, st, EpStore{}, 1, -1, am_v, am_i, max_parts);
  } else {
    switch (type) {
      case T_Q6_K: grid = launch_f_ret_grid<T_Q6_K, EpStore, true>(a, R, st, EpStore{}, 1, -1, am_v, am_i, max_parts); break;
      case T_Q5_K: grid = launch_f_ret_grid<T_Q5_K, EpStore, true>(a, R, st, EpStore{}, 1, -1, am_v, am_i, max_parts); break;
      case T_Q4_K: grid = launch_f_ret_grid<T_Q4_K, EpStore, true>(a, R, st, EpStore{}, 1, -1, am_v, am_i, max_parts); break;
      case T_Q8_0: grid = launch_f_ret_grid<T_Q8_0, EpStore, true>(a, R, st, EpStore{}, 1, -1, am_v, am_i, max_parts); break;
      case T_BF16: grid = launch_f_ret_grid<T_BF16, EpStore, true>(a, R, st, EpStore{}, 1, -1, am_v, am_i, max_parts); break;
      case T_F16: grid = launch_f_ret_grid<T_F16, EpStore, true>(a, R, st, EpStore{}, 1, -1, am_v, am_i, max_parts); break;
      default: return false;
    }
  }
  if (grid <= 0) return false;
  *out_parts = grid;
  return true;
}

inline void launch(int type, const GemvArgs& a, int T, cudaStream_t st) {
  launch_ep_tpl(type, a, T, EpStore{}, st);
}

}  // namespace vx::kern::dense::tc2_16816
