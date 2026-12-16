#pragma once
// Tensor Core GEMV "tc2": the window rows (T = 1..8) of a dense GEMV on
// Volta tensor cores, reading the raw GGUF blocks (no tile copy, no extra VRAM). Not bitwise equal to gemv2 (fp32 FMA
// chains); graded by the full-model reference check like every Tensor Core family.
//
// Arithmetic (exact weights, ~fp32 activations):
//   - weights: the integer codes (Q6_K: q - 32) enter the MMA as exact fp16 (0x6400 trick); the GGUF scale of each
//     16-column sub-block (d * sc, exact in fp32) is applied in fp32 to that sub-block's own fresh accumulator
//     (acc = fmaf(c_sub, s, acc)), so no weight is rounded and V100's round-toward-zero accumulation stays inside 16
//     products.
//   - activations: per token and K slice a power-of-two scale (amax -> [2^13, 2^14)), then x = hi + lo with hi =
//     fp16(x), lo = fp16(x - hi) (~22 bits). For T <= 4 the lo half rides in the MMA's padding columns: B columns 0-3
//     = hi of tokens 0-3, columns 4-7 = lo of the same tokens, so hi + lo costs no extra MMA. T = 8 runs two such
//     passes on the same decoded A fragment.
//   - every output element is its own dot product (columns never mix), the K split S depends only on the matrix shape
//     and the pass layout is the same for every bucket: a row's bits do not depend on the window's other rows.
// Layout of the work: a warp owns 8 output rows; quadpair qp (lanes 4qp..4qp+3, 16+4qp..) takes whole sub-blocks of
// its rows (Q6_K: sub-blocks qp and 4 + qp of every half super-block), so a lane reads 16 contiguous code bytes per
// half. The four quadpairs' tiles meet by two xor shuffles; a tile = 8 warps = 64 rows; K is split S ways and the last
// block of a tile adds the S partials in s order (no float atomics). Blocks are resident (about two per SM): a block
// keeps one K slice, stages that slice of the activations once and walks its tiles; the weight stream of (tile, half)
// items runs three items ahead (raw aligned words in registers, the funnel shifts at use).
//
// Attribution: the mma.m8n8k4 fragment maps, the 0x6400 exact code -> fp16 trick, the [rows x K slice] block
// shape with the s-ordered split tail and the per-token power-of-two activation scale follow Strata (commit 8183c6b6,
// MIT, Copyright (c) 2026 Niko1221 and the Strata contributors) and ggml-quants (MIT, Copyright (c) 2023-2026
// The ggml authors). Changed here: raw GGUF reads instead of tiles, exact codes + fp32
// scale fold instead of fp16 weights, hi + lo activations, resident blocks, the GemvArgs segments / epilogues of gemv2.
#include <algorithm>
#include <mutex>
#include <utility>
#include <vector>

#include "kern/dense_gemv.cuh"

namespace vx::kern::dense {

// ---------------------------------------------------------------------------------------------------------------
// MMA (quadpair = 8 rows x 8 columns x 4 k, f16 x f16 -> f32): d = a b + c
__device__ __forceinline__ void tc2_mma(float (&d)[8], uint32_t a0, uint32_t a1, uint32_t b0, uint32_t b1, const float (&c)[8]) {
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ == 700
  asm volatile(
      "mma.sync.aligned.m8n8k4.row.col.f32.f16.f16.f32 {%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9}, {%10,%11}, "
      "{%12,%13,%14,%15,%16,%17,%18,%19};\n"
      : "=f"(d[0]), "=f"(d[1]), "=f"(d[2]), "=f"(d[3]), "=f"(d[4]), "=f"(d[5]), "=f"(d[6]), "=f"(d[7])
      : "r"(a0), "r"(a1), "r"(b0), "r"(b1), "f"(c[0]), "f"(c[1]), "f"(c[2]), "f"(c[3]), "f"(c[4]), "f"(c[5]), "f"(c[6]),
        "f"(c[7]));
#elif __CUDA_ARCH__ >= 750
  const int lane = threadIdx.x & 31;
  const int g = lane >> 2, t = lane & 3, q = (lane >> 2) & 3;
  const int r0 = (lane & 1) | ((lane >> 2) & 4), tc_base = (lane >> 1) & 1;
  const bool is_s1 = (lane & 8) != 0;
  const int src_base = 4 * r0 + tc_base + ((q & 1) ? 8 : 0);
#pragma unroll
  for (int p = 0; p < 2; ++p) {
    const int a_src = 8 * p + (g & 3) + ((g >> 2) << 4) + (t >= 2 ? 4 : 0);
    const uint32_t u0 = __shfl_sync(0xffffffffu, a0, a_src), u1 = __shfl_sync(0xffffffffu, a1, a_src);
    const uint32_t v0 = __shfl_sync(0xffffffffu, b0, a_src), v1 = __shfl_sync(0xffffffffu, b1, a_src);
    const uint32_t ap = (t & 1) ? u1 : u0;
    const uint32_t ra0 = (t < 2) ? ap : 0u, ra1 = (t < 2) ? 0u : ap;
    const uint32_t rb0 = (t & 1) ? v1 : v0;
    float m0 = 0.f, m1 = 0.f, m2 = 0.f, m3 = 0.f;
    asm volatile(
        "mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5}, {%6}, {%7,%8,%9,%10};\n"
        : "=f"(m0), "=f"(m1), "=f"(m2), "=f"(m3)
        : "r"(ra0), "r"(ra1), "r"(rb0), "f"(0.f), "f"(0.f), "f"(0.f), "f"(0.f));
    const float t_e = __shfl_xor_sync(0xffffffffu, is_s1 ? m0 : m2, 8);
    const float t_o = __shfl_xor_sync(0xffffffffu, is_s1 ? m1 : m3, 8);
    const float row0_e = is_s1 ? t_e : m0, row0_o = is_s1 ? t_o : m1;
    const float row1_e = is_s1 ? m2 : t_e, row1_o = is_s1 ? m3 : t_o;
#pragma unroll
    for (int c_hi = 0; c_hi < 2; ++c_hi) {
      const int src = src_base + 2 * c_hi;
      const float v00 = __shfl_sync(0xffffffffu, row0_e, src), v01 = __shfl_sync(0xffffffffu, row0_o, src);
      const float v10 = __shfl_sync(0xffffffffu, row1_e, src), v11 = __shfl_sync(0xffffffffu, row1_o, src);
      if ((q >> 1) == p) {
        const int base = 4 * c_hi;
        d[base + 0] = c[base + 0] + v00;
        d[base + 1] = c[base + 1] + v01;
        d[base + 2] = c[base + 2] + v10;
        d[base + 3] = c[base + 3] + v11;
      }
    }
  }
#else
  const int lane = threadIdx.x & 31;
  const int src_r0 = lane & 0x1d;
  const int src_r1 = src_r0 | 2;
  const uint32_t ar0_0 = __shfl_sync(0xffffffffu, a0, src_r0);
  const uint32_t ar0_1 = __shfl_sync(0xffffffffu, a1, src_r0);
  const uint32_t ar1_0 = __shfl_sync(0xffffffffu, a0, src_r1);
  const uint32_t ar1_1 = __shfl_sync(0xffffffffu, a1, src_r1);
  const float2 fa0_0 = __half22float2(*reinterpret_cast<const __half2*>(&ar0_0));
  const float2 fa0_1 = __half22float2(*reinterpret_cast<const __half2*>(&ar0_1));
  const float2 fa1_0 = __half22float2(*reinterpret_cast<const __half2*>(&ar1_0));
  const float2 fa1_1 = __half22float2(*reinterpret_cast<const __half2*>(&ar1_1));
#pragma unroll
  for (int ci = 0; ci < 4; ++ci) {
    const int src_c = (lane & 0x0e) | (ci & 1) | ((ci & 2) << 3);
    const uint32_t bc0 = __shfl_sync(0xffffffffu, b0, src_c);
    const uint32_t bc1 = __shfl_sync(0xffffffffu, b1, src_c);
    const float2 fb0 = __half22float2(*reinterpret_cast<const __half2*>(&bc0));
    const float2 fb1 = __half22float2(*reinterpret_cast<const __half2*>(&bc1));
    const int idx0 = (ci & 1) + ((ci & 2) << 1);
    const int idx1 = idx0 + 2;
    d[idx0] = c[idx0] + fa0_0.x * fb0.x + fa0_0.y * fb0.y + fa0_1.x * fb1.x + fa0_1.y * fb1.y;
    d[idx1] = c[idx1] + fa1_0.x * fb0.x + fa1_0.y * fb0.y + fa1_1.x * fb1.x + fa1_1.y * fb1.y;
  }
#endif
}

struct Tc2Acc {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 750)
  float m[2][4];
#else
  float d[8];
#endif
};

__device__ __forceinline__ void tc2_mma_zero(Tc2Acc& acc) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 750)
#pragma unroll
  for (int p = 0; p < 2; ++p)
#pragma unroll
    for (int i = 0; i < 4; ++i) acc.m[p][i] = 0.f;
#else
#pragma unroll
  for (int i = 0; i < 8; ++i) acc.d[i] = 0.f;
#endif
}

__device__ __forceinline__ void tc2_mma_acc(Tc2Acc& acc, uint32_t a0, uint32_t a1, uint32_t b0, uint32_t b1) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 750)
  const int lane = threadIdx.x & 31;
  const int g = lane >> 2, t = lane & 3;
#pragma unroll
  for (int p = 0; p < 2; ++p) {
    const int a_src = 8 * p + (g & 3) + ((g >> 2) << 4) + (t >= 2 ? 4 : 0);
    const uint32_t u0 = __shfl_sync(0xffffffffu, a0, a_src), u1 = __shfl_sync(0xffffffffu, a1, a_src);
    const uint32_t v0 = __shfl_sync(0xffffffffu, b0, a_src), v1 = __shfl_sync(0xffffffffu, b1, a_src);
    const uint32_t ap = (t & 1) ? u1 : u0;
    const uint32_t ra0 = (t < 2) ? ap : 0u, ra1 = (t < 2) ? 0u : ap;
    const uint32_t rb0 = (t & 1) ? v1 : v0;
    asm volatile(
        "mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5}, {%6}, {%0,%1,%2,%3};\n"
        : "+f"(acc.m[p][0]), "+f"(acc.m[p][1]), "+f"(acc.m[p][2]), "+f"(acc.m[p][3])
        : "r"(ra0), "r"(ra1), "r"(rb0));
  }
#else
  tc2_mma(acc.d, a0, a1, b0, b1, acc.d);
#endif
}

struct Tc2A8 {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 750)
  uint32_t ra0[2], ra1[2], ra2[2], ra3[2];
#else
  uint32_t a0, a1, a2, a3;
#endif
};

__device__ __forceinline__ void tc2_prep_a8(Tc2A8& A, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 750)
  const int lane = threadIdx.x & 31;
  const int g = lane >> 2, t = lane & 3;
#pragma unroll
  for (int p = 0; p < 2; ++p) {
    const int a_src = 8 * p + (g & 3) + ((g >> 2) << 4) + (t >= 2 ? 4 : 0);
    const uint32_t u0 = __shfl_sync(0xffffffffu, a0, a_src), u1 = __shfl_sync(0xffffffffu, a1, a_src);
    const uint32_t u2 = __shfl_sync(0xffffffffu, a2, a_src), u3 = __shfl_sync(0xffffffffu, a3, a_src);
    const uint32_t ap0 = (t & 1) ? u1 : u0;
    const uint32_t ap1 = (t & 1) ? u3 : u2;
    A.ra0[p] = (t < 2) ? ap0 : 0u;
    A.ra1[p] = (t < 2) ? 0u : ap0;
    A.ra2[p] = (t < 2) ? ap1 : 0u;
    A.ra3[p] = (t < 2) ? 0u : ap1;
  }
#else
  A.a0 = a0, A.a1 = a1, A.a2 = a2, A.a3 = a3;
#endif
}

__device__ __forceinline__ void tc2_mma2_acc(Tc2Acc& acc, const Tc2A8& A, uint32_t b0, uint32_t b1, uint32_t b2, uint32_t b3) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
  const int lane = threadIdx.x & 31;
  const int g = lane >> 2, t = lane & 3;
#pragma unroll
  for (int p = 0; p < 2; ++p) {
    const int a_src = 8 * p + (g & 3) + ((g >> 2) << 4) + (t >= 2 ? 4 : 0);
    const uint32_t v0 = __shfl_sync(0xffffffffu, b0, a_src), v1 = __shfl_sync(0xffffffffu, b1, a_src);
    const uint32_t v2 = __shfl_sync(0xffffffffu, b2, a_src), v3 = __shfl_sync(0xffffffffu, b3, a_src);
    const uint32_t rb0 = (t & 1) ? v1 : v0;
    const uint32_t rb1 = (t & 1) ? v3 : v2;
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
        : "+f"(acc.m[p][0]), "+f"(acc.m[p][1]), "+f"(acc.m[p][2]), "+f"(acc.m[p][3])
        : "r"(A.ra0[p]), "r"(A.ra1[p]), "r"(A.ra2[p]), "r"(A.ra3[p]), "r"(rb0), "r"(rb1));
  }
#elif defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 750)
  const int lane = threadIdx.x & 31;
  const int g = lane >> 2, t = lane & 3;
#pragma unroll
  for (int p = 0; p < 2; ++p) {
    const int a_src = 8 * p + (g & 3) + ((g >> 2) << 4) + (t >= 2 ? 4 : 0);
    const uint32_t v0 = __shfl_sync(0xffffffffu, b0, a_src), v1 = __shfl_sync(0xffffffffu, b1, a_src);
    const uint32_t v2 = __shfl_sync(0xffffffffu, b2, a_src), v3 = __shfl_sync(0xffffffffu, b3, a_src);
    const uint32_t rb0 = (t & 1) ? v1 : v0;
    const uint32_t rb1 = (t & 1) ? v3 : v2;
    asm volatile(
        "mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5}, {%6}, {%0,%1,%2,%3};\n"
        : "+f"(acc.m[p][0]), "+f"(acc.m[p][1]), "+f"(acc.m[p][2]), "+f"(acc.m[p][3])
        : "r"(A.ra0[p]), "r"(A.ra1[p]), "r"(rb0));
    asm volatile(
        "mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5}, {%6}, {%0,%1,%2,%3};\n"
        : "+f"(acc.m[p][0]), "+f"(acc.m[p][1]), "+f"(acc.m[p][2]), "+f"(acc.m[p][3])
        : "r"(A.ra2[p]), "r"(A.ra3[p]), "r"(rb1));
  }
#else
  tc2_mma(acc.d, A.a0, A.a1, b0, b1, acc.d);
  tc2_mma(acc.d, A.a2, A.a3, b2, b3, acc.d);
#endif
}

__device__ __forceinline__ void tc2_mma_unpack(float (&d)[8], const Tc2Acc& acc) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 750)
  const int lane = threadIdx.x & 31;
  const int q = (lane >> 2) & 3;
  const int r0 = (lane & 1) | ((lane >> 2) & 4), tc_base = (lane >> 1) & 1;
  const bool is_s1 = (lane & 8) != 0;
  const int src_base = 4 * r0 + tc_base + ((q & 1) ? 8 : 0);
#pragma unroll
  for (int p = 0; p < 2; ++p) {
    const float m0 = acc.m[p][0], m1 = acc.m[p][1], m2 = acc.m[p][2], m3 = acc.m[p][3];
    const float t_e = __shfl_xor_sync(0xffffffffu, is_s1 ? m0 : m2, 8);
    const float t_o = __shfl_xor_sync(0xffffffffu, is_s1 ? m1 : m3, 8);
    const float row0_e = is_s1 ? t_e : m0, row0_o = is_s1 ? t_o : m1;
    const float row1_e = is_s1 ? m2 : t_e, row1_o = is_s1 ? m3 : t_o;
#pragma unroll
    for (int c_hi = 0; c_hi < 2; ++c_hi) {
      const int src = src_base + 2 * c_hi;
      const float v00 = __shfl_sync(0xffffffffu, row0_e, src), v01 = __shfl_sync(0xffffffffu, row0_o, src);
      const float v10 = __shfl_sync(0xffffffffu, row1_e, src), v11 = __shfl_sync(0xffffffffu, row1_o, src);
      if ((q >> 1) == p) {
        const int base = 4 * c_hi;
        d[base + 0] = v00;
        d[base + 1] = v01;
        d[base + 2] = v10;
        d[base + 3] = v11;
      }
    }
  }
#else
#pragma unroll
  for (int i = 0; i < 8; ++i) d[i] = acc.d[i];
#endif
}
// two bytes of qv (picked by sel 0x4140 / 0x4342) -> half2 of (byte - bias), exact (bytes 0..255, kbias2 = 1024 + bias)
__device__ __forceinline__ uint32_t tc2_code2(uint32_t qv, uint32_t sel, uint32_t kbias2) {
  const uint32_t raw = __byte_perm(qv, 0x64646464u, sel);  // {0x64, b} per half: 1024 + b
  const __half2 h = __hsub2(*reinterpret_cast<const __half2*>(&raw), *reinterpret_cast<const __half2*>(&kbias2));
  return *reinterpret_cast<const uint32_t*>(&h);
}
// aligned words [p & ~3, + 4 N) (the funnel shift by (p & 3) * 8 happens at use, so the loads stay in flight)
template <int N>
__device__ __forceinline__ void tc2_words(const uint8_t* p, uint32_t (&w)[N]) {
  const uint32_t* q = reinterpret_cast<const uint32_t*>(reinterpret_cast<uintptr_t>(p) & ~uintptr_t(3));
#pragma unroll
  for (int i = 0; i < N; ++i) w[i] = wld(q + i);
}

// ---------------------------------------------------------------------------------------------------------------
// Formats: QK (columns per super-block), BLOCK (bytes), HALVES (half steps per super-block, KH columns each), the
// lane's raw words of a half step, the A row's scales of the quadpair's two sub-blocks, the A fragments.
template <int F> struct Tc2;

// Q6_K: 210-byte super-blocks (ql[128], qh[64], sc[16] int8, d fp16), two halves of 128 columns. In half n, ql byte l
// (0..63) holds column l (low nibble) and l + 64 (high nibble); qh byte l (0..31) bits 0-1 / 2-3 / 4-5 / 6-7 the two
// high bits of columns l / l + 32 / l + 64 / l + 96; sub-block j (16 columns 16 j ..) has scale sc[8 n + j].
// Quadpair qp: low sub-block qp (columns 16 qp + 4 m + 0..3, m = 0..3) and high sub-block 4 + qp (+ 64). Every
// region offset inside a block is a multiple of 4, so one shift (block address & 3) serves all of a half's words.
template <> struct Tc2<T_Q6_K> {
  static constexpr int QK = 256, BLOCK = 210, HALVES = 2, KH = 128;
  struct Raw { uint32_t ql[5], qh[5], sc[3], d, sh; };
  static __device__ __forceinline__ void load(const uint8_t* blk, int half, int qp, Raw& r) {
    tc2_words<5>(blk + 64 * half + 16 * qp, r.ql);
    tc2_words<5>(blk + 128 + 32 * half + 16 * (qp & 1), r.qh);
    tc2_words<3>(blk + 192 + 8 * half, r.sc);
    uint32_t dw[1];
    tc2_words<1>(blk + 208, dw);
    r.d = dw[0];
    r.sh = static_cast<uint32_t>(reinterpret_cast<uintptr_t>(blk) & 3) * 8;
  }
  // the A row's scales of quadpair qp's low / high sub-block, exact fp32 (d * sc)
  static __device__ __forceinline__ void scales(const Raw& r, int qp, float& s_lo, float& s_hi) {
    const float d = f16f((r.d >> r.sh) & 0xffffu);
    const uint32_t w0 = __funnelshift_r(r.sc[0], r.sc[1], r.sh), w1 = __funnelshift_r(r.sc[1], r.sc[2], r.sh);
    const uint32_t sel = 0x7540u | static_cast<uint32_t>(qp);
    s_lo = __fmul_rn(d, sel_f<128>(w0 ^ 0x80808080u, sel));  // sc[8 n + qp]
    s_hi = __fmul_rn(d, sel_f<128>(w1 ^ 0x80808080u, sel));  // sc[8 n + 4 + qp]
  }
  // A fragment of k-step m (0..3) of the low (hs = 0) or high (1) sub-block: 4 codes q - 32 as two half2
  static __device__ __forceinline__ void frag(const Raw& r, int qp, int m, int hs, uint32_t& a0, uint32_t& a1) {
    const uint32_t l = __funnelshift_r(r.ql[m], r.ql[m + 1], r.sh), qh = __funnelshift_r(r.qh[m], r.qh[m + 1], r.sh);
    const int bl = 2 * (qp >> 1) + 4 * hs;
    const uint32_t l4 = hs ? (l >> 4) & 0x0F0F0F0Fu : l & 0x0F0F0F0Fu;
    const uint32_t qv = l4 | (((qh >> bl) & 0x03030303u) << 4);
    a0 = tc2_code2(qv, 0x4140u, 0x64206420u);  // 1056 = 1024 + 32
    a1 = tc2_code2(qv, 0x4342u, 0x64206420u);
  }
  // column of k-step m of sub-block hs inside the half
  static __device__ __forceinline__ int col(int qp, int m, int hs) { return 64 * hs + 16 * qp + 4 * m; }
};

template <int F> struct Tc2Ok { static constexpr bool value = false; };
template <> struct Tc2Ok<T_Q6_K> { static constexpr bool value = true; };

// ---------------------------------------------------------------------------------------------------------------
// split scratch: per stream slot (launches on one stream are ordered; different streams get different slots).
// Counters are zero at module load and reset by the last block of a tile.
inline constexpr int kTc2WsFloats = 8 * 12288, kTc2MaxTiles = 192;
#if defined(CX_ARCH_PACK_AMPERE)
__device__ float g_tc2_ws[1][1];
__device__ unsigned g_tc2_cnt[1][1];
#else
__device__ float g_tc2_ws[kTc2Slots][kTc2WsFloats];
__device__ unsigned g_tc2_cnt[kTc2Slots][kTc2MaxTiles];
#endif

inline constexpr int kTc2Rows = 64, kTc2Threads = 256, kTc2Depth = 3;
// Occupancy cap (> 0 = at most this many resident TC2 blocks per SM, set by the engine around its
// side-stream launches, VX_SIDE_TC2_CAP); 0 = the occupancy (unchanged)
int& tc2_bps_cap_tls();
inline int tc2_sms() {
  if (const char* s = std::getenv("VX_SIM_SMS"); s && *s) return std::max(1, std::atoi(s));
  static std::mutex mu;
  static std::vector<std::pair<int, int>> devices;
  int dev = 0; VX_CK(cudaGetDevice(&dev));
  std::lock_guard<std::mutex> g(mu);
  for (const auto& item : devices) if (item.first == dev) return item.second;
  int sms = 0; VX_CK(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev));
  devices.push_back({dev, sms});
  return sms;
}
// shared memory of the staged activation rows of a slice (KR + 4 halves per row: B reads conflict-free)
inline size_t tc2_smem(int ncols, int qk, int S, int np) {
  const int nb = ncols / qk;
  return static_cast<size_t>(8 * np) * (((nb + S - 1) / S) * qk + 4) * sizeof(__half);
}
// K split: S = 1 with a tile per SM, else about two blocks per SM; a function of the matrix
// shape only (batch invariant). Raised while the T <= 4 staging would not fit 48 KiB.
inline size_t tc2_2cta_smem() {
  if (const char* s = std::getenv("VX_SIM_SMEM_KB"); s && *s)
    return std::min<size_t>(48 * 1024, static_cast<size_t>(std::max(48, std::atoi(s)) * 1024 / 2));
  static std::mutex mu;
  static std::vector<std::pair<int, size_t>> devices;
  int dev = 0; VX_CK(cudaGetDevice(&dev));
  std::lock_guard<std::mutex> g(mu);
  for (const auto& item : devices) if (item.first == dev) return item.second;
  int max_smem = 0, max_blk_optin = 0, max_blk = 0;
  VX_CK(cudaDeviceGetAttribute(&max_smem, cudaDevAttrMaxSharedMemoryPerMultiprocessor, dev));
  (void)cudaDeviceGetAttribute(&max_blk_optin, cudaDevAttrMaxSharedMemoryPerBlockOptin, dev);
  (void)cudaDeviceGetAttribute(&max_blk, cudaDevAttrMaxSharedMemoryPerBlock, dev);
  const int blk_cap = max_blk_optin > 0 ? max_blk_optin : (max_blk > 0 ? max_blk : 48 * 1024);
  const size_t sm_half = static_cast<size_t>(max_smem > 0 ? max_smem / 2 : 48 * 1024);
  const size_t blk_half = static_cast<size_t>(blk_cap / 2);
  const size_t cap = std::min<size_t>(48 * 1024, std::min(sm_half, blk_half));
  devices.push_back({dev, cap});
  return cap;
}
inline size_t tc2_max_blk_smem() {
  if (const char* s = std::getenv("VX_SIM_SMEM_KB"); s && *s)
    return static_cast<size_t>(std::max(48, std::atoi(s)) * 1024);
  static std::mutex mu;
  static std::vector<std::pair<int, size_t>> devices;
  int dev = 0; VX_CK(cudaGetDevice(&dev));
  std::lock_guard<std::mutex> g(mu);
  for (const auto& item : devices) if (item.first == dev) return item.second;
  int max_blk_optin = 0, max_blk = 0;
  (void)cudaDeviceGetAttribute(&max_blk_optin, cudaDevAttrMaxSharedMemoryPerBlockOptin, dev);
  (void)cudaDeviceGetAttribute(&max_blk, cudaDevAttrMaxSharedMemoryPerBlock, dev);
  const size_t blk_cap = static_cast<size_t>(max_blk_optin > 0 ? max_blk_optin : (max_blk > 0 ? max_blk : 48 * 1024));
  devices.push_back({dev, blk_cap});
  return blk_cap;
}
inline int tc2_splits(int ncols, int total_rows, int qk, int np = 1) {
  const int nb = ncols / qk, rct = (total_rows + kTc2Rows - 1) / kTc2Rows, sms = tc2_sms();
  const size_t cap = tc2_2cta_smem();
  const size_t blk_cap = tc2_max_blk_smem();
  int S = rct >= sms ? 1 : std::min(nb, std::max(1, (2 * sms) / rct));
  while (S < nb && (tc2_smem(ncols, qk, S, 1) > cap || tc2_smem(ncols, qk, S, np) > blk_cap)) ++S;
  while (S > 1 && (rct > kTc2MaxTiles || static_cast<int64_t>(S) * 8 * total_rows > kTc2WsFloats)) --S;
  return S;
}
inline bool tc2_np_fits(int ncols, int total_rows, int qk, int np) {
  const int S = tc2_splits(ncols, total_rows, qk, np);
  const int rct = (total_rows + kTc2Rows - 1) / kTc2Rows;
  if (S > 1 && (rct > kTc2MaxTiles || static_cast<int64_t>(S) * 8 * total_rows > kTc2WsFloats)) return false;
  return tc2_smem(ncols, qk, S, np) <= tc2_max_blk_smem();
}

// ---------------------------------------------------------------------------------------------------------------
// NP passes of 4 tokens (T <= 4: 1, T = 8: 2). Block b: K slice s = b % S, tiles b / S, b / S + gridDim.x / S, ...
// PROBE (benches only): 1 = the loads and cursors without the decode / MMA, 2 = the decode / MMA on the first items'
// words without further loads (outputs garbage)
template <int F, int NP, class EP, int PROBE = 0>
__global__ void __launch_bounds__(kTc2Threads, (F == 14 && NP == 2) ? 1 : 2) tc2_kernel(const GemvArgs a, const EP ep, int S, int slot) {
  using D = Tc2<F>;
  using Raw = typename D::Raw;
  extern __shared__ __align__(16) __half tc2_xs[];  // [NP * 8][KRP]: pass p rows 8p + c: c < 4 hi of token 4p + c, else lo
  __shared__ float tc2_red[8][4 * NP];
  __shared__ float tc2_scl[4 * NP], tc2_inv[4 * NP];
  __shared__ int tc2_last;
  const int nb = a.ncols / D::QK, ntiles = (a.total_rows + kTc2Rows - 1) / kTc2Rows;
  const int s = static_cast<int>(blockIdx.x) % S, tb = static_cast<int>(blockIdx.x) / S, tstep = static_cast<int>(gridDim.x) / S;
  const int sb0 = (s * nb) / S, sb1 = ((s + 1) * nb) / S;
  const int KR = (sb1 - sb0) * D::QK, KRP = KR + 4;
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
  const int qp = (lane & 15) >> 2, t4 = lane & 3, h = lane >> 4;
  const int n = active_rows(a.hdr, a.rows, 4 * NP);
  const int nh = (sb1 - sb0) * D::HALVES;
  const int nt_b = tb < ntiles ? (ntiles - 1 - tb) / tstep + 1 : 0;  // this block's tiles
  const int ni = nt_b * nh;                                          // its (tile, half) items
  // the lane's A row of a tile (clamped: rows past the matrix compute garbage that is never stored), slice start
  auto row_ptr = [&](int tile) {
    const int r = min(tile * kTc2Rows + warp * 8 + t4 + 4 * h, a.total_rows - 1);
    int sg, lo;
    seg_of(a, r, sg, lo);
    return a.seg[sg].w + static_cast<int64_t>(lo) * a.seg[sg].row_bytes + static_cast<int64_t>(sb0) * D::BLOCK;
  };
  // load cursor: item li = (tile lt, half lh)
  int lt = tb, lh = 0;
  const uint8_t* lrow = ni > 0 ? row_ptr(lt) : a.seg[0].w;
  int nload = 0;
  auto load_next = [&](Raw& r) {
    if (PROBE != 2 || nload++ < kTc2Depth) D::load(lrow + (lh / D::HALVES) * D::BLOCK, lh % D::HALVES, qp, r);
    if (++lh == nh) {
      lh = 0, lt += tstep;
      if (lt < ntiles) lrow = row_ptr(lt);
    }
  };
  Raw rb[kTc2Depth];
#pragma unroll
  for (int k = 0; k < kTc2Depth; ++k)
    if (k < ni) load_next(rb[k]);
  // 1. activations of the slice: per-token amax -> power-of-two scale, then hi / lo fp16 rows (once per block)
  const float* xs0 = a.x + static_cast<int64_t>(sb0) * D::QK;
  {
    float am[4 * NP];
#pragma unroll
    for (int t = 0; t < 4 * NP; ++t) am[t] = 0.f;
    for (int k4 = threadIdx.x; k4 < KR / 4; k4 += kTc2Threads)
#pragma unroll
      for (int t = 0; t < 4 * NP; ++t)
        if (t < n) {
          const float4 v = __ldg(reinterpret_cast<const float4*>(xs0 + static_cast<int64_t>(t) * a.ldx) + k4);
          am[t] = fmaxf(am[t], fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w))));
        }
#pragma unroll
    for (int t = 0; t < 4 * NP; ++t) {
      am[t] = warp_max_pos_f32(am[t]);
      if (lane == 0) tc2_red[warp][t] = am[t];
    }
    __syncthreads();
    if (threadIdx.x < 4 * NP) {
      float m = 0.f;
#pragma unroll
      for (int w = 0; w < 8; ++w) m = fmaxf(m, tc2_red[w][threadIdx.x]);
      int e = 0;
      if (m > 0.f && isfinite(m)) frexpf(m, &e);  // m = f 2^e, f in [0.5, 1): m / 2^(e - 14) in [2^13, 2^14)
      e = max(min(e, 120), -110);
      tc2_scl[threadIdx.x] = ldexpf(1.f, e - 14);
      tc2_inv[threadIdx.x] = ldexpf(1.f, 14 - e);
    }
    __syncthreads();
    for (int k4 = threadIdx.x; k4 < KR / 4; k4 += kTc2Threads)
#pragma unroll
      for (int t = 0; t < 4 * NP; ++t) {
        float4 v = make_float4(0.f, 0.f, 0.f, 0.f);
        if (t < n) v = __ldg(reinterpret_cast<const float4*>(xs0 + static_cast<int64_t>(t) * a.ldx) + k4);
        const float inv = tc2_inv[t];
        const float y0 = v.x * inv, y1 = v.y * inv, y2 = v.z * inv, y3 = v.w * inv;  // exact (power of two)
        const __half2 h0 = __floats2half2_rn(y0, y1), h1 = __floats2half2_rn(y2, y3);
        const float2 f0 = __half22float2(h0), f1 = __half22float2(h1);
        const __half2 l0 = __floats2half2_rn(y0 - f0.x, y1 - f0.y), l1 = __floats2half2_rn(y2 - f1.x, y3 - f1.y);
        const int p = t >> 2, c = t & 3;
        uint2 uh, ul;
        uh.x = *reinterpret_cast<const uint32_t*>(&h0), uh.y = *reinterpret_cast<const uint32_t*>(&h1);
        ul.x = *reinterpret_cast<const uint32_t*>(&l0), ul.y = *reinterpret_cast<const uint32_t*>(&l1);
        *reinterpret_cast<uint2*>(tc2_xs + static_cast<int64_t>(8 * p + c) * KRP + 4 * k4) = uh;
        *reinterpret_cast<uint2*>(tc2_xs + static_cast<int64_t>(8 * p + 4 + c) * KRP + 4 * k4) = ul;
      }
    __syncthreads();
  }
  // 2. the items: compute cursor (tile ct, half ch)
  const int btok = t4 + 4 * h;                                   // B column of the lane
  const int src0 = 4 * qp + (lane & 1) + 16 * h, src1 = src0 + 2;  // A-row lanes of this lane's C rows
  const __half* xl = tc2_xs + static_cast<int64_t>(btok) * KRP;
  float* ws = g_tc2_ws[slot];
  float acc[NP][8];
  int ct = tb, ch = 0;
  auto step = [&](const Raw& cur) {
    if (ch == 0)
#pragma unroll
      for (int p = 0; p < NP; ++p)
#pragma unroll
        for (int i = 0; i < 8; ++i) acc[p][i] = 0.f;
    if constexpr (PROBE == 1) {
      uint32_t x = cur.d ^ cur.sh;
#pragma unroll
      for (int i = 0; i < 5; ++i) x ^= cur.ql[i] ^ cur.qh[i];
      acc[0][0] = __uint_as_float(__float_as_uint(acc[0][0]) ^ x ^ cur.sc[0] ^ cur.sc[1] ^ cur.sc[2]);
    } else {
    float sa_lo, sa_hi;
    D::scales(cur, qp, sa_lo, sa_hi);
    const float c0_lo = __shfl_sync(0xffffffffu, sa_lo, src0), c1_lo = __shfl_sync(0xffffffffu, sa_lo, src1);
    const float c0_hi = __shfl_sync(0xffffffffu, sa_hi, src0), c1_hi = __shfl_sync(0xffffffffu, sa_hi, src1);
    const __half* xb = xl + ch * D::KH;
#pragma unroll
    for (int hs = 0; hs < 2; ++hs) {
      Tc2Acc cs_acc[NP];
#pragma unroll
      for (int p = 0; p < NP; ++p) tc2_mma_zero(cs_acc[p]);
#pragma unroll
      for (int m2 = 0; m2 < 2; ++m2) {
        uint32_t a0, a1, a2, a3;
        D::frag(cur, qp, 2 * m2, hs, a0, a1);
        D::frag(cur, qp, 2 * m2 + 1, hs, a2, a3);
        Tc2A8 a8;
        tc2_prep_a8(a8, a0, a1, a2, a3);
        const int c = D::col(qp, 2 * m2, hs);
#pragma unroll
        for (int p = 0; p < NP; ++p) {
          const uint2 bb0 = *reinterpret_cast<const uint2*>(xb + static_cast<int64_t>(8 * p) * KRP + c);
          const uint2 bb1 = *reinterpret_cast<const uint2*>(xb + static_cast<int64_t>(8 * p) * KRP + c + 4);
          tc2_mma2_acc(cs_acc[p], a8, bb0.x, bb0.y, bb1.x, bb1.y);
        }
      }
      const float s0 = hs ? c0_hi : c0_lo, s1 = hs ? c1_hi : c1_lo;
#pragma unroll
      for (int p = 0; p < NP; ++p) {
        float cs[8];
        tc2_mma_unpack(cs, cs_acc[p]);
#pragma unroll
        for (int i = 0; i < 8; ++i) acc[p][i] = fmaf(cs[i], (i & 2) ? s1 : s0, acc[p][i]);
      }
    }
    }
    if (++ch < nh) return;
    // 3. tile ct done: the quadpairs' tiles (lanes L, L ^ 4, L ^ 8, L ^ 12 hold the same element), hi + lo, scale
    const int row0 = ct * kTc2Rows + warp * 8;
#pragma unroll
    for (int p = 0; p < NP; ++p)
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        acc[p][i] += __shfl_xor_sync(0xffffffffu, acc[p][i], 4);
        acc[p][i] += __shfl_xor_sync(0xffffffffu, acc[p][i], 8);
      }
    // C element i: row (L & 1) + (i & 2) + 4 h, column (i & 4) + (L & 2) + (i & 1); column c < 4 = hi of token c
    if (qp == 0)
#pragma unroll
      for (int p = 0; p < NP; ++p)
#pragma unroll
        for (int i = 0; i < 8; ++i) {
          if (i & 4) continue;
          const int r = row0 + (lane & 1) + (i & 2) + 4 * h, t = 4 * p + (lane & 2) + (i & 1);
          const float v = __fmul_rn(acc[p][i] + acc[p][i + 4], tc2_scl[t]);
          if (r < a.total_rows && t < n) {
            if (S == 1) {
              int sg, lo;
              seg_of(a, r, sg, lo);
              ep.store(a, sg, lo, t, v);
            } else {
              ws[(static_cast<int64_t>(s) * 8 + t) * a.total_rows + r] = v;
            }
          }
        }
    if (S > 1) {
      __syncthreads();
      if (threadIdx.x == 0) {
        __threadfence();
        tc2_last = atomicAdd(&g_tc2_cnt[slot][ct], 1u) == static_cast<unsigned>(S - 1);
      }
      __syncthreads();
      if (tc2_last) {
        __threadfence();
        for (int e = threadIdx.x; e < kTc2Rows * 4 * NP; e += kTc2Threads) {
          const int t = e / kTc2Rows, r = ct * kTc2Rows + e % kTc2Rows;
          if (r >= a.total_rows || t >= n) continue;
          float v = 0.f;
          for (int k = 0; k < S; ++k) v += __ldcg(ws + (static_cast<int64_t>(k) * 8 + t) * a.total_rows + r);
          int sg, lo;
          seg_of(a, r, sg, lo);
          ep.store(a, sg, lo, t, v);
        }
        if (threadIdx.x == 0) g_tc2_cnt[slot][ct] = 0u;
      }
    }
    ch = 0, ct += tstep;
  };
  // the ring: item i computes from rb[i % 3] and refills it with item i + 3
  for (int i = 0; i < ni; i += kTc2Depth) {
#pragma unroll
    for (int k = 0; k < kTc2Depth; ++k) {
      if (i + k < ni) {
        step(rb[k]);
        if (i + k + kTc2Depth < ni) load_next(rb[k]);
      }
    }
  }
}

// ---------------------------------------------------------------------------------------------------------------
// host side
inline bool tc2_supported(int type, int ncols, int total_rows) {
  if (type != T_Q6_K) return false;
  return ncols % 256 == 0 && total_rows % 8 == 0 && total_rows > 0;
}
// Slots are per device; a closed Engine returns its slot after close_runtime proved stream completion.
// The CUDA workspace arrays and kernel arithmetic are shared per device across sequential engine instances.
struct Tc2StreamSlot { int dev, slot; cudaStream_t stream; bool live; };
struct Tc2StreamPool { std::mutex mu; std::vector<Tc2StreamSlot> slots; };
inline Tc2StreamPool& tc2_stream_pool() { static Tc2StreamPool p; return p; }
int tc2_slot(cudaStream_t st) {
  int dev = 0; VX_CK(cudaGetDevice(&dev));
  auto& p = tc2_stream_pool();
  std::lock_guard<std::mutex> g(p.mu);
  for (const auto& item : p.slots)
    if (item.dev == dev && item.live && item.stream == st) return item.slot;
  for (auto& item : p.slots)
    if (item.dev == dev && !item.live) { item.stream = st; item.live = true; return item.slot; }
  int n = 0;
  for (const auto& item : p.slots) if (item.dev == dev) ++n;
  if (n >= kTc2Slots) ::vx::fail("tc2: more than {} live streams on device {}", kTc2Slots, dev);
  p.slots.push_back({dev, n, st, true});
  return n;
}
void tc2_release_slot(int dev, cudaStream_t st) noexcept {
  auto& p = tc2_stream_pool();
  std::lock_guard<std::mutex> g(p.mu);
  for (auto& item : p.slots)
    if (item.dev == dev && item.live && item.stream == st) { item.live = false; return; }
}
// per kernel instance and device: the dynamic shared-memory opt-in (raised to the largest size asked; the first call
// per shape must come before graph capture) and the resident blocks per SM at that size
template <int F, int NP, class EP, int PROBE = 0>
inline int tc2_prepare(size_t smem) {
#if defined(CX_ARCH_PACK_AMPERE)
  (void)smem;
  return 1;
#else
  struct Rec { size_t smem; int bps; };
  static std::mutex mu;
  static std::vector<std::pair<int, Rec>> recs;  // (device, last size, its blocks per SM)
  int dev = 0;
  VX_CK(cudaGetDevice(&dev));
  std::lock_guard<std::mutex> g(mu);
  size_t opt = 0;
  for (auto& e : recs)
    if (e.first == dev) {
      if (e.second.smem == smem) return e.second.bps;
      opt = std::max(opt, e.second.smem);
    }
  if (smem > 48 * 1024 && smem > opt)
    VX_CK(cudaFuncSetAttribute(tc2_kernel<F, NP, EP, PROBE>, cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(smem)));
  int bps = 0;
  VX_CK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&bps, tc2_kernel<F, NP, EP, PROBE>, kTc2Threads, smem));
  bps = std::max(bps, 1);
  recs.push_back({dev, {smem, bps}});
  return bps;
#endif
}
template <int F, class EP = EpStore, int PROBE = 0>
inline void tc2_launch_f(const GemvArgs& a, int T, cudaStream_t st, const EP& ep = EP{}) {
#if defined(CX_ARCH_PACK_AMPERE)
  (void)a; (void)T; (void)st; (void)ep;
#else
  if constexpr (Tc2Ok<F>::value) {
    using D = Tc2<F>;
    const int np = T > 4 ? 2 : 1;
    const int S = tc2_splits(a.ncols, a.total_rows, D::QK, np);
    const int ntiles = (a.total_rows + kTc2Rows - 1) / kTc2Rows;
    const int slot = S > 1 ? tc2_slot(st) : 0;
    if (S > 1 && (ntiles > kTc2MaxTiles || static_cast<int64_t>(S) * 8 * a.total_rows > kTc2WsFloats))
      ::vx::fail("tc2: split scratch too small ({} tiles, S {}, rows {})", ntiles, S, a.total_rows);
    const size_t smem = tc2_smem(a.ncols, D::QK, S, np);
    const int bps = np == 1 ? tc2_prepare<F, 1, EP, PROBE>(smem) : tc2_prepare<F, 2, EP, PROBE>(smem);
    const int bps_run = tc2_bps_cap_tls() > 0 && tc2_bps_cap_tls() < bps ? tc2_bps_cap_tls() : bps;  // optional blocks-per-SM cap for R2-6
    const int per_s = std::min(ntiles, std::max(1, bps_run * tc2_sms() / S));  // resident blocks of each K slice
    const int grid = per_s * S;
    if (np == 1) tc2_kernel<F, 1, EP, PROBE><<<grid, kTc2Threads, smem, st>>>(a, ep, S, slot);
    else tc2_kernel<F, 2, EP, PROBE><<<grid, kTc2Threads, smem, st>>>(a, ep, S, slot);
  }
#endif
}
inline void launch_tc2(int type, const GemvArgs& a, int T, cudaStream_t st) {
  if (type == T_Q6_K) tc2_launch_f<T_Q6_K>(a, T, st);
}
template <class EP>
inline void launch_tc2_ep(int type, const GemvArgs& a, int T, const EP& ep, cudaStream_t st) {
  if (type == T_Q6_K) tc2_launch_f<T_Q6_K, EP>(a, T, st, ep);
}

}  // namespace vx::kern::dense
