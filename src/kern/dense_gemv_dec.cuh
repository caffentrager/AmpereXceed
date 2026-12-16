#pragma once
// Dense-track GEMV v2: batch-invariant GEMV over raw GGUF blocks with
// fp32 activations and exact weights - every weight is the bit pattern src/quant/dequant.cpp (ggml's formulas) gives,
// products and sums are fp32 in a fixed order. No activation quantization: lossless weight decode (same math as the
// reference up to fp32 summation order, verified against an fp64 reference).
//
// Target SASS (per weight and lane, T = window rows): a few integer ops to pull the code out of its word (SIMD within
// a register: 4 codes per LOP3), PRMT + FADD to turn a code byte into an exact float (0x4B000000 | b = 2^23 + b), one
// FMUL (FSUB) for the ggml scale (min), then T FFMA. x is read once per 4 columns per window row and reused for the
// RW output rows a warp owns. Weights are read with wide loads (64 / 128-bit where the block alignment allows,
// funnel-shifted 32-bit words for the 2-byte aligned Q6_K / Q8_0 blocks), all loads of a step issued before use.
//
// Layout of the work ("wide" kernel): a warp owns RW output rows and walks the input in steps of SC columns
// (SC = 32 lanes x E weights). Lane l always takes the same E columns of a step (format-specific map, chosen so that
// its code bytes are contiguous). KS warps of a block split the steps of the same rows (warp ks takes steps ks, ks+KS,
// ...); their partial sums meet in shared memory and are added in ks order. Summation order of an output row:
// lane-local (steps ascending, 4-column groups ascending, columns ascending) -> xor butterfly over 32 lanes -> ks
// ascending. It depends on (format, K, KS) only - never on how many rows the window has.
// The "narrow" kernel serves short rows (K < SC or K % SC != 0): LPR lanes per row, lanes take units li, li + LPR, ...
//
// Borrowed: the warp-per-row split + xor-tree combine of llama.cpp mmvq / dmmv (ggml-cuda, MIT (c) 2023-2026 The ggml
// authors) as carried by Strata (8183c6b6, MIT (c) 2026 Niko1221 and the Strata contributors) and kern/gemv.cuh; the 16-entry PRMT table lookup idea of llama.cpp
// get_int_from_table_16 (ggml-cuda vecdotq.cuh, MIT) - rewritten here (selector bit 3 handled by a third PRMT);
// the 0x4B000000 exact int -> float trick (IEEE-754 2^23 + byte bias). Formulas: ggml dequantize_row_*.
#include <algorithm>
#include <atomic>
#include <cstdlib>

#include "core/error.h"
#include "kern/fitq_kernels.cuh"
#include "kern/gemv.cuh"

namespace vx::kern::dense {

// ---------------------------------------------------------------------------------------------------------------
// exact small-integer -> float: byte k of w (0..255) as a float, via 2^23 + b
__device__ __forceinline__ float u8f(uint32_t w, int k) {
  return __int_as_float(__byte_perm(w, 0x4B000000u, 0x7540u | static_cast<uint32_t>(k))) - 8388608.f;
}
// byte k of w minus `bias` (exact: the result is a small integer)
template <int BIAS>
__device__ __forceinline__ float u8f_minus(uint32_t w, int k) {
  return __int_as_float(__byte_perm(w, 0x4B000000u, 0x7540u | static_cast<uint32_t>(k))) - (8388608.f + static_cast<float>(BIAS));
}
// 8 bytes at a 2-byte aligned address as two words (aligned loads + funnel shift; only reads past p + 8 when unaligned)
__device__ __forceinline__ uint2 ld8_unal(const uint8_t* p) {
  const uintptr_t a = reinterpret_cast<uintptr_t>(p);
  const uint32_t* q = reinterpret_cast<const uint32_t*>(a & ~uintptr_t(3));
  const uint32_t sh = static_cast<uint32_t>(a & 3) * 8;
  const uint32_t x0 = wld(q), x1 = wld(q + 1), x2 = sh ? wld(q + 2) : 0u;
  return make_uint2(__funnelshift_r(x0, x1, sh), __funnelshift_r(x1, x2, sh));
}
// 4 bytes at a 2-byte aligned address as one word (aligned loads + funnel shift; only reads past p + 4 when unaligned)
__device__ __forceinline__ uint32_t ld4_unal(const uint8_t* p) {
  const uintptr_t a = reinterpret_cast<uintptr_t>(p);
  const uint32_t* q = reinterpret_cast<const uint32_t*>(a & ~uintptr_t(3));
  const uint32_t sh = static_cast<uint32_t>(a & 3) * 8;
  const uint32_t x0 = wld(q), x1 = sh ? wld(q + 1) : 0u;
  return __funnelshift_r(x0, x1, sh);
}
// 16-bit little-endian value at a 2-byte aligned address
__device__ __forceinline__ uint32_t ld16_al2(const uint8_t* p) {
  const uintptr_t a = reinterpret_cast<uintptr_t>(p);
  const uint32_t w = wld(reinterpret_cast<const uint32_t*>(a & ~uintptr_t(3)));
  return (w >> ((a & 2) * 8)) & 0xffffu;
}
__device__ __forceinline__ float byte_i8f(uint32_t w, int k) {  // signed byte k of w as float (exact)
  return u8f_minus<128>(w ^ 0x80808080u, k);
}

// ---------------------------------------------------------------------------------------------------------------
// Per-format decoders for the wide kernel (v2b: every lane-dependent offset, shift and selector is computed once per
// kernel in a Lane record, so a step is only loads + decode + FMA). Each decoder has:
//   E (weights per lane per step), SC = 32 E (columns per step), STEP_BYTES (bytes of one row per step), G = E / 4,
//   Lane (per-lane constants incl. col[g] = first column of 4-column group g inside the step), Raw / Sc registers,
//   load(p = row + step * STEP_BYTES, L, raw), scales(raw, L, sc), dec4(raw, sc, L, g, w[4]) = the 4 exact weights.
// Row starts and STEP_BYTES are multiples of 4 for every (format, K) served (checked by gemv2_supported), so the
// alignment of a lane's bytes inside a step is the same in every step and every row of a matrix.
template <int F> struct Dec;

// byte (selector sel = 0x7540 | k) of w as a float, minus BIAS: exact small integer
template <int BIAS>
__device__ __forceinline__ float sel_f(uint32_t w, uint32_t sel) {
  return __int_as_float(__byte_perm(w, 0x4B000000u, sel)) - (8388608.f + static_cast<float>(BIAS));
}
// aligned 3-word load + funnel shift: 8 bytes at (p + off_al + sh / 8) with off_al 4-aligned, sh in {0, 8, 16, 24}
__device__ __forceinline__ uint2 ld8_sh(const uint8_t* p, int off_al, uint32_t sh) {
  const uint32_t* q = reinterpret_cast<const uint32_t*>(p + off_al);
  const uint32_t x0 = wld(q), x1 = wld(q + 1), x2 = sh ? wld(q + 2) : 0u;
  return make_uint2(__funnelshift_r(x0, x1, sh), __funnelshift_r(x1, x2, sh));
}

template <> struct Dec<T_BF16> {
  static constexpr int E = 8, SC = 256, STEP_BYTES = 512, G = 2;
  struct Lane { int off; int col[G]; };
  struct Raw { uint4 v; };
  struct Sc {};
  static __device__ __forceinline__ Lane lane_init(int lane) { return {16 * lane, {8 * lane, 8 * lane + 4}}; }
  static __device__ __forceinline__ void load(const uint8_t* p, const Lane& L, Raw& r) { r.v = wld(reinterpret_cast<const uint4*>(p + L.off)); }
  static __device__ __forceinline__ void scales(const Raw&, const Lane&, Sc&) {}
  static __device__ __forceinline__ void dec4(const Raw& r, const Sc&, const Lane&, int g, float (&w)[4]) {
    const uint32_t a = g ? r.v.z : r.v.x, b = g ? r.v.w : r.v.y;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    const float2 b0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&a));
    const float2 b1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&b));
    w[0] = b0.x, w[1] = b0.y, w[2] = b1.x, w[3] = b1.y;
#else
    w[0] = __uint_as_float(a << 16), w[1] = __uint_as_float(a & 0xffff0000u);
    w[2] = __uint_as_float(b << 16), w[3] = __uint_as_float(b & 0xffff0000u);
#endif
  }
};

template <> struct Dec<T_F32> {
  static constexpr int E = 8, SC = 256, STEP_BYTES = 1024, G = 2;
  struct Lane { int off; int col[G]; };
  struct Raw { float4 a, b; };
  struct Sc {};
  static __device__ __forceinline__ Lane lane_init(int lane) { return {32 * lane, {8 * lane, 8 * lane + 4}}; }
  static __device__ __forceinline__ void load(const uint8_t* p, const Lane& L, Raw& r) {
    const float4* q = reinterpret_cast<const float4*>(p + L.off);
    r.a = wld(q), r.b = wld(q + 1);
  }
  static __device__ __forceinline__ void scales(const Raw&, const Lane&, Sc&) {}
  static __device__ __forceinline__ void dec4(const Raw& r, const Sc&, const Lane&, int g, float (&w)[4]) {
    const float4 v = g ? r.b : r.a;
    w[0] = v.x, w[1] = v.y, w[2] = v.z, w[3] = v.w;
  }
};

// Q8_0: 34-byte blocks of 32 (fp16 d, 32 x int8). Step = 8 blocks; lane = (block b = a / 4, bytes 8 (a % 4) .. + 8).
template <> struct Dec<T_Q8_0> {
  static constexpr int E = 8, SC = 256, STEP_BYTES = 272, G = 2;
  struct Lane { int q_al, d_al; uint32_t q_sh, d_sh; int col[G]; };
  struct Raw { uint2 q; uint32_t d; };
  struct Sc { float d; };
  static __device__ __forceinline__ Lane lane_init(int lane) {
    const int b = lane >> 2, pp = lane & 3;
    const int od = 34 * b, oq = 34 * b + 2 + 8 * pp;
    const int c = 32 * b + 8 * pp;
    return {oq & ~3, od & ~3, static_cast<uint32_t>(oq & 3) * 8, static_cast<uint32_t>(od & 3) * 8, {c, c + 4}};
  }
  static __device__ __forceinline__ void load(const uint8_t* p, const Lane& L, Raw& r) {
    r.q = ld8_sh(p, L.q_al, L.q_sh);
    r.d = wld(reinterpret_cast<const uint32_t*>(p + L.d_al)) >> L.d_sh;
  }
  static __device__ __forceinline__ void scales(const Raw& r, const Lane&, Sc& s) { s.d = f16f(r.d & 0xffffu); }
  static __device__ __forceinline__ void dec4(const Raw& r, const Sc& s, const Lane&, int g, float (&w)[4]) {
    const uint32_t v = (g ? r.q.y : r.q.x) ^ 0x80808080u;
#pragma unroll
    for (int k = 0; k < 4; ++k) w[k] = __fmul_rn(u8f_minus<128>(v, k), s.d);  // ggml: x * d
  }
};

// Q4_K / Q5_K scale + min of sub-block j (0..7) from the 12 packed bytes (ggml get_scale_min_k4), branch-free;
// sel = 0x4440 | (j & 3) picks byte j & 3 of a word.
__device__ __forceinline__ void k4_scale_min(uint32_t sel, bool hi, uint32_t s0, uint32_t s1, uint32_t s2, uint32_t& sc, uint32_t& mn) {
  const uint32_t b0 = __byte_perm(s0, 0, sel), b1 = __byte_perm(s1, 0, sel), b2 = __byte_perm(s2, 0, sel);
  sc = hi ? ((b2 & 0xfu) | ((b0 >> 6) << 4)) : (b0 & 63u);
  mn = hi ? ((b2 >> 4) | ((b1 >> 6) << 4)) : (b1 & 63u);
}
// Lane constants shared by Q4_K / Q5_K: 16 lanes per super-block, lane a' takes code bytes 8 a' .. + 8: sub-block
// j = a' / 4 (columns 64 j + 8 (a' % 4) + (0..7): low nibbles, sub-block 2 j; + 32: high nibbles, sub-block 2 j + 1)
struct KLane {
  int sb, qs_off, qh_off;
  uint32_t sel0, sel1;  // byte selectors of sub-blocks 2 j, 2 j + 1
  bool hi;              // 2 j >= 4
  int bit0;             // Q5_K: bit 2 j of qh
  int col[4];
};
__device__ __forceinline__ KLane klane(int lane, int sb_bytes, int qs_base) {
  KLane L;
  const int a = lane & 15, j = a >> 2, l0 = 8 * (a & 3);
  L.sb = (lane >> 4) * sb_bytes;
  L.qs_off = L.sb + qs_base + 8 * a;
  L.qh_off = L.sb + 16 + l0;
  L.sel0 = 0x4440u | static_cast<uint32_t>((2 * j) & 3);
  L.sel1 = 0x4440u | static_cast<uint32_t>((2 * j + 1) & 3);
  L.hi = 2 * j >= 4;
  L.bit0 = 2 * j;
  const int c = 256 * (lane >> 4) + 64 * j + l0;
  L.col[0] = c, L.col[1] = c + 4, L.col[2] = c + 32, L.col[3] = c + 36;
  return L;
}
__device__ __forceinline__ void k_scales(const uint4& h, const KLane& L, float& d0, float& m0, float& d1, float& m1) {
  const float d = f16f(h.x & 0xffffu), mn = f16f(h.x >> 16);
  uint32_t sc, m;
  k4_scale_min(L.sel0, L.hi, h.y, h.z, h.w, sc, m);
  d0 = __fmul_rn(d, static_cast<float>(sc)), m0 = __fmul_rn(mn, static_cast<float>(m));
  k4_scale_min(L.sel1, L.hi, h.y, h.z, h.w, sc, m);
  d1 = __fmul_rn(d, static_cast<float>(sc)), m1 = __fmul_rn(mn, static_cast<float>(m));
}

// Q4_K: 144-byte super-blocks of 256 (d, dmin, 12 scale bytes, 128 code bytes), 16-byte aligned. Step = 2.
template <> struct Dec<T_Q4_K> {
  static constexpr int E = 16, SC = 512, STEP_BYTES = 288, G = 4;
  using Lane = KLane;
  struct Raw { uint4 h; uint2 q; };
  struct Sc { float d0, m0, d1, m1; };
  static __device__ __forceinline__ Lane lane_init(int lane) { return klane(lane, 144, 16); }
  static __device__ __forceinline__ void load(const uint8_t* p, const Lane& L, Raw& r) {
    r.h = wld(reinterpret_cast<const uint4*>(p + L.sb));
    r.q = wld(reinterpret_cast<const uint2*>(p + L.qs_off));
  }
  static __device__ __forceinline__ void scales(const Raw& r, const Lane& L, Sc& s) { k_scales(r.h, L, s.d0, s.m0, s.d1, s.m1); }
  static __device__ __forceinline__ void dec4(const Raw& r, const Sc& s, const Lane&, int g, float (&w)[4]) {
    const uint32_t v = (g & 1) ? r.q.y : r.q.x;
    const uint32_t q = g >= 2 ? (v >> 4) & 0x0f0f0f0fu : v & 0x0f0f0f0fu;
    const float d = g >= 2 ? s.d1 : s.d0, m = g >= 2 ? s.m1 : s.m0;
#pragma unroll
    for (int k = 0; k < 4; ++k) w[k] = __fsub_rn(__fmul_rn(d, u8f(q, k)), m);
  }
};

// Q5_K: 176-byte super-blocks (d, dmin, 12 scale bytes, qh[32], qs[128]); the fifth bit of column 64 j + l is bit 2 j
// (low nibble) / 2 j + 1 (high nibble) of qh[l].
template <> struct Dec<T_Q5_K> {
  static constexpr int E = 16, SC = 512, STEP_BYTES = 352, G = 4;
  using Lane = KLane;
  struct Raw { uint4 h; uint2 q, qh; };
  struct Sc { float d0, m0, d1, m1; };
  static __device__ __forceinline__ Lane lane_init(int lane) { return klane(lane, 176, 48); }
  static __device__ __forceinline__ void load(const uint8_t* p, const Lane& L, Raw& r) {
    r.h = wld(reinterpret_cast<const uint4*>(p + L.sb));
    r.qh = wld(reinterpret_cast<const uint2*>(p + L.qh_off));
    r.q = wld(reinterpret_cast<const uint2*>(p + L.qs_off));
  }
  static __device__ __forceinline__ void scales(const Raw& r, const Lane& L, Sc& s) { k_scales(r.h, L, s.d0, s.m0, s.d1, s.m1); }
  static __device__ __forceinline__ void dec4(const Raw& r, const Sc& s, const Lane& L, int g, float (&w)[4]) {
    const uint32_t v = (g & 1) ? r.q.y : r.q.x, h = (g & 1) ? r.qh.y : r.qh.x;
    const uint32_t lo = g >= 2 ? (v >> 4) & 0x0f0f0f0fu : v & 0x0f0f0f0fu;
    const uint32_t q = lo | (((h >> (L.bit0 + (g >= 2 ? 1 : 0))) & 0x01010101u) << 4);
    const float d = g >= 2 ? s.d1 : s.d0, m = g >= 2 ? s.m1 : s.m0;
#pragma unroll
    for (int k = 0; k < 4; ++k) w[k] = __fsub_rn(__fmul_rn(d, u8f(q, k)), m);
  }
};

// Q6_K: 210-byte super-blocks (ql[128], qh[64], int8 scales[16], fp16 d), 2-byte aligned. 16 lanes per super-block:
// lane a' -> half n = a' / 8, o = 8 (a' % 8): columns 128 n + o + (0..7) (low nibbles of ql[64 n + o ..]) and
// 128 n + 64 + o + (0..7) (high nibbles); the two high bits come from qh[32 n + o % 32 ..] at bit 0/4 (o < 32) or 2/6.
// The second super-block of a step starts 2 bytes past a word: its lanes read funnel-shifted words (sh = 16).
template <> struct Dec<T_Q6_K> {
  static constexpr int E = 16, SC = 512, STEP_BYTES = 420, G = 4;
  struct Lane { int ql_al, qh_al, sc_al, d_al; uint32_t sh, d_sh, sel_sc; int hs; int col[G]; };
  struct Raw { uint2 ql, qh, sc; uint32_t d; };
  struct Sc { float s0, s1; };
  static __device__ __forceinline__ Lane lane_init(int lane) {
    Lane L;
    const int sb = 210 * (lane >> 4), a = lane & 15, n = a >> 3, o = 8 * (a & 7);
    const int oql = sb + 64 * n + o, oqh = sb + 128 + 32 * n + (o & 31), osc = sb + 192 + 8 * n, od = sb + 208;
    L.ql_al = oql & ~3, L.qh_al = oqh & ~3, L.sc_al = osc & ~3, L.d_al = od & ~3;
    L.sh = static_cast<uint32_t>(oql & 3) * 8;  // same for ql, qh, sc (all offsets inside a super-block are 0 mod 4)
    L.d_sh = static_cast<uint32_t>(od & 3) * 8;
    L.sel_sc = 0x7540u | static_cast<uint32_t>(o >> 4);  // scale byte of the low columns (word x); high: word y
    L.hs = o >= 32 ? 2 : 0;
    const int c = 256 * (lane >> 4) + 128 * n + o;
    L.col[0] = c, L.col[1] = c + 4, L.col[2] = c + 64, L.col[3] = c + 68;
    return L;
  }
  static __device__ __forceinline__ void load(const uint8_t* p, const Lane& L, Raw& r) {
    r.ql = ld8_sh(p, L.ql_al, L.sh);
    r.qh = ld8_sh(p, L.qh_al, L.sh);
    r.sc = ld8_sh(p, L.sc_al, L.sh);
    r.d = wld(reinterpret_cast<const uint32_t*>(p + L.d_al)) >> L.d_sh;
  }
  static __device__ __forceinline__ void scales(const Raw& r, const Lane& L, Sc& s) {
    const float d = f16f(r.d & 0xffffu);
    s.s0 = __fmul_rn(d, sel_f<128>(r.sc.x ^ 0x80808080u, L.sel_sc));
    s.s1 = __fmul_rn(d, sel_f<128>(r.sc.y ^ 0x80808080u, L.sel_sc));
  }
  static __device__ __forceinline__ void dec4(const Raw& r, const Sc& s, const Lane& L, int g, float (&w)[4]) {
    const uint32_t v = (g & 1) ? r.ql.y : r.ql.x, h = (g & 1) ? r.qh.y : r.qh.x;
    const uint32_t lo = g >= 2 ? (v >> 4) & 0x0f0f0f0fu : v & 0x0f0f0f0fu;
    const uint32_t q = lo | (((h >> (L.hs + (g >= 2 ? 4 : 0))) & 0x03030303u) << 4);
    const float sc = g >= 2 ? s.s1 : s.s0;
#pragma unroll
    for (int k = 0; k < 4; ++k) w[k] = __fmul_rn(sc, u8f_minus<32>(q, k));
  }
};

// IQ4_XS: 136-byte super-blocks (fp16 d, scales_h u16, scales_l[4], qs[128]), 8-byte aligned. 16 lanes per
// super-block: lane a' -> sub-block ib = a' / 2, p = a' % 2: code bytes qs[16 ib + 8 p ..+8]: low nibbles = columns
// 32 ib + 8 p + (0..7), high nibbles = 32 ib + 16 + 8 p + (0..7). Value = d (ls - 32) kvalues_iq4nl[code].
// The 16-entry table is held as 4 words of (value + 128) bytes; PRMT looks 4 codes up at a time.
struct Iq4Table { uint32_t t0, t1, t2, t3; };
__device__ __forceinline__ Iq4Table iq4_table() {
  // kvalues_iq4nl = {-127,-104,-83,-65,-49,-35,-22,-10,1,13,25,38,53,69,89,113} + 128, little-endian bytes
  return {0x3F2D1801u, 0x766A5D4Fu, 0xA6998D81u, 0xF1D9C5B5u};
}
// 4 consecutive nibbles of v (bits 0..15) -> 4 table bytes (value + 128), in nibble order
__device__ __forceinline__ uint32_t iq4_look4(const Iq4Table& t, uint32_t v) {
  const uint32_t idx = v & 0x7777u;
  const uint32_t lo = __byte_perm(t.t0, t.t1, idx), hi = __byte_perm(t.t2, t.t3, idx);
  return __byte_perm(lo, hi, 0x3210u | ((v & 0x8888u) >> 1));
}
template <> struct Dec<T_IQ4_XS> {
  static constexpr int E = 16, SC = 512, STEP_BYTES = 272, G = 4;
  struct Lane { int sb, q_off; uint32_t sh_l, sh_h; int col[G]; };
  struct Raw { uint2 h, q; };
  struct Sc { float dl; };
  static __device__ __forceinline__ Lane lane_init(int lane) {
    Lane L;
    const int a = lane & 15, ib = a >> 1, pp = a & 1;
    L.sb = 136 * (lane >> 4);
    L.q_off = L.sb + 8 + 16 * ib + 8 * pp;
    L.sh_l = static_cast<uint32_t>(8 * (ib >> 1) + 4 * (ib & 1));
    L.sh_h = static_cast<uint32_t>(2 * ib);
    const int c = 256 * (lane >> 4) + 32 * ib + 8 * pp;
    L.col[0] = c, L.col[1] = c + 4, L.col[2] = c + 16, L.col[3] = c + 20;
    return L;
  }
  static __device__ __forceinline__ void load(const uint8_t* p, const Lane& L, Raw& r) {
    r.h = wld(reinterpret_cast<const uint2*>(p + L.sb));
    r.q = wld(reinterpret_cast<const uint2*>(p + L.q_off));
  }
  static __device__ __forceinline__ void scales(const Raw& r, const Lane& L, Sc& s) {
    const float d = f16f(r.h.x & 0xffffu);
    const int ls = static_cast<int>(((r.h.y >> L.sh_l) & 0xfu) | (((r.h.x >> (16 + L.sh_h)) & 3u) << 4));
    s.dl = __fmul_rn(d, static_cast<float>(ls - 32));
  }
  static __device__ __forceinline__ void dec4(const Raw& r, const Sc& s, const Lane&, int g, float (&w)[4]) {
    const Iq4Table t = iq4_table();
    const uint32_t v = (g & 1) ? r.q.y : r.q.x;
    // bytes b0..b3 of v hold (lo, hi) nibble pairs; look up all 8 nibbles, then split low / high codes
    const uint32_t a = iq4_look4(t, v), b = iq4_look4(t, v >> 16);  // a = [lo0 hi0 lo1 hi1], b = [lo2 hi2 lo3 hi3]
    const uint32_t q = g >= 2 ? __byte_perm(a, b, 0x7531u) : __byte_perm(a, b, 0x6420u);
#pragma unroll
    for (int k = 0; k < 4; ++k) w[k] = __fmul_rn(s.dl, u8f_minus<128>(q, k));
  }
};

// IQ4_NL (wide decoder for MTP drafter experts on gate / up v2): 18-byte blocks of 32 (fp16 d, qs[16]: low
// nibble = value j, high nibble = value 16 + j), IQ4_XS's 16-entry table. A 512-value step = 16 blocks (288 bytes); lane
// l takes block l / 2, bytes 8 (l & 1) .. + 7 of its qs - IQ4_XS's lane shape and lookups, with the block's d as the only
// scale (d x table value is exact in fp32). The blocks are 18 bytes, so half the lanes' qs / d sit 2 mod 4: aligned
// words + funnel shift (Q8_0's loads). Not in WideOk (dense gemv2 keeps its kernels for IQ4_NL).
template <> struct Dec<T_IQ4_NL> {
  static constexpr int E = 16, SC = 512, STEP_BYTES = 288, G = 4;
  struct Lane { int q_al, d_al; uint32_t q_sh, d_sh; int col[G]; };
  struct Raw { uint2 q; uint32_t d; };
  struct Sc { float dl; };
  static __device__ __forceinline__ Lane lane_init(int lane) {
    const int b = lane >> 1, pp = lane & 1;
    const int od = 18 * b, oq = 18 * b + 2 + 8 * pp;
    const int c = 32 * b + 8 * pp;
    return {oq & ~3, od & ~3, static_cast<uint32_t>(oq & 3) * 8, static_cast<uint32_t>(od & 3) * 8, {c, c + 4, c + 16, c + 20}};
  }
  static __device__ __forceinline__ void load(const uint8_t* p, const Lane& L, Raw& r) {
    r.q = ld8_sh(p, L.q_al, L.q_sh);
    r.d = wld(reinterpret_cast<const uint32_t*>(p + L.d_al)) >> L.d_sh;
  }
  static __device__ __forceinline__ void scales(const Raw& r, const Lane&, Sc& s) { s.dl = f16f(r.d & 0xffffu); }
  static __device__ __forceinline__ void dec4(const Raw& r, const Sc& s, const Lane&, int g, float (&w)[4]) {
    const Iq4Table t = iq4_table();
    const uint32_t v = (g & 1) ? r.q.y : r.q.x;
    const uint32_t a = iq4_look4(t, v), b = iq4_look4(t, v >> 16);  // a = [lo0 hi0 lo1 hi1], b = [lo2 hi2 lo3 hi3]
    const uint32_t q = g >= 2 ? __byte_perm(a, b, 0x7531u) : __byte_perm(a, b, 0x6420u);
#pragma unroll
    for (int k = 0; k < 4; ++k) w[k] = __fmul_rn(s.dl, u8f_minus<128>(q, k));
  }
};

__device__ __forceinline__ Iq4Table nvfp4_table() {
  // 2 * E2M1 = {0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12} + 128, little-endian bytes
  return {0x83828180u, 0x8c888684u, 0x7d7e7f80u, 0x74787a7cu};
}

template <> struct Dec<T_MXFP4> {
  static constexpr int E = 16, SC = 512, STEP_BYTES = 272, G = 4;
  struct Lane { int q_al, d_al; uint32_t q_sh, d_sh; int col[G]; };
  struct Raw { uint2 q; uint32_t d; };
  struct Sc { float d; };
  static __device__ __forceinline__ Lane lane_init(int lane) {
    const int b = lane >> 1, pp = lane & 1;
    const int od = 17 * b, oq = 17 * b + 1 + 8 * pp;
    const int c = 32 * b + 8 * pp;
    return {oq & ~3, od & ~3, static_cast<uint32_t>(oq & 3) * 8, static_cast<uint32_t>(od & 3) * 8, {c, c + 4, c + 16, c + 20}};
  }
  static __device__ __forceinline__ void load(const uint8_t* p, const Lane& L, Raw& r) {
    r.q = ld8_sh(p, L.q_al, L.q_sh);
    r.d = wld(reinterpret_cast<const uint32_t*>(p + L.d_al)) >> L.d_sh;
  }
  static __device__ __forceinline__ void scales(const Raw& r, const Lane&, Sc& s) {
    s.d = quant::nvfp::ue8m0_to_f32_half(static_cast<uint8_t>(r.d & 0xffu));
  }
  static __device__ __forceinline__ void dec4(const Raw& r, const Sc& s, const Lane&, int g, float (&w)[4]) {
    const Iq4Table t = nvfp4_table();
    const uint32_t v = (g & 1) ? r.q.y : r.q.x;
    const uint32_t a = iq4_look4(t, v), b = iq4_look4(t, v >> 16);
    const uint32_t q = g >= 2 ? __byte_perm(a, b, 0x7531u) : __byte_perm(a, b, 0x6420u);
#pragma unroll
    for (int k = 0; k < 4; ++k) w[k] = __fmul_rn(s.d, u8f_minus<128>(q, k));
  }
};

template <> struct Dec<T_NVFP4> {
  static constexpr int E = 16, SC = 512, STEP_BYTES = 288, G = 4;
  struct Lane { int q_al, d_al; uint32_t q_sh, d_sh; int col[G]; };
  struct Raw { uint2 q; uint32_t d; };
  struct Sc { float s0, s1; };
  static __device__ __forceinline__ Lane lane_init(int lane) {
    const int b = lane >> 1, pp = lane & 1;
    const int od = 18 * b, oq = 18 * b + 2 + 8 * pp;
    const int c = 32 * b + 8 * pp;
    return {oq & ~3, od & ~3, static_cast<uint32_t>(oq & 3) * 8, static_cast<uint32_t>(od & 3) * 8, {c, c + 4, c + 16, c + 20}};
  }
  static __device__ __forceinline__ void load(const uint8_t* p, const Lane& L, Raw& r) {
    r.q = ld8_sh(p, L.q_al, L.q_sh);
    r.d = wld(reinterpret_cast<const uint32_t*>(p + L.d_al)) >> L.d_sh;
  }
  static __device__ __forceinline__ void scales(const Raw& r, const Lane&, Sc& s) {
    s.s0 = __fmul_rn(quant::nvfp::e4m3_to_f32(static_cast<uint8_t>(r.d & 0xffu)), 0.5f);
    s.s1 = __fmul_rn(quant::nvfp::e4m3_to_f32(static_cast<uint8_t>((r.d >> 8) & 0xffu)), 0.5f);
  }
  static __device__ __forceinline__ void dec4(const Raw& r, const Sc& s, const Lane&, int g, float (&w)[4]) {
    const Iq4Table t = nvfp4_table();
    const uint32_t v = (g & 1) ? r.q.y : r.q.x;
    const uint32_t a = iq4_look4(t, v), b = iq4_look4(t, v >> 16);
    const uint32_t q = g >= 2 ? __byte_perm(a, b, 0x7531u) : __byte_perm(a, b, 0x6420u);
    const float sc = g >= 2 ? s.s1 : s.s0;
#pragma unroll
    for (int k = 0; k < 4; ++k) w[k] = __fmul_rn(sc, u8f_minus<128>(q, k));
  }
};

template <> struct Dec<T_NVFP3> {
  static constexpr int E = 16, SC = 512, STEP_BYTES = 224, G = 4;
  struct Lane { int b_off, pp; int col[G]; };
  struct Raw { uint32_t d, L, H; };
  struct Sc { float sc; };
  static __device__ __forceinline__ Lane lane_init(int lane) {
    const int b = lane >> 1, pp = lane & 1;
    const int c = 32 * b + 16 * pp;
    return {14 * b, pp, {c, c + 4, c + 8, c + 12}};
  }
  static __device__ __forceinline__ void load(const uint8_t* p, const Lane& L, Raw& r) {
    const uint8_t* blk = p + L.b_off;
    r.d = ld16_al2(blk);
    const uint2 lh = ld8_unal(blk + 2 + 4 * L.pp);
    r.L = lh.x;
    r.H = L.pp ? lh.y : ld4_unal(blk + 10);
  }
  static __device__ __forceinline__ void scales(const Raw& r, const Lane& L, Sc& s) {
    const uint8_t eb = static_cast<uint8_t>((r.d >> (8 * L.pp)) & 0xffu);
    s.sc = __fmul_rn(quant::nvfp::e4m3_to_f32(eb), quant::nvfp::kNvfp3InvScale);
  }
  static __device__ __forceinline__ void dec4(const Raw& r, const Sc& s, const Lane& L, int g, float (&w)[4]) {
    const uint32_t q4 = quant::nvfp::nvfp3_unpack_i8x4(r.L, r.H, L.pp, g);
#pragma unroll
    for (int k = 0; k < 4; ++k) {
      w[k] = __fmul_rn(s.sc, static_cast<float>(static_cast<int8_t>((q4 >> (8 * k)) & 0xffu)));
    }
  }
};

template <> struct Dec<T_F16> {
  static constexpr int E = 8, SC = 256, STEP_BYTES = 512, G = 2;
  struct Lane { int off; int col[G]; };
  struct Raw { uint4 v; };
  struct Sc {};
  static __device__ __forceinline__ Lane lane_init(int lane) { return {16 * lane, {8 * lane, 8 * lane + 4}}; }
  static __device__ __forceinline__ void load(const uint8_t* p, const Lane& L, Raw& r) { r.v = wld(reinterpret_cast<const uint4*>(p + L.off)); }
  static __device__ __forceinline__ void scales(const Raw&, const Lane&, Sc&) {}
  static __device__ __forceinline__ void dec4(const Raw& r, const Sc&, const Lane&, int g, float (&w)[4]) {
    const uint32_t a = g ? r.v.z : r.v.x, b = g ? r.v.w : r.v.y;
    w[0] = f16f(a & 0xffffu), w[1] = f16f(a >> 16);
    w[2] = f16f(b & 0xffffu), w[3] = f16f(b >> 16);
  }
};

// expert / grid weight words read evict-first through the read-only path (ld.global.cs.nc, SASS LDG.E.EF)
__device__ __forceinline__ uint32_t ewld32(const uint32_t* p) {
  uint32_t v;
  asm("ld.global.cs.nc.u32 %0, [%1];" : "=r"(v) : "l"(p));
  return v;
}
__device__ __forceinline__ uint2 ewld64(const uint2* p) {
  uint2 v;
  asm("ld.global.cs.nc.v2.u32 {%0,%1}, [%2];" : "=r"(v.x), "=r"(v.y) : "l"(p));
  return v;
}
// 4 bytes at p + off (off even, the same in every step), two aligned words + funnel shift
struct Off { int al; uint32_t sh; };
__device__ __forceinline__ Off off_of(int o) { return {o & ~3, static_cast<uint32_t>(o & 3) * 8}; }
__device__ __forceinline__ uint32_t ld4_at(const uint8_t* p, const Off& o) {
  const uint32_t* q = reinterpret_cast<const uint32_t*>(p + o.al);
  const uint32_t lo = ewld32(q);
  const uint32_t hi = (o.sh != 0u) ? ewld32(q + 1) : 0u;
  return __funnelshift_r(lo, hi, o.sh);
}
__device__ __forceinline__ uint32_t ld2_at(const uint8_t* p, const Off& o) {  // 16-bit value at an even offset
  return (ewld32(reinterpret_cast<const uint32_t*>(p + o.al)) >> o.sh) & 0xffffu;
}
__device__ __forceinline__ uint32_t ld1_at(const uint8_t* p, const Off& o) {  // 8-bit value at any byte offset
  return static_cast<uint32_t>(__ldg(p + o.al + (o.sh >> 3)));
}
__device__ __forceinline__ float sgn_if(float v, uint32_t signs, int j) { return (signs >> j) & 1u ? -v : v; }
// ggml ksigns_iq2xs[k] = k | (parity(k) << 7) (checked against the table for all 128 entries): no lookup
__device__ __forceinline__ uint32_t ksign(uint32_t k) { return k | ((__popc(k) & 1u) << 7); }
// grid lookups: the device tables (L1-cached global) or a lane-replicated shared copy (expert_gate_up3)
struct GridGlobal {
  __device__ __forceinline__ uint64_t g2xxs(uint32_t i) const { return d_iq2xxs_grid[i]; }
  __device__ __forceinline__ uint64_t g2xs(uint32_t i) const { return d_iq2xs_grid[i]; }
  __device__ __forceinline__ uint32_t g3xxs(uint32_t i) const { return d_iq3xxs_grid[i]; }
  __device__ __forceinline__ uint32_t g3s(uint32_t i) const { return d_iq3s_grid[i]; }
  __device__ __forceinline__ uint64_t g2s(uint32_t i) const { return d_iq2s_grid[i]; }
};
template <int COPIES, class E>
struct GridShared {
  const E* tab;
  int copy;  // lane % COPIES
  __device__ __forceinline__ E at(uint32_t i) const { return tab[i * COPIES + copy]; }
  __device__ __forceinline__ uint32_t g3xxs(uint32_t i) const { return static_cast<uint32_t>(at(i)); }
  __device__ __forceinline__ uint32_t g3s(uint32_t i) const { return static_cast<uint32_t>(at(i)); }
  __device__ __forceinline__ uint64_t g2s(uint32_t i) const { return static_cast<uint64_t>(at(i)); }
};

struct GLane {
  int ib, hl;
  int col[4];
};
__device__ __forceinline__ GLane glane(int lane) {
  GLane L;
  const int a = lane & 15;
  L.ib = a >> 1, L.hl = a & 1;
  const int c = 256 * (lane >> 4) + 32 * L.ib + 16 * L.hl;
  for (int g = 0; g < 4; ++g) L.col[g] = c + 4 * g;
  return L;
}

// IQ2_XXS: 66-byte super-blocks (fp16 d, 8 x (u32 qs, u32 aux)).
template <> struct Dec<T_IQ2_XXS> {
  static constexpr int E = 16, SC = 512, STEP_BYTES = 132, G = 4;
  struct Lane : GLane { Off d, qs, aux; };
  struct Raw { uint32_t d, qs, aux; };
  struct Sc { float db; uint32_t s0, s1; uint2 g0, g1; };
  static __device__ __forceinline__ Lane lane_init(int lane) {
    Lane L;
    static_cast<GLane&>(L) = glane(lane);
    const int sb = 66 * (lane >> 4);
    L.d = off_of(sb), L.qs = off_of(sb + 2 + 8 * L.ib), L.aux = off_of(sb + 6 + 8 * L.ib);
    return L;
  }
  static __device__ __forceinline__ void load(const uint8_t* p, const Lane& L, Raw& r) {
    r.d = ld2_at(p, L.d), r.qs = ld4_at(p, L.qs), r.aux = ld4_at(p, L.aux);
  }
  template <class LK = GridGlobal>
  static __device__ __forceinline__ void scales(const Raw& r, const Lane& L, Sc& s, const LK& lk = LK{}) {
    const float d = f16f(r.d);
    s.db = __fmul_rn(__fmul_rn(d, 0.5f + static_cast<float>(r.aux >> 28)), 0.25f);
    const int l0 = 2 * L.hl;
    const uint64_t a = lk.g2xxs((r.qs >> (8 * l0)) & 0xffu), b = lk.g2xxs((r.qs >> (8 * (l0 + 1))) & 0xffu);
    s.g0 = make_uint2(static_cast<uint32_t>(a), static_cast<uint32_t>(a >> 32));
    s.g1 = make_uint2(static_cast<uint32_t>(b), static_cast<uint32_t>(b >> 32));
    s.s0 = ksign((r.aux >> (14 * L.hl)) & 127);
    s.s1 = ksign((r.aux >> (14 * L.hl + 7)) & 127);
  }
  static __device__ __forceinline__ void dec4(const Raw&, const Sc& s, const Lane&, int g, float (&w)[4]) {
    const uint2 gr = g < 2 ? s.g0 : s.g1;
    const uint32_t word = (g & 1) ? gr.y : gr.x, signs = g < 2 ? s.s0 : s.s1;
    const int j0 = 4 * (g & 1);
#pragma unroll
    for (int k = 0; k < 4; ++k) w[k] = sgn_if(__fmul_rn(s.db, u8f(word, k)), signs, j0 + k);
  }
};

// IQ2_XS: 74-byte super-blocks (fp16 d, qs[64] = 32 x u16, scales[8]).
template <> struct Dec<T_IQ2_XS> {
  static constexpr int E = 16, SC = 512, STEP_BYTES = 148, G = 4;
  struct Lane : GLane { Off d, qs, sc; };
  struct Raw { uint32_t d, qs, sc; };
  struct Sc { float db; uint32_t s0, s1; uint2 g0, g1; };
  static __device__ __forceinline__ Lane lane_init(int lane) {
    Lane L;
    static_cast<GLane&>(L) = glane(lane);
    const int sb = 74 * (lane >> 4);
    L.d = off_of(sb), L.qs = off_of(sb + 2 + 8 * L.ib + 4 * L.hl), L.sc = off_of(sb + 66 + L.ib);
    return L;
  }
  static __device__ __forceinline__ void load(const uint8_t* p, const Lane& L, Raw& r) {
    r.d = ld2_at(p, L.d), r.qs = ld4_at(p, L.qs), r.sc = ld1_at(p, L.sc);
  }
  template <class LK = GridGlobal>
  static __device__ __forceinline__ void scales(const Raw& r, const Lane& L, Sc& s, const LK& lk = LK{}) {
    const float d = f16f(r.d);
    const uint32_t nib = (r.sc >> (4 * L.hl)) & 0xfu;
    s.db = __fmul_rn(__fmul_rn(d, 0.5f + static_cast<float>(nib)), 0.25f);
    const uint32_t q0 = r.qs & 0xffffu, q1 = r.qs >> 16;
    const uint64_t a = lk.g2xs(q0 & 511u), b = lk.g2xs(q1 & 511u);
    s.g0 = make_uint2(static_cast<uint32_t>(a), static_cast<uint32_t>(a >> 32));
    s.g1 = make_uint2(static_cast<uint32_t>(b), static_cast<uint32_t>(b >> 32));
    s.s0 = ksign(q0 >> 9);
    s.s1 = ksign(q1 >> 9);
  }
  static __device__ __forceinline__ void dec4(const Raw&, const Sc& s, const Lane&, int g, float (&w)[4]) {
    const uint2 gr = g < 2 ? s.g0 : s.g1;
    const uint32_t word = (g & 1) ? gr.y : gr.x, signs = g < 2 ? s.s0 : s.s1;
    const int j0 = 4 * (g & 1);
#pragma unroll
    for (int k = 0; k < 4; ++k) w[k] = sgn_if(__fmul_rn(s.db, u8f(word, k)), signs, j0 + k);
  }
};

// IQ3_XXS: 98-byte super-blocks (fp16 d, qs[64] grid indices, 8 x u32 scale + signs).
template <> struct Dec<T_IQ3_XXS> {
  static constexpr int E = 16, SC = 512, STEP_BYTES = 196, G = 4;
  struct Lane : GLane { Off d, qs, aux; };
  struct Raw { uint32_t d, qs, aux; };
  struct Sc { float db; uint32_t s0, s1; uint32_t g[4]; };
  static __device__ __forceinline__ Lane lane_init(int lane) {
    Lane L;
    static_cast<GLane&>(L) = glane(lane);
    const int sb = 98 * (lane >> 4);
    L.d = off_of(sb), L.qs = off_of(sb + 2 + 8 * L.ib + 4 * L.hl), L.aux = off_of(sb + 66 + 4 * L.ib);
    return L;
  }
  static __device__ __forceinline__ void load(const uint8_t* p, const Lane& L, Raw& r) {
    r.d = ld2_at(p, L.d), r.qs = ld4_at(p, L.qs), r.aux = ld4_at(p, L.aux);
  }
  template <class LK = GridGlobal>
  static __device__ __forceinline__ void scales(const Raw& r, const Lane& L, Sc& s, const LK& lk = LK{}) {
    const float d = f16f(r.d);
    s.db = __fmul_rn(__fmul_rn(d, 0.5f + static_cast<float>(r.aux >> 28)), 0.5f);
    s.s0 = ksign((r.aux >> (14 * L.hl)) & 127);      // l = 2 hl
    s.s1 = ksign((r.aux >> (14 * L.hl + 7)) & 127);  // l = 2 hl + 1
#pragma unroll
    for (int k = 0; k < 4; ++k) s.g[k] = lk.g3xxs((r.qs >> (8 * k)) & 0xffu);  // codes 2 l, 2 l + 1 of both l
  }
  static __device__ __forceinline__ void dec4(const Raw&, const Sc& s, const Lane&, int g, float (&w)[4]) {
    const uint32_t gr = s.g[g], signs = g < 2 ? s.s0 : s.s1;
    const int j0 = 4 * (g & 1);
#pragma unroll
    for (int k = 0; k < 4; ++k) w[k] = sgn_if(__fmul_rn(s.db, u8f(gr, k)), signs, j0 + k);
  }
};

// IQ2_S: 82-byte super-blocks (fp16 d, qs[32] grid low bits, signs[32], qh[8], scales[8]).
template <> struct Dec<T_IQ2_S> {
  static constexpr int E = 16, SC = 512, STEP_BYTES = 164, G = 4;
  struct Lane : GLane { Off d, qs, sg, qh, sc; };
  struct Raw { uint32_t d, qs, sg, qh, sc; };
  struct Sc { float dl; uint32_t s0, s1; uint2 g0, g1; };
  static __device__ __forceinline__ Lane lane_init(int lane) {
    Lane L;
    static_cast<GLane&>(L) = glane(lane);
    const int sb = 82 * (lane >> 4);
    L.d = off_of(sb), L.qs = off_of(sb + 2 + 4 * L.ib + 2 * L.hl), L.sg = off_of(sb + 34 + 4 * L.ib + 2 * L.hl);
    L.qh = off_of(sb + 66 + L.ib), L.sc = off_of(sb + 74 + L.ib);
    return L;
  }
  static __device__ __forceinline__ void load(const uint8_t* p, const Lane& L, Raw& r) {
    r.d = ld2_at(p, L.d), r.qs = ld4_at(p, L.qs), r.sg = ld4_at(p, L.sg), r.qh = ld1_at(p, L.qh), r.sc = ld1_at(p, L.sc);
  }
  template <class LK = GridGlobal>
  static __device__ __forceinline__ void scales(const Raw& r, const Lane& L, Sc& s, const LK& lk = LK{}) {
    const float d = f16f(r.d);
    const uint32_t nib = (r.sc >> (4 * L.hl)) & 0xfu;
    s.dl = __fmul_rn(__fmul_rn(d, 0.5f + static_cast<float>(nib)), 0.25f);
    const uint32_t qh = r.qh & 0xffu;
    const int l0 = 2 * L.hl;
    const uint32_t i0 = (r.qs & 0xffu) | ((qh << (8 - 2 * l0)) & 0x300u);
    const uint32_t i1 = ((r.qs >> 8) & 0xffu) | ((qh << (8 - 2 * (l0 + 1))) & 0x300u);
    const uint64_t a = lk.g2s(i0), b = lk.g2s(i1);
    s.g0 = make_uint2(static_cast<uint32_t>(a), static_cast<uint32_t>(a >> 32));
    s.g1 = make_uint2(static_cast<uint32_t>(b), static_cast<uint32_t>(b >> 32));
    s.s0 = r.sg & 0xffu, s.s1 = (r.sg >> 8) & 0xffu;
  }
  static __device__ __forceinline__ void dec4(const Raw&, const Sc& s, const Lane&, int g, float (&w)[4]) {
    const uint2 gr = g < 2 ? s.g0 : s.g1;
    const uint32_t word = (g & 1) ? gr.y : gr.x, signs = g < 2 ? s.s0 : s.s1;
    const int j0 = 4 * (g & 1);
#pragma unroll
    for (int k = 0; k < 4; ++k) w[k] = sgn_if(__fmul_rn(s.dl, u8f(word, k)), signs, j0 + k);
  }
};

// IQ3_S: 110-byte super-blocks (fp16 d, qs[64], qh[8], signs[32], scales[4]).
template <> struct Dec<T_IQ3_S> {
  static constexpr int E = 16, SC = 512, STEP_BYTES = 220, G = 4;
  struct Lane : GLane { Off d, qs, qh, sg, sc; };
  struct Raw { uint32_t d, qs, qh, sg, sc; };
  struct Sc { float db; uint32_t s0, s1; uint32_t g[4]; };
  static __device__ __forceinline__ Lane lane_init(int lane) {
    Lane L;
    static_cast<GLane&>(L) = glane(lane);
    const int sb = 110 * (lane >> 4);
    L.d = off_of(sb), L.qs = off_of(sb + 2 + 8 * L.ib + 4 * L.hl), L.qh = off_of(sb + 66 + L.ib);
    L.sg = off_of(sb + 74 + 4 * L.ib + 2 * L.hl), L.sc = off_of(sb + 106 + L.ib / 2);
    return L;
  }
  static __device__ __forceinline__ void load(const uint8_t* p, const Lane& L, Raw& r) {
    r.d = ld2_at(p, L.d), r.qs = ld4_at(p, L.qs), r.qh = ld1_at(p, L.qh), r.sg = ld4_at(p, L.sg), r.sc = ld1_at(p, L.sc);
  }
  template <class LK = GridGlobal>
  static __device__ __forceinline__ void scales(const Raw& r, const Lane& L, Sc& s, const LK& lk = LK{}) {
    const float d = f16f(r.d);
    const uint32_t nib = (r.sc >> (4 * (L.ib & 1))) & 0xfu;
    s.db = __fmul_rn(d, static_cast<float>(1 + 2 * static_cast<int>(nib)));
    const uint32_t qh = r.qh & 0xffu;
#pragma unroll
    for (int m = 0; m < 2; ++m) {
      const int l = 2 * L.hl + m;
      const uint32_t c1 = (r.qs >> (16 * m)) & 0xffu, c2 = (r.qs >> (16 * m + 8)) & 0xffu;
      s.g[2 * m] = lk.g3s(c1 | ((qh << (8 - 2 * l)) & 256u));
      s.g[2 * m + 1] = lk.g3s(c2 | ((qh << (7 - 2 * l)) & 256u));
    }
    s.s0 = r.sg & 0xffu, s.s1 = (r.sg >> 8) & 0xffu;
  }
  static __device__ __forceinline__ void dec4(const Raw&, const Sc& s, const Lane&, int g, float (&w)[4]) {
    const uint32_t gr = s.g[g], signs = g < 2 ? s.s0 : s.s1;
    const int j0 = 4 * (g & 1);
#pragma unroll
    for (int k = 0; k < 4; ++k) w[k] = sgn_if(__fmul_rn(s.db, u8f(gr, k)), signs, j0 + k);
  }
};

template <int F> struct WideOk { static constexpr bool value = false; };
#define VX_DENSE_WIDE(F) template <> struct WideOk<F> { static constexpr bool value = true; };
VX_DENSE_WIDE(T_BF16) VX_DENSE_WIDE(T_F16) VX_DENSE_WIDE(T_F32) VX_DENSE_WIDE(T_Q8_0) VX_DENSE_WIDE(T_Q4_K) VX_DENSE_WIDE(T_Q5_K) VX_DENSE_WIDE(T_Q6_K)
VX_DENSE_WIDE(T_IQ4_XS) VX_DENSE_WIDE(T_IQ3_XXS) VX_DENSE_WIDE(T_IQ3_S) VX_DENSE_WIDE(T_MXFP4) VX_DENSE_WIDE(T_NVFP4) VX_DENSE_WIDE(T_NVFP3)
#undef VX_DENSE_WIDE

// Output stage of a GEMV row value v (window row t, row lo of segment s). EpStore is the plain y = epi(v); the others
// fold the next elementwise step of the layer into the GEMV (one launch fewer, the same arithmetic as the S1 kernel
// they replace, per row - batch invariant).
struct EpStore {
  __device__ __forceinline__ void store(const GemvArgs& a, int s, int lo, int t, float v) const {
    a.seg[s].y[static_cast<int64_t>(t) * a.seg[s].ldy + lo] = epilogue(a.seg[s].epi, v);
  }
};
// The output stages run on a few lanes at the end of a warp's work: their loads are issued together (compile-time
// trip counts), not one dependent round trip per iteration. HC = 4 streams (the S1 kernels assume the same).
inline constexpr int kEpHC = 4, kEpMaxUsed = 16;
// attention / GDN output projection: hyper_s += y * inj_s (S1 inject_kernel); y itself is not stored
struct EpInject {
  float* hyper;
  const float* inj;
  int H, HCH, HC;
  __device__ __forceinline__ void store(const GemvArgs& a, int s, int lo, int t, float v) const {
    const float y = epilogue(a.seg[s].epi, v);
    float* hp = hyper + static_cast<int64_t>(t) * HCH + lo;
    float hv[kEpHC], iv[kEpHC];
#pragma unroll
    for (int k = 0; k < kEpHC; ++k) hv[k] = hp[k * H], iv[k] = inj[t * kEpHC + k];
#pragma unroll
    for (int k = 0; k < kEpHC; ++k) hp[k * H] = hv[k] + y * iv[k];
  }
};
// Ampere R=1 fused inject + next-HC hyp4s & ss4 pre-reduction (eliminates HcFfn hc_ss4_hyp4s_ampere_kernel launch).
struct EpInjectSs4 {
  float* hyper;
  const float* inj;
  const float* next_nw;
  float* next_hyp4s;
  float* ss4_out;
  int H, HCH, HC;
  __device__ __forceinline__ void store(const GemvArgs& a, int s, int lo, int t, float v) const {
    const float y = epilogue(a.seg[s].epi, v);
    const int c_blk = lo >> 8;
    const int n_cblks = H >> 8;
    float* hp = hyper + static_cast<int64_t>(t) * HCH + lo;
    float* h4p = next_hyp4s + static_cast<int64_t>(t) * HCH + lo;
    float hv[kEpHC], iv[kEpHC], nw[kEpHC];
#pragma unroll
    for (int k = 0; k < kEpHC; ++k) {
      hv[k] = hp[k * H];
      iv[k] = inj[t * kEpHC + k];
      nw[k] = __ldg(next_nw + static_cast<size_t>(k) * H + lo);
    }
#pragma unroll
    for (int k = 0; k < kEpHC; ++k) {
      const float h = hv[k] + y * iv[k];
      hp[k * H] = h;
      h4p[k * H] = h * nw[k];
      atomicAdd(ss4_out + (t * kEpHC + k) * n_cblks + c_blk, h * h);
    }
  }
};
// shared-expert down projection: y = sum_k w_k d_k (rank order) + sg * shared; hyper_s += y * inj_s (S1 moe_combine)
struct EpCombine {
  float* hyper;
  const float *inj, *dbuf, *wts, *sg;
  int H, HCH, HC, n_used;
  __device__ __forceinline__ void store(const GemvArgs& a, int s, int lo, int t, float v) const {
    const float shared = epilogue(a.seg[s].epi, v);
    float wv[kEpMaxUsed], dv[kEpMaxUsed];
#pragma unroll
    for (int k = 0; k < kEpMaxUsed; ++k)
      if (k < n_used) wv[k] = wts[t * n_used + k], dv[k] = dbuf[(static_cast<int64_t>(t) * n_used + k) * H + lo];
    float* hp = hyper + static_cast<int64_t>(t) * HCH + lo;
    float hv[kEpHC], iv[kEpHC];
#pragma unroll
    for (int k = 0; k < kEpHC; ++k) hv[k] = hp[k * H], iv[k] = inj[t * kEpHC + k];
    float y = 0.f;
#pragma unroll
    for (int k = 0; k < kEpMaxUsed; ++k)
      if (k < n_used) y += wv[k] * dv[k];
    y += sg[t] * shared;
#pragma unroll
    for (int k = 0; k < kEpHC; ++k) hp[k * H] = hv[k] + y * iv[k];
  }
};

// segment of output row o (rows concatenated in segment order)
__device__ __forceinline__ void seg_of(const GemvArgs& a, int o, int& s, int& lo) {
  s = 0;
  while (s + 1 < a.nseg && o >= a.seg[s].rows) o -= a.seg[s++].rows;
  lo = o;
}


// ---------------------------------------------------------------------------------------------------------------
// The narrow kernel (short rows): LPR lanes per row, 32 / LPR rows per warp, 8 warps per block. A unit is 8 columns
// (F16 / BF16 / F32) or one 32-column group (all quantized formats); lane li takes units li, li + LPR, ...
__device__ __forceinline__ uint32_t q5_hb4(uint32_t s) {
  return (((s & 0xfu) * 0x00204081u) & 0x01010101u) << 4;
}
template <int F> struct Unit {
  static_assert(Fmt<F>::BE == 256, "primary Unit<F> covers 256-element superblock formats");
  static constexpr int UC = 32;
  static __device__ __forceinline__ void dec(const uint8_t* row, int u, float (&w)[UC]) {
    deq32<F>(row + (u >> 3) * Fmt<F>::BB, u & 7, w);
  }
};
template <> struct Unit<T_F16> {
  static constexpr int UC = 8;
  static __device__ __forceinline__ void dec(const uint8_t* row, int u, float (&w)[UC]) {
    if ((reinterpret_cast<uintptr_t>(row) & 15u) == 0u) {
      const uint4 v = wld(reinterpret_cast<const uint4*>(row) + u);
      const uint32_t q[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
      for (int k = 0; k < 4; ++k) w[2 * k] = f16f(q[k] & 0xffffu), w[2 * k + 1] = f16f(q[k] >> 16);
    } else {
      const uint8_t* b = row + 16 * u;
      const uint2 q0 = ld8_unal(b), q1 = ld8_unal(b + 8);
      const uint32_t q[4] = {q0.x, q0.y, q1.x, q1.y};
#pragma unroll
      for (int k = 0; k < 4; ++k) w[2 * k] = f16f(q[k] & 0xffffu), w[2 * k + 1] = f16f(q[k] >> 16);
    }
  }
};
template <> struct Unit<T_BF16> {
  static constexpr int UC = 8;
  static __device__ __forceinline__ void dec(const uint8_t* row, int u, float (&w)[UC]) {
    if ((reinterpret_cast<uintptr_t>(row) & 15u) == 0u) {
      const uint4 v = wld(reinterpret_cast<const uint4*>(row) + u);
      const uint32_t q[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
      for (int k = 0; k < 4; ++k) w[2 * k] = __uint_as_float(q[k] << 16), w[2 * k + 1] = __uint_as_float(q[k] & 0xffff0000u);
    } else {
      const uint8_t* b = row + 16 * u;
      const uint2 q0 = ld8_unal(b), q1 = ld8_unal(b + 8);
      const uint32_t q[4] = {q0.x, q0.y, q1.x, q1.y};
#pragma unroll
      for (int k = 0; k < 4; ++k) w[2 * k] = __uint_as_float(q[k] << 16), w[2 * k + 1] = __uint_as_float(q[k] & 0xffff0000u);
    }
  }
};
template <> struct Unit<T_F32> {
  static constexpr int UC = 8;
  static __device__ __forceinline__ void dec(const uint8_t* row, int u, float (&w)[UC]) {
    if ((reinterpret_cast<uintptr_t>(row) & 15u) == 0u) {
      const float4* p = reinterpret_cast<const float4*>(row) + 2 * u;
      const float4 a = wld(p), b = wld(p + 1);
      w[0] = a.x, w[1] = a.y, w[2] = a.z, w[3] = a.w, w[4] = b.x, w[5] = b.y, w[6] = b.z, w[7] = b.w;
    } else {
      const uint8_t* b = row + 32 * u;
#pragma unroll
      for (int k = 0; k < 8; ++k) w[k] = __uint_as_float(ld4_unal(b + 4 * k));
    }
  }
};
template <> struct Unit<T_Q4_0> {
  static constexpr int UC = 32;
  static __device__ __forceinline__ void dec(const uint8_t* row, int u, float (&w)[UC]) {
    const uint8_t* b = row + 18 * u;
    const float d = f16f(ld16_al2(b));
    const uint2 q0 = ld8_unal(b + 2), q1 = ld8_unal(b + 10);
    const uint32_t q[4] = {q0.x, q0.y, q1.x, q1.y};
#pragma unroll
    for (int k = 0; k < 4; ++k) {
      const uint32_t lo = q[k] & 0x0f0f0f0fu, hi = (q[k] >> 4) & 0x0f0f0f0fu;
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        w[4 * k + j] = __fmul_rn(d, u8f_minus<8>(lo, j));
        w[16 + 4 * k + j] = __fmul_rn(d, u8f_minus<8>(hi, j));
      }
    }
  }
};
template <> struct Unit<T_Q4_1> {
  static constexpr int UC = 32;
  static __device__ __forceinline__ void dec(const uint8_t* row, int u, float (&w)[UC]) {
    const uint8_t* b = row + 20 * u;
    const uint32_t dm = ld4_unal(b);
    const float d = f16f(dm & 0xffffu), m = f16f(dm >> 16);
    const uint2 q0 = ld8_unal(b + 4), q1 = ld8_unal(b + 12);
    const uint32_t q[4] = {q0.x, q0.y, q1.x, q1.y};
#pragma unroll
    for (int k = 0; k < 4; ++k) {
      const uint32_t lo = q[k] & 0x0f0f0f0fu, hi = (q[k] >> 4) & 0x0f0f0f0fu;
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        w[4 * k + j] = __fadd_rn(__fmul_rn(d, u8f(lo, j)), m);
        w[16 + 4 * k + j] = __fadd_rn(__fmul_rn(d, u8f(hi, j)), m);
      }
    }
  }
};
template <> struct Unit<T_Q5_0> {
  static constexpr int UC = 32;
  static __device__ __forceinline__ void dec(const uint8_t* row, int u, float (&w)[UC]) {
    const uint8_t* b = row + 22 * u;
    const float d = f16f(ld16_al2(b));
    const uint32_t qh = ld4_unal(b + 2);
    const uint2 q0 = ld8_unal(b + 6), q1 = ld8_unal(b + 14);
    const uint32_t q[4] = {q0.x, q0.y, q1.x, q1.y};
#pragma unroll
    for (int k = 0; k < 4; ++k) {
      const uint32_t lo = (q[k] & 0x0f0f0f0fu) | q5_hb4(qh >> (4 * k));
      const uint32_t hi = ((q[k] >> 4) & 0x0f0f0f0fu) | q5_hb4(qh >> (16 + 4 * k));
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        w[4 * k + j] = __fmul_rn(d, u8f_minus<16>(lo, j));
        w[16 + 4 * k + j] = __fmul_rn(d, u8f_minus<16>(hi, j));
      }
    }
  }
};
template <> struct Unit<T_Q5_1> {
  static constexpr int UC = 32;
  static __device__ __forceinline__ void dec(const uint8_t* row, int u, float (&w)[UC]) {
    const uint8_t* b = row + 24 * u;
    const uint32_t dm = ld4_unal(b), qh = ld4_unal(b + 4);
    const float d = f16f(dm & 0xffffu), m = f16f(dm >> 16);
    const uint2 q0 = ld8_unal(b + 8), q1 = ld8_unal(b + 16);
    const uint32_t q[4] = {q0.x, q0.y, q1.x, q1.y};
#pragma unroll
    for (int k = 0; k < 4; ++k) {
      const uint32_t lo = (q[k] & 0x0f0f0f0fu) | q5_hb4(qh >> (4 * k));
      const uint32_t hi = ((q[k] >> 4) & 0x0f0f0f0fu) | q5_hb4(qh >> (16 + 4 * k));
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        w[4 * k + j] = __fadd_rn(__fmul_rn(d, u8f(lo, j)), m);
        w[16 + 4 * k + j] = __fadd_rn(__fmul_rn(d, u8f(hi, j)), m);
      }
    }
  }
};
template <> struct Unit<T_Q8_1> {
  static constexpr int UC = 32;
  static __device__ __forceinline__ void dec(const uint8_t* row, int u, float (&w)[UC]) {
    const uint8_t* b = row + 36 * u;
    const float d = f16f(ld16_al2(b));
#pragma unroll
    for (int k = 0; k < 4; ++k) {
      const uint2 q = ld8_unal(b + 4 + 8 * k);
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        w[8 * k + j] = __fmul_rn(byte_i8f(q.x, j), d);
        w[8 * k + 4 + j] = __fmul_rn(byte_i8f(q.y, j), d);
      }
    }
  }
};
template <> struct Unit<T_GGML_NVFP4> {
  static constexpr int UC = 32;
  static __device__ __forceinline__ void dec(const uint8_t* row, int u, float (&w)[UC]) {
    const uint8_t* b = row + 36 * (u >> 1);
    const int half = u & 1;
    const uint32_t sw = ld16_al2(b + 2 * half);
    const float sc[2] = {quant::nvfp::ue4m3_to_f32_half(static_cast<uint8_t>(sw & 0xffu)),
                         quant::nvfp::ue4m3_to_f32_half(static_cast<uint8_t>(sw >> 8))};
    const Iq4Table t = nvfp4_table();
#pragma unroll
    for (int sub = 0; sub < 2; ++sub) {
      const uint2 q2 = ld8_unal(b + 4 + 16 * half + 8 * sub);
      const uint32_t qw[2] = {q2.x, q2.y};
#pragma unroll
      for (int k = 0; k < 2; ++k) {
        const uint32_t a = iq4_look4(t, qw[k]), c = iq4_look4(t, qw[k] >> 16);
        const uint32_t lo = __byte_perm(a, c, 0x6420u), hi = __byte_perm(a, c, 0x7531u);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          w[16 * sub + 4 * k + j] = __fmul_rn(sc[sub], u8f_minus<128>(lo, j));
          w[16 * sub + 8 + 4 * k + j] = __fmul_rn(sc[sub], u8f_minus<128>(hi, j));
        }
      }
    }
  }
};
template <> struct Unit<T_Q1_0> {
  static constexpr int UC = 32;
  static __device__ __forceinline__ void dec(const uint8_t* row, int u, float (&w)[UC]) {
    const uint8_t* b = row + 18 * (u >> 2);
    const uint32_t du = __float_as_uint(f16f(ld16_al2(b)));
    const uint32_t nb = ~ld4_unal(b + 2 + 4 * (u & 3));
#pragma unroll
    for (int i = 0; i < 32; ++i) w[i] = __uint_as_float(du ^ (((nb >> i) & 1u) << 31));
  }
};
template <> struct Unit<T_IQ4_NL> {
  static constexpr int UC = 32;
  static __device__ __forceinline__ void dec(const uint8_t* row, int u, float (&w)[UC]) {
    const uint8_t* b = row + 18 * u;
    const float d = f16f(ld16_al2(b));
    const uint2 q0 = ld8_unal(b + 2), q1 = ld8_unal(b + 10);
    const uint32_t q[4] = {q0.x, q0.y, q1.x, q1.y};
    const Iq4Table t = iq4_table();
#pragma unroll
    for (int k = 0; k < 4; ++k) {  // bytes 4k..4k+3: low nibbles = columns 4k.., high = 16 + 4k..
      const uint32_t a = iq4_look4(t, q[k]), c = iq4_look4(t, q[k] >> 16);
      const uint32_t lo = __byte_perm(a, c, 0x6420u), hi = __byte_perm(a, c, 0x7531u);
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        w[4 * k + j] = __fmul_rn(d, u8f_minus<128>(lo, j));
        w[16 + 4 * k + j] = __fmul_rn(d, u8f_minus<128>(hi, j));
      }
    }
  }
};
template <> struct Unit<T_Q8_0> {
  static constexpr int UC = 32;
  static __device__ __forceinline__ void dec(const uint8_t* row, int u, float (&w)[UC]) {
    const uint8_t* b = row + 34 * u;
    const float d = f16f(ld16_al2(b));
#pragma unroll
    for (int k = 0; k < 4; ++k) {
      const uint2 q = ld8_unal(b + 2 + 8 * k);
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        w[8 * k + j] = __fmul_rn(byte_i8f(q.x, j), d);
        w[8 * k + 4 + j] = __fmul_rn(byte_i8f(q.y, j), d);
      }
    }
  }
};
template <> struct Unit<T_MXFP4> {
  static constexpr int UC = 32;
  static __device__ __forceinline__ void dec(const uint8_t* row, int u, float (&w)[UC]) {
    deq32<T_MXFP4>(row + 17 * u, 0, w);
  }
};
template <> struct Unit<T_NVFP4> {
  static constexpr int UC = 32;
  static __device__ __forceinline__ void dec(const uint8_t* row, int u, float (&w)[UC]) {
    deq32<T_NVFP4>(row + 18 * u, 0, w);
  }
};
template <> struct Unit<T_NVFP3> {
  static constexpr int UC = 32;
  static __device__ __forceinline__ void dec(const uint8_t* row, int u, float (&w)[UC]) {
    deq32<T_NVFP3>(row + 14 * u, 0, w);
  }
};
template <> struct Unit<T_Q2_K> {
  static constexpr int UC = 32;
  static __device__ __forceinline__ void dec(const uint8_t* row, int u, float (&w)[UC]) {
    deq32<T_Q2_K>(row + 84 * (u >> 3), u & 7, w);
  }
};
template <> struct Unit<T_Q3_K> {
  static constexpr int UC = 32;
  static __device__ __forceinline__ void dec(const uint8_t* row, int u, float (&w)[UC]) {
    deq32<T_Q3_K>(row + 110 * (u >> 3), u & 7, w);
  }
};
template <> struct Unit<T_IQ2_S> {
  static constexpr int UC = 32;
  static __device__ __forceinline__ void dec(const uint8_t* row, int u, float (&w)[UC]) {
    deq32<T_IQ2_S>(row + 82 * (u >> 3), u & 7, w);
  }
};
template <> struct Unit<T_Q4_K> {
  static constexpr int UC = 32;
  static __device__ __forceinline__ void dec(const uint8_t* row, int u, float (&w)[UC]) {
    deq32<T_Q4_K>(row + 144 * (u >> 3), u & 7, w);
  }
};
template <> struct Unit<T_Q5_K> {
  static constexpr int UC = 32;
  static __device__ __forceinline__ void dec(const uint8_t* row, int u, float (&w)[UC]) {
    deq32<T_Q5_K>(row + 176 * (u >> 3), u & 7, w);
  }
};
template <> struct Unit<T_Q6_K> {
  static constexpr int UC = 32;
  static __device__ __forceinline__ void dec(const uint8_t* row, int u, float (&w)[UC]) {
    deq32<T_Q6_K>(row + 210 * (u >> 3), u & 7, w);
  }
};
template <> struct Unit<T_IQ4_XS> {
  static constexpr int UC = 32;
  static __device__ __forceinline__ void dec(const uint8_t* row, int u, float (&w)[UC]) {
    deq32<T_IQ4_XS>(row + 136 * (u >> 3), u & 7, w);
  }
};
template <> struct Unit<T_IQ3_XXS> {
  static constexpr int UC = 32;
  static __device__ __forceinline__ void dec(const uint8_t* row, int u, float (&w)[UC]) {
    deq32<T_IQ3_XXS>(row + 98 * (u >> 3), u & 7, w);
  }
};
template <> struct Unit<T_IQ3_S> {
  static constexpr int UC = 32;
  static __device__ __forceinline__ void dec(const uint8_t* row, int u, float (&w)[UC]) {
    deq32<T_IQ3_S>(row + 110 * (u >> 3), u & 7, w);
  }
};
// Q2_0 (format 42): 18-byte blocks of 64 (fp16 d, 16 code bytes; weight j = bits 2 (j % 4) of byte j / 4, value
// (c - 1) d). Narrow unit = half a block (32 weights): block u / 2, code bytes 8 (u % 2) .. + 8.
template <> struct Unit<T_Q2_0> {
  static constexpr int UC = 32;
  static __device__ __forceinline__ void dec(const uint8_t* row, int u, float (&w)[UC]) {
    const uint8_t* b = row + 18 * (u >> 1);
    const float d = f16f(ld16_al2(b));
    const uint2 q = ld8_unal(b + 2 + 8 * (u & 1));
    const uint32_t v[2] = {q.x, q.y};
#pragma unroll
    for (int h = 0; h < 2; ++h)
#pragma unroll
      for (int m = 0; m < 4; ++m) {
        const uint32_t c = (v[h] >> (2 * m)) & 0x03030303u;  // byte k = code of weight 4 k + m of this word
#pragma unroll
        for (int k = 0; k < 4; ++k) w[16 * h + 4 * k + m] = __fmul_rn(u8f_minus<1>(c, k), d);
      }
  }
};


// ---------------------------------------------------------------------------------------------------------------
// Launch shape. KS (step split) depends only on (format, K, M) - it fixes the summation order of the matrix; RW (rows
// per warp) may follow the bucket T. Choices are the dense-track defaults; the registry carries the measured cost.
// Shape sweep hook for standalone microbenchmarks only (0 = the defaults below). Not used by the engine.
inline int g_sweep_rw = 0, g_sweep_ks = 0, g_sweep_blocks = 0;
struct Shape {
  bool wide = true;
  int rw = 1, ks = 1, lpr = 8;
  int blocks = 0;
};
template <int F>
inline Shape gemv2_shape(int ncols, int total_rows, int T) {
  Shape s;
  if constexpr (WideOk<F>::value) {
    if (ncols % Dec<F>::SC == 0) {
      const int steps = ncols / Dec<F>::SC;
#if defined(CX_ARCH_PACK_AMPERE)
      // Ampere 108-SM GA100 occupancy & MLP targeting:
      // For Q8_0 with M>=2048 at R<=2, RW=2 doubles per-warp memory-level parallelism and reuses float4 x across 2 rows
      // (raising Q8_0 effective HBM BW from ~500-630 GB/s toward ~1200+ GB/s on A100, controlled by VX_GEMV_R1_RW2).
      static const bool q8_r1_rw2 = [] {
        const char* e = std::getenv("VX_GEMV_R1_RW2");
        return !(e && e[0] == '0');
      }();
      s.rw = T >= 4 ? 2 : (total_rows >= 12288 ? 2 : ((F == T_Q8_0 && q8_r1_rw2 && total_rows >= 2048) ? 2 : 1));
      const long warps1 = total_rows;  // independent of R bucket so KS fixes the summation order
      const int max_ks = (total_rows >= 1024 && steps >= 4) ? (steps / 2) : steps;
      s.ks = 1;
      while (s.ks < 8 && s.ks * 2 <= max_ks && warps1 * s.ks < 6144) s.ks *= 2;
#else
      s.rw = T >= 8 ? 2 : (T >= 4 ? 2 : (total_rows >= 4096 ? 2 : 1));
      // enough warps to fill 80 SMs x ~24 resident warps: split the steps when the matrix has few rows
      const long warps1 = total_rows;  // independent of R bucket so KS fixes the summation order
      s.ks = 1;
      while (s.ks < 8 && s.ks * 2 <= steps && warps1 * s.ks < 2048) s.ks *= 2;
#endif
      if (g_sweep_rw) s.rw = g_sweep_rw;
      if (g_sweep_ks) s.ks = g_sweep_ks;
      const int rows_per_block = (8 / s.ks) * s.rw;
      s.blocks = (total_rows + rows_per_block - 1) / rows_per_block;
      if (g_sweep_blocks) s.blocks = std::min(s.blocks, g_sweep_blocks);
      return s;
    }
  }
  s.wide = false;
  constexpr int uc = Unit<F>::UC;
  const int units = ncols / uc;
  s.lpr = 1;  // lanes per row
#if defined(CX_ARCH_PACK_AMPERE)
  // On 108-SM Ampere: at T<=4, avoid under-filling SMs when units is not power-of-2 (K=640 Q8_0: units=20 -> LPR=32
  // cuts R=1 shared down 13.6->6.87us, 2.0x!). At T>=8, exact divisibility avoids wasting 12/32 lanes across 8-16 rows.
  for (int l : {32, 16, 8, 4, 2})
    if ((T <= 4 && units >= (l * 5) / 8) || (units % l == 0)) { s.lpr = l; break; }
#else
  for (int l : {32, 16, 8, 4, 2})
    if (units % l == 0) { s.lpr = l; break; }
#endif
  const int rows_per_block = 8 * (32 / s.lpr);
  s.blocks = (total_rows + rows_per_block - 1) / rows_per_block;
  return s;
}

int& gemv2_disable_sm61_dp4a_tls();
struct ScopedSm61Dp4aDisable {
  bool active = false;
  explicit ScopedSm61Dp4aDisable(bool disable) : active(disable) {
    if (active) ++gemv2_disable_sm61_dp4a_tls();
  }
  ~ScopedSm61Dp4aDisable() {
    if (active) --gemv2_disable_sm61_dp4a_tls();
  }
};

inline int gemv2_sm61_dp4a_flag() {
  if (gemv2_disable_sm61_dp4a_tls() > 0) return 0;
  static const int flag = [] {
    const char* s = std::getenv("VX_SM61_DP4A");
    return ((s && *s) ? std::atoi(s) : 1) != 0 ? 1 : 0;
  }();
  return flag;
}

#if defined(CX_ARCH_PACK_AMPERE)
// =================================================================================================
// Ampere v4 128-bit cp.async.cg.16B + 2-Limb __dp4a Q8_0 R=1 GEMV Fast Path:
//   - Replaces 4x scalar 32-bit LDG + 32x u8f_minus FP32 unpack per 8 weights with:
//     * 100% coalesced 128-bit cp.async.cg.16B double-buffered warp loads (272B = 17 x uint4)
//     * In-warp 2-limb Q8_1 activation quant (~4e-6 RMS exactness) hidden behind cp.async
//     * 4x __dp4a per 8 weights across RW in {2, 4} rows/warp (128T/CTA, 8+ CTAs/SM, 0 spill)
//   - Strictly Default non-invariant mode (dp4a != 0, controlled by VX_AMPERE_Q8_R1_DP4A default 1).
// =================================================================================================
__device__ __forceinline__ int32_t q8_r1_pack4_i8(float a0, float a1, float a2, float a3, float id) {
  const uint32_t b0 = static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(max(-127, min(127, __float2int_rn(a0 * id))))));
  const uint32_t b1 = static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(max(-127, min(127, __float2int_rn(a1 * id))))));
  const uint32_t b2 = static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(max(-127, min(127, __float2int_rn(a2 * id))))));
  const uint32_t b3 = static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(max(-127, min(127, __float2int_rn(a3 * id))))));
  return static_cast<int32_t>(b0 | (b1 << 8) | (b2 << 16) | (b3 << 24));
}

__device__ __forceinline__ void q8_r1_quant8_2limb_4lane(
    float4 xv0, float4 xv1, int32_t& xq1_0, int32_t& xq1_1, float& d1,
    int32_t& xq2_0, int32_t& xq2_1, float& d2) {
  // Per-lane 8-element 2-limb INT8 quantization (0 shuffles, ~2-3x tighter rel-L2 than 32-elem block!).
  const float am1 = fmaxf(fmaxf(fmaxf(fabsf(xv0.x), fabsf(xv0.y)), fmaxf(fabsf(xv0.z), fabsf(xv0.w))),
                          fmaxf(fmaxf(fabsf(xv1.x), fabsf(xv1.y)), fmaxf(fabsf(xv1.z), fabsf(xv1.w))));
  d1 = am1 * (1.0f / 127.0f);
  const float id1 = (am1 > 0.f) ? (127.0f / am1) : 0.f;
  const int q1_0 = max(-127, min(127, __float2int_rn(xv0.x * id1)));
  const int q1_1 = max(-127, min(127, __float2int_rn(xv0.y * id1)));
  const int q1_2 = max(-127, min(127, __float2int_rn(xv0.z * id1)));
  const int q1_3 = max(-127, min(127, __float2int_rn(xv0.w * id1)));
  const int q1_4 = max(-127, min(127, __float2int_rn(xv1.x * id1)));
  const int q1_5 = max(-127, min(127, __float2int_rn(xv1.y * id1)));
  const int q1_6 = max(-127, min(127, __float2int_rn(xv1.z * id1)));
  const int q1_7 = max(-127, min(127, __float2int_rn(xv1.w * id1)));
  xq1_0 = static_cast<int32_t>(
      static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(q1_0))) |
      (static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(q1_1))) << 8) |
      (static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(q1_2))) << 16) |
      (static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(q1_3))) << 24));
  xq1_1 = static_cast<int32_t>(
      static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(q1_4))) |
      (static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(q1_5))) << 8) |
      (static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(q1_6))) << 16) |
      (static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(q1_7))) << 24));
  const float r0 = xv0.x - static_cast<float>(q1_0) * d1;
  const float r1 = xv0.y - static_cast<float>(q1_1) * d1;
  const float r2 = xv0.z - static_cast<float>(q1_2) * d1;
  const float r3 = xv0.w - static_cast<float>(q1_3) * d1;
  const float r4 = xv1.x - static_cast<float>(q1_4) * d1;
  const float r5 = xv1.y - static_cast<float>(q1_5) * d1;
  const float r6 = xv1.z - static_cast<float>(q1_6) * d1;
  const float r7 = xv1.w - static_cast<float>(q1_7) * d1;
  const float am2 = fmaxf(fmaxf(fmaxf(fabsf(r0), fabsf(r1)), fmaxf(fabsf(r2), fabsf(r3))),
                          fmaxf(fmaxf(fabsf(r4), fabsf(r5)), fmaxf(fabsf(r6), fabsf(r7))));
  d2 = am2 * (1.0f / 127.0f);
  const float id2 = (am2 > 0.f) ? (127.0f / am2) : 0.f;
  xq2_0 = q8_r1_pack4_i8(r0, r1, r2, r3, id2);
  xq2_1 = q8_r1_pack4_i8(r4, r5, r6, r7, id2);
}

template <int RW, int KS, class EP>
__device__ __forceinline__ void q8_r1_dp4a_body(const GemvArgs& a, const EP& ep, int virtual_block, int virtual_grid) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  static_assert(RW == 2 || RW == 4);
  static_assert(KS == 1 || KS == 2 || KS == 4);
  constexpr int RG = 4 / KS;
  __shared__ __align__(16) uint4 sm_w[2][4][RW][18];
  __shared__ float part[KS > 1 ? RG * KS * RW : 1];
  const int n = active_rows(a.hdr, a.rows, 1);
  if (n <= 0) return;
  const int tid = static_cast<int>(threadIdx.x);
  const int lane = tid & 31, warp = tid >> 5;
  const int ks = warp % KS, rg = warp / KS;
  const int b = lane >> 2, pp = lane & 3;
  const int od = 34 * b;
  const int oq = 34 * b + 2 + 8 * pp;
  const int oq_al = oq & ~3;
  const uint32_t oq_sh = (oq & 2) ? 16u : 0u;
  const int col0 = 32 * b + 8 * pp;
  const int pair_r = lane >> 4;
  const int u16 = lane & 15;
  const int nblk = (a.total_rows + RG * RW - 1) / (RG * RW);
  const int nsteps = a.ncols >> 8;

  for (int bg = virtual_block; bg < nblk; bg += virtual_grid) {
    const int o0 = (bg * RG + rg) * RW;
    const uint8_t* wrow[RW];
#pragma unroll
    for (int i = 0; i < RW; ++i) {
      int s, lo;
      seg_of(a, min(o0 + i, a.total_rows - 1), s, lo);
      wrow[i] = a.seg[s].w + static_cast<int64_t>(lo) * a.seg[s].row_bytes;
    }
    auto issue_step = [&](int stage, int st) {
      const size_t step_off = static_cast<size_t>(st) * 272ull;
#pragma unroll
      for (int p = 0; p < RW / 2; ++p) {
        const int r_i = p * 2 + pair_r;
        const uint8_t* src = wrow[r_i] + step_off;
        const uint32_t dst_u = static_cast<uint32_t>(__cvta_generic_to_shared(&sm_w[stage][warp][r_i][u16]));
        asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(dst_u), "l"(src + u16 * 16));
        if (u16 == 0) {
          const uint32_t dst_t = static_cast<uint32_t>(__cvta_generic_to_shared(&sm_w[stage][warp][r_i][16]));
          asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(dst_t), "l"(src + 256));
        }
      }
      asm volatile("cp.async.commit_group;\n" ::: "memory");
    };

    float acc[RW];
#pragma unroll
    for (int i = 0; i < RW; ++i) acc[i] = 0.f;

    if (ks < nsteps) issue_step(0, ks);
    int iter = 0;
    for (int st = ks; st < nsteps; st += KS, ++iter) {
      const int cur = iter & 1;
      const int nxt = cur ^ 1;
      const bool has_nxt = (st + KS < nsteps);
      if (has_nxt) issue_step(nxt, st + KS);

      const float4 xv0 = __ldg(reinterpret_cast<const float4*>(a.x + st * 256 + col0));
      const float4 xv1 = __ldg(reinterpret_cast<const float4*>(a.x + st * 256 + col0 + 4));
      int32_t xq1_0, xq1_1, xq2_0, xq2_1;
      float d1, d2;
      q8_r1_quant8_2limb_4lane(xv0, xv1, xq1_0, xq1_1, d1, xq2_0, xq2_1, d2);

      if (has_nxt) {
        asm volatile("cp.async.wait_group 1;\n" ::: "memory");
      } else {
        asm volatile("cp.async.wait_group 0;\n" ::: "memory");
      }
      __syncwarp();

#pragma unroll
      for (int i = 0; i < RW; ++i) {
        const uint8_t* sb = reinterpret_cast<const uint8_t*>(sm_w[cur][warp][i]);
        const uint16_t dh = *reinterpret_cast<const uint16_t*>(sb + od);
        const uint32_t* qp = reinterpret_cast<const uint32_t*>(sb + oq_al);
        const uint32_t t0 = qp[0], t1 = qp[1], t2 = qp[2];
        const int32_t w0 = static_cast<int32_t>(__funnelshift_r(t0, t1, oq_sh));
        const int32_t w1 = static_cast<int32_t>(__funnelshift_r(t1, t2, oq_sh));
        int s1 = __dp4a(w0, xq1_0, 0);
        s1 = __dp4a(w1, xq1_1, s1);
        int s2 = __dp4a(w0, xq2_0, 0);
        s2 = __dp4a(w1, xq2_1, s2);
        acc[i] = fmaf(f16f(dh), fmaf(static_cast<float>(s1), d1, static_cast<float>(s2) * d2), acc[i]);
      }
      __syncwarp();
    }

#pragma unroll
    for (int i = 0; i < RW; ++i) acc[i] = group_sum<32>(acc[i]);
    if constexpr (KS == 1) {
      if (lane < RW) {
        float v = 0.f;
#pragma unroll
        for (int ii = 0; ii < RW; ++ii) if (ii == lane) v = acc[ii];
        if (o0 + lane < a.total_rows) {
          int s, lo;
          seg_of(a, o0 + lane, s, lo);
          ep.store(a, s, lo, 0, v);
        }
      }
    } else {
      if (lane == 0) {
#pragma unroll
        for (int i = 0; i < RW; ++i) part[(rg * KS + ks) * RW + i] = acc[i];
      }
      __syncthreads();
      if (ks == 0 && lane < RW) {
        const int o = o0 + lane;
        if (o < a.total_rows) {
          float v = part[(rg * KS + 0) * RW + lane];
#pragma unroll
          for (int k = 1; k < KS; ++k) v += part[(rg * KS + k) * RW + lane];
          int s, lo;
          seg_of(a, o, s, lo);
          ep.store(a, s, lo, 0, v);
        }
      }
      __syncthreads();
    }
  }
#else
  (void)a; (void)ep; (void)virtual_block; (void)virtual_grid;
#endif
}

inline bool ampere_q8_r1_dp4a_on() {
  static const bool on = [] {
    const char* e = std::getenv("VX_AMPERE_Q8_R1_DP4A");
    // Opt-in only: A100 SXM4 ablation showed R=1 Q8_0 GEMV is HBM-bound where direct __ldg gemv2_wide
    // outperforms SMEM cp.async + 2-limb dp4a re-quantization (+3.3 tok/s at R=1 with default OFF).
    return (e && *e && std::atoi(e) != 0);
  }();
  return on;
}

bool compiled_ampere_q8_r1_sm80();
#endif

// true when (format, K) has a v2 kernel
inline bool gemv2_supported(int type, int ncols) {
  if (ncols <= 0) return false;
  switch (type) {
    case T_F16: case T_BF16: case T_F32: return ncols % 8 == 0;
    case T_Q8_0: return ncols % 32 == 0 && (ncols / 32 * 34) % 4 == 0;  // rows start 4-aligned (the wide loads)
    case T_Q2_0: return ncols % 64 == 0 && (ncols / 64 * 18) % 4 == 0;
    case T_Q4_0: case T_Q4_1: case T_Q5_0: case T_Q5_1: case T_Q8_1:
    case T_IQ4_NL: case T_MXFP4: return ncols % 32 == 0;
    case T_GGML_NVFP4: return ncols % 64 == 0;
    case T_Q1_0: return ncols % 128 == 0;
    case T_FITQ_T2: case T_FITQ_T2P5: case T_FITQ_T3: case T_FITQ_T3P5: case T_FITQ_T4: case T_FITQ_T5:
      return ncols % 128 == 0;
    case T_NVFP4: return ncols % 32 == 0 && (ncols % 512 != 0 || (ncols / 32 * 18) % 4 == 0);
    case T_NVFP3: return ncols % 32 == 0 && (ncols % 512 != 0 || (ncols / 32 * 14) % 4 == 0);
    case T_Q2_K: case T_Q3_K: case T_IQ2_S: return ncols % 256 == 0;
    case T_Q4_K: case T_Q5_K: case T_Q6_K: case T_IQ4_XS: case T_IQ3_XXS: case T_IQ3_S: return ncols % 512 == 0;
    default: return false;
  }
}

// Bucket 3: a 3-row window runs the T = 3 kernel for formats where T = 3 is faster than T = 4
// (Q4_K / Q5_K / IQ4_XS / IQ4_NL), else the bucket-4 kernel and shape (Q6_K
// 2560 x 10240, Q8_0, BF16, F32 are no faster at 3). A row's summation order depends on (format, K, KS) only, so every
// output is bit-identical to the bucket-4 run.

inline bool gemv2_t16_supported(int type, int ncols) {
  switch (type) {
    case T_F16: case T_BF16: case T_F32: case T_Q8_0: return ncols > 0 && (ncols % 256) == 0;
    case T_Q4_K: case T_Q5_K: case T_Q6_K: case T_IQ4_XS: return ncols > 0 && (ncols % 512) == 0;
    default: return false;
  }
}


}  // namespace vx::kern::dense
