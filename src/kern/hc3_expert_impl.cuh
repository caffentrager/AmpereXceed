#pragma once
// Routed experts with q8_1 activations on the S3 cell layout:
// A launch's cells (cell_ptr per (row, rank); 0 = a CPU-lane cell, rows past n_rows = padding) are grouped by expert
// blob: cells of one blob in cell order, groups in the order of their first cell - grp_ptr / grp_start / n_groups,
// ent_tok (the cell's window row) and ent_dst (the cell) - built along with the window rows' q8_1 activations by one
// prep launch. Then:
//
//   gate/up : gulop_kernel ("one pass": a group of <= GRP_NC entries is one unit per 16-row tile,
//             the lane's 5 weight items loaded before the activation staging, the grid table staged in shared memory)
//   SwiGLU  : swiglu_q8_1_entries_kernel (h as q8_1 blocks per entry) or, for a down without a q8_1 kernel here, the fp32
//             h of each cell for the v4 / v2 down (hbuf[cell], dense_expert.cuh's layout)
//   down    : exp_down_pre_kernel<20> (IQ4_NL / Q8_0), exp_down_v2_kernel (Q2_0),
//             writing dbuf[ent_dst[e]] = the cell's output row
// Activations are int8 (q8_1, 32-value blocks): not the fp32 path's bits;
// graded by the reference check (mean teacher-forced KL <= 0.001 and 4-prompt greedy match, or quality-gate evaluation
// if lossy).
// Provenance:
//   - gulop_kernel, gop_*, gul_*, GulGrid, GulAct, gul_sumi: VoltaXceed (MIT, VoltaXceed)
//   - exp_down_pre_kernel, exp_down_v2_kernel: VoltaXceed (MIT, VoltaXceed)
//   - 2-limb quantization (q8_2l_store, LIMBS=2), h_q8_1_entries_kernel, weighted split, L4 lane reader: VoltaXceed (MIT)
//   - Split<20/42> (load / apply), the W structs of Split<16/17/18/21/22>, get_int_b2 / b4, get_int_from_table_16,
//     q8_1_store, quantize_q8_1 / swiglu_q8_1_entries: Strata (commit 8183c6b6, src/kernels/cuda/iq_kernels.cu),
//     MIT, Copyright (c) 2026 Niko1221 and the Strata contributors; its dot
//     products follow llama.cpp ggml-cuda vecdotq.cuh (MIT (c) 2023-2026 The ggml authors)
//   - q8_1_finite / q8_1_quant / q8_1_ds: Strata (commit 8183c6b6, include/strata/kernels/q8_1_finite.hpp, MIT)
//   - VX_HC3_* environment controls select between 1-limb q8_1, 2-limb q8_1, and fp32 fallback paths
//     for gate/up and down projections.
#include <cstdio>
#include <atomic>
#include <cstdlib>
#include <mutex>
#include <cuda_fp16.h>
#include "kern/dense_expert.cuh"
#include "kern/fitq_hc3.cuh"
#include "kern/expert_lane_layout.h"
#include "quant/nvfp4.h"

namespace vx::kern::hc3 {

// ---- ggml blocks (ggml-common.h layouts)
inline constexpr int QK_K = 256;
// block_q8_1 defined in kern/hc3_expert.cuh
struct block_q8_0 { half d; int8_t qs[32]; };
struct block_q4_k { half d; half dmin; uint8_t scales[12]; uint8_t qs[QK_K / 2]; };
struct block_q5_k { half d; half dmin; uint8_t scales[12]; uint8_t qh[QK_K / 8]; uint8_t qs[QK_K / 2]; };
struct block_iq2_xxs { half d; uint16_t qs[QK_K / 8]; };
struct block_iq2_xs { half d; uint16_t qs[QK_K / 8]; uint8_t scales[QK_K / 32]; };
struct block_iq2_s { half d; uint8_t qs[QK_K / 4]; uint8_t qh[QK_K / 32]; uint8_t scales[QK_K / 32]; };
struct block_iq3_xxs { half d; uint8_t qs[3 * QK_K / 8]; };
struct block_iq3_s { half d; uint8_t qs[QK_K / 4]; uint8_t qh[QK_K / 32]; uint8_t signs[QK_K / 8]; uint8_t scales[QK_K / 64]; };
struct block_iq4_nl { half d; uint8_t qs[16]; };
struct block_iq4_xs { half d; uint16_t scales_h; uint8_t scales_l[QK_K / 64]; uint8_t qs[QK_K / 2]; };
struct block_q2_0 { half d; uint8_t qs[16]; };
static_assert(sizeof(block_q8_1) == 36 && sizeof(block_q8_0) == 34 && sizeof(block_q4_k) == 144 && sizeof(block_q5_k) == 176 &&
              sizeof(block_iq3_xxs) == 98 && sizeof(block_iq3_s) == 110 && sizeof(block_iq2_s) == 82 &&
              sizeof(block_iq4_nl) == 18 && sizeof(block_iq4_xs) == 136 && sizeof(block_q2_0) == 18, "ggml block sizes");

// the expert blob ([gate | up | down], GGUF rows): layout fields read by the kernels
// Layout defined in kern/hc3_expert.cuh
inline constexpr int GRP_NC = 4;  // entries a unit computes at once (a row adds at most one entry to a blob)
inline constexpr int GUL_XB = 80;  // q8_1 blocks per activation row (n_embd 2560)

// ---- llama.cpp helpers (vecdotq.cuh, via Strata)
__device__ __forceinline__ int get_int_b2(const void* x, const int& i32) {
  const uint16_t* x16 = (const uint16_t*) x;
  int x32 = x16[2 * i32 + 0] << 0;
  x32 |= x16[2 * i32 + 1] << 16;
  return x32;
}
__device__ __forceinline__ int get_int_b4(const void* x, const int& i32) { return ((const int*) x)[i32]; }
// Evict-first streaming loads: expert weight bytes are read through the
// read-only path (ld.global.cs.nc, SASS LDG.E.EF), so the window's ~2.35 GB expert stream does not push the dense
// kernels' code and activations out of L2 (used together with the
// dense streams). The same bytes as get_int_b2 / the struct fields: bits unchanged.
__device__ __forceinline__ uint32_t wld_u32(const void* p) {
  uint32_t v;
  asm("ld.global.cs.nc.u32 %0, [%1];" : "=r"(v) : "l"(p));
  return v;
}
__device__ __forceinline__ uint32_t wld_u16(const void* p) {
  uint32_t v;
  asm("ld.global.cs.nc.u16 %0, [%1];" : "=r"(v) : "l"(p));
  return v;
}
__device__ __forceinline__ uint32_t wld_u8(const void* p) {
  uint32_t v;
  asm("ld.global.cs.nc.u8 %0, [%1];" : "=r"(v) : "l"(p));
  return v;
}
__device__ __forceinline__ int wld_b2(const void* x, int i32) {  // get_int_b2 of weight bytes
  const uint16_t* x16 = (const uint16_t*) x;
  return (int) (wld_u16(x16 + 2 * i32) | (wld_u16(x16 + 2 * i32 + 1) << 16));
}
__device__ __forceinline__ int2 get_int_from_table_16(const int& q4, const int8_t* table) {
  const uint32_t* table32 = (const uint32_t*) table;
  uint32_t tmp[2];
  const uint32_t low_high_selection_indices = (0x32103210 | ((q4 & 0x88888888) >> 1));
#pragma unroll
  for (uint32_t i = 0; i < 2; ++i) {
    const uint32_t shift = 16 * i;
    const uint32_t low = __byte_perm(table32[0], table32[1], q4 >> shift);
    const uint32_t high = __byte_perm(table32[2], table32[3], q4 >> shift);
    tmp[i] = __byte_perm(low, high, low_high_selection_indices >> shift);
  }
  return make_int2(__byte_perm(tmp[0], tmp[1], 0x6420), __byte_perm(tmp[0], tmp[1], 0x7531));
}
// ggml_cuda_dp4a defined in kern/hc3_expert.cuh

// ---- q8_1 (Strata quantize.cu + q8_1_finite.hpp)
inline constexpr float kHalfMax = 65504.0f;
__device__ __forceinline__ float q8_1_finite(const float v) { return fabsf(v) > kHalfMax ? copysignf(kHalfMax, v) : v; }
__device__ __forceinline__ int8_t q8_1_quant(const float xi, const float d, const float amax) {
  if (amax == 0.0f) return 0;
  const float q = roundf(xi / d);
  return (int8_t) (q > 127.0f ? 127.0f : q < -127.0f ? -127.0f : q);
}
__device__ __forceinline__ half2 q8_1_ds(const float d, const float sum) {
  return make_half2(__float2half(q8_1_finite(d)), __float2half(q8_1_finite(sum)));
}
// value i of a q8_1 row set (the warp holds block i / 32, lane = i % 32)
__device__ __forceinline__ void q8_1_store(const float xi, block_q8_1* __restrict__ y, const long long i) {
  const float amax = warp_max_pos_f32(fabsf(xi));
  float sum = xi;
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) sum += __shfl_xor_sync(0xffffffffu, sum, o);
  const float d = q8_1_finite(amax / 127.0f);
  const int8_t q = q8_1_quant(xi, d, amax);
  const long long ib = i / 32, iqs = i % 32;
  y[ib].qs[iqs] = q;
  if (iqs == 0) y[ib].ds = q8_1_ds(d, sum);
}
// Two-limb q8_1 quantization: x = d1 q1 + d2 q2 as two q8_1 limbs. Each scale is rounded UP to a half first and
// the values are quantized with that half, so the scale carries no rounding error; q2 quantizes the residual x - d1 q1
// (exact in fp32: d1 has 11 significant bits, q1 8). Error <= d2 / 2 ~ amax / 64516. The sum halves are 0 (the grid
// gate/up formats do not read them).
__device__ __forceinline__ float q8_2l_scale(float amax) {
  return amax == 0.0f ? 0.0f : __half2float(__float2half_ru(q8_1_finite(amax / 127.0f)));
}
__device__ __forceinline__ float q8_2l_q(float v, float d) { return d == 0.0f ? 0.0f : fminf(127.0f, fmaxf(-127.0f, rintf(v / d))); }
__device__ __forceinline__ void q8_2l_store(const float xi, block_q8_1* __restrict__ y, block_q8_1* __restrict__ y2, const long long i) {
  const float amax = warp_max_pos_f32(fabsf(xi));
  const float d1 = q8_2l_scale(amax), q1 = q8_2l_q(xi, d1);
  const float r = __fmaf_rn(-d1, q1, xi);
  const float rmax = warp_max_pos_f32(fabsf(r));
  const float d2 = q8_2l_scale(rmax), q2 = q8_2l_q(r, d2);
  const long long ib = i / 32, iqs = i % 32;
  y[ib].qs[iqs] = (int8_t) q1;
  y2[ib].qs[iqs] = (int8_t) q2;
  if (iqs == 0) {
    y[ib].ds = make_half2(__float2half(d1), __float2half(0.0f));
    y2[ib].ds = make_half2(__float2half(d2), __float2half(0.0f));
  }
}

// ---- Split (Strata iq_kernels.cu): the W structs gulop decodes into; load / apply of the down formats
// kGulQ8, kGulMxfp4, kGulNvfp4 defined in kern/hc3_expert.cuh
template <int TY> struct Split;
template <> struct Split<8> {  // Q8_0 down
  struct W { int v[4]; float dw; };
  __device__ static W load(const void* __restrict__ vbq, int kbx, int iqs) {
    const block_q8_0* bq8 = (const block_q8_0*) vbq + kbx;
    W r;
#pragma unroll
    for (int l = 0; l < 4; ++l) r.v[l] = wld_b2(bq8->qs, iqs + l);
    r.dw = __half2float(__ushort_as_half((unsigned short) wld_u16(&bq8->d)));
    return r;
  }
  __device__ static float apply(const W& r, const block_q8_1* __restrict__ bq8_1, int iqs) {
    const int* q8 = (const int*) bq8_1->qs + iqs;
    int sumi = 0;
#pragma unroll
    for (int l = 0; l < 4; ++l) sumi = ggml_cuda_dp4a(r.v[l], q8[l], sumi);
    const float d = r.dw * __low2float(bq8_1->ds);
    return d * sumi;
  }
};
template <> struct Split<12> {  // Q4_K gulop + down (256 elems = 144 B, 8 x 32-elem sub-blocks)
  struct W { int g[8]; int sc, m; float dw, dmin; };
  __device__ static W load(const void* __restrict__ vbq, int kbx, int iqs) {
    const block_q4_k* b = (const block_q4_k*) vbq + kbx;
    const int ib = iqs >> 1;
    const int shift = (ib & 1) * 4;
    const uint8_t* qs32 = b->qs + 32 * (ib >> 1);
    W r;
#pragma unroll
    for (int p = 0; p < 4; ++p) {
      const uint32_t v0 = (uint32_t) wld_b2(qs32, 2 * p + 0);
      const uint32_t v1 = (uint32_t) wld_b2(qs32, 2 * p + 1);
      r.g[2 * p + 0] = (int) ((v0 >> shift) & 0x0f0f0f0fu);
      r.g[2 * p + 1] = (int) ((v1 >> shift) & 0x0f0f0f0fu);
    }
    r.dw = __half2float(__ushort_as_half((unsigned short) wld_u16(&b->d)));
    r.dmin = __half2float(__ushort_as_half((unsigned short) wld_u16(&b->dmin)));
    if (ib < 4) {
      r.sc = (int) (wld_u8(&b->scales[ib]) & 63u);
      r.m = (int) (wld_u8(&b->scales[ib + 4]) & 63u);
    } else {
      const uint32_t s_hi = wld_u8(&b->scales[ib + 4]);
      r.sc = (int) ((s_hi & 0x0fu) | ((wld_u8(&b->scales[ib - 4]) >> 6) << 4));
      r.m = (int) ((s_hi >> 4) | ((wld_u8(&b->scales[ib]) >> 6) << 4));
    }
    return r;
  }
  __device__ static float apply(const W& r, const block_q8_1* __restrict__ bq8_base, int iqs) {
    const block_q8_1* bq = bq8_base + (iqs >> 1);
    const int* q8 = (const int*) bq->qs;
    int sumi = 0, xsum = 0;
#pragma unroll
    for (int l = 0; l < 8; ++l) {
      sumi = ggml_cuda_dp4a(r.g[l], q8[l], sumi);
      xsum = ggml_cuda_dp4a(q8[l], 0x01010101, xsum);
    }
    const float dlo = __low2float(bq->ds);
    return __fmaf_rn(__fmul_rn(r.dw, dlo), __int2float_rn(sumi * r.sc),
                     __fmul_rn(__fmul_rn(-r.dmin, dlo), __int2float_rn(r.m * xsum)));
  }
};
template <> struct Split<13> {  // Q5_K down (256 elems = 176 B, 8 x 32-elem sub-blocks; unsigned 5-bit [0..31] fits int8)
  struct W { int g[8]; int sc, m; float dw, dmin; };
  __device__ static W load(const void* __restrict__ vbq, int kbx, int iqs) {
    const block_q5_k* b = (const block_q5_k*) vbq + kbx;
    const int ib = iqs >> 1;
    const int shift = (ib & 1) * 4;
    const uint8_t* qs32 = b->qs + 32 * (ib >> 1);
    W r;
#pragma unroll
    for (int p = 0; p < 4; ++p) {
      const uint32_t v0 = (uint32_t) wld_b2(qs32, 2 * p + 0);
      const uint32_t v1 = (uint32_t) wld_b2(qs32, 2 * p + 1);
      const uint32_t h0 = (uint32_t) wld_b2(b->qh, 2 * p + 0);
      const uint32_t h1 = (uint32_t) wld_b2(b->qh, 2 * p + 1);
      r.g[2 * p + 0] = (int) (((v0 >> shift) & 0x0f0f0f0fu) | (((h0 >> ib) & 0x01010101u) << 4));
      r.g[2 * p + 1] = (int) (((v1 >> shift) & 0x0f0f0f0fu) | (((h1 >> ib) & 0x01010101u) << 4));
    }
    r.dw = __half2float(__ushort_as_half((unsigned short) wld_u16(&b->d)));
    r.dmin = __half2float(__ushort_as_half((unsigned short) wld_u16(&b->dmin)));
    if (ib < 4) {
      r.sc = (int) (wld_u8(&b->scales[ib]) & 63u);
      r.m = (int) (wld_u8(&b->scales[ib + 4]) & 63u);
    } else {
      const uint32_t s_hi = wld_u8(&b->scales[ib + 4]);
      r.sc = (int) ((s_hi & 0x0fu) | ((wld_u8(&b->scales[ib - 4]) >> 6) << 4));
      r.m = (int) ((s_hi >> 4) | ((wld_u8(&b->scales[ib]) >> 6) << 4));
    }
    return r;
  }
  __device__ static float apply(const W& r, const block_q8_1* __restrict__ bq8_base, int iqs) {
    const block_q8_1* bq = bq8_base + (iqs >> 1);
    const int* q8 = (const int*) bq->qs;
    int sumi = 0, xsum = 0;
#pragma unroll
    for (int l = 0; l < 8; ++l) {
      sumi = ggml_cuda_dp4a(r.g[l], q8[l], sumi);
      xsum = ggml_cuda_dp4a(q8[l], 0x01010101, xsum);
    }
    const float dlo = __low2float(bq->ds);
    return __fmaf_rn(__fmul_rn(r.dw, dlo), __int2float_rn(sumi * r.sc),
                     __fmul_rn(__fmul_rn(-r.dmin, dlo), __int2float_rn(r.m * xsum)));
  }
};
template <> struct Split<16> { struct W { int g[8]; int ls; float dw; }; };
struct SplitLs2 { struct W { int g[8]; int ls0, ls1; float dw; }; };
template <> struct Split<17> : SplitLs2 {};
template <> struct Split<22> : SplitLs2 {};
template <> struct Split<18> { struct W { int g[8]; int ls; float dw; }; };
template <> struct Split<21> { struct W { int g[8]; int ls; float dw; }; };
template <> struct Split<23> {  // IQ4_XS gulop + down (256 elems = 136 B, 8 x 32-elem sub-blocks)
  struct W { int g[8]; int ls; float dw; };
  __device__ static W load(const void* __restrict__ vbq, int kbx, int iqs) {
    const block_iq4_xs* b = (const block_iq4_xs*) vbq + kbx;
    const int ib = iqs >> 1;
    const uint8_t* qs16 = b->qs + 16 * ib;
    W r;
#pragma unroll
    for (int l = 0; l < 4; ++l) {
      const int2 v = get_int_from_table_16(wld_b2(qs16, l), d_kvalues_iq4nl);
      r.g[l] = v.x;
      r.g[l + 4] = v.y;
    }
    const uint32_t sh = wld_u16(&b->scales_h);
    const uint32_t sl = wld_u8(&b->scales_l[ib >> 1]);
    r.ls = (int) ((int8_t) ((int) (((sl >> (4 * (ib & 1))) & 0x0fu) | (((sh >> (2 * ib)) & 3u) << 4)) - 32));
    r.dw = __half2float(__ushort_as_half((unsigned short) wld_u16(&b->d)));
    return r;
  }
  __device__ static float apply(const W& r, const block_q8_1* __restrict__ bq8_base, int iqs) {
    const block_q8_1* bq = bq8_base + (iqs >> 1);
    const int* q8 = (const int*) bq->qs;
    int sumi = 0;
#pragma unroll
    for (int l = 0; l < 8; ++l) sumi = ggml_cuda_dp4a(r.g[l], q8[l], sumi);
    return __fmul_rn(__fmul_rn(r.dw, __low2float(bq->ds)), __int2float_rn(sumi * r.ls));
  }
};
template <> struct Split<kGulQ8> { struct W { int g[8]; int ls; float dw; }; };  // Q8_0 gulop
template <> struct Split<kGulMxfp4> { struct W { int g[8]; int ls; float dw; }; };  // MXFP4 gulop
template <> struct Split<kGulNvfp4> { struct W { int g[8]; float dw, s1; }; };      // VX_NVFP4 gulop (dw = s0 * 0.5, s1 = s1 * 0.5)
template <> struct Split<39> {  // MXFP4 down (32 elems = 17 B: 1B UE8M0 + 16B E2M1)
  struct W { int2 v[2]; float dw; };
  __device__ static W load(const void* __restrict__ vbq, int kbx, int iqs) {
    const uint8_t* p = static_cast<const uint8_t*>(vbq) + static_cast<size_t>(kbx) * 17u;
    const uintptr_t pa = reinterpret_cast<uintptr_t>(p);
    const uint8_t* base4 = reinterpret_cast<const uint8_t*>(pa & ~uintptr_t(3));
    const uint32_t sh = static_cast<uint32_t>(pa & 3u) * 8u;
    const uint32_t u0 = wld_u32(base4);
    W r;
    r.dw = quant::nvfp::ue8m0_to_f32_half(static_cast<uint8_t>((u0 >> sh) & 0xffu));
    const uint32_t sh_q = static_cast<uint32_t>((pa + 1u) & 3u) * 8u;
    const int w0 = static_cast<int>(((pa & 3u) + 1u) >> 2) + iqs;
    const uint32_t q0 = (w0 == 0) ? u0 : wld_u32(base4 + 4 * w0);
    const uint32_t q1 = wld_u32(base4 + 4 * (w0 + 1));
    const uint32_t q2 = sh_q ? wld_u32(base4 + 4 * (w0 + 2)) : 0u;
    const uint32_t qw0 = sh_q ? __funnelshift_r(q0, q1, sh_q) : q0;
    const uint32_t qw1 = sh_q ? __funnelshift_r(q1, q2, sh_q) : q1;
    r.v[0] = make_int2(static_cast<int>(quant::nvfp::e2m1_nibbles4_to_i8x4(qw0 & 0x0f0f0f0fu)),
                       static_cast<int>(quant::nvfp::e2m1_nibbles4_to_i8x4((qw0 >> 4) & 0x0f0f0f0fu)));
    r.v[1] = make_int2(static_cast<int>(quant::nvfp::e2m1_nibbles4_to_i8x4(qw1 & 0x0f0f0f0fu)),
                       static_cast<int>(quant::nvfp::e2m1_nibbles4_to_i8x4((qw1 >> 4) & 0x0f0f0f0fu)));
    return r;
  }
  __device__ static float apply(const W& r, const block_q8_1* __restrict__ bq8_1, int iqs) {
    const int* q8 = (const int*) bq8_1->qs + iqs;
    int sumi = 0;
#pragma unroll
    for (int l = 0; l < 2; ++l) {
      sumi = ggml_cuda_dp4a(r.v[l].x, q8[l + 0], sumi);
      sumi = ggml_cuda_dp4a(r.v[l].y, q8[l + 4], sumi);
    }
    return (r.dw * __low2float(bq8_1->ds)) * sumi;
  }
};
template <> struct Split<54> {  // VX_NVFP4 down (32 elems = 18 B: 2B E4M3 scales + 16B E2M1)
  struct W { int2 v[2]; float s0, s1; };
  __device__ static W load(const void* __restrict__ vbq, int kbx, int iqs) {
    const uint8_t* p = static_cast<const uint8_t*>(vbq) + static_cast<size_t>(kbx) * 18u;
    const bool odd = (reinterpret_cast<uintptr_t>(p) & 3u) != 0u;
    const uint8_t* base4 = p - (odd ? 2 : 0);
    uint32_t u[5];
#pragma unroll
    for (int i = 0; i < 5; ++i) u[i] = wld_u32(base4 + 4 * i);
    const uint32_t s01 = odd ? (u[0] >> 16) : (u[0] & 0xffffu);
    W r;
    r.s0 = quant::nvfp::e4m3_to_f32(static_cast<uint8_t>(s01 & 0xffu)) * 0.5f;
    r.s1 = quant::nvfp::e4m3_to_f32(static_cast<uint8_t>((s01 >> 8) & 0xffu)) * 0.5f;
#pragma unroll
    for (int l = 0; l < 2; ++l) {
      const int li = iqs + l;
      const uint32_t qw = odd ? u[li + 1] : __funnelshift_r(u[li], u[li + 1], 16);
      r.v[l] = make_int2(static_cast<int>(quant::nvfp::e2m1_nibbles4_to_i8x4(qw & 0x0f0f0f0fu)),
                         static_cast<int>(quant::nvfp::e2m1_nibbles4_to_i8x4((qw >> 4) & 0x0f0f0f0fu)));
    }
    return r;
  }
  __device__ static float apply(const W& r, const block_q8_1* __restrict__ bq8_1, int iqs) {
    const int* q8 = (const int*) bq8_1->qs + iqs;
    int sum0 = 0, sum1 = 0;
#pragma unroll
    for (int l = 0; l < 2; ++l) {
      sum0 = ggml_cuda_dp4a(r.v[l].x, q8[l + 0], sum0);
      sum1 = ggml_cuda_dp4a(r.v[l].y, q8[l + 4], sum1);
    }
    const float dlo = __low2float(bq8_1->ds);
    return __fmaf_rn(__fmul_rn(r.s1, dlo), __int2float_rn(sum1), __fmul_rn(__fmul_rn(r.s0, dlo), __int2float_rn(sum0)));
  }
};
template <> struct Split<20> {  // IQ4_NL
  struct W { int2 v[2]; float dw; };
  __device__ static W load(const void* __restrict__ vbq, int kbx, int iqs) {
    const block_iq4_nl* bq4 = (const block_iq4_nl*) vbq + kbx;
    W r;
#pragma unroll
    for (int l = 0; l < 2; ++l) r.v[l] = get_int_from_table_16(wld_b2(bq4->qs, iqs + l), d_kvalues_iq4nl);
    r.dw = __half2float(__ushort_as_half((unsigned short) wld_u16(&bq4->d)));
    return r;
  }
  __device__ static float apply(const W& r, const block_q8_1* __restrict__ bq8_1, int iqs) {
    const int* q8 = (const int*) bq8_1->qs + iqs;
    int sumi = 0;
#pragma unroll
    for (int l = 0; l < 2; ++l) {
      sumi = ggml_cuda_dp4a(r.v[l].x, q8[l + 0], sumi);
      sumi = ggml_cuda_dp4a(r.v[l].y, q8[l + 4], sumi);
    }
    const float d = r.dw * __low2float(bq8_1->ds);
    return d * sumi;
  }
};
template <> struct Split<42> {  // Q2_0
  struct W { int qx[4], qy[4]; float d2; };
  __device__ static W load(const void* __restrict__ vbq, int kbx, int iqs) {
    const block_q2_0* bq2_0 = (const block_q2_0*) vbq + kbx;
    W r;
    r.d2 = __half2float(__ushort_as_half((unsigned short) wld_u16(&bq2_0->d)));
    const int16_t* qs = (const int16_t*) bq2_0->qs + iqs * 4;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const int q = (int16_t) wld_u16(qs + j);  // sign-extended as qs[j]: the selector's high nibble
      const int qe = __byte_perm(0x020100FF, 0x020100FF, q >> 0);
      const int qo = __byte_perm(0x020100FF, 0x020100FF, q >> 2);
      r.qx[j] = __byte_perm(qe, qo, 0x5140);
      r.qy[j] = __byte_perm(qe, qo, 0x7362);
    }
    return r;
  }
  __device__ static float apply(const W& r, const block_q8_1* __restrict__ bq8_1, int iqs) {
    const block_q8_1* bq8_1_chunk = bq8_1 + iqs;
    int sumi = 0;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const int u = get_int_b4(bq8_1_chunk->qs, j * 2 + 0);
      const int v = get_int_b4(bq8_1_chunk->qs, j * 2 + 1);
      sumi = ggml_cuda_dp4a(u, r.qx[j], sumi);
      sumi = ggml_cuda_dp4a(v, r.qy[j], sumi);
    }
    const float d8 = __low2float(bq8_1_chunk->ds);
    return r.d2 * d8 * sumi;
  }
};
template <int TY> struct Fmt;  // items per block (ipb), int32 words per item (step), values per block (qk)
template <> struct Fmt<8> { static constexpr int qk = 32, ipb = 2, step = 4; };
template <> struct Fmt<12> { static constexpr int qk = 256, ipb = 8, step = 2; };
template <> struct Fmt<13> { static constexpr int qk = 256, ipb = 8, step = 2; };
template <> struct Fmt<16> { static constexpr int qk = 256, ipb = 8, step = 2; };
template <> struct Fmt<17> { static constexpr int qk = 256, ipb = 8, step = 2; };
template <> struct Fmt<18> { static constexpr int qk = 256, ipb = 8, step = 2; };
template <> struct Fmt<20> { static constexpr int qk = 32, ipb = 2, step = 2; };
template <> struct Fmt<21> { static constexpr int qk = 256, ipb = 8, step = 2; };
template <> struct Fmt<22> { static constexpr int qk = 256, ipb = 8, step = 2; };
template <> struct Fmt<23> { static constexpr int qk = 256, ipb = 8, step = 2; };
template <> struct Fmt<39> { static constexpr int qk = 32, ipb = 2, step = 2; };
template <> struct Fmt<42> { static constexpr int qk = 64, ipb = 2, step = 1; };
template <> struct Fmt<54> { static constexpr int qk = 32, ipb = 2, step = 2; };
template <> struct Fmt<kGulQ8> { static constexpr int qk = 256, ipb = 8, step = 2; };
template <> struct Fmt<kGulMxfp4> { static constexpr int qk = 256, ipb = 8, step = 2; };
template <> struct Fmt<kGulNvfp4> { static constexpr int qk = 256, ipb = 8, step = 2; };

// ---- gate/up helper functions
__device__ __forceinline__ uint32_t gul_sgn(uint32_t t) {  // byte b = 0xFF iff bit 8 b + 7 of t (PRMT sign replicate)
  uint32_t r;
  asm("prmt.b32 %0, %1, 0, 0xBA98;" : "=r"(r) : "r"(t));
  return r;
}
// unpack_ksigns's byte: the 7 sign bits and their parity as bit 7
__device__ __forceinline__ uint32_t gul_ks8(uint32_t v7) { return v7 | ((uint32_t) (__popc(v7) & 1) << 7); }
// g words of a grid pair with sign byte s8: bits 0..3 -> word 0's bytes, bits 4..7 -> word 1's
__device__ __forceinline__ void gul_sign(uint32_t s8, uint32_t gx, uint32_t gy, int& w0, int& w1) {
  const uint32_t m0 = gul_sgn((s8 & 0x0Fu) * 0x10204080u), m1 = gul_sgn((s8 & 0xF0u) * 0x01020408u);
  w0 = (int) ((gx ^ m0) + (m0 & 0x01010101u));
  w1 = (int) ((gy ^ m1) + (m1 & 0x01010101u));
}
template <int TG> struct GulGrid;  // the grid table staged in shared memory (32-bit words)
template <> struct GulGrid<12> { static constexpr int words = 1; __device__ static const uint32_t* src() { return d_iq3xxs_grid; } };
template <> struct GulGrid<16> { static constexpr int words = 512; __device__ static const uint32_t* src() { return (const uint32_t*) d_iq2xxs_grid; } };
template <> struct GulGrid<17> { static constexpr int words = 1024; __device__ static const uint32_t* src() { return (const uint32_t*) d_iq2xs_grid; } };
template <> struct GulGrid<18> { static constexpr int words = 256; __device__ static const uint32_t* src() { return d_iq3xxs_grid; } };
template <> struct GulGrid<21> { static constexpr int words = 512; __device__ static const uint32_t* src() { return d_iq3s_grid; } };
template <> struct GulGrid<22> { static constexpr int words = 2048; __device__ static const uint32_t* src() { return (const uint32_t*) d_iq2s_grid; } };
template <> struct GulGrid<23> { static constexpr int words = 4; __device__ static const uint32_t* src() { return (const uint32_t*) d_kvalues_iq4nl; } };
template <> struct GulGrid<kGulQ8> { static constexpr int words = 1; __device__ static const uint32_t* src() { return d_iq3xxs_grid; } };
template <> struct GulGrid<kGulMxfp4> { static constexpr int words = 1; __device__ static const uint32_t* src() { return d_iq3xxs_grid; } };
template <> struct GulGrid<kGulNvfp4> { static constexpr int words = 1; __device__ static const uint32_t* src() { return d_iq3xxs_grid; } };
// the entries' activations in shared memory as planes: qs halves [c][h][k] as uint4, then ds [c][k]
struct GulAct {
  static constexpr int bytes = GRP_NC * GUL_XB * 32 + GRP_NC * GUL_XB * 4;
  template <int XB = GUL_XB>
  __device__ static void stage_async(uint8_t* buf, const block_q8_1* __restrict__ xq, const int32_t* __restrict__ tok, int n) {
    static_assert(XB > 0 && XB <= GUL_XB, "GulAct XB exceeds shared staging width");
    constexpr int W_PER_ROW = XB * 9;
    uint32_t* q = reinterpret_cast<uint32_t*>(buf);
    uint32_t* ds = reinterpret_cast<uint32_t*>(buf + GRP_NC * GUL_XB * 32);
    for (int i = threadIdx.x; i < n * W_PER_ROW; i += blockDim.x) {
      const int c = i / W_PER_ROW, w = i - c * W_PER_ROW, k = w / 9, j = w - k * 9;
      const uint32_t* gptr = reinterpret_cast<const uint32_t*>(xq + (size_t) tok[c] * XB) + w;
      uint32_t* sptr = (j == 0) ? &ds[c * GUL_XB + k] : &q[((c * 2 + (j - 1) / 4) * GUL_XB + k) * 4 + ((j - 1) & 3)];
      vx::gpu::cp_async_ca_4B(sptr, gptr);
    }
  }
  template <int XB = GUL_XB>
  __device__ static void stage(uint8_t* buf, const block_q8_1* __restrict__ xq, const int32_t* __restrict__ tok, int n) {
    stage_async<XB>(buf, xq, tok, n);
    vx::gpu::cp_async_wait_all();
  }
  template <int LIMBS, int XB = GUL_XB>
  __device__ static void stage_limbs(uint8_t* buf, const block_q8_1* __restrict__ xq, const block_q8_1* __restrict__ xq2,
                                     const int32_t* __restrict__ tok, int n) {
    stage_async<XB>(buf, xq, tok, n);
    if constexpr (LIMBS == 2) stage_async<XB>(buf + bytes, xq2, tok, n);
    vx::gpu::cp_async_wait_all();
  }
  __device__ static void words(const uint8_t* buf, int c, int k, int (&x)[8], float& dlo) {
    const uint4* q = reinterpret_cast<const uint4*>(buf);
    const uint4 a = q[(c * 2 + 0) * GUL_XB + k], b = q[(c * 2 + 1) * GUL_XB + k];
    x[0] = (int) a.x; x[1] = (int) a.y; x[2] = (int) a.z; x[3] = (int) a.w;
    x[4] = (int) b.x; x[5] = (int) b.y; x[6] = (int) b.z; x[7] = (int) b.w;
    const uint32_t ds = reinterpret_cast<const uint32_t*>(buf + GRP_NC * GUL_XB * 32)[c * GUL_XB + k];
    dlo = __half2float(__ushort_as_half((unsigned short) (ds & 0xFFFF)));
  }
};
// the library's integer step (Split<TG>::apply's int part)
template <int TG> __device__ __forceinline__ int gul_sumi(const typename Split<TG>::W& r, const int (&x)[8]);
template <> __device__ __forceinline__ int gul_sumi<12>(const Split<12>::W& r, const int (&x)[8]) {
  int sumi = 0;
#pragma unroll
  for (int j = 0; j < 8; ++j) sumi = ggml_cuda_dp4a(r.g[j], x[j], sumi);
  return sumi * r.sc;
}
template <> __device__ __forceinline__ int gul_sumi<16>(const Split<16>::W& r, const int (&x)[8]) {
  int sumi = 0;
#pragma unroll
  for (int j = 0; j < 8; ++j) sumi = ggml_cuda_dp4a(r.g[j], x[j], sumi);
  return sumi * r.ls / 8;
}
template <> __device__ __forceinline__ int gul_sumi<17>(const Split<17>::W& r, const int (&x)[8]) {
  int sumi0 = 0, sumi1 = 0;
#pragma unroll
  for (int j = 0; j < 4; ++j) sumi0 = ggml_cuda_dp4a(r.g[j], x[j], sumi0);
#pragma unroll
  for (int j = 4; j < 8; ++j) sumi1 = ggml_cuda_dp4a(r.g[j], x[j], sumi1);
  return (sumi0 * r.ls0 + sumi1 * r.ls1 + (sumi0 + sumi1) / 2) / 4;
}
template <> __device__ __forceinline__ int gul_sumi<18>(const Split<18>::W& r, const int (&x)[8]) {
  int sumi = 0;
#pragma unroll
  for (int j = 0; j < 8; ++j) sumi = ggml_cuda_dp4a(r.g[j], x[j], sumi);
  return (r.ls * sumi + sumi / 2) / 2;
}
template <> __device__ __forceinline__ int gul_sumi<21>(const Split<21>::W& r, const int (&x)[8]) {
  int sumi = 0;
#pragma unroll
  for (int j = 0; j < 8; ++j) sumi = ggml_cuda_dp4a(r.g[j], x[j], sumi);
  sumi *= r.ls;
  return sumi;
}
template <> __device__ __forceinline__ int gul_sumi<22>(const Split<22>::W& r, const int (&x)[8]) {
  int sumi0 = 0, sumi1 = 0;
#pragma unroll
  for (int j = 0; j < 4; ++j) sumi0 = ggml_cuda_dp4a(r.g[j], x[j], sumi0);
#pragma unroll
  for (int j = 4; j < 8; ++j) sumi1 = ggml_cuda_dp4a(r.g[j], x[j], sumi1);
  return (sumi0 * r.ls0 + sumi1 * r.ls1 + (sumi0 + sumi1) / 2) / 4;
}
template <> __device__ __forceinline__ int gul_sumi<23>(const Split<23>::W& r, const int (&x)[8]) {
  int sumi = 0;
#pragma unroll
  for (int j = 0; j < 8; ++j) sumi = ggml_cuda_dp4a(r.g[j], x[j], sumi);
  return sumi * r.ls;
}
template <> __device__ __forceinline__ int gul_sumi<kGulQ8>(const Split<kGulQ8>::W& r, const int (&x)[8]) {
  int sumi = 0;
#pragma unroll
  for (int j = 0; j < 8; ++j) sumi = ggml_cuda_dp4a(r.g[j], x[j], sumi);
  return sumi;
}
template <> __device__ __forceinline__ int gul_sumi<kGulMxfp4>(const Split<kGulMxfp4>::W& r, const int (&x)[8]) {
  int sumi = 0;
#pragma unroll
  for (int j = 0; j < 8; ++j) sumi = ggml_cuda_dp4a(r.g[j], x[j], sumi);
  return sumi;
}

// ---- gulop raw-item prefetch: bytes read per item (kbx, iqs)
template <int TG> struct GopRaw;
template <> struct GopRaw<12> { uint32_t qp[4]; uint8_t sc, m; unsigned short d, dmin; };
template <> struct GopRaw<16> { uint32_t q2, aux; unsigned short d; };
template <> struct GopRaw<17> { uint32_t q0, q1; uint8_t sc; unsigned short d; };
template <> struct GopRaw<18> { uint32_t q0, q1, aux; unsigned short d; };
template <> struct GopRaw<21> { uint32_t q0, q1, sg; int qh; uint8_t sc; unsigned short d; };
template <> struct GopRaw<22> { uint32_t qs, sg; int qh; uint8_t sc; unsigned short d; };
template <> struct GopRaw<23> { uint32_t q[4]; int8_t ls; unsigned short d; };
template <> struct GopRaw<kGulQ8> { uint32_t q[8]; unsigned short d; };
template <> struct GopRaw<kGulMxfp4> { uint32_t q[4]; uint8_t e; };
template <> struct GopRaw<kGulNvfp4> { uint32_t q[4]; uint16_t s01; };

__device__ __forceinline__ unsigned short gop_d16(const half& h) { return *reinterpret_cast<const unsigned short*>(&h); }

template <int TG> __device__ __forceinline__ GopRaw<TG> gop_raw(const uint8_t* row, int kbx, int iqs);
template <> __device__ __forceinline__ GopRaw<12> gop_raw<12>(const uint8_t* row, int kbx, int iqs) {
  const block_q4_k* b = (const block_q4_k*) row + kbx;
  GopRaw<12> r;
  const int ib = iqs / 2;
  const int shift = (ib & 1) * 4;
  const uint8_t* qs32 = b->qs + 32 * (ib / 2);
#pragma unroll
  for (int p = 0; p < 4; ++p) {
    const uint32_t v0 = (uint32_t) wld_b2(qs32, 2 * p + 0);
    const uint32_t v1 = (uint32_t) wld_b2(qs32, 2 * p + 1);
    r.qp[p] = ((v0 >> shift) & 0x0f0f0f0fu) | (((v1 >> shift) & 0x0f0f0f0fu) << 4);
  }
  r.d = (unsigned short) wld_u16(&b->d);
  r.dmin = (unsigned short) wld_u16(&b->dmin);
  if (ib < 4) {
    r.sc = (uint8_t) (wld_u8(&b->scales[ib]) & 63u);
    r.m = (uint8_t) (wld_u8(&b->scales[ib + 4]) & 63u);
  } else {
    const uint32_t s_hi = wld_u8(&b->scales[ib + 4]);
    r.sc = (uint8_t) ((s_hi & 0x0fu) | ((wld_u8(&b->scales[ib - 4]) >> 6) << 4));
    r.m = (uint8_t) ((s_hi >> 4) | ((wld_u8(&b->scales[ib]) >> 6) << 4));
  }
  return r;
}
template <> __device__ __forceinline__ GopRaw<16> gop_raw<16>(const uint8_t* row, int kbx, int iqs) {
  const block_iq2_xxs* b = (const block_iq2_xxs*) row + kbx;
  GopRaw<16> r;
  r.q2 = (uint32_t) wld_b2(b->qs, iqs); r.aux = (uint32_t) wld_b2(b->qs, iqs + 1); r.d = (unsigned short) wld_u16(&b->d);
  return r;
}
template <> __device__ __forceinline__ GopRaw<17> gop_raw<17>(const uint8_t* row, int kbx, int iqs) {
  const block_iq2_xs* b = (const block_iq2_xs*) row + kbx;
  GopRaw<17> r;
  r.q0 = (uint32_t) wld_b2(b->qs, iqs + 0); r.q1 = (uint32_t) wld_b2(b->qs, iqs + 1); r.sc = (uint8_t) wld_u8(&b->scales[iqs / 2]);
  r.d = (unsigned short) wld_u16(&b->d);
  return r;
}
template <> __device__ __forceinline__ GopRaw<18> gop_raw<18>(const uint8_t* row, int kbx, int iqs) {
  const block_iq3_xxs* b = (const block_iq3_xxs*) row + kbx;
  GopRaw<18> r;
  r.q0 = (uint32_t) wld_b2(b->qs, iqs); r.q1 = (uint32_t) wld_b2(b->qs, iqs + 1);
  r.aux = (uint32_t) wld_b2(b->qs, QK_K / 16 + iqs / 2); r.d = (unsigned short) wld_u16(&b->d);
  return r;
}
template <> __device__ __forceinline__ GopRaw<21> gop_raw<21>(const uint8_t* row, int kbx, int iqs) {
  const block_iq3_s* b = (const block_iq3_s*) row + kbx;
  GopRaw<21> r;
  r.q0 = (uint32_t) wld_b2(b->qs, iqs + 0); r.q1 = (uint32_t) wld_b2(b->qs, iqs + 1); r.qh = (int) wld_u8(&b->qh[iqs / 2]);
  r.sg = (uint32_t) wld_b2(b->signs, iqs / 2); r.sc = (uint8_t) wld_u8(&b->scales[iqs / 4]); r.d = (unsigned short) wld_u16(&b->d);
  return r;
}
template <> __device__ __forceinline__ GopRaw<22> gop_raw<22>(const uint8_t* row, int kbx, int iqs) {
  const block_iq2_s* b = (const block_iq2_s*) row + kbx;
  GopRaw<22> r;
  r.qs = (uint32_t) wld_b2(b->qs, iqs / 2); r.qh = (int) wld_u8(&b->qh[iqs / 2]); r.sg = (uint32_t) wld_b2(b->qs, QK_K / 32 + iqs / 2);
  r.sc = (uint8_t) wld_u8(&b->scales[iqs / 2]); r.d = (unsigned short) wld_u16(&b->d);
  return r;
}
template <> __device__ __forceinline__ GopRaw<23> gop_raw<23>(const uint8_t* row, int kbx, int iqs) {
  const block_iq4_xs* b = (const block_iq4_xs*) row + kbx;
  GopRaw<23> r;
  const int ib = iqs / 2;
  const uint8_t* qs16 = b->qs + 16 * ib;
#pragma unroll
  for (int l = 0; l < 4; ++l) r.q[l] = (uint32_t) wld_b2(qs16, l);
  r.d = (unsigned short) wld_u16(&b->d);
  const uint32_t sh = wld_u16(&b->scales_h);
  const uint32_t sl = wld_u8(&b->scales_l[ib / 2]);
  r.ls = (int8_t) ((int) (((sl >> (4 * (ib & 1))) & 0x0fu) | (((sh >> (2 * ib)) & 3u) << 4)) - 32);
  return r;
}
template <> __device__ __forceinline__ GopRaw<kGulQ8> gop_raw<kGulQ8>(const uint8_t* row, int kbx, int iqs) {
  const int k = 8 * kbx + (iqs / 2);
  const block_q8_0* b = (const block_q8_0*) row + k;
  GopRaw<kGulQ8> r;
  if (((uintptr_t) row & 3u) == 0u) {
    const bool odd = (k & 1) != 0;
    const uint8_t* ubase = (const uint8_t*) b - (odd ? 2 : 0);
    uint32_t u[9];
#pragma unroll
    for (int l = 0; l < 9; ++l) u[l] = wld_u32(ubase + 4 * l);
    r.d = (unsigned short) (odd ? (u[0] >> 16) : (u[0] & 0xFFFFu));
#pragma unroll
    for (int l = 0; l < 8; ++l) r.q[l] = odd ? u[l + 1] : __funnelshift_r(u[l], u[l + 1], 16);
  } else {
#pragma unroll
    for (int l = 0; l < 8; ++l) r.q[l] = (uint32_t) wld_b2(b->qs, l);
    r.d = (unsigned short) wld_u16(&b->d);
  }
  return r;
}
template <> __device__ __forceinline__ GopRaw<kGulMxfp4> gop_raw<kGulMxfp4>(const uint8_t* row, int kbx, int iqs) {
  const int k = 8 * kbx + (iqs / 2);
  const uint8_t* p = row + static_cast<size_t>(k) * 17u;
  const uintptr_t pa = reinterpret_cast<uintptr_t>(p);
  const uint8_t* base4 = reinterpret_cast<const uint8_t*>(pa & ~uintptr_t(3));
  const uint32_t mod = static_cast<uint32_t>(pa & 3u);
  // Scalar u0..u4 registers (zero runtime array indexing -> eliminates 24B local-memory stack frame STL/LDL!).
  const uint32_t u0 = wld_u32(base4 + 0);
  const uint32_t u1 = wld_u32(base4 + 4);
  const uint32_t u2 = wld_u32(base4 + 8);
  const uint32_t u3 = wld_u32(base4 + 12);
  const uint32_t u4 = wld_u32(base4 + 16);
  GopRaw<kGulMxfp4> r;
  r.e = static_cast<uint8_t>((u0 >> (mod * 8u)) & 0xffu);
  if (mod == 3u) {
    r.q[0] = u1; r.q[1] = u2; r.q[2] = u3; r.q[3] = u4;
  } else {
    const uint32_t sh_q = (mod + 1u) * 8u;
    r.q[0] = __funnelshift_r(u0, u1, sh_q);
    r.q[1] = __funnelshift_r(u1, u2, sh_q);
    r.q[2] = __funnelshift_r(u2, u3, sh_q);
    r.q[3] = __funnelshift_r(u3, u4, sh_q);
  }
  return r;
}
template <> __device__ __forceinline__ GopRaw<kGulNvfp4> gop_raw<kGulNvfp4>(const uint8_t* row, int kbx, int iqs) {
  const int k = 8 * kbx + (iqs / 2);
  const uint8_t* p = row + static_cast<size_t>(k) * 18u;
  const bool odd = (reinterpret_cast<uintptr_t>(p) & 3u) != 0u;
  const uint8_t* base4 = p - (odd ? 2 : 0);
  uint32_t u[5];
#pragma unroll
  for (int i = 0; i < 5; ++i) u[i] = wld_u32(base4 + 4 * i);
  GopRaw<kGulNvfp4> r;
  r.s01 = static_cast<uint16_t>(odd ? (u[0] >> 16) : (u[0] & 0xffffu));
#pragma unroll
  for (int l = 0; l < 4; ++l) r.q[l] = odd ? u[l + 1] : __funnelshift_r(u[l], u[l + 1], 16);
  return r;
}

// decode from the prefetched bytes (GulDec<TG, 1, 0>::load's arithmetic, gul_sign's sign step)
template <int TG> __device__ __forceinline__ typename Split<TG>::W gop_dec(const GopRaw<TG>& a, const uint32_t* s_grid);
template <> __device__ __forceinline__ Split<12>::W gop_dec<12>(const GopRaw<12>& a, const uint32_t*) {
  Split<12>::W r;
#pragma unroll
  for (int p = 0; p < 4; ++p) {
    r.g[2 * p + 0] = (int) (a.qp[p] & 0x0f0f0f0fu);
    r.g[2 * p + 1] = (int) ((a.qp[p] >> 4) & 0x0f0f0f0fu);
  }
  r.sc = (int) a.sc;
  r.m = (int) a.m;
  r.dw = __half2float(__ushort_as_half(a.d));
  r.dmin = __half2float(__ushort_as_half(a.dmin));
  return r;
}
template <> __device__ __forceinline__ Split<16>::W gop_dec<16>(const GopRaw<16>& a, const uint32_t* s_grid) {
  Split<16>::W r;
  const uint2* grid = (const uint2*) s_grid;
#pragma unroll
  for (int p = 0; p < 4; ++p) {
    const uint2 G = grid[(a.q2 >> (8 * p)) & 0xFF];
    gul_sign(gul_ks8((a.aux >> (7 * p)) & 0x7F), G.x, G.y, r.g[2 * p], r.g[2 * p + 1]);
  }
  r.ls = a.aux >> 27 | 1;
  r.dw = __half2float(__ushort_as_half(a.d));
  return r;
}
template <> __device__ __forceinline__ Split<17>::W gop_dec<17>(const GopRaw<17>& a, const uint32_t* s_grid) {
  Split<17>::W r;
  r.ls0 = a.sc & 0x0F;
  r.ls1 = a.sc >> 4;
  const uint2* grid = (const uint2*) s_grid;
#pragma unroll
  for (int p = 0; p < 4; ++p) {
    const uint32_t e = ((p < 2 ? a.q0 : a.q1) >> (16 * (p & 1))) & 0xFFFF;
    const uint2 G = grid[e & 0x1FF];
    gul_sign(gul_ks8(e >> 9), G.x, G.y, r.g[2 * p], r.g[2 * p + 1]);
  }
  r.dw = __half2float(__ushort_as_half(a.d));
  return r;
}
template <> __device__ __forceinline__ Split<18>::W gop_dec<18>(const GopRaw<18>& a, const uint32_t* s_grid) {
  Split<18>::W r;
#pragma unroll
  for (int p = 0; p < 4; ++p) {
    const uint32_t q = p < 2 ? a.q0 : a.q1, sh = 16 * (p & 1);
    gul_sign(gul_ks8((a.aux >> (7 * p)) & 0x7F), s_grid[(q >> sh) & 0xFF], s_grid[(q >> (sh + 8)) & 0xFF], r.g[2 * p],
             r.g[2 * p + 1]);
  }
  r.ls = a.aux >> 28;
  r.dw = __half2float(__ushort_as_half(a.d));
  return r;
}
template <> __device__ __forceinline__ Split<21>::W gop_dec<21>(const GopRaw<21>& a, const uint32_t* s_grid) {  // ls: the caller
  Split<21>::W r;
#pragma unroll
  for (int p = 0; p < 4; ++p) {
    const int l0 = 2 * p;
    const uint32_t q = p < 2 ? a.q0 : a.q1, sh = 16 * (p & 1);
    const uint32_t i0 = ((q >> sh) & 0xFF) | ((a.qh << (8 - l0)) & 0x100);
    const uint32_t i1 = ((q >> (sh + 8)) & 0xFF) | ((a.qh << (7 - l0)) & 0x100);
    gul_sign((a.sg >> (8 * p)) & 0xFF, s_grid[i0], s_grid[i1], r.g[2 * p], r.g[2 * p + 1]);
  }
  r.dw = __half2float(__ushort_as_half(a.d));
  return r;
}
template <> __device__ __forceinline__ Split<22>::W gop_dec<22>(const GopRaw<22>& a, const uint32_t* s_grid) {
  Split<22>::W r;
  r.ls0 = a.sc & 0x0F;
  r.ls1 = a.sc >> 4;
  const uint2* grid = (const uint2*) s_grid;
#pragma unroll
  for (int p = 0; p < 4; ++p) {
    const uint2 G = grid[((a.qs >> (8 * p)) & 0xFF) | ((a.qh << (8 - 2 * p)) & 0x300)];
    gul_sign((a.sg >> (8 * p)) & 0xFF, G.x, G.y, r.g[2 * p], r.g[2 * p + 1]);
  }
  r.dw = __half2float(__ushort_as_half(a.d));
  return r;
}
template <> __device__ __forceinline__ Split<23>::W gop_dec<23>(const GopRaw<23>& a, const uint32_t* s_grid) {
  Split<23>::W r;
#pragma unroll
  for (int l = 0; l < 4; ++l) {
    const int2 v = get_int_from_table_16((int) a.q[l], (const int8_t*) s_grid);
    r.g[l] = v.x;
    r.g[l + 4] = v.y;
  }
  r.ls = (int) a.ls;
  r.dw = __half2float(__ushort_as_half(a.d));
  return r;
}
template <> __device__ __forceinline__ Split<kGulQ8>::W gop_dec<kGulQ8>(const GopRaw<kGulQ8>& a, const uint32_t*) {
  Split<kGulQ8>::W r;
#pragma unroll
  for (int l = 0; l < 8; ++l) r.g[l] = (int) a.q[l];
  r.ls = 1;
  r.dw = __half2float(__ushort_as_half(a.d));
  return r;
}
template <> __device__ __forceinline__ Split<kGulMxfp4>::W gop_dec<kGulMxfp4>(const GopRaw<kGulMxfp4>& a, const uint32_t*) {
  Split<kGulMxfp4>::W r;
#pragma unroll
  for (int l = 0; l < 4; ++l) {
    r.g[l] = static_cast<int>(quant::nvfp::e2m1_nibbles4_to_i8x4(a.q[l] & 0x0f0f0f0fu));
    r.g[l + 4] = static_cast<int>(quant::nvfp::e2m1_nibbles4_to_i8x4((a.q[l] >> 4) & 0x0f0f0f0fu));
  }
  r.ls = 1;
  r.dw = quant::nvfp::ue8m0_to_f32_half(a.e);
  return r;
}
template <> __device__ __forceinline__ Split<kGulNvfp4>::W gop_dec<kGulNvfp4>(const GopRaw<kGulNvfp4>& a, const uint32_t*) {
  Split<kGulNvfp4>::W r;
#pragma unroll
  for (int l = 0; l < 4; ++l) {
    r.g[l] = static_cast<int>(quant::nvfp::e2m1_nibbles4_to_i8x4(a.q[l] & 0x0f0f0f0fu));
    r.g[l + 4] = static_cast<int>(quant::nvfp::e2m1_nibbles4_to_i8x4((a.q[l] >> 4) & 0x0f0f0f0fu));
  }
  r.dw = quant::nvfp::e4m3_to_f32(static_cast<uint8_t>(a.s01 & 0xffu)) * 0.5f;
  r.s1 = quant::nvfp::e4m3_to_f32(static_cast<uint8_t>(a.s01 >> 8)) * 0.5f;
  return r;
}

// one row's N_IT (5 for H=2560, 4 for H=2048) items of lane t, from the prefetched bytes. LIMBS 2 (ours): a second
// q8_1 plane set at xbuf + GulAct::bytes (q8_2l_store's residual limb) takes a second dp4a pass on the same decoded weights.
template <int TG, int NC, int LIMBS = 1, int N_IT = 5>
__device__ __forceinline__ void gop_row(const GopRaw<TG> (&raw)[N_IT], const uint8_t* xbuf, int t, float (&s)[NC], const uint32_t* s_grid, int n_active = NC) {
  static_assert(N_IT == 4 || N_IT == 5, "gop_row supports N_IT == 4 (H=2048) or 5 (H=2560)");
  using F = Fmt<TG>;
  float s16[NC];
#pragma unroll
  for (int c = 0; c < NC; ++c) { s[c] = 0.0f; s16[c] = 0.0f; }
  const int iqs = F::step * (t % F::ipb);  // the same for the lane's 5 items (k = t + 16 m)
  auto item = [&](int j, int k, float (&acc)[NC]) {
    typename Split<TG>::W w = gop_dec<TG>(raw[j], s_grid);
    if constexpr (TG == 21) w.ls = 1 + 2 * ((raw[j].sc >> ((iqs << 1) & 0x04)) & 0x0F);
    auto step_c = [&](int c) {
      auto accum_limb = [&](const uint8_t* xb) {
        int x[8];
        float dlo;
        GulAct::words(xb, c, k, x, dlo);
        if constexpr (TG == kGulNvfp4) {
          int sum0 = 0, sum1 = 0;
#pragma unroll
          for (int j4 = 0; j4 < 4; ++j4) {
            sum0 = ggml_cuda_dp4a(w.g[j4], x[j4], sum0);
            sum1 = ggml_cuda_dp4a(w.g[j4 + 4], x[j4 + 4], sum1);
          }
          acc[c] = __fmaf_rn(__fmul_rn(w.s1, dlo), __int2float_rn(sum1),
                             __fmaf_rn(__fmul_rn(w.dw, dlo), __int2float_rn(sum0), acc[c]));
        } else {
          const int sumi = gul_sumi<TG>(w, x);
          const float d = __fmul_rn(w.dw, dlo);
          if constexpr (TG == 12) {
            int xsum = 0;
#pragma unroll
            for (int j8 = 0; j8 < 8; ++j8) xsum = ggml_cuda_dp4a(x[j8], 0x01010101, xsum);
            const float dm = __fmul_rn(w.dmin, dlo);
            acc[c] = __fmaf_rn(d, __int2float_rn(sumi), __fmaf_rn(-dm, __int2float_rn(w.m * xsum), acc[c]));
          } else {
            acc[c] = __fmaf_rn(d, __int2float_rn(sumi), acc[c]);
          }
        }
      };
      accum_limb(xbuf);
      if constexpr (LIMBS == 2) accum_limb(xbuf + GulAct::bytes);
    };
    step_c(0);
    if constexpr (NC > 1) if (n_active > 1) {
      step_c(1);
      if constexpr (NC > 2) if (n_active > 2) {
        step_c(2);
        if constexpr (NC > 3) if (n_active > 3) step_c(3);
      }
    }
  };
  if constexpr (N_IT == 5) {
    item(0, t, s);
    item(1, t + 32, s);
    item(2, t + 64, s);
    item(3, t + 16, s16);
    item(4, t + 48, s16);
  } else {
    item(0, t, s);
    item(1, t + 32, s);
    item(2, t + 16, s16);
    item(3, t + 48, s16);
  }
#pragma unroll
  for (int c = 0; c < NC; ++c) {
    if (c == 0 || c < n_active) {
      s[c] = __fadd_rn(s[c], s16[c]);
#pragma unroll
      for (int o = 8; o > 0; o >>= 1) s[c] += __shfl_xor_sync(0xffffffffu, s[c], o);
    }
  }
}
// the lane's N_IT items:
//   N_IT=5 (H=2560): k = t, t+32, t+64, t+16, t+48 -> kbx = t/8 + {0, 4, 8, 2, 6}, iqs = 2 (t % 8)
//   N_IT=4 (H=2048): k = t, t+32, t+16, t+48       -> kbx = t/8 + {0, 4, 2, 6},    iqs = 2 (t % 8)
template <int TG, int N_IT = 5>
__device__ __forceinline__ void gop_raw_n(const uint8_t* wr, int t, GopRaw<TG> (&raw)[N_IT]) {
  static_assert(N_IT == 4 || N_IT == 5, "gop_raw_n supports N_IT == 4 or 5");
  using F = Fmt<TG>;
  const int kb = t / F::ipb, iqs = F::step * (t % F::ipb);
  if constexpr (N_IT == 5) {
    raw[0] = gop_raw<TG>(wr, kb + 0, iqs);
    raw[1] = gop_raw<TG>(wr, kb + 4, iqs);
    raw[2] = gop_raw<TG>(wr, kb + 8, iqs);
    raw[3] = gop_raw<TG>(wr, kb + 2, iqs);
    raw[4] = gop_raw<TG>(wr, kb + 6, iqs);
  } else {
    raw[0] = gop_raw<TG>(wr, kb + 0, iqs);
    raw[1] = gop_raw<TG>(wr, kb + 4, iqs);
    raw[2] = gop_raw<TG>(wr, kb + 2, iqs);
    raw[3] = gop_raw<TG>(wr, kb + 6, iqs);
  }
}
template <int TG>
__device__ __forceinline__ void gop_raw5(const uint8_t* wr, int t, GopRaw<TG> (&raw)[5]) {
  gop_raw_n<TG, 5>(wr, t, raw);
}
// Weighted unit split: units are partitioned across blocks by weight 2 + n_g (n_g = the
// group's entries) instead of equally, when the window has groups of more than one entry (n_entries > n_groups): a unit
// of a 4-entry group costs ~2x a 1-entry one, whereas an equal split leaves blocks idle.
// Which block runs a unit changes; each unit's arithmetic does not: bits unchanged.
__device__ __forceinline__ int gul_first_unit(const int32_t* grp_start, int ng, int nt, long long target) {
  long long cum = 0;
  for (int g = 0; g < ng; ++g) {
    const int w = 2 + (grp_start[g + 1] - grp_start[g]);
    const long long gw = (long long) nt * w;
    if (cum + gw > target) return g * nt + (int) (target > cum ? (target - cum + w - 1) / w : 0);
    cum += gw;
  }
  return ng * nt;
}
// ---- L4 lane layout (kern/expert_lane_layout.h): lane t's 5 items of row r from the relaid
// matrix - 16-B lane words + tails, read evict-first like gop_raw - then unpacked into GopRaw<TG>
template <int TG> struct LaneRaw {};
template <> struct LaneRaw<21> { uint4 w[4]; uint32_t qh4, s0, s1, d0, d1, d2; };
template <> struct LaneRaw<22> { uint4 w[3]; uint32_t q4, d0, d1, d2; };
template <> struct LaneRaw<18> { uint4 w[3]; uint2 a2; uint32_t a4, d0, d1, d2; };
__device__ __forceinline__ uint4 lane_ld128(const uint8_t* p) {
  uint4 v;
  asm("ld.global.cs.nc.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));
  return v;
}
__device__ __forceinline__ uint2 lane_ld64(const uint8_t* p) {
  uint2 v;
  asm("ld.global.cs.nc.v2.u32 {%0,%1}, [%2];" : "=r"(v.x), "=r"(v.y) : "l"(p));
  return v;
}
__device__ __forceinline__ uint32_t lane_ld32(const uint8_t* p) {
  uint32_t v;
  asm("ld.global.cs.nc.u32 %0, [%1];" : "=r"(v) : "l"(p));
  return v;
}
__device__ __forceinline__ uint32_t lane_ld16(const uint8_t* p) {
  uint32_t v;
  asm("ld.global.cs.nc.u16 %0, [%1];" : "=r"(v) : "l"(p));
  return v;
}
__device__ __forceinline__ uint32_t lane_ld8(const uint8_t* p) {
  uint32_t v;
  asm("ld.global.cs.nc.u8 %0, [%1];" : "=r"(v) : "l"(p));
  return v;
}
__device__ __forceinline__ uint32_t lane_wc(const uint4& v, int k) { return k == 0 ? v.x : k == 1 ? v.y : k == 2 ? v.z : v.w; }
// mat: the gate or up matrix base (16-B aligned); r: its row (0..639)
template <int TG> __device__ __forceinline__ void lane_load(const uint8_t* mat, int r, int t, LaneRaw<TG>& X) {
  namespace ln = vx::kern::lane;
  constexpr int NW = ln::nw(TG);
  const uint8_t* gb = mat + static_cast<size_t>(r >> 2) * ln::group_bytes(TG);
  const int i = r & 3, h = t >> 3;
#pragma unroll
  for (int j = 0; j < NW; ++j) X.w[j] = lane_ld128(gb + ((i * NW + j) * 16 + t) * 16);
  const uint8_t* d4 = gb + ln::dd(TG) + i * 20 + h * 8;  // half 1: its 10 B start 2 B into this word
  X.d0 = lane_ld32(d4), X.d1 = lane_ld32(d4 + 4), X.d2 = lane_ld32(d4 + 8);
  if constexpr (TG == 21) {
    X.qh4 = lane_ld8(gb + ln::kQh4 + i * 16 + t);
    const int so = ln::kSc + i * 40 + 5 * (4 * h + ((t & 7) >> 1));
    X.s0 = lane_ld32(gb + (so & ~3)), X.s1 = lane_ld32(gb + (so & ~3) + 4);
  } else if constexpr (TG == 22) {
    X.q4 = lane_ld16(gb + ln::kQ4 + i * 32 + 2 * t);
  } else {
    X.a2 = lane_ld64(gb + ln::kA2 + i * 128 + 8 * t);
    X.a4 = lane_ld32(gb + ln::kA4 + i * 64 + 4 * t);
  }
}
template <int TG> __device__ __forceinline__ void lane_unpack(const LaneRaw<TG>& X, int t, GopRaw<TG> (&raw)[5]) {
  const uint32_t dsh = (t >> 3) ? 16u : 0u;
  const uint32_t e0 = __funnelshift_r(X.d0, X.d1, dsh), e1 = __funnelshift_r(X.d1, X.d2, dsh), e2 = X.d2 >> dsh;
  const unsigned short dj[5] = {(unsigned short) e0, (unsigned short) (e0 >> 16), (unsigned short) e1, (unsigned short) (e1 >> 16), (unsigned short) e2};
#pragma unroll
  for (int j = 0; j < 5; ++j) {
    GopRaw<TG> a;
    a.d = dj[j];
    if constexpr (TG == 21) {
      const uint32_t ssh = static_cast<uint32_t>((5 * (4 * (t >> 3) + ((t & 7) >> 1))) & 3) * 8;
      const uint32_t s03 = __funnelshift_r(X.s0, X.s1, ssh);
      a.q0 = lane_wc(X.w[(8 * j) >> 4], ((8 * j) & 15) >> 2);
      a.q1 = lane_wc(X.w[(8 * j + 4) >> 4], ((8 * j + 4) & 15) >> 2);
      a.sg = lane_wc(X.w[(40 + 4 * j) >> 4], ((40 + 4 * j) & 15) >> 2);
      a.qh = j < 4 ? static_cast<int>((X.w[3].w >> (8 * j)) & 0xFF) : static_cast<int>(X.qh4);
      a.sc = j < 4 ? static_cast<uint8_t>(s03 >> (8 * j)) : static_cast<uint8_t>(X.s1 >> ssh);
    } else if constexpr (TG == 22) {
      a.qs = lane_wc(X.w[(4 * j) >> 4], ((4 * j) & 15) >> 2);
      a.sg = lane_wc(X.w[(20 + 4 * j) >> 4], ((20 + 4 * j) & 15) >> 2);
      a.qh = j < 4 ? static_cast<int>((X.w[2].z >> (8 * j)) & 0xFF) : static_cast<int>(X.q4 & 0xFF);
      a.sc = j < 4 ? static_cast<uint8_t>(X.w[2].w >> (8 * j)) : static_cast<uint8_t>(X.q4 >> 8);
    } else {
      a.q0 = lane_wc(X.w[(8 * j) >> 4], ((8 * j) & 15) >> 2);
      a.q1 = lane_wc(X.w[(8 * j + 4) >> 4], ((8 * j + 4) & 15) >> 2);
      a.aux = j == 0 ? X.w[2].z : j == 1 ? X.w[2].w : j == 2 ? X.a2.x : j == 3 ? X.a2.y : X.a4;
    }
    raw[j] = a;
  }
}

template <int TG, int LIMBS = 1, bool LANE = false, bool MULTI_OPT = true, int N_IT = 5>
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 700
__global__ void __launch_bounds__(256, LIMBS == 1 ? 2 : 1)
#elif defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
__global__ void __launch_bounds__(256, LIMBS == 1 ? 2 : 1)
#else
__global__ void __launch_bounds__(256, LIMBS == 1 ? 3 : 2)
#endif
gulop_kernel(const unsigned long long* __restrict__ grp_ptr, const int32_t* __restrict__ grp_start,
                                                       const int32_t* __restrict__ n_groups, const int32_t* __restrict__ ent_tok,
                                                       const block_q8_1* __restrict__ xq, const block_q8_1* __restrict__ xq2, Layout L,
                                                       float* __restrict__ gate, float* __restrict__ up, int weighted = 1) {
  static_assert(Fmt<TG>::ipb == 8 && Fmt<TG>::step == 2, "the gulop prefetch assumes 8 items per block");
  static_assert(!LANE || N_IT == 5, "L4 lane layout requires H=2560 (N_IT == 5)");
  constexpr int XB = N_IT * 16;
  const int n_ff = L.n_ff, nt = 2 * n_ff / 16;
  __shared__ __align__(16) uint32_t s_grid[GulGrid<TG>::words];
  __shared__ __align__(16) uint8_t s_x[GulAct::bytes * LIMBS];
  __shared__ int s_u[2];
  for (int i = threadIdx.x; i < GulGrid<TG>::words; i += 256) {
    vx::gpu::cp_async_ca_4B(s_grid + i, GulGrid<TG>::src() + i);
  }
  vx::gpu::cp_async_wait_all();
  const int ng = *n_groups;
  // n_groups[1] = Groups::n_entries (the field after n_groups); every block reads the same two words
  const bool wsplit = weighted && n_groups[1] > ng;
  if (wsplit) {
    if (threadIdx.x == 0) {
      long long W = 0;
      for (int g = 0; g < ng; ++g) W += (long long) nt * (2 + (grp_start[g + 1] - grp_start[g]));
      s_u[0] = gul_first_unit(grp_start, ng, nt, W * blockIdx.x / gridDim.x);
      s_u[1] = gul_first_unit(grp_start, ng, nt, W * (blockIdx.x + 1) / gridDim.x);
    }
    __syncthreads();
  }
  const int subwarp = threadIdx.x >> 4, t = threadIdx.x & 15;
  int sg = -1, se = -1;
  // one pass per group: contiguous unit partition (s_cum[g] = g nt), optionally weighted by group entry count
  const long long total = (long long) ng * nt;
  const int u0 = wsplit ? s_u[0] : (int) (total * blockIdx.x / gridDim.x);
  const int u1 = wsplit ? s_u[1] : (int) (total * (blockIdx.x + 1) / gridDim.x);
  if constexpr (MULTI_OPT) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1200 || __CUDA_ARCH__ < 700)
    constexpr bool kHoistLane = LANE;
#else
    constexpr bool kHoistLane = LANE && (LIMBS == 2);
#endif
    for (int u = u0; u < u1; ++u) {
      const int g = u / nt, tile = u - g * nt;
      const int e0 = grp_start[g], e1 = grp_start[g + 1];
      const int row = tile * 16 + subwarp;
      const bool is_up = row >= n_ff;
      const int r = is_up ? row - n_ff : row;
      float* dst = is_up ? up : gate;
      [[maybe_unused]] LaneRaw<TG> X_hoist;
      if constexpr (kHoistLane) lane_load<TG>((const uint8_t*) grp_ptr[g] + (is_up ? L.up_off : 0), r, t, X_hoist);
      const int step = (g == sg && se > e0) ? -GRP_NC : GRP_NC;
      for (int e = (step < 0 ? se : e0); step < 0 ? (e >= e0) : (e < e1); e += step) {
        const int n = min(GRP_NC, e1 - e);
        GopRaw<TG> raw[N_IT];
        [[maybe_unused]] LaneRaw<TG> X_inner;
        if constexpr (!kHoistLane) {
          if constexpr (LANE) lane_load<TG>((const uint8_t*) grp_ptr[g] + (is_up ? L.up_off : 0), r, t, X_inner);
          else gop_raw_n<TG, N_IT>((const uint8_t*) grp_ptr[g] + (is_up ? L.up_off : 0) + (size_t) r * L.gu_row, t, raw);
        }
        if (g != sg || e != se) {  // before the staging round trip (the first unit's barrier also publishes s_grid)
          __syncthreads();
          GulAct::stage_limbs<LIMBS, XB>(s_x, xq, xq2, ent_tok + e, n);
          __syncthreads();
          sg = g;
          se = e;
        }
        if constexpr (kHoistLane) lane_unpack<TG>(X_hoist, t, raw);
        else if constexpr (LANE) lane_unpack<TG>(X_inner, t, raw);
        float s4[4];
        gop_row<TG, 4, LIMBS, N_IT>(raw, s_x, t, s4, s_grid, n);
        if (t < n) dst[(size_t) (e + t) * n_ff + r] = t == 0 ? s4[0] : t == 1 ? s4[1] : t == 2 ? s4[2] : s4[3];
      }
    }
  } else {
    auto unit = [&](int g, int e, int tile) {
      const int row = tile * 16 + subwarp;
      const bool is_up = row >= n_ff;
      const int r = is_up ? row - n_ff : row;
      float* dst = is_up ? up : gate;
      const int n = min(GRP_NC, grp_start[g + 1] - e);
      GopRaw<TG> raw[N_IT];
      [[maybe_unused]] LaneRaw<TG> X;
      if constexpr (LANE) lane_load<TG>((const uint8_t*) grp_ptr[g] + (is_up ? L.up_off : 0), r, t, X);  // in flight (relaid rows)
      else gop_raw_n<TG, N_IT>((const uint8_t*) grp_ptr[g] + (is_up ? L.up_off : 0) + (size_t) r * L.gu_row, t, raw);  // in flight
      if (g != sg || e != se) {  // before the staging round trip (the first unit's barrier also publishes s_grid)
        __syncthreads();
        GulAct::stage_limbs<LIMBS, XB>(s_x, xq, xq2, ent_tok + e, n);
        __syncthreads();
        sg = g;
        se = e;
      }
      if constexpr (LANE) lane_unpack<TG>(X, t, raw);
      float s4[4];
      gop_row<TG, 4, LIMBS, N_IT>(raw, s_x, t, s4, s_grid, n);
      if (t < n) dst[(size_t) (e + t) * n_ff + r] = t == 0 ? s4[0] : t == 1 ? s4[1] : t == 2 ? s4[2] : s4[3];
    };
    for (int u = u0; u < u1; ++u) {
      const int g = u / nt, tile = u - g * nt;
      const int e1 = grp_start[g + 1];
      for (int e = grp_start[g]; e < e1; e += GRP_NC) unit(g, e, tile);  // one pass unless a group holds > GRP_NC entries
    }
  }
}

// ---- SwiGLU (Strata swiglu_q8_1_entries_kernel; the h values as one q8_1 block per warp)
[[maybe_unused]] static __global__ void __launch_bounds__(256) swiglu_q8_1_entries_kernel(const float* __restrict__ gate, const float* __restrict__ up,
                                                                  const int32_t* __restrict__ grp_start, const int32_t* __restrict__ n_groups,
                                                                  int n_ff, block_q8_1* __restrict__ hq) {
  const long long lo = (long long) grp_start[0] * n_ff, hi = (long long) grp_start[*n_groups] * n_ff;
  for (long long i = lo + (long long) blockIdx.x * blockDim.x + threadIdx.x; i < hi; i += (long long) gridDim.x * blockDim.x) {
    const float g = gate[i];
    const float h = __fmul_rn(g / (1.0f + __expf(-g)), up[i]);
    q8_1_store(h, hq, i);
  }
}
// q8_1 quantization of the fp32 h that dense_expert.cuh's gate/up wrote per cell (hbuf[cell]), per entry
[[maybe_unused]] static __global__ void __launch_bounds__(256) h_q8_1_entries_kernel(const float* __restrict__ hbuf, const int32_t* __restrict__ grp_start,
                                                             const int32_t* __restrict__ n_groups, const int32_t* __restrict__ ent_dst,
                                                             int n_ff, block_q8_1* __restrict__ hq) {
  const long long lo = (long long) grp_start[0] * n_ff, hi = (long long) grp_start[*n_groups] * n_ff;
  for (long long i = lo + (long long) blockIdx.x * blockDim.x + threadIdx.x; i < hi; i += (long long) gridDim.x * blockDim.x) {
    const long long e = i / n_ff, j = i - e * n_ff;
    q8_1_store(hbuf[(long long) ent_dst[e] * n_ff + j], hq, i);
  }
}
// the same h (the same expression) as fp32 in each cell's hbuf row, for a down kernel of dense_expert.cuh (fp32 h)
[[maybe_unused]] static __global__ void __launch_bounds__(256) swiglu_cells_kernel(const float* __restrict__ gate, const float* __restrict__ up,
                                                           const int32_t* __restrict__ grp_start, const int32_t* __restrict__ n_groups,
                                                           const int32_t* __restrict__ ent_dst, int n_ff, float* __restrict__ hbuf) {
  const long long lo = (long long) grp_start[0] * n_ff, hi = (long long) grp_start[*n_groups] * n_ff;
  for (long long i = lo + (long long) blockIdx.x * blockDim.x + threadIdx.x; i < hi; i += (long long) gridDim.x * blockDim.x) {
    const long long e = i / n_ff, j = i - e * n_ff;
    const float g = gate[i];
    hbuf[(long long) ent_dst[e] * n_ff + j] = __fmul_rn(g / (1.0f + __expf(-g)), up[i]);
  }
}

// VX_HC3_DN=2: h quantized as two q8_1 limbs (q8_2l_store, the 2-limb activation
// quantizer; error <= amax / 64516, rel RMS 3.3e-5 against the fp32 h) for exp_down_pre2_kernel<20, 2>. From gulop's gate / up
// per entry (swiglu_q8_1_entries_kernel's h) or from the v4 gate/up's fp32 h per cell (h_q8_1_entries_kernel's)
[[maybe_unused]] static __global__ void __launch_bounds__(256) swiglu_q8_2l_entries_kernel(const float* __restrict__ gate, const float* __restrict__ up,
                                                                   const int32_t* __restrict__ grp_start, const int32_t* __restrict__ n_groups,
                                                                   int n_ff, block_q8_1* __restrict__ hq, block_q8_1* __restrict__ hq2) {
  const long long lo = (long long) grp_start[0] * n_ff, hi = (long long) grp_start[*n_groups] * n_ff;
  for (long long i = lo + (long long) blockIdx.x * blockDim.x + threadIdx.x; i < hi; i += (long long) gridDim.x * blockDim.x) {
    const float g = gate[i];
    q8_2l_store(__fmul_rn(g / (1.0f + __expf(-g)), up[i]), hq, hq2, i);
  }
}
[[maybe_unused]] static __global__ void __launch_bounds__(256) h_q8_2l_entries_kernel(const float* __restrict__ hbuf, const int32_t* __restrict__ grp_start,
                                                              const int32_t* __restrict__ n_groups, const int32_t* __restrict__ ent_dst,
                                                              int n_ff, block_q8_1* __restrict__ hq, block_q8_1* __restrict__ hq2) {
  const long long lo = (long long) grp_start[0] * n_ff, hi = (long long) grp_start[*n_groups] * n_ff;
  for (long long i = lo + (long long) blockIdx.x * blockDim.x + threadIdx.x; i < hi; i += (long long) gridDim.x * blockDim.x) {
    const long long e = i / n_ff, j = i - e * n_ff;
    q8_2l_store(hbuf[(long long) ent_dst[e] * n_ff + j], hq, hq2, i);
  }
}

// ---- exp_down_pre (IQ4_NL / Q8_0 / Q2_0, n_ff 640): the row's weight items loaded before activation staging
template <int TD>
__global__ void __launch_bounds__(256) exp_down_pre_kernel(const unsigned long long* __restrict__ grp_ptr, const int32_t* __restrict__ grp_start,
                                                          const int32_t* __restrict__ n_groups, const int32_t* __restrict__ ent_dst,
                                                          const block_q8_1* __restrict__ hq, Layout L, float* __restrict__ out) {
  using F = Fmt<TD>;
  using S = Split<TD>;
  constexpr bool kBlk32 = (TD == 20 || TD == 8 || TD == 39 || TD == 54);
  constexpr bool kBlk256 = (TD == 23 || TD == 12 || TD == 13);
  constexpr int LPR = (kBlk32 || kBlk256) ? 8 : 16;
  constexpr int ITEMS = kBlk32 ? 40 : (kBlk256 ? 16 : 20);
  constexpr int PER = (ITEMS + LPR - 1) / LPR, RPB = 256 / LPR;
  const int n_blks = L.n_ff / 32;
  const int items = (L.n_ff / F::qk) * F::ipb;
  const int ng = *n_groups;
  if ((int) blockIdx.y >= ng) return;
  __shared__ uint32_t s_hq_buf[GRP_NC * 20 * 9];
  const int r = blockIdx.x * RPB + int(threadIdx.x) / LPR, t = int(threadIdx.x) % LPR;
  const bool valid_r = r < L.n_embd;
  const size_t w_off = L.down_off + (size_t) (valid_r ? r : 0) * L.d_row;
  const block_q8_1* s_hq = reinterpret_cast<const block_q8_1*>(s_hq_buf);
  for (int g = blockIdx.y; g < ng; g += gridDim.y) {
    const int e0 = grp_start[g], e1 = grp_start[g + 1];
    if (e0 < e1) {
      const int n0 = min(GRP_NC, e1 - e0);
      const uint32_t* src0 = reinterpret_cast<const uint32_t*>(hq + (size_t) e0 * n_blks);
      __syncthreads();
      for (int i = int(threadIdx.x); i < n0 * (n_blks * 9); i += 256) vx::gpu::cp_async_ca_4B(s_hq_buf + i, src0 + i);
    }
    const uint8_t* wr = (const uint8_t*) grp_ptr[g] + w_off;
    typename S::W w[PER];
#pragma unroll
    for (int j = 0; j < PER; ++j) {
      const int k = t + LPR * j;
      if (k < items) w[j] = S::load(wr, k / F::ipb, F::step * (k % F::ipb));
    }
    for (int e = e0; e < e1; e += GRP_NC) {
      const int n = min(GRP_NC, e1 - e);
      if (e > e0) {
        const uint32_t* src = reinterpret_cast<const uint32_t*>(hq + (size_t) e * n_blks);
        __syncthreads();
        for (int i = int(threadIdx.x); i < n * (n_blks * 9); i += 256) vx::gpu::cp_async_ca_4B(s_hq_buf + i, src + i);
      }
      vx::gpu::cp_async_wait_all();
      __syncthreads();
      for (int c = 0; c < n; ++c) {
        float s = 0.0f;
#pragma unroll
        for (int j = 0; j < PER; ++j) {
          const int k = t + LPR * j;
          if (k < items) s += S::apply(w[j], s_hq + c * n_blks + (k / F::ipb) * (F::qk / 32), F::step * (k % F::ipb));
        }
#pragma unroll
        for (int o = LPR / 2; o > 0; o >>= 1) s += __shfl_xor_sync(0xffffffffu, s, o);
        if (valid_r && t == 0) out[(size_t) ent_dst[e + c] * L.n_embd + r] = s;
      }
    }
  }
}

// VX_HC3_DN=2: exp_down_pre_kernel<TD> with LIMBS q8_1 h planes. LIMBS 1 matches exp_down_pre_kernel bit-for-bit (0 words
// differ). LIMBS 2: the residual plane hq2 staged after hq's and a second dp4a pass on the same loaded weights, added per item
// (gop_row's order: one product per limb). 78 registers for <20, 2> (3 blocks / SM), no spills
template <int TD, int LIMBS>
__global__ void __launch_bounds__(256) exp_down_pre2_kernel(const unsigned long long* __restrict__ grp_ptr, const int32_t* __restrict__ grp_start,
                                                            const int32_t* __restrict__ n_groups, const int32_t* __restrict__ ent_dst,
                                                            const block_q8_1* __restrict__ hq, const block_q8_1* __restrict__ hq2, Layout L,
                                                            float* __restrict__ out) {
  using F = Fmt<TD>;
  using S = Split<TD>;
  constexpr bool kBlk32 = (TD == 20 || TD == 8 || TD == 39 || TD == 54);
  constexpr bool kBlk256 = (TD == 23 || TD == 12 || TD == 13);
  constexpr int LPR = (kBlk32 || kBlk256) ? 8 : 16;
  constexpr int ITEMS = kBlk32 ? 40 : (kBlk256 ? 16 : 20);
  constexpr int PER = (ITEMS + LPR - 1) / LPR, RPB = 256 / LPR;
  constexpr int NW = GRP_NC * 20 * 9;  // q8_1 words of one limb's GRP_NC entries
  const int n_blks = L.n_ff / 32;
  const int items = (L.n_ff / F::qk) * F::ipb;
  const int ng = *n_groups;
  if ((int) blockIdx.y >= ng) return;
  __shared__ uint32_t s_hq_buf[NW * LIMBS];
  const int r = blockIdx.x * RPB + int(threadIdx.x) / LPR, t = int(threadIdx.x) % LPR;
  const bool valid_r = r < L.n_embd;
  const size_t w_off = L.down_off + (size_t) (valid_r ? r : 0) * L.d_row;
  const block_q8_1* s_hq = reinterpret_cast<const block_q8_1*>(s_hq_buf);
  const block_q8_1* s_hq2 = reinterpret_cast<const block_q8_1*>(s_hq_buf + NW * (LIMBS - 1));
  for (int g = blockIdx.y; g < ng; g += gridDim.y) {
    const int e0 = grp_start[g], e1 = grp_start[g + 1];
    if (e0 < e1) {
      const int n0 = min(GRP_NC, e1 - e0);
      const uint32_t* src0 = reinterpret_cast<const uint32_t*>(hq + (size_t) e0 * n_blks);
      const uint32_t* src20 = reinterpret_cast<const uint32_t*>(hq2 + (size_t) e0 * n_blks);
      __syncthreads();
      for (int i = int(threadIdx.x); i < n0 * (n_blks * 9); i += 256) {
        vx::gpu::cp_async_ca_4B(s_hq_buf + i, src0 + i);
        if constexpr (LIMBS == 2) vx::gpu::cp_async_ca_4B(s_hq_buf + NW + i, src20 + i);
      }
    }
    const uint8_t* wr = (const uint8_t*) grp_ptr[g] + w_off;
    typename S::W w[PER];
#pragma unroll
    for (int j = 0; j < PER; ++j) {
      const int k = t + LPR * j;
      if (k < items) w[j] = S::load(wr, k / F::ipb, F::step * (k % F::ipb));
    }
    for (int e = e0; e < e1; e += GRP_NC) {
      const int n = min(GRP_NC, e1 - e);
      if (e > e0) {
        const uint32_t* src = reinterpret_cast<const uint32_t*>(hq + (size_t) e * n_blks);
        const uint32_t* src2 = reinterpret_cast<const uint32_t*>(hq2 + (size_t) e * n_blks);
        __syncthreads();
        for (int i = int(threadIdx.x); i < n * (n_blks * 9); i += 256) {
          vx::gpu::cp_async_ca_4B(s_hq_buf + i, src + i);
          if constexpr (LIMBS == 2) vx::gpu::cp_async_ca_4B(s_hq_buf + NW + i, src2 + i);
        }
      }
      vx::gpu::cp_async_wait_all();
      __syncthreads();
      for (int c = 0; c < n; ++c) {
        float s = 0.0f;
#pragma unroll
        for (int j = 0; j < PER; ++j) {
          const int k = t + LPR * j;
          if (k < items) {
            const int ob = c * n_blks + (k / F::ipb) * (F::qk / 32), iq = F::step * (k % F::ipb);
            s += S::apply(w[j], s_hq + ob, iq);
            if constexpr (LIMBS == 2) s += S::apply(w[j], s_hq2 + ob, iq);
          }
        }
#pragma unroll
        for (int o = LPR / 2; o > 0; o >>= 1) s += __shfl_xor_sync(0xffffffffu, s, o);
        if (valid_r && t == 0) out[(size_t) ent_dst[e + c] * L.n_embd + r] = s;
      }
    }
  }
}

// ---- Q2_0 down v2 (bit-identical to exp_down_pre_kernel<42>): 4 lanes x 5 items per row, 64 rows per block
inline constexpr int D2_ITEMS = 20, D2_RPW = 8, D2_RPB = 64;
[[maybe_unused]] static __global__ void __launch_bounds__(256, 2) exp_down_v2_kernel(const unsigned long long* __restrict__ grp_ptr, const int32_t* __restrict__ grp_start,
                                                         const int32_t* __restrict__ n_groups, const int32_t* __restrict__ ent_dst,
                                                         const block_q8_1* __restrict__ hq, Layout L, float* __restrict__ out) {
  const int ng = *n_groups;
  if ((int) blockIdx.y >= ng) return;
  __shared__ __align__(16) uint4 s_q[GRP_NC * D2_ITEMS][2];  // item (c, k): transposed qs words, x 0..15 | 16..31
  __shared__ __align__(8) float2 s_s[GRP_NC * D2_ITEMS];     // (d8, -sum(q) as int bits)
  const int lane = int(threadIdx.x) & 31, warp = int(threadIdx.x) >> 5, t = lane & 3;
  const int r = int(blockIdx.x) * D2_RPB + warp * D2_RPW + (lane >> 2);
  const bool valid_r = r < L.n_embd;
  const size_t w_off = L.down_off + (size_t) (valid_r ? r : 0) * L.d_row + 18 * (t >> 1);
  const int qoff = 2 + 8 * (t & 1);
  for (int g = int(blockIdx.y); g < ng; g += int(gridDim.y)) {
    const uint8_t* wd = (const uint8_t*) grp_ptr[g] + w_off;
    uint2 w_raw[5];
    float d2[5];
#pragma unroll
    for (int j = 0; j < 5; ++j) {
      const unsigned short* q = reinterpret_cast<const unsigned short*>(wd + 36 * j + qoff);
      const uint32_t w0 = wld_u16(q) | (wld_u16(q + 1) << 16);
      const uint32_t w1 = wld_u16(q + 2) | (wld_u16(q + 3) << 16);
      d2[j] = __half2float(__ushort_as_half((unsigned short) wld_u16(wd + 36 * j)));
      w_raw[j] = make_uint2(w0, w1);
    }
    const int e0 = grp_start[g], e1 = grp_start[g + 1];
    for (int e = e0; e < e1; e += GRP_NC) {
      const int n = min(GRP_NC, e1 - e);
      __syncthreads();
      const int nst = n * 2 * D2_ITEMS;
      if (int(threadIdx.x) < ((nst + 31) & ~31)) {
        const int i = int(threadIdx.x), ck = i >> 1, h = i & 1;
        const bool act = i < nst;
        uint32_t X0 = 0u, X1 = 0u, X2 = 0u, X3 = 0u, ds = 0u;
        if (act) {
          const uint32_t* src = reinterpret_cast<const uint32_t*>(hq + (size_t) e * D2_ITEMS + ck);
          X0 = src[1 + 4 * h]; X1 = src[2 + 4 * h]; X2 = src[3 + 4 * h]; X3 = src[4 + 4 * h];
          ds = src[0];
        }
        int sum = __dp4a((int) X0, 0x01010101, 0);
        sum = __dp4a((int) X1, 0x01010101, sum);
        sum = __dp4a((int) X2, 0x01010101, sum);
        sum = __dp4a((int) X3, 0x01010101, sum);
        sum += __shfl_xor_sync(0xffffffffu, sum, 1);
        const uint32_t t0 = __byte_perm(X0, X1, 0x5140), t1 = __byte_perm(X2, X3, 0x5140);
        const uint32_t t2 = __byte_perm(X0, X1, 0x7362), t3 = __byte_perm(X2, X3, 0x7362);
        if (act) {
          s_q[ck][h] = make_uint4(__byte_perm(t0, t1, 0x5410), __byte_perm(t0, t1, 0x7632), __byte_perm(t2, t3, 0x5410),
                                  __byte_perm(t2, t3, 0x7632));
          if (h == 0) {
            const __half2 d = *reinterpret_cast<const __half2*>(&ds);
            s_s[ck] = make_float2(__low2float(d), __int_as_float(-sum));
          }
        }
      }
      __syncthreads();
      for (int c = 0; c < n; ++c) {
        float dd[5], fi[5];
#pragma unroll
        for (int j = 0; j < 5; ++j) {
          const int ck = c * D2_ITEMS + t + 4 * j;
          const uint4 A = s_q[ck][0], B = s_q[ck][1];
          const float2 S = s_s[ck];
          const uint32_t w0 = w_raw[j].x, w1 = w_raw[j].y;
          int sumi = __float_as_int(S.y);
          sumi = __dp4a((int) ((w0 >> 0) & 0x03030303u), (int) A.x, sumi);
          sumi = __dp4a((int) ((w0 >> 2) & 0x03030303u), (int) A.y, sumi);
          sumi = __dp4a((int) ((w0 >> 4) & 0x03030303u), (int) A.z, sumi);
          sumi = __dp4a((int) ((w0 >> 6) & 0x03030303u), (int) A.w, sumi);
          sumi = __dp4a((int) ((w1 >> 0) & 0x03030303u), (int) B.x, sumi);
          sumi = __dp4a((int) ((w1 >> 2) & 0x03030303u), (int) B.y, sumi);
          sumi = __dp4a((int) ((w1 >> 4) & 0x03030303u), (int) B.z, sumi);
          sumi = __dp4a((int) ((w1 >> 6) & 0x03030303u), (int) B.w, sumi);
          dd[j] = __fmul_rn(d2[j], S.x);
          fi[j] = __int2float_rn(sumi);
        }
        // the original lanes: t (items t, t+16), t+4, t+8, t+12; then its xor tree 8, 4, 2, 1
        const float s0 = __fmaf_rn(dd[4], fi[4], __fmaf_rn(dd[0], fi[0], 0.0f));
        const float s1 = __fmaf_rn(dd[1], fi[1], 0.0f), s2 = __fmaf_rn(dd[2], fi[2], 0.0f), s3 = __fmaf_rn(dd[3], fi[3], 0.0f);
        float s = __fadd_rn(__fadd_rn(s0, s2), __fadd_rn(s1, s3));
        s = __fadd_rn(s, __shfl_xor_sync(0xffffffffu, s, 2));
        s = __fadd_rn(s, __shfl_xor_sync(0xffffffffu, s, 1));
        if (valid_r && t == 0) out[(size_t) ent_dst[e + c] * L.n_embd + r] = s;
      }
    }
  }
}

// ---- ours: the cell -> group table and the window rows' q8_1 activations in one launch
// kMaxCells and Groups defined in kern/hc3_expert.cuh
// block 0: the table (4 passes of 256 cells up to kMaxCells = 1024: each cell's blob rank k among earlier cells on it,
// the leader = the first such cell; leaders in cell order are the groups, a group's entries its cells in cell order).
// Blocks 1..: q8_1 of x (rows x H values, a warp per 32-value block, quantize_q8_1_kernel's arithmetic).
[[maybe_unused]] static __global__ void __launch_bounds__(256) prep_kernel(const WindowHeader* hdr, const uint64_t* cell_ptr, int cells, int n_used, Groups* G,
                                                   const float* x, int64_t nx, block_q8_1* xq, block_q8_1* xq2) {
  if (blockIdx.x > 0) {
    const long long i = (long long) (blockIdx.x - 1) * blockDim.x + threadIdx.x;
    if (i < nx) {  // nx is a multiple of 256 (rows x 2560)
      if (xq2) q8_2l_store(x[i], xq, xq2, i);
      else q8_1_store(x[i], xq, i);
    }
    return;
  }
  constexpr int kPasses = kMaxCells / 256;
  __shared__ uint64_t p[kMaxCells];
  __shared__ int s_start[kMaxCells], s_gi[kMaxCells];
  __shared__ int nb[kMaxCells / 32], nc[kMaxCells / 32];
  const int tid = int(threadIdx.x), lane = tid & 31;
  const int n_rows = hdr->n_rows;
  const int c_lim = cells < kMaxCells ? (cells > 0 ? cells : 0) : kMaxCells;
  for (int t = tid; t < c_lim; t += 256) {
    p[t] = (t / n_used < n_rows) ? cell_ptr[t] : 0ull;  // 0: no cell / padding row / CPU lane
  }
  __syncthreads();
  uint64_t me_p[kPasses];
  int k_p[kPasses], lead_p[kPasses];
  bool head_p[kPasses];
#pragma unroll
  for (int pass = 0; pass < kPasses; ++pass) {
    const int t = pass * 256 + tid, w = t >> 5;
    const uint64_t me = (t < c_lim) ? p[t] : 0ull;
    int k = 0, cnt = 0, lead = t;
    if (me) {
#pragma unroll 8
      for (int c = 0; c < c_lim; ++c) {
        const bool eq = (p[c] == me);
        k += (eq && c < t);
        cnt += eq;
        lead = (eq && c < lead) ? c : lead;
      }
    }
    const bool head = (me != 0ull) && (k == 0);
    const unsigned hb = __ballot_sync(0xffffffffu, head);
    int pc = head ? cnt : 0;  // inclusive prefix of group sizes over the warp's leaders
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
      const int v = __shfl_up_sync(0xffffffffu, pc, o);
      if (lane >= o) pc += v;
    }
    if (lane == 31) nb[w] = __popc(hb), nc[w] = pc;
    if (head) s_gi[t] = __popc(hb & ((1u << lane) - 1u)), s_start[t] = pc - cnt;
    me_p[pass] = me;
    k_p[pass] = k;
    lead_p[pass] = lead;
    head_p[pass] = head;
  }
  __syncthreads();
#pragma unroll
  for (int pass = 0; pass < kPasses; ++pass) {
    if (head_p[pass]) {
      const int t = pass * 256 + tid, w = t >> 5;
      int gi = s_gi[t], st = s_start[t];
      for (int u = 0; u < w; ++u) gi += nb[u], st += nc[u];
      s_gi[t] = gi, s_start[t] = st;
      G->grp_ptr[gi] = me_p[pass];
      G->grp_start[gi] = st;
    }
  }
  __syncthreads();
#pragma unroll
  for (int pass = 0; pass < kPasses; ++pass) {
    const int t = pass * 256 + tid;
    if (me_p[pass]) {
      const int e = s_start[lead_p[pass]] + k_p[pass];
      G->ent_tok[e] = t / n_used;
      G->ent_dst[e] = t;
      G->cell_ent[t] = e;
    } else {
      G->cell_ent[t] = -1;
    }
  }
  if (tid == 0) {
    int ng = 0, ne = 0;
    for (int u = 0; u < kMaxCells / 32; ++u) ng += nb[u], ne += nc[u];
    G->n_groups = ng, G->n_entries = ne;
    G->grp_start[ng] = ne;
  }
}

// M5.1c: Fused Groups prep (block 0) + FITQ FitqAct128 x-quantization (blocks 1..qblks) in ONE single launch.
// Eliminates the sequential stream drain between prep_kernel<<<1,256>>> and fitq_hc3_quant_x_kernel<<<qblks,256>>>.
[[maybe_unused]] static __global__ void __launch_bounds__(256) prep_fitq_kernel(
    const WindowHeader* hdr, const uint64_t* cell_ptr, int cells, int n_used, Groups* G,
    const float* __restrict__ x, int n_embd, int max_rows, fitq_k::FitqAct128* __restrict__ dst) {
  if (blockIdx.x > 0) {
    const int n_rows = hdr ? min(hdr->n_rows, max_rows) : max_rows;
    const int nb = n_embd >> 7;
    const int total = n_rows * nb;
    const int warp = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int idx = static_cast<int>(blockIdx.x - 1) * 8 + warp;
    if (idx < total) {
      const int r = idx / nb;
      const int b = idx - r * nb;
      const float* xr = x + static_cast<int64_t>(r) * n_embd + b * 128;
      const float4 xv = __ldg(reinterpret_cast<const float4*>(xr + lane * 4));
      fitq_k::quant_act128_in_reg(xv.x, xv.y, xv.z, xv.w, lane, dst + idx);
    }
    return;
  }
  constexpr int kPasses = kMaxCells / 256;
  __shared__ uint64_t p[kMaxCells];
  __shared__ int s_start[kMaxCells], s_gi[kMaxCells];
  __shared__ int nb_w[kMaxCells / 32], nc_w[kMaxCells / 32];
  const int tid = int(threadIdx.x), lane = tid & 31;
  const int n_rows = hdr->n_rows;
  const int c_lim = cells < kMaxCells ? (cells > 0 ? cells : 0) : kMaxCells;
  for (int t = tid; t < c_lim; t += 256) {
    p[t] = (t / n_used < n_rows) ? cell_ptr[t] : 0ull;
  }
  __syncthreads();
  uint64_t me_p[kPasses];
  int k_p[kPasses], lead_p[kPasses];
  bool head_p[kPasses];
#pragma unroll
  for (int pass = 0; pass < kPasses; ++pass) {
    const int t = pass * 256 + tid, w = t >> 5;
    const uint64_t me = (t < c_lim) ? p[t] : 0ull;
    int k = 0, cnt = 0, lead = t;
    if (me) {
#pragma unroll 8
      for (int c = 0; c < c_lim; ++c) {
        const bool eq = (p[c] == me);
        k += (eq && c < t);
        cnt += eq;
        lead = (eq && c < lead) ? c : lead;
      }
    }
    const bool head = (me != 0ull) && (k == 0);
    const unsigned hb = __ballot_sync(0xffffffffu, head);
    int pc = head ? cnt : 0;
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
      const int v = __shfl_up_sync(0xffffffffu, pc, o);
      if (lane >= o) pc += v;
    }
    if (lane == 31) nb_w[w] = __popc(hb), nc_w[w] = pc;
    if (head) s_gi[t] = __popc(hb & ((1u << lane) - 1u)), s_start[t] = pc - cnt;
    me_p[pass] = me;
    k_p[pass] = k;
    lead_p[pass] = lead;
    head_p[pass] = head;
  }
  __syncthreads();
#pragma unroll
  for (int pass = 0; pass < kPasses; ++pass) {
    if (head_p[pass]) {
      const int t = pass * 256 + tid, w = t >> 5;
      int gi = s_gi[t], st = s_start[t];
      for (int u = 0; u < w; ++u) gi += nb_w[u], st += nc_w[u];
      s_gi[t] = gi, s_start[t] = st;
      G->grp_ptr[gi] = me_p[pass];
      G->grp_start[gi] = st;
    }
  }
  __syncthreads();
#pragma unroll
  for (int pass = 0; pass < kPasses; ++pass) {
    const int t = pass * 256 + tid;
    if (me_p[pass]) {
      const int e = s_start[lead_p[pass]] + k_p[pass];
      G->ent_tok[e] = t / n_used;
      G->ent_dst[e] = t;
      G->cell_ent[t] = e;
    } else {
      G->cell_ent[t] = -1;
    }
  }
  if (tid == 0) {
    int ng = 0, ne = 0;
    for (int u = 0; u < kMaxCells / 32; ++u) ng += nb_w[u], ne += nc_w[u];
    G->n_groups = ng, G->n_entries = ne;
    G->grp_start[ng] = ne;
  }
}

// ---- launch (the engine's expert step for one launch of `cells` cells; scratch per stream)
// Scratch defined in kern/hc3_expert.cuh
}  // namespace vx::kern::hc3
// gulop_g3_kernel for NL3 types 51 / 52 / 53 (uses GulAct, gul_first_unit, Layout above)
#include "kern/hc3_expert_g3.cuh"
#include "kern/hc3_expert_g4.cuh"
namespace vx::kern::hc3 {
int g_expert_hc3 = 1;  // research switch: 0 = the dense track's v4 / v2 (dense_expert.cuh) for every launch
// VX_EXPERT_HC3=0 in the environment switches the path off for a run (falls back to fp32 expert kernels)
bool env_on() {
  static const bool on = [] { const char* v = std::getenv("VX_EXPERT_HC3"); return !(v && v[0] == '0'); }();
  return on;
}
// runtime configuration knobs, read once from the environment:
//   VX_HC3_GU       1 = gulop on q8_1 x (default), 2 = gulop on the 2-limb x (q8_2l_store), 0 = the v4 gate/up (fp32 x)
//   VX_HC3_DN       1 = the q8_1 down for IQ4_NL / Q8_0 / Q2_0 (default), 0 = fp32 h + the v4 down
//                   2 = 2-limb h + exp_down_pre2_kernel<20/8, 2> for IQ4_NL / Q8_0; other downs fp32 h + v4
//   VX_HC3_GU_TYPES / VX_HC3_DN_TYPES  comma lists of ggml types the GU / DN choice applies to (default all; others: v4)
//   VX_HC3_LMIN     layers below it take VX_HC3_EARLY ("gu,dn" with the meanings above; unset = the v4 path, not served)
//   VX_HC3_Q8       1 = serve T_Q8_0 (8) gate/up + down in hc3 (default 0: Q8_0 bundle KL/task gate unmeasured -> off unless VX_HC3_Q8=1)
//   VX_HC3_IQ4_Q4K  1 = serve T_IQ4_XS (23) / T_Q4_K (12) gate/up + T_Q8_0 (8) down in hc3 (default 0: 28-segment dKL +0.00148, 16 GB +2.13% tok/s, 644-item gate 554/644 vs 558/644 MC invalid-parse 0->1 -> opt-in only)
//   VX_HC3_IMMA     1 = use m16n8k32 INT8 Tensor Core gulop on cc >= 80 when n_rows >= 8 (default 1; 0 = off; 2 = all R on cc >= 80)
bool q8_on() {
  const char* v = std::getenv("VX_HC3_Q8");
  return v && *v && std::atoi(v) != 0;
}
inline int iq4_q4k_env() {
  const char* v = std::getenv("VX_HC3_IQ4_Q4K");
  return (v && *v) ? (std::atoi(v) != 0 ? 1 : 0) : -1;
}
bool iq4_q4k_on(int rows) {
  const int e = iq4_q4k_env();
  if (e >= 0) return e != 0;
#if defined(CX_ARCH_PACK_AMPERE)
  // On sm_80 Ampere: enable 2-limb exact-grade (rel RMS 3.3e-5, dKL ~1e-6) grouped hc3 for IQ4_XS / Q4_K at R>=2;
  // R=1 uses zero-overhead FP32 exact-grade expert_down4_k256 (0 group reuse at R=1).
  return rows >= 2;
#else
  (void)rows;
  return false;
#endif
}
// VX_HC3_NVFP4  1 = serve T_MXFP4 (39) / T_NVFP4 (54) gate/up + down in hc3 (on sm_80 Ampere: auto at R>=2)
inline int nvfp4_env() {
  const char* v = std::getenv("VX_HC3_NVFP4");
  return (v && *v) ? (std::atoi(v) != 0 ? 1 : 0) : -1;
}
bool nvfp4_on(int rows) {
  const int e = nvfp4_env();
  if (e >= 0) return e != 0;
#if defined(CX_ARCH_PACK_AMPERE)
  return rows >= 2;
#else
  (void)rows;
  return false;
#endif
}
inline int imma_mode() {
  static const int m = [] {
    const char* v = std::getenv("VX_HC3_IMMA");
    return (v && *v) ? std::atoi(v) : 1;
  }();
  return m;
}
struct Knobs {
  // Production default: gulop on q8_1 x (gu 1) + q8_1 down (dn 1) + weighted unit split (guw 1) across all layers (lmin 0)
  int gu = 1, dn = 1;
  uint64_t gu_types = ~0ull, gu_types_v4 = 0ull, dn_types = ~0ull;
  int lmin = 0, early_gu = 2, early_dn = 0;
  int guw = 1;
  bool gu_set = false, dn_set = false;
};
inline uint64_t env_types(const char* name) {
  const char* v = std::getenv(name);
  if (!v || !*v) return ~0ull;
  uint64_t m = 0;
  for (const char* p = v; *p;) {
    const int t = std::atoi(p);
    if (t >= 0 && t < 64) m |= 1ull << t;
    while (*p && *p != ',') ++p;
    if (*p == ',') ++p;
  }
  return m;
}
inline const Knobs& knobs() {
  static const Knobs k = [] {
    Knobs r;
    if (const char* v = std::getenv("VX_HC3_GU")) { r.gu = std::atoi(v); r.gu_set = true; }
    if (const char* v = std::getenv("VX_HC3_DN")) { r.dn = std::atoi(v); r.dn_set = true; }
    const uint64_t raw_gu = env_types("VX_HC3_GU_TYPES");
    constexpr uint64_t kV4GuMask = (1ull << T_Q4_K) | (1ull << T_IQ4_XS);
    // Keep bits 12 / 23 in gu_types_v4; rows-aware iq4_q4k_on(rows) gates activation per launch
    r.gu_types = raw_gu & ~kV4GuMask;
    r.gu_types_v4 = raw_gu & kV4GuMask;
    r.dn_types = env_types("VX_HC3_DN_TYPES");
    if (const char* v = std::getenv("VX_HC3_LMIN")) { r.lmin = std::atoi(v); }
    if (const char* v = std::getenv("VX_HC3_EARLY"); v && *v) { std::sscanf(v, "%d,%d", &r.early_gu, &r.early_dn); }
    if (const char* v = std::getenv("VX_HC3_GUW")) r.guw = std::atoi(v);
    std::fprintf(stderr, "hc3 knobs: gu %d dn %d gu_types %llx dn_types %llx lmin %d early %d,%d guw %d imma %d\n", r.gu, r.dn,
                 (unsigned long long) (r.gu_types | r.gu_types_v4), (unsigned long long) r.dn_types, r.lmin, r.early_gu, r.early_dn,
                 r.guw, imma_mode());
    return r;
  }();
  return k;
}
inline bool gu_supported(int type, int rows = 2) {  // an L4 type (layout mark) is served as its base format
  if (vx::kern::lane::is_nl3(type) || vx::kern::lane::is_nl4(type)) return true;  // NL3 51-53 / NL4 56-57
  if (vx::quant::fitq::is_fitq(type)) return true;  // FITQ 58-63
  type = vx::kern::lane::base(type);
  if (type == T_Q8_0) return q8_on();
  if (type == T_MXFP4 || type == T_NVFP4) return nvfp4_on(rows);
  if (type == T_IQ3_XXS || type == T_IQ3_S || type == T_IQ2_S || type == 16 || type == 17) return true;
  return iq4_q4k_on(rows) && (type == T_IQ4_XS || type == T_Q4_K);
}
// the hc3 path serves this launch: a gulop format, Flash-Next's geometry (H 2560, ff 640), <= kMaxCells cells
// layer: the model layer (-1 = unknown); a layer below VX_HC3_LMIN takes VX_HC3_EARLY ("gu,dn", default: not served)
inline bool early(int layer) { return layer >= 0 && layer < knobs().lmin; }
bool serves(int gu_type, const Dims& d, int cells, int layer) {
  const int rows = (d.n_used > 0) ? (cells / d.n_used) : 1;
  const bool is_fitq = vx::quant::fitq::is_fitq(gu_type);
  const bool is_nl_or_lane = vx::kern::lane::is_nl3(gu_type) || vx::kern::lane::is_nl4(gu_type) ||
                             vx::kern::lane::is_lane(gu_type);
  const bool h_ok = is_fitq ? (d.H > 0 && (d.H % 128) == 0)
                            : (is_nl_or_lane ? (d.H == 2560) : (d.H == 2560 || d.H == 2048));
  const bool on = g_expert_hc3 && env_on() && gu_supported(gu_type, rows) && h_ok &&
                  (d.ff == 640 || (d.ff > 0 && d.ff <= 640 && (d.ff % 32) == 0)) && cells > 0 && cells <= kMaxCells &&
                  cells % d.n_used == 0 && !(early(layer) && knobs().early_gu < 0);
  return on;
}
// gate/up + SwiGLU + down for the launch. down_type: IQ4_NL / Q8_0 / Q2_0 take the q8_1 down here; any other format takes the
// fp32 h (hbuf, per cell) and dense_expert.cuh's down (v4 / v2, as launch_expert_down2 picks).
// gulop for one format; LANE: the tensor's type is the format's L4 lane-layout type
template <int T, bool LANE = false>
inline void launch_gulop(int gum, unsigned nb, cudaStream_t s, const Groups* G, const Scratch& sc, const Layout& L, int guw,
                         bool use_imma = false) {
  if constexpr (!LANE) {
    if (L.n_embd == 2048) {
      if (use_imma) {
        if (gum == 2)
          gulop_imma16832_cta_kernel<T, 2, false, 4><<<nb, 256, 0, s>>>(G->grp_ptr, G->grp_start, &G->n_groups, G->ent_tok, sc.xq, sc.xq2, L, sc.gate, sc.up, guw);
        else
          gulop_imma16832_cta_kernel<T, 1, false, 4><<<nb, 256, 0, s>>>(G->grp_ptr, G->grp_start, &G->n_groups, G->ent_tok, sc.xq, nullptr, L, sc.gate, sc.up, guw);
        return;
      }
      if (gum == 2) gulop_kernel<T, 2, false, true, 4><<<nb, 256, 0, s>>>(G->grp_ptr, G->grp_start, &G->n_groups, G->ent_tok, sc.xq, sc.xq2, L, sc.gate, sc.up, guw);
      else gulop_kernel<T, 1, false, true, 4><<<nb, 256, 0, s>>>(G->grp_ptr, G->grp_start, &G->n_groups, G->ent_tok, sc.xq, nullptr, L, sc.gate, sc.up, guw);
      return;
    }
  }
  if (use_imma) {
    if (gum == 2)
      gulop_imma16832_cta_kernel<T, 2, LANE, 5><<<nb, 256, 0, s>>>(G->grp_ptr, G->grp_start, &G->n_groups, G->ent_tok, sc.xq, sc.xq2, L, sc.gate, sc.up, guw);
    else
      gulop_imma16832_cta_kernel<T, 1, LANE, 5><<<nb, 256, 0, s>>>(G->grp_ptr, G->grp_start, &G->n_groups, G->ent_tok, sc.xq, nullptr, L, sc.gate, sc.up, guw);
    return;
  }
  if (gum == 2) gulop_kernel<T, 2, LANE, true, 5><<<nb, 256, 0, s>>>(G->grp_ptr, G->grp_start, &G->n_groups, G->ent_tok, sc.xq, sc.xq2, L, sc.gate, sc.up, guw);
  else gulop_kernel<T, 1, LANE, true, 5><<<nb, 256, 0, s>>>(G->grp_ptr, G->grp_start, &G->n_groups, G->ent_tok, sc.xq, nullptr, L, sc.gate, sc.up, guw);
}
// gulop_g3 for one NL3 variant (GR = the multiplier grain 32 / 16 / 8 of type 51 / 52 / 53)
template <int GR>
inline void launch_g3(int gum, unsigned nb, cudaStream_t s, const Groups* G, const Scratch& sc, const Layout& L, int guw,
                      bool use_imma = false) {
  if (use_imma) {
    if (gum == 2)
      gulop_g3_imma16832_cta_kernel<GR, 2><<<nb, 256, 0, s>>>(G->grp_ptr, G->grp_start, &G->n_groups, G->ent_tok, sc.xq, sc.xq2, L, sc.gate, sc.up, guw);
    else
      gulop_g3_imma16832_cta_kernel<GR, 1><<<nb, 256, 0, s>>>(G->grp_ptr, G->grp_start, &G->n_groups, G->ent_tok, sc.xq, nullptr, L, sc.gate, sc.up, guw);
    return;
  }
  static const int pipe = [] {
    const char* e = std::getenv("VX_NL3_SHFL_LUT");
    return (e && *e) ? std::atoi(e) : 1;
  }();
  if (gum == 2) gulop_g3_kernel<GR, 2><<<nb, 256, 0, s>>>(G->grp_ptr, G->grp_start, &G->n_groups, G->ent_tok, sc.xq, sc.xq2, L, sc.gate, sc.up, guw, pipe);
  else gulop_g3_kernel<GR, 1><<<nb, 256, 0, s>>>(G->grp_ptr, G->grp_start, &G->n_groups, G->ent_tok, sc.xq, nullptr, L, sc.gate, sc.up, guw, pipe);
}
// gulop_g4 for one NL4 variant (GR = multiplier grain 32 / 16 of type 56 / 57)
template <int GR>
inline void launch_g4(int gum, unsigned nb, cudaStream_t s, const Groups* G, const Scratch& sc, const Layout& L, int guw,
                      bool use_imma = false) {
  if (use_imma) {
    if (gum == 2)
      gulop_g4_imma16832_cta_kernel<GR, 2><<<nb, 256, 0, s>>>(G->grp_ptr, G->grp_start, &G->n_groups, G->ent_tok, sc.xq, sc.xq2, L, sc.gate, sc.up, guw);
    else
      gulop_g4_imma16832_cta_kernel<GR, 1><<<nb, 256, 0, s>>>(G->grp_ptr, G->grp_start, &G->n_groups, G->ent_tok, sc.xq, nullptr, L, sc.gate, sc.up, guw);
    return;
  }
  static const int pipe = [] {
    const char* e = std::getenv("VX_NL3_SHFL_LUT");
    return (e && *e) ? std::atoi(e) : 1;
  }();
  if (gum == 2) gulop_g4_kernel<GR, 2><<<nb, 256, 0, s>>>(G->grp_ptr, G->grp_start, &G->n_groups, G->ent_tok, sc.xq, sc.xq2, L, sc.gate, sc.up, guw, pipe);
  else gulop_g4_kernel<GR, 1><<<nb, 256, 0, s>>>(G->grp_ptr, G->grp_start, &G->n_groups, G->ent_tok, sc.xq, nullptr, L, sc.gate, sc.up, guw, pipe);
}
inline bool compiled_imma_sm80(int dev) {
  if (dev < 0 || dev >= 64) return false;
  static std::atomic<int> s_ok[64] = {};  // 0 = unknown, 1 = yes, -1 = no
  const int cached = s_ok[dev].load(std::memory_order_relaxed);
  if (cached != 0) return cached > 0;
  cudaFuncAttributes fa{};
  if (cudaFuncGetAttributes(&fa, gulop_imma16832_cta_kernel<21, 1, false>) != cudaSuccess) {
    (void)cudaGetLastError();
    s_ok[dev].store(-1, std::memory_order_relaxed);
    return false;
  }
  const bool ok = fa.binaryVersion >= 80 && fa.ptxVersion >= 80;
  s_ok[dev].store(ok ? 1 : -1, std::memory_order_relaxed);
  return ok;
}

// Pack (float val, int idx) into a single sortable uint64_t: higher val wins, smaller idx breaks ties.
__device__ __forceinline__ uint64_t rp_pack_vi(float v, int idx) {
  const uint32_t u = (v == 0.0f) ? 0u : __float_as_uint(v);
  const uint32_t ord = (u & 0x80000000u) ? ~u : (u ^ 0x80000000u);
  return (static_cast<uint64_t>(ord) << 32) | static_cast<uint64_t>(0x7fffffffu - static_cast<uint32_t>(idx));
}
__device__ __forceinline__ float rp_unpack_v(uint64_t k) {
  const uint32_t ord = static_cast<uint32_t>(k >> 32);
  const uint32_t u = (ord & 0x80000000u) ? (ord ^ 0x80000000u) : ~ord;
  return __uint_as_float(u);
}
__device__ __forceinline__ int rp_unpack_i(uint64_t k) {
  return static_cast<int>(0x7fffffffu - static_cast<uint32_t>(k & 0xffffffffull));
}

// Inline 1xH shared-gate dot product (F32 / F16 / BF16), piggybacking on the single top-K CTA barrier.
__device__ __forceinline__ void rp_inline_shg_dot(
    const uint8_t* __restrict__ shg_w, int shg_type, const float* __restrict__ xr,
    int64_t nx_per_row, int tid, int lane, int warp, float* sh_wred) {
  const int n4 = static_cast<int>(nx_per_row >> 2);
  const float4* xr4 = reinterpret_cast<const float4*>(xr);
  float dot = 0.f;
  if (shg_type == T_F32) {
    const float4* wr4 = reinterpret_cast<const float4*>(shg_w);
    for (int k4 = tid; k4 < n4; k4 += 128) {
      const float4 w4 = __ldg(wr4 + k4);
      const float4 xv = __ldg(xr4 + k4);
      dot = fmaf(w4.x, xv.x, fmaf(w4.y, xv.y, fmaf(w4.z, xv.z, fmaf(w4.w, xv.w, dot))));
    }
  } else if (shg_type == T_F16) {
    const uint2* wr2 = reinterpret_cast<const uint2*>(shg_w);
    for (int k4 = tid; k4 < n4; k4 += 128) {
      const uint2 wh = __ldg(wr2 + k4);
      const float4 xv = __ldg(xr4 + k4);
      dot = fmaf(f16f(wh.x & 0xffffu), xv.x, dot);
      dot = fmaf(f16f(wh.x >> 16), xv.y, dot);
      dot = fmaf(f16f(wh.y & 0xffffu), xv.z, dot);
      dot = fmaf(f16f(wh.y >> 16), xv.w, dot);
    }
  } else {
    // T_BF16
    const uint2* wr2 = reinterpret_cast<const uint2*>(shg_w);
    for (int k4 = tid; k4 < n4; k4 += 128) {
      const uint2 wb = __ldg(wr2 + k4);
      const float4 xv = __ldg(xr4 + k4);
      dot = fmaf(__uint_as_float(wb.x << 16), xv.x, dot);
      dot = fmaf(__uint_as_float(wb.x & 0xffff0000u), xv.y, dot);
      dot = fmaf(__uint_as_float(wb.y << 16), xv.z, dot);
      dot = fmaf(__uint_as_float(wb.y & 0xffff0000u), xv.w, dot);
    }
  }
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) dot += __shfl_xor_sync(0xffffffffu, dot, o);
  if (lane == 0) sh_wred[warp] = dot;
}

// Zero-spill R=1 dedicated fused router + top-K + optional inline F32/F16/BF16 shared-gate dot + Groups prep + x quantization.
// Uses single-word packed uint64_t (val, ~idx) warp reductions to halve shuffle depth & register pressure on A100.
template <bool FITQ_X = false, int K = 10, bool E_256 = false>
__global__ void __launch_bounds__(128, 6) fused_rp_v2_r1_kernel(
    const exec::WindowHeader* hdr, int n_expert,
    const float* __restrict__ logits, const float* __restrict__ sh_logit,
    int tp_layer, const uint64_t* __restrict__ vram_ptr, int ep_lo, int ep_n,
    int32_t* __restrict__ chosen, float* __restrict__ wts, float* __restrict__ sg,
    uint64_t* __restrict__ cell_ptr, MoeStats* __restrict__ tp_stats,
    Groups* __restrict__ G, const float* __restrict__ x, int64_t nx_per_row, block_q8_1* __restrict__ xq,
    bool bump_windows, block_q8_1* __restrict__ xq2 = nullptr,
    const uint8_t* __restrict__ shg_w = nullptr, int shg_type = T_F32) {
  const int n_rows = hdr->n_rows;
  if (static_cast<int>(blockIdx.x) >= 1) {
    if (n_rows <= 0) return;
    if constexpr (FITQ_X) {
      const int nb = static_cast<int>(nx_per_row >> 7);
      const int b = (static_cast<int>(blockIdx.x) - 1) * 4 + (static_cast<int>(threadIdx.x) >> 5);
      if (b < nb) {
        const int lane = static_cast<int>(threadIdx.x) & 31;
        const float4 xv = __ldg(reinterpret_cast<const float4*>(
            x + static_cast<int64_t>(b) * 128 + lane * 4));
        fitq_k::quant_act128_in_reg(xv.x, xv.y, xv.z, xv.w, lane, reinterpret_cast<fitq_k::FitqAct128*>(xq) + b);
      }
    } else {
      const long long i = static_cast<long long>(blockIdx.x - 1) * 128 + threadIdx.x;
      if (i < static_cast<long long>(nx_per_row)) {
        if (xq2) q8_2l_store(x[i], xq, xq2, i);
        else q8_1_store(x[i], xq, i);
      }
    }
    return;
  }

  const int tid = static_cast<int>(threadIdx.x), lane = tid & 31, warp = tid >> 5;
  if (n_rows <= 0) {
    if (tid < K) G->cell_ent[tid] = -1;
    if (tid == 0) {
      G->n_groups = 0;
      G->n_entries = 0;
      G->grp_start[0] = 0;
    }
    return;
  }

  __shared__ float sh_wred[4];
  if (shg_w) rp_inline_shg_dot(shg_w, shg_type, x, nx_per_row, tid, lane, warp, sh_wred);

  constexpr int ELEMS = E_256 ? 2 : 4;
  constexpr uint64_t kNegInfKey = 0ull;
  const int base_e = tid * ELEMS;
  uint64_t kv[ELEMS];
#pragma unroll
  for (int j = 0; j < ELEMS; ++j) kv[j] = kNegInfKey;
  if constexpr (E_256) {
    if (base_e + 1 < n_expert) {
      const float2 f = __ldg(reinterpret_cast<const float2*>(logits + base_e));
      if (!isnan(f.x)) kv[0] = rp_pack_vi(f.x, base_e);
      if (!isnan(f.y)) kv[1] = rp_pack_vi(f.y, base_e + 1);
    } else if (base_e < n_expert) {
      const float lx = __ldg(logits + base_e);
      if (!isnan(lx)) kv[0] = rp_pack_vi(lx, base_e);
    }
  } else {
    if (base_e + 3 < n_expert) {
      const float4 f = __ldg(reinterpret_cast<const float4*>(logits + base_e));
      if (!isnan(f.x)) kv[0] = rp_pack_vi(f.x, base_e);
      if (!isnan(f.y)) kv[1] = rp_pack_vi(f.y, base_e + 1);
      if (!isnan(f.z)) kv[2] = rp_pack_vi(f.z, base_e + 2);
      if (!isnan(f.w)) kv[3] = rp_pack_vi(f.w, base_e + 3);
    } else if (base_e < n_expert) {
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        if (base_e + j < n_expert) {
          const float lx = __ldg(logits + base_e + j);
          if (!isnan(lx)) kv[j] = rp_pack_vi(lx, base_e + j);
        }
      }
    }
  }

  __shared__ uint64_t cand_k[4 * K];
#pragma unroll
  for (int k = 0; k < K; ++k) {
    uint64_t lk = kv[0];
    int lj = 0;
#pragma unroll
    for (int j = 1; j < ELEMS; ++j) {
      if (kv[j] > lk) { lk = kv[j]; lj = j; }
    }
    uint64_t bk = lk;
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
      const uint64_t ok = __shfl_xor_sync(0xffffffffu, bk, o);
      bk = (ok > bk) ? ok : bk;
    }
    if (lane == 0) cand_k[warp * K + k] = bk;
    if (bk != kNegInfKey && lk == bk) kv[lj] = kNegInfKey;
  }
  __syncthreads();

  if (warp == 0) {
    uint64_t c0 = cand_k[lane];
    uint64_t c1 = kNegInfKey;
    if constexpr (4 * K > 32) {
      if (lane + 32 < 4 * K) c1 = cand_k[lane + 32];
    }
    uint64_t my_tk = kNegInfKey;
#pragma unroll
    for (int k = 0; k < K; ++k) {
      uint64_t bk = (c1 > c0) ? c1 : c0;
#pragma unroll
      for (int o = 16; o > 0; o >>= 1) {
        const uint64_t ok = __shfl_xor_sync(0xffffffffu, bk, o);
        bk = (ok > bk) ? ok : bk;
      }
      if (lane == k) my_tk = bk;
      if (bk != kNegInfKey) {
        if (c0 == bk) c0 = kNegInfKey;
        else if constexpr (4 * K > 32) {
          if (c1 == bk) c1 = kNegInfKey;
        }
      }
    }
    const float my_tv = (my_tk != kNegInfKey) ? rp_unpack_v(my_tk) : -INFINITY;
    const int my_te = (my_tk != kNegInfKey) ? rp_unpack_i(my_tk) : lane;
    const float m = __shfl_sync(0xffffffffu, my_tv, 0);
    const bool m_fin = isfinite(m);
    const float p = (lane < K && m_fin && isfinite(my_tv)) ? __expf(my_tv - m) : 0.0f;
    float sum = p;
#pragma unroll
    for (int o = 8; o > 0; o >>= 1) sum += __shfl_xor_sync(0xffffffffu, sum, o);
    uint64_t vp = 0ull;
    int le_id = -1;
    if (lane < K) {
      const int e = (my_te >= 0 && my_te < n_expert) ? my_te : lane;
      chosen[lane] = e;
      wts[lane] = (sum > 0.0f && isfinite(sum)) ? __fdividef(p, sum) : (1.f / static_cast<float>(K));
      vp = vram_ptr[static_cast<int64_t>(tp_layer) * n_expert + e];
      cell_ptr[lane] = vp;
      le_id = e - ep_lo;
    }
    const float sh_val = shg_w ? ((sh_wred[0] + sh_wred[1]) + (sh_wred[2] + sh_wred[3])) : sh_logit[0];
    const bool own = (lane < K) && (vp != 0ull) && (le_id >= 0) && (le_id < ep_n);
    const unsigned own_m = __ballot_sync(0xffffffffu, own);
    if (lane < K) {
      if (own) {
        const int gi = __popc(own_m & ((1u << lane) - 1u));
        G->grp_ptr[gi] = vp;
        G->grp_start[gi] = gi;
        G->ent_tok[gi] = 0;
        G->ent_dst[gi] = lane;
        G->cell_ent[lane] = gi;
      } else {
        G->cell_ent[lane] = -1;
      }
    }
    if (lane == 0) {
      const int ng = __popc(own_m);
      G->n_groups = ng;
      G->n_entries = ng;
      G->grp_start[ng] = ng;
      sg[0] = __fdividef(1.f, 1.f + __expf(-sh_val));
      if (tp_stats) {
        if (ng) atomicAdd(&tp_stats[tp_layer].cells, static_cast<unsigned long long>(ng));
        if (bump_windows) atomicAdd(&tp_stats[tp_layer].windows, 1ull);
      }
    }
  }
}

// Fused 1-launch, 1-barrier top-K (K=10 or K=8) router + optional fused F32/F16/BF16 shared-gate dot (shg_w)
// + O(1) <=MAX_EP-bucket Groups prep + q8_1 / FitqAct128 x quantization.
// Supports both multi-GPU EP-4 (MAX_EP=128) and single-GPU all-VRAM (MAX_EP=512, E=256/512) with an R=1 zero-fence warp fast path.
template <bool FITQ_X = false, int K = 10, int MAX_EP = 128>
__global__ void __launch_bounds__(128, 4) fused_rp_v2_kernel(
    const exec::WindowHeader* hdr, int R, int cells, int n_expert,
    const float* __restrict__ logits, const float* __restrict__ sh_logit,
    int tp_layer, const uint64_t* __restrict__ vram_ptr, int ep_lo, int ep_n,
    int32_t* __restrict__ chosen, float* __restrict__ wts, float* __restrict__ sg,
    uint64_t* __restrict__ cell_ptr, MoeStats* __restrict__ tp_stats,
    Groups* __restrict__ G, const float* __restrict__ x, int64_t nx_per_row, block_q8_1* __restrict__ xq,
    bool bump_windows, block_q8_1* __restrict__ xq2 = nullptr,
    const uint8_t* __restrict__ shg_w = nullptr, int shg_type = T_F32) {
  const int n_rows = hdr->n_rows;
  if (static_cast<int>(blockIdx.x) >= R) {
    if constexpr (FITQ_X) {
      const int nb = static_cast<int>(nx_per_row >> 7);
      const int idx = (static_cast<int>(blockIdx.x) - R) * 4 + (static_cast<int>(threadIdx.x) >> 5);
      if (idx < n_rows * nb) {
        const int r = idx / nb;
        const int b = idx - r * nb;
        const int lane = static_cast<int>(threadIdx.x) & 31;
        const float4 xv = __ldg(reinterpret_cast<const float4*>(
            x + static_cast<int64_t>(r) * nx_per_row + static_cast<int64_t>(b) * 128 + lane * 4));
        fitq_k::quant_act128_in_reg(xv.x, xv.y, xv.z, xv.w, lane, reinterpret_cast<fitq_k::FitqAct128*>(xq) + idx);
      }
    } else {
      const long long i = static_cast<long long>(blockIdx.x - R) * 128 + threadIdx.x;
      const long long nx = static_cast<long long>(n_rows) * nx_per_row;
      if (i < nx) {
        if (xq2) q8_2l_store(x[i], xq, xq2, i);
        else q8_1_store(x[i], xq, i);
      }
    }
    return;
  }

  const int r = static_cast<int>(blockIdx.x);
  const int tid = static_cast<int>(threadIdx.x), lane = tid & 31, warp = tid >> 5;
  __shared__ int is_last;

  if (r < n_rows) {
    // Optional fused F32/F16/BF16 shared-expert gate dot product: dot(shg_w, x[r]) piggybacks on the single top-K barrier.
    __shared__ float sh_wred[4];
    if (shg_w) {
      rp_inline_shg_dot(shg_w, shg_type, x + static_cast<int64_t>(r) * nx_per_row, nx_per_row, tid, lane, warp, sh_wred);
    }

    const float* row = logits + static_cast<int64_t>(r) * n_expert;
    const int base_e = tid * 4;
    float v[4] = {-INFINITY, -INFINITY, -INFINITY, -INFINITY};
    if (base_e + 3 < n_expert) {
      const float4 f = __ldg(reinterpret_cast<const float4*>(row + base_e));
      v[0] = isnan(f.x) ? -INFINITY : f.x;
      v[1] = isnan(f.y) ? -INFINITY : f.y;
      v[2] = isnan(f.z) ? -INFINITY : f.z;
      v[3] = isnan(f.w) ? -INFINITY : f.w;
    } else if (base_e < n_expert) {
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        if (base_e + j < n_expert) {
          const float lx = __ldg(row + base_e + j);
          v[j] = isnan(lx) ? -INFINITY : lx;
        }
      }
    }
    unsigned taken = 0u;
    __shared__ float cand_v[4 * K];
    __shared__ int cand_e[4 * K];

    // 1-barrier top-K: each warp peels its own top-K with 0 barriers, writes 4*K candidates to SMEM.
#pragma unroll
    for (int k = 0; k < K; ++k) {
      float lv = -INFINITY;
      int le = 0x7fffffff, lj = -1;
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        if (!(taken & (1u << j))) {
          if (lj < 0 || v[j] > lv) { lv = v[j]; le = base_e + j; lj = j; }
        }
      }
      float bv = lv;
      int be = le;
#pragma unroll
      for (int o = 16; o > 0; o >>= 1) {
        const float ov = __shfl_xor_sync(0xffffffffu, bv, o);
        const int oe = __shfl_xor_sync(0xffffffffu, be, o);
        if (ov > bv || (ov == bv && oe < be)) { bv = ov; be = oe; }
      }
      if (lane == 0) { cand_v[warp * K + k] = bv; cand_e[warp * K + k] = be; }
      if (be == le && lj >= 0) taken |= (1u << lj);
    }
    __syncthreads();

    if (warp == 0) {
      float c0 = cand_v[lane];
      int e0c = cand_e[lane];
      float c1 = (lane + 32 < 4 * K) ? cand_v[lane + 32] : -INFINITY;
      int e1c = (lane + 32 < 4 * K) ? cand_e[lane + 32] : 0x7fffffff;
      float my_tv = -INFINITY;
      int my_te = lane;
#pragma unroll
      for (int k = 0; k < K; ++k) {
        const bool pick1 = (c1 > c0) || (c1 == c0 && e1c < e0c);
        float bv = pick1 ? c1 : c0;
        int be = pick1 ? e1c : e0c;
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
          const float ov = __shfl_xor_sync(0xffffffffu, bv, o);
          const int oe = __shfl_xor_sync(0xffffffffu, be, o);
          if (ov > bv || (ov == bv && oe < be)) { bv = ov; be = oe; }
        }
        if (lane == k) { my_tv = bv; my_te = be; }
        if (e0c == be) { c0 = -INFINITY; e0c = 0x7fffffff; }
        if (e1c == be) { c1 = -INFINITY; e1c = 0x7fffffff; }
      }
      const float m = __shfl_sync(0xffffffffu, my_tv, 0);
      const bool m_fin = isfinite(m);
      const float p = (lane < K && m_fin && isfinite(my_tv)) ? __expf(my_tv - m) : 0.0f;
      float sum = p;
#pragma unroll
      for (int o = 8; o > 0; o >>= 1) sum += __shfl_xor_sync(0xffffffffu, sum, o);
      uint64_t vp = 0ull;
      int le_id = -1;
      if (lane < K) {
        const int c = r * K + lane;
        const int e = (my_te >= 0 && my_te < n_expert) ? my_te : lane;
        chosen[c] = e;
        wts[c] = (sum > 0.0f && isfinite(sum)) ? __fdividef(p, sum) : (1.f / static_cast<float>(K));
        vp = vram_ptr[static_cast<int64_t>(tp_layer) * n_expert + e];
        cell_ptr[c] = vp;
        le_id = e - ep_lo;
        if (R > 1) {
          if (vp != 0ull && le_id >= 0 && le_id < ep_n && le_id < MAX_EP) {
            G->frp_loc[c] = le_id;
            G->frp_ptr[le_id] = vp;
            atomicAdd(&G->frp_cnt[le_id], 1);
          } else {
            G->frp_loc[c] = -1;
          }
        }
      }
      const float sh_val = shg_w ? ((sh_wred[0] + sh_wred[1]) + (sh_wred[2] + sh_wred[3])) : sh_logit[r];
      if (R == 1) {
        const bool own = (lane < K) && (vp != 0ull) && (le_id >= 0) && (le_id < ep_n);
        const unsigned own_m = __ballot_sync(0xffffffffu, own);
        if (lane < K) {
          if (own) {
            const int gi = __popc(own_m & ((1u << lane) - 1u));
            G->grp_ptr[gi] = vp;
            G->grp_start[gi] = gi;
            G->ent_tok[gi] = 0;
            G->ent_dst[gi] = lane;
            G->cell_ent[lane] = gi;
          } else {
            G->cell_ent[lane] = -1;
          }
        }
        if (lane == 0) {
          const int ng = __popc(own_m);
          G->n_groups = ng;
          G->n_entries = ng;
          G->grp_start[ng] = ng;
          sg[0] = 1.f / (1.f + expf(-sh_val));
          if (tp_stats) {
            if (ng) atomicAdd(&tp_stats[tp_layer].cells, static_cast<unsigned long long>(ng));
            if (bump_windows) atomicAdd(&tp_stats[tp_layer].windows, 1ull);
          }
        }
      } else {
        if (tp_stats) {
          const unsigned own_m = __ballot_sync(0xffffffffu, lane < K && vp != 0ull);
          if (lane == 0) {
            const unsigned long long own = static_cast<unsigned long long>(__popc(own_m));
            if (own) atomicAdd(&tp_stats[tp_layer].cells, own);
            if (r == 0 && bump_windows) atomicAdd(&tp_stats[tp_layer].windows, 1ull);
          }
        }
        if (lane == 0) sg[r] = 1.f / (1.f + expf(-sh_val));
      }
    }
  } else {
    if (R == 1) {
      if (tid < K) G->cell_ent[tid] = -1;
      if (tid == 0) {
        G->n_groups = 0;
        G->n_entries = 0;
        G->grp_start[0] = 0;
      }
    } else {
      if (tid < K) G->frp_loc[r * K + tid] = -1;
    }
  }
  if (R == 1) return;

  __syncthreads();
  if (tid == 0) {
    __threadfence();
    is_last = (atomicAdd(&G->frp_done, 1u) == static_cast<unsigned>(R - 1)) ? 1 : 0;
  }
  __syncthreads();
  if (!is_last) return;
  __threadfence();

  __shared__ int s_off[MAX_EP], w_ng[4], w_ne[4];
  if constexpr (MAX_EP == 128) {
    __shared__ int s_gi[128];
    const int cnt = (tid < ep_n) ? __ldcg(&G->frp_cnt[tid]) : 0;
    const int is_g = cnt > 0 ? 1 : 0;
    int pg = is_g, pe = cnt;
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
      const int vg = __shfl_up_sync(0xffffffffu, pg, o);
      const int ve = __shfl_up_sync(0xffffffffu, pe, o);
      if (lane >= o) { pg += vg; pe += ve; }
    }
    if (lane == 31) { w_ng[warp] = pg; w_ne[warp] = pe; }
    s_gi[tid] = pg - is_g;
    s_off[tid] = pe - cnt;
    __syncthreads();

    int goff = 0, eoff = 0;
#pragma unroll
    for (int u = 0; u < 4; ++u) if (u < warp) { goff += w_ng[u]; eoff += w_ne[u]; }
    const int estart = eoff + s_off[tid];
    const int gi = goff + s_gi[tid];
    s_off[tid] = estart;
    if (cnt > 0) {
      G->grp_ptr[gi] = __ldcg(&G->frp_ptr[tid]);
      G->grp_start[gi] = estart;
    }
    if (tid < ep_n) G->frp_cnt[tid] = 0;
  } else {
    static_assert(MAX_EP == 256 || MAX_EP == 512, "MAX_EP must be 128, 256, or 512");
    constexpr int PER_T = MAX_EP / 128;
    int c4[PER_T];
    int sum_g = 0, sum_e = 0;
#pragma unroll
    for (int j = 0; j < PER_T; ++j) {
      const int b = tid * PER_T + j;
      const int c = (b < ep_n) ? __ldcg(&G->frp_cnt[b]) : 0;
      c4[j] = c;
      sum_g += (c > 0) ? 1 : 0;
      sum_e += c;
    }
    int pg = sum_g, pe = sum_e;
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
      const int vg = __shfl_up_sync(0xffffffffu, pg, o);
      const int ve = __shfl_up_sync(0xffffffffu, pe, o);
      if (lane >= o) { pg += vg; pe += ve; }
    }
    if (lane == 31) { w_ng[warp] = pg; w_ne[warp] = pe; }
    __syncthreads();

    int goff = 0, eoff = 0;
#pragma unroll
    for (int u = 0; u < 4; ++u) if (u < warp) { goff += w_ng[u]; eoff += w_ne[u]; }
    int gi = goff + (pg - sum_g);
    int estart = eoff + (pe - sum_e);
#pragma unroll
    for (int j = 0; j < PER_T; ++j) {
      const int b = tid * PER_T + j;
      if (b < ep_n) {
        s_off[b] = estart;
        if (c4[j] > 0) {
          G->grp_ptr[gi] = __ldcg(&G->frp_ptr[b]);
          G->grp_start[gi] = estart;
          ++gi;
          estart += c4[j];
        }
        G->frp_cnt[b] = 0;
      }
    }
  }
  if (tid == 0) {
    const int ng = w_ng[0] + w_ng[1] + w_ng[2] + w_ng[3];
    const int ne = w_ne[0] + w_ne[1] + w_ne[2] + w_ne[3];
    G->n_groups = ng;
    G->n_entries = ne;
    G->grp_start[ng] = ne;
    G->frp_done = 0u;
  }
  __syncthreads();

  const int c_lim = cells < kMaxCells ? cells : kMaxCells;
  const int active_c = n_rows * K;
  for (int c = tid; c < c_lim; c += 128) {
    const int le_id = (c < active_c && c < 160) ? __ldcg(&G->frp_loc[c]) : -1;
    if (le_id >= 0) {
      const int e = atomicAdd(&s_off[le_id], 1);
      G->ent_tok[e] = c / K;
      G->ent_dst[e] = c;
      G->cell_ent[c] = e;
    } else {
      G->cell_ent[c] = -1;
    }
  }
}

int fused_rp_gum(int gu_type, int down_type, const Dims& d, int cells, int layer, bool all_vram) {
  if (vx::quant::fitq::is_fitq(gu_type) && (d.H % 128) != 0) return 0;
  static const bool av_q8 = [] {
    const char* e = std::getenv("VX_HC3_ALL_VRAM_Q8");
    return !e || !*e || std::atoi(e) != 0;
  }();
  const bool e_ok = (d.n_expert > 0 && d.n_expert <= 512 && (d.n_expert % 4) == 0);
  const bool k_ok = (d.n_used == 10 || d.n_used == 8);
  if (!all_vram || !av_q8 || !e_ok || !k_ok || cells <= 0 || cells > 160) return 0;
  if (!serves(gu_type, d, cells, layer)) return 0;
  const int rows = cells / d.n_used;
  const Knobs& K = knobs();
  const int base_gu = vx::kern::lane::base(gu_type);
  const bool is_iq4_q4k = (base_gu == T_IQ4_XS || base_gu == T_Q4_K);
  const int def_gu = is_iq4_q4k ? 2 : 1;
  const int gsel = K.gu_set ? K.gu : def_gu;
  const uint64_t gu_mask = K.gu_types | K.gu_types_v4;
  const bool gu_q8_dis = (base_gu == T_Q8_0) && !q8_on();
  const bool gu_nvfp4_dis = (base_gu == T_MXFP4 || base_gu == T_NVFP4) && !nvfp4_on(rows);
  const bool gu_iq4_dis = is_iq4_q4k && !iq4_q4k_on(rows);
  const int gum = (!gu_q8_dis && !gu_nvfp4_dis && !gu_iq4_dis && ((gu_mask >> base_gu) & 1ull)) ? gsel : 0;
  (void)down_type;
  if (vx::quant::fitq::is_fitq(gu_type)) return gum == 1 ? 1 : 0;
  return (gum == 1 || gum == 2) ? gum : 0;
}

inline bool can_fused_route_prep_ep4(int gu_type, int down_type, const Dims& d, int cells, int layer, bool all_vram) {
  return fused_rp_gum(gu_type, down_type, d, cells, layer, all_vram) > 0;
}

bool can_inline_shg(const uint8_t* shg_w, int shg_type, int H) {
  return shg_w != nullptr && (H > 0 && (H & 3) == 0) &&
         (shg_type == T_F32 || shg_type == T_F16 || shg_type == T_BF16) &&
         ((reinterpret_cast<uintptr_t>(shg_w) & 15u) == 0u);
}

void launch_fused_route_prep(
    int R, const exec::WindowHeader* hdr, const float* logits, const float* sh_logit,
    int tp_layer, const uint64_t* vram_ptr, int ep_lo, int ep_n,
    int32_t* chosen, float* wts, float* sg, uint64_t* cell_ptr, MoeStats* tp_stats,
    const Scratch& sc, const float* x, const Dims& d, cudaStream_t s, bool fitq_x, bool bump_windows,
    bool two_limb, const uint8_t* shg_w, int shg_type) {
  const int cells = R * d.n_used;
  if (R <= 0 || R > 16 || cells > 160 || ep_n <= 0 || ep_n > 512 || (d.n_used != 10 && d.n_used != 8))
    vx::fail("hc3: launch_fused_route_prep out of range (R={}, cells={}, ep_n={}, K={})", R, cells, ep_n, d.n_used);
  const unsigned x_blks = fitq_x
                              ? static_cast<unsigned>((static_cast<int64_t>(R) * (d.H / 128) + 3) / 4)
                              : static_cast<unsigned>((static_cast<int64_t>(R) * d.H + 127) / 128);
  const unsigned grid = static_cast<unsigned>(R) + x_blks;
  const int ep_bucket = (ep_n <= 128) ? 128 : ((ep_n <= 256) ? 256 : 512);
  block_q8_1* xq2_ptr = (!fitq_x && two_limb) ? sc.xq2 : nullptr;
  if (R == 1) {
    const bool e256 = d.n_expert <= 256;
#define XFRP1(FX, KK, E256)                                                                                          \
  fused_rp_v2_r1_kernel<FX, KK, E256><<<grid, 128, 0, s>>>(                                                          \
      hdr, d.n_expert, logits, sh_logit, tp_layer, vram_ptr, ep_lo, ep_n,                                            \
      chosen, wts, sg, cell_ptr, tp_stats, sc.groups, x, d.H, sc.xq, bump_windows, xq2_ptr, shg_w, shg_type)
    if (fitq_x) {
      if (d.n_used == 8) { if (e256) XFRP1(true, 8, true); else XFRP1(true, 8, false); }
      else               { if (e256) XFRP1(true, 10, true); else XFRP1(true, 10, false); }
    } else {
      if (d.n_used == 8) { if (e256) XFRP1(false, 8, true); else XFRP1(false, 8, false); }
      else               { if (e256) XFRP1(false, 10, true); else XFRP1(false, 10, false); }
    }
#undef XFRP1
    return;
  }
#define XFRP(FX, KK, MEP)                                                                                            \
  fused_rp_v2_kernel<FX, KK, MEP><<<grid, 128, 0, s>>>(                                                              \
      hdr, R, cells, d.n_expert, logits, sh_logit, tp_layer, vram_ptr, ep_lo, ep_n,                                  \
      chosen, wts, sg, cell_ptr, tp_stats, sc.groups, x, d.H, sc.xq, bump_windows, xq2_ptr, shg_w, shg_type)
  if (fitq_x) {
    if (d.n_used == 8) {
      if (ep_bucket == 128) XFRP(true, 8, 128);
      else if (ep_bucket == 256) XFRP(true, 8, 256);
      else XFRP(true, 8, 512);
    } else {
      if (ep_bucket == 128) XFRP(true, 10, 128);
      else if (ep_bucket == 256) XFRP(true, 10, 256);
      else XFRP(true, 10, 512);
    }
  } else {
    if (d.n_used == 8) {
      if (ep_bucket == 128) XFRP(false, 8, 128);
      else if (ep_bucket == 256) XFRP(false, 8, 256);
      else XFRP(false, 8, 512);
    } else {
      if (ep_bucket == 128) XFRP(false, 10, 128);
      else if (ep_bucket == 256) XFRP(false, 10, 256);
      else XFRP(false, 10, 512);
    }
  }
#undef XFRP
}

void launch_fused_route_prep_ep4(
    int R, const exec::WindowHeader* hdr, const float* logits, const float* sh_logit,
    int tp_layer, const uint64_t* vram_ptr, int ep_lo, int ep_n,
    int32_t* chosen, float* wts, float* sg, uint64_t* cell_ptr, MoeStats* tp_stats,
    const Scratch& sc, const float* x, const Dims& d, cudaStream_t s, bool fitq_x,
    const uint8_t* shg_w, int shg_type, bool two_limb) {
  launch_fused_route_prep(R, hdr, logits, sh_logit, tp_layer, vram_ptr, ep_lo, ep_n,
                          chosen, wts, sg, cell_ptr, tp_stats, sc, x, d, s, fitq_x, false, two_limb, shg_w, shg_type);
}

void launch(int gu_type, int down_type, const exec::WindowHeader* hdr, const uint64_t* cell_ptr, int64_t slab, int64_t down_row,
            const float* x, const Dims& d, float* hbuf, float* dbuf, int cells, const Scratch& sc, cudaStream_t s,
            int layer, bool all_vram, bool skip_prep, const vx::kern::lane::CanonBuf* canon,
            bool xq_ready, const void* xq_override) {
  struct DevCaps {
    std::atomic<int> ready{0};
    int sms = 0, cc = 70, bps1 = 3, bps2 = 3, bps_g3 = 3, bps_imma = 2;
  };
  static DevCaps g_caps[64];
  static std::mutex g_caps_mu;
  int dev = 0;
  if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) dev = 0;
  DevCaps& dc = g_caps[dev];
  if (dc.ready.load(std::memory_order_acquire) == 0) {
    std::lock_guard<std::mutex> lk(g_caps_mu);
    if (dc.ready.load(std::memory_order_relaxed) == 0) {
      int cc_maj = 7, cc_min = 0;
      (void)cudaDeviceGetAttribute(&cc_maj, cudaDevAttrComputeCapabilityMajor, dev);
      (void)cudaDeviceGetAttribute(&cc_min, cudaDevAttrComputeCapabilityMinor, dev);
      const int cc_v = cc_maj * 10 + cc_min;
      const int max_bps = (cc_v >= 80) ? 4 : 3;
      int sms_v = 0, b1 = 0, b2 = 0, bg3 = 0, bim = 0;
      if (cudaDeviceGetAttribute(&sms_v, cudaDevAttrMultiProcessorCount, dev) != cudaSuccess || sms_v <= 0) sms_v = 80;
      if (cudaOccupancyMaxActiveBlocksPerMultiprocessor(&b1, gulop_kernel<21, 1, false>, 256, 0) != cudaSuccess || b1 <= 0)
        b1 = 3;
      if (cudaOccupancyMaxActiveBlocksPerMultiprocessor(&b2, gulop_kernel<21, 2, false>, 256, 0) != cudaSuccess || b2 <= 0)
        b2 = b1;
      if (cudaOccupancyMaxActiveBlocksPerMultiprocessor(&bg3, gulop_g3_kernel<16, 1>, 256, 0) != cudaSuccess || bg3 <= 0)
        bg3 = b1;
      if (cudaOccupancyMaxActiveBlocksPerMultiprocessor(&bim, gulop_imma16832_cta_kernel<21, 1, false>, 256, 0) != cudaSuccess ||
          bim <= 0)
        bim = 2;
      dc.sms = sms_v;
      dc.cc = cc_v;
      dc.bps1 = std::clamp(b1, 1, max_bps);
      dc.bps2 = std::clamp(b2, 1, max_bps);
      dc.bps_g3 = std::clamp(bg3, 1, max_bps);
      dc.bps_imma = std::clamp(bim, 1, max_bps);
      dc.ready.store(1, std::memory_order_release);
    }
  }
  const int sms = dc.sms;
  const int cc = dc.cc;
  const int bps1 = dc.bps1;
  const int bps2 = dc.bps2;
  const int bps_g3 = dc.bps_g3;
  const int bps_imma = dc.bps_imma;
  static const bool av_q8 = [] {
    const char* e = std::getenv("VX_HC3_ALL_VRAM_Q8");
    return !e || !*e || std::atoi(e) != 0;
  }();
  const int rows = cells / d.n_used;
  const bool use_av_q8 = all_vram && av_q8;
  const Knobs& K = knobs();
  const bool ea = !use_av_q8 && early(layer);
  const int base_gu = vx::kern::lane::base(gu_type);
  const bool gu_is_iq4_q4k = (base_gu == T_IQ4_XS || base_gu == T_Q4_K);
  const bool dn_is_iq4_q4k = (down_type == T_IQ4_XS || down_type == T_Q4_K || down_type == T_Q5_K);
  const int def_gu = gu_is_iq4_q4k ? 2 : 1;
  const int def_dn = dn_is_iq4_q4k ? 2 : 1;
  const int gsel = ea ? K.early_gu : (K.gu_set ? K.gu : (use_av_q8 ? def_gu : (gu_is_iq4_q4k ? 2 : K.gu)));
  const int dsel = ea ? K.early_dn : (K.dn_set ? K.dn : (use_av_q8 ? def_dn : (dn_is_iq4_q4k ? 2 : K.dn)));
  const uint64_t gu_mask = K.gu_types | K.gu_types_v4;
  const bool gu_q8_dis = (base_gu == T_Q8_0) && !q8_on();
  const bool gu_nvfp4_dis = (base_gu == T_MXFP4 || base_gu == T_NVFP4) && !nvfp4_on(rows);
  const bool gu_iq4_dis = gu_is_iq4_q4k && !iq4_q4k_on(rows);
  const int gum = (!gu_q8_dis && !gu_nvfp4_dis && !gu_iq4_dis && ((gu_mask >> base_gu) & 1ull)) ? gsel : 0;
  const bool dn_q8_ok = (q8_on() || iq4_q4k_on(rows)) && down_type == T_Q8_0;
  const bool dn_nvfp4_ok = nvfp4_on(rows) && (down_type == T_MXFP4 || down_type == T_NVFP4);
  const bool dn_iq4_q4k_ok = iq4_q4k_on(rows) && dn_is_iq4_q4k && ((d.ff % 256) == 0) && d.ff <= 512;
  const bool dn_q2_ok = (down_type == T_Q2_0) && ((d.ff % 64) == 0);
  const bool dn_fitq_ok = vx::quant::fitq::is_fitq(down_type) && ((d.ff % 128) == 0);
  const bool gu_fitq = vx::quant::fitq::is_fitq(gu_type) && ((d.H % 128) == 0);
  const bool dnq = (dsel == 1 || (dsel == 2 && dn_fitq_ok)) && (K.dn_types >> down_type & 1) &&
                   (down_type == T_IQ4_NL || dn_q2_ok || dn_q8_ok || dn_nvfp4_ok || dn_iq4_q4k_ok || dn_fitq_ok);
  const bool dn2 = dsel == 2 && !dn_fitq_ok && (K.dn_types >> down_type & 1) &&
                   (down_type == T_IQ4_NL || dn_q8_ok || dn_nvfp4_ok || dn_iq4_q4k_ok);
  if (gum == 0 && !dnq && !dn2) {  // both halves on the v4/v2 path: the dense track's launches as they are
    dense::launch_expert_gate_up2(gu_type, hdr, cell_ptr, slab, x, d, hbuf, cells, s, canon);
    dense::launch_expert_down2(down_type, hdr, cell_ptr, slab, down_row, hbuf, d, dbuf, cells, s);
    return;
  }
  const int64_t nx = (gum && !gu_fitq) ? static_cast<int64_t>(rows) * d.H : 0;  // FITQ quantizes x into FitqAct128 below
  const auto* fitq_xq = reinterpret_cast<const fitq_k::FitqAct128*>(
      (gu_fitq && xq_ready && xq_override) ? xq_override : static_cast<const void*>(sc.xq));
  if (!skip_prep) {
    if (gum && gu_fitq) {
      if (xq_ready) {
        // M5.1b: x already quantized to FitqAct128 inside S3 k_route_plan -> build Groups only (0 redundant quant_x).
        prep_kernel<<<1, 256, 0, s>>>(hdr, cell_ptr, cells, d.n_used, sc.groups, x, 0, sc.xq, nullptr);
      } else {
        // M5.1c: Fused Groups prep (block 0) + FitqAct128 quant(x) (blocks 1..qblks) in ONE single launch.
        const unsigned qblks = static_cast<unsigned>((static_cast<int64_t>(rows) * (d.H / 128) + 7) / 8);
        prep_fitq_kernel<<<1 + qblks, 256, 0, s>>>(hdr, cell_ptr, cells, d.n_used, sc.groups, x, d.H, rows,
                                                   reinterpret_cast<fitq_k::FitqAct128*>(sc.xq));
      }
    } else {
      prep_kernel<<<1 + static_cast<unsigned>((nx + 255) / 256), 256, 0, s>>>(hdr, cell_ptr, cells, d.n_used, sc.groups, x, nx, sc.xq,
                                                                              gum == 2 ? sc.xq2 : nullptr);
    }
  }
  Layout L{slab, 2 * slab, slab / d.ff, down_row, d.ff, d.H, vx::kern::lane::base(gu_type), down_type};
  const Groups* G = sc.groups;
  const bool is_g3 = vx::kern::lane::is_nl3(gu_type) || vx::kern::lane::is_nl4(gu_type);
  const int im_mode = imma_mode();
  const bool use_imma = (cc >= 80) && compiled_imma_sm80(dev) &&
                        (im_mode == 2 || (im_mode == 3 && rows >= 4) || (im_mode == 1 && rows >= 8));
  const int bps = use_imma ? bps_imma : (is_g3 ? (gum == 2 ? std::min(bps_g3, bps2) : bps_g3) : (gum == 2 ? bps2 : bps1));
  const unsigned nb = static_cast<unsigned>(bps * sms);
  const bool use_fitq_ampere_fused =
      gum != 0 && gu_fitq && dnq && dn_fitq_ok &&
      fitq_k::use_fitq_ampere_fused_pair(dev, cc, rows, d.ff);
  if (use_fitq_ampere_fused) {
    const int max_groups = std::min(cells, d.n_expert);
    auto* hq_sc = reinterpret_cast<fitq_k::FitqAct128*>(sc.hq);
    bool hq_ready = false;
    switch (gu_type) {
#define XFQAFG(T)                                                                                                      \
  case T:                                                                                                              \
    hq_ready = fitq_k::launch_fitq_ampere_gu_swiglu<T>(                                                                \
        max_groups, rows, s, G->grp_ptr, G->grp_start, &G->n_groups, G->ent_tok,                                       \
        fitq_xq, L.up_off, L.gu_row,                                                                                   \
        L.n_ff, L.n_embd, sc.gate, cells, hq_sc, sms);                                                                 \
    break;
      XFQAFG(T_FITQ_T2) XFQAFG(T_FITQ_T2P5) XFQAFG(T_FITQ_T3) XFQAFG(T_FITQ_T3P5) XFQAFG(T_FITQ_T4) XFQAFG(T_FITQ_T5)
#undef XFQAFG
      default: vx::fail("hc3::launch: no ampere fused fitq gu kernel for ggml type {}", gu_type);
    }
    switch (down_type) {
#define XFQAFD(T)                                                                                                      \
  case T:                                                                                                              \
    fitq_k::launch_fitq_ampere_down_fused<T>(max_groups, s, G->grp_ptr, G->grp_start, &G->n_groups, G->ent_dst,        \
                                             sc.gate, L.down_off, L.d_row, L.n_ff, L.n_embd, dbuf,                     \
                                             rows, cells, hq_sc, hq_ready, sms);                                       \
    break;
      XFQAFD(T_FITQ_T2) XFQAFD(T_FITQ_T2P5) XFQAFD(T_FITQ_T3) XFQAFD(T_FITQ_T3P5) XFQAFD(T_FITQ_T4) XFQAFD(T_FITQ_T5)
#undef XFQAFD
      default: vx::fail("hc3::launch: no ampere fused fitq down kernel for ggml type {}", down_type);
    }
    return;
  }
  const unsigned sw_blocks = static_cast<unsigned>((static_cast<int64_t>(cells) * d.ff + 255) / 256);
  if (gum == 0) {  // v4 gate/up (fp32 x, h per cell) then quantized h for down
    dense::launch_expert_gate_up2(gu_type, hdr, cell_ptr, slab, x, d, hbuf, cells, s, canon);
    if (dn_fitq_ok && dnq) {
      fitq_k::fitq_hc3_hbuf_entries_kernel<<<static_cast<unsigned>(cells), 256, 0, s>>>(
          hbuf, G->grp_start, &G->n_groups, G->ent_dst, d.ff, reinterpret_cast<fitq_k::FitqAct128*>(sc.hq));
    } else if (dn2)
      h_q8_2l_entries_kernel<<<sw_blocks, 256, 0, s>>>(hbuf, G->grp_start, &G->n_groups, G->ent_dst, d.ff, sc.hq, sc.hq2);
    else
      h_q8_1_entries_kernel<<<sw_blocks, 256, 0, s>>>(hbuf, G->grp_start, &G->n_groups, G->ent_dst, d.ff, sc.hq);
  } else {
    switch (gu_type) {
#define X(T) case T: launch_gulop<T>(gum, nb, s, G, sc, L, K.guw, use_imma); break;
      X(12) X(16) X(17) X(18) X(21) X(22) X(23)
#undef X
      case T_Q8_0: launch_gulop<kGulQ8>(gum, nb, s, G, sc, L, K.guw, use_imma); break;
      case T_MXFP4: launch_gulop<kGulMxfp4>(gum, nb, s, G, sc, L, K.guw, use_imma); break;
      case T_NVFP4: launch_gulop<kGulNvfp4>(gum, nb, s, G, sc, L, K.guw, use_imma); break;
      // the L4 types (layout mark): the lane-layout instances of their base formats
      case vx::kern::lane::kIQ3_XXS_L4: launch_gulop<18, true>(gum, nb, s, G, sc, L, K.guw, use_imma); break;
      case vx::kern::lane::kIQ3_S_L4: launch_gulop<21, true>(gum, nb, s, G, sc, L, K.guw, use_imma); break;
      case vx::kern::lane::kIQ2_S_L4: launch_gulop<22, true>(gum, nb, s, G, sc, L, K.guw, use_imma); break;
      // NL3 (stored in L4 4-row group layout; slab = rows / 4 x GB = tensor bytes per expert)
      case vx::kern::lane::kNL3_32: launch_g3<32>(gum, nb, s, G, sc, L, K.guw, use_imma); break;
      case vx::kern::lane::kNL3_16: launch_g3<16>(gum, nb, s, G, sc, L, K.guw, use_imma); break;
      case vx::kern::lane::kNL3_8: launch_g3<8>(gum, nb, s, G, sc, L, K.guw, use_imma); break;
      case vx::kern::lane::kNL4_32: launch_g4<32>(gum, nb, s, G, sc, L, K.guw, use_imma); break;
      case vx::kern::lane::kNL4_16: launch_g4<16>(gum, nb, s, G, sc, L, K.guw, use_imma); break;
#define XFQG(T)                                                                                                      \
  case T:                                                                                                            \
    fitq_k::launch_fitq_hc3_gulop<T>(nb, dev, cc, sms, rows, s, G->grp_ptr, G->grp_start, &G->n_groups, G->ent_tok, \
                                     fitq_xq, L.up_off, L.gu_row, L.n_ff,                                            \
                                     L.n_embd, sc.gate, sc.up);                                                      \
    break;
      XFQG(T_FITQ_T2) XFQG(T_FITQ_T2P5) XFQG(T_FITQ_T3) XFQG(T_FITQ_T3P5) XFQG(T_FITQ_T4) XFQG(T_FITQ_T5)
#undef XFQG
      default: vx::fail("hc3::launch: no gulop kernel for ggml type {}", gu_type);
    }
  }
  static const int dn_max_y_env = [] {
    const char* e = std::getenv("VX_HC3_DN_MAXY");
    return (e && *e) ? std::atoi(e) : -1;
  }();
  const int dn_max_y = (dn_max_y_env >= 0) ? dn_max_y_env : (cells <= 80 ? 16 : std::min(cells, (cells + 3) / 4));
  const unsigned dn_gy = static_cast<unsigned>((dn_max_y > 0 && cells > dn_max_y) ? dn_max_y : cells);
  if (dn2) {
    if (gum) swiglu_q8_2l_entries_kernel<<<sw_blocks, 256, 0, s>>>(sc.gate, sc.up, G->grp_start, &G->n_groups, d.ff, sc.hq, sc.hq2);
    if (down_type == T_Q8_0)
      exp_down_pre2_kernel<8, 2><<<dim3(static_cast<unsigned>((d.H + 31) / 32), dn_gy), 256, 0, s>>>(
          G->grp_ptr, G->grp_start, &G->n_groups, G->ent_dst, sc.hq, sc.hq2, L, dbuf);
    else if (down_type == T_MXFP4)
      exp_down_pre2_kernel<39, 2><<<dim3(static_cast<unsigned>((d.H + 31) / 32), dn_gy), 256, 0, s>>>(
          G->grp_ptr, G->grp_start, &G->n_groups, G->ent_dst, sc.hq, sc.hq2, L, dbuf);
    else if (down_type == T_NVFP4)
      exp_down_pre2_kernel<54, 2><<<dim3(static_cast<unsigned>((d.H + 31) / 32), dn_gy), 256, 0, s>>>(
          G->grp_ptr, G->grp_start, &G->n_groups, G->ent_dst, sc.hq, sc.hq2, L, dbuf);
    else if (down_type == T_IQ4_XS)
      exp_down_pre2_kernel<23, 2><<<dim3(static_cast<unsigned>((d.H + 31) / 32), dn_gy), 256, 0, s>>>(
          G->grp_ptr, G->grp_start, &G->n_groups, G->ent_dst, sc.hq, sc.hq2, L, dbuf);
    else if (down_type == T_Q4_K)
      exp_down_pre2_kernel<12, 2><<<dim3(static_cast<unsigned>((d.H + 31) / 32), dn_gy), 256, 0, s>>>(
          G->grp_ptr, G->grp_start, &G->n_groups, G->ent_dst, sc.hq, sc.hq2, L, dbuf);
    else if (down_type == T_Q5_K)
      exp_down_pre2_kernel<13, 2><<<dim3(static_cast<unsigned>((d.H + 31) / 32), dn_gy), 256, 0, s>>>(
          G->grp_ptr, G->grp_start, &G->n_groups, G->ent_dst, sc.hq, sc.hq2, L, dbuf);
    else
      exp_down_pre2_kernel<20, 2><<<dim3(static_cast<unsigned>((d.H + 31) / 32), dn_gy), 256, 0, s>>>(
          G->grp_ptr, G->grp_start, &G->n_groups, G->ent_dst, sc.hq, sc.hq2, L, dbuf);
  } else if (dnq && dn_fitq_ok) {
    if (gum)
      fitq_k::fitq_hc3_swiglu_entries_kernel<<<static_cast<unsigned>(cells), 256, 0, s>>>(
          sc.gate, sc.up, G->grp_start, &G->n_groups, d.ff, reinterpret_cast<fitq_k::FitqAct128*>(sc.hq));
    switch (down_type) {
#define XFQD(T)                                                                                                      \
  case T:                                                                                                            \
    fitq_k::launch_fitq_hc3_exp_down<T>(dn_gy, dev, cc, rows, s, G->grp_ptr, G->grp_start, &G->n_groups, G->ent_dst, \
                                        reinterpret_cast<const fitq_k::FitqAct128*>(sc.hq), L.down_off, L.d_row,     \
                                        L.n_ff, L.n_embd, dbuf);                                                     \
    break;
      XFQD(T_FITQ_T2) XFQD(T_FITQ_T2P5) XFQD(T_FITQ_T3) XFQD(T_FITQ_T3P5) XFQD(T_FITQ_T4) XFQD(T_FITQ_T5)
#undef XFQD
      default: break;
    }
  } else if (dnq) {
    if (gum) swiglu_q8_1_entries_kernel<<<sw_blocks, 256, 0, s>>>(sc.gate, sc.up, G->grp_start, &G->n_groups, d.ff, sc.hq);
    if (down_type == T_IQ4_NL)
      exp_down_pre_kernel<20><<<dim3(static_cast<unsigned>((d.H + 31) / 32), dn_gy), 256, 0, s>>>(
          G->grp_ptr, G->grp_start, &G->n_groups, G->ent_dst, sc.hq, L, dbuf);
    else if (down_type == T_Q8_0)
      exp_down_pre_kernel<8><<<dim3(static_cast<unsigned>((d.H + 31) / 32), dn_gy), 256, 0, s>>>(
          G->grp_ptr, G->grp_start, &G->n_groups, G->ent_dst, sc.hq, L, dbuf);
    else if (down_type == T_MXFP4)
      exp_down_pre_kernel<39><<<dim3(static_cast<unsigned>((d.H + 31) / 32), dn_gy), 256, 0, s>>>(
          G->grp_ptr, G->grp_start, &G->n_groups, G->ent_dst, sc.hq, L, dbuf);
    else if (down_type == T_NVFP4)
      exp_down_pre_kernel<54><<<dim3(static_cast<unsigned>((d.H + 31) / 32), dn_gy), 256, 0, s>>>(
          G->grp_ptr, G->grp_start, &G->n_groups, G->ent_dst, sc.hq, L, dbuf);
    else if (down_type == T_IQ4_XS)
      exp_down_pre_kernel<23><<<dim3(static_cast<unsigned>((d.H + 31) / 32), dn_gy), 256, 0, s>>>(
          G->grp_ptr, G->grp_start, &G->n_groups, G->ent_dst, sc.hq, L, dbuf);
    else if (down_type == T_Q4_K)
      exp_down_pre_kernel<12><<<dim3(static_cast<unsigned>((d.H + 31) / 32), dn_gy), 256, 0, s>>>(
          G->grp_ptr, G->grp_start, &G->n_groups, G->ent_dst, sc.hq, L, dbuf);
    else if (down_type == T_Q5_K)
      exp_down_pre_kernel<13><<<dim3(static_cast<unsigned>((d.H + 31) / 32), dn_gy), 256, 0, s>>>(
          G->grp_ptr, G->grp_start, &G->n_groups, G->ent_dst, sc.hq, L, dbuf);
    else if (d.ff == 640)
      exp_down_v2_kernel<<<dim3(static_cast<unsigned>(d.H / D2_RPB), dn_gy), 256, 0, s>>>(
          G->grp_ptr, G->grp_start, &G->n_groups, G->ent_dst, sc.hq, L, dbuf);
    else
      exp_down_pre_kernel<42><<<dim3(static_cast<unsigned>((d.H + 15) / 16), dn_gy), 256, 0, s>>>(
          G->grp_ptr, G->grp_start, &G->n_groups, G->ent_dst, sc.hq, L, dbuf);
  } else {
    swiglu_cells_kernel<<<sw_blocks, 256, 0, s>>>(sc.gate, sc.up, G->grp_start, &G->n_groups, G->ent_dst, d.ff, hbuf);
    dense::launch_expert_down2(down_type, hdr, cell_ptr, slab, down_row, hbuf, d, dbuf, cells, s);
  }
}
}  // namespace vx::kern::hc3
