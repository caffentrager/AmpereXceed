#pragma once
// Dense-track routed-expert kernels v2: drop-in replacements for baseline expert_gate_up_kernel /
// expert_down_kernel (same arguments: one cell = (row, rank) with its blob [gate | up | down] at cell_ptr[cell]), fp32
// activations and exact weights as the dense GEMV v2 (kern/dense_gemv.cuh): each weight is the bit pattern
// src/quant/dequant.cpp gives, sums are fp32 in a fixed order that depends only on (format, K) - batch invariant.
// Gate / up formats: IQ3_XXS, IQ2_S, IQ3_S (grid codes; the GSQ-RCO IQ3_S and UD-IQ4_XS files) and the wide formats of
// dense_gemv.cuh (IQ4_XS, Q4_K, Q5_K, Q6_K, Q8_0); down: IQ4_NL, Q8_0, Q2_0 (format 42).
// Grid decode follows ggml dequantize_row_iq3_xxs / iq2_s / iq3_s (MIT (c) 2023-2026 The ggml authors) as S1's
// kern/deq.cuh writes it; the tables are S1's device copies (d_iq3xxs_grid, d_iq2s_grid, d_iq3s_grid, d_ksigns_iq2xs).
// Blob rows and steps are 4-byte aligned for every format of the files (checked by expert2_supported), so the 2-byte
// misalignment of a lane's bytes is a lane constant (Off) like the dense Q6_K / Q8_0 decoders.
// cell_ptr[cell] == 0 marks a cell the CPU lane computes during hybrid offload: every kernel here
// skips it (no read, no write; the assembly writes its output), as S1's expert kernels do.
#include <atomic>
#include "kern/dense_gemv.cuh"
#include "kern/fitq_expert_f32.cuh"
#include "kern/expert_lane_layout.h"
#include "quant/nl3.h"
#include "quant/nl4.h"

namespace vx::kern::dense {

// ---------------------------------------------------------------------------------------------------------------
// Expert gate + up for one cell (row, rank): h[j] = silu(gate_j . x) * (up_j . x), x = the cell's window row. A warp
// owns ffn row j of both slabs (RW = 2 rows of one step walk); 8 warps per block, grid (ff / 8, cells).
// NS > 0: the step count H / SC as a compile-time constant, so the step loop unrolls and every step's loads are issued
// ahead of the decode (v2 kept only one step's bytes in flight per warp, stalling on memory latency).
// Same step order and sums as NS = 0: bit-identical (one bit class).
template <int F, int NS = 0>
__global__ void __launch_bounds__(256) expert_gate_up2_kernel(const WindowHeader* hdr, const uint64_t* cell_ptr, int64_t slab_bytes,
                                                             const float* x, Dims d, float* hbuf) {
  using D = Dec<F>;
  const int cell = blockIdx.y, r = cell / d.n_used;
  if (r >= hdr->n_rows || cell_ptr[cell] == 0) return;  // cell_ptr 0 = a cell the CPU lane computes (S3): skipped
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
  const int j = blockIdx.x * 8 + warp;
  const bool valid = j < d.ff;
  const int jc = valid ? j : d.ff - 1;
  const typename D::Lane L = D::lane_init(lane);
  const int64_t row_bytes = slab_bytes / d.ff;
  const uint8_t* base = reinterpret_cast<const uint8_t*>(cell_ptr[cell]);
  const uint8_t* wr[2] = {base + jc * row_bytes, base + slab_bytes + jc * row_bytes};
  const float* xr = x + static_cast<int64_t>(r) * d.H;
  float acc[2] = {0.f, 0.f};
  const int nsteps = NS > 0 ? NS : d.H / D::SC;
#pragma unroll
  for (int st = 0; st < nsteps; ++st) {
    typename D::Raw raw[2];
#pragma unroll
    for (int i = 0; i < 2; ++i) D::load(wr[i] + st * D::STEP_BYTES, L, raw[i]);
    typename D::Sc sc[2];
#pragma unroll
    for (int i = 0; i < 2; ++i) D::scales(raw[i], L, sc[i]);
#pragma unroll
    for (int g = 0; g < D::G; ++g) {
      const float4 xv = __ldg(reinterpret_cast<const float4*>(xr + st * D::SC + L.col[g]));
#pragma unroll
      for (int i = 0; i < 2; ++i) {
        float w[4];
        D::dec4(raw[i], sc[i], L, g, w);
        float v = acc[i];
        v = fmaf(w[0], xv.x, v);
        v = fmaf(w[1], xv.y, v);
        v = fmaf(w[2], xv.z, v);
        v = fmaf(w[3], xv.w, v);
        acc[i] = v;
      }
    }
  }
  const float g = group_sum<32>(acc[0]), u = group_sum<32>(acc[1]);
  if (valid && lane == 0) hbuf[static_cast<int64_t>(cell) * d.ff + j] = silu_f(g) * u;
}

// v3 for the grid formats: the grid table lives in shared memory, one copy per lane class so a warp's lookups hit
// distinct banks (entry e of copy c at e * COPIES + c; IQ3_XXS 32 copies x 1 KB, IQ3_S 16 x 2 KB, IQ2_S
// 4 x 8 KB = 32 KB each). Blocks are persistent (grid-stride over (cell, 8-row group) items) so a block fills its table
// once. Same lane map, arithmetic and summation order as expert_gate_up2 (bit-identical results).
template <int F> struct GridTab;
template <> struct GridTab<T_IQ3_XXS> { static constexpr int N = 256, COPIES = 32; using E = uint32_t; };
template <> struct GridTab<T_IQ3_S> { static constexpr int N = 512, COPIES = 16; using E = uint32_t; };
template <> struct GridTab<T_IQ2_S> { static constexpr int N = 1024, COPIES = 4; using E = uint64_t; };
template <int F> __device__ __forceinline__ const typename GridTab<F>::E* grid_src();
template <> __device__ __forceinline__ const uint32_t* grid_src<T_IQ3_XXS>() { return d_iq3xxs_grid; }
template <> __device__ __forceinline__ const uint32_t* grid_src<T_IQ3_S>() { return d_iq3s_grid; }
template <> __device__ __forceinline__ const uint64_t* grid_src<T_IQ2_S>() { return d_iq2s_grid; }
template <int F> inline constexpr int grid_smem_bytes() { return GridTab<F>::N * GridTab<F>::COPIES * static_cast<int>(sizeof(typename GridTab<F>::E)); }

template <int F>
__global__ void __launch_bounds__(256, 2) expert_gate_up3_kernel(const WindowHeader* hdr, const uint64_t* cell_ptr, int64_t slab_bytes,
                                                                const float* x, Dims d, float* hbuf) {
  using D = Dec<F>;
  using GT = GridTab<F>;
  extern __shared__ __align__(16) uint8_t gsm[];
  typename GT::E* tab = reinterpret_cast<typename GT::E*>(gsm);
  {
    const typename GT::E* src = grid_src<F>();
    for (int i = threadIdx.x; i < GT::N * GT::COPIES; i += blockDim.x) tab[i] = src[i / GT::COPIES];
  }
  __syncthreads();
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
  const GridShared<GT::COPIES, typename GT::E> lk{tab, lane % GT::COPIES};
  const typename D::Lane L = D::lane_init(lane);
  const int64_t row_bytes = slab_bytes / d.ff;
  const int groups = (d.ff + 7) / 8, cells = hdr->n_rows * d.n_used;
  const int nsteps = d.H / D::SC;
  for (int item = blockIdx.x; item < cells * groups; item += gridDim.x) {
    const int cell = item / groups, j = (item % groups) * 8 + warp;
    if (cell_ptr[cell] == 0) continue;  // a CPU-lane cell (S3); block-uniform (no barrier in this loop)
    const bool valid = j < d.ff;
    const int jc = valid ? j : d.ff - 1, r = cell / d.n_used;
    const uint8_t* base = reinterpret_cast<const uint8_t*>(cell_ptr[cell]);
    const uint8_t* wr[2] = {base + jc * row_bytes, base + slab_bytes + jc * row_bytes};
    const float* xr = x + static_cast<int64_t>(r) * d.H;
    float acc[2] = {0.f, 0.f};
    for (int st = 0; st < nsteps; ++st) {
      typename D::Raw raw[2];
#pragma unroll
      for (int i = 0; i < 2; ++i) D::load(wr[i] + st * D::STEP_BYTES, L, raw[i]);
      typename D::Sc sc[2];
#pragma unroll
      for (int i = 0; i < 2; ++i) D::scales(raw[i], L, sc[i], lk);
#pragma unroll
      for (int g = 0; g < D::G; ++g) {
        const float4 xv = __ldg(reinterpret_cast<const float4*>(xr + st * D::SC + L.col[g]));
#pragma unroll
        for (int i = 0; i < 2; ++i) {
          float w[4];
          D::dec4(raw[i], sc[i], L, g, w);
          float v = acc[i];
          v = fmaf(w[0], xv.x, v);
          v = fmaf(w[1], xv.y, v);
          v = fmaf(w[2], xv.z, v);
          v = fmaf(w[3], xv.w, v);
          acc[i] = v;
        }
      }
    }
    const float g = group_sum<32>(acc[0]), u = group_sum<32>(acc[1]);
    if (valid && lane == 0) hbuf[static_cast<int64_t>(cell) * d.ff + j] = silu_f(g) * u;
  }
}

// Expert down for one cell: out[cell] = down . h[cell] (third slab of the blob). LPR lanes per output row (the unit count
// of ff decides it), 8 warps per block, grid (ceil(H / rows per block), cells).
// NUL > 0: units per lane (ff / 32 / LPR) as a compile-time constant - the unit loop unrolls and all of a lane's units
// are loaded before the decode (v2 kept only one 18-byte unit in flight per lane, stalling on
// memory latency). Same unit order: bit-identical to NUL = 0.
template <int F, int LPR, int NUL = 0>
__global__ void __launch_bounds__(256) expert_down2_kernel(const WindowHeader* hdr, const uint64_t* cell_ptr, int64_t gu_slab_bytes,
                                                          int64_t down_row_bytes, const float* hbuf, Dims d, float* out) {
  using U = Unit<F>;
  constexpr int RPW = 32 / LPR;
  const int cell = blockIdx.y, r = cell / d.n_used;
  if (r >= hdr->n_rows || cell_ptr[cell] == 0) return;  // cell_ptr 0 = a cell the CPU lane computes (S3): skipped
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, li = lane % LPR;
  const int o = (blockIdx.x * 8 + warp) * RPW + lane / LPR;
  const bool valid = o < d.H;
  const int oc = valid ? o : d.H - 1;
  const uint8_t* row = reinterpret_cast<const uint8_t*>(cell_ptr[cell]) + 2 * gu_slab_bytes + oc * down_row_bytes;
  const float* hr = hbuf + static_cast<int64_t>(cell) * d.ff;
  float a = 0.f;
  const int nul = NUL > 0 ? NUL : (d.ff / U::UC - li + LPR - 1) / LPR;
#pragma unroll
  for (int k = 0; k < nul; ++k) {
    const int u = li + k * LPR;
    float w[U::UC];
    U::dec(row, u, w);
    const float4* xp = reinterpret_cast<const float4*>(hr + U::UC * u);
#pragma unroll
    for (int c4 = 0; c4 < U::UC / 4; ++c4) {
      const float4 xv = __ldg(xp + c4);
      a = fmaf(w[4 * c4], xv.x, a);
      a = fmaf(w[4 * c4 + 1], xv.y, a);
      a = fmaf(w[4 * c4 + 2], xv.z, a);
      a = fmaf(w[4 * c4 + 3], xv.w, a);
    }
  }
  a = group_sum<LPR>(a);
  if (valid && li == 0) out[static_cast<int64_t>(cell) * d.H + o] = a;
}

// (format, blob layout) served: gate / up K = n_embd a multiple of the step, rows 4-byte aligned; down units divide ff
inline bool expert2_gate_up_supported(int type, int H, int64_t slab_bytes, int ff) {
  if (ff <= 0 || H <= 0) return false;
  const int64_t rb = slab_bytes / ff;
  switch (type) {
    case T_F16: case T_BF16: case T_F32:
      return (H % 256 == 0 && rb % 16 == 0 && slab_bytes % 16 == 0) || (H % 8 == 0);
    case T_IQ2_XXS: case T_IQ2_XS: case T_IQ3_XXS: case T_IQ2_S: case T_IQ3_S:
    case T_IQ4_XS: case T_Q4_K: case T_Q5_K: case T_Q6_K:
    case T_Q2_K: case T_Q3_K: case T_Q8_K: case T_IQ1_S: case T_IQ1_M: case T_TQ1_0: case T_TQ2_0:
      return H % 256 == 0;
    case T_Q4_0: case T_Q4_1: case T_Q5_0: case T_Q5_1: case T_Q8_0: case T_Q8_1:
    case T_IQ4_NL: case T_MXFP4: case T_NVFP4: case T_NVFP3:
      return H % 32 == 0;
    case T_Q2_0: case T_GGML_NVFP4:
      return H % 64 == 0;
    case T_Q1_0:
      return H % 128 == 0;
    default: return false;
  }
}
inline bool expert2_down_supported(int type, int ff, int64_t down_row_bytes) {
  (void)down_row_bytes;
  if (ff <= 0) return false;
  switch (type) {
    case T_F16: case T_BF16: case T_F32: return ff % 8 == 0;
    case T_Q4_0: case T_Q4_1: case T_Q5_0: case T_Q5_1: case T_Q8_0: case T_Q8_1:
    case T_IQ4_NL: case T_MXFP4: case T_NVFP4: case T_NVFP3: return ff % 32 == 0;
    case T_Q2_0: case T_GGML_NVFP4: return ff % 64 == 0;
    case T_Q1_0: return ff % 128 == 0;
    case T_Q2_K: case T_Q3_K: case T_Q4_K: case T_Q5_K: case T_Q6_K: case T_Q8_K:
    case T_IQ2_XXS: case T_IQ2_XS: case T_IQ3_XXS: case T_IQ1_S: case T_IQ3_S: case T_IQ2_S:
    case T_IQ4_XS: case T_IQ1_M: case T_TQ1_0: case T_TQ2_0: return ff % 256 == 0;
    default: return false;
  }
}

// grid formats take v3 (shared table, persistent blocks: 2 per SM) when g_expert_v3 = 1 (bench switch). v3 gives the same
// bits as v2 but measured no faster at R = 1: v2 is the default
inline int g_expert_v3 = 0;
inline int device_sms() {  // queried per device at runtime
  static int sms[64] = {};
  int dev = 0;
  VX_CK(cudaGetDevice(&dev));
  const int slot = dev & 63;
  int n = sms[slot];
  if (n <= 0) {
    VX_CK(cudaDeviceGetAttribute(&n, cudaDevAttrMultiProcessorCount, dev));
    sms[slot] = n;
  }
  return n;
}
template <int F>
inline void launch_gu3(const exec::WindowHeader* hdr, const uint64_t* cell_ptr, int64_t slab, const float* x, const Dims& d, float* h,
                       int cells, cudaStream_t s) {
  static std::atomic<uint64_t> attr_mask{0};
  int dev = 0;
  if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) dev = 0;
  const uint64_t bit = uint64_t{1} << dev;
  if ((attr_mask.load(std::memory_order_acquire) & bit) == 0u) {
    VX_CK(cudaFuncSetAttribute(expert_gate_up3_kernel<F>, cudaFuncAttributeMaxDynamicSharedMemorySize, grid_smem_bytes<F>()));
    attr_mask.fetch_or(bit, std::memory_order_release);
  }
  const int items = cells * ((d.ff + 7) / 8);
  const int blocks = std::min(items, 2 * device_sms());
  expert_gate_up3_kernel<F><<<blocks, 256, grid_smem_bytes<F>(), s>>>(hdr, cell_ptr, slab, x, d, h);
}
// ---------------------------------------------------------------------------------------------------------------
// Expert down v4 (fp32 activations, exact weights, shared-memory staged tile structure).
// v2 saturated the L1/TEX pipe (every lane re-read h per 32-value unit, and each unit's 18 bytes came in
// per-lane 4-byte loads). v4: block = (cell, 32-row tile), warp w = 128-k group w of all 32 rows (ff 640: 5 warps).
//   stage   : the warp loads its 32 row pieces with coalesced 16-byte loads into shared memory,
//   lane    : (block q = (lane >> 2) & 3 of the group, row ra = (lane & 3) + 4 (lane >> 4)) for 4 row groups rg -
//             the 32 h values of block q are loaded once and serve 4 rows,
//   sums    : per block s = sum_j V_j h_j (V = the code value; IQ4_NL / Q8_0 / Q2_0 c - 1, exact via 2^23 + byte),
//             d * s, then the 4 blocks by shuffle and the 5 groups in a fixed order through shared memory.
// Not bit-identical to v2 (scale applied per block): its own bit class, graded by the reference check (mean teacher-forced
// KL <= 0.001 and 4-prompt greedy match). Provenance: VoltaXceed (MIT).
template <int F> struct DN4;
__device__ __forceinline__ uint32_t lds32(const uint8_t* p) {
  uint32_t v;
  asm volatile("ld.shared.u32 %0, [%1];" : "=r"(v) : "r"(static_cast<uint32_t>(__cvta_generic_to_shared(p))) : "memory");
  return v;
}
__device__ __forceinline__ void sts128(uint8_t* p, const uint4& v) {
  asm volatile("st.shared.v4.u32 [%0], {%1,%2,%3,%4};" ::"r"(static_cast<uint32_t>(__cvta_generic_to_shared(p))), "r"(v.x), "r"(v.y),
               "r"(v.z), "r"(v.w));
}
__device__ __forceinline__ uint4 ldg128cs(const uint8_t* p) {
  uint4 v;
  asm("ld.global.cs.nc.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));  // E1: + .nc
  return v;
}
__device__ __forceinline__ float h4c(const float4& v, int c) { return c == 0 ? v.x : c == 1 ? v.y : c == 2 ? v.z : v.w; }
template <> struct DN4<T_IQ4_NL> {  // q: block 4 g + q (18 B: fp16 d, 16 code bytes; byte j = values j (low), j + 16)
  static constexpr int GB = 72, PB = 72, AL = 8, RAW = 5, NC = (PB + 16 - AL + 15) / 16;
  static __device__ __forceinline__ void load(const uint8_t* grp, int q, uint32_t (&r)[RAW]) {
    const uint8_t* a = grp + 18 * q - 2 * (q & 1);
#pragma unroll
    for (int i = 0; i < RAW; ++i) r[i] = lds32(a + 4 * i);
  }
  static __device__ __forceinline__ float d(const uint32_t (&r)[RAW], int q) { return f16f(q & 1 ? r[0] >> 16 : r[0] & 0xffffu); }
  static __device__ __forceinline__ float dot(const uint32_t (&r)[RAW], int q, const float4 (&h)[8]) {
    const uint32_t sl = q & 1 ? 0x7654u : 0x5432u;
    const Iq4Table t = iq4_table();
    float s = 0.f;
#pragma unroll
    for (int m = 0; m < 4; ++m) {
      const uint32_t w = __byte_perm(r[m], r[m + 1], sl);
      const uint32_t a = iq4_look4(t, w), c = iq4_look4(t, w >> 16);
      const uint32_t lo = __byte_perm(a, c, 0x6420u), hi = __byte_perm(a, c, 0x7531u);  // values 4m.., 16 + 4m..
#pragma unroll
      for (int k = 0; k < 4; ++k) s = fmaf(u8f_minus<128>(lo, k), h4c(h[m], k), s);
#pragma unroll
      for (int k = 0; k < 4; ++k) s = fmaf(u8f_minus<128>(hi, k), h4c(h[4 + m], k), s);
    }
    return s;
  }
};
template <> struct DN4<T_Q8_0> {  // q: block 4 g + q (34 B: fp16 d, 32 x int8)
  static constexpr int GB = 136, PB = 136, AL = 8, RAW = 9, NC = (PB + 16 - AL + 15) / 16;
  static __device__ __forceinline__ void load(const uint8_t* grp, int q, uint32_t (&r)[RAW]) {
    const uint8_t* a = grp + 34 * q - 2 * (q & 1);
#pragma unroll
    for (int i = 0; i < RAW; ++i) r[i] = lds32(a + 4 * i);
  }
  static __device__ __forceinline__ float d(const uint32_t (&r)[RAW], int q) { return f16f(q & 1 ? r[0] >> 16 : r[0] & 0xffffu); }
  static __device__ __forceinline__ float dot(const uint32_t (&r)[RAW], int q, const float4 (&h)[8]) {
    const uint32_t sl = q & 1 ? 0x7654u : 0x5432u;
    float s = 0.f;
#pragma unroll
    for (int m = 0; m < 8; ++m) {
      const uint32_t v = __byte_perm(r[m], r[m + 1], sl) ^ 0x80808080u;
#pragma unroll
      for (int k = 0; k < 4; ++k) s = fmaf(u8f_minus<128>(v, k), h4c(h[m], k), s);
    }
    return s;
  }
};
template <> struct DN4<T_Q2_0> {  // q: block q >> 1 (18 B: fp16 d, 16 code bytes, 64 values), half q & 1 = 8 bytes
  // value j of a block = (code at bits 2 (j % 4) of byte j / 4) - 1, times d
  static constexpr int GB = 36, PB = 36, AL = 4, RAW = 4, NC = (PB + 16 - AL + 15) / 16;
  static __device__ __forceinline__ void load(const uint8_t* grp, int q, uint32_t (&r)[RAW]) {
#pragma unroll
    for (int i = 0; i < 3; ++i) r[i] = lds32(grp + 8 * q + 4 * i);
    r[3] = lds32(grp + (q < 2 ? 0 : 16));
  }
  static __device__ __forceinline__ float d(const uint32_t (&r)[RAW], int q) { return f16f(q < 2 ? r[3] & 0xffffu : r[3] >> 16); }
  static __device__ __forceinline__ float dot(const uint32_t (&r)[RAW], int q, const float4 (&h)[8]) {
    const uint32_t sl = q < 2 ? 0x5432u : 0x7654u;
    float s = 0.f;
#pragma unroll
    for (int m = 0; m < 2; ++m) {
      const uint32_t w = __byte_perm(r[m], r[m + 1], sl);  // bytes 4m .. 4m + 3 of the half: values 16 m + 4 b + (0..3)
#pragma unroll
      for (int sh = 0; sh < 4; ++sh) {
        const uint32_t c = (w >> (2 * sh)) & 0x03030303u;  // byte b = code of value 16 m + 4 b + sh
#pragma unroll
        for (int b = 0; b < 4; ++b) s = fmaf(u8f_minus<1>(c, b), h4c(h[4 * m + b], sh), s);
      }
    }
    return s;
  }
};
template <> struct DN4<T_Q4_0> {  // q: block 4 g + q (18 B: fp16 d, 16 nibble bytes)
  static constexpr int GB = 72, PB = 72, AL = 4, RAW = 5, NC = (PB + 16 - AL + 15) / 16;
  static __device__ __forceinline__ void load(const uint8_t* grp, int q, uint32_t (&r)[RAW]) {
    const uint8_t* a = grp + 18 * q - 2 * (q & 1);
#pragma unroll
    for (int i = 0; i < RAW; ++i) r[i] = lds32(a + 4 * i);
  }
  static __device__ __forceinline__ float d(const uint32_t (&r)[RAW], int q) { return f16f(q & 1 ? r[0] >> 16 : r[0] & 0xffffu); }
  static __device__ __forceinline__ float dot(const uint32_t (&r)[RAW], int q, const float4 (&h)[8]) {
    const uint32_t sl = q & 1 ? 0x7654u : 0x5432u;
    float s = 0.f;
#pragma unroll
    for (int m = 0; m < 4; ++m) {
      const uint32_t w = __byte_perm(r[m], r[m + 1], sl);
      const uint32_t lo = w & 0x0f0f0f0fu, hi = (w >> 4) & 0x0f0f0f0fu;
#pragma unroll
      for (int k = 0; k < 4; ++k) s = fmaf(u8f_minus<8>(lo, k), h4c(h[m], k), s);
#pragma unroll
      for (int k = 0; k < 4; ++k) s = fmaf(u8f_minus<8>(hi, k), h4c(h[4 + m], k), s);
    }
    return s;
  }
};
template <> struct DN4<T_Q4_1> {  // q: block 4 g + q (20 B: fp16 d, fp16 m, 16 nibble bytes)
  static constexpr int GB = 80, PB = 80, AL = 4, RAW = 5, NC = (PB + 16 - AL + 15) / 16;
  static __device__ __forceinline__ void load(const uint8_t* grp, int q, uint32_t (&r)[RAW]) {
    const uint8_t* a = grp + 20 * q;
#pragma unroll
    for (int i = 0; i < RAW; ++i) r[i] = lds32(a + 4 * i);
  }
  static __device__ __forceinline__ float d(const uint32_t (&r)[RAW], int) { return f16f(r[0] & 0xffffu); }
  static __device__ __forceinline__ float m(const uint32_t (&r)[RAW], int) { return f16f(r[0] >> 16); }
  static __device__ __forceinline__ float dot(const uint32_t (&r)[RAW], int, const float4 (&h)[8]) {
    float s = 0.f;
#pragma unroll
    for (int k0 = 0; k0 < 4; ++k0) {
      const uint32_t w = r[1 + k0];
      const uint32_t lo = w & 0x0f0f0f0fu, hi = (w >> 4) & 0x0f0f0f0fu;
#pragma unroll
      for (int k = 0; k < 4; ++k) s = fmaf(u8f(lo, k), h4c(h[k0], k), s);
#pragma unroll
      for (int k = 0; k < 4; ++k) s = fmaf(u8f(hi, k), h4c(h[4 + k0], k), s);
    }
    return s;
  }
};
template <> struct DN4<T_Q5_0> {  // q: block 4 g + q (22 B: fp16 d, u32 qh, 16 nibble bytes)
  static constexpr int GB = 88, PB = 88, AL = 4, RAW = 6, NC = (PB + 16 - AL + 15) / 16;
  static __device__ __forceinline__ void load(const uint8_t* grp, int q, uint32_t (&r)[RAW]) {
    const uint8_t* a = grp + 22 * q - 2 * (q & 1);
#pragma unroll
    for (int i = 0; i < RAW; ++i) r[i] = lds32(a + 4 * i);
  }
  static __device__ __forceinline__ float d(const uint32_t (&r)[RAW], int q) { return f16f(q & 1 ? r[0] >> 16 : r[0] & 0xffffu); }
  static __device__ __forceinline__ float dot(const uint32_t (&r)[RAW], int q, const float4 (&h)[8]) {
    const uint32_t sl = q & 1 ? 0x7654u : 0x5432u;
    const uint32_t qh = __byte_perm(r[0], r[1], sl);
    float s = 0.f;
#pragma unroll
    for (int m = 0; m < 4; ++m) {
      const uint32_t w = __byte_perm(r[1 + m], r[2 + m], sl);
      const uint32_t lo = (w & 0x0f0f0f0fu) | q5_hb4(qh >> (4 * m));
      const uint32_t hi = ((w >> 4) & 0x0f0f0f0fu) | q5_hb4(qh >> (16 + 4 * m));
#pragma unroll
      for (int k = 0; k < 4; ++k) s = fmaf(u8f_minus<16>(lo, k), h4c(h[m], k), s);
#pragma unroll
      for (int k = 0; k < 4; ++k) s = fmaf(u8f_minus<16>(hi, k), h4c(h[4 + m], k), s);
    }
    return s;
  }
};
template <> struct DN4<T_Q5_1> {  // q: block 4 g + q (24 B: fp16 d, fp16 m, u32 qh, 16 nibble bytes)
  static constexpr int GB = 96, PB = 96, AL = 4, RAW = 6, NC = (PB + 16 - AL + 15) / 16;
  static __device__ __forceinline__ void load(const uint8_t* grp, int q, uint32_t (&r)[RAW]) {
    const uint8_t* a = grp + 24 * q;
#pragma unroll
    for (int i = 0; i < RAW; ++i) r[i] = lds32(a + 4 * i);
  }
  static __device__ __forceinline__ float d(const uint32_t (&r)[RAW], int) { return f16f(r[0] & 0xffffu); }
  static __device__ __forceinline__ float m(const uint32_t (&r)[RAW], int) { return f16f(r[0] >> 16); }
  static __device__ __forceinline__ float dot(const uint32_t (&r)[RAW], int, const float4 (&h)[8]) {
    const uint32_t qh = r[1];
    float s = 0.f;
#pragma unroll
    for (int k0 = 0; k0 < 4; ++k0) {
      const uint32_t w = r[2 + k0];
      const uint32_t lo = (w & 0x0f0f0f0fu) | q5_hb4(qh >> (4 * k0));
      const uint32_t hi = ((w >> 4) & 0x0f0f0f0fu) | q5_hb4(qh >> (16 + 4 * k0));
#pragma unroll
      for (int k = 0; k < 4; ++k) s = fmaf(u8f(lo, k), h4c(h[k0], k), s);
#pragma unroll
      for (int k = 0; k < 4; ++k) s = fmaf(u8f(hi, k), h4c(h[4 + k0], k), s);
    }
    return s;
  }
};
template <> struct DN4<T_Q8_1> {  // q: block 4 g + q (36 B: fp16 d, fp16 s, 32 x int8)
  static constexpr int GB = 144, PB = 144, AL = 4, RAW = 9, NC = (PB + 16 - AL + 15) / 16;
  static __device__ __forceinline__ void load(const uint8_t* grp, int q, uint32_t (&r)[RAW]) {
    const uint8_t* a = grp + 36 * q;
#pragma unroll
    for (int i = 0; i < RAW; ++i) r[i] = lds32(a + 4 * i);
  }
  static __device__ __forceinline__ float d(const uint32_t (&r)[RAW], int) { return f16f(r[0] & 0xffffu); }
  static __device__ __forceinline__ float dot(const uint32_t (&r)[RAW], int, const float4 (&h)[8]) {
    float s = 0.f;
#pragma unroll
    for (int m = 0; m < 8; ++m) {
      const uint32_t v = r[1 + m] ^ 0x80808080u;
#pragma unroll
      for (int k = 0; k < 4; ++k) s = fmaf(u8f_minus<128>(v, k), h4c(h[m], k), s);
    }
    return s;
  }
};
template <> struct DN4<T_BF16> {  // 128 BF16 values = 256 B; q in 0..3 = 32 values = 64 B = 16 u32
  static constexpr int GB = 256, PB = 256, AL = 4, RAW = 16, NC = (PB + 16 - AL + 15) / 16;
  static __device__ __forceinline__ void load(const uint8_t* grp, int q, uint32_t (&r)[RAW]) {
    const uint8_t* a = grp + 64 * q;
#pragma unroll
    for (int i = 0; i < RAW; ++i) r[i] = lds32(a + 4 * i);
  }
  static __device__ __forceinline__ float d(const uint32_t (&)[RAW], int) { return 1.0f; }
  static __device__ __forceinline__ float dot(const uint32_t (&r)[RAW], int, const float4 (&h)[8]) {
    float s = 0.f;
#pragma unroll
    for (int m = 0; m < 8; ++m) {
      const uint32_t w0 = r[2 * m], w1 = r[2 * m + 1];
      s = fmaf(__uint_as_float(w0 << 16), h[m].x, s);
      s = fmaf(__uint_as_float(w0 & 0xffff0000u), h[m].y, s);
      s = fmaf(__uint_as_float(w1 << 16), h[m].z, s);
      s = fmaf(__uint_as_float(w1 & 0xffff0000u), h[m].w, s);
    }
    return s;
  }
};
template <> struct DN4<T_F16> {  // 128 F16 values = 256 B; q in 0..3 = 32 values = 64 B = 16 u32
  static constexpr int GB = 256, PB = 256, AL = 4, RAW = 16, NC = (PB + 16 - AL + 15) / 16;
  static __device__ __forceinline__ void load(const uint8_t* grp, int q, uint32_t (&r)[RAW]) {
    const uint8_t* a = grp + 64 * q;
#pragma unroll
    for (int i = 0; i < RAW; ++i) r[i] = lds32(a + 4 * i);
  }
  static __device__ __forceinline__ float d(const uint32_t (&)[RAW], int) { return 1.0f; }
  static __device__ __forceinline__ float dot(const uint32_t (&r)[RAW], int, const float4 (&h)[8]) {
    float s = 0.f;
#pragma unroll
    for (int m = 0; m < 8; ++m) {
      const float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&r[2 * m]));
      const float2 f1 = __half22float2(*reinterpret_cast<const __half2*>(&r[2 * m + 1]));
      s = fmaf(f0.x, h[m].x, s);
      s = fmaf(f0.y, h[m].y, s);
      s = fmaf(f1.x, h[m].z, s);
      s = fmaf(f1.y, h[m].w, s);
    }
    return s;
  }
};
template <> struct DN4<T_MXFP4> {  // 4 blocks x 17 B = 68 B (1B UE8M0 + 16B E2M1 nibbles per 32 vals)
  static constexpr int GB = 68, PB = 68, AL = 4, RAW = 5, NC = (PB + 16 - AL + 15) / 16;
  static __device__ __forceinline__ void load(const uint8_t* grp, int q, uint32_t (&r)[RAW]) {
    // grp is 4-byte aligned; block q starts at byte 17*q -> aligned base is 16*q with byte shift q
    const uint8_t* a = grp + 16 * q;
#pragma unroll
    for (int i = 0; i < RAW; ++i) r[i] = lds32(a + 4 * i);
  }
  static __device__ __forceinline__ float d(const uint32_t (&r)[RAW], int q) {
    return quant::nvfp::ue8m0_to_f32_half(static_cast<uint8_t>((r[0] >> (8 * q)) & 0xffu));
  }
  static __device__ __forceinline__ float dot(const uint32_t (&r)[RAW], int q, const float4 (&h)[8]) {
    const Iq4Table t = nvfp4_table();
    const uint32_t sh = static_cast<uint32_t>(q + 1) * 8u;
    float s = 0.f;
#pragma unroll
    for (int m = 0; m < 4; ++m) {
      const uint32_t w = (q == 3) ? r[1 + m] : __funnelshift_r(r[m], r[m + 1], sh);
      const uint32_t a = iq4_look4(t, w), c = iq4_look4(t, w >> 16);
      const uint32_t lo = __byte_perm(a, c, 0x6420u), hi = __byte_perm(a, c, 0x7531u);
#pragma unroll
      for (int k = 0; k < 4; ++k) s = fmaf(u8f_minus<128>(lo, k), h4c(h[m], k), s);
#pragma unroll
      for (int k = 0; k < 4; ++k) s = fmaf(u8f_minus<128>(hi, k), h4c(h[4 + m], k), s);
    }
    return s;
  }
};
__device__ __forceinline__ float swiglu_hc3(float g, float u) {
  return __fmul_rn(g / (1.0f + __expf(-g)), u);
}
template <int F, bool FUSE_GU = false>
__global__ void __launch_bounds__(160) expert_down4_kernel(const WindowHeader* hdr, const uint64_t* cell_ptr, int64_t gu_slab_bytes,
                                                          int64_t down_row_bytes, const float* hbuf, Dims d, float* out,
                                                          const float* __restrict__ gate = nullptr,
                                                          const float* __restrict__ up = nullptr,
                                                          const int32_t* __restrict__ cell_ent = nullptr) {
  using D = DN4<F>;
  constexpr int NP = 32, SLOT = D::NC * 16, NCH = NP * D::NC, NLD = (NCH + 31) / 32;
  extern __shared__ __align__(16) uint8_t dn4_smem[];
  const int cell = blockIdx.y, r = cell / d.n_used;
  if (r >= hdr->n_rows || cell_ptr[cell] == 0) return;  // cell_ptr 0 = a CPU-lane cell (S3): skipped
  const int lane = threadIdx.x & 31, g = threadIdx.x >> 5, nw = blockDim.x >> 5;
  const int r0 = blockIdx.x * NP;
  const uint8_t* mat = reinterpret_cast<const uint8_t*>(cell_ptr[cell]) + 2 * gu_slab_bytes;
  uint8_t* stg = dn4_smem + g * NP * SLOT;
  float* part = reinterpret_cast<float*>(dn4_smem + nw * NP * SLOT);  // [warp][row]
  auto piece = [&](int p) { return mat + static_cast<int64_t>(r0 + p) * down_row_bytes + g * D::GB; };
  {  // stage: chunk i = (piece i / NC, 16-byte chunk i % NC) of the aligned cover of the piece
    uint4 v[NLD];
#pragma unroll
    for (int m = 0; m < NLD; ++m) {
      const int i = lane + 32 * m;
      if (NCH % 32 == 0 || i < NCH) {
        const int pc = i / D::NC, c = i - pc * D::NC;
        const uintptr_t a = reinterpret_cast<uintptr_t>(piece(pc));
        const uintptr_t al = a & ~uintptr_t(15);
        if (al + static_cast<uintptr_t>(16 * c) < a + static_cast<uintptr_t>(D::GB))
          v[m] = ldg128cs(reinterpret_cast<const uint8_t*>(al + static_cast<uintptr_t>(16 * c)));
        else
          v[m] = make_uint4(0u, 0u, 0u, 0u);
      }
    }
#pragma unroll
    for (int m = 0; m < NLD; ++m) {
      const int i = lane + 32 * m;
      if (NCH % 32 == 0 || i < NCH) {
        const int pc = i / D::NC, c = i - pc * D::NC;
        sts128(stg + pc * SLOT + 16 * c, v[m]);
      }
    }
  }
  const int q = (lane >> 2) & 3, ra = (lane & 3) + 4 * (lane >> 4);
  float4 hv[8];  // the 32 h values of block q of group g (for every row group)
  if constexpr (FUSE_GU) {
    const int e = cell_ent[cell];
    const int64_t base4 = (static_cast<int64_t>(e) * d.ff + 128 * g) >> 2;
    const int idx4 = 8 * q + ra;
    const float4 g4 = __ldg(reinterpret_cast<const float4*>(gate) + base4 + idx4);
    const float4 u4 = __ldg(reinterpret_cast<const float4*>(up) + base4 + idx4);
    const float4 mh = make_float4(swiglu_hc3(g4.x, u4.x), swiglu_hc3(g4.y, u4.y), swiglu_hc3(g4.z, u4.z), swiglu_hc3(g4.w, u4.w));
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      const int sl = (i & 3) | (q << 2) | ((i & 4) << 2);
      hv[i] = make_float4(__shfl_sync(0xffffffffu, mh.x, sl), __shfl_sync(0xffffffffu, mh.y, sl),
                          __shfl_sync(0xffffffffu, mh.z, sl), __shfl_sync(0xffffffffu, mh.w, sl));
    }
  } else {
    const float4* hp = reinterpret_cast<const float4*>(hbuf + static_cast<int64_t>(cell) * d.ff + 128 * g + 32 * q);
#pragma unroll
    for (int i = 0; i < 8; ++i) hv[i] = __ldg(hp + i);
  }
  float hsum = 0.f;
  if constexpr (F == T_Q4_1 || F == T_Q5_1) {
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      hsum += hv[i].x;
      hsum += hv[i].y;
      hsum += hv[i].z;
      hsum += hv[i].w;
    }
  }
  __syncwarp();
  float acc[4];
#pragma unroll
  for (int rg = 0; rg < 4; ++rg) {
    const int p = 8 * rg + ra;
    const uint8_t* sp = stg + p * SLOT + static_cast<int>(reinterpret_cast<uintptr_t>(piece(p)) & 15);
    uint32_t raw[D::RAW];
    D::load(sp, q, raw);
    acc[rg] = __fmul_rn(D::d(raw, q), D::dot(raw, q, hv));
    if constexpr (F == T_Q4_1 || F == T_Q5_1) acc[rg] = fmaf(D::m(raw, q), hsum, acc[rg]);
  }
#pragma unroll
  for (int rg = 0; rg < 4; ++rg) {
    acc[rg] += __shfl_xor_sync(0xffffffffu, acc[rg], 4);  // q 0+1, 2+3
    acc[rg] += __shfl_xor_sync(0xffffffffu, acc[rg], 8);  // (0+1) + (2+3)
  }
  if (q == 0) {
#pragma unroll
    for (int rg = 0; rg < 4; ++rg) part[g * NP + 8 * rg + ra] = acc[rg];
  }
  __syncthreads();
  if (threadIdx.x < NP) {
    float v = part[threadIdx.x];
    for (int w2 = 1; w2 < nw; ++w2) v += part[w2 * NP + threadIdx.x];
    out[static_cast<int64_t>(cell) * d.H + r0 + threadIdx.x] = v;
  }
}
// Coalesced SMEM-staged FP32 down v4 for 256-value superblock formats (IQ4_XS 136B, Q4_K 144B, Q5_K 176B):
// Eliminates v2's uncoalesced scalar loads and per-row h re-reads (2 warps share each staged 256-k superblock,
// 4 rows reused per lane's 32 h registers, 0 spill, batch-invariant exact-grade FP32).
template <int F, bool FUSE_GU = false>
__global__ void __launch_bounds__(160) expert_down4_k256_kernel(
    const WindowHeader* hdr, const uint64_t* cell_ptr, int64_t gu_slab_bytes, int64_t down_row_bytes,
    const float* hbuf, Dims d, float* out,
    const float* __restrict__ gate = nullptr, const float* __restrict__ up = nullptr,
    const int32_t* __restrict__ cell_ent = nullptr) {
  static_assert(F == T_IQ4_XS || F == T_Q4_K || F == T_Q5_K, "expert_down4_k256_kernel supports IQ4_XS, Q4_K, Q5_K");
  constexpr int SB = (F == T_IQ4_XS) ? 136 : (F == T_Q4_K ? 144 : 176);
  constexpr int NP = 32, NC = (F == T_Q5_K) ? 12 : 10, SLOT = NC * 16;  // 160B (IQ4_XS/Q4_K) or 192B (Q5_K: 12+176=188B)
  constexpr int HALF_NCH = 16 * NC, NLD = HALF_NCH / 32;  // 5 or 6 coalesced uint4 loads/lane
  extern __shared__ __align__(16) uint8_t dn4k_smem[];
  const int cell = blockIdx.y, r = cell / d.n_used;
  if (r >= hdr->n_rows || cell_ptr[cell] == 0) return;
  const int lane = threadIdx.x & 31, g = threadIdx.x >> 5, nw = blockDim.x >> 5;
  const int sb = g >> 1, half_sb = g & 1, nsb = nw >> 1;
  const int r0 = blockIdx.x * NP;
  const uint8_t* mat = reinterpret_cast<const uint8_t*>(cell_ptr[cell]) + 2 * gu_slab_bytes;
  uint8_t* stg = dn4k_smem + sb * NP * SLOT;
  float* part = reinterpret_cast<float*>(dn4k_smem + nsb * NP * SLOT);
  auto piece = [&](int p) { return mat + static_cast<int64_t>(r0 + p) * down_row_bytes + sb * SB; };
  {
    uint4 v[NLD];
#pragma unroll
    for (int m = 0; m < NLD; ++m) {
      const int i = lane + 32 * m;
      const int loc_p = i / NC, c = i - loc_p * NC;
      const int pc = 16 * half_sb + loc_p;
      const uintptr_t a = reinterpret_cast<uintptr_t>(piece(pc));
      const uintptr_t al = a & ~uintptr_t(15);
      if (al + static_cast<uintptr_t>(16 * c) < a + static_cast<uintptr_t>(SB))
        v[m] = ldg128cs(reinterpret_cast<const uint8_t*>(al + static_cast<uintptr_t>(16 * c)));
      else
        v[m] = make_uint4(0u, 0u, 0u, 0u);
    }
#pragma unroll
    for (int m = 0; m < NLD; ++m) {
      const int i = lane + 32 * m;
      const int loc_p = i / NC, c = i - loc_p * NC;
      const int pc = 16 * half_sb + loc_p;
      sts128(stg + pc * SLOT + 16 * c, v[m]);
    }
  }
  const int q = (lane >> 2) & 3, ra = (lane & 3) + 4 * (lane >> 4);
  const int ib = 4 * half_sb + q;  // 0..7 sub-block inside 256-elem superblock sb
  float4 hv[8];
  if constexpr (FUSE_GU) {
    const int e = cell_ent[cell];
    const int64_t base4 = (static_cast<int64_t>(e) * d.ff + 128 * g) >> 2;
    const int idx4 = 8 * q + ra;
    const float4 g4 = __ldg(reinterpret_cast<const float4*>(gate) + base4 + idx4);
    const float4 u4 = __ldg(reinterpret_cast<const float4*>(up) + base4 + idx4);
    const float4 mh = make_float4(swiglu_hc3(g4.x, u4.x), swiglu_hc3(g4.y, u4.y), swiglu_hc3(g4.z, u4.z), swiglu_hc3(g4.w, u4.w));
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      const int sl = (i & 3) | (q << 2) | ((i & 4) << 2);
      hv[i] = make_float4(__shfl_sync(0xffffffffu, mh.x, sl), __shfl_sync(0xffffffffu, mh.y, sl),
                          __shfl_sync(0xffffffffu, mh.z, sl), __shfl_sync(0xffffffffu, mh.w, sl));
    }
  } else {
    const float4* hp = reinterpret_cast<const float4*>(hbuf + static_cast<int64_t>(cell) * d.ff + 128 * g + 32 * q);
#pragma unroll
    for (int i = 0; i < 8; ++i) hv[i] = __ldg(hp + i);
  }
  float hsum = 0.f;
  if constexpr (F == T_Q4_K || F == T_Q5_K) {
#pragma unroll
    for (int i = 0; i < 8; ++i) hsum += hv[i].x + hv[i].y + hv[i].z + hv[i].w;
  }
  __syncthreads();  // publishes both halves of each 256-elem superblock staged by warps (2*sb, 2*sb+1)
  float acc[4];
#pragma unroll
  for (int rg = 0; rg < 4; ++rg) {
    const int p = 8 * rg + ra;
    const uint8_t* sp = stg + p * SLOT + static_cast<int>(reinterpret_cast<uintptr_t>(piece(p)) & 15);
    if constexpr (F == T_IQ4_XS) {
      const uint32_t h0 = lds32(sp + 0);
      const uint32_t h1 = lds32(sp + 4);
      const int ls = static_cast<int>(((h1 >> (4 * ib)) & 0xfu) | (((h0 >> (16 + 2 * ib)) & 3u) << 4)) - 32;
      const float dl = __fmul_rn(f16f(h0 & 0xffffu), static_cast<float>(ls));
      const Iq4Table tb = iq4_table();
      const uint8_t* qs = sp + 8 + 16 * ib;
      float s = 0.f;
#pragma unroll
      for (int m = 0; m < 4; ++m) {
        const uint32_t w = lds32(qs + 4 * m);
        const uint32_t a = iq4_look4(tb, w), c = iq4_look4(tb, w >> 16);
        const uint32_t lo = __byte_perm(a, c, 0x6420u), hi = __byte_perm(a, c, 0x7531u);
#pragma unroll
        for (int k = 0; k < 4; ++k) s = fmaf(u8f_minus<128>(lo, k), h4c(hv[m], k), s);
#pragma unroll
        for (int k = 0; k < 4; ++k) s = fmaf(u8f_minus<128>(hi, k), h4c(hv[4 + m], k), s);
      }
      acc[rg] = __fmul_rn(dl, s);
    } else {  // T_Q4_K (144B: d, dmin, scales[12], qs[128]) or T_Q5_K (176B: d, dmin, scales[12], qh[32], qs[128])
      const uint32_t dd = lds32(sp + 0);
      const uint32_t s0 = lds32(sp + 4), s1 = lds32(sp + 8), s2 = lds32(sp + 12);
      uint32_t sc, mv;
      if (ib < 4) {
        sc = (s0 >> (8 * ib)) & 63u;
        mv = (s1 >> (8 * ib)) & 63u;
      } else {
        const int j = ib - 4;
        sc = ((s2 >> (8 * j)) & 15u) | (((s0 >> (8 * j + 6)) & 3u) << 4);
        mv = ((s2 >> (8 * j + 4)) & 15u) | (((s1 >> (8 * j + 6)) & 3u) << 4);
      }
      const float dl = __fmul_rn(f16f(dd & 0xffffu), static_cast<float>(sc));
      const float dm = __fmul_rn(f16f(dd >> 16), static_cast<float>(mv));
      const uint8_t* qs = sp + ((F == T_Q5_K) ? 48 : 16) + 32 * (ib >> 1);
      const uint32_t nsh = static_cast<uint32_t>(ib & 1) * 4u;
      float s = 0.f;
#pragma unroll
      for (int m = 0; m < 8; ++m) {
        uint32_t w = (lds32(qs + 4 * m) >> nsh) & 0x0f0f0f0fu;
        if constexpr (F == T_Q5_K) w |= (((lds32(sp + 16 + 4 * m) >> ib) & 0x01010101u) << 4);
#pragma unroll
        for (int k = 0; k < 4; ++k) s = fmaf(u8f(w, k), h4c(hv[m], k), s);
      }
      acc[rg] = fmaf(-dm, hsum, __fmul_rn(dl, s));
    }
  }
#pragma unroll
  for (int rg = 0; rg < 4; ++rg) {
    acc[rg] += __shfl_xor_sync(0xffffffffu, acc[rg], 4);
    acc[rg] += __shfl_xor_sync(0xffffffffu, acc[rg], 8);
  }
  if (q == 0) {
#pragma unroll
    for (int rg = 0; rg < 4; ++rg) part[g * NP + 8 * rg + ra] = acc[rg];
  }
  __syncthreads();
  if (threadIdx.x < NP) {
    float v = part[threadIdx.x];
    for (int w2 = 1; w2 < nw; ++w2) v += part[w2 * NP + threadIdx.x];
    out[static_cast<int64_t>(cell) * d.H + r0 + threadIdx.x] = v;
  }
}
bool expert4_down_supported(int type, int H, int ff, int64_t down_row_bytes) {
  if (H <= 0 || ff <= 0 || H % 32 || ff % 128 || ff / 128 > 5 || down_row_bytes % 4) return false;  // one warp per 128-k group, <= 160 threads
  if (type == T_IQ4_XS || type == T_Q4_K || type == T_Q5_K) return (ff % 256) == 0;
  return type == T_IQ4_NL || type == T_Q8_0 || type == T_Q2_0 || type == T_MXFP4 ||
         type == T_Q4_0 || type == T_Q4_1 || type == T_Q5_0 || type == T_Q5_1 || type == T_Q8_1 ||
         type == T_BF16 || type == T_F16;
}
template <int F>
inline int down4_smem(int nw) { return nw * 32 * DN4<F>::NC * 16 + nw * 32 * 4; }
inline int down4_k256_smem(int nw, int type) { return (nw / 2) * 32 * ((type == T_Q5_K) ? 12 : 10) * 16 + nw * 32 * 4; }
int g_expert_down4 = 1;  // 1 (default, reference-checked exact) = launch_expert_down2 runs v4; 0 = v2
void launch_expert_down4(int type, const exec::WindowHeader* hdr, const uint64_t* cell_ptr, int64_t gu_slab, int64_t down_row,
                                const float* h, const Dims& d, float* out, int cells, cudaStream_t s) {
  const int nw = d.ff / 128;
  const dim3 grid(static_cast<unsigned>(d.H / 32), static_cast<unsigned>(cells));
  if (type == T_IQ4_XS) {
    expert_down4_k256_kernel<T_IQ4_XS><<<grid, 32 * nw, down4_k256_smem(nw, type), s>>>(hdr, cell_ptr, gu_slab, down_row, h, d, out);
    return;
  }
  if (type == T_Q4_K) {
    expert_down4_k256_kernel<T_Q4_K><<<grid, 32 * nw, down4_k256_smem(nw, type), s>>>(hdr, cell_ptr, gu_slab, down_row, h, d, out);
    return;
  }
  if (type == T_Q5_K) {
    expert_down4_k256_kernel<T_Q5_K><<<grid, 32 * nw, down4_k256_smem(nw, type), s>>>(hdr, cell_ptr, gu_slab, down_row, h, d, out);
    return;
  }
  switch (type) {
#define X(T) case T: expert_down4_kernel<T><<<grid, 32 * nw, down4_smem<T>(nw), s>>>(hdr, cell_ptr, gu_slab, down_row, h, d, out); break;
    X(T_IQ4_NL) X(T_Q8_0) X(T_Q2_0) X(T_MXFP4) X(T_Q4_0) X(T_Q4_1) X(T_Q5_0) X(T_Q5_1) X(T_Q8_1) X(T_BF16) X(T_F16)
#undef X
    default: vx::fail("launch_expert_down4: no v4 down kernel for ggml type {}", type);
  }
}
void launch_expert_down4_fused(int type, const exec::WindowHeader* hdr, const uint64_t* cell_ptr, int64_t gu_slab,
                                      int64_t down_row, const float* gate, const float* up, const int32_t* cell_ent,
                                      const Dims& d, float* out, int cells, cudaStream_t s) {
  const int nw = d.ff / 128;
  const dim3 grid(static_cast<unsigned>(d.H / 32), static_cast<unsigned>(cells));
  if (type == T_IQ4_XS) {
    expert_down4_k256_kernel<T_IQ4_XS, true><<<grid, 32 * nw, down4_k256_smem(nw, type), s>>>(hdr, cell_ptr, gu_slab, down_row, nullptr, d, out, gate, up, cell_ent);
    return;
  }
  if (type == T_Q4_K) {
    expert_down4_k256_kernel<T_Q4_K, true><<<grid, 32 * nw, down4_k256_smem(nw, type), s>>>(hdr, cell_ptr, gu_slab, down_row, nullptr, d, out, gate, up, cell_ent);
    return;
  }
  if (type == T_Q5_K) {
    expert_down4_k256_kernel<T_Q5_K, true><<<grid, 32 * nw, down4_k256_smem(nw, type), s>>>(hdr, cell_ptr, gu_slab, down_row, nullptr, d, out, gate, up, cell_ent);
    return;
  }
  switch (type) {
#define X(T) case T: expert_down4_kernel<T, true><<<grid, 32 * nw, down4_smem<T>(nw), s>>>(hdr, cell_ptr, gu_slab, down_row, nullptr, d, out, gate, up, cell_ent); break;
    X(T_IQ4_NL) X(T_Q8_0) X(T_Q2_0) X(T_MXFP4) X(T_Q4_0) X(T_Q4_1) X(T_Q5_0) X(T_Q5_1) X(T_Q8_1) X(T_BF16) X(T_F16)
#undef X
    default: vx::fail("launch_expert_down4_fused: no v4 down kernel for ggml type {}", type);
  }
}

// ---------------------------------------------------------------------------------------------------------------
// Expert gate/up v4 (fp32 activations, exact weights; shared-memory staged tile structure). Block = (cell, 16 ffn rows);
// unit = one 256-value super-block of the 32 pieces (gate rows j0..j0+15, up rows j0..j0+15), staged with coalesced
// 16-byte loads; warp w takes super-blocks w, w + 5 (H 2560: 10) and prefetches the second into registers.
// Lane (q = (lane >> 2) & 3: values 64 q .. 64 q + 63 of the super-block = sub-blocks 2 q, 2 q + 1; ra = (lane & 3) +
// 4 (lane >> 4)): pieces ra, 8 + ra (gate) and 16 + ra, 24 + ra (up) - the lane's 64 x values serve 4 rows.
// Grid values with their sign as exact integers: byte 128 +- g = (g + 128) - (2 g & sign mask) per 4 bytes, then
// 2^23 + byte; the sub-block scale multiplies the sub-block sum once. Formulas: ggml dequantize_row_iq3_xxs / iq2_s /
// iq3_s / iq4_xs (MIT (c) 2023-2026 The ggml authors). Own bit class (graded by the reference check).
// 4 bytes at a 2-byte aligned shared address
__device__ __forceinline__ uint32_t ldsu(const uint8_t* p) {
  const uintptr_t a = reinterpret_cast<uintptr_t>(p);
  const uint8_t* b = reinterpret_cast<const uint8_t*>(a & ~uintptr_t(3));
  const uint32_t sh = static_cast<uint32_t>(a & 3u) * 8u;
  const uint32_t lo = lds32(b);
  const uint32_t hi = sh ? lds32(b + 4) : 0u;
  return __funnelshift_r(lo, hi, sh);
}
// 1 byte at an arbitrary shared address via aligned 32-bit shared load
__device__ __forceinline__ uint32_t ldsu8(const uint8_t* p) {
  const uintptr_t a = reinterpret_cast<uintptr_t>(p);
  const uint8_t* b = reinterpret_cast<const uint8_t*>(a & ~uintptr_t(3));
  return (lds32(b) >> (static_cast<uint32_t>(a & 3u) * 8u)) & 0xffu;
}
// N consecutive words at a 2-byte aligned shared address (N + 1 aligned loads)
template <int N>
__device__ __forceinline__ void ldsu_n(const uint8_t* p, uint32_t (&o)[N]) {
  const uintptr_t a = reinterpret_cast<uintptr_t>(p);
  const uint8_t* b = reinterpret_cast<const uint8_t*>(a & ~uintptr_t(3));
  const uint32_t sh = static_cast<uint32_t>(a & 3) * 8;
  uint32_t w[N + 1];
#pragma unroll
  for (int i = 0; i <= N; ++i) w[i] = lds32(b + 4 * i);
#pragma unroll
  for (int i = 0; i < N; ++i) o[i] = __funnelshift_r(w[i], w[i + 1], sh);
}
// bytes 0xff where bit k of the 4-bit value s4 is set
__device__ __forceinline__ uint32_t sign_mask4(uint32_t s4) { return ((s4 * 0x00204081u) & 0x01010101u) * 0xffu; }
// 4 grid bytes g (each <= 62) with signs from the 4-bit s4: bytes 128 + (s ? -g : g)
__device__ __forceinline__ uint32_t signed_bytes(uint32_t g, uint32_t s4) { return (g + 0x80808080u) - ((g + g) & sign_mask4(s4)); }
// sum over 4 signed grid values (bytes of v, bias 128) times x
__device__ __forceinline__ float dot4b(uint32_t v, const float4& x, float s) {
  s = fmaf(u8f_minus<128>(v, 0), x.x, s);
  s = fmaf(u8f_minus<128>(v, 1), x.y, s);
  s = fmaf(u8f_minus<128>(v, 2), x.z, s);
  return fmaf(u8f_minus<128>(v, 3), x.w, s);
}
template <int F> struct GU4;
// sub(p, q, i, x): sub-block 2 q + i of the super-block at p (shared), scale included; x = its 32 x values. Two
// partial sums (first / second grid entry of each 8-value group) for two FFMA chains.
template <> struct GU4<T_IQ3_XXS> {  // 98 B: d, qs[64], aux u32 x 8 (scale nibble 28..31, 4 x 7-bit sign indices)
  static constexpr int SB = 98, AL = 2, NC = (SB + 16 - AL + 15) / 16;
  static __device__ __forceinline__ float sub(const uint8_t* p, int q, int i, const float4 (&x)[8]) {
    const float d = f16f(ldsu(p) & 0xffffu);
    uint32_t qs[2];
    ldsu_n<2>(p + 2 + 16 * q + 8 * i, qs);
    const uint32_t aux = ldsu(p + 66 + 8 * q + 4 * i);
    float s0 = 0.f, s1 = 0.f;
#pragma unroll
    for (int l = 0; l < 4; ++l) {
      const uint32_t sg = ksign((aux >> (7 * l)) & 127u);
      const uint32_t qw = qs[l >> 1];
      const uint32_t g1 = __ldg(&d_iq3xxs_grid[(qw >> (16 * (l & 1))) & 0xffu]);
      const uint32_t g2 = __ldg(&d_iq3xxs_grid[(qw >> (16 * (l & 1) + 8)) & 0xffu]);
      s0 = dot4b(signed_bytes(g1, sg & 15u), x[2 * l], s0);
      s1 = dot4b(signed_bytes(g2, sg >> 4), x[2 * l + 1], s1);
    }
    const float db = __fmul_rn(__fmul_rn(d, 0.5f + static_cast<float>(aux >> 28)), 0.5f);
    return db * (s0 + s1);
  }
};
template <> struct GU4<T_IQ2_S> {  // 82 B: d, qs[32], signs[32], qh[8], scales[8] (nibble per 16 values)
  static constexpr int SB = 82, AL = 2, NC = (SB + 16 - AL + 15) / 16;
  static __device__ __forceinline__ float sub(const uint8_t* p, int q, int i, const float4 (&x)[8]) {
    const float d = f16f(ldsu(p) & 0xffffu);
    const int ib = 2 * q + i;
    const uint32_t qs = ldsu(p + 2 + 4 * ib), sg = ldsu(p + 34 + 4 * ib);
    const uint32_t qhb = ldsu8(p + 66 + ib);
    const uint32_t scb = ldsu8(p + 74 + ib);
    float r = 0.f;
#pragma unroll
    for (int hh = 0; hh < 2; ++hh) {  // l = 2 hh, 2 hh + 1: one scale per 16 values
      float s0 = 0.f, s1 = 0.f;
#pragma unroll
      for (int ll = 0; ll < 2; ++ll) {
        const int l = 2 * hh + ll;
        const uint32_t idx = ((qs >> (8 * l)) & 0xffu) | ((qhb << (8 - 2 * l)) & 0x300u);
        const uint2 g = __ldg(reinterpret_cast<const uint2*>(&d_iq2s_grid[idx]));
        const uint32_t sb = (sg >> (8 * l)) & 0xffu;
        s0 = dot4b(signed_bytes(g.x, sb & 15u), x[2 * l], s0);
        s1 = dot4b(signed_bytes(g.y, sb >> 4), x[2 * l + 1], s1);
      }
      const float dl = __fmul_rn(__fmul_rn(d, 0.5f + static_cast<float>((scb >> (4 * hh)) & 15u)), 0.25f);
      r = fmaf(dl, s0 + s1, r);
    }
    return r;
  }
};
template <> struct GU4<T_IQ3_S> {  // 110 B: d, qs[64], qh[8], signs[32], scales[4] (nibble per 32 values)
  static constexpr int SB = 110, AL = 2, NC = (SB + 16 - AL + 15) / 16;
  static __device__ __forceinline__ float sub(const uint8_t* p, int q, int i, const float4 (&x)[8]) {
    const float d = f16f(ldsu(p) & 0xffffu);
    const int ib = 2 * q + i;
    uint32_t qs[2];
    ldsu_n<2>(p + 2 + 8 * ib, qs);
    const uint32_t sg = ldsu(p + 74 + 4 * ib);
    const uint32_t qhb = (ldsu(p + 66 + (ib & ~1)) >> (8 * (ib & 1))) & 0xffu;
    const uint32_t nib = (ldsu(p + 106 + (q & ~1)) >> (8 * (q & 1) + 4 * i)) & 15u;
    float s0 = 0.f, s1 = 0.f;
#pragma unroll
    for (int l = 0; l < 4; ++l) {
      const uint32_t qw = qs[l >> 1];
      const uint32_t b1 = (qw >> (16 * (l & 1))) & 0xffu, b2 = (qw >> (16 * (l & 1) + 8)) & 0xffu;
      const uint32_t g1 = __ldg(&d_iq3s_grid[b1 | ((qhb << (8 - 2 * l)) & 256u)]);
      const uint32_t g2 = __ldg(&d_iq3s_grid[b2 | ((qhb << (7 - 2 * l)) & 256u)]);
      const uint32_t sb = (sg >> (8 * l)) & 0xffu;
      s0 = dot4b(signed_bytes(g1, sb & 15u), x[2 * l], s0);
      s1 = dot4b(signed_bytes(g2, sb >> 4), x[2 * l + 1], s1);
    }
    return __fmul_rn(d, static_cast<float>(1 + 2 * static_cast<int>(nib))) * (s0 + s1);
  }
};
inline constexpr int kGu4Warps = 10;  // one warp per 256-value super-block (H 2560)
template <int F, bool L4 = false>
__global__ void __launch_bounds__(32 * kGu4Warps) expert_gate_up4_kernel(const WindowHeader* hdr, const uint64_t* cell_ptr, int64_t slab_bytes,
                                                                        const float* x, Dims d, float* hbuf) {
  using D = GU4<F>;
  constexpr int NP = 32, SLOT = D::NC * 16, NCH = NP * D::NC, NLD = (NCH + 31) / 32;
  extern __shared__ __align__(16) uint8_t gu4_smem[];
  const int cell = blockIdx.y, r = cell / d.n_used;
  if (r >= hdr->n_rows || cell_ptr[cell] == 0) return;  // cell_ptr 0 = a CPU-lane cell (S3): skipped
  const int lane = threadIdx.x & 31, w = threadIdx.x >> 5, nw = blockDim.x >> 5;
  uint8_t* stg = gu4_smem + w * NP * SLOT;
  float* part = reinterpret_cast<float*>(gu4_smem + nw * NP * SLOT);  // [warp][piece]
  const int j0 = blockIdx.x * 16;
  const int64_t row_bytes = slab_bytes / d.ff;
  const uint8_t* base = reinterpret_cast<const uint8_t*>(cell_ptr[cell]);
  const int sb = w;  // super-block of this warp (nw = H / 256)
  // piece p: p < 16 gate row j0 + p, else up row j0 + p - 16 (rows past ff clamp to the last)
  auto piece = [&](int p) {
    const int jr = min(j0 + (p & 15), d.ff - 1);
    return base + (p >= 16 ? slab_bytes : 0) + static_cast<int64_t>(jr) * row_bytes + static_cast<int64_t>(sb) * D::SB;
  };
  if constexpr (L4) {
    const int p = lane;
    const int jr = min(j0 + (p & 15), d.ff - 1);
    const uint8_t* gb = base + (p >= 16 ? slab_bytes : 0) + static_cast<int64_t>(jr >> 2) * lane::group_bytes(F);
    const int i = jr & 3, h = sb & 1;
    const int j = (sb >> 1) == 0 ? 0 : (sb >> 1) == 1 ? 3 : (sb >> 1) == 2 ? 1 : (sb >> 1) == 3 ? 4 : 2;
    const int cb = sb * D::SB;
    uint8_t* dst = stg + p * SLOT;
#pragma unroll
    for (int u = 0; u < 8; ++u)
      lane::for_item_pieces(F, i, (h << 3) | u, j, [&](int co, int lo, int n) { lane::copy_bytes(dst + (co - cb), gb + lo, n); });
  } else {
    uint4 v[NLD];
#pragma unroll
    for (int m = 0; m < NLD; ++m) {
      const int i = lane + 32 * m;
      if (NCH % 32 == 0 || i < NCH) {
        const int pc = i / D::NC, c = i - pc * D::NC;
        const uintptr_t a = reinterpret_cast<uintptr_t>(piece(pc));
        const uintptr_t al = a & ~uintptr_t(15);
        if (al + static_cast<uintptr_t>(16 * c) < a + static_cast<uintptr_t>(D::SB))
          v[m] = ldg128cs(reinterpret_cast<const uint8_t*>(al + static_cast<uintptr_t>(16 * c)));
        else
          v[m] = make_uint4(0u, 0u, 0u, 0u);
      }
    }
#pragma unroll
    for (int m = 0; m < NLD; ++m) {
      const int i = lane + 32 * m;
      if (NCH % 32 == 0 || i < NCH) {
        const int pc = i / D::NC, c = i - pc * D::NC;
        sts128(stg + pc * SLOT + 16 * c, v[m]);
      }
    }
  }
  const int q = (lane >> 2) & 3, ra = (lane & 3) + 4 * (lane >> 4);
  const float* xr = x + static_cast<int64_t>(r) * d.H + 256 * sb + 64 * q;
  __syncwarp();
  float acc[4] = {0.f, 0.f, 0.f, 0.f};  // pieces ra, 8 + ra (gate), 16 + ra, 24 + ra (up)
#pragma unroll
  for (int i = 0; i < 2; ++i) {
    float4 xv[8];
#pragma unroll
    for (int k = 0; k < 8; ++k) xv[k] = __ldg(reinterpret_cast<const float4*>(xr + 32 * i) + k);
#pragma unroll
    for (int k = 0; k < 4; ++k) {
      const int pp = 8 * k + ra;
      const uint8_t* sp = stg + pp * SLOT + (L4 ? 0 : static_cast<int>(reinterpret_cast<uintptr_t>(piece(pp)) & 15));
      acc[k] += D::sub(sp, q, i, xv);
    }
  }
#pragma unroll
  for (int k = 0; k < 4; ++k) {
    acc[k] += __shfl_xor_sync(0xffffffffu, acc[k], 4);
    acc[k] += __shfl_xor_sync(0xffffffffu, acc[k], 8);
  }
  if (q == 0) {
#pragma unroll
    for (int k = 0; k < 4; ++k) part[w * NP + 8 * k + ra] = acc[k];
  }
  __syncthreads();
  if (threadIdx.x < 16 && j0 + threadIdx.x < d.ff) {
    float g = part[threadIdx.x], u = part[16 + threadIdx.x];
    for (int w2 = 1; w2 < nw; ++w2) g += part[w2 * NP + threadIdx.x], u += part[w2 * NP + 16 + threadIdx.x];
    hbuf[static_cast<int64_t>(cell) * d.ff + j0 + threadIdx.x] = silu_f(g) * u;
  }
}
template <int F>
inline int gu4_smem(int nw) { return nw * 32 * GU4<F>::NC * 16 + nw * 32 * 4; }
bool expert4_gate_up_supported(int type, int H, int64_t slab_bytes, int ff) {
  if (H % 256 || H / 256 > kGu4Warps || slab_bytes % ff || (slab_bytes / ff) % 4) return false;  // one warp per super-block
  return type == T_IQ3_XXS || type == T_IQ2_S || type == T_IQ3_S;  // IQ4_XS: v2 is at 62-80 % of the floor already
}
int g_expert_gu4 = 1;  // 1 (default, reference-checked exact) = launch_expert_gate_up2 runs v4 for its formats; 0 = v2
void launch_expert_gate_up4(int type, const exec::WindowHeader* hdr, const uint64_t* cell_ptr, int64_t slab, const float* x,
                                   const Dims& d, float* h, int cells, cudaStream_t s) {
  const dim3 grid(static_cast<unsigned>((d.ff + 15) / 16), static_cast<unsigned>(cells));
  const int nw = d.H / 256;
  const bool l4 = lane::is_lane(type);
  const int bt = lane::base(type);
  switch (bt) {
#define X(T) \
  case T: \
    if (l4) expert_gate_up4_kernel<T, true><<<grid, 32 * nw, gu4_smem<T>(nw), s>>>(hdr, cell_ptr, slab, x, d, h); \
    else expert_gate_up4_kernel<T, false><<<grid, 32 * nw, gu4_smem<T>(nw), s>>>(hdr, cell_ptr, slab, x, d, h); \
    break;
    X(T_IQ3_XXS) X(T_IQ2_S) X(T_IQ3_S)
#undef X
    default: vx::fail("launch_expert_gate_up4: no v4 gate/up kernel for ggml type {}", type);
  }
}

inline int g_expert_unroll = 1;  // research switch: 0 = the v2 loops (runtime trip counts), for A/B
// step counts unrolled at compile time for the model's n_embd 2560 (5 steps of 512, 10 of 256); other widths run the loop
template <int F>
inline void launch_gu2(dim3 grid, const exec::WindowHeader* hdr, const uint64_t* cell_ptr, int64_t slab, const float* x, const Dims& d,
                       float* h, cudaStream_t s) {
  if (g_expert_unroll && d.H == 5 * Dec<F>::SC) expert_gate_up2_kernel<F, 5><<<grid, 256, 0, s>>>(hdr, cell_ptr, slab, x, d, h);
  else if (g_expert_unroll && d.H == 10 * Dec<F>::SC) expert_gate_up2_kernel<F, 10><<<grid, 256, 0, s>>>(hdr, cell_ptr, slab, x, d, h);
  else expert_gate_up2_kernel<F><<<grid, 256, 0, s>>>(hdr, cell_ptr, slab, x, d, h);
}
// units per lane unrolled at compile time for ff 640 (20 units of 32, 4 lanes per row -> 5)
template <int F, int L>
inline void launch_dn2(dim3 grid, int nul, const exec::WindowHeader* hdr, const uint64_t* cell_ptr, int64_t gu_slab, int64_t down_row,
                       const float* h, const Dims& d, float* out, cudaStream_t s) {
  if constexpr (Fmt<F>::BE < 256) {
    if (g_expert_unroll && nul == 5) {
      expert_down2_kernel<F, L, 5><<<grid, 256, 0, s>>>(hdr, cell_ptr, gu_slab, down_row, h, d, out);
      return;
    }
  }
  expert_down2_kernel<F, L><<<grid, 256, 0, s>>>(hdr, cell_ptr, gu_slab, down_row, h, d, out);
}

template <int F>
inline void launch_dn2_f(const exec::WindowHeader* hdr, const uint64_t* cell_ptr, int64_t gu_slab, int64_t down_row,
                         const float* h, const Dims& d, float* out, int cells, cudaStream_t s) {
  const int units = d.ff / Unit<F>::UC;
  int lpr = 1;
  for (int l : {32, 16, 8, 4, 2})
    if (units % l == 0) { lpr = l; break; }
  const int rows_per_block = 8 * (32 / lpr);
  const dim3 grid(static_cast<unsigned>((d.H + rows_per_block - 1) / rows_per_block), static_cast<unsigned>(cells));
  const int nul = units / lpr;
  switch (lpr) {
    case 32: launch_dn2<F, 32>(grid, nul, hdr, cell_ptr, gu_slab, down_row, h, d, out, s); break;
    case 16: launch_dn2<F, 16>(grid, nul, hdr, cell_ptr, gu_slab, down_row, h, d, out, s); break;
    case 8:  launch_dn2<F, 8>(grid, nul, hdr, cell_ptr, gu_slab, down_row, h, d, out, s); break;
    case 4:  launch_dn2<F, 4>(grid, nul, hdr, cell_ptr, gu_slab, down_row, h, d, out, s); break;
    case 2:  launch_dn2<F, 2>(grid, nul, hdr, cell_ptr, gu_slab, down_row, h, d, out, s); break;
    default: launch_dn2<F, 1>(grid, nul, hdr, cell_ptr, gu_slab, down_row, h, d, out, s); break;
  }
}

template <int F>
__global__ void __launch_bounds__(256) expert_gate_up_unit_kernel(const WindowHeader* hdr, const uint64_t* cell_ptr, int64_t slab_bytes,
                                                                  const float* x, Dims d, float* hbuf) {
  using U = Unit<F>;
  const int cell = blockIdx.y, r = cell / d.n_used;
  if (r >= hdr->n_rows || cell_ptr[cell] == 0) return;
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
  const int j = blockIdx.x * 8 + warp;
  const bool valid = j < d.ff;
  const int jc = valid ? j : d.ff - 1;
  const int64_t row_bytes = slab_bytes / d.ff;
  const uint8_t* base = reinterpret_cast<const uint8_t*>(cell_ptr[cell]);
  const uint8_t* wr[2] = {base + jc * row_bytes, base + slab_bytes + jc * row_bytes};
  const float* xr = x + static_cast<int64_t>(r) * d.H;
  float acc[2] = {0.f, 0.f};
  const int nu = d.H / U::UC;
  for (int u = lane; u < nu; u += 32) {
    float wg[U::UC], wu[U::UC];
    U::dec(wr[0], u, wg);
    U::dec(wr[1], u, wu);
    const float4* xp = reinterpret_cast<const float4*>(xr + U::UC * u);
#pragma unroll
    for (int c4 = 0; c4 < U::UC / 4; ++c4) {
      const float4 xv = __ldg(xp + c4);
      float g0 = acc[0], u0 = acc[1];
      g0 = fmaf(wg[4 * c4 + 0], xv.x, g0);
      g0 = fmaf(wg[4 * c4 + 1], xv.y, g0);
      g0 = fmaf(wg[4 * c4 + 2], xv.z, g0);
      g0 = fmaf(wg[4 * c4 + 3], xv.w, g0);
      u0 = fmaf(wu[4 * c4 + 0], xv.x, u0);
      u0 = fmaf(wu[4 * c4 + 1], xv.y, u0);
      u0 = fmaf(wu[4 * c4 + 2], xv.z, u0);
      u0 = fmaf(wu[4 * c4 + 3], xv.w, u0);
      acc[0] = g0;
      acc[1] = u0;
    }
  }
  const float g = group_sum<32>(acc[0]), u = group_sum<32>(acc[1]);
  if (valid && lane == 0) hbuf[static_cast<int64_t>(cell) * d.ff + j] = silu_f(g) * u;
}

inline int fmt_min_elems(int type) {
  switch (type) {
    case T_F16: case T_BF16: case T_F32: return 8;
    case T_Q4_0: case T_Q4_1: case T_Q5_0: case T_Q5_1: case T_Q8_0: case T_Q8_1:
    case T_IQ4_NL: case T_MXFP4: case T_NVFP4: case T_NVFP3: return 32;
    case T_Q2_0: case T_GGML_NVFP4: return 64;
    case T_Q1_0: return 128;
    case T_FITQ_T2: case T_FITQ_T2P5: case T_FITQ_T3: case T_FITQ_T3P5: case T_FITQ_T4: case T_FITQ_T5: return 128;
    case T_Q2_K: case T_Q3_K: case T_Q4_K: case T_Q5_K: case T_Q6_K: case T_Q8_K:
    case T_IQ2_XXS: case T_IQ2_XS: case T_IQ3_XXS: case T_IQ1_S: case T_IQ3_S: case T_IQ2_S:
    case T_IQ4_XS: case T_IQ1_M: case T_TQ1_0: case T_TQ2_0: return 256;
    default: return 0;
  }
}

// Universal fp32 exact-decode gate/up kernel for NL3_32 / NL3_16 / NL3_8 (types 51 / 52 / 53):
// serves exact & reproducible modes, early layers, and any GPU architecture (sm_61 Pascal through sm_120 Blackwell).
template <int TYPE>
__global__ __launch_bounds__(256) void expert_gate_up2_nl3_kernel(const exec::WindowHeader* hdr, const uint64_t* cell_ptr, int64_t slab_bytes,
                                                                  const float* x, Dims d, float* hbuf) {
  const int cell = blockIdx.y, r = cell / d.n_used;
  if (r >= hdr->n_rows || cell_ptr[cell] == 0) return;
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
  const int j = blockIdx.x * 8 + warp;
  const bool valid = j < d.ff;
  const int jc = valid ? j : d.ff - 1;
  const uint8_t* base = reinterpret_cast<const uint8_t*>(cell_ptr[cell]);
  const uint8_t* wr[2] = {base, base + slab_bytes};
  const float* xr = x + static_cast<int64_t>(r) * d.H;
  float acc[2] = {0.f, 0.f};
  const int nitems = d.H / 32;
  for (int k = lane; k < nitems; k += 32) {
    float wg[32], wu[32];
    if constexpr (TYPE >= 56) {
      vx::quant::nl4::deq32(TYPE, wr[0], jc, k, wg);
      vx::quant::nl4::deq32(TYPE, wr[1], jc, k, wu);
    } else {
      vx::quant::nl3::deq32(TYPE, wr[0], jc, k, wg);
      vx::quant::nl3::deq32(TYPE, wr[1], jc, k, wu);
    }
    const float* xk = xr + 32 * k;
#pragma unroll
    for (int v = 0; v < 32; v += 4) {
      const float4 xv = __ldg(reinterpret_cast<const float4*>(xk + v));
      acc[0] = fmaf(wg[v + 0], xv.x, acc[0]);
      acc[0] = fmaf(wg[v + 1], xv.y, acc[0]);
      acc[0] = fmaf(wg[v + 2], xv.z, acc[0]);
      acc[0] = fmaf(wg[v + 3], xv.w, acc[0]);
      acc[1] = fmaf(wu[v + 0], xv.x, acc[1]);
      acc[1] = fmaf(wu[v + 1], xv.y, acc[1]);
      acc[1] = fmaf(wu[v + 2], xv.z, acc[1]);
      acc[1] = fmaf(wu[v + 3], xv.w, acc[1]);
    }
  }
  const float g = group_sum<32>(acc[0]), u = group_sum<32>(acc[1]);
  if (valid && lane == 0) hbuf[static_cast<int64_t>(cell) * d.ff + j] = silu_f(g) * u;
}
// is_nl3_type declared in kern/dense_expert.cuh
bool expert_gate_up2_accepts(int type) {
  if (is_nl3_type(type)) return true;
  type = lane::base(type);
  return deq32_rt_supported(type);
}
void launch_expert_gate_up2(int type, const exec::WindowHeader* hdr, const uint64_t* cell_ptr, int64_t slab, const float* x,
                                   const Dims& d, float* h, int cells, cudaStream_t s, const lane::CanonBuf* canon) {
  if (is_nl3_type(type)) {
    if (d.H != 2560 || d.ff <= 0 || (d.ff & 3) != 0)
      vx::fail("launch_expert_gate_up2: NL3/NL4 type {} requires H == 2560 and ff % 4 == 0 (got H {}, ff {})", type, d.H, d.ff);
    static const bool nl3_trace_on = [] {
      const char* tr = std::getenv("VX_NL3_TRACE");
      return tr && *tr && std::atoi(tr) != 0;
    }();
    static bool nl3_fb_warned = false;
    if (nl3_trace_on && !nl3_fb_warned) {
      nl3_fb_warned = true;
      std::fprintf(stderr, "expert_gate_up2: using universal fp32 exact-decode NL3 fallback (type %d, H %d, ff %d)\n", type, d.H, d.ff);
    }
    const dim3 grid(static_cast<unsigned>((d.ff + 7) / 8), static_cast<unsigned>(cells));
    if (type == 51) expert_gate_up2_nl3_kernel<51><<<grid, 256, 0, s>>>(hdr, cell_ptr, slab, x, d, h);
    else if (type == 52) expert_gate_up2_nl3_kernel<52><<<grid, 256, 0, s>>>(hdr, cell_ptr, slab, x, d, h);
    else if (type == 53) expert_gate_up2_nl3_kernel<53><<<grid, 256, 0, s>>>(hdr, cell_ptr, slab, x, d, h);
    else if (type == 56) expert_gate_up2_nl3_kernel<56><<<grid, 256, 0, s>>>(hdr, cell_ptr, slab, x, d, h);
    else expert_gate_up2_nl3_kernel<57><<<grid, 256, 0, s>>>(hdr, cell_ptr, slab, x, d, h);
    return;
  }
  if (quant::fitq::is_fitq(type) && d.H > 0 && (d.H % 128) == 0 && d.ff > 0 && (slab % d.ff) == 0) {
    const dim3 grid(static_cast<unsigned>((d.ff + 7) / 8), static_cast<unsigned>(cells));
    switch (type) {
#define XFQ(T) case T: fitq_k::fitq_expert_gate_up2_kernel<T><<<grid, 256, 0, s>>>(hdr, cell_ptr, slab, x, d, h); return;
      XFQ(T_FITQ_T2) XFQ(T_FITQ_T2P5) XFQ(T_FITQ_T3) XFQ(T_FITQ_T3P5) XFQ(T_FITQ_T4) XFQ(T_FITQ_T5)
#undef XFQ
      default: break;
    }
  }
  if (g_expert_gu4 && expert4_gate_up_supported(lane::base(type), d.H, slab, d.ff))
    return launch_expert_gate_up4(type, hdr, cell_ptr, slab, x, d, h, cells, s);
  // Convert a lane-layout tensor (L4 layout-marked type) back to GGUF rows in lane scratch for row-based decoders
  if (lane::is_lane(type)) {
    if (d.H != 2560 || d.ff <= 0 || (d.ff & 3) != 0)
      vx::fail("launch_expert_gate_up2: L4 lane type {} requires H == 2560 and ff % 4 == 0 (got H {}, ff {})", type, d.H, d.ff);
    cell_ptr = lane::canon_cells(type, cell_ptr, cells, slab, s, canon);
    type = lane::base(type);
  }
  if (g_expert_v3 && d.H == 2560 && d.ff > 0) {
    if (type == T_IQ3_XXS) return launch_gu3<T_IQ3_XXS>(hdr, cell_ptr, slab, x, d, h, cells, s);
    if (type == T_IQ3_S) return launch_gu3<T_IQ3_S>(hdr, cell_ptr, slab, x, d, h, cells, s);
    if (type == T_IQ2_S) return launch_gu3<T_IQ2_S>(hdr, cell_ptr, slab, x, d, h, cells, s);
  }
  const dim3 grid(static_cast<unsigned>((d.ff + 7) / 8), static_cast<unsigned>(cells));
  const int64_t gu_rb = d.ff > 0 ? slab / d.ff : 0;
  switch (type) {
#define X16(T) \
  case T: \
    if (d.H >= Dec<T>::SC && (d.H % Dec<T>::SC) == 0 && d.ff > 0 && (slab % 16) == 0 && (gu_rb % 16) == 0) { \
      launch_gu2<T>(grid, hdr, cell_ptr, slab, x, d, h, s); \
      return; \
    } \
    break;
#define X4(T) \
  case T: \
    if (d.H >= Dec<T>::SC && (d.H % Dec<T>::SC) == 0 && d.ff > 0 && (slab % 4) == 0 && (gu_rb % 4) == 0) { \
      launch_gu2<T>(grid, hdr, cell_ptr, slab, x, d, h, s); \
      return; \
    } \
    break;
    X16(T_F16) X16(T_BF16) X16(T_F32)
    X4(T_IQ2_XXS) X4(T_IQ2_XS) X4(T_IQ3_XXS) X4(T_IQ2_S) X4(T_IQ3_S) X4(T_IQ4_XS)
    X4(T_Q4_K) X4(T_Q5_K) X4(T_Q6_K) X4(T_Q8_0) X4(T_IQ4_NL)
    X4(T_MXFP4) X4(T_NVFP4) X4(T_NVFP3)
#undef X4
#undef X16
    default: break;
  }
  const int me = fmt_min_elems(type);
  if (me > 0 && d.H > 0 && (d.H % me) == 0 && d.ff > 0 && (slab % d.ff) == 0) {
    switch (type) {
#define XU(T) case T: expert_gate_up_unit_kernel<T><<<grid, 256, 0, s>>>(hdr, cell_ptr, slab, x, d, h); return;
      XU(T_F32) XU(T_F16) XU(T_BF16)
      XU(T_Q4_0) XU(T_Q4_1) XU(T_Q5_0) XU(T_Q5_1) XU(T_Q8_0) XU(T_Q8_1)
      XU(T_IQ4_NL) XU(T_Q2_0) XU(T_GGML_NVFP4) XU(T_Q1_0) XU(T_MXFP4) XU(T_NVFP4) XU(T_NVFP3)
      XU(T_Q2_K) XU(T_Q3_K) XU(T_Q4_K) XU(T_Q5_K) XU(T_Q6_K) XU(T_Q8_K)
      XU(T_IQ2_XXS) XU(T_IQ2_XS) XU(T_IQ3_XXS) XU(T_IQ1_S) XU(T_IQ3_S) XU(T_IQ2_S)
      XU(T_IQ4_XS) XU(T_IQ1_M) XU(T_TQ1_0) XU(T_TQ2_0)
#undef XU
      default: break;
    }
  }
  launch_expert_gate_up_rt(type, hdr, cell_ptr, slab, x, d, h, cells, s);
}

bool expert_gate_up2_supported(int type, const Dims& d, int64_t slab) {
  if (is_nl3_type(type)) return d.H == 2560 && d.ff > 0 && (d.ff % 4) == 0;
  if (g_expert_gu4 && expert4_gate_up_supported(lane::base(type), d.H, slab, d.ff)) return true;
  type = lane::base(type);
  if (g_expert_v3 && d.H == 2560 && d.ff > 0 && (type == T_IQ3_XXS || type == T_IQ3_S || type == T_IQ2_S)) return true;
  const int me = fmt_min_elems(type);
  return me > 0 && d.H > 0 && (d.H % me) == 0 && d.ff > 0 && (slab % d.ff) == 0;
}

bool expert_down2_supported(int type, const Dims& d, int64_t down_row) {
  if (g_expert_down4 && expert4_down_supported(type, d.H, d.ff, down_row)) return true;
  const int me = fmt_min_elems(type);
  return me > 0 && d.ff > 0 && (d.ff % me) == 0 && d.H > 0;
}

void launch_expert_down2(int type, const exec::WindowHeader* hdr, const uint64_t* cell_ptr, int64_t gu_slab, int64_t down_row,
                                const float* h, const Dims& d, float* out, int cells, cudaStream_t s) {
  if (quant::fitq::is_fitq(type) && d.ff > 0 && (d.ff % 128) == 0 && d.H > 0) {
    const dim3 grid(static_cast<unsigned>((d.H + 7) / 8), static_cast<unsigned>(cells));
    switch (type) {
#define XFD(T) case T: fitq_k::fitq_expert_down2_kernel<T><<<grid, 256, 0, s>>>(hdr, cell_ptr, gu_slab, down_row, h, d, out); return;
      XFD(T_FITQ_T2) XFD(T_FITQ_T2P5) XFD(T_FITQ_T3) XFD(T_FITQ_T3P5) XFD(T_FITQ_T4) XFD(T_FITQ_T5)
#undef XFD
      default: break;
    }
  }
  if (g_expert_down4 && expert4_down_supported(type, d.H, d.ff, down_row)) return launch_expert_down4(type, hdr, cell_ptr, gu_slab, down_row, h, d, out, cells, s);
  const int me = fmt_min_elems(type);
  if (me > 0 && d.ff > 0 && (d.ff % me) == 0 && d.H > 0) {
    switch (type) {
#define XD(T) case T: return launch_dn2_f<T>(hdr, cell_ptr, gu_slab, down_row, h, d, out, cells, s);
      XD(T_F32) XD(T_F16) XD(T_BF16)
      XD(T_Q4_0) XD(T_Q4_1) XD(T_Q5_0) XD(T_Q5_1) XD(T_Q8_0) XD(T_Q8_1)
      XD(T_IQ4_NL) XD(T_Q2_0) XD(T_GGML_NVFP4) XD(T_Q1_0) XD(T_MXFP4) XD(T_NVFP4) XD(T_NVFP3)
      XD(T_Q2_K) XD(T_Q3_K) XD(T_Q4_K) XD(T_Q5_K) XD(T_Q6_K) XD(T_Q8_K)
      XD(T_IQ2_XXS) XD(T_IQ2_XS) XD(T_IQ3_XXS) XD(T_IQ1_S) XD(T_IQ3_S) XD(T_IQ2_S)
      XD(T_IQ4_XS) XD(T_IQ1_M) XD(T_TQ1_0) XD(T_TQ2_0)
#undef XD
      default: break;
    }
  }
  launch_expert_down_rt(type, hdr, cell_ptr, gu_slab, down_row, h, d, out, cells, s);
}

// ---------------------------------------------------------------------------------------------------------------
// R4 lossless 4-bit recode: grid formats re-encoded losslessly as 4-bit codes n with value
// db * V[n] (IQ3_S V = 2n - 15, IQ3_XXS V = +-4 .. +-62, IQ2_* V = +-8, 25, 43), db = d * f(s) per sub-block as ggml.
// Every product d * f(s) * V is exact in fp32, so the weights match ggml bit for bit (0 mismatches over 1.16e11
// values). One matrix = codes plane (rows x K / 2 B, ggml Q4_K nibble order per 32-byte group) + header plane (rows x
// K / 256 x HB B: fp16 d bits, then the 4-bit scales: u32 = one per 32 values, HB 6; u64 = one per 16, HB 10).
// GPU lane map = Q4_K's (KLane): lane a' takes code bytes 8 a' of the super-block: low nibbles = columns 64 j + 8 (a' %
// 4) + (0..7), sub-block 2 j; high nibbles = + 32, sub-block 2 j + 1 (j = a' / 4). Decode: nibble -> V via PRMT
// (IQ3_S: 2n - 15 by doubling the code bytes), x db.
inline constexpr int kR4IQ3S = 0, kR4IQ3XXS = 1, kR4IQ2 = 2;
template <int KIND> struct R4 {
  static constexpr int HB = KIND == kR4IQ2 ? 10 : 6;
};
// value table (V + 128) bytes for the PRMT lookup (IQ3_XXS: 16 codes; IQ2: 6 codes, the rest unused)
__device__ __forceinline__ Iq4Table r4_table(int kind) {
  // IQ3_XXS V = -62 -52 -44 -36 -28 -20 -12 -4 4 12 20 28 36 44 52 62 -> +128 = 66 76 84 92 100 108 116 124 132 140 148 156 164 172 180 190
  // IQ2     V = -43 -25 -8 8 25 43                                     -> +128 = 85 103 120 136 153 171
  return kind == kR4IQ3XXS ? Iq4Table{0x5C544C42u, 0x7C746C64u, 0x9C948C84u, 0xBEB4ACA4u}
                           : Iq4Table{0x88786755u, 0x0000AB99u, 0u, 0u};
}
template <int KIND>
__global__ void __launch_bounds__(256) expert_gate_up_r4_kernel(const WindowHeader* hdr, const uint64_t* cell_ptr, int64_t mat_bytes,
                                                               int64_t codes_bytes, const float* x, Dims d, float* hbuf) {
  constexpr int HB = R4<KIND>::HB;
  const int cell = blockIdx.y, r = cell / d.n_used;
  if (r >= hdr->n_rows || cell_ptr[cell] == 0) return;  // cell_ptr 0 = a cell the CPU lane computes (S3): skipped
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
  const int j = blockIdx.x * 8 + warp;
  const bool valid = j < d.ff;
  const int jc = valid ? j : d.ff - 1;
  const int a = lane & 15, sbl = lane >> 4, jj = a >> 2, l0 = 8 * (a & 3);
  const int c0 = 256 * sbl + 64 * jj + l0;
  const int col[4] = {c0, c0 + 4, c0 + 32, c0 + 36};
  const int nsb = d.H / 256;
  const Off ho = off_of(HB * sbl);  // header of this lane's super-block inside a step (2 super-blocks)
  const uint8_t* base = reinterpret_cast<const uint8_t*>(cell_ptr[cell]);
  const uint8_t* cr[2], *hr[2];
#pragma unroll
  for (int i = 0; i < 2; ++i) {
    const uint8_t* m = base + i * mat_bytes;
    cr[i] = m + static_cast<int64_t>(jc) * (d.H / 2);
    hr[i] = m + codes_bytes + static_cast<int64_t>(jc) * nsb * HB;
  }
  const float* xr = x + static_cast<int64_t>(r) * d.H;
  const Iq4Table tb = r4_table(KIND);
  float acc[2] = {0.f, 0.f};
  for (int st = 0; st < nsb / 2; ++st) {
    uint2 q[2];
    uint32_t dh[2];
    uint64_t sc[2];
#pragma unroll
    for (int i = 0; i < 2; ++i) {
      q[i] = ewld64(reinterpret_cast<const uint2*>(cr[i] + st * 256 + 128 * sbl + 8 * a));
      const uint8_t* h = hr[i] + st * 2 * HB;
      dh[i] = ld2_at(h, ho);
      const uint32_t s0 = ld4_at(h, off_of(HB * sbl + 2));
      sc[i] = s0;
      if constexpr (HB == 10) sc[i] |= static_cast<uint64_t>(ld4_at(h, off_of(HB * sbl + 6))) << 32;
    }
    float db[2][2];  // [matrix][low / high half]
#pragma unroll
    for (int i = 0; i < 2; ++i) {
      const float dd = f16f(dh[i]);
#pragma unroll
      for (int hh = 0; hh < 2; ++hh) {
        if constexpr (KIND == kR4IQ3S) {
          const uint32_t s = static_cast<uint32_t>(sc[i] >> (4 * (2 * jj + hh))) & 15u;
          db[i][hh] = __fmul_rn(dd, static_cast<float>(1 + 2 * static_cast<int>(s)));
        } else if constexpr (KIND == kR4IQ3XXS) {
          const uint32_t s = static_cast<uint32_t>(sc[i] >> (4 * (2 * jj + hh))) & 15u;
          db[i][hh] = __fmul_rn(__fmul_rn(dd, 0.5f + static_cast<float>(s)), 0.5f);
        } else {  // one scale per 16 values: columns 64 jj + 32 hh + l0 .. +7 lie in 16-group 4 jj + 2 hh + l0 / 16
          const uint32_t s = static_cast<uint32_t>(sc[i] >> (4 * (4 * jj + 2 * hh + l0 / 16))) & 15u;
          db[i][hh] = __fmul_rn(__fmul_rn(dd, 0.5f + static_cast<float>(s)), 0.25f);
        }
      }
    }
#pragma unroll
    for (int g = 0; g < 4; ++g) {
      const float4 xv = __ldg(reinterpret_cast<const float4*>(xr + st * 512 + col[g]));
#pragma unroll
      for (int i = 0; i < 2; ++i) {
        const uint32_t v = (g & 1) ? q[i].y : q[i].x;
        const uint32_t n = g >= 2 ? (v >> 4) & 0x0f0f0f0fu : v & 0x0f0f0f0fu;
        float w[4];
        if constexpr (KIND == kR4IQ3S) {
          const uint32_t n2 = n << 1;  // 2n per byte (n <= 15: no carry)
#pragma unroll
          for (int k = 0; k < 4; ++k) w[k] = __fmul_rn(db[i][g >= 2], u8f_minus<15>(n2, k));
        } else {
          // the code word's 8 nibbles straight into the PRMT lookup (as IQ4_XS): [lo0 hi0 lo1 hi1], [lo2 hi2 lo3 hi3]
          const uint32_t ta = iq4_look4(tb, v), tbb = iq4_look4(tb, v >> 16);
          const uint32_t t = g >= 2 ? __byte_perm(ta, tbb, 0x7531u) : __byte_perm(ta, tbb, 0x6420u);
#pragma unroll
          for (int k = 0; k < 4; ++k) w[k] = __fmul_rn(db[i][g >= 2], u8f_minus<128>(t, k));
        }
        float vv = acc[i];
        vv = fmaf(w[0], xv.x, vv);
        vv = fmaf(w[1], xv.y, vv);
        vv = fmaf(w[2], xv.z, vv);
        vv = fmaf(w[3], xv.w, vv);
        acc[i] = vv;
      }
    }
  }
  const float gg = group_sum<32>(acc[0]), u = group_sum<32>(acc[1]);
  if (valid && lane == 0) hbuf[static_cast<int64_t>(cell) * d.ff + j] = silu_f(gg) * u;
}
// R4 variant b: same lane map and bytes as above, fewer instructions per weight. (1) Decode a whole code word at once:
// IQ3_S 2n per byte = (q << 1) & 0x1e1e1e1e (low nibbles) / (q >> 3) & 0x1e1e1e1e (high); the table kinds look up the 8
// nibbles of the word with two iq4_look4 and split low / high with one PRMT each (Dec<T_IQ4_XS>'s path). (2) The 8 values
// of a lane's sub-block are summed as V * x and scaled by db once (one FMUL per 8 weights instead of one per weight).
// Not bit-identical to variant a or to the baseline (different rounding order): graded by the reference check.
template <int KIND>
__global__ void __launch_bounds__(256) expert_gate_up_r4b_kernel(const WindowHeader* hdr, const uint64_t* cell_ptr, int64_t mat_bytes,
                                                                int64_t codes_bytes, const float* x, Dims d, float* hbuf) {
  constexpr int HB = R4<KIND>::HB;
  const int cell = blockIdx.y, r = cell / d.n_used;
  if (r >= hdr->n_rows || cell_ptr[cell] == 0) return;  // cell_ptr 0 = a cell the CPU lane computes (S3): skipped
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
  const int j = blockIdx.x * 8 + warp;
  const bool valid = j < d.ff;
  const int jc = valid ? j : d.ff - 1;
  const int a = lane & 15, sbl = lane >> 4, jj = a >> 2, l0 = 8 * (a & 3);
  const int c0 = 256 * sbl + 64 * jj + l0;
  const int nsb = d.H / 256;
  const Off ho = off_of(HB * sbl);
  const uint8_t* base = reinterpret_cast<const uint8_t*>(cell_ptr[cell]);
  const uint8_t* cr[2], *hr[2];
#pragma unroll
  for (int i = 0; i < 2; ++i) {
    const uint8_t* m = base + i * mat_bytes;
    cr[i] = m + static_cast<int64_t>(jc) * (d.H / 2);
    hr[i] = m + codes_bytes + static_cast<int64_t>(jc) * nsb * HB;
  }
  const float* xr = x + static_cast<int64_t>(r) * d.H;
  const Iq4Table tb = r4_table(KIND);
  // scale nibble shifts of this lane's two sub-blocks (low / high nibbles)
  const uint32_t sh0 = KIND == kR4IQ2 ? 4 * (4 * jj + l0 / 16) : 4 * (2 * jj), sh1 = KIND == kR4IQ2 ? sh0 + 8 : sh0 + 4;
  float acc[2] = {0.f, 0.f};
  for (int st = 0; st < nsb / 2; ++st) {
    uint2 q[2];
    uint32_t dh[2];
    uint64_t sc[2];
#pragma unroll
    for (int i = 0; i < 2; ++i) {
      q[i] = ewld64(reinterpret_cast<const uint2*>(cr[i] + st * 256 + 128 * sbl + 8 * a));
      const uint8_t* h = hr[i] + st * 2 * HB;
      dh[i] = ld2_at(h, ho);
      sc[i] = ld4_at(h, off_of(HB * sbl + 2));
      if constexpr (HB == 10) sc[i] |= static_cast<uint64_t>(ld4_at(h, off_of(HB * sbl + 6))) << 32;
    }
    const float* xs = xr + st * 512 + c0;
    const float4 x0 = __ldg(reinterpret_cast<const float4*>(xs)), x1 = __ldg(reinterpret_cast<const float4*>(xs + 4));
    const float4 x2 = __ldg(reinterpret_cast<const float4*>(xs + 32)), x3 = __ldg(reinterpret_cast<const float4*>(xs + 36));
#pragma unroll
    for (int i = 0; i < 2; ++i) {
      uint32_t lo[2], hi[2];  // per code word (x / y): 4 value bytes of the low / high nibbles
#pragma unroll
      for (int w = 0; w < 2; ++w) {
        const uint32_t v = w ? q[i].y : q[i].x;
        if constexpr (KIND == kR4IQ3S) {
          lo[w] = (v << 1) & 0x1e1e1e1eu, hi[w] = (v >> 3) & 0x1e1e1e1eu;
        } else {
          const uint32_t ta = iq4_look4(tb, v), tc = iq4_look4(tb, v >> 16);  // [lo0 hi0 lo1 hi1], [lo2 hi2 lo3 hi3]
          lo[w] = __byte_perm(ta, tc, 0x6420u), hi[w] = __byte_perm(ta, tc, 0x7531u);
        }
      }
      constexpr int BIAS = KIND == kR4IQ3S ? 15 : 128;
      float s0 = 0.f, s1 = 0.f;
      s0 = fmaf(u8f_minus<BIAS>(lo[0], 0), x0.x, s0), s0 = fmaf(u8f_minus<BIAS>(lo[0], 1), x0.y, s0);
      s0 = fmaf(u8f_minus<BIAS>(lo[0], 2), x0.z, s0), s0 = fmaf(u8f_minus<BIAS>(lo[0], 3), x0.w, s0);
      s0 = fmaf(u8f_minus<BIAS>(lo[1], 0), x1.x, s0), s0 = fmaf(u8f_minus<BIAS>(lo[1], 1), x1.y, s0);
      s0 = fmaf(u8f_minus<BIAS>(lo[1], 2), x1.z, s0), s0 = fmaf(u8f_minus<BIAS>(lo[1], 3), x1.w, s0);
      s1 = fmaf(u8f_minus<BIAS>(hi[0], 0), x2.x, s1), s1 = fmaf(u8f_minus<BIAS>(hi[0], 1), x2.y, s1);
      s1 = fmaf(u8f_minus<BIAS>(hi[0], 2), x2.z, s1), s1 = fmaf(u8f_minus<BIAS>(hi[0], 3), x2.w, s1);
      s1 = fmaf(u8f_minus<BIAS>(hi[1], 0), x3.x, s1), s1 = fmaf(u8f_minus<BIAS>(hi[1], 1), x3.y, s1);
      s1 = fmaf(u8f_minus<BIAS>(hi[1], 2), x3.z, s1), s1 = fmaf(u8f_minus<BIAS>(hi[1], 3), x3.w, s1);
      const float dd = f16f(dh[i]);
      const uint32_t n0 = static_cast<uint32_t>(sc[i] >> sh0) & 15u, n1 = static_cast<uint32_t>(sc[i] >> sh1) & 15u;
      float db0, db1;
      if constexpr (KIND == kR4IQ3S) {
        db0 = __fmul_rn(dd, static_cast<float>(1 + 2 * static_cast<int>(n0)));
        db1 = __fmul_rn(dd, static_cast<float>(1 + 2 * static_cast<int>(n1)));
      } else {
        constexpr float k = KIND == kR4IQ3XXS ? 0.5f : 0.25f;
        db0 = __fmul_rn(__fmul_rn(dd, 0.5f + static_cast<float>(n0)), k);
        db1 = __fmul_rn(__fmul_rn(dd, 0.5f + static_cast<float>(n1)), k);
      }
      acc[i] = fmaf(db1, s1, fmaf(db0, s0, acc[i]));
    }
  }
  const float gg = group_sum<32>(acc[0]), u = group_sum<32>(acc[1]);
  if (valid && lane == 0) hbuf[static_cast<int64_t>(cell) * d.ff + j] = silu_f(gg) * u;
}
inline int g_r4_variant = 1;  // 0 = expert_gate_up_r4_kernel (db per weight), 1 = expert_gate_up_r4b_kernel (research switch)
inline int r4_kind(int src_type) { return src_type == T_IQ3_S ? kR4IQ3S : src_type == T_IQ3_XXS ? kR4IQ3XXS : kR4IQ2; }
void launch_expert_gate_up_r4(int src_type, const exec::WindowHeader* hdr, const uint64_t* cell_ptr, int64_t mat_bytes,
                                     int64_t codes_bytes, const float* x, const Dims& d, float* h, int cells, cudaStream_t s) {
  const dim3 grid(static_cast<unsigned>((d.ff + 7) / 8), static_cast<unsigned>(cells));
  if (g_r4_variant == 1) {
    switch (r4_kind(src_type)) {
      case kR4IQ3S: expert_gate_up_r4b_kernel<kR4IQ3S><<<grid, 256, 0, s>>>(hdr, cell_ptr, mat_bytes, codes_bytes, x, d, h); break;
      case kR4IQ3XXS: expert_gate_up_r4b_kernel<kR4IQ3XXS><<<grid, 256, 0, s>>>(hdr, cell_ptr, mat_bytes, codes_bytes, x, d, h); break;
      default: expert_gate_up_r4b_kernel<kR4IQ2><<<grid, 256, 0, s>>>(hdr, cell_ptr, mat_bytes, codes_bytes, x, d, h); break;
    }
    return;
  }
  switch (r4_kind(src_type)) {
    case kR4IQ3S: expert_gate_up_r4_kernel<kR4IQ3S><<<grid, 256, 0, s>>>(hdr, cell_ptr, mat_bytes, codes_bytes, x, d, h); break;
    case kR4IQ3XXS: expert_gate_up_r4_kernel<kR4IQ3XXS><<<grid, 256, 0, s>>>(hdr, cell_ptr, mat_bytes, codes_bytes, x, d, h); break;
    default: expert_gate_up_r4_kernel<kR4IQ2><<<grid, 256, 0, s>>>(hdr, cell_ptr, mat_bytes, codes_bytes, x, d, h); break;
  }
}

}  // namespace vx::kern::dense
