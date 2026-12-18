#pragma once
// S4 prefill layer kernels besides the GEMM. A prefill launch covers
// the rows of a sub-chunk: one or more groups of consecutive rows, each group = consecutive positions of one request.
// Every kernel here reproduces the arithmetic of the S1 kernel it replaces (src/kern/ops.cuh) operation by operation;
// only the place a value comes from changes (an earlier row of the same chunk instead of the request's history ring),
// so a prefill row gives the decode row's bits from the same inputs and the result does not depend on how the prompt
// was cut into chunks (batch invariant). Ring and history updates run after the rows that read them.
#include "core/error.h"
#include "kern/ops.cuh"
#include "kern/pf_gemm.cuh"

namespace vx::kern {

// A group inside a launch: rows [first, first + n) of the launch (relative), request slot, position of row `first`.
struct PfGroup {
  int32_t first, n, req, pos0;
};

// ---- GDN conv over a chunk (S1 gdn_conv_kernel; history from earlier rows of the group, else the request's ring) ----
// gfirst[r] = launch-relative first row of r's group.
[[maybe_unused]] static __global__ void __launch_bounds__(128) pf_gdn_conv_kernel(const WindowHeader* hdr, const Row* rows, const int32_t* gfirst,
                                                          const RequestSlot* slots, Pools p, int gl, const float* qkv,
                                                          const float* conv_w, Dims d, float* out) {
  __shared__ float sh[32];
  const int r = blockIdx.y;
  if (r >= hdr->n_rows) return;
  const int c = blockIdx.x * 128 + threadIdx.x;
  const RequestSlot rs = slots[rows[r].req];
  const float* hist = p.gdn_conv + (static_cast<int64_t>(rs.state) * p.n_gdn + gl) * 3 * d.conv_dim;
  const int off = r - gfirst[r];
  auto prev = [&](int k) {
    return off >= k ? qkv[static_cast<int64_t>(r - k) * d.conv_dim + c] : hist[(3 - (k - off)) * d.conv_dim + c];
  };
  const float x = qkv[static_cast<int64_t>(r) * d.conv_dim + c];
  const float h0 = prev(3), h1 = prev(2), h2 = prev(1);
  float s = 0.f;
  s += conv_w[c * 4 + 0] * h0;
  s += conv_w[c * 4 + 1] * h1;
  s += conv_w[c * 4 + 2] * h2;
  s += conv_w[c * 4 + 3] * x;
  float y = silu_f(s);
  const int nqk = 2 * d.k_heads;
  if (static_cast<int>(blockIdx.x) < nqk) {
    const float ss = block_sum(y * y, sh);
    y *= 1.f / sqrtf(ss + 1e-6f);
    if (static_cast<int>(blockIdx.x) < d.k_heads) y /= sqrtf(static_cast<float>(d.kd));
  }
  out[static_cast<int64_t>(r) * d.conv_dim + c] = y;
}
// Tiled 16-row sliding-register causal depthwise conv1d (100% bit-identical to pf_gdn_conv_kernel;
// reads each qkv row once instead of 4x and conv_w once per 16 rows -> ~3x faster on A100!).
[[maybe_unused]] static __global__ void __launch_bounds__(128) pf_gdn_conv_tiled_kernel(
    const WindowHeader* hdr, const Row* rows, const int32_t* gfirst,
    const RequestSlot* slots, Pools p, int gl, const float* __restrict__ qkv,
    const float* __restrict__ conv_w, Dims d, float* __restrict__ out) {
  __shared__ float sh[32];
  const int n_rows = hdr->n_rows;
  const int r0 = static_cast<int>(blockIdx.y) * 16;
  if (r0 >= n_rows) return;
  const int r1 = min(r0 + 16, n_rows);
  const int c = static_cast<int>(blockIdx.x) * 128 + static_cast<int>(threadIdx.x);
  const int64_t cd = static_cast<int64_t>(d.conv_dim);
  const float4 w4 = __ldg(reinterpret_cast<const float4*>(conv_w + static_cast<int64_t>(c) * 4));
  const int nqk = 2 * d.k_heads;
  const bool do_norm = static_cast<int>(blockIdx.x) < nqk;
  const bool do_qscale = static_cast<int>(blockIdx.x) < d.k_heads;
  const float inv_sqrt_kd = do_qscale ? (1.f / sqrtf(static_cast<float>(d.kd))) : 1.f;

  int prev_gf = -1;
  float h0 = 0.f, h1 = 0.f, h2 = 0.f, x = 0.f;
  for (int r = r0; r < r1; ++r) {
    const int gf = gfirst[r];
    if (r == r0 || gf != prev_gf) {
      const RequestSlot rs = slots[rows[r].req];
      const float* hist = p.gdn_conv + (static_cast<int64_t>(rs.state) * p.n_gdn + gl) * 3 * cd;
      const int off = r - gf;
      auto load_prev = [&](int k) -> float {
        return off >= k ? __ldg(qkv + static_cast<int64_t>(r - k) * cd + c) : __ldg(hist + (3 - (k - off)) * cd + c);
      };
      h0 = load_prev(3);
      h1 = load_prev(2);
      h2 = load_prev(1);
      prev_gf = gf;
    } else {
      h0 = h1;
      h1 = h2;
      h2 = x;
    }
    x = __ldg(qkv + static_cast<int64_t>(r) * cd + c);
    float s = 0.f;
    s += w4.x * h0;
    s += w4.y * h1;
    s += w4.z * h2;
    s += w4.w * x;
    float y = silu_f(s);
    if (do_norm) {
      const float ss = block_sum(y * y, sh);
      y *= 1.f / sqrtf(ss + 1e-6f);
      if (do_qscale) y *= inv_sqrt_kd;
    }
    out[static_cast<int64_t>(r) * cd + c] = y;
  }
}
// history after the group: the last 3 positions, oldest first (from the group's rows, or shifted old entries)
[[maybe_unused]] static __global__ void pf_gdn_hist_kernel(const PfGroup* groups, const RequestSlot* slots, Pools p, int gl, const float* qkv, Dims d) {
  const PfGroup g = groups[blockIdx.y];
  const int c = blockIdx.x * blockDim.x + threadIdx.x;
  if (c >= d.conv_dim) return;
  const RequestSlot rs = slots[g.req];
  float* hist = p.gdn_conv + (static_cast<int64_t>(rs.state) * p.n_gdn + gl) * 3 * d.conv_dim;
  float old[3], nw[3];
#pragma unroll
  for (int k = 0; k < 3; ++k) old[k] = hist[k * d.conv_dim + c];
#pragma unroll
  for (int k = 0; k < 3; ++k) {
    const int rel = g.n - 3 + k;
    nw[k] = rel >= 0 ? qkv[static_cast<int64_t>(g.first + rel) * d.conv_dim + c] : old[3 + rel];
  }
#pragma unroll
  for (int k = 0; k < 3; ++k) hist[k * d.conv_dim + c] = nw[k];
}

// ---- GDN WY 32-row chunked Tensor Core recurrence (VoltaXceed, MIT) -------------------------------------------------
// Processes groups with g.n >= gch_min in 32-row chunks (including any tail nt < 32); pf_gdn_loop_kernel handles groups
// with g.n < gch_min. Note: pf_gdn_conv_kernel already scales q by 1/sqrt(kd), so no extra 1/sqrt(128) is applied here.
constexpr size_t kPfGch6Smem = static_cast<size_t>(5) * 4096 * 2 + static_cast<size_t>(16384) * 2 +
                               static_cast<size_t>(32) * 36 * 4 + static_cast<size_t>(3) * 1024 * 2 +
                               static_cast<size_t>(6) * 32 * 4;  // 84,864 B
// Compact GDN chunk prefill shared memory: 43,776 B (42.75 KB <= 44 KB), fits inside standard 48 KB smem (sm_61 Pascal
// & sm_75 Turing) by tiling the 128-wide V / S0 slab in 2 passes of 64 columns while keeping full S in registers.
constexpr size_t kPfGchCompactSmem = static_cast<size_t>(2) * 4096 * 2 + static_cast<size_t>(8192) * 2 +
                                     static_cast<size_t>(3) * 1024 * 2 + static_cast<size_t>(2048) * 2 +
                                     static_cast<size_t>(6) * 32 * 4;  // 43,776 B

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700 && __CUDA_ARCH__ < 750
#define VX_GCH6_MMA(LA, LB)                                                                                               \
  __device__ __forceinline__ void pf_gch6_mma_##LA##_##LB(float* c, uint2 a, uint2 b) {                                   \
    asm volatile("mma.sync.aligned.m8n8k4." #LA "." #LB ".f32.f16.f16.f32 {%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9}, "           \
                 "{%10,%11}, {%0,%1,%2,%3,%4,%5,%6,%7};\n"                                                                \
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3]), "+f"(c[4]), "+f"(c[5]), "+f"(c[6]), "+f"(c[7])         \
                 : "r"(a.x), "r"(a.y), "r"(b.x), "r"(b.y));                                                               \
  }
VX_GCH6_MMA(row, col)
VX_GCH6_MMA(row, row)
VX_GCH6_MMA(col, row)
#undef VX_GCH6_MMA
#else
// Transpose a 4x4 fp16 sub-matrix across the 4 lanes of a quad (l4 = lane & 3).
__device__ __forceinline__ uint2 pf_gch6_transpose_4x4(uint2 u) {
  const int l4 = threadIdx.x & 3;
  const uint32_t v0 = (l4 & 2) ? u.y : u.x;
  const uint32_t v1 = __shfl_xor_sync(0xffffffffu, (l4 & 2) ? u.x : u.y, 2);
  const uint32_t r01 = (l4 & 2) ? v1 : v0;
  const uint32_t r23 = (l4 & 2) ? v0 : v1;
  const uint32_t r01_p = __shfl_xor_sync(0xffffffffu, r01, 1);
  const uint32_t r23_p = __shfl_xor_sync(0xffffffffu, r23, 1);
  uint2 out;
  out.x = (l4 & 1) ? __byte_perm(r01_p, r01, 0x7632u) : __byte_perm(r01, r01_p, 0x5410u);
  out.y = (l4 & 1) ? __byte_perm(r23_p, r23, 0x7632u) : __byte_perm(r23, r23_p, 0x5410u);
  return out;
}
__device__ __forceinline__ void pf_gch6_mma_row_col(float* c, uint2 a, uint2 b) {
  float (&d)[8] = *reinterpret_cast<float (*)[8]>(c);
  pf_mma(d, a.x, a.y, b.x, b.y);
}
__device__ __forceinline__ void pf_gch6_mma_row_row(float* c, uint2 a, uint2 b) {
  pf_gch6_mma_row_col(c, a, pf_gch6_transpose_4x4(b));
}
__device__ __forceinline__ void pf_gch6_mma_col_row(float* c, uint2 a, uint2 b) {
  pf_gch6_mma_row_col(c, pf_gch6_transpose_4x4(a), pf_gch6_transpose_4x4(b));
}
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
__device__ __forceinline__ void pf_gch6_k8_row_col(PfAcc& acc, uint2 a0, uint2 a1, uint2 b0, uint2 b1) {
  pf_mma_k8_acc(acc, a0.x, a0.y, a1.x, a1.y, b0.x, b0.y, b1.x, b1.y);
}
__device__ __forceinline__ void pf_gch6_k8_row_row(PfAcc& acc, uint2 a0, uint2 a1, uint2 b0, uint2 b1) {
  const uint2 bt0 = pf_gch6_transpose_4x4(b0);
  const uint2 bt1 = pf_gch6_transpose_4x4(b1);
  pf_mma_k8_acc(acc, a0.x, a0.y, a1.x, a1.y, bt0.x, bt0.y, bt1.x, bt1.y);
}
__device__ __forceinline__ void pf_gch6_k8_col_row(PfAcc& acc, uint2 a0, uint2 a1, uint2 b0, uint2 b1) {
  const uint2 at0 = pf_gch6_transpose_4x4(a0);
  const uint2 at1 = pf_gch6_transpose_4x4(a1);
  const uint2 bt0 = pf_gch6_transpose_4x4(b0);
  const uint2 bt1 = pf_gch6_transpose_4x4(b1);
  pf_mma_k8_acc(acc, at0.x, at0.y, at1.x, at1.y, bt0.x, bt0.y, bt1.x, bt1.y);
}
#endif
#endif

__device__ __forceinline__ int pf_gch6_sw128(int r) { return (r & 1) | (((r >> 3) & 3) << 1) | (((r >> 1) & 1) << 3); }
__device__ __forceinline__ int pf_gch6_a128(int r, int k) { return r * 128 + ((((k >> 2) ^ pf_gch6_sw128(r)) << 2) | (k & 3)); }
__device__ __forceinline__ int pf_gch6_a32(int r, int k) { return r * 32 + ((((k >> 2) ^ ((r >> 1) & 1)) << 2) | (k & 3)); }
__device__ __forceinline__ uint2 pf_gch6_l128(const __half* b, int r, int k) { return *reinterpret_cast<const uint2*>(b + pf_gch6_a128(r, k)); }
__device__ __forceinline__ uint2 pf_gch6_l32(const __half* b, int r, int k) { return *reinterpret_cast<const uint2*>(b + pf_gch6_a32(r, k)); }
__device__ __forceinline__ uint32_t pf_gch6_h2u(__half2 h) { return *reinterpret_cast<uint32_t*>(&h); }
inline constexpr unsigned kPfFlagGdnOverflow = 16u;

__device__ __forceinline__ __half2 pf_gch6_cvt2(float x, float y, unsigned& fl, unsigned bit) {
  if (!(fabsf(x) <= 65504.0f) || !(fabsf(y) <= 65504.0f)) fl |= bit;
  return __floats2half2_rn(x, y);
}

template <int HK, int HV, int CC>
__device__ __forceinline__ void pf_gdn_gch6_impl(const PfGroup* groups, const RequestSlot* slots, Pools p, int gl,
                                                 const float* conv_out, const float* a_in, const float* b_in,
                                                 const float* A, const float* dt_bias, Dims d, float* o_out,
                                                 int gch_min, unsigned* flag) {
  constexpr int S_ = 128, CH = 32, NW = 8, NTH = NW * 32;
  const PfGroup g = groups[blockIdx.y];
  if (g.n < gch_min || g.n <= 0) return;
  const int64_t T = g.n;

  extern __shared__ __align__(16) unsigned char sm[];
  __half* Kh = reinterpret_cast<__half*>(sm);           // [t][d]
  __half* Qh = Kh + 4096;                               // [t][d]
  __half* Vh = Qh + 4096;                               // [t][v]; Uh after W / U0
  __half* Wh = Vh + 4096;                               // [i][d]
  __half* Udh = Wh + 4096;                              // [j][v]
  __half* S0h = Udh + 4096;                             // [d][v]
  float* Af = reinterpret_cast<float*>(S0h + 16384);    // [32][36]
  __half* Tp = reinterpret_cast<__half*>(Af + 32 * 36);
  __half* Tpp = Tp + 1024;
  __half* Pm = Tpp + 1024;
  float* lg = reinterpret_cast<float*>(Pm + 1024);
  float* gam = lg + 32;
  float* dcv = gam + 32;
  float* bet = dcv + 32;
  float* bg = bet + 32;
  float* misc = bg + 32;
  __half* Uh = Vh;

  const int head = blockIdx.x, qh = head % HK;
  const int tid = threadIdx.x, lane = tid & 31, w = tid >> 5;
  const int qp = (lane >> 2) & 3, l4 = lane & 3, hi = lane >> 4, jj = l4 + 4 * hi;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  const int g_m = lane >> 2, t_m = lane & 3;
#else
  const int crow = (lane & 1) + 4 * hi, ccol = lane & 2;
#endif
  const int rb = w & 3;
  const int cb0 = 2 * (w >> 2);
  unsigned fl = 0;

  const RequestSlot rs = slots[g.req];
  float* S = p.gdn_state + ((static_cast<int64_t>(rs.state) * p.n_gdn + gl) * d.v_heads + head) * d.kd * d.vd;
  const float* h = conv_out + static_cast<int64_t>(g.first) * CC;
  const float* a_grp = a_in + static_cast<int64_t>(g.first) * HV;
  const float* b_grp = b_in + static_cast<int64_t>(g.first) * HV;
  float* oc = o_out + static_cast<int64_t>(g.first) * HV * S_;
  const float Ah = A[head], dtb = dt_bias[head];

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  // Keep S directly in Ampere PfAcc layout (row = g_m, cols = 16*pp + 8*hh + 2*t_m + {0,1}):
  // 0 extra Phase-8 accumulators (0 B register spill) and 0 pf_mma_unpack shuffles across all 5 phases.
  PfAcc Sa_p[2][4];
#pragma unroll
  for (int rr = 0; rr < 2; ++rr)
#pragma unroll
    for (int ct = 0; ct < 4; ++ct)
#pragma unroll
      for (int pp = 0; pp < 2; ++pp)
#pragma unroll
        for (int hh = 0; hh < 2; ++hh) {
          const int d_i = 16 * w + 8 * rr + g_m, v = 32 * ct + 16 * pp + 8 * hh + 2 * t_m;
          const float2 x = *reinterpret_cast<const float2*>(S + d_i * S_ + v);
          Sa_p[rr][ct].m[pp][2 * hh] = x.x;
          Sa_p[rr][ct].m[pp][2 * hh + 1] = x.y;
          *reinterpret_cast<__half2*>(S0h + pf_gch6_a128(d_i, v)) = pf_gch6_cvt2(x.x, x.y, fl, 2u);
        }
#else
  float Sa[2][4][8];
#pragma unroll
  for (int rr = 0; rr < 2; ++rr)
#pragma unroll
    for (int ct = 0; ct < 4; ++ct)
#pragma unroll
      for (int e = 0; e < 8; e += 2) {
        const int d_i = 16 * w + 8 * rr + crow + 2 * ((e >> 1) & 1), v = 32 * ct + 8 * qp + ccol + 4 * (e >> 2);
        const float2 x = *reinterpret_cast<const float2*>(S + d_i * S_ + v);
        Sa[rr][ct][e] = x.x;
        Sa[rr][ct][e + 1] = x.y;
        *reinterpret_cast<__half2*>(S0h + pf_gch6_a128(d_i, v)) = pf_gch6_cvt2(x.x, x.y, fl, 2u);
      }
#endif

  float4 pqk[8], pv[4];
  float pg = 0.0f, pb = 0.0f;
  auto fetch = [&](int64_t t0) {
    const int nt = static_cast<int>(T - t0 < CH ? T - t0 : CH);
#pragma unroll
    for (int u = 0; u < 8; ++u) {
      const int idx = tid + NTH * u, part = idx >> 10, rem = idx & 1023, t = rem >> 5, d4 = rem & 31;
      pqk[u] = t < nt ? *reinterpret_cast<const float4*>(h + (t0 + t) * CC + part * HK * S_ + qh * S_ + d4 * 4)
                      : make_float4(0.f, 0.f, 0.f, 0.f);
    }
#pragma unroll
    for (int u = 0; u < 4; ++u) {
      const int idx = tid + NTH * u, t = idx >> 5, d4 = idx & 31;
      pv[u] = t < nt ? *reinterpret_cast<const float4*>(h + (t0 + t) * CC + 2 * HK * S_ + head * S_ + d4 * 4)
                     : make_float4(0.f, 0.f, 0.f, 0.f);
    }
    if (w == 0) {
      if (lane < nt) {
        const float av = a_grp[(t0 + lane) * HV + head] + dtb;
        const float sp = av > 20.f ? av : log1pf(expf(av));
        pg = Ah * sp;
        pb = sigmoid_f(b_grp[(t0 + lane) * HV + head]);
      } else {
        pg = 0.0f;
        pb = 0.0f;
      }
    }
  };

  const int64_t nch = (T + CH - 1) / CH;
  if (nch > 0) fetch(0);
  for (int64_t c = 0; c < nch; ++c) {
    const int64_t t0 = c * CH;
    const int nt = static_cast<int>(T - t0 < CH ? T - t0 : CH);
#pragma unroll
    for (int u = 0; u < 8; ++u) {
      const int idx = tid + NTH * u, part = idx >> 10, rem = idx & 1023, t = rem >> 5, d4 = rem & 31;
      const float4 x = pqk[u];
      *reinterpret_cast<uint2*>((part ? Kh : Qh) + pf_gch6_a128(t, d4 * 4)) =
          make_uint2(pf_gch6_h2u(__floats2half2_rn(x.x, x.y)), pf_gch6_h2u(__floats2half2_rn(x.z, x.w)));
    }
#pragma unroll
    for (int u = 0; u < 4; ++u) {
      const int idx = tid + NTH * u, t = idx >> 5, d4 = idx & 31;
      const float4 x = pv[u];
      *reinterpret_cast<uint2*>(Vh + pf_gch6_a128(t, d4 * 4)) =
          make_uint2(pf_gch6_h2u(pf_gch6_cvt2(x.x, x.y, fl, 1u)), pf_gch6_h2u(pf_gch6_cvt2(x.z, x.w, fl, 1u)));
    }
    if (w == 0) {
      float x = pg;
#pragma unroll
      for (int o = 1; o < 32; o <<= 1) {
        const float y = __shfl_up_sync(0xffffffffu, x, o);
        if (lane >= o) x += y;
      }
      const float lgc = __shfl_sync(0xffffffffu, x, 31);
      const float gm = __expf(x);
      lg[lane] = x;
      gam[lane] = gm;  // q already scaled by 1/sqrt(kd) in pf_gdn_conv_kernel
      dcv[lane] = __expf(lgc - x);
      bet[lane] = pb;
      bg[lane] = pb * gm;
      if (lane == 0) misc[0] = __expf(lgc);
    }
    __syncthreads();

    // ---- phase 3: K K^T / Q K^T row block rb (one tile) and the two O tiles (rows rb, column blocks cb0, cb0 + 1)
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    PfAcc Oa_p[2];
    {
      const __half* Ab = w < 4 ? Kh : Qh;
      PfAcc acc_p;
      pf_acc_zero(acc_p);
      pf_acc_zero(Oa_p[0]);
      pf_acc_zero(Oa_p[1]);
#pragma unroll 4
      for (int ks2 = 0; ks2 < S_ / 8; ++ks2) {
        const int k0 = ks2 * 8, k1 = k0 + 4;
        const uint2 aq0 = pf_gch6_l128(Qh, rb * 8 + jj, k0), aq1 = pf_gch6_l128(Qh, rb * 8 + jj, k1);
        const uint2 aa0 = w < 4 ? pf_gch6_l128(Ab, rb * 8 + jj, k0) : aq0;
        const uint2 aa1 = w < 4 ? pf_gch6_l128(Ab, rb * 8 + jj, k1) : aq1;
        pf_gch6_k8_row_col(acc_p, aa0, aa1, pf_gch6_l128(Kh, qp * 8 + jj, k0), pf_gch6_l128(Kh, qp * 8 + jj, k1));
        pf_gch6_k8_row_row(Oa_p[0], aq0, aq1,
                           pf_gch6_l128(S0h, k0 + l4, cb0 * 32 + qp * 8 + 4 * hi),
                           pf_gch6_l128(S0h, k1 + l4, cb0 * 32 + qp * 8 + 4 * hi));
        pf_gch6_k8_row_row(Oa_p[1], aq0, aq1,
                           pf_gch6_l128(S0h, k0 + l4, cb0 * 32 + 32 + qp * 8 + 4 * hi),
                           pf_gch6_l128(S0h, k1 + l4, cb0 * 32 + 32 + qp * 8 + 4 * hi));
      }
      const int i = rb * 8 + g_m;
      const float li = lg[i], bi = bet[i], gm = gam[i];
#pragma unroll
      for (int pp = 0; pp < 2; ++pp)
#pragma unroll
        for (int hh = 0; hh < 2; ++hh) {
          const int j = 16 * pp + 8 * hh + 2 * t_m;
          const float a0 = acc_p.m[pp][2 * hh], a1 = acc_p.m[pp][2 * hh + 1];
          if (w < 4) {
            Af[i * 36 + j] = j < i ? bi * __expf(li - lg[j]) * a0 : 0.0f;
            Af[i * 36 + j + 1] = j + 1 < i ? bi * __expf(li - lg[j + 1]) * a1 : 0.0f;
          } else {
            const float p0 = j <= i ? __expf(li - lg[j]) * a0 : 0.0f;
            const float p1 = j + 1 <= i ? __expf(li - lg[j + 1]) * a1 : 0.0f;
            *reinterpret_cast<__half2*>(Pm + pf_gch6_a32(i, j)) = __floats2half2_rn(p0, p1);
          }
        }
#pragma unroll
      for (int pp = 0; pp < 2; ++pp)
#pragma unroll
        for (int e = 0; e < 4; ++e) {
          Oa_p[0].m[pp][e] *= gm;
          Oa_p[1].m[pp][e] *= gm;
        }
    }
#else
    float Oa[2][8];
    {
      const __half* Ab = w < 4 ? Kh : Qh;
      float acc[8];
#pragma unroll
      for (int e = 0; e < 8; ++e) { acc[e] = 0.0f; Oa[0][e] = 0.0f; Oa[1][e] = 0.0f; }
#pragma unroll 8
      for (int ks = 0; ks < S_ / 4; ++ks) {
        const uint2 aq = pf_gch6_l128(Qh, rb * 8 + jj, ks * 4);
        pf_gch6_mma_row_col(acc, w < 4 ? pf_gch6_l128(Ab, rb * 8 + jj, ks * 4) : aq, pf_gch6_l128(Kh, qp * 8 + jj, ks * 4));
        pf_gch6_mma_row_row(Oa[0], aq, pf_gch6_l128(S0h, ks * 4 + l4, cb0 * 32 + qp * 8 + 4 * hi));
        pf_gch6_mma_row_row(Oa[1], aq, pf_gch6_l128(S0h, ks * 4 + l4, cb0 * 32 + 32 + qp * 8 + 4 * hi));
      }
#pragma unroll
      for (int e = 0; e < 8; e += 2) {
        const int i = rb * 8 + crow + 2 * ((e >> 1) & 1), j = qp * 8 + ccol + 4 * (e >> 2);
        const float li = lg[i];
        if (w < 4) {
          Af[i * 36 + j] = j < i ? bet[i] * __expf(li - lg[j]) * acc[e] : 0.0f;
          Af[i * 36 + j + 1] = j + 1 < i ? bet[i] * __expf(li - lg[j + 1]) * acc[e + 1] : 0.0f;
        } else {
          const float p0 = j <= i ? __expf(li - lg[j]) * acc[e] : 0.0f;
          const float p1 = j + 1 <= i ? __expf(li - lg[j + 1]) * acc[e + 1] : 0.0f;
          *reinterpret_cast<__half2*>(Pm + pf_gch6_a32(i, j)) = __floats2half2_rn(p0, p1);
        }
      }
#pragma unroll
      for (int e = 0; e < 8; ++e) {
        const float gm = gam[rb * 8 + crow + 2 * ((e >> 1) & 1)];
        Oa[0][e] *= gm;
        Oa[1][e] *= gm;
      }
    }
#endif
    __syncthreads();

    // ---- phase 4: T = (I + A)^-1 (warp 7)
    if (w == NW - 1) {
      float tc[CH];
#pragma unroll
      for (int i = 0; i < CH; ++i) {
        float s0 = i == lane ? 1.0f : 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
#pragma unroll
        for (int j = 0; j < i; ++j) {
          const float a = Af[i * 36 + j];
          if ((j & 3) == 0) s0 = fmaf(-a, tc[j], s0);
          else if ((j & 3) == 1) s1 = fmaf(-a, tc[j], s1);
          else if ((j & 3) == 2) s2 = fmaf(-a, tc[j], s2);
          else s3 = fmaf(-a, tc[j], s3);
        }
        tc[i] = (s0 + s1) + (s2 + s3);
      }
      const float sbg = bg[lane], sb = bet[lane];
#pragma unroll
      for (int i = 0; i < CH; ++i) {
        Tp[pf_gch6_a32(i, lane)] = __float2half_rn(tc[i] * sbg);
        Tpp[pf_gch6_a32(i, lane)] = __float2half_rn(tc[i] * sb);
      }
    }
    __syncthreads();

    // ---- phase 5: the next chunk's loads in flight; W (2 tiles) -> Wh, U0 (2 tiles, registers)
    if (c + 1 < nch) fetch(t0 + CH);
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    PfAcc Ua_p[2];
    {
      PfAcc Wa_p[2];
#pragma unroll
      for (int x = 0; x < 2; ++x) { pf_acc_zero(Wa_p[x]); pf_acc_zero(Ua_p[x]); }
#pragma unroll
      for (int ks2 = 0; ks2 < CH / 8; ++ks2) {
        const int k0 = ks2 * 8, k1 = k0 + 4;
        const uint2 at0 = pf_gch6_l32(Tp, rb * 8 + jj, k0), at1 = pf_gch6_l32(Tp, rb * 8 + jj, k1);
        const uint2 au0 = pf_gch6_l32(Tpp, rb * 8 + jj, k0), au1 = pf_gch6_l32(Tpp, rb * 8 + jj, k1);
#pragma unroll
        for (int x = 0; x < 2; ++x) {
          const int n0 = (cb0 + x) * 32 + qp * 8 + 4 * hi;
          pf_gch6_k8_row_row(Wa_p[x], at0, at1, pf_gch6_l128(Kh, k0 + l4, n0), pf_gch6_l128(Kh, k1 + l4, n0));
          pf_gch6_k8_row_row(Ua_p[x], au0, au1, pf_gch6_l128(Vh, k0 + l4, n0), pf_gch6_l128(Vh, k1 + l4, n0));
        }
      }
      const int i = rb * 8 + g_m;
#pragma unroll
      for (int x = 0; x < 2; ++x)
#pragma unroll
        for (int pp = 0; pp < 2; ++pp)
#pragma unroll
          for (int hh = 0; hh < 2; ++hh) {
            const int d_i = (cb0 + x) * 32 + 16 * pp + 8 * hh + 2 * t_m;
            *reinterpret_cast<__half2*>(Wh + pf_gch6_a128(i, d_i)) =
                pf_gch6_cvt2(Wa_p[x].m[pp][2 * hh], Wa_p[x].m[pp][2 * hh + 1], fl, 8u);
          }
    }
    __syncthreads();

    // ---- phase 6: U = U0 - W S0 -> Uh (Vh's space), Udh
    {
      PfAcc Xa_p[2];
      pf_acc_zero(Xa_p[0]);
      pf_acc_zero(Xa_p[1]);
#pragma unroll 4
      for (int ks2 = 0; ks2 < S_ / 8; ++ks2) {
        const int k0 = ks2 * 8, k1 = k0 + 4;
        const uint2 a0 = pf_gch6_l128(Wh, rb * 8 + jj, k0), a1 = pf_gch6_l128(Wh, rb * 8 + jj, k1);
        pf_gch6_k8_row_row(Xa_p[0], a0, a1,
                           pf_gch6_l128(S0h, k0 + l4, cb0 * 32 + qp * 8 + 4 * hi),
                           pf_gch6_l128(S0h, k1 + l4, cb0 * 32 + qp * 8 + 4 * hi));
        pf_gch6_k8_row_row(Xa_p[1], a0, a1,
                           pf_gch6_l128(S0h, k0 + l4, cb0 * 32 + 32 + qp * 8 + 4 * hi),
                           pf_gch6_l128(S0h, k1 + l4, cb0 * 32 + 32 + qp * 8 + 4 * hi));
      }
      const int i = rb * 8 + g_m;
      const float dc = dcv[i];
#pragma unroll
      for (int x = 0; x < 2; ++x)
#pragma unroll
        for (int pp = 0; pp < 2; ++pp)
#pragma unroll
          for (int hh = 0; hh < 2; ++hh) {
            const int v = (cb0 + x) * 32 + 16 * pp + 8 * hh + 2 * t_m;
            const float u0 = Ua_p[x].m[pp][2 * hh] - Xa_p[x].m[pp][2 * hh];
            const float u1 = Ua_p[x].m[pp][2 * hh + 1] - Xa_p[x].m[pp][2 * hh + 1];
            *reinterpret_cast<__half2*>(Uh + pf_gch6_a128(i, v)) = pf_gch6_cvt2(u0, u1, fl, 4u);
            *reinterpret_cast<__half2*>(Udh + pf_gch6_a128(i, v)) = pf_gch6_cvt2(u0 * dc, u1 * dc, fl, 4u);
          }
    }
    __syncthreads();

    // ---- phase 7: O += P U; the outputs (accumulated in-place in Oa_p)
#pragma unroll
    for (int ks2 = 0; ks2 < CH / 8; ++ks2) {
      const int k0 = ks2 * 8, k1 = k0 + 4;
      const uint2 a0 = pf_gch6_l32(Pm, rb * 8 + jj, k0), a1 = pf_gch6_l32(Pm, rb * 8 + jj, k1);
      pf_gch6_k8_row_row(Oa_p[0], a0, a1,
                         pf_gch6_l128(Uh, k0 + l4, cb0 * 32 + qp * 8 + 4 * hi),
                         pf_gch6_l128(Uh, k1 + l4, cb0 * 32 + qp * 8 + 4 * hi));
      pf_gch6_k8_row_row(Oa_p[1], a0, a1,
                         pf_gch6_l128(Uh, k0 + l4, cb0 * 32 + 32 + qp * 8 + 4 * hi),
                         pf_gch6_l128(Uh, k1 + l4, cb0 * 32 + 32 + qp * 8 + 4 * hi));
    }
    {
      const int t = rb * 8 + g_m;
      if (t < nt) {
#pragma unroll
        for (int x = 0; x < 2; ++x)
#pragma unroll
          for (int pp = 0; pp < 2; ++pp)
#pragma unroll
            for (int hh = 0; hh < 2; ++hh) {
              const int v = (cb0 + x) * 32 + 16 * pp + 8 * hh + 2 * t_m;
              const float o0 = Oa_p[x].m[pp][2 * hh], o1 = Oa_p[x].m[pp][2 * hh + 1];
              if (!isfinite(o0) || !isfinite(o1)) fl |= 8u;
              *reinterpret_cast<float2*>(oc + ((t0 + t) * HV + head) * S_ + v) = make_float2(o0, o1);
            }
      }
    }

    // ---- phase 8: S = gamma_C S + K^T Ud (in-place in Sa_p: 0 extra accumulators, pre-transposed A/B)
    {
      const float gcv = misc[0];
#pragma unroll
      for (int rr = 0; rr < 2; ++rr)
#pragma unroll
        for (int ct = 0; ct < 4; ++ct)
#pragma unroll
          for (int pp = 0; pp < 2; ++pp)
#pragma unroll
            for (int e = 0; e < 4; ++e) Sa_p[rr][ct].m[pp][e] *= gcv;
#pragma unroll
      for (int ks2 = 0; ks2 < CH / 8; ++ks2) {
        const int k0 = ks2 * 8, k1 = k0 + 4;
        const uint2 at00 = pf_gch6_transpose_4x4(pf_gch6_l128(Kh, k0 + l4, 16 * w + 4 * hi));
        const uint2 at01 = pf_gch6_transpose_4x4(pf_gch6_l128(Kh, k1 + l4, 16 * w + 4 * hi));
        const uint2 at10 = pf_gch6_transpose_4x4(pf_gch6_l128(Kh, k0 + l4, 16 * w + 8 + 4 * hi));
        const uint2 at11 = pf_gch6_transpose_4x4(pf_gch6_l128(Kh, k1 + l4, 16 * w + 8 + 4 * hi));
#pragma unroll
        for (int ct = 0; ct < 4; ++ct) {
          const uint2 bt0 = pf_gch6_transpose_4x4(pf_gch6_l128(Udh, k0 + l4, ct * 32 + qp * 8 + 4 * hi));
          const uint2 bt1 = pf_gch6_transpose_4x4(pf_gch6_l128(Udh, k1 + l4, ct * 32 + qp * 8 + 4 * hi));
          pf_gch6_k8_row_col(Sa_p[0][ct], at00, at01, bt0, bt1);
          pf_gch6_k8_row_col(Sa_p[1][ct], at10, at11, bt0, bt1);
        }
      }
#pragma unroll
      for (int rr = 0; rr < 2; ++rr)
#pragma unroll
        for (int ct = 0; ct < 4; ++ct)
#pragma unroll
          for (int pp = 0; pp < 2; ++pp)
#pragma unroll
            for (int hh = 0; hh < 2; ++hh) {
              const int d_i = 16 * w + 8 * rr + g_m, v = 32 * ct + 16 * pp + 8 * hh + 2 * t_m;
              *reinterpret_cast<__half2*>(S0h + pf_gch6_a128(d_i, v)) =
                  pf_gch6_cvt2(Sa_p[rr][ct].m[pp][2 * hh], Sa_p[rr][ct].m[pp][2 * hh + 1], fl, 2u);
            }
    }
#else
    float Ua[2][8];
    {
      float Wa[2][8];
#pragma unroll
      for (int e = 0; e < 8; ++e) { Ua[0][e] = 0.0f; Ua[1][e] = 0.0f; Wa[0][e] = 0.0f; Wa[1][e] = 0.0f; }
#pragma unroll
      for (int ks = 0; ks < CH / 4; ++ks) {
        const uint2 at = pf_gch6_l32(Tp, rb * 8 + jj, ks * 4), au = pf_gch6_l32(Tpp, rb * 8 + jj, ks * 4);
#pragma unroll
        for (int x = 0; x < 2; ++x) {
          const int n0 = (cb0 + x) * 32 + qp * 8 + 4 * hi;
          pf_gch6_mma_row_row(Wa[x], at, pf_gch6_l128(Kh, ks * 4 + l4, n0));
          pf_gch6_mma_row_row(Ua[x], au, pf_gch6_l128(Vh, ks * 4 + l4, n0));
        }
      }
#pragma unroll
      for (int x = 0; x < 2; ++x)
#pragma unroll
        for (int e = 0; e < 8; e += 2) {
          const int i = rb * 8 + crow + 2 * ((e >> 1) & 1), d_i = (cb0 + x) * 32 + qp * 8 + ccol + 4 * (e >> 2);
          *reinterpret_cast<__half2*>(Wh + pf_gch6_a128(i, d_i)) = pf_gch6_cvt2(Wa[x][e], Wa[x][e + 1], fl, 8u);
        }
    }
    __syncthreads();

    // ---- phase 6: U = U0 - W S0 -> Uh (Vh's space), Udh
    {
      float Xa[2][8];
#pragma unroll
      for (int e = 0; e < 8; ++e) { Xa[0][e] = 0.0f; Xa[1][e] = 0.0f; }
#pragma unroll 8
      for (int ks = 0; ks < S_ / 4; ++ks) {
        const uint2 a = pf_gch6_l128(Wh, rb * 8 + jj, ks * 4);
        pf_gch6_mma_row_row(Xa[0], a, pf_gch6_l128(S0h, ks * 4 + l4, cb0 * 32 + qp * 8 + 4 * hi));
        pf_gch6_mma_row_row(Xa[1], a, pf_gch6_l128(S0h, ks * 4 + l4, cb0 * 32 + 32 + qp * 8 + 4 * hi));
      }
#pragma unroll
      for (int x = 0; x < 2; ++x)
#pragma unroll
        for (int e = 0; e < 8; e += 2) {
          const int i = rb * 8 + crow + 2 * ((e >> 1) & 1), v = (cb0 + x) * 32 + qp * 8 + ccol + 4 * (e >> 2);
          const float u0 = Ua[x][e] - Xa[x][e], u1 = Ua[x][e + 1] - Xa[x][e + 1];
          *reinterpret_cast<__half2*>(Uh + pf_gch6_a128(i, v)) = pf_gch6_cvt2(u0, u1, fl, 4u);
          const float dc = dcv[i];
          *reinterpret_cast<__half2*>(Udh + pf_gch6_a128(i, v)) = pf_gch6_cvt2(u0 * dc, u1 * dc, fl, 4u);
        }
    }
    __syncthreads();

    // ---- phase 7: O += P U; the outputs
#pragma unroll
    for (int ks = 0; ks < CH / 4; ++ks) {
      const uint2 a = pf_gch6_l32(Pm, rb * 8 + jj, ks * 4);
      pf_gch6_mma_row_row(Oa[0], a, pf_gch6_l128(Uh, ks * 4 + l4, cb0 * 32 + qp * 8 + 4 * hi));
      pf_gch6_mma_row_row(Oa[1], a, pf_gch6_l128(Uh, ks * 4 + l4, cb0 * 32 + 32 + qp * 8 + 4 * hi));
    }
#pragma unroll
    for (int x = 0; x < 2; ++x)
#pragma unroll
      for (int e = 0; e < 8; e += 2) {
        const int t = rb * 8 + crow + 2 * ((e >> 1) & 1), v = (cb0 + x) * 32 + qp * 8 + ccol + 4 * (e >> 2);
        if (t < nt) {
          if (!isfinite(Oa[x][e]) || !isfinite(Oa[x][e + 1])) fl |= 8u;
          *reinterpret_cast<float2*>(oc + ((t0 + t) * HV + head) * S_ + v) = make_float2(Oa[x][e], Oa[x][e + 1]);
        }
      }

    // ---- phase 8: S = gamma_C S + K^T Ud (rows 16 w.., 2 A fragments x 4 B fragments)
    {
      const float gcv = misc[0];
#pragma unroll
      for (int rr = 0; rr < 2; ++rr)
#pragma unroll
        for (int ct = 0; ct < 4; ++ct)
#pragma unroll
          for (int e = 0; e < 8; ++e) Sa[rr][ct][e] *= gcv;
#pragma unroll
      for (int ks = 0; ks < CH / 4; ++ks) {
        const uint2 a0 = pf_gch6_l128(Kh, ks * 4 + l4, 16 * w + 4 * hi), a1 = pf_gch6_l128(Kh, ks * 4 + l4, 16 * w + 8 + 4 * hi);
#pragma unroll
        for (int ct = 0; ct < 4; ++ct) {
          const uint2 b = pf_gch6_l128(Udh, ks * 4 + l4, ct * 32 + qp * 8 + 4 * hi);
          pf_gch6_mma_col_row(Sa[0][ct], a0, b);
          pf_gch6_mma_col_row(Sa[1][ct], a1, b);
        }
      }
#pragma unroll
      for (int rr = 0; rr < 2; ++rr)
#pragma unroll
        for (int ct = 0; ct < 4; ++ct)
#pragma unroll
          for (int e = 0; e < 8; e += 2) {
            const int d_i = 16 * w + 8 * rr + crow + 2 * ((e >> 1) & 1), v = 32 * ct + 8 * qp + ccol + 4 * (e >> 2);
            *reinterpret_cast<__half2*>(S0h + pf_gch6_a128(d_i, v)) = pf_gch6_cvt2(Sa[rr][ct][e], Sa[rr][ct][e + 1], fl, 2u);
          }
    }
#endif
    __syncthreads();
  }

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
#pragma unroll
  for (int rr = 0; rr < 2; ++rr)
#pragma unroll
    for (int ct = 0; ct < 4; ++ct)
#pragma unroll
      for (int pp = 0; pp < 2; ++pp)
#pragma unroll
        for (int hh = 0; hh < 2; ++hh) {
          const int d_i = 16 * w + 8 * rr + g_m, v = 32 * ct + 16 * pp + 8 * hh + 2 * t_m;
          const float s0 = Sa_p[rr][ct].m[pp][2 * hh], s1 = Sa_p[rr][ct].m[pp][2 * hh + 1];
          if (!(fabsf(s0) <= 65504.0f) || !(fabsf(s1) <= 65504.0f)) fl |= kPfFlagGdnOverflow;
          *reinterpret_cast<float2*>(S + d_i * S_ + v) = make_float2(s0, s1);
        }
#else
#pragma unroll
  for (int rr = 0; rr < 2; ++rr)
#pragma unroll
    for (int ct = 0; ct < 4; ++ct)
#pragma unroll
      for (int e = 0; e < 8; e += 2) {
        const int d_i = 16 * w + 8 * rr + crow + 2 * ((e >> 1) & 1), v = 32 * ct + 8 * qp + ccol + 4 * (e >> 2);
        if (!(fabsf(Sa[rr][ct][e]) <= 65504.0f) || !(fabsf(Sa[rr][ct][e + 1]) <= 65504.0f)) fl |= kPfFlagGdnOverflow;
        *reinterpret_cast<float2*>(S + d_i * S_ + v) = make_float2(Sa[rr][ct][e], Sa[rr][ct][e + 1]);
      }
#endif
  if (fl && flag != nullptr) atomicOr(flag, kPfFlagGdnOverflow);
}
[[maybe_unused]] static __global__ void __launch_bounds__(256, 1) pf_gdn_gch6_kernel(const PfGroup* groups, const RequestSlot* slots, Pools p, int gl,
                                                             const float* conv_out, const float* a_in, const float* b_in,
                                                             const float* A, const float* dt_bias, Dims d, float* o_out,
                                                             int gch_min, unsigned* flag = nullptr) {
  pf_gdn_gch6_impl<16, 48, 10240>(groups, slots, p, gl, conv_out, a_in, b_in, A, dt_bias, d, o_out, gch_min, flag);
}
[[maybe_unused]] static __global__ void __launch_bounds__(256, 1) pf_gdn_gch6_q4_kernel(const PfGroup* groups, const RequestSlot* slots, Pools p, int gl,
                                                             const float* conv_out, const float* a_in, const float* b_in,
                                                             const float* A, const float* dt_bias, Dims d, float* o_out,
                                                             int gch_min, unsigned* flag = nullptr) {
  pf_gdn_gch6_impl<16, 32, 8192>(groups, slots, p, gl, conv_out, a_in, b_in, A, dt_bias, d, o_out, gch_min, flag);
}
[[maybe_unused]] static __global__ void __launch_bounds__(256, 1) pf_gdn_gch6_q4_tp2_kernel(const PfGroup* groups, const RequestSlot* slots, Pools p, int gl,
                                                             const float* conv_out, const float* a_in, const float* b_in,
                                                             const float* A, const float* dt_bias, Dims d, float* o_out,
                                                             int gch_min, unsigned* flag = nullptr) {
  pf_gdn_gch6_impl<8, 16, 4096>(groups, slots, p, gl, conv_out, a_in, b_in, A, dt_bias, d, o_out, gch_min, flag);
}
[[maybe_unused]] static __global__ void __launch_bounds__(256, 1) pf_gdn_gch6_q4_tp4_kernel(const PfGroup* groups, const RequestSlot* slots, Pools p, int gl,
                                                             const float* conv_out, const float* a_in, const float* b_in,
                                                             const float* A, const float* dt_bias, Dims d, float* o_out,
                                                             int gch_min, unsigned* flag = nullptr) {
  pf_gdn_gch6_impl<4, 8, 2048>(groups, slots, p, gl, conv_out, a_in, b_in, A, dt_bias, d, o_out, gch_min, flag);
}

__device__ __forceinline__ int pf_gch6_a64(int r, int k) {
  return r * 64 + ((((k >> 2) ^ pf_gch6_sw128(r)) << 2) | (k & 3));
}
__device__ __forceinline__ uint2 pf_gch6_l64(const __half* b, int r, int k) {
  return *reinterpret_cast<const uint2*>(b + pf_gch6_a64(r, k));
}

// Compact-smem GDN 32-token chunk prefill kernel (43,776 B <= 44 KB dynamic shared memory):
// Rescues GPUs with < 84.9 KB dynamic shared memory (sm_75 Turing 64 KB, sm_61 Pascal 48 KB) from the per-token
// barrier recurrence loop by tiling V / S0 / O across two 64-column passes while keeping Sa[2][4][8] in registers.
template <int HK, int HV, int CC>
__device__ __forceinline__ void pf_gdn_gch_compact_impl(
    const PfGroup* groups, const RequestSlot* slots, Pools p, int gl,
    const float* conv_out, const float* a_in, const float* b_in,
    const float* A, const float* dt_bias, Dims d, float* o_out,
    int gch_min, unsigned* flag) {
  constexpr int S_ = 128, CH = 32, NW = 8, NTH = NW * 32;
  const PfGroup g = groups[blockIdx.y];
  if (g.n < gch_min || g.n <= 0) return;
  const int64_t T = g.n;

  extern __shared__ __align__(16) unsigned char sm[];
  __half* Kh = reinterpret_cast<__half*>(sm);             // [32][128]  8,192 B
  __half* QhWh = Kh + 4096;                               // [32][128]  8,192 B (Qh in Steps A-D, Wh in Steps E-F)
  __half* S0h = QhWh + 4096;                              // [128][64] 16,384 B (aliases Af [32][36] 4,608 B in Steps B-C)
  float* Af = reinterpret_cast<float*>(S0h);
  __half* Pm = S0h + 8192;                                // [32][32]   2,048 B
  __half* Tp = Pm + 1024;                                 // [32][32]   2,048 B
  __half* Tpp = Tp + 1024;                                // [32][32]   2,048 B
  __half* VhUh = Tpp + 1024;                              // [32][64]   4,096 B (Vh -> Uh -> Udh per 64-col pass)
  float* lg = reinterpret_cast<float*>(VhUh + 2048);      // [6][32]      768 B
  float* gam = lg + 32;
  float* dcv = gam + 32;
  float* bet = dcv + 32;
  float* bg = bet + 32;
  float* misc = bg + 32;

  const int head = blockIdx.x, qh = head % HK;
  const int tid = threadIdx.x, lane = tid & 31, w = tid >> 5;
  const int qp = (lane >> 2) & 3, l4 = lane & 3, hi = lane >> 4, jj = l4 + 4 * hi;
  const int crow = (lane & 1) + 4 * hi, ccol = lane & 2;
  const int rb = w & 3, w_hi = w >> 2, cb0 = 2 * w_hi;
  unsigned fl = 0;

  const RequestSlot rs = slots[g.req];
  float* S = p.gdn_state + ((static_cast<int64_t>(rs.state) * p.n_gdn + gl) * d.v_heads + head) * d.kd * d.vd;
  const float* h = conv_out + static_cast<int64_t>(g.first) * CC;
  const float* a_grp = a_in + static_cast<int64_t>(g.first) * HV;
  const float* b_grp = b_in + static_cast<int64_t>(g.first) * HV;
  float* oc = o_out + static_cast<int64_t>(g.first) * HV * S_;
  const float Ah = A[head], dtb = dt_bias[head];

  float Sa[2][4][8];
#pragma unroll
  for (int rr = 0; rr < 2; ++rr)
#pragma unroll
    for (int ct = 0; ct < 4; ++ct)
#pragma unroll
      for (int e = 0; e < 8; e += 2) {
        const int d_i = 16 * w + 8 * rr + crow + 2 * ((e >> 1) & 1), v = 32 * ct + 8 * qp + ccol + 4 * (e >> 2);
        const float2 x = *reinterpret_cast<const float2*>(S + d_i * S_ + v);
        Sa[rr][ct][e] = x.x;
        Sa[rr][ct][e + 1] = x.y;
      }

  const int64_t nch = (T + CH - 1) / CH;
  for (int64_t c = 0; c < nch; ++c) {
    const int64_t t0 = c * CH;
    const int nt = static_cast<int>(T - t0 < CH ? T - t0 : CH);
#pragma unroll
    for (int u = 0; u < 8; ++u) {
      const int idx = tid + NTH * u, part = idx >> 10, rem = idx & 1023, t = rem >> 5, d4 = rem & 31;
      const float4 x = t < nt ? *reinterpret_cast<const float4*>(h + (t0 + t) * CC + part * HK * S_ + qh * S_ + d4 * 4)
                              : make_float4(0.f, 0.f, 0.f, 0.f);
      *reinterpret_cast<uint2*>((part ? Kh : QhWh) + pf_gch6_a128(t, d4 * 4)) =
          make_uint2(pf_gch6_h2u(__floats2half2_rn(x.x, x.y)), pf_gch6_h2u(__floats2half2_rn(x.z, x.w)));
    }
    if (w == 0) {
      float pg = 0.0f, pb = 0.0f;
      if (lane < nt) {
        const float av = a_grp[(t0 + lane) * HV + head] + dtb;
        const float sp = av > 20.f ? av : log1pf(expf(av));
        pg = Ah * sp;
        pb = sigmoid_f(b_grp[(t0 + lane) * HV + head]);
      }
      float x = pg;
#pragma unroll
      for (int o = 1; o < 32; o <<= 1) {
        const float y = __shfl_up_sync(0xffffffffu, x, o);
        if (lane >= o) x += y;
      }
      const float lgc = __shfl_sync(0xffffffffu, x, 31);
      const float gm = __expf(x);
      lg[lane] = x;
      gam[lane] = gm;
      dcv[lane] = __expf(lgc - x);
      bet[lane] = pb;
      bg[lane] = pb * gm;
      if (lane == 0) misc[0] = __expf(lgc);
    }
    __syncthreads();

    // K K^T -> Af (aliased in S0h) and Q K^T -> Pm
    {
      const __half* Ab = w < 4 ? Kh : QhWh;
      float acc[8];
#pragma unroll
      for (int e = 0; e < 8; ++e) acc[e] = 0.0f;
#pragma unroll 8
      for (int ks = 0; ks < S_ / 4; ++ks) {
        pf_gch6_mma_row_col(acc, pf_gch6_l128(Ab, rb * 8 + jj, ks * 4), pf_gch6_l128(Kh, qp * 8 + jj, ks * 4));
      }
#pragma unroll
      for (int e = 0; e < 8; e += 2) {
        const int i = rb * 8 + crow + 2 * ((e >> 1) & 1), j = qp * 8 + ccol + 4 * (e >> 2);
        const float li = lg[i];
        if (w < 4) {
          Af[i * 36 + j] = j < i ? bet[i] * __expf(li - lg[j]) * acc[e] : 0.0f;
          Af[i * 36 + j + 1] = j + 1 < i ? bet[i] * __expf(li - lg[j + 1]) * acc[e + 1] : 0.0f;
        } else {
          const float p0 = j <= i ? __expf(li - lg[j]) * acc[e] : 0.0f;
          const float p1 = j + 1 <= i ? __expf(li - lg[j + 1]) * acc[e + 1] : 0.0f;
          *reinterpret_cast<__half2*>(Pm + pf_gch6_a32(i, j)) = __floats2half2_rn(p0, p1);
        }
      }
    }
    __syncthreads();

    // T = (I + A)^-1 (warp 7) -> Tp, Tpp; Af is dead after this barrier
    if (w == NW - 1) {
      float tc[CH];
#pragma unroll
      for (int i = 0; i < CH; ++i) {
        float s0 = i == lane ? 1.0f : 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
#pragma unroll
        for (int j = 0; j < i; ++j) {
          const float a = Af[i * 36 + j];
          if ((j & 3) == 0) s0 = fmaf(-a, tc[j], s0);
          else if ((j & 3) == 1) s1 = fmaf(-a, tc[j], s1);
          else if ((j & 3) == 2) s2 = fmaf(-a, tc[j], s2);
          else s3 = fmaf(-a, tc[j], s3);
        }
        tc[i] = (s0 + s1) + (s2 + s3);
      }
      const float sbg = bg[lane], sb = bet[lane];
#pragma unroll
      for (int i = 0; i < CH; ++i) {
        Tp[pf_gch6_a32(i, lane)] = __float2half_rn(tc[i] * sbg);
        Tpp[pf_gch6_a32(i, lane)] = __float2half_rn(tc[i] * sb);
      }
    }
    __syncthreads();

    // O_inter = gam * (Qh * S0) across the two 64-col halves (Qh in QhWh is dead after this loop)
    float Oa[2][8];
    for (int vh = 0; vh < 2; ++vh) {
#pragma unroll
      for (int e = 0; e < 8; ++e) Oa[vh][e] = 0.0f;
#pragma unroll
      for (int rr = 0; rr < 2; ++rr)
#pragma unroll
        for (int cs = 0; cs < 2; ++cs)
#pragma unroll
          for (int e = 0; e < 8; e += 2) {
            const int d_i = 16 * w + 8 * rr + crow + 2 * ((e >> 1) & 1);
            const int vl = 32 * cs + 8 * qp + ccol + 4 * (e >> 2);
            *reinterpret_cast<__half2*>(S0h + pf_gch6_a64(d_i, vl)) =
                pf_gch6_cvt2(Sa[rr][2 * vh + cs][e], Sa[rr][2 * vh + cs][e + 1], fl, 2u);
          }
      __syncthreads();
#pragma unroll 8
      for (int ks = 0; ks < S_ / 4; ++ks) {
        const uint2 aq = pf_gch6_l128(QhWh, rb * 8 + jj, ks * 4);
        pf_gch6_mma_row_row(Oa[vh], aq, pf_gch6_l64(S0h, ks * 4 + l4, w_hi * 32 + qp * 8 + 4 * hi));
      }
#pragma unroll
      for (int e = 0; e < 8; ++e) {
        Oa[vh][e] *= gam[rb * 8 + crow + 2 * ((e >> 1) & 1)];
      }
      __syncthreads();
    }

    // W = Tp * Kh -> Wh (stored in QhWh)
    {
      float Wa[2][8];
#pragma unroll
      for (int e = 0; e < 8; ++e) { Wa[0][e] = 0.0f; Wa[1][e] = 0.0f; }
#pragma unroll
      for (int ks = 0; ks < CH / 4; ++ks) {
        const uint2 at = pf_gch6_l32(Tp, rb * 8 + jj, ks * 4);
#pragma unroll
        for (int x = 0; x < 2; ++x) {
          pf_gch6_mma_row_row(Wa[x], at, pf_gch6_l128(Kh, ks * 4 + l4, (cb0 + x) * 32 + qp * 8 + 4 * hi));
        }
      }
#pragma unroll
      for (int x = 0; x < 2; ++x)
#pragma unroll
        for (int e = 0; e < 8; e += 2) {
          const int i = rb * 8 + crow + 2 * ((e >> 1) & 1), d_i = (cb0 + x) * 32 + qp * 8 + ccol + 4 * (e >> 2);
          *reinterpret_cast<__half2*>(QhWh + pf_gch6_a128(i, d_i)) = pf_gch6_cvt2(Wa[x][e], Wa[x][e + 1], fl, 8u);
        }
    }
    __syncthreads();

    // Two 64-column passes over V, U, O, and state update S
    const float gcv = misc[0];
    for (int vh = 0; vh < 2; ++vh) {
#pragma unroll
      for (int rr = 0; rr < 2; ++rr)
#pragma unroll
        for (int cs = 0; cs < 2; ++cs)
#pragma unroll
          for (int e = 0; e < 8; e += 2) {
            const int d_i = 16 * w + 8 * rr + crow + 2 * ((e >> 1) & 1);
            const int vl = 32 * cs + 8 * qp + ccol + 4 * (e >> 2);
            *reinterpret_cast<__half2*>(S0h + pf_gch6_a64(d_i, vl)) =
                pf_gch6_cvt2(Sa[rr][2 * vh + cs][e], Sa[rr][2 * vh + cs][e + 1], fl, 2u);
          }
#pragma unroll
      for (int u = 0; u < 2; ++u) {
        const int idx = tid + NTH * u, t = idx >> 4, d4 = idx & 15;
        const float4 x = t < nt ? *reinterpret_cast<const float4*>(h + (t0 + t) * CC + 2 * HK * S_ + head * S_ + 64 * vh + d4 * 4)
                                : make_float4(0.f, 0.f, 0.f, 0.f);
        *reinterpret_cast<uint2*>(VhUh + pf_gch6_a64(t, d4 * 4)) =
            make_uint2(pf_gch6_h2u(pf_gch6_cvt2(x.x, x.y, fl, 1u)), pf_gch6_h2u(pf_gch6_cvt2(x.z, x.w, fl, 1u)));
      }
      __syncthreads();

      float Ua[8], Xa[8], u_reg[8];
#pragma unroll
      for (int e = 0; e < 8; ++e) { Ua[e] = 0.0f; Xa[e] = 0.0f; }
      const int n0_loc = w_hi * 32 + qp * 8 + 4 * hi;
#pragma unroll
      for (int ks = 0; ks < CH / 4; ++ks) {
        pf_gch6_mma_row_row(Ua, pf_gch6_l32(Tpp, rb * 8 + jj, ks * 4), pf_gch6_l64(VhUh, ks * 4 + l4, n0_loc));
      }
#pragma unroll 8
      for (int ks = 0; ks < S_ / 4; ++ks) {
        pf_gch6_mma_row_row(Xa, pf_gch6_l128(QhWh, rb * 8 + jj, ks * 4), pf_gch6_l64(S0h, ks * 4 + l4, n0_loc));
      }
#pragma unroll
      for (int e = 0; e < 8; ++e) u_reg[e] = Ua[e] - Xa[e];
      __syncthreads();

#pragma unroll
      for (int e = 0; e < 8; e += 2) {
        const int i = rb * 8 + crow + 2 * ((e >> 1) & 1), vl = w_hi * 32 + qp * 8 + ccol + 4 * (e >> 2);
        *reinterpret_cast<__half2*>(VhUh + pf_gch6_a64(i, vl)) = pf_gch6_cvt2(u_reg[e], u_reg[e + 1], fl, 4u);
      }
      __syncthreads();

#pragma unroll
      for (int ks = 0; ks < CH / 4; ++ks) {
        pf_gch6_mma_row_row(Oa[vh], pf_gch6_l32(Pm, rb * 8 + jj, ks * 4), pf_gch6_l64(VhUh, ks * 4 + l4, n0_loc));
      }
#pragma unroll
      for (int e = 0; e < 8; e += 2) {
        const int t = rb * 8 + crow + 2 * ((e >> 1) & 1), vl = w_hi * 32 + qp * 8 + ccol + 4 * (e >> 2);
        if (t < nt) {
          if (!isfinite(Oa[vh][e]) || !isfinite(Oa[vh][e + 1])) fl |= 8u;
          *reinterpret_cast<float2*>(oc + ((t0 + t) * HV + head) * S_ + 64 * vh + vl) = make_float2(Oa[vh][e], Oa[vh][e + 1]);
        }
      }
      __syncthreads();

#pragma unroll
      for (int e = 0; e < 8; e += 2) {
        const int i = rb * 8 + crow + 2 * ((e >> 1) & 1), vl = w_hi * 32 + qp * 8 + ccol + 4 * (e >> 2);
        const float dc = dcv[i];
        *reinterpret_cast<__half2*>(VhUh + pf_gch6_a64(i, vl)) = pf_gch6_cvt2(u_reg[e] * dc, u_reg[e + 1] * dc, fl, 4u);
      }
      __syncthreads();

#pragma unroll
      for (int rr = 0; rr < 2; ++rr)
#pragma unroll
        for (int cs = 0; cs < 2; ++cs)
#pragma unroll
          for (int e = 0; e < 8; ++e) Sa[rr][2 * vh + cs][e] *= gcv;
#pragma unroll
      for (int ks = 0; ks < CH / 4; ++ks) {
        const uint2 a0 = pf_gch6_l128(Kh, ks * 4 + l4, 16 * w + 4 * hi);
        const uint2 a1 = pf_gch6_l128(Kh, ks * 4 + l4, 16 * w + 8 + 4 * hi);
#pragma unroll
        for (int cs = 0; cs < 2; ++cs) {
          const uint2 b = pf_gch6_l64(VhUh, ks * 4 + l4, cs * 32 + qp * 8 + 4 * hi);
          pf_gch6_mma_col_row(Sa[0][2 * vh + cs], a0, b);
          pf_gch6_mma_col_row(Sa[1][2 * vh + cs], a1, b);
        }
      }
      __syncthreads();
    }
  }

#pragma unroll
  for (int rr = 0; rr < 2; ++rr)
#pragma unroll
    for (int ct = 0; ct < 4; ++ct)
#pragma unroll
      for (int e = 0; e < 8; e += 2) {
        const int d_i = 16 * w + 8 * rr + crow + 2 * ((e >> 1) & 1), v = 32 * ct + 8 * qp + ccol + 4 * (e >> 2);
        if (!(fabsf(Sa[rr][ct][e]) <= 65504.0f) || !(fabsf(Sa[rr][ct][e + 1]) <= 65504.0f)) fl |= kPfFlagGdnOverflow;
        *reinterpret_cast<float2*>(S + d_i * S_ + v) = make_float2(Sa[rr][ct][e], Sa[rr][ct][e + 1]);
      }
  if (fl && flag != nullptr) atomicOr(flag, kPfFlagGdnOverflow);
}
[[maybe_unused]] static __global__ void __launch_bounds__(256, 1) pf_gdn_gch_compact_kernel(
    const PfGroup* groups, const RequestSlot* slots, Pools p, int gl,
    const float* conv_out, const float* a_in, const float* b_in,
    const float* A, const float* dt_bias, Dims d, float* o_out,
    int gch_min, unsigned* flag = nullptr) {
  pf_gdn_gch_compact_impl<16, 48, 10240>(groups, slots, p, gl, conv_out, a_in, b_in, A, dt_bias, d, o_out, gch_min, flag);
}
[[maybe_unused]] static __global__ void __launch_bounds__(256, 1) pf_gdn_gch_compact_q4_kernel(
    const PfGroup* groups, const RequestSlot* slots, Pools p, int gl,
    const float* conv_out, const float* a_in, const float* b_in,
    const float* A, const float* dt_bias, Dims d, float* o_out,
    int gch_min, unsigned* flag = nullptr) {
  pf_gdn_gch_compact_impl<16, 32, 8192>(groups, slots, p, gl, conv_out, a_in, b_in, A, dt_bias, d, o_out, gch_min, flag);
}
[[maybe_unused]] static __global__ void __launch_bounds__(256, 1) pf_gdn_gch_compact_q4_tp2_kernel(
    const PfGroup* groups, const RequestSlot* slots, Pools p, int gl,
    const float* conv_out, const float* a_in, const float* b_in,
    const float* A, const float* dt_bias, Dims d, float* o_out,
    int gch_min, unsigned* flag = nullptr) {
  pf_gdn_gch_compact_impl<8, 16, 4096>(groups, slots, p, gl, conv_out, a_in, b_in, A, dt_bias, d, o_out, gch_min, flag);
}
[[maybe_unused]] static __global__ void __launch_bounds__(256, 1) pf_gdn_gch_compact_q4_tp4_kernel(
    const PfGroup* groups, const RequestSlot* slots, Pools p, int gl,
    const float* conv_out, const float* a_in, const float* b_in,
    const float* A, const float* dt_bias, Dims d, float* o_out,
    int gch_min, unsigned* flag = nullptr) {
  pf_gdn_gch_compact_impl<4, 8, 2048>(groups, slots, p, gl, conv_out, a_in, b_in, A, dt_bias, d, o_out, gch_min, flag);
}

// Device-gated snapshot + exact FP32 recurrence fallback when a chunked half-precision GDN pass detects fp16 overflow.
[[maybe_unused]] static __global__ void __launch_bounds__(256) pf_gdn_save_state_kernel(
    const PfGroup* groups, const RequestSlot* slots, Pools p, int gl, Dims d, int gch_min, float* bak, unsigned* gch_flag,
    unsigned force_flag = 0u) {
  if (blockIdx.x == 0 && blockIdx.y == 0 && threadIdx.x == 0 && gch_flag != nullptr) *gch_flag = force_flag;
  const PfGroup g = groups[blockIdx.y];
  if (g.n < gch_min || g.n <= 0 || bak == nullptr) return;
  const RequestSlot rs = slots[g.req];
  const int head = blockIdx.x;
  const float* S = p.gdn_state + ((static_cast<int64_t>(rs.state) * p.n_gdn + gl) * d.v_heads + head) * d.kd * d.vd;
  float* dst = bak + (static_cast<int64_t>(rs.state) * d.v_heads + head) * d.kd * d.vd;
  const int total = d.kd * d.vd;
  if ((total & 3) == 0) {
    const int n4 = total >> 2;
    const float4* S4 = reinterpret_cast<const float4*>(S);
    float4* dst4 = reinterpret_cast<float4*>(dst);
    for (int idx = threadIdx.x; idx < n4; idx += blockDim.x) dst4[idx] = S4[idx];
  } else {
    for (int idx = threadIdx.x; idx < total; idx += blockDim.x) dst[idx] = S[idx];
  }
}

[[maybe_unused]] static __global__ void __launch_bounds__(128) pf_gdn_fallback_loop_kernel(
    const PfGroup* groups, const RequestSlot* slots, Pools p, int gl,
    const float* conv_out, const float* a_in, const float* b_in,
    const float* A, const float* dt_bias, Dims d, float* o_out,
    int gch_min, const float* bak, const unsigned* gch_flag, unsigned* cum_flags, unsigned* gch_fallbacks = nullptr) {
  const unsigned fl = gch_flag ? *gch_flag : 0u;
  if (fl == 0u) return;
  if (blockIdx.x == 0 && blockIdx.y == 0 && blockIdx.z == 0 && threadIdx.x == 0 && threadIdx.y == 0) {
    if (bak != nullptr) {
      if (gch_fallbacks != nullptr) atomicAdd(gch_fallbacks, 1u);
    } else if (cum_flags != nullptr) {
      atomicOr(cum_flags, kPfFlagGdnOverflow);
    }
  }
  __shared__ float sk[128], sq[128];
  __shared__ float red[4][32];
  const int head = blockIdx.x, c0 = blockIdx.y * 32;
  const PfGroup g = groups[blockIdx.z];
  if (g.n < gch_min || g.n <= 0 || bak == nullptr) return;
  const int lc = threadIdx.x, rg = threadIdx.y, tid = rg * 32 + lc, col = c0 + lc;
  const RequestSlot rs = slots[g.req];
  const int kh = head % d.k_heads;
  const float* S0 = bak + (static_cast<int64_t>(rs.state) * d.v_heads + head) * d.kd * d.vd;
  float* S = p.gdn_state + ((static_cast<int64_t>(rs.state) * p.n_gdn + gl) * d.v_heads + head) * d.kd * d.vd;
  float s[32];
#pragma unroll
  for (int k = 0; k < 32; ++k) s[k] = S0[(rg * 32 + k) * d.vd + col];
  for (int t = 0; t < g.n; ++t) {
    const int r = g.first + t;
    const float* c = conv_out + static_cast<int64_t>(r) * d.conv_dim;
    __syncthreads();
    sq[tid] = c[kh * d.kd + tid];
    sk[tid] = c[d.k_heads * d.kd + kh * d.kd + tid];
    __syncthreads();
    const float v = c[2 * d.k_heads * d.kd + head * d.vd + col];
    const float beta = sigmoid_f(b_in[r * d.v_heads + head]);
    const float av = a_in[r * d.v_heads + head] + dt_bias[head];
    const float sp = av > 20.f ? av : log1pf(expf(av));
    const float decay = expf(A[head] * sp);
#pragma unroll
    for (int k = 0; k < 32; ++k) s[k] = s[k] * decay;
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
    __syncthreads();
    red[rg][lc] = o;
    __syncthreads();
    if (rg == 0) o_out[static_cast<int64_t>(r) * d.v_heads * d.vd + head * d.vd + col] = red[0][lc] + red[1][lc] + red[2][lc] + red[3][lc];
  }
#pragma unroll
  for (int k = 0; k < 32; ++k) S[(rg * 32 + k) * d.vd + col] = s[k];
}

// ---- GDN recurrence over a group's rows in order (S1 gdn_step_kernel, state in registers across the rows) --------
// grid (v_heads, vd / 32, groups), block (32, 4).
[[maybe_unused]] static __global__ void __launch_bounds__(128) pf_gdn_loop_kernel(const PfGroup* groups, const RequestSlot* slots, Pools p, int gl,
                                                          const float* conv_out, const float* a_in, const float* b_in,
                                                          const float* A, const float* dt_bias, Dims d, float* o_out,
                                                          int gch_min = 0) {
  __shared__ float sk[128], sq[128];
  __shared__ float red[4][32];
  const int head = blockIdx.x, c0 = blockIdx.y * 32;
  const PfGroup g = groups[blockIdx.z];
  if (gch_min > 0 && g.n >= gch_min) return;
  const int lc = threadIdx.x, rg = threadIdx.y, tid = rg * 32 + lc, col = c0 + lc;
  const RequestSlot rs = slots[g.req];
  const int kh = head % d.k_heads;
  float* S = p.gdn_state + ((static_cast<int64_t>(rs.state) * p.n_gdn + gl) * d.v_heads + head) * d.kd * d.vd;
  float s[32];
#pragma unroll
  for (int k = 0; k < 32; ++k) s[k] = S[(rg * 32 + k) * d.vd + col];
  for (int t = 0; t < g.n; ++t) {
    const int r = g.first + t;
    const float* c = conv_out + static_cast<int64_t>(r) * d.conv_dim;
    __syncthreads();  // previous step finished reading sq / sk / red
    sq[tid] = c[kh * d.kd + tid];
    sk[tid] = c[d.k_heads * d.kd + kh * d.kd + tid];
    __syncthreads();
    const float v = c[2 * d.k_heads * d.kd + head * d.vd + col];
    const float beta = sigmoid_f(b_in[r * d.v_heads + head]);
    const float av = a_in[r * d.v_heads + head] + dt_bias[head];
    const float sp = av > 20.f ? av : log1pf(expf(av));
    const float decay = expf(A[head] * sp);
#pragma unroll
    for (int k = 0; k < 32; ++k) s[k] = s[k] * decay;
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
    __syncthreads();
    red[rg][lc] = o;
    __syncthreads();
    if (rg == 0) o_out[static_cast<int64_t>(r) * d.v_heads * d.vd + head * d.vd + col] = red[0][lc] + red[1][lc] + red[2][lc] + red[3][lc];
  }
#pragma unroll
  for (int k = 0; k < 32; ++k) S[(rg * 32 + k) * d.vd + col] = s[k];
}

// ---- QSA prep over a chunk (S1 qsa_prep_kernel; raw keys of the block from the chunk rows, else the request's ring) -
template <bool KV_ONLY = false, KvMode KM = kDefaultKvMode>
__global__ void __launch_bounds__(256) pf_qsa_prep_kernel(const WindowHeader* hdr, const Row* rows, const int32_t* gfirst,
                                                          const RequestSlot* slots, Pools p, int ql, const float* qg,
                                                          const float* kin, const float* vin, const float* iq_in,
                                                          const float* rk_in, const float* q_norm, const float* k_norm,
                                                          const float* iq_norm, const float* ik_norm, const float* inv_freq,
                                                          Dims d, float* q_out, float* iq_out, int fast_fp32 = -1) {
  __shared__ float x[256];
  __shared__ float sh[32];
  const int r = blockIdx.y, b = KV_ONLY ? (blockIdx.x < d.kv_heads ? d.q_heads + blockIdx.x : d.q_heads + d.kv_heads + d.ix_heads) : blockIdx.x,
            i = threadIdx.x;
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
    if (pos % d.ix_ratio != d.ix_ratio - 1) return;
    const float* ring = p.raw_keys + (static_cast<int64_t>(rs.state) * p.n_qsa + ql) * 4 * d.ix_dim;
    const int pos0 = rows[gfirst[r]].pos;  // first position of this group in the launch
    if (i < d.ix_dim) {
      float s = 0.f;
      for (int t = 0; t < d.ix_ratio; ++t) {  // positions pos-3 .. pos in order (= ring slots 0..3 of the block)
        const int pt = pos - (d.ix_ratio - 1) + t;
        s += pt >= pos0 ? rk_in[static_cast<int64_t>(r - (pos - pt)) * d.ix_dim + i] : ring[t * d.ix_dim + i];
      }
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

template <bool KV_ONLY = false>
inline void launch_pf_qsa_prep(dim3 grid, cudaStream_t st, const WindowHeader* hdr, const Row* rows,
                               const int32_t* gfirst, const RequestSlot* slots, Pools p, int ql, const float* qg,
                               const float* kin, const float* vin, const float* iq_in, const float* rk_in,
                               const float* q_norm, const float* k_norm, const float* iq_norm, const float* ik_norm,
                               const float* inv_freq, Dims d, float* q_out, float* iq_out, int fast_fp32 = -1) {
  switch (p.kv_mode) {
    case KvMode::F16:
      pf_qsa_prep_kernel<KV_ONLY, KvMode::F16><<<grid, 256, 0, st>>>(hdr, rows, gfirst, slots, p, ql, qg, kin, vin, iq_in, rk_in, q_norm, k_norm, iq_norm, ik_norm, inv_freq, d, q_out, iq_out, fast_fp32);
      return;
    case KvMode::K32V16:
      pf_qsa_prep_kernel<KV_ONLY, KvMode::K32V16><<<grid, 256, 0, st>>>(hdr, rows, gfirst, slots, p, ql, qg, kin, vin, iq_in, rk_in, q_norm, k_norm, iq_norm, ik_norm, inv_freq, d, q_out, iq_out, fast_fp32);
      return;
    case KvMode::F32:
      pf_qsa_prep_kernel<KV_ONLY, KvMode::F32><<<grid, 256, 0, st>>>(hdr, rows, gfirst, slots, p, ql, qg, kin, vin, iq_in, rk_in, q_norm, k_norm, iq_norm, ik_norm, inv_freq, d, q_out, iq_out, fast_fp32);
      return;
    case KvMode::Int8:
      pf_qsa_prep_kernel<KV_ONLY, KvMode::Int8><<<grid, 256, 0, st>>>(hdr, rows, gfirst, slots, p, ql, qg, kin, vin, iq_in, rk_in, q_norm, k_norm, iq_norm, ik_norm, inv_freq, d, q_out, iq_out, fast_fp32);
      return;
    case KvMode::Q4:
      pf_qsa_prep_kernel<KV_ONLY, KvMode::Q4><<<grid, 256, 0, st>>>(hdr, rows, gfirst, slots, p, ql, qg, kin, vin, iq_in, rk_in, q_norm, k_norm, iq_norm, ik_norm, inv_freq, d, q_out, iq_out, fast_fp32);
      return;
    case KvMode::K16V8:
      pf_qsa_prep_kernel<KV_ONLY, KvMode::K16V8><<<grid, 256, 0, st>>>(hdr, rows, gfirst, slots, p, ql, qg, kin, vin, iq_in, rk_in, q_norm, k_norm, iq_norm, ik_norm, inv_freq, d, q_out, iq_out, fast_fp32);
      return;
    case KvMode::K8V4:
      pf_qsa_prep_kernel<KV_ONLY, KvMode::K8V4><<<grid, 256, 0, st>>>(hdr, rows, gfirst, slots, p, ql, qg, kin, vin, iq_in, rk_in, q_norm, k_norm, iq_norm, ik_norm, inv_freq, d, q_out, iq_out, fast_fp32);
      return;
  }
}
// raw key ring after the group: ring[p % 4] = raw key of p for the group's last (<= 4) positions
[[maybe_unused]] static __global__ void pf_qsa_ring_kernel(const PfGroup* groups, const RequestSlot* slots, Pools p, int ql, const float* rk_in, Dims d) {
  const PfGroup g = groups[blockIdx.x];
  const RequestSlot rs = slots[g.req];
  float* ring = p.raw_keys + (static_cast<int64_t>(rs.state) * p.n_qsa + ql) * 4 * d.ix_dim;
  const int i = threadIdx.x;
  if (i >= d.ix_dim) return;
  for (int t = max(0, g.n - 4); t < g.n; ++t) ring[((g.pos0 + t) % 4) * d.ix_dim + i] = rk_in[static_cast<int64_t>(g.first + t) * d.ix_dim + i];
}

// ---- VX_S4_MTP_BATCH: the MTP layer's prefix rows, K / V / pooled key only ------------------------------------------
// pf_qsa_prep_kernel's K / V and pooled-key parts for n rows of one request at positions pos0 .. pos0 + n - 1 (slot `slot`
// of `slots`): the arithmetic of S2's tree_qsa_prep_kernel<true> for certain rows (no query, no indexer query). Raw keys of
// positions before pos0 come from the request's ring. grid (kv_heads + 1, n), block 256.
template <KvMode KM = kDefaultKvMode>
__global__ void __launch_bounds__(256) pf_mtp_kv_prep_kernel(const RequestSlot* slots, int slot, int pos0, int n, Pools p, int ql,
                                                             const float* kin, const float* vin, const float* rk_in, const float* k_norm,
                                                             const float* ik_norm, const float* inv_freq, Dims d, int fast_fp32 = -1) {
  __shared__ float x[256];
  __shared__ float sh[32];
  const int r = blockIdx.y, b = blockIdx.x, i = threadIdx.x;
  if (r >= n) return;
  const RequestSlot rs = slots[slot];
  const int pos = pos0 + r;
  if (b < d.kv_heads) {
    x[i] = kin[static_cast<int64_t>(r) * d.kv_heads * d.hd + b * d.hd + i];
    __syncthreads();
    rmsnorm_smem(x, d.hd, k_norm, d.eps, sh);
    rope_smem_mrope(x, d.rot, pos, slot, p, inv_freq, fast_fp32);
    const int page_id = page_of(p.block_table[rs.kv_table + ql * d.max_pages + pos / d.page]);
    bool is_ram = false;
    const int64_t k = kv_index_tier(d, p, ql, page_id, pos % d.page, b, is_ram);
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
    const float v_in_val = vin[static_cast<int64_t>(r) * d.kv_heads * d.hd + b * d.hd + i];
    if constexpr (KvTypes<KM>::v_is_int8) {
      kvq8_store_row(p.v_tier_as<int8_t>(is_ram), p.v_scale_tier(is_ram), k, v_in_val, sh);
    } else if constexpr (KvTypes<KM>::v_is_q4) {
      (void)kvq4_store_row_nohad(p.v_tier_as<uint8_t>(is_ram), p.v_scale_u8_tier(is_ram), k, v_in_val);
    } else {
      using VT = typename KvTypes<KM>::v_t;
      kv_put(p.v_tier_as<VT>(is_ram)[k + i], v_in_val);
    }
    return;
  }
  if (pos % d.ix_ratio != d.ix_ratio - 1) return;
  const float* ring = p.raw_keys + (static_cast<int64_t>(rs.state) * p.n_qsa + ql) * 4 * d.ix_dim;
  if (i < d.ix_dim) {
    float s = 0.f;
    for (int t = 0; t < d.ix_ratio; ++t) {  // positions pos-3 .. pos in order (= ring slots 0..3 of the block)
      const int pt = pos - (d.ix_ratio - 1) + t;
      s += pt >= pos0 ? rk_in[static_cast<int64_t>(r - (pos - pt)) * d.ix_dim + i] : ring[t * d.ix_dim + i];
    }
    x[i] = s / static_cast<float>(d.ix_ratio);
  }
  __syncthreads();
  rmsnorm_smem(x, d.ix_dim, ik_norm, d.eps, sh);
  const int start = pos - (d.ix_ratio - 1);
  rope_smem_mrope(x, d.rot, start, slot, p, inv_freq, fast_fp32);
  const int blk = pos / d.ix_ratio;
  const int page_id = page_of(p.block_table[rs.kv_table + ql * d.max_pages + start / d.page]);
  const int per_page = d.page / d.ix_ratio;
  if (i < d.ix_dim) p.pooled[((static_cast<int64_t>(ql) * p.n_pages_total + page_id) * per_page + blk % per_page) * d.ix_dim + i] = x[i];
}

inline void launch_pf_mtp_kv_prep(dim3 grid, cudaStream_t st, const RequestSlot* slots, int slot, int pos0, int n,
                                  Pools p, int ql, const float* kin, const float* vin, const float* rk_in,
                                  const float* k_norm, const float* ik_norm, const float* inv_freq, Dims d, int fast_fp32 = -1) {
  switch (p.kv_mode) {
    case KvMode::F16:
      pf_mtp_kv_prep_kernel<KvMode::F16><<<grid, 256, 0, st>>>(slots, slot, pos0, n, p, ql, kin, vin, rk_in, k_norm, ik_norm, inv_freq, d, fast_fp32);
      return;
    case KvMode::K32V16:
      pf_mtp_kv_prep_kernel<KvMode::K32V16><<<grid, 256, 0, st>>>(slots, slot, pos0, n, p, ql, kin, vin, rk_in, k_norm, ik_norm, inv_freq, d, fast_fp32);
      return;
    case KvMode::F32:
      pf_mtp_kv_prep_kernel<KvMode::F32><<<grid, 256, 0, st>>>(slots, slot, pos0, n, p, ql, kin, vin, rk_in, k_norm, ik_norm, inv_freq, d, fast_fp32);
      return;
    case KvMode::Int8:
      pf_mtp_kv_prep_kernel<KvMode::Int8><<<grid, 256, 0, st>>>(slots, slot, pos0, n, p, ql, kin, vin, rk_in, k_norm, ik_norm, inv_freq, d, fast_fp32);
      return;
    case KvMode::Q4:
      pf_mtp_kv_prep_kernel<KvMode::Q4><<<grid, 256, 0, st>>>(slots, slot, pos0, n, p, ql, kin, vin, rk_in, k_norm, ik_norm, inv_freq, d, fast_fp32);
      return;
    case KvMode::K16V8:
      pf_mtp_kv_prep_kernel<KvMode::K16V8><<<grid, 256, 0, st>>>(slots, slot, pos0, n, p, ql, kin, vin, rk_in, k_norm, ik_norm, inv_freq, d, fast_fp32);
      return;
    case KvMode::K8V4:
      pf_mtp_kv_prep_kernel<KvMode::K8V4><<<grid, 256, 0, st>>>(slots, slot, pos0, n, p, ql, kin, vin, rk_in, k_norm, ik_norm, inv_freq, d, fast_fp32);
      return;
  }
}

inline cudaError_t preload_pf_kv_kernels(KvMode m) {
  cudaFuncAttributes fa{};
  switch (m) {
    case KvMode::F16: {
      const cudaError_t e = cudaFuncGetAttributes(&fa, reinterpret_cast<const void*>(&pf_mtp_kv_prep_kernel<KvMode::F16>));
      return e != cudaSuccess ? e : cudaFuncGetAttributes(&fa, reinterpret_cast<const void*>(&pf_qsa_prep_kernel<true, KvMode::F16>));
    }
    case KvMode::K32V16: {
      const cudaError_t e = cudaFuncGetAttributes(&fa, reinterpret_cast<const void*>(&pf_mtp_kv_prep_kernel<KvMode::K32V16>));
      return e != cudaSuccess ? e : cudaFuncGetAttributes(&fa, reinterpret_cast<const void*>(&pf_qsa_prep_kernel<true, KvMode::K32V16>));
    }
    case KvMode::F32: {
      const cudaError_t e = cudaFuncGetAttributes(&fa, reinterpret_cast<const void*>(&pf_mtp_kv_prep_kernel<KvMode::F32>));
      return e != cudaSuccess ? e : cudaFuncGetAttributes(&fa, reinterpret_cast<const void*>(&pf_qsa_prep_kernel<true, KvMode::F32>));
    }
    case KvMode::Int8: {
      const cudaError_t e = cudaFuncGetAttributes(&fa, reinterpret_cast<const void*>(&pf_mtp_kv_prep_kernel<KvMode::Int8>));
      return e != cudaSuccess ? e : cudaFuncGetAttributes(&fa, reinterpret_cast<const void*>(&pf_qsa_prep_kernel<true, KvMode::Int8>));
    }
    case KvMode::Q4: {
      const cudaError_t e = cudaFuncGetAttributes(&fa, reinterpret_cast<const void*>(&pf_mtp_kv_prep_kernel<KvMode::Q4>));
      return e != cudaSuccess ? e : cudaFuncGetAttributes(&fa, reinterpret_cast<const void*>(&pf_qsa_prep_kernel<true, KvMode::Q4>));
    }
    case KvMode::K16V8: {
      const cudaError_t e = cudaFuncGetAttributes(&fa, reinterpret_cast<const void*>(&pf_mtp_kv_prep_kernel<KvMode::K16V8>));
      return e != cudaSuccess ? e : cudaFuncGetAttributes(&fa, reinterpret_cast<const void*>(&pf_qsa_prep_kernel<true, KvMode::K16V8>));
    }
    case KvMode::K8V4: {
      const cudaError_t e = cudaFuncGetAttributes(&fa, reinterpret_cast<const void*>(&pf_mtp_kv_prep_kernel<KvMode::K8V4>));
      return e != cudaSuccess ? e : cudaFuncGetAttributes(&fa, reinterpret_cast<const void*>(&pf_qsa_prep_kernel<true, KvMode::K8V4>));
    }
  }
  return cudaErrorInvalidValue;
}
// the request's raw-key ring after those rows: ring[p % 4] = raw key of p for their last (<= 4) positions
[[maybe_unused]] static __global__ void pf_mtp_ring_kernel(const RequestSlot* slots, int slot, int pos0, int n, Pools p, int ql, const float* rk_in, Dims d) {
  float* ring = p.raw_keys + (static_cast<int64_t>(slots[slot].state) * p.n_qsa + ql) * 4 * d.ix_dim;
  for (int i = threadIdx.x; i < d.ix_dim; i += blockDim.x)
    for (int t = max(0, n - 4); t < n; ++t) ring[((pos0 + t) % 4) * d.ix_dim + i] = rk_in[static_cast<int64_t>(t) * d.ix_dim + i];
}

// ---- indexer block scores for a tile of query rows, bits as S1 qsa_scores_kernel -------------------------------------
// score(r, b) = sum_h max(0, iq_h . pooled_b) / sqrt(ix_dim): per head the 32 lane partials t_l (fmul + 3 fmaf over
// dims 4l .. 4l + 3) are combined in the xor-butterfly tree of group_sum<32> (pairs l, l ^ 16, then ^ 8, ^ 4, ^ 2, ^ 1;
// IEEE addition commutes, so every lane of the butterfly holds this one value). Rows of one request per launch.
// grid (ceil(nb_max / 64), ceil(R / 16)), block 256, dynamic smem kPfScoreSmem. scores[r_local * stride + b].
inline constexpr int kPfQS = 516;   // padded row stride (floats) of the query tile: 4 heads x 128 + 4
inline constexpr int kPfKS = 132;   // padded block stride of the key tile
inline constexpr size_t pf_score_smem(int bk) { return static_cast<size_t>(16 * kPfQS + bk * kPfKS) * sizeof(float); }
inline constexpr size_t kPfScoreSmem = pf_score_smem(64);
__device__ __forceinline__ float pf_tree32(const float (&t)[32]) {
  float a[16], b[8], c[4];
#pragma unroll
  for (int j = 0; j < 16; ++j) a[j] = t[j] + t[j + 16];
#pragma unroll
  for (int j = 0; j < 8; ++j) b[j] = a[j] + a[j + 8];
#pragma unroll
  for (int j = 0; j < 4; ++j) c[j] = b[j] + b[j + 4];
  const float d0 = c[0] + c[2], d1 = c[1] + c[3];
  return d0 + d1;
}
template <int BK = 64>
__global__ void __launch_bounds__(256) pf_qsa_scores_kernel(const Row* rows, int n_rows, const RequestSlot* slots, Pools p, int ql,
                                                            const float* iq, Dims d, float* scores, int64_t stride,
                                                            const int32_t* need = nullptr) {
  extern __shared__ float pf_sm[];
  float* qs = pf_sm;                // [16][kPfQS]
  float* ks = pf_sm + 16 * kPfQS;  // [BK][kPfKS]
  const int tid = threadIdx.x;
  const int r0 = blockIdx.y * 16, b0 = blockIdx.x * BK;
  const int req = rows[min(r0, n_rows - 1)].req;
  const RequestSlot rs = slots[req];
  int nb_tile = 0;  // largest block count among the tile's rows (that need scores: all, or need[r] set)
  for (int k = 0; k < 16 && r0 + k < n_rows; ++k)
    if (!need || need[r0 + k]) nb_tile = max(nb_tile, (rows[r0 + k].pos + 1) / d.ix_ratio);
  if (b0 >= nb_tile) return;
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
  for (int u = tid; u < 16 * 128; u += 256) {  // 16 rows x 4 heads x 128, as float4 via cp.async.cg
    const int rr = u / 128, c4 = u % 128;
    const uint32_t sm_addr = static_cast<uint32_t>(__cvta_generic_to_shared(qs + rr * kPfQS + 4 * c4));
    const float* g_ptr = iq + static_cast<int64_t>(r0 + rr) * d.ix_heads * d.ix_dim + 4 * c4;
    const int src_sz = (r0 + rr < n_rows) ? 16 : 0;
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" :: "r"(sm_addr), "l"(g_ptr), "r"(src_sz));
  }
  const int per_page = d.page / d.ix_ratio;
  for (int u = tid; u < BK * 32; u += 256) {  // BK blocks x 128 dims via cp.async.cg
    const int bb = u / 32, c4 = u % 32, b = b0 + bb;
    const uint32_t sm_addr = static_cast<uint32_t>(__cvta_generic_to_shared(ks + bb * kPfKS + 4 * c4));
    if (b < nb_tile) {
      const int page_id = page_of(p.block_table[rs.kv_table + ql * d.max_pages + (b * d.ix_ratio) / d.page]);
      const float* g_ptr = p.pooled + ((static_cast<int64_t>(ql) * p.n_pages_total + page_id) * per_page + b % per_page) * d.ix_dim + 4 * c4;
      asm volatile("cp.async.cg.shared.global [%0], [%1], 16, 16;\n" :: "r"(sm_addr), "l"(g_ptr));
    } else {
      asm volatile("cp.async.cg.shared.global [%0], [%1], 16, 0;\n" :: "r"(sm_addr), "l"(p.pooled));
    }
  }
  asm volatile("cp.async.commit_group;\ncp.async.wait_group 0;\n");
#else
  for (int u = tid; u < 16 * 128; u += 256) {  // 16 rows x 4 heads x 128, as float4
    const int rr = u / 128, c4 = u % 128;
    float4 v = make_float4(0.f, 0.f, 0.f, 0.f);
    if (r0 + rr < n_rows) v = *reinterpret_cast<const float4*>(iq + static_cast<int64_t>(r0 + rr) * d.ix_heads * d.ix_dim + 4 * c4);
    *reinterpret_cast<float4*>(qs + rr * kPfQS + 4 * c4) = v;
  }
  const int per_page = d.page / d.ix_ratio;
  for (int u = tid; u < BK * 32; u += 256) {  // BK blocks x 128 dims
    const int bb = u / 32, c4 = u % 32, b = b0 + bb;
    float4 v = make_float4(0.f, 0.f, 0.f, 0.f);
    if (b < nb_tile) {
      const int page_id = page_of(p.block_table[rs.kv_table + ql * d.max_pages + (b * d.ix_ratio) / d.page]);
      v = *reinterpret_cast<const float4*>(p.pooled + ((static_cast<int64_t>(ql) * p.n_pages_total + page_id) * per_page + b % per_page) * d.ix_dim + 4 * c4);
    }
    *reinterpret_cast<float4*>(ks + bb * kPfKS + 4 * c4) = v;
  }
#endif
  __syncthreads();
  const int rl = tid >> 4, bs = tid & 15;
  const int r = r0 + rl;
  if (r >= n_rows || (need && !need[r])) return;
  const int nb = (rows[r].pos + 1) / d.ix_ratio;
  const float* qr = qs + rl * kPfQS;
  for (int u = 0; u < BK / 16; ++u) {
    const int bb = bs + 16 * u, b = b0 + bb;
    if (b >= nb) continue;
    const float* kr = ks + bb * kPfKS;
    float s = 0.f;
    for (int h = 0; h < d.ix_heads; ++h) {
      float t[32];
#pragma unroll
      for (int l = 0; l < 32; ++l) {
        const float4 q4 = *reinterpret_cast<const float4*>(qr + h * d.ix_dim + 4 * l);
        const float4 k4 = *reinterpret_cast<const float4*>(kr + 4 * l);
        float v = q4.x * k4.x;
        v = fmaf(q4.y, k4.y, v);
        v = fmaf(q4.z, k4.z, v);
        v = fmaf(q4.w, k4.w, v);
        t[l] = v;
      }
      s += fmaxf(0.f, pf_tree32(t));
    }
    scores[static_cast<int64_t>(r) * stride + b] = s / sqrtf(static_cast<float>(d.ix_dim));
  }
}

// ---- QSA attention: one CTA = (row, kv head, 6 query heads); K / V rows read once for the 6 heads ------------------
// Per head the arithmetic is S1 qsa_attn_kernel's (warp w scores tokens t = w mod 8 with lane-wise fmaf + group_sum,
// block max, exp + block_sum over t = tid mod 256, then a sequential fmaf over t per dim). The scoring pass keeps each
// selected token's KV slot (page id x page + offset) in shared memory, so the value pass reads V rows without the
// token -> block table -> row chain (the loads of different t no longer wait on each other).
inline constexpr int kPfHeadsPerCta = 6;
inline size_t pf_attn_smem(int sel_stride, int heads_per_cta = kPfHeadsPerCta) {
  return static_cast<size_t>(heads_per_cta + 1) * sel_stride * 4;
}
template <int HEADS_PER_CTA = kPfHeadsPerCta, KvMode KM = kDefaultKvMode>
__global__ void __launch_bounds__(256) pf_qsa_attn_kernel(const WindowHeader* hdr, const Row* rows, const RequestSlot* slots,
                                                          Pools p, int ql, const float* q, const float* qg, const int32_t* sel,
                                                          const int32_t* n_sel, int sel_stride, Dims d, float* att) {
  extern __shared__ float pf_sc[];  // [HEADS_PER_CTA][sel_stride] scores, then [sel_stride] KV slots
  int32_t* s_slot = reinterpret_cast<int32_t*>(pf_sc + HEADS_PER_CTA * sel_stride);
  __shared__ float qsm[HEADS_PER_CTA][256];
  __shared__ float sh[32];
  const int r = blockIdx.y, tid = threadIdx.x, lane = tid & 31, w = tid >> 5;
  if (r >= hdr->n_rows) return;
  const int gq = d.q_heads / d.kv_heads;
  const int nsplit = gq / HEADS_PER_CTA;
  const int j = blockIdx.x / nsplit, h0 = j * gq + (blockIdx.x % nsplit) * HEADS_PER_CTA;
  const RequestSlot rs = slots[rows[r].req];
#pragma unroll
  for (int hh = 0; hh < HEADS_PER_CTA; ++hh) qsm[hh][tid] = q[static_cast<int64_t>(r) * d.q_heads * d.hd + (h0 + hh) * d.hd + tid];
  __syncthreads();
  const int n = n_sel[r];
  const int32_t* tok = sel + static_cast<int64_t>(r) * sel_stride;
  const float scale = 1.f / sqrtf(static_cast<float>(d.hd));
  float qv[HEADS_PER_CTA][8];
  float qjl[KvTypes<KM>::k_is_q4 ? HEADS_PER_CTA : 1][KvTypes<KM>::k_is_q4 ? 8 : 1];
  (void)qjl;
#pragma unroll
  for (int hh = 0; hh < HEADS_PER_CTA; ++hh) {
#pragma unroll
    for (int k = 0; k < 8; ++k) qv[hh][k] = qsm[hh][lane * 8 + k];
    if constexpr (KvTypes<KM>::k_is_q4) {
      if (p.k_qjl) kvq4_prep_q_qjl_warp8(qv[hh], qjl[hh], lane);
    }
  }
  for (int t = w; t < n; t += 8) {
    const int ti = tok[t];
    const int page_id = page_of(p.block_table[rs.kv_table + ql * d.max_pages + ti / d.page]);
    bool is_ram = false;
    const int64_t k_base = kv_index_tier(d, p, ql, page_id, ti % d.page, j, is_ram);
    if (lane == 0) {
      const int tier_pid = is_ram ? (page_id - static_cast<int>(p.vram_pages_stride())) : page_id;
      const int32_t sl_v = tier_pid * d.page + ti % d.page;
      s_slot[t] = is_ram ? ~sl_v : sl_v;
    }
    float kk[8];
    if constexpr (KvTypes<KM>::k_is_int8) {
      kvq8_load8(p.k_tier_as<const int8_t>(is_ram), p.k_scale_tier(is_ram), k_base + lane * 8, kk);
    } else if constexpr (KvTypes<KM>::k_is_q4) {
      kvq4_load8(p.k_tier_as<const uint8_t>(is_ram), p.k_scale_u8_tier(is_ram), k_base + lane * 8, kk);
    } else {
      using KT = typename KvTypes<KM>::k_t;
      const KT* kr = p.k_tier_as<const KT>(is_ram) + k_base + lane * 8;
#pragma unroll
      for (int k = 0; k < 8; ++k) kk[k] = kv_get(kr[k]);
    }
#pragma unroll
    for (int hh = 0; hh < HEADS_PER_CTA; ++hh) {
      float s = 0.f;
#pragma unroll
      for (int k = 0; k < 8; ++k) s = fmaf(qv[hh][k], kk[k], s);
      if constexpr (KvTypes<KM>::k_is_q4) {
        if (const uint32_t* qjl_p = p.k_qjl_tier(is_ram)) s += kvq4_dot_qjl_warp8(qjl_p, k_base >> 8, qjl[hh], lane);
      }
      s = group_sum<32>(s);
      if (lane == 0) pf_sc[hh * sel_stride + t] = s * scale;
    }
  }
  __syncthreads();
  float inv[HEADS_PER_CTA];
#pragma unroll
  for (int hh = 0; hh < HEADS_PER_CTA; ++hh) {
    float* sc = pf_sc + hh * sel_stride;
    float mx = -INFINITY;
    for (int t = tid; t < n; t += blockDim.x) mx = fmaxf(mx, sc[t]);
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
    inv[hh] = ssum;
  }
  __syncthreads();
  float acc[HEADS_PER_CTA];
#pragma unroll
  for (int hh = 0; hh < HEADS_PER_CTA; ++hh) acc[hh] = 0.f;
  const int64_t vbase = kv_index(d, p, ql, 0, 0, j) + tid;  // slot 0 of this layer and kv head
  const int64_t vbase_ram = kv_base_ram(d, p, ql, j) + tid;
  const int64_t vstep = static_cast<int64_t>(d.kv_heads) * d.hd;  // one slot
#pragma unroll 8
  for (int t = 0; t < n; ++t) {
    const int32_t sl_enc = s_slot[t];
    const bool is_ram = (p.k_ram != nullptr) && (sl_enc < 0);
    const int64_t sl_v = static_cast<int64_t>(is_ram ? ~sl_enc : sl_enc);
    const int64_t v_off = (is_ram ? vbase_ram : vbase) + sl_v * vstep;
    float v = 0.f;
    if constexpr (KvTypes<KM>::v_is_int8) {
      v = kvq8_get(p.v_tier_as<const int8_t>(is_ram), p.v_scale_tier(is_ram), v_off);
    } else if constexpr (KvTypes<KM>::v_is_q4) {
      v = kvq4_get(p.v_tier_as<const uint8_t>(is_ram), p.v_scale_u8_tier(is_ram), v_off);
    } else {
      using VT = typename KvTypes<KM>::v_t;
      v = kv_get(p.v_tier_as<const VT>(is_ram)[v_off]);
    }
#pragma unroll
    for (int hh = 0; hh < HEADS_PER_CTA; ++hh) acc[hh] = fmaf(pf_sc[hh * sel_stride + t], v, acc[hh]);
  }
#pragma unroll
  for (int hh = 0; hh < HEADS_PER_CTA; ++hh) {
    const int h = h0 + hh;
    const float gate = qg[static_cast<int64_t>(r) * d.q_heads * d.hd * 2 + h * 2 * d.hd + d.hd + tid];
    att[static_cast<int64_t>(r) * d.q_heads * d.hd + h * d.hd + tid] = (acc[hh] / inv[hh]) * sigmoid_f(gate);
  }
}

template <int HEADS_PER_CTA = kPfHeadsPerCta>
inline void launch_pf_qsa_attn(dim3 grid, size_t smem, cudaStream_t st, const WindowHeader* hdr, const Row* rows,
                               const RequestSlot* slots, Pools p, int ql, const float* q, const float* qg,
                               const int32_t* sel, const int32_t* n_sel, int sel_stride, Dims d, float* att) {
  switch (p.kv_mode) {
    case KvMode::F16:
      pf_qsa_attn_kernel<HEADS_PER_CTA, KvMode::F16><<<grid, 256, smem, st>>>(hdr, rows, slots, p, ql, q, qg, sel, n_sel, sel_stride, d, att);
      return;
    case KvMode::K32V16:
      pf_qsa_attn_kernel<HEADS_PER_CTA, KvMode::K32V16><<<grid, 256, smem, st>>>(hdr, rows, slots, p, ql, q, qg, sel, n_sel, sel_stride, d, att);
      return;
    case KvMode::F32:
      pf_qsa_attn_kernel<HEADS_PER_CTA, KvMode::F32><<<grid, 256, smem, st>>>(hdr, rows, slots, p, ql, q, qg, sel, n_sel, sel_stride, d, att);
      return;
    case KvMode::Int8:
      pf_qsa_attn_kernel<HEADS_PER_CTA, KvMode::Int8><<<grid, 256, smem, st>>>(hdr, rows, slots, p, ql, q, qg, sel, n_sel, sel_stride, d, att);
      return;
    case KvMode::Q4:
      pf_qsa_attn_kernel<HEADS_PER_CTA, KvMode::Q4><<<grid, 256, smem, st>>>(hdr, rows, slots, p, ql, q, qg, sel, n_sel, sel_stride, d, att);
      return;
    case KvMode::K16V8:
      pf_qsa_attn_kernel<HEADS_PER_CTA, KvMode::K16V8><<<grid, 256, smem, st>>>(hdr, rows, slots, p, ql, q, qg, sel, n_sel, sel_stride, d, att);
      return;
    case KvMode::K8V4:
      pf_qsa_attn_kernel<HEADS_PER_CTA, KvMode::K8V4><<<grid, 256, smem, st>>>(hdr, rows, slots, p, ql, q, qg, sel, n_sel, sel_stride, d, att);
      return;
  }
}

template <int HCTA>
inline cudaError_t set_pf_qsa_attn_max_smem_h(KvMode m, int bytes) {
  switch (m) {
    case KvMode::F16: return cudaFuncSetAttribute(pf_qsa_attn_kernel<HCTA, KvMode::F16>, cudaFuncAttributeMaxDynamicSharedMemorySize, bytes);
    case KvMode::K32V16: return cudaFuncSetAttribute(pf_qsa_attn_kernel<HCTA, KvMode::K32V16>, cudaFuncAttributeMaxDynamicSharedMemorySize, bytes);
    case KvMode::F32: return cudaFuncSetAttribute(pf_qsa_attn_kernel<HCTA, KvMode::F32>, cudaFuncAttributeMaxDynamicSharedMemorySize, bytes);
    case KvMode::Int8: return cudaFuncSetAttribute(pf_qsa_attn_kernel<HCTA, KvMode::Int8>, cudaFuncAttributeMaxDynamicSharedMemorySize, bytes);
    case KvMode::Q4: return cudaFuncSetAttribute(pf_qsa_attn_kernel<HCTA, KvMode::Q4>, cudaFuncAttributeMaxDynamicSharedMemorySize, bytes);
    case KvMode::K16V8: return cudaFuncSetAttribute(pf_qsa_attn_kernel<HCTA, KvMode::K16V8>, cudaFuncAttributeMaxDynamicSharedMemorySize, bytes);
    case KvMode::K8V4: return cudaFuncSetAttribute(pf_qsa_attn_kernel<HCTA, KvMode::K8V4>, cudaFuncAttributeMaxDynamicSharedMemorySize, bytes);
  }
  return cudaErrorInvalidValue;
}

inline cudaError_t set_pf_qsa_attn_max_smem(KvMode m, int bytes) {
  cudaError_t e = set_pf_qsa_attn_max_smem_h<6>(m, bytes);
  if (e != cudaSuccess) return e;
  e = set_pf_qsa_attn_max_smem_h<4>(m, bytes);
  if (e != cudaSuccess) return e;
  e = set_pf_qsa_attn_max_smem_h<3>(m, bytes);
  if (e != cudaSuccess) return e;
  return set_pf_qsa_attn_max_smem_h<2>(m, bytes);
}

// ---- QSA attention on tensor cores (fp16 KV) ----------------------------------------------------------------------
// Tensor-core QSA attention (VoltaXceed, MIT; Strata MIT lineage, commit 8183c6b6, MIT (c) 2026 Niko1221 and the Strata contributors), adapted to fp16/int8 KV and this pool layout.
// One CTA = (row, kv head): the group's 12 query heads (padded to 16 = 2 row blocks of 8) over the row's selected
// tokens in chunks of 32. Per chunk: scores = (q hi + q lo) . k by mma.m8n8k4 (q times 2^e with the largest |q| in
// [2^13, 2^14); K is exact fp16), online softmax in base 2 (exp2f; scale_log2 = log2(e) / sqrt(hd)), then
// (p hi + p lo) . v (p times 2^14; V exact fp16). 8 warps = 4 dim groups (64 dims) x 2 row blocks. The next chunk's
// K / V rows are loaded into registers while this chunk is computed. hi and lo products go to separate accumulators
// (independent mma chains). Not S1's arithmetic: graded via reference check against src/ref.
// Bank-conflict-free layouts: K rows 260 halves (130 words, odd pairs), the score MMA's cell of (quad pair qp, column n)
// is 4 n + qp; V transposed [dim][cell] with rows of 34 halves (17 words) and the value MMA's dim of (qp, tile nt,
// column n) is 32 nt + 8 qp + n inside the warp's 64.
inline constexpr int kPfAttnHd = 256, kPfAttnG = 12, kPfAttnCh = 32;
inline constexpr int kPfAttnKRow = kPfAttnHd + 4, kPfAttnQRow = kPfAttnHd + 8, kPfAttnVRow = kPfAttnCh + 2;
struct PfAttnSmem {
  __half qh[16][kPfAttnQRow], ql[16][kPfAttnQRow];
  __half k[kPfAttnCh][kPfAttnKRow];
  __half vt[kPfAttnHd][kPfAttnVRow];
  float part[4][16][kPfAttnCh + 4];
  float s[16][kPfAttnCh + 4];
  float qmax[8], alpha[16], lsum[16], mrow[16];
};
__device__ __forceinline__ uint32_t pf_h2(float lo, float hi) {
  const __half2 h = __floats2half2_rn(lo, hi);
  return *reinterpret_cast<const uint32_t*>(&h);
}

template <KvMode KM = KvMode::F16, int G = kPfAttnG>
__global__ void __launch_bounds__(256) pf_qsa_attn_tc_kernel(const WindowHeader* hdr, const Row* rows, const RequestSlot* slots,
                                                             Pools p, int ql, const float* q, const float* qg, const int32_t* sel,
                                                             const int32_t* n_sel, int sel_stride, Dims d, float* att) {
  static_assert(KM == KvMode::F16 || KM == KvMode::Int8 || KM == KvMode::Q4 ||
                    KM == KvMode::K16V8 || KM == KvMode::K8V4,
                "pf_qsa_attn_tc_kernel supports F16, Int8, Q4, K16V8, and K8V4");
  static_assert(G > 0 && G <= 16, "pf_qsa_attn_tc_kernel supports G in 1..16");
  constexpr int HD = kPfAttnHd, CH = kPfAttnCh;
  extern __shared__ __align__(16) unsigned char pf_attn_raw[];
  PfAttnSmem& S = *reinterpret_cast<PfAttnSmem*>(pf_attn_raw);
  const int r = blockIdx.x, j = blockIdx.y;  // row, kv head
  if (r >= hdr->n_rows) return;
  const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
  const int g = warp & 3, rb = warp >> 2;                                   // dim group, row block
  const int qp = (lane >> 2) & 3, jj = (lane & 3) + 4 * (lane >> 4);         // quad pair, A row / B column of the lane
  const int crow = (lane & 1) + 4 * (lane >> 4), ccol = lane & 2;           // D row / column base of the lane
  const int h0 = j * G;
  const RequestSlot rs = slots[rows[r].req];
  const int n = n_sel[r];
  const int32_t* tok = sel + static_cast<int64_t>(r) * sel_stride;
  const int32_t* bt = p.block_table + rs.kv_table + ql * d.max_pages;
  // chunk rows into registers: lane = cell, warp = dims 32 w .. + 31 of its K and V rows (each lane resolves its own
  // cell's slot; the transposed V stores of a warp then hit consecutive halves of one row)
  uint4 pk[4], pv[4];
  auto load = [&](int c0) {
    const int c = lane, pc = warp, ci = c0 + c;
#pragma unroll
    for (int u = 0; u < 4; ++u) pk[u] = make_uint4(0u, 0u, 0u, 0u), pv[u] = make_uint4(0u, 0u, 0u, 0u);
    if (ci < n) {
      const int ti = tok[ci];
      const int page_id = page_of(bt[ti / d.page]);
      bool is_ram = false;
      const int64_t e0 = kv_index_tier(d, p, ql, page_id, ti % d.page, j, is_ram) + pc * 32;
      if constexpr (KvTypes<KM>::k_is_int8) {
#pragma unroll
        for (int u = 0; u < 4; ++u) pk[u] = kvq8_half8(p.k_tier_as<const int8_t>(is_ram), p.k_scale_tier(is_ram), e0 + 8 * u);
      } else if constexpr (KvTypes<KM>::k_is_q4) {
#pragma unroll
        for (int u = 0; u < 4; ++u) pk[u] = kvq4_half8(p.k_tier_as<const uint8_t>(is_ram), p.k_scale_u8_tier(is_ram), e0 + 8 * u);
      } else {
        const uint4* kp = reinterpret_cast<const uint4*>(p.k_tier_as<const __half>(is_ram) + e0);
#pragma unroll
        for (int u = 0; u < 4; ++u) pk[u] = __ldg(kp + u);
      }
      if constexpr (KvTypes<KM>::v_is_int8) {
#pragma unroll
        for (int u = 0; u < 4; ++u) pv[u] = kvq8_half8(p.v_tier_as<const int8_t>(is_ram), p.v_scale_tier(is_ram), e0 + 8 * u);
      } else if constexpr (KvTypes<KM>::v_is_q4) {
#pragma unroll
        for (int u = 0; u < 4; ++u) pv[u] = kvq4_half8(p.v_tier_as<const uint8_t>(is_ram), p.v_scale_u8_tier(is_ram), e0 + 8 * u);
      } else {
        const uint4* vp = reinterpret_cast<const uint4*>(p.v_tier_as<const __half>(is_ram) + e0);
#pragma unroll
        for (int u = 0; u < 4; ++u) pv[u] = __ldg(vp + u);
      }
    }
  };
  auto store = [&]() {
    const int c = lane, pc = warp;
#pragma unroll
    for (int u = 0; u < 4; ++u) {
      uint2* kd = reinterpret_cast<uint2*>(&S.k[c][pc * 32 + 8 * u]);  // rows of 520 bytes: 8-byte stores
      kd[0] = make_uint2(pk[u].x, pk[u].y), kd[1] = make_uint2(pk[u].z, pk[u].w);
      const uint32_t w4[4] = {pv[u].x, pv[u].y, pv[u].z, pv[u].w};
#pragma unroll
      for (int e = 0; e < 8; ++e)
        S.vt[pc * 32 + 8 * u + e][c] = __ushort_as_half(static_cast<unsigned short>(w4[e >> 1] >> (16 * (e & 1))));
    }
  };
  if (n > 0) load(0);
  // q of the group, scaled to fp16 hi + lo
  const float* qr = q + static_cast<int64_t>(r) * d.q_heads * HD + static_cast<int64_t>(h0) * HD;
  float qm = 0.f;
  for (int i = t; i < G * HD; i += 256) qm = fmaxf(qm, fabsf(qr[i]));
  qm = warp_max_pos_f32(qm);
  if (lane == 0) S.qmax[warp] = qm;
  __syncthreads();
  qm = S.qmax[0];
#pragma unroll
  for (int w = 1; w < 8; ++w) qm = fmaxf(qm, S.qmax[w]);
  const float scale_log2 = 1.4426950408889634f / sqrtf(static_cast<float>(HD));
  int qe = 0, shift = 0;
  if (qm > 0.f && isfinite(qm)) {
    frexpf(qm, &qe);
    shift = min(100, max(-114, 14 - qe));
  }
  const float qup = ldexpf(1.f, shift), qdown = ldexpf(scale_log2, -shift);
  for (int i = t; i < 16 * HD; i += 256) {
    const int h = i / HD, dd = i % HD;
    const float x = h < G ? qr[static_cast<int64_t>(h) * HD + dd] * qup : 0.f;
    const __half hi = __float2half_rn(x);
    S.qh[h][dd] = hi;
    S.ql[h][dd] = __float2half_rn(x - __half2float(hi));
  }
  if (t < 16) S.mrow[t] = -INFINITY, S.lsum[t] = 0.f;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  (void)qp; (void)jj; (void)crow; (void)ccol;
  const int g_id = lane >> 2, t4 = lane & 3;
  float acc_amp[4][4];
#pragma unroll
  for (int nt = 0; nt < 4; ++nt)
#pragma unroll
    for (int i = 0; i < 4; ++i) acc_amp[nt][i] = 0.f;
  for (int c0 = 0; c0 < n; c0 += CH) {
    const int nh = min(CH, n - c0);
    __syncthreads();  // the previous chunk's K / V / scores are no longer read
    store();
    __syncthreads();
    if (c0 + CH < n) load(c0 + CH);
    {  // Ampere zero-shuffle scores: warp (g, rb) covers all 16 heads (m16), dims 64*g..+63, cells 16*rb..+15
      float sh_acc[2][4] = {{0.f, 0.f, 0.f, 0.f}, {0.f, 0.f, 0.f, 0.f}};
      float sl_acc[2][4] = {{0.f, 0.f, 0.f, 0.f}, {0.f, 0.f, 0.f, 0.f}};
#pragma unroll
      for (int ks = 0; ks < 4; ++ks) {
        const int d0 = g * 64 + ks * 16;
        const uint32_t ah0 = *reinterpret_cast<const uint32_t*>(&S.qh[g_id][d0 + 2 * t4]);
        const uint32_t ah1 = *reinterpret_cast<const uint32_t*>(&S.qh[g_id + 8][d0 + 2 * t4]);
        const uint32_t ah2 = *reinterpret_cast<const uint32_t*>(&S.qh[g_id][d0 + 8 + 2 * t4]);
        const uint32_t ah3 = *reinterpret_cast<const uint32_t*>(&S.qh[g_id + 8][d0 + 8 + 2 * t4]);
        const uint32_t al0 = *reinterpret_cast<const uint32_t*>(&S.ql[g_id][d0 + 2 * t4]);
        const uint32_t al1 = *reinterpret_cast<const uint32_t*>(&S.ql[g_id + 8][d0 + 2 * t4]);
        const uint32_t al2 = *reinterpret_cast<const uint32_t*>(&S.ql[g_id][d0 + 8 + 2 * t4]);
        const uint32_t al3 = *reinterpret_cast<const uint32_t*>(&S.ql[g_id + 8][d0 + 8 + 2 * t4]);
#pragma unroll
        for (int nt = 0; nt < 2; ++nt) {
          const int cb = rb * 16 + nt * 8 + g_id;
          const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&S.k[cb][d0 + 2 * t4]);
          const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&S.k[cb][d0 + 8 + 2 * t4]);
          vx::gpu::mma_m16n8k16_f32_f16(sh_acc[nt][0], sh_acc[nt][1], sh_acc[nt][2], sh_acc[nt][3],
                                        ah0, ah1, ah2, ah3, b0, b1);
          vx::gpu::mma_m16n8k16_f32_f16(sl_acc[nt][0], sl_acc[nt][1], sl_acc[nt][2], sl_acc[nt][3],
                                        al0, al1, al2, al3, b0, b1);
        }
      }
#pragma unroll
      for (int nt = 0; nt < 2; ++nt) {
        const int cbase = rb * 16 + nt * 8 + 2 * t4;
        S.part[g][g_id][cbase] = sh_acc[nt][0] + sl_acc[nt][0];
        S.part[g][g_id][cbase + 1] = sh_acc[nt][1] + sl_acc[nt][1];
        S.part[g][g_id + 8][cbase] = sh_acc[nt][2] + sl_acc[nt][2];
        S.part[g][g_id + 8][cbase + 1] = sh_acc[nt][3] + sl_acc[nt][3];
      }
    }
    __syncthreads();
    if (t < 128) {  // online softmax: row t / 8, cells 4 (t % 8) .. + 3
      const int rr = t >> 3, sub = t & 7;
      float x[4], mx = -INFINITY;
#pragma unroll
      for (int e = 0; e < 4; ++e) {
        const int c = sub * 4 + e;
        const float s4 = ((S.part[0][rr][c] + S.part[1][rr][c]) + S.part[2][rr][c]) + S.part[3][rr][c];
        x[e] = c < nh ? s4 * qdown : -INFINITY;
        mx = fmaxf(mx, x[e]);
      }
#pragma unroll
      for (int o = 1; o < 8; o <<= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, o));
      const float m_old = S.mrow[rr], m_new = fmaxf(m_old, mx);
      float sum = 0.f;
#pragma unroll
      for (int e = 0; e < 4; ++e) {
        const float v = x[e] == -INFINITY ? 0.f : exp2f(x[e] - m_new);
        S.s[rr][sub * 4 + e] = v;
        sum += v;
      }
#pragma unroll
      for (int o = 1; o < 8; o <<= 1) sum += __shfl_xor_sync(0xffffffffu, sum, o);
      __syncwarp();
      if (sub == 0) {
        const float a = m_old == -INFINITY ? 0.f : exp2f(m_old - m_new);
        S.alpha[rr] = a;
        S.lsum[rr] = fmaf(S.lsum[rr], a, sum);
        S.mrow[rr] = m_new;
      }
    }
    __syncthreads();
    {  // Ampere zero-shuffle P . V: warp (g, rb) covers all 16 heads (m16), 32 output dims (4 x n8)
      float vh[4][4] = {{0.f, 0.f, 0.f, 0.f}, {0.f, 0.f, 0.f, 0.f}, {0.f, 0.f, 0.f, 0.f}, {0.f, 0.f, 0.f, 0.f}};
      float vl[4][4] = {{0.f, 0.f, 0.f, 0.f}, {0.f, 0.f, 0.f, 0.f}, {0.f, 0.f, 0.f, 0.f}, {0.f, 0.f, 0.f, 0.f}};
      auto split_p2 = [](float a, float b, uint32_t& hi_u, uint32_t& lo_u) {
        hi_u = pf_h2(a, b);
        const float2 f = __half22float2(*reinterpret_cast<const __half2*>(&hi_u));
        lo_u = pf_h2(a - f.x, b - f.y);
      };
#pragma unroll
      for (int ks = 0; ks < 2; ++ks) {
        const int c0k = ks * 16;
        uint32_t ah0, ah1, ah2, ah3, al0, al1, al2, al3;
        split_p2(S.s[g_id][c0k + 2 * t4] * 16384.f, S.s[g_id][c0k + 2 * t4 + 1] * 16384.f, ah0, al0);
        split_p2(S.s[g_id + 8][c0k + 2 * t4] * 16384.f, S.s[g_id + 8][c0k + 2 * t4 + 1] * 16384.f, ah1, al1);
        split_p2(S.s[g_id][c0k + 8 + 2 * t4] * 16384.f, S.s[g_id][c0k + 8 + 2 * t4 + 1] * 16384.f, ah2, al2);
        split_p2(S.s[g_id + 8][c0k + 8 + 2 * t4] * 16384.f, S.s[g_id + 8][c0k + 8 + 2 * t4 + 1] * 16384.f, ah3, al3);
#pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
          const int dd = g * 64 + rb * 32 + nt * 8 + g_id;
          const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&S.vt[dd][c0k + 2 * t4]);
          const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&S.vt[dd][c0k + 8 + 2 * t4]);
          vx::gpu::mma_m16n8k16_f32_f16(vh[nt][0], vh[nt][1], vh[nt][2], vh[nt][3], ah0, ah1, ah2, ah3, b0, b1);
          vx::gpu::mma_m16n8k16_f32_f16(vl[nt][0], vl[nt][1], vl[nt][2], vl[nt][3], al0, al1, al2, al3, b0, b1);
        }
      }
      const float a0 = S.alpha[g_id], a1 = S.alpha[g_id + 8];
#pragma unroll
      for (int nt = 0; nt < 4; ++nt) {
        acc_amp[nt][0] = fmaf(acc_amp[nt][0], a0, (vh[nt][0] + vl[nt][0]) * (1.f / 16384.f));
        acc_amp[nt][1] = fmaf(acc_amp[nt][1], a0, (vh[nt][1] + vl[nt][1]) * (1.f / 16384.f));
        acc_amp[nt][2] = fmaf(acc_amp[nt][2], a1, (vh[nt][2] + vl[nt][2]) * (1.f / 16384.f));
        acc_amp[nt][3] = fmaf(acc_amp[nt][3], a1, (vh[nt][3] + vl[nt][3]) * (1.f / 16384.f));
      }
    }
  }
  __syncthreads();
#pragma unroll
  for (int hrow = 0; hrow < 2; ++hrow) {
    const int row = g_id + 8 * hrow;
    if (row >= G) continue;
    const float l = S.lsum[row];
    const float inv = l > 0.f ? 1.f / l : 0.f;
    const int h = h0 + row;
    const float* gate = qg + static_cast<int64_t>(r) * d.q_heads * HD * 2 + static_cast<int64_t>(h) * 2 * HD + HD;
    float* out = att + static_cast<int64_t>(r) * d.q_heads * HD + static_cast<int64_t>(h) * HD;
#pragma unroll
    for (int nt = 0; nt < 4; ++nt) {
      const int dd = g * 64 + rb * 32 + nt * 8 + 2 * t4;
      out[dd] = acc_amp[nt][2 * hrow + 0] * inv * sigmoid_f(gate[dd]);
      out[dd + 1] = acc_amp[nt][2 * hrow + 1] * inv * sigmoid_f(gate[dd + 1]);
    }
  }
#else
  float acc[2][8];
#pragma unroll
  for (int nt = 0; nt < 2; ++nt)
#pragma unroll
    for (int i = 0; i < 8; ++i) acc[nt][i] = 0.f;
  for (int c0 = 0; c0 < n; c0 += CH) {
    const int nh = min(CH, n - c0);
    __syncthreads();  // the previous chunk's K / V / scores are no longer read
    store();
    __syncthreads();
    if (c0 + CH < n) load(c0 + CH);
    {  // scores: warp (g, rb) = dims 64 g .. + 63, heads 8 rb .. + 7; quad pair qp, column n -> cell 4 n + qp
      PfAcc acch, accl;
      pf_acc_zero(acch);
      pf_acc_zero(accl);
      const int cb = 4 * jj + qp;
#pragma unroll
      for (int ks2 = 0; ks2 < 8; ++ks2) {
        const int d0 = g * 64 + ks2 * 8;
        const uint2 kb0 = *reinterpret_cast<const uint2*>(&S.k[cb][d0]);
        const uint2 kb1 = *reinterpret_cast<const uint2*>(&S.k[cb][d0 + 4]);
        const uint4 ah = *reinterpret_cast<const uint4*>(&S.qh[rb * 8 + jj][d0]);
        const uint4 al = *reinterpret_cast<const uint4*>(&S.ql[rb * 8 + jj][d0]);
        pf_mma_k8_acc(acch, ah.x, ah.y, ah.z, ah.w, kb0.x, kb0.y, kb1.x, kb1.y);
        pf_mma_k8_acc(accl, al.x, al.y, al.z, al.w, kb0.x, kb0.y, kb1.x, kb1.y);
      }
      float th[8], tl[8];
      pf_mma_unpack(th, acch);
      pf_mma_unpack(tl, accl);
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        const int row = rb * 8 + crow + 2 * ((i >> 1) & 1);
        const int cell = 4 * (ccol + 4 * (i >> 2) + (i & 1)) + qp;
        S.part[g][row][cell] = th[i] + tl[i];
      }
    }
    __syncthreads();
    if (t < 128) {  // online softmax: row t / 8, cells 4 (t % 8) .. + 3
      const int rr = t >> 3, sub = t & 7;
      float x[4], mx = -INFINITY;
#pragma unroll
      for (int e = 0; e < 4; ++e) {
        const int c = sub * 4 + e;
        const float s4 = ((S.part[0][rr][c] + S.part[1][rr][c]) + S.part[2][rr][c]) + S.part[3][rr][c];
        x[e] = c < nh ? s4 * qdown : -INFINITY;
        mx = fmaxf(mx, x[e]);
      }
#pragma unroll
      for (int o = 1; o < 8; o <<= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, o));
      const float m_old = S.mrow[rr], m_new = fmaxf(m_old, mx);
      float sum = 0.f;
#pragma unroll
      for (int e = 0; e < 4; ++e) {
        const float v = x[e] == -INFINITY ? 0.f : exp2f(x[e] - m_new);
        S.s[rr][sub * 4 + e] = v;
        sum += v;
      }
#pragma unroll
      for (int o = 1; o < 8; o <<= 1) sum += __shfl_xor_sync(0xffffffffu, sum, o);
      __syncwarp();
      if (sub == 0) {
        const float a = m_old == -INFINITY ? 0.f : exp2f(m_old - m_new);
        S.alpha[rr] = a;
        S.lsum[rr] = fmaf(S.lsum[rr], a, sum);
        S.mrow[rr] = m_new;
      }
    }
    __syncthreads();
    {  // p . v: warp (g, rb); quad pair qp, tile nt, column n -> dim 64 g + 32 nt + 8 qp + n
      PfAcc acc_vh[2], acc_vl[2];
#pragma unroll
      for (int nt = 0; nt < 2; ++nt) {
        pf_acc_zero(acc_vh[nt]);
        pf_acc_zero(acc_vl[nt]);
      }
#pragma unroll
      for (int ks2 = 0; ks2 < CH / 8; ++ks2) {
        const int c0k = ks2 * 8;
        const float4 pp0 = *reinterpret_cast<const float4*>(&S.s[rb * 8 + jj][c0k]);
        const float4 pp1 = *reinterpret_cast<const float4*>(&S.s[rb * 8 + jj][c0k + 4]);
        const float p0 = pp0.x * 16384.f, p1 = pp0.y * 16384.f, p2 = pp0.z * 16384.f, p3 = pp0.w * 16384.f;
        const float p4 = pp1.x * 16384.f, p5 = pp1.y * 16384.f, p6 = pp1.z * 16384.f, p7 = pp1.w * 16384.f;
        const uint32_t ah0 = pf_h2(p0, p1), ah1 = pf_h2(p2, p3), ah2 = pf_h2(p4, p5), ah3 = pf_h2(p6, p7);
        const float2 f01 = __half22float2(*reinterpret_cast<const __half2*>(&ah0));
        const float2 f23 = __half22float2(*reinterpret_cast<const __half2*>(&ah1));
        const float2 f45 = __half22float2(*reinterpret_cast<const __half2*>(&ah2));
        const float2 f67 = __half22float2(*reinterpret_cast<const __half2*>(&ah3));
        const uint32_t al0 = pf_h2(p0 - f01.x, p1 - f01.y), al1 = pf_h2(p2 - f23.x, p3 - f23.y);
        const uint32_t al2 = pf_h2(p4 - f45.x, p5 - f45.y), al3 = pf_h2(p6 - f67.x, p7 - f67.y);
#pragma unroll
        for (int nt = 0; nt < 2; ++nt) {
          const int dd = g * 64 + 32 * nt + 8 * qp + jj;
          const uint32_t* vr = reinterpret_cast<const uint32_t*>(&S.vt[dd][c0k]);  // rows of 68 bytes: 4-byte loads
          const uint32_t b0 = vr[0], b1 = vr[1], b2 = vr[2], b3 = vr[3];
          pf_mma_k8_acc(acc_vh[nt], ah0, ah1, ah2, ah3, b0, b1, b2, b3);
          pf_mma_k8_acc(acc_vl[nt], al0, al1, al2, al3, b0, b1, b2, b3);
        }
      }
      const float a0 = S.alpha[rb * 8 + crow], a1 = S.alpha[rb * 8 + crow + 2];
#pragma unroll
      for (int nt = 0; nt < 2; ++nt) {
        float vh[8], vl[8];
        pf_mma_unpack(vh, acc_vh[nt]);
        pf_mma_unpack(vl, acc_vl[nt]);
#pragma unroll
        for (int i = 0; i < 8; ++i) acc[nt][i] = fmaf(acc[nt][i], (i & 2) ? a1 : a0, (vh[i] + vl[i]) * (1.f / 16384.f));
      }
    }
  }
  __syncthreads();
  // output: (acc / l) x sigmoid(gate), heads of this warp's row block, dims of its group
#pragma unroll
  for (int hrow = 0; hrow < 2; ++hrow) {
    const int row = rb * 8 + crow + 2 * hrow;
    if (row >= G) continue;
    const float l = S.lsum[row];
    const float inv = l > 0.f ? 1.f / l : 0.f;
    const int h = h0 + row;
    const float* gate = qg + static_cast<int64_t>(r) * d.q_heads * HD * 2 + static_cast<int64_t>(h) * 2 * HD + HD;
    float* out = att + static_cast<int64_t>(r) * d.q_heads * HD + static_cast<int64_t>(h) * HD;
#pragma unroll
    for (int nt = 0; nt < 2; ++nt)
#pragma unroll
      for (int hh = 0; hh < 2; ++hh) {
        const int i = hh * 4 + hrow * 2;
        const int dd = g * 64 + 32 * nt + 8 * qp + ccol + 4 * hh;
        out[dd] = acc[nt][i] * inv * sigmoid_f(gate[dd]);
        out[dd + 1] = acc[nt][i + 1] * inv * sigmoid_f(gate[dd + 1]);
      }
  }
#endif
}

template <int G>
inline void launch_pf_qsa_attn_tc_g(dim3 grid, size_t smem, cudaStream_t st, const WindowHeader* hdr, const Row* rows,
                                    const RequestSlot* slots, Pools p, int ql, const float* q, const float* qg,
                                    const int32_t* sel, const int32_t* n_sel, int sel_stride, Dims d, float* att) {
  switch (p.kv_mode) {
    case KvMode::F16:
      pf_qsa_attn_tc_kernel<KvMode::F16, G><<<grid, 256, smem, st>>>(hdr, rows, slots, p, ql, q, qg, sel, n_sel, sel_stride, d, att);
      return;
    case KvMode::Int8:
      pf_qsa_attn_tc_kernel<KvMode::Int8, G><<<grid, 256, smem, st>>>(hdr, rows, slots, p, ql, q, qg, sel, n_sel, sel_stride, d, att);
      return;
    case KvMode::Q4:
      pf_qsa_attn_tc_kernel<KvMode::Q4, G><<<grid, 256, smem, st>>>(hdr, rows, slots, p, ql, q, qg, sel, n_sel, sel_stride, d, att);
      return;
    case KvMode::K16V8:
      pf_qsa_attn_tc_kernel<KvMode::K16V8, G><<<grid, 256, smem, st>>>(hdr, rows, slots, p, ql, q, qg, sel, n_sel, sel_stride, d, att);
      return;
    case KvMode::K8V4:
      pf_qsa_attn_tc_kernel<KvMode::K8V4, G><<<grid, 256, smem, st>>>(hdr, rows, slots, p, ql, q, qg, sel, n_sel, sel_stride, d, att);
      return;
    case KvMode::K32V16:
    case KvMode::F32:
      break;
  }
  fail("prefill: pf_qsa_attn_tc does not support kv mode {}", kv_mode_name(p.kv_mode));
}

inline void launch_pf_qsa_attn_tc(dim3 grid, size_t smem, cudaStream_t st, const WindowHeader* hdr, const Row* rows,
                                  const RequestSlot* slots, Pools p, int ql, const float* q, const float* qg,
                                  const int32_t* sel, const int32_t* n_sel, int sel_stride, Dims d, float* att) {
  const int g = d.q_heads / std::max(1, d.kv_heads);
  if (g == 12) { launch_pf_qsa_attn_tc_g<12>(grid, smem, st, hdr, rows, slots, p, ql, q, qg, sel, n_sel, sel_stride, d, att); return; }
  if (g == 8) { launch_pf_qsa_attn_tc_g<8>(grid, smem, st, hdr, rows, slots, p, ql, q, qg, sel, n_sel, sel_stride, d, att); return; }
  if (g == 6) { launch_pf_qsa_attn_tc_g<6>(grid, smem, st, hdr, rows, slots, p, ql, q, qg, sel, n_sel, sel_stride, d, att); return; }
  if (g == 4) { launch_pf_qsa_attn_tc_g<4>(grid, smem, st, hdr, rows, slots, p, ql, q, qg, sel, n_sel, sel_stride, d, att); return; }
  if (g == 2) { launch_pf_qsa_attn_tc_g<2>(grid, smem, st, hdr, rows, slots, p, ql, q, qg, sel, n_sel, sel_stride, d, att); return; }
  fail("prefill: pf_qsa_attn_tc unsupported GQA group {}", g);
}

template <int G>
inline cudaError_t set_pf_qsa_attn_tc_max_smem_g(KvMode m, int bytes) {
  switch (m) {
    case KvMode::F16: return cudaFuncSetAttribute(pf_qsa_attn_tc_kernel<KvMode::F16, G>, cudaFuncAttributeMaxDynamicSharedMemorySize, bytes);
    case KvMode::Int8: return cudaFuncSetAttribute(pf_qsa_attn_tc_kernel<KvMode::Int8, G>, cudaFuncAttributeMaxDynamicSharedMemorySize, bytes);
    case KvMode::Q4: return cudaFuncSetAttribute(pf_qsa_attn_tc_kernel<KvMode::Q4, G>, cudaFuncAttributeMaxDynamicSharedMemorySize, bytes);
    case KvMode::K16V8: return cudaFuncSetAttribute(pf_qsa_attn_tc_kernel<KvMode::K16V8, G>, cudaFuncAttributeMaxDynamicSharedMemorySize, bytes);
    case KvMode::K8V4: return cudaFuncSetAttribute(pf_qsa_attn_tc_kernel<KvMode::K8V4, G>, cudaFuncAttributeMaxDynamicSharedMemorySize, bytes);
    case KvMode::K32V16:
    case KvMode::F32: return cudaSuccess;
  }
  return cudaErrorInvalidValue;
}

inline cudaError_t set_pf_qsa_attn_tc_max_smem(KvMode m, int bytes) {
  cudaError_t e = set_pf_qsa_attn_tc_max_smem_g<12>(m, bytes);
  if (e != cudaSuccess) return e;
  e = set_pf_qsa_attn_tc_max_smem_g<8>(m, bytes);
  if (e != cudaSuccess) return e;
  e = set_pf_qsa_attn_tc_max_smem_g<6>(m, bytes);
  if (e != cudaSuccess) return e;
  e = set_pf_qsa_attn_tc_max_smem_g<4>(m, bytes);
  if (e != cudaSuccess) return e;
  return set_pf_qsa_attn_tc_max_smem_g<2>(m, bytes);
}

// ---- PLE over a chunk (S1 ple_mix_kernel split at the history ring) ----------------------------------------------
// phase A, per (stream, row): the gate and the normalised gated value gvn (kept for the conv of later rows)
[[maybe_unused]] static __global__ void __launch_bounds__(256) pf_ple_a_kernel(const WindowHeader* hdr, const float* key, const float* value,
                                                       const float* nkey, const float* nquery, const float* nconv, Dims d,
                                                       const float* hyper, float* gvn_out, float* sig_out) {
  __shared__ float sh[32];
  const int s = blockIdx.x, r = blockIdx.y;
  if (r >= hdr->n_rows) return;
  const float* kr = key + static_cast<int64_t>(r) * d.HCH + s * d.H;
  const float* hr = hyper + static_cast<int64_t>(r) * d.HCH + s * d.H;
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
  for (int i = threadIdx.x; i < d.H; i += blockDim.x) {
    const int ch = s * d.H + i;
    const float gv = sig * vr[i];
    gvn_out[static_cast<int64_t>(r) * d.HCH + ch] = gv * rv * nconv[ch];
  }
  if (threadIdx.x == 0) sig_out[r * d.HC + s] = sig;
}
// phase B, per (stream, row): depthwise conv over gvn (earlier rows of the group, else the ring) + SiLU; hyper += gv + conv
[[maybe_unused]] static __global__ void __launch_bounds__(256) pf_ple_b_kernel(const WindowHeader* hdr, const Row* rows, const int32_t* gfirst,
                                                       const RequestSlot* slots, Pools p, const float* value, const float* gvn,
                                                       const float* sig_in, const float* conv_w, int kernel, int ngram, Dims d,
                                                       float* hyper) {
  const int s = blockIdx.x, r = blockIdx.y;
  if (r >= hdr->n_rows) return;
  const Row row = rows[r];
  const RequestSlot rs = slots[row.req];
  float* hr = hyper + static_cast<int64_t>(r) * d.HCH + s * d.H;
  const float* vr = value + static_cast<int64_t>(r) * d.H;
  const float sig = sig_in[r * d.HC + s];
  const float* ring = p.ple_hist + static_cast<int64_t>(rs.ple_slot) * 9 * d.HCH;
  const int span = (kernel - 1) * ngram;
  const int pos = row.pos, pos0 = rows[gfirst[r]].pos;
  for (int i = threadIdx.x; i < d.H; i += blockDim.x) {
    const int ch = s * d.H + i;
    const float gv = sig * vr[i];
    const float gvn_r = gvn[static_cast<int64_t>(r) * d.HCH + ch];
    float acc = conv_w[ch * kernel + (kernel - 1)] * gvn_r;
    for (int k = 0; k < kernel - 1; ++k) {
      const int back = (kernel - 1 - k) * ngram;
      const int t = pos - back;
      const float hv = t >= 0 ? (t >= pos0 ? gvn[static_cast<int64_t>(r - back) * d.HCH + ch] : ring[static_cast<int64_t>(t % span) * d.HCH + ch]) : 0.f;
      acc += conv_w[ch * kernel + k] * hv;
    }
    hr[i] += gv + silu_f(acc);
  }
}
// ring after the group: the group's last (<= span) positions
[[maybe_unused]] static __global__ void pf_ple_ring_kernel(const PfGroup* groups, const RequestSlot* slots, Pools p, const float* gvn, int span, Dims d) {
  const PfGroup g = groups[blockIdx.y];
  const int ch = blockIdx.x * blockDim.x + threadIdx.x;
  if (ch >= d.HCH) return;
  const RequestSlot rs = slots[g.req];
  float* ring = p.ple_hist + static_cast<int64_t>(rs.ple_slot) * 9 * d.HCH;
  for (int t = max(0, g.n - span); t < g.n; ++t)
    ring[static_cast<int64_t>((g.pos0 + t) % span) * d.HCH + ch] = gvn[static_cast<int64_t>(g.first + t) * d.HCH + ch];
}

// ---- MoE grouping: cells (row, rank) by expert, then 32-cell tiles ------------------------------------------------
[[maybe_unused]] static __global__ void __launch_bounds__(512) pf_moe_route_kernel(const WindowHeader* hdr, const float* logits, const float* sh_logit,
                                                           Dims d, int k_keep, int renorm, int32_t* chosen, float* wts, float* sg,
                                                           int fast_fp32 = -1) {
  const int r = blockIdx.x;
  if (k_keep >= d.n_used) {
    moe_route_row_v2(hdr, logits, sh_logit, d, chosen, wts, sg, r, fast_fp32);
    return;
  }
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
    const int nk = renorm ? k_keep : NU;
    float top = 0.f;
    for (int k = 0; k < nk; ++k) top += top_pf[k];
    if (lane < k_keep) {
      chosen[r * k_keep + lane] = top_e[lane];
      wts[r * k_keep + lane] = (top > 0.f) ? (top_pf[lane] / top) : (1.f / static_cast<float>(nk));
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
  const int nk = renorm ? k_keep : NU;
  double top = 0;
  for (int k = 0; k < nk; ++k) top += top_p[k];
  if (lane < k_keep) {
    chosen[r * k_keep + lane] = top_e[lane];
    wts[r * k_keep + lane] = static_cast<float>((top > 0.0) ? (top_p[lane] / top) : (1.0 / static_cast<double>(nk)));
  }
  if (lane == 0) sg[r] = sigmoid_f(sh_logit[r]);
}
// Dynamic per-row routing gate threshold (rt_dyn_drop): drop slots with w[k] < tau * sum(w),
// always keeping the highest-weight slot (lowest index on a tie). Dropped slots are marked chosen=-1, wts=0.
[[maybe_unused]] static __global__ void __launch_bounds__(128) pf_route_tau_drop_kernel(
    int32_t* __restrict__ chosen, float* __restrict__ wts, int n_rows, int k_stride, float tau) {
  const int r = blockIdx.x * blockDim.x + threadIdx.x;
  if (r >= n_rows || k_stride <= 1 || !(tau > 0.f && tau < 1.f)) return;
  int32_t* ch = chosen + static_cast<int64_t>(r) * k_stride;
  float* wt = wts + static_cast<int64_t>(r) * k_stride;
  float tot = 0.f;
  int km = 0;
  for (int k = 0; k < k_stride; ++k) {
    const float w = wt[k];
    if (!(w >= 0.f && w <= 3.402823466e+38F)) return;
    tot += w;
    if (w > wt[km]) km = k;
  }
  if (!(tot > 0.f)) return;
  const float cut = tau * tot;
  for (int k = 0; k < k_stride; ++k) {
    if (k != km && wt[k] < cut) {
      ch[k] = -1;
      wt[k] = 0.f;
    }
  }
}
[[maybe_unused]] static __global__ void pf_moe_hist_kernel(const int32_t* chosen, int n_cells, int32_t* cnt) {
  const int c = blockIdx.x * blockDim.x + threadIdx.x;
  if (c < n_cells) {
    const int e = chosen[c];
    if (e >= 0) atomicAdd(cnt + e, 1);
  }
}
// one CTA of 512 threads (one per expert): cell offsets, tiles (expert blob pointer from eptr), route counts (warm hint).
// Each expert's run of positions starts on a multiple of 8 (runs padded to 8, the pad positions marked -1 in order):
// a tile's 8-cell fragment rows are then one 8-row block of the gathered x (one 128-byte line a load). At most 7 pad
// positions per expert, so positions < cells + 8 x n_expert.
[[maybe_unused]] static __global__ void __launch_bounds__(512) pf_moe_plan_kernel(int32_t* cnt, const uint64_t* eptr, int32_t* off, int32_t* fill,
                                                          PfTile* tiles, int32_t* n_tiles, unsigned long long* route, int n_expert,
                                                          unsigned int* flags, int32_t* order) {
  __shared__ int ws_c[16], ws_t[16];
  const int e = threadIdx.x, lane = e & 31, w = e >> 5;
  const int c = e < n_expert ? cnt[e] : 0, c8 = (c + 7) & ~7;
  const int nt = (c + kPfTok - 1) / kPfTok;
  int ic = c8, it = nt;  // inclusive scans (positions padded to 8)
#pragma unroll
  for (int o = 1; o < 32; o <<= 1) {
    const int y1 = __shfl_up_sync(0xffffffffu, ic, o), y2 = __shfl_up_sync(0xffffffffu, it, o);
    if (lane >= o) ic += y1, it += y2;
  }
  if (lane == 31) ws_c[w] = ic, ws_t[w] = it;
  __syncthreads();
  int bc = 0, bt = 0;
  for (int k = 0; k < w; ++k) bc += ws_c[k], bt += ws_t[k];
  const int oc = bc + ic - c8, ot = bt + it - nt;
  if (e < n_expert) {
    off[e] = oc;
    fill[e] = 0;
    if (c > 0) {
      const uint64_t wp = eptr[e];
      if (wp == 0) atomicOr(flags, 2u);  // an expert with rows has no weights in VRAM (stream / cache bug)
      for (int t = 0; t < nt; ++t) tiles[ot + t] = PfTile{wp, oc + kPfTok * t, min(kPfTok, c - kPfTok * t)};
      route[e] += static_cast<unsigned long long>(c);
      for (int i = c; i < c8; ++i) order[oc + i] = -1;
    }
    cnt[e] = 0;  // ready for the next sub-chunk
  }
  if (e == blockDim.x - 1) {
    n_tiles[0] = bt + it;
    n_tiles[1] = bc + ic;
  }
}
[[maybe_unused]] static __global__ void pf_moe_scatter_kernel(const int32_t* chosen, int n_cells, const int32_t* off, int32_t* fill, int32_t* order) {
  const int c = blockIdx.x * blockDim.x + threadIdx.x;
  if (c >= n_cells) return;
  const int e = chosen[c];
  if (e < 0) return;
  order[off[e] + atomicAdd(fill + e, 1)] = c;
}
// layer expert pointers: VRAM cache slot, else the stream buffer + the expert's offset in the layer's range
[[maybe_unused]] static __global__ void pf_eptr_kernel(const uint64_t* vram_ptr, const int64_t* soff, uint64_t buf, int n_expert, uint64_t* eptr) {
  const int e = blockIdx.x * blockDim.x + threadIdx.x;
  if (e >= n_expert) return;
  const uint64_t v = vram_ptr[e];
  eptr[e] = v ? v : (buf && soff[e] >= 0 ? buf + static_cast<uint64_t>(soff[e]) : 0ull);
}
// y = fixed-point sum of the routed experts + sg * shared; hyper_s += y * inj_s; the sum is cleared for the next use
[[maybe_unused]] static __global__ void pf_combine_kernel(const WindowHeader* hdr, unsigned long long* yfx, const float* sg, const float* shared,
                                  const float* inj, Dims d, float* hyper) {
  const int r = blockIdx.y, i = blockIdx.x * blockDim.x + threadIdx.x;
  if (r >= hdr->n_rows || i >= d.H) return;
  const int64_t k = static_cast<int64_t>(r) * d.H + i;
  const long long f = static_cast<long long>(yfx[k]);
  yfx[k] = 0ull;
  float y = __ll2float_rn(f) * 1.4551915228366852e-11f;  // 2^-36
  y += sg[r] * shared[k];
  for (int s = 0; s < d.HC; ++s) hyper[static_cast<int64_t>(r) * d.HCH + s * d.H + i] += y * inj[r * d.HC + s];
}

}  // namespace vx::kern
