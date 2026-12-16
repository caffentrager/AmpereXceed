#pragma once
#include "kern/dense_gemv_dec.cuh"
#include "kern/fitq_dense_gemv.cuh"

namespace vx::kern::dense {

// ---------------------------------------------------------------------------------------------------------------
// The wide kernel. 256 threads = 8 warps = (8 / KS) row groups x KS step splits. Rows of a block: (8 / KS) x RW.
// Branch-free inner loop: rows past the matrix are clamped to its last row and window rows past n_rows read row 0's
// input (their results are not stored), so every lane runs the same straight-line step.
// Q6_K's wide instances at T <= 2 compile to 127-163 registers (2 blocks / 16 warps per SM): the z GEMV 2560 -> 6144 R1
// ran latency-bound at 50 % DRAM bandwidth. A register cap of MINB blocks per SM: same code,
// arithmetic and order (same bits), only the register allocation changes.
#ifndef VX_Q6_MINB_RW2
#define VX_Q6_MINB_RW2 3
#endif
#ifndef VX_Q6_MINB_RW1
#define VX_Q6_MINB_RW1 4
#endif
template <int F, int T, int RW> struct WideMinB { static constexpr int value = 1; };
template <int T, int RW> struct WideMinB<T_Q6_K, T, RW> {
  static constexpr int value = T <= 2 ? (RW == 2 ? VX_Q6_MINB_RW2 : VX_Q6_MINB_RW1) : 1;
};
#if defined(CX_ARCH_PACK_AMPERE)
template <int T, int RW> struct WideMinB<T_Q8_0, T, RW> {
  static constexpr int value = T <= 2 ? 4 : 2;
};
#endif
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 610) && (__CUDA_ARCH__ < 700)
__device__ __forceinline__ void quant8_3limb_sm61(const float4& v0, const float4& v1, int32_t (&q0)[2], int32_t (&q1)[2],
                                                  int32_t (&q2)[2], float& d0, float& d1, float& d2, float& xsum) {
  const float xf[8] = {v0.x, v0.y, v0.z, v0.w, v1.x, v1.y, v1.z, v1.w};
  float mx = 0.f;
  xsum = 0.f;
#pragma unroll
  for (int k = 0; k < 8; ++k) {
    mx = fmaxf(mx, fabsf(xf[k]));
    xsum += xf[k];
  }
  const bool nz = mx >= 1e-30f;
  d0 = nz ? (mx * (1.f / 127.f)) : 0.f;
  const float inv0 = nz ? (127.f / mx) : 0.f;
  d1 = d0 * (1.f / 254.f);
  const float inv1 = (nz && d0 >= 1e-30f) ? (254.f / d0) : 0.f;
  d2 = d1 * (1.f / 254.f);
  const float inv2 = (nz && d1 >= 1e-30f) ? (254.f / d1) : 0.f;
#pragma unroll
  for (int w = 0; w < 2; ++w) {
    uint32_t pk0 = 0u, pk1 = 0u, pk2 = 0u;
#pragma unroll
    for (int b = 0; b < 4; ++b) {
      const float x = xf[4 * w + b];
      const int c0 = max(-127, min(127, __float2int_rn(x * inv0)));
      const float r1 = fmaf(-static_cast<float>(c0), d0, x);
      const int c1 = max(-127, min(127, __float2int_rn(r1 * inv1)));
      const float r2 = fmaf(-static_cast<float>(c1), d1, r1);
      const int c2 = max(-127, min(127, __float2int_rn(r2 * inv2)));
      pk0 |= (static_cast<uint32_t>(c0) & 0xffu) << (8 * b);
      pk1 |= (static_cast<uint32_t>(c1) & 0xffu) << (8 * b);
      pk2 |= (static_cast<uint32_t>(c2) & 0xffu) << (8 * b);
    }
    q0[w] = static_cast<int32_t>(pk0);
    q1[w] = static_cast<int32_t>(pk1);
    q2[w] = static_cast<int32_t>(pk2);
  }
}
#endif

template <int F, int T, int RW, int KS, class EP = EpStore>
__global__ void __launch_bounds__(256, WideMinB<F, T, RW>::value)
    gemv2_wide_kernel(const GemvArgs a, const EP ep, [[maybe_unused]] const int sm61_dp4a = 1) {
  using D = Dec<F>;
  constexpr int RG = 8 / KS;
  __shared__ float part[KS > 1 ? RG * KS * RW * T : 1];
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
  const int ks = warp % KS, rg = warp / KS;
  const int n = active_rows(a.hdr, a.rows, T);
  const typename D::Lane L = D::lane_init(lane);
  const float* xr[T];
#pragma unroll
  for (int t = 0; t < T; ++t) xr[t] = a.x + static_cast<int64_t>(t < n ? t : 0) * a.ldx;
  const int nblk = (a.total_rows + RG * RW - 1) / (RG * RW);
  const int nsteps = a.ncols / D::SC;
  // row groups are taken grid-stride (a launch may have fewer blocks than row groups); which block computes a row
  // does not change the row's summation order
  for (int bg = blockIdx.x; bg < nblk; bg += gridDim.x) {
    const int o0 = (bg * RG + rg) * RW;
    const uint8_t* wrow[RW];
#pragma unroll
    for (int i = 0; i < RW; ++i) {
      int s, lo;
      seg_of(a, min(o0 + i, a.total_rows - 1), s, lo);
      wrow[i] = a.seg[s].w + static_cast<int64_t>(lo) * a.seg[s].row_bytes;
    }
    float acc[RW][T];
#pragma unroll
    for (int i = 0; i < RW; ++i)
#pragma unroll
      for (int t = 0; t < T; ++t) acc[i][t] = 0.f;
    for (int st = ks; st < nsteps; st += KS) {
      typename D::Raw raw[RW];
#pragma unroll
      for (int i = 0; i < RW; ++i) D::load(wrow[i] + st * D::STEP_BYTES, L, raw[i]);
      typename D::Sc sc[RW];
#pragma unroll
      for (int i = 0; i < RW; ++i) D::scales(raw[i], L, sc[i]);
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 610) && (__CUDA_ARCH__ < 700)
      if constexpr (F == T_Q8_0 || F == T_Q4_K || F == T_Q6_K) {
        if (sm61_dp4a != 0) {
          constexpr int NSUB = D::G / 2;
#pragma unroll
          for (int sub = 0; sub < NSUB; ++sub) {
            int32_t xq0[T][2], xq1[T][2], xq2[T][2];
            float xd0[T], xd1[T], xd2[T], xsum8[T];
#pragma unroll
            for (int t = 0; t < T; ++t) {
              const float4 xv0 = __ldg(reinterpret_cast<const float4*>(xr[t] + st * D::SC + L.col[2 * sub]));
              const float4 xv1 = __ldg(reinterpret_cast<const float4*>(xr[t] + st * D::SC + L.col[2 * sub + 1]));
              quant8_3limb_sm61(xv0, xv1, xq0[t], xq1[t], xq2[t], xd0[t], xd1[t], xd2[t], xsum8[t]);
            }
#pragma unroll
            for (int i = 0; i < RW; ++i) {
              int32_t wq0 = 0, wq1 = 0;
              float wsc = 0.f, wmn = 0.f;
              if constexpr (F == T_Q8_0) {
                wq0 = static_cast<int32_t>(raw[i].q.x);
                wq1 = static_cast<int32_t>(raw[i].q.y);
                wsc = sc[i].d;
              } else if constexpr (F == T_Q4_K) {
                wq0 = static_cast<int32_t>(sub ? ((raw[i].q.x >> 4) & 0x0f0f0f0fu) : (raw[i].q.x & 0x0f0f0f0fu));
                wq1 = static_cast<int32_t>(sub ? ((raw[i].q.y >> 4) & 0x0f0f0f0fu) : (raw[i].q.y & 0x0f0f0f0fu));
                wsc = sub ? sc[i].d1 : sc[i].d0;
                wmn = sub ? sc[i].m1 : sc[i].m0;
              } else if constexpr (F == T_Q6_K) {
                const int lsh = sub ? 4 : 0, hsh = L.hs + (sub ? 4 : 0);
                const uint32_t u0 = ((raw[i].ql.x >> lsh) & 0x0f0f0f0fu) | (((raw[i].qh.x >> hsh) & 0x03030303u) << 4);
                const uint32_t u1 = ((raw[i].ql.y >> lsh) & 0x0f0f0f0fu) | (((raw[i].qh.y >> hsh) & 0x03030303u) << 4);
                wq0 = static_cast<int32_t>((u0 + 0x60606060u) ^ 0x80808080u);
                wq1 = static_cast<int32_t>((u1 + 0x60606060u) ^ 0x80808080u);
                wsc = sub ? sc[i].s1 : sc[i].s0;
              }
#pragma unroll
              for (int t = 0; t < T; ++t) {
                const int s0 = __dp4a(wq1, xq0[t][1], __dp4a(wq0, xq0[t][0], 0));
                const int s1 = __dp4a(wq1, xq1[t][1], __dp4a(wq0, xq1[t][0], 0));
                const int s2 = __dp4a(wq1, xq2[t][1], __dp4a(wq0, xq2[t][0], 0));
                const float dot = fmaf(static_cast<float>(s0), xd0[t], fmaf(static_cast<float>(s1), xd1[t], static_cast<float>(s2) * xd2[t]));
                acc[i][t] = fmaf(wsc, dot, acc[i][t]);
                if constexpr (F == T_Q4_K) acc[i][t] = fmaf(-wmn, xsum8[t], acc[i][t]);
              }
            }
          }
          continue;
        }
      }
#endif
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
      if constexpr (F == T_Q8_0) {
        if (sm61_dp4a != 0) {
          float4 xv0[T], xv1[T];
#pragma unroll
          for (int t = 0; t < T; ++t) {
            xv0[t] = __ldg(reinterpret_cast<const float4*>(xr[t] + st * D::SC + L.col[0]));
            xv1[t] = __ldg(reinterpret_cast<const float4*>(xr[t] + st * D::SC + L.col[1]));
          }
#pragma unroll
          for (int i = 0; i < RW; ++i) {
            const uint32_t v0 = raw[i].q.x ^ 0x80808080u;
            const uint32_t v1 = raw[i].q.y ^ 0x80808080u;
            const float sd = sc[i].d;
            if constexpr (T == 1) {
              float p = fmaf(u8f_minus<128>(v0, 0), xv0[0].x, 0.f);
              p = fmaf(u8f_minus<128>(v0, 1), xv0[0].y, p);
              p = fmaf(u8f_minus<128>(v0, 2), xv0[0].z, p);
              p = fmaf(u8f_minus<128>(v0, 3), xv0[0].w, p);
              p = fmaf(u8f_minus<128>(v1, 0), xv1[0].x, p);
              p = fmaf(u8f_minus<128>(v1, 1), xv1[0].y, p);
              p = fmaf(u8f_minus<128>(v1, 2), xv1[0].z, p);
              p = fmaf(u8f_minus<128>(v1, 3), xv1[0].w, p);
              acc[i][0] = fmaf(p, sd, acc[i][0]);
            } else {
              float p_t[T];
              {
                const float w0 = u8f_minus<128>(v0, 0), w1 = u8f_minus<128>(v0, 1);
                const float w2 = u8f_minus<128>(v0, 2), w3 = u8f_minus<128>(v0, 3);
#pragma unroll
                for (int t = 0; t < T; ++t) {
                  float p = fmaf(w0, xv0[t].x, 0.f);
                  p = fmaf(w1, xv0[t].y, p);
                  p = fmaf(w2, xv0[t].z, p);
                  p_t[t] = fmaf(w3, xv0[t].w, p);
                }
              }
              {
                const float w4 = u8f_minus<128>(v1, 0), w5 = u8f_minus<128>(v1, 1);
                const float w6 = u8f_minus<128>(v1, 2), w7 = u8f_minus<128>(v1, 3);
#pragma unroll
                for (int t = 0; t < T; ++t) {
                  float p = fmaf(w4, xv1[t].x, p_t[t]);
                  p = fmaf(w5, xv1[t].y, p);
                  p = fmaf(w6, xv1[t].z, p);
                  p = fmaf(w7, xv1[t].w, p);
                  acc[i][t] = fmaf(p, sd, acc[i][t]);
                }
              }
            }
          }
          continue;
        }
      }
#endif
#pragma unroll
      for (int g = 0; g < D::G; ++g) {
        float4 xv[T];
#pragma unroll
        for (int t = 0; t < T; ++t) xv[t] = __ldg(reinterpret_cast<const float4*>(xr[t] + st * D::SC + L.col[g]));
#pragma unroll
        for (int i = 0; i < RW; ++i) {
          float w[4];
          D::dec4(raw[i], sc[i], L, g, w);
#pragma unroll
          for (int t = 0; t < T; ++t) {
            float v = acc[i][t];
            v = fmaf(w[0], xv[t].x, v);
            v = fmaf(w[1], xv[t].y, v);
            v = fmaf(w[2], xv[t].z, v);
            v = fmaf(w[3], xv[t].w, v);
            acc[i][t] = v;
          }
        }
      }
    }
#pragma unroll
    for (int i = 0; i < RW; ++i)
#pragma unroll
      for (int t = 0; t < T; ++t) acc[i][t] = group_sum<32>(acc[i][t]);
    if constexpr (KS == 1) {
      // lane i * T + t stores (row i, window row t): the butterfly left every sum in every lane, and the output stages
      // (inject / combine) then run on RW x T lanes in parallel
      if (lane < RW * T) {
        const int i = lane / T, t = lane % T;
        float v = 0.f;
#pragma unroll
        for (int ii = 0; ii < RW; ++ii)
#pragma unroll
          for (int tt = 0; tt < T; ++tt)
            if (ii * T + tt == lane) v = acc[ii][tt];
        if (o0 + i < a.total_rows && t < n) {
          int s, lo;
          seg_of(a, o0 + i, s, lo);
          ep.store(a, s, lo, t, v);
        }
      }
    } else {
      if (lane == 0)
#pragma unroll
        for (int i = 0; i < RW; ++i)
#pragma unroll
          for (int t = 0; t < T; ++t) part[((rg * KS + ks) * RW + i) * T + t] = acc[i][t];
      __syncthreads();
      if (ks == 0 && lane < RW * T) {
        const int i = lane / T, t = lane % T;
        const int o = o0 + i;
        if (o < a.total_rows && t < n) {
          float v = part[((rg * KS + 0) * RW + i) * T + t];
          for (int k = 1; k < KS; ++k) v += part[((rg * KS + k) * RW + i) * T + t];
          int s, lo;
          seg_of(a, o, s, lo);
          ep.store(a, s, lo, t, v);
        }
      }
      __syncthreads();  // part[] is reused by the next row group
    }
  }
}


template <int F, int T, int LPR, class EP = EpStore>
__global__ void __launch_bounds__(256) gemv2_narrow_kernel(const GemvArgs a, const EP ep, [[maybe_unused]] const int sm61_dp4a = 1) {
  using U = Unit<F>;
  constexpr int RPW = 32 / LPR;
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, li = lane % LPR;
  const int og = (blockIdx.x * 8 + warp) * RPW + lane / LPR;
  const bool valid = og < a.total_rows;
  int s, o;
  seg_of(a, min(og, a.total_rows - 1), s, o);
  const int n = active_rows(a.hdr, a.rows, T);
  const float* xr[T];
#pragma unroll
  for (int t = 0; t < T; ++t) xr[t] = a.x + static_cast<int64_t>(t < n ? t : 0) * a.ldx;
  float acc[T];
#pragma unroll
  for (int t = 0; t < T; ++t) acc[t] = 0.f;
  {
    const uint8_t* row = a.seg[s].w + static_cast<int64_t>(o) * a.seg[s].row_bytes;
    const int nu = a.ncols / U::UC;
    for (int u = li; u < nu; u += LPR) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 610) && (__CUDA_ARCH__ < 700)
      if constexpr (F == T_Q4_0 || F == T_Q8_0) {
        if (sm61_dp4a != 0) {
          const uint8_t* b = row + (F == T_Q8_0 ? 34 : 18) * u;
          const float wd = f16f(ld16_al2(b));
          int32_t wq[8];
          if constexpr (F == T_Q8_0) {
#pragma unroll
            for (int k = 0; k < 4; ++k) {
              const uint2 q = ld8_unal(b + 2 + 8 * k);
              wq[2 * k] = static_cast<int32_t>(q.x);
              wq[2 * k + 1] = static_cast<int32_t>(q.y);
            }
          } else {
            const uint2 q0 = ld8_unal(b + 2), q1 = ld8_unal(b + 10);
            const uint32_t qw[4] = {q0.x, q0.y, q1.x, q1.y};
#pragma unroll
            for (int k = 0; k < 4; ++k) {
              wq[k] = static_cast<int32_t>(((qw[k] & 0x0f0f0f0fu) + 0x78787878u) ^ 0x80808080u);
              wq[4 + k] = static_cast<int32_t>((((qw[k] >> 4) & 0x0f0f0f0fu) + 0x78787878u) ^ 0x80808080u);
            }
          }
#pragma unroll
          for (int sub = 0; sub < 4; ++sub) {
#pragma unroll
            for (int t = 0; t < T; ++t) {
              const float4 xv0 = __ldg(reinterpret_cast<const float4*>(xr[t] + 32 * u) + 2 * sub);
              const float4 xv1 = __ldg(reinterpret_cast<const float4*>(xr[t] + 32 * u) + 2 * sub + 1);
              int32_t xq0[2], xq1[2], xq2[2];
              float xd0, xd1, xd2, xsum_unused;
              quant8_3limb_sm61(xv0, xv1, xq0, xq1, xq2, xd0, xd1, xd2, xsum_unused);
              const int s0 = __dp4a(wq[2 * sub + 1], xq0[1], __dp4a(wq[2 * sub], xq0[0], 0));
              const int s1 = __dp4a(wq[2 * sub + 1], xq1[1], __dp4a(wq[2 * sub], xq1[0], 0));
              const int s2 = __dp4a(wq[2 * sub + 1], xq2[1], __dp4a(wq[2 * sub], xq2[0], 0));
              const float dot = fmaf(static_cast<float>(s0), xd0, fmaf(static_cast<float>(s1), xd1, static_cast<float>(s2) * xd2));
              acc[t] = fmaf(wd, dot, acc[t]);
            }
          }
          continue;
        }
      }
#endif
      float w[U::UC];
      U::dec(row, u, w);
#pragma unroll
      for (int c4 = 0; c4 < U::UC / 4; ++c4) {
#pragma unroll
        for (int t = 0; t < T; ++t) {
          const float4 xv = __ldg(reinterpret_cast<const float4*>(xr[t] + U::UC * u) + c4);
          float v = acc[t];
          v = fmaf(w[4 * c4], xv.x, v);
          v = fmaf(w[4 * c4 + 1], xv.y, v);
          v = fmaf(w[4 * c4 + 2], xv.z, v);
          v = fmaf(w[4 * c4 + 3], xv.w, v);
          acc[t] = v;
        }
      }
    }
  }
#pragma unroll
  for (int t = 0; t < T; ++t) {
    const float v = group_sum<LPR>(acc[t]);  // every lane of the group holds the sum: lane li stores rows t = li mod LPR
    if (valid && li == t % LPR && t < n) ep.store(a, s, o, t, v);
  }
}


#if defined(CX_ARCH_PACK_AMPERE)
template <int RW, int KS, class EP>
__global__ void __launch_bounds__(128, 6)
    gemv2_q8_r1_dp4a_kernel(const GemvArgs a, const EP ep) {
  q8_r1_dp4a_body<RW, KS, EP>(a, ep, static_cast<int>(blockIdx.x), static_cast<int>(gridDim.x));
}


template <class EP>
inline bool try_launch_gemv2_q8_r1_dp4a(const GemvArgs& a, const EP& ep, cudaStream_t st) {
  if (!ampere_q8_r1_dp4a_on() || !compiled_ampere_q8_r1_sm80()) return false;
  if (a.ncols < 512 || (a.ncols & 255) != 0 || a.total_rows < 256) return false;
  if ((reinterpret_cast<uintptr_t>(a.x) & 15) != 0) return false;
  for (int i = 0; i < a.nseg; ++i) {
    if ((reinterpret_cast<uintptr_t>(a.seg[i].w) & 15) != 0 || (a.seg[i].row_bytes & 15) != 0) return false;
  }
  const int nsteps = a.ncols >> 8;
  if (nsteps >= 4 && a.total_rows <= 4096) {
    const unsigned blocks = static_cast<unsigned>((a.total_rows + 3) / 4);
    gemv2_q8_r1_dp4a_kernel<4, 4, EP><<<blocks, 128, 0, st>>>(a, ep);
    return true;
  }
  if (nsteps >= 4 && a.total_rows <= 16384) {
    const unsigned blocks = static_cast<unsigned>((a.total_rows + 7) / 8);
    gemv2_q8_r1_dp4a_kernel<4, 2, EP><<<blocks, 128, 0, st>>>(a, ep);
    return true;
  }
  if (nsteps >= 2 && a.total_rows <= 4096) {
    const unsigned blocks = static_cast<unsigned>((a.total_rows + 3) / 4);
    gemv2_q8_r1_dp4a_kernel<2, 2, EP><<<blocks, 128, 0, st>>>(a, ep);
    return true;
  }
  const unsigned blocks = static_cast<unsigned>((a.total_rows + 15) / 16);
  gemv2_q8_r1_dp4a_kernel<4, 1, EP><<<blocks, 128, 0, st>>>(a, ep);
  return true;
}
#endif

template <int F, int T, class EP = EpStore>
inline void gemv2_launch_t(const GemvArgs& a, const Shape& s, cudaStream_t st, const EP& ep = EP{}) {
  const int dp4a = gemv2_sm61_dp4a_flag();
#if defined(CX_ARCH_PACK_AMPERE)
  if constexpr (F == T_Q8_0 && T == 1) {
    if (dp4a != 0 && try_launch_gemv2_q8_r1_dp4a(a, ep, st)) return;
  }
#endif
  if constexpr (WideOk<F>::value) {
    if (s.wide) {
#define VX_W(RW, KS) if (s.rw == RW && s.ks == KS) { gemv2_wide_kernel<F, T, RW, KS, EP><<<s.blocks, 256, 0, st>>>(a, ep, dp4a); return; }
      VX_W(1, 1) VX_W(1, 2) VX_W(1, 4) VX_W(1, 8) VX_W(2, 1) VX_W(2, 2) VX_W(2, 4) VX_W(2, 8)
#undef VX_W
      return;
    }
  }
  if constexpr (F == T_F16 || F == T_BF16 || F == T_F32 || F == T_Q4_0 || F == T_Q4_1 || F == T_Q5_0 || F == T_Q5_1 ||
                F == T_Q8_0 || F == T_Q8_1 || F == T_IQ4_NL || F == T_Q2_0 || F == T_GGML_NVFP4 || F == T_Q1_0 ||
                F == T_MXFP4 || F == T_NVFP4 || F == T_NVFP3 || F == T_Q2_K || F == T_Q3_K || F == T_IQ2_S ||
                F == T_Q4_K || F == T_Q5_K || F == T_Q6_K || F == T_IQ4_XS || F == T_IQ3_XXS || F == T_IQ3_S) {
    if (a.ncols <= 0 || (a.ncols % Unit<F>::UC) != 0)
      ::vx::fail("gemv2: column width {} is not a multiple of unit {} for ggml type {}", a.ncols, Unit<F>::UC, F);
    if constexpr (F == T_Q2_K || F == T_Q3_K || F == T_IQ2_S || F == T_Q4_K || F == T_Q5_K || F == T_Q6_K ||
                  F == T_IQ4_XS || F == T_IQ3_XXS || F == T_IQ3_S) {
      if ((a.ncols % 256) != 0)
        ::vx::fail("gemv2: column width {} is not a multiple of 256 for ggml type {}", a.ncols, F);
    }
    switch (s.lpr) {
      case 32: gemv2_narrow_kernel<F, T, 32, EP><<<s.blocks, 256, 0, st>>>(a, ep, dp4a); return;
      case 16: gemv2_narrow_kernel<F, T, 16, EP><<<s.blocks, 256, 0, st>>>(a, ep, dp4a); return;
      case 8: gemv2_narrow_kernel<F, T, 8, EP><<<s.blocks, 256, 0, st>>>(a, ep, dp4a); return;
      case 4: gemv2_narrow_kernel<F, T, 4, EP><<<s.blocks, 256, 0, st>>>(a, ep, dp4a); return;
      case 2: gemv2_narrow_kernel<F, T, 2, EP><<<s.blocks, 256, 0, st>>>(a, ep, dp4a); return;
      default: gemv2_narrow_kernel<F, T, 1, EP><<<s.blocks, 256, 0, st>>>(a, ep, dp4a); return;
    }
  } else {
    ::vx::fail("gemv2: unsupported narrow shape (ggml type {}, K {}, rows {})", F, a.ncols, a.total_rows);
  }
}


template <int F>
inline constexpr bool gemv2_t3_slower = F == T_Q6_K || F == T_Q8_0 || F == T_BF16 || F == T_F16 || F == T_F32;
template <int F, class EP = EpStore>
inline void gemv2_launch_f(const GemvArgs& a, int T, cudaStream_t st, const EP& ep = EP{}) {
  const Shape s = gemv2_shape<F>(a.ncols, a.total_rows, T == 3 && gemv2_t3_slower<F> ? 4 : T);
  switch (T) {
    case 1: gemv2_launch_t<F, 1, EP>(a, s, st, ep); break;
    case 2: gemv2_launch_t<F, 2, EP>(a, s, st, ep); break;
    case 3:
      if constexpr (gemv2_t3_slower<F>) gemv2_launch_t<F, 4, EP>(a, s, st, ep);
      else gemv2_launch_t<F, 3, EP>(a, s, st, ep);
      break;
    case 4: gemv2_launch_t<F, 4, EP>(a, s, st, ep); break;
    default: gemv2_launch_t<F, 8, EP>(a, s, st, ep); break;
  }
}

// ---------------------------------------------------------------------------------------------------------------
// Patch 10d: Single-weight-read T = 16 wide GEMV kernel (RW = 1, 100% bit-identical FP32 summation order to T = 1..8).
// Reads each dense weight tile ONCE from HBM and accumulates all <= 16 rows in 16 FP32 registers (~50 regs/thread).
template <int F, int KS, class EP = EpStore>
__global__ void __launch_bounds__(256, 2)
    gemv2_wide_t16_kernel(const GemvArgs a, const EP ep) {
  using D = Dec<F>;
  constexpr int T = 16;
  constexpr int RG = 8 / KS;
  __shared__ float part[KS > 1 ? RG * KS * T : 1];
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
  const int ks = warp % KS, rg = warp / KS;
  const int n = active_rows(a.hdr, a.rows, T);
  const typename D::Lane L = D::lane_init(lane);
  const int nblk = (a.total_rows + RG - 1) / RG;
  const int nsteps = a.ncols / D::SC;
  for (int bg = blockIdx.x; bg < nblk; bg += gridDim.x) {
    const int o0 = bg * RG + rg;
    int s_w, lo_w;
    seg_of(a, min(o0, a.total_rows - 1), s_w, lo_w);
    const uint8_t* wrow = a.seg[s_w].w + static_cast<int64_t>(lo_w) * a.seg[s_w].row_bytes;
    float acc[T];
#pragma unroll
    for (int t = 0; t < T; ++t) acc[t] = 0.f;
    for (int st = ks; st < nsteps; st += KS) {
      typename D::Raw raw;
      D::load(wrow + st * D::STEP_BYTES, L, raw);
      typename D::Sc sc;
      D::scales(raw, L, sc);
#pragma unroll
      for (int g = 0; g < D::G; ++g) {
        float w[4];
        D::dec4(raw, sc, L, g, w);
        const int col4 = (st * D::SC + L.col[g]) >> 2;
#pragma unroll
        for (int t = 0; t < T; ++t) {
          const float4 xv = __ldg(reinterpret_cast<const float4*>(a.x + static_cast<int64_t>(t < n ? t : 0) * a.ldx) + col4);
          float v = acc[t];
          v = fmaf(w[0], xv.x, v);
          v = fmaf(w[1], xv.y, v);
          v = fmaf(w[2], xv.z, v);
          v = fmaf(w[3], xv.w, v);
          acc[t] = v;
        }
      }
    }
#pragma unroll
    for (int t = 0; t < T; ++t) acc[t] = group_sum<32>(acc[t]);
    if constexpr (KS == 1) {
      if (lane < T) {
        float v = 0.f;
#pragma unroll
        for (int tt = 0; tt < T; ++tt)
          if (tt == lane) v = acc[tt];
        if (o0 < a.total_rows && lane < n) ep.store(a, s_w, lo_w, lane, v);
      }
    } else {
      if (lane == 0) {
#pragma unroll
        for (int t = 0; t < T; ++t) part[(rg * KS + ks) * T + t] = acc[t];
      }
      __syncthreads();
      if (ks == 0 && lane < T) {
        if (o0 < a.total_rows && lane < n) {
          float v = part[(rg * KS + 0) * T + lane];
#pragma unroll
          for (int k = 1; k < KS; ++k) v += part[(rg * KS + k) * T + lane];
          ep.store(a, s_w, lo_w, lane, v);
        }
      }
      __syncthreads();
    }
  }
}


template <int F, class EP = EpStore>
inline void gemv2_launch_t16_f(const GemvArgs& a, cudaStream_t st, const EP& ep = EP{}) {
  const int steps = a.ncols / Dec<F>::SC;
  const long warps1 = a.total_rows;
  int ks = 1;
  while (ks < 8 && ks * 2 <= steps && warps1 * ks < 2048) ks *= 2;
  const int rg = 8 / ks;
  const int blocks = (a.total_rows + rg - 1) / rg;
  switch (ks) {
    case 1: gemv2_wide_t16_kernel<F, 1, EP><<<blocks, 256, 0, st>>>(a, ep); return;
    case 2: gemv2_wide_t16_kernel<F, 2, EP><<<blocks, 256, 0, st>>>(a, ep); return;
    case 4: gemv2_wide_t16_kernel<F, 4, EP><<<blocks, 256, 0, st>>>(a, ep); return;
    default: gemv2_wide_t16_kernel<F, 8, EP><<<blocks, 256, 0, st>>>(a, ep); return;
  }
}


template <class EP = EpStore>
inline void launch_gemv2_t16_ep_impl(int type, const GemvArgs& a, const EP& ep, cudaStream_t st) {
  switch (type) {
    case T_F16: gemv2_launch_t16_f<T_F16, EP>(a, st, ep); break;
    case T_BF16: gemv2_launch_t16_f<T_BF16, EP>(a, st, ep); break;
    case T_F32: gemv2_launch_t16_f<T_F32, EP>(a, st, ep); break;
    case T_Q8_0: gemv2_launch_t16_f<T_Q8_0, EP>(a, st, ep); break;
    case T_Q4_K: gemv2_launch_t16_f<T_Q4_K, EP>(a, st, ep); break;
    case T_Q5_K: gemv2_launch_t16_f<T_Q5_K, EP>(a, st, ep); break;
    case T_Q6_K: gemv2_launch_t16_f<T_Q6_K, EP>(a, st, ep); break;
    case T_IQ4_XS: gemv2_launch_t16_f<T_IQ4_XS, EP>(a, st, ep); break;
    default: vx::fail("launch_gemv2_t16_ep: unsupported type {}", type);
  }
}


template <class EP>
inline void launch_gemv2_ep_impl(int type, const GemvArgs& a, int T, const EP& ep, cudaStream_t st) {
  switch (type) {
    case T_F16: gemv2_launch_f<T_F16, EP>(a, T, st, ep); break;
    case T_BF16: gemv2_launch_f<T_BF16, EP>(a, T, st, ep); break;
    case T_F32: gemv2_launch_f<T_F32, EP>(a, T, st, ep); break;
    case T_Q4_0: gemv2_launch_f<T_Q4_0, EP>(a, T, st, ep); break;
    case T_Q4_1: gemv2_launch_f<T_Q4_1, EP>(a, T, st, ep); break;
    case T_Q5_0: gemv2_launch_f<T_Q5_0, EP>(a, T, st, ep); break;
    case T_Q5_1: gemv2_launch_f<T_Q5_1, EP>(a, T, st, ep); break;
    case T_Q8_0: gemv2_launch_f<T_Q8_0, EP>(a, T, st, ep); break;
    case T_Q8_1: gemv2_launch_f<T_Q8_1, EP>(a, T, st, ep); break;
    case T_Q2_0: gemv2_launch_f<T_Q2_0, EP>(a, T, st, ep); break;
    case T_GGML_NVFP4: gemv2_launch_f<T_GGML_NVFP4, EP>(a, T, st, ep); break;
    case T_Q1_0: gemv2_launch_f<T_Q1_0, EP>(a, T, st, ep); break;
    case T_IQ4_NL: gemv2_launch_f<T_IQ4_NL, EP>(a, T, st, ep); break;
    case T_MXFP4: gemv2_launch_f<T_MXFP4, EP>(a, T, st, ep); break;
    case T_NVFP4: gemv2_launch_f<T_NVFP4, EP>(a, T, st, ep); break;
    case T_NVFP3: gemv2_launch_f<T_NVFP3, EP>(a, T, st, ep); break;
    case T_Q2_K: gemv2_launch_f<T_Q2_K, EP>(a, T, st, ep); break;
    case T_Q3_K: gemv2_launch_f<T_Q3_K, EP>(a, T, st, ep); break;
    case T_Q4_K: gemv2_launch_f<T_Q4_K, EP>(a, T, st, ep); break;
    case T_Q5_K: gemv2_launch_f<T_Q5_K, EP>(a, T, st, ep); break;
    case T_Q6_K: gemv2_launch_f<T_Q6_K, EP>(a, T, st, ep); break;
    case T_IQ2_S: gemv2_launch_f<T_IQ2_S, EP>(a, T, st, ep); break;
    case T_IQ4_XS: gemv2_launch_f<T_IQ4_XS, EP>(a, T, st, ep); break;
    case T_IQ3_XXS: gemv2_launch_f<T_IQ3_XXS, EP>(a, T, st, ep); break;
    case T_IQ3_S: gemv2_launch_f<T_IQ3_S, EP>(a, T, st, ep); break;
    case T_FITQ_T2: fitq_k::launch_fitq_gemv2<T_FITQ_T2, EP>(a, T, st, ep); break;
    case T_FITQ_T2P5: fitq_k::launch_fitq_gemv2<T_FITQ_T2P5, EP>(a, T, st, ep); break;
    case T_FITQ_T3: fitq_k::launch_fitq_gemv2<T_FITQ_T3, EP>(a, T, st, ep); break;
    case T_FITQ_T3P5: fitq_k::launch_fitq_gemv2<T_FITQ_T3P5, EP>(a, T, st, ep); break;
    case T_FITQ_T4: fitq_k::launch_fitq_gemv2<T_FITQ_T4, EP>(a, T, st, ep); break;
    case T_FITQ_T5: fitq_k::launch_fitq_gemv2<T_FITQ_T5, EP>(a, T, st, ep); break;
    default: vx::fail("launch_gemv2_ep: no gemv2 kernel with an output stage for ggml type {} (K {}, rows {})", type, a.ncols, a.total_rows);
  }
}


}  // namespace vx::kern::dense
