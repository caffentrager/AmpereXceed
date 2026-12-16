#pragma once
// dense_tc2x.cuh - extended TC2 v3 Tensor Core GEMV
// (src/kern/dense_tc2_v3.cuh) for Q4_K / Q5_K / IQ4_XS / Q6_K, in namespace tc2x.
// Isolates K-quant min-offset and IQ4_XS LUT handling from the base Q6_K kernel.
// Same kernel as tc2v3::tc2_kernel (8-row warps, one super-block item ahead in registers, the warp's shared copy, exact
// integer codes as fp16 A fragments, the 16-column fresh accumulator scaled in fp32, hi + lo activations, resident
// blocks, the s-ordered K-split tail) with two additions:
//   - K-quants (Q4_K, Q5_K): value = d sc q - dmin m. The MMA takes the exact codes q, d sc scales the fresh 16-column
//     accumulator as before, and dmin m times the 16-column sum of the staged activations (hi and lo B columns
//     separately) is subtracted. The sums are made once per block after staging, in a fixed order (no atomics).
//   - IQ4_XS: the 4-bit index goes through kvalues (a 16-byte table, two PRMT + a select) and enters as an exact fp16
//     integer (kvalues + 128 as a byte, 1024 + 128 bias); the scale d (ls - 32) is exact in fp32.
// Column map (all three, as Q6_K): in half n (128 columns) quadpair qp, sub-step hs, k-step m: columns
// 128 n + 64 hs + 16 qp + 4 m + 0..3; that 16-column group lies inside the 32-column sub-block 4 n + 2 hs + (qp >> 1).
#include <atomic>
#include <cstdlib>
#include <type_traits>
#include <utility>

#include "kern/dense_tc2_v3.cuh"

namespace vx::kern::dense::tc2x {

template <int F> struct Tx;

// byte k (0..11) of the 12 K-quant scale bytes held in three words
__device__ __forceinline__ int kbyte(uint32_t s0, uint32_t s1, uint32_t s2, int k) {
  const uint32_t w = k < 4 ? s0 : (k < 8 ? s1 : s2);
  return static_cast<int>((w >> (8 * (k & 3))) & 0xffu);
}
// ggml get_scale_min_k4: 6-bit scale and min of sub-block j
__device__ __forceinline__ void k4_scm(uint32_t s0, uint32_t s1, uint32_t s2, int j, int& sc, int& m) {
  if (j < 4) {
    sc = kbyte(s0, s1, s2, j) & 63;
    m = kbyte(s0, s1, s2, j + 4) & 63;
  } else {
    sc = (kbyte(s0, s1, s2, j + 4) & 0xF) | ((kbyte(s0, s1, s2, j - 4) >> 6) << 4);
    m = (kbyte(s0, s1, s2, j + 4) >> 4) | ((kbyte(s0, s1, s2, j) >> 6) << 4);
  }
}
struct KRaw {
  uint32_t q[8], qh[4], d;
  int sc_lo, sc_hi, m_lo, m_hi, b_lo;
};

// Q4_K: 144-byte super-blocks (d, dmin fp16, scales[12], qs[128]); 64-column group j: qs bytes 32 j .. 32 j + 31, low
// nibbles = columns 64 j + l, high nibbles = 64 j + 32 + l. Blocks are 4-byte aligned (no shift).
template <> struct Tx<T_Q4_K> {
  static constexpr int QK = 256, BLOCK = 144, HALVES = 2, KH = 128, WORDS = 36, RS = 40;
  static constexpr bool MIN = true;
  using Raw = KRaw;
  static __device__ __forceinline__ void read(const uint32_t* srow, int half, int qp, uint32_t, Raw& r) {
    const int o = 4 + 16 * half + 4 * (qp & 1);
    const uint4 a = *reinterpret_cast<const uint4*>(srow + o), b = *reinterpret_cast<const uint4*>(srow + o + 8);
    r.q[0] = a.x, r.q[1] = a.y, r.q[2] = a.z, r.q[3] = a.w, r.q[4] = b.x, r.q[5] = b.y, r.q[6] = b.z, r.q[7] = b.w;
    r.d = srow[0];
    const int j = 4 * half + (qp >> 1);
    k4_scm(srow[1], srow[2], srow[3], j, r.sc_lo, r.m_lo);
    k4_scm(srow[1], srow[2], srow[3], j + 2, r.sc_hi, r.m_hi);
  }
  static __device__ __forceinline__ void scales(const Raw& r, float& s_lo, float& s_hi, float& m_lo, float& m_hi) {
    const float d = f16f(r.d & 0xffffu), dm = f16f(r.d >> 16);
    s_lo = __fmul_rn(d, static_cast<float>(r.sc_lo)), s_hi = __fmul_rn(d, static_cast<float>(r.sc_hi));
    m_lo = __fmul_rn(dm, static_cast<float>(r.m_lo)), m_hi = __fmul_rn(dm, static_cast<float>(r.m_hi));
  }
  static __device__ __forceinline__ void frag(const Raw& r, int qp, int m, int hs, uint32_t& a0, uint32_t& a1) {
    const uint32_t w = r.q[4 * hs + m];
    const uint32_t c = (qp >> 1) ? (w >> 4) & 0x0F0F0F0Fu : w & 0x0F0F0F0Fu;
    a0 = tc2_code2(c, 0x4140u, 0x64006400u);  // 1024: q exact
    a1 = tc2_code2(c, 0x4342u, 0x64006400u);
  }
  static __device__ __forceinline__ int col(int qp, int m, int hs) { return 64 * hs + 16 * qp + 4 * m; }
};

// Q5_K: 176-byte super-blocks (d, dmin, scales[12], qh[32], qs[128]); qs as Q4_K, the fifth bit of column 64 j + l is
// qh[l] bit 2 j, of 64 j + 32 + l bit 2 j + 1.
template <> struct Tx<T_Q5_K> {
  static constexpr int QK = 256, BLOCK = 176, HALVES = 2, KH = 128, WORDS = 44, RS = 72;
  static constexpr bool MIN = true;
  using Raw = KRaw;
  static __device__ __forceinline__ void read(const uint32_t* srow, int half, int qp, uint32_t, Raw& r) {
    const int o = 12 + 16 * half + 4 * (qp & 1);
    const uint4 a = *reinterpret_cast<const uint4*>(srow + o), b = *reinterpret_cast<const uint4*>(srow + o + 8);
    const uint4 h = *reinterpret_cast<const uint4*>(srow + 4 + 4 * (qp & 1));
    r.q[0] = a.x, r.q[1] = a.y, r.q[2] = a.z, r.q[3] = a.w, r.q[4] = b.x, r.q[5] = b.y, r.q[6] = b.z, r.q[7] = b.w;
    r.qh[0] = h.x, r.qh[1] = h.y, r.qh[2] = h.z, r.qh[3] = h.w;
    r.d = srow[0];
    const int j = 4 * half + (qp >> 1);
    k4_scm(srow[1], srow[2], srow[3], j, r.sc_lo, r.m_lo);
    k4_scm(srow[1], srow[2], srow[3], j + 2, r.sc_hi, r.m_hi);
    r.b_lo = 4 * half + (qp >> 1);
  }
  static __device__ __forceinline__ void scales(const Raw& r, float& s_lo, float& s_hi, float& m_lo, float& m_hi) {
    Tx<T_Q4_K>::scales(r, s_lo, s_hi, m_lo, m_hi);
  }
  static __device__ __forceinline__ void frag(const Raw& r, int qp, int m, int hs, uint32_t& a0, uint32_t& a1) {
    const uint32_t w = r.q[4 * hs + m];
    const uint32_t lo = (qp >> 1) ? (w >> 4) & 0x0F0F0F0Fu : w & 0x0F0F0F0Fu;
    const uint32_t c = lo | (((r.qh[m] >> (r.b_lo + 2 * hs)) & 0x01010101u) << 4);
    a0 = tc2_code2(c, 0x4140u, 0x64006400u);
    a1 = tc2_code2(c, 0x4342u, 0x64006400u);
  }
  static __device__ __forceinline__ int col(int qp, int m, int hs) { return 64 * hs + 16 * qp + 4 * m; }
};

// IQ4_XS: 136-byte super-blocks (d fp16, scales_h u16, scales_l[4], qs[128]); sub-block ib (32 columns): qs bytes
// 16 ib + j, low nibble = column 32 ib + j, high nibble = 32 ib + 16 + j; value = d (ls - 32) kvalues[nibble].
struct XRaw {
  uint32_t q[8], d, sl;
  int ib_lo;
};
template <> struct Tx<T_IQ4_XS> {
  static constexpr int QK = 256, BLOCK = 136, HALVES = 2, KH = 128, WORDS = 34, RS = 40;
  static constexpr bool MIN = false;
  using Raw = XRaw;
  static __device__ __forceinline__ void read(const uint32_t* srow, int half, int qp, uint32_t, Raw& r) {
    const int ib = 4 * half + (qp >> 1), o = 2 + 4 * ib;  // 8-byte aligned
    const uint2 a0 = *reinterpret_cast<const uint2*>(srow + o), a1 = *reinterpret_cast<const uint2*>(srow + o + 2);
    const uint2 b0 = *reinterpret_cast<const uint2*>(srow + o + 8), b1 = *reinterpret_cast<const uint2*>(srow + o + 10);
    r.q[0] = a0.x, r.q[1] = a0.y, r.q[2] = a1.x, r.q[3] = a1.y, r.q[4] = b0.x, r.q[5] = b0.y, r.q[6] = b1.x, r.q[7] = b1.y;
    r.d = srow[0], r.sl = srow[1], r.ib_lo = ib;
  }
  static __device__ __forceinline__ void scales(const Raw& r, float& s_lo, float& s_hi, float& m_lo, float& m_hi) {
    const float d = f16f(r.d & 0xffffu);
    const uint32_t sh = r.d >> 16;
    const int ib0 = r.ib_lo, ib1 = r.ib_lo + 2;
    const int l0 = static_cast<int>(((r.sl >> (4 * ib0)) & 0xFu) | (((sh >> (2 * ib0)) & 3u) << 4));
    const int l1 = static_cast<int>(((r.sl >> (4 * ib1)) & 0xFu) | (((sh >> (2 * ib1)) & 3u) << 4));
    s_lo = __fmul_rn(d, static_cast<float>(l0 - 32)), s_hi = __fmul_rn(d, static_cast<float>(l1 - 32));
    m_lo = 0.f, m_hi = 0.f;
  }
  static __device__ __forceinline__ void frag(const Raw& r, int qp, int m, int hs, uint32_t& a0, uint32_t& a1) {
    const uint32_t w = r.q[4 * hs + m];
    const uint32_t nb = (qp & 1) ? (w >> 4) & 0x0F0F0F0Fu : w & 0x0F0F0F0Fu;
    // kvalues + 128 = {1, 24, 45, 63, 79, 93, 106, 118, 129, 141, 153, 166, 181, 197, 217, 241}
    const uint32_t v = nb & 0x07070707u, t = v | (v >> 4);
    const uint32_t s = (t & 0xFFu) | ((t >> 8) & 0xFF00u);  // the four 3-bit indices as PRMT selector nibbles
    const uint32_t lo = __byte_perm(0x3F2D1801u, 0x766A5D4Fu, s), hi = __byte_perm(0xA6998D81u, 0xF1D9C5B5u, s);
    const uint32_t mk = ((nb >> 3) & 0x01010101u) * 0xFFu;
    const uint32_t c = (hi & mk) | (lo & ~mk);
    a0 = tc2_code2(c, 0x4140u, 0x64806480u);  // 1152 = 1024 + 128
    a1 = tc2_code2(c, 0x4342u, 0x64806480u);
  }
  static __device__ __forceinline__ int col(int qp, int m, int hs) { return 64 * hs + 16 * qp + 4 * m; }
};

// Q6_K: TC2 v3's own traits, adapted to this kernel's interface (routes the Q6_K z GEMV through tc2x so
// the tail-aware split below can serve it; with the same S it is TC2 v3's arithmetic)
template <> struct Tx<T_Q6_K> {
  using B = tc2v3::Tc2<T_Q6_K>;
  static constexpr int QK = B::QK, BLOCK = B::BLOCK, HALVES = B::HALVES, KH = B::KH, WORDS = B::WORDS, RS = B::RS;
  static constexpr bool MIN = false;
  struct Raw { B::Raw b; int qp; };
  static __device__ __forceinline__ void read(const uint32_t* srow, int half, int qp, uint32_t sh, Raw& r) {
    B::read(srow, half, qp, sh, r.b);
    r.qp = qp;
  }
  static __device__ __forceinline__ void scales(const Raw& r, float& s_lo, float& s_hi, float& m_lo, float& m_hi) {
    B::scales(r.b, r.qp, s_lo, s_hi);
    m_lo = 0.f, m_hi = 0.f;
  }
  static __device__ __forceinline__ void frag(const Raw& r, int qp, int m, int hs, uint32_t& a0, uint32_t& a1) { B::frag(r.b, qp, m, hs, a0, a1); }
  static __device__ __forceinline__ int col(int qp, int m, int hs) { return B::col(qp, m, hs); }
};

// ---------------------------------------------------------------------------------------------------------------
// the split scratch and tile counters are TC2 v3's (same slot per stream; launches on one stream are ordered, the last
// block of a tile resets its counter): no static device bytes of its own
inline constexpr int kXWsFloats = tc2v3::kTc2WsFloats, kXMaxTiles = tc2v3::kTc2MaxTiles;
inline constexpr int kXRows = 64, kXThreads = 256, kXWarps = 8;

// shared memory: the warps' super-block copies + the staged activation slice (hi / lo rows) + (K-quants) the
// 16-column activation sums of the slice, per B column
template <int F>
inline size_t tx_smem(int ncols, int S, int np) {
  using D = Tx<F>;
  const int nb = ncols / D::QK, nsb = (nb + S - 1) / S;
  size_t b = static_cast<size_t>(kXWarps) * 8 * D::RS * 4 + static_cast<size_t>(8 * np) * (nsb * D::QK + 4) * sizeof(__half);
  if (D::MIN) b += static_cast<size_t>(nsb) * D::HALVES * 8 * 8 * np * sizeof(float);
  return b;
}
inline size_t tx_2cta_cap(int np) {
  if (np >= 4) {
    // Patch 10g: NP=4 runs 1 CTA/SM (255 regs/thread -> 0 spills!) using Volta 96 KiB opt-in SMEM
    const size_t c = tc2_max_blk_smem();
    return c > 1024 ? c - 1024 : 48 * 1024;
  }
  const size_t c = tc2_2cta_smem();
  return c > 512 ? c - 512 : 48 * 1024;
}
template <int F>
inline int tx_splits_v3(int ncols, int total_rows, int np = 1) {  // TC2 v3's rule
  const int nb = ncols / Tx<F>::QK, rct = (total_rows + kXRows - 1) / kXRows, sms = tc2_sms();
  const int ws_rows = np <= 2 ? 8 : 4 * np;
  const int bps_tgt = np >= 4 ? 1 : 2;
  const size_t cap = tx_2cta_cap(np);
  int S = rct >= sms ? 1 : std::min(nb, std::max(1, (bps_tgt * sms) / rct));
  while (S < nb && tx_smem<F>(ncols, S, np) > cap) ++S;
  while (S > 1 && (rct > kXMaxTiles || static_cast<int64_t>(S) * ws_rows * total_rows > kXWsFloats)) --S;
  return S;
}
// Tail-aware K-split: when a slice's tiles exceed its resident blocks (the 6,144-row z: 96 tiles over 80), a second wave holds
// the whole GEMV. Pick the S with the fewest (rounds x super-blocks of the longest slice) inside the split scratch and
// 48 KiB (or 96 KiB for NP=4); ties keep v3's S. A function of the matrix shape only (batch invariant).
template <int F>
inline int tx_splits(int ncols, int total_rows, int np = 1) {
  const int S0 = tx_splits_v3<F>(ncols, total_rows, np);
  const int nb = ncols / Tx<F>::QK, ntiles = (total_rows + kXRows - 1) / kXRows, sms = tc2_sms();
  const int ws_rows = np <= 2 ? 8 : 4 * np;
  const int bps_tgt = np >= 4 ? 1 : 2;
  const size_t cap = tx_2cta_cap(np);
  auto cost = [&](int S) {
    const int per_s = std::min(ntiles, std::max(1, bps_tgt * sms / S));
    return ((ntiles + per_s - 1) / per_s) * ((nb + S - 1) / S);
  };
  int best = S0, bc = cost(S0);
  for (int S = S0 + 1; S <= nb; ++S) {
    if (static_cast<int64_t>(S) * ws_rows * total_rows > kXWsFloats || tx_smem<F>(ncols, S, np) > cap) continue;
    const int c = cost(S);
    if (c < bc) best = S, bc = c;
  }
  return best;
}

template <int F, int NP, class EP>
__global__ void __launch_bounds__(kXThreads, NP <= 2 ? 2 : 1) tx_kernel(const GemvArgs a, const EP ep, int S, int slot) {
  using D = Tx<F>;
  using Raw = typename D::Raw;
  constexpr int NL = (D::WORDS + 31) / 32 * 8;
  extern __shared__ __align__(16) uint8_t tx_sm[];
  __shared__ float tx_red[kXWarps][4 * NP];
  __shared__ float tx_scl[4 * NP], tx_inv[4 * NP];
  __shared__ int tx_last;
  const int nb = a.ncols / D::QK, ntiles = (a.total_rows + kXRows - 1) / kXRows;
  const int s = static_cast<int>(blockIdx.x) % S, tb = static_cast<int>(blockIdx.x) / S, tstep = static_cast<int>(gridDim.x) / S;
  const int sb0 = (s * nb) / S, sb1 = ((s + 1) * nb) / S, nsb = sb1 - sb0;
  const int KR = nsb * D::QK, KRP = KR + 4;
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
  const int qp = (lane & 15) >> 2, t4 = lane & 3, h = lane >> 4;
  const int rr = t4 + 4 * h;
  const int n = active_rows(a.hdr, a.rows, 4 * NP);
  const int nt_b = tb < ntiles ? (ntiles - 1 - tb) / tstep + 1 : 0;
  const int ni = nt_b * nsb;
  uint32_t* wsm = reinterpret_cast<uint32_t*>(tx_sm) + warp * 8 * D::RS;
  __half* xsm = reinterpret_cast<__half*>(tx_sm + static_cast<size_t>(kXWarps) * 8 * D::RS * 4);
  // K-quants: sums [(slice super-block, half) * 8 + group (hs * 4 + qp)][B column 8 p + j]
  float* sxt = reinterpret_cast<float*>(reinterpret_cast<uint8_t*>(xsm) + static_cast<size_t>(8 * NP) * KRP * sizeof(__half));
  struct Grp { const uint8_t* p; int64_t rb; };
  auto grp = [&](int tile) {
    const int r0 = min(tile * kXRows + warp * 8, a.total_rows - 8);
    int sg, lo;
    seg_of(a, r0, sg, lo);
    return Grp{a.seg[sg].w + static_cast<int64_t>(lo) * a.seg[sg].row_bytes + static_cast<int64_t>(sb0) * D::BLOCK, a.seg[sg].row_bytes};
  };
  int lt = tb, lsb = 0;
  Grp lg = ni > 0 ? grp(lt) : Grp{a.seg[0].w, 0};
  uint32_t raw[NL];
  auto load_next = [&]() {
#pragma unroll
    for (int j = 0; j < NL; ++j) {
      const int w = lane + 32 * (j & 1);
      const uintptr_t blk = reinterpret_cast<uintptr_t>(lg.p + (j >> 1) * lg.rb + lsb * D::BLOCK);
      if (w < D::WORDS) raw[j] = wld(reinterpret_cast<const uint32_t*>(blk & ~uintptr_t(3)) + w);
    }
    if (++lsb == nsb) {
      lsb = 0, lt += tstep;
      if (lt < ntiles) lg = grp(lt);
    }
  };
  if (ni > 0) load_next();
  const float* xs0 = a.x + static_cast<int64_t>(sb0) * D::QK;
  {
    float am[4 * NP];
#pragma unroll
    for (int t = 0; t < 4 * NP; ++t) am[t] = 0.f;
    for (int k4 = threadIdx.x; k4 < KR / 4; k4 += kXThreads)
#pragma unroll
      for (int t = 0; t < 4 * NP; ++t)
        if (t < n) {
          const float4 v = __ldg(reinterpret_cast<const float4*>(xs0 + static_cast<int64_t>(t) * a.ldx) + k4);
          am[t] = fmaxf(am[t], fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w))));
        }
#pragma unroll
    for (int t = 0; t < 4 * NP; ++t) {
      am[t] = warp_max_pos_f32(am[t]);
      if (lane == 0) tx_red[warp][t] = am[t];
    }
    __syncthreads();
    if (threadIdx.x < 4 * NP) {
      float m = 0.f;
#pragma unroll
      for (int w = 0; w < kXWarps; ++w) m = fmaxf(m, tx_red[w][threadIdx.x]);
      int e = 0;
      if (m > 0.f && isfinite(m)) frexpf(m, &e);
      e = max(min(e, 120), -110);
      tx_scl[threadIdx.x] = ldexpf(1.f, e - 14);
      tx_inv[threadIdx.x] = ldexpf(1.f, 14 - e);
    }
    __syncthreads();
    for (int k4 = threadIdx.x; k4 < KR / 4; k4 += kXThreads)
#pragma unroll
      for (int t = 0; t < 4 * NP; ++t) {
        float4 v = make_float4(0.f, 0.f, 0.f, 0.f);
        if (t < n) v = __ldg(reinterpret_cast<const float4*>(xs0 + static_cast<int64_t>(t) * a.ldx) + k4);
        const float inv = tx_inv[t];
        const float y0 = v.x * inv, y1 = v.y * inv, y2 = v.z * inv, y3 = v.w * inv;
        const __half2 h0 = __floats2half2_rn(y0, y1), h1 = __floats2half2_rn(y2, y3);
        const float2 f0 = __half22float2(h0), f1 = __half22float2(h1);
        const __half2 l0 = __floats2half2_rn(y0 - f0.x, y1 - f0.y), l1 = __floats2half2_rn(y2 - f1.x, y3 - f1.y);
        const int p = t >> 2, c = t & 3;
        uint2 uh, ul;
        uh.x = *reinterpret_cast<const uint32_t*>(&h0), uh.y = *reinterpret_cast<const uint32_t*>(&h1);
        ul.x = *reinterpret_cast<const uint32_t*>(&l0), ul.y = *reinterpret_cast<const uint32_t*>(&l1);
        *reinterpret_cast<uint2*>(xsm + static_cast<int64_t>(8 * p + c) * KRP + 4 * k4) = uh;
        *reinterpret_cast<uint2*>(xsm + static_cast<int64_t>(8 * p + 4 + c) * KRP + 4 * k4) = ul;
      }
    __syncthreads();
    if constexpr (D::MIN) {  // 16-column sums of the staged halves, fixed order (k = 0..15)
      const int ng = nsb * D::HALVES * 8, ne = ng * 8 * NP;
      for (int e = threadIdx.x; e < ne; e += kXThreads) {
        const int g = e / (8 * NP), bc = e % (8 * NP);
        const int c0 = (g >> 3) * D::KH + 64 * ((g & 7) >> 2) + 16 * (g & 3);
        const uint2* xr2 = reinterpret_cast<const uint2*>(xsm + static_cast<int64_t>(bc) * KRP + c0);
        float acc = 0.f;
#pragma unroll
        for (int u = 0; u < 4; ++u) {
          const uint2 v = xr2[u];
          const float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&v.x));
          const float2 f1 = __half22float2(*reinterpret_cast<const __half2*>(&v.y));
          acc = (((acc + f0.x) + f0.y) + f1.x) + f1.y;
        }
        sxt[e] = acc;
      }
      __syncthreads();
    }
  }
  const int btok = t4 + 4 * h;
  const int src0 = 4 * qp + (lane & 1) + 16 * h, src1 = src0 + 2;
  const __half* xl = xsm + static_cast<int64_t>(btok) * KRP;
  float* ws = tc2v3::g_tc2_ws[slot];
  float acc[NP][8];
  int ct = tb, csb = 0;
  Grp cg = ni > 0 ? grp(ct) : Grp{a.seg[0].w, 0};
#pragma unroll 1
  for (int it = 0; it < ni; ++it) {
    __syncwarp();
#pragma unroll
    for (int j = 0; j < NL; ++j) {
      const int w = lane + 32 * (j & 1);
      if (w < D::WORDS) wsm[(j >> 1) * D::RS + w] = raw[j];
    }
    __syncwarp();
    if (it + 1 < ni) load_next();
    if (csb == 0)
#pragma unroll
      for (int p = 0; p < NP; ++p)
#pragma unroll
        for (int i = 0; i < 8; ++i) acc[p][i] = 0.f;
    const uint32_t sh = static_cast<uint32_t>(reinterpret_cast<uintptr_t>(cg.p + rr * cg.rb + csb * D::BLOCK) & 3) * 8;  // Q6_K: 2-byte blocks
    const uint32_t* srow = wsm + rr * D::RS;
#pragma unroll
    for (int half = 0; half < D::HALVES; ++half) {
      Raw cur;
      D::read(srow, half, qp, sh, cur);
      float sa_lo, sa_hi, ma_lo, ma_hi;
      D::scales(cur, sa_lo, sa_hi, ma_lo, ma_hi);
      const float c0_lo = __shfl_sync(0xffffffffu, sa_lo, src0), c1_lo = __shfl_sync(0xffffffffu, sa_lo, src1);
      const float c0_hi = __shfl_sync(0xffffffffu, sa_hi, src0), c1_hi = __shfl_sync(0xffffffffu, sa_hi, src1);
      float n0_lo = 0.f, n1_lo = 0.f, n0_hi = 0.f, n1_hi = 0.f;
      if constexpr (D::MIN) {
        n0_lo = __shfl_sync(0xffffffffu, ma_lo, src0), n1_lo = __shfl_sync(0xffffffffu, ma_lo, src1);
        n0_hi = __shfl_sync(0xffffffffu, ma_hi, src0), n1_hi = __shfl_sync(0xffffffffu, ma_hi, src1);
      }
      const __half* xb = xl + (csb * D::HALVES + half) * D::KH;
#pragma unroll
      for (int hs = 0; hs < 2; ++hs) {
        if constexpr (NP >= 4) {
          Tc2A8 A0, A1;
          {
            uint32_t a0, a1, a2, a3;
            D::frag(cur, qp, 0, hs, a0, a1);
            D::frag(cur, qp, 1, hs, a2, a3);
            tc2_prep_a8(A0, a0, a1, a2, a3);
            D::frag(cur, qp, 2, hs, a0, a1);
            D::frag(cur, qp, 3, hs, a2, a3);
            tc2_prep_a8(A1, a0, a1, a2, a3);
          }
          const int c00 = D::col(qp, 0, hs), c01 = D::col(qp, 1, hs);
          const int c10 = D::col(qp, 2, hs), c11 = D::col(qp, 3, hs);
          const float s0 = hs ? c0_hi : c0_lo, s1 = hs ? c1_hi : c1_lo;
          const float m0 = hs ? n0_hi : n0_lo, m1 = hs ? n1_hi : n1_lo;
          const float* sg = D::MIN ? (sxt + static_cast<int64_t>(((csb * D::HALVES + half) * 8 + hs * 4 + qp) * 8 * NP)) : nullptr;
#pragma unroll
          for (int p = 0; p < NP; ++p) {
            Tc2Acc cs_acc;
            tc2_mma_zero(cs_acc);
            const __half* xbp = xb + static_cast<int64_t>(8 * p) * KRP;
            {
              const uint2 bb0 = *reinterpret_cast<const uint2*>(xbp + c00);
              const uint2 bb1 = *reinterpret_cast<const uint2*>(xbp + c01);
              tc2_mma2_acc(cs_acc, A0, bb0.x, bb0.y, bb1.x, bb1.y);
            }
            {
              const uint2 bb0 = *reinterpret_cast<const uint2*>(xbp + c10);
              const uint2 bb1 = *reinterpret_cast<const uint2*>(xbp + c11);
              tc2_mma2_acc(cs_acc, A1, bb0.x, bb0.y, bb1.x, bb1.y);
            }
            float cs[8];
            tc2_mma_unpack(cs, cs_acc);
#pragma unroll
            for (int i = 0; i < 8; ++i) acc[p][i] = fmaf(cs[i], (i & 2) ? s1 : s0, acc[p][i]);
            if constexpr (D::MIN) {
#pragma unroll
              for (int i = 0; i < 8; ++i) {
                const float sx = sg[8 * p + (i & 4) + (lane & 2) + (i & 1)];
                acc[p][i] = fmaf(-((i & 2) ? m1 : m0), sx, acc[p][i]);
              }
            }
          }
        } else {
          Tc2Acc cs_acc[NP];
#pragma unroll
          for (int p = 0; p < NP; ++p) tc2_mma_zero(cs_acc[p]);
#pragma unroll
          for (int m2 = 0; m2 < 2; ++m2) {
            uint32_t a0, a1, a2, a3;
            D::frag(cur, qp, 2 * m2, hs, a0, a1);
            D::frag(cur, qp, 2 * m2 + 1, hs, a2, a3);
            Tc2A8 A;
            tc2_prep_a8(A, a0, a1, a2, a3);
            const int c0 = D::col(qp, 2 * m2, hs);
            const int c1 = D::col(qp, 2 * m2 + 1, hs);
#pragma unroll
            for (int p = 0; p < NP; ++p) {
              const uint2 bb0 = *reinterpret_cast<const uint2*>(xb + static_cast<int64_t>(8 * p) * KRP + c0);
              const uint2 bb1 = *reinterpret_cast<const uint2*>(xb + static_cast<int64_t>(8 * p) * KRP + c1);
              tc2_mma2_acc(cs_acc[p], A, bb0.x, bb0.y, bb1.x, bb1.y);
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
          if constexpr (D::MIN) {
            const float m0 = hs ? n0_hi : n0_lo, m1 = hs ? n1_hi : n1_lo;
            const float* sg = sxt + static_cast<int64_t>(((csb * D::HALVES + half) * 8 + hs * 4 + qp) * 8 * NP);
#pragma unroll
            for (int p = 0; p < NP; ++p)
#pragma unroll
              for (int i = 0; i < 8; ++i) {
                const float sx = sg[8 * p + (i & 4) + (lane & 2) + (i & 1)];  // C element i's B column
                acc[p][i] = fmaf(-((i & 2) ? m1 : m0), sx, acc[p][i]);
              }
          }
        }
      }
    }
    if (++csb < nsb) continue;
    const int row0 = ct * kXRows + warp * 8;
#pragma unroll
    for (int p = 0; p < NP; ++p)
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        acc[p][i] += __shfl_xor_sync(0xffffffffu, acc[p][i], 4);
        acc[p][i] += __shfl_xor_sync(0xffffffffu, acc[p][i], 8);
      }
    if (qp == 0)
#pragma unroll
      for (int p = 0; p < NP; ++p)
#pragma unroll
        for (int i = 0; i < 8; ++i) {
          if (i & 4) continue;
          const int r = row0 + (lane & 1) + (i & 2) + 4 * h, t = 4 * p + (lane & 2) + (i & 1);
          const float v = __fmul_rn(acc[p][i] + acc[p][i + 4], tx_scl[t]);
          if (r < a.total_rows && t < n) {
            if (S == 1) {
              int sg, lo;
              seg_of(a, r, sg, lo);
              ep.store(a, sg, lo, t, v);
            } else {
              constexpr int kWsRow = NP <= 2 ? 8 : 4 * NP;
              ws[(static_cast<int64_t>(s) * kWsRow + t) * a.total_rows + r] = v;
            }
          }
        }
    if (S > 1) {
      __syncthreads();
      if (threadIdx.x == 0) {
        __threadfence();
        tx_last = atomicAdd(&tc2v3::g_tc2_cnt[slot][ct], 1u) == static_cast<unsigned>(S - 1);
      }
      __syncthreads();
      if (tx_last) {
        __threadfence();
        constexpr int kWsRow = NP <= 2 ? 8 : 4 * NP;
        for (int e = threadIdx.x; e < kXRows * 4 * NP; e += kXThreads) {
          const int t = e / kXRows, r = ct * kXRows + e % kXRows;
          if (r >= a.total_rows || t >= n) continue;
          float v = 0.f;
          for (int k = 0; k < S; ++k) v += __ldcg(ws + (static_cast<int64_t>(k) * kWsRow + t) * a.total_rows + r);
          int sg, lo;
          seg_of(a, r, sg, lo);
          ep.store(a, sg, lo, t, v);
        }
        if (threadIdx.x == 0) tc2v3::g_tc2_cnt[slot][ct] = 0u;
      }
    }
    csb = 0, ct += tstep;
    if (ct < ntiles) cg = grp(ct);
  }
  (void)cg;
}

template <int F, int NP, class EP>
inline int tx_prepare(size_t smem) {
  struct Rec { size_t smem, dyn; int bps; };
  static std::mutex mu;
  static std::vector<std::pair<int, Rec>> recs;
  int dev = 0;
  VX_CK(cudaGetDevice(&dev));
  std::lock_guard<std::mutex> g(mu);
  size_t opt = 0;
  for (auto& e : recs)
    if (e.first == dev) {
      if (e.second.smem == smem) return e.second.bps;
      opt = std::max(opt, e.second.dyn);
    }
  cudaFuncAttributes attr{};
  VX_CK(cudaFuncGetAttributes(&attr, tx_kernel<F, NP, EP>));
  const size_t blk_cap = NP == 1 ? tc2_2cta_smem() : tc2_max_blk_smem();
  const size_t max_dyn = blk_cap > attr.sharedSizeBytes ? (blk_cap - attr.sharedSizeBytes) : 0;
  const size_t req_dyn = std::min(smem, max_dyn);
  if (NP > 1 && req_dyn + attr.sharedSizeBytes > 48 * 1024 && req_dyn > opt)
    VX_CK(cudaFuncSetAttribute(tx_kernel<F, NP, EP>, cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(req_dyn)));
  int bps = 0;
  VX_CK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&bps, tx_kernel<F, NP, EP>, kXThreads, req_dyn));
  bps = std::max(bps, 1);
  recs.push_back({dev, {smem, req_dyn, bps}});
  return bps;
}

template <class EP>
inline void tx_init_ep_device() {
  const size_t sm1 = tc2_2cta_smem();
  (void)tc2_sms();
  (void)tx_prepare<T_Q6_K, 1, EP>(sm1);
  (void)tx_prepare<T_Q4_K, 1, EP>(sm1);
  (void)tx_prepare<T_Q5_K, 1, EP>(sm1);
  (void)tx_prepare<T_IQ4_XS, 1, EP>(sm1);
  (void)tx_prepare<T_Q6_K, 2, EP>(sm1);
  (void)tx_prepare<T_Q4_K, 2, EP>(sm1);
  (void)tx_prepare<T_Q5_K, 2, EP>(sm1);
  (void)tx_prepare<T_IQ4_XS, 2, EP>(sm1);
  if constexpr (std::is_same_v<EP, EpStore>) {
    auto warm_fmt = [](auto tag) {
      constexpr int F = decltype(tag)::value;
      for (int K : {2560, 1536}) {
        for (int M : {3072, 2560, 1536}) {
          if (K == 1536 && M != 2560) continue;
          const int s4 = tx_splits<F>(K, M, 4);
          const size_t sm4 = tx_smem<F>(K, s4, 4);
          if (sm4 <= tx_2cta_cap(4)) (void)tx_prepare<F, 4, EP>(sm4);
        }
      }
    };
    warm_fmt(std::integral_constant<int, T_Q6_K>{});
    warm_fmt(std::integral_constant<int, T_Q4_K>{});
    warm_fmt(std::integral_constant<int, T_Q5_K>{});
    warm_fmt(std::integral_constant<int, T_IQ4_XS>{});
  }
  // Pre-warm Q6_K tc2 / tc2v3 dynamic smem & occupancy before CUDA Graph capture (TP-4 shapes at R=2..8)
  const int s_hd2 = tc2_splits(2560, 62080, Tc2<T_Q6_K>::QK, 2);
  const size_t sm_hd2 = tc2_smem(2560, Tc2<T_Q6_K>::QK, s_hd2, 2);
  if (sm_hd2 <= tc2_max_blk_smem()) (void)tc2_prepare<T_Q6_K, 2, EP>(sm_hd2);
  const int s_hv3 = tc2v3::tc2_splits<T_Q6_K>(2560, 62080);
  const size_t sm_hv3 = tc2v3::tc2_smem<T_Q6_K>(2560, s_hv3, 1);
  if (sm_hv3 <= tc2_max_blk_smem()) (void)tc2v3::tc2_prepare<T_Q6_K, 1, EP>(sm_hv3);
  for (int m_sh : {3072, 2560, 1536}) {
    const int sv = tc2v3::tc2_splits<T_Q6_K>(2560, m_sh);
    const size_t sm1v = tc2v3::tc2_smem<T_Q6_K>(2560, sv, 1);
    if (sm1v <= tc2_max_blk_smem()) (void)tc2v3::tc2_prepare<T_Q6_K, 1, EP>(sm1v);
    if (m_sh >= 2560) {
      const size_t sm2v = tc2v3::tc2_smem<T_Q6_K>(2560, sv, 2);
      if (sm2v <= tc2_max_blk_smem()) (void)tc2v3::tc2_prepare<T_Q6_K, 2, EP>(sm2v);
    }
  }
  const int s_out = tc2v3::tc2_splits<T_Q6_K>(1536, 2560);
  const size_t sm_out = tc2v3::tc2_smem<T_Q6_K>(1536, s_out, 1);
  if (sm_out <= tc2_max_blk_smem()) (void)tc2v3::tc2_prepare<T_Q6_K, 1, EP>(sm_out);
}

void tx_init_device() {
#if defined(CX_ARCH_PACK_AMPERE)
  return;
#else
  static std::mutex mu;
  static std::vector<int> devs;
  int dev = 0;
  VX_CK(cudaGetDevice(&dev));
  {
    std::lock_guard<std::mutex> g(mu);
    for (int d : devs)
      if (d == dev) return;
    devs.push_back(dev);
  }
  tx_init_ep_device<EpStore>();
  tx_init_ep_device<EpInject>();
#endif
}

template <int F>
inline bool tx_shape_fits(int ncols, int total_rows, int R) {
  if (R < 2 || (R > 8 && R != 16)) return false;
  const int np = R <= 4 ? 1 : (R <= 8 ? 2 : 4);
  const int ws_rows = np <= 2 ? 8 : 4 * np;
  const int S = tx_splits<F>(ncols, total_rows, np);
  const int ntiles = (total_rows + kXRows - 1) / kXRows;
  if (S > 1 && (ntiles > kXMaxTiles || static_cast<int64_t>(S) * ws_rows * total_rows > kXWsFloats)) return false;
  return tx_smem<F>(ncols, S, np) <= tx_2cta_cap(np);
}

template <int F, class EP = EpStore>
inline void tx_launch(const GemvArgs& a, cudaStream_t st, const EP& ep = EP{}, int s_force = 0, int R = 4) {
  const int np = R <= 4 ? 1 : (R <= 8 ? 2 : 4);
  const int ws_rows = np <= 2 ? 8 : 4 * np;
  const int S = s_force > 0 ? s_force : tx_splits<F>(a.ncols, a.total_rows, np);
  const int ntiles = (a.total_rows + kXRows - 1) / kXRows;
  const int slot = S > 1 ? tc2_slot(st) : 0;
  if (S > 1 && (ntiles > kXMaxTiles || static_cast<int64_t>(S) * ws_rows * a.total_rows > kXWsFloats))
    ::vx::fail("tc2x: split scratch too small ({} tiles, S {}, rows {})", ntiles, S, a.total_rows);
  const size_t smem = tx_smem<F>(a.ncols, S, np);
  if (np == 4) {
    if constexpr (std::is_same_v<EP, EpStore>) {
      const int bps = tx_prepare<F, 4, EP>(smem);
      const int per_s = std::min(ntiles, std::max(1, bps * tc2_sms() / S));
      tx_kernel<F, 4, EP><<<per_s * S, kXThreads, smem, st>>>(a, ep, S, slot);
    } else {
      ::vx::fail("tc2x: NP=4 requires EpStore");
    }
    return;
  }
  const int bps = np == 1 ? tx_prepare<F, 1, EP>(smem) : tx_prepare<F, 2, EP>(smem);
  const int per_s = std::min(ntiles, std::max(1, bps * tc2_sms() / S));
  if (np == 1) tx_kernel<F, 1, EP><<<per_s * S, kXThreads, smem, st>>>(a, ep, S, slot);
  else tx_kernel<F, 2, EP><<<per_s * S, kXThreads, smem, st>>>(a, ep, S, slot);
}

// ---------------------------------------------------------------------------------------------------------------
// Engine hook (spec/engine_track.cuh gemv() / gemv_ep() and gpu/engine_impl.cuh gemv()): default ON on sm_70 in
// Default non-reproducible mode (override with VX_TC2_EXT=0/1 and VX_L2_TXQ=0/1).
inline int tx_cc() {
  int dev = 0;
  if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) return 0;
  static std::atomic<int> s_cc[64] = {};
  const int cached = s_cc[dev].load(std::memory_order_relaxed);
  if (cached != 0) return cached;
  int maj = 0, minr = 0;
  if (cudaDeviceGetAttribute(&maj, cudaDevAttrComputeCapabilityMajor, dev) != cudaSuccess ||
      cudaDeviceGetAttribute(&minr, cudaDevAttrComputeCapabilityMinor, dev) != cudaSuccess)
    return 0;
  const int cc = maj * 10 + minr;
  s_cc[dev].store(cc, std::memory_order_relaxed);
  return cc;
}
inline bool tx_is_sm70() { return tx_cc() == 70; }
inline bool tx_has_tc() { return tx_cc() >= 70; }
bool tx_on() {
#if defined(CX_ARCH_PACK_AMPERE)
  return false;
#else
  const char* e = std::getenv("VX_TC2_EXT");
  if (e && *e) return e[0] != '0' && tx_has_tc();
  return tx_is_sm70();
#endif
}
bool l2_txq_on() {
#if defined(CX_ARCH_PACK_AMPERE)
  return false;
#else
  const char* e = std::getenv("VX_L2_TXQ");
  if (e && *e) return e[0] != '0' && tx_has_tc();
  return tx_is_sm70();
#endif
}
inline bool tx_r16_on() {
#if defined(CX_ARCH_PACK_AMPERE)
  return false;
#else
  static const int env = [] {
    const char* e = std::getenv("VX_TC2_R16");
    return (e && *e) ? (e[0] != '0' ? 1 : 0) : -1;
  }();
  if (env >= 0) return env != 0 && tx_has_tc();
  return tx_is_sm70();
#endif
}
bool tx_winner(int type, int K, int M, int R) {
  if (R == 16) {
    if (!tx_on() || !tx_r16_on()) return false;
    if (type != T_Q4_K && type != T_Q5_K && type != T_Q6_K && type != T_IQ4_XS) return false;
    if (K == 2560 && M == 3072) return true;  // TP-4 QSA attn_q (-123us, solo main stream)
    if (K == 1536 && M == 2560) return true;  // TP-4 GDN ssm_out + QSA attn_output (-664us, S=2 1-wave 80-SM fit)
    return false;
  }
  if (R < 2 || R > 8) return false;
  if (R >= 3 && R <= 4) {
    if (K == 2560 && M == 12288)  // unsharded QSA attn_q (independent gate VX_L2_TXQ)
      return (type == T_Q4_K || type == T_Q5_K || type == T_IQ4_XS) && l2_txq_on();
  }
  if (!tx_on()) return false;
  // Unsharded sm_70 winners (R=3..4)
  if (R >= 3 && R <= 4) {
    if (type == T_Q6_K && K == 2560 && M == 6144) return true;
    if (type == T_Q4_K || type == T_Q5_K || type == T_IQ4_XS) {
      if (K == 2560 && M == 10240) return true;
      if (K == 6144 && M == 2560) return true;
      if (K == 2560 && M == 6144) return type == T_IQ4_XS;
    }
  }
  // Empirically verified sm_70 TP-4 sharded winners (M1_tc2_tpep_micro, rel_l2 <= 2.7e-7)
  if (K == 2560) {
    if (M == 3072 || M == 2560) {  // TP-4 attn_q / attn_qkv (Q6_K uses tc2v3)
      if (type == T_IQ4_XS) return true;  // R=2..8
      if (type == T_Q5_K || type == T_Q4_K) return R >= 3;  // R=3..8
    } else if (M == 1536) {  // TP-4 attn_gate
      if (type == T_IQ4_XS) return true;  // R=2..8
      if (type == T_Q5_K || type == T_Q4_K) return R >= 3;  // R=3..8
      if (type == T_Q6_K) return R >= 5;  // R=5..8 (tc2x 24.6us < tc2v3 25.6us)
    } else if (M == 16384 && type == T_Q4_K) {  // TP-4 mtp draft_head
      return R >= 3 && R <= 4;  // S=2 fits 33 KiB <= 48 KiB
    }
  } else if (K == 1536 && M == 2560) {  // TP-4 ssm_out / attn_output (R=3..4 wins; R=8 keeps gemv2 in-graph)
    if (type == T_Q5_K) return R >= 3 && R <= 4;
  }
  return false;
}
inline int tx_tp4_q6k_mode(int K, int M, int R) {
  // Returns: 0 = none, 1 = parent tc2, 2 = tc2v3 (verified sm_70 TP-4 Q6_K winners)
  if (!tx_on() || R < 2 || R > 8) return 0;
  static const bool r8_ok = [] {
    const char* s = std::getenv("VX_TC2_R8");
    return (s && *s) ? (s[0] != '0') : tx_is_sm70();
  }();
  if (R >= 5 && !r8_ok) return 0;
  if (K == 2560) {
    if (M == 62080) return R <= 2 ? 0 : (R <= 4 ? 2 : 1);       // head: R3..4 tc2v3 (-231us), R5..8 tc2 (-213us)
    if (M == 3072) return 2;                                    // attn_q: R2..8 tc2v3 (-15.4us at R8)
    if (M == 2560) return (R >= 3 && R <= 4) ? 2 : 0;                       // attn_qkv: R3..8 tc2v3 (-7.2us at R8)
    if (M == 1536) return (R >= 2 && R <= 4) ? 2 : 0;           // attn_gate: R2..4 tc2v3 (R5..8 uses tc2x below)
  } else if (K == 1536 && M == 2560) {
    return (R >= 3 && R <= 4) ? 2 : 0;                          // out_proj: R3..4 tc2v3 (-82us), R8 keeps gemv2
  }
  return 0;
}
template <class EP>
inline bool tx_dispatch_tpl(int type, const GemvArgs& a, int R, const EP& ep, cudaStream_t st) {
#if defined(CX_ARCH_PACK_AMPERE)
  (void)type; (void)a; (void)R; (void)ep; (void)st;
  return false;
#else
  if ((!tx_on() && !l2_txq_on()) || a.ncols % 256 != 0) return false;
  if constexpr (!std::is_same_v<EP, EpStore>) {
    if (R > 8) return false;
  }
  if (type == T_Q6_K) {
    bool all_q6 = a.nseg > 0;
    for (int s = 0; s < a.nseg && all_q6; ++s) {
      const int m = tx_tp4_q6k_mode(a.ncols, a.seg[s].rows, R);
      if (m == 0 || a.seg[s].rows % 8 != 0 || a.seg[s].row_bytes % 2 != 0) { all_q6 = false; break; }
      GemvArgs one = a;
      one.nseg = 1, one.seg[0] = a.seg[s], one.total_rows = a.seg[s].rows;
      if (m == 2 && !tc2v3::tc2_supported(T_Q6_K, one, R)) all_q6 = false;
      if (m == 1 && (!tc2_supported(T_Q6_K, one.ncols, one.total_rows) ||
                     !tc2_np_fits(one.ncols, one.total_rows, Tc2<T_Q6_K>::QK, R > 4 ? 2 : 1))) all_q6 = false;
    }
    if (all_q6) {
      for (int s = 0; s < a.nseg; ++s) {
        GemvArgs one = a;
        one.nseg = 1, one.seg[0] = a.seg[s], one.total_rows = a.seg[s].rows;
        const int m = tx_tp4_q6k_mode(a.ncols, a.seg[s].rows, R);
        if (m == 2) tc2v3::launch_tc2_ep(T_Q6_K, one, R, ep, st);
        else launch_tc2_ep(T_Q6_K, one, R, ep, st);
      }
      return true;
    }
  }
  for (int s = 0; s < a.nseg; ++s) {
    const int rows = a.seg[s].rows;
    if (!tx_winner(type, a.ncols, rows, R) || rows % 8 != 0 || a.seg[s].row_bytes % 2 != 0) return false;
    bool fits = false;
    switch (type) {
      case T_Q6_K: fits = tx_shape_fits<T_Q6_K>(a.ncols, rows, R); break;
      case T_Q4_K: fits = tx_shape_fits<T_Q4_K>(a.ncols, rows, R); break;
      case T_Q5_K: fits = tx_shape_fits<T_Q5_K>(a.ncols, rows, R); break;
      case T_IQ4_XS: fits = tx_shape_fits<T_IQ4_XS>(a.ncols, rows, R); break;
      default: fits = false; break;
    }
    if (!fits) return false;
  }
  for (int s = 0; s < a.nseg; ++s) {
    GemvArgs one = a;
    one.nseg = 1, one.seg[0] = a.seg[s], one.total_rows = a.seg[s].rows;
    switch (type) {
      case T_Q6_K: tx_launch<T_Q6_K, EP>(one, st, ep, 0, R); break;
      case T_Q4_K: tx_launch<T_Q4_K, EP>(one, st, ep, 0, R); break;
      case T_Q5_K: tx_launch<T_Q5_K, EP>(one, st, ep, 0, R); break;
      default: tx_launch<T_IQ4_XS, EP>(one, st, ep, 0, R); break;
    }
  }
  return true;
#endif
}

}  // namespace vx::kern::dense::tc2x
