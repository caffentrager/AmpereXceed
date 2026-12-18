#pragma once
#include "kern/dense_gemv_impl.cuh"

namespace vx::kern::dense {

#if defined(CX_ARCH_PACK_AMPERE)
bool compiled_ampere_q8_r1_sm80() {
  static std::atomic<int> s_ok[64]{};
  int dev = 0;
  if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) dev = 0;
  const int v = s_ok[dev].load(std::memory_order_relaxed);
  if (v != 0) return v > 0;
  cudaFuncAttributes fa{};
  if (cudaFuncGetAttributes(&fa, gemv2_q8_r1_dp4a_kernel<4, 1, EpStore>) != cudaSuccess) {
    (void)cudaGetLastError();
    s_ok[dev].store(-1, std::memory_order_relaxed);
    return false;
  }
  const bool ok = (fa.binaryVersion >= 80 && fa.ptxVersion >= 80);
  s_ok[dev].store(ok ? 1 : -1, std::memory_order_relaxed);
  return ok;
}

#endif

// Ampere R=1 fused shared-expert gate+up+SiLU*mul for Q8_0:
// KS=4, 2 rows/CTA -> 256 CTAs for fs=512 (full 108-SM saturation vs old 64 CTAs leaving 44 SMs idle!), exact FP32.
[[maybe_unused]] static __global__ void __launch_bounds__(256, 4) shared_gu_silu_q8_r1_kernel(
    const exec::WindowHeader* hdr, const uint8_t* __restrict__ wg, const uint8_t* __restrict__ wu,
    int64_t row_bytes, int ncols, int fs, const float* __restrict__ x, float* __restrict__ hs) {
  if (hdr && hdr->n_rows <= 0) return;
  const int lane = static_cast<int>(threadIdx.x) & 31;
  const int warp = static_cast<int>(threadIdx.x) >> 5;
  const int rg = warp >> 2;   // 0..1 (2 output rows per CTA)
  const int ks = warp & 3;    // 0..3 (4 warps split K)
  const int j = static_cast<int>(blockIdx.x) * 2 + rg;
  const bool valid = (j < fs);
  using D = Dec<T_Q8_0>;
  const typename D::Lane L = D::lane_init(lane);
  const int j_c = valid ? j : (fs - 1);
  const uint8_t* rg_p = wg + static_cast<int64_t>(j_c) * row_bytes;
  const uint8_t* ru_p = wu + static_cast<int64_t>(j_c) * row_bytes;
  const int nsteps = ncols / D::SC;
  float ag = 0.f, au = 0.f;
  if (valid) {
    for (int st = ks; st < nsteps; st += 4) {
      typename D::Raw raw_g, raw_u;
      D::load(rg_p + st * D::STEP_BYTES, L, raw_g);
      D::load(ru_p + st * D::STEP_BYTES, L, raw_u);
      typename D::Sc sc_g, sc_u;
      D::scales(raw_g, L, sc_g);
      D::scales(raw_u, L, sc_u);
      const float4 xv0 = __ldg(reinterpret_cast<const float4*>(x + st * D::SC + L.col[0]));
      const float4 xv1 = __ldg(reinterpret_cast<const float4*>(x + st * D::SC + L.col[1]));
      {
        const uint32_t v0 = raw_g.q.x ^ 0x80808080u, v1 = raw_g.q.y ^ 0x80808080u;
        float p = fmaf(u8f_minus<128>(v0, 0), xv0.x, 0.f);
        p = fmaf(u8f_minus<128>(v0, 1), xv0.y, p);
        p = fmaf(u8f_minus<128>(v0, 2), xv0.z, p);
        p = fmaf(u8f_minus<128>(v0, 3), xv0.w, p);
        p = fmaf(u8f_minus<128>(v1, 0), xv1.x, p);
        p = fmaf(u8f_minus<128>(v1, 1), xv1.y, p);
        p = fmaf(u8f_minus<128>(v1, 2), xv1.z, p);
        p = fmaf(u8f_minus<128>(v1, 3), xv1.w, p);
        ag = fmaf(p, sc_g.d, ag);
      }
      {
        const uint32_t v0 = raw_u.q.x ^ 0x80808080u, v1 = raw_u.q.y ^ 0x80808080u;
        float p = fmaf(u8f_minus<128>(v0, 0), xv0.x, 0.f);
        p = fmaf(u8f_minus<128>(v0, 1), xv0.y, p);
        p = fmaf(u8f_minus<128>(v0, 2), xv0.z, p);
        p = fmaf(u8f_minus<128>(v0, 3), xv0.w, p);
        p = fmaf(u8f_minus<128>(v1, 0), xv1.x, p);
        p = fmaf(u8f_minus<128>(v1, 1), xv1.y, p);
        p = fmaf(u8f_minus<128>(v1, 2), xv1.z, p);
        p = fmaf(u8f_minus<128>(v1, 3), xv1.w, p);
        au = fmaf(p, sc_u.d, au);
      }
    }
    ag = group_sum<32>(ag);
    au = group_sum<32>(au);
  }
  __shared__ float sm_g[2][4], sm_u[2][4];
  if (lane == 0) {
    sm_g[rg][ks] = ag;
    sm_u[rg][ks] = au;
  }
  __syncthreads();
  if (valid && ks == 0 && lane == 0) {
    const float g = (sm_g[rg][0] + sm_g[rg][1]) + (sm_g[rg][2] + sm_g[rg][3]);
    const float u = (sm_u[rg][0] + sm_u[rg][1]) + (sm_u[rg][2] + sm_u[rg][3]);
    hs[j] = (g / (1.f + __expf(-g))) * u;
  }
}

// =================================================================================================
// Ampere v3 Native INT8 IMMA m16n8k32 (624 TOPS) Fused Shared Gate+Up+SiLU*Mul for Q8_0 (R=2..16):
//   - Replaces scalar 64-CTA shared_gu_silu_q8_rn_kernel (30.4us @ 4% BW -> ~3.5us, -1.06ms on R=8!).
//   - 16 rows/CTA x S=4 Split-K = 128 CTAs (full 108-SM saturation!), 2-limb INT8 (~1.8e-5 rel-L2).
//   - 4 warps/CTA: warps 0,1 split wg K-blocks; warps 2,3 split wu K-blocks; x quantized once in SMEM.
// =================================================================================================
inline constexpr int kShGuSlots = 6;
inline constexpr int kShGuMaxTiles = 48;  // covers fs <= 768
inline constexpr int kShGuMaxSplits = 4;
static __device__ float g_shgu_ws[kShGuSlots][kShGuMaxTiles * kShGuMaxSplits * 2][16 * 16];
static __device__ unsigned g_shgu_cnt[kShGuSlots][kShGuMaxTiles];

inline int shgu_slot(cudaStream_t st) {
  int dev = 0;
  if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) dev = 0;
  struct Entry { int dev; cudaStream_t st; };
  static std::mutex mu;
  static Entry tbl[64][kShGuSlots] = {};
  static int nxt[64] = {};
  std::lock_guard<std::mutex> lk(mu);
  for (int i = 0; i < kShGuSlots; ++i) {
    if (tbl[dev][i].st == st && tbl[dev][i].dev == dev + 1) return i;
  }
  const int slot = nxt[dev]++ % kShGuSlots;
  tbl[dev][slot] = {dev + 1, st};
  return slot;
}

// 0 (default) = off (R=2..8 uses fast single-pass rn_kernel; R=9..16 uses 1-pass tc2_16816 without split-K),
// 1 = R=2..16 IMMA, 2 = R=9..16 IMMA only (opt-in via VX_SHGU_IMMA).
inline int shgu_imma_mode() {
  static const int mode = [] {
    const char* e = std::getenv("VX_SHGU_IMMA");
    if (!e || !*e) return 0;
    const int v = std::atoi(e);
    return (v <= 0) ? 0 : (v == 1 ? 1 : 2);
  }();
  return mode;
}

template <int R_CAP>
__global__ void __launch_bounds__(128, (R_CAP <= 8) ? 6 : 4) shared_gu_silu_q8_imma_kernel(
    const exec::WindowHeader* __restrict__ hdr,
    const uint8_t* __restrict__ wg, const uint8_t* __restrict__ wu, int64_t row_bytes,
    int ncols, int fs, const float* __restrict__ x, float* __restrict__ hs, int S, int slot) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  static_assert(R_CAP == 4 || R_CAP == 8 || R_CAP == 16, "R_CAP must be 4, 8, or 16");
  const int n_live = hdr ? min(hdr->n_rows, R_CAP) : R_CAP;
  if (n_live <= 0) return;

  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5, lane = tid & 31;
  const int g_id = lane >> 2, t4 = lane & 3;
  const int tile_m = static_cast<int>(blockIdx.x);
  const int sp = static_cast<int>(blockIdx.y);
  const int row0 = tile_m * 16;
  if (row0 >= fs) return;

  const int nsb = ncols >> 8;  // superblocks of 256 cols (= 8 x 32-col Q8_0 blocks)
  const int sb_beg = (sp * nsb) / S;
  const int sb_end = ((sp + 1) * nsb) / S;

  // 68 % 32 == 4 -> 0 SMEM bank conflicts across g_id = 0..7!
  __shared__ int32_t sm_q1[R_CAP][68];
  __shared__ int32_t sm_q2[R_CAP][68];
  __shared__ float sm_d1[R_CAP][8];
  __shared__ float sm_d2[R_CAP][8];
  __shared__ float sm_red[4][16][R_CAP + 1];
  __shared__ int s_last;

  if (n_live < R_CAP) {
    for (int i = tid; i < (R_CAP - n_live) * 8; i += 128) {
      sm_d1[n_live + (i >> 3)][i & 7] = 0.f;
      sm_d2[n_live + (i >> 3)][i & 7] = 0.f;
    }
  }

  const bool is_up = (warp >= 2);
  const int k_half = warp & 1;  // warp 0,2 do blocks 0..3; warp 1,3 do blocks 4..7
  const uint8_t* wmat = is_up ? wu : wg;
  const int r_lo = min(row0 + g_id, fs - 1);
  const int r_hi = min(row0 + g_id + 8, fs - 1);
  const uint8_t* w_lo_base = wmat + static_cast<int64_t>(r_lo) * row_bytes;
  const uint8_t* w_hi_base = wmat + static_cast<int64_t>(r_hi) * row_bytes;

  constexpr int NP = (R_CAP == 4) ? 1 : (R_CAP / 8);
  float acc[NP][4] = {};

#pragma unroll 1
  for (int sb = sb_beg; sb < sb_end; ++sb) {
    if (sb > sb_beg) __syncthreads();
    const float* xb = x + static_cast<int64_t>(sb) * 256;
    for (int bt = warp; bt < n_live * 8; bt += 4) {
      const int t = bt >> 3;
      const int b = bt & 7;
      const float y = __ldg(xb + static_cast<int64_t>(t) * ncols + b * 32 + lane);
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
      const int p1 = fitq_k::pack_s8x4(q1, __shfl_down_sync(0xffffffffu, q1, 1),
                                       __shfl_down_sync(0xffffffffu, q1, 2), __shfl_down_sync(0xffffffffu, q1, 3));
      const int p2 = fitq_k::pack_s8x4(q2, __shfl_down_sync(0xffffffffu, q2, 1),
                                       __shfl_down_sync(0xffffffffu, q2, 2), __shfl_down_sync(0xffffffffu, q2, 3));
      if ((lane & 3) == 0) {
        sm_q1[t][b * 8 + (lane >> 2)] = p1;
        sm_q2[t][b * 8 + (lane >> 2)] = p2;
      }
      if (lane == 0) {
        sm_d1[t][b] = d1;
        sm_d2[t][b] = d2;
      }
    }
    __syncthreads();

    const uint8_t* s_lo = w_lo_base + static_cast<int64_t>(sb) * 272;
    const uint8_t* s_hi = w_hi_base + static_cast<int64_t>(sb) * 272;
#pragma unroll
    for (int bi = 0; bi < 4; ++bi) {
      const int b = k_half * 4 + bi;
      const uint8_t* blk_lo = s_lo + 34 * b;
      const uint8_t* blk_hi = s_hi + 34 * b;
      const float d0 = f16f(ld16_al2(blk_lo));
      const float d1 = f16f(ld16_al2(blk_hi));
      const int32_t a0 = static_cast<int32_t>(ld4_unal(blk_lo + 2 + 4 * t4));
      const int32_t a2 = static_cast<int32_t>(ld4_unal(blk_lo + 18 + 4 * t4));
      const int32_t a1 = static_cast<int32_t>(ld4_unal(blk_hi + 2 + 4 * t4));
      const int32_t a3 = static_cast<int32_t>(ld4_unal(blk_hi + 18 + 4 * t4));
      const int qoff = b * 8 + t4;

      if constexpr (R_CAP == 4) {
        const int tok_b = g_id & 3;
        const int32_t b0 = (g_id < 4) ? sm_q1[tok_b][qoff] : sm_q2[tok_b][qoff];
        const int32_t b1 = (g_id < 4) ? sm_q1[tok_b][qoff + 4] : sm_q2[tok_b][qoff + 4];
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
          const int tb_idx = p * 8 + g_id;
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
  }

  if constexpr (R_CAP == 4) {
#pragma unroll
    for (int i = 0; i < 4; ++i) acc[0][i] += __shfl_xor_sync(0xffffffffu, acc[0][i], 2);
    if (t4 < 2) {
      sm_red[warp][g_id][2 * t4] = acc[0][0];
      sm_red[warp][g_id][2 * t4 + 1] = acc[0][1];
      sm_red[warp][g_id + 8][2 * t4] = acc[0][2];
      sm_red[warp][g_id + 8][2 * t4 + 1] = acc[0][3];
    }
  } else {
#pragma unroll
    for (int p = 0; p < NP; ++p) {
      const int tc = p * 8 + 2 * t4;
      sm_red[warp][g_id][tc] = acc[p][0];
      sm_red[warp][g_id][tc + 1] = acc[p][1];
      sm_red[warp][g_id + 8][tc] = acc[p][2];
      sm_red[warp][g_id + 8][tc + 1] = acc[p][3];
    }
  }
  __syncthreads();

  if (S == 1) {
    for (int idx = tid; idx < 16 * n_live; idx += 128) {
      const int tok = idx >> 4, r_loc = idx & 15;
      if (row0 + r_loc < fs) {
        const float g = sm_red[0][r_loc][tok] + sm_red[1][r_loc][tok];
        const float u = sm_red[2][r_loc][tok] + sm_red[3][r_loc][tok];
        hs[static_cast<int64_t>(tok) * fs + row0 + r_loc] = (g / (1.f + __expf(-g))) * u;
      }
    }
    return;
  }

  const int ws_base = (tile_m * S + sp) * 2;
  for (int idx = tid; idx < 16 * n_live; idx += 128) {
    const int tok = idx >> 4, r_loc = idx & 15;
    g_shgu_ws[slot][ws_base + 0][idx] = sm_red[0][r_loc][tok] + sm_red[1][r_loc][tok];
    g_shgu_ws[slot][ws_base + 1][idx] = sm_red[2][r_loc][tok] + sm_red[3][r_loc][tok];
  }
  __syncthreads();
  if (tid == 0) {
    __threadfence();
    s_last = (atomicAdd(&g_shgu_cnt[slot][tile_m], 1u) == static_cast<unsigned>(S - 1)) ? 1 : 0;
  }
  __syncthreads();
  if (!s_last) return;
  __threadfence();
  if (tid == 0) g_shgu_cnt[slot][tile_m] = 0u;
  for (int idx = tid; idx < 16 * n_live; idx += 128) {
    const int tok = idx >> 4, r_loc = idx & 15;
    if (row0 + r_loc < fs) {
      float g = 0.f, u = 0.f;
      for (int k = 0; k < S; ++k) {
        const int kb = (tile_m * S + k) * 2;
        g += __ldcg(&g_shgu_ws[slot][kb + 0][idx]);
        u += __ldcg(&g_shgu_ws[slot][kb + 1][idx]);
      }
      hs[static_cast<int64_t>(tok) * fs + row0 + r_loc] = (g / (1.f + __expf(-g))) * u;
    }
  }
#else
  (void)hdr; (void)wg; (void)wu; (void)row_bytes; (void)ncols; (void)fs; (void)x; (void)hs; (void)S; (void)slot;
#endif
}

inline bool compiled_shgu_imma_sm80() {
  int dev = 0;
  if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) {
    (void)cudaGetLastError();
    return false;
  }
  static std::atomic<int> s_ok[64] = {};
  const int cached = s_ok[dev].load(std::memory_order_relaxed);
  if (cached != 0) return cached > 0;
  cudaFuncAttributes fa{};
  if (cudaFuncGetAttributes(&fa, shared_gu_silu_q8_imma_kernel<8>) != cudaSuccess) {
    (void)cudaGetLastError();
    s_ok[dev].store(-1, std::memory_order_relaxed);
    return false;
  }
  const bool ok = fa.binaryVersion >= 80 && fa.ptxVersion >= 80;
  s_ok[dev].store(ok ? 1 : -1, std::memory_order_relaxed);
  return ok;
}

template <int NR>
static __global__ void __launch_bounds__(256) shared_gu_silu_q8_rn_kernel(
    const exec::WindowHeader* __restrict__ hdr,
    const uint8_t* __restrict__ wg, const uint8_t* __restrict__ wu, int64_t row_bytes,
    int ncols, int fs, const float* __restrict__ x, float* __restrict__ hs) {
  const int n_live = hdr ? hdr->n_rows : NR;
  if (n_live <= 0) return;
  const int lane = static_cast<int>(threadIdx.x) & 31;
  const int warp = static_cast<int>(threadIdx.x) >> 5;
  const int j = static_cast<int>(blockIdx.x) * 8 + warp;
  if (j >= fs) return;
  using D = Dec<T_Q8_0>;
  const typename D::Lane L = D::lane_init(lane);
  const uint8_t* rg = wg + static_cast<int64_t>(j) * row_bytes;
  const uint8_t* ru = wu + static_cast<int64_t>(j) * row_bytes;
  const int nsteps = ncols / D::SC;
  float ag[NR], au[NR];
#pragma unroll
  for (int r = 0; r < NR; ++r) { ag[r] = 0.f; au[r] = 0.f; }
  for (int st = 0; st < nsteps; ++st) {
    typename D::Raw raw_g, raw_u;
    D::load(rg + st * D::STEP_BYTES, L, raw_g);
    D::load(ru + st * D::STEP_BYTES, L, raw_u);
    typename D::Sc sc_g, sc_u;
    D::scales(raw_g, L, sc_g);
    D::scales(raw_u, L, sc_u);
    const uint32_t gv0 = raw_g.q.x ^ 0x80808080u, gv1 = raw_g.q.y ^ 0x80808080u;
    const uint32_t uv0 = raw_u.q.x ^ 0x80808080u, uv1 = raw_u.q.y ^ 0x80808080u;
    const float g0 = u8f_minus<128>(gv0, 0), g1 = u8f_minus<128>(gv0, 1),
                g2 = u8f_minus<128>(gv0, 2), g3 = u8f_minus<128>(gv0, 3),
                g4 = u8f_minus<128>(gv1, 0), g5 = u8f_minus<128>(gv1, 1),
                g6 = u8f_minus<128>(gv1, 2), g7 = u8f_minus<128>(gv1, 3);
    const float u0 = u8f_minus<128>(uv0, 0), u1 = u8f_minus<128>(uv0, 1),
                u2 = u8f_minus<128>(uv0, 2), u3 = u8f_minus<128>(uv0, 3),
                u4 = u8f_minus<128>(uv1, 0), u5 = u8f_minus<128>(uv1, 1),
                u6 = u8f_minus<128>(uv1, 2), u7 = u8f_minus<128>(uv1, 3);
#pragma unroll
    for (int r = 0; r < NR; ++r) {
      if (r < n_live) {
        const float* xr = x + static_cast<int64_t>(r) * ncols;
        const float4 xv0 = __ldg(reinterpret_cast<const float4*>(xr + st * D::SC + L.col[0]));
        const float4 xv1 = __ldg(reinterpret_cast<const float4*>(xr + st * D::SC + L.col[1]));
        float pg = fmaf(g0, xv0.x, 0.f);
        pg = fmaf(g1, xv0.y, pg); pg = fmaf(g2, xv0.z, pg); pg = fmaf(g3, xv0.w, pg);
        pg = fmaf(g4, xv1.x, pg); pg = fmaf(g5, xv1.y, pg); pg = fmaf(g6, xv1.z, pg); pg = fmaf(g7, xv1.w, pg);
        ag[r] = fmaf(pg, sc_g.d, ag[r]);
        float pu = fmaf(u0, xv0.x, 0.f);
        pu = fmaf(u1, xv0.y, pu); pu = fmaf(u2, xv0.z, pu); pu = fmaf(u3, xv0.w, pu);
        pu = fmaf(u4, xv1.x, pu); pu = fmaf(u5, xv1.y, pu); pu = fmaf(u6, xv1.z, pu); pu = fmaf(u7, xv1.w, pu);
        au[r] = fmaf(pu, sc_u.d, au[r]);
      }
    }
  }
#pragma unroll
  for (int r = 0; r < NR; ++r) {
    if (r < n_live) {
      const float gsum = group_sum<32>(ag[r]);
      const float usum = group_sum<32>(au[r]);
      if (lane == 0) {
        hs[static_cast<int64_t>(r) * fs + j] = (gsum / (1.f + __expf(-gsum))) * usum;
      }
    }
  }
}

bool try_launch_shared_gu_silu_q8_r1(
    const exec::WindowHeader* hdr, int t_g, int t_u, const uint8_t* wg, const uint8_t* wu,
    int64_t rb_g, int64_t rb_u, int ncols, int fs, int R, const float* x, float* hs, cudaStream_t st) {
  if (R < 1 || R > 16 || t_g != T_Q8_0 || t_u != T_Q8_0 || rb_g != rb_u || ncols <= 0 || (ncols % 256) != 0 || fs <= 0)
    return false;
  if (R == 1) {
    const unsigned grid_r1 = static_cast<unsigned>((fs + 1) / 2);
    shared_gu_silu_q8_r1_kernel<<<grid_r1, 256, 0, st>>>(hdr, wg, wu, rb_g, ncols, fs, x, hs);
    return true;
  }
#if defined(CX_ARCH_PACK_AMPERE)
  const int tiles_m = (fs + 15) >> 4;
  const int imma_m = shgu_imma_mode();
  const bool use_imma = (imma_m == 1) || (imma_m == 2 && R > 8);
  if (use_imma && tiles_m <= kShGuMaxTiles && compiled_shgu_imma_sm80()) {
    const int nsb = ncols >> 8;
    const int S = std::min(kShGuMaxSplits, std::max(1, nsb));
    const int slot = (S > 1) ? shgu_slot(st) : 0;
    const dim3 g(static_cast<unsigned>(tiles_m), static_cast<unsigned>(S));
    if (R <= 4) {
      shared_gu_silu_q8_imma_kernel<4><<<g, 128, 0, st>>>(hdr, wg, wu, rb_g, ncols, fs, x, hs, S, slot);
    } else if (R <= 8) {
      shared_gu_silu_q8_imma_kernel<8><<<g, 128, 0, st>>>(hdr, wg, wu, rb_g, ncols, fs, x, hs, S, slot);
    } else {
      shared_gu_silu_q8_imma_kernel<16><<<g, 128, 0, st>>>(hdr, wg, wu, rb_g, ncols, fs, x, hs, S, slot);
    }
    return true;
  }
#endif
  if (R > 8) return false;
  const unsigned grid = static_cast<unsigned>((fs + 7) / 8);
  if (R == 2) {
    shared_gu_silu_q8_rn_kernel<2><<<grid, 256, 0, st>>>(hdr, wg, wu, rb_g, ncols, fs, x, hs);
  } else if (R <= 4) {
    shared_gu_silu_q8_rn_kernel<4><<<grid, 256, 0, st>>>(hdr, wg, wu, rb_g, ncols, fs, x, hs);
  } else {
    shared_gu_silu_q8_rn_kernel<8><<<grid, 256, 0, st>>>(hdr, wg, wu, rb_g, ncols, fs, x, hs);
  }
  return true;
}


// Test hook: the decoded weights of rows [0, rows) through the wide decoders (every lane, step and group), scattered
// to their columns - unit tests compare these bits with src/quant/dequant.cpp.
template <int F>
__global__ void dec_wide_test_kernel(const uint8_t* w, int64_t row_bytes, int ncols, float* out) {
  using D = Dec<F>;
  const int r = blockIdx.x, lane = threadIdx.x;
  const typename D::Lane L = D::lane_init(lane);
  const uint8_t* row = w + static_cast<int64_t>(r) * row_bytes;
  for (int st = 0; st < ncols / D::SC; ++st) {
    typename D::Raw raw;
    D::load(row + static_cast<int64_t>(st) * D::STEP_BYTES, L, raw);
    typename D::Sc sc;
    D::scales(raw, L, sc);
#pragma unroll
    for (int g = 0; g < D::G; ++g) {
      float q[4];
      D::dec4(raw, sc, L, g, q);
      const int c = st * D::SC + L.col[g];
      for (int k = 0; k < 4; ++k) out[static_cast<int64_t>(r) * ncols + c + k] = q[k];
    }
  }
}
template <int F>
__global__ void dec_unit_test_kernel(const uint8_t* w, int64_t row_bytes, int ncols, float* out) {
  using U = Unit<F>;
  const int r = blockIdx.x;
  const uint8_t* row = w + static_cast<int64_t>(r) * row_bytes;
  for (int u = threadIdx.x; u < ncols / U::UC; u += blockDim.x) {
    float q[U::UC];
    U::dec(row, u, q);
    for (int k = 0; k < U::UC; ++k) out[static_cast<int64_t>(r) * ncols + U::UC * u + k] = q[k];
  }
}


void launch_dec_wide_test(int ftype, int nr, const uint8_t* dw, int64_t rb, int ncols, float* dout) {
  if (ftype == T_MXFP4) dec_wide_test_kernel<T_MXFP4><<<nr, 32>>>(dw, rb, ncols, dout);
  else if (ftype == T_NVFP4) dec_wide_test_kernel<T_NVFP4><<<nr, 32>>>(dw, rb, ncols, dout);
  else dec_wide_test_kernel<T_NVFP3><<<nr, 32>>>(dw, rb, ncols, dout);
}

}  // namespace vx::kern::dense
