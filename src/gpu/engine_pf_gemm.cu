// Separate No-RDC CUDA translation unit for S4 prefill Tensor-Core GEMM template instantiations (multi-TU split).
// Compiles all 31 quantized/fp16/bf16 pf_gemm_kernel<T, HILO, SK, L4> and pf_gemm_nl3_kernel<NT, HILO, SK>
// instantiations in parallel with src/gpu/engine.cu and src/gpu/engine_kcheck.cu under -rdc=false.
// Stage 2 TP+EP addition: single-kernel LPT-sorted dynamic-NB Volta TC MoE kernels (skips empty 8-token
// columns with uniform n_nb = (ntok + 7) >> 3 and zero inter-bucket tail-wave stalls).
#include "gpu/engine.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <atomic>
#include <climits>
#include <cstdlib>

#include "core/error.h"
#include "core/ggml_types.h"
#include "kern/expert_lane_layout.h"
#include "kern/pf_gemm.cuh"
#include "prefill/tpep_cublas.cuh"
#include "quant/fitq.h"
#include "quant/ggml_tables.h"
#include "quant/nl3.h"
#include "quant/nl4.h"

namespace vx::gpu {
using namespace vx::kern;

void pf_launch_gemv_f32_s1(const GemvArgs& a, cudaStream_t s);
bool pf_tpep_is_bucketed_ntiles(const int32_t* n_tiles);
bool pf_tpep_is_t64_ntiles(const int32_t* n_tiles);
void pf_tpep_split_t64_to_t32(PfGemmArgs& a, dim3& grid, cudaStream_t s);
void* pf_tpep_prof_begin(int cat, const char* name, cudaStream_t s);
void pf_tpep_prof_end(void* tok);
bool pf_ampere_q8_imma_try_dense(const PfGemmArgs& a, cudaStream_t s, int cc);
bool pf_ampere_dense_imma_try(uint32_t type, const PfGemmArgs& a, cudaStream_t s, int cc);

namespace {

int pf_device_cc() {
  int dev = 0;
  if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) return 70;
  static std::atomic<int> cc_cache[64]{};
  int cc = cc_cache[dev].load(std::memory_order_relaxed);
  if (cc == 0) {
    int maj = 7, minr = 0;
    cudaDeviceGetAttribute(&maj, cudaDevAttrComputeCapabilityMajor, dev);
    cudaDeviceGetAttribute(&minr, cudaDevAttrComputeCapabilityMinor, dev);
    cc = maj * 10 + minr;
    cc_cache[dev].store(cc, std::memory_order_relaxed);
  }
  return cc;
}

int pf_env_int(const char* name, int def_val) {
  const char* s = std::getenv(name);
  return (s && *s) ? std::atoi(s) : def_val;
}

struct GemmProfGuard {
  void* tok = nullptr;
  GemmProfGuard(uint32_t type, const PfGemmArgs& a, cudaStream_t s) {
    int cat = 18;
    const char* name = "gemm_other";
    if (a.tiles) {
      if (a.mode == PF_OUT_FX) { cat = 14; name = "moe_down"; }
      else { cat = 13; name = "moe_gate_up"; }
    } else if (type == T_F32) {
      cat = 21; name = "dense_f32";
    } else if (a.M == 4 && (a.K == 10240 || a.K == 8192)) { cat = 15; name = "dense_hc_inj"; }
    else if (a.M == 8192 && a.K == 2048) { cat = 22; name = "dense_qkv_or_q"; }
    else if (a.M == 4096 && a.K == 2048) { cat = 23; name = "dense_gdn_z"; }
    else if (a.M == 2048 && a.K == 4096) { cat = 24; name = "dense_out_proj"; }
    else if (a.M == 512 && a.K == 2048) { cat = 25; name = "dense_512x2048"; }
    else if (a.M == 2048 && a.K == 512) { cat = 26; name = "dense_sh_down"; }
    else if ((a.M == 512 && a.K == 2560) || (a.M == 256 && a.K == 2048)) { cat = 16; name = "dense_router"; }
    else if (a.M == 160 || a.K == 160 || a.M == 128 || a.K == 128) { cat = 17; name = "dense_shared_ix"; }
    else if (a.M == 2560 || a.M == 2048 || a.M == 1536 || a.M == 3072 || a.M == 1024 || a.M == 256 || a.M == 12) {
      cat = 19; name = "dense_attn_proj";
    } else if (a.M > 8000) { cat = 20; name = "dense_head"; }
    tok = pf_tpep_prof_begin(cat, name, s);
  }
  ~GemmProfGuard() { if (tok) pf_tpep_prof_end(tok); }
};

// Bit-exact FP32 batch-invariant dense prefill GEMM: reproduces gemv_kernel<T_F32, LPR>
// (src/kern/gemv.cuh) accumulation and warp-reduction order identically (0-ULP / 0 bit diffs vs
// pf_launch_gemv_f32_s1) while replacing up to 384 serial launches per matrix with 1 launch.
// Grid: (min(ceil(n_tok / (8 * (32 / LPR))), 65535), min(ceil(M / 4), 65535)), block: 256 (8 warps).
template <int LPR, bool ALIGNED16>
__global__ void __launch_bounds__(256, 2) pf_gemm_f32_dense_exact_kernel(const PfGemmArgs a) {
  constexpr int M_TILE = 4;
  constexpr int TPW = 32 / LPR;
  constexpr int T_TILE = 8 * TPW;
  constexpr int W_F4_PER_ROW = LPR * 8;
  __shared__ __align__(16) float sm_w[M_TILE][LPR * 32];
  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5, lane = tid & 31;
  const int li = lane % LPR;
  const int tw = lane / LPR;
  const int G = a.K / 32;
  for (int m0 = static_cast<int>(blockIdx.y) * M_TILE; m0 < a.M; m0 += static_cast<int>(gridDim.y) * M_TILE) {
    const int m_cnt = min(M_TILE, a.M - m0);
    for (int t0 = static_cast<int>(blockIdx.x) * T_TILE; t0 < a.n_tok; t0 += static_cast<int>(gridDim.x) * T_TILE) {
      const int t = t0 + warp * TPW + tw;
      const bool tv = (t < a.n_tok);
      const float* x_row = tv ? (a.raw_x + static_cast<int64_t>(t) * a.raw_ldx) : nullptr;
      float acc[M_TILE] = {0.f, 0.f, 0.f, 0.f};
      const int total_f4 = m_cnt * W_F4_PER_ROW;
#pragma unroll 1
      for (int g0 = 0; g0 < G; g0 += LPR) {
        const int k_base = g0 * 32;
        for (int idx = tid; idx < total_f4; idx += 256) {
          const int r = idx / W_F4_PER_ROW;
          const int f4 = idx - r * W_F4_PER_ROW;
          const float* wp =
              reinterpret_cast<const float*>(a.w + static_cast<int64_t>(m0 + r) * a.row_bytes) + k_base + f4 * 4;
          float4 v;
          if constexpr (ALIGNED16) {
            v = __ldg(reinterpret_cast<const float4*>(wp));
          } else {
            v = make_float4(__ldg(wp), __ldg(wp + 1), __ldg(wp + 2), __ldg(wp + 3));
          }
          reinterpret_cast<float4*>(sm_w[r])[f4] = v;
        }
        __syncthreads();
        if (tv) {
          const float* xp = x_row + static_cast<int64_t>(g0 + li) * 32;
          float4 xv[8];
#pragma unroll
          for (int k = 0; k < 8; ++k) {
            if constexpr (ALIGNED16) {
              xv[k] = __ldg(reinterpret_cast<const float4*>(xp) + k);
            } else {
              const float* p = xp + 4 * k;
              xv[k] = make_float4(__ldg(p), __ldg(p + 1), __ldg(p + 2), __ldg(p + 3));
            }
          }
          const int w_off_f4 = li * 8;
          for (int r = 0; r < m_cnt; ++r) {
            const float4* wp = reinterpret_cast<const float4*>(sm_w[r]) + w_off_f4;
            float sum = acc[r];
#pragma unroll
            for (int k = 0; k < 8; ++k) {
              const float4 wv = wp[k];
              sum = fmaf(wv.x, xv[k].x, sum);
              sum = fmaf(wv.y, xv[k].y, sum);
              sum = fmaf(wv.z, xv[k].z, sum);
              sum = fmaf(wv.w, xv[k].w, sum);
            }
            acc[r] = sum;
          }
        }
        __syncthreads();
      }
      for (int r = 0; r < m_cnt; ++r) {
        const float v = group_sum<LPR>(acc[r]);
        if (tv && li == 0) a.y[static_cast<int64_t>(t) * a.ldy + m0 + r] = epilogue(a.epi, v);
      }
    }
  }
}

int pf_f32_gemv_lpr(int ncols) {
  const int g = ncols / 32;
  for (int l : {32, 16, 8, 4, 2})
    if (g % l == 0) return l;
  return 1;
}

template <int LPR>
void launch_pf_gemm_f32_dense_exact_lpr(const PfGemmArgs& a, bool aligned16, cudaStream_t s) {
  constexpr int T_TILE = 8 * (32 / LPR);
  const unsigned gx = static_cast<unsigned>(std::min((a.n_tok + T_TILE - 1) / T_TILE, 65535));
  const unsigned gy = static_cast<unsigned>(std::min((a.M + 3) / 4, 65535));
  if (aligned16) pf_gemm_f32_dense_exact_kernel<LPR, true><<<dim3(gx, gy), 256, 0, s>>>(a);
  else pf_gemm_f32_dense_exact_kernel<LPR, false><<<dim3(gx, gy), 256, 0, s>>>(a);
}


}  // namespace
}  // namespace vx::gpu

#include "arch_pf_gemm_hook.cuh"

namespace vx::gpu {
namespace {


// Fast warp-coalesced Q6_K -> FP16 (*64) dequant: 1 warp (32 lanes) = 1 superblock (256 elems, 210 B)
__global__ void __launch_bounds__(256) pf_deq_q6k_f16_kernel(
    const uint8_t* __restrict__ w, int64_t row_bytes, int M, int K, __half* __restrict__ dst) {
  __shared__ uint32_t sm_b[8][54];
  constexpr float kWScale = 64.0f;
  const int n_sb = K >> 8;
  const size_t total_sb = static_cast<size_t>(M) * n_sb;
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  for (size_t sb_idx = static_cast<size_t>(blockIdx.x) * 8 + warp; sb_idx < total_sb;
       sb_idx += static_cast<size_t>(gridDim.x) * 8) {
    const int r = static_cast<int>(sb_idx / n_sb);
    const int sb = static_cast<int>(sb_idx - static_cast<size_t>(r) * n_sb);
    const uint8_t* src = w + static_cast<int64_t>(r) * row_bytes + static_cast<int64_t>(sb) * 210;
    const uintptr_t addr = reinterpret_cast<uintptr_t>(src);
    const uint32_t* s4 = reinterpret_cast<const uint32_t*>(addr & ~uintptr_t(3));
    const int off = static_cast<int>(addr & 3);
    const int nw = (off + 210 + 3) >> 2;
    sm_b[warp][lane] = __ldg(s4 + lane);
    if (lane + 32 < nw) sm_b[warp][lane + 32] = __ldg(s4 + lane + 32);
    __syncwarp();
    const uint8_t* b = reinterpret_cast<const uint8_t*>(sm_b[warp]) + off;
    const uint16_t dh = static_cast<uint16_t>(b[208]) | (static_cast<uint16_t>(b[209]) << 8);
    const float d = f16f(dh) * kWScale;
    const int k0 = lane << 3;
    const int g = k0 >> 5;
    const int l0 = k0 & 31;
    const int n = g >> 2, qq = g & 3;
    const float s = d * static_cast<float>(static_cast<int8_t>(b[192 + 8 * n + 2 * qq + (l0 >> 4)]));
    const uint8_t* ql = b + 64 * n + 32 * (qq & 1) + l0;
    const uint8_t* qh = b + 128 + 32 * n + l0;
    const int lsh = (qq >> 1) * 4, hsh = 2 * qq;
    float y[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      const int q = static_cast<int>(((ql[i] >> lsh) & 0xfu) | (((qh[i] >> hsh) & 3u) << 4)) - 32;
      y[i] = s * static_cast<float>(q);
    }
    const __half2 h0 = __floats2half2_rn(y[0], y[1]);
    const __half2 h1 = __floats2half2_rn(y[2], y[3]);
    const __half2 h2 = __floats2half2_rn(y[4], y[5]);
    const __half2 h3 = __floats2half2_rn(y[6], y[7]);
    reinterpret_cast<uint4*>(dst + (static_cast<size_t>(r) * K + static_cast<size_t>(sb) * 256))[lane] =
        make_uint4(*reinterpret_cast<const uint32_t*>(&h0), *reinterpret_cast<const uint32_t*>(&h1),
                   *reinterpret_cast<const uint32_t*>(&h2), *reinterpret_cast<const uint32_t*>(&h3));
  }
}

// Fast warp-coalesced Q4_K / Q5_K / IQ4_XS -> FP16 (*64) dequant: 1 warp = 1 superblock (256 elems)
__global__ void __launch_bounds__(256) pf_deq_q4k_f16_kernel(
    const uint8_t* __restrict__ w, int64_t row_bytes, int M, int K, __half* __restrict__ dst) {
  __shared__ uint32_t sm_b[8][36];
  constexpr float kWScale = 64.0f;
  const int n_sb = K >> 8;
  const size_t total_sb = static_cast<size_t>(M) * n_sb;
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  for (size_t sb_idx = static_cast<size_t>(blockIdx.x) * 8 + warp; sb_idx < total_sb;
       sb_idx += static_cast<size_t>(gridDim.x) * 8) {
    const int r = static_cast<int>(sb_idx / n_sb);
    const int sb = static_cast<int>(sb_idx - static_cast<size_t>(r) * n_sb);
    const uint32_t* p = reinterpret_cast<const uint32_t*>(
        w + static_cast<int64_t>(r) * row_bytes + static_cast<int64_t>(sb) * 144);
    sm_b[warp][lane] = __ldg(p + lane);
    if (lane < 4) sm_b[warp][32 + lane] = __ldg(p + 32 + lane);
    __syncwarp();
    const uint32_t w0 = sm_b[warp][0];
    const uint32_t sc[3] = {sm_b[warp][1], sm_b[warp][2], sm_b[warp][3]};
    const float d = f16f(w0 & 0xffffu), mn = f16f(w0 >> 16);
    const int g = lane >> 2, q_sub = lane & 3;
    uint32_t s, m;
    scale_min_k4(g, sc, s, m);
    const float d1 = fm(d, static_cast<float>(s)), m1 = fm(mn, static_cast<float>(m));
    const int q_idx = 4 + 8 * (g >> 1) + 2 * q_sub;
    const uint32_t v0 = sm_b[warp][q_idx], v1 = sm_b[warp][q_idx + 1];
    const int shift = (g & 1) * 4;
    float y[8];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      y[i] = __fsub_rn(fm(d1, static_cast<float>((v0 >> (8 * i + shift)) & 0xfu)), m1) * kWScale;
      y[4 + i] = __fsub_rn(fm(d1, static_cast<float>((v1 >> (8 * i + shift)) & 0xfu)), m1) * kWScale;
    }
    const __half2 h0 = __floats2half2_rn(y[0], y[1]);
    const __half2 h1 = __floats2half2_rn(y[2], y[3]);
    const __half2 h2 = __floats2half2_rn(y[4], y[5]);
    const __half2 h3 = __floats2half2_rn(y[6], y[7]);
    reinterpret_cast<uint4*>(dst + (static_cast<size_t>(r) * K + static_cast<size_t>(sb) * 256))[lane] =
        make_uint4(*reinterpret_cast<const uint32_t*>(&h0), *reinterpret_cast<const uint32_t*>(&h1),
                   *reinterpret_cast<const uint32_t*>(&h2), *reinterpret_cast<const uint32_t*>(&h3));
  }
}

__global__ void __launch_bounds__(256) pf_deq_q5k_f16_kernel(
    const uint8_t* __restrict__ w, int64_t row_bytes, int M, int K, __half* __restrict__ dst) {
  __shared__ uint32_t sm_b[8][44];
  constexpr float kWScale = 64.0f;
  const int n_sb = K >> 8;
  const size_t total_sb = static_cast<size_t>(M) * n_sb;
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  for (size_t sb_idx = static_cast<size_t>(blockIdx.x) * 8 + warp; sb_idx < total_sb;
       sb_idx += static_cast<size_t>(gridDim.x) * 8) {
    const int r = static_cast<int>(sb_idx / n_sb);
    const int sb = static_cast<int>(sb_idx - static_cast<size_t>(r) * n_sb);
    const uint32_t* p = reinterpret_cast<const uint32_t*>(
        w + static_cast<int64_t>(r) * row_bytes + static_cast<int64_t>(sb) * 176);
    sm_b[warp][lane] = __ldg(p + lane);
    if (lane < 12) sm_b[warp][32 + lane] = __ldg(p + 32 + lane);
    __syncwarp();
    const uint32_t w0 = sm_b[warp][0];
    const uint32_t sc[3] = {sm_b[warp][1], sm_b[warp][2], sm_b[warp][3]};
    const float d = f16f(w0 & 0xffffu), mn = f16f(w0 >> 16);
    const int g = lane >> 2, q_sub = lane & 3, c = g >> 1;
    uint32_t s, m;
    scale_min_k4(g, sc, s, m);
    const float d1 = fm(d, static_cast<float>(s)), m1 = fm(mn, static_cast<float>(m));
    const uint32_t ubit = (g & 1) ? (2u << (2 * c)) : (1u << (2 * c));
    const int shift = (g & 1) * 4;
    const uint32_t ql0 = sm_b[warp][12 + 8 * c + 2 * q_sub], ql1 = sm_b[warp][12 + 8 * c + 2 * q_sub + 1];
    const uint32_t qh0 = sm_b[warp][4 + 2 * q_sub], qh1 = sm_b[warp][4 + 2 * q_sub + 1];
    float y[8];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const uint32_t q0 = ((ql0 >> (8 * i + shift)) & 0xfu) + ((((qh0 >> (8 * i)) & 0xffu) & ubit) ? 16u : 0u);
      const uint32_t q1 = ((ql1 >> (8 * i + shift)) & 0xfu) + ((((qh1 >> (8 * i)) & 0xffu) & ubit) ? 16u : 0u);
      y[i] = __fsub_rn(fm(d1, static_cast<float>(q0)), m1) * kWScale;
      y[4 + i] = __fsub_rn(fm(d1, static_cast<float>(q1)), m1) * kWScale;
    }
    const __half2 h0 = __floats2half2_rn(y[0], y[1]);
    const __half2 h1 = __floats2half2_rn(y[2], y[3]);
    const __half2 h2 = __floats2half2_rn(y[4], y[5]);
    const __half2 h3 = __floats2half2_rn(y[6], y[7]);
    reinterpret_cast<uint4*>(dst + (static_cast<size_t>(r) * K + static_cast<size_t>(sb) * 256))[lane] =
        make_uint4(*reinterpret_cast<const uint32_t*>(&h0), *reinterpret_cast<const uint32_t*>(&h1),
                   *reinterpret_cast<const uint32_t*>(&h2), *reinterpret_cast<const uint32_t*>(&h3));
  }
}

__global__ void __launch_bounds__(256) pf_deq_iq4xs_f16_kernel(
    const uint8_t* __restrict__ w, int64_t row_bytes, int M, int K, __half* __restrict__ dst) {
  __shared__ uint32_t sm_b[8][34];
  constexpr float kWScale = 64.0f;
  const int n_sb = K >> 8;
  const size_t total_sb = static_cast<size_t>(M) * n_sb;
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  for (size_t sb_idx = static_cast<size_t>(blockIdx.x) * 8 + warp; sb_idx < total_sb;
       sb_idx += static_cast<size_t>(gridDim.x) * 8) {
    const int r = static_cast<int>(sb_idx / n_sb);
    const int sb = static_cast<int>(sb_idx - static_cast<size_t>(r) * n_sb);
    const uint32_t* p = reinterpret_cast<const uint32_t*>(
        w + static_cast<int64_t>(r) * row_bytes + static_cast<int64_t>(sb) * 136);
    sm_b[warp][lane] = __ldg(p + lane);
    if (lane < 2) sm_b[warp][32 + lane] = __ldg(p + 32 + lane);
    __syncwarp();
    const uint32_t w0 = sm_b[warp][0], w1 = sm_b[warp][1];
    const float d = f16f(w0 & 0xffffu);
    const uint32_t sh = w0 >> 16;
    const int ib = lane >> 2, sub = lane & 3;
    const uint32_t sl = (w1 >> (8 * (ib >> 1))) & 0xffu;
    const int ls = static_cast<int>(((sl >> (4 * (ib & 1))) & 0xfu) | (((sh >> (2 * ib)) & 3u) << 4));
    const float dl = fm(d, static_cast<float>(ls - 32));
    const int q_idx = 2 + 4 * ib + 2 * (sub & 1);
    const uint32_t v0 = sm_b[warp][q_idx], v1 = sm_b[warp][q_idx + 1];
    const int shift = (sub >> 1) * 4;
    float y[8];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      y[i] = fm(dl, static_cast<float>(d_kvalues_iq4nl[(v0 >> (8 * i + shift)) & 0xfu])) * kWScale;
      y[4 + i] = fm(dl, static_cast<float>(d_kvalues_iq4nl[(v1 >> (8 * i + shift)) & 0xfu])) * kWScale;
    }
    const __half2 h0 = __floats2half2_rn(y[0], y[1]);
    const __half2 h1 = __floats2half2_rn(y[2], y[3]);
    const __half2 h2 = __floats2half2_rn(y[4], y[5]);
    const __half2 h3 = __floats2half2_rn(y[6], y[7]);
    reinterpret_cast<uint4*>(dst + (static_cast<size_t>(r) * K + static_cast<size_t>(sb) * 256))[lane] =
        make_uint4(*reinterpret_cast<const uint32_t*>(&h0), *reinterpret_cast<const uint32_t*>(&h1),
                   *reinterpret_cast<const uint32_t*>(&h2), *reinterpret_cast<const uint32_t*>(&h3));
  }
}

__global__ void __launch_bounds__(256) pf_deq_bf16_to_f16_kernel(
    const uint8_t* __restrict__ w, int64_t row_bytes, int M, int K, __half* __restrict__ dst) {
  constexpr float kWScale = 64.0f;
  const int K8 = K >> 3;
  const size_t total8 = static_cast<size_t>(M) * K8;
  for (size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x; idx < total8;
       idx += static_cast<size_t>(gridDim.x) * blockDim.x) {
    const int r = static_cast<int>(idx / K8);
    const int k8 = static_cast<int>(idx - static_cast<size_t>(r) * K8);
    const uint4 v = __ldg(reinterpret_cast<const uint4*>(w + static_cast<int64_t>(r) * row_bytes) + k8);
    const uint32_t u[4] = {v.x, v.y, v.z, v.w};
    uint32_t out[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const float f0 = __uint_as_float((u[i] & 0xffffu) << 16) * kWScale;
      const float f1 = __uint_as_float(u[i] & 0xffff0000u) * kWScale;
      const __half2 h = __floats2half2_rn(f0, f1);
      out[i] = *reinterpret_cast<const uint32_t*>(&h);
    }
    reinterpret_cast<uint4*>(dst)[idx] = make_uint4(out[0], out[1], out[2], out[3]);
  }
}

// Warp-coalesced Q8_0 -> FP16 dequant (1 warp = 2 Q8_0 blocks = 68 B coalesced read -> 128 B coalesced __half2 store).
__global__ void __launch_bounds__(256) pf_deq_q8_0_f16_kernel(
    const uint8_t* __restrict__ w, int64_t row_bytes, int M, int K, __half* __restrict__ dst) {
  __shared__ uint32_t sm_u32[8][18];
  constexpr float kWScale = 64.0f;
  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const size_t pairs_per_row = static_cast<size_t>(K >> 6);
  const size_t total_pairs = static_cast<size_t>(M) * pairs_per_row;
  const size_t warps_per_grid = static_cast<size_t>(gridDim.x) * 8;
  for (size_t pair = static_cast<size_t>(blockIdx.x) * 8 + static_cast<size_t>(warp);
       pair < total_pairs; pair += warps_per_grid) {
    const int r = static_cast<int>(pair / pairs_per_row);
    const size_t p = pair - static_cast<size_t>(r) * pairs_per_row;
    const uint32_t* src = reinterpret_cast<const uint32_t*>(
        w + static_cast<int64_t>(r) * row_bytes + static_cast<int64_t>(p) * 68);
    if (lane < 17) sm_u32[warp][lane] = __ldg(src + lane);
    __syncwarp();
    const uint8_t* sb = reinterpret_cast<const uint8_t*>(sm_u32[warp]) + ((lane >> 4) * 34);
    const uint16_t d_bits = static_cast<uint16_t>(sb[0]) | (static_cast<uint16_t>(sb[1]) << 8);
    const float ds = f16f(d_bits) * kWScale;
    const int i2 = (lane & 15) * 2;
    const float v0 = static_cast<float>(static_cast<int8_t>(sb[2 + i2])) * ds;
    const float v1 = static_cast<float>(static_cast<int8_t>(sb[2 + i2 + 1])) * ds;
    reinterpret_cast<__half2*>(dst)[pair * 32 + lane] = __floats2half2_rn(v0, v1);
    __syncwarp();
  }
}

template <int T>
__global__ void __launch_bounds__(256) pf_deq_ggml_to_f16_kernel(
    const uint8_t* __restrict__ w, int64_t row_bytes, int M, int K, __half* __restrict__ dst) {
  __shared__ __align__(16) uint4 sm[256 * 4];
  constexpr float kWScale = 64.0f;
  const int G = K >> 5;
  const size_t total = static_cast<size_t>(M) * G;
  constexpr int BE = Fmt<T>::BE, BB = Fmt<T>::BB;
  const int tid = threadIdx.x;
  for (size_t base = static_cast<size_t>(blockIdx.x) * 256; base < total;
       base += static_cast<size_t>(gridDim.x) * 256) {
    const size_t idx = base + tid;
    if (idx < total) {
      const int r = static_cast<int>(idx / G);
      const int g = static_cast<int>(idx - static_cast<size_t>(r) * G);
      const uint8_t* blk = w + static_cast<int64_t>(r) * row_bytes + static_cast<int64_t>((g * 32) / BE) * BB;
      float y[32];
      deq32<T>(blk, (g * 32 % BE) / 32, y);
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        const __half2 h0 = __floats2half2_rn(y[8 * i + 0] * kWScale, y[8 * i + 1] * kWScale);
        const __half2 h1 = __floats2half2_rn(y[8 * i + 2] * kWScale, y[8 * i + 3] * kWScale);
        const __half2 h2 = __floats2half2_rn(y[8 * i + 4] * kWScale, y[8 * i + 5] * kWScale);
        const __half2 h3 = __floats2half2_rn(y[8 * i + 6] * kWScale, y[8 * i + 7] * kWScale);
        sm[tid * 4 + i] = make_uint4(*reinterpret_cast<const uint32_t*>(&h0), *reinterpret_cast<const uint32_t*>(&h1),
                                     *reinterpret_cast<const uint32_t*>(&h2), *reinterpret_cast<const uint32_t*>(&h3));
      }
    }
    __syncthreads();
    const size_t n_valid = (total - base < 256) ? (total - base) : 256;
    const size_t n_u4 = n_valid * 4;
    uint4* dst4 = reinterpret_cast<uint4*>(dst) + base * 4;
#pragma unroll
    for (size_t u = tid; u < n_u4; u += 256) dst4[u] = sm[u];
    __syncthreads();
  }
}

template <int T>
bool pf_try_tpep_cublas_dense(const PfGemmArgs& a, bool hilo, cudaStream_t s) {
  if constexpr (T == T_F16 || T == T_BF16 || T == T_Q8_0 || T == T_Q6_K || T == T_Q4_K ||
                T == T_Q5_K || T == T_IQ4_XS || T == T_IQ4_NL || T == T_Q4_0 || T == T_Q5_0) {
    if (a.tiles || a.mode != PF_OUT_STORE || !a.raw_x || !a.w || !a.y || a.n_tok < 16 ||
        (a.K & 31) != 0 || (a.raw_ldx & 3) != 0)
      return false;
    cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
    if (cudaStreamIsCapturing(s, &cap) == cudaSuccess && cap != cudaStreamCaptureStatusNone) return false;
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) return false;
    if (pf_tpep_device_shared(dev) || !pf_tpep_cublas_is_tpep_active(dev) || !pf_tpep_cublas_enabled(hilo)) return false;
    const size_t w_e = static_cast<size_t>(a.M) * static_cast<size_t>(a.K);
    const size_t x_e = static_cast<size_t>(a.n_tok) * static_cast<size_t>(a.K);
    const bool direct_f16 = (T == T_F16) && (a.row_bytes == static_cast<int64_t>(a.K) * 2);
    auto& D = pf_tpep_cublas_dev(dev);
    std::lock_guard<std::mutex> op_lk(D.op_mu);
    if (!pf_tpep_cublas_ensure_ready_locked(dev, direct_f16 ? 0 : w_e, x_e, hilo, s)) return false;
    const __half* wf16 = nullptr;
    float alpha = 1.0f / 64.0f;
    if constexpr (T == T_F16) {
      if (direct_f16) {
        wf16 = reinterpret_cast<const __half*>(a.w);
        alpha = 1.0f;
      } else {
        const size_t tot = w_e >> 5;
        const unsigned gd = static_cast<unsigned>(std::clamp<size_t>((tot + 255) / 256, 1, 65535));
        pf_deq_ggml_to_f16_kernel<T_F16><<<gd, 256, 0, s>>>(a.w, a.row_bytes, a.M, a.K, D.w_f16);
        wf16 = D.w_f16;
      }
    } else if constexpr (T == T_Q8_0) {
      if ((a.K & 63) == 0 && (a.row_bytes & 3) == 0 && (reinterpret_cast<uintptr_t>(a.w) & 3) == 0) {
        const size_t tot_pairs = w_e >> 6;
        const unsigned gd = static_cast<unsigned>(std::clamp<size_t>((tot_pairs + 7) / 8, 1, 65535));
        pf_deq_q8_0_f16_kernel<<<gd, 256, 0, s>>>(a.w, a.row_bytes, a.M, a.K, D.w_f16);
      } else {
        const size_t tot = w_e >> 5;
        const unsigned gd = static_cast<unsigned>(std::clamp<size_t>((tot + 255) / 256, 1, 65535));
        pf_deq_ggml_to_f16_kernel<T_Q8_0><<<gd, 256, 0, s>>>(a.w, a.row_bytes, a.M, a.K, D.w_f16);
      }
      wf16 = D.w_f16;
    } else if constexpr (T == T_BF16) {
      const size_t tot8 = w_e >> 3;
      const unsigned gd = static_cast<unsigned>(std::clamp<size_t>((tot8 + 255) / 256, 1, 65535));
      pf_deq_bf16_to_f16_kernel<<<gd, 256, 0, s>>>(a.w, a.row_bytes, a.M, a.K, D.w_f16);
      wf16 = D.w_f16;
    } else if constexpr (T == T_Q6_K) {
      const size_t tot_sb = w_e >> 8;
      const unsigned gd = static_cast<unsigned>(std::clamp<size_t>((tot_sb + 7) / 8, 1, 65535));
      pf_deq_q6k_f16_kernel<<<gd, 256, 0, s>>>(a.w, a.row_bytes, a.M, a.K, D.w_f16);
      wf16 = D.w_f16;
    } else if constexpr (T == T_Q4_K) {
      const size_t tot_sb = w_e >> 8;
      const unsigned gd = static_cast<unsigned>(std::clamp<size_t>((tot_sb + 7) / 8, 1, 65535));
      pf_deq_q4k_f16_kernel<<<gd, 256, 0, s>>>(a.w, a.row_bytes, a.M, a.K, D.w_f16);
      wf16 = D.w_f16;
    } else if constexpr (T == T_Q5_K) {
      const size_t tot_sb = w_e >> 8;
      const unsigned gd = static_cast<unsigned>(std::clamp<size_t>((tot_sb + 7) / 8, 1, 65535));
      pf_deq_q5k_f16_kernel<<<gd, 256, 0, s>>>(a.w, a.row_bytes, a.M, a.K, D.w_f16);
      wf16 = D.w_f16;
    } else if constexpr (T == T_IQ4_XS) {
      const size_t tot_sb = w_e >> 8;
      const unsigned gd = static_cast<unsigned>(std::clamp<size_t>((tot_sb + 7) / 8, 1, 65535));
      pf_deq_iq4xs_f16_kernel<<<gd, 256, 0, s>>>(a.w, a.row_bytes, a.M, a.K, D.w_f16);
      wf16 = D.w_f16;
    } else {
      const size_t tot = w_e >> 5;
      const unsigned gd = static_cast<unsigned>(std::clamp<size_t>((tot + 255) / 256, 1, 65535));
      pf_deq_ggml_to_f16_kernel<T><<<gd, 256, 0, s>>>(a.w, a.row_bytes, a.M, a.K, D.w_f16);
      wf16 = D.w_f16;
    }
    pf_tpep_cublas_prepare_x_and_gemm_locked(D, a, wf16, hilo, s, alpha);
    return true;
  }
  return false;
}


template <int T, bool HILO, bool L4 = false>
void pf_launch_h(PfGemmArgs a, dim3 grid, cudaStream_t s, int cc) {
  if constexpr (!L4 && !HILO && (T == T_Q8_0 || T == T_BF16 || T == T_F16)) {
    if (cc >= 80 && pf_ampere_dense_imma_try(T, a, s, cc)) return;
  }
  if constexpr (!L4) {
    if (!a.tiles && cc >= 70 && pf_try_tpep_cublas_dense<T>(a, HILO && (a.xl != nullptr), s)) return;
  }
  if (a.tiles) {
    int dev = 0;
    if (cudaGetDevice(&dev) == cudaSuccess) pf_tpep_cublas_invalidate_x(dev);
  }
  if (vx::arch::try_launch_pf_ggml<T, HILO, L4>(a, grid, s, cc)) return;
  if (a.tiles && a.n_tiles && pf_tpep_is_t64_ntiles(a.n_tiles)) {
    pf_tpep_split_t64_to_t32(a, grid, s);
  }
  const size_t stage2_cap =
      (HILO || cc == 80 || cc == 87 || cc == 90 || cc == 100) ? static_cast<size_t>(48 * 1024) : static_cast<size_t>(32 * 1024);
  const bool use_stage2 =
      (cc >= 80) && (a.cp_async > 0) && !L4 && !PfFmt<T>::has_min && (PfStage<T>::SMEM_2STAGE <= stage2_cap);
  if (use_stage2) a.cp_async = 2;
  if constexpr (!PfFmt<T>::has_min) {
    if (!a.tiles && (a.sk > 0 || (a.sk < 0 && a.M <= kPfSkMaxM))) {  // small dense matrix: split K (32-row CTAs)
      constexpr size_t smem1 = std::max(PfStage<T>::SMEM, kPfSkRedBytes);
      const size_t smem = use_stage2 ? std::max(PfStage<T>::SMEM_2STAGE, kPfSkRedBytes) : smem1;
      if (smem > 48 * 1024) {
        cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
        if (cudaStreamIsCapturing(s, &cap) != cudaSuccess || cap == cudaStreamCaptureStatusNone)
          VX_CK(cudaFuncSetAttribute(pf_gemm_kernel<T, HILO, true, L4>, cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(smem)));
      }
      pf_gemm_kernel<T, HILO, true, L4><<<dim3(static_cast<unsigned>((a.M + 31) / 32), grid.y), kPfThreads, smem, s>>>(a);
      return;
    }
  }
  const size_t smem = use_stage2 ? PfStage<T>::SMEM_2STAGE : PfStage<T>::SMEM;
  if (smem > 48 * 1024) {  // skip inside CUDA Graph capture (pre-configured by pf_prepare_smem_for_capture)
    cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
    if (cudaStreamIsCapturing(s, &cap) != cudaSuccess || cap == cudaStreamCaptureStatusNone)
      VX_CK(cudaFuncSetAttribute(pf_gemm_kernel<T, HILO, false, L4>, cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(smem)));
  }
  pf_gemm_kernel<T, HILO, false, L4><<<grid, kPfThreads, smem, s>>>(a);
}

template <int T, bool L4 = false>
void pf_launch_t(PfGemmArgs a, dim3 grid, cudaStream_t s) {
  const int cc = pf_device_cc();
  static const int env_cp = pf_env_int("VX_PF_CP_ASYNC", 1);
  static const int env_dp4a = pf_env_int("VX_SM61_DP4A", 1);
  static const int env_sm61_hilo2 = pf_env_int("VX_PF_SM61_HILO", 0);
  if (a.cp_async < 0) a.cp_async = env_cp ? 1 : 0;
  if (a.sm61_dp4a < 0) a.sm61_dp4a = env_dp4a ? 1 : 0;
  if (a.hilo && (cc >= 70 || env_sm61_hilo2 != 0)) pf_launch_h<T, true, L4>(a, grid, s, cc);
  else pf_launch_h<T, false, L4>(a, grid, s, cc);
}

template <int NT, bool HILO>
void pf_launch_nl3_h(PfGemmArgs a, dim3 grid, cudaStream_t s, int cc) {
  if (a.tiles) {
    int dev = 0;
    if (cudaGetDevice(&dev) == cudaSuccess) pf_tpep_cublas_invalidate_x(dev);
  }
  if (vx::arch::try_launch_pf_nl3<NT, HILO>(a, grid, s, cc)) return;
  if (a.tiles && a.n_tiles && pf_tpep_is_t64_ntiles(a.n_tiles)) {
    pf_tpep_split_t64_to_t32(a, grid, s);
  }
  if (!a.tiles && (a.sk > 0 || (a.sk < 0 && a.M <= kPfSkMaxM))) {
    pf_gemm_nl3_kernel<NT, HILO, true><<<dim3(static_cast<unsigned>((a.M + 31) / 32), grid.y), kPfThreads, kPfSkRedBytes, s>>>(a);
    return;
  }
  pf_gemm_nl3_kernel<NT, HILO><<<grid, kPfThreads, 0, s>>>(a);
}

template <int NT>
void pf_launch_nl3(const PfGemmArgs& a, dim3 grid, cudaStream_t s) {
  const int cc = pf_device_cc();
  static const int env_sm61_hilo2 = pf_env_int("VX_PF_SM61_HILO", 0);
  if (a.hilo && (cc >= 70 || env_sm61_hilo2 != 0)) pf_launch_nl3_h<NT, true>(a, grid, s, cc);
  else pf_launch_nl3_h<NT, false>(a, grid, s, cc);
}

}  // namespace

void pf_init_gemm_tables() {
  VX_CK(cudaMemcpyToSymbol(d_iq1s_grid_gpu, quant::iq1s_grid_gpu, sizeof quant::iq1s_grid_gpu));
  VX_CK(cudaMemcpyToSymbol(d_iq2xxs_grid, quant::iq2xxs_grid, sizeof quant::iq2xxs_grid));
  VX_CK(cudaMemcpyToSymbol(d_iq2xs_grid, quant::iq2xs_grid, sizeof quant::iq2xs_grid));
  VX_CK(cudaMemcpyToSymbol(d_iq2s_grid, quant::iq2s_grid, sizeof quant::iq2s_grid));
  VX_CK(cudaMemcpyToSymbol(d_iq3xxs_grid, quant::iq3xxs_grid, sizeof quant::iq3xxs_grid));
  VX_CK(cudaMemcpyToSymbol(d_iq3s_grid, quant::iq3s_grid, sizeof quant::iq3s_grid));
  VX_CK(cudaMemcpyToSymbol(d_ksigns_iq2xs, quant::ksigns_iq2xs, sizeof quant::ksigns_iq2xs));
  VX_CK(cudaMemcpyToSymbol(d_kvalues_iq4nl, quant::kvalues_iq4nl, sizeof quant::kvalues_iq4nl));
}

template <int T, bool HILO>
void pf_prep_smem_h(int cc) {
  const size_t stage2_cap =
      (HILO || cc == 80 || cc == 87 || cc == 90 || cc == 100) ? static_cast<size_t>(48 * 1024) : static_cast<size_t>(32 * 1024);
  if constexpr (!PfFmt<T>::has_min) {
    const bool use_stage2 = (cc >= 80) && (PfStage<T>::SMEM_2STAGE <= stage2_cap);
    const size_t smem_sk = use_stage2 ? std::max(PfStage<T>::SMEM_2STAGE, kPfSkRedBytes)
                                      : std::max(PfStage<T>::SMEM, kPfSkRedBytes);
    if (smem_sk > 48 * 1024)
      VX_CK(cudaFuncSetAttribute(pf_gemm_kernel<T, HILO, true, false>, cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(smem_sk)));
  }
  const bool use_stage2 = (cc >= 80) && !PfFmt<T>::has_min && (PfStage<T>::SMEM_2STAGE <= stage2_cap);
  const size_t smem = use_stage2 ? PfStage<T>::SMEM_2STAGE : PfStage<T>::SMEM;
  if (smem > 48 * 1024)
    VX_CK(cudaFuncSetAttribute(pf_gemm_kernel<T, HILO, false, false>, cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(smem)));
}

template <int T>
void pf_prep_smem_one(int cc) {
  pf_prep_smem_h<T, true>(cc);
  pf_prep_smem_h<T, false>(cc);
}

void pf_prepare_smem_for_capture() {
  const int cc = pf_device_cc();
  pf_prep_smem_one<T_F32>(cc);
  pf_prep_smem_one<T_F16>(cc);
  pf_prep_smem_one<T_BF16>(cc);
  pf_prep_smem_one<T_Q4_0>(cc);
  pf_prep_smem_one<T_Q4_1>(cc);
  pf_prep_smem_one<T_Q5_0>(cc);
  pf_prep_smem_one<T_Q5_1>(cc);
  pf_prep_smem_one<T_Q8_0>(cc);
  pf_prep_smem_one<T_Q8_1>(cc);
  pf_prep_smem_one<T_IQ4_NL>(cc);
  pf_prep_smem_one<T_Q2_0>(cc);
  pf_prep_smem_one<T_GGML_NVFP4>(cc);
  pf_prep_smem_one<T_Q1_0>(cc);
  pf_prep_smem_one<T_Q2_K>(cc);
  pf_prep_smem_one<T_Q3_K>(cc);
  pf_prep_smem_one<T_Q4_K>(cc);
  pf_prep_smem_one<T_Q5_K>(cc);
  pf_prep_smem_one<T_Q6_K>(cc);
  pf_prep_smem_one<T_Q8_K>(cc);
  pf_prep_smem_one<T_IQ1_S>(cc);
  pf_prep_smem_one<T_IQ1_M>(cc);
  pf_prep_smem_one<T_IQ2_XXS>(cc);
  pf_prep_smem_one<T_IQ2_XS>(cc);
  pf_prep_smem_one<T_IQ2_S>(cc);
  pf_prep_smem_one<T_IQ3_XXS>(cc);
  pf_prep_smem_one<T_IQ3_S>(cc);
  pf_prep_smem_one<T_IQ4_XS>(cc);
  pf_prep_smem_one<T_TQ1_0>(cc);
  pf_prep_smem_one<T_TQ2_0>(cc);
  pf_prep_smem_one<T_MXFP4>(cc);
  pf_prep_smem_one<T_NVFP4>(cc);
  pf_prep_smem_one<T_NVFP3>(cc);
}

void pf_preload_gemm_kernels() {
  cudaFuncAttributes fa{};
  for (const void* f : {reinterpret_cast<const void*>(&pf_gemm_kernel<T_BF16, true, true, false>),
                        reinterpret_cast<const void*>(&pf_gemm_kernel<T_BF16, true, false, false>),
                        reinterpret_cast<const void*>(&pf_gemm_kernel<T_BF16, false, true, false>),
                        reinterpret_cast<const void*>(&pf_gemm_kernel<T_BF16, false, false, false>),
                        reinterpret_cast<const void*>(&pf_gemm_kernel<T_Q8_0, true, true, false>),
                        reinterpret_cast<const void*>(&pf_gemm_kernel<T_Q8_0, true, false, false>),
                        reinterpret_cast<const void*>(&pf_gemm_kernel<T_Q8_0, false, true, false>),
                        reinterpret_cast<const void*>(&pf_gemm_kernel<T_Q8_0, false, false, false>)})
    VX_CK(cudaFuncGetAttributes(&fa, f));
}

bool pf_tpep_launch_moe_gu_silu(uint32_t, const PfGemmArgs&, int64_t, float*, dim3, cudaStream_t) {
  return false;
}

bool pf_fitq_t64_available(int cc_major) {
  return vx::arch::pf_fitq_t64_supported(cc_major * 10);
}

void pf_launch(uint32_t type, const PfGemmArgs& a, dim3 grid, cudaStream_t s) {
  GemmProfGuard prof(type, a, s);
  if (lane::is_lane(static_cast<int>(type))) {
    if (a.K != 2560 || a.M <= 0 || a.M % 4)
      fail("prefill: {} rows are 2560 wide in groups of 4, got {} rows x {}", ggml_type_name(type), a.M, a.K);
    if (type == lane::kIQ3_XXS_L4) pf_launch_t<T_IQ3_XXS, true>(a, grid, s);
    else if (type == lane::kIQ3_S_L4) pf_launch_t<T_IQ3_S, true>(a, grid, s);
    else if (type == lane::kIQ2_S_L4) pf_launch_t<T_IQ2_S, true>(a, grid, s);
    else fail("prefill: unsupported lane format {}", ggml_type_name(type));
    VX_CK(cudaGetLastError());
    return;
  }
  if (quant::fitq::is_fitq(static_cast<int>(type))) {
    if (a.K <= 0 || (a.K % 128) != 0 || a.M <= 0)
      fail("prefill: {} requires K % 128 == 0 and M > 0, got {} x {}", ggml_type_name(type), a.M, a.K);
    PfGemmArgs af = a;
    dim3 gf = grid;
    const bool use_hilo = af.hilo && af.xl;
    const int cc = pf_device_cc();
    if (af.tiles) {
      int dev = 0;
      if (cudaGetDevice(&dev) == cudaSuccess) pf_tpep_cublas_invalidate_x(dev);
    }
    switch (type) {
#define XPFQ_T64(T)                                                                                                  \
  case T:                                                                                                            \
    if (use_hilo ? vx::arch::try_launch_pf_fitq<T, true>(af, gf, s, cc)                                              \
                 : vx::arch::try_launch_pf_fitq<T, false>(af, gf, s, cc)) {                                          \
      VX_CK(cudaGetLastError());                                                                                     \
      return;                                                                                                        \
    }                                                                                                                \
    break;
      XPFQ_T64(T_FITQ_T2) XPFQ_T64(T_FITQ_T2P5) XPFQ_T64(T_FITQ_T3) XPFQ_T64(T_FITQ_T3P5) XPFQ_T64(T_FITQ_T4)
      XPFQ_T64(T_FITQ_T5)
#undef XPFQ_T64
      default: break;
    }
    if (af.fitq_prerot != 0)
      fail("prefill: fitq_prerot set without active T64 kernel for {}", ggml_type_name(type));
    if (af.tiles && af.n_tiles && pf_tpep_is_t64_ntiles(af.n_tiles)) pf_tpep_split_t64_to_t32(af, gf, s);
    switch (type) {
#define XPFQ(T)                                                                                                      \
  case T:                                                                                                            \
    if (use_hilo) pf_gemm_fitq_kernel<T, true><<<gf, kPfThreads, 0, s>>>(af);                                        \
    else pf_gemm_fitq_kernel<T, false><<<gf, kPfThreads, 0, s>>>(af);                                                \
    VX_CK(cudaGetLastError());                                                                                       \
    return;
      XPFQ(T_FITQ_T2) XPFQ(T_FITQ_T2P5) XPFQ(T_FITQ_T3) XPFQ(T_FITQ_T3P5) XPFQ(T_FITQ_T4) XPFQ(T_FITQ_T5)
#undef XPFQ
      default: break;
    }
  }
  if (lane::is_nl3(static_cast<int>(type)) || lane::is_nl4(static_cast<int>(type))) {
    if (a.K != quant::nl3::kCols || a.M <= 0 || a.M % 4)
      fail("prefill: {} rows are {} wide in groups of 4, got {} rows x {}", ggml_type_name(type), quant::nl3::kCols, a.M, a.K);
    if (type == lane::kNL3_32) pf_launch_nl3<lane::kNL3_32>(a, grid, s);
    else if (type == lane::kNL3_16) pf_launch_nl3<lane::kNL3_16>(a, grid, s);
    else if (type == lane::kNL3_8) pf_launch_nl3<lane::kNL3_8>(a, grid, s);
    else if (type == lane::kNL4_32) pf_launch_nl3<lane::kNL4_32>(a, grid, s);
    else if (type == lane::kNL4_16) pf_launch_nl3<lane::kNL4_16>(a, grid, s);
    else fail("prefill: unsupported nl format {}", ggml_type_name(type));
    VX_CK(cudaGetLastError());
    return;
  }
  if (type == T_F32) {
    const int env_f32_tc = pf_env_int("VX_PF_F32_TC", 0);
    if (!a.exact_f32 && env_f32_tc != 0 && a.xh && (!a.hilo || a.xl) && a.xs && a.M > 0 && a.K > 0 && a.K % 32 == 0) {
      pf_launch_t<T_F32>(a, grid, s);
      VX_CK(cudaGetLastError());
      return;
    }
    if (!a.tiles && a.mode == PF_OUT_STORE && !a.w_off && a.raw_x && a.w && a.y &&
        a.M > 0 && a.K > 0 && a.K % 32 == 0 && a.n_tok >= 0 && a.raw_ldx >= a.K && a.ldy >= a.M &&
        a.raw_ldx <= INT_MAX && a.ldy <= INT_MAX) {
      if (a.n_tok == 0) return;
      if (pf_tpep_cublas_try_f32_dense(a, s)) {
        VX_CK(cudaGetLastError());
        return;
      }
      const bool aligned16 = ((a.raw_ldx & 3) == 0) && ((a.row_bytes & 15) == 0) &&
                             ((reinterpret_cast<uintptr_t>(a.raw_x) & 15) == 0) &&
                             ((reinterpret_cast<uintptr_t>(a.w) & 15) == 0);
      switch (pf_f32_gemv_lpr(a.K)) {
        case 32: launch_pf_gemm_f32_dense_exact_lpr<32>(a, aligned16, s); break;
        case 16: launch_pf_gemm_f32_dense_exact_lpr<16>(a, aligned16, s); break;
        case 8:  launch_pf_gemm_f32_dense_exact_lpr<8>(a, aligned16, s); break;
        case 4:  launch_pf_gemm_f32_dense_exact_lpr<4>(a, aligned16, s); break;
        case 2:  launch_pf_gemm_f32_dense_exact_lpr<2>(a, aligned16, s); break;
        default: launch_pf_gemm_f32_dense_exact_lpr<1>(a, aligned16, s); break;
      }
      VX_CK(cudaGetLastError());
      return;
    }
    if ((!a.tiles && !a.w) || a.M <= 0 || a.K <= 0 || a.K % 32 != 0 || (!a.xh && !a.raw_x))
      fail("prefill: F32 fallback requires valid matrix/input dimensions");
    PfGemmArgs a32 = a;
    dim3 g32 = grid;
    if (a32.tiles) {
      int dev = 0;
      if (cudaGetDevice(&dev) == cudaSuccess) pf_tpep_cublas_invalidate_x(dev);
      if (a32.n_tiles && pf_tpep_is_t64_ntiles(a32.n_tiles)) pf_tpep_split_t64_to_t32(a32, g32, s);
    }
    pf_gemm_deq_rt_kernel<<<g32, kPfThreads, 0, s>>>(T_F32, a32);
    VX_CK(cudaGetLastError());
    return;
  }
  const auto info = ggml_type_info(type);
  if (info && a.K > 0 && a.K % static_cast<int>(info->block_elems) == 0) {
    switch (type) {
#define X(T) case T: pf_launch_t<T>(a, grid, s); VX_CK(cudaGetLastError()); return;
      X(T_F16) X(T_BF16) X(T_Q4_0) X(T_Q4_1) X(T_Q5_0) X(T_Q5_1) X(T_Q8_0) X(T_Q8_1)
      X(T_IQ4_NL) X(T_Q2_0) X(T_GGML_NVFP4) X(T_Q1_0)
      X(T_Q2_K) X(T_Q3_K) X(T_Q4_K) X(T_Q5_K) X(T_Q6_K) X(T_Q8_K)
      X(T_IQ1_S) X(T_IQ1_M) X(T_IQ2_XXS) X(T_IQ2_XS) X(T_IQ2_S)
      X(T_IQ3_XXS) X(T_IQ3_S) X(T_IQ4_XS)
      X(T_TQ1_0) X(T_TQ2_0) X(T_MXFP4) X(T_NVFP4) X(T_NVFP3)
#undef X
      default: break;
    }
  }
  if (deq32_rt_supported(static_cast<int>(type)) && a.K > 0 && a.K % 32 == 0) {
    PfGemmArgs a32 = a;
    dim3 g32 = grid;
    if (a32.tiles) {
      int dev = 0;
      if (cudaGetDevice(&dev) == cudaSuccess) pf_tpep_cublas_invalidate_x(dev);
      if (a32.n_tiles && pf_tpep_is_t64_ntiles(a32.n_tiles)) pf_tpep_split_t64_to_t32(a32, g32, s);
    }
    pf_gemm_deq_rt_kernel<<<g32, kPfThreads, 0, s>>>(static_cast<int>(type), a32);
    VX_CK(cudaGetLastError());
    return;
  }
  fail("prefill: no GEMM kernel for weight format {}", ggml_type_name(type));
}

bool pf_launch_ampere_t64_kcheck(uint32_t type, const kern::PfGemmArgs& a, dim3 grid, cudaStream_t s) {
  return vx::arch::try_launch_pf_kcheck_t64(type, a, grid, s, pf_device_cc());
}

}  // namespace vx::gpu
